"""FastAPI application factory: routes, lifespan wiring, integrations.

W1 tasks 5-7 mounting points:
- Redis rate limiting: pure-ASGI middleware added below, limiter built in lifespan
- PostgreSQL audit: AuditWriter built in lifespan, invoked from the handler
- Prometheus metrics: /metrics scrapes the OTel PrometheusMetricReader registry

W2 additions: gateway Bearer auth (T10), handler-level input guard (T1) and
output PII masker (T2). Final request chain on /v1/chat/completions:

    RateLimitMiddleware -> gateway_auth (dependency) -> pydantic -> input guard
    -> model router -> output masker -> audit + finish
"""

from __future__ import annotations

import hmac
import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from app.audit.service import AuditWriter, build_audit
from app.config import Settings, get_settings
from app.metrics import (
    guard_blocked_total,
    guard_latency,
    pii_masked_total,
    prometheus_registry,
    register_breaker_snapshot,
)
from app.middleware.input_guard import InputGuard, blocked_payload
from app.middleware.output_pii_masker import OutputPIIMasker, extract_choices
from app.middleware.rate_limit import RateLimiter, RateLimitMiddleware
from app.middleware.semantic_cache import (
    CACHE_BYPASS_HEADER,
    CACHE_SIMILARITY_HEADER,
    CACHE_STATUS_HEADER,
    CacheDecision,
    SemanticCache,
    messages_to_cache_text,
    parse_bypass_tenants,
)
from app.router.models import build_model_router
from app.router.stream import StreamCompletionSummary, replay_cached_as_sse, stream_sse_events

Clock = Callable[[], float]

_log = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions request body (streaming & non-streaming).

    Unknown OpenAI fields are preserved and forwarded upstream
    (``extra="allow"``).
    """

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    def to_upstream_payload(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        data["stream"] = self.stream
        return data


class GatewayAuthError(Exception):
    """Caller failed Bearer auth against GATEWAY_API_KEY (handled below -> 401)."""


async def gateway_auth(request: Request) -> None:
    """Bearer-key auth (W2 T10): ``Authorization: Bearer <GATEWAY_API_KEY>``.

    Comparison is constant-time (``hmac.compare_digest``). An empty configured
    key fully disables auth so local runs, CI and the existing test suite stay
    key-free; with a key set, missing/invalid credentials yield 401.
    """
    expected = request.app.state.settings.gateway_api_key
    if not expected:
        return  # auth disabled by configuration
    header = request.headers.get("authorization", "")
    supplied = header[7:].strip() if header[:7].lower() == "bearer " else ""
    if not supplied or not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise GatewayAuthError()


def create_app(
    settings: Settings | None = None,
    clock: Clock | None = None,
    limiter: RateLimiter | None = None,
    audit: AuditWriter | None = None,
    semantic_cache: SemanticCache | None = None,
    output_masker: OutputPIIMasker | None = None,
) -> FastAPI:
    """Build the gateway app.

    ``limiter``/``audit``/``semantic_cache``/``output_masker`` overrides let
    tests inject fakeredis-backed components (or custom doubles such as mock
    Presidio NER detectors) without REDIS_URL/DATABASE_URL set;
    lifespan-managed resources built from settings are closed on shutdown,
    injected ones stay owned by the caller.
    """
    settings = settings or get_settings()
    _clock = clock or time.monotonic

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = httpx.AsyncClient(timeout=settings.llm_request_timeout_seconds)
        app.state.settings = settings
        app.state.http_client = client
        app.state.model_router = build_model_router(settings, client, clock=_clock)
        register_breaker_snapshot(app.state.model_router.health)

        # Rate limiting: explicit limiter (tests) or REDIS_URL. Without a URL
        # the limiter stays None -> middleware passes everything through
        # (fail-open by configuration, logged once at startup).
        owned_limiter: RateLimiter | None = None
        if limiter is not None:
            app.state.rate_limiter = limiter
        elif settings.rate_limit_enabled and settings.redis_url:
            owned_limiter = RateLimiter(
                aioredis.from_url(settings.redis_url, decode_responses=True),
                capacity=settings.rate_limit_capacity,
                refill_per_sec=settings.rate_limit_refill_per_sec,
                token_budget=settings.token_budget_per_tenant,
                default_max_tokens=settings.token_estimate_default_max_tokens,
            )
            app.state.rate_limiter = owned_limiter
        else:
            app.state.rate_limiter = None
            _log.warning(
                "rate limiting disabled: REDIS_URL not set (fail-open by configuration)"
            )

        # Semantic cache (W7): explicit cache (tests) or REDIS_URL.
        owned_cache: SemanticCache | None = None
        if semantic_cache is not None:
            app.state.semantic_cache = semantic_cache
        elif settings.semantic_cache_enabled and settings.redis_url:
            owned_cache = SemanticCache(
                aioredis.from_url(settings.redis_url, decode_responses=True),
                enabled=settings.semantic_cache_enabled,
                threshold=settings.semantic_cache_threshold,
                ttl_seconds=settings.semantic_cache_ttl_seconds,
                max_entries=settings.semantic_cache_max_entries,
                max_chars=settings.semantic_cache_max_chars,
                max_temperature=settings.semantic_cache_max_temperature,
                bypass_tenants=parse_bypass_tenants(settings.semantic_cache_bypass_tenants),
                owns_client=True,
            )
            app.state.semantic_cache = owned_cache
        else:
            app.state.semantic_cache = None

        # Audit log: explicit writer (tests) or DATABASE_URL; without it a
        # no-op keeps the request path untouched.
        owned_audit = audit or build_audit(settings.database_url)
        app.state.audit = owned_audit
        if owned_audit is None:
            _log.warning("audit logging disabled: DATABASE_URL not set")

        # Guards (W2/W9): built from settings (or injected in tests); disabled
        # guards short-circuit in the handler while metric series stay primed.
        app.state.input_guard = InputGuard(settings)
        app.state.output_masker = (
            output_masker if output_masker is not None else OutputPIIMasker.from_settings(settings)
        )

        yield

        if owned_cache is not None:
            await owned_cache.aclose()
        if owned_limiter is not None:
            await owned_limiter.aclose()
        if owned_audit is not None:
            await owned_audit.aclose()
        await client.aclose()

    app = FastAPI(title="llm-secguard", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RateLimitMiddleware)

    @app.exception_handler(GatewayAuthError)
    async def _gateway_auth_error(_request: Request, _exc: GatewayAuthError) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={
                "error": {
                    "message": "invalid or missing API key",
                    "type": "gateway_auth_error",
                }
            },
            headers={"WWW-Authenticate": "Bearer"},
        )

    async def _record_audit(
        request: Request,
        *,
        status_code: int,
        model_requested: str | None,
        result: Any = None,
        latency_ms: int,
        usage: dict[str, Any] | None = None,
        extra_failures: list[dict[str, Any]] | None = None,
        upstream_candidate: str | None = None,
        served_model_override: str | None = None,
    ) -> None:
        audit_writer: Any = request.app.state.audit
        if audit_writer is None:
            return
        ctx = getattr(request.state, "secguard_rate_ctx", None) or {}
        failures = None
        candidate = upstream_candidate
        served_model = served_model_override
        fallback_used = False
        if result is not None:
            candidate = candidate or result.candidate
            body_obj = getattr(result, "body", None)
            if served_model is None:
                if isinstance(body_obj, dict):
                    served_model = body_obj.get("model")
                else:
                    served_model = getattr(result, "served_model", None)
            fallback_used = bool(result.failures)
            failures = list(result.failures) or None
            if extra_failures:
                failures = (failures or []) + extra_failures
        elif extra_failures:
            failures = list(extra_failures)
        usage = usage or {}
        await audit_writer.record(
            tenant=ctx.get("tenant", "default"),
            request_id=ctx.get("request_id") or str(uuid4()),
            model_requested=model_requested,
            upstream_candidate=candidate,
            served_model=served_model,
            status_code=status_code,
            fallback_used=fallback_used,
            failures=failures,
            latency_ms=latency_ms,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            rate_limit_rejected=False,
        )

    @app.post(
        "/v1/chat/completions",
        dependencies=[Depends(gateway_auth)],
        summary="OpenAI-compatible chat completions proxy (streaming & non-streaming)",
    )
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> Response:
        started = _clock()
        ctx = getattr(request.state, "secguard_rate_ctx", None) or {}
        tenant = ctx.get("tenant", "default")
        request_id = ctx.get("request_id") or str(uuid4())

        async def finish(
            status: int,
            content: dict,
            headers: dict,
            result: Any = None,
            extra_failures: list[dict[str, Any]] | None = None,
            upstream_candidate: str | None = None,
            served_model_override: str | None = None,
            usage_override: dict[str, Any] | None = None,
        ) -> JSONResponse:
            # Request latency is recorded once, in RateLimitMiddleware (it also
            # sees 429/422 outcomes that never reach this handler).
            usage = (
                usage_override
                if usage_override is not None
                else (content.get("usage") if isinstance(content, dict) else None)
            )
            await _record_audit(
                request,
                status_code=status,
                model_requested=body.model,
                latency_ms=int((_clock() - started) * 1000),
                result=result,
                usage=usage,
                extra_failures=extra_failures,
                upstream_candidate=upstream_candidate,
                served_model_override=served_model_override,
            )
            return JSONResponse(
                status_code=status, content=content, headers={"x-request-id": request_id, **headers}
            )

        # Input guard (handler-level, after pydantic; timed with perf_counter).
        # Runs before semantic cache and upstream for both stream & non-stream.
        input_guard: InputGuard = request.app.state.input_guard
        verdict = None
        if input_guard.enabled:
            guard_started = time.perf_counter()
            verdict = input_guard.check(body.messages)
            guard_latency.record(time.perf_counter() - guard_started, {"guard": "input"})
        if verdict is not None:
            guard_blocked_total.add(1, {"guard": "input", "category": verdict.category})
            _log.warning(
                "input guard blocked request %s: category=%s rule=%s snippet=%r",
                request_id,
                verdict.category,
                verdict.rule_id,
                verdict.snippet,
            )
            return await finish(
                400,
                blocked_payload(verdict),
                {},
                extra_failures=[
                    {"guard": "input", "category": verdict.category, "rule_id": verdict.rule_id}
                ],
            )

        # Semantic cache lookup (W7): isolated by tenant + model; fail-open on Redis error.
        sem_cache: SemanticCache | None = getattr(request.app.state, "semantic_cache", None)
        cache_model = body.model or settings.llm_primary_model or "default"
        cache_decision: CacheDecision | None = None
        cache_headers: dict[str, str] = {}
        if sem_cache is not None:
            cache_decision = await sem_cache.lookup(
                tenant=tenant,
                model=cache_model,
                messages=body.messages,
                temperature=body.temperature,
                bypass_header=request.headers.get(CACHE_BYPASS_HEADER),
            )
            cache_headers[CACHE_STATUS_HEADER] = cache_decision.status
            if cache_decision.status == "HIT" and cache_decision.response is not None:
                if cache_decision.similarity is not None:
                    cache_headers[CACHE_SIMILARITY_HEADER] = f"{cache_decision.similarity:.4f}"
                cache_headers["x-secguard-upstream"] = "semantic_cache"
                # Upstream consumed 0 tokens on a semantic cache hit.
                ctx["actual_tokens"] = 0
                zero_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                cached_model = cache_decision.response.get("model")
                if body.stream:
                    await _record_audit(
                        request,
                        status_code=200,
                        model_requested=body.model,
                        latency_ms=int((_clock() - started) * 1000),
                        usage=zero_usage,
                        upstream_candidate="semantic_cache",
                        served_model_override=cached_model,
                    )
                    return StreamingResponse(
                        replay_cached_as_sse(cache_decision.response),
                        status_code=200,
                        media_type="text/event-stream",
                        headers={
                            "x-request-id": request_id,
                            "cache-control": "no-cache",
                            "x-accel-buffering": "no",
                            **cache_headers,
                        },
                    )
                return await finish(
                    200,
                    cache_decision.response,
                    cache_headers,
                    upstream_candidate="semantic_cache",
                    served_model_override=cached_model,
                    usage_override=zero_usage,
                )

        model_router = request.app.state.model_router
        masker: OutputPIIMasker = request.app.state.output_masker

        if body.stream:
            stream_result = await model_router.route_chat_stream(body.to_upstream_payload())
            headers = {**cache_headers, **stream_result.headers}
            if stream_result.candidate:
                headers["x-secguard-upstream"] = stream_result.candidate
            if stream_result.status_code >= 400:
                return await finish(
                    stream_result.status_code,
                    stream_result.error_body or {},
                    headers,
                    stream_result,
                )

            _, prompt_chars = messages_to_cache_text(body.messages)

            async def _on_stream_complete(summary: StreamCompletionSummary) -> None:
                ctx["actual_tokens"] = summary.usage.get("total_tokens", 0)
                stream_failures = (
                    [{"guard": "output", "masked": summary.masked_hits}]
                    if summary.masked_hits
                    else None
                )
                await _record_audit(
                    request,
                    status_code=stream_result.status_code,
                    model_requested=body.model,
                    latency_ms=int((_clock() - started) * 1000),
                    result=stream_result,
                    usage=summary.usage,
                    extra_failures=stream_failures,
                )
                if (
                    sem_cache is not None
                    and cache_decision is not None
                    and cache_decision.status == "MISS"
                    and summary.completed
                    and summary.assembled_content
                ):
                    cached_payload = {
                        "id": summary.response_id or f"chatcmpl-{request_id[:12]}",
                        "object": "chat.completion",
                        "created": summary.created or int(time.time()),
                        "model": summary.model or stream_result.served_model or cache_model,
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": summary.assembled_content,
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": summary.usage,
                    }
                    await sem_cache.store(
                        tenant=tenant,
                        model=cache_model,
                        query_text=cache_decision.query_text,
                        query_vec=cache_decision.query_vec,
                        response=cached_payload,
                    )

            return StreamingResponse(
                stream_sse_events(
                    stream_result,
                    masker,
                    prompt_chars=prompt_chars,
                    on_complete=_on_stream_complete,
                ),
                status_code=stream_result.status_code,
                media_type="text/event-stream",
                headers={
                    "x-request-id": request_id,
                    "cache-control": "no-cache",
                    "x-accel-buffering": "no",
                    **headers,
                },
            )

        result = await model_router.route_chat(body.to_upstream_payload())
        headers = {**cache_headers, **result.headers}
        if result.candidate:
            headers["x-secguard-upstream"] = result.candidate

        # Output PII masker: applied after the router reply, before cache store
        # and audit/finish so unmasked PII is never persisted in semantic cache.
        # Never changes status codes or usage — budget settlement reads the
        # upstream's real usage and masking must not affect the bill.
        if masker.enabled and result.status_code < 400 and isinstance(result.body, dict):
            mask_started = time.perf_counter()
            mask_hits: dict[str, int] = {}
            for choice in extract_choices(result.body):
                message = choice.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content:
                    outcome = masker.mask(content)
                    if outcome.hits:
                        message["content"] = outcome.masked_text
                        for pii_type, count in outcome.hits.items():
                            pii_masked_total.add(count, {"type": pii_type})
                            mask_hits[pii_type] = mask_hits.get(pii_type, 0) + count
            guard_latency.record(time.perf_counter() - mask_started, {"guard": "output"})
            if mask_hits:
                headers["x-secguard-pii-masked"] = str(sum(mask_hits.values()))
                extra_failures = [{"guard": "output", "masked": mask_hits}]
            else:
                extra_failures = None
        else:
            extra_failures = None

        if (
            sem_cache is not None
            and cache_decision is not None
            and cache_decision.status == "MISS"
            and result.status_code == 200
            and isinstance(result.body, dict)
        ):
            await sem_cache.store(
                tenant=tenant,
                model=cache_model,
                query_text=cache_decision.query_text,
                query_vec=cache_decision.query_vec,
                response=result.body,
            )

        # Budget settle happens once in the middleware (real usage parsed from
        # the response body); failures refund via actual = 0 there.

        return await finish(result.status_code, result.body, headers, result, extra_failures)

    @app.get("/healthz", summary="Liveness + per-candidate breaker states")
    async def healthz(request: Request) -> dict[str, Any]:
        model_router = request.app.state.model_router
        masker: OutputPIIMasker = request.app.state.output_masker
        candidates = model_router.health()
        all_open = bool(candidates) and all(c["state"] == "open" for c in candidates)
        status = "ok" if candidates and not all_open else "degraded"
        return {
            "status": status,
            "mock_backend": settings.mock_backend,
            "guards": {
                "input": settings.input_guard_enabled,
                "output": settings.output_guard_enabled,
                "output_mode": masker.mode,
                "ner_active": masker.ner_active,
            },
            "candidates": candidates,
        }

    @app.get("/metrics", summary="Prometheus metrics (OTel pull exporter)")
    async def metrics() -> Response:
        return Response(
            content=generate_latest(prometheus_registry()), media_type=CONTENT_TYPE_LATEST
        )

    return app


app = create_app()
