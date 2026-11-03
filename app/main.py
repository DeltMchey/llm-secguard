"""FastAPI application factory: routes, lifespan wiring, integrations.

W1 tasks 5-7 mounting points (all previously marked TODO):
- Redis rate limiting: pure-ASGI middleware added below, limiter built in lifespan
- PostgreSQL audit: AuditWriter built in lifespan, invoked from the handler
- Prometheus metrics: /metrics scrapes the OTel PrometheusMetricReader registry
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import redis.asyncio as aioredis
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from app.audit.service import AuditWriter, build_audit
from app.config import Settings, get_settings
from app.metrics import prometheus_registry, register_breaker_snapshot
from app.middleware.rate_limit import RateLimiter, RateLimitMiddleware
from app.router.models import build_model_router

Clock = Callable[[], float]

_log = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions request body (non-streaming MVP).

    Unknown OpenAI fields are preserved and forwarded upstream
    (``extra="allow"``); ``stream`` must stay false in this milestone.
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
        data["stream"] = False
        return data


async def gateway_auth() -> None:
    """Reserved gateway-auth dependency (NOT enforced in W1).

    Extension point: once the API-key scheme is decided, verify the caller
    against GATEWAY_API_KEY here (constant-time comparison) and reject
    with 401.
    """
    return None


def create_app(
    settings: Settings | None = None,
    clock: Clock | None = None,
    limiter: RateLimiter | None = None,
    audit: AuditWriter | None = None,
) -> FastAPI:
    """Build the gateway app.

    ``limiter``/``audit`` overrides let tests inject a fakeredis-backed
    limiter (or a custom audit double) without REDIS_URL/DATABASE_URL set;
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

        # Audit log: explicit writer (tests) or DATABASE_URL; without it a
        # no-op keeps the request path untouched.
        owned_audit = audit or build_audit(settings.database_url)
        app.state.audit = owned_audit
        if owned_audit is None:
            _log.warning("audit logging disabled: DATABASE_URL not set")

        yield

        if owned_limiter is not None:
            await owned_limiter.aclose()
        if owned_audit is not None:
            await owned_audit.aclose()
        await client.aclose()

    app = FastAPI(title="llm-secguard", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RateLimitMiddleware)

    async def _record_audit(
        request: Request,
        *,
        status_code: int,
        model_requested: str | None,
        result: Any = None,
        latency_ms: int,
        usage: dict[str, Any] | None = None,
    ) -> None:
        audit_writer: Any = request.app.state.audit
        if audit_writer is None:
            return
        ctx = getattr(request.state, "secguard_rate_ctx", None) or {}
        failures = None
        candidate = None
        served_model = None
        fallback_used = False
        if result is not None:
            candidate = result.candidate
            served_model = result.body.get("model") if isinstance(result.body, dict) else None
            fallback_used = bool(result.failures)
            failures = result.failures or None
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
        summary="OpenAI-compatible chat completions proxy (non-streaming)",
    )
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> JSONResponse:
        started = _clock()
        ctx = getattr(request.state, "secguard_rate_ctx", None) or {}
        request_id = ctx.get("request_id") or str(uuid4())

        async def finish(
            status: int, content: dict, headers: dict, result: Any = None
        ) -> JSONResponse:
            # Request latency is recorded once, in RateLimitMiddleware (it also
            # sees 429/422 outcomes that never reach this handler).
            await _record_audit(
                request,
                status_code=status,
                model_requested=body.model,
                latency_ms=int((_clock() - started) * 1000),
                result=result,
                usage=content.get("usage") if isinstance(content, dict) else None,
            )
            return JSONResponse(
                status_code=status, content=content, headers={"x-request-id": request_id, **headers}
            )

        if body.stream:
            return await finish(
                400,
                {
                    "error": {
                        "message": "streaming is not supported yet (W1 MVP)",
                        "type": "gateway_not_supported",
                    }
                },
                {},
            )

        model_router = request.app.state.model_router
        result = await model_router.route_chat(body.to_upstream_payload())
        headers = dict(result.headers)
        if result.candidate:
            headers["x-secguard-upstream"] = result.candidate

        # Budget settle happens once in the middleware (real usage parsed from
        # the response body); failures refund via actual = 0 there.

        return await finish(result.status_code, result.body, headers, result)

    @app.get("/healthz", summary="Liveness + per-candidate breaker states")
    async def healthz(request: Request) -> dict[str, Any]:
        model_router = request.app.state.model_router
        candidates = model_router.health()
        all_open = bool(candidates) and all(c["state"] == "open" for c in candidates)
        status = "ok" if candidates and not all_open else "degraded"
        return {
            "status": status,
            "mock_backend": settings.mock_backend,
            "candidates": candidates,
        }

    @app.get("/metrics", summary="Prometheus metrics (OTel pull exporter)")
    async def metrics() -> Response:
        return Response(
            content=generate_latest(prometheus_registry()), media_type=CONTENT_TYPE_LATEST
        )

    return app


app = create_app()
