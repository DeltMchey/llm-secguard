"""Per-tenant rate limiting: Redis Lua token bucket + token budget hard gate.

Two gates, both executed atomically inside Redis' single-threaded script
engine (EVAL), so concurrent requests can never double-spend or slip through:

1. Token bucket — capacity ``RATE_LIMIT_CAPACITY`` refilled at
   ``RATE_LIMIT_REFILL_PER_SEC``; classic smooth rate limiting.
2. Token budget — per-tenant LLM token quota with a two-phase
   ``reserve -> settle`` protocol. On admission an estimate
   (prompt_chars/4 + max_tokens) is atomically reserved; after the upstream
   answers with real ``usage`` the reservation is settled (refund the
   over-estimate, consume the shortfall). A shortfall that pushes usage past
   the budget is recorded as debt: the tenant is rejected until reset.

Clock injection: the Lua scripts receive ``now`` (milliseconds) as ARGV from
the caller instead of using Redis ``TIME``. This keeps the scripts
deterministic under tests and makes multi-instance clock skew explicit.

Availability trade-off (deliberate): when Redis is unreachable the middleware
FAILS OPEN — requests are admitted and a warning is logged plus a
``llm_gateway_redis_errors_total`` counter increments. A gateway whose limiter
outage turns every request into a 500 protects nothing; the budget gate is a
cost guard, and availability beats hard enforcement for the serving path. The
counter keeps the failure visible on /metrics.

The middleware is pure ASGI (not BaseHTTPMiddleware): it must buffer the
request body to estimate prompt size, and body re-serving across
BaseHTTPMiddleware boundaries is a known hazard. Streaming (W7+) will need the
estimate path revisited — see TODO.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from redis.exceptions import RedisError

from app.metrics import rate_limit_rejected_total, redis_errors_total, request_latency

_log = logging.getLogger(__name__)

RATE_LIMITED_PATH = "/v1/chat/completions"
DEFAULT_TENANT = "default"
TENANT_HEADER = "x-tenant-id"
REQUEST_ID_HEADER = "x-request-id"
MAX_REQUEST_ID_LEN = 64

NowMs = Callable[[], int]

# --- Lua scripts (now is ARGV-injected so tests can freeze time) --------------

# KEYS[1]: bucket hash  ARGV: capacity, refill_per_sec, now_ms, cost
# Returns {allowed(0/1), floor(tokens_left), retry_after_seconds(-1 if allowed)}
TOKEN_BUCKET_LUA = """\
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if not tokens or not ts then
  tokens = capacity
  ts = now
end
if now > ts then
  tokens = math.min(capacity, tokens + (now - ts) / 1000.0 * refill)
end
local allowed = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, math.ceil(capacity / refill) + 60)
if allowed == 1 then
  return {1, math.floor(tokens), -1}
end
return {0, math.floor(tokens), math.ceil((cost - tokens) / refill)}
"""

# KEYS[1]: budget counter  ARGV: total_budget, estimate
# Returns {allowed(0/1), used_after, remaining}
BUDGET_RESERVE_LUA = """\
local key = KEYS[1]
local budget = tonumber(ARGV[1])
local estimate = tonumber(ARGV[2])
local used = tonumber(redis.call('GET', key) or '0')
if used + estimate > budget then
  return {0, used, budget - used}
end
used = redis.call('INCRBY', key, estimate)
return {1, used, budget - used}
"""

# KEYS[1]: budget counter  ARGV: reserved, actual
# Refund over-estimates (floor at 0), consume shortfalls without cap — usage
# beyond the budget becomes debt and later reserves are rejected by the
# reserve script's `used + estimate > budget` check.
# Returns used_after.
BUDGET_SETTLE_LUA = """\
local key = KEYS[1]
local reserved = tonumber(ARGV[1])
local actual = tonumber(ARGV[2])
local used = tonumber(redis.call('GET', key) or '0')
used = used + (actual - reserved)
if used < 0 then
  used = 0
end
redis.call('SET', key, used)
return used
"""


@dataclass(slots=True)
class GateDecision:
    allowed: bool
    remaining: int
    retry_after_seconds: int | None = None


def estimate_tokens(payload: dict[str, Any], default_max_tokens: int) -> int:
    """Rough admission estimate: prompt chars/4 + max_tokens (or default).

    Deliberately coarse: the budget gate trues it up at settle time with the
    upstream's real usage, so under-estimation only shifts cost into debt.
    """
    messages = payload.get("messages") or []
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    max_tokens = payload.get("max_tokens") or default_max_tokens
    return prompt_chars // 4 + int(max_tokens)


class RateLimiter:
    """Redis-backed limiter. Raises RedisError/OSError on Redis failures so the
    caller owns the availability policy (fail-open lives in the middleware)."""

    def __init__(
        self,
        client: Any,
        *,
        capacity: int,
        refill_per_sec: float,
        token_budget: int,
        default_max_tokens: int,
        clock_ms: NowMs | None = None,
        key_prefix: str = "secguard",
    ) -> None:
        self._client = client
        self._capacity = capacity
        self._refill = refill_per_sec
        self._budget = token_budget
        self._default_max_tokens = default_max_tokens
        self._clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._prefix = key_prefix

    def _bucket_key(self, tenant: str) -> str:
        return f"{self._prefix}:bucket:{tenant}"

    def _budget_key(self, tenant: str) -> str:
        return f"{self._prefix}:budget:{tenant}"

    async def check_request_rate(self, tenant: str) -> GateDecision:
        result = await self._client.eval(
            TOKEN_BUCKET_LUA,
            1,
            self._bucket_key(tenant),
            self._capacity,
            self._refill,
            self._clock_ms(),
            1,
        )
        allowed, remaining, retry_after = (int(v) for v in result)
        return GateDecision(
            allowed=bool(allowed),
            remaining=remaining,
            retry_after_seconds=retry_after if allowed == 0 else None,
        )

    async def reserve_budget(self, tenant: str, estimate: int) -> GateDecision:
        result = await self._client.eval(
            BUDGET_RESERVE_LUA,
            1,
            self._budget_key(tenant),
            self._budget,
            max(1, estimate),
        )
        allowed, used, remaining = (int(v) for v in result)
        return GateDecision(allowed=bool(allowed), remaining=remaining)

    async def settle_budget(self, tenant: str, reserved: int, actual: int) -> None:
        """Settle a reservation with real upstream usage. Never raises: budget
        accounting must not turn a successful upstream answer into a 500."""
        try:
            await self._client.eval(
                BUDGET_SETTLE_LUA, 1, self._budget_key(tenant), reserved, actual
            )
        except (RedisError, OSError):
            redis_errors_total.add(1)
            # Reservation stays unsettled; the tenant is slightly over-charged,
            # which errs on the safe side for a cost guard.
            _log.warning(
                "budget settle failed for tenant %s (reserved=%s actual=%s)",
                tenant,
                reserved,
                actual,
            )

    async def aclose(self) -> None:
        await self._client.aclose()


class RateLimitMiddleware:
    """Pure ASGI middleware enforcing both gates on /v1/chat/completions.

    State handed to the route handler via ``scope["state"]``:
    ``secguard_rate_ctx`` = {"tenant", "request_id", "estimate"} so the handler
    can settle the budget with real usage after the upstream answers.

    Fail-open policy: any Redis error admits the request (counter + warning).
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != RATE_LIMITED_PATH
        ):
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()

        # Buffer the body once and replay it downstream (the admission estimate
        # needs the prompt). Once the buffered request frames are drained,
        # delegate to the real ``receive`` so ASGI servers (e.g. Uvicorn on
        # spec_version 2.3) can monitor genuine client disconnects during
        # StreamingResponse without synthesizing a premature http.disconnect.
        body = bytearray()
        buffered: list[dict] = []
        disconnected = False
        while True:
            message = await receive()
            buffered.append(message)
            if message.get("type") == "http.disconnect":
                disconnected = True
                break
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break

        async def replay_receive() -> dict:
            if buffered:
                return buffered.pop(0)
            if disconnected:
                return {"type": "http.disconnect"}
            return await receive()

        app_state = scope["app"].state
        limiter = getattr(app_state, "rate_limiter", None)
        audit = getattr(app_state, "audit", None)
        settings = app_state.settings

        tenant = _header(scope, TENANT_HEADER) or DEFAULT_TENANT
        raw_request_id = _header(scope, REQUEST_ID_HEADER) or str(uuid4())
        context: dict[str, Any] = {
            "tenant": tenant,
            "request_id": raw_request_id[:MAX_REQUEST_ID_LEN],
        }

        payload = _parse_json(body)

        def elapsed_ms() -> int:
            return int((time.perf_counter() - started) * 1000)

        bucket: GateDecision | None = None
        budget: GateDecision | None = None
        estimate: int | None = None

        if limiter is not None:
            # Gate 1: token bucket.
            bucket = await _run_or_fail_open(lambda: limiter.check_request_rate(tenant))
            if bucket is not None and not bucket.allowed:
                rate_limit_rejected_total.add(1, {"reason": "rate_limit"})
                await _audit_rejection(
                    audit, context, 429, {"gate": "rate_limit", "remaining": bucket.remaining}
                )
                request_latency.record(
                    elapsed_ms() / 1000, {"route": RATE_LIMITED_PATH, "status": "429"}
                )
                await _send_429(
                    send,
                    error_type="rate_limit",
                    message="token bucket exhausted, slow down",
                    retry_after=bucket.retry_after_seconds,
                )
                return

            # Gate 2: token budget (reserve on admission; settled below once the
            # response is complete).
            estimate = estimate_tokens(payload, settings.token_estimate_default_max_tokens)
            budget = await _run_or_fail_open(lambda: limiter.reserve_budget(tenant, estimate))
            if budget is not None and not budget.allowed:
                rate_limit_rejected_total.add(1, {"reason": "budget_exhausted"})
                await _audit_rejection(
                    audit, context, 429, {"gate": "budget_exhausted", "estimate": estimate}
                )
                request_latency.record(
                    elapsed_ms() / 1000, {"route": RATE_LIMITED_PATH, "status": "429"}
                )
                await _send_429(
                    send,
                    error_type="budget_exhausted",
                    message="tenant token budget exhausted; contact the operator to reset",
                    retry_after=None,  # fixed quota in W1: no refill, no Retry-After
                    extra_headers={"x-budget-remaining": str(budget.remaining)},
                )
                return
        else:
            _log.debug("rate limiting disabled for this instance (fail-open by config)")

        # Budget is None when the reserve gate failed open: skip settle, but the
        # handler still needs tenant/request_id for the audit trail.
        context["estimate"] = estimate if (budget is not None and budget.allowed) else None
        scope.setdefault("state", {})["secguard_rate_ctx"] = context

        response_status: int | None = None
        response_is_stream = False
        response_chunks: list[bytes] = []

        async def send_wrapper(message: dict) -> None:
            nonlocal response_status, response_is_stream
            if message["type"] == "http.response.start":
                response_status = message["status"]
                headers = message.setdefault("headers", [])
                for hdr_name, hdr_val in headers:
                    if hdr_name.lower() == b"content-type" and b"text/event-stream" in hdr_val:
                        response_is_stream = True
                        break
                if bucket is not None:
                    headers.append(
                        (b"x-ratelimit-remaining", str(bucket.remaining).encode())
                    )
                    if budget is not None and budget.allowed:
                        headers.append(
                            (b"x-budget-remaining", str(budget.remaining).encode())
                        )
            elif message["type"] == "http.response.body" and not response_is_stream:
                response_chunks.append(message.get("body", b""))
            await send(message)

        try:
            await self.app(scope, replay_receive, send_wrapper)
        finally:
            # One settle point for every outcome (upstream 4xx/5xx, validation
            # 4xx, streaming completion, cache HIT=0, handler crash): a response
            # with status >= 400 refunds the whole reservation. Never on the
            # request path — settle swallows Redis errors internally.
            request_latency.record(
                elapsed_ms() / 1000,
                {"route": RATE_LIMITED_PATH, "status": str(response_status or 500)},
            )
            if budget is not None and budget.allowed and response_status is not None:
                actual = 0
                if response_status < 400:
                    if context.get("actual_tokens") is not None:
                        actual = int(context["actual_tokens"])
                    else:
                        response = _parse_json(bytearray(b"".join(response_chunks)))
                        usage = response.get("usage") or {}
                        actual = int(usage.get("total_tokens") or 0)
                await limiter.settle_budget(tenant, estimate, actual)


async def _run_or_fail_open(operation: Callable[[], Any]) -> Any | None:
    """Run a limiter operation; on Redis failure log + count and return None.

    None means "gate unavailable" -> the caller admits the request (fail-open).
    """
    try:
        return await operation()
    except (RedisError, OSError):
        redis_errors_total.add(1)
        _log.exception("rate limiter unavailable, failing open")
        return None


async def _audit_rejection(
    audit: Any, context: dict[str, Any], status: int, failures: dict[str, Any]
) -> None:
    if audit is None:
        return
    await audit.record(
        tenant=context["tenant"],
        request_id=context["request_id"],
        model_requested=None,
        upstream_candidate=None,
        served_model=None,
        status_code=status,
        fallback_used=False,
        failures=failures,
        latency_ms=0,
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        rate_limit_rejected=True,
    )


async def _send_429(
    send: Callable,
    *,
    error_type: str,
    message: str,
    retry_after: int | None,
    extra_headers: dict[str, str] | None = None,
) -> None:
    payload = json.dumps(
        {"error": {"message": message, "type": error_type, "code": "429"}}
    ).encode()
    response_headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode()),
    ]
    if retry_after is not None:
        response_headers.append((b"retry-after", str(retry_after).encode()))
    for name, value in (extra_headers or {}).items():
        response_headers.append((name.encode(), value.encode()))
    await send({"type": "http.response.start", "status": 429, "headers": response_headers})
    await send({"type": "http.response.body", "body": payload})


def _header(scope: dict, name: str) -> str | None:
    raw = name.encode()
    for key, value in scope.get("headers") or []:
        if key == raw:
            return value.decode()
    return None


def _parse_json(body: bytearray) -> dict[str, Any]:
    try:
        payload = json.loads(bytes(body))
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}
