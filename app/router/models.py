"""Model routing: primary/backup fallback + per-candidate soft circuit breaker.

Fallback triggers: connection errors, timeouts, upstream 5xx and 429.
Upstream 4xx (bad request, auth failure, ...) is passed through untouched —
the client made a mistake, switching upstream would not help.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings
from app.metrics import fallback_total, upstream_latency
from app.providers import MockChatBackend, OpenAICompatBackend, UpstreamBackend

Clock = Callable[[], float]


class CircuitBreaker:
    """Per-candidate soft breaker, in-process (single-instance MVP).

    closed -> (consecutive failures >= threshold) -> open
    open --cooldown elapsed--> half_open (admits one probe request)
    half_open: probe success -> closed (counters reset); probe failure -> open again
    """

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        cooldown_seconds: float = 30.0,
        clock: Clock = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._state = self.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> str:
        # Report half-open lazily: an open breaker whose cooldown has already
        # elapsed is effectively half-open even before the next allow_request().
        if self._state == self.OPEN and self._clock() - self._opened_at >= self.cooldown_seconds:
            return self.HALF_OPEN
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    def allow_request(self) -> bool:
        if self._state == self.OPEN:
            if self._clock() - self._opened_at < self.cooldown_seconds:
                return False
            self._state = self.HALF_OPEN
            self._probe_in_flight = True  # admit a single probe
            return True
        if self._state == self.HALF_OPEN:
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
        return True

    def record_success(self) -> None:
        self._state = self.CLOSED
        self._consecutive_failures = 0
        self._probe_in_flight = False

    def record_failure(self) -> None:
        self._probe_in_flight = False
        self._consecutive_failures += 1
        if self._state == self.HALF_OPEN or self._consecutive_failures >= self.failure_threshold:
            self._state = self.OPEN
            self._opened_at = self._clock()

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "consecutive_failures": self._consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "cooldown_seconds": self.cooldown_seconds,
        }


@dataclass(slots=True)
class Candidate:
    name: str
    model: str
    breaker: CircuitBreaker
    backend: UpstreamBackend


@dataclass(slots=True)
class RouteResult:
    status_code: int
    body: dict[str, Any]
    headers: dict[str, str]
    candidate: str | None  # upstream that served the request; None if all failed
    failures: list[dict[str, str]] = field(default_factory=list)


@dataclass(slots=True)
class StreamRouteResult:
    status_code: int
    headers: dict[str, str]
    candidate: str | None
    served_model: str | None = None
    lines: AsyncIterator[str] | None = None
    error_body: dict[str, Any] | None = None
    failures: list[dict[str, str]] = field(default_factory=list)
    close: Callable[[], Awaitable[None]] | None = None


class ModelRouter:
    """Tries candidates in order, honoring each candidate's circuit breaker."""

    def __init__(self, candidates: list[Candidate], clock: Clock = time.monotonic) -> None:
        self.candidates = candidates
        self._clock = clock

    def _fallback_reason(self, exc: Exception | None, status: int | None) -> str:
        if isinstance(exc, httpx.TransportError):
            return "transport_error"
        if status == 429:
            return "upstream_429"
        if status is not None and status >= 500:
            return "upstream_5xx"
        return "circuit_open"

    async def route_chat(self, payload: dict[str, Any]) -> RouteResult:
        failures: list[dict[str, str]] = []
        for candidate in self.candidates:
            if not candidate.breaker.allow_request():
                reason = self._fallback_reason(None, None)
                fallback_total.add(1, {"from_candidate": candidate.name, "reason": reason})
                failures.append(
                    {"candidate": candidate.name, "reason": "circuit open, skipped"}
                )
                continue
            try:
                started = self._clock()
                reply = await candidate.backend.chat(self._upstream_payload(candidate, payload))
                upstream_latency.record(
                    self._clock() - started, {"candidate": candidate.name}
                )
            except httpx.TransportError as exc:  # includes TimeoutException subclasses
                candidate.breaker.record_failure()
                fallback_total.add(
                    1,
                    {
                        "from_candidate": candidate.name,
                        "reason": self._fallback_reason(exc, None),
                    },
                )
                failures.append(
                    {
                        "candidate": candidate.name,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            if reply.status_code >= 500 or reply.status_code == 429:
                candidate.breaker.record_failure()
                fallback_total.add(
                    1,
                    {
                        "from_candidate": candidate.name,
                        "reason": self._fallback_reason(None, reply.status_code),
                    },
                )
                failures.append(
                    {"candidate": candidate.name, "reason": f"upstream {reply.status_code}"}
                )
                continue

            # 2xx, or a client-side 4xx/3xx that must reach the caller as-is.
            candidate.breaker.record_success()
            return RouteResult(
                status_code=reply.status_code,
                body=reply.body,
                headers=reply.headers,
                candidate=candidate.name,
                failures=failures,
            )

        return RouteResult(
            status_code=502,
            body={
                "error": {
                    "message": "all upstream candidates failed",
                    "type": "gateway_upstream_error",
                    "details": failures,
                }
            },
            headers={},
            candidate=None,
            failures=failures,
        )

    @staticmethod
    def _upstream_payload(candidate: Candidate, payload: dict[str, Any]) -> dict[str, Any]:
        # The gateway decides which model serves the request, not the caller.
        return {**payload, "model": candidate.model, "stream": False}

    @staticmethod
    def _upstream_stream_payload(candidate: Candidate, payload: dict[str, Any]) -> dict[str, Any]:
        return {**payload, "model": candidate.model, "stream": True}

    async def route_chat_stream(self, payload: dict[str, Any]) -> StreamRouteResult:
        """Establish a streaming SSE connection with primary->backup fallback.

        Fallback occurs during stream establishment (before the first valid
        upstream stream response is accepted): TransportError, 5xx and 429
        trip the candidate's breaker and fall through to the next candidate;
        4xx is passed through untouched.
        """
        failures: list[dict[str, str]] = []
        for candidate in self.candidates:
            if not candidate.breaker.allow_request():
                reason = self._fallback_reason(None, None)
                fallback_total.add(1, {"from_candidate": candidate.name, "reason": reason})
                failures.append(
                    {"candidate": candidate.name, "reason": "circuit open, skipped"}
                )
                continue
            try:
                started = self._clock()
                reply = await candidate.backend.chat_stream(
                    self._upstream_stream_payload(candidate, payload)
                )
                upstream_latency.record(
                    self._clock() - started, {"candidate": candidate.name}
                )
            except httpx.TransportError as exc:
                candidate.breaker.record_failure()
                fallback_total.add(
                    1,
                    {
                        "from_candidate": candidate.name,
                        "reason": self._fallback_reason(exc, None),
                    },
                )
                failures.append(
                    {
                        "candidate": candidate.name,
                        "reason": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

            if reply.status_code >= 500 or reply.status_code == 429:
                candidate.breaker.record_failure()
                fallback_total.add(
                    1,
                    {
                        "from_candidate": candidate.name,
                        "reason": self._fallback_reason(None, reply.status_code),
                    },
                )
                failures.append(
                    {"candidate": candidate.name, "reason": f"upstream {reply.status_code}"}
                )
                continue

            candidate.breaker.record_success()
            return StreamRouteResult(
                status_code=reply.status_code,
                headers=reply.headers,
                candidate=candidate.name,
                served_model=candidate.model,
                lines=reply.lines,
                error_body=reply.error_body,
                failures=failures,
                close=reply.close,
            )

        return StreamRouteResult(
            status_code=502,
            headers={},
            candidate=None,
            served_model=None,
            error_body={
                "error": {
                    "message": "all upstream candidates failed",
                    "type": "gateway_upstream_error",
                    "details": failures,
                }
            },
            failures=failures,
        )

    def health(self) -> list[dict[str, Any]]:
        return [
            {
                "name": candidate.name,
                "model": candidate.model,
                "backend": type(candidate.backend).__name__,
                **candidate.breaker.snapshot(),
            }
            for candidate in self.candidates
        ]


def build_model_router(
    settings: Settings,
    client: httpx.AsyncClient,
    clock: Clock = time.monotonic,
) -> ModelRouter:
    """Wire candidates (mock or real backends) with their breakers."""
    candidates = []
    for config in settings.upstream_candidates():
        backend: UpstreamBackend
        if settings.mock_backend:
            backend = MockChatBackend(config)
        else:
            backend = OpenAICompatBackend(config, client)
        candidates.append(
            Candidate(
                name=config.name,
                model=config.model,
                breaker=CircuitBreaker(
                    config.name,
                    failure_threshold=settings.breaker_failure_threshold,
                    cooldown_seconds=settings.breaker_cooldown_seconds,
                    clock=clock,
                ),
                backend=backend,
            )
        )
    return ModelRouter(candidates, clock=clock)
