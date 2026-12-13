"""Shared fixtures: a running gateway app plus a controllable breaker clock.

All upstream traffic in tests is intercepted by respx (see test_fallback.py);
nothing ever touches the real network.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import SimpleNamespace

import httpx
import pytest

from app.config import Settings
from app.main import create_app

PRIMARY_URL = "http://primary.test/v1/chat/completions"
BACKUP_URL = "http://backup.test/v1/chat/completions"

OK_BODY = {
    "id": "chatcmpl-ok",
    "object": "chat.completion",
    "model": "test-model",
    "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}

CHAT_PAYLOAD = {"model": "whatever", "messages": [{"role": "user", "content": "ping"}]}


class FakeClock:
    """Deterministic drop-in replacement for time.monotonic in breakers."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def make_settings(**overrides) -> Settings:
    data = {
        "llm_primary_base_url": "http://primary.test/v1",
        "llm_primary_model": "primary-model",
        "llm_primary_api_key": "test-key-primary",
        "llm_backup_base_url": "http://backup.test/v1",
        "llm_backup_model": "backup-model",
        "llm_backup_api_key": "test-key-backup",
        "llm_request_timeout_seconds": 2.0,
        "mock_backend": False,
        "gateway_api_key": "",
        "breaker_failure_threshold": 3,
        "breaker_cooldown_seconds": 30.0,
        # Pin to empty explicitly: Settings would otherwise fall back to the
        # process env / .env file, and unit tests must never reach the real
        # Redis/PostgreSQL just because the dev environment defines them
        # (see tests/test_settings_isolation.py).
        "redis_url": "",
        "database_url": "",
        "output_guard_mode": "regex",
    }
    data.update(overrides)
    return Settings(**data)


@pytest.fixture
async def gateway() -> SimpleNamespace:
    """A started gateway with real HTTP backends (respx intercepts upstreams)."""
    settings = make_settings()
    clock = FakeClock()
    app = create_app(settings, clock=clock)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            yield SimpleNamespace(client=client, app=app, clock=clock, settings=settings)


def sequenced(*outcomes) -> Callable[[httpx.Request], Awaitable[httpx.Response]]:
    """respx side_effect handler returning/raising outcomes in call order."""
    outcomes_iter = iter(outcomes)

    def handler(request: httpx.Request) -> httpx.Response:
        outcome = next(outcomes_iter)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return handler
