"""Prometheus metrics exposure: /metrics lists the spec metric names and the
request histogram counts grow with traffic (mock backend, no Redis needed)."""

from __future__ import annotations

import re

import httpx

from app.main import create_app
from tests.conftest import FakeClock, make_settings

CHAT = {"messages": [{"role": "user", "content": "ping"}]}

EXPECTED_METRIC_NAMES = (
    "llm_gateway_request_latency_seconds",  # histogram (bucket/sum/count series)
    "llm_gateway_upstream_latency_seconds",  # histogram per candidate
    "llm_gateway_fallback_total",
    "llm_gateway_rate_limit_rejected_total",
    "llm_gateway_cache_hits_total",  # W7 semantic cache placeholder, stays 0
    "llm_gateway_cache_requests_total",
    "llm_gateway_audit_errors_total",
    "llm_gateway_redis_errors_total",
    "llm_gateway_breaker_state",  # gauge per candidate
)


async def scrape(client: httpx.AsyncClient) -> str:
    response = await client.get("/metrics")
    assert response.status_code == 200
    return response.text


def count_series(metrics: str) -> float:
    values = re.findall(
        r"llm_gateway_request_latency_seconds_count(?:\{[^}]*\})?\s+([0-9.eE+]+)",
        metrics,
    )
    return sum(float(v) for v in values)


async def test_metrics_expose_spec_names_after_one_request():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            chat_response = await client.post("/v1/chat/completions", json=CHAT)
            metrics = await scrape(client)

    assert chat_response.status_code == 200
    for name in EXPECTED_METRIC_NAMES:
        assert name in metrics, f"missing metric series: {name}"
    # Cache counters exist at zero before the W7 semantic cache lands.
    assert re.search(r"llm_gateway_cache_hits_total(?:\{[^}]*\})?\s+0(?:\.0)?\n", metrics)


async def test_request_histogram_counts_increase_with_traffic():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            before = count_series(await scrape(client))
            await client.post("/v1/chat/completions", json=CHAT)
            after = count_series(await scrape(client))

    assert after == before + 1


async def test_breaker_gauge_reports_candidate_states():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            await client.post("/v1/chat/completions", json=CHAT)
            metrics = await scrape(client)

    # 0 == closed for both candidates
    gauge = re.findall(
        r'llm_gateway_breaker_state\{candidate="(\w+)"\}\s+([0-9.]+)', metrics
    )
    states = {name: float(value) for name, value in gauge}
    assert states == {"primary": 0.0, "backup": 0.0}
