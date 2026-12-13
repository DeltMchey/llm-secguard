"""Centralized OpenTelemetry -> Prometheus metrics.

Single source of truth for every metric name; middleware, router and audit
modules import instruments from here (this module imports nothing from the
app, so there are no import cycles).

Wiring: an OTel SDK ``MeterProvider`` with a pull-based
``PrometheusMetricReader`` writing into a dedicated ``prometheus_client``
``CollectorRegistry``. ``/metrics`` (mounted in app.main) scrapes that
registry; no background exporter, no extra port.

Naming: instruments use OTel dotted names (``llm.gateway.*``); the exporter
lowercases, replaces dots with underscores and appends the declared unit, so
the Prometheus-exposed names are exactly the spec names, e.g.
``llm.gateway.request_latency`` (unit ``s``) -> ``llm_gateway_request_latency_seconds``.

Counters are primed with a single unlabeled ``add(0)`` at import so the
series exist at zero on /metrics (e.g. cache counters stay 0 until the W7
semantic cache lands, and no-fallback runs still expose the counter).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from opentelemetry.exporter.prometheus import PrometheusMetricReader
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
from prometheus_client import CollectorRegistry

# Latency buckets tuned for an LLM gateway: sub-10ms local mock path up to
# multi-second real upstream calls.
LATENCY_BOUNDARIES_S = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)

_registry = CollectorRegistry()
_reader = PrometheusMetricReader(
    scope_info_enabled=False, disable_target_info=True, registry=_registry
)
_provider = MeterProvider(
    metric_readers=[_reader],
    views=[
        View(
            instrument_name="llm.gateway.request_latency",
            aggregation=ExplicitBucketHistogramAggregation(boundaries=LATENCY_BOUNDARIES_S),
        ),
        View(
            instrument_name="llm.gateway.upstream_latency",
            aggregation=ExplicitBucketHistogramAggregation(boundaries=LATENCY_BOUNDARIES_S),
        ),
        # Guard latency: sub-millisecond buckets for regex path plus upper
        # buckets up to 500ms for optional Presidio NER path (W9).
        View(
            instrument_name="llm.gateway.guard_latency",
            aggregation=ExplicitBucketHistogramAggregation(
                boundaries=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5)
            ),
        ),
    ],
)
_meter = _provider.get_meter("llm_secguard")

# --- Instruments (Prometheus-exposed names in the comments) -------------------

# llm_gateway_request_latency_seconds{route,status}
request_latency = _meter.create_histogram(
    "llm.gateway.request_latency", unit="s", description="End-to-end request latency"
)
# llm_gateway_upstream_latency_seconds{candidate}
upstream_latency = _meter.create_histogram(
    "llm.gateway.upstream_latency", unit="s", description="Per-upstream-call latency"
)
# llm_gateway_fallback_total{from_candidate,reason}
fallback_total = _meter.create_counter(
    "llm.gateway.fallback",
    description="Upstream attempts that failed and fell through to the next candidate",
)
# llm_gateway_rate_limit_rejected_total{reason}
rate_limit_rejected_total = _meter.create_counter(
    "llm.gateway.rate_limit_rejected", description="Requests rejected by the rate limiter"
)
# llm_gateway_cache_hits_total / llm_gateway_cache_requests_total
# W7 semantic cache placeholder: series exist at 0 until the cache lands.
cache_hits_total = _meter.create_counter("llm.gateway.cache_hits", description="Cache hits")
cache_requests_total = _meter.create_counter(
    "llm.gateway.cache_requests", description="Cache lookups"
)
# llm_gateway_audit_errors_total (task-6 counter `audit_write_errors_total`)
audit_errors_total = _meter.create_counter(
    "llm.gateway.audit_errors", description="Audit log writes that failed"
)
# llm_gateway_redis_errors_total
redis_errors_total = _meter.create_counter(
    "llm.gateway.redis_errors", description="Redis operations that failed (fail-open)"
)
# llm_gateway_guard_blocked_total{guard,category}
guard_blocked_total = _meter.create_counter(
    "llm.gateway.guard_blocked", description="Requests rejected by a guard (input/output)"
)
# llm_gateway_guard_latency_seconds{guard} — regex-scan latency per guard
guard_latency = _meter.create_histogram(
    "llm.gateway.guard_latency", unit="s", description="Guard evaluation latency"
)
# llm_gateway_pii_masked_total{type}
pii_masked_total = _meter.create_counter(
    "llm.gateway.pii_masked", description="PII occurrences masked in responses"
)

for _counter in (
    fallback_total,
    rate_limit_rejected_total,
    cache_hits_total,
    cache_requests_total,
    audit_errors_total,
    redis_errors_total,
    guard_blocked_total,
    pii_masked_total,
):
    _counter.add(0)  # prime unlabeled zero series so /metrics shows them

# --- Optional breaker-state gauge ---------------------------------------------

_breaker_snapshot: Callable[[], list[dict[str, Any]]] | None = None

_BREAKER_STATE_VALUE = {"closed": 0, "half_open": 1, "open": 2}


def register_breaker_snapshot(fn: Callable[[], list[dict[str, Any]]]) -> None:
    """Give the gauge a live source (app.main wires it to the model router)."""
    global _breaker_snapshot
    _breaker_snapshot = fn


def _breaker_observations(_options: Any) -> Iterable[Observation]:
    if _breaker_snapshot is None:
        return []
    return [
        Observation(_BREAKER_STATE_VALUE.get(c["state"], -1), {"candidate": c["name"]})
        for c in _breaker_snapshot()
    ]


# llm_gateway_breaker_state{candidate}  0=closed 1=half_open 2=open
_meter.create_observable_gauge(
    "llm.gateway.breaker_state",
    callbacks=[_breaker_observations],
    description="Circuit breaker state per candidate",
)


def prometheus_registry() -> CollectorRegistry:
    """Registry to scrape at /metrics."""
    return _registry
