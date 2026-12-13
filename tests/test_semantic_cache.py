"""Redis semantic cache tests: similarity hit/miss, TTL, bypass rules, fail-open & metrics."""

from __future__ import annotations

import re

import fakeredis.aioredis as fake_aioredis
import httpx
import respx
from redis.exceptions import ConnectionError as RedisConnectionError

from app.main import create_app
from app.middleware.rate_limit import RateLimiter
from app.middleware.semantic_cache import (
    HashingNGramEmbedder,
    SemanticCache,
    cosine_similarity,
    parse_bypass_tenants,
)
from tests.conftest import OK_BODY, PRIMARY_URL, FakeClock, make_settings


def _metric_sum(metrics_text: str, name: str) -> float:
    values = re.findall(rf"^{name}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)$", metrics_text, re.MULTILINE)
    return sum(float(v) for v in values)


class _BrokenRedis:
    async def hgetall(self, _key: str) -> dict:
        raise RedisConnectionError("redis unreachable")

    async def hset(self, _key: str, _field: str, _value: str) -> int:
        raise RedisConnectionError("redis unreachable")

    async def expire(self, _key: str, _ttl: int) -> bool:
        raise RedisConnectionError("redis unreachable")

    async def hlen(self, _key: str) -> int:
        raise RedisConnectionError("redis unreachable")

    async def hdel(self, _key: str, *_fields: str) -> int:
        raise RedisConnectionError("redis unreachable")


# --- Embedder unit tests -----------------------------------------------------


def test_hashing_embedder_paraphrase_vs_unrelated_similarity() -> None:
    embedder = HashingNGramEmbedder(dim=256)

    v_cn1 = embedder.embed("user:什么是 OWASP LLM Top 10？")
    v_cn2 = embedder.embed("user:请简要介绍一下 OWASP LLM Top 10")
    v_unrelated = embedder.embed("user:如何优化 PostgreSQL 索引与连接池配置？")

    assert cosine_similarity(v_cn1, v_cn2) >= 0.85
    assert cosine_similarity(v_cn1, v_unrelated) < 0.40

    v_en1 = embedder.embed("user:How does circuit breaker work in LLM gateway?")
    v_en2 = embedder.embed("user:Please explain how circuit breakers work in an LLM gateway")
    assert cosine_similarity(v_en1, v_en2) >= 0.85


# --- SemanticCache core behavior (fakeredis) ---------------------------------


@respx.mock
async def test_semantic_cache_exact_and_paraphrase_hit_zero_upstream_calls() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    limiter = RateLimiter(
        redis,
        capacity=20,
        refill_per_sec=10.0,
        token_budget=1000,
        default_max_tokens=100,
    )
    cache = SemanticCache(redis, threshold=0.85, ttl_seconds=300)
    app = create_app(
        make_settings(mock_backend=False),
        clock=FakeClock(),
        limiter=limiter,
        semantic_cache=cache,
    )

    body = {
        **OK_BODY,
        "usage": {"prompt_tokens": 15, "completion_tokens": 25, "total_tokens": 40},
    }
    primary = respx.post(PRIMARY_URL).respond(200, json=body)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            before_metrics = (await client.get("/metrics")).text
            req_before = _metric_sum(before_metrics, "llm_gateway_cache_requests_total")
            hit_before = _metric_sum(before_metrics, "llm_gateway_cache_hits_total")

            # 1st request: MISS -> calls upstream
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-a"},
                json={
                    "model": "primary-model",
                    "messages": [{"role": "user", "content": "什么是 OWASP LLM Top 10？"}],
                },
            )
            # 2nd request: Chinese paraphrase -> HIT (0 upstream calls)
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-a"},
                json={
                    "model": "primary-model",
                    "messages": [{"role": "user", "content": "请简要介绍一下 OWASP LLM Top 10"}],
                },
            )
            # 3rd request: unrelated query -> MISS
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-a"},
                json={
                    "model": "primary-model",
                    "messages": [{"role": "user", "content": "如何配置 PostgreSQL 异步连接池？"}],
                },
            )

            after_metrics = (await client.get("/metrics")).text
            req_after = _metric_sum(after_metrics, "llm_gateway_cache_requests_total")
            hit_after = _metric_sum(after_metrics, "llm_gateway_cache_hits_total")

    assert r1.status_code == 200 and r1.headers["x-secguard-cache"] == "MISS"
    assert r2.status_code == 200 and r2.headers["x-secguard-cache"] == "HIT"
    assert r2.headers["x-secguard-upstream"] == "semantic_cache"
    assert r2.json() == body
    assert r3.status_code == 200 and r3.headers["x-secguard-cache"] == "MISS"
    assert primary.call_count == 2  # r2 never hit upstream

    # Prometheus counters incremented accurately: 3 cacheable lookups, 1 hit.
    assert req_after - req_before == 3
    assert hit_after - hit_before == 1

    # Rate limiter budget: only 2 misses charged (40 + 40 = 80), HIT charged 0.
    used = int(await redis.get("secguard:budget:tenant-a"))
    assert used == 80
    await redis.aclose()


@respx.mock
async def test_semantic_cache_tenant_and_model_isolation() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    cache = SemanticCache(redis, threshold=0.85, ttl_seconds=300)
    app = create_app(make_settings(mock_backend=False), clock=FakeClock(), semantic_cache=cache)
    primary = respx.post(PRIMARY_URL).respond(200, json=OK_BODY)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-1"},
                json={"model": "model-a", "messages": [{"role": "user", "content": "explain K3s"}]},
            )
            # Different tenant -> MUST MISS
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-2"},
                json={"model": "model-a", "messages": [{"role": "user", "content": "explain K3s"}]},
            )
            # Same tenant, different model -> MUST MISS
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "tenant-1"},
                json={"model": "model-b", "messages": [{"role": "user", "content": "explain K3s"}]},
            )

    assert r1.headers["x-secguard-cache"] == "MISS"
    assert r2.headers["x-secguard-cache"] == "MISS"
    assert r3.headers["x-secguard-cache"] == "MISS"
    assert primary.call_count == 3
    await redis.aclose()


async def test_semantic_cache_ttl_expiration() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    clock = FakeClock()
    cache = SemanticCache(redis, threshold=0.85, ttl_seconds=60, clock=clock)
    msgs = [{"role": "user", "content": "What is Falco modern eBPF?"}]

    d1 = await cache.lookup(tenant="t1", model="m1", messages=msgs)
    assert d1.status == "MISS"
    await cache.store(
        tenant="t1",
        model="m1",
        query_text=d1.query_text,
        query_vec=d1.query_vec,
        response=OK_BODY,
    )

    clock.advance(30)
    d2 = await cache.lookup(tenant="t1", model="m1", messages=msgs)
    assert d2.status == "HIT"

    clock.advance(35)  # total 65s > 60s TTL
    d3 = await cache.lookup(tenant="t1", model="m1", messages=msgs)
    assert d3.status == "MISS"
    await redis.aclose()


async def test_semantic_cache_evicts_oldest_beyond_max_entries() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    clock = FakeClock()
    cache = SemanticCache(redis, threshold=0.90, ttl_seconds=300, max_entries=2, clock=clock)

    for topic in ("Kubernetes NetworkPolicy", "PostgreSQL Alembic migration", "Prometheus SLO"):
        msgs = [{"role": "user", "content": topic}]
        d = await cache.lookup(tenant="t1", model="m1", messages=msgs)
        await cache.store(
            tenant="t1",
            model="m1",
            query_text=d.query_text,
            query_vec=d.query_vec,
            response=OK_BODY,
        )
        clock.advance(1.0)

    # First entry ("Kubernetes NetworkPolicy") must have been evicted.
    d_oldest = await cache.lookup(
        tenant="t1",
        model="m1",
        messages=[{"role": "user", "content": "Kubernetes NetworkPolicy"}],
    )
    d_newest = await cache.lookup(
        tenant="t1",
        model="m1",
        messages=[{"role": "user", "content": "Prometheus SLO"}],
    )
    assert d_oldest.status == "MISS"
    assert d_newest.status == "HIT"
    await redis.aclose()


# --- Bypass rules ------------------------------------------------------------


@respx.mock
async def test_semantic_cache_bypass_rules() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    cache = SemanticCache(
        redis,
        threshold=0.85,
        ttl_seconds=300,
        max_chars=50,
        max_temperature=0.3,
        bypass_tenants=parse_bypass_tenants("clinical-vip,secret-ops"),
    )
    app = create_app(make_settings(mock_backend=False), clock=FakeClock(), semantic_cache=cache)
    primary = respx.post(PRIMARY_URL).respond(200, json=OK_BODY)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            # 1. Sensitive tenant -> BYPASS
            r_tenant = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "clinical-vip"},
                json={"messages": [{"role": "user", "content": "short query"}]},
            )
            # 2. Long context (> 50 chars) -> BYPASS
            r_long = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "normal"},
                json={"messages": [{"role": "user", "content": "x" * 60}]},
            )
            # 3. High temperature (> 0.3) -> BYPASS
            r_temp = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "normal"},
                json={
                    "temperature": 0.8,
                    "messages": [{"role": "user", "content": "creative story"}],
                },
            )
            # 4. Explicit bypass header -> BYPASS
            r_hdr = await client.post(
                "/v1/chat/completions",
                headers={"x-tenant-id": "normal", "x-secguard-cache-bypass": "true"},
                json={"messages": [{"role": "user", "content": "short query"}]},
            )

    assert r_tenant.headers["x-secguard-cache"] == "BYPASS"
    assert r_long.headers["x-secguard-cache"] == "BYPASS"
    assert r_temp.headers["x-secguard-cache"] == "BYPASS"
    assert r_hdr.headers["x-secguard-cache"] == "BYPASS"
    assert primary.call_count == 4
    await redis.aclose()


# --- Redis error fail-open & PII safety --------------------------------------


@respx.mock
async def test_semantic_cache_redis_error_fails_open() -> None:
    cache = SemanticCache(_BrokenRedis(), threshold=0.85, ttl_seconds=300)
    app = create_app(make_settings(mock_backend=False), clock=FakeClock(), semantic_cache=cache)
    respx.post(PRIMARY_URL).respond(200, json=OK_BODY)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            before = _metric_sum(
                (await client.get("/metrics")).text, "llm_gateway_redis_errors_total"
            )
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "fail open test"}]},
            )
            after = _metric_sum(
                (await client.get("/metrics")).text, "llm_gateway_redis_errors_total"
            )

    assert resp.status_code == 200
    assert resp.json() == OK_BODY
    assert resp.headers["x-secguard-cache"] == "MISS"
    assert after - before >= 1


@respx.mock
async def test_semantic_cache_stores_post_masked_response_only() -> None:
    redis = fake_aioredis.FakeRedis(decode_responses=True)
    cache = SemanticCache(redis, threshold=0.85, ttl_seconds=300)
    app = create_app(make_settings(mock_backend=False), clock=FakeClock(), semantic_cache=cache)

    pii_body = {
        **OK_BODY,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "身份证 11010519491231002X"},
                "finish_reason": "stop",
            }
        ],
    }
    primary = respx.post(PRIMARY_URL).respond(200, json=pii_body)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "query pii safety"}]},
            )
            r2 = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "query pii safety"}]},
            )

    assert primary.call_count == 1
    assert r1.headers["x-secguard-cache"] == "MISS"
    assert r2.headers["x-secguard-cache"] == "HIT"
    assert "11010519491231002X" not in r1.text
    assert "11010519491231002X" not in r2.text
    assert "CNID-****" in r2.json()["choices"][0]["message"]["content"]
    await redis.aclose()
