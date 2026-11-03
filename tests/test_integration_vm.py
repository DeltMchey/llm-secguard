"""VM integration tests: real Redis, real PostgreSQL, full stack.

Skipped automatically on hosts where the backing services are unreachable, so
the same suite runs green on the dev laptop (all skipped) and on the VM (all
executed). Requires ``alembic upgrade head`` to have created ``audit_logs``.
"""

from __future__ import annotations

import asyncio
import os
import re
import uuid

import httpx
import pytest
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.audit.models import AuditLog
from app.audit.service import AuditWriter
from app.config import Settings
from app.main import create_app
from app.middleware.rate_limit import RateLimiter

_settings = Settings()
REDIS_URL = _settings.redis_url or os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
DATABASE_URL = _settings.database_url or os.getenv("DATABASE_URL", "")

CHAT = {"messages": [{"role": "user", "content": "integration ping"}]}


@pytest.fixture
async def real_redis():
    client = aioredis.from_url(REDIS_URL, decode_responses=True, socket_timeout=2)
    try:
        await client.ping()
    except Exception:
        await client.aclose()
        pytest.skip(f"Redis unreachable at {REDIS_URL}")
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
async def pg_engine() -> AsyncEngine:
    if not DATABASE_URL:
        pytest.skip("DATABASE_URL not set")
    engine = create_async_engine(DATABASE_URL)
    try:
        async with engine.connect() as conn:
            await conn.exec_driver_sql("SELECT 1")
    except Exception:
        await engine.dispose()
        pytest.skip("PostgreSQL unreachable")
    try:
        yield engine
    finally:
        await engine.dispose()


async def find_audit_row(engine: AsyncEngine, request_id: str) -> AuditLog | None:
    """Poll briefly: the audit writer commits before the response returns, so
    the row is normally there on the first read. ORM entity loading requires a
    Session — a plain Connection would return core rows (first column = id)."""
    factory = async_sessionmaker(engine, expire_on_commit=False)
    for _ in range(20):
        async with factory() as session:
            stmt = select(AuditLog).where(AuditLog.request_id == request_id)
            result = await session.execute(stmt)
            row = result.scalars().first()
        if row is not None:
            return row
        await asyncio.sleep(0.1)
    return None


def vm_settings(**overrides) -> Settings:
    """Settings bound to the real services; mock backend keeps the run free."""
    return Settings(
        mock_backend=True,
        redis_url=REDIS_URL,
        database_url=DATABASE_URL,
        **overrides,
    )


# --- Real Redis: concurrency race ------------------------------------------------


async def test_real_redis_budget_race_never_oversubscribes(real_redis):
    tenant = f"race-{uuid.uuid4().hex[:12]}"
    limiter = RateLimiter(
        real_redis,
        capacity=100,
        refill_per_sec=1000,
        token_budget=20,
        default_max_tokens=1,
        key_prefix=f"secguard-test:{tenant}",
    )

    results = await asyncio.gather(*(limiter.reserve_budget(tenant, 1) for _ in range(100)))

    allowed = [r for r in results if r.allowed]
    assert len(allowed) == 20, f"expected exactly 20 admissions, got {len(allowed)}"
    assert all(not r.allowed for r in results if not r.allowed)


# --- Real PostgreSQL: audit write + readback ---------------------------------------


async def test_real_postgres_audit_write_and_readback(pg_engine):
    writer = AuditWriter(pg_engine)
    request_id = str(uuid.uuid4())
    await writer.record(
        tenant="integration-tenant",
        request_id=request_id,
        model_requested="requested-model",
        upstream_candidate="primary",
        served_model="served-model",
        status_code=200,
        fallback_used=False,
        failures=None,
        latency_ms=42,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
        rate_limit_rejected=False,
    )

    log = await find_audit_row(pg_engine, request_id)

    assert log is not None, "audit row not found after write"
    assert log.tenant == "integration-tenant"
    assert log.status_code == 200
    assert log.total_tokens == 15
    assert log.rate_limit_rejected is False
    assert log.created_at is not None


# --- Full stack: request -> 200 + audit row + metrics ------------------------------


async def test_full_stack_request_audited_and_measured(real_redis, pg_engine):
    tenant = f"stack-{uuid.uuid4().hex[:12]}"
    request_id = str(uuid.uuid4())
    app = create_app(vm_settings())

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway.test") as client:
            response = await client.post(
                "/v1/chat/completions",
                json=CHAT,
                headers={"x-tenant-id": tenant, "x-request-id": request_id},
            )
            metrics = (await client.get("/metrics")).text

    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "primary"
    assert "x-ratelimit-remaining" in response.headers
    assert "llm_gateway_request_latency_seconds_count" in metrics

    row = await find_audit_row(pg_engine, request_id)

    assert row is not None, "full-stack request did not produce an audit row"
    assert row.tenant == tenant
    assert row.status_code == 200
    assert row.served_model is not None
    assert (row.total_tokens or 0) > 0
    assert row.rate_limit_rejected is False
    assert re.search(r'llm_gateway_breaker_state\{candidate="primary"\}', metrics)
