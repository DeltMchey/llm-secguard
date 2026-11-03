"""Async audit writer: one row per /v1/chat/completions request.

Design rule: audit writing must NEVER break the request path. ``record()``
catches every exception, logs a warning and bumps ``audit_errors_total``; the
caller awaits it (a local PostgreSQL answers in low single-digit ms) — the
alternative, fire-and-forget tasks, would need explicit task bookkeeping to
avoid GC. If the database is down, localhost connects fail immediately, so an
awaited write does not stall serving.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from app.audit.models import AuditLog
from app.metrics import audit_errors_total

_log = logging.getLogger(__name__)


@dataclass(slots=True)
class AuditEntry:
    tenant: str
    request_id: str
    status_code: int
    model_requested: str | None = None
    upstream_candidate: str | None = None
    served_model: str | None = None
    fallback_used: bool = False
    failures: list[dict[str, Any]] | dict[str, Any] | None = field(default=None)
    latency_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    rate_limit_rejected: bool = False


class AuditWriter:
    """Writes AuditEntry rows; failures are swallowed (never raise)."""

    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine
        self._session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async def record(self, **kwargs: Any) -> None:
        """Record one audit row. Accepts AuditEntry fields as keyword args so
        callers (handler + middleware) can build entries inline."""
        try:
            entry = AuditEntry(**kwargs)
            row = AuditLog(**asdict(entry))
            async with self._session_factory() as session:
                session.add(row)
                await session.commit()
        except Exception:
            audit_errors_total.add(1)
            _log.exception("audit write failed (request continues unaffected)")

    async def aclose(self) -> None:
        await self._engine.dispose()


class NullAudit:
    """No-op audit when DATABASE_URL is unset (local/dev runs)."""

    async def record(self, **kwargs: Any) -> None:
        _ = kwargs

    async def aclose(self) -> None:
        return None


def build_audit(database_url: str) -> AuditWriter | None:
    if not database_url:
        return None
    return AuditWriter(create_async_engine(database_url))
