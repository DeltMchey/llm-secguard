"""Unit-test settings must never leak into the real Redis/PostgreSQL.

make_settings() pins ``redis_url``/``database_url`` to empty so the process
environment and the developer's ``.env`` file cannot silently attach real
backends to unit tests (real Redis state accumulates across tests and breaks
auth/guard assertions with spurious 429s). These tests reproduce exactly that
leak scenario; if make_settings ever stops pinning the URLs they will fail.
"""

from __future__ import annotations

import pytest

from tests.conftest import make_settings


def test_env_urls_do_not_leak_into_unit_test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@127.0.0.1:5432/leak")

    settings = make_settings()

    assert settings.redis_url == ""
    assert settings.database_url == ""


def test_dotenv_file_does_not_leak_into_unit_test_settings() -> None:
    # No monkeypatching at all: if a developer .env in the working directory
    # defines REDIS_URL/DATABASE_URL (true on the VM), the settings built for
    # unit tests must still stay detached from real backends.
    settings = make_settings()

    assert settings.redis_url == ""
    assert settings.database_url == ""


def test_explicit_overrides_still_win_for_integration_tests() -> None:
    settings = make_settings(redis_url="redis://fixture:6379/1", database_url="postgres://fixture")

    assert settings.redis_url == "redis://fixture:6379/1"
    assert settings.database_url == "postgres://fixture"
