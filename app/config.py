"""Gateway settings loaded from environment variables / .env (pydantic-settings)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class UpstreamCandidate(BaseModel):
    """One upstream backend candidate (primary, backup, ...)."""

    name: str
    base_url: str
    model: str
    api_key: str = ""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary upstream (OpenAI-compatible).
    llm_primary_base_url: str = ""
    llm_primary_model: str = ""
    llm_primary_api_key: str = ""

    # Backup upstream (OpenAI-compatible).
    llm_backup_base_url: str = ""
    llm_backup_model: str = ""
    llm_backup_api_key: str = ""

    # Gateway behavior.
    llm_request_timeout_seconds: float = 30.0
    # Zero-cost default: the built-in mock provider serves requests and no
    # real API key is needed. Set false to use real upstreams.
    mock_backend: bool = True

    # Soft circuit breaker (per candidate, in-process).
    breaker_failure_threshold: int = 5
    breaker_cooldown_seconds: float = 30.0

    # Gateway self auth — reserved, not enforced in W1 (see app.main.gateway_auth).
    gateway_api_key: str = ""

    def upstream_candidates(self) -> list[UpstreamCandidate]:
        """Candidates in fallback order.

        To support more than two upstreams, append further entries here; the
        fallback path follows list order.
        """
        candidates = [
            UpstreamCandidate(
                name="primary",
                base_url=self.llm_primary_base_url.strip(),
                model=self.llm_primary_model,
                api_key=self.llm_primary_api_key,
            ),
            UpstreamCandidate(
                name="backup",
                base_url=self.llm_backup_base_url.strip(),
                model=self.llm_backup_model,
                api_key=self.llm_backup_api_key,
            ),
        ]
        # Candidates without a base URL are unusable in real mode and dropped;
        # in mock mode entries with empty base URLs are still honored.
        if self.mock_backend:
            return candidates
        return [candidate for candidate in candidates if candidate.base_url]


@lru_cache
def get_settings() -> Settings:
    return Settings()
