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

    # Gateway client auth: Bearer key checked with a constant-time comparison.
    # Empty value fully disables auth (local/dev/CI compatibility mode).
    gateway_api_key: str = ""

    # Input guard: rule-based prompt-injection / jailbreak screening on the
    # parsed chat messages. "all" or a CSV of category names.
    input_guard_enabled: bool = True
    input_guard_categories: str = "all"

    # Output guard: PII masking on response content. Types is "all" or a CSV
    # of hkid,cn_id,credit_card,phone_cn,phone_hk,email; whitelist holds exact
    # strings that must reach the caller verbatim. Mode selects the engine:
    # "regex" (default, zero ML overhead), "ner" (Presidio NER), or "hybrid"
    # (checksum-verified regex followed by Presidio NER).
    output_guard_enabled: bool = True
    output_pii_types: str = "all"
    output_pii_whitelist: str = ""
    output_guard_mode: str = "regex"
    output_ner_entities: str = (
        "PERSON,LOCATION,EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,US_SSN,MEDICAL_LICENSE"
    )
    output_ner_score_threshold: float = 0.5
    output_ner_language: str = "en"

    # Rate limiting (Redis + Lua, per tenant). Empty redis_url disables the
    # limiter entirely (fail-open): requests are never blocked by config drift.
    redis_url: str = ""
    rate_limit_enabled: bool = True
    rate_limit_capacity: int = 20  # bucket size (requests per tenant)
    rate_limit_refill_per_sec: float = 5.0  # refill rate (requests per second)
    # Hard per-tenant LLM token budget (reserve->settle gate). W1 keeps a fixed
    # total quota with no window reset: once exhausted the tenant is rejected
    # until an operator resets the key. Windowed resets are deferred.
    token_budget_per_tenant: int = 200_000
    # max_tokens assumed for budget estimation when a request omits it.
    token_estimate_default_max_tokens: int = 256

    # PostgreSQL audit log (async SQLAlchemy). Empty database_url disables
    # audit writing; request handling is never affected by audit failures.
    database_url: str = ""

    # Semantic cache (Redis + lightweight bilingual n-gram embedder, W7).
    # Disabled automatically when redis_url is empty (unless injected in tests).
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.85
    semantic_cache_ttl_seconds: int = 300
    semantic_cache_max_entries: int = 200
    semantic_cache_max_chars: int = 4000
    semantic_cache_max_temperature: float = 0.3
    semantic_cache_bypass_tenants: str = ""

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
