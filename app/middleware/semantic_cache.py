"""Redis-backed semantic cache with a pure-Python lightweight bilingual embedder.

Design constraints:
- Zero heavy ML dependencies (no torch / transformers / sentence-transformers)
  to keep the container image ~225MB and fit within the 4GB VM RAM ceiling.
- Pluggable :class:`Embedder` protocol so external or ONNX embedders can be
  swapped in without changing cache lookup, isolation, or bypass logic.
- Tenant + model isolation: entries live under
  ``{prefix}:semcache:{tenant}:{model}``.
- Bypass rules (never cached, never counted as cacheable lookups):
  1. ``x-secguard-cache-bypass: true`` header
  2. Sensitive tenant in ``SEMANTIC_CACHE_BYPASS_TENANTS``
  3. Total message characters > ``SEMANTIC_CACHE_MAX_CHARS`` (default 4000)
  4. ``temperature > SEMANTIC_CACHE_MAX_TEMPERATURE`` (default 0.3)
- Fail-open on Redis errors: increments ``llm_gateway_redis_errors_total`` and
  falls through to the upstream router without failing the request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from redis.exceptions import RedisError

from app.metrics import cache_hits_total, cache_requests_total, redis_errors_total

_log = logging.getLogger(__name__)

CACHE_BYPASS_HEADER = "x-secguard-cache-bypass"
CACHE_STATUS_HEADER = "x-secguard-cache"
CACHE_SIMILARITY_HEADER = "x-secguard-cache-similarity"

Clock = Callable[[], float]

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "briefly",
        "can",
        "could",
        "describe",
        "do",
        "does",
        "explain",
        "for",
        "give",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "please",
        "summarize",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "what",
        "with",
        "would",
        "you",
    }
)

# High-frequency Chinese conversational filler phrases stripped before CJK
# n-gram extraction so paraphrases like "什么是 X？" and "请简要介绍一下 X"
# converge to the same semantic core.
_CN_FILLER_PHRASES: tuple[str, ...] = (
    "请简要介绍一下",
    "请简要介绍",
    "请简要说明一下",
    "请简要说明",
    "请简述一下",
    "请解释一下",
    "请介绍一下",
    "请说明一下",
    "帮我解释一下",
    "帮我介绍一下",
    "帮我说明一下",
    "请问什么是",
    "请问一下",
    "告诉我",
    "是什么",
    "什么是",
    "怎么样",
    "怎么",
    "如何",
    "怎样",
    "请问",
    "帮我",
    "解释",
    "介绍",
    "说明",
    "简要",
    "简述",
    "概述",
    "一下",
    "请",
)

_CN_STOPCHARS: frozenset[str] = frozenset("的了呢吗啊吧呀嘛么之与和及在是有为对")

_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


class Embedder(Protocol):
    """Pluggable text-to-dense-vector interface."""

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> list[float]: ...


def _stem_en(word: str) -> str:
    """Lightweight deterministic English suffix normalization."""
    if len(word) <= 4:
        return word
    if word.endswith("ies") and len(word) > 5:
        return word[:-3] + "y"
    if word.endswith("ing") and len(word) > 6:
        return word[:-3]
    if word.endswith("ed") and len(word) > 5:
        return word[:-2]
    if word.endswith("es") and len(word) > 5:
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    return " ".join(normalized.split())


def _extract_features(text: str, *, strip_stopwords: bool = True) -> list[tuple[str, float]]:
    """Extract weighted bilingual (EN word/3-gram + CJK 1/2-gram) features."""
    working = _normalize_text(text)
    if strip_stopwords:
        for phrase in _CN_FILLER_PHRASES:
            working = working.replace(phrase, " ")

    features: list[tuple[str, float]] = []

    for word in _ASCII_WORD_RE.findall(working):
        if strip_stopwords and word in _EN_STOPWORDS:
            continue
        stemmed = _stem_en(word)
        if strip_stopwords and stemmed in _EN_STOPWORDS:
            continue
        features.append((f"w:{stemmed}", 2.0))
        if len(stemmed) >= 4:
            padded = f"<{stemmed}>"
            for i in range(len(padded) - 2):
                features.append((f"c3:{padded[i : i + 3]}", 0.5))

    for run in _CJK_RUN_RE.findall(working):
        chars = [ch for ch in run if not (strip_stopwords and ch in _CN_STOPCHARS)]
        if not chars:
            continue
        for ch in chars:
            features.append((f"u:{ch}", 1.0))
        for i in range(len(chars) - 1):
            features.append((f"b:{chars[i]}{chars[i + 1]}", 2.0))

    return features


class HashingNGramEmbedder:
    """Pure-Python bilingual n-gram signed hashing projector (L2-normalized).

    Uses ``hashlib.blake2b`` (deterministic across processes regardless of
    ``PYTHONHASHSEED``) to project weighted EN/CN n-gram features into a fixed
    ``dim``-dimensional dense vector in sub-millisecond time.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("embedder dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, text: str) -> list[float]:
        features = _extract_features(text, strip_stopwords=True)
        if not features:
            # Fallback for ultra-short stopword-only prompts ("hello", "你好").
            features = _extract_features(text, strip_stopwords=False)
        if not features:
            normalized = _normalize_text(text)
            if normalized:
                features = [(f"raw:{normalized}", 1.0)]

        vec = [0.0] * self._dim
        for token, weight in features:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            idx = raw % self._dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            inv = 1.0 / norm
            vec = [v * inv for v in vec]
        return vec


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length L2-normalized vectors."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True))


def parse_bypass_tenants(csv_value: str) -> frozenset[str]:
    return frozenset(part.strip() for part in csv_value.split(",") if part.strip())


def messages_to_cache_text(messages: Sequence[Any]) -> tuple[str, int]:
    """Flatten chat messages into a canonical string and total character count."""
    parts: list[str] = []
    total_chars = 0
    for msg in messages:
        if isinstance(msg, dict):
            role = str(msg.get("role") or "")
            content = msg.get("content")
        else:
            role = str(getattr(msg, "role", "") or "")
            content = getattr(msg, "content", None)
        if isinstance(content, str):
            text = content
        elif content is None:
            text = ""
        else:
            text = json.dumps(content, ensure_ascii=False, sort_keys=True)
        total_chars += len(text)
        parts.append(f"{role}:{text}")
    return "\n".join(parts), total_chars


def _is_truthy_header(value: str | None) -> bool:
    if not value:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class CacheDecision:
    status: str  # "HIT" | "MISS" | "BYPASS"
    response: dict[str, Any] | None = None
    similarity: float | None = None
    bypass_reason: str | None = None
    query_vec: list[float] | None = None
    query_text: str = ""


class SemanticCache:
    """Redis-backed semantic cache with tenant/model isolation and bypass rules."""

    def __init__(
        self,
        client: Any,
        *,
        enabled: bool = True,
        threshold: float = 0.85,
        ttl_seconds: int = 300,
        max_entries: int = 200,
        max_chars: int = 4000,
        max_temperature: float = 0.3,
        bypass_tenants: frozenset[str] = frozenset(),
        embedder: Embedder | None = None,
        clock: Clock | None = None,
        key_prefix: str = "secguard",
        owns_client: bool = False,
    ) -> None:
        self._client = client
        self.enabled = enabled
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max(1, max_entries)
        self.max_chars = max_chars
        self.max_temperature = max_temperature
        self.bypass_tenants = bypass_tenants
        self.embedder: Embedder = embedder or HashingNGramEmbedder()
        self._clock = clock or time.time
        self._prefix = key_prefix
        self._owns_client = owns_client

    def _bucket_key(self, tenant: str, model: str) -> str:
        safe_model = (model or "default").strip() or "default"
        return f"{self._prefix}:semcache:{tenant}:{safe_model}"

    def check_bypass(
        self,
        *,
        tenant: str,
        total_chars: int,
        temperature: float | None,
        bypass_header: str | None,
    ) -> str | None:
        """Return a bypass reason string if this request must skip the cache."""
        if not self.enabled:
            return "disabled"
        if _is_truthy_header(bypass_header):
            return "header"
        if tenant in self.bypass_tenants:
            return "sensitive_tenant"
        if total_chars > self.max_chars:
            return "long_context"
        if temperature is not None and temperature > self.max_temperature:
            return "high_temperature"
        return None

    async def lookup(
        self,
        *,
        tenant: str,
        model: str,
        messages: Sequence[Any],
        temperature: float | None = None,
        bypass_header: str | None = None,
    ) -> CacheDecision:
        """Look up a semantically matching cached response in Redis.

        Fail-open: Redis errors increment ``llm_gateway_redis_errors_total`` and
        return a ``MISS`` decision so normal upstream routing proceeds.
        """
        query_text, total_chars = messages_to_cache_text(messages)
        bypass_reason = self.check_bypass(
            tenant=tenant,
            total_chars=total_chars,
            temperature=temperature,
            bypass_header=bypass_header,
        )
        if bypass_reason is not None:
            return CacheDecision(
                status="BYPASS",
                bypass_reason=bypass_reason,
                query_text=query_text,
            )

        cache_requests_total.add(1)
        query_vec = self.embedder.embed(query_text)
        key = self._bucket_key(tenant, model)
        now = self._clock()

        try:
            raw_entries: dict[Any, Any] = await self._client.hgetall(key)
        except (RedisError, OSError):
            redis_errors_total.add(1)
            _log.warning("semantic cache lookup failed (fail-open) for key=%s", key)
            return CacheDecision(status="MISS", query_vec=query_vec, query_text=query_text)

        best_sim = -1.0
        best_response: dict[str, Any] | None = None
        expired_fields: list[str] = []

        for field_name, raw_val in raw_entries.items():
            field_str = (
                field_name.decode("utf-8")
                if isinstance(field_name, (bytes, bytearray))
                else str(field_name)
            )
            val_str = (
                raw_val.decode("utf-8")
                if isinstance(raw_val, (bytes, bytearray))
                else str(raw_val)
            )
            try:
                entry = json.loads(val_str)
            except ValueError:
                expired_fields.append(field_str)
                continue
            expires_at = float(entry.get("expires_at") or 0.0)
            if now >= expires_at:
                expired_fields.append(field_str)
                continue
            vec = entry.get("vec")
            if not isinstance(vec, list):
                continue
            sim = cosine_similarity(query_vec, vec)
            if sim > best_sim:
                best_sim = sim
                best_response = entry.get("response")

        if expired_fields:
            try:
                await self._client.hdel(key, *expired_fields)
            except (RedisError, OSError):
                redis_errors_total.add(1)

        if best_response is not None and best_sim >= self.threshold:
            cache_hits_total.add(1)
            return CacheDecision(
                status="HIT",
                response=best_response,
                similarity=best_sim,
                query_vec=query_vec,
                query_text=query_text,
            )

        return CacheDecision(
            status="MISS",
            similarity=best_sim if best_sim >= 0.0 else None,
            query_vec=query_vec,
            query_text=query_text,
        )

    async def store(
        self,
        *,
        tenant: str,
        model: str,
        query_text: str,
        query_vec: list[float] | None,
        response: dict[str, Any],
    ) -> None:
        """Persist a post-masked 200 response into the tenant+model cache bucket."""
        if not self.enabled or not query_text:
            return
        vec = query_vec if query_vec is not None else self.embedder.embed(query_text)
        key = self._bucket_key(tenant, model)
        now = self._clock()
        entry_id = hashlib.sha256(_normalize_text(query_text).encode("utf-8")).hexdigest()[:16]
        payload = json.dumps(
            {
                "vec": vec,
                "response": response,
                "created_at": now,
                "expires_at": now + self.ttl_seconds,
            },
            ensure_ascii=False,
        )
        try:
            await self._client.hset(key, entry_id, payload)
            await self._client.expire(key, max(1, int(self.ttl_seconds)))
            current_len = await self._client.hlen(key)
            if current_len > self.max_entries:
                await self._evict_oldest(key, current_len - self.max_entries)
        except (RedisError, OSError):
            redis_errors_total.add(1)
            _log.warning("semantic cache store failed (fail-open) for key=%s", key)

    async def _evict_oldest(self, key: str, count: int) -> None:
        raw_entries: dict[Any, Any] = await self._client.hgetall(key)
        stamped: list[tuple[float, str]] = []
        for field_name, raw_val in raw_entries.items():
            field_str = (
                field_name.decode("utf-8")
                if isinstance(field_name, (bytes, bytearray))
                else str(field_name)
            )
            val_str = (
                raw_val.decode("utf-8")
                if isinstance(raw_val, (bytes, bytearray))
                else str(raw_val)
            )
            try:
                created_at = float(json.loads(val_str).get("created_at") or 0.0)
            except ValueError:
                created_at = 0.0
            stamped.append((created_at, field_str))
        stamped.sort(key=lambda item: item[0])
        to_delete = [field_str for _, field_str in stamped[:count]]
        if to_delete:
            await self._client.hdel(key, *to_delete)

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
