"""Output PII masker: redact personal identifiers in model responses.

Pure-text core (:func:`mask`, :func:`mask_ner`) plus a settings-backed wrapper
(:class:`OutputPIIMasker`) used by the chat handler between the model-router
reply and the audit/finish step. The text functions are deliberately reusable
so W7 streaming (:class:`IncrementalPIIMasker`) can call them per chunk with
the same semantics.

Detection modes (``OUTPUT_GUARD_MODE``):

- ``regex``  (default) Zero-ML-overhead checksum-verified regex path (W2):
  - ``hkid``        HKID with mod-11 check-digit verification (-> ``HKID-****``)
  - ``cn_id``       18-digit resident ID with GB11643 check digit (-> ``CNID-****``)
  - ``credit_card`` 13-19 digits, optional space/hyphen groups, Luhn (-> ``CARD-****``)
  - ``phone_cn``    mainland mobile ``1[3-9]\\d{9}`` (-> ``PHONE-****``)
  - ``phone_hk``    8-digit HK number ``[2-9]\\d{3}[ -]?\\d{4}`` (-> ``PHONE-****``)
  - ``email``       simple RFC-ish address shape (-> ``EMAIL-****``)
- ``ner``    Pluggable Microsoft Presidio NER path (W9, optional ``.[ner]``
  extra) for unstructured entities such as ``PERSON``, ``LOCATION``,
  ``MEDICAL_LICENSE`` (-> ``NER_<ENTITY>-****``).
- ``hybrid`` Checksum-verified regex pass first (for regional IDs/phones with
  check digits), followed by Presidio NER pass (skipping already-masked
  placeholders and exact-string whitelist entries so masked tokens are never
  corrupted).

When ``ner`` or ``hybrid`` is configured without ``presidio-analyzer`` or a
matching spaCy model installed, the masker logs a warning and degrades
gracefully back to ``regex`` without crashing the gateway.

The handler masks every choice's message content, adds an
``x-secguard-pii-masked`` header when anything was masked, and appends a
``{"guard": "output", "masked": {...}}`` entry to the audit failures JSONB.
Status codes and ``usage`` are never touched: the token budget settles on the
upstream's real usage and masking must not change the bill.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings

_log = logging.getLogger(__name__)

# Masking order matters: email first (an address can embed digit runs that look
# like phone numbers), then identifier types whose boundaries keep the digit
# patterns from matching inside longer runs, digits-only last.
MASK_ORDER: tuple[str, ...] = (
    "email",
    "hkid",
    "cn_id",
    "credit_card",
    "phone_cn",
    "phone_hk",
)

MASKED_TOKENS: dict[str, str] = {
    "hkid": "HKID-****",
    "cn_id": "CNID-****",
    "credit_card": "CARD-****",
    "phone_cn": "PHONE-****",
    "phone_hk": "PHONE-****",
    "email": "EMAIL-****",
}

ALL_PII_TYPES: frozenset[str] = frozenset(MASKED_TOKENS)

VALID_GUARD_MODES: frozenset[str] = frozenset({"regex", "ner", "hybrid"})

DEFAULT_NER_ENTITIES: tuple[str, ...] = (
    "PERSON",
    "LOCATION",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "MEDICAL_LICENSE",
)

# Matches any placeholder emitted by either the regex or NER path so hybrid
# mode and repeated masking passes never corrupt already-redacted tokens.
_MASKED_PLACEHOLDER_RE = re.compile(r"(?:HKID|CNID|CARD|PHONE|EMAIL|NER_[A-Z0-9_]+)-\*{4}")

# Preferred lightweight-first spaCy model search order per language so a 4GB VM
# uses the small model when installed instead of triggering a 560MB download.
_SPACY_MODEL_CANDIDATES: dict[str, tuple[str, ...]] = {
    "en": ("en_core_web_sm", "en_core_web_md", "en_core_web_lg"),
    "zh": ("zh_core_web_sm", "zh_core_web_md", "zh_core_web_lg"),
}

# --- candidates (precompiled once at import) ----------------------------------

_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+"),
    # 1-2 letters + 6 digits + check digit, optionally parenthesised; the
    # lookarounds keep the candidate from starting/ending mid-token.
    "hkid": re.compile(
        r"(?<![A-Za-z0-9])[A-Z]{1,2}\d{6}\(?[0-9A]\)?(?![A-Za-z0-9])", re.IGNORECASE
    ),
    "cn_id": re.compile(r"\b\d{17}[\dXx]\b"),
    "credit_card": re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"),
    "phone_cn": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "phone_hk": re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}(?!\d)"),
}

# --- verification helpers (second stage before masking) ------------------------

# GB11643 weights for the 17 body digits; the remainder maps into the check
# table "10X98765432".
_CN_ID_WEIGHTS = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CN_ID_MAP = "10X98765432"


def _hkid_checksum_ok(candidate: str) -> bool:
    """Mod-11 check on the letter+digit body against the trailing check digit.

    Two letters weight 9/8; a single letter takes the implicit leading zero at
    weight 9 and sits at weight 8, digits follow 7..2. Check = (11 - sum%11)
    %11, with 10 encoded as \"A\".
    """
    body = candidate.upper().replace("(", "").replace(")", "")[:-1]
    if len(body) not in (7, 8) or not body[0].isalpha():
        return False
    padded = body if len(body) == 8 else f"0{body}"
    weights = (9, 8, 7, 6, 5, 4, 3, 2)
    total = 0
    for char, weight in zip(padded, weights, strict=True):
        value = ord(char) - 64 if char.isalpha() else int(char)
        total += value * weight
    expected = (11 - total % 11) % 11
    check_char = candidate.upper().replace("(", "").replace(")", "")[-1]
    return check_char == ("A" if expected == 10 else str(expected))


def _cn_id_checksum_ok(candidate: str) -> bool:
    """GB11643: weighted sum of the first 17 digits mod 11 maps into the
    \"10X98765432\" table; the last char must equal the mapped digit."""
    text = candidate.upper()
    if not text[:17].isdigit():
        return False
    digits = text[:17]
    total = sum(int(d) * w for d, w in zip(digits, _CN_ID_WEIGHTS, strict=True))
    return _CN_ID_MAP[total % 11] == text[17]


def _luhn_ok(candidate: str) -> bool:
    """Standard Luhn over digits-only form; 13-19 digits enforced by caller."""
    digits = [int(char) for char in candidate if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def parse_pii_types(csv_value: str) -> frozenset[str]:
    """Parse OUTPUT_PII_TYPES: \"all\" or a CSV of type names (validated)."""
    names = {part.strip() for part in csv_value.split(",") if part.strip()}
    if not names or names == {"all"}:
        return ALL_PII_TYPES
    unknown = names - ALL_PII_TYPES
    if unknown:
        raise ValueError(
            f"unknown OUTPUT_PII_TYPES entries: {sorted(unknown)}; "
            f"expected subset of {sorted(ALL_PII_TYPES)} or 'all'"
        )
    return frozenset(names)


def parse_whitelist(csv_value: str) -> tuple[str, ...]:
    """Exact strings that must never be masked."""
    return tuple(part.strip() for part in csv_value.split(",") if part.strip())


def parse_guard_mode(value: str) -> str:
    """Parse OUTPUT_GUARD_MODE: regex (default), ner, or hybrid."""
    normalized = value.strip().lower()
    if not normalized:
        return "regex"
    if normalized not in VALID_GUARD_MODES:
        raise ValueError(
            f"unknown OUTPUT_GUARD_MODE: {value!r}; expected one of {sorted(VALID_GUARD_MODES)}"
        )
    return normalized


def parse_ner_entities(csv_value: str) -> tuple[str, ...] | None:
    """Parse OUTPUT_NER_ENTITIES: \"all\" (-> None) or deduplicated entity CSV."""
    items = [part.strip().upper() for part in csv_value.split(",") if part.strip()]
    if not items or items == ["ALL"]:
        return None
    return tuple(dict.fromkeys(items))


def ner_masked_token(entity_type: str) -> str:
    """Redaction placeholder for a Presidio NER entity type."""
    return f"NER_{entity_type.strip().upper()}-****"


def ner_hit_key(entity_type: str) -> str:
    """Metric/audit hit key for a Presidio NER entity type."""
    return f"ner_{entity_type.strip().lower()}"


@dataclass(slots=True)
class MaskResult:
    masked_text: str
    hits: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.hits.values())


@dataclass(frozen=True, slots=True)
class NEREntitySpan:
    """Normalized entity span returned by a Presidio (or mock) NER analyzer."""

    entity_type: str
    start: int
    end: int
    score: float


def _select_installed_spacy_model(language: str) -> str | None:
    """Return the first installed spaCy model for ``language``, or None."""
    import spacy.util

    candidates = _SPACY_MODEL_CANDIDATES.get(
        language,
        (f"{language}_core_web_sm", f"{language}_core_web_md", f"{language}_core_web_lg"),
    )
    for model_name in candidates:
        if spacy.util.is_package(model_name):
            return model_name
    return None


class PresidioNERDetector:
    """Pluggable Presidio NER detector with lazy import and graceful fallback.

    Accepts an injected ``analyzer`` (any object exposing
    ``analyze(text=..., entities=..., language=..., score_threshold=...)`` and
    returning items with ``entity_type``, ``start``, ``end``, ``score``) so
    unit tests run deterministically without installing presidio or spaCy.
    """

    def __init__(
        self,
        *,
        entities: tuple[str, ...] | None = DEFAULT_NER_ENTITIES,
        language: str = "en",
        score_threshold: float = 0.5,
        analyzer: Any | None = None,
    ) -> None:
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError(
                f"OUTPUT_NER_SCORE_THRESHOLD must be in [0.0, 1.0], got {score_threshold}"
            )
        self.entities = entities
        self.language = language.strip().lower() or "en"
        self.score_threshold = float(score_threshold)
        self._analyzer: Any | None = analyzer
        self._available: bool = analyzer is not None
        self._unavailable_reason: str | None = None
        if analyzer is None:
            self._init_presidio()

    def _init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
        except Exception as exc:
            self._available = False
            self._unavailable_reason = f"presidio-analyzer import failed: {exc}"
            return

        try:
            model_name = _select_installed_spacy_model(self.language)
        except Exception as exc:
            self._available = False
            self._unavailable_reason = f"spacy import failed: {exc}"
            return

        if model_name is None:
            self._available = False
            self._unavailable_reason = (
                f"no installed spaCy model found for language={self.language!r}"
            )
            return

        try:
            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": self.language, "model_name": model_name}],
                }
            )
            nlp_engine = provider.create_engine()
            self._analyzer = AnalyzerEngine(
                nlp_engine=nlp_engine,
                supported_languages=[self.language],
            )
            self._available = True
        except Exception as exc:
            self._available = False
            self._unavailable_reason = f"presidio initialization failed: {exc}"

    @property
    def available(self) -> bool:
        return self._available

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    def detect(self, text: str) -> list[NEREntitySpan]:
        """Run NER detection and return threshold-filtered, bounds-checked spans."""
        if not self._available or self._analyzer is None or not text:
            return []
        try:
            raw_results = self._analyzer.analyze(
                text=text,
                entities=list(self.entities) if self.entities is not None else None,
                language=self.language,
                score_threshold=self.score_threshold,
            )
        except Exception as exc:
            _log.warning("presidio NER analyze failed; skipping NER for segment: %s", exc)
            return []

        text_len = len(text)
        spans: list[NEREntitySpan] = []
        for item in raw_results or ():
            entity_type = str(getattr(item, "entity_type", "")).strip()
            start = int(getattr(item, "start", -1))
            end = int(getattr(item, "end", -1))
            score = float(getattr(item, "score", 0.0))
            if not entity_type or score < self.score_threshold:
                continue
            if 0 <= start < end <= text_len:
                spans.append(
                    NEREntitySpan(entity_type=entity_type, start=start, end=end, score=score)
                )
        return spans


def _spans_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a < end_b and start_b < end_a


def _collect_excluded_spans(text: str, whitelist: tuple[str, ...]) -> list[tuple[int, int]]:
    """Return character ranges that NER must never overwrite (whitelist + masks)."""
    excluded: list[tuple[int, int]] = [
        (match.start(), match.end()) for match in _MASKED_PLACEHOLDER_RE.finditer(text)
    ]
    for item in whitelist:
        if not item:
            continue
        pos = 0
        while True:
            idx = text.find(item, pos)
            if idx == -1:
                break
            excluded.append((idx, idx + len(item)))
            pos = idx + len(item)
    return excluded


def _select_non_overlapping(
    spans: list[NEREntitySpan], excluded: list[tuple[int, int]]
) -> list[NEREntitySpan]:
    """Filter excluded spans and greedily resolve overlaps (highest score first)."""
    candidates = [
        span
        for span in spans
        if not any(_spans_overlap(span.start, span.end, ex_s, ex_e) for ex_s, ex_e in excluded)
    ]
    candidates.sort(key=lambda s: (-s.score, -(s.end - s.start), s.start))
    chosen: list[NEREntitySpan] = []
    for span in candidates:
        if any(_spans_overlap(span.start, span.end, c.start, c.end) for c in chosen):
            continue
        chosen.append(span)
    chosen.sort(key=lambda s: s.start)
    return chosen


def mask_ner(
    text: str,
    *,
    detector: PresidioNERDetector,
    whitelist: tuple[str, ...] = (),
) -> MaskResult:
    """Mask NER-detected entities while honoring whitelist and existing placeholders."""
    if not text or not detector.available:
        return MaskResult(masked_text=text, hits={})
    raw_spans = detector.detect(text)
    if not raw_spans:
        return MaskResult(masked_text=text, hits={})

    excluded = _collect_excluded_spans(text, whitelist)
    selected = _select_non_overlapping(raw_spans, excluded)
    if not selected:
        return MaskResult(masked_text=text, hits={})

    hits: dict[str, int] = {}
    masked = text
    for span in reversed(selected):
        token = ner_masked_token(span.entity_type)
        masked = f"{masked[:span.start]}{token}{masked[span.end:]}"
        key = ner_hit_key(span.entity_type)
        hits[key] = hits.get(key, 0) + 1
    return MaskResult(masked_text=masked, hits=hits)


def _mask_single_type(text: str, pii_type: str, hits: dict[str, int]) -> str:
    pattern = _PATTERNS[pii_type]
    counter = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal counter
        candidate = match.group(0)
        if pii_type == "hkid" and not _hkid_checksum_ok(candidate):
            return candidate
        if pii_type == "cn_id" and not _cn_id_checksum_ok(candidate):
            return candidate
        if pii_type == "credit_card" and not _luhn_ok(candidate):
            return candidate
        counter += 1
        return MASKED_TOKENS[pii_type]

    masked = pattern.sub(replace, text)
    if counter:
        hits[pii_type] = counter
    return masked


def mask(
    text: str,
    *,
    types: frozenset[str] | None = None,
    whitelist: tuple[str, ...] = (),
) -> MaskResult:
    """Mask PII in ``text``. ``None`` types = every type (module default order).

    Whitelisted strings are swapped for sentinels before masking and restored
    afterwards, so exact identifiers (test fixtures, operator-listed account
    IDs) reach the caller verbatim even when they checksum-validate.
    """
    protected: list[tuple[str, str]] = []
    working = text
    for index, item in enumerate(whitelist):
        if item and item in working:
            sentinel = f"\x00{index}\x00"
            working = working.replace(item, sentinel)
            protected.append((sentinel, item))

    hits: dict[str, int] = {}
    masked = working
    for pii_type in MASK_ORDER:
        if types is None or pii_type in types:
            masked = _mask_single_type(masked, pii_type, hits)

    for sentinel, item in protected:
        if sentinel in masked:  # pragma: no branch - sentinel always present
            masked = masked.replace(sentinel, item)
    return MaskResult(masked_text=masked, hits=hits)


class OutputPIIMasker:
    """Settings-backed masker built once in the app lifespan."""

    def __init__(
        self,
        *,
        enabled: bool,
        types: frozenset[str],
        whitelist: tuple[str, ...],
        mode: str = "regex",
        ner_detector: PresidioNERDetector | None = None,
    ) -> None:
        self.enabled = enabled
        self.types = types
        self.whitelist = whitelist
        self.configured_mode = parse_guard_mode(mode)
        self.ner_detector = ner_detector
        self.ner_available = bool(ner_detector is not None and ner_detector.available)

        if self.configured_mode == "regex":
            self.mode = "regex"
            self.ner_active = False
        elif not self.enabled:
            self.mode = self.configured_mode
            self.ner_active = False
        elif self.ner_available:
            self.mode = self.configured_mode
            self.ner_active = True
        else:
            reason = (
                ner_detector.unavailable_reason
                if ner_detector is not None and ner_detector.unavailable_reason
                else "Presidio NER detector not initialized"
            )
            _log.warning(
                "OUTPUT_GUARD_MODE=%s requested but Presidio NER is unavailable (%s); "
                "falling back to regex mode",
                self.configured_mode,
                reason,
            )
            self.mode = "regex"
            self.ner_active = False

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        ner_detector: PresidioNERDetector | None = None,
    ) -> OutputPIIMasker:
        mode = parse_guard_mode(settings.output_guard_mode)
        detector = ner_detector
        if detector is None and settings.output_guard_enabled and mode in ("ner", "hybrid"):
            detector = PresidioNERDetector(
                entities=parse_ner_entities(settings.output_ner_entities),
                language=settings.output_ner_language,
                score_threshold=settings.output_ner_score_threshold,
            )
        return cls(
            enabled=settings.output_guard_enabled,
            types=parse_pii_types(settings.output_pii_types),
            whitelist=parse_whitelist(settings.output_pii_whitelist),
            mode=mode,
            ner_detector=detector,
        )

    def mask(self, text: str) -> MaskResult:
        if self.mode == "regex" or self.ner_detector is None or not self.ner_available:
            return mask(text, types=self.types, whitelist=self.whitelist)
        if self.mode == "ner":
            return mask_ner(text, detector=self.ner_detector, whitelist=self.whitelist)
        # hybrid: checksum-verified regex first, then Presidio NER skipping
        # already-masked placeholders and whitelisted exact strings.
        regex_result = mask(text, types=self.types, whitelist=self.whitelist)
        ner_result = mask_ner(
            regex_result.masked_text,
            detector=self.ner_detector,
            whitelist=self.whitelist,
        )
        merged_hits = dict(regex_result.hits)
        for key, count in ner_result.hits.items():
            merged_hits[key] = merged_hits.get(key, 0) + count
        return MaskResult(masked_text=ner_result.masked_text, hits=merged_hits)


def extract_choices(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Choices from an OpenAI-style body (defensive: only dict shapes)."""
    choices = body.get("choices") or []
    return [choice for choice in choices if isinstance(choice, dict)]
