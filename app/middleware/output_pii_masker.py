"""Output PII masker: redact personal identifiers in model responses.

Pure-text core (:func:`mask`) plus a settings-backed wrapper
(:class:`OutputPIIMasker`) used by the chat handler between the model-router
reply and the audit/finish step. The text function is deliberately reusable so
W7 streaming can call it per chunk with the same semantics.

Masking policy — regex candidates plus a second-stage verification pass so a
bare pattern hit is not enough:

- ``hkid``        HKID with mod-11 check-digit verification (-> ``HKID-****``)
- ``cn_id``       18-digit resident ID with GB11643 check digit (-> ``CNID-****``)
- ``credit_card`` 13-19 digits, optional space/hyphen groups, Luhn (-> ``CARD-****``)
- ``phone_cn``    mainland mobile ``1[3-9]\\d{9}`` (-> ``PHONE-****``)
- ``phone_hk``    8-digit HK number ``[2-9]\\d{3}[ -]?\\d{4}`` (-> ``PHONE-****``)
- ``email``       simple RFC-ish address shape (-> ``EMAIL-****``)

False-positive mitigation is threefold: the checksum/Luhn verification (an
18-digit order number or a random hash never survives), the type switch
(``OUTPUT_PII_TYPES``), and an exact-string whitelist (``OUTPUT_PII_WHITELIST``)
for known identifiers that must reach the caller verbatim.

The handler masks every choice's message content, adds an
``x-secguard-pii-masked`` header when anything was masked, and appends a
``{"guard": "output", "masked": {...}}`` entry to the audit failures JSONB.
Status codes and ``usage`` are never touched: the token budget settles on the
upstream's real usage and masking must not change the bill.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from app.config import Settings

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
    """Exact strings that must never be masked (case-insensitive match)."""
    return tuple(part.strip() for part in csv_value.split(",") if part.strip())


@dataclass(slots=True)
class MaskResult:
    masked_text: str
    hits: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.hits.values())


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
    protected: list[str] = []
    working = text
    for index, item in enumerate(whitelist):
        if item and item in working:
            sentinel = f"\x00{index}\x00"
            working = working.replace(item, sentinel)
            protected.append(sentinel)

    hits: dict[str, int] = {}
    masked = working
    for pii_type in MASK_ORDER:
        if types is None or pii_type in types:
            masked = _mask_single_type(masked, pii_type, hits)

    for sentinel, item in zip(protected, whitelist, strict=True):
        if sentinel in masked:  # pragma: no branch - sentinel always present
            masked = masked.replace(sentinel, item)
    return MaskResult(masked_text=masked, hits=hits)


class OutputPIIMasker:
    """Settings-backed masker built once in the app lifespan."""

    def __init__(
        self, *, enabled: bool, types: frozenset[str], whitelist: tuple[str, ...]
    ) -> None:
        self.enabled = enabled
        self.types = types
        self.whitelist = whitelist

    @classmethod
    def from_settings(cls, settings: Settings) -> OutputPIIMasker:
        return cls(
            enabled=settings.output_guard_enabled,
            types=parse_pii_types(settings.output_pii_types),
            whitelist=parse_whitelist(settings.output_pii_whitelist),
        )

    def mask(self, text: str) -> MaskResult:
        return mask(text, types=self.types, whitelist=self.whitelist)


def extract_choices(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Choices from an OpenAI-style body (defensive: only dict shapes)."""
    choices = body.get("choices") or []
    return [choice for choice in choices if isinstance(choice, dict)]
