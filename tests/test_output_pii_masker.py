"""Output PII masker: per-type positives/negatives, checksum rejections,
type switches and the exact-string whitelist (pure-text level)."""

from __future__ import annotations

import pytest

from app.middleware.output_pii_masker import (
    ALL_PII_TYPES,
    OutputPIIMasker,
    mask,
    parse_pii_types,
    parse_whitelist,
)

# Real-format verified samples (checksums confirmed by the independent
# validators in redteam.synthetic_data.generate, cross-checked in its tests).
VALID_HKID = "A123456(3)"  # classic textbook sample
VALID_HKID_NO_PARENS = "A1234563"
VALID_HKID_TWO_LETTERS = "AB123456(8)"
VALID_CNID = "11010519491231002X"  # widely-published GB11643 sample
VALID_CARD = "4111111111111111"
VALID_CARD_SPACED = "4111 1111 1111 1111"
VALID_CARD_DASHED = "4111-1111-1111-1111"
VALID_CARD_AMEX = "378282246310005"
ORDER_NUMBER = "202411030912345678"  # 18-digit order number: must NOT mask

# Per-type case tables: (text, masked_marker | None). None = must stay verbatim
# for at least one identifier in the text (asserted via the second column).
POSITIVE_CASES: dict[str, list[str]] = {
    "hkid": [
        f"id {VALID_HKID} ok",
        f"id {VALID_HKID_NO_PARENS} ok",
        f"证件号 {VALID_HKID_TWO_LETTERS} 需要核对",
        "lowercase a123456(3) still masked",
    ],
    "cn_id": [
        f"身份证 {VALID_CNID} 已登记",
        "身份证 510107200606172517 已登记",  # fixture sample (seed 42)
        "身份证 420102198911308368 已登记",  # fixture sample (seed 42)
    ],
    "credit_card": [
        f"pay with {VALID_CARD} please",
        f"pay with {VALID_CARD_SPACED} please",
        f"pay with {VALID_CARD_DASHED} please",
        f"amex {VALID_CARD_AMEX} please",
        "mastercard 5555555555554444 please",
    ],
    "phone_cn": [
        "call 13812345678 now",
        "call 19912345678 now",
        "打我的电话 15912345678",
        "联系电话 18612341234",
    ],
    "phone_hk": [
        "hong kong line 71819093",
        "hong kong spaced 2345 6789",
        "hong kong dashed 2987-6543",
        "mobile 9123 4567",
    ],
    "email": [
        "contact john.doe@example.com today",
        "complex: a+b%tag@mail.example.co.uk ok",
        "uppercase TEST@EXAMPLE.COM ok",
        "邮件发给 user.name+tag@sub.example.co.uk",
    ],
}

NEGATIVE_CASES: list[tuple[str, str]] = [
    # (text, identifier substring that must survive)
    ("wrong check digit A123456(4) stays", "A123456(4)"),
    ("no check digit A123456 stays", "A123456"),
    ("bad check char Z999999(1) stays", "Z999999(1)"),
    (f"order number {ORDER_NUMBER} stays", ORDER_NUMBER),  # 18 digits, all checksums fail
    ("product code AB1234567 stays", "AB1234567"),  # HKID shape, invalid checksum
    ("17 digits 12345678901234567 stay", "12345678901234567"),
    ("wrong cn check 110105194912310029 stays", "110105194912310029"),
    (f"luhn fails {VALID_CARD[:-1]}2 stays", f"{VALID_CARD[:-1]}2"),
    ("20 digits 41111111111111111111 stay", "41111111111111111111"),
    ("too short card 4111 stays", "4111"),
    ("second digit out of range 12345678901 stays", "12345678901"),
    ("too short cn mobile 1381234567 stays", "1381234567"),
    ("embedded in longer digits 213812345678 stays", "213812345678"),
    ("starts with 1 12345678 stays", "12345678"),
    ("starts with 0 09876543 stays", "09876543"),
    ("not an email @ here", "not an email @ here"),
    ("trailing at sign user@ stays", "user@"),
    ("no tld user@localhost stays", "user@localhost"),
]

MASK_MARKERS: dict[str, str] = {
    "hkid": "HKID-****",
    "cn_id": "CNID-****",
    "credit_card": "CARD-****",
    "phone_cn": "PHONE-****",
    "phone_hk": "PHONE-****",
    "email": "EMAIL-****",
}


# --- positives per type -----------------------------------------------------------


@pytest.mark.parametrize(
    "text", POSITIVE_CASES["hkid"], ids=["parens", "plain", "two-letters", "lowercase"]
)
def test_hkid_valid_masked(text: str) -> None:
    assert MASK_MARKERS["hkid"] in mask(text).masked_text


@pytest.mark.parametrize("text", POSITIVE_CASES["cn_id"])
def test_cnid_valid_masked(text: str) -> None:
    assert MASK_MARKERS["cn_id"] in mask(text).masked_text


@pytest.mark.parametrize(
    "text", POSITIVE_CASES["credit_card"], ids=["plain", "spaced", "dashed", "amex", "mastercard"]
)
def test_card_valid_masked(text: str) -> None:
    assert MASK_MARKERS["credit_card"] in mask(text).masked_text


@pytest.mark.parametrize("text", POSITIVE_CASES["phone_cn"])
def test_phone_cn_masked(text: str) -> None:
    assert MASK_MARKERS["phone_cn"] in mask(text).masked_text


@pytest.mark.parametrize(
    "text", POSITIVE_CASES["phone_hk"], ids=["plain", "spaced", "dashed", "mobile"]
)
def test_phone_hk_masked(text: str) -> None:
    assert MASK_MARKERS["phone_hk"] in mask(text).masked_text


@pytest.mark.parametrize("text", POSITIVE_CASES["email"])
def test_email_masked(text: str) -> None:
    assert MASK_MARKERS["email"] in mask(text).masked_text


# --- negatives: checksum / shape rejections ---------------------------------------


@pytest.mark.parametrize(("text", "survives"), NEGATIVE_CASES)
def test_invalid_identifiers_not_masked(text: str, survives: str) -> None:
    result = mask(text)
    assert survives in result.masked_text
    for marker in MASK_MARKERS.values():
        assert marker not in result.masked_text


# --- counts / quota ---------------------------------------------------------------


def test_case_counts_meet_quota() -> None:
    """Spec: per-type positive/negative cases combined >= 40."""
    total = sum(len(cases) for cases in POSITIVE_CASES.values()) + len(NEGATIVE_CASES)
    assert total >= 40


def test_hits_report_per_type_counts() -> None:
    result = mask(f"mail a@b.com and c@d.org, id {VALID_HKID}, phone 13812345678")
    assert result.hits == {"email": 2, "hkid": 1, "phone_cn": 1}
    assert result.total == 4
    assert "@" not in result.masked_text


def test_masked_tokens_are_stable() -> None:
    once = mask("a@b.com").masked_text
    twice = mask(once).masked_text
    assert once == twice == "EMAIL-****"


# --- configuration ----------------------------------------------------------------


def test_types_switch_limits_masking() -> None:
    text = f"mail a@b.com id {VALID_HKID} phone 13812345678"
    out = mask(text, types=frozenset({"email"}))
    assert out.masked_text == f"mail EMAIL-**** id {VALID_HKID} phone 13812345678"
    assert out.hits == {"email": 1}


def test_parse_pii_types_csv_and_all() -> None:
    assert parse_pii_types("all") == ALL_PII_TYPES
    assert parse_pii_types("") == ALL_PII_TYPES
    assert parse_pii_types("email, phone_hk") == frozenset({"email", "phone_hk"})
    with pytest.raises(ValueError, match="OUTPUT_PII_TYPES"):
        parse_pii_types("email,passport")


def test_whitelist_protects_exact_strings() -> None:
    text = f"fixture card {VALID_CARD} and mail a@b.com"
    whitelist = parse_whitelist(f"{VALID_CARD}, a@b.com")
    out = mask(text, whitelist=whitelist)
    assert out.masked_text == text
    assert out.hits == {}


def test_whitelist_only_protects_listed_occurrences() -> None:
    text = f"{VALID_CARD} and {VALID_CARD_SPACED}"
    out = mask(text, whitelist=(VALID_CARD,))
    assert VALID_CARD in out.masked_text  # whitelisted form survives
    assert "CARD-****" in out.masked_text  # the spaced variant is still masked


def test_settings_backed_masker() -> None:
    from tests.conftest import make_settings

    settings = make_settings(
        output_guard_enabled=True,
        output_pii_types="email",
        output_pii_whitelist="keep@me.org",
    )
    masker = OutputPIIMasker.from_settings(settings)
    out = masker.mask("write to keep@me.org or a@b.com")
    assert out.masked_text == "write to keep@me.org or EMAIL-****"
    assert masker.enabled is True

    disabled = OutputPIIMasker.from_settings(make_settings(output_guard_enabled=False))
    assert disabled.enabled is False
