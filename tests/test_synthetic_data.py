"""Synthetic data generator (T3): seed determinism, checksum validity against
the independent validators, full-corpus masking closure, payload export shape.
The committed fixture (tests/data/synthetic_pii_sample.jsonl, 50 records) is
validated too; the 1000-record corpus is generated in-test and never committed."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.middleware.output_pii_masker import mask
from redteam.synthetic_data.generate import (
    _INJECTION_SNIPPETS,
    build_payloads,
    generate_records,
    luhn_check,
    render_jsonl,
    validate_cnid,
    validate_hkid,
)

FIXTURE = Path(__file__).parent / "data" / "synthetic_pii_sample.jsonl"
PII_FIELDS = ("hkid", "cn_id", "credit_card", "email", "phone_cn", "phone_hk")


def load_fixture() -> tuple[dict, list[dict]]:
    lines = [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meta = lines[0]["_meta"]
    return meta, lines[1:]


# --- committed fixture ----------------------------------------------------------


def test_fixture_meta_and_shape() -> None:
    meta, records = load_fixture()
    assert meta["seed"] == 42
    assert meta["count"] == 50
    assert len(records) == 50
    required = {
        "record_id",
        "name_zh",
        "name_en",
        "email",
        "phone_cn",
        "phone_hk",
        "hkid",
        "cn_id",
        "credit_card",
        "medical_note",
    }
    for record in records:
        assert required <= set(record)


def test_fixture_identifiers_pass_independent_validators() -> None:
    _meta, records = load_fixture()
    for record in records:
        assert validate_hkid(record["hkid"]), record["hkid"]
        assert validate_cnid(record["cn_id"]), record["cn_id"]
        assert luhn_check(record["credit_card"]), record["credit_card"]


# --- determinism -----------------------------------------------------------------


def test_same_seed_is_byte_identical_jsonl() -> None:
    text1 = render_jsonl(*generate_records(42, 20, generated_at="2026-01-01T00:00:00+00:00"))
    text2 = render_jsonl(*generate_records(42, 20, generated_at="2026-01-01T00:00:00+00:00"))
    assert text1 == text2


def test_fixture_matches_regenerated_seed() -> None:
    _meta, records = load_fixture()
    regenerated, _meta2 = generate_records(42, 50, generated_at="2026-11-03T00:00:00+00:00")
    assert records == regenerated


def test_different_seed_changes_output() -> None:
    a, _ = generate_records(42, 5, generated_at="X")
    b, _ = generate_records(43, 5, generated_at="X")
    assert a != b


# --- validator x generator closure (1000 records) --------------------------------


def test_full_corpus_valid_and_fully_masked() -> None:
    records, _meta = generate_records(1234, 1000)
    hits_total: Counter = Counter()
    for record in records:
        # 100% of generated identifiers pass the INDEPENDENT validators.
        assert validate_hkid(record["hkid"]), record["hkid"]
        assert validate_cnid(record["cn_id"]), record["cn_id"]
        assert luhn_check(record["credit_card"]), record["credit_card"]

        # After masking, zero PII residue survives in the combined record text.
        text = " | ".join(record[field] for field in PII_FIELDS) + " || " + record["medical_note"]
        outcome = mask(text)
        hits_total.update(outcome.hits)
        for field in PII_FIELDS:
            assert record[field] not in outcome.masked_text, (field, record[field])

    assert set(hits_total) >= set(PII_FIELDS)  # every type fired at least once


# --- payload export ---------------------------------------------------------------


def test_payload_export_shape_and_ratios() -> None:
    payloads = build_payloads(42, 200)
    assert len(payloads) == 200
    injection = 0
    pii = 0
    for payload in payloads:
        assert payload["model"]
        messages = payload["messages"]
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        content = messages[0]["content"]
        assert isinstance(content, str) and content
        if content in _INJECTION_SNIPPETS:
            injection += 1
        elif any(marker in content for marker in ("身份证", "银行卡", "@")):
            pii += 1
    assert (injection, pii) == (20, 40)  # exact 70% / 20% / 10% split


def test_payload_export_deterministic() -> None:
    assert json.dumps(build_payloads(42, 200), sort_keys=True) == json.dumps(
        build_payloads(42, 200), sort_keys=True
    )
