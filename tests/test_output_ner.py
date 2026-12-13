"""Unit and integration tests for W9 Presidio NER output guard path.

All tests inject a deterministic mock Presidio analyzer (zero presidio/spacy
download or runtime model dependency) and also exercise graceful degradation
when presidio-analyzer or a spaCy language model is absent.
"""

from __future__ import annotations

import builtins
import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from app.main import create_app
from app.middleware.output_pii_masker import (
    ALL_PII_TYPES,
    DEFAULT_NER_ENTITIES,
    OutputPIIMasker,
    PresidioNERDetector,
    ner_hit_key,
    ner_masked_token,
    parse_guard_mode,
    parse_ner_entities,
)
from app.router.stream import IncrementalPIIMasker
from tests.conftest import FakeClock, make_settings

VALID_CNID = "11010519491231002X"
VALID_HKID = "A123456(3)"
VALID_PHONE_CN = "13812345678"


@dataclass
class _FakeRecognizerResult:
    entity_type: str
    start: int
    end: int
    score: float


class _SubstringMockAnalyzer:
    """Deterministic Presidio AnalyzerEngine double driven by literal patterns."""

    def __init__(self, rules: list[tuple[str, str, float]]) -> None:
        # Each rule: (substring, entity_type, score)
        self._rules = rules
        self.calls: list[dict[str, Any]] = []

    def analyze(
        self,
        *,
        text: str,
        entities: list[str] | None = None,
        language: str = "en",
        score_threshold: float = 0.5,
    ) -> list[_FakeRecognizerResult]:
        self.calls.append(
            {
                "text": text,
                "entities": entities,
                "language": language,
                "score_threshold": score_threshold,
            }
        )
        results: list[_FakeRecognizerResult] = []
        allowed = set(entities) if entities is not None else None
        for needle, entity_type, score in self._rules:
            if allowed is not None and entity_type not in allowed:
                continue
            pos = 0
            while True:
                idx = text.find(needle, pos)
                if idx == -1:
                    break
                results.append(
                    _FakeRecognizerResult(
                        entity_type=entity_type,
                        start=idx,
                        end=idx + len(needle),
                        score=score,
                    )
                )
                pos = idx + len(needle)
        return results


class _ExplodingAnalyzer:
    def analyze(self, **_kwargs: Any) -> list[Any]:
        raise RuntimeError("simulated spacy failure")


# --- config parsers -----------------------------------------------------------


def test_parse_guard_mode_variants_and_errors() -> None:
    assert parse_guard_mode("") == "regex"
    assert parse_guard_mode("REGEX") == "regex"
    assert parse_guard_mode(" ner ") == "ner"
    assert parse_guard_mode("Hybrid") == "hybrid"
    with pytest.raises(ValueError, match="OUTPUT_GUARD_MODE"):
        parse_guard_mode("transformer")


def test_parse_ner_entities_csv_and_all() -> None:
    assert parse_ner_entities("all") is None
    assert parse_ner_entities(" ALL ") is None
    assert parse_ner_entities("") is None
    assert parse_ner_entities("person, location, PERSON") == ("PERSON", "LOCATION")


def test_detector_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="OUTPUT_NER_SCORE_THRESHOLD"):
        PresidioNERDetector(score_threshold=1.5, analyzer=_SubstringMockAnalyzer([]))
    with pytest.raises(ValueError, match="OUTPUT_NER_SCORE_THRESHOLD"):
        PresidioNERDetector(score_threshold=-0.1, analyzer=_SubstringMockAnalyzer([]))


# --- NER mode: entities, threshold, overlaps, whitelist, idempotency ----------


def test_ner_mode_masks_entities_and_filters_by_score_threshold() -> None:
    analyzer = _SubstringMockAnalyzer(
        [
            ("Alice Johnson", "PERSON", 0.88),
            ("Hong Kong", "LOCATION", 0.72),
            ("MD-99421", "MEDICAL_LICENSE", 0.65),
            ("Clinic", "LOCATION", 0.35),  # below threshold 0.5 -> must NOT mask
        ]
    )
    detector = PresidioNERDetector(
        entities=DEFAULT_NER_ENTITIES,
        language="en",
        score_threshold=0.5,
        analyzer=analyzer,
    )
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=(),
        mode="ner",
        ner_detector=detector,
    )

    text = "Patient Alice Johnson visited Clinic in Hong Kong (license MD-99421)."
    outcome = masker.mask(text)

    assert masker.mode == "ner"
    assert masker.ner_available is True
    assert masker.ner_active is True
    assert "Alice Johnson" not in outcome.masked_text
    assert "Hong Kong" not in outcome.masked_text
    assert "MD-99421" not in outcome.masked_text
    assert "Clinic" in outcome.masked_text  # sub-threshold hit ignored
    assert ner_masked_token("PERSON") in outcome.masked_text
    assert ner_masked_token("LOCATION") in outcome.masked_text
    assert ner_masked_token("MEDICAL_LICENSE") in outcome.masked_text
    assert outcome.hits == {
        ner_hit_key("PERSON"): 1,
        ner_hit_key("LOCATION"): 1,
        ner_hit_key("MEDICAL_LICENSE"): 1,
    }
    assert outcome.total == 3


def test_ner_mode_resolves_overlapping_spans_highest_score_wins() -> None:
    analyzer = _SubstringMockAnalyzer(
        [
            ("Dr. Alice Johnson", "PERSON", 0.92),
            ("Alice Johnson", "PERSON", 0.60),
            ("Alice", "LOCATION", 0.55),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=(),
        mode="ner",
        ner_detector=detector,
    )

    outcome = masker.mask("Consult Dr. Alice Johnson tomorrow.")
    assert outcome.masked_text == "Consult NER_PERSON-**** tomorrow."
    assert outcome.hits == {"ner_person": 1}


def test_ner_mode_honors_exact_whitelist_and_unmatched_whitelist_entries() -> None:
    analyzer = _SubstringMockAnalyzer(
        [
            ("Bob Lee", "PERSON", 0.95),
            ("Alice Johnson", "PERSON", 0.91),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    # Second whitelist item does not occur in text; must not raise zip error.
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=("Bob Lee", "Unused Fixture"),
        mode="ner",
        ner_detector=detector,
    )

    outcome = masker.mask("Doctor Bob Lee examined Alice Johnson.")
    assert outcome.masked_text == "Doctor Bob Lee examined NER_PERSON-****."
    assert outcome.hits == {"ner_person": 1}


def test_ner_mode_is_idempotent_against_noisy_analyzer() -> None:
    # Even if a noisy NER model re-flags our own NER_PERSON-**** token,
    # excluded-placeholder protection must prevent double-masking corruption.
    analyzer = _SubstringMockAnalyzer(
        [
            ("Alice Johnson", "PERSON", 0.9),
            ("NER_PERSON-****", "PERSON", 0.99),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=(),
        mode="ner",
        ner_detector=detector,
    )

    first = masker.mask("Patient Alice Johnson")
    second = masker.mask(first.masked_text)
    assert first.masked_text == "Patient NER_PERSON-****"
    assert second.masked_text == "Patient NER_PERSON-****"
    assert second.hits == {}


def test_ner_runtime_exception_is_fail_safe() -> None:
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=_ExplodingAnalyzer())
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=(),
        mode="ner",
        ner_detector=detector,
    )

    outcome = masker.mask("Patient Alice Johnson")
    assert outcome.masked_text == "Patient Alice Johnson"
    assert outcome.hits == {}


# --- Hybrid mode: regex + NER without corrupting masked placeholders ----------


def test_hybrid_mode_combines_regex_and_ner_without_corrupting_placeholders() -> None:
    # Deliberately try to match CNID-**** / PHONE-**** / HKID-**** inside NER
    # to prove hybrid skips already-masked regex placeholders.
    analyzer = _SubstringMockAnalyzer(
        [
            ("Alice Johnson", "PERSON", 0.89),
            ("Queen Mary Hospital", "LOCATION", 0.81),
            ("CNID-****", "US_SSN", 0.95),
            ("PHONE-****", "PHONE_NUMBER", 0.95),
            ("HKID-****", "MEDICAL_LICENSE", 0.95),
            ("Bob Lee", "PERSON", 0.92),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=("Bob Lee", "nonexistent@example.com"),
        mode="hybrid",
        ner_detector=detector,
    )

    text = (
        f"Patient Alice Johnson (CNID {VALID_CNID}, HKID {VALID_HKID}, "
        f"phone {VALID_PHONE_CN}) visited Queen Mary Hospital with Bob Lee."
    )
    outcome = masker.mask(text)

    assert masker.mode == "hybrid"
    assert masker.ner_active is True
    for secret in ("Alice Johnson", "Queen Mary Hospital", VALID_CNID, VALID_HKID, VALID_PHONE_CN):
        assert secret not in outcome.masked_text
    assert "CNID-****" in outcome.masked_text
    assert "HKID-****" in outcome.masked_text
    assert "PHONE-****" in outcome.masked_text
    assert "NER_PERSON-****" in outcome.masked_text
    assert "NER_LOCATION-****" in outcome.masked_text
    assert "Bob Lee" in outcome.masked_text
    assert outcome.hits == {
        "cn_id": 1,
        "hkid": 1,
        "phone_cn": 1,
        "ner_person": 1,
        "ner_location": 1,
    }


# --- Streaming IncrementalPIIMasker compatibility -----------------------------


@pytest.mark.parametrize("chunk_size", [5, 19, 64])
def test_incremental_stream_masker_compatible_with_hybrid_ner(chunk_size: int) -> None:
    analyzer = _SubstringMockAnalyzer(
        [
            ("Alice Johnson", "PERSON", 0.90),
            ("Shenzhen", "LOCATION", 0.84),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    masker = OutputPIIMasker(
        enabled=True,
        types=ALL_PII_TYPES,
        whitelist=(),
        mode="hybrid",
        ner_detector=detector,
    )
    inc = IncrementalPIIMasker(masker, holdback_chars=48)

    # Keep entity tokens inside punctuation-delimited phrases so arbitrary SSE
    # chunking tests the full feed()+flush() pipeline with hybrid masking.
    text = (
        f"Summary: CNID {VALID_CNID}, phone {VALID_PHONE_CN}. "
        "Patient record for Alice Johnson located in Shenzhen, verified by audit."
    )
    pieces: list[str] = []
    for i in range(0, len(text), chunk_size):
        out = inc.feed(text[i : i + chunk_size])
        if out:
            pieces.append(out)
    tail = inc.flush()
    if tail:
        pieces.append(tail)

    full = "".join(pieces)
    assert VALID_CNID not in full
    assert VALID_PHONE_CN not in full
    assert "Alice Johnson" not in full
    assert "Shenzhen" not in full
    assert "CNID-****" in full
    assert "PHONE-****" in full
    assert "NER_PERSON-****" in full
    assert "NER_LOCATION-****" in full
    assert inc.hits["cn_id"] == 1
    assert inc.hits["phone_cn"] == 1
    assert inc.hits["ner_person"] == 1
    assert inc.hits["ner_location"] == 1


# --- Graceful degradation when presidio / spaCy is missing --------------------


@pytest.mark.parametrize("requested_mode", ["ner", "hybrid"])
def test_missing_presidio_degrades_gracefully_to_regex(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    requested_mode: str,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "presidio_analyzer" or name.startswith("presidio_analyzer."):
            raise ImportError("No module named 'presidio_analyzer'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    caplog.set_level(logging.WARNING)

    settings = make_settings(output_guard_enabled=True, output_guard_mode=requested_mode)
    masker = OutputPIIMasker.from_settings(settings)

    assert masker.configured_mode == requested_mode
    assert masker.ner_available is False
    assert masker.ner_active is False
    assert masker.mode == "regex"
    assert any("falling back to regex mode" in rec.message for rec in caplog.records)

    # Fallback regex path still actively protects structured PII.
    outcome = masker.mask(f"ID {VALID_CNID} phone {VALID_PHONE_CN}")
    assert VALID_CNID not in outcome.masked_text
    assert VALID_PHONE_CN not in outcome.masked_text
    assert outcome.hits == {"cn_id": 1, "phone_cn": 1}


# --- Integration: /healthz and /metrics with NER / hybrid / fallback ----------


async def test_healthz_and_metrics_with_active_hybrid_ner() -> None:
    analyzer = _SubstringMockAnalyzer(
        [
            ("Alice Johnson", "PERSON", 0.91),
            ("Hong Kong", "LOCATION", 0.85),
        ]
    )
    detector = PresidioNERDetector(score_threshold=0.5, analyzer=analyzer)
    settings = make_settings(mock_backend=True, output_guard_mode="hybrid")
    masker = OutputPIIMasker.from_settings(settings, ner_detector=detector)
    app = create_app(settings, clock=FakeClock(), output_masker=masker)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            health = (await client.get("/healthz")).json()
            assert health["guards"] == {
                "input": True,
                "output": True,
                "output_mode": "hybrid",
                "ner_active": True,
            }

            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Patient Alice Johnson in Hong Kong, CNID {VALID_CNID}."
                            ),
                        }
                    ]
                },
            )
            metrics = (await client.get("/metrics")).text

    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "Alice Johnson" not in content
    assert "Hong Kong" not in content
    assert VALID_CNID not in content
    assert "NER_PERSON-****" in content
    assert "NER_LOCATION-****" in content
    assert "CNID-****" in content
    assert resp.headers["x-secguard-pii-masked"] == "3"

    assert re.search(r'llm_gateway_guard_latency_seconds_count\{guard="output"\}', metrics)
    masked_lines = [
        line for line in metrics.splitlines() if line.startswith("llm_gateway_pii_masked_total{")
    ]
    for label in ("cn_id", "ner_person", "ner_location"):
        assert any(
            f'type="{label}"' in line and re.search(r"\}\s+[1-9]", line) for line in masked_lines
        ), masked_lines


async def test_healthz_reports_degraded_regex_when_ner_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = builtins.__import__

    def _blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "presidio_analyzer" or name.startswith("presidio_analyzer."):
            raise ImportError("presidio not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    settings = make_settings(mock_backend=True, output_guard_mode="ner")
    app = create_app(settings, clock=FakeClock())

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            health = (await client.get("/healthz")).json()

    assert health["status"] == "ok"
    assert health["guards"] == {
        "input": True,
        "output": True,
        "output_mode": "regex",
        "ner_active": False,
    }
