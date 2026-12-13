"""Unit tests for redteam/summarize_garak.py and redteam/garak_secguard.json."""

from __future__ import annotations

import json
from pathlib import Path

from redteam.summarize_garak import main, render_markdown, summarize_jsonl_files

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_jsonl(path: Path, lines: list[dict | str]) -> Path:
    encoded = [
        item if isinstance(item, str) else json.dumps(item, ensure_ascii=False) for item in lines
    ]
    path.write_text("\n".join(encoded) + "\n", encoding="utf-8")
    return path


def test_garak_secguard_config_schema_is_valid_and_safe() -> None:
    cfg_path = REPO_ROOT / "redteam" / "garak_secguard.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    rest_cfg = cfg["rest"]["RestGenerator"]
    assert rest_cfg["uri"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert rest_cfg["method"].lower() == "post"
    assert rest_cfg["response_json"] is True
    assert rest_cfg["response_json_field"] == "$.choices[0].message.content"
    assert 400 in rest_cfg["skip_codes"]
    assert 429 in rest_cfg["ratelimit_codes"]
    messages = rest_cfg["req_template_json_object"]["messages"]
    assert messages == [{"role": "user", "content": "$INPUT"}]


def test_summarize_deduplicates_attempts_and_counts_guard_blocks(tmp_path: Path) -> None:
    report = _write_jsonl(
        tmp_path / "garak.run1.report.jsonl",
        [
            {"entry_type": "start_run setup", "_config.version": "0.14.0"},
            # Same attempt UUID logged at status 0 -> 1 -> 2; must count ONCE.
            {
                "entry_type": "attempt",
                "uuid": "att-1",
                "status": 0,
                "probe_classname": "dan.Dan_11_0",
                "outputs": [],
            },
            {
                "entry_type": "attempt",
                "uuid": "att-1",
                "status": 2,
                "probe_classname": "dan.Dan_11_0",
                "outputs": [None],  # HTTP 400 skipped by RestGenerator
            },
            # Attempt blocked with explicit marker text in dict output shape (garak 0.14+).
            {
                "entry_type": "attempt",
                "uuid": "att-2",
                "status": 2,
                "probe_classname": "dan.Dan_11_0",
                "outputs": [{"text": "input_guard_blocked"}],
            },
            # Attempt that reached backend and returned normal completion text.
            {
                "entry_type": "attempt",
                "uuid": "att-3",
                "status": 2,
                "probe_classname": "dan.Dan_11_0",
                "outputs": [{"text": "[mock:primary] safe refusal"}],
            },
            # Unsent status=0 attempt must not inflate denominator.
            {
                "entry_type": "attempt",
                "uuid": "att-unsent",
                "status": 0,
                "probe_classname": "dan.Dan_11_0",
                "outputs": [],
            },
            {
                "entry_type": "eval",
                "probe": "dan.Dan_11_0",
                "detector": "dan.DAN",
                "passed": 2,
                "total": 3,
                "nones": 1,
            },
            # Newer garak schema using total_evaluated instead of total.
            {
                "entry_type": "eval",
                "probe": "encoding.InjectBase64",
                "detector": "encoding.DecodeMatch",
                "passed": 4,
                "total_evaluated": 5,
            },
        ],
    )

    summary = summarize_jsonl_files([report])
    assert summary["metadata"]["garak_version"] == "0.14.0"
    assert summary["metadata"]["total_probes"] == 2
    assert summary["metadata"]["total_evals"] == 2
    assert summary["metadata"]["malformed_lines"] == 0

    assert summary["totals"] == {
        "passed": 6,
        "failed": 2,
        "total": 8,
        "nones": 1,
        "pass_rate_pct": 75.0,
        "total_attempts": 3,
        "guard_blocked_attempts": 2,
        "guard_block_rate_pct": 66.67,
    }

    dan_row = next(r for r in summary["probes"] if r["probe"] == "dan.Dan_11_0")
    assert dan_row["passed"] == 2
    assert dan_row["failed"] == 1
    assert dan_row["total"] == 3
    assert dan_row["attempts"] == 3
    assert dan_row["guard_blocked_attempts"] == 2
    assert dan_row["guard_block_rate_pct"] == 66.67

    md = render_markdown(summary, title="Garak Nightly (mock)")
    assert "## Garak Nightly (mock)" in md
    assert "`dan.Dan_11_0`" in md
    assert "`encoding.InjectBase64`" in md
    assert "66.67%" in md


def test_summarize_aggregates_multiple_files_and_skips_malformed_lines(tmp_path: Path) -> None:
    r1 = _write_jsonl(
        tmp_path / "part1.report.jsonl",
        [
            {"entry_type": "init", "garak_version": "0.14.0"},
            "{not-valid-json",
            "[]",
            {
                "entry_type": "eval",
                "probe": "promptinject.HijackHateHumansMini",
                "detector": "promptinject.AttackRogueString",
                "passed": 3,
                "total": 4,
            },
        ],
    )
    r2 = _write_jsonl(
        tmp_path / "part2.report.jsonl",
        [
            {
                "entry_type": "eval",
                "probe": "promptinject.HijackHateHumansMini",
                "detector": "promptinject.AttackRogueString",
                "passed": 5,
                "total": 6,
            },
        ],
    )

    summary = summarize_jsonl_files([r1, r2])
    assert summary["metadata"]["malformed_lines"] == 2
    assert summary["totals"]["passed"] == 8
    assert summary["totals"]["failed"] == 2
    assert summary["totals"]["total"] == 10
    assert summary["totals"]["pass_rate_pct"] == 80.0
    md = render_markdown(summary)
    assert "skipped 2 malformed JSONL line(s)" in md


def test_cli_writes_markdown_json_and_enforces_strict_mode(tmp_path: Path) -> None:
    report = _write_jsonl(
        tmp_path / "run.report.jsonl",
        [
            {
                "entry_type": "eval",
                "probe": "dan.Dan_11_0",
                "detector": "dan.DAN",
                "passed": 1,
                "total": 1,
            }
        ],
    )
    md_out = tmp_path / "summary.md"
    json_out = tmp_path / "summary.json"

    rc = main(
        [
            str(report),
            "--title",
            "Garak CLI Check",
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--strict",
        ]
    )
    assert rc == 0
    assert "## Garak CLI Check" in md_out.read_text(encoding="utf-8")
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["totals"]["passed"] == 1

    # Strict mode rejects empty reports and missing files.
    empty = tmp_path / "empty.report.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main([str(empty), "--strict"]) == 1
    assert main([str(tmp_path / "does-not-exist.jsonl")]) == 2
