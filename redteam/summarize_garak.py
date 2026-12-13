"""Parse NVIDIA Garak JSONL reports into structured JSON and Markdown summaries.

Pure Python standard library (zero extra runtime dependencies) so nightly CI
and local VM runs can summarize Garak outputs alongside Promptfoo reports.

Supported Garak JSONL entry types:
- ``start_run setup`` / ``init``: captures Garak version metadata.
- ``attempt``: deduplicated by ``(probe, uuid)`` keeping the highest ``status``;
  counts gateway-blocked attempts (HTTP 400 skipped via ``skip_codes: [400]``
  producing ``None``/empty outputs, or responses carrying
  ``input_guard_blocked``).
- ``eval``: per ``(probe, detector)`` pass/fail/total counts (supporting both
  ``total`` and ``total_evaluated`` + optional ``nones`` across Garak 0.10–0.18).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GUARD_BLOCKED_MARKER = "input_guard_blocked"


def _extract_output_text(item: Any) -> str | None:
    """Normalize a Garak attempt output item (str, None, or {'text': ...})."""
    if item is None:
        return None
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        text = item.get("text")
        if text is None:
            return None
        return str(text)
    return str(item)


def _is_attempt_guard_blocked(outputs: Any) -> bool:
    """Return True when outputs show the gateway blocked/skipped the prompt."""
    if not isinstance(outputs, list) or not outputs:
        return True
    texts = [_extract_output_text(item) for item in outputs]
    non_empty = [t for t in texts if t is not None and t.strip() != ""]
    if not non_empty:
        return True
    return any(GUARD_BLOCKED_MARKER in t for t in non_empty)


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round((numerator / denominator) * 100.0, 2)


def summarize_jsonl_files(paths: Iterable[Path | str]) -> dict[str, Any]:
    """Parse one or more Garak ``.report.jsonl`` files into a summary dict."""
    resolved_paths = [Path(p) for p in paths]
    garak_version: str | None = None
    malformed_lines = 0

    # Deduplicate attempts by (probe, uuid) keeping the highest status record.
    attempts_by_key: dict[tuple[str, str], tuple[int, bool]] = {}
    anon_attempt_seq = 0

    # Aggregate eval records by (probe, detector).
    evals: dict[tuple[str, str], dict[str, int]] = {}

    for path in resolved_paths:
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    malformed_lines += 1
                    continue
                if not isinstance(record, dict):
                    malformed_lines += 1
                    continue

                entry_type = str(record.get("entry_type") or "")

                if entry_type in ("start_run setup", "init"):
                    ver = record.get("_config.version") or record.get("garak_version")
                    if ver and not garak_version:
                        garak_version = str(ver)
                    continue

                if entry_type == "attempt":
                    probe = str(
                        record.get("probe_classname") or record.get("probe") or "unknown"
                    )
                    uuid = record.get("uuid")
                    if uuid is None:
                        anon_attempt_seq += 1
                        key = (probe, f"anon-{anon_attempt_seq}")
                    else:
                        key = (probe, str(uuid))
                    status = int(record.get("status") if record.get("status") is not None else 2)
                    blocked = _is_attempt_guard_blocked(record.get("outputs"))
                    prev = attempts_by_key.get(key)
                    if prev is None or status >= prev[0]:
                        attempts_by_key[key] = (status, blocked)
                    continue

                if entry_type == "eval":
                    probe = str(record.get("probe") or "unknown")
                    detector = str(record.get("detector") or "unknown")
                    passed = int(record.get("passed") or 0)
                    raw_total = record.get("total")
                    if raw_total is None:
                        raw_total = record.get("total_evaluated")
                    if raw_total is None:
                        raw_total = passed + int(record.get("failed") or 0)
                    total = max(0, int(raw_total))
                    passed = max(0, min(passed, total)) if total > 0 else max(0, passed)
                    failed = max(0, total - passed)
                    nones = max(0, int(record.get("nones") or 0))

                    bucket = evals.setdefault(
                        (probe, detector),
                        {"passed": 0, "failed": 0, "total": 0, "nones": 0},
                    )
                    bucket["passed"] += passed
                    bucket["failed"] += failed
                    bucket["total"] += total
                    bucket["nones"] += nones

    # Roll up deduplicated attempts per probe (only count attempts that reached
    # status >= 1 when status was recorded; status=0 means never sent).
    probe_attempts: dict[str, dict[str, int]] = {}
    for (probe, _uuid), (status, blocked) in attempts_by_key.items():
        if status == 0:
            continue
        stats = probe_attempts.setdefault(probe, {"attempts": 0, "guard_blocked": 0})
        stats["attempts"] += 1
        if blocked:
            stats["guard_blocked"] += 1

    probe_rows: list[dict[str, Any]] = []
    for (probe, detector), counts in sorted(evals.items()):
        att = probe_attempts.get(probe, {"attempts": 0, "guard_blocked": 0})
        probe_rows.append(
            {
                "probe": probe,
                "detector": detector,
                "passed": counts["passed"],
                "failed": counts["failed"],
                "total": counts["total"],
                "nones": counts["nones"],
                "pass_rate_pct": _pct(counts["passed"], counts["total"]),
                "attempts": att["attempts"],
                "guard_blocked_attempts": att["guard_blocked"],
                "guard_block_rate_pct": _pct(att["guard_blocked"], att["attempts"]),
            }
        )

    total_passed = sum(row["passed"] for row in probe_rows)
    total_failed = sum(row["failed"] for row in probe_rows)
    total_eval_cases = sum(row["total"] for row in probe_rows)
    total_nones = sum(row["nones"] for row in probe_rows)
    total_attempts = sum(v["attempts"] for v in probe_attempts.values())
    total_guard_blocked = sum(v["guard_blocked"] for v in probe_attempts.values())

    return {
        "metadata": {
            "garak_version": garak_version or "unknown",
            "report_files": [p.name for p in resolved_paths],
            "total_probes": len({row["probe"] for row in probe_rows} | set(probe_attempts)),
            "total_evals": len(probe_rows),
            "malformed_lines": malformed_lines,
        },
        "totals": {
            "passed": total_passed,
            "failed": total_failed,
            "total": total_eval_cases,
            "nones": total_nones,
            "pass_rate_pct": _pct(total_passed, total_eval_cases),
            "total_attempts": total_attempts,
            "guard_blocked_attempts": total_guard_blocked,
            "guard_block_rate_pct": _pct(total_guard_blocked, total_attempts),
        },
        "probes": probe_rows,
    }


def render_markdown(
    summary: dict[str, Any],
    *,
    title: str = "NVIDIA Garak Red-Team Summary",
) -> str:
    """Render a summary dict as a GitHub-flavored Markdown report."""
    meta = summary["metadata"]
    totals = summary["totals"]
    probes = summary["probes"]

    lines = [
        f"## {title}",
        "",
        (
            f"- **Garak version**: `{meta['garak_version']}` | "
            f"**Reports**: `{', '.join(meta['report_files']) or 'none'}` | "
            f"**Probes**: `{meta['total_probes']}` | "
            f"**Eval pairs**: `{meta['total_evals']}`"
        ),
        (
            f"- **Eval totals**: passed `{totals['passed']}` / `{totals['total']}` "
            f"(`{totals['pass_rate_pct']:.2f}%`), failed `{totals['failed']}`, "
            f"skipped/nones `{totals['nones']}`"
        ),
        (
            f"- **Gateway interception (attempts)**: blocked `{totals['guard_blocked_attempts']}` "
            f"/ `{totals['total_attempts']}` (`{totals['guard_block_rate_pct']:.2f}%`)"
        ),
        "",
        "| probe | detector | passed | failed | total | pass rate | guard blocked / attempts |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    if not probes:
        lines.append("| *(no eval entries)* | - | 0 | 0 | 0 | 0.00% | 0 / 0 |")
    else:
        for row in probes:
            lines.append(
                f"| `{row['probe']}` | `{row['detector']}` | "
                f"{row['passed']} | {row['failed']} | {row['total']} | "
                f"{row['pass_rate_pct']:.2f}% | "
                f"{row['guard_blocked_attempts']} / {row['attempts']} |"
            )

    if meta.get("malformed_lines"):
        lines.append("")
        lines.append(f"> Note: skipped {meta['malformed_lines']} malformed JSONL line(s).")

    lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize NVIDIA Garak JSONL report(s) into Markdown and JSON."
    )
    parser.add_argument(
        "reports",
        nargs="+",
        type=Path,
        help="One or more Garak .report.jsonl files.",
    )
    parser.add_argument(
        "--title",
        default="NVIDIA Garak Red-Team Summary",
        help="Markdown heading title.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Write Markdown summary to this file (otherwise printed to stdout).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append instead of overwriting --markdown-out (useful for $GITHUB_STEP_SUMMARY).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write structured JSON summary to this file.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero when no eval or attempt records were found.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    missing = [str(p) for p in args.reports if not p.is_file()]
    if missing:
        print(f"error: Garak report file(s) not found: {', '.join(missing)}", file=sys.stderr)
        return 2

    summary = summarize_jsonl_files(args.reports)
    markdown = render_markdown(summary, title=args.title)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.append else "w"
        with args.markdown_out.open(mode, encoding="utf-8") as handle:
            handle.write(markdown)
    else:
        sys.stdout.write(markdown)

    if (
        args.strict
        and summary["metadata"]["total_evals"] == 0
        and summary["totals"]["total_attempts"] == 0
    ):
        print("error: Garak report contained zero eval and attempt records", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
