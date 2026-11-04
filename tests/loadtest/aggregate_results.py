#!/usr/bin/env python3
"""Aggregate k6 matrix summaries + guard_latency histograms into a report table.

Run on the VM after the matrix driver (/tmp/k6_matrix.sh) finishes:
    python3 /tmp/aggregate_results.py
"""
import json
import re
from pathlib import Path

RESULTS = Path("/home/nijika/apps/llm-secguard/tests/loadtest/results")


def load_summary(name):
    d = json.load(open(RESULTS / f"summary_{name}.json", encoding="utf-8"))
    m = d["metrics"]
    return {
        "name": name,
        "p50": m["http_req_duration"]["med"],
        "p95": m["http_req_duration"]["p(95)"],
        "p99": m["http_req_duration"]["p(99)"],
        "rps": m["http_reqs"]["rate"],
        "failed_rate": m["http_req_failed"].get("value", 0),
        "checks": m["checks"].get("value", 0),
        "reqs": m["http_reqs"]["count"],
    }


def threshold_verdicts(name):
    """Parse the k6 stdout THRESHOLDS block into (metric, expr, value, ok)."""
    text = (RESULTS / f"k6_stdout_{name}.txt").read_text(encoding="utf-8", errors="replace")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    out = []
    metric = None
    for line in clean.splitlines():
        mm = re.match(r"\s*(http_req_failed\{[^}]+\}|checks\{[^}]+\})\s*$", line)
        if mm:
            metric = mm.group(1)
            continue
        mm = re.match(r"\s*([✓✗])\s*'([^']+)'(?:\s+rate=([\d.]+%?))?", line)
        if mm and metric:
            out.append((metric, mm.group(2), mm.group(3), mm.group(1) == "✓"))
            metric = None
    return out


def histogram_quantiles(before_txt, after_txt, guard):
    """Diff prometheus histogram buckets between snapshots, return quantiles (ms)."""

    def buckets(path):
        b = {}
        for line in open(path, encoding="utf-8"):
            mm = re.match(
                r'llm_gateway_guard_latency_seconds_bucket\{[^}]*guard="(\w+)"[^}]*le="([^"]+)"\}\s+([\d.eE+]+)',
                line,
            )
            if mm and mm.group(1) == guard:
                b[mm.group(2)] = float(mm.group(3))
        return b

    b_before = buckets(before_txt)
    b_after = buckets(after_txt)
    delta = {}
    for le, v_after in b_after.items():
        delta[le] = max(0.0, v_after - b_before.get(le, 0.0))
    # Cumulative buckets: the top bucket equals the total observation count.
    total = max(delta.values()) if delta else 0.0
    if total <= 0:
        return None
    finite = sorted((float(le), v) for le, v in delta.items() if le != "+Inf")

    def q(p):
        target = total * p
        for upper, cumulative in finite:
            if cumulative >= target:
                return upper * 1000.0  # seconds -> ms
        return None

    def count_of(path):
        for line in open(path, encoding="utf-8"):
            mm = re.match(
                r'llm_gateway_guard_latency_seconds_count\{[^}]*guard="(\w+)"\}\s+([\d.eE+]+)',
                line,
            )
            if mm and mm.group(1) == guard:
                return float(mm.group(2))
        return 0.0

    return {
        "samples": count_of(after_txt) - count_of(before_txt),
        "p50_ms": q(0.5),
        "p95_ms": q(0.95),
        "p99_ms": q(0.99),
    }


def main():
    print("=== per-round summary (k6 end-of-test, 60s warmup + 180s steady) ===")
    print(f"{'round':<22}{'p50':>8}{'p95':>8}{'p99':>8}{'RPS':>9}{'fail%':>8}{'checks%':>9}{'reqs':>8}")
    rows = []
    for f in sorted(RESULTS.glob("summary_*.json")):
        name = f.stem.replace("summary_", "")
        try:
            s = load_summary(name)
        except Exception as e:
            print(name, "parse error:", e)
            continue
        rows.append(s)
        print(
            f"{name:<22}{s['p50']:>8.2f}{s['p95']:>8.2f}{s['p99']:>8.2f}"
            f"{s['rps']:>9.2f}{s['failed_rate']*100:>8.2f}{s['checks']*100:>9.2f}{s['reqs']:>8}"
        )
    for prof in ("A", "D"):
        rs = [r for r in rows if r["name"].startswith(f"profile{prof}_vu20_")]
        if len(rs) == 3:

            def avg(k, rs=rs):
                return sum(r[k] for r in rs) / len(rs)

            print(
                f"MEAN profile{prof}_vu20: p50={avg('p50'):.2f} p95={avg('p95'):.2f} "
                f"p99={avg('p99'):.2f} rps={avg('rps'):.2f} fail%={avg('failed_rate')*100:.2f}"
            )

    print("\n=== threshold verdicts ===")
    stdout_files = sorted(RESULTS.glob("k6_stdout_*.txt"))
    verdict_lists = {
        f.stem.replace("k6_stdout_", ""): threshold_verdicts(f.stem.replace("k6_stdout_", ""))
        for f in stdout_files
    }
    for name, verdicts in verdict_lists.items():
        bad = [v for v in verdicts if not v[3]]
        if bad:
            print(f"{name}: FAILURES -> {bad}")
    ok_count = sum(1 for verdicts in verdict_lists.values() for v in verdicts if v[3])
    total_count = sum(len(verdicts) for verdicts in verdict_lists.values())
    print(f"thresholds overall: {ok_count}/{total_count} passed")

    print("\n=== guard_latency histograms (D rounds, bucket diffs) ===")
    for f in sorted(RESULTS.glob("metrics_*_after.txt")):
        name = f.stem.replace("metrics_", "").replace("_after", "")
        before = RESULTS / f"metrics_{name}_before.txt"
        if not before.exists():
            continue
        for guard in ("input", "output"):
            q = histogram_quantiles(str(before), str(f), guard)
            if q and q["samples"] > 0:
                print(
                    f"{name} {guard}: samples={q['samples']:.0f} "
                    f"p50={q['p50_ms']:.2f}ms p95={q['p95_ms']:.2f}ms p99={q['p99_ms']:.2f}ms"
                )
            else:
                print(f"{name} {guard}: no samples in window")


if __name__ == "__main__":
    main()
