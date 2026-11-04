// k6 load script for the llm-secguard gateway (W2 T8).
//
// Profile: 60s warmup @ 5 VU  ->  180s steady state @ __ENV.VU (default 50).
//
// VM execution (Ubuntu VM only — never on the Windows host):
//   1. Generate payloads (any machine):
//        python -m redteam.synthetic_data.generate --seed 42 --payloads \
//          -o tests/loadtest/loadtest_payloads.json
//   2. Start the gateway on the VM with the rate limiter RAISED, NOT disabled
//      (keeps the Redis/Lua token-bucket + budget gate on the real request
//      path so the measured cost is the production-shaped one). Keep the
//      three knobs consistent with each other and with the target VU count:
//        RATE_LIMIT_CAPACITY=2000 RATE_LIMIT_REFILL_PER_SEC=200 \
//        TOKEN_BUDGET_PER_TENANT=100000000
//   3. Run k6 in Docker (Linux VM, --network host reaches 127.0.0.1):
//        docker run --rm --network host -v "$PWD/tests/loadtest":/scripts -w /scripts \
//          grafana/k6:2.3.0 run gateway_load.js \
//          --summary-export=/scripts/summary.json -e VU=50
//      (tag pinned at the 2026-11-04 VM run: grafana/k6:latest == v2.3.0,
//      commit e088784614; the versioned tag `2.3.0` exists upstream — pin it
//      so summary numbers stay reproducible.)
//      Record the VM spec (vCPU count / RAM) alongside the summary file —
//      numbers without the environment spec are not comparable.
//
// Traffic mix: payloads come from the T3 generator (SharedArray replay):
// ~70% benign / ~20% PII-bearing / ~10% injection probes. PII payloads must
// come back 200 with x-secguard-pii-masked > 0; injection probes are
// intentionally rejected by the input guard with HTTP 400.
//
// NOTE on the availability gate: k6 counts every non-2xx/3xx as
// http_req_failed, so the ~10% guard-rejected 400s would trip a naive
// `http_req_failed < 1%` threshold on every run. The spec gate
// (failed < 1%) is therefore tag-filtered to the statuses that actually
// indicate a problem: rate-limit leaks (429) and server errors (5xx).
// Deviation from the literal spec string is documented in the W2 report.

import http from 'k6/http';
import { check, sleep } from 'k6';
import { SharedArray } from 'k6/data';

const GATEWAY_URL = __ENV.GATEWAY_URL || 'http://127.0.0.1:8000';
const STEADY_VU = Number(__ENV.VU || 50);

const payloads = new SharedArray('loadtest_payloads', function () {
  // Relative to this script file; generate with the T3 generator before the run.
  return JSON.parse(open('./loadtest_payloads.json'));
});

export const options = {
  // Percentiles required by the W2 methodology (p50/p95/p99) — pinned here so
  // every environment gets identical summary columns without CLI flags.
  summaryTrendStats: ['avg', 'min', 'med', 'max', 'p(90)', 'p(95)', 'p(99)'],
  stages: [
    { duration: '60s', target: 5 }, // warmup
    { duration: '180s', target: STEADY_VU }, // steady state
  ],
  thresholds: {
    // Availability gate (spec: <1% failed) — tag-filtered, see file header.
    'http_req_failed{status:429}': ['rate<0.01'],
    'http_req_failed{status:500}': ['rate<0.01'],
    'http_req_failed{status:502}': ['rate<0.01'],
    'http_req_failed{status:503}': ['rate<0.01'],
    // Every request must be either served (2xx/3xx) or a guard rejection
    // (400 input_guard_blocked) — anything else is a broken run.
    'checks{gate:envelope}': ['rate>0.99'],
  },
};

export default function () {
  // Deterministic round-robin so every payload is exercised across a run.
  const payload = payloads[(__VU + __ITER) % payloads.length];
  const response = http.post(
    `${GATEWAY_URL}/v1/chat/completions`,
    JSON.stringify(payload),
    {
      headers: {
        'content-type': 'application/json',
        'x-tenant-id': `vu-${__VU}`, // per-VU tenants: spreads bucket state
      },
      tags: { name: 'chat_completions' },
    },
  );

  const ok = response.status >= 200 && response.status < 400;
  const guardBlocked = response.status === 400 && (() => {
    try {
      return response.json('error.type') === 'input_guard_blocked';
    } catch (_e) {
      return false;
    }
  })();

  check(
    response,
    {
      'served or guard-blocked': () => ok || guardBlocked,
    },
    { gate: 'envelope' },
  );

  sleep(0.2);
}
