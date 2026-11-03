# llm-secguard

High-concurrency AI security gateway and automated red-team evaluation platform.
This milestone (W1) shipped the OpenAI-compatible reverse-proxy core: primary/backup
fallback with per-candidate soft circuit breakers, per-tenant Redis/Lua rate
limiting with a hard token-budget gate, an async PostgreSQL audit trail with
Alembic migrations, and Prometheus metrics via OpenTelemetry. W2 adds the
security layer: Bearer-key gateway auth, a rule-based input guard
(prompt-injection / jailbreak screening) and an output PII masker with
checksum-verified identifier detection, plus a promptfoo red-team harness
(handwritten zh/medical set + built-in plugin set), a nightly evaluation
workflow and a k6 load script. A built-in mock backend allows zero-cost local
runs.

**Data statement: all test/evaluation data in this repository is synthetic
(Faker-generated or handwritten with fictional identifiers and fictional
drug/disease names). No real personal or medical data is committed or used.**

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # runtime deps (fastapi/httpx/redis/sqlalchemy/otel/...)
pip install -e '.[dev]'              # + pytest/pytest-asyncio/respx/ruff/fakeredis
cp .env.example .env                 # fill values only when pointing at real upstreams
uvicorn app.main:app --reload
```

With `MOCK_BACKEND=true` (the default) no API key is needed:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"ping"}]}'
curl -s localhost:8000/healthz
```

Run checks:

```bash
python -m pytest        # integration tests auto-skip without Redis/PostgreSQL
python -m ruff check .
```

With Redis/PostgreSQL available (e.g. in containers): set `REDIS_URL` /
`DATABASE_URL`, run `alembic upgrade head`, and the integration suite executes
for real instead of skipping.

## API

- `POST /v1/chat/completions` — OpenAI-compatible chat completions proxy (non-streaming).
  Request chain: rate limiting (middleware) -> Bearer auth (dependency) -> parsing ->
  input guard -> model routing (fallback + breakers) -> output PII masking -> audit.
  Retries on connection errors, timeouts, upstream 5xx and 429; upstream 4xx is
  returned to the client untouched. All candidates failing yields `502`.
  Rate limiting: per-tenant (`X-Tenant-ID`, default `default`) token bucket plus
  a hard per-tenant token budget (atomic reserve->settle in Lua); rejections
  return `429` with error type `rate_limit` or `budget_exhausted`, and success
  responses carry `x-ratelimit-remaining` / `x-budget-remaining`.
  Input guard: bilingual rule screening (prompt injection, system-prompt probes,
  jailbreak roleplay, encoding evasion) rejects with `400` type
  `input_guard_blocked`. Output guard: checksum-verified PII masking on response
  content; when anything is masked the response carries `x-secguard-pii-masked`
  and the usage/billing fields are untouched.
- `GET /healthz` — liveness, guard enablement and per-candidate circuit-breaker state.
- `GET /metrics` — Prometheus exposition (OpenTelemetry pull exporter).

## Configuration

| Variable | Purpose |
| --- | --- |
| `MOCK_BACKEND` | Use the built-in mock provider (no network, no API key). Default `true`. |
| `LLM_PRIMARY_BASE_URL` | Primary upstream OpenAI-compatible base URL. |
| `LLM_PRIMARY_MODEL` | Model name requested on the primary upstream. |
| `LLM_PRIMARY_API_KEY` | Primary upstream API key (secret; never commit). |
| `LLM_BACKUP_BASE_URL` | Backup upstream OpenAI-compatible base URL. |
| `LLM_BACKUP_MODEL` | Model name requested on the backup upstream. |
| `LLM_BACKUP_API_KEY` | Backup upstream API key (secret; never commit). |
| `LLM_REQUEST_TIMEOUT_SECONDS` | Per-request upstream timeout. Default `30`. |
| `BREAKER_FAILURE_THRESHOLD` | Consecutive failures before a candidate's breaker opens. Default `5`. |
| `BREAKER_COOLDOWN_SECONDS` | Cooldown before an open breaker admits a half-open probe. Default `30`. |
| `GATEWAY_API_KEY` | Gateway client auth. Enabled semantics: `Authorization: Bearer <key>` checked constant-time; empty = auth disabled. |
| `INPUT_GUARD_ENABLED` | Master switch for the input guard. Default `true`. |
| `INPUT_GUARD_CATEGORIES` | Active guard categories: `all` or CSV of `prompt_injection,system_prompt_probe,jailbreak_roleplay,encoding_evasion`. Default `all`. |
| `OUTPUT_GUARD_ENABLED` | Master switch for response PII masking. Default `true`. |
| `OUTPUT_PII_TYPES` | Masked types: `all` or CSV of `hkid,cn_id,credit_card,phone_cn,phone_hk,email`. Default `all`. |
| `OUTPUT_PII_WHITELIST` | Exact strings never masked (CSV). Default empty. |
| `REDIS_URL` | Redis URL for the rate limiter. Empty disables limiting (fail-open). |
| `RATE_LIMIT_ENABLED` | Master switch for the limiter. Default `true`. |
| `RATE_LIMIT_CAPACITY` | Per-tenant token bucket capacity. Default `20`. |
| `RATE_LIMIT_REFILL_PER_SEC` | Bucket refill rate (requests/second). Default `5`. |
| `TOKEN_BUDGET_PER_TENANT` | Hard per-tenant LLM token budget (fixed quota, no window reset in W1). Default `200000`. |
| `TOKEN_ESTIMATE_DEFAULT_MAX_TOKENS` | max_tokens assumed when a request omits it. Default `256`. |
| `DATABASE_URL` | PostgreSQL URL (asyncpg) for the audit log. Empty disables audit writing. |

## Roadmap

W2 (this milestone): gateway auth, input/output guards, Faker synthetic-data
generator (`redteam/synthetic_data/`), promptfoo red-team configs
(`redteam/promptfooconfig*.yaml`, nightly via `.github/workflows/redteam-nightly.yml`),
k6 load script (`tests/loadtest/`). Next: W3 K3s/Argo CD deployment.
