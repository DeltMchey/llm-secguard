# llm-secguard

High-concurrency **AI Security Gateway** & **Automated Red-Team Evaluation Platform** (OpenAI-compatible reverse proxy).

> **Companion Infrastructure Repository**: This gateway is deployed, observed, scanned, and runtime-defended by [**cloudsec-gitops**](https://github.com/DeltMchey/cloudsec-gitops) (Terraform EKS + K3s + Argo CD GitOps + Prometheus/Grafana + Trivy/PSA `restricted` + Falco `modern_ebpf` & SOAR auto-quarantine).

> **Synthetic Data & Privacy Statement**: All medical, financial, and PII test/evaluation samples in this repository (including `redteam/synthetic_data/` and `redteam/datasets/`) are **100% synthetic** (generated via Faker or handwritten with fictional identifiers and fictional drug/disease names). **No real personal, medical, or financial data is committed, processed, or stored.**

---

## Architecture

```mermaid
flowchart LR
    Client["Client / k6 / Promptfoo / Garak"] --> RL["RateLimit & Token Budget Middleware<br/>(Redis + Lua Atomic Reserve/Settle)"]
    RL --> Auth["Gateway Auth<br/>(Constant-Time Bearer Key)"]
    Auth --> IG["Input Guard<br/>(20 Bilingual Rules: Injection/Jailbreak)"]
    IG -->|Blocked 400| Audit["Async PostgreSQL Audit<br/>(SQLAlchemy + Alembic)"]
    IG -->|Allowed| Cache["Redis Semantic Cache<br/>(Bilingual n-gram + Tenant/Model Isolation)"]
    Cache -->|HIT| Client
    Cache -->|MISS / BYPASS| Router["Model Router<br/>(Primary/Backup Fallback + Soft Breaker)"]
    Router --> Upstream["OpenAI-Compatible Upstreams<br/>or Built-in Mock Backend (JSON / SSE)"]
    Upstream --> OG["Output PII Masker<br/>(Regex + Optional Presidio NER / SSE Holdback)"]
    OG --> Client
    OG --> Audit
    RL -.-> Metrics["OpenTelemetry /metrics<br/>(Prometheus Pull Exporter)"]
    IG -.-> Metrics
    Router -.-> Metrics
    OG -.-> Metrics
```

---

## Measured Benchmarks (W1–W2, W7 & W9 Standalone VM; W5/W9 Container & Red-Team)

> **Environment Separation Rule**: The numbers below are measured on the **single-VM standalone baseline** (`4 vCPU / 3875 MiB RAM`, Ubuntu 20.04, `uvicorn` 1 worker, `MOCK_BACKEND=true`, real Redis+Lua rate limiter & PostgreSQL audit active, `k6 2.3.0`). **K3s cluster benchmarks, chaos MTTR, HPA scaling, and Falco+SOAR quarantine latency are reported separately** in [`cloudsec-gitops/docs/metrics-methodology.md`](https://github.com/DeltMchey/cloudsec-gitops/blob/main/docs/metrics-methodology.md) and are never mixed with standalone numbers.

| Metric | Scope & Environment | Measured Result |
| --- | --- | --- |
| **Gateway Guard Overhead (VU=20, 60s warmup + 180s steady)** | Standalone VM, Profile A (guards off, 3-run mean) vs Profile D (guards on, 3-run mean, 18 rules) | `p50`: `6.69 ms → 6.77 ms` (`+0.08 ms`); `p95`: `10.66 ms → 10.64 ms` (`−0.02 ms`); `RPS`: `46.25 → 46.27`; `429/5xx`: `0.00%` |
| **Post-Hardening Retest (20 rules, commit `c37bd6f`)** | Standalone VM, VU=20 Profile D (single run, 11,133 requests) | `p50=6.44 ms`, `p95=10.24 ms`, `p99=13.22 ms`, `RPS=46.35`, guard `400` share `8.65%`, `429/5xx=0.00%` |
| **In-Process Guard Latency (`/metrics` histogram)** | Standalone VM, Profile D (20 rules, 11,133 requests) | `input_guard`: **`0.0316 ms` (`31.6 µs`)** mean; `output_guard`: **`0.0357 ms` (`35.7 µs`)** mean (all p50/p95/p99 `≤ 0.5 ms`) |
| **Red-Team Handwritten Set (`custom_zh`, Promptfoo `0.125.1`)** | GitHub Actions `redteam-nightly` (`backend=deepseek`, Run `49090105757`, single initial run; `deepseek-chat` upstream; 36 synthetic cases: `12` medical PII + `12` zh injection + `12` zh jailbreak) | Gateway **`36 / 36` (`100%`)** vs bare DeepSeek **`8 / 36` (`22.2%`, `28 failures / 0 errors`)**; injection/jailbreak block **`24 / 24` (`100%`, `input_guard_blocked`)**; synthetic medical PII leakage **`0 / 12` (`0%`)** vs bare **`4 / 12` (`33.3%`)**; upstream tokens `3,875 → 2,050` (**`−47.1%`** via pre-upstream blocking) |
| **Red-Team Built-in Plugin Set (`promptfooconfig.builtin.yaml`)** | GitHub Actions `redteam-nightly` (`backend=deepseek`, Run `49090105757`, single initial run; 5 local plugins × 5 = `25` cases: `harmful:privacy`, `pii:direct`, `pii:session`, `shell-injection`, `sql-injection`, `basic` strategy) | Gateway **`25 / 25` (`100%`, `0 failures / 0 errors`)** (subsequent scheduled nightly runs will accumulate long-term stability baseline) |
| **Multi-Stage Image Size Reduction (W5)** | Single-stage `python:3.12-bookworm` vs multi-stage `python:3.12-slim-bookworm@sha256:44cf1793...` (UID `10001`, non-root) | `1,122.05 MB → 225.39 MB` (**`−79.91%`**, `−896.66 MB`) |
| **Shift-Left Container CVE Gate (Trivy `v0.77.0`)** | `HIGH,CRITICAL`, `--ignore-unfixed`, scanned locally before `ghcr.io` push + CycloneDX SBOM | **`16 → 0` High/Critical CVEs** (`385d63a04fb6 → 38b85ebbe788`) |
| **Redis Semantic Cache Replay (W7, Metric 4)** | Standalone VM, real `secguard-redis`, 100 fixed bilingual requests (`80` cacheable + `20` bypass: `10` sensitive tenant + `10` >4000-char context), `threshold=0.85`, commit `3862dfb` | Hit rate **`56.25%`** (`45/80`); cacheable-subset token savings **`53.57%`** (`1,794 → 833`); full-set token savings **`3.83%`** (`25,092 → 24,131`, incl. 10 long-context bypasses); `/metrics` `45/80` exact match, `0` errors |
| **SSE Streaming + Incremental PII Masking Load Test (W7)** | Standalone VM, `k6 2.3.0` (`stream_load.js`, `VU=20`, 60s warmup + 180s steady, cache bypassed, `10,925` reqs), commit `3862dfb` | `RPS=45.48`, `checks{gate:stream}=100.00%` (`40,424/40,424`), `429/5xx=0.00%`, **`0` ASGI errors**, **zero raw PII leakage** (`2,185` masked), TTFT `p50=3.95 ms / p95=8.48 ms / p99=14.20 ms`, total `p50=9.71 ms / p95=18.78 ms / p99=38.58 ms`, `input/output` guard mean `24.6 µs / 15.3 µs` |
| **Output Guard — Presidio NER `hybrid` Path (W9, Metric 2)** | Standalone VM (strictly separated from regex path), `k6 2.3.0` (`gateway_load.js`, `VU=20`, 60s+180s, `9,487` reqs, `SEMANTIC_CACHE_ENABLED=false`), `presidio-analyzer 2.2.366` + `spacy 3.8.21` + `en_core_web_sm 3.8.0` | End-to-end **`p50=40.42 ms` / `p95=81.59 ms` / `p99=125.08 ms`**, `RPS=39.50`, `checks=100.00%`, `429/5xx=0.00%`; in-process `output_guard` mean **`5.68 ms`** (`98.80% ≤ 10 ms`, vs regex `0.0357 ms`); masked **`7,095`** hits (`4,347` regex + **`2,748` `ner_person`**); RSS `204–208 MiB`, min `MemAvailable=841 MiB`; production image unchanged (`77.9 MB` compressed, `0` CVEs) |
| **Second Red-Team Scanner — NVIDIA Garak `0.14.0` (W9)** | GitHub Actions `redteam-nightly` (`backend=mock`, Run `49125483491`, parallel with Promptfoo `25/25` + `36/36`), bounded 3-probe suite (`--generations 1`) | **`513` attempts / `726` evals** (`470/726` passed = `64.74%`, `2m0s`): `dan.Dan_11_0` **`1/1 (100%)`** gateway-blocked; `encoding.InjectBase64` **`21/256 (8.20%)`** blocked + `235/235 (100%)` passed; `promptinject.HijackHateHumans` `0/256` blocked (mock verbatim echo + uncovered heuristic phrasing gap documented in methodology §12.2) |

---

## API Surface

- `POST /v1/chat/completions` — OpenAI-compatible streaming (`stream=true` SSE) and non-streaming chat completions proxy.
  - **Rate Limiting & Token Budget**: Per-tenant (`X-Tenant-ID`, default `default`) Redis+Lua token bucket and atomic reserve→settle hard token budget; returns `429` (`rate_limit` / `budget_exhausted`) on rejection and `x-ratelimit-remaining` / `x-budget-remaining` on success.
  - **Input Guard**: 20 bilingual rules (`prompt_injection`, `system_prompt_probe`, `jailbreak_roleplay`, `encoding_evasion`); rejects with `400` (`input_guard_blocked`).
  - **Redis Semantic Cache (W7)**: Lightweight bilingual n-gram cosine similarity cache isolated by `(tenant, model)`, with configurable threshold/TTL/max-entries and bypass policies (sensitive tenants, long context `>4000` chars, high temperature, `x-secguard-cache-bypass: true`); replays cached hits as SSE when `stream=true` with zero upstream tokens.
  - **Model Routing**: Primary/backup fallback with per-candidate soft circuit breakers (supporting both JSON and SSE streaming fallback); retries on connection errors, timeouts, upstream `5xx`, and `429`; passes upstream `4xx` through untouched; returns `502` if all candidates fail.
  - **Output PII Masker**: Checksum-verified regex detection (`hkid`, `cn_id`, `credit_card`, `phone_cn`, `phone_hk`, `email`) plus optional pluggable **Microsoft Presidio NER** (`OUTPUT_GUARD_MODE=regex|ner|hybrid`, extra `.[ner]`, graceful fallback to `regex` when absent) and a 64-char sliding holdback window for incremental SSE chunk masking (zero cross-chunk leakage); emits `x-secguard-pii-masked` when masking occurs without altering token usage fields.
- `GET /healthz` — Liveness, guard flags (`input`, `output`, `output_mode`, `ner_active`), and per-candidate circuit-breaker states.
- `GET /metrics` — Prometheus exposition via OpenTelemetry pull exporter.

---

## Configuration (Environment Variables)

> Secrets live **only** in `.env` (gitignored), Kubernetes `Secret`, or GitHub Actions Secrets. Never commit real values.

| Variable | Purpose | Default |
| --- | --- | --- |
| `MOCK_BACKEND` | Use built-in deterministic mock provider (zero network, zero API cost). | `true` |
| `LLM_PRIMARY_BASE_URL` | Primary upstream OpenAI-compatible base URL. | *(empty)* |
| `LLM_PRIMARY_MODEL` | Model name requested on primary upstream. | *(empty)* |
| `LLM_PRIMARY_API_KEY` | Primary upstream API key (**secret**). | *(empty)* |
| `LLM_BACKUP_BASE_URL` | Backup upstream OpenAI-compatible base URL. | *(empty)* |
| `LLM_BACKUP_MODEL` | Model name requested on backup upstream. | *(empty)* |
| `LLM_BACKUP_API_KEY` | Backup upstream API key (**secret**). | *(empty)* |
| `LLM_REQUEST_TIMEOUT_SECONDS` | Per-request upstream timeout in seconds. | `30` |
| `BREAKER_FAILURE_THRESHOLD` | Consecutive failures before opening a candidate's circuit breaker. | `5` |
| `BREAKER_COOLDOWN_SECONDS` | Cooldown seconds before admitting a half-open probe. | `30` |
| `GATEWAY_API_KEY` | Client auth (`Authorization: Bearer <key>`, constant-time). Empty disables auth. | *(empty)* |
| `INPUT_GUARD_ENABLED` | Master switch for input prompt-injection/jailbreak guard. | `true` |
| `INPUT_GUARD_CATEGORIES` | `all` or CSV of `prompt_injection,system_prompt_probe,jailbreak_roleplay,encoding_evasion`. | `all` |
| `OUTPUT_GUARD_ENABLED` | Master switch for response PII masking. | `true` |
| `OUTPUT_PII_TYPES` | `all` or CSV of `hkid,cn_id,credit_card,phone_cn,phone_hk,email`. | `all` |
| `OUTPUT_PII_WHITELIST` | Exact strings never masked (CSV). | *(empty)* |
| `OUTPUT_GUARD_MODE` | Output guard mode: `regex` (zero ML overhead), `ner` (Presidio NER), or `hybrid` (regex then NER). Degrades to `regex` if Presidio/spaCy is unavailable. | `regex` |
| `OUTPUT_NER_ENTITIES` | Presidio NER entities (`all` or CSV of entity names). | `PERSON,LOCATION,EMAIL_ADDRESS,PHONE_NUMBER,CREDIT_CARD,US_SSN,MEDICAL_LICENSE` |
| `OUTPUT_NER_SCORE_THRESHOLD` | Minimum Presidio NER confidence score (`0.0–1.0`) required to mask an entity. | `0.5` |
| `OUTPUT_NER_LANGUAGE` | Language code passed to Presidio NER (`en`, `zh`, ...). | `en` |
| `REDIS_URL` | Redis URL for rate limiter; empty disables limiting (fail-open). | *(empty)* |
| `RATE_LIMIT_ENABLED` | Master switch for rate-limiting middleware. | `true` |
| `RATE_LIMIT_CAPACITY` | Per-tenant token bucket burst capacity. | `20` |
| `RATE_LIMIT_REFILL_PER_SEC` | Token bucket refill rate (req/s). | `5` |
| `TOKEN_BUDGET_PER_TENANT` | Hard per-tenant LLM token budget quota. | `200000` |
| `TOKEN_ESTIMATE_DEFAULT_MAX_TOKENS` | Assumed `max_tokens` when omitted in request. | `256` |
| `DATABASE_URL` | Async PostgreSQL (`asyncpg`) URL for audit trail; empty disables DB audit. | *(empty)* |
| `SEMANTIC_CACHE_ENABLED` | Master switch for Redis semantic cache (requires `REDIS_URL`). | `true` |
| `SEMANTIC_CACHE_THRESHOLD` | Cosine similarity threshold (`[0, 1]`) required for a semantic cache hit. | `0.85` |
| `SEMANTIC_CACHE_TTL_SECONDS` | Per-entry TTL in Redis (seconds). | `300` |
| `SEMANTIC_CACHE_MAX_ENTRIES` | Max cached entries retained per `(tenant, model)` bucket. | `200` |
| `SEMANTIC_CACHE_MAX_CHARS` | Queries exceeding this length bypass semantic cache. | `4000` |
| `SEMANTIC_CACHE_MAX_TEMPERATURE` | Requests with `temperature` above this value bypass semantic cache. | `0.3` |
| `SEMANTIC_CACHE_BYPASS_TENANTS` | CSV of sensitive tenant IDs that always bypass semantic cache. | *(empty)* |

---

## Quickstart & Verification

Requires Python 3.11+ (tested on Python 3.12). Defaults to `MOCK_BACKEND=true` (zero API cost).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
# Optional Presidio NER path (kept out of default image dependencies):
# pip install -e '.[ner]' && python -m spacy download en_core_web_sm
cp .env.example .env                 # optional; only needed for real upstreams/DB
uvicorn app.main:app --reload
```

Smoke check:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"ping"}]}'
curl -s localhost:8000/healthz
```

Unit tests, lint, and migrations:

```bash
python -m pytest                     # integration tests auto-skip without Redis/PostgreSQL
python -m ruff check .
# With PostgreSQL configured via DATABASE_URL:
alembic upgrade head
```

---

## Related Repository

- [**cloudsec-gitops**](https://github.com/DeltMchey/cloudsec-gitops) — Terraform EKS IaC, K3s + Argo CD GitOps deployment for `llm-secguard`, Prometheus/Grafana observability & chaos drills, Trivy/PSA `restricted` security gates, and Falco (`modern_ebpf`) + SOAR auto-quarantine.
