# llm-secguard

High-concurrency AI security gateway and automated red-team evaluation platform.
This milestone (W1, tasks 1-4) ships the OpenAI-compatible reverse-proxy core:
primary/backup fallback with per-candidate soft circuit breakers, plus a built-in
mock backend for zero-cost local runs.

## Quickstart

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install fastapi uvicorn httpx pydantic-settings
pip install pytest pytest-asyncio respx ruff   # dev tools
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
python -m pytest
python -m ruff check .
```

## API

- `POST /v1/chat/completions` — OpenAI-compatible chat completions proxy (non-streaming).
  Retries on connection errors, timeouts, upstream 5xx and 429; upstream 4xx is
  returned to the client untouched. All candidates failing yields `502`.
- `GET /healthz` — liveness plus per-candidate circuit-breaker state.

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
| `GATEWAY_API_KEY` | Reserved for gateway client auth (not enforced yet). |

## Roadmap

W1 tasks 5-8 (Redis rate limiting, PostgreSQL audit, OpenTelemetry, full test
suite) mount at points marked with `TODO` comments in `app/main.py`.
