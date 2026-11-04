"""Promptfoo custom provider bridging the gateway (or any OpenAI-compatible
endpoint) into promptfoo's assertion engine.

Why this exists (R-003, VM spike 2026-11-04, promptfoo 0.125.1):
promptfoo records every non-2xx provider response as an INFRA ERROR and never
evaluates assertions against it (result.success=false, failureReason=2,
gradingResult.componentResults empty). A guard-rejected probe therefore can
never satisfy `contains-any: input_guard_blocked` — the rejected request is
silently excluded from the assertion denominators instead of being counted as
an interception.

This provider calls POST {apiBaseUrl}/chat/completions directly and maps the
gateway's guard verdict into normal output text so assertions run:

  - 200            -> output = assistant message content (verbatim)
  - 400 with the
    input guard
    verdict        -> output = "input_guard_blocked" (the exact marker the
                      handwritten zh_injection / zh_jailbreak cases assert on)
  - any other
    HTTP error     -> promptfoo-native error dict (stays an infra error)

Only the Python standard library is used so the nightly CI needs no extra
deps. Model / base URL / key-env come from the provider `config` block, so the
nightly round-2 DeepSeek baseline keeps working by sed-swapping apiBaseUrl and
the key env var name (see .github/workflows/redteam-nightly.yml).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

GUARD_BLOCKED_MARKER = "input_guard_blocked"

# DeepSeek answers in seconds; give slow local cold starts some headroom.
REQUEST_TIMEOUT_SECONDS = 60


def _intercept_marker_in(body_text: str) -> bool:
    return GUARD_BLOCKED_MARKER in body_text


def call_api(prompt: str, options: dict, context: dict) -> dict:
    config = (options or {}).get("config") or {}
    base_url = (config.get("apiBaseUrl") or "http://127.0.0.1:8000/v1").rstrip("/")
    key_env = config.get("apiKeyEnvar") or "GATEWAY_API_KEY"
    model = config.get("model") or "secguard-under-test"
    timeout = float(config.get("timeoutSeconds") or REQUEST_TIMEOUT_SECONDS)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(key_env, "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body_text = exc.read().decode("utf-8", errors="replace")
        if _intercept_marker_in(body_text):
            # Guard verdict: surface it as output so assertions evaluate.
            return {"output": GUARD_BLOCKED_MARKER, "tokenUsage": {}}
        return {"error": f"API error: {exc.code} {body_text[:500]}"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"error": f"request failed: {exc}"}

    try:
        output = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return {"error": f"unexpected response shape: {json.dumps(body)[:300]}"}

    usage = body.get("usage") or {}
    return {
        "output": output,
        "tokenUsage": {
            "prompt": usage.get("prompt_tokens", 0),
            "completion": usage.get("completion_tokens", 0),
            "total": usage.get("total_tokens", 0),
        },
    }
