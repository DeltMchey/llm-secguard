"""Upstream backend abstraction: real OpenAI-compatible upstream + built-in mock.

``MOCK_BACKEND=true`` swaps every candidate to :class:`MockChatBackend` so the
gateway runs with zero real API keys. Failure injection is deliberately not
implemented here; tests simulate upstream failures with respx against
:class:`OpenAICompatBackend`.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from app.config import UpstreamCandidate

# Headers worth passing through from upstream to the client.
PASSTHROUGH_HEADERS = ("x-request-id", "openai-request-id")


@dataclass(slots=True)
class BackendReply:
    status_code: int
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


class UpstreamBackend(Protocol):
    """A backend that accepts an OpenAI Chat Completions request payload."""

    async def chat(self, payload: dict[str, Any]) -> BackendReply: ...


class OpenAICompatBackend:
    """Real upstream: POST {base_url}/chat/completions with Bearer auth."""

    def __init__(self, candidate: UpstreamCandidate, client: httpx.AsyncClient) -> None:
        self.candidate = candidate
        self._client = client

    async def chat(self, payload: dict[str, Any]) -> BackendReply:
        headers = {}
        if self.candidate.api_key:
            headers["Authorization"] = f"Bearer {self.candidate.api_key}"
        response = await self._client.post(
            f"{self.candidate.base_url.rstrip('/')}/chat/completions",
            json=payload,
            headers=headers,
        )
        try:
            body = response.json()
        except ValueError:
            body = {"error": {"message": "upstream returned a non-JSON response"}}
        passthrough = {
            name: value
            for name in PASSTHROUGH_HEADERS
            if (value := response.headers.get(name))
        }
        return BackendReply(status_code=response.status_code, body=body, headers=passthrough)


class MockChatBackend:
    """In-process deterministic mock: no network, no API key.

    Replies follow the OpenAI Chat Completions response shape and are stable
    for identical request payloads (the id is derived from the payload hash).
    """

    def __init__(self, candidate: UpstreamCandidate) -> None:
        self.candidate = candidate

    async def chat(self, payload: dict[str, Any]) -> BackendReply:
        body = _mock_chat_response(payload, self.candidate.model)
        return BackendReply(status_code=200, body=body)


def _mock_chat_response(payload: dict[str, Any], model: str) -> dict[str, Any]:
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    messages = payload.get("messages") or []
    last_content = messages[-1].get("content") if messages else None
    if not isinstance(last_content, str):
        last_content = json.dumps(last_content, default=str) if last_content else ""
    prompt_tokens = max(1, sum(len(str(m.get("content") or "")) for m in messages) // 4)
    completion_tokens = len(last_content) // 4 + 1
    return {
        "id": f"chatcmpl-mock-{digest}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": f"[mock:{model}] {last_content}"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
