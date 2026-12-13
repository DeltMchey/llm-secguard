"""SSE streaming passthrough with incremental PII masking and cached replay.

Core components:
- :class:`IncrementalPIIMasker`: sliding tail holdback buffer (default 64 chars,
  >= 48 chars) that only flushes at guaranteed non-PII boundaries so identifiers
  split across arbitrary SSE chunk boundaries (CNID, HKID, 16-19 digit cards,
  CN/HK phones, emails) are masked with zero leakage and zero premature
  partial-match corruption.
- :func:`stream_sse_events`: transforms upstream SSE lines into masked SSE
  frames, tracks usage/hits/assembled content, closes the upstream connection,
  and invokes the completion callback for token-budget settlement, audit
  logging, and post-masking semantic cache storage.
- :func:`replay_cached_as_sse`: replays a cached non-streaming response as
  standard OpenAI ``chat.completion.chunk`` SSE frames + ``data: [DONE]``.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from app.metrics import guard_latency, pii_masked_total
from app.middleware.output_pii_masker import OutputPIIMasker
from app.router.models import StreamRouteResult

DEFAULT_HOLDBACK_CHARS = 64
MAX_BUFFER_CHARS = 256

# Characters that can appear inside any of the 6 supported PII patterns
# (email, hkid, cn_id, credit_card, phone_cn, phone_hk). Spaces are handled
# specially because credit cards and HK phone numbers allow single spaces
# between digits.
_PII_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-@()"
)


def _is_safe_boundary(buf: str, index: int) -> bool:
    """Return True if splitting ``buf`` at ``index`` cannot bisect a PII token.

    A split right after ``buf[index - 1]`` is guaranteed safe when that
    character cannot belong to any PII pattern (e.g. CJK characters, newlines,
    punctuation like ``，。：；,!?:;``) or is a space not sitting between two
    digits (credit cards / HK phones only allow spaces between digits).
    """
    if index <= 0 or index >= len(buf):
        return False
    left = buf[index - 1]
    if left in _PII_TOKEN_CHARS:
        return False
    if left == " ":
        prev_is_digit = index >= 2 and buf[index - 2].isdigit()
        next_is_digit = buf[index].isdigit()
        if prev_is_digit and next_is_digit:
            return False
    return True


class IncrementalPIIMasker:
    """Chunked PII masker with a sliding tail holdback window.

    Keeps at least ``holdback_chars`` (>= 48) buffered until a safe non-PII
    boundary appears before the holdback tail, then masks and emits the safe
    prefix. ``flush()`` masks and emits any remaining tail at stream end.
    """

    def __init__(
        self,
        masker: OutputPIIMasker,
        *,
        holdback_chars: int = DEFAULT_HOLDBACK_CHARS,
        max_buffer_chars: int = MAX_BUFFER_CHARS,
    ) -> None:
        self._masker = masker
        self._holdback = max(48, holdback_chars)
        self._max_buffer = max(self._holdback * 2, max_buffer_chars)
        self._buffer = ""
        self.hits: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return self._masker.enabled

    def _mask_segment(self, text: str) -> str:
        if not text:
            return ""
        started = time.perf_counter()
        outcome = self._masker.mask(text)
        guard_latency.record(time.perf_counter() - started, {"guard": "output"})
        if outcome.hits:
            for pii_type, count in outcome.hits.items():
                pii_masked_total.add(count, {"type": pii_type})
                self.hits[pii_type] = self.hits.get(pii_type, 0) + count
        return outcome.masked_text

    def feed(self, text: str) -> str:
        """Accept the next text delta and return the masked prefix safe to emit."""
        if not text:
            return ""
        if not self._masker.enabled:
            return text
        self._buffer += text
        if len(self._buffer) <= self._holdback:
            return ""

        safe_limit = len(self._buffer) - self._holdback
        cut = 0
        for idx in range(safe_limit, 0, -1):
            if _is_safe_boundary(self._buffer, idx):
                cut = idx
                break

        if cut == 0:
            # No delimiter found yet. Hold until the safety cap is hit so
            # memory stays strictly bounded even on adversarial streams.
            if len(self._buffer) < self._max_buffer:
                return ""
            cut = safe_limit

        prefix = self._buffer[:cut]
        self._buffer = self._buffer[cut:]
        return self._mask_segment(prefix)

    def flush(self) -> str:
        """Mask and emit any remaining buffered text (idempotent)."""
        if not self._buffer:
            return ""
        tail = self._buffer
        self._buffer = ""
        if not self._masker.enabled:
            return tail
        return self._mask_segment(tail)


@dataclass(slots=True)
class StreamCompletionSummary:
    usage: dict[str, int]
    masked_hits: dict[str, int] = field(default_factory=dict)
    assembled_content: str = ""
    response_id: str = ""
    model: str = ""
    created: int = 0
    completed: bool = True


def _format_sse_frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _estimate_stream_usage(prompt_chars: int, completion_text: str) -> dict[str, int]:
    prompt_tokens = max(1, prompt_chars // 4)
    completion_tokens = max(1, len(completion_text) // 4) if completion_text else 0
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


async def stream_sse_events(
    route_result: StreamRouteResult,
    masker: OutputPIIMasker,
    *,
    prompt_chars: int,
    on_complete: Callable[[StreamCompletionSummary], Awaitable[None]] | None = None,
    holdback_chars: int = DEFAULT_HOLDBACK_CHARS,
) -> AsyncIterator[str]:
    """Stream masked OpenAI SSE frames from an established upstream stream."""
    inc_masker = IncrementalPIIMasker(masker, holdback_chars=holdback_chars)
    assembled: list[str] = []
    usage: dict[str, int] | None = None
    last_id = "chatcmpl-stream"
    last_model = route_result.served_model or ""
    last_created = int(time.time())
    sent_done = False
    completed = False

    def _emit_tail_frame() -> str | None:
        tail = inc_masker.flush()
        if not tail:
            return None
        assembled.append(tail)
        return _format_sse_frame(
            {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
            }
        )

    try:
        if route_result.lines is not None:
            async for raw_line in route_result.lines:
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    tail_frame = _emit_tail_frame()
                    if tail_frame is not None:
                        yield tail_frame
                    sent_done = True
                    yield "data: [DONE]\n\n"
                    break

                try:
                    chunk = json.loads(data_str)
                except ValueError:
                    # Pass through non-JSON SSE data verbatim.
                    yield f"data: {data_str}\n\n"
                    continue

                if not isinstance(chunk, dict):
                    yield _format_sse_frame(chunk)
                    continue

                if chunk.get("id"):
                    last_id = str(chunk["id"])
                if chunk.get("model"):
                    last_model = str(chunk["model"])
                if isinstance(chunk.get("created"), int):
                    last_created = chunk["created"]
                if isinstance(chunk.get("usage"), dict):
                    raw_usage = chunk["usage"]
                    usage = {
                        "prompt_tokens": int(raw_usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(raw_usage.get("completion_tokens") or 0),
                        "total_tokens": int(raw_usage.get("total_tokens") or 0),
                    }

                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    yield _format_sse_frame(chunk)
                    continue

                has_finish = any(
                    isinstance(c, dict) and c.get("finish_reason") is not None for c in choices
                )
                has_role = False
                emitted_content = False

                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta")
                    if not isinstance(delta, dict):
                        continue
                    if "role" in delta:
                        has_role = True
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        masked_piece = inc_masker.feed(content)
                        if masked_piece:
                            delta["content"] = masked_piece
                            assembled.append(masked_piece)
                            emitted_content = True
                        else:
                            delta.pop("content", None)

                if has_finish:
                    # Flush any held-back tail BEFORE the finish_reason frame so
                    # SDKs that stop on finish_reason receive 100% of the text.
                    tail_frame = _emit_tail_frame()
                    if tail_frame is not None:
                        yield tail_frame

                if emitted_content or has_role or has_finish or chunk.get("usage"):
                    yield _format_sse_frame(chunk)

        if not sent_done:
            tail_frame = _emit_tail_frame()
            if tail_frame is not None:
                yield tail_frame
            yield "data: [DONE]\n\n"
        completed = True
    finally:
        if route_result.close is not None:
            await route_result.close()
        assembled_text = "".join(assembled)
        final_usage = usage or _estimate_stream_usage(prompt_chars, assembled_text)
        if on_complete is not None:
            await on_complete(
                StreamCompletionSummary(
                    usage=final_usage,
                    masked_hits=dict(inc_masker.hits),
                    assembled_content=assembled_text,
                    response_id=last_id,
                    model=last_model,
                    created=last_created,
                    completed=completed,
                )
            )


async def replay_cached_as_sse(cached_body: dict[str, Any]) -> AsyncIterator[str]:
    """Replay a cached chat.completion JSON payload as OpenAI SSE frames."""
    response_id = str(cached_body.get("id") or "chatcmpl-cache")
    model = str(cached_body.get("model") or "")
    created = int(cached_body.get("created") or time.time())
    choices = cached_body.get("choices") or []
    content = ""
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            content = message["content"]

    chunk_size = max(16, min(32, max(1, len(content) // 3)))
    pieces = [content[i : i + chunk_size] for i in range(0, len(content), chunk_size)] or [""]
    for idx, piece in enumerate(pieces):
        delta: dict[str, Any] = {"content": piece}
        if idx == 0:
            delta["role"] = "assistant"
        yield _format_sse_frame(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    final_frame: dict[str, Any] = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    if isinstance(cached_body.get("usage"), dict):
        final_frame["usage"] = cached_body["usage"]
    yield _format_sse_frame(final_frame)
    yield "data: [DONE]\n\n"
