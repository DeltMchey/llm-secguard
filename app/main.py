"""FastAPI application factory: routes, lifespan wiring, integration points.

Mounting points for later milestones are marked with TODO comments:
- W1 task 5: Redis rate limiting (middleware)
- W1 task 6: PostgreSQL audit logging
- W1 task 7: OpenTelemetry tracing
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.config import Settings, get_settings
from app.router.models import build_model_router

Clock = Callable[[], float]


class ChatMessage(BaseModel):
    role: str
    content: str | list[Any] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI Chat Completions request body (non-streaming MVP).

    Unknown OpenAI fields are preserved and forwarded upstream
    (``extra="allow"``); ``stream`` must stay false in this milestone.
    """

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False

    def to_upstream_payload(self) -> dict[str, Any]:
        data = self.model_dump(exclude_none=True)
        data["stream"] = False
        return data


async def gateway_auth() -> None:
    """Reserved gateway-auth dependency (NOT enforced in W1).

    Extension point: once the API-key scheme is decided, verify the caller
    against GATEWAY_API_KEY here (constant-time comparison) and reject
    with 401.
    """
    return None


def create_app(settings: Settings | None = None, clock: Clock | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = httpx.AsyncClient(timeout=settings.llm_request_timeout_seconds)
        app.state.http_client = client
        app.state.model_router = build_model_router(
            settings, client, clock=clock or time.monotonic
        )
        # TODO(W1 task 7): OpenTelemetry — create the TracerProvider here and
        # instrument FastAPI/httpx; export via OTLP once the collector lands.
        yield
        await client.aclose()

    app = FastAPI(title="llm-secguard", version="0.1.0", lifespan=lifespan)

    # TODO(W1 task 5): Redis rate-limit middleware mounts on `app` here.
    # TODO(W1 task 6): audit logging writes each upstream result from the
    # chat_completions handler once the PostgreSQL audit store exists.

    @app.post(
        "/v1/chat/completions",
        dependencies=[Depends(gateway_auth)],
        summary="OpenAI-compatible chat completions proxy (non-streaming)",
    )
    async def chat_completions(
        body: ChatCompletionRequest, request: Request
    ) -> JSONResponse:
        if body.stream:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": "streaming is not supported yet (W1 MVP)",
                        "type": "gateway_not_supported",
                    }
                },
            )
        model_router = request.app.state.model_router
        result = await model_router.route_chat(body.to_upstream_payload())
        headers = dict(result.headers)
        if result.candidate:
            headers["x-secguard-upstream"] = result.candidate
        return JSONResponse(
            status_code=result.status_code,
            content=result.body,
            headers=headers,
        )

    @app.get("/healthz", summary="Liveness + per-candidate breaker states")
    async def healthz(request: Request) -> dict[str, Any]:
        model_router = request.app.state.model_router
        candidates = model_router.health()
        all_open = bool(candidates) and all(c["state"] == "open" for c in candidates)
        status = "ok" if candidates and not all_open else "degraded"
        return {
            "status": status,
            "mock_backend": settings.mock_backend,
            "candidates": candidates,
        }

    return app


app = create_app()
