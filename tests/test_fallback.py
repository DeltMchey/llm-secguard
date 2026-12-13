"""Fallback and soft circuit breaker behavior, verified against respx-mocked upstreams.

No test touches the real network: respx intercepts the gateway's httpx calls
to http://primary.test and http://backup.test. The mock-backend and request
validation tests also live here to keep the repository tree exactly as
specified for W1 tasks 1-4.
"""

from __future__ import annotations

import json

import httpx
import respx

from app.main import create_app
from tests.conftest import (
    BACKUP_URL,
    CHAT_PAYLOAD,
    OK_BODY,
    PRIMARY_URL,
    FakeClock,
    make_settings,
    sequenced,
)


def candidate_state(health: dict, name: str) -> str:
    return next(c for c in health["candidates"] if c["name"] == name)["state"]


# --- Fallback switching -------------------------------------------------------


@respx.mock
async def test_primary_5xx_falls_back_to_backup(gateway):
    primary = respx.post(PRIMARY_URL).respond(500, json={"error": {"message": "primary boom"}})
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 200
    assert response.json() == OK_BODY
    assert response.headers["x-secguard-upstream"] == "backup"
    assert primary.call_count == 1
    assert backup.call_count == 1
    # The gateway, not the caller, decides which model each upstream serves.
    forwarded = json.loads(backup.calls.last.request.content)
    assert forwarded["model"] == "backup-model"


@respx.mock
async def test_primary_timeout_falls_back_to_backup(gateway):
    primary = respx.post(PRIMARY_URL).mock(side_effect=httpx.ReadTimeout("read timed out"))
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "backup"
    assert primary.call_count == 1
    assert backup.call_count == 1


@respx.mock
async def test_primary_connection_error_falls_back_to_backup(gateway):
    primary = respx.post(PRIMARY_URL).mock(side_effect=httpx.ConnectError("connection refused"))
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "backup"
    assert primary.call_count == 1
    assert backup.call_count == 1


@respx.mock
async def test_primary_429_falls_back_to_backup(gateway):
    respx.post(PRIMARY_URL).respond(429, json={"error": {"message": "rate limited"}})
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "backup"
    assert backup.call_count == 1


# --- No switch on client-side 4xx ----------------------------------------------


@respx.mock
async def test_upstream_4xx_returned_without_fallback(gateway):
    respx.post(PRIMARY_URL).respond(401, json={"error": {"message": "invalid api key"}})
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 401
    assert response.json() == {"error": {"message": "invalid api key"}}
    assert response.headers["x-secguard-upstream"] == "primary"
    assert not backup.called


# --- All candidates failed ------------------------------------------------------


@respx.mock
async def test_all_candidates_failed_returns_502(gateway):
    respx.post(PRIMARY_URL).respond(500, json={"error": {"message": "primary boom"}})
    respx.post(BACKUP_URL).respond(503, json={"error": {"message": "backup unavailable"}})

    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)

    assert response.status_code == 502
    error = response.json()["error"]
    assert error["type"] == "gateway_upstream_error"
    assert {d["candidate"] for d in error["details"]} == {"primary", "backup"}


# --- Soft circuit breaker ---------------------------------------------------------


@respx.mock
async def test_breaker_opens_after_threshold_and_skips_candidate(gateway):
    threshold = gateway.settings.breaker_failure_threshold
    primary = respx.post(PRIMARY_URL).mock(side_effect=httpx.ConnectError("primary down"))
    respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    for _ in range(threshold):
        response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)
        assert response.status_code == 200
    assert primary.call_count == threshold

    # Breaker is OPEN (cooldown not elapsed): the next request skips the primary.
    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)
    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "backup"
    assert primary.call_count == threshold  # unchanged -> skipped

    health = (await gateway.client.get("/healthz")).json()
    assert candidate_state(health, "primary") == "open"
    assert candidate_state(health, "backup") == "closed"


@respx.mock
async def test_half_open_probe_success_restores_closed(gateway):
    threshold = gateway.settings.breaker_failure_threshold
    respx.post(PRIMARY_URL).mock(
        side_effect=sequenced(
            httpx.ConnectError("primary down"),
            httpx.ConnectError("primary down"),
            httpx.ConnectError("primary down"),  # threshold reached -> OPEN
            httpx.Response(200, json=OK_BODY),  # half-open probe succeeds
            httpx.Response(200, json=OK_BODY),  # CLOSED: normal traffic again
        )
    )
    backup = respx.post(BACKUP_URL).respond(200, json=OK_BODY)

    for _ in range(threshold):
        await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)
    health = (await gateway.client.get("/healthz")).json()
    assert candidate_state(health, "primary") == "open"

    gateway.clock.advance(gateway.settings.breaker_cooldown_seconds + 1)

    # Cooldown elapsed: the next request is the single half-open probe.
    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)
    assert response.status_code == 200
    assert response.headers["x-secguard-upstream"] == "primary"
    health = (await gateway.client.get("/healthz")).json()
    assert candidate_state(health, "primary") == "closed"

    # Breaker closed again: the primary keeps serving, backup is not touched.
    response = await gateway.client.post("/v1/chat/completions", json=CHAT_PAYLOAD)
    assert response.headers["x-secguard-upstream"] == "primary"
    assert backup.call_count == threshold  # only used while the primary was open


# --- Mock backend (zero-cost path) and request validation -------------------------


async def test_mock_backend_serves_openai_shaped_response_without_network():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            health = (await client.get("/healthz")).json()

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-mock-")
    assert body["model"] == "primary-model"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert response.headers["x-secguard-upstream"] == "primary"
    assert health["status"] == "ok"
    assert health["mock_backend"] is True
    assert all(c["backend"] == "MockChatBackend" for c in health["candidates"])


async def test_streaming_requests_are_served_as_sse():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}], "stream": True},
            )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "data: [DONE]" in response.text


async def test_missing_messages_rejected_by_validation():
    app = create_app(make_settings(mock_backend=True), clock=FakeClock())
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://gateway.test"
        ) as client:
            response = await client.post("/v1/chat/completions", json={"model": "x"})

    assert response.status_code == 422
