"""Unit tests for BrowserServer CORS origin handling and token enforcement."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import asyncio
import logging
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from praisonai_browser.server import BrowserServer

EXT_ALLOWED = "chrome-extension://" + "a" * 32
EXT_OTHER = "chrome-extension://" + "b" * 32


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("PRAISONAI_BROWSER_TOKEN", raising=False)
    monkeypatch.delenv("PRAISONAI_BROWSER_ALLOW_REMOTE", raising=False)
    monkeypatch.delenv("BROWSER_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("ENVIRONMENT", raising=False)


def _mock_websocket(host: str, *, headers=None, query_params=None):
    ws = SimpleNamespace(
        client=SimpleNamespace(host=host),
        headers=headers or {},
        query_params=query_params or {},
        accept=AsyncMock(),
        close=AsyncMock(),
        send_json=AsyncMock(),
        receive_text=AsyncMock(side_effect=WebSocketDisconnect(code=1000)),
    )
    return ws


def test_explicit_cors_origins_restricts_http_middleware_to_configured_origins(monkeypatch):
    monkeypatch.setenv("BROWSER_CORS_ORIGINS", EXT_ALLOWED)
    client = TestClient(BrowserServer(host="127.0.0.1")._get_app())

    allowed_resp = client.get("/health", headers={"Origin": EXT_ALLOWED})
    assert allowed_resp.status_code == 200
    assert allowed_resp.headers.get("access-control-allow-origin") == EXT_ALLOWED

    other_resp = client.get("/health", headers={"Origin": EXT_OTHER})
    assert other_resp.status_code == 200
    assert "access-control-allow-origin" not in other_resp.headers


def test_explicit_cors_origins_restricts_websocket_to_configured_origins(monkeypatch):
    monkeypatch.setenv("BROWSER_CORS_ORIGINS", EXT_ALLOWED)
    client = TestClient(BrowserServer(host="127.0.0.1")._get_app())

    with client.websocket_connect("/ws", headers={"Origin": EXT_ALLOWED}):
        pass

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws", headers={"Origin": EXT_OTHER}) as ws:
            ws.receive_text()
    assert exc_info.value.code == 1008


def test_explicit_web_cors_origins_rejects_extension_origin(monkeypatch):
    monkeypatch.setenv("BROWSER_CORS_ORIGINS", "http://localhost:3000")
    client = TestClient(BrowserServer(host="127.0.0.1")._get_app())

    resp = client.get("/health", headers={"Origin": EXT_ALLOWED})
    assert "access-control-allow-origin" not in resp.headers

    with client.websocket_connect("/ws", headers={"Origin": "http://localhost:3000"}):
        pass

    with pytest.raises(WebSocketDisconnect) as exc_info:
        with client.websocket_connect("/ws", headers={"Origin": EXT_ALLOWED}) as ws:
            ws.receive_text()
    assert exc_info.value.code == 1008


def test_default_cors_allows_extension_origin_when_env_unset():
    client = TestClient(BrowserServer(host="127.0.0.1")._get_app())

    resp = client.get("/health", headers={"Origin": EXT_ALLOWED})
    assert resp.headers.get("access-control-allow-origin") == EXT_ALLOWED

    with client.websocket_connect("/ws", headers={"Origin": EXT_ALLOWED}):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("peer_host", ["127.0.0.1", "localhost", "::1"])
async def test_configured_token_enforced_for_loopback_peers(monkeypatch, peer_host):
    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "secret-tok")
    server = BrowserServer(host="127.0.0.1")

    ws_missing = _mock_websocket(peer_host, headers={"origin": EXT_ALLOWED})
    await server._handle_connection(ws_missing)
    ws_missing.close.assert_awaited_once_with(code=1008)
    ws_missing.accept.assert_not_awaited()

    ws_wrong = _mock_websocket(
        peer_host,
        headers={"origin": EXT_ALLOWED, "authorization": "Bearer wrong-tok"},
    )
    await server._handle_connection(ws_wrong)
    ws_wrong.close.assert_awaited_once_with(code=1008)
    ws_wrong.accept.assert_not_awaited()

    ws_query = _mock_websocket(
        peer_host,
        headers={"origin": EXT_ALLOWED},
        query_params={"token": "secret-tok"},
    )
    await server._handle_connection(ws_query)
    ws_query.accept.assert_awaited_once()
    ws_query.close.assert_not_awaited()

    ws_bearer = _mock_websocket(
        peer_host,
        headers={"authorization": "Bearer secret-tok"},
    )
    await server._handle_connection(ws_bearer)
    ws_bearer.accept.assert_awaited_once()
    ws_bearer.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_loopback_without_token_preserves_default_behavior():
    server = BrowserServer(host="127.0.0.1")
    assert server._token is None

    ws = _mock_websocket("127.0.0.1")
    await server._handle_connection(ws)
    ws.accept.assert_awaited_once()
    ws.close.assert_not_awaited()


@pytest.mark.asyncio
async def test_own_clients_connect_with_the_token_and_keep_it_out_of_logs(monkeypatch, caplog):
    pytest.importorskip("websockets")
    uvicorn = pytest.importorskip("uvicorn")
    from praisonai_browser.diagnostics import check_bridge_websocket

    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "secret-tok")
    app = BrowserServer(host="127.0.0.1")._get_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="info", log_config=None))
    with caplog.at_level(logging.DEBUG):
        running = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        result = await check_bridge_websocket("127.0.0.1", port)
        server.should_exit = True
        await running
    assert result.status.value == "pass", result
    assert "[accepted]" in caplog.text
    assert "secret-tok" not in caplog.text


@pytest.mark.parametrize("url, sent", [
    ("ws://localhost:8765/ws", True), ("wss://bridge.example/ws", True), ("ws://192.0.2.7:8765/ws", False),
])
@pytest.mark.parametrize("name", ["additional_headers", "extra_headers"])
def test_the_token_is_not_sent_unencrypted_to_another_machine(monkeypatch, url, sent, name):
    websockets = pytest.importorskip("websockets")
    from praisonai_browser._bridge_auth import connect_to_bridge

    def new(uri, *, additional_headers=None, logger=None):
        return additional_headers

    def old(uri, *, extra_headers=None, logger=None):
        return extra_headers

    monkeypatch.setattr(websockets, "connect", new if name == "additional_headers" else old)
    assert connect_to_bridge(url) is None
    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "tok")
    assert connect_to_bridge(url) == ({"Authorization": "Bearer tok"} if sent else None)


def test_a_token_that_fits_no_header_is_not_shown(monkeypatch):
    pytest.importorskip("websockets")
    from praisonai_browser._bridge_auth import connect_to_bridge

    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "secret-tok\n")
    with pytest.raises(ValueError, match="PRAISONAI_BROWSER_TOKEN") as error:
        connect_to_bridge("ws://localhost:8765/ws")
    assert "secret-tok" not in str(error.value)
