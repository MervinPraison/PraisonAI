"""Unit tests for BrowserServer CORS origin handling and token enforcement."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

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


def test_own_clients_send_the_configured_token(monkeypatch):
    from praisonai_browser._bridge_auth import with_bridge_token

    url = "ws://localhost:8765/ws"
    assert with_bridge_token(url) == url
    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "a b&c+d")
    client = TestClient(BrowserServer(host="127.0.0.1")._get_app())
    with client.websocket_connect(with_bridge_token(url), headers={"Origin": EXT_ALLOWED}):
        pass


def test_the_token_is_not_sent_unencrypted_to_another_machine(monkeypatch):
    from praisonai_browser._bridge_auth import with_bridge_token

    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "tok")
    assert with_bridge_token("ws://192.0.2.7:8765/ws") == "ws://192.0.2.7:8765/ws"
    assert with_bridge_token("wss://bridge.example/ws") == "wss://bridge.example/ws?token=tok"


@pytest.mark.asyncio
async def test_the_token_stays_out_of_debug_logs(monkeypatch, caplog):
    websockets = pytest.importorskip("websockets")
    from praisonai_browser.diagnostics import check_bridge_websocket

    async def bridge(ws):
        await ws.send('{"type": "status", "status": "connected"}')

    monkeypatch.setenv("PRAISONAI_BROWSER_TOKEN", "secret-tok")
    server_logger = logging.getLogger("test.bridge.server")
    server_logger.setLevel(logging.INFO)
    async with websockets.serve(bridge, "127.0.0.1", 0, logger=server_logger) as server:
        with caplog.at_level(logging.DEBUG):
            result = await check_bridge_websocket("127.0.0.1", server.sockets[0].getsockname()[1])
    assert result.status.value == "pass", result
    assert "secret-tok" not in caplog.text
