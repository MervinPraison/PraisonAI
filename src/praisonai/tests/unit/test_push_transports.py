"""WebSocketTransport round trip against a local server."""

import pytest

websockets = pytest.importorskip("websockets")

from praisonai.push.transports import WebSocketTransport


async def test_websocket_transport_connects_with_auth_header():
    seen = []

    async def handler(ws):
        # websockets<14 servers expose request_headers instead of request.headers.
        request = getattr(ws, "request", None)
        headers = request.headers if request else ws.request_headers
        seen.append(headers.get("Authorization"))
        await ws.send(await ws.recv())

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        transport = WebSocketTransport(f"ws://127.0.0.1:{port}", auth_token="tok")
        await transport.connect()
        assert transport.is_connected
        await transport.send({"type": "ping"})
        assert await transport.receive() == {"type": "ping"}
        await transport.disconnect()
        assert not transport.is_connected

    assert seen == ["Bearer tok"]
