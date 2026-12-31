"""Unit tests for caller-scoped request cancellation in MCPServer and HTTPStreamTransport."""

from __future__ import annotations

import asyncio

import pytest

from praisonai_mcp.mcp_server.auth.api_key import APIKeyAuth
from praisonai_mcp.mcp_server.registry import MCPToolRegistry
from praisonai_mcp.mcp_server.server import INSUFFICIENT_SCOPE, MCPServer


def _make_server_with_slow_tool(started: asyncio.Event, release: asyncio.Event) -> MCPServer:
    registry = MCPToolRegistry()

    async def slow_tool() -> str:
        started.set()
        await release.wait()
        return "completed"

    registry.register("slow", slow_tool)
    return MCPServer(name="cancel-scope-test", tool_registry=registry)


class TestMCPServerCancelScope:
    """Request cancellation is isolated by (session_id, caller_id) and caller scopes."""

    def test_different_session_cannot_cancel_in_flight_request(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            server = _make_server_with_slow_tool(started, release)

            req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "slow", "arguments": {}},
            }
            cancel = {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 1},
            }

            in_flight = asyncio.create_task(server.handle_message(req, session_id="sess-a"))
            await asyncio.wait_for(started.wait(), timeout=2)

            # A different session cancelling the same requestId must not affect sess-a.
            await server.handle_message(cancel, session_id="sess-b")
            await asyncio.sleep(0.02)
            assert not in_flight.done()

            release.set()
            resp = await asyncio.wait_for(in_flight, timeout=2)
            assert resp["result"]["content"][0]["text"] == "completed"

        asyncio.run(scenario())

    def test_same_session_can_cancel_own_request(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            server = _make_server_with_slow_tool(started, release)

            req = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "slow", "arguments": {}},
            }
            cancel = {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 1},
            }

            in_flight = asyncio.create_task(server.handle_message(req, session_id="sess-a"))
            await asyncio.wait_for(started.wait(), timeout=2)

            await server.handle_message(cancel, session_id="sess-a")
            resp = await asyncio.wait_for(in_flight, timeout=2)
            assert resp["error"]["message"] == "Request cancelled"

        asyncio.run(scenario())

    def test_different_caller_id_cannot_cancel_sessionless_request(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            server = _make_server_with_slow_tool(started, release)

            req = {
                "jsonrpc": "2.0",
                "id": "req-1",
                "method": "tools/call",
                "params": {"name": "slow", "arguments": {}},
            }
            cancel = {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": "req-1"},
            }

            in_flight = asyncio.create_task(
                server.handle_message(req, granted_scopes=["tools:call"], caller_id="key:a")
            )
            await asyncio.wait_for(started.wait(), timeout=2)

            await server.handle_message(
                cancel, granted_scopes=["tools:call"], caller_id="key:b"
            )
            await asyncio.sleep(0.02)
            assert not in_flight.done()

            release.set()
            resp = await asyncio.wait_for(in_flight, timeout=2)
            assert resp["result"]["content"][0]["text"] == "completed"

        asyncio.run(scenario())

    def test_pre_cancellation_is_scoped_to_caller(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            release.set()
            server = _make_server_with_slow_tool(started, release)

            cancel = {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 42},
            }
            req = {
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": "slow", "arguments": {}},
            }

            await server.handle_message(cancel, session_id="sess-b")
            assert server.is_cancelled("42", session_id="sess-b") is True
            assert server.is_cancelled("42", session_id="sess-a") is False

            # sess-a's request with id=42 must not be cancelled by sess-b's pre-cancel.
            resp_a = await server.handle_message(req, session_id="sess-a")
            assert resp_a["result"]["content"][0]["text"] == "completed"

            # sess-b's own request with id=42 honours its own pre-cancel.
            resp_b = await server.handle_message(req, session_id="sess-b")
            assert resp_b["error"]["message"] == "Request cancelled"

        asyncio.run(scenario())

    def test_cancelled_notification_enforces_scopes(self):
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            server = _make_server_with_slow_tool(started, release)

            req = {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "slow", "arguments": {}},
            }
            cancel = {
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 7},
            }

            # Caller with empty granted scopes cannot pre-cancel or record cancellation.
            await server.handle_message(
                cancel, granted_scopes=[], session_id="sess-a", caller_id="key:a"
            )
            assert (
                server.is_cancelled("7", session_id="sess-a", caller_id="key:a") is False
            )

            # With an id present, scope denial returns INSUFFICIENT_SCOPE.
            cancel_with_id = {**cancel, "id": 99}
            err_resp = await server.handle_message(
                cancel_with_id,
                granted_scopes=[],
                session_id="sess-a",
                caller_id="key:a",
            )
            assert err_resp["error"]["code"] == INSUFFICIENT_SCOPE

            in_flight = asyncio.create_task(
                server.handle_message(
                    req,
                    granted_scopes=["tools:call"],
                    session_id="sess-a",
                    caller_id="key:a",
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2)

            # Read-only scope cannot cancel an active tools/call request.
            await server.handle_message(
                cancel,
                granted_scopes=["tools:read"],
                session_id="sess-a",
                caller_id="key:a",
            )
            await asyncio.sleep(0.02)
            assert not in_flight.done()

            # Matching scope cancels the caller's own request.
            await server.handle_message(
                cancel,
                granted_scopes=["tools:call"],
                session_id="sess-a",
                caller_id="key:a",
            )
            resp = await asyncio.wait_for(in_flight, timeout=2)
            assert resp["error"]["message"] == "Request cancelled"

        asyncio.run(scenario())


class TestHTTPStreamCancelScope:
    """HTTPStreamTransport isolates cancellation across sessions and authenticated callers."""

    def test_http_stream_isolates_cancellation_across_sessions_and_keys(self):
        pytest.importorskip("starlette")
        httpx = pytest.importorskip("httpx")
        from praisonai_mcp.mcp_server.transports.http_stream import HTTPStreamTransport

        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()
            server = _make_server_with_slow_tool(started, release)

            auth = APIKeyAuth(allow_env_key=False)
            key_a, _ = auth.generate_key(name="client-a", scopes=["tools:call"])
            key_b, _ = auth.generate_key(name="client-b", scopes=["tools:call"])
            key_empty, _ = auth.generate_key(name="client-empty", scopes=[])

            app = HTTPStreamTransport(server=server, api_key_auth=auth)._create_app()
            transport = httpx.ASGITransport(app=app)

            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8080"
            ) as client:
                init_body = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}
                r_a = await client.post(
                    "/mcp", json=init_body, headers={"Authorization": f"Bearer {key_a}"}
                )
                r_b = await client.post(
                    "/mcp", json=init_body, headers={"Authorization": f"Bearer {key_b}"}
                )
                assert r_a.status_code == 200
                assert r_b.status_code == 200
                sess_a = r_a.headers["MCP-Session-Id"]
                sess_b = r_b.headers["MCP-Session-Id"]

                call_body = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": "slow", "arguments": {}},
                }
                cancel_body = {
                    "jsonrpc": "2.0",
                    "method": "notifications/cancelled",
                    "params": {"requestId": 1},
                }

                in_flight = asyncio.create_task(
                    client.post(
                        "/mcp",
                        json=call_body,
                        headers={
                            "Authorization": f"Bearer {key_a}",
                            "MCP-Session-Id": sess_a,
                        },
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=2)

                # 1. Unauthenticated cancel is rejected with 401.
                unauth = await client.post(
                    "/mcp", json=cancel_body, headers={"MCP-Session-Id": sess_a}
                )
                assert unauth.status_code == 401

                # 2. Client B using Client A's session id is rejected with 404.
                other_caller_same_session = await client.post(
                    "/mcp",
                    json=cancel_body,
                    headers={
                        "Authorization": f"Bearer {key_b}",
                        "MCP-Session-Id": sess_a,
                    },
                )
                assert other_caller_same_session.status_code == 404

                # 3. Client B cancelling requestId=1 on its own session does not cancel Client A.
                other_sess = await client.post(
                    "/mcp",
                    json=cancel_body,
                    headers={
                        "Authorization": f"Bearer {key_b}",
                        "MCP-Session-Id": sess_b,
                    },
                )
                assert other_sess.status_code == 202

                # 4. Empty-scope key cancelling requestId=1 has no effect.
                empty_resp = await client.post(
                    "/mcp",
                    json=cancel_body,
                    headers={"Authorization": f"Bearer {key_empty}"},
                )
                assert empty_resp.status_code == 202

                await asyncio.sleep(0.02)
                assert not in_flight.done()

                # 5. Client A cancelling its own request on sess_a succeeds.
                own_cancel = await client.post(
                    "/mcp",
                    json=cancel_body,
                    headers={
                        "Authorization": f"Bearer {key_a}",
                        "MCP-Session-Id": sess_a,
                    },
                )
                assert own_cancel.status_code == 202

                call_resp = await asyncio.wait_for(in_flight, timeout=2)
                assert call_resp.status_code == 200
                assert call_resp.json()["error"]["message"] == "Request cancelled"

        asyncio.run(scenario())
