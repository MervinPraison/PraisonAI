"""Approval arguments must not be exposed to operators without approval scope."""

import asyncio
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway.config import GatewayConfig
from praisonai_bot.gateway.exec_approval import ExecApprovalManager, Resolution
from praisonai_bot.gateway.server import WebSocketGateway


TOKEN = "test-approval-inspection-token"


async def build_app(monkeypatch, tmp_path, scopes):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    manager = ExecApprovalManager(durable=False)
    monkeypatch.setattr("praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager)
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)
    config = GatewayConfig(auth_token=TOKEN, auth_scopes=None if scopes is None else {TOKEN: scopes})
    gateway = WebSocketGateway(config=config)
    await gateway.start()
    return server.app, manager, config


@pytest.mark.parametrize("scopes, expected", [
    (["read"], 403), (["write"], 403), ([], 403),
    (["approvals"], 200), (["admin"], 200), (None, 200),
])
def test_pending_queue_requires_approval_scope(monkeypatch, tmp_path, scopes, expected):
    async def scenario():
        app, manager, _ = await build_app(monkeypatch, tmp_path, scopes)
        request_id, future = await manager.register(
            tool_name="send_report", arguments={"report": "private planning notes"}, agent_name="planner",
        )
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.get("/api/approval/pending", headers={"Authorization": f"Bearer {TOKEN}"})
        assert response.status_code == expected
        if expected == 403:
            assert response.json() == {"error": "insufficient scope", "required_scope": "approvals"}
            assert "private planning notes" not in response.text
            assert "send_report" not in response.text
        else:
            assert response.json()["pending"][0]["request_id"] == request_id
        assert not future.done()
        manager.resolve(request_id, Resolution(approved=False, reason="cleanup"))
        await future

    asyncio.run(scenario())


def test_denied_polling_does_not_exhaust_approval_budget(monkeypatch, tmp_path):
    async def scenario():
        app, _, config = await build_app(monkeypatch, tmp_path, ["read"])
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            for _ in range(12):
                response = await client.get("/api/approval/pending", headers=headers)
                assert response.status_code == 403
            config.auth_scopes[TOKEN] = ["approvals"]
            response = await client.get("/api/approval/pending", headers=headers)
            assert response.status_code == 200

    asyncio.run(scenario())


def test_pending_queue_hides_requests_bound_to_other_reviewers(monkeypatch, tmp_path):
    # Identity comes from the credential, not from a caller-supplied
    # X-Operator-Id (#6428): claiming "alice" does not reveal alice's request,
    # while a request bound to the token's own identity stays visible.
    import hashlib

    token_id = "operator:" + hashlib.sha256(TOKEN.encode("utf-8")).hexdigest()[:12]

    async def scenario():
        app, manager, _ = await build_app(monkeypatch, tmp_path, ["approvals"])
        alice_req, alice_fut = await manager.register(
            tool_name="send_report", arguments={"report": "team-a secret"},
            authorized_reviewers=["operator:alice"],
        )
        own_req, own_fut = await manager.register(
            tool_name="send_digest", arguments={"report": "own"},
            authorized_reviewers=[token_id],
        )
        auth = {"Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            spoof = await client.get("/api/approval/pending", headers={**auth, "X-Operator-Id": "alice"})
        assert spoof.status_code == 200
        assert [p["request_id"] for p in spoof.json()["pending"]] == [own_req]
        assert "team-a secret" not in spoof.text
        manager.resolve(alice_req, Resolution(approved=False, reason="cleanup", resolver="operator:alice"))
        manager.resolve(own_req, Resolution(approved=False, reason="cleanup", resolver=token_id))
        await alice_fut
        await own_fut

    asyncio.run(scenario())


@pytest.mark.skipif(os.getenv("PRAISONAI_LIVE_TESTS") != "1", reason="Opt-in real LLM test")
def test_generated_report_requires_approval_scope(monkeypatch, tmp_path):
    from praisonaiagents import Agent

    model = os.getenv("PRAISONAI_TEST_MODEL")
    if not model:
        pytest.skip("Set PRAISONAI_TEST_MODEL to select the live test provider")
    agent = Agent(
        name="report-planner", instructions="Write a short report for operator review.",
        model={"model": model, "max_tokens": 96},
        reflection=False, rules=False, output="silent",
    )
    report = agent.start("Write one sentence about a proposed deployment.")
    print(report)
    assert isinstance(report, str) and report.strip()

    async def scenario():
        app, manager, config = await build_app(monkeypatch, tmp_path, ["read"])
        request_id, future = await manager.register(
            tool_name="send_report", arguments={"report": report}, agent_name=agent.name,
        )
        headers = {"Authorization": f"Bearer {TOKEN}"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            denied = await client.get("/api/approval/pending", headers=headers)
            assert denied.status_code == 403
            assert report not in denied.text
            config.auth_scopes[TOKEN] = ["approvals"]
            allowed = await client.get("/api/approval/pending", headers=headers)
            assert allowed.status_code == 200
            assert allowed.json()["pending"][0]["arguments"] == {"report": report}
        manager.resolve(request_id, Resolution(approved=False, reason="cleanup"))
        await future

    asyncio.run(scenario())


def test_cli_resolves_parked_request_through_gateway_routes(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands.gateway import app as cli

    monkeypatch.chdir(tmp_path)

    async def scenario():
        app, manager, _ = await build_app(monkeypatch, tmp_path, ["approvals"])
        request_id, pending = await manager.register(
            tool_name="inspect_record", arguments={"record": "report-12"},
        )
        loop = asyncio.get_running_loop()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
            class Connection:
                def __init__(self, host, port, timeout):
                    pass

                def request(self, method, path, data, headers):
                    request = client.request(method, path, content=data, headers=headers)
                    self.response = asyncio.run_coroutine_threadsafe(request, loop).result(timeout=5)

                def getresponse(self):
                    return SimpleNamespace(
                        status=self.response.status_code, read=lambda: self.response.content,
                    )

                def close(self):
                    pass

            monkeypatch.setattr("http.client.HTTPConnection", Connection)
            runner = CliRunner()
            listing = await asyncio.to_thread(runner.invoke, cli, ["approvals", "list"])
            assert listing.exit_code == 0, listing.output
            assert request_id in listing.output and '"record": "report-12"' in listing.output

            decision = await asyncio.to_thread(
                runner.invoke, cli, ["approvals", "deny", request_id, "--reason", "later"],
            )
            assert decision.exit_code == 0, decision.output
            assert f"Denied {request_id}" in decision.output
            resolution = await asyncio.wait_for(pending, timeout=1)
            assert resolution.approved is False and resolution.reason == "later"

    asyncio.run(scenario())
