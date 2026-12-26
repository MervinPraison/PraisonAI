"""Timed-out approvals must tell the channel the action did NOT run (#5913)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from praisonaiagents.approval import ApprovalRequest
from praisonaiagents.approval.protocols import ApprovalDecision

from praisonai_bot.gateway.exec_approval import ExecApprovalManager, Resolution
from praisonai_bot.gateway.gateway_approval import GatewayApprovalBackend

TIMEOUT = ApprovalDecision(
    approved=False, reason="Timed out", metadata={"timeout": True},
)
DENIED = ApprovalDecision(approved=False, reason="no", approver="42")


@pytest.mark.asyncio
async def test_gateway_timeout_sends_timed_out_notify():
    backend = GatewayApprovalBackend(
        ExecApprovalManager(durable=False), timeout=0.05,
        notify_url="http://example.invalid/hook",
    )
    sent = []

    async def fake_notify(request_id, request, status="pending"):
        sent.append(status)

    with patch.object(backend, "_notify", side_effect=fake_notify):
        decision = await backend.request_approval(
            ApprovalRequest(tool_name="rm", arguments={}, risk_level="high"),
        )
        for _ in range(3):
            await asyncio.sleep(0)  # let fire-and-forget tasks run

    assert decision.approved is False
    assert decision.approver == "gateway:timeout"
    assert sent == ["pending", "timed_out"]


@pytest.mark.asyncio
async def test_gateway_timed_out_waits_for_slow_pending_notify():
    backend = GatewayApprovalBackend(
        ExecApprovalManager(durable=False), timeout=0.01,
        notify_url="http://example.invalid/hook",
    )
    sent = []

    async def fake_notify(request_id, request, status="pending"):
        if status == "pending":
            await asyncio.sleep(0.1)  # initial webhook still in flight at timeout
        sent.append(status)

    with patch.object(backend, "_notify", side_effect=fake_notify):
        await backend.request_approval(
            ApprovalRequest(tool_name="rm", arguments={}, risk_level="high"),
        )
        assert sent == []
        await asyncio.sleep(0.2)

    assert sent == ["pending", "timed_out"]


@pytest.mark.asyncio
async def test_gateway_timeout_without_notify_url_is_silent():
    backend = GatewayApprovalBackend(ExecApprovalManager(durable=False), timeout=0.05)
    with patch.object(backend, "_notify") as notify:
        decision = await backend.request_approval(
            ApprovalRequest(tool_name="rm", arguments={}, risk_level="high"),
        )
    assert decision.approved is False
    notify.assert_not_called()


@pytest.mark.asyncio
async def test_gateway_does_not_notify_about_an_allow_always_call():
    manager = ExecApprovalManager(durable=False)
    manager.allowlist.add("ls")
    backend = GatewayApprovalBackend(manager, notify_url="http://example.invalid/hook")
    with patch.object(backend, "_notify") as notify:
        decision = await backend.request_approval(
            ApprovalRequest(tool_name="ls", arguments={}, risk_level="high"),
        )
    assert decision.approved is True
    notify.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [{"approval_mode": "gateway"}, {}])
async def test_channel_notify_url_announces_a_queued_approval(mode, monkeypatch):
    """``approval_notify_url`` reaches an operator without a connected client (#8520)."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer
    from praisonaiagents.bots.config import BotConfig

    from praisonai_bot.bots._defaults import enable_shell_tools

    monkeypatch.delenv("APPROVAL_WEBHOOK_URL", raising=False)
    posts = asyncio.Queue()

    async def push(request):
        await posts.put(await request.json())
        return web.Response()

    app = web.Application()
    app.router.add_post("/push", push)
    async with TestServer(app) as server:
        agent = SimpleNamespace(name=None, tools=[], instructions="")
        enable_shell_tools(agent, BotConfig(token="t"), {
            "allow_shell": True, "auto_approve_shell": False,
            "approval_notify_url": str(server.make_url("/push")), **mode,
        }, channel_type="whatsapp")
        backend = agent._approval_backend
        backend._manager = ExecApprovalManager(durable=False)
        arguments = {"command": "deploy ghp_" + "a" * 36, "password": "hunter2"}
        waiting = asyncio.create_task(backend.request_approval(ApprovalRequest(
            tool_name="execute_command", arguments=arguments, risk_level="critical",
        )))
        note = await asyncio.wait_for(posts.get(), 5)
        assert backend.manager.resolve(note["request_id"], Resolution(approved=True))
        assert (await waiting).approved is True

    assert (note["status"], note["tool_name"]) == ("pending", "execute_command")
    assert note["arguments"] == {"command": "deploy [REDACTED]", "password": "[REDACTED]"}
    assert arguments["password"] == "hunter2"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [302, 307])
async def test_notify_does_not_follow_a_redirect(status, caplog):
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    reached = []

    async def moved(request):
        return web.Response(status=status, headers={"Location": "/elsewhere"})

    async def elsewhere(request):
        reached.append(request.method)
        return web.Response()

    app = web.Application()
    app.router.add_post("/push", moved)
    app.router.add_route("*", "/elsewhere", elsewhere)
    async with TestServer(app) as server:
        backend = GatewayApprovalBackend(notify_url=str(server.make_url("/push")))
        await backend._notify("1", ApprovalRequest(tool_name="rm", arguments={}, risk_level="high"))
    assert reached == []
    assert f"Notify webhook returned {status}" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_notify_does_not_log_the_url(caplog):
    backend = GatewayApprovalBackend(notify_url="push.example/s3cr3t-topic")  # no scheme
    await backend._notify("1", ApprovalRequest(tool_name="rm", arguments={}, risk_level="high"))
    assert "Notify webhook failed" in caplog.text
    assert "s3cr3t-topic" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("decision,expected,unexpected", [
    (TIMEOUT, "Timed out — not run", "Denied"),
    (DENIED, "Denied", "Timed out"),
])
async def test_telegram_card_shows_timeout(decision, expected, unexpected):
    from praisonai_bot.bots._telegram_approval import TelegramApproval

    bot = TelegramApproval(token="t", chat_id="1")
    bot._telegram_api = AsyncMock(return_value={"ok": True})
    req = ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
    await bot._update_message("1", 7, req, decision)

    method, payload = bot._telegram_api.call_args.args[:2]
    assert method == "editMessageText"
    assert "reply_markup" not in payload  # inert buttons are dropped
    assert expected in payload["text"]
    assert unexpected not in payload["text"].split("*Reason:*")[0]


@pytest.mark.asyncio
async def test_slack_card_shows_timeout():
    from praisonai_bot.bots._slack_approval import SlackApproval

    bot = SlackApproval(token="xoxb-t", channel="C1")
    bot._slack_api = AsyncMock(return_value={"ok": True})
    req = ApprovalRequest(tool_name="rm", arguments={}, risk_level="high")
    await bot._update_message("C1", "1.0", req, TIMEOUT)

    method, payload = bot._slack_api.call_args.args[:2]
    assert method == "chat.update"
    assert "Timed out — not run" in payload["text"]
