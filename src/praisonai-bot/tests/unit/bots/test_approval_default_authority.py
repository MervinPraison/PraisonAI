"""Without an approver list, a group approval is answered by who asked (#8950)."""

import asyncio

import pytest

from praisonaiagents.approval.protocols import ApprovalRequest
from praisonaiagents.session.context import clear_session_context, set_session_context

from praisonai_bot.bots._approval_base import turn_approvers
from praisonai_bot.bots._presentation_approval_backend import PresentationApprovalBackend
from praisonai_bot.bots._telegram_approval import TelegramApproval


def _in_turn(fn, user="111", chat="-100", platform="telegram"):
    token = set_session_context(platform=platform, user_id=user, chat_id=chat)
    try:
        return fn()
    finally:
        clear_session_context(token)


def test_only_the_sender_in_the_chat_of_the_turn():
    assert _in_turn(lambda: turn_approvers(None, "-100", "telegram")) == {"111"}


@pytest.mark.parametrize("chat,platform", [("999", "telegram"), ("-100", "slack"), ("", "telegram")])
def test_another_chat_stays_open(chat, platform):
    assert _in_turn(lambda: turn_approvers(None, chat, platform)) is None


def test_outside_a_turn_and_without_a_sender_it_stays_open():
    assert turn_approvers(None, "-100") is None
    assert _in_turn(lambda: turn_approvers(None, "-100"), user="unknown") is None


def test_a_configured_list_is_not_changed():
    assert _in_turn(lambda: turn_approvers({"999"}, "-100")) == {"999"}
    assert _in_turn(lambda: turn_approvers(set(), "-100")) == set()


def _request():
    return ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high")


def test_presentation_card_in_a_group():
    backend = PresentationApprovalBackend(target="-100", timeout=5)
    request = _request()

    async def run():
        shown = asyncio.Event()

        async def send(target, presentation):
            shown.set()
            return "1"

        backend._channel_send_func = send
        token = set_session_context(platform="telegram", user_id="111", chat_id="-100")
        try:
            waiting = asyncio.ensure_future(backend.request_approval(request))
            await shown.wait()
            assert not await backend.handle_callback(request.approval_id, "allow", actor="222")
            assert await backend.handle_callback(request.approval_id, "allow", actor="111")
            return await waiting
        finally:
            clear_session_context(token)

    assert asyncio.run(run()).approved


def _telegram_group(monkeypatch):
    """A Telegram backend with no list, where another member taps before the sender."""
    monkeypatch.delenv("TELEGRAM_APPROVERS", raising=False)
    approval = TelegramApproval(token="t", chat_id="-100", poll_interval=0.01, timeout=5)

    def tap(update_id, user, data):
        return {"update_id": update_id, "callback_query": {
            "id": str(update_id), "data": data, "from": {"id": user},
            "message": {"message_id": 7, "chat": {"id": -100}},
        }}

    updates = [tap(1, 222, "approve"), tap(2, 111, "deny")]

    async def api(method, payload, session=None):
        if method == "sendMessage":
            return {"ok": True, "result": {"message_id": 7}}
        if method == "getUpdates":
            return {"ok": True, "result": [updates.pop(0)] if updates else []}
        return {"ok": True, "result": {}}

    approval._telegram_api = api
    return approval


def test_telegram_polling_ignores_another_member_of_the_group(monkeypatch):
    approval = _telegram_group(monkeypatch)

    async def run():
        token = set_session_context(platform="telegram", user_id="111", chat_id="-100")
        try:
            return await approval.request_approval(_request())
        finally:
            clear_session_context(token)

    decision = asyncio.run(run())
    assert decision.approver == "111" and not decision.approved


@pytest.mark.parametrize("background", [False, True])
def test_only_the_sender_answers_for_a_sub_agent(monkeypatch, background):
    from praisonaiagents import Agent
    from praisonaiagents.background.job_manager import get_job_manager
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    approval = _telegram_group(monkeypatch)
    ran = []

    def execute_command(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "ok"

    class Child:
        def chat(self, prompt):
            child = Agent(name="sub", model="gpt-4o-mini", tools=[execute_command], approval=approval)
            return str(child.execute_tool("execute_command", {"command": "ls"}))

    tool = create_subagent_tool(agent_factory=lambda **kwargs: Child())
    result = _in_turn(lambda: tool["function"](task="list", background=background))
    if background:
        result = get_job_manager().get_result(result["job_id"], timeout=10)

    # The other member's "approve" is ignored; the sender's "deny" decides.
    assert result["success"] and ran == [], result


def test_a_restart_keeps_the_sender_only_rule(tmp_path):
    from praisonai_bot.bots._approval_store import ApprovalStore
    from praisonai_bot.bots._presentation_approval import PresentationApprovalHandler

    async def run():
        store = ApprovalStore(str(tmp_path / "approvals.db"))
        before = PresentationApprovalHandler(store=store)
        waiting = asyncio.ensure_future(before.request_approval(
            tool_name="t", arguments={}, approval_id="a1", allowed_actors={"111"},
        ))
        while not await store.list_pending():
            await asyncio.sleep(0.01)
        after = PresentationApprovalHandler(store=store)
        assert await after.rehydrate(allowed_actors=None) == 1
        assert not after.is_authorized("a1", "222")
        assert after.is_authorized("a1", "111")
        waiting.cancel()

    asyncio.run(run())
