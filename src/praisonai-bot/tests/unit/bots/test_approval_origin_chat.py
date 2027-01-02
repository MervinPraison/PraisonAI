"""``approval_channel: origin`` asks in the chat of the turn (PraisonAI #9112)."""

import asyncio

import pytest

from praisonaiagents.approval.protocols import ApprovalDecision, ApprovalRequest
from praisonaiagents.session.context import clear_session_context, set_session_context

from praisonai_bot.bots._approval_base import origin_chat
from praisonai_bot.bots._defaults import _wire_shell_approval_backend


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    for name in (
        "TELEGRAM_APPROVERS", "TELEGRAM_CHAT_ID", "SLACK_APPROVERS", "SLACK_APPROVAL_CHANNEL",
        "SLACK_CHANNEL", "DISCORD_APPROVERS", "DISCORD_APPROVAL_CHANNEL", "DISCORD_CHANNEL_ID",
        "APPROVAL_WEBHOOK_URL",
    ):
        monkeypatch.delenv(name, raising=False)


class _Agent:
    name = "a"


def _wire(channel_type, **ch_cfg):
    agent = _Agent()
    _wire_shell_approval_backend(
        agent, channel_type=channel_type, config=None, ch_cfg={"token": "t", **ch_cfg},
    )
    return agent._approval_backend


def _asked_in(backend, **turn):
    """The chat the Telegram card goes to for a turn, or the refusal reason."""
    sent = []

    async def send(target, presentation):
        sent.append(str(target))
        return "1"

    backend._channel_send_func = send
    backend._timeout = 0.05

    async def run():
        token = set_session_context(**turn) if turn else None
        try:
            return await backend.request_approval(
                ApprovalRequest(tool_name="execute_command", arguments={"command": "ls"}, risk_level="high")
            )
        finally:
            if token is not None:
                clear_session_context(token)

    decision = asyncio.run(run())
    return sent[0] if sent else decision.reason


def _turn(user, chat="-100", platform="telegram"):
    return {"platform": platform, "user_id": user, "chat_id": chat}


def test_an_approver_is_asked_in_the_chat_they_wrote_in():
    backend = _wire("telegram", approval_channel="origin", approval_users="111")
    assert _asked_in(backend, **_turn("111")) == "-100"


def test_another_sender_is_asked_in_the_usual_approval_chat(monkeypatch):
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    backend = _wire("telegram", approval_channel="origin", approval_users="111")
    assert _asked_in(backend, **_turn("222")) == "999"
    assert _asked_in(backend) == "999"  # no turn: a scheduled run
    assert _asked_in(backend, **_turn("111", platform="slack")) == "999"


def test_without_a_usual_chat_a_sender_who_may_not_answer_is_refused():
    backend = _wire("telegram", approval_channel="origin", approval_users="111")
    assert "may not answer approvals" in _asked_in(backend, **_turn("222"))


def test_without_the_setting_the_chat_of_the_turn_is_not_used():
    backend = _wire("telegram", approval_channel="999", approval_users="111")
    assert _asked_in(backend, **_turn("111")) == "999"


def test_the_approvers_do_not_change():
    backend = _wire("telegram", approval_channel="origin", approval_users="111")
    assert backend._allowed_actors == {"111"}


@pytest.mark.parametrize(
    "channel_type,attr,approver,other",
    [("slack", "_channel", "U1", "U2"), ("discord", "_channel_id", "11", "22")],
)
def test_slack_and_discord_follow_the_turn(channel_type, attr, approver, other):
    backend = _wire(channel_type, approval_channel="origin", approval_users=approver)
    assert backend._follow_origin is True
    assert getattr(backend, attr) == ""

    async def run():
        token = set_session_context(**_turn(other, platform=channel_type))
        try:
            return await backend.request_approval(
                ApprovalRequest(tool_name="execute_command", arguments={}, risk_level="high")
            )
        finally:
            clear_session_context(token)

    decision = asyncio.run(run())
    assert isinstance(decision, ApprovalDecision) and not decision.approved


def test_the_turn_is_seen_from_the_registry_thread_too():
    """Sync tools ask through a helper thread, which must keep the turn."""
    from praisonaiagents.approval.utils import run_coroutine_safely

    async def ask():
        return origin_chat("telegram", {"111"})

    async def run():
        token = set_session_context(**_turn("111"))
        try:
            return run_coroutine_safely(ask(), timeout=5)
        finally:
            clear_session_context(token)

    assert asyncio.run(run()) == "-100"


@pytest.mark.parametrize("sync", [True, False])
def test_a_tool_call_in_a_real_bot_turn_is_asked_in_that_chat(sync):
    """The turn must still be known where the agent's tool asks."""
    from praisonaiagents.approval.utils import run_coroutine_safely
    from praisonai_bot.bots._session import BotSessionManager

    seen = []

    async def ask():
        return origin_chat("telegram", {"111"})

    class Agent:
        name = "a"
        chat_history: list = []

        def chat(self, prompt, **kwargs):
            seen.append(run_coroutine_safely(ask(), timeout=5))
            return "done"

    class AsyncAgent(Agent):
        async def achat(self, prompt, **kwargs):
            seen.append(await ask())
            return "done"

    async def run():
        manager = BotSessionManager(platform="telegram")
        await manager.chat(Agent() if sync else AsyncAgent(), "111", "hi", chat_id="-100")

    asyncio.run(run())
    assert seen == ["-100"]


@pytest.mark.parametrize("background", [False, True])
def test_a_sub_agent_is_asked_in_that_chat(monkeypatch, background):
    """A background sub-agent's tool asks for the turn that started it."""
    from praisonaiagents import Agent
    from praisonaiagents.tools.subagent_tool import create_subagent_tool

    monkeypatch.setenv("TELEGRAM_CHAT_ID", "999")
    backend = _wire("telegram", approval_channel="origin", approval_users="111")
    sent, ran = [], []

    async def send(target, presentation):
        sent.append(str(target))
        return "1"

    backend._channel_send_func = send
    backend._timeout = 0.05

    def execute_command(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "ok"

    class Child:
        def chat(self, prompt):
            child = Agent(name="sub", model="gpt-4o-mini", tools=[execute_command], approval=backend)
            return str(child.execute_tool("execute_command", {"command": "ls"}))

    tool = create_subagent_tool(agent_factory=lambda **kwargs: Child())
    token = set_session_context(**_turn("111"))
    try:
        result = tool["function"](task="list", background=background)
    finally:
        clear_session_context(token)
    if background:
        from praisonaiagents.background.job_manager import get_job_manager

        result = get_job_manager().get_result(result["job_id"], timeout=10)

    assert result["success"], result
    assert set(sent) == {"-100"} and ran == []  # asked there, and not run unanswered
