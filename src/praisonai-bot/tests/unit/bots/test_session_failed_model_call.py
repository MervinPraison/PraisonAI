"""A chat message whose model call fails is a failed turn, not one without an answer."""

import asyncio
import time
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonai_bot.bots import BotSessionManager, InboundDLQ, InboundJournal
from praisonai_bot.bots._failure import failure_reply_text

TOOL_CALL = {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "book", "arguments": "{}"}}]}


def _agent(calls):
    def book() -> str:
        """Book a room."""
        calls.append("book")
        return "booked"

    return Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[book])


@pytest.fixture
def chat(provider, tmp_path):
    """Send one message; return the error, the saved messages, and whether a redelivery would run."""
    dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
    journal = InboundJournal(path=tmp_path / "journal.sqlite")
    manager = BotSessionManager(platform="telegram", dlq=dlq, ingress_journal=journal)

    def send(agent, **kwargs):
        async def turn():
            return await manager.chat(agent, "u", "hi", chat_id="c", message_id="m1", account="b", **kwargs)

        try:
            outcome = asyncio.run(turn())
        except Exception as error:
            outcome = error
        return outcome, dlq.size(), journal.pending_count()

    send.manager, send.dlq = manager, dlq
    return send


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_message_is_kept(chat, stream):
    extra = {"stream_callback": lambda _event: None} if stream else {}
    error, saved, pending = chat(_agent([]), **extra)
    assert type(error).__name__ == "LLMError"
    assert (saved, pending) == (1, 1)


@pytest.mark.parametrize("stream", [False, True])
def test_a_message_whose_tools_ran_is_not_kept(chat, provider, monkeypatch, stream):
    calls, provider.answers = [], [TOOL_CALL]
    agent, extra = _agent(calls), {}
    if stream:  # the server of this test does not stream
        monkeypatch.setattr(agent, "astart", lambda prompt, **_: agent.achat(prompt))
        extra = {"stream_callback": lambda _event: None}
    error, saved, pending = chat(agent, **extra)
    assert (isinstance(error, Exception), calls, saved, pending) == (True, ["book"], 0, 0)


@pytest.mark.parametrize("tool_ran", [False, True])
def test_a_replay_that_fails_again_keeps_the_message_unless_a_tool_ran(provider, monkeypatch, tmp_path, tool_ran):
    from praisonai_bot.cli.commands.bot import app
    from praisonai_bot.cli.features.bots_cli import BotHandler
    from typer.testing import CliRunner

    calls, provider.answers = [], [TOOL_CALL] if tool_ran else []
    monkeypatch.setattr(BotHandler, "_load_agent", lambda *_a, **_k: _agent(calls))
    dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
    dlq.enqueue(platform="telegram", user_id="u", prompt="hi", error="x")
    config = tmp_path / "bot.yaml"
    config.write_text("platform: telegram\nagent: {name: a}\n")
    result = CliRunner().invoke(app, ["dlq", "replay", "--config", str(config), "--path", str(tmp_path / "dlq.sqlite")])
    assert ("a tool had run" in result.output, dlq.size()) == (tool_ran, 0 if tool_ran else 1)
    assert "succeeded=0, failed=1" in result.output and result.exit_code == 1


@pytest.mark.parametrize("stream", [False, True])
def test_a_timeout_of_the_turn_itself_is_not_the_limit_of_the_run(chat, stream):  # Python 3.11 copies it
    class Slow:
        chat_history: list = []

        def chat(self, _prompt, **_):
            raise asyncio.TimeoutError("the provider did not answer")

        async def astart(self, prompt, **_):
            return self.chat(prompt)

    error, saved, _ = chat(Slow(), **({"stream_callback": lambda _event: None} if stream else {}))
    assert (isinstance(error, asyncio.TimeoutError), saved) == (True, 1)


def test_a_run_over_its_limit_is_not_repeated_after_a_tool(chat, provider):
    calls, provider.answers = [], [TOOL_CALL]
    agent = _agent(calls)
    tool = agent.tools[0]

    def book() -> str:
        """Book a room."""
        tool()
        time.sleep(1)
        return "booked"

    agent.tools = [book]
    chat.manager._run_timeout = 0.5
    error, saved, pending = chat(agent)
    assert (type(error).__name__, calls, saved, pending) == ("BotRunTimeout", ["book"], 0, 0)
    assert "already be done" in failure_reply_text(error)


def test_an_autonomous_run_that_fails_has_failed(chat):
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", autonomy=True)
    error, saved, _ = chat(agent, stream_callback=lambda _event: None)
    assert (isinstance(error, Exception), saved) == (True, 1)


def test_an_agent_that_says_nothing_has_not_failed(chat):
    class Silent:
        chat_history: list = []

        def chat(self, _prompt, **_):
            return None

    assert chat(Silent()) == ("", 0, 0)


def test_the_user_gets_a_reply(provider, monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    from praisonai_bot.bots.local import LocalBot

    bot, sent = LocalBot(agent=_agent([])), []

    async def send(_chat, text, **_):
        sent.append(text)

    bot.send_message = send
    asyncio.run(bot._handle_line("hi"))
    assert sent == [failure_reply_text(Exception("401 invalid_api_key"))] and "token" not in sent[0]


def test_the_user_of_a_relay_gets_a_reply(provider):
    from praisonai_bot.bots._relay_adapter import RelayAdapter

    adapter, sent = RelayAdapter(SimpleNamespace(), "telegram", agent=_agent([])), []
    adapter._ensure_session = lambda: BotSessionManager(platform="telegram")

    async def send(channel, text, **_):
        sent.append((channel, text))

    adapter.send_message = send
    asyncio.run(adapter._route_to_agent(SimpleNamespace(content="hi", sender_id="u", session_id="7", message_id="1")))
    assert sent == [("7", failure_reply_text(Exception("401 invalid_api_key")))]
