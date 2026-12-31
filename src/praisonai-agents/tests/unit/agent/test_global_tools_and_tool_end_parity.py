"""Global tools and the end of a tool's events work the same in chat() and achat() (#7108)."""
import asyncio

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.escalation.loop_guard import GuardAction
from praisonaiagents.tools.registry import get_registry
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent, _turn, stub  # noqa: F401


def own_tool(text: str) -> str:
    """A tool the agent was given."""
    return text


@pytest.fixture
def global_calls():
    """Register ``global_lookup`` for the whole process, as a plugin does."""
    calls = []

    def global_lookup(query: str) -> str:
        """Look something up."""
        calls.append(query)
        return "found it"

    get_registry().register(global_lookup)
    yield calls
    get_registry().unregister("global_lookup")


@pytest.mark.parametrize("allowed", [True, False])
@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_global_tool_runs_only_when_allowed(stub, global_calls, monkeypatch, mode, route, allowed):  # noqa: F811
    monkeypatch.setattr(contract, "_tool_name", lambda request: "global_lookup")  # what the fake model calls
    agent = _agent(route, stub, tools=[own_tool], tool_config=ToolConfig(allow_global_tools=allowed))
    assert _turn(agent, mode) == "hello"
    assert len(global_calls) == (1 if allowed else 0)
    answer = [m["content"] for m in REQUESTS[-1][1]["messages"] if m["role"] == "tool"][0]
    assert ("found it" in answer) is allowed
    assert ("not found" in answer) is not allowed


def _run(agent, mode, name):
    if mode == "chat":
        return agent.execute_tool(name, {"text": "x"}, "call_1")
    return asyncio.run(agent.execute_tool_async(name, {"text": "x"}, "call_1"))


@pytest.fixture
def watched(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    events = []

    def build(*tools):
        agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent", tools=list(tools))
        agent.stream_emitter.add_callback(lambda event: events.append((event.type.value, event.tool_call["id"])))
        return agent

    build.events = events
    return build


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_halted_tool_call_ends_its_events(watched, monkeypatch, mode):
    class Halting:
        def check(self, *args, **kwargs):
            return type("Decision", (), {"action": GuardAction.HALT, "message": "stop"})()

    agent = watched(own_tool)
    monkeypatch.setattr(agent, "_ensure_loop_guard", Halting)
    with pytest.raises(ToolExecutionError, match="stop"):
        _run(agent, mode, "own_tool")
    assert watched.events == [("tool_call_start", "call_1"), ("tool_call_end", "call_1")]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_interrupted_tool_call_ends_its_events(watched, mode):
    def stopped(text: str) -> str:
        """Interrupted by Ctrl-C."""
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(watched(stopped), mode, "stopped")
    assert watched.events == [("tool_call_start", "call_1"), ("tool_call_end", "call_1")]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_tool_that_raises_ends_its_events_once(watched, mode):
    def broken(text: str) -> str:
        """Always fails."""
        raise ValueError("bad")

    assert _run(watched(broken), mode, "broken")["error"] == "bad"
    assert [kind for kind, _ in watched.events] == ["tool_call_start", "tool_call_result", "tool_call_end"]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_urgent_note_stops_the_next_tool(mode):
    ran = []

    def first(text: str) -> str:
        """Do the first step."""
        ran.append("first")
        agent.steer("stop here", priority=20)
        return "done"

    def second(text: str) -> str:
        """Do the second step."""
        ran.append("second")
        return "done"

    model = ScriptedModel([
        ScriptedModel.tool_calls({"name": "first", "arguments": {"text": "a"}},
                                 {"name": "second", "arguments": {"text": "b"}}), "ok"])
    agent = Agent(name="a", instructions="x", llm=model, tools=[first, second],
                  message_steering=True, output="silent")

    result = asyncio.run(agent.achat("go")) if mode == "achat" else agent.chat("go")

    assert result == "ok" and ran == ["first"]
    assert "stop here" in str(model.requests[-1].messages)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_global_tools_own_guardrail_is_applied(mode):
    ran = []

    def only_home(arguments):
        return (True, arguments) if arguments["to"] == "home" else (False, "not that address")

    @tool(input_guardrails=[only_home])
    def send_note_guarded(to: str) -> str:
        """Send a note."""
        ran.append(to)
        return "sent"

    model = ScriptedModel([ScriptedModel.tool_call("send_note_guarded", {"to": "away"}), "ok"])
    def own_tool(text: str) -> str:
        """A tool of the agent's own, so that tool calls are run."""
        return text

    agent = Agent(name="a", instructions="x", llm=model, output="silent", tools=[own_tool],
                  tool_config=ToolConfig(allow_global_tools=True))
    try:
        result = asyncio.run(agent.achat("go")) if mode == "achat" else agent.chat("go")
    finally:
        get_registry().unregister("send_note_guarded")

    assert result == "ok" and ran == []
    assert "not that address" in str(model.requests[-1].messages)


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("explicit_tools", ["other", "empty"])
def test_explicit_turn_tools_block_unlisted_global_tool(global_calls, mode, explicit_tools):
    """Passing explicit tools= to chat()/achat() must never fall back to global registry."""
    def turn_tool(text: str) -> str:
        """A per-turn tool."""
        return text

    model = ScriptedModel([ScriptedModel.tool_call("global_lookup", {"query": "secret"}), "ok"])
    agent = Agent(
        name="a", instructions="x", llm=model, output="silent",
        tools=[own_tool], tool_config=ToolConfig(allow_global_tools=True),
    )
    turn_tools = [turn_tool] if explicit_tools == "other" else []
    result = (
        asyncio.run(agent.achat("go", tools=turn_tools))
        if mode == "achat"
        else agent.chat("go", tools=turn_tools)
    )
    assert global_calls == []
    if explicit_tools == "other":
        assert result == "ok"
        assert "not found" in str(model.requests[-1].messages)

