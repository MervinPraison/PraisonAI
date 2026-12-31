"""A handoff swaps the target's history only once it has the target's turn (PY-B24)."""
import threading

import pytest

from praisonaiagents import Agent, Handoff, HandoffConfig, tool
from praisonaiagents.errors import HandoffTimeoutError
from praisonaiagents.model_harness import ScriptedModel

WAIT = 10


@pytest.fixture(autouse=True)
def _own_folders(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _busy_target():
    """A target whose chat() is inside a tool until ``release`` is set."""
    inside, release = threading.Event(), threading.Event()

    @tool
    def wait() -> str:
        """Wait."""
        inside.set()
        assert release.wait(WAIT)
        return "done"

    model = ScriptedModel([ScriptedModel.tool_call("wait"), "the reply", "from the handoff"])
    target = Agent(name="target", instructions="x", llm=model, tools=[wait], output="silent")
    chat = threading.Thread(target=target.chat, args=("the question",), daemon=True)
    chat.start()
    assert inside.wait(WAIT)
    return target, chat, release


def _contents(agent):
    return [message.get("content") for message in agent.chat_history]


def test_a_handoff_that_times_out_drops_nothing_of_a_running_chat():
    target, chat, release = _busy_target()
    source = Agent(name="source", instructions="x", output="silent")
    handoff = Handoff(agent=target, config=HandoffConfig(timeout_seconds=0.3))
    source.chat_history = [{"role": "user", "content": "earlier"}]

    with pytest.raises(HandoffTimeoutError):
        handoff.execute_programmatic(source, "go", {"messages": source.chat_history})
    release.set()
    chat.join(WAIT)
    assert not chat.is_alive()
    assert "the question" in _contents(target) and "the reply" in _contents(target)


def test_a_target_with_slots_needs_no_turn_lock():
    from praisonaiagents.agent.turn_lock import holding_turn

    class Slotted:
        __slots__ = ()

    with holding_turn(Slotted()) as held:
        assert held
