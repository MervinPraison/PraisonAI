"""Nothing of an ``ephemeral()`` block stays, also what arrives after it or runs on a fork."""
import json
from types import SimpleNamespace

import pytest

from praisonaiagents import MemoryConfig
from praisonaiagents.agent.turn_history import chat_with_transcript_filter
from praisonaiagents.tools.call_executor import defer, resolve_deferred
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    MODES, REQUESTS, ROUTES, _agent, _turn, stub,
)

LATE = "the result that came late"


def _turn_in(agent, mode, prompt):
    if mode == "filter":
        return chat_with_transcript_filter(agent, prompt, should_commit=lambda reply: True)
    return _turn(agent, mode, prompt=prompt)


def _job(handle):
    def job(query: str):
        """Start a job."""
        return defer(note="queued", handle_id=handle)

    return job


def _stored(folder):
    return "\n".join(path.read_text(errors="ignore") for path in folder.rglob("*") if path.is_file())


@pytest.mark.parametrize("mode", [*MODES, "filter"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_late_result_of_an_ephemeral_turn_is_dropped(stub, route, mode, tmp_path):  # noqa: F811
    handle = f"ephemeral-{route}-{mode}"
    agent = _agent(route, stub, memory=MemoryConfig(auto_save="saved"))
    agent.chat("a turn to keep")
    history = list(agent.chat_history)
    agent.tools = [_job(handle)]
    with agent.ephemeral():
        assert _turn_in(agent, mode, "a turn to forget") == "hello"
    assert resolve_deferred(handle, LATE)
    assert agent.chat_history == history

    agent.tools = []
    agent.chat("the next turn")
    agent._auto_save_session()
    assert LATE not in json.dumps(REQUESTS[-1][1])
    stored = _stored(tmp_path)
    assert "a turn to keep" in stored and "the next turn" in stored
    assert LATE not in stored and "a turn to forget" not in stored


@pytest.mark.parametrize("mode", [*MODES, "filter"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_a_result_that_comes_inside_the_block_is_used_there(stub, route, mode):  # noqa: F811
    handle = f"inside-{route}-{mode}"
    agent = _agent(route, stub, tools=[_job(handle)])
    with agent.ephemeral():
        _turn_in(agent, mode, "go")
        resolve_deferred(handle, LATE)
        assert LATE in str(agent.chat_history)
    assert agent.chat_history == []


@pytest.mark.parametrize("mode", ["chat", "filter"])
def test_no_memory_is_written_inside_the_block(stub, mode, monkeypatch):  # noqa: F811
    from praisonaiagents.memory import auto_memory
    seen = []
    monkeypatch.setattr(auto_memory, "AutoMemory", lambda *args, **kwargs: SimpleNamespace(
        process_interaction=lambda *args, **kwargs: seen.append(args)))
    agent = _agent("openai_client", stub)
    agent._auto_memory, agent._memory_instance = True, SimpleNamespace(
        store_long_term=lambda *args, **kwargs: seen.append(args),
        store_short_term=lambda *args, **kwargs: seen.append(args))
    with agent.ephemeral():
        _turn_in(agent, mode, "my name is Ada")
    assert seen == []
    _turn_in(agent, mode, "my name is Ada")
    assert seen


def test_no_compaction_checkpoint_is_written_inside_the_block(stub):  # noqa: F811
    summaries = []
    agent = _agent("openai_client", stub)
    agent._session_id = "s"
    agent._session_store = SimpleNamespace(
        append_compaction_checkpoint=lambda session_id, summary, **usage: summaries.append(summary))
    with agent.ephemeral():
        agent._persist_compaction_checkpoint(SimpleNamespace(summary="inside"))
    agent._persist_compaction_checkpoint(SimpleNamespace(summary="outside"))
    assert summaries == ["outside"]
