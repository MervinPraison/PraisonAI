"""Every handoff execute path must apply the tool policy and report a failed
target turn as a failure (#7108).

Paths: Handoff sync/async/tool function and TypedHandoff sync/async.
No LLM calls: the target's chat/achat are replaced.
"""
import asyncio

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import (
    Handoff,
    HandoffConfig,
    HandoffToolPolicy,
    TypedHandoff,
)


def search(query: str) -> str:
    """Search."""
    return query


def shell_exec(cmd: str) -> str:
    """Run a shell command."""
    return cmd


class Payload(BaseModel):
    order: int


def _tool_names(tools):
    if tools is None:
        return None
    return sorted(getattr(t, "__name__", str(t)) for t in tools)


def _pair(failure=None):
    source = Agent(name="Src", instructions="route", tools=[search, shell_exec])
    target = Agent(name="Tgt", instructions="work", tools=[search, shell_exec])
    seen = {}

    def chat(prompt, tools=None, **kwargs):
        seen["tools"] = tools
        target._last_error = None
        if failure == "provider":
            target._last_error = RuntimeError("401 invalid api key")
        return "done" if failure is None else None

    async def achat(prompt, tools=None, **kwargs):
        return chat(prompt, tools=tools, **kwargs)

    target.chat = chat
    target.achat = achat
    return source, target, seen


def _config():
    return HandoffConfig(tool_policy=HandoffToolPolicy(blocked_tools=["shell_exec"]))


def _run(path, source, target):
    """Run one path; return (succeeded, error_text)."""
    if path == "handoff_sync":
        r = Handoff(agent=target, config=_config()).execute_programmatic(source, "go")
        return r.success, r.error
    if path == "handoff_async":
        r = asyncio.run(Handoff(agent=target, config=_config()).execute_async(source, "go"))
        return r.success, r.error
    if path == "handoff_tool":
        out = Handoff(agent=target, config=_config()).to_tool_function(source)(task="go")
        if isinstance(out, dict):
            return not out.get("handoff_failed"), out.get("error")
        return True, None
    h = TypedHandoff(agent=target, input_schema=Payload, config=_config())
    if path == "typed_sync":
        r = h.execute_programmatic(source, Payload(order=7))
    else:
        r = asyncio.run(h.execute_async(source, Payload(order=7)))
    return r.success, r.error


PATHS = ["handoff_sync", "handoff_async", "handoff_tool", "typed_sync", "typed_async"]


@pytest.mark.parametrize("path", PATHS)
def test_tool_policy_applied_on_every_path(path):
    source, target, seen = _pair()
    ok, err = _run(path, source, target)
    assert ok, err
    assert _tool_names(seen["tools"]) == ["search"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    ("failure", "expected_error"),
    [("provider", "401 invalid api key"), ("blocked", "The target turn produced no response")],
)
def test_failed_target_turn_reported_as_failure(path, failure, expected_error):
    source, target, _ = _pair(failure)
    ok, err = _run(path, source, target)
    assert ok is False
    assert expected_error in (err or "")


def _recording_memory(source, fails=False):
    told = []

    class Memory:
        def on_delegation(self, task, result, *, agent_name="", metadata=None):
            told.append((task, result, agent_name, metadata))
            if fails:
                raise RuntimeError("memory is down")

    source._memory_instance = Memory()
    return told


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("fails", [False, True])
def test_source_memory_is_told_once_on_every_path(path, fails):
    source, target, _ = _pair()
    told = _recording_memory(source, fails)
    ok, err = _run(path, source, target)
    assert ok, err
    assert [entry[1:] for entry in told] == [("done", "Tgt", {"handoff_depth": 1})]
    assert ("order" if path.startswith("typed") else "go") in told[0][0]


@pytest.mark.parametrize("path", PATHS)
def test_source_memory_hears_nothing_of_a_failed_handoff(path):
    source, target, _ = _pair("provider")
    told = _recording_memory(source)
    assert _run(path, source, target)[0] is False
    assert told == []


def test_typed_handoff_with_a_text_tells_the_memory_once():
    source, target, _ = _pair()
    told = _recording_memory(source)
    handoff = TypedHandoff(agent=target, input_schema=Payload, config=_config())
    assert handoff.execute_programmatic(source, "go").success
    assert asyncio.run(handoff.execute_async(source, "go")).success
    assert len(told) == 2
