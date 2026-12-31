"""Caller-mode autonomy says so when its turn gave no answer.

Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio

import pytest

pytest.importorskip("litellm")

from .test_turn_time_limit import LIMIT, ROUTES, Token, _own_home, make, server  # noqa: E402,F401

STARTS = pytest.mark.parametrize("start", ["start", "astart", "astart in a budget"])


def _start(agent, start, **kw):
    if start == "start":
        return agent.start("go", stream=False, **kw)
    if start == "astart in a budget":
        kw["timeout"] = 60
    return asyncio.run(agent.astart("go", stream=False, **kw))


@STARTS
@pytest.mark.parametrize("route", ROUTES)
def test_a_failed_model_call_is_not_a_success(server, route, start):
    agent = make(server, route, autonomy=True, retry=False)
    server.mode = "final"
    result = _start(agent, start)
    assert (result.success, result.completion_reason) == (False, "error")
    assert "down" in result.error and result.output == result.error

    server.mode = "ok"
    result = _start(agent, start)
    assert (result.success, result.completion_reason, result.output, result.error) == (
        True, "caller_mode", "late", None)


@STARTS
def test_a_blocked_turn_is_not_a_success(server, start):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    hooks = HookRegistry()
    agent = make(server, "native", autonomy=True, hooks=hooks)
    hooks.register_function(HookEvent.BEFORE_AGENT, lambda data: HookResult.deny("no"))
    agent._last_error = RuntimeError("from an earlier turn")
    result = _start(agent, start)
    assert (result.success, result.completion_reason, result.error) == (
        False, "error", "the turn produced no response")


@pytest.mark.parametrize("start", ["start", "astart"])
@pytest.mark.parametrize("stop, reason", [("limit", "timeout"), ("cancel", "interrupted")])
@pytest.mark.parametrize("route", ["litellm", "responses"])
def test_a_cut_turn_is_not_a_success(server, route, stop, reason, start):
    """LiteLLM replies with a notice; the OpenAI-native route raises here."""
    agent = make(server, route, autonomy=True)
    server.mode, kw = "silent", {}
    if stop == "limit":
        agent.max_execution_time = LIMIT
    else:
        kw["cancel_token"] = Token().later()
    result = _start(agent, start, **kw)
    assert (result.success, result.completion_reason) == (False, reason)
    assert result.output.startswith("Task interrupted: ")


@pytest.mark.parametrize("answer", ["", "Task interrupted: timeout"])
def test_an_answer_is_a_success_whatever_it_says(server, monkeypatch, answer):
    agent = make(server, "native", autonomy=True)
    monkeypatch.setattr(agent, "chat", lambda *args, **kwargs: answer)
    result = agent.start("go", stream=False)
    assert (result.success, result.completion_reason, result.output) == (True, "caller_mode", answer)
