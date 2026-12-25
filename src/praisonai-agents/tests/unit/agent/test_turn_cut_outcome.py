"""``return_outcome=True`` does not call a turn completed that a limit or a cancel cut.

LiteLLM replies to such a turn with a notice, where the OpenAI-native route raises.
Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio

import pytest

pytest.importorskip("litellm")

from praisonaiagents.agent.autonomy import AutonomyResult  # noqa: E402

from .test_turn_time_limit import LIMIT, ROUTES, Token, _own_home, make, server  # noqa: E402,F401

ITERATIVE = {"mode": "iterative", "max_iterations": 2}
OUTCOMES = {"run": {}, "astart": {"stream": False}, "astart in a budget": {"stream": False, "timeout": 60}}


def _outcome(agent, way, **kw):
    kw = {**OUTCOMES[way], **kw, "return_outcome": True}
    return agent.run("go", **kw) if way == "run" else asyncio.run(agent.astart("go", **kw))


@pytest.mark.parametrize("way", OUTCOMES)
@pytest.mark.parametrize("stop", ["limit", "cancel"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_cut_turn_is_not_completed(server, route, stop, way):
    agent = make(server, route)
    server.mode, kw = "silent", {}
    if stop == "limit":
        agent.max_execution_time = LIMIT
    else:
        kw["cancel_token"] = Token().later()
    outcome = _outcome(agent, way, **kw)
    assert (outcome.reason, outcome.output, outcome.error) == ("cancelled", None, None)

    server.mode, agent.max_execution_time = "ok", None
    outcome = _outcome(agent, way)
    assert (outcome.reason, outcome.output) == ("completed", "late")


def test_an_answer_that_reads_like_the_notice_is_completed(server, monkeypatch):
    agent = make(server, "litellm")
    monkeypatch.setattr(agent.llm_instance, "get_response", lambda **kwargs: "Task interrupted: timeout")
    agent.max_execution_time = 60
    outcome = _outcome(agent, "run")
    assert (outcome.reason, outcome.output) == ("completed", "Task interrupted: timeout")


@pytest.mark.parametrize("route", ROUTES)
def test_an_autonomous_run_out_of_time_is_not_completed(server, route):
    agent = make(server, route, autonomy=ITERATIVE)
    server.mode, agent.max_execution_time = "silent", LIMIT
    outcome = _outcome(agent, "astart")
    assert (outcome.reason, outcome.output) == ("cancelled", None)


@pytest.mark.parametrize("reason, expected", [
    ("interrupted", "cancelled"), ("error", "failed"), ("max_iterations", "completed"), ("doom_loop", "completed")])
def test_the_outcome_of_an_unsuccessful_autonomous_run(server, monkeypatch, reason, expected):
    agent = make(server, "native", autonomy=ITERATIVE)

    async def autonomous(**kwargs):
        return AutonomyResult(success=False, output="text", completion_reason=reason,
                              error="no model" if reason == "error" else None)

    monkeypatch.setattr(agent, "run_autonomous_async", autonomous)
    outcome = _outcome(agent, "astart")
    assert (outcome.reason, outcome.error) == (expected, "no model" if reason == "error" else None)
    assert outcome.output == ("text" if expected == "completed" else None)


def test_a_success_field_of_the_users_own_result_is_not_read(server, monkeypatch):
    from pydantic import BaseModel

    class Check(BaseModel):
        success: bool

    agent = make(server, "native")
    monkeypatch.setattr(agent, "chat", lambda *args, **kwargs: Check(success=False))
    assert _outcome(agent, "run").reason == "completed"
