"""A turn that a limit or a cancel cut has no answer, also when LiteLLM replies with a notice.

Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio
import logging

import pytest

pytest.importorskip("litellm")

from .test_turn_time_limit import LIMIT, Token, _own_home, make, server  # noqa: E402,F401


def _start(agent, start, **kw):
    if start == "astart":
        return asyncio.run(agent.astart("go", stream=False, **kw))
    return agent.start("go", stream=False, **kw)


@pytest.fixture
def report(tmp_path):
    path = tmp_path / "report.md"
    path.write_text("the old report")
    return path


@pytest.mark.parametrize("start", ["start", "astart"])
@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
@pytest.mark.parametrize("route", ["litellm", "responses"])
def test_a_cut_turn_leaves_the_output_file_as_it_was(server, report, caplog, route, reason, start):
    agent = make(server, route)
    agent._output_file = report.name
    server.mode = "silent"
    kw = {}
    if reason == "timeout":
        agent.max_execution_time = LIMIT
    else:
        kw["cancel_token"] = Token().later()
    with caplog.at_level(logging.WARNING):
        reply = _start(agent, start, **kw)
    assert reply.startswith("Task interrupted: ") and agent.last_stop_reason == reason
    assert report.read_text() == "the old report"
    assert [r for r in caplog.records if report.name in r.getMessage() and reply in r.getMessage()]

    server.mode, agent.max_execution_time = "ok", None
    assert _start(agent, start) == "late"
    assert report.read_text() == "late"


@pytest.mark.parametrize("start", ["start", "astart"])
def test_only_the_turn_of_this_run_counts(server, report, monkeypatch, start):
    """Several runs may share the agent; the next one may already have reset its stop reason."""
    agent = make(server, "litellm")
    agent._output_file = report.name
    save = agent._save_output_to_file

    def late_save(*args):
        agent._last_stop_reason = "completed"
        return save(*args)

    monkeypatch.setattr(agent, "_save_output_to_file", late_save)
    server.mode, agent.max_execution_time = "silent", LIMIT
    _start(agent, start)
    assert report.read_text() == "the old report"

    # The model's own answer may read like the notice, also just before the limit.
    monkeypatch.setattr(agent.llm_instance, "get_response", lambda **kwargs: "Task interrupted: timeout")

    async def aresponse(**kwargs):
        return "Task interrupted: timeout"

    monkeypatch.setattr(agent.llm_instance, "get_response_async", aresponse)
    agent.max_execution_time = 60
    _start(agent, start)
    assert report.read_text() == "Task interrupted: timeout"
