"""T-08, agent/chat_mixin.py: swallowed failures are logged at debug and the
result is unchanged (no block in this file runs from a finalizer).
"""
import logging
import types

import pytest

import praisonaiagents.agent.chat_mixin as cm
from praisonaiagents import Agent
from tests.source_scan import silent_handlers


def _boom():
    raise RuntimeError("boom")


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    a = Agent(name="a", instructions="hi")
    a.execution = types.SimpleNamespace(
        resolved_max_steps=_boom, resolved_max_tool_calls=_boom,
        max_steps=7, max_tool_calls_per_turn=4,
    )
    return a


def _records(caplog, text):
    return [r for r in caplog.records if text in r.getMessage() and r.exc_info]


def test_no_silent_broad_handlers_left():
    assert silent_handlers("agent/chat_mixin.py") == []


def test_failing_step_resolver_is_logged_and_max_steps_used(agent, caplog):
    with caplog.at_level(logging.DEBUG, logger=cm.logger.name):
        assert agent._resolve_max_steps(10) == 7
    assert _records(caplog, "resolved_max_steps() failed")


def test_failing_tool_call_resolver_is_logged_and_field_used(agent, caplog):
    with caplog.at_level(logging.DEBUG, logger=cm.logger.name):
        assert agent._resolve_max_tool_calls(10) == 4
    assert _records(caplog, "resolved_max_tool_calls() failed")
