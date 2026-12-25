"""Swallowed failures in the run journal, runtime plugin discovery, the task
guardrail model lookup and the context trace sink leave a debug trace (T-08).

Each block used to be ``except Exception: pass``. The fallbacks are unchanged;
these tests pin that, and that a debug record with a traceback is written.
"""

import ast
import importlib.metadata
import logging
import types
from pathlib import Path

import pytest

import praisonaiagents
from praisonaiagents import Agent
from praisonaiagents.agent import chat_mixin
from praisonaiagents.config import loader
from praisonaiagents.runtime import registry
from praisonaiagents.task import task as task_mod
from praisonaiagents.trace import context_events

_FILES = [
    "runtime/journal.py",
    "runtime/registry.py",
    "task/task.py",
    "trace/context_events.py",
]


def _silent_broad_handlers(rel):
    path = Path(praisonaiagents.__file__).parent / rel
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.ExceptHandler) and len(node.body) == 1
                and isinstance(node.body[0], ast.Pass)):
            continue
        t = node.type
        names = ([t.id] if isinstance(t, ast.Name)
                 else [e.id for e in t.elts if isinstance(e, ast.Name)]
                 if isinstance(t, ast.Tuple) else [])
        if t is None or {"Exception", "BaseException"} & set(names):
            found.append((rel, node.lineno))
    return found


@pytest.mark.parametrize("rel", _FILES)
def test_no_silent_broad_handlers_left(rel):
    assert _silent_broad_handlers(rel) == []


def _debug_records(caplog, logger_name):
    return [r for r in caplog.records
            if r.name == logger_name and r.levelno == logging.DEBUG and r.exc_info]


def test_trace_sink_failure_is_logged_and_emission_continues(caplog):
    class _BrokenSink:
        def emit(self, event):
            raise RuntimeError("sink broke")

        def flush(self):
            pass

        def close(self):
            pass

    emitter = context_events.ContextTraceEmitter(sink=_BrokenSink(), session_id="s1")

    with caplog.at_level(logging.DEBUG, logger=context_events.__name__):
        emitter.agent_start("writer")
        emitter.agent_start("writer")

    records = _debug_records(caplog, context_events.__name__)
    assert len(records) == 2
    assert "AGENT_START" in records[0].getMessage()


def test_small_model_lookup_failure_is_logged_and_primary_model_used(monkeypatch, caplog):
    asked = []

    def _boom(**kwargs):
        raise RuntimeError("config broke")

    def _create(**params):
        asked.append(params["model"])
        message = types.SimpleNamespace(content="PASS")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    monkeypatch.setattr(loader, "get_small_model", _boom)
    agent = Agent(instructions="test", model="gpt-4o-mini")
    completions = types.SimpleNamespace(create=_create)
    agent._Agent__openai_client = types.SimpleNamespace(
        sync_client=types.SimpleNamespace(chat=types.SimpleNamespace(completions=completions)))

    with caplog.at_level(logging.DEBUG, logger=chat_mixin.logger.name):
        task = task_mod.Task(description="d", agent=agent, guardrails="Reply must be polite")

    assert any("Small-model lookup" in r.getMessage() for r in _debug_records(caplog, chat_mixin.logger.name))
    assert task._guardrail_fn("hello") == (True, "hello")
    assert asked == ["gpt-4o-mini"]


def test_runtime_discovery_failure_is_logged_and_registry_unchanged(monkeypatch, caplog):
    def _boom(**kwargs):
        raise RuntimeError("metadata broke")

    before = dict(registry._runtimes)
    monkeypatch.setattr(importlib.metadata, "entry_points", _boom)

    with caplog.at_level(logging.DEBUG, logger=registry.__name__):
        result = registry._discover_entry_point_runtimes()

    assert result is None
    assert registry._runtimes == before
    assert _debug_records(caplog, registry.__name__)
