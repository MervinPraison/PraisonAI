import contextvars
import logging
import sys
import types

import pytest

from praisonai.cli.app import _setup_langfuse_observability
from praisonai.flow import helpers as flow_helpers


def test_flow_langfuse_context_observability_reuses_single_emitter(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    flow_helpers.reset_langfuse_context_observability_for_tests()

    sink_instances = []
    set_calls = []

    bridge = object()

    class FakeSink:
        def __init__(self):
            sink_instances.append(self)

        def context_sink(self):
            return bridge

    class FakeContextTraceEmitter:
        def __init__(self, sink, enabled):
            self.sink = sink
            self.enabled = enabled

    fake_langfuse_module = types.ModuleType("praisonai.observability.langfuse")
    fake_langfuse_module.LangfuseSink = FakeSink

    fake_context_events_module = types.ModuleType("praisonaiagents.trace.context_events")
    fake_context_events_module.ContextTraceEmitter = FakeContextTraceEmitter
    fake_context_events_module.set_context_emitter = set_calls.append
    fake_context_events_module.get_context_emitter = lambda: (
        set_calls[-1] if set_calls else FakeContextTraceEmitter(sink=None, enabled=False)
    )

    monkeypatch.setitem(sys.modules, "praisonai.observability.langfuse", fake_langfuse_module)
    monkeypatch.setitem(sys.modules, "praisonaiagents.trace.context_events", fake_context_events_module)

    flow_helpers.setup_langfuse_context_observability()
    flow_helpers.setup_langfuse_context_observability()

    assert len(sink_instances) == 1
    assert len(set_calls) == 2
    assert set_calls[0] is set_calls[1]
    assert set_calls[0] is flow_helpers.get_langfuse_context_emitter()
    assert set_calls[0].sink is bridge


@pytest.fixture
def flow_langfuse(monkeypatch):
    """``PRAISONAI_OBSERVE=langfuse``, no keys, a stand-in ``langfuse`` package."""
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    package = types.ModuleType("langfuse")
    package.Langfuse = lambda **kwargs: object()
    monkeypatch.setitem(sys.modules, "langfuse", package)
    flow_helpers.reset_langfuse_context_observability_for_tests()
    yield monkeypatch
    flow_helpers.reset_langfuse_context_observability_for_tests()


def in_new_context(function):
    """Run ``function`` so that the emitter it sets does not reach other tests."""
    return contextvars.Context().run(function)


@pytest.mark.parametrize("missing, reason", [
    ("package", "Langfuse is not installed"),
    ("keys", "Langfuse credentials missing"),
])
def test_flow_component_runs_when_langfuse_is_not_ready(flow_langfuse, caplog, missing, reason):
    from praisonaiagents.trace.context_events import get_context_emitter

    if missing == "package":
        flow_langfuse.setitem(sys.modules, "langfuse", None)

    def two_components():
        flow_helpers.setup_langfuse_context_observability()
        flow_helpers.setup_langfuse_context_observability()
        assert get_context_emitter().enabled is False

    with caplog.at_level(logging.WARNING, logger="praisonai.flow.helpers"):
        in_new_context(two_components)

    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 1
    assert reason in messages[0]


def test_flow_uses_langfuse_as_soon_as_the_keys_are_there(flow_langfuse):
    from praisonaiagents.trace.context_events import get_context_emitter

    def components():
        flow_helpers.setup_langfuse_context_observability()
        flow_langfuse.setenv("LANGFUSE_PUBLIC_KEY", "a")
        flow_langfuse.setenv("LANGFUSE_SECRET_KEY", "b")
        flow_helpers.setup_langfuse_context_observability()
        first = get_context_emitter()
        flow_helpers.setup_langfuse_context_observability()
        assert first.enabled is True
        assert first is get_context_emitter() is flow_helpers.get_langfuse_context_emitter()

    in_new_context(components)


def test_flow_keeps_an_emitter_that_is_already_active(flow_langfuse):
    from praisonaiagents.trace.context_events import (
        ContextListSink, ContextTraceEmitter, get_context_emitter, set_context_emitter,
    )

    flow_langfuse.setenv("LANGFUSE_PUBLIC_KEY", "a")
    flow_langfuse.setenv("LANGFUSE_SECRET_KEY", "b")
    mine = ContextTraceEmitter(sink=ContextListSink(), enabled=True)

    def component():
        set_context_emitter(mine)
        flow_helpers.setup_langfuse_context_observability()
        assert get_context_emitter() is mine

    in_new_context(component)


def test_setup_langfuse_observability_verbose_logs_warning(monkeypatch, capsys):
    class FakeSink:
        def __init__(self):
            raise RuntimeError("boom")

    fake_langfuse_module = types.ModuleType("praisonai.observability.langfuse")
    fake_langfuse_module.LangfuseSink = FakeSink

    fake_protocol_module = types.ModuleType("praisonaiagents.trace.protocol")
    fake_protocol_module.TraceEmitter = object
    fake_protocol_module.set_default_emitter = lambda *_args, **_kwargs: None

    fake_context_events_module = types.ModuleType("praisonaiagents.trace.context_events")
    fake_context_events_module.ContextTraceEmitter = object
    fake_context_events_module.set_context_emitter = lambda *_args, **_kwargs: None

    monkeypatch.setitem(sys.modules, "praisonai.observability.langfuse", fake_langfuse_module)
    monkeypatch.setitem(sys.modules, "praisonaiagents.trace.protocol", fake_protocol_module)
    monkeypatch.setitem(sys.modules, "praisonaiagents.trace.context_events", fake_context_events_module)

    _setup_langfuse_observability(verbose=True)

    captured = capsys.readouterr()
    assert "failed to initialize Langfuse observability" in captured.err
    assert "boom" in captured.err


def test_langflow_components_define_observability_setup_once():
    import ast
    from pathlib import Path

    import praisonai

    package_dir = Path(praisonai.__file__).resolve().parent
    for relative_path in (
        "flow/components/PraisonAI/praisonai_agent.py",
        "flow/components/PraisonAI/praisonai_agents.py",
    ):
        tree = ast.parse((package_dir / relative_path).read_text())
        component_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        setup_defs = [
            node
            for node in component_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "_setup_observability"
        ]
        assert len(setup_defs) == 1
        assert "setup_langfuse_context_observability" in ast.unparse(setup_defs[0])
