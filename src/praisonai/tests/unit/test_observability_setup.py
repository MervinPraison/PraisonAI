import os
import subprocess
import sys
import types

import pytest

from praisonai.cli.app import _setup_langfuse_observability
from praisonai.flow import helpers as flow_helpers
from praisonai.observability import hooks
from praisonai.observability import langfuse as langfuse_obs


@pytest.fixture(autouse=True)
def _reset_langfuse_owner():
    langfuse_obs.reset_langfuse_observability_for_tests()
    yield
    langfuse_obs.reset_langfuse_observability_for_tests()


def test_flow_langfuse_context_observability_reuses_single_emitter(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")

    sink_instances = []
    set_calls = []

    class FakeSink:
        def __init__(self):
            sink_instances.append(self)

    class FakeContextTraceEmitter:
        def __init__(self, sink, enabled):
            self.sink = sink
            self.enabled = enabled

    fake_context_events_module = types.ModuleType("praisonaiagents.trace.context_events")
    fake_context_events_module.ContextTraceEmitter = FakeContextTraceEmitter
    fake_context_events_module.set_context_emitter = set_calls.append

    monkeypatch.setattr(langfuse_obs, "LangfuseSink", FakeSink)
    monkeypatch.setitem(sys.modules, "praisonaiagents.trace.context_events", fake_context_events_module)

    flow_helpers.setup_langfuse_context_observability()
    flow_helpers.setup_langfuse_context_observability()

    assert len(sink_instances) == 1
    assert len(set_calls) == 2
    assert set_calls[0] is set_calls[1]
    assert set_calls[0] is flow_helpers.get_langfuse_context_emitter()
    assert langfuse_obs.get_sink() is sink_instances[0]

    # The flow helper must delegate all owner state to observability/langfuse.py.
    assert not hasattr(flow_helpers, "_LANGFUSE_CONTEXT_EMITTER")
    assert not hasattr(flow_helpers, "_LANGFUSE_OBS_LOCK")
    assert not hasattr(flow_helpers, "reset_langfuse_context_observability_for_tests")


def test_flow_langfuse_setup_is_noop_when_observe_disabled(monkeypatch):
    monkeypatch.delenv("PRAISONAI_OBSERVE", raising=False)
    created = []

    def _unexpected_sink(*args, **kwargs):
        created.append((args, kwargs))
        raise AssertionError("LangfuseSink should not be constructed")

    monkeypatch.setattr(langfuse_obs, "LangfuseSink", _unexpected_sink)

    flow_helpers.setup_langfuse_context_observability()
    flow_helpers.setup_langfuse_context_observability()

    assert created == []
    assert langfuse_obs.get_sink() is None
    assert langfuse_obs.get_context_emitter() is None


def test_owner_degrades_gracefully_when_langfuse_package_missing(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")

    def _missing_package():
        raise ImportError("Langfuse is not installed")

    monkeypatch.setattr(langfuse_obs, "LangfuseSink", _missing_package)

    assert langfuse_obs.get_sink() is None
    assert langfuse_obs.install_context_emitter() is None
    flow_helpers.setup_langfuse_context_observability()


def test_cli_langfuse_client_import_does_not_import_requests():
    package_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    agents_root = os.path.abspath(os.path.join(package_root, "..", "praisonai-agents"))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [package_root, agents_root, env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)

    code = """
import sys

class _BlockRequests:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "requests" or fullname.startswith("requests."):
            raise ImportError("requests must not be imported at module import time")
        return None

sys.meta_path.insert(0, _BlockRequests())
import praisonai.cli.langfuse_client as client_module

assert "requests" not in sys.modules
assert not hasattr(client_module, "requests")
assert not hasattr(client_module, "HTTPBasicAuth")
"""

    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_init_observability_wires_langfuse_owner_without_breaking_stack(monkeypatch):
    calls = []
    monkeypatch.setattr(langfuse_obs, "install_context_emitter", lambda: calls.append("install"))
    monkeypatch.setattr(hooks, "discover_observability_sinks", lambda: [])
    monkeypatch.setattr(hooks, "_init_agentops", lambda *args, **kwargs: None)
    monkeypatch.setattr(hooks, "_end_agentops", lambda *args, **kwargs: None)

    token = hooks._run_stack.set(None)
    try:
        run = hooks.init_observability("test-framework")
        try:
            assert calls == ["install"]
            assert hooks._get_run_stack() == [run]
        finally:
            hooks.finalize_observability("test-framework", run=run)
        assert hooks._get_run_stack() == []
    finally:
        hooks._run_stack.reset(token)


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
