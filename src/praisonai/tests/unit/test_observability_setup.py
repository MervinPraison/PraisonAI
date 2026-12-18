import json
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
    from praisonaiagents.trace.context_events import (
        ContextNoOpSink,
        ContextTraceEmitter,
        set_context_emitter,
    )

    langfuse_obs.reset_langfuse_observability_for_tests()
    disabled = ContextTraceEmitter(sink=ContextNoOpSink(), enabled=False)
    set_context_emitter(disabled)
    yield
    langfuse_obs.reset_langfuse_observability_for_tests()
    set_context_emitter(disabled)


class _FakeBridge:
    def __init__(self, owner):
        self.owner = owner
        self.events = []
        self.flushed = 0
        self.closed = 0

    def emit(self, event):
        self.events.append(event)

    def flush(self):
        self.flushed += 1

    def close(self):
        self.closed += 1


def _install_fake_langfuse_sink(monkeypatch):
    sink_instances = []

    class FakeSink:
        def __init__(self):
            self.bridge = _FakeBridge(self)
            sink_instances.append(self)

        def context_sink(self):
            return self.bridge

        def flush(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(langfuse_obs, "LangfuseSink", FakeSink)
    return sink_instances


def test_flow_langfuse_context_observability_reuses_single_emitter(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)

    from praisonaiagents.trace.context_events import get_context_emitter

    flow_helpers.setup_langfuse_context_observability()
    flow_helpers.setup_langfuse_context_observability()

    assert len(sink_instances) == 1
    emitter = flow_helpers.get_langfuse_context_emitter()
    assert emitter is flow_helpers.get_langfuse_context_emitter()
    assert emitter is get_context_emitter()
    assert emitter is langfuse_obs.get_context_emitter()
    # The emitter must receive ContextEvents through the bridge, not the raw sink.
    assert emitter._sink is sink_instances[0].bridge
    assert emitter._sink is not sink_instances[0]
    assert langfuse_obs.get_sink() is sink_instances[0]

    # The flow helper must delegate all owner state to observability/langfuse.py.
    assert not hasattr(flow_helpers, "_LANGFUSE_CONTEXT_EMITTER")
    assert not hasattr(flow_helpers, "_LANGFUSE_OBS_LOCK")
    assert not hasattr(flow_helpers, "reset_langfuse_context_observability_for_tests")


def test_install_context_emitter_uses_context_sink_bridge(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)

    emitter = langfuse_obs.install_context_emitter()

    assert emitter is langfuse_obs.get_context_emitter()
    assert emitter._sink is sink_instances[0].bridge
    assert emitter._sink is not sink_instances[0]


def test_cli_langfuse_setup_reuses_owner_sink_and_emitter(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import get_context_emitter
    from praisonaiagents.trace.protocol import get_default_emitter, set_default_emitter

    previous_action_emitter = get_default_emitter()
    try:
        _setup_langfuse_observability()

        assert len(sink_instances) == 1
        sink = sink_instances[0]
        assert langfuse_obs.get_sink() is sink
        assert get_default_emitter()._sink is sink
        assert get_context_emitter() is langfuse_obs.get_context_emitter()
        assert get_context_emitter()._sink is sink.bridge

        # A later observability session must reuse the owner's emitter instead
        # of installing a second Langfuse sink/bridge beside the CLI's one.
        with hooks.observability_session("test"):
            assert get_context_emitter() is langfuse_obs.get_context_emitter()
            get_context_emitter().agent_start("Researcher")

        assert len(sink_instances) == 1
        assert get_context_emitter() is langfuse_obs.get_context_emitter()
        assert get_context_emitter()._sink is sink.bridge
        assert len(sink.bridge.events) == 1
    finally:
        set_default_emitter(previous_action_emitter)


def test_cli_langfuse_setup_enables_owner_without_env(monkeypatch):
    monkeypatch.delenv("PRAISONAI_OBSERVE", raising=False)
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import get_context_emitter
    from praisonaiagents.trace.protocol import get_default_emitter, set_default_emitter

    previous_action_emitter = get_default_emitter()
    try:
        _setup_langfuse_observability()

        assert len(sink_instances) == 1
        assert get_context_emitter() is langfuse_obs.get_context_emitter()
        assert get_default_emitter()._sink is sink_instances[0]
    finally:
        set_default_emitter(previous_action_emitter)


def test_activate_context_emitter_preserves_active_emitter_and_restores(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import (
        ContextTraceEmitter,
        get_context_emitter,
        set_context_emitter,
    )

    recorded = []

    class RecordingSink:
        def emit(self, event):
            recorded.append(event)

        def flush(self):
            pass

        def close(self):
            pass

    original_sink = RecordingSink()
    active = ContextTraceEmitter(sink=original_sink, session_id="replay-run", enabled=True)
    set_context_emitter(active)

    activation = langfuse_obs.activate_context_emitter()
    assert activation is not None
    assert activation.emitter is active
    assert get_context_emitter() is active
    active.agent_start("Researcher")

    assert len(recorded) == 1
    assert len(sink_instances[0].bridge.events) == 1
    assert sink_instances[0].bridge.events[0] is recorded[0]
    assert recorded[0].sequence_num == 0
    assert recorded[0].session_id == "replay-run"

    activation.restore()
    assert get_context_emitter() is active
    assert active._sink is original_sink
    active.agent_end("Researcher")
    assert len(recorded) == 2
    assert len(sink_instances[0].bridge.events) == 1


def test_activate_context_emitter_refcounts_overlapping_runs(monkeypatch):
    import contextvars

    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import (
        ContextTraceEmitter,
        set_context_emitter,
    )

    recorded = []

    class RecordingSink:
        def emit(self, event):
            recorded.append(event)

        def flush(self):
            pass

        def close(self):
            pass

    original_sink = RecordingSink()
    active = ContextTraceEmitter(sink=original_sink, session_id="replay-overlap", enabled=True)
    set_context_emitter(active)

    ctx_a = contextvars.copy_context()
    ctx_b = contextvars.copy_context()
    activation_a = ctx_a.run(langfuse_obs.activate_context_emitter)
    activation_b = ctx_b.run(langfuse_obs.activate_context_emitter)

    assert activation_a is not None and activation_b is not None
    assert activation_a.emitter is active and activation_b.emitter is active
    key_a = ctx_a.run(lambda: langfuse_obs._active_run_key_var.get())
    key_b = ctx_b.run(lambda: langfuse_obs._active_run_key_var.get())
    assert key_a and key_b and key_a != key_b

    ctx_a.run(activation_a.restore)
    active.agent_start("Researcher")
    assert len(recorded) == 1
    assert len(sink_instances[0].bridge.events) == 1

    ctx_b.run(activation_b.restore)
    assert active._sink is original_sink
    active.agent_end("Researcher")
    assert len(recorded) == 2
    assert len(sink_instances[0].bridge.events) == 1


def test_permanent_install_survives_temporary_fanout_restore(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import (
        ContextTraceEmitter,
        set_context_emitter,
    )

    class RecordingSink:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

        def flush(self):
            pass

        def close(self):
            pass

    original_sink = RecordingSink()
    active = ContextTraceEmitter(sink=original_sink, session_id="replay-permanent", enabled=True)
    set_context_emitter(active)

    activation = langfuse_obs.activate_context_emitter()
    assert activation is not None
    langfuse_obs.install_context_emitter()
    activation.restore()

    # The permanent install keeps the shared recorder emitter fanned out to
    # Langfuse after the temporary run releases its reference.
    assert active._sink is not original_sink
    active.agent_start("Researcher")
    assert len(original_sink.events) == 1
    assert len(sink_instances[0].bridge.events) == 1


def test_permanent_install_survives_temporary_langfuse_restore(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import get_context_emitter

    activation = langfuse_obs.activate_context_emitter()
    assert activation is not None
    assert get_context_emitter() is langfuse_obs.get_context_emitter()

    installed = langfuse_obs.install_context_emitter()
    assert installed is langfuse_obs.get_context_emitter()
    activation.restore()

    # Permanent installation must not be undone by the earlier temporary
    # activation's token reset.
    assert get_context_emitter() is langfuse_obs.get_context_emitter()
    assert get_context_emitter().enabled


def test_permanent_install_inside_record_is_invalidated_after_scope(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record
    from praisonaiagents.trace.context_events import get_context_emitter

    with record(run_id="run-perm-record") as rec:
        flow_helpers.setup_langfuse_context_observability()
        assert get_context_emitter() is rec.emitter
    assert not get_context_emitter().enabled

    # A later temporary observability run must still restore the disabled
    # context; a permanent install from inside record() must not leak.
    with hooks.observability_session("test"):
        pass
    assert not get_context_emitter().enabled


def test_out_of_order_finalize_keeps_langfuse_emitter_for_other_run(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import get_context_emitter

    token = hooks._run_stack.set(None)
    try:
        run_a = hooks.init_observability("a")
        emitter = get_context_emitter()
        assert emitter is langfuse_obs.get_context_emitter()
        assert emitter.enabled

        run_b = hooks.init_observability("b")
        assert get_context_emitter() is emitter

        # Explicit finalize supports out-of-order teardown: A finishing first
        # must not remove the emitter still used by B.
        hooks.finalize_observability("a", run=run_a)
        assert get_context_emitter() is emitter
        assert get_context_emitter().enabled

        hooks.finalize_observability("b", run=run_b)
        assert not get_context_emitter().enabled
    finally:
        hooks._run_stack.reset(token)


def test_out_of_order_finalize_keeps_newer_run_key(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import get_context_emitter

    token = hooks._run_stack.set(None)
    try:
        run_a = hooks.init_observability("a")
        key_a = langfuse_obs._active_run_key_var.get()
        run_b = hooks.init_observability("b")
        key_b = langfuse_obs._active_run_key_var.get()
        assert key_a and key_b and key_a != key_b

        # Explicit finalize supports out-of-order teardown: A finishing first
        # must not overwrite the run key B is still using for its spans.
        hooks.finalize_observability("a", run=run_a)
        assert langfuse_obs._active_run_key_var.get() == key_b
        assert get_context_emitter().enabled

        hooks.finalize_observability("b", run=run_b)
        assert langfuse_obs._active_run_key_var.get() is None
        assert not get_context_emitter().enabled
    finally:
        hooks._run_stack.reset(token)


def test_nested_permanent_install_preserves_outer_langfuse_marker(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record
    from praisonaiagents.trace.context_events import get_context_emitter

    activation = langfuse_obs.activate_context_emitter()
    assert get_context_emitter() is langfuse_obs.get_context_emitter()
    langfuse_obs.install_context_emitter()  # permanent on the Langfuse emitter

    with record(run_id="run-nested-permanent") as rec:
        langfuse_obs.install_context_emitter()  # permanent on recorder emitter
        assert get_context_emitter() is rec.emitter

    # record() restored the Langfuse emitter; its permanent marker must have
    # survived the nested permanent installation on the recorder emitter.
    assert get_context_emitter() is langfuse_obs.get_context_emitter()
    activation.restore()
    assert get_context_emitter() is langfuse_obs.get_context_emitter()
    assert get_context_emitter().enabled


def test_finalize_inside_record_keeps_recorder_emitter(monkeypatch, tmp_path):
    import json

    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record
    from praisonaiagents.trace.context_events import get_context_emitter

    token = hooks._run_stack.set(None)
    try:
        run_a = hooks.init_observability("a")
        run_b = hooks.init_observability("b")
        hooks.finalize_observability("a", run=run_a)

        with record(run_id="run-finalize-inside") as rec:
            hooks.finalize_observability("b", run=run_b)
            # The recorder emitter installed by record() must remain active
            # after the last shared Langfuse run finalizes mid-recording.
            assert get_context_emitter() is rec.emitter
            rec.emitter.agent_start("DuringRecord")

        events = [
            json.loads(line)
            for line in rec.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(
            event["event_type"] == "agent_start" and event.get("agent_name") == "DuringRecord"
            for event in events
        )

        # The deferred token reset is applied when the outer scope's emitter is
        # current again on the next activation.
        with hooks.observability_session("later"):
            pass
        assert not get_context_emitter().enabled
    finally:
        hooks._run_stack.reset(token)


def test_nested_disabled_scope_preserves_shared_install_records(monkeypatch):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    _install_fake_langfuse_sink(monkeypatch)
    from praisonaiagents.trace.context_events import (
        ContextNoOpSink,
        ContextTraceEmitter,
        get_context_emitter,
        reset_context_emitter,
        set_context_emitter,
    )

    base = get_context_emitter()
    activation_a = langfuse_obs.activate_context_emitter()
    assert get_context_emitter() is langfuse_obs.get_context_emitter()

    other = ContextTraceEmitter(sink=ContextNoOpSink(), enabled=False)
    token_other = set_context_emitter(other)
    activation_b = langfuse_obs.activate_context_emitter()
    assert get_context_emitter() is langfuse_obs.get_context_emitter()

    activation_b.restore()
    assert get_context_emitter() is other

    # Unwind the temporary disabled scope and confirm A's own reset token is
    # still intact instead of having been overwritten by B's shared record.
    reset_context_emitter(token_other)
    assert get_context_emitter() is langfuse_obs.get_context_emitter()
    activation_a.restore()
    assert get_context_emitter() is base


def test_successive_record_permanent_installs_release_previous_emitter(monkeypatch, tmp_path):
    import gc
    import weakref

    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record

    with record(run_id="run-first-perm") as first:
        flow_helpers.setup_langfuse_context_observability()
        first_emitter_ref = weakref.ref(first.emitter)
        first_writer_ref = weakref.ref(first.writer)
    del first
    gc.collect()
    assert first_emitter_ref() is None

    with record(run_id="run-second-perm") as second:
        flow_helpers.setup_langfuse_context_observability()
        assert len(langfuse_obs._fanout_attachments) <= 1
        assert second.emitter._sink is not second.writer

    gc.collect()
    assert first_writer_ref() is None
    assert len(langfuse_obs._fanout_attachments) <= 1


def test_permanent_install_in_outer_record_survives_inner_record(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record
    from praisonaiagents.trace.context_events import get_context_emitter

    with record(run_id="run-outer-perm") as outer:
        flow_helpers.setup_langfuse_context_observability()
        bridge = sink_instances[0].bridge
        with record(run_id="run-inner-temp"):
            with hooks.observability_session("test"):
                pass
        assert get_context_emitter() is outer.emitter
        before = len(bridge.events)
        outer.emitter.agent_start("OuterAgent")
        assert len(bridge.events) == before + 1


def test_observability_session_keeps_replay_recording_with_langfuse(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_OBSERVE", "langfuse")
    monkeypatch.setenv("PRAISONAI_TRACES_DIR", str(tmp_path))
    sink_instances = _install_fake_langfuse_sink(monkeypatch)
    from praisonai.replay import record
    from praisonaiagents.trace.context_events import get_context_emitter

    with record(run_id="run-langfuse-replay") as rec:
        with hooks.observability_session("test"):
            assert get_context_emitter() is rec.emitter
            get_context_emitter().agent_start("Researcher")
        assert get_context_emitter() is rec.emitter
        get_context_emitter().agent_end("Researcher")

    assert not get_context_emitter().enabled
    events = [
        json.loads(line)
        for line in rec.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [event["event_type"] for event in events] == [
        "session_start",
        "agent_start",
        "agent_end",
        "session_end",
    ]
    assert len(sink_instances[0].bridge.events) == 1
    assert sink_instances[0].bridge.events[0].event_type.value == "agent_start"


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

    class FakeActivation:
        def restore(self):
            calls.append("restore")

    monkeypatch.setattr(
        langfuse_obs,
        "activate_context_emitter",
        lambda: calls.append("activate") or FakeActivation(),
    )
    monkeypatch.setattr(hooks, "discover_observability_sinks", lambda: [])
    monkeypatch.setattr(hooks, "_init_agentops", lambda *args, **kwargs: None)
    monkeypatch.setattr(hooks, "_end_agentops", lambda *args, **kwargs: None)

    token = hooks._run_stack.set(None)
    try:
        run = hooks.init_observability("test-framework")
        try:
            assert calls == ["activate"]
            assert hooks._get_run_stack() == [run]
        finally:
            hooks.finalize_observability("test-framework", run=run)
        assert calls == ["activate", "restore"]
        assert hooks._get_run_stack() == []
    finally:
        hooks._run_stack.reset(token)


def test_setup_langfuse_observability_verbose_logs_warning(monkeypatch, capsys):
    class FakeSink:
        def __init__(self):
            raise RuntimeError("boom")

    fake_langfuse_module = types.ModuleType("praisonai.observability.langfuse")
    fake_langfuse_module.LangfuseSink = FakeSink

    def _fake_get_sink(*, force=False):
        raise RuntimeError("boom")

    fake_langfuse_module.get_sink = _fake_get_sink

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
