"""Unit tests for the opt-in warm local runtime.

Covers the runtime descriptor lockfile lifecycle, the thin client's
transparent fall-back, and an end-to-end loopback round-trip against the
stdlib HTTP runtime server using a stubbed warm agent.
"""

import os
import threading
import time

import pytest

from praisonai.runtime import (
    RuntimeClient,
    RuntimeDescriptor,
    RuntimeUnavailable,
    get_runtime_descriptor,
    get_runtime_lock_path,
    get_runtime_version,
    versions_compatible,
)


@pytest.fixture(autouse=True)
def isolated_project(tmp_path, monkeypatch):
    """Run inside a temp project dir so the per-project lockfile doesn't leak.

    The runtime descriptor is project-scoped (``<cwd>/.praisonai/runtime``), so
    chdir-ing into a temp dir isolates each test's lockfile.
    """
    monkeypatch.chdir(tmp_path)
    yield


def test_descriptor_write_read_roundtrip():
    desc = RuntimeDescriptor(host="127.0.0.1", port=12345, token="secret", pid=os.getpid())
    path = desc.write()
    assert path.exists()
    # Token file should not be world-readable.
    if os.name == "posix":
        assert (os.stat(path).st_mode & 0o077) == 0

    loaded = RuntimeDescriptor.read()
    assert loaded is not None
    assert loaded.host == "127.0.0.1"
    assert loaded.port == 12345
    assert loaded.token == "secret"
    assert loaded.base_url == "http://127.0.0.1:12345"


def test_descriptor_missing_returns_none():
    assert RuntimeDescriptor.read() is None
    assert get_runtime_descriptor() is None


def test_get_runtime_descriptor_removes_stale_lock():
    # A pid that is not alive should be treated as stale and cleaned up.
    desc = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=2147483600)
    desc.write()
    assert get_runtime_lock_path().exists()

    result = get_runtime_descriptor(require_alive=True)
    assert result is None
    assert not get_runtime_lock_path().exists()


@pytest.mark.skip(reason="Test hangs indefinitely - needs investigation and proper fix")
def test_get_runtime_descriptor_keeps_live_lock():
    desc = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=os.getpid())
    desc.write()
    result = get_runtime_descriptor(require_alive=True)
    assert result is not None
    assert result.pid == os.getpid()


def test_client_unreachable_raises():
    # Nothing is listening on this port; the client should report unavailable.
    desc = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=os.getpid())
    client = RuntimeClient(desc, timeout=1.0)
    assert client.ping() is False
    with pytest.raises(RuntimeUnavailable):
        client.run("hello")


def test_run_evicts_agent_on_failure():
    """A failed agent.start() must evict the cached agent so state can't bleed."""
    from praisonai.runtime.server import WarmRuntime

    class _FlakyAgent:
        created = 0
        total_calls = 0

        def __init__(self, *args, **kwargs):
            type(self).created += 1

        def start(self, prompt):
            type(self).total_calls += 1
            # Only the very first call (on the first agent) fails.
            if type(self).total_calls == 1:
                raise RuntimeError("boom")
            return f"ok: {prompt}"

    runtime = WarmRuntime()

    def _fake_get_agent(key):
        with runtime._lock:
            agent = runtime._agents.get(key)
            if agent is None:
                agent = _FlakyAgent()
                runtime._agents[key] = agent
            return agent

    runtime._get_agent = _fake_get_agent  # type: ignore[assignment]

    with pytest.raises(RuntimeError):
        runtime.run("first")
    # The failed agent should have been dropped from the cache.
    assert runtime._agents == {}

    # Next call builds a fresh agent and succeeds.
    assert runtime.run("second") == "ok: second"
    assert _FlakyAgent.created == 2


def test_run_clears_chat_history_between_successful_runs():
    """Successful runs must not leak prior conversation into the next /run call."""
    from praisonai.runtime.server import WarmRuntime

    class _StatefulAgent:
        def __init__(self, *args, **kwargs):
            self.chat_history = []

        def start(self, prompt):
            self.chat_history.append({"role": "user", "content": prompt})
            self.chat_history.append({"role": "assistant", "content": f"echo: {prompt}"})
            return f"echo: {prompt}"

        def _replace_chat_history(self, history):
            self.chat_history = list(history)

    runtime = WarmRuntime()

    def _fake_get_agent(key):
        with runtime._lock:
            agent = runtime._agents.get(key)
            if agent is None:
                agent = _StatefulAgent()
                runtime._agents[key] = agent
            return agent

    runtime._get_agent = _fake_get_agent  # type: ignore[assignment]

    assert runtime.run("first") == "echo: first"
    agent = runtime._agents["__default__"]
    assert len(agent.chat_history) == 0

    assert runtime.run("second") == "echo: second"
    assert len(agent.chat_history) == 0


def test_run_skips_warm_runtime_when_auto_save_enabled(monkeypatch):
    """Default runs auto-save sessions; the warm path must not bypass that."""
    import importlib

    attach_calls = []

    def _fake_attach(*args, **kwargs):
        attach_calls.append(True)
        return False

    monkeypatch.setattr("praisonai.cli.commands.run._try_attach_runtime", _fake_attach)

    mock_praison = type("P", (), {"config_list": [{}], "handle_direct_prompt": lambda self, p: "ok"})()
    main_mod = importlib.import_module("praisonai.cli.main")
    monkeypatch.setattr(main_mod, "PraisonAI", lambda **_: mock_praison)

    mock_output = type("O", (), {
        "is_json_mode": False,
        "emit_result": lambda *a, **k: None,
    })()
    monkeypatch.setattr("praisonai.cli.commands.run.get_output_controller", lambda: mock_output)

    from praisonai.cli.commands.run import _run_prompt

    _run_prompt("hello", no_save=False)
    assert attach_calls == []


def test_run_attaches_warm_runtime_when_no_save(monkeypatch):
    """With --no-save, the warm path may attach when no other flags block it."""
    import importlib

    attach_calls = []

    def _fake_attach(*args, **kwargs):
        attach_calls.append(True)
        return False

    monkeypatch.setattr("praisonai.cli.commands.run._try_attach_runtime", _fake_attach)

    mock_praison = type("P", (), {"config_list": [{}], "handle_direct_prompt": lambda self, p: "ok"})()
    main_mod = importlib.import_module("praisonai.cli.main")
    monkeypatch.setattr(main_mod, "PraisonAI", lambda **_: mock_praison)

    mock_output = type("O", (), {
        "is_json_mode": False,
        "emit_result": lambda *a, **k: None,
    })()
    monkeypatch.setattr("praisonai.cli.commands.run.get_output_controller", lambda: mock_output)

    from praisonai.cli.commands.run import _run_prompt

    _run_prompt("hello", no_save=True)
    assert len(attach_calls) == 1


def test_run_skips_warm_runtime_when_thinking_budget_set(monkeypatch):
    """An explicit --thinking budget must stay in-process so it isn't dropped.

    The warm runtime reuses a cached agent and does not carry a per-call thinking
    budget, so attach-eligible ``run --thinking ...`` invocations would silently
    lose the requested setting if they attached.
    """
    import importlib

    attach_calls = []

    def _fake_attach(*args, **kwargs):
        attach_calls.append(True)
        return False

    monkeypatch.setattr("praisonai.cli.commands.run._try_attach_runtime", _fake_attach)

    mock_praison = type("P", (), {"config_list": [{}], "handle_direct_prompt": lambda self, p: "ok"})()
    main_mod = importlib.import_module("praisonai.cli.main")
    monkeypatch.setattr(main_mod, "PraisonAI", lambda **_: mock_praison)

    mock_output = type("O", (), {
        "is_json_mode": False,
        "emit_result": lambda *a, **k: None,
    })()
    monkeypatch.setattr("praisonai.cli.commands.run.get_output_controller", lambda: mock_output)

    from praisonai.cli.commands.run import _run_prompt

    _run_prompt("hello", no_save=True, thinking_budget=1024)
    assert attach_calls == []


@pytest.mark.parametrize("ceiling", [8192, 16384, 64000])
def test_run_attaches_warm_runtime_for_known_model_without_explicit_max_tokens(
    monkeypatch, tmp_path, ceiling
):
    """A known model's resolved output ceiling must not disqualify warm attach.

    ``_resolve_max_tokens`` resolves an omitted ``--max-tokens`` to the model's
    known ceiling (e.g. 8192, 16384, 64000), which differs from the 16000
    unknown-model fallback. That resolved default is not a user override and
    must remain eligible for the warm runtime.
    """
    from typer.testing import CliRunner
    from praisonai_code.cli.commands import run as run_cmd
    from praisonai_code.cli.configuration import resolver

    attach_calls = []

    def _fake_attach(prompt, **kwargs):
        attach_calls.append((prompt, kwargs))
        return True

    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for env_var in ("OPENAI_MODEL_NAME", "MODEL_NAME", "PRAISONAI_MODEL", "PRAISONAI_AGENT_MODEL"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(run_cmd, "_try_attach_runtime", _fake_attach)
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: ceiling,
    )
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: kwargs.get("model"),
    )

    result = CliRunner().invoke(
        run_cmd.app, ["--no-save", "--model", "gpt-4o", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert len(attach_calls) == 1
    assert attach_calls[0][0] == "hello"
    assert attach_calls[0][1]["model"] == "gpt-4o"


def test_run_attaches_warm_runtime_for_known_default_model_and_session(
    monkeypatch, tmp_path
):
    """A known model from default resolution or --session also attaches warm."""
    from typer.testing import CliRunner
    from praisonai_code.cli.commands import run as run_cmd
    from praisonai_code.cli.configuration import resolver
    from praisonai_code.cli.state import project_sessions

    attach_calls = []

    def _fake_attach(prompt, **kwargs):
        attach_calls.append((prompt, kwargs))
        return True

    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for env_var in ("OPENAI_MODEL_NAME", "MODEL_NAME", "PRAISONAI_MODEL", "PRAISONAI_AGENT_MODEL"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(run_cmd, "_try_attach_runtime", _fake_attach)
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 64000,
    )
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: kwargs.get("model"),
    )
    monkeypatch.setattr(
        "praisonai_code.cli.configuration.model_resolver.explain_default_model",
        lambda **kwargs: ("anthropic/claude-sonnet-4-20250514", "config"),
    )
    monkeypatch.setattr(project_sessions, "session_exists_anywhere", lambda sid: sid == "sess-1")
    monkeypatch.setattr(project_sessions, "find_session_model", lambda sid: None)

    res_default = CliRunner().invoke(run_cmd.app, ["--no-save", "hello"])
    assert res_default.exit_code == 0, res_default.output
    assert len(attach_calls) == 1
    assert attach_calls[0][1]["model"] == "anthropic/claude-sonnet-4-20250514"

    res_session = CliRunner().invoke(
        run_cmd.app, ["--session", "sess-1", "--model", "gpt-4o", "follow up"]
    )
    assert res_session.exit_code == 0, res_session.output
    assert len(attach_calls) == 2
    assert attach_calls[1][1]["session_id"] == "sess-1"
    assert attach_calls[1][1]["model"] == "gpt-4o"


@pytest.mark.parametrize("explicit_budget", ["2048", "16000"])
def test_run_skips_warm_runtime_when_max_tokens_explicitly_set(
    monkeypatch, tmp_path, explicit_budget
):
    """An explicit ``--max-tokens`` (even 16000) must stay in-process."""
    import importlib
    from typer.testing import CliRunner
    from praisonai_code.cli.commands import run as run_cmd
    from praisonai_code.cli.configuration import resolver

    attach_calls = []

    def _fake_attach(*args, **kwargs):
        attach_calls.append(True)
        return True

    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for env_var in ("OPENAI_MODEL_NAME", "MODEL_NAME", "PRAISONAI_MODEL", "PRAISONAI_AGENT_MODEL"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(run_cmd, "_try_attach_runtime", _fake_attach)
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 64000,
    )
    monkeypatch.setattr(
        "praisonai_code.llm.credentials.ensure_configured_or_onboard",
        lambda **kwargs: kwargs.get("model"),
    )

    mock_praison = type(
        "P", (), {"config_list": [{}], "handle_direct_prompt": lambda self, p: "ok"}
    )()
    main_mod = importlib.import_module("praisonai.cli.main")
    monkeypatch.setattr(main_mod, "PraisonAI", lambda **_: mock_praison)

    result = CliRunner().invoke(
        run_cmd.app,
        ["--no-save", "--model", "gpt-4o", "--max-tokens", explicit_budget, "hello"],
    )
    assert result.exit_code == 0, result.output
    assert attach_calls == []


def test_run_prompt_direct_explicit_max_tokens_stays_in_process(monkeypatch):
    """Direct ``_run_prompt`` callers passing a non-default max_tokens stay in-process."""
    import importlib

    attach_calls = []
    monkeypatch.setattr(
        "praisonai.cli.commands.run._try_attach_runtime",
        lambda *a, **k: attach_calls.append(True) or False,
    )
    mock_praison = type(
        "P", (), {"config_list": [{}], "handle_direct_prompt": lambda self, p: "ok"}
    )()
    main_mod = importlib.import_module("praisonai.cli.main")
    monkeypatch.setattr(main_mod, "PraisonAI", lambda **_: mock_praison)
    mock_output = type(
        "O", (), {"is_json_mode": False, "emit_result": lambda *a, **k: None}
    )()
    monkeypatch.setattr(
        "praisonai.cli.commands.run.get_output_controller", lambda: mock_output
    )

    from praisonai.cli.commands.run import _run_prompt

    _run_prompt("hello", no_save=True, model="gpt-4o", max_tokens=2048)
    assert attach_calls == []


@pytest.mark.allow_sleep
def test_server_roundtrip(monkeypatch):
    """Boot the real stdlib server with a stubbed agent and round-trip a prompt."""
    from praisonai.runtime import server as server_mod

    class _StubAgent:
        def __init__(self, *args, **kwargs):
            pass

        def start(self, prompt):
            return f"echo: {prompt}"

    # Stub the lazy Agent import inside WarmRuntime._get_agent.
    import praisonaiagents

    monkeypatch.setattr(praisonaiagents, "Agent", _StubAgent, raising=False)

    # Run the server in a background thread on an auto-selected port.
    t = threading.Thread(
        target=server_mod.serve_runtime,
        kwargs={"host": "127.0.0.1", "port": 0, "idle_timeout": 0},
        daemon=True,
    )
    t.start()

    # Wait for the lockfile to appear (server bound + descriptor written).
    descriptor = None
    for _ in range(50):
        descriptor = get_runtime_descriptor()
        if descriptor is not None:
            break
        time.sleep(0.05)
    assert descriptor is not None, "runtime did not start"

    try:
        client = RuntimeClient(descriptor, timeout=5.0)
        assert client.ping() is True
        result = client.run("world")
        assert result == "echo: world"

        # Wrong token must be rejected.
        bad = RuntimeDescriptor(
            host=descriptor.host, port=descriptor.port, token="wrong", pid=descriptor.pid
        )
        bad_client = RuntimeClient(bad, timeout=5.0)
        assert bad_client.ping() is False
    finally:
        # Stop the server by hitting it from another thread is complex; instead
        # rely on daemon thread + test process teardown. Clean the lockfile.
        RuntimeDescriptor.remove()


# --- Version-compat handshake -------------------------------------------------


def test_versions_compatible_major_match():
    assert versions_compatible("2.3.4", "2.9.0") is True
    assert versions_compatible("2.0.0", "2.0.0") is True


def test_versions_compatible_major_mismatch_or_missing():
    assert versions_compatible("2.3.4", "3.0.0") is False
    assert versions_compatible("", "2.0.0") is False
    assert versions_compatible("2.0.0", "") is False
    assert versions_compatible(None, "2.0.0") is False


def test_descriptor_version_roundtrip_and_compatible():
    desc = RuntimeDescriptor(
        host="127.0.0.1", port=1, token="t", pid=os.getpid(),
        version=get_runtime_version(),
    )
    desc.write()
    loaded = RuntimeDescriptor.read()
    assert loaded is not None
    assert loaded.version == get_runtime_version()
    assert loaded.is_compatible() is True


def test_descriptor_missing_version_is_incompatible():
    # An older runtime wrote no version field; treat it as incompatible.
    desc = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=os.getpid())
    assert desc.version == ""
    assert desc.is_compatible() is False


def test_get_runtime_descriptor_require_compatible_skips_mismatch():
    # Live pid but an incompatible (bogus) version -> not returned when
    # require_compatible is set.
    desc = RuntimeDescriptor(
        host="127.0.0.1", port=1, token="t", pid=os.getpid(),
        version="99.0.0-incompatible",
    )
    desc.write()
    assert get_runtime_descriptor(require_compatible=False) is not None
    assert get_runtime_descriptor(require_compatible=True) is None


def test_daemon_start_rejects_incompatible_live_runtime():
    """`daemon start` must not report a version-mismatched runtime as already
    running: that strands the user with an orphan run/attach can't talk to.
    It should error and point at `daemon stop` instead.
    """
    import typer
    from praisonai.cli.commands import daemon as daemon_cmd

    # A live (this pid) but incompatible runtime sits in the lockfile.
    RuntimeDescriptor(
        host="127.0.0.1", port=1, token="t", pid=os.getpid(),
        version="99.0.0-incompatible",
    ).write()

    with pytest.raises(typer.Exit) as exc:
        daemon_cmd.daemon_start(
            host="127.0.0.1", port=0, model=None,
            idle_timeout=0.0, background=False,
        )
    # Non-zero exit => the user is told to stop the old runtime, not a silent
    # "already running" success (which would be exit 0).
    assert exc.value.exit_code == 1


# --- Live session event fan-out ----------------------------------------------


def test_session_event_hub_fan_out():
    from praisonai.runtime.server import SessionEventHub

    hub = SessionEventHub()
    q1 = hub.subscribe("sess-a")
    q2 = hub.subscribe("sess-a")
    q_other = hub.subscribe("sess-b")

    hub.publish("sess-a", {"type": "run.start"})
    assert q1.get_nowait() == {"type": "run.start"}
    assert q2.get_nowait() == {"type": "run.start"}
    assert q_other.empty()

    hub.unsubscribe("sess-a", q1)
    hub.publish("sess-a", {"type": "run.result"})
    assert q2.get_nowait() == {"type": "run.result"}
    assert hub.has_subscribers("sess-b") is True  # sess-b still subscribed

    hub.unsubscribe("sess-a", q2)
    assert hub.has_subscribers("sess-a") is False


def test_warm_runtime_publishes_session_events():
    from praisonai.runtime.server import WarmRuntime

    class _StubAgent:
        def __init__(self, *a, **k):
            pass

        def start(self, prompt):
            return f"echo: {prompt}"

    runtime = WarmRuntime()

    def _fake_get_agent(key):
        return _StubAgent()

    # A run with ``session_id`` routes to the stateful per-session path, so stub
    # both the stateless per-model builder and the per-session builder to keep
    # this unit test off the real Agent/LLM while still exercising the event
    # fan-out contract (run.start + run.result under the session id).
    runtime._get_agent = _fake_get_agent  # type: ignore[assignment]
    runtime._get_session_agent = lambda session_id, model: _StubAgent()  # type: ignore[assignment]

    q = runtime.hub.subscribe("sess-x")
    result = runtime.run("hello", session_id="sess-x")
    assert result == "echo: hello"

    start = q.get_nowait()
    assert start["type"] == "run.start"
    assert start["session_id"] == "sess-x"
    done = q.get_nowait()
    assert done["type"] == "run.result"
    assert done["result"] == "echo: hello"


def _record_subscriptions(monkeypatch, server_mod):
    """Return a dict of session id -> threading.Event set when a client subscribes.

    The attach tests used a fixed sleep before starting the run; when the SSE
    subscription took longer, ``run.start`` was published to nobody and the
    test failed intermittently (seen on main and in CI).
    """
    seen = {}
    real = server_mod.SessionEventHub.subscribe

    def subscribe(self, session_id):
        q = real(self, session_id)
        seen.setdefault(session_id, threading.Event()).set()
        return q

    monkeypatch.setattr(server_mod.SessionEventHub, "subscribe", subscribe)
    return seen


def _wait_subscribed(seen, session_id, timeout=5.0):
    event = seen.setdefault(session_id, threading.Event())
    assert event.wait(timeout), f"attach client never subscribed to {session_id!r}"


@pytest.mark.allow_sleep
def test_attach_streams_live_session_events(monkeypatch):
    """End-to-end: a run with session_id is observable via client.attach()."""
    from praisonai.runtime import server as server_mod

    class _SlowAgent:
        def __init__(self, *a, **k):
            pass

        def start(self, prompt):
            # Give the attach subscriber time to connect first.
            time.sleep(0.2)
            return f"done: {prompt}"

    import praisonaiagents

    monkeypatch.setattr(praisonaiagents, "Agent", _SlowAgent, raising=False)
    subscribed = _record_subscriptions(monkeypatch, server_mod)

    t = threading.Thread(
        target=server_mod.serve_runtime,
        kwargs={"host": "127.0.0.1", "port": 0, "idle_timeout": 0},
        daemon=True,
    )
    t.start()

    descriptor = None
    for _ in range(50):
        descriptor = get_runtime_descriptor()
        if descriptor is not None:
            break
        time.sleep(0.05)
    assert descriptor is not None, "runtime did not start"

    try:
        client = RuntimeClient(descriptor, timeout=5.0)
        events = []

        def _collect():
            for ev in client.attach("sess-live"):
                events.append(ev)
                if ev.get("type") == "run.result":
                    break

        watcher = threading.Thread(target=_collect, daemon=True)
        watcher.start()
        _wait_subscribed(subscribed, "sess-live")

        result = client.run("ping", session_id="sess-live")
        assert result == "done: ping"

        watcher.join(timeout=5.0)
        types = [e.get("type") for e in events]
        assert "run.start" in types
        assert "run.result" in types
    finally:
        RuntimeDescriptor.remove()


@pytest.mark.allow_sleep
def test_attach_session_id_with_reserved_chars_round_trips(monkeypatch):
    """A session id with path/query-reserved chars must encode and route back.

    Without percent-encoding, ids like ``a/b#c?d e`` would change the request
    path/query and the server would subscribe to the wrong id, so the attach
    client would never see the run's events.
    """
    from praisonai.runtime import server as server_mod

    class _SlowAgent:
        def __init__(self, *a, **k):
            pass

        def start(self, prompt):
            time.sleep(0.2)
            return f"done: {prompt}"

    import praisonaiagents

    monkeypatch.setattr(praisonaiagents, "Agent", _SlowAgent, raising=False)
    subscribed = _record_subscriptions(monkeypatch, server_mod)

    t = threading.Thread(
        target=server_mod.serve_runtime,
        kwargs={"host": "127.0.0.1", "port": 0, "idle_timeout": 0},
        daemon=True,
    )
    t.start()

    descriptor = None
    for _ in range(50):
        descriptor = get_runtime_descriptor()
        if descriptor is not None:
            break
        time.sleep(0.05)
    assert descriptor is not None, "runtime did not start"

    session = "a/b#c?d e"
    try:
        client = RuntimeClient(descriptor, timeout=5.0)
        events = []

        def _collect():
            for ev in client.attach(session):
                events.append(ev)
                if ev.get("type") == "run.result":
                    break

        watcher = threading.Thread(target=_collect, daemon=True)
        watcher.start()
        _wait_subscribed(subscribed, session)

        result = client.run("ping", session_id=session)
        assert result == "done: ping"

        watcher.join(timeout=5.0)
        types = [e.get("type") for e in events]
        assert "run.start" in types
        assert "run.result" in types
    finally:
        RuntimeDescriptor.remove()
