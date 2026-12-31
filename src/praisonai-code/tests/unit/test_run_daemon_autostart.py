"""Opt-in warm-runtime autostart for eligible ``run`` invocations.

``PRAISONAI_DAEMON_AUTOSTART=1`` makes an eligible run that found no warm
runtime spawn a detached loopback one (origin ``auto``) for later runs, while
the current run stays in-process. Without the env var nothing is spawned.
"""

import subprocess

import pytest

import praisonai_code.runtime as runtime_pkg
import praisonai_code.runtime.descriptor as descriptor_mod
from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.runtime.descriptor import RuntimeDescriptor


@pytest.fixture
def spawn_env(monkeypatch, tmp_path):
    spawned = []
    lock = tmp_path / "runtime" / "runtime.json"
    monkeypatch.setattr(descriptor_mod, "get_runtime_lock_path", lambda *a, **k: lock)
    monkeypatch.setattr(runtime_pkg, "get_runtime_descriptor", lambda *a, **k: None)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: spawned.append((cmd, kw)))
    monkeypatch.delenv(run_cmd._DAEMON_AUTOSTART_ENV, raising=False)
    return spawned


def test_no_spawn_by_default(spawn_env):
    assert run_cmd._maybe_autostart_runtime(None) is False
    assert spawn_env == []


def test_opt_in_spawns_loopback_auto_runtime_once(monkeypatch, spawn_env):
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    assert run_cmd._maybe_autostart_runtime(None) is True
    # A concurrent/immediate second run does not spawn a duplicate.
    assert run_cmd._maybe_autostart_runtime(None) is False
    assert len(spawn_env) == 1
    cmd, kw = spawn_env[0]
    assert cmd[1:3] == ["-m", "praisonai_code.runtime"]
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--origin") + 1] == "auto"
    assert kw["start_new_session"] is True


@pytest.mark.parametrize("mode", ["actions", "json", "stream", "stream-json"])
def test_structured_modes_do_not_spawn(monkeypatch, spawn_env, mode):
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    assert run_cmd._maybe_autostart_runtime(mode) is False
    assert spawn_env == []


def test_json_envelope_spawns_because_it_attaches(monkeypatch, spawn_env):
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    assert run_cmd._maybe_autostart_runtime("json", json_stdout=True) is True
    assert len(spawn_env) == 1


def test_json_run_command_starts_a_runtime(monkeypatch, tmp_path, isolated_config_env):
    """``run --output json`` through the command starts a warm runtime."""
    from typer.testing import CliRunner

    import praisonaiagents
    from praisonai_code.cli.app import app, register_commands
    from praisonai_code.cli.configuration import resolver

    class FakeAgent:
        last_stop_reason = "completed"

        def __init__(self, **kwargs):
            pass

        def start(self, *args, **kwargs):
            return "hi"

    launches = []
    popen = subprocess.Popen

    class Popen(popen):  # other commands, such as git, really run
        def __init__(self, cmd, *args, **kwargs):
            if "praisonai_code.runtime" in cmd:
                launches.append(cmd)
                cmd = [cmd[0], "-c", ""]
            super().__init__(cmd, *args, **kwargs)

    register_commands()
    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "runtime" / "runtime.json"
    monkeypatch.setattr(descriptor_mod, "get_runtime_lock_path", lambda *a, **k: lock)
    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    result = CliRunner().invoke(app, ["run", "--output", "json", "--no-save", "hello"])
    assert result.exit_code == 0, result.output
    assert '"status": "ok"' in result.output
    assert len(launches) == 1


def test_json_run_command_with_known_model_starts_a_runtime(
    monkeypatch, tmp_path, isolated_config_env
):
    """Choosing a known model with its own output ceiling still autostart-spawns."""
    from typer.testing import CliRunner

    import praisonaiagents
    from praisonai_code.cli.app import app, register_commands
    from praisonai_code.cli.configuration import resolver

    class FakeAgent:
        last_stop_reason = "completed"

        def __init__(self, **kwargs):
            pass

        def start(self, *args, **kwargs):
            return "hi"

    launches = []
    popen = subprocess.Popen

    class Popen(popen):
        def __init__(self, cmd, *args, **kwargs):
            if "praisonai_code.runtime" in cmd:
                launches.append(cmd)
                cmd = [cmd[0], "-c", ""]
            super().__init__(cmd, *args, **kwargs)

    register_commands()
    monkeypatch.setattr(resolver, "_default_resolver", None)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    lock = tmp_path / "runtime" / "runtime.json"
    monkeypatch.setattr(descriptor_mod, "get_runtime_lock_path", lambda *a, **k: lock)
    monkeypatch.setattr(subprocess, "Popen", Popen)
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.setattr(
        "praisonaiagents.llm.model_capabilities.max_output_tokens",
        lambda model: 16384,
    )
    monkeypatch.setattr(praisonaiagents, "Agent", FakeAgent)
    result = CliRunner().invoke(
        app, ["run", "--output", "json", "--no-save", "--model", "gpt-4o", "hello"]
    )
    assert result.exit_code == 0, result.output
    assert '"status": "ok"' in result.output
    assert len(launches) == 1


def test_existing_runtime_is_not_duplicated(monkeypatch, spawn_env):
    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    live = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=1)
    monkeypatch.setattr(runtime_pkg, "get_runtime_descriptor", lambda *a, **k: live)
    assert run_cmd._maybe_autostart_runtime(None) is False
    assert spawn_env == []


def test_descriptor_origin_round_trips(monkeypatch, tmp_path):
    lock = tmp_path / "runtime.json"
    monkeypatch.setattr(descriptor_mod, "get_runtime_lock_path", lambda *a, **k: lock)
    RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=1, origin="auto").write()
    assert RuntimeDescriptor.read().origin == "auto"
    lock.write_text('{"host": "127.0.0.1", "port": 1, "token": "t", "pid": 1}')
    assert RuntimeDescriptor.read().origin == ""


def test_concurrent_stale_marker_recovery(monkeypatch, spawn_env):
    """A second caller arrives while the first is deciding to renew a stale marker."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    marker = descriptor_mod.get_runtime_lock_path().with_name("autostart.lock")
    marker.parent.mkdir()
    marker.touch()
    os.utime(marker, (1, 1))
    original_stat = Path.stat
    competing = []
    reads = 0

    def stat(path, *args, **kwargs):
        nonlocal reads
        result = original_stat(path, *args, **kwargs)
        if path == marker:
            reads += 1
        if reads == 2:  # exists() followed by the timestamp check
            # Let the other caller finish before returning the stale snapshot.
            monkeypatch.setattr(Path, "stat", original_stat)
            with ThreadPoolExecutor(max_workers=1) as pool:
                competing.append(pool.submit(run_cmd._maybe_autostart_runtime, None).result())
        return result

    monkeypatch.setattr(Path, "stat", stat)
    launched = run_cmd._maybe_autostart_runtime(None)
    assert len(spawn_env) == 1
    assert launched and competing == [False]


def test_failed_spawn_allows_retry(monkeypatch, spawn_env):
    def fail(*args, **kwargs):
        raise OSError("cannot start runtime")

    monkeypatch.setenv(run_cmd._DAEMON_AUTOSTART_ENV, "1")
    with monkeypatch.context() as patch:
        patch.setattr(subprocess, "Popen", fail)
        assert not run_cmd._maybe_autostart_runtime(None)
    assert run_cmd._maybe_autostart_runtime(None)
    assert len(spawn_env) == 1
