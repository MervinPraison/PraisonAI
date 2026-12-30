"""Gateway restart replays the CLI-only start flags (#3349).

A direct (non-service) ``gateway restart`` previously dropped the runtime
flags the process was started with (``--openai-api``, ``--reliability``,
``--max-concurrent-runs``, ...), silently reverting production settings to
defaults. ``start`` now persists those flags to ``~/.praisonai/`` keyed by
host:port, and ``restart`` replays them faithfully. These tests cover the
persist -> load round-trip and the restart replay wiring.
"""

import logging

import pytest

from praisonai_bot.cli.features.gateway import (
    _persist_start_flags,
    _start_flags_path,
    load_start_flags,
)


def test_load_returns_empty_when_never_started(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    assert load_start_flags("127.0.0.1", 8765) == {}


def test_persist_and_load_round_trip(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _persist_start_flags(
        "127.0.0.1", 8765,
        {
            "openai_api": True,
            "reliability": "production",
            "max_concurrent_runs": 8,
            "queue_depth": 32,
            # None means "fall back to YAML" and must NOT be persisted.
            "config_file": None,
        },
    )
    loaded = load_start_flags("127.0.0.1", 8765)
    assert loaded == {
        "openai_api": True,
        "reliability": "production",
        "max_concurrent_runs": 8,
        "queue_depth": 32,
    }
    assert "config_file" not in loaded


def test_flags_are_keyed_by_host_and_port(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    _persist_start_flags("127.0.0.1", 8765, {"reliability": "production"})
    _persist_start_flags("127.0.0.1", 9000, {"reliability": "off"})
    assert load_start_flags("127.0.0.1", 8765) == {"reliability": "production"}
    assert load_start_flags("127.0.0.1", 9000) == {"reliability": "off"}
    # A gateway on a different port that was never started has no flags.
    assert load_start_flags("127.0.0.1", 1234) == {}


def test_unknown_keys_are_ignored_on_load(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = _start_flags_path("127.0.0.1", 8765)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"reliability": "production", "totally_unknown": "x"}')
    loaded = load_start_flags("127.0.0.1", 8765)
    assert loaded == {"reliability": "production"}


def test_corrupt_file_loads_as_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    path = _start_flags_path("127.0.0.1", 8765)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json")
    assert load_start_flags("127.0.0.1", 8765) == {}


def test_restart_replays_persisted_flags(tmp_path, monkeypatch):
    """restart loads persisted flags and forwards them to start()."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    from praisonai_bot.cli.commands import gateway as gw_cmd

    # A production start persisted these flags.
    _persist_start_flags(
        "127.0.0.1", 8765,
        {
            "openai_api": True,
            "reliability": "production",
            "max_concurrent_runs": 8,
        },
    )

    # No installed daemon -> take the direct relaunch path. restart() imports
    # these names inside the function, so patch them at their source modules.
    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    monkeypatch.setattr(
        daemon_mod, "get_daemon_status", lambda: {"installed": False}
    )

    captured = {}

    class _FakeHandler:
        def stop(self, *a, **k):
            captured["stopped"] = True

        def start(self, *a, **k):
            captured["start_kwargs"] = k
            return 0

    monkeypatch.setattr(feat_mod, "GatewayHandler", _FakeHandler)

    gw_cmd.gateway_restart(host="127.0.0.1", port=8765, drain_timeout=10.0)

    kwargs = captured["start_kwargs"]
    assert kwargs["openai_api"] is True
    assert kwargs["reliability"] == "production"
    assert kwargs["max_concurrent_runs"] == 8
    # Explicit restart drain_timeout is applied.
    assert kwargs["drain_timeout"] == 10.0


def test_restart_explicit_config_overrides_persisted(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    from praisonai_bot.cli.commands import gateway as gw_cmd

    _persist_start_flags(
        "127.0.0.1", 8765,
        {"config_file": "old.yaml", "reliability": "production"},
    )
    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    monkeypatch.setattr(
        daemon_mod, "get_daemon_status", lambda: {"installed": False}
    )

    captured = {}

    class _FakeHandler:
        def stop(self, *a, **k):
            pass

        def start(self, *a, **k):
            captured["start_kwargs"] = k
            return 0

    monkeypatch.setattr(feat_mod, "GatewayHandler", _FakeHandler)

    gw_cmd.gateway_restart(
        host="127.0.0.1", port=8765, config="new.yaml", drain_timeout=10.0
    )

    kwargs = captured["start_kwargs"]
    # Explicit --config wins over the persisted one.
    assert kwargs["config_file"] == "new.yaml"
    # Other persisted flags are still replayed.
    assert kwargs["reliability"] == "production"


def test_restart_omitted_drain_timeout_replays_persisted(tmp_path, monkeypatch):
    """An omitted --drain-timeout must replay the persisted value, not 10s (#3349).

    Regression for the silent-shortening hazard: Typer's None default must fall
    back to the persisted start value for both the OLD-process drain and the
    relaunch, so a production drain window survives a restart.
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    from praisonai_bot.cli.commands import gateway as gw_cmd

    _persist_start_flags("127.0.0.1", 8765, {"drain_timeout": 90.0})

    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    monkeypatch.setattr(
        daemon_mod, "get_daemon_status", lambda: {"installed": False}
    )

    captured = {}

    class _FakeHandler:
        def stop(self, *a, **k):
            captured["stop_kwargs"] = k

        def start(self, *a, **k):
            captured["start_kwargs"] = k
            return 0

    monkeypatch.setattr(feat_mod, "GatewayHandler", _FakeHandler)

    # drain_timeout omitted -> None (Typer default).
    gw_cmd.gateway_restart(host="127.0.0.1", port=8765, drain_timeout=None)

    # The relaunch replays the persisted 90s window, not a fixed 10s.
    assert captured["start_kwargs"]["drain_timeout"] == 90.0
    # The OLD process is drained with the same persisted window.
    assert captured["stop_kwargs"]["drain_timeout"] == 90.0


def test_restart_explicit_drain_timeout_overrides_persisted(tmp_path, monkeypatch):
    """An explicit --drain-timeout still wins over the persisted value (#3349)."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    from praisonai_bot.cli.commands import gateway as gw_cmd

    _persist_start_flags("127.0.0.1", 8765, {"drain_timeout": 90.0})

    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    monkeypatch.setattr(
        daemon_mod, "get_daemon_status", lambda: {"installed": False}
    )

    captured = {}

    class _FakeHandler:
        def stop(self, *a, **k):
            captured["stop_kwargs"] = k

        def start(self, *a, **k):
            captured["start_kwargs"] = k
            return 0

    monkeypatch.setattr(feat_mod, "GatewayHandler", _FakeHandler)

    gw_cmd.gateway_restart(host="127.0.0.1", port=8765, drain_timeout=5.0)

    assert captured["start_kwargs"]["drain_timeout"] == 5.0
    assert captured["stop_kwargs"]["drain_timeout"] == 5.0


def test_restart_default_drain_timeout_when_none_persisted(tmp_path, monkeypatch):
    """With no persisted drain value and no flag, the OLD process drains at 10s."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))

    from praisonai_bot.cli.commands import gateway as gw_cmd

    _persist_start_flags("127.0.0.1", 8765, {"reliability": "production"})

    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    monkeypatch.setattr(
        daemon_mod, "get_daemon_status", lambda: {"installed": False}
    )

    captured = {}

    class _FakeHandler:
        def stop(self, *a, **k):
            captured["stop_kwargs"] = k

        def start(self, *a, **k):
            captured["start_kwargs"] = k
            return 0

    monkeypatch.setattr(feat_mod, "GatewayHandler", _FakeHandler)

    gw_cmd.gateway_restart(host="127.0.0.1", port=8765, drain_timeout=None)

    # No persisted drain window -> OLD process falls back to the 10s default.
    assert captured["stop_kwargs"]["drain_timeout"] == 10.0
    # ...and no drain_timeout is forced into the relaunch (falls back to YAML).
    assert "drain_timeout" not in captured["start_kwargs"]


def _start_and_restart(tmp_path, monkeypatch, with_config, *flags):
    """Start with ``flags``, then restart. Return the saved flags and both gateways."""
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands import gateway as gw_cmd
    import praisonai_bot.daemon as daemon_mod
    import praisonai_bot.cli.features.gateway as feat_mod

    for var in ("PRAISONAI_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", root.level)  # ``start`` changes it
    started = []

    class _FakeGateway:
        _tunnel_override = None
        _tracing_override = None

        def __init__(self, *a, trace_hook=None, **k):
            self.trace_hook = trace_hook

        async def start(self):
            started.append(self)

        async def start_with_config(self, _path):
            started.append(self)

    monkeypatch.setattr("praisonai_bot.gateway.WebSocketGateway", _FakeGateway)
    monkeypatch.setattr(daemon_mod, "get_daemon_status", lambda: {"installed": False})
    monkeypatch.setattr(feat_mod.GatewayHandler, "stop", lambda self, *a, **k: None)

    monkeypatch.setattr(feat_mod.GatewayHandler, "_load_agents_from_file", lambda self, path: None)

    # Without channels, no pre-flight check runs.
    (tmp_path / "gateway.yaml").write_text("agents:\n  personal:\n    instructions: hi\n")
    source = "--config" if with_config else "--agents"

    result = CliRunner().invoke(
        gw_cmd.app, ["start", source, "gateway.yaml", "--port", "8765", *flags]
    )
    assert result.exit_code == 0, result.output
    saved = load_start_flags("127.0.0.1", 8765)

    gw_cmd.gateway_restart(
        host="127.0.0.1", port=8765, config=None, agents=None, drain_timeout=1.0
    )
    assert len(started) == 2
    return saved, started


@pytest.mark.parametrize("with_config", [True, False])
def test_tunnel_reaches_the_gateway_and_is_replayed(tmp_path, monkeypatch, with_config):
    """``--tunnel`` is applied in both start modes, and ``restart`` repeats it (#8519)."""
    import shutil

    monkeypatch.setattr(shutil, "which", lambda name: f"/opt/{name}")
    saved, started = _start_and_restart(tmp_path, monkeypatch, with_config, "--tunnel", "ngrok")
    assert saved["tunnel"] == "ngrok"
    assert [gateway._tunnel_override for gateway in started] == ["ngrok", "ngrok"]


@pytest.mark.parametrize("with_config", [True, False])
@pytest.mark.parametrize("flags, tracing", [
    (["--tracing"], True), (["--no-tracing"], False), ([], None),
])
def test_tracing_reaches_the_gateway_and_is_replayed(
    tmp_path, monkeypatch, with_config, flags, tracing
):
    """``--tracing`` is applied in both start modes, and ``restart`` repeats it (#8577)."""
    saved, started = _start_and_restart(tmp_path, monkeypatch, with_config, *flags)
    assert saved.get("tracing") is tracing
    for gateway in started:
        if with_config:
            assert gateway._tracing_override is tracing
            assert gateway.trace_hook is None
        else:
            hook = "EventBusGatewayTraceHook" if tracing else "NoneType"
            assert type(gateway.trace_hook).__name__ == hook


def test_unknown_tunnel_program_is_rejected(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from praisonai_bot.cli.commands import gateway as gw_cmd

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    result = CliRunner().invoke(gw_cmd.app, ["start", "--tunnel", "tailscale"])
    assert result.exit_code == 2
    assert "cloudflared" in result.output
    assert load_start_flags("127.0.0.1", 8765) == {}
