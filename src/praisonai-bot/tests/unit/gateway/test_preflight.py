"""Tests for praisonai_bot.gateway.preflight helpers."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from praisonaiagents.bots import ProbeResult


def test_run_shell_readiness_no_shell_channels(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n    platform: slack\n    token: x\n"
        "agents:\n  assistant:\n    instructions: hi\n"
    )
    from praisonai_bot.gateway.preflight import run_shell_readiness_check

    result = run_shell_readiness_check(str(cfg))
    assert result.ok is True
    assert "No channels with allow_shell" in result.message


def test_run_shell_readiness_wires_execute_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))  # the file is in the user's own folder
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n"
        "    platform: slack\n"
        "    token: x\n"
        "    allow_shell: true\n"
        "    auto_approve_shell: true\n"
        "agents:\n"
        "  assistant:\n"
        "    name: assistant\n"
        "    instructions: hi\n"
        "routing:\n  default: assistant\n"
    )
    from praisonai_bot.gateway.preflight import run_shell_readiness_check

    result = run_shell_readiness_check(str(cfg))
    assert result.ok is True
    assert result.issues == []


@pytest.mark.parametrize("extra, ok", [
    ("", False),
    ("    approval_users: ${OPS}\n", True),
    ("    approval_users: 7\n", True),
    ("    approval_users: ${UNSET_LIST}\n", False),
    ("    approval_users: '@maria'\n", False),
    ("    group_policy: ''\ngateway:\n  host: 0.0.0.0\n", False),
    ("    allowed_users: ${OPS}\n    blocklist: ${OPS}\n", False),
    ("    approval_mode: gateway\n", True),
])
@pytest.mark.parametrize("asks", ["", "    auto_approve_shell: false\n"])
def test_shell_readiness_reads_the_file_as_the_gateway_does(tmp_path, monkeypatch, caplog, extra, ok, asks):
    from praisonai_bot.gateway import preflight

    for name in ("SLACK_APPROVERS", "UNSET_LIST", "APPROVAL_WEBHOOK_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPS", "7")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))  # the user's own file may allow the shell
    cfg = tmp_path / "gateway.yaml"
    cfg.write_text(
        "channels:\n  slack:\n    token: x\n    allow_shell: true\n    approval_channel: C1\n"
        + asks + extra + "agents:\n  assistant:\n    instructions: hi\n"
    )
    result = preflight.run_shell_readiness_check(str(cfg))
    assert result.ok is ok, result
    assert ok or "approval_users" in result.issues[0]
    # The test turn reports the same, where the file asks for approvals.
    caplog.clear()
    monkeypatch.setattr("praisonai_bot.bots._session.BotSessionManager.chat", AsyncMock(return_value="OK"))
    assert asyncio.run(preflight.run_turn_test(str(cfg), "slack", "ping")) == (True, "OK")
    assert ("approvals on the slack channel" in caplog.text) is (bool(asks) and not ok)


def test_probe_channels_from_config_filters_channel(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  telegram:\n    platform: telegram\n    token: t\n"
        "  slack:\n    platform: slack\n    token: s\n"
    )

    async def fake_probe(channels, timeout=15.0):
        return {name: ProbeResult(ok=True, platform=name, bot_username="bot") for name in channels}

    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight.probe_channels",
        fake_probe,
    )
    from praisonai_bot.gateway.preflight import probe_channels_from_config

    results = asyncio.run(probe_channels_from_config(str(cfg), channel_filter="slack"))
    assert set(results) == {"slack"}


def test_check_gateway_running_unreachable(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 59999\n")
    from praisonai_bot.gateway.preflight import check_gateway_running

    ok, msg = check_gateway_running(str(cfg), timeout=1.0)
    assert ok is False
    assert "59999" in msg


def test_run_turn_test_mocked(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n"
        "    platform: slack\n"
        "    token: x\n"
        "agents:\n"
        "  assistant:\n"
        "    name: assistant\n"
        "    instructions: hi\n"
        "routing:\n  default: assistant\n"
    )

    mock_chat = AsyncMock(return_value="OK from test")
    monkeypatch.setattr(
        "praisonai_bot.bots._session.BotSessionManager.chat",
        mock_chat,
    )
    from praisonai_bot.gateway.preflight import run_turn_test

    ok, message = asyncio.run(run_turn_test(str(cfg), "slack", "Say OK"))
    assert ok is True
    assert message == "OK from test"


def test_run_turn_test_passes_provider_overrides(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n    platform: slack\n    token: x\n"
        "agents:\n"
        "  assistant:\n"
        "    name: assistant\n"
        "    instructions: hi\n"
        "    model: gpt-4o-mini\n"
        "    base_url: https://proxy.example/v1\n"
        "    api_key: sk-test\n"
        "routing:\n  default: assistant\n"
    )

    captured = {}

    class _FakeAgent:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("praisonaiagents.Agent", _FakeAgent)
    monkeypatch.setattr(
        "praisonai_bot.bots._defaults.apply_bot_smart_defaults",
        lambda agent, cfg: agent,
    )
    monkeypatch.setattr(
        "praisonai_bot.bots._session.BotSessionManager.chat",
        AsyncMock(return_value="pong"),
    )
    from praisonai_bot.gateway.preflight import run_turn_test

    ok, _ = asyncio.run(run_turn_test(str(cfg), "slack", "ping"))
    assert ok is True
    assert captured.get("base_url") == "https://proxy.example/v1"
    assert captured.get("api_key") == "sk-test"


def test_resolve_verify_turn_defaults_on(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("channels:\n  slack:\n    platform: slack\n    token: x\n")
    from praisonai_bot.gateway.preflight import resolve_verify_turn

    enabled, prompt = resolve_verify_turn(str(cfg))
    assert enabled is True
    assert prompt == "ping"


def test_resolve_verify_turn_opt_out(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "gateway:\n"
        "  preflight:\n"
        "    verify_turn: false\n"
        "    verify_turn_prompt: hello\n"
    )
    from praisonai_bot.gateway.preflight import resolve_verify_turn

    enabled, prompt = resolve_verify_turn(str(cfg))
    assert enabled is False
    assert prompt == "hello"


def test_resolve_strict_preflight_defaults_off(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("channels:\n  slack:\n    platform: slack\n    token: x\n")
    from praisonai_bot.gateway.preflight import resolve_strict_preflight

    assert resolve_strict_preflight(str(cfg)) is False


def test_resolve_strict_preflight_opt_in(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  preflight:\n    strict: true\n")
    from praisonai_bot.gateway.preflight import resolve_strict_preflight

    assert resolve_strict_preflight(str(cfg)) is True


@pytest.mark.parametrize("written, enabled", [('"false"', False), ('"yes"', True), ("${CHECK}", False)])
def test_switches_written_as_text(tmp_path, monkeypatch, written, enabled):
    from praisonai_bot.gateway.preflight import resolve_strict_preflight, resolve_verify_turn

    monkeypatch.setenv("CHECK", "off")
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(f"gateway:\n  preflight:\n    strict: {written}\n    verify_turn: {written}\n")
    assert resolve_strict_preflight(str(cfg)) is enabled
    assert resolve_verify_turn(str(cfg)) == (enabled, "ping")


def test_resolve_strict_preflight_missing_file(tmp_path):
    from praisonai_bot.gateway.preflight import resolve_strict_preflight

    assert resolve_strict_preflight(str(tmp_path / "nope.yaml")) is False


def test_classify_preflight_isolates_degraded_channel():
    # One bad token + healthy peers, non-strict: isolate the bad channel and
    # keep serving the fleet (the #4862 fix's core behaviour).
    from praisonai_bot.gateway.preflight import classify_preflight_action

    assert (
        classify_preflight_action(["slack", "discord"], ["telegram"], strict=False)
        == "isolate"
    )


def test_classify_preflight_strict_aborts_with_healthy():
    # Strict mode fails closed even when healthy channels remain.
    from praisonai_bot.gateway.preflight import classify_preflight_action

    assert (
        classify_preflight_action(["slack"], ["telegram"], strict=True) == "abort"
    )


def test_classify_preflight_no_serviceable_channel_aborts():
    # No healthy channel left: nothing to serve, so fail closed even non-strict.
    from praisonai_bot.gateway.preflight import classify_preflight_action

    assert classify_preflight_action([], ["telegram"], strict=False) == "abort"


def test_classify_preflight_ssl_only_continues():
    # No real credential failures (SSL-only handled upstream): warn-and-continue.
    from praisonai_bot.gateway.preflight import classify_preflight_action

    assert classify_preflight_action(["slack"], [], strict=False) == "ssl_only"
    assert classify_preflight_action([], [], strict=True) == "ssl_only"


def test_cli_reexports_classify_preflight_action():
    # The CLI consumes the pure helper rather than duplicating the branch, so a
    # regression in partitioning shows up in the shared function under test.
    from praisonai_bot.gateway.preflight import classify_preflight_action
    from praisonai_bot.cli.commands import gateway as gw

    assert gw._classify_preflight_action is classify_preflight_action


def test_verify_turn_preflight_uses_first_channel(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n    platform: slack\n    token: x\n"
        "agents:\n  assistant:\n    name: assistant\n    instructions: hi\n"
        "routing:\n  default: assistant\n"
    )

    mock_chat = AsyncMock(return_value="pong")
    monkeypatch.setattr(
        "praisonai_bot.bots._session.BotSessionManager.chat",
        mock_chat,
    )
    from praisonai_bot.gateway.preflight import verify_turn_preflight

    ok, message = asyncio.run(verify_turn_preflight(str(cfg), prompt="ping"))
    assert ok is True
    assert message == "pong"


def test_verify_turn_preflight_no_channels_skips(tmp_path):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("agents:\n  assistant:\n    instructions: hi\n")
    from praisonai_bot.gateway.preflight import verify_turn_preflight

    ok, message = asyncio.run(verify_turn_preflight(str(cfg)))
    assert ok is True
    assert "skipping" in message.lower()


def test_verify_turn_preflight_bounds_timeout(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "channels:\n"
        "  slack:\n    platform: slack\n    token: x\n"
        "agents:\n  assistant:\n    name: assistant\n    instructions: hi\n"
        "routing:\n  default: assistant\n"
    )

    captured = {}
    real_init = None
    from praisonai_bot.bots._session import BotSessionManager

    real_init = BotSessionManager.__init__

    def spy_init(self, *args, **kwargs):
        captured["run_timeout"] = kwargs.get("run_timeout")
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(BotSessionManager, "__init__", spy_init)
    monkeypatch.setattr(
        "praisonai_bot.bots._session.BotSessionManager.chat",
        AsyncMock(return_value="pong"),
    )
    from praisonai_bot.gateway.preflight import (
        VERIFY_TURN_TIMEOUT_DEFAULT,
        verify_turn_preflight,
    )

    ok, _ = asyncio.run(verify_turn_preflight(str(cfg), prompt="ping"))
    assert ok is True
    assert captured["run_timeout"] == VERIFY_TURN_TIMEOUT_DEFAULT


def test_verify_turn_preflight_timeout_override(tmp_path, monkeypatch):
    cfg = tmp_path / "bot.yaml"
    cfg.write_text(
        "gateway:\n  preflight:\n    verify_turn_timeout: 5\n"
        "channels:\n"
        "  slack:\n    platform: slack\n    token: x\n"
        "agents:\n  assistant:\n    name: assistant\n    instructions: hi\n"
        "routing:\n  default: assistant\n"
    )

    captured = {}
    from praisonai_bot.bots._session import BotSessionManager

    real_init = BotSessionManager.__init__

    def spy_init(self, *args, **kwargs):
        captured["run_timeout"] = kwargs.get("run_timeout")
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(BotSessionManager, "__init__", spy_init)
    monkeypatch.setattr(
        "praisonai_bot.bots._session.BotSessionManager.chat",
        AsyncMock(return_value="pong"),
    )
    from praisonai_bot.gateway.preflight import verify_turn_preflight

    ok, _ = asyncio.run(verify_turn_preflight(str(cfg), prompt="ping"))
    assert ok is True
    assert captured["run_timeout"] == 5.0


def test_parse_since_window():
    from praisonai_bot.gateway.preflight import parse_since_window

    assert parse_since_window("10m") == 600.0
    assert parse_since_window("2h") == 7200.0
    assert parse_since_window("30") == 30.0


def test_parse_inbound_log(tmp_path):
    from praisonai_bot.gateway.preflight import parse_inbound_log
    import time

    log = tmp_path / "bot-stderr.log"
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    log.write_text(f"{now} - slack - INFO - @mention received: run uname -a\n")

    count, last_at, last_text = parse_inbound_log(str(log), since_seconds=3600)
    assert count == 1
    assert last_text == "run uname -a"
    assert last_at is not None


def test_check_duplicates_no_conflict(tmp_path, monkeypatch):
    from praisonai_bot.gateway.preflight import check_duplicates

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 8765\n")

    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._scan_launch_agent",
        lambda label: __import__(
            "praisonai_bot.gateway.preflight", fromlist=["DuplicateService"]
        ).DuplicateService(label=label, installed=False, running=False),
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._read_env_file_tokens",
        lambda _path: {},
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._read_hermes_platform_state",
        lambda: {},
    )

    result = check_duplicates(str(cfg))
    assert result.ok is True
    assert result.shared_tokens == []


def test_check_inbound_from_log(tmp_path, monkeypatch):
    from praisonai_bot.gateway.preflight import check_inbound
    import time

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 59999\n")
    log = tmp_path / "bot-stderr.log"
    now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    log.write_text(f"{now} - slack - INFO - @mention received: hello\n")

    result = check_inbound(str(cfg), since="1h", log_path=str(log), probe_results={})
    assert result.ok is True
    assert result.proves == "inbound_delivery"
    assert result.mentions_in_window == 1


def test_check_runtime_unreachable(tmp_path):
    from praisonai_bot.gateway.preflight import check_runtime

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 59998\n")
    result = check_runtime(str(cfg), timeout=1.0)
    assert result.ok is False
    assert result.info.ok is False


def test_list_and_show_gateway_sessions(tmp_path, monkeypatch):
    import json

    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir()
    data = {
        "session_id": "bot_slack_U123",
        "user_id": "U123",
        "agent_name": "assistant",
        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        "updated_at": 1_700_000_000,
    }
    (sessions_dir / "bot_slack_U123.json").write_text(json.dumps(data))

    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._sessions_dir",
        lambda: str(sessions_dir),
    )
    from praisonai_bot.gateway.preflight import list_gateway_sessions, show_gateway_session

    rows = list_gateway_sessions(platform="slack")
    assert len(rows) == 1
    assert rows[0]["session_id"] == "bot_slack_U123"

    shown = show_gateway_session("U123", tail=5)
    assert shown["message_count"] == 2
    assert "footer" in shown
    assert "--check-inbound" in shown["footer"]


def test_resolve_platform_dlq_path():
    from praisonai_bot.gateway.preflight import resolve_platform_dlq_path

    path = resolve_platform_dlq_path("slack")
    assert path.endswith("inbound_dlq.sqlite")
    assert "slack" in path


def test_parse_inbound_log_missing_file(tmp_path):
    from praisonai_bot.gateway.preflight import parse_inbound_log

    count, last_at, last_text = parse_inbound_log(str(tmp_path / "missing.log"), 600)
    assert count == 0
    assert last_at is None
    assert last_text is None


def test_metrics_inbound_delta(tmp_path, monkeypatch):
    import json
    import time

    from praisonai_bot.gateway.preflight import (
        _metrics_baseline_path,
        _metrics_inbound_delta,
        check_inbound,
    )

    baseline = _metrics_baseline_path()
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._metrics_baseline_path",
        lambda: str(tmp_path / "baseline.json"),
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._scrape_metrics_counter",
        lambda *a, **k: 5.0,
    )

    host, port = "127.0.0.1", 8765
    (tmp_path / "baseline.json").write_text(
        json.dumps({"host": host, "port": port, "counter": 2.0, "ts": time.time()})
    )
    current, delta, had_baseline = _metrics_inbound_delta(host, port, since_seconds=600)
    assert current == 5.0
    assert delta == 3.0
    assert had_baseline is True

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 8765\n")
    log = tmp_path / "bot-stderr.log"
    log.write_text("")
    # Reset baseline so check_inbound sees a fresh delta on the next scrape.
    (tmp_path / "baseline.json").write_text(
        json.dumps({"host": host, "port": port, "counter": 1.0, "ts": time.time()})
    )
    result = check_inbound(str(cfg), since="1h", log_path=str(log))
    assert result.metrics_inbound_delta == 4.0
    assert result.ok is True


def test_check_runtime_success(monkeypatch, tmp_path):
    from praisonai_bot.gateway.preflight import RuntimeProbeResult, check_runtime

    auth_by_path = {}

    def fake_get(host, port, path, timeout=5.0, auth=False, token=None):
        auth_by_path[path] = auth
        if path == "/info":
            body = {"name": "PraisonAI Gateway", "version": "1.0.0"}
        elif path == "/ready":
            body = {"ready": True}
        elif path == "/live":
            body = {"alive": True}
        else:
            body = {"status": "healthy", "channels": {}}
        return RuntimeProbeResult(ok=True, status_code=200, body=body)

    monkeypatch.setattr("praisonai_bot.gateway.preflight._http_get_json", fake_get)
    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 8765\n")

    result = check_runtime(str(cfg))
    assert result.ok is True
    assert result.health.ok is True
    # The operator probe authenticates where details need a token.
    assert auth_by_path == {
        "/info": True, "/health": True, "/ready": True, "/live": False,
    }


def test_probe_token_from_yaml_and_persisted_env(monkeypatch, tmp_path):
    """A separately launched probe finds the token wherever it lives."""
    from praisonai_bot.gateway.preflight import (
        _gateway_auth_headers,
        resolve_gateway_auth_token,
    )

    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("GATEWAY_AUTH_TOKEN=persisted-token\n")
    monkeypatch.setenv("PRAISONAI_ENV_FILE", str(env_file))

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  auth_token: yaml-token\n")
    assert resolve_gateway_auth_token(str(cfg)) == "yaml-token"

    cfg.write_text("gateway:\n  host: 127.0.0.1\n")
    assert resolve_gateway_auth_token(str(cfg)) == "persisted-token"
    # The header actually carries it on loopback, never remote plaintext.
    assert _gateway_auth_headers("127.0.0.1") == {
        "Authorization": "Bearer persisted-token"
    }
    assert _gateway_auth_headers("203.0.113.9") == {}

    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "exported-token")
    assert resolve_gateway_auth_token(str(cfg)) == "exported-token"


def test_check_duplicates_shared_token(tmp_path, monkeypatch):
    from praisonai_bot.gateway.preflight import DuplicateService, check_duplicates

    cfg = tmp_path / "bot.yaml"
    cfg.write_text("gateway:\n  host: 127.0.0.1\n  port: 8765\n")

    shared_fp = "abc123shared"

    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._scan_launch_agent",
        lambda label: DuplicateService(label=label, installed=True, running=False),
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._read_env_file_tokens",
        lambda path: {"SLACK_APP_TOKEN": shared_fp}
        if "praisonai" in path
        else {"SLACK_APP_TOKEN": shared_fp},
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._read_hermes_platform_state",
        lambda: {},
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.preflight._token_fingerprint",
        lambda _v: shared_fp,
    )

    result = check_duplicates(str(cfg))
    assert result.shared_tokens == [shared_fp]
    assert result.ok is False
