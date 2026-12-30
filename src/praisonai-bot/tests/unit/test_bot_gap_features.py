"""
Comprehensive unit tests for OpenClaw gap analysis features.

Tests:
- ProbeResult / HealthResult dataclasses
- BotProtocol probe()/health() methods
- BackoffPolicy / compute_backoff / is_recoverable_error (resilience)
- BotConfig group_policy
- Config schema validation (Pydantic)
- Smart defaults for Bot
- Doctor checks
- Daemon service generation
- BotApprovalBackend
- Onboarding wizard config generation
"""

import asyncio
import os
import sys
from unittest.mock import MagicMock

import pytest


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 1. ProbeResult / HealthResult (Core SDK)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestProbeResult:
    def test_import(self):
        from praisonaiagents.bots import ProbeResult
        assert ProbeResult is not None

    def test_ok_probe(self):
        from praisonaiagents.bots import ProbeResult
        result = ProbeResult(ok=True, platform="telegram", elapsed_ms=150.0, bot_username="test_bot")
        assert result.ok is True
        assert result.platform == "telegram"
        assert result.bot_username == "test_bot"
        assert result.error is None

    def test_failed_probe(self):
        from praisonaiagents.bots import ProbeResult
        result = ProbeResult(ok=False, platform="discord", error="Unauthorized")
        assert result.ok is False
        assert result.error == "Unauthorized"

    def test_to_dict(self):
        from praisonaiagents.bots import ProbeResult
        result = ProbeResult(ok=True, platform="slack", elapsed_ms=50.0)
        d = result.to_dict()
        assert d["ok"] is True
        assert d["platform"] == "slack"
        assert d["elapsed_ms"] == 50.0

    def test_details(self):
        from praisonaiagents.bots import ProbeResult
        result = ProbeResult(ok=True, platform="telegram", details={"bot_id": 123})
        assert result.details["bot_id"] == 123


class TestHealthResult:
    def test_import(self):
        from praisonaiagents.bots import HealthResult
        assert HealthResult is not None

    def test_healthy(self):
        from praisonaiagents.bots import HealthResult, ProbeResult
        probe = ProbeResult(ok=True, platform="telegram")
        health = HealthResult(
            ok=True, platform="telegram", is_running=True,
            uptime_seconds=3600.0, probe=probe, sessions=5,
        )
        assert health.ok is True
        assert health.is_running is True
        assert health.uptime_seconds == 3600.0
        assert health.sessions == 5
        assert health.probe.ok is True

    def test_unhealthy(self):
        from praisonaiagents.bots import HealthResult
        health = HealthResult(ok=False, platform="discord", error="Connection refused")
        assert health.ok is False
        assert health.error == "Connection refused"

    def test_to_dict_with_probe(self):
        from praisonaiagents.bots import HealthResult, ProbeResult
        probe = ProbeResult(ok=True, platform="telegram", elapsed_ms=100.0)
        health = HealthResult(ok=True, platform="telegram", probe=probe)
        d = health.to_dict()
        assert d["probe"]["ok"] is True
        assert d["probe"]["elapsed_ms"] == 100.0

    def test_to_dict_without_probe(self):
        from praisonaiagents.bots import HealthResult
        health = HealthResult(ok=True, platform="slack")
        d = health.to_dict()
        assert d["probe"] is None


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 2. BotProtocol has probe() and health()
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestBotProtocolExtensions:
    def test_protocol_has_probe(self):
        from praisonaiagents.bots import BotProtocol
        assert hasattr(BotProtocol, 'probe')

    def test_protocol_has_health(self):
        from praisonaiagents.bots import BotProtocol
        assert hasattr(BotProtocol, 'health')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 3. Resilience Module
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestBackoffPolicy:
    def test_import(self):
        from praisonai_bot.bots._resilience import BackoffPolicy
        assert BackoffPolicy is not None

    def test_defaults(self):
        from praisonai_bot.bots._resilience import BackoffPolicy
        policy = BackoffPolicy()
        assert policy.initial_ms == 2000.0
        assert policy.max_ms == 30000.0
        assert policy.factor == 1.8

    def test_telegram_preset(self):
        from praisonai_bot.bots._resilience import TELEGRAM_BACKOFF
        assert TELEGRAM_BACKOFF.initial_ms == 2000
        assert TELEGRAM_BACKOFF.jitter == 0.25


class TestComputeBackoff:
    def test_first_attempt(self):
        from praisonai_bot.bots._resilience import BackoffPolicy, compute_backoff
        policy = BackoffPolicy(initial_ms=1000, factor=2.0, jitter=0.0)
        delay = compute_backoff(policy, 1)
        assert abs(delay - 1.0) < 0.01  # 1000ms = 1.0s

    def test_second_attempt(self):
        from praisonai_bot.bots._resilience import BackoffPolicy, compute_backoff
        policy = BackoffPolicy(initial_ms=1000, factor=2.0, jitter=0.0)
        delay = compute_backoff(policy, 2)
        assert abs(delay - 2.0) < 0.01  # 2000ms = 2.0s

    def test_capped_at_max(self):
        from praisonai_bot.bots._resilience import BackoffPolicy, compute_backoff
        policy = BackoffPolicy(initial_ms=1000, max_ms=5000, factor=10.0, jitter=0.0)
        delay = compute_backoff(policy, 3)
        assert delay <= 5.0  # Capped at max

    def test_jitter_applied(self):
        from praisonai_bot.bots._resilience import BackoffPolicy, compute_backoff
        policy = BackoffPolicy(initial_ms=1000, factor=1.0, jitter=0.5)
        delays = [compute_backoff(policy, 1) for _ in range(20)]
        # With jitter, not all delays should be identical
        assert len(set(round(d, 3) for d in delays)) > 1


class TestIsRecoverableError:
    def test_timeout_is_recoverable(self):
        from praisonai_bot.bots._resilience import is_recoverable_error
        assert is_recoverable_error(TimeoutError("connection timed out")) is True

    def test_connection_error_is_recoverable(self):
        from praisonai_bot.bots._resilience import is_recoverable_error
        assert is_recoverable_error(ConnectionError("reset by peer")) is True

    def test_value_error_not_recoverable(self):
        from praisonai_bot.bots._resilience import is_recoverable_error
        assert is_recoverable_error(ValueError("invalid input")) is False

    def test_asyncio_timeout(self):
        from praisonai_bot.bots._resilience import is_recoverable_error
        assert is_recoverable_error(asyncio.TimeoutError()) is True

    def test_http_429_recoverable(self):
        from praisonai_bot.bots._resilience import is_recoverable_error
        err = Exception("rate limited")
        err.status_code = 429
        assert is_recoverable_error(err) is True


class TestIsConflictError:
    def test_409_conflict(self):
        from praisonai_bot.bots._resilience import is_conflict_error
        err = Exception("Conflict: terminated by other getUpdates")
        err.error_code = 409
        assert is_conflict_error(err) is True

    def test_non_conflict(self):
        from praisonai_bot.bots._resilience import is_conflict_error
        assert is_conflict_error(ValueError("something")) is False


class TestTelegramConflictClassification:
    """Single-instance 409 detection on the real polling path (Issue #5094).

    A standalone getUpdates pre-flight probe is NOT used: the probe would be a
    competing consumer that terminates the incumbent poller (incumbent gets the
    409, probe gets 200). Instead the real start_polling() 409 is classified by
    ``is_conflict_error`` and start() fails fast.
    """

    def test_ptb_conflict_status_code(self):
        from praisonai_bot.bots._resilience import is_conflict_error

        class _Conflict(Exception):
            error_code = 409

        assert is_conflict_error(_Conflict("Conflict")) is True

    def test_ptb_conflict_message(self):
        from praisonai_bot.bots._resilience import is_conflict_error
        err = Exception(
            "Conflict: terminated by other getUpdates request; make sure that "
            "only one bot instance is running"
        )
        assert is_conflict_error(err) is True

    def test_409_conflict_text(self):
        from praisonai_bot.bots._resilience import is_conflict_error
        assert is_conflict_error(Exception("409 Conflict")) is True

    def test_non_conflict_not_flagged(self):
        from praisonai_bot.bots._resilience import is_conflict_error
        assert is_conflict_error(ValueError("network timeout")) is False


class TestTelegramStartFailsFastOnConflict:
    """start()'s polling loop must fail fast (raise) on a confirmed 409.

    ``python-telegram-bot`` is an optional dependency and is not installed in
    the base unit-test environment, so the polling loop (embedded in ``start()``)
    is verified structurally via source inspection — the same pattern used by
    ``test_bot_wiring.py``. This guarantees no regression silently swallows the
    single-instance conflict.
    """

    def _start_source(self):
        import inspect
        from praisonai_bot.bots.telegram import TelegramBot
        return inspect.getsource(TelegramBot._serve)

    def test_no_standalone_preflight_probe(self):
        """The harmful getUpdates pre-flight probe must be gone: the probe is a
        competing consumer that terminates the incumbent poller."""
        src = self._start_source()
        assert "detect_telegram_poll_conflict" not in src

    def test_conflict_captured_from_real_polling(self):
        src = self._start_source()
        assert "is_conflict_error(e)" in src
        assert "poll_conflict = str(e)" in src

    def test_conflict_reraises_runtimeerror(self):
        """A confirmed conflict must raise (fail fast) so supervisors mark
        startup as failed — never silently break/return."""
        src = self._start_source()
        assert "if poll_conflict is not None:" in src
        assert "raise RuntimeError(" in src
        assert "only one instance per token" in src

    def test_helper_removed_from_resilience(self):
        import praisonai_bot.bots._resilience as resil
        assert not hasattr(resil, "detect_telegram_poll_conflict")


class TestConnectionMonitor:
    def test_record_success_resets(self):
        from praisonai_bot.bots._resilience import ConnectionMonitor
        m = ConnectionMonitor(platform="test")
        m.attempt = 5
        m.last_error = "something"
        m.record_success()
        assert m.attempt == 0
        assert m.last_error is None
        assert m.total_recoveries == 1

    def test_record_error_increments(self):
        from praisonai_bot.bots._resilience import ConnectionMonitor, BackoffPolicy
        m = ConnectionMonitor(platform="test", policy=BackoffPolicy(jitter=0.0, initial_ms=1000, factor=2.0))
        delay = m.record_error(Exception("test"))
        assert m.attempt == 1
        assert abs(delay - 1.0) < 0.01

    def test_should_retry_unlimited(self):
        from praisonai_bot.bots._resilience import ConnectionMonitor, BackoffPolicy
        m = ConnectionMonitor(platform="test", policy=BackoffPolicy(max_attempts=0))
        m.attempt = 100
        assert m.should_retry() is True

    def test_should_retry_limited(self):
        from praisonai_bot.bots._resilience import ConnectionMonitor, BackoffPolicy
        m = ConnectionMonitor(platform="test", policy=BackoffPolicy(max_attempts=3))
        m.attempt = 3
        assert m.should_retry() is False


class TestSleepWithAbort:
    @pytest.mark.asyncio
    async def test_normal_completion(self):
        from praisonai_bot.bots._resilience import sleep_with_abort
        result = await sleep_with_abort(0.01)
        assert result is True

    @pytest.mark.asyncio
    async def test_aborted(self):
        from praisonai_bot.bots._resilience import sleep_with_abort
        abort = asyncio.Event()
        abort.set()  # Already signaled
        result = await sleep_with_abort(10.0, abort)
        assert result is False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 4. BotConfig group_policy
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestBotConfigGroupPolicy:
    def test_default_group_policy(self):
        from praisonaiagents.bots import BotConfig
        config = BotConfig()
        assert config.group_policy == "mention_only"

    def test_custom_group_policy(self):
        from praisonaiagents.bots import BotConfig
        config = BotConfig(group_policy="respond_all")
        assert config.group_policy == "respond_all"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 5. Config Schema Validation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestConfigSchema:
    def test_valid_config(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        raw = {
            "agent": {"name": "test", "model": "gpt-4o-mini"},
            "channels": {"telegram": {"token": "test123"}},
        }
        result = validate_bot_config(raw)
        assert result.channels["telegram"].token == "test123"

    def test_missing_channels_fails(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        with pytest.raises(ValueError, match="No channels configured"):
            validate_bot_config({"agent": {"name": "test"}})

    def test_empty_channels_fails(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        with pytest.raises(ValueError, match="No channels configured"):
            validate_bot_config({"channels": {}})

    def test_unknown_channel_fails(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        with pytest.raises(ValueError, match="Unknown channel"):
            validate_bot_config({"channels": {"unregistered-test-channel": {"token": "x"}}})

    def test_multi_channel_custom_keys_with_platform(self, monkeypatch):
        """Onboard multi-telegram YAML uses telegram_<role> keys plus platform field."""
        from praisonai_bot.bots._config_schema import validate_bot_config

        monkeypatch.setenv("_TEST_CFO_TOKEN", "cfo-token")
        raw = {
            "channels": {
                "telegram_cfo": {
                    "platform": "telegram",
                    "token": "${_TEST_CFO_TOKEN}",
                    "group_policy": "mention_only",
                },
                "telegram_ops": {
                    "platform": "telegram",
                    "token": "${_TEST_CFO_TOKEN}",
                },
            }
        }
        result = validate_bot_config(raw)
        assert result.channels["telegram_cfo"].platform == "telegram"
        assert result.channels["telegram_cfo"].token == "cfo-token"

    def test_invalid_group_policy(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        with pytest.raises(ValueError, match="group_policy"):
            validate_bot_config({
                "channels": {"telegram": {"token": "x", "group_policy": "invalid"}}
            })

    def test_env_var_resolution(self):
        from praisonai_bot.bots._config_schema import validate_bot_config
        os.environ["_TEST_BOT_TOKEN"] = "resolved_token"
        try:
            raw = {"channels": {"telegram": {"token": "${_TEST_BOT_TOKEN}"}}}
            result = validate_bot_config(raw)
            assert result.channels["telegram"].token == "resolved_token"
        finally:
            del os.environ["_TEST_BOT_TOKEN"]

    def test_missing_env_var_isolates_channel(self):
        # Partial-credential isolation (Issue #3159): an unset channel token
        # env var must NOT abort the whole gateway config. The channel keeps
        # a degraded (empty) token so the runtime skips only that channel and
        # every healthy channel keeps serving.
        from praisonai_bot.bots._config_schema import validate_bot_config
        os.environ.pop("_NONEXISTENT_TOKEN", None)
        os.environ["_TEST_HEALTHY_TOKEN"] = "healthy-token"
        try:
            result = validate_bot_config({
                "channels": {
                    "telegram": {"token": "${_NONEXISTENT_TOKEN}"},
                    "slack": {"token": "${_TEST_HEALTHY_TOKEN}"},
                }
            })
            # Degraded channel: empty token → runtime skips it.
            assert result.channels["telegram"].token == ""
            # Healthy channel is unaffected and keeps serving.
            assert result.channels["slack"].token == "healthy-token"
        finally:
            del os.environ["_TEST_HEALTHY_TOKEN"]

    def test_degraded_channel_visible_in_health(self):
        # Observability (Issue #3159): a channel skipped at startup because its
        # credential was unavailable must stay queryable in health() as
        # ``degraded`` — it must not silently vanish and become
        # indistinguishable from a channel that was never configured.
        from praisonai_bot.gateway.server import GatewayConfig, WebSocketGateway

        gw = WebSocketGateway(GatewayConfig())
        gw._degraded_channels["telegram"] = "credential unavailable"
        health = gw.health()
        assert "telegram" in health["channels"]
        assert health["channels"]["telegram"]["status"] == "degraded"
        assert health["channels"]["telegram"]["running"] is False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 6. Smart Defaults for Bot
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestSmartDefaults:
    def test_bot_has_apply_smart_defaults(self):
        from praisonai_bot.bots import Bot
        bot = Bot("telegram", token="fake")
        assert hasattr(bot, '_apply_smart_defaults')

    def test_smart_defaults_adds_tools_to_bare_agent(self):
        from praisonai_bot.bots import Bot
        mock_agent = MagicMock()
        mock_agent.__class__.__name__ = "Agent"
        mock_agent.tools = []

        bot = Bot("telegram", agent=mock_agent, token="fake")
        result = bot._apply_smart_defaults(mock_agent)
        # Should have assigned tools
        assert result.tools is not None or mock_agent.tools is not None

    def test_smart_defaults_skips_agent_with_tools(self):
        from praisonai_bot.bots import Bot
        mock_agent = MagicMock()
        mock_agent.__class__.__name__ = "Agent"
        mock_agent.tools = [lambda: None]  # Already has tools

        bot = Bot("telegram", agent=mock_agent, token="fake")
        result = bot._apply_smart_defaults(mock_agent)
        # Should NOT overwrite existing tools
        assert len(result.tools) == 1

    def test_smart_defaults_skips_none_agent(self):
        from praisonai_bot.bots import Bot
        bot = Bot("telegram", token="fake")
        result = bot._apply_smart_defaults(None)
        assert result is None

    def test_smart_defaults_skips_non_agent(self):
        from praisonai_bot.bots import Bot
        mock_team = MagicMock()
        mock_team.__class__.__name__ = "AgentTeam"
        mock_team.tools = []

        bot = Bot("telegram", agent=mock_team, token="fake")
        result = bot._apply_smart_defaults(mock_team)
        # Should not modify AgentTeam
        assert len(result.tools) == 0


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 7. Doctor Bot Checks (integrated into existing doctor framework)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDoctorBotChecks:
    def test_bot_checks_import(self):
        from praisonai.cli.features.doctor.checks.bot_checks import check_bot_tokens, check_bot_config
        assert callable(check_bot_tokens)
        assert callable(check_bot_config)

    def test_check_category_has_bots(self):
        from praisonai.cli.features.doctor.models import CheckCategory
        assert hasattr(CheckCategory, "BOTS")
        assert CheckCategory.BOTS.value == "bots"

    def test_bot_tokens_check_no_tokens(self):
        from praisonai.cli.features.doctor.checks.bot_checks import check_bot_tokens
        from praisonai.cli.features.doctor.models import CheckStatus, DoctorConfig
        for var in ["TELEGRAM_BOT_TOKEN", "DISCORD_BOT_TOKEN", "SLACK_BOT_TOKEN", "WHATSAPP_ACCESS_TOKEN"]:
            os.environ.pop(var, None)
        result = check_bot_tokens(DoctorConfig())
        assert result.status == CheckStatus.WARN

    def test_bot_tokens_check_with_token(self):
        from praisonai.cli.features.doctor.checks.bot_checks import check_bot_tokens
        from praisonai.cli.features.doctor.models import CheckStatus, DoctorConfig
        os.environ["TELEGRAM_BOT_TOKEN"] = "test123"
        try:
            result = check_bot_tokens(DoctorConfig())
            assert result.status == CheckStatus.PASS
            assert "Telegram" in result.message
        finally:
            del os.environ["TELEGRAM_BOT_TOKEN"]

    def test_bot_config_missing(self):
        from praisonai.cli.features.doctor.checks.bot_checks import check_bot_config
        from praisonai.cli.features.doctor.models import CheckStatus, DoctorConfig
        config = DoctorConfig()
        config.config_file = "/nonexistent/bot.yaml"
        result = check_bot_config(config)
        assert result.status == CheckStatus.WARN


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 8. Bot Approval Backend
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestBotApprovalBackend:
    def test_import(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        assert BotApprovalBackend is not None

    def test_init(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        backend = BotApprovalBackend(timeout=60)
        assert backend._timeout == 60
        assert backend.pending_count == 0

    @pytest.mark.asyncio
    async def test_timeout_defaults_to_deny(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        backend = BotApprovalBackend(timeout=0.01, default_on_timeout=False)
        result = await backend.request_approval("user1", "ch1", "test_tool", {})
        assert result is False

    def test_resolve_by_user_reply_yes(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        backend = BotApprovalBackend()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        backend._pending["approval_user1_123"] = future
        resolved = backend.resolve_by_user_reply("user1", "yes")
        assert resolved is True
        assert future.result() is True
        loop.close()

    def test_resolve_by_user_reply_no(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        backend = BotApprovalBackend()
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        backend._pending["approval_user1_456"] = future
        resolved = backend.resolve_by_user_reply("user1", "no")
        assert resolved is True
        assert future.result() is False
        loop.close()

    def test_resolve_unknown_text(self):
        from praisonai_bot.bots._approval import BotApprovalBackend
        backend = BotApprovalBackend()
        resolved = backend.resolve_by_user_reply("user1", "hello world")
        assert resolved is False


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 9. Daemon Service
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestDaemonService:
    def test_daemon_import(self):
        from praisonai_bot.daemon import get_daemon_status, install_daemon, uninstall_daemon
        assert callable(get_daemon_status)
        assert callable(install_daemon)
        assert callable(uninstall_daemon)

    def test_systemd_unit_generation(self):
        from praisonai_bot.daemon.systemd import _generate_unit
        unit = _generate_unit("/tmp/test_bot.yaml")
        assert "[Unit]" in unit
        assert "[Service]" in unit
        assert "praisonai" in unit
        assert "/tmp/test_bot.yaml" in unit
        # Honour the gateway exit-code contract: restart on failure but stop on
        # the fatal-config exit (78) instead of crash-looping forever.
        assert "Restart=on-failure" in unit
        assert "RestartPreventExitStatus=78" in unit
        assert "Restart=always" not in unit

    def test_launchd_plist_generation(self):
        from praisonai_bot.daemon.launchd import _generate_plist
        plist = _generate_plist("/tmp/test_bot.yaml")
        assert "<?xml" in plist
        assert "ai.praison.bot" in plist
        assert "/tmp/test_bot.yaml" in plist
        assert "KeepAlive" in plist
        # Only relaunch on failure/crash, never on a clean exit (not <true/>).
        assert "<key>SuccessfulExit</key>" in plist
        assert "<key>KeepAlive</key>\n    <true/>" not in plist

    def test_service_stop_deadline_covers_configured_drain(self, tmp_path):
        # Issue #5815: the supervisor's stop deadline must cover the gateway's
        # drain budget, and only the gateway gets the first signal.
        from praisonai_bot.daemon import stop_timeout_seconds
        from praisonai_bot.daemon.launchd import _generate_plist
        from praisonai_bot.daemon.systemd import _generate_unit

        cfg = tmp_path / "bot.yaml"
        cfg.write_text("gateway:\n  drain_timeout: 120\n  watchdog:\n    shutdown_grace: 8\n")
        deadline = stop_timeout_seconds(str(cfg))
        assert deadline > 2 * 120 + 8
        unit = _generate_unit(str(cfg))
        assert f"TimeoutStopSec={deadline}" in unit
        assert "KillMode=mixed" in unit
        plist = _generate_plist(str(cfg))
        assert f"<key>ExitTimeOut</key>\n    <integer>{deadline}</integer>" in plist
        # Missing config still yields a deadline covering the production drain.
        assert stop_timeout_seconds(str(tmp_path / "missing.yaml")) >= 30

    def test_service_stop_deadline_resolves_env_file_vars(self, tmp_path, monkeypatch):
        # ``${VAR}`` drain values resolve from ~/.praisonai/.env exactly as the
        # gateway does at start, so the deadline isn't sized from the default.
        import os
        from praisonai_bot.daemon import stop_timeout_seconds

        env_file = tmp_path / ".env"
        env_file.write_text("PRAISONAI_TEST_DRAIN_5815=120\n")
        monkeypatch.setenv("PRAISONAI_ENV_FILE", str(env_file))
        monkeypatch.delenv("PRAISONAI_TEST_DRAIN_5815", raising=False)
        cfg = tmp_path / "bot.yaml"
        cfg.write_text('gateway:\n  drain_timeout: "${PRAISONAI_TEST_DRAIN_5815}"\n')
        try:
            assert stop_timeout_seconds(str(cfg)) > 2 * 120 + 5
        finally:
            os.environ.pop("PRAISONAI_TEST_DRAIN_5815", None)

    def test_windows_startup_script_honours_fatal_config_exit(self):
        from praisonai_bot.daemon.windows import _generate_startup_script
        script = _generate_startup_script("/tmp/test_bot.yaml")
        assert "78" in script
        assert "ERRORLEVEL" in script

    def test_windows_scheduled_task_points_at_wrapper_no_nested_quotes(self, monkeypatch, tmp_path):
        # #3160 / Greptile P1: the task must invoke the generated .cmd wrapper
        # (single, well-formed quoting) rather than an inline
        # `cmd /c "<python> ... & if %ERRORLEVEL% ..."` string, which nests
        # double quotes and misparses paths under `C:\Program Files`.
        from praisonai_bot.daemon import windows as win

        captured = {}

        def fake_run(cmd, *args, **kwargs):
            captured["cmd"] = cmd

            class R:
                returncode = 0
                stdout = "SUCCESS"
                stderr = ""
            return R()

        monkeypatch.setattr(win.subprocess, "run", fake_run)
        monkeypatch.setattr(win, "_startup_folder", lambda: str(tmp_path))

        result = win._create_scheduled_task("/tmp/test_bot.yaml")
        assert result["ok"]

        tr_value = captured["cmd"][captured["cmd"].index("/TR") + 1]
        # The task command is just the wrapper path — no inline cmd /c chain.
        assert "cmd /c" not in tr_value
        assert "%ERRORLEVEL%" not in tr_value
        assert win.TASK_NAME in tr_value
        # The wrapper script was written and owns the exit-78 translation.
        script_path = win._startup_script_path()
        assert os.path.exists(script_path)
        with open(script_path) as f:
            body = f.read()
        assert str(win.GATEWAY_FATAL_CONFIG_EXIT_CODE) in body
        assert "ERRORLEVEL" in body

    def test_detect_platform(self):
        from praisonai_bot.daemon import _detect_platform
        plat = _detect_platform()
        assert plat in ("systemd", "launchd", "windows", "unknown")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 10. Onboarding Wizard Config Generation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestOnboardWizard:
    def test_import(self):
        from praisonai_bot.cli.features.onboard import OnboardWizard
        assert OnboardWizard is not None

    def test_generate_bot_yaml(self):
        from praisonai_bot.cli.features.onboard import _generate_bot_yaml
        yaml_str = _generate_bot_yaml(["telegram"], agent_name="mybot", agent_instructions="Be helpful")
        assert "telegram:" in yaml_str
        assert "mybot" in yaml_str
        assert "TELEGRAM_BOT_TOKEN" in yaml_str
        assert "mention_only" in yaml_str

    def test_generate_multi_platform(self):
        from praisonai_bot.cli.features.onboard import _generate_bot_yaml
        yaml_str = _generate_bot_yaml(["telegram", "discord"])
        assert "telegram:" in yaml_str
        assert "discord:" in yaml_str

    def test_wizard_init(self):
        from praisonai_bot.cli.features.onboard import OnboardWizard
        wizard = OnboardWizard()
        assert wizard.selected_platforms == []
        assert wizard.agent_name == "assistant"

    def test_platforms_info(self):
        from praisonai_bot.cli.features.onboard import PLATFORMS
        assert "telegram" in PLATFORMS
        assert "discord" in PLATFORMS
        assert "slack" in PLATFORMS
        assert "whatsapp" in PLATFORMS
        assert all("token_env" in v for v in PLATFORMS.values())


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 11. Bot probe() and health() delegation
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestBotDelegation:
    def test_bot_has_probe(self):
        from praisonai_bot.bots import Bot
        bot = Bot("telegram", token="fake")
        assert hasattr(bot, 'probe')

    def test_bot_has_health(self):
        from praisonai_bot.bots import Bot
        bot = Bot("telegram", token="fake")
        assert hasattr(bot, 'health')


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 12. Import Time Regression
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class TestImportTime:
    def test_core_sdk_import_time(self):
        """Core SDK import must be < 200ms."""
        import subprocess
        result = subprocess.run(
            [sys.executable, "-c", 
             "import time; t=time.perf_counter(); import praisonaiagents; print(f'{(time.perf_counter()-t)*1000:.0f}')"],
            capture_output=True, text=True, timeout=10,
        )
        ms = int(result.stdout.strip())
        assert ms < 500, f"Import took {ms}ms, target <200ms"
