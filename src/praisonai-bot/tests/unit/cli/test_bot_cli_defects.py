"""Regression tests for four silent ``praisonai bot`` defects.

Each test here fails on the code as it stood before the accompanying fix:

1. ``bot start`` started a *different* bot than ``platform:`` declared, because
   the single-bot migration required an inline ``token:``. With the token in
   the environment (the documented way) the declared platform was dropped and
   credential autofill invented channels from unrelated env vars — a
   ``platform: telegram`` config logged into Discord.
2. ``bot slack`` could not start at all: ``BotConfig(app_token=...)`` is not a
   field, so every Slack start raised ``TypeError``.
3. ``bot linear`` returned from ``start()`` the instant the webhook socket was
   armed, so ``asyncio.run`` tore it down and the command exited 0 without
   ever serving.
4. Twenty failure paths printed ``Error: ...`` and exited **0**.
"""

from __future__ import annotations

import asyncio
import re
import time

import pytest
from typer.testing import CliRunner

from praisonai_bot.bots._config_schema import (
    ChannelConfigSchema,
    GatewayConfigSchema,
)
from praisonai_bot.cli.commands.bot import app as bot_app
from praisonai_bot.cli.features.bots_cli import (
    BotHandler,
    BotStartupError,
    _serve_bot,
)

# Every platform credential the registry knows about, so a test can start from
# a known-clean environment instead of inheriting the developer's shell.
_CREDENTIAL_ENV = (
    "TELEGRAM_BOT_TOKEN",
    "DISCORD_BOT_TOKEN",
    "SLACK_BOT_TOKEN",
    "SLACK_APP_TOKEN",
    "WHATSAPP_ACCESS_TOKEN",
    "WHATSAPP_PHONE_NUMBER_ID",
    "LINEAR_OAUTH_TOKEN",
    "LINEAR_API_KEY",
    "LINEAR_WEBHOOK_SECRET",
    "EMAIL_APP_PASSWORD",
    "EMAIL_ADDRESS",
    "AGENTMAIL_API_KEY",
)


@pytest.fixture
def clean_env(monkeypatch):
    """Drop every platform credential and stop ``.env`` re-seeding them."""
    for name in _CREDENTIAL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(BotHandler, "_load_dotenv", staticmethod(lambda: None))
    return monkeypatch


# ── Defect 1: the declared platform must win ────────────────────────────


class TestDeclaredPlatformWins:
    """Assert the *resolved platform*, never the log text."""

    def test_platform_declared_without_inline_token_is_kept(self, clean_env):
        """``platform: telegram`` + token in env resolves to a telegram channel."""
        clean_env.setenv("TELEGRAM_BOT_TOKEN", "tg-token-from-env")

        config = GatewayConfigSchema(
            platform="telegram",
            agent={"name": "assistant", "instructions": "Be helpful."},
        )

        assert list(config.channels) == ["telegram"]
        assert config.channels["telegram"].platform == "telegram"

    def test_unrelated_credential_cannot_replace_declared_platform(self, clean_env):
        """A stray ``DISCORD_BOT_TOKEN`` must not turn a telegram bot into a discord one."""
        clean_env.setenv("TELEGRAM_BOT_TOKEN", "tg-token-from-env")
        clean_env.setenv("DISCORD_BOT_TOKEN", "discord-token-that-is-none-of-our-business")

        config = GatewayConfigSchema(
            platform="telegram",
            agent={"name": "assistant", "instructions": "Be helpful."},
        )

        resolved = [
            (channel.platform or name).lower()
            for name, channel in config.channels.items()
        ]
        assert resolved == ["telegram"]
        assert "discord" not in config.channels

    def test_declared_platform_wins_even_with_no_matching_credential(self, clean_env):
        """The exact reproduction: only DISCORD_BOT_TOKEN is exported."""
        clean_env.setenv("DISCORD_BOT_TOKEN", "discord-token-that-is-none-of-our-business")

        config = GatewayConfigSchema(
            platform="telegram",
            agent={"name": "assistant", "instructions": "Be helpful."},
        )

        first = next(iter(config.channels))
        assert (config.channels[first].platform or first).lower() == "telegram"

    def test_bot_start_dispatches_to_the_declared_platform(self, clean_env, tmp_path):
        """End to end through the CLI handler: which ``start_*`` actually runs."""
        clean_env.setenv("TELEGRAM_BOT_TOKEN", "tg-token-from-env")
        clean_env.setenv("DISCORD_BOT_TOKEN", "discord-token-that-is-none-of-our-business")

        config_file = tmp_path / "bot.yaml"
        config_file.write_text(
            "platform: telegram\n"
            "agent:\n"
            "  name: My Assistant\n"
            "  instructions: Be helpful.\n"
        )

        dispatched: list[str] = []
        for platform in ("telegram", "discord", "slack", "whatsapp", "email", "agentmail"):
            clean_env.setattr(
                BotHandler,
                f"start_{platform}",
                lambda self, *a, _p=platform, **kw: dispatched.append(_p),
            )
        clean_env.setattr(
            BotHandler,
            "start_generic",
            lambda self, platform, *a, **kw: dispatched.append(f"generic:{platform}"),
        )

        BotHandler().start_from_config(str(config_file))

        assert dispatched == ["telegram"]

    def test_explicit_channels_block_still_autofills(self, clean_env):
        """No regression: a gateway config without ``platform:`` keeps autofill."""
        clean_env.setenv("DISCORD_BOT_TOKEN", "discord-token")

        config = GatewayConfigSchema(
            agent={"name": "assistant", "instructions": "Be helpful."},
        )

        assert "discord" in config.channels


@pytest.mark.parametrize("names", [["read_file"], ["write_file", "todo_add"], ["search_web"], []])
def test_each_tool_of_the_agent_block_is_added_once(clean_env, tmp_path, capsys, names):
    config_file = tmp_path / "bot.yaml"
    config_file.write_text(f"platform: local\nagent:\n  name: helper\n  tools: {names}\n")
    started = []
    clean_env.setattr("praisonai_bot.cli.features.bots_cli._run_bot", started.append)

    BotHandler().start_from_config(str(config_file))

    tools = [getattr(tool, "__name__", "") for tool in started[0]._agent.tools]
    default = {"execute_command", "search_web"} if names else set()  # an empty list means no tools
    assert set(names) | default <= set(tools)
    assert bool(tools) is bool(names)
    assert len(tools) == len(set(tools))
    assert (f"tools ({len(names)})" in capsys.readouterr().out) is bool(names)


@pytest.mark.parametrize("has_agent_map", [False, True])
def test_multi_channel_config_warns_without_changing_standalone_start(
    clean_env, tmp_path, caplog, has_agent_map,
):
    config_file = tmp_path / "my bot.yaml"
    config_file.write_text(
        "agent:\n"
        "  name: My Assistant\n"
        "channels:\n"
        "  telegram:\n"
        "    token: tg-token\n"
        "  slack:\n"
        "    token: xoxb-token\n"
        "    app_token: xapp-token\n"
        + ("agents:\n  default:\n    name: My Assistant\n" if has_agent_map else "")
    )
    dispatched = []
    clean_env.setattr(
        BotHandler, "start_telegram", lambda self, **kwargs: dispatched.append(kwargs),
    )

    BotHandler().start_from_config(str(config_file))

    assert len(dispatched) == 1
    assert dispatched[0]["token"] == "tg-token"
    assert "Skipping slack" in caplog.text
    assert f"praisonai gateway start --config '{config_file}'" in caplog.text
    assert ("Add an `agents:` mapping" in caplog.text) is not has_agent_map


# ── Defect 2: bot slack must be able to start ───────────────────────────


class _StubSlackBot:
    instances: list["_StubSlackBot"] = []

    def __init__(self, token=None, app_token=None, agent=None, config=None, **kwargs):
        self.token = token
        self.app_token = app_token
        self.config = config
        self.is_running = False
        _StubSlackBot.instances.append(self)

    async def start(self):
        self.is_running = False  # return immediately; nothing to serve

    async def stop(self):
        self.is_running = False


class TestSlackStarts:
    def test_start_slack_builds_a_valid_bot_config(self, clean_env, monkeypatch):
        """``BotConfig(app_token=...)`` raised TypeError — Slack could never start."""
        clean_env.setenv("SLACK_BOT_TOKEN", "xoxb-test")
        clean_env.setenv("SLACK_APP_TOKEN", "xapp-test")

        _StubSlackBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "SlackBot", _StubSlackBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )

        BotHandler().start_slack()

        assert len(_StubSlackBot.instances) == 1
        bot = _StubSlackBot.instances[0]
        # Socket Mode reads the adapter's own attribute, not a BotConfig field.
        assert bot.app_token == "xapp-test"
        assert not hasattr(bot.config, "app_token")

    def test_missing_app_token_fails_loudly(self, clean_env):
        """Socket Mode without an app token subscribed to nothing and 'ran'."""
        clean_env.setenv("SLACK_BOT_TOKEN", "xoxb-test")

        with pytest.raises(BotStartupError) as excinfo:
            BotHandler().start_slack()
        assert excinfo.value.code == 1

    def test_single_bot_top_level_app_token_reaches_channel(self, clean_env):
        """A top-level ``app_token:`` in a single-bot slack config must not be dropped.

        The single-bot migration built the Slack channel from ``token`` alone,
        so a plaintext top-level ``app_token`` never reached the adapter and
        Socket Mode fell back to (or failed on) the env var only.
        """
        config = GatewayConfigSchema(
            platform="slack",
            token="xoxb-plain",
            app_token="xapp-plain",
            agent={"name": "assistant", "instructions": "Be helpful."},
            auto_enable_from_env=False,
        )

        assert list(config.channels) == ["slack"]
        assert config.channels["slack"].app_token == "xapp-plain"

    def test_single_bot_top_level_app_token_env_ref_resolves(self, clean_env):
        """A ``${ENV}`` top-level ``app_token`` resolves onto the channel."""
        clean_env.setenv("SLACK_APP_TOKEN", "xapp-from-env")

        config = GatewayConfigSchema(
            platform="slack",
            token="xoxb-plain",
            app_token="${SLACK_APP_TOKEN}",
            agent={"name": "assistant", "instructions": "Be helpful."},
            auto_enable_from_env=False,
        )

        assert config.channels["slack"].app_token == "xapp-from-env"

    def test_top_level_app_token_scoped_to_slack(self, clean_env):
        """A Slack-only ``app_token`` must not leak onto a non-Slack channel.

        ``app_token`` is Slack-specific, so the single-bot migration must not
        forward it to a non-Slack adapter (a strict constructor would reject
        the unexpected keyword and keep the channel from starting).
        """
        config = GatewayConfigSchema(
            platform="telegram",
            token="tg-plain",
            app_token="xapp-should-not-leak",
            agent={"name": "assistant", "instructions": "Be helpful."},
            auto_enable_from_env=False,
        )

        assert list(config.channels) == ["telegram"]
        assert config.channels["telegram"].app_token is None


# ── Defect 3: a started bot must stay up ────────────────────────────────


class _StubWebhookBot:
    """Mimics LinearBot: ``start()`` arms a server and returns."""

    instances: list["_StubWebhookBot"] = []

    def __init__(self, *args, **kwargs):
        self.is_running = False
        self.served = False
        self.stopped = False
        _StubWebhookBot.instances.append(self)

    async def start(self):
        self.is_running = True

        async def _inbound():
            # Stands in for a webhook arriving shortly after startup.
            await asyncio.sleep(0.2)
            self.served = True
            self.is_running = False

        self._inbound_task = asyncio.ensure_future(_inbound())

    async def stop(self):
        self.stopped = True
        self.is_running = False


class TestBotStaysUp:
    def test_serve_bot_blocks_until_the_bot_stops(self):
        """``_serve_bot`` must not return while the adapter is still running."""
        bot = _StubWebhookBot()
        started = time.monotonic()
        asyncio.run(_serve_bot(bot))
        assert bot.served is True
        assert time.monotonic() - started >= 0.15

    def test_start_linear_serves_instead_of_exiting_immediately(
        self, clean_env, monkeypatch
    ):
        """``bot linear`` returned in under a second having served nothing."""
        clean_env.setenv("LINEAR_OAUTH_TOKEN", "lin_oauth_test")
        clean_env.setenv("LINEAR_WEBHOOK_SECRET", "secret")

        _StubWebhookBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "LinearBot", _StubWebhookBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )

        BotHandler().start_linear(webhook_port=18999)

        assert len(_StubWebhookBot.instances) == 1
        assert _StubWebhookBot.instances[0].served is True

    def test_start_email_serves_instead_of_exiting_immediately(
        self, clean_env, monkeypatch
    ):
        """Same shape: EmailBot spawns a poll task and returns from start()."""
        clean_env.setenv("EMAIL_APP_PASSWORD", "app-password")

        _StubWebhookBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "EmailBot", _StubWebhookBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )

        BotHandler().start_email(email_address="a@b.c")

        assert _StubWebhookBot.instances[0].served is True


# ── Defect 4: failure paths must exit non-zero ──────────────────────────


class TestExitCodes:
    """Assert exit codes, not messages."""

    runner = CliRunner()

    def test_start_with_missing_config_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["start", "--config", "/nope/nope.yaml"])
        assert result.exit_code != 0

    def test_start_with_invalid_config_exits_nonzero(self, clean_env, tmp_path):
        bad = tmp_path / "bot.yaml"
        bad.write_text("channels:\n  nonsense:\n    platform: not-a-real-platform\n")
        result = self.runner.invoke(bot_app, ["start", "--config", str(bad)])
        assert result.exit_code != 0

    def test_email_without_password_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["email"])
        assert result.exit_code != 0

    def test_telegram_without_token_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["telegram"])
        assert result.exit_code != 0

    def test_discord_without_token_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["discord"])
        assert result.exit_code != 0

    def test_slack_without_token_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["slack"])
        assert result.exit_code != 0

    def test_linear_without_token_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["linear"])
        assert result.exit_code != 0

    def test_agentmail_without_key_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["agentmail"])
        assert result.exit_code != 0

    def test_whatsapp_without_token_exits_nonzero(self, clean_env):
        result = self.runner.invoke(bot_app, ["whatsapp"])
        assert result.exit_code != 0

    def test_run_with_unknown_platform_exits_nonzero(self, clean_env, monkeypatch):
        """Rejected up front, by name — not as an incidental crash deeper in."""

        def _never(*a, **kw):  # pragma: no cover - must not be reached
            raise AssertionError("agent was built for an unknown platform")

        monkeypatch.setattr(BotHandler, "_load_agent", _never)
        result = self.runner.invoke(bot_app, ["run", "--platform", "not-a-platform"])
        assert result.exit_code == 1
        assert isinstance(result.exception, BotStartupError)


# ── Reachability: platforms with adapters but no CLI verb ───────────────


class TestGenericRun:
    def test_signal_webhook_and_local_are_reachable(self, clean_env, monkeypatch):
        """``signal``/``webhook``/``local`` ship adapters; they now have a verb."""
        from praisonai_bot.bots._registry import list_platforms

        registered = {p.lower() for p in list_platforms()}
        assert {"signal", "webhook", "local"} <= registered

        seen: list[str] = []
        monkeypatch.setattr(
            BotHandler,
            "start_generic",
            lambda self, platform, *a, **kw: seen.append(platform),
        )
        result = CliRunner().invoke(bot_app, ["run", "--platform", "local"])
        assert result.exit_code == 0
        assert seen == ["local"]

    def test_declared_channel_fields_become_flags(self, clean_env, monkeypatch):
        """A channel's ``config_fields`` are scriptable flags on ``bot run`` (#5925)."""
        _StubGenericBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "Bot", _StubGenericBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )
        result = CliRunner().invoke(
            bot_app,
            [
                "run", "--platform", "signal",
                "--account", "+15551234567",
                "--bridge-url=http://bridge:8080",
                "--port", "9000",
            ],
        )
        assert result.exit_code == 0, result.output
        fwd = _StubGenericBot.instances[0].kwargs
        assert fwd["account"] == "+15551234567"
        assert fwd["bridge_url"] == "http://bridge:8080"
        assert fwd["webhook_port"] == 9000

    def test_field_named_like_a_handler_param_reaches_adapter(
        self, clean_env, monkeypatch
    ):
        """A plugin field called ``channel`` must not collide with ``start_generic``."""
        from praisonaiagents.bots.protocols import ChannelField

        import praisonai_bot.bots as bots_pkg
        import praisonai_bot.bots._registry as registry

        class _Desc:
            config_fields = [ChannelField(name="channel")]

        _StubGenericBot.instances.clear()
        monkeypatch.setattr(registry, "get_platform_descriptor", lambda name: _Desc)
        monkeypatch.setattr(bots_pkg, "Bot", _StubGenericBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )
        result = CliRunner().invoke(
            bot_app, ["run", "--platform", "signal", "--channel", "#praison"]
        )
        assert result.exit_code == 0, result.output
        assert _StubGenericBot.instances[0].kwargs["channel"] == "#praison"

    def test_undeclared_channel_flag_is_rejected(self, clean_env, monkeypatch):
        monkeypatch.setattr(
            BotHandler,
            "start_generic",
            lambda self, *a, **kw: pytest.fail("must not start"),
        )
        result = CliRunner().invoke(
            bot_app, ["run", "--platform", "signal", "--server", "x"]
        )
        assert result.exit_code == 2
        plain = re.sub(r"\x1b\[[0-9;]*m|[\s│]", "", result.output)
        assert "--server" in plain and "--account" in plain

    def test_bot_start_does_not_silently_no_op_on_a_verbless_platform(
        self, clean_env, tmp_path
    ):
        """``bot start`` used to fall off its if/elif chain and exit 0."""
        config_file = tmp_path / "bot.yaml"
        config_file.write_text(
            "platform: local\n"
            "agent:\n"
            "  name: My Assistant\n"
            "  instructions: Be helpful.\n"
        )

        seen: list[str] = []
        clean_env.setattr(
            BotHandler,
            "start_generic",
            lambda self, platform, *a, **kw: seen.append(platform),
        )

        BotHandler().start_from_config(str(config_file))

        assert seen == ["local"]


# ── Generic path must not drop adapter-specific channel config ──────────


class _StubGenericBot:
    """Records the kwargs the generic facade forwarded to the adapter."""

    instances: list["_StubGenericBot"] = []

    def __init__(self, platform, agent=None, token=None, **kwargs):
        self.platform = platform
        self.token = token
        self.kwargs = kwargs
        self.is_running = False
        _StubGenericBot.instances.append(self)

    async def start(self):
        self.is_running = False

    async def stop(self):
        self.is_running = False


class TestGenericForwardsAdapterConfig:
    """The generic ``bot start`` path forwarded only ``webhook_port``.

    Greptile flagged this: a configured Webhook channel lost its ``verify``
    (no env fallback) so a signature verifier was silently replaced by the
    adapter's unverified default, and a Signal channel lost ``account`` /
    ``bridge_url``. These assert the fields reach the ``Bot`` facade.
    """

    def test_webhook_verify_and_path_are_forwarded(self, clean_env, monkeypatch):
        _StubGenericBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "Bot", _StubGenericBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )

        channel = ChannelConfigSchema(
            platform="webhook",
            path="/hooks",
            verify={"type": "hmac", "secret": "s"},
        )

        BotHandler().start_generic(platform="webhook", channel=channel)

        assert len(_StubGenericBot.instances) == 1
        fwd = _StubGenericBot.instances[0].kwargs
        assert fwd.get("verify") == {"type": "hmac", "secret": "s"}
        assert fwd.get("path") == "/hooks"

    def test_signal_account_and_bridge_url_are_forwarded(
        self, clean_env, monkeypatch
    ):
        _StubGenericBot.instances.clear()
        import praisonai_bot.bots as bots_pkg

        monkeypatch.setattr(bots_pkg, "Bot", _StubGenericBot, raising=False)
        monkeypatch.setattr(
            BotHandler, "_load_agent", lambda self, *a, **kw: object()
        )

        channel = ChannelConfigSchema(
            platform="signal",
            account="+15551234567",
            bridge_url="http://localhost:9090",
        )

        BotHandler().start_generic(platform="signal", channel=channel)

        fwd = _StubGenericBot.instances[0].kwargs
        assert fwd.get("account") == "+15551234567"
        assert fwd.get("bridge_url") == "http://localhost:9090"


@pytest.mark.parametrize(
    "options, display, supports_streaming, expected",
    [
        ({"mode": "off"}, None, True, "off"),
        ({"mode": "progress"}, None, True, "progress"),
        ({"min_interval": 2.5}, None, True, "draft"),
        (None, None, True, "draft"),
        (None, {"streaming": "off"}, True, "off"),
        (None, {"platforms": {"Streaming_Plugin": {"streaming": "progress"}}}, True, "progress"),
        ({"mode": "progress"}, {"streaming": "off"}, True, "progress"),
        ({"mode": "off"}, None, False, None),
        ({"mode": "progress", "show_todos": True}, None, False, None),
        (None, {"streaming": "off"}, False, None),
    ],
)
def test_plugin_bot_start_preserves_streaming_overrides(
    clean_env, tmp_path, options, display, supports_streaming, expected,
):
    from types import SimpleNamespace

    import yaml
    from praisonai_bot.bots import _registry
    from praisonai_bot.cli.features import bots_cli

    class Adapter:
        streaming_config = None

        def __init__(self, token):
            self.token = token

    class StreamingAdapter(Adapter):
        def configure_streaming(self, config):
            self.streaming_config = config

    clean_env.setenv("PRAISONAI_HOME", str(tmp_path))
    clean_env.setattr(_registry.BotPlatformRegistry, "_discover_channel_entry_points", lambda self: None)
    clean_env.setattr(_registry.BotPlatformRegistry, "_discover_channel_files", lambda self: None)
    registry = _registry.BotPlatformRegistry()
    clean_env.setattr(_registry, "_default_registry", registry)
    clean_env.setattr(_registry, "_bot_registry", registry)
    _registry.register_platform(
        "streaming_plugin",
        StreamingAdapter if supports_streaming else Adapter,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier="edit"),
    )

    adapters = []
    clean_env.setattr(BotHandler, "_load_agent", lambda *args, **kwargs: None)
    clean_env.setattr(bots_cli, "_run_bot", lambda bot: adapters.append(bot._build_adapter()))

    channel = {"token": "test-token"}
    if options is not None:
        channel["streaming"] = options
    config_file = tmp_path / "bot.yaml"
    config_file.write_text(yaml.safe_dump({
        "auto_enable_from_env": False,
        "agent": {"name": "assistant", "instructions": "Be helpful."},
        "channels": {"streaming_plugin": channel},
        **({"display": display} if display else {}),
    }), encoding="utf-8")

    result = CliRunner().invoke(bot_app, ["start", "--config", str(config_file)])
    assert result.exit_code == 0, result.output
    config = adapters[0].streaming_config
    if expected is None:
        assert config is None
    else:
        assert config.mode.value == expected
        if options and "min_interval" in options:
            assert config.min_interval == options["min_interval"]


class TestSecurityBannerMatchesPolicy:
    """The startup security banner must match the resolved unknown_user_policy.

    Before the fix an empty allowlist always warned "Bot will respond to
    EVERYONE" even though the effective default policy is ``deny`` (the bot
    responds to nobody) — misleading operators into thinking a broken bot was
    open (Issue #5092).
    """

    @staticmethod
    def _capture_banner(**kwargs) -> str:
        """Construct a schema and return the security-banner log text.

        Attaches a handler directly to the module logger so the assertion does
        not depend on pytest's root-propagation capture (which other bot
        imports can reconfigure).
        """
        import logging

        from praisonai_bot.bots import _config_schema

        records: list[logging.LogRecord] = []

        class _Collector(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                records.append(record)

        handler = _Collector(level=logging.INFO)
        _config_schema.logger.addHandler(handler)
        prev_level = _config_schema.logger.level
        _config_schema.logger.setLevel(logging.INFO)
        try:
            ChannelConfigSchema(**kwargs)
        finally:
            _config_schema.logger.removeHandler(handler)
            _config_schema.logger.setLevel(prev_level)

        return " ".join(r.getMessage() for r in records)

    def test_deny_policy_banner_says_nobody(self):
        text = self._capture_banner(platform="telegram", token="x")
        assert "NOBODY" in text
        assert "unknown_user_policy=deny" in text
        assert "respond to EVERYONE" not in text

    def test_allow_policy_banner_says_everyone(self):
        text = self._capture_banner(
            platform="telegram", token="x", unknown_user_policy="allow"
        )
        assert "EVERYONE" in text

    def test_pair_policy_banner_mentions_pairing(self):
        text = self._capture_banner(
            platform="telegram", token="x", unknown_user_policy="pair"
        )
        assert "pairing" in text
        assert "EVERYONE" not in text
        assert "NOBODY" not in text

    def test_invalid_policy_rejected_at_load(self):
        import pytest

        with pytest.raises(Exception):
            ChannelConfigSchema(
                platform="telegram", token="x", unknown_user_policy="alow"
            )


@pytest.mark.parametrize("platform", ["telegram", "discord", "slack"])
@pytest.mark.parametrize(
    "mode, option, value",
    [
        ("progress", None, None),
        ("progress", "show_todos", True),
        ("draft", "stream_min_initial_chars", 20),
        ("draft", "stream_min_preview_dwell_ms", 1000),
        ("off", None, None),
        (None, None, None),
    ],
)
def test_bot_start_passes_streaming_to_builtin_adapter(platform, mode, option, value, clean_env, tmp_path):
    from praisonai_bot import bots
    from praisonai_bot.cli.features import bots_cli

    configs = []
    bot_configs = []

    class Bot:
        def __init__(self, **kwargs):
            bot_configs.append(kwargs["config"])

        def configure_streaming(self, config):
            configs.append(config)

    label = {"telegram": "TelegramBot", "discord": "DiscordBot", "slack": "SlackBot"}[platform]
    clean_env.setattr(bots, label, Bot, raising=False)
    clean_env.setattr(BotHandler, "_load_agent", lambda *args, **kwargs: object())
    clean_env.setattr(bots_cli, "_run_bot", lambda bot: None)
    clean_env.chdir(tmp_path)
    clean_env.setenv("PRAISONAI_HOME", str(tmp_path))
    clean_env.setenv("SLACK_APP_TOKEN", "test-app-token")
    config_file = tmp_path / "bot.yaml"
    option_yaml = f"      {option}: {value}\n" if option is not None else ""
    streaming_yaml = f"    streaming:\n      mode: '{mode}'\n      min_interval: 0.7\n{option_yaml}" if mode else ""
    config_file.write_text(
        f"channels:\n  {platform}:\n    platform: {platform}\n    token: test-token\n"
        f"{streaming_yaml}"
        "agent:\n  name: assistant\n  instructions: Be helpful.\n"
    )

    result = CliRunner().invoke(bot_app, ["start", "--config", str(config_file)])
    assert result.exit_code == 0, result.output
    if mode in (None, "off"):
        assert configs == []
        assert [config.streaming for config in bot_configs] == [False]
        return
    assert len(configs) == 1
    if option is not None:
        assert getattr(configs[0], option) == value
    assert configs[0].mode.value == mode
    assert configs[0].min_interval == 0.7


@pytest.mark.parametrize(
    "streaming, supports_streaming, expected_mode",
    [
        ({"mode": "progress", "min_interval": 2}, True, "progress"),
        ({"mode": "off"}, True, "off"),
        (None, True, None),
        ({"mode": "progress"}, False, None),
    ],
)
def test_bot_start_passes_existing_streaming_to_registered_adapter(
    streaming, supports_streaming, expected_mode, clean_env, tmp_path,
):
    import yaml
    from praisonai_bot.bots import _registry
    from praisonai_bot.cli.features import bots_cli

    class Adapter:
        streaming_config = None

        def __init__(self, token):
            self.token = token

    class StreamingAdapter(Adapter):
        def configure_streaming(self, config):
            self.streaming_config = config

    clean_env.chdir(tmp_path)
    clean_env.setenv("PRAISONAI_HOME", str(tmp_path))
    clean_env.setattr(_registry.BotPlatformRegistry, "_discover_channel_entry_points", lambda self: None)
    clean_env.setattr(_registry.BotPlatformRegistry, "_discover_channel_files", lambda self: None)
    registry = _registry.BotPlatformRegistry()
    clean_env.setattr(_registry, "_default_registry", registry)
    clean_env.setattr(_registry, "_bot_registry", registry)
    _registry.register_platform("fixture_channel", StreamingAdapter if supports_streaming else Adapter)

    adapters = []
    clean_env.setattr(BotHandler, "_load_agent", lambda *args, **kwargs: None)
    clean_env.setattr(bots_cli, "_run_bot", lambda bot: adapters.append(bot._build_adapter()))
    channel = {"token": "test-token"}
    if streaming is not None:
        channel["streaming"] = streaming
    config_file = tmp_path / "bot.yaml"
    config_file.write_text(yaml.safe_dump({
        "auto_enable_from_env": False,
        "agent": {"name": "assistant", "instructions": "Be helpful."},
        "channels": {"fixture_channel": channel},
    }), encoding="utf-8")

    result = CliRunner().invoke(bot_app, ["start", "--config", str(config_file)])
    assert result.exit_code == 0, result.output
    config = adapters[0].streaming_config
    if expected_mode is None:
        assert config is None
    else:
        assert config is not None
        assert config.mode.value == expected_mode
        if "min_interval" in streaming:
            assert config.min_interval == streaming["min_interval"]
