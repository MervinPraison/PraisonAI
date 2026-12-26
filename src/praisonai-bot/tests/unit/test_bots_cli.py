"""
Unit tests for bot CLI capabilities wiring.

Tests that BotCapabilities are correctly passed to Agent constructor.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock


class TestBotCapabilitiesWiring:
    """Test that bot capabilities are wired to Agent constructor."""
    
    def test_get_agent_kwargs_memory(self):
        """Test that --memory flag is converted to Agent kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(memory=True)
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("memory") is True
    
    def test_get_agent_kwargs_knowledge(self):
        """Test that --knowledge flag with sources is converted to Agent kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(
            knowledge=True,
            knowledge_sources=["docs.pdf", "data.txt"]
        )
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("knowledge") == ["docs.pdf", "data.txt"]
    
    def test_get_agent_kwargs_knowledge_no_sources(self):
        """Test that --knowledge flag without sources sets knowledge=True."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(knowledge=True)
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("knowledge") is True
    
    def test_get_agent_kwargs_skills(self):
        """Test that --skills flag is converted to Agent kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(skills=["web_search", "code_exec"])
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("skills") == ["web_search", "code_exec"]
    
    def test_get_agent_kwargs_thinking_medium(self):
        """Test that --thinking medium enables reflection."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(thinking="medium")
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("reflection") is True
    
    def test_get_agent_kwargs_thinking_high(self):
        """Test that --thinking high enables reflection."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(thinking="high")
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("reflection") is True
    
    def test_get_agent_kwargs_thinking_low(self):
        """Test that --thinking low does NOT enable reflection."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(thinking="low")
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert "reflection" not in kwargs
    
    def test_get_agent_kwargs_model(self):
        """Test that --model is converted to Agent kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities(model="gpt-4o")
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs.get("llm") == "gpt-4o"
    
    def test_get_agent_kwargs_empty_capabilities(self):
        """Test that empty capabilities returns empty kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        handler = BotHandler()
        capabilities = BotCapabilities()
        
        kwargs = handler._get_agent_kwargs(capabilities)
        
        assert kwargs == {}
    
    def test_get_agent_kwargs_none_capabilities(self):
        """Test that None capabilities returns empty kwargs."""
        from praisonai_bot.cli.features.bots_cli import BotHandler
        
        handler = BotHandler()
        
        kwargs = handler._get_agent_kwargs(None)
        
        assert kwargs == {}
    
    @patch('praisonaiagents.Agent')
    def test_load_agent_passes_capabilities(self, mock_agent_class):
        """Test that _load_agent passes capabilities to Agent constructor."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        
        mock_agent = Mock()
        mock_agent_class.return_value = mock_agent
        
        handler = BotHandler()
        capabilities = BotCapabilities(
            memory=True,
            knowledge=True,
            knowledge_sources=["docs.pdf"],
            skills=["web_search"],
            thinking="medium",
            model="gpt-4o",
        )
        
        # Call _load_agent without a file (uses default agent)
        with patch.object(handler, '_build_tools', return_value=[]):
            _ = handler._load_agent(None, capabilities)
        
        # Verify Agent was called with the right kwargs
        call_kwargs = mock_agent_class.call_args[1]
        
        assert call_kwargs.get("memory") is True
        assert call_kwargs.get("knowledge") == ["docs.pdf"]
        assert call_kwargs.get("skills") == ["web_search"]
        assert call_kwargs.get("reflection") is True
        assert call_kwargs.get("llm") == "gpt-4o"


class TestBotCapabilitiesDataclass:
    """Test BotCapabilities dataclass."""
    
    def test_default_values(self):
        """Test default values are correct."""
        from praisonai_bot.cli.features.bots_cli import BotCapabilities
        
        caps = BotCapabilities()
        
        assert caps.memory is False
        assert caps.knowledge is False
        assert caps.knowledge_sources == []
        assert caps.skills == []
        assert caps.thinking is None
        assert caps.model is None
        assert caps.sandbox is False
    
    def test_to_dict(self):
        """Test to_dict method."""
        from praisonai_bot.cli.features.bots_cli import BotCapabilities
        
        caps = BotCapabilities(memory=True, model="gpt-4o")
        d = caps.to_dict()
        
        assert d["memory"] is True
        assert d["model"] == "gpt-4o"


class TestBuildCapabilitiesFromArgs:
    """Test _build_capabilities_from_args function."""
    
    def test_builds_from_args(self):
        """Test building capabilities from argparse namespace."""
        from praisonai_bot.cli.features.bots_cli import _build_capabilities_from_args
        from argparse import Namespace
        
        args = Namespace(
            memory=True,
            knowledge=True,
            knowledge_sources=["docs.pdf"],
            skills=["web_search"],
            thinking="medium",
            model="gpt-4o",
            browser=False,
            browser_profile="default",
            browser_headless=False,
            tools=[],
            skills_dir=None,
            memory_provider="default",
            web_search=False,
            web_provider="duckduckgo",
            sandbox=False,
            exec_enabled=False,
            auto_approve=False,
            session_id=None,
            user_id=None,
        )
        
        caps = _build_capabilities_from_args(args)
        
        assert caps.memory is True
        assert caps.knowledge is True
        assert caps.knowledge_sources == ["docs.pdf"]
        assert caps.skills == ["web_search"]
        assert caps.thinking == "medium"
        assert caps.model == "gpt-4o"


class TestBrowserToolWiring:
    """Test that --browser wires local praisonai-browser automation."""

    def _tool_names(self, tools):
        return [getattr(t, "__name__", type(t).__name__) for t in tools]

    def test_browser_uses_local_automation(self):
        """--browser attaches local browser_automate when praisonai-browser is available."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities

        handler = BotHandler()
        caps = BotCapabilities(model="gpt-4o-mini", browser=True, browser_headless=True)

        with patch("praisonai_bot._browser_bridge.browser_available", return_value=True):
            tools = handler._build_tools(caps)

        names = self._tool_names(tools)
        assert "browser_automate" in names
        assert "BrowserBaseTool" not in [type(t).__name__ for t in tools]

    def test_browser_falls_back_to_browserbase(self):
        """When praisonai-browser is unavailable, fall back to BrowserBaseTool."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities

        handler = BotHandler()
        caps = BotCapabilities(model="gpt-4o-mini", browser=True)

        fake_tool = Mock()
        fake_module = MagicMock()
        fake_module.BrowserBaseTool.return_value = fake_tool

        with patch("praisonai_bot._browser_bridge.browser_available", return_value=False), \
                patch.dict("sys.modules", {"praisonai_tools": fake_module}):
            tools = handler._build_tools(caps)

        assert fake_tool in tools
        assert "browser_automate" not in self._tool_names(tools)

    def test_browser_available_requires_playwright(self):
        """browser_available() is False when the Playwright runtime is missing."""
        import builtins

        from praisonai_bot import _browser_bridge

        real_import = builtins.__import__

        def _fake_import(name, *args, **kwargs):
            if name == "playwright" or name.startswith("playwright."):
                raise ImportError("no playwright")
            return real_import(name, *args, **kwargs)

        with patch.object(_browser_bridge, "_ensure_praisonai_browser", return_value=None), \
                patch.dict("sys.modules", {"praisonai_browser": MagicMock()}), \
                patch.object(builtins, "__import__", side_effect=_fake_import):
            assert _browser_bridge.browser_available() is False


class TestUnknownUserPolicyWiring:
    """Issue #5093: bot.yaml unknown_user_policy must reach BotConfig via CLI."""

    def test_policy_kwargs_forwards_policy_and_owner(self):
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities

        caps = BotCapabilities(
            unknown_user_policy="ALLOW", owner_user_id="  987654321  "
        )
        kwargs = BotHandler._policy_kwargs(caps)
        assert kwargs["unknown_user_policy"] == "allow"
        assert kwargs["owner_user_id"] == "987654321"

    def test_policy_kwargs_omits_unset(self):
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities

        assert BotHandler._policy_kwargs(BotCapabilities()) == {}
        assert BotHandler._policy_kwargs(None) == {}

    def test_capabilities_to_botconfig_defaults_deny_when_omitted(self):
        """Omitting the field keeps BotConfig's secure ``deny`` default."""
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        from praisonaiagents.bots import BotConfig

        cfg = BotConfig(token="x", **BotHandler._policy_kwargs(BotCapabilities()))
        assert cfg.unknown_user_policy == "deny"

    def test_capabilities_to_botconfig_applies_allow(self):
        from praisonai_bot.cli.features.bots_cli import BotHandler, BotCapabilities
        from praisonaiagents.bots import BotConfig

        caps = BotCapabilities(unknown_user_policy="allow")
        cfg = BotConfig(token="x", **BotHandler._policy_kwargs(caps))
        assert cfg.unknown_user_policy == "allow"


class TestUnknownUserPolicyYamlSchema:
    """Issue #5093: unknown_user_policy must survive YAML validation."""

    def test_top_level_single_bot_policy_reaches_channel(self):
        """A top-level ``unknown_user_policy`` migrates onto the channel."""
        from praisonai_bot.bots._config_schema import validate_gateway_config

        cfg = validate_gateway_config(
            {
                "platform": "telegram",
                "token": "fake",
                "unknown_user_policy": "allow",
                "agent": {"name": "Test", "llm": "gpt-4o-mini"},
            },
            apply_env_substitution=False,
        )
        channel = cfg.channels["telegram"]
        assert channel.unknown_user_policy == "allow"

    def test_channel_level_policy_preserved(self):
        from praisonai_bot.bots._config_schema import validate_gateway_config

        cfg = validate_gateway_config(
            {
                "channels": {
                    "telegram": {"token": "fake", "unknown_user_policy": "pair"}
                },
                "agent": {"name": "Test", "llm": "gpt-4o-mini"},
            },
            apply_env_substitution=False,
        )
        assert cfg.channels["telegram"].unknown_user_policy == "pair"

    def test_invalid_policy_rejected(self):
        from praisonai_bot.bots._config_schema import validate_gateway_config

        with pytest.raises(ValueError):
            validate_gateway_config(
                {
                    "channels": {
                        "telegram": {"token": "fake", "unknown_user_policy": "alow"}
                    },
                    "agent": {"name": "Test", "llm": "gpt-4o-mini"},
                },
                apply_env_substitution=False,
            )

    def test_invalid_top_level_policy_rejected_with_channels(self):
        """A top-level typo must fail closed even when ``channels:`` exists.

        Without the top-level validator this bypasses the channel rule (the
        migration only runs when ``platform`` is set and no channels exist).
        """
        from praisonai_bot.bots._config_schema import validate_gateway_config

        with pytest.raises(ValueError):
            validate_gateway_config(
                {
                    "unknown_user_policy": "alow",
                    "channels": {"telegram": {"token": "fake"}},
                    "agent": {"name": "Test", "llm": "gpt-4o-mini"},
                },
                apply_env_substitution=False,
            )

    def test_numeric_owner_id_channel_coerced_to_string(self):
        """An unquoted numeric channel owner id must not fail validation."""
        from praisonai_bot.bots._config_schema import validate_gateway_config

        cfg = validate_gateway_config(
            {
                "channels": {
                    "telegram": {"token": "fake", "owner_user_id": 987654321}
                },
                "agent": {"name": "Test", "llm": "gpt-4o-mini"},
            },
            apply_env_substitution=False,
        )
        assert cfg.channels["telegram"].owner_user_id == "987654321"

    def test_numeric_owner_id_top_level_migrates_as_string(self):
        """A top-level numeric owner id migrates onto the channel as a string."""
        from praisonai_bot.bots._config_schema import validate_gateway_config

        cfg = validate_gateway_config(
            {
                "platform": "telegram",
                "token": "fake",
                "owner_user_id": 987654321,
                "unknown_user_policy": "pair",
                "agent": {"name": "Test", "llm": "gpt-4o-mini"},
            },
            apply_env_substitution=False,
        )
        channel = cfg.channels["telegram"]
        assert channel.owner_user_id == "987654321"
        assert channel.unknown_user_policy == "pair"


class TestUnknownUserPolicyStartupInfo:
    """Issue #5093: startup banner must not falsely confirm the policy."""

    def _capture(self, platform, capabilities, policy_applied):
        from praisonai_bot.cli.features.bots_cli import BotHandler

        lines = []
        with patch("builtins.print", side_effect=lambda *a, **k: lines.append(" ".join(str(x) for x in a))):
            BotHandler()._print_startup_info(
                platform, capabilities, policy_applied=policy_applied
            )
        return "\n".join(lines)

    def test_policy_printed_when_applied(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        out = self._capture(
            "Telegram", BotCapabilities(unknown_user_policy="allow"), True
        )
        assert "unknown_user_policy: allow" in out

    def test_effective_deny_printed_when_omitted_but_applied(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        out = self._capture("Telegram", BotCapabilities(), True)
        assert "unknown_user_policy: deny" in out

    def test_policy_not_printed_on_unsupported_platform(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        out = self._capture(
            "WhatsApp", BotCapabilities(unknown_user_policy="allow"), False
        )
        assert "unknown_user_policy" not in out


def _resolved_voice(**options):
    """The voice policy an adapter resolves for a bot with these capabilities."""
    from praisonai_bot.bots._tts import resolve_tts_config
    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler
    from praisonaiagents.bots import BotConfig

    kwargs = BotHandler._policy_kwargs(BotCapabilities(**options))
    return resolve_tts_config(BotConfig(token="x", **kwargs))


class TestVoiceReplyWiring:
    """Issue #8513: the voice reply options must reach the bot's config."""

    def test_auto_tts_always_replies_with_chosen_voice_and_model(self):
        voice = _resolved_voice(auto_tts=True, tts_voice="nova", tts_model="openai/tts-1")

        assert (voice.enabled, voice.mode) == (True, "always")
        assert (voice.voice, voice.model) == ("nova", "openai/tts-1")

    @pytest.mark.parametrize("mode, auto_tts, enabled", [
        ("match_inbound", False, True),
        ("match_inbound", True, True),
        ("always", False, True),
        ("off", True, False),
    ])
    def test_voice_mode_wins_over_auto_tts(self, mode, auto_tts, enabled):
        voice = _resolved_voice(voice_mode=mode, auto_tts=auto_tts)

        assert (voice.enabled, voice.mode) == (enabled, mode)

    def test_yaml_block_wins_over_options(self):
        assert _resolved_voice(voice={"mode": "always"}, voice_mode="off").enabled
        assert not _resolved_voice(voice=False, auto_tts=True).enabled

    def test_voice_stands_beside_other_metadata(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

        metadata = BotHandler._policy_kwargs(BotCapabilities(
            stt_model="openai/whisper-1", auto_tts=True, access={"admin_users": ["7"]},
        ))["metadata"]

        assert metadata["stt"] == {"model": "openai/whisper-1"}
        assert metadata["voice"] == {"mode": "always", "voice": "alloy"}
        assert metadata["admin_users"] == ["7"]

    @pytest.mark.parametrize("options", [
        {}, {"tts": True}, {"tts_voice": "nova"}, {"tts_model": "openai/tts-1"},
    ])
    def test_no_voice_setting_without_a_mode(self, options):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

        assert BotHandler._policy_kwargs(BotCapabilities(**options)) == {}

    def test_to_dict_has_voice_settings(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        settings = BotCapabilities(voice_mode="off", voice={"mode": "always"}).to_dict()

        assert settings["voice_mode"] == "off"
        assert settings["voice"] == {"mode": "always"}


class TestVoiceReplyYaml:
    """Issue #8513: ``bot start`` must honour the channel's ``voice:`` block."""

    @pytest.fixture
    def start(self, tmp_path, monkeypatch):
        """Start a bot from a file, and return the config its adapter was given."""
        import praisonai_bot.bots as bots
        import yaml
        from praisonai_bot.cli.features import bots_cli

        monkeypatch.chdir(tmp_path)
        for name in ("HOME", "PRAISONAI_HOME"):
            monkeypatch.setenv(name, str(tmp_path))
        monkeypatch.setenv("PRAISONAI_ENV_FILE", str(tmp_path / ".env"))
        monkeypatch.setattr(bots_cli.BotHandler, "_load_dotenv", lambda *a: None)
        monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
        monkeypatch.setattr(bots_cli, "_run_bot", lambda bot: None)

        def _start(platform, **channel):
            adapter = {"telegram": "TelegramBot", "discord": "DiscordBot",
                       "slack": "SlackBot", "whatsapp": "WhatsAppBot"}[platform]
            bot_class = MagicMock()
            monkeypatch.setattr(bots, adapter, bot_class, raising=False)
            path = tmp_path / "bot.yaml"
            path.write_text(yaml.safe_dump({
                "agent": {"instructions": "x", "model": "gpt-4o-mini"},
                "channels": {platform: {
                    "token": "t", "app_token": "xapp-t", "phone_number_id": "1", **channel}},
            }))
            bots_cli.BotHandler().start_from_config(str(path))
            return bot_class.call_args.kwargs["config"]

        return _start

    @pytest.mark.parametrize("platform", ["telegram", "discord", "slack", "whatsapp"])
    @pytest.mark.parametrize("key", ["voice", "tts"])
    def test_block_reaches_bot_config(self, start, platform, key):
        from praisonai_bot.bots._tts import resolve_tts_config

        voice = resolve_tts_config(start(platform, **{key: {"mode": "always", "voice": "nova"}}))

        assert (voice.enabled, voice.mode, voice.voice) == (True, "always", "nova")

    def test_voice_wins_over_tts_and_explicit_disable_is_kept(self, start):
        from praisonai_bot.bots._tts import resolve_tts_config

        config = start("telegram", voice={"enabled": False, "mode": "always"}, tts=True)

        assert not resolve_tts_config(config).enabled

    def test_no_block_adds_no_metadata(self, start):
        assert "voice" not in start("telegram").metadata


class TestVoiceModeOption:
    """Issue #8513: both command-line parsers check ``--voice-mode``."""

    @staticmethod
    def _parse(value):
        from argparse import ArgumentParser

        from praisonai_bot.cli.features.bots_cli import (
            _add_capability_args, _build_capabilities_from_args,
        )

        parser = ArgumentParser()
        _add_capability_args(parser)
        return _build_capabilities_from_args(parser.parse_args(["--voice-mode", value]))

    @staticmethod
    def _invoke(command, value):
        from praisonai_bot.cli.commands import bot
        from praisonai_bot.cli.features.bots_cli import BotHandler
        from typer.testing import CliRunner

        with patch.object(BotHandler, f"start_{command}") as start:
            result = CliRunner().invoke(bot.app, [command, "--voice-mode", value])
        return result, start

    @pytest.mark.parametrize("value", ["match_inbound", "match-inbound"])
    def test_accepts_match_inbound(self, value):
        result, start = self._invoke("telegram", value)

        assert result.exit_code == 0, result.output
        assert start.call_args.kwargs["capabilities"].voice_mode == "match_inbound"
        assert self._parse(value).voice_mode == "match_inbound"

    @pytest.mark.parametrize("command", ["telegram", "discord", "slack", "whatsapp"])
    @pytest.mark.parametrize("value", ["shout", ""])
    def test_typer_refuses_unknown_value(self, command, value):
        result, start = self._invoke(command, value)

        assert result.exit_code == 2
        assert "match_inbound" in result.output  # names the allowed values
        start.assert_not_called()

    @pytest.mark.parametrize("value", ["shout", ""])
    def test_argparse_refuses_unknown_value(self, value, capsys):
        with pytest.raises(SystemExit) as error:
            self._parse(value)

        assert error.value.code == 2
        assert "invalid choice" in capsys.readouterr().err
