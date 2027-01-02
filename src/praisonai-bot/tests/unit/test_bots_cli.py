"""
Unit tests for bot CLI capabilities wiring.

Tests that BotCapabilities are correctly passed to Agent constructor.
"""

import sys

import pytest
from unittest.mock import Mock, patch, MagicMock


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    """Isolate host config, workspace, and approval env flags."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    (work / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.chdir(work)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)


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


class TestAgentFile:
    """`--agent FILE` builds the same agent as the `agent:` block of a bot file."""

    @staticmethod
    def _handler():
        from praisonai_bot.cli.features.bots_cli import BotHandler

        handler = BotHandler()
        handler._build_tools = lambda capabilities: []
        handler._resolve_tools = list
        return handler

    @staticmethod
    def _write(tmp_path, data):
        import yaml

        path = tmp_path / "agents.yaml"
        path.write_text(data if isinstance(data, str) else yaml.safe_dump(data))
        return str(path)

    @pytest.mark.parametrize("settings, has_tools", [({"tools": []}, False), ({}, True)])
    @pytest.mark.parametrize("way", ["agent file", "bot file"])
    def test_an_empty_tools_list_adds_no_default_tools(self, tmp_path, way, settings, has_tools):
        from praisonai_bot.bots._defaults import apply_bot_smart_defaults
        from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

        handler, block = BotHandler(), {"name": "helper", "instructions": "x", **settings}
        if way == "agent file":
            agent = handler._load_agent(self._write(tmp_path, block), BotCapabilities())
        else:
            path = self._write(tmp_path, {"platform": "telegram", "token": "t", "agent": block})
            with patch.object(handler, "start_telegram") as start:
                handler.start_from_config(path)
            given = start.call_args.kwargs
            agent = handler._load_agent(None, given["capabilities"], given["agent_config_dict"])
        assert bool(agent.tools) is has_tools
        assert bool(apply_bot_smart_defaults(agent).tools) is has_tools

    @pytest.mark.parametrize("settings", [{"tools": []}, {}, {"tools": ["execute_command"]}])
    def test_exec_adds_the_command_tool_once(self, tmp_path, settings):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

        path = self._write(tmp_path, {"name": "helper", "instructions": "x", **settings})
        agent = BotHandler()._load_agent(path, BotCapabilities(exec_enabled=True))
        assert [getattr(t, "__name__", None) for t in agent.tools].count("execute_command") == 1

    def test_settings_that_a_file_cannot_give_are_named(self, tmp_path, caplog):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        block = {"name": "helper", "memory": True}
        with patch("praisonaiagents.Agent") as agent_class:
            path = self._write(tmp_path, {"agents": {"helper": block}, "max_budget": 1})
            self._handler()._load_agent(path, BotCapabilities())
            self._handler()._load_agent(None, BotCapabilities(), block)
        from_file, from_block = (call.kwargs for call in agent_class.call_args_list)
        assert "memory" not in from_file and from_block["memory"] is True
        assert "does not use: memory, max_budget" in caplog.text

    @pytest.mark.parametrize("shape", ["mapping", "list", "single"])
    @pytest.mark.parametrize("settings, expected", [
        ({"model": "m1"}, {"llm": "m1"}),
        ({"llm": "m2"}, {"llm": "m2"}),
        ({"model": "m1", "llm": "m2"}, {"llm": "m1"}),
        ({"model": "Auto", "llm": "m2"}, {"llm": "claude-m4"}),
        ({"instructions": ""}, {"instructions": ""}),
        ({"knowledge": "a.pdf"}, {"knowledge": ["a.pdf"]}),
        ({"knowledge": ["a.pdf"]}, {"knowledge": ["a.pdf"]}),
        ({"knowledge": True}, {"knowledge": True}),
        ({"tools": ["search_web"]}, {"tools": ["search_web"]}),
        ({"tools": None}, {"tools": None}),
    ])
    def test_file_and_block_build_the_same_agent(self, tmp_path, monkeypatch, shape, settings, expected):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        monkeypatch.setattr("praisonai_bot.bots._config_schema.resolve_model_by_provider", lambda: "claude-m4")
        monkeypatch.setattr("praisonai_bot._code_bridge.code_available", lambda: True)
        block = {"name": "helper", "instructions": "Help the shop.", **settings}
        data = {
            "mapping": {"agents": {"helper": block}},
            "list": {"agents": [block]},
            "single": block,
        }[shape]
        with patch("praisonaiagents.Agent") as agent_class:
            self._handler()._load_agent(self._write(tmp_path, data), BotCapabilities())
            self._handler()._load_agent(None, BotCapabilities(), block)
        from_file, from_block = (call.kwargs for call in agent_class.call_args_list)
        wanted = {"name": "helper", "instructions": "Help the shop.", "tools": None, **expected}
        assert from_file == from_block == wanted

    def test_variables_in_the_file_are_filled_in_without_praisonai_code(self, tmp_path, monkeypatch):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        monkeypatch.setenv("BOT_MODEL", "m3")
        monkeypatch.delenv("UNSET_WORD", raising=False)
        monkeypatch.setitem(sys.modules, "praisonai_code", None)
        with patch("praisonaiagents.Agent") as agent_class:
            path = self._write(tmp_path, {"model": "${BOT_MODEL}", "instructions": "Say ${UNSET_WORD}"})
            self._handler()._load_agent(path, BotCapabilities())
            self._handler()._load_agent(None, BotCapabilities(), {"model": "auto"})
        kwargs = agent_class.call_args_list[0].kwargs
        assert (kwargs["llm"], kwargs["instructions"]) == ("m3", "Say ${UNSET_WORD}")
        assert "llm" not in agent_class.call_args.kwargs  # the core picks the default

    def test_the_first_agent_gets_its_tools_and_those_of_the_command_line(self, tmp_path):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        handler = self._handler()
        handler._build_tools = lambda capabilities: ["web"]
        handler._resolve_tools = lambda names: [f"tool:{name}" for name in names]
        path = self._write(tmp_path, {"agents": [{"name": "first", "tools": ["a"]}, {"name": "second"}]})
        with patch("praisonaiagents.Agent") as agent_class:
            handler._load_agent(path, BotCapabilities())
        assert agent_class.call_args.kwargs["name"] == "first"
        assert agent_class.call_args.kwargs["tools"] == ["tool:a", "web"]

    def test_no_file_and_no_block_give_the_default_assistant(self):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        with patch("praisonaiagents.Agent") as agent_class:
            self._handler()._load_agent(None, BotCapabilities())
        agent_class.assert_called_once_with(
            name="assistant", instructions="You are a helpful assistant.", tools=None)

    def test_limits_in_the_file_reach_the_agent(self, tmp_path):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        limits = {"max_budget": 0.5, "max_execution_time": 30, "max_steps": 3}
        path = self._write(tmp_path, {"agents": {"helper": limits}})
        with patch("praisonaiagents.Agent") as agent_class:
            self._handler()._load_agent(path, BotCapabilities())
        execution = agent_class.call_args.kwargs["execution"]
        assert (execution.max_budget, execution.max_execution_time) == (0.5, 30)
        assert self._handler()._load_agent(path, BotCapabilities()).max_iter == 3

    def test_command_line_options_win(self, tmp_path):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities

        path = self._write(tmp_path, {"model": "m1", "knowledge": ["a.pdf"]})
        options = BotCapabilities(model="m9", knowledge=True, knowledge_sources=["b.pdf"])
        with patch("praisonaiagents.Agent") as agent_class:
            self._handler()._load_agent(path, options)
        assert agent_class.call_args.kwargs["llm"] == "m9"
        assert agent_class.call_args.kwargs["knowledge"] == ["b.pdf"]

    @pytest.mark.parametrize("content, message", [
        (None, "not found"),
        ("", "no agent settings"),
        ("just text", "no agent settings"),
        ("agents: {helper: }", "no agent settings"),
        ("agents: [", "Could not read"),
        ("agents: []", "no agent settings"),
        ("roles: {writer: {goal: write}}", "no agent settings that a bot uses"),
        ("tools: search_web", "must be a list"),
        ("tools: {}", "must be a list"),
        ("tools: [1]", "must be a list"),
        ("knowledge: {path: a.pdf}", "`knowledge`"),
        ("knowledge: [null]", "`knowledge`"),
        ("max_steps: 0", "`max_steps`"),
        ("max_budget: '0.5'", "`max_budget`"),
        ("max_execution_time: 30s", "`max_execution_time`"),
    ])
    def test_an_unusable_file_stops_the_bot(self, tmp_path, content, message):
        from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotStartupError

        path = str(tmp_path / "missing.yaml") if content is None else self._write(tmp_path, content)
        with patch("praisonaiagents.Agent") as agent_class, pytest.raises(BotStartupError) as stopped:
            self._handler()._load_agent(path, BotCapabilities())
        assert message in stopped.value.message and "\n" not in stopped.value.message
        assert stopped.value.code == 1
        agent_class.assert_not_called()

    @pytest.mark.parametrize("block, name", [
        ("", "assistant"), ("agent: {}\n", "assistant"), ("agents: {ada: {name: Ada}}\n", "Ada"), ("name: Ada\n", "Ada"),
    ])
    def test_dlq_replay_uses_the_agent_of_the_bot_file_if_it_names_one(self, tmp_path, block, name):
        from typer.testing import CliRunner
        from praisonai_bot.cli.commands.bot import app

        path = self._write(tmp_path, "platform: telegram\n" + block)
        with patch("praisonaiagents.Agent") as agent_class:
            result = CliRunner().invoke(app, ["dlq", "replay", "--config", path, "--path", str(tmp_path / "dlq.sqlite")])
        assert result.exit_code == 0, result.output
        assert agent_class.call_args.kwargs["name"] == name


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

    @pytest.mark.parametrize("switch", [True, False])
    def test_switch_reaches_bot_config(self, start, switch):
        from praisonai_bot.bots._tts import resolve_tts_config

        assert resolve_tts_config(start("telegram", voice=switch)).enabled is switch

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


# platform -> (method, adapter class, its credentials, label printed at startup)
_STARTS = {
    "telegram": ("start_telegram", "TelegramBot", {}, "Telegram"),
    "discord": ("start_discord", "DiscordBot", {}, "Discord"),
    "slack": ("start_slack", "SlackBot", {"app_token": "a"}, "Slack"),
    "whatsapp": ("start_whatsapp", "WhatsAppBot",
                 {"phone_number_id": "p", "verify_token": "v"}, "WhatsApp"),
    "linear": ("start_linear", "LinearBot", {"signing_secret": "s"}, "Linear"),
    "email": ("start_email", "EmailBot", {}, "Email (IMAP/SMTP)"),
    "agentmail": ("start_agentmail", "AgentMailBot", {}, "AgentMail"),
    "local": ("start_generic", "Bot", {"platform": "local"}, "Local"),
}
_CHAT_PLATFORMS = ("telegram", "discord", "slack")


def _every_setting():
    from praisonai_bot.bots._streaming import StreamingConfig
    from praisonai_bot.cli.features.bots_cli import BotCapabilities

    return BotCapabilities(
        auto_approve=True, stream=True, stream_edit_interval=900, group_policy="respond_all",
        allow_silence=True, silence_token="<quiet>", unknown_user_policy="allow", owner_user_id="42",
        access={"allowed_users": ["7"]}, channel={"debounce_ms": 5}, allow_bots=True,
        bot_loop_protection={"max_turns": 3}, stt_model="stt-m", voice_mode="always",
        streaming_config=StreamingConfig(),
    )


def _expected_config(platform, variant):
    """The ``BotConfig`` that a start method hands to its adapter, or None."""
    from praisonaiagents.bots import BotConfig

    full = variant == "all"
    settings = dict(
        unknown_user_policy="allow", owner_user_id="42", allowed_users=["7"], allow_bots=True,
        bot_loop_protection={"max_turns": 3}, debounce_ms=5,
        metadata={"stt": {"model": "stt-m"}, "voice": {"mode": "always", "voice": "alloy"}},
    ) if full else {}
    if platform not in _CHAT_PLATFORMS:
        return BotConfig(token="t", **settings) if full else None
    settings.update(
        group_policy="respond_all" if full else "mention_only",
        allow_silence=full, silence_token="<quiet>" if full else None,
    )
    if platform == "telegram":
        settings.update(streaming=full, stream_edit_interval_ms=900 if full else 700)
    return BotConfig(token="t", **settings)


def _run_start(platform, capabilities, monkeypatch):
    """Run one start method with the agent, the adapter and ``_run_bot`` recorded."""
    import praisonai_bot.bots
    from praisonai_bot.cli.features import bots_cli

    method, adapter_name, credentials, _label = _STARTS[platform]
    agent, loaded, ran = object(), [], []

    class Adapter:
        def __init__(self, *args, **kwargs):
            self.args, self.kwargs, self.streaming_configs = args, kwargs, []

        def configure_streaming(self, config):
            self.streaming_configs.append(config)

    def load_agent(self, *args, **kwargs):
        loaded.append((args, kwargs))
        return agent

    # Registers the variable so that what the start method sets is undone.
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "")
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE")
    monkeypatch.delenv("AGENTMAIL_INBOX_ID", raising=False)
    monkeypatch.delenv("AGENTMAIL_DOMAIN", raising=False)
    monkeypatch.setitem(praisonai_bot.bots.__dict__, adapter_name, Adapter)
    monkeypatch.setattr(bots_cli, "_run_bot", ran.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", load_agent)

    getattr(bots_cli.BotHandler(), method)(
        token="t", agent_file="a.yaml", capabilities=capabilities,
        agent_config_dict={"name": "a"}, **credentials,
    )
    (bot,) = ran
    return bot, agent, loaded


@pytest.mark.parametrize("variant", ["none", "default", "all"])
@pytest.mark.parametrize("platform", list(_STARTS))
def test_what_a_start_method_hands_to_its_adapter(platform, variant, monkeypatch, capsys):
    import os

    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

    capabilities = {"none": None, "default": BotCapabilities(), "all": _every_setting()}[variant]
    full = variant == "all"
    bot, agent, loaded = _run_start(platform, capabilities, monkeypatch)
    printed = capsys.readouterr().out

    own_args = {
        "telegram": {},
        "discord": {},
        "slack": {"app_token": "a"},
        "whatsapp": dict(
            phone_number_id="p", verify_token="v", webhook_port=8080, mode="cloud", creds_dir=None,
            allowed_numbers=None, allowed_groups=None, respond_to_all=False, graph_api_version="",
        ),
        "linear": {"signing_secret": "s", "webhook_port": 8080},
        "email": dict.fromkeys(("email_address", "imap_server", "smtp_server", "sender_auth_server")),
        "agentmail": {"inbox_id": None, "domain": None},
        "local": {"allowed_users": ["7"], "streaming": capabilities.streaming_config} if full else {},
    }[platform]
    kwargs = dict(bot.kwargs)
    if platform == "local":
        assert bot.args == ("local",)
    else:
        assert bot.args == ()
        config, expected = kwargs.pop("config"), _expected_config(platform, variant)
        assert (config and vars(config)) == (expected and vars(expected))
    assert kwargs == {"token": "t", "agent": agent, **own_args}

    load_kwargs = {"agent_config_dict": {"name": "a"}}
    if platform == "local":
        load_kwargs["channel_workspace"] = False
    assert loaded == [(("a.yaml", capabilities), load_kwargs)]

    streams = full and platform in _CHAT_PLATFORMS
    assert bot.streaming_configs == ([capabilities.streaming_config] if streams else [])
    assert os.environ.get("PRAISONAI_AUTO_APPROVE") == ("true" if full else None)

    label = _STARTS[platform][3]
    if platform in _CHAT_PLATFORMS:
        BotHandler()._print_startup_info(label, capabilities, policy_applied=True)
    else:
        BotHandler()._print_startup_info(label, capabilities)
    extra = {
        "whatsapp": "Webhook server on port 8080\n",
        "linear": "Webhook server on port 8080\nWebhook endpoint: http://0.0.0.0:8080/webhook\n"
                  "Webhook signature verification: enabled\n",
    }.get(platform, "")
    assert printed == capsys.readouterr().out + extra


@pytest.mark.parametrize("platform", list(_STARTS))
def test_what_start_from_config_passes_to_a_start_method(platform, tmp_path, monkeypatch):
    import yaml

    from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

    written, passed = {
        "telegram": ({}, {}),
        "discord": ({}, {}),
        "slack": ({"app_token": "a"}, {"app_token": "a"}),
        "whatsapp": (
            {"phone_number_id": "p", "verify_token": "v"},
            dict(phone_number_id="p", verify_token="v", webhook_port=8080, mode="cloud",
                 creds_dir=None, graph_api_version=None, allowed_numbers=None,
                 allowed_groups=None, respond_to_all=False),
        ),
        "linear": ({}, None),  # no branch of its own: started like any other platform
        "email": (
            {"email_address": "b@x.y", "imap_server": "i.x.y", "smtp_server": "s.x.y",
             "sender_auth_server": "m.x.y"},
            {"email_address": "b@x.y", "imap_server": "i.x.y", "smtp_server": "s.x.y",
             "sender_auth_server": "m.x.y"},
        ),
        "agentmail": ({"inbox_id": "in", "domain": "x.y"}, {"inbox_id": "in", "domain": "x.y"}),
        "local": ({}, None),
    }[platform]
    # A bot file may connect only to mail servers that the operator lists.
    trusted = tmp_path / "home" / ".praisonai"
    trusted.mkdir(exist_ok=True)
    (trusted / "config.yaml").write_text(yaml.safe_dump(
        {"gateway": {"trusted_hosts": ["i.x.y", "s.x.y", "m.x.y"]}}))
    path = tmp_path / "bot.yaml"
    path.write_text(yaml.safe_dump({
        "agent": {"name": "a", "instructions": "hi", "model": "gpt-6-luna"},
        "channels": {platform: {"token": "t", **written}},
    }))
    calls = []
    for method in {start[0] for start in _STARTS.values()}:
        monkeypatch.setattr(
            BotHandler, method,
            lambda self, _method=method, **kwargs: calls.append((_method, kwargs)))

    BotHandler().start_from_config(str(path))

    ((method, kwargs),) = calls
    capabilities = kwargs.pop("capabilities")
    assert isinstance(capabilities, BotCapabilities)
    assert (capabilities.model, capabilities.channel["token"]) == ("gpt-6-luna", "t")
    assert kwargs.pop("agent_config_dict")["name"] == "a"
    if passed is None:
        assert method == "start_generic"
        assert kwargs.pop("channel").token == "t"
        assert kwargs == {"platform": platform, "token": "t", "display_policy": None}
    else:
        assert method == _STARTS[platform][0]
        assert kwargs == {"token": "t", "agent_file": None, **passed}


@pytest.mark.parametrize("platform", list(_STARTS))
def test_every_start_method_logs_that_it_approves(platform, monkeypatch, caplog):
    from praisonai_bot.cli.features.bots_cli import BotCapabilities

    caplog.set_level("INFO", logger="praisonai_bot.cli.features.bots_cli")
    _run_start(platform, BotCapabilities(auto_approve=True), monkeypatch)
    assert caplog.messages.count("Auto-approve enabled for all tool executions") == 1
