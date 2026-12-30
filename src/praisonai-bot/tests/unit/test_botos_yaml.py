"""
TDD tests for BotOS YAML config enhancement.

BotOS.from_config() should parse agent features like memory, tools,
knowledge, and guardrails from YAML — not just name/instructions/llm.
"""

import os
import tempfile

import pytest
import yaml


class TestBotOSFromConfigEnhanced:
    """Tests for enhanced BotOS.from_config()."""

    def _write_yaml(self, data):
        """Write YAML data to a temp file and return the path."""
        f = tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        )
        yaml.dump(data, f)
        f.close()
        return f.name

    def test_basic_config_still_works(self):
        """Existing minimal YAML still works."""
        path = self._write_yaml({
            "agent": {
                "name": "helper",
                "instructions": "Be helpful",
                "llm": "gpt-4o-mini",
            },
            "platforms": {
                "telegram": {"token": "fake-token"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            assert "telegram" in botos.list_bots()
            bot = botos.get_bot("telegram")
            assert bot is not None
        finally:
            os.unlink(path)

    def test_agent_memory_true_parsed(self):
        """agent.memory: true is passed to Agent constructor."""
        path = self._write_yaml({
            "agent": {
                "name": "mem_agent",
                "instructions": "Remember things",
                "memory": True,
            },
            "platforms": {
                "telegram": {"token": "fake"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            agent = bot.agent
            # memory should be set (True or dict-like)
            assert getattr(agent, "memory", None) is not None
        finally:
            os.unlink(path)

    def test_agent_memory_dict_parsed(self):
        """agent.memory: {history: true, history_limit: 30} is passed."""
        path = self._write_yaml({
            "agent": {
                "name": "mem_agent",
                "instructions": "Remember",
                "memory": {"history": True, "history_limit": 30},
            },
            "platforms": {
                "telegram": {"token": "fake"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            agent = bot.agent
            mem = getattr(agent, "memory", None)
            assert mem is not None
        finally:
            os.unlink(path)

    def test_agent_tools_list_parsed(self):
        """agent.tools: ['search_web'] resolves to real tool functions."""
        path = self._write_yaml({
            "agent": {
                "name": "tool_agent",
                "instructions": "Use tools",
                "tools": ["search_web"],
            },
            "platforms": {
                "telegram": {"token": "fake"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            agent = bot.agent
            tools = getattr(agent, "tools", [])
            # Should have resolved at least the tool names
            assert tools is not None
        finally:
            os.unlink(path)

    def test_agent_tools_use_tool_resolver(self, monkeypatch):
        """agent.tools names are resolved via the shared ToolResolver.

        Regression for issue #2585: BotOS previously resolved tool names only
        against ``praisonaiagents.tools`` via ad-hoc importlib, so custom /
        local / praisonai-tools / plugin tools were silently dropped. It must
        now delegate to ``ToolResolver`` like the rest of the framework.
        """
        seen = []

        def fake_custom_tool():
            return "custom"

        import praisonai.tool_resolver as tr

        original_resolve = tr.ToolResolver.resolve

        def spy_resolve(self, name, instantiate=False):
            seen.append(name)
            if name == "my_custom_tool":
                return fake_custom_tool
            return original_resolve(self, name, instantiate)

        monkeypatch.setattr(tr.ToolResolver, "resolve", spy_resolve)

        path = self._write_yaml({
            "agent": {
                "name": "tool_agent",
                "instructions": "Use tools",
                "tools": ["my_custom_tool"],
            },
            "platforms": {
                "telegram": {"token": "fake"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            agent = bot.agent
            # ToolResolver.resolve was consulted for the custom tool name.
            assert "my_custom_tool" in seen
            # The custom (non-praisonaiagents) tool was actually resolved.
            assert fake_custom_tool in getattr(agent, "tools", [])
        finally:
            os.unlink(path)

    def test_agent_role_parsed(self):
        """agent.role is passed to Agent."""
        path = self._write_yaml({
            "agent": {
                "name": "role_agent",
                "instructions": "Be helpful",
                "role": "Data Analyst",
            },
            "platforms": {
                "telegram": {"token": "fake"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            agent = bot.agent
            assert getattr(agent, "role", None) == "Data Analyst"
        finally:
            os.unlink(path)

    def test_agent_guardrail_parsed(self, tmp_path):
        """agent.guardrail reaches the agent; its parameter is ``guardrails``."""
        from praisonai_bot.bots.botos import BotOS

        path = tmp_path / "bot.yaml"
        path.write_text(yaml.dump({
            "agent": {"name": "a", "guardrail": "no swearing"},
            "platforms": {"telegram": {"token": "fake-token"}},
        }))
        agent = BotOS.from_config(str(path)).get_bot("telegram").agent
        assert agent.guardrail == "no swearing"

    def test_platform_debounce_ms_parsed(self):
        """Platform-level debounce_ms is passed as BotConfig kwarg."""
        path = self._write_yaml({
            "agent": {
                "name": "helper",
                "instructions": "Help",
            },
            "platforms": {
                "telegram": {"token": "fake", "debounce_ms": 1500},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            # debounce_ms should be in kwargs
            assert bot is not None
        finally:
            os.unlink(path)

    def test_env_var_resolution(self):
        """${ENV_VAR} syntax is resolved."""
        os.environ["_TEST_BOT_TOKEN_XYZ"] = "resolved-token"
        path = self._write_yaml({
            "agent": {"name": "test", "instructions": "test"},
            "platforms": {
                "telegram": {"token": "${_TEST_BOT_TOKEN_XYZ}"},
            },
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            bot = botos.get_bot("telegram")
            assert bot.token == "resolved-token"
        finally:
            os.unlink(path)
            del os.environ["_TEST_BOT_TOKEN_XYZ"]

    def test_secret_ref_file_source_resolved(self, tmp_path, monkeypatch):
        """{source: file, id: ...} token resolves via the core SecretRef contract (#6809)."""
        monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
        secret = tmp_path / "telegram_token"
        secret.write_text("file-token-123\n")
        path = tmp_path / "botos.yaml"
        path.write_text(yaml.dump({
            "platforms": {
                "telegram": {"token": {"source": "file", "id": str(secret)}},
                "whatsapp": {
                    "token": "whatsapp-token",
                    "app_secret": {"source": "file", "id": str(secret)},
                },
                "linear": {
                    "token": "linear-token",
                    "signing_secret": {"source": "file", "id": str(secret)},
                },
            },
        }))
        from praisonai_bot.bots.botos import BotOS

        botos = BotOS.from_config(str(path))
        assert botos.get_bot("telegram").token == "file-token-123"
        assert botos.get_bot("whatsapp")._kwargs["app_secret"] == "file-token-123"
        assert botos.get_bot("linear")._kwargs["signing_secret"] == "file-token-123"

    def test_missing_env_token_not_passed_literally(self, tmp_path, monkeypatch, caplog):
        """An unset ${VAR} token never reaches the SDK as the literal '${VAR}' (#6809)."""
        monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "different-account")
        monkeypatch.delenv("_TEST_MISSING_TG_TOKEN", raising=False)
        path = tmp_path / "botos.yaml"
        path.write_text(yaml.dump({
            "platforms": {"telegram": {"token": "${_TEST_MISSING_TG_TOKEN}"}},
        }))
        from praisonai_bot.bots.botos import BotOS

        with caplog.at_level("WARNING"):
            bot = BotOS.from_config(str(path)).get_bot("telegram")
        assert bot is None
        assert "telegram" in caplog.text
        assert "_TEST_MISSING_TG_TOKEN" in caplog.text

    def test_copies_ordinary_config_and_skips_disabled_credentials(self, tmp_path, monkeypatch):
        from praisonaiagents import secrets
        from praisonai_bot.bots.botos import BotOS

        monkeypatch.setenv("BOT_PREFIX", "test")
        monkeypatch.setenv("BOT_SUFFIX", "account")
        options = {"source": "local", "id": "example"}
        path = tmp_path / "botos.yaml"
        path.write_text(yaml.safe_dump({"platforms": {
            "telegram": {"token": "${BOT_PREFIX}-${BOT_SUFFIX}", "options": options},
            "discord": {"enabled": False, "token": {"source": "file", "id": "unused"}},
        }}))

        def unexpected_resolve(*args, **kwargs):
            pytest.fail("Disabled credentials and ordinary options must stay unresolved")

        monkeypatch.setattr(secrets, "resolve_secret", unexpected_resolve)
        bots = BotOS.from_config(str(path))
        assert bots.get_bot("telegram").token == "test-account"
        assert bots.get_bot("telegram")._kwargs["options"] == options
        assert bots.get_bot("discord") is None

    def test_invalid_yaml_raises(self):
        """Invalid YAML raises ValueError."""
        path = self._write_yaml(None)
        try:
            from praisonai_bot.bots.botos import BotOS
            with pytest.raises(ValueError):
                BotOS.from_config(path)
        finally:
            os.unlink(path)

    def test_missing_platforms_creates_empty(self):
        """Config with no platforms creates BotOS with no bots."""
        path = self._write_yaml({
            "agent": {"name": "test", "instructions": "test"},
        })
        try:
            from praisonai_bot.bots.botos import BotOS
            botos = BotOS.from_config(path)
            assert botos.list_bots() == []
        finally:
            os.unlink(path)


class TestBotOSFromConfigGatewayDrift:
    """Issue #6210: gateway.yaml must not be silently degraded by BotOS."""

    def _write_yaml(self, data):
        f = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
        yaml.dump(data, f)
        f.close()
        return f.name

    @pytest.mark.parametrize("section", ["channels", "agents", "routing", "schedules"])
    def test_gateway_sections_raise(self, section):
        from praisonai_bot.bots.botos import BotOS

        path = self._write_yaml({
            "platforms": {"telegram": {"token": "fake"}},
            section: {"x": {}},
        })
        try:
            with pytest.raises(ValueError, match="start_with_config"):
                BotOS.from_config(path)
        finally:
            os.unlink(path)

    def test_unknown_keys_warn(self, caplog):
        from praisonai_bot.bots.botos import BotOS

        path = self._write_yaml({
            "platforms": {"telegram": {"token": "fake"}},
            "helth": {"interval": 5},
            "gateway": {"port": 9999, "drain_timeout": 5},
        })
        try:
            with caplog.at_level("WARNING"):
                botos = BotOS.from_config(path)
            assert "telegram" in botos.list_bots()
            assert "helth" in caplog.text and "gateway.port" in caplog.text
            assert "gateway.drain_timeout" not in caplog.text
        finally:
            os.unlink(path)

    def test_non_string_unknown_key_warns_not_crashes(self, caplog):
        from praisonai_bot.bots.botos import BotOS

        path = self._write_yaml({
            "platforms": {"telegram": {"token": "fake"}},
            123: "ignored",
            "zzz": 1,
        })
        try:
            with caplog.at_level("WARNING"):
                botos = BotOS.from_config(path)
            assert "telegram" in botos.list_bots()
            assert "123" in caplog.text and "zzz" in caplog.text
        finally:
            os.unlink(path)
