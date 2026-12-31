"""The SDK path of ClaudeCodeIntegration must use the model it was given."""

import asyncio
import types

import pytest

import praisonai.integrations.claude_code as cc_mod
from praisonai.integrations.claude_code import ClaudeCodeIntegration


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _sdk_options(monkeypatch, tmp_path, **kwargs):
    captured = {}

    class SpyClaudeAgentOptions:
        def __init__(self, **options):
            self.model = None
            self.allowed_tools = []
            self.disallowed_tools = []
            self.permission_mode = None
            for key, value in options.items():
                setattr(self, key, value)

    async def spy_claude_query(prompt, options):
        captured["options"] = dict(vars(options))
        yield types.SimpleNamespace(content=[types.SimpleNamespace(text="ok")])

    monkeypatch.setattr(cc_mod, "CLAUDE_SDK_AVAILABLE", True)
    monkeypatch.setattr(
        cc_mod, "ClaudeAgentOptions", SpyClaudeAgentOptions, raising=False
    )
    monkeypatch.setattr(cc_mod, "claude_query", spy_claude_query, raising=False)

    integration = ClaudeCodeIntegration(workspace=str(tmp_path), use_sdk=True, **kwargs)
    assert asyncio.run(integration.execute("inspect repository")) == "ok"
    return integration, captured["options"]


def test_sdk_path_uses_configured_model(monkeypatch, tmp_path):
    integration, options = _sdk_options(monkeypatch, tmp_path, model="opus")

    cmd = integration._build_command("inspect repository")
    assert cmd[cmd.index("--model") + 1] == "opus"
    assert options["model"] == "opus"


def test_sdk_path_without_model_keeps_sdk_default(monkeypatch, tmp_path):
    _, options = _sdk_options(monkeypatch, tmp_path)

    assert options["model"] is None
