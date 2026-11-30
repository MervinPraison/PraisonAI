"""The CLI opt-in reaches the same LLM setting as Python and YAML."""

import sys
from types import SimpleNamespace

import pytest

from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
from praisonai.cli.main import PraisonAI


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "model_source", ["default", "explicit", "router", "handoff", "external_manager"]
)
def test_cli_conversation_setting_reaches_llm(
    monkeypatch, tmp_path, enabled, model_source
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    argv = ["praisonai", "Say hello", "--no-tools", "--no-rules"]
    if model_source != "default":
        argv += ["--llm", "gpt-4o-mini"]
    if model_source == "router":
        argv.append("--router")
        monkeypatch.setattr(
            "praisonai.cli.features.router.RouterHandler.select_model",
            lambda *args: "gpt-4o",
        )
    elif model_source == "handoff":
        argv += ["--handoff", "researcher,writer"]
    elif model_source == "external_manager":
        argv += ["--external-agent", "codex"]
        monkeypatch.setattr(
            "praisonai.cli.features.external_agents.ExternalAgentsHandler.get_integration",
            lambda *args, **kwargs: SimpleNamespace(
                is_available=True,
                cli_command="codex",
                as_tool=lambda: lambda: "tool result",
            ),
        )
    if enabled:
        argv.append("--server-side-conversation")
    monkeypatch.setattr(sys, "argv", argv)
    args, unknown, _ = build_argument_parser(in_test_env=False)
    assert unknown == []
    assert args.server_side_conversation is enabled

    cli = PraisonAI()
    cli.args = args
    cli.config_list = [{"model": "gpt-4o-mini"}]
    monkeypatch.setattr(cli, "_rewrite_query_if_enabled", lambda prompt: prompt)
    monkeypatch.setattr(cli, "_expand_prompt_if_enabled", lambda prompt: prompt)

    from praisonaiagents import Agent

    captured = {}

    class Captured(BaseException):
        pass

    def capture_agent(**config):
        captured.update(config)
        raise Captured

    monkeypatch.setattr("praisonaiagents.Agent", capture_agent)
    with pytest.raises(Captured):
        cli.handle_direct_prompt("Say hello")

    agent = Agent(**captured)
    if enabled:
        expected_model = "gpt-4o" if model_source == "router" else "gpt-4o-mini"
        assert captured["llm"]["model"] == expected_model
        assert agent.llm_instance.server_side_conversation is True
    elif model_source in ("explicit", "handoff", "external_manager"):
        assert "server_side_conversation" not in captured["llm"]
        assert agent.llm_instance.server_side_conversation is False
    elif model_source == "router":
        assert captured["llm"] == "gpt-4o"
    else:
        assert "llm" not in captured


def test_conversation_flag_leaves_default_image_model_selection_intact(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "praisonai",
            "Draw a flower",
            "--no-tools",
            "--no-rules",
            "--image-generate",
            "--server-side-conversation",
        ],
    )
    args, unknown, _ = build_argument_parser(in_test_env=False)
    assert unknown == []
    cli = PraisonAI()
    cli.args = args

    def generate(self, *, prompt, llm):
        assert prompt == "Draw a flower"
        assert llm is None
        return {"data": []}

    monkeypatch.setattr(
        "praisonai.cli.features.image.ImageGenerateHandler.execute", generate
    )
    assert cli.handle_direct_prompt("Draw a flower") == {"data": []}
