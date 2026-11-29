"""The CLI opt-in reaches the same LLM setting as Python and YAML."""

import sys

import pytest

from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
from praisonai.cli.main import PraisonAI


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("explicit_model", [False, True])
def test_cli_conversation_setting_reaches_llm(
    monkeypatch, tmp_path, enabled, explicit_model
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    argv = ["praisonai", "Say hello", "--no-tools", "--no-rules"]
    if explicit_model:
        argv += ["--llm", "gpt-4o-mini"]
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
        assert captured["llm"]["model"] == "gpt-4o-mini"
        assert agent.llm_instance.server_side_conversation is True
    elif explicit_model:
        assert "server_side_conversation" not in captured["llm"]
        assert agent.llm_instance.server_side_conversation is False
    else:
        assert "llm" not in captured
