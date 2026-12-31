"""``--max-tokens`` reaches the Agent without ``--model``, and with ``--router``."""

import sys

import pytest
from typer.testing import CliRunner

from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
from praisonai.cli.main import PraisonAI


@pytest.fixture
def created(monkeypatch, tmp_path):
    """The keyword arguments of every Agent that a command wants to create."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    for name in ("OPENAI_MODEL_NAME", "MODEL_NAME", "PRAISONAI_MODEL"):
        monkeypatch.delenv(name, raising=False)

    import praisonaiagents

    calls = []

    class CapturingAgent(praisonaiagents.Agent):
        def __init__(self, **config):
            calls.append(config)
            raise SystemExit(7)

        @classmethod
        def _get_default_model(cls):
            return "gpt-6-luna"

    monkeypatch.setattr("praisonaiagents.Agent", CapturingAgent)
    return calls


@pytest.fixture
def prompt(created, monkeypatch):
    """``praisonai "Say hello" <options>``, the older command line."""
    monkeypatch.setattr("praisonai.cli.features.router.RouterHandler.select_model", lambda *args: "gpt-4o-mini")

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["praisonai", "Say hello", "--no-tools", "--no-rules", *options])
        args, unknown, _ = build_argument_parser(in_test_env=False)
        assert unknown == []
        cli = PraisonAI()
        cli.args = args
        cli.config_list = [{"model": "gpt-6-luna"}]
        monkeypatch.setattr(cli, "_rewrite_query_if_enabled", lambda prompt: prompt)
        monkeypatch.setattr(cli, "_expand_prompt_if_enabled", lambda prompt: prompt)
        with pytest.raises(SystemExit):
            cli.handle_direct_prompt("Say hello")
        return created[-1].get("llm")
    return run


@pytest.mark.parametrize("options, llm", [
    (["--max-tokens", "77"], {"model": "gpt-6-luna", "max_tokens": 77}),
    (["--max-tokens", "77", "--router"], {"model": "gpt-4o-mini", "max_tokens": 77}),
    (["--max-tokens", "77", "--router", "--llm", "gpt-4o"], {"model": "gpt-4o-mini", "max_tokens": 77}),
    (["--router"], "gpt-4o-mini"),
    (["--temperature", "0.2", "--router"], {"model": "gpt-4o-mini", "temperature": 0.2}),
    (["--temperature", "0.2", "--max-tokens", "77", "--router"],
     {"model": "gpt-4o-mini", "max_tokens": 77, "temperature": 0.2}),
    (["--router", "--llm", "gpt-4o"], "gpt-4o-mini"),
    ([], None),
])
def test_prompt(prompt, options, llm):
    assert prompt(*options) == llm


def test_router_lowers_a_limit_that_the_chosen_model_does_not_allow(prompt, monkeypatch):
    monkeypatch.setattr("praisonaiagents.llm.model_capabilities.max_output_tokens", lambda model: 50)
    assert prompt("--max-tokens", "77", "--router") == {"model": "gpt-4o-mini", "max_tokens": 50}


@pytest.mark.parametrize("output", [[], ["--output", "actions"]])
@pytest.mark.parametrize("options, llm", [
    (["--max-tokens", "77"], {"model": "gpt-6-luna", "max_tokens": 77}),
    ([], None),
])
def test_run_command(created, monkeypatch, output, options, llm):
    from praisonai_code.cli.app import app

    monkeypatch.setattr("praisonai_code.llm.credentials.ensure_configured_or_onboard",
                        lambda **kwargs: None)
    CliRunner().invoke(app, ["run", *output, *options, "Say hello"])
    assert created[-1].get("llm") == llm
