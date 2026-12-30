"""Options of ``praisonai "<prompt>"`` reach the Agent, or say that they do nothing."""

import sys

import pytest

from praisonai.cli.legacy.dispatch.argparse_builder import build_argument_parser
from praisonai.cli.main import PraisonAI


@pytest.fixture
def agent_config(monkeypatch, tmp_path):
    """Return a function: command line in, keyword arguments of Agent out."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    import praisonaiagents

    class Captured(BaseException):
        pass

    class CapturingAgent(praisonaiagents.Agent):
        def __init__(self, **config):
            raise Captured(config)

        @classmethod
        def _get_default_model(cls):
            return "gpt-6-luna"

    monkeypatch.setattr("praisonaiagents.Agent", CapturingAgent)

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["praisonai", "Say hello", "--no-tools", "--no-rules", *options])
        args, unknown, _ = build_argument_parser(in_test_env=False)
        assert unknown == []
        cli = PraisonAI()
        cli.args = args
        cli.config_list = [{"model": "gpt-6-luna"}]
        monkeypatch.setattr(cli, "_rewrite_query_if_enabled", lambda prompt: prompt)
        monkeypatch.setattr(cli, "_expand_prompt_if_enabled", lambda prompt: prompt)
        with pytest.raises(Captured) as caught:
            cli.handle_direct_prompt("Say hello")
        return caught.value.args[0]

    return run


CLAUDE = ("--llm", "anthropic/claude-sonnet-4-5")


@pytest.mark.parametrize("options, search, fetch", [
    (("--web",), True, False),
    (("--web-search",), True, False),
    (("--web-fetch", *CLAUDE), False, True),
    (("--web", "--web-fetch", *CLAUDE), True, True),
])
def test_web_options_reach_the_agent(agent_config, capsys, options, search, fetch):
    web = agent_config(*options)["web"]
    assert (web.search, web.fetch) == (search, fetch)
    assert "Warning" not in capsys.readouterr().err


@pytest.mark.parametrize("options, has_web", [(("--web-fetch",), False), (("--web-fetch", "--web"), True)])
def test_web_fetch_without_claude_is_off_with_a_warning(agent_config, capsys, options, has_web):
    config = agent_config(*options)
    assert ("web" in config) is has_web
    if has_web:
        assert config["web"].fetch is False
    assert "--web-fetch needs a Claude model" in capsys.readouterr().err


def test_web_fetch_looks_at_the_model_of_the_router(agent_config, monkeypatch):
    monkeypatch.setattr("praisonai.cli.features.router.RouterHandler.select_model",
                        lambda *args: "gpt-4o")
    assert "web" not in agent_config("--web-fetch", "--router", *CLAUDE)


def test_no_web_option_leaves_web_out(agent_config):
    config = agent_config()
    assert "web" not in config and "execution" not in config and "llm" not in config


def test_temperature_and_rate_limits_reach_the_agent(agent_config):
    config = agent_config("--temperature", "0", "--rpm", "30", "--tpm", "5000")
    assert config["llm"]["model"] == "gpt-6-luna"
    assert config["llm"]["temperature"] == 0
    limiter = config["execution"].rate_limiter
    assert (limiter.requests_per_minute, limiter.tokens_per_minute) == (30, 5000)


def test_rate_limit_must_be_positive(monkeypatch, agent_config, capsys):
    with pytest.raises(SystemExit) as stopped:
        agent_config("--rpm", "0")
    assert stopped.value.code == 2
    assert "--rpm and --tpm must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("argv, named", [
    (["Say hello", "--research"], ["--research"]),
    (["Say hello", "--ollama-model", "mistral", "--ollama-host", "http://h"], ["--ollama-model", "--ollama-host"]),
    (["Say hello", "--llm-provider", "openai", "--configurable-model"], ["--llm-provider", "--configurable-model"]),
    (["Say hello", "--planning", "--auto-approve-plan"], ["--auto-approve-plan"]),
    (["agents.yaml", "--temperature", "0", "--rpm", "5", "--tpm", "5"], ["--temperature", "--rpm", "--tpm"]),
    (["Say hello", "--temperature", "0", "--rpm", "5"], []),
    (["agents.yaml", "--web", "--planning"], []),
])
def test_options_without_effect_are_named_on_stderr(monkeypatch, capsys, argv, named):
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    build_argument_parser(in_test_env=False)
    out, err = capsys.readouterr()
    assert out == ""
    lines = [line for line in err.splitlines() if "has no effect here" in line]
    assert len(lines) == len(named)
    for option in named:
        assert any(f"{option} has" in line for line in lines)
