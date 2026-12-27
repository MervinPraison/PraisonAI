"""`praisonai --model X --auto/--init "<topic>"` generates the YAML with X.

The --model flag is written into ``PraisonAI.config_list``, and the agents run
with it, but the AutoGenerator that writes the YAML was built without a
config_list, so it fell back to the default model from the environment.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from praisonai_code.cli.legacy import praison_ai as legacy

CLI_MODEL = "anthropic/claude-haiku-4-5"
FRESH = {"model": "gpt-5.5", "base_url": "https://example.invalid/v1", "api_key": "fresh"}


def _args(**overrides):
    base = {
        "command": None,
        "framework": None,
        "model": CLI_MODEL,
        "prompt_flag": None,
        "file": None,
        "direct_prompt": None,
        "deploy": False,
        "auto": False,
        "init": False,
        "ui": None,
        "merge": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _instance():
    instance = legacy.PraisonAI.__new__(legacy.PraisonAI)
    instance.agent_file = "agents.yaml"
    # Snapshot taken before .env was loaded; generation must not reuse it.
    instance.config_list = [
        {"model": "stale", "base_url": None, "api_key": "stale", "api_type": "openai"}
    ]
    instance.framework = None
    instance.auto = False
    instance.init = False
    instance.topic = ""
    return instance


def _run(instance, args):
    auto_cls = MagicMock()
    auto_cls.return_value.generate.return_value = "agents.yaml"
    agents_cls = MagicMock()
    agents_cls.return_value.__enter__.return_value.generate_crew_and_kickoff.return_value = "ok"
    with patch.object(instance, "parse_args", return_value=(args, [])), patch(
        "praisonai_code.cli.legacy.env_security._load_env_once"
    ), patch.object(instance, "read_stdin_if_available", return_value=None), patch.object(
        instance, "read_file_if_provided", return_value=None
    ), patch(
        "praisonai_code.cli.main._provider_preflight_message", return_value=None
    ), patch(
        "praisonai_code.llm.config.build_config_list", side_effect=lambda **kw: [dict(FRESH)]
    ), patch.object(legacy, "_get_auto_generator", return_value=auto_cls), patch.object(
        legacy, "_get_agents_generator", return_value=agents_cls
    ), patch("builtins.print"):
        instance.main()
    auto_cls.assert_called_once()
    return auto_cls.call_args.kwargs


@pytest.mark.parametrize(
    "flags", [{"auto": ["write", "a", "poem"]}, {"init": ["write", "a", "poem"]}]
)
def test_auto_and_init_generate_with_cli_model(flags):
    kwargs = _run(_instance(), _args(**flags))

    assert kwargs.get("config_list") == [
        {"model": CLI_MODEL, "base_url": FRESH["base_url"], "api_key": "fresh"}
    ]


def test_auto_without_model_keeps_generator_default():
    kwargs = _run(_instance(), _args(model=None, auto=["write", "a", "poem"]))

    assert kwargs.get("config_list") is None


def test_model_before_auto_is_parsed():
    # The legacy parser lives in the optional praisonai wrapper.
    pytest.importorskip("praisonai")
    from praisonai.cli.legacy.dispatch import argparse_builder as builder

    argv = ["praisonai", "--model", CLI_MODEL, "--auto", "write", "a", "poem"]
    with patch("sys.argv", argv):
        args, _, _ = builder.build_argument_parser(False)

    assert args.model == CLI_MODEL
    assert args.auto == ["write", "a", "poem"]
