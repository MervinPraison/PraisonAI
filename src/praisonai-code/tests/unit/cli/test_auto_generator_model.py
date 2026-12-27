"""`praisonai --auto/--init "<topic>" --model X` generates the YAML with X.

The --model flag is written into ``PraisonAI.config_list``, and the agents run
with it, but the AutoGenerator that writes the YAML was built without a
config_list, so it fell back to the default model from the environment. A user
with only a non-default provider key (e.g. ``--model anthropic/...``) got an
auth error before any agent ran.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from praisonai_code.cli.legacy import praison_ai as legacy


def _args(**overrides):
    base = {
        "command": None,
        "framework": None,
        "model": "anthropic/claude-haiku-4-5",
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
    instance.config_list = [
        {"model": "gpt-4o-mini", "base_url": None, "api_key": "k", "api_type": "openai"}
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

    config_list = kwargs.get("config_list")
    assert config_list, "AutoGenerator was built without the CLI config_list"
    assert config_list[0]["model"] == "anthropic/claude-haiku-4-5"
    assert config_list[0]["api_key"] == "k"
    # AutoGenerator builds its own default without api_type; keep it that way.
    assert "api_type" not in config_list[0]


def test_auto_without_model_keeps_resolved_endpoint():
    kwargs = _run(_instance(), _args(model=None, auto=["write", "a", "poem"]))

    assert kwargs["config_list"][0]["model"] == "gpt-4o-mini"
