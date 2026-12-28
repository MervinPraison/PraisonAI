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


def _run(instance, args, *, preflight=None, expect_setup=False):
    auto_cls = MagicMock()
    auto_cls.return_value.generate.return_value = "agents.yaml"
    agents_cls = MagicMock()
    agents_cls.return_value.__enter__.return_value.generate_crew_and_kickoff.return_value = "ok"
    with patch.object(instance, "parse_args", return_value=(args, [])), patch.object(legacy, "_load_env_once"), patch.object(instance, "read_stdin_if_available", return_value=None), patch.object(
        instance, "read_file_if_provided", return_value=None
    ), patch(
        "praisonai_code.cli.main._provider_preflight_message", return_value=None, side_effect=preflight
    ), patch(
        "praisonai_code.llm.config.build_config_list", return_value=[{**FRESH, "model": CLI_MODEL}]
    ) as build_config_list, patch.object(legacy, "_get_auto_generator", return_value=auto_cls), patch.object(
        legacy, "_get_agents_generator", return_value=agents_cls
    ), patch("builtins.print"):
        result = instance.main()
    if expect_setup:
        auto_cls.assert_not_called()
        build_config_list.assert_not_called()
        return result
    auto_cls.assert_called_once()
    if args.model:
        build_config_list.assert_called_once_with(include_api_type=False, model_override=args.model)
    else:
        build_config_list.assert_not_called()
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


@pytest.mark.parametrize("stored", [False, True])
def test_model_override_resolves_matching_provider_endpoint(monkeypatch, tmp_path, stored):
    from praisonai_code.llm import credentials, env

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    for name in (*env._MODEL_VARS, *env._BASE_URL_VARS, "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MODEL_NAME", "gpt-5.5")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-example")
    provider_base = "https://api.anthropic.com/v1"
    if stored:
        provider_base = "https://anthropic.example.invalid/v1"
        credential = {"model": "anthropic/saved-model", "api_key": "anthropic-example", "base_url": provider_base}
        monkeypatch.setattr(credentials, "_credential_lookup", lambda name: credential if name == "anthropic" else None)
    else:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-example")
        monkeypatch.setattr(credentials, "_credential_lookup", lambda name: None)
    monkeypatch.setattr(credentials, "_other_server_keys", set())

    instance = _instance()
    instance.args = _args()
    assert instance._auto_generator_config_list() == [
        {"model": CLI_MODEL, "base_url": provider_base, "api_key": "anthropic-example"}
    ]


@pytest.mark.parametrize("configured", [False, True])
def test_init_preflight_checks_the_selected_provider(monkeypatch, tmp_path, configured):
    from praisonai_code.cli.main import _provider_preflight_message
    from praisonai_code.llm import credentials
    from praisonaiagents.config import project_env

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("MODEL_NAME", "gpt-5.5")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY" if configured else "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(credentials, "inject_credentials_into_env", lambda: False)
    monkeypatch.setattr(credentials, "CredentialStore", lambda: SimpleNamespace(list_providers=list))
    monkeypatch.setattr(project_env, "load_env_beside_litellm", lambda: None)

    result = _run(
        _instance(), _args(init=["write", "a", "poem"]),
        preflight=_provider_preflight_message, expect_setup=not configured,
    )

    if configured:
        assert result["config_list"][0]["model"] == CLI_MODEL
    else:
        assert "No LLM provider is configured" in result
