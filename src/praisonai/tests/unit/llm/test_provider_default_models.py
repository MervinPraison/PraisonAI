"""The SDK and the command line have the same default models, and none that its provider has ended."""

import json
import sys

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.models import app as models_app
from praisonai_code.llm import env as env_module
from praisonai_code.llm.catalogue import (
    FALLBACK_MODELS,
    PROVIDER_ENV_CATALOGUE,
    ModelCatalogue,
    provider_for_model,
)
from praisonaiagents import Agent
from praisonaiagents.llm.model_capabilities import supports_function_calling
from praisonaiagents.llm.model_router import ModelRouter

# Ended by their providers. Cohere is the exception: it closed command-r to new
# customers on September 15, 2025, and still serves it to the others.
OUTDATED = {
    "groq/llama-3.3-70b-versatile",
    "groq/mixtral-8x7b-32768",
    "cohere/command-r",
    "deepseek/deepseek-chat",
    "deepseek/deepseek-reasoner",
    "xai/grok-2-latest",
    "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "fireworks_ai/accounts/fireworks/models/llama-v3p3-70b-instruct",
}
OUTDATED_OR_BARE = OUTDATED | {name.split("/", 1)[1] for name in OUTDATED}
CLI_DEFAULTS = {
    key: model
    for keys, model, _prefix in PROVIDER_ENV_CATALOGUE.values()
    for key in keys
}


def test_the_sdk_and_the_command_line_share_their_defaults():
    sdk = dict(Agent._PROVIDER_DEFAULT_MODELS)
    assert sdk == {key: CLI_DEFAULTS[key] for key in sdk}


def test_the_list_used_without_the_catalogue_says_the_same(monkeypatch):
    monkeypatch.setitem(sys.modules, "praisonai_code.llm.catalogue", None)
    literal = dict(env_module._build_provider_defaults())
    assert "GROQ_API_KEY" in literal and "MISTRAL_API_KEY" not in literal
    assert literal == {key: CLI_DEFAULTS[key] for key in literal}


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV_CATALOGUE))
def test_no_default_is_outdated_and_each_maps_back_to_its_provider(provider):
    model = PROVIDER_ENV_CATALOGUE[provider][1]
    assert model not in OUTDATED
    assert provider_for_model(model) == provider


@pytest.mark.parametrize("provider", ["groq", "cohere", "deepseek", "xai", "together", "fireworks", "mistral"])
def test_the_default_can_call_tools(provider):
    litellm = pytest.importorskip("litellm")
    model = PROVIDER_ENV_CATALOGUE[provider][1]
    if not {model, model.split("/", 1)[1]} & set(litellm.model_cost):
        pytest.skip(f"this LiteLLM does not know {model} yet")
    assert supports_function_calling(model)


def test_a_groq_key_gives_a_whole_groq_model_name_without_litellm(monkeypatch):
    monkeypatch.setattr(ModelCatalogue, "_get_models", lambda self: FALLBACK_MODELS)
    for key in CLI_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    model = env_module.default_model_for_available_provider()
    assert model == "groq/openai/gpt-oss-120b"
    assert ModelCatalogue().describe_model(model)["provider"] == "groq"


def test_the_groq_models_known_without_litellm_are_current():
    listed = {m.id for m in FALLBACK_MODELS if m.provider == "groq"}
    assert not listed & OUTDATED_OR_BARE
    assert {provider_for_model(name) for name in listed} == {"groq"}


def test_models_list_without_the_catalogue_names_current_groq_models(monkeypatch):
    monkeypatch.setitem(sys.modules, "praisonai_code.llm.catalogue", None)
    result = CliRunner().invoke(models_app, ["list", "--json", "--provider", "groq"])
    assert result.exit_code == 0, result.output
    listed = {model["id"] for model in json.loads(result.output)}
    assert "groq/openai/gpt-oss-120b" in listed
    assert not listed & OUTDATED_OR_BARE


def test_the_router_picks_no_outdated_model():
    names = {profile.name for profile in ModelRouter.DEFAULT_MODELS}
    assert not names & OUTDATED_OR_BARE
    assert ModelRouter().select_model("Refactor this code") == "deepseek/deepseek-flash"
