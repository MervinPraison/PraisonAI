"""One fixed default model per provider, and `run --dry-run` names the model that `run` sends."""

import json
from itertools import permutations

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.configuration import model_resolver
from praisonai_code.llm.catalogue import PROVIDER_ENV_CATALOGUE, ModelCatalogue, ModelInfo
from praisonai_code.llm.env import default_model_for_available_provider

PROVIDERS = sorted(PROVIDER_ENV_CATALOGUE)


@pytest.fixture
def clean(monkeypatch, tmp_path):
    from praisonaiagents import Agent

    for env_vars, _model, _prefix in PROVIDER_ENV_CATALOGUE.values():
        for name in env_vars:
            monkeypatch.delenv(name, raising=False)
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME", "PRAISONAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_AUTH_CONTENT", "{}")
    monkeypatch.setattr(Agent, "_default_model_checked", False)
    monkeypatch.chdir(tmp_path)
    return monkeypatch


@pytest.mark.parametrize("provider", PROVIDERS)
def test_default_is_the_fixed_model_of_the_provider(clean, provider):
    clean.setattr(ModelCatalogue, "rank_models", lambda *a, **k: pytest.fail("ranked"))
    env_vars, model, _prefix = PROVIDER_ENV_CATALOGUE[provider]
    clean.setenv(env_vars[0], "test-key")
    assert default_model_for_available_provider() == model


def test_ranking_does_not_depend_on_the_order_of_the_catalogue():
    names = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-4-6", "claude-opus-latest")
    best = set()
    for order in permutations(names):
        catalogue = ModelCatalogue()
        catalogue._models = [
            ModelInfo(id=name, provider="anthropic", max_context=200000, supports_tools=True)
            for name in order
        ]
        best.add(tuple(model.id for model in catalogue.rank_models("anthropic")))
    assert best == {("claude-sonnet-5-5", "claude-opus-5-5", "claude-opus-4-6", "claude-opus-latest")}


@pytest.mark.parametrize("provider", [p for p in PROVIDERS if p != "ollama"])
def test_dry_run_names_the_model_that_run_sends(clean, provider):
    from praisonaiagents import Agent

    clean.setenv(PROVIDER_ENV_CATALOGUE[provider][0][0], "test-key")
    model_resolver.set_recent_model("gpt-chosen-in-chat")
    sent = []
    clean.setattr(run_cmd, "_run_prompt", lambda *a, **k: sent.append(k["model"]))

    preview = CliRunner().invoke(run_cmd.app, ["--dry-run", "-o", "json", "hi"])
    CliRunner().invoke(run_cmd.app, ["hi"])

    assert [model or Agent._resolve_default_model() for model in sent] == [
        json.loads(preview.stdout)["model"]["value"]
    ]


def test_openai_default_is_left_to_the_agent(clean):
    """A model that is passed on takes another route than the SDK's own default."""
    clean.setenv("OPENAI_API_KEY", "test-key")
    sent = []
    clean.setattr(run_cmd, "_run_prompt", lambda *a, **k: sent.append(k["model"]))
    CliRunner().invoke(run_cmd.app, ["hi"])
    assert sent == [None]
