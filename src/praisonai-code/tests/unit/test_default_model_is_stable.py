"""One fixed default model per provider, and `run --dry-run` names the model that `run` sends."""

import json
import os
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
    # An earlier test may have read the environment into the shared configuration.
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    monkeypatch.setattr("praisonai_code.llm.credentials._refused_vars", set())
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


@pytest.mark.parametrize("provider", ["openrouter", "anthropic", "google"])
def test_dry_run_counts_a_key_saved_by_auth_login(clean, provider):
    from praisonai_code.llm import local_detect

    clean.setattr(local_detect, "detect_local_model", lambda *a, **k: pytest.fail("probed"))
    clean.setenv("PRAISONAI_AUTH_CONTENT", json.dumps({provider: {"api_key": "saved-key"}}))
    variables = PROVIDER_ENV_CATALOGUE[provider][0]
    sent = []
    clean.setattr(run_cmd, "_run_prompt", lambda *a, **k: sent.append(k["model"]))

    preview = json.loads(CliRunner().invoke(run_cmd.app, ["--dry-run", "-o", "json", "hi"]).stdout)["model"]
    assert not any(os.environ.get(name) for name in variables)
    CliRunner().invoke(run_cmd.app, ["hi"])
    for name in variables:  # exported by the run
        clean.delenv(name, raising=False)

    assert [preview["value"]] == sent == [PROVIDER_ENV_CATALOGUE[provider][1]]
    assert preview["source"].removeprefix("provider:") in variables


@pytest.mark.parametrize("renewable", [False, True])
def test_an_expired_login_does_not_hide_a_key_that_works(clean, renewable):
    from praisonai_code.cli.configuration.credentials import CredentialStore

    clean.setattr(CredentialStore, "_refresh_oauth_token", lambda self, credential: None)
    login = {"auth_method": "oauth", "api_key": "old", "access_token": "old", "expires_at": 1}
    if renewable:  # only the run finds out that the server refuses
        login.update(refresh_token="r", token_url="https://auth.invalid/token")
    clean.setenv("PRAISONAI_AUTH_CONTENT", json.dumps({"anthropic": login}))
    clean.setenv("GEMINI_API_KEY", "test-key")
    sent = []
    clean.setattr(run_cmd, "_run_prompt", lambda *a, **k: sent.append(k["model"]))
    CliRunner().invoke(run_cmd.app, ["hi"])
    assert sent == [PROVIDER_ENV_CATALOGUE["gemini"][1]]


@pytest.mark.parametrize("installed, chosen", [
    (["nomic-embed-text:latest", "qwen3:8b"], "ollama/qwen3:8b"),
    (["qwen3:8b", "llama3.2:latest"], "ollama/llama3.2:latest"),
    (["mxbai-embed-large"], "ollama/mxbai-embed-large"),
])
def test_a_local_model_that_can_chat_is_chosen(clean, installed, chosen):
    from praisonai_code.llm import local_detect

    clean.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    clean.setattr(local_detect, "_get_json", lambda url: {"models": [{"name": name} for name in installed]})
    assert local_detect.detect_local_model(use_cache=False).model == chosen
