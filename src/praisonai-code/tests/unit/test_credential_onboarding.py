"""Tests for issue #3014 — catalogue-driven credential onboarding.

Onboarding must:

1. Drive provider selection from ``ModelCatalogue`` (not a hardcoded five) in
   both ``praisonai setup`` and ``praisonai auth login``, with a "custom"
   escape hatch.
2. Show a one-line "Get your key: <url>" hint for well-known providers before
   prompting for a masked key.
3. Fold active provider environment-variable keys (redacted, marked
   env-sourced) into ``auth list``/``auth status``.
"""

import os

import pytest

from praisonai_code.cli.features.setup.handler import SetupHandler
from praisonai_code.llm.catalogue import (
    ModelCatalogue,
    PROVIDER_ENV_CATALOGUE,
    PROVIDER_KEY_URLS,
    key_url_for_provider,
)
from praisonai_code.cli.commands import auth as auth_cmd
from praisonai_code.cli.configuration import model_resolver
from praisonai_code.llm import env as llm_env


_PROVIDER_KEY_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "COHERE_API_KEY",
    "OPENROUTER_API_KEY",
    "MISTRAL_API_KEY",
    "DEEPSEEK_API_KEY",
    "XAI_API_KEY",
    "TOGETHER_API_KEY",
    "PERPLEXITYAI_API_KEY",
)


@pytest.fixture
def clean_env(monkeypatch):
    # Clear every credential env-var declared in the catalogue (plus the legacy
    # literals and model overrides) so per-provider detection tests are
    # hermetic regardless of the host environment.
    catalogue_vars = tuple(
        var
        for env_vars, _model, _prefix in PROVIDER_ENV_CATALOGUE.values()
        for var in env_vars
    )
    for var in set(
        _PROVIDER_KEY_VARS + catalogue_vars + ("MODEL_NAME", "OPENAI_MODEL_NAME")
    ):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


# --- Catalogue provider enumeration + key URLs -----------------------------


def test_catalogue_lists_providers_beyond_the_hardcoded_five():
    providers = ModelCatalogue().list_providers()
    # Must include catalogue providers outside the old five.
    assert "groq" in providers
    assert "openai" in providers
    # Sorted + de-duplicated.
    assert providers == sorted(providers)
    assert len(providers) == len(set(providers))


def test_key_url_for_known_and_unknown_provider():
    assert key_url_for_provider("openai") == PROVIDER_KEY_URLS["openai"]
    assert key_url_for_provider("OpenAI") == PROVIDER_KEY_URLS["openai"]
    assert key_url_for_provider("groq") is not None
    assert key_url_for_provider("no-such-provider") is None
    assert key_url_for_provider("") is None


# --- Setup handler catalogue-driven picker ---------------------------------


def test_catalogue_provider_choices_includes_more_than_five_and_custom_last():
    menu = SetupHandler()._catalogue_provider_choices()
    # More than the old hardcoded five.
    assert len(menu) > 5
    pids = [entry[0] for entry in menu.values()]
    # OpenAI first, custom escape hatch last.
    assert pids[0] == "openai"
    assert pids[-1] == "custom"
    # A non-menu provider (e.g. groq) is now selectable.
    assert "groq" in pids
    # Every entry is (provider_id, env_key, default_model, name).
    for value in menu.values():
        assert len(value) == 4


def test_provider_setup_info_derives_env_key_for_catalogue_only_provider():
    defaults = SetupHandler()._provider_defaults()
    env_key, default_model, name = SetupHandler()._provider_setup_info(
        "mistral", defaults
    )
    assert env_key == "MISTRAL_API_KEY"
    assert name == "Mistral"


def test_provider_setup_info_env_key_matches_auth_for_perplexity():
    # setup must write the SAME env-var name auth (and the runtime) reads back.
    defaults = SetupHandler()._provider_defaults()
    env_key, _default_model, _name = SetupHandler()._provider_setup_info(
        "perplexity", defaults
    )
    assert env_key == "PERPLEXITYAI_API_KEY"
    assert env_key in auth_cmd._PROVIDER_ENV_KEYS["perplexity"]


def test_provider_setup_info_derives_default_model_for_catalogue_provider():
    # Catalogue providers that have models get a non-interactive default so
    # `praisonai setup --non-interactive --provider groq` no longer fails.
    defaults = SetupHandler()._provider_defaults()
    _env_key, default_model, _name = SetupHandler()._provider_setup_info(
        "groq", defaults
    )
    assert default_model is not None


def test_provider_menu_backcompat_shape_preserved():
    # Existing five-item numeric menu contract is unchanged.
    menu = SetupHandler()._provider_menu()
    assert set(menu) == {"1", "2", "3", "4", "5"}
    assert menu["1"][0] == "openai"
    assert menu["5"][0] == "custom"


def test_setup_key_url_hint_printed_for_known_provider():
    messages = []

    class _Out:
        class console:
            @staticmethod
            def print(*a, **k):
                messages.append(" ".join(str(x) for x in a))

    SetupHandler()._print_key_url_hint("openai", _Out())
    assert any("Get your key" in m and "openai" in m for m in messages)


def test_setup_key_url_hint_silent_for_unknown_provider():
    messages = []

    class _Out:
        class console:
            @staticmethod
            def print(*a, **k):
                messages.append(" ".join(str(x) for x in a))

    SetupHandler()._print_key_url_hint("totally-unknown", _Out())
    assert messages == []


# --- auth env-var visibility helpers ---------------------------------------


def test_env_credentials_reports_present_env_keys(clean_env):
    clean_env.setenv("GROQ_API_KEY", "gsk_" + "x" * 24)
    creds = auth_cmd._env_credentials()
    assert "groq" in creds
    env_var, value = creds["groq"]
    assert env_var == "GROQ_API_KEY"
    assert value.startswith("gsk_")


def test_env_credentials_empty_without_keys(clean_env):
    assert auth_cmd._env_credentials() == {}


def test_auth_key_url_hint_uses_print_info():
    calls = []

    class _Out:
        def print_info(self, msg):
            calls.append(msg)

    auth_cmd._print_key_url_hint("anthropic", _Out())
    assert calls
    assert "Get your key" in calls[0]


# --- issue #4097: no provider->env-var drift across consumers ---------------


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV_CATALOGUE))
def test_auth_env_keys_derived_from_catalogue(provider):
    # `auth list`/`status` must know every catalogued provider, retaining ALL
    # of its credential env-var aliases (not just the canonical first) — no
    # separate hand-maintained map.
    env_vars = PROVIDER_ENV_CATALOGUE[provider][0]
    assert auth_cmd._PROVIDER_ENV_KEYS[provider] == tuple(env_vars)


@pytest.mark.parametrize(
    "provider",
    sorted(p for p, (env_vars, *_r) in PROVIDER_ENV_CATALOGUE.items() if len(env_vars) > 1),
)
def test_auth_surfaces_every_credential_alias(clean_env, provider):
    # A provider with multiple credential spellings (e.g. Together's
    # TOGETHERAI_API_KEY, Fireworks' FIREWORKS_AI_API_KEY) must be recognised by
    # `auth list`/`status` when the user set ANY alias — not only the canonical
    # first — so the auth surface never disagrees with runtime detection.
    for alias in PROVIDER_ENV_CATALOGUE[provider][0]:
        for var in PROVIDER_ENV_CATALOGUE[provider][0]:
            clean_env.delenv(var, raising=False)
        clean_env.setenv(alias, "test-key-value")
        creds = auth_cmd._env_credentials()
        assert provider in creds
        assert creds[provider][0] == alias
        assert auth_cmd._active_env_var(provider) == alias


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV_CATALOGUE))
def test_provider_for_model_resolves_every_catalogue_provider(clean_env, provider):
    # The transparency "using {model} because {provider} is present" line must
    # infer a credential env-var for every catalogued provider's default model,
    # including the newer ones (openrouter/mistral/deepseek/xai/…) the old
    # hardcoded if-ladder returned None for.
    default_model = PROVIDER_ENV_CATALOGUE[provider][1]
    env_var = model_resolver._provider_for_model(default_model)
    assert env_var in PROVIDER_ENV_CATALOGUE[provider][0]


@pytest.mark.parametrize("provider", sorted(PROVIDER_ENV_CATALOGUE))
def test_env_default_detected_for_every_catalogue_provider(clean_env, provider):
    # First-run key auto-detection (env.py) must recognise a key for every
    # catalogued provider and return a model that routes back to *that same
    # provider*. Since #5408 the chosen id is the capability-ranked
    # best-available model rather than the fixed representative, so the
    # guarantee under test is provider-routing correctness (the returned id
    # resolves to the provider's own credential env-var), not equality with a
    # specific literal. Non-prefixed providers (openai) keep returning a bare
    # id; prefixed providers keep their prefix.
    env_vars, representative, prefix = PROVIDER_ENV_CATALOGUE[provider]
    clean_env.setenv(env_vars[0], "test-key-value")

    resolved = llm_env.default_model_for_available_provider()

    # Routing must still resolve to this provider's credential env-var, exactly
    # as the fixed representative did.
    assert model_resolver._provider_for_model(
        resolved
    ) == model_resolver._provider_for_model(representative)
    # The provider prefix (empty for OpenAI) is preserved so runtime routing is
    # unchanged.
    if prefix:
        assert resolved.startswith(prefix)


def test_credential_gate_avoids_ranking_when_model_is_unspecified(clean_env, tmp_path):
    from praisonai_code.llm.credentials import ensure_configured_or_onboard

    clean_env.chdir(tmp_path)
    clean_env.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    clean_env.setenv("PRAISONAI_AUTH_CONTENT", "{}")  # not the real credential store
    clean_env.setenv("OPENAI_API_KEY", "test-key")
    clean_env.setattr(
        ModelCatalogue,
        "best_available",
        lambda *a, **kw: pytest.fail("read ranked model for credential check"),
    )

    assert ensure_configured_or_onboard(interactive=False) is None


def test_legacy_config_captures_model_at_construction(clean_env, tmp_path):
    from praisonai_code.cli.main import PraisonAI

    clean_env.chdir(tmp_path)
    clean_env.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    clean_env.setenv("PRAISONAI_AUTH_CONTENT", "{}")  # not the real credential store
    clean_env.setenv("MODEL_NAME", "gpt-during-construction")
    praison = PraisonAI()
    clean_env.setenv("MODEL_NAME", "gpt-later")

    assert praison.config_list[0]["model"] == "gpt-during-construction"
