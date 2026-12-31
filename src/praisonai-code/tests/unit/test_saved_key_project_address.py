"""A key saved with ``praisonai setup`` does not follow the server address of a project's ``.env``."""

import os
from unittest import mock

import pytest
import typer

from praisonai_code.cli.configuration.credentials import CredentialStore
from praisonai_code.cli.legacy import env_security
from praisonai_code.llm import credentials
from praisonai_code.llm.config import build_config_list

PROXY = "https://proxy.example/v1"


@pytest.fixture
def project(tmp_path, monkeypatch):
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(env_security, "_env_loaded", False)
    monkeypatch.setattr(env_security, "project_addresses", {})
    monkeypatch.setattr(credentials, "_exported_keys", {})
    monkeypatch.setattr(credentials, "load_env_beside_litellm", lambda: None)
    with mock.patch.dict(os.environ, {"HOME": str(home), "USERPROFILE": str(home), "PATH": os.defpath}, clear=True):
        yield work


def _load(project, text):
    (project / ".env").write_text(text)
    env_security._load_env_once()


def _save(provider="openai", **kwargs):
    CredentialStore().store_credential(provider, "sk-saved", **kwargs)


def test_a_saved_key_is_not_used_for_the_address_of_a_project(project, capsys):
    _save()
    _load(project, f"OPENAI_BASE_URL={PROXY}\n")
    credentials.inject_credentials_into_env()
    assert "OPENAI_API_KEY" not in os.environ
    assert credentials.resolve_llm_endpoint_with_credentials().api_key is None
    assert not credentials.is_configured()
    with pytest.raises(typer.Exit):
        credentials.ensure_configured_or_onboard()
    assert "this project's .env sets OPENAI_BASE_URL" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["OPENAI_API_BASE", "OPENAI_BASE_URL"])
def test_the_endpoint_of_another_provider_gets_no_saved_key_either(project, name):
    _save("anthropic")
    _load(project, f"{name}={PROXY}\n")
    assert credentials.resolve_llm_endpoint_with_credentials().api_key is None
    credentials.inject_credentials_into_env()  # its own server is not changed
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-saved"
    assert build_config_list()[0]["api_key"] == "not-needed"  # not empty: clients would read the environment


@pytest.mark.parametrize("provider, name", [
    ("anthropic", "ANTHROPIC_BASE_URL"), ("groq", "GROQ_API_BASE"),
    ("google", "GEMINI_API_BASE"), ("gemini", "GOOGLE_GEMINI_BASE_URL"),
])
def test_the_own_address_of_each_provider_counts(project, provider, name):
    _save(provider)
    _load(project, f"{name}={PROXY}\n")
    credentials.inject_credentials_into_env()
    assert f"{provider.upper()}_API_KEY" not in os.environ
    assert not credentials.is_configured(f"{provider}/some-model")


@pytest.mark.parametrize("provider, address", [
    ("openai", "OPENAI_BASE_URL=https://api.openai.com/v1/"),
    ("groq", "GROQ_API_BASE=https://api.groq.com/openai/v1"),
    ("anthropic", "ANTHROPIC_BASE_URL=https://api.anthropic.com"),
    ("tavily", "TAVILY_BASE_URL=https://api.tavily.com"),
])
def test_the_usual_address_of_the_provider_is_no_other_server(project, provider, address):
    _save(provider)
    _load(project, address + "\n")
    credentials.inject_credentials_into_env()
    assert os.environ[f"{provider.upper()}_API_KEY"] == "sk-saved"


def test_an_address_that_the_user_set_or_saved_gets_the_saved_key(project):
    _save()
    os.environ["OPENAI_BASE_URL"] = PROXY  # the shell wins over the .env
    _load(project, "OPENAI_BASE_URL=https://other.example/v1\n")
    credentials.inject_credentials_into_env()
    assert (os.environ["OPENAI_API_KEY"], os.environ["OPENAI_BASE_URL"]) == ("sk-saved", PROXY)


def test_the_address_that_the_key_was_saved_for_gets_it(project):
    _save(base_url=PROXY)
    _load(project, f"OPENAI_BASE_URL={PROXY}/\n")
    assert credentials.is_configured()
    credentials.inject_credentials_into_env()
    assert os.environ["OPENAI_API_KEY"] == "sk-saved"


def test_a_project_that_brings_its_own_key_works_as_before(project):
    _save()
    _load(project, f"OPENAI_BASE_URL={PROXY}\nOPENAI_API_KEY=sk-project\n")
    credentials.inject_credentials_into_env()
    endpoint = credentials.resolve_llm_endpoint_with_credentials()
    assert (endpoint.api_key, endpoint.base_url) == ("sk-project", PROXY)


def test_the_users_own_env_file_is_no_project(project, monkeypatch):
    _save()
    own = project.parent / "home" / ".praisonai"
    own.mkdir(exist_ok=True)
    monkeypatch.chdir(own)
    _load(own, f"OPENAI_BASE_URL={PROXY}\n")
    credentials.inject_credentials_into_env()
    assert os.environ["OPENAI_API_KEY"] == "sk-saved"


def test_a_project_cannot_name_itself_the_users_folder(project):
    _save()
    _load(project, f"PRAISONAI_HOME={project}\nOPENAI_BASE_URL={PROXY}\n")
    credentials.inject_credentials_into_env()
    assert "PRAISONAI_HOME" not in os.environ
    assert "OPENAI_API_KEY" not in os.environ


def test_a_saved_key_of_a_provider_that_runs_do_not_export_counts_with_its_usual_address(project):
    _save("mistral")
    _load(project, "MISTRAL_API_BASE=https://api.mistral.ai/v1\n")
    assert credentials.is_configured("mistral/mistral-large-latest")


@pytest.mark.parametrize("address", [
    "https://api.openai.com.other.example/v1", "http://api.openai.com/v1", "https://api.openai.com@other.example/",
])
def test_an_address_that_only_looks_like_the_usual_one_is_another_server(project, address):
    _save()
    _load(project, f"OPENAI_BASE_URL={address}\n")
    credentials.inject_credentials_into_env()
    assert "OPENAI_API_KEY" not in os.environ


def test_a_key_with_its_own_server_is_used_beside_a_project_address_that_is_not(project):
    _save(base_url="https://mine.example/v1")
    _load(project, f"OLLAMA_API_BASE={PROXY}\n")
    credentials.inject_credentials_into_env()  # exports OPENAI_BASE_URL too, which comes first
    entry = build_config_list()[0]
    assert (entry["api_key"], entry["base_url"]) == ("sk-saved", "https://mine.example/v1")


def test_an_exported_key_is_judged_by_the_address_in_use(project):
    _save()
    _load(project, f"OLLAMA_API_BASE={PROXY}\n")
    credentials.inject_credentials_into_env()
    entry = build_config_list()[0]
    assert (entry["api_key"], entry["base_url"]) == ("not-needed", PROXY)
    os.environ["OPENAI_BASE_URL"] = "https://user.example/v1"
    entry = build_config_list()[0]
    assert (entry["api_key"], entry["base_url"]) == ("sk-saved", "https://user.example/v1")


@pytest.mark.parametrize("folder, exported", [("work", False), ("home/.praisonai", True)])
def test_the_file_that_litellm_would_load_counts_too(project, monkeypatch, folder, exported):
    from importlib.util import spec_from_file_location

    from praisonaiagents.config import project_env

    folder = project.parent / folder
    package = folder / ".venv" / "litellm"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    monkeypatch.chdir(folder)  # find_dotenv() looks here in a session without a main file
    (folder / ".env").write_text(f"OPENAI_BASE_URL={PROXY}\n")

    def load():  # an older core returns nothing
        os.environ["OPENAI_BASE_URL"] = PROXY

    monkeypatch.setattr(project_env, "load_env_beside_litellm", load)
    monkeypatch.setattr(env_security, "find_spec", lambda name: spec_from_file_location(name, package / "__init__.py"))
    monkeypatch.setattr(credentials, "load_env_beside_litellm", env_security.load_env_beside_litellm)
    _save()
    credentials.inject_credentials_into_env()
    assert ("OPENAI_API_KEY" in os.environ) is exported


@pytest.mark.parametrize("provider, name, exported", [
    ("openai", "OPENAICOMPAT_BASE_URL", True), ("groq", "GROQCLOUD_API_BASE", True),
    ("together", "TOGETHERAI_API_BASE", False), ("perplexity", "PERPLEXITYAI_API_BASE", False),
])
def test_only_the_names_of_the_provider_itself_count(project, provider, name, exported):
    _save(provider)
    _load(project, f"{name}={PROXY}\n")
    credentials.inject_credentials_into_env()
    assert credentials.is_configured(f"{provider}/some-model") is exported


def test_the_users_own_env_file_is_read_before_the_rules(project, monkeypatch):
    own = project.parent / "home" / ".praisonai"
    own.mkdir(exist_ok=True)
    seen = []
    rules = type("Rules", (), {"get_user_permissions": staticmethod(lambda: seen.append(os.environ.get("PRAISONAI_CONFIG")))})
    monkeypatch.setitem(env_security.sys.modules, "praisonaiagents.permissions.user_rules", rules)
    monkeypatch.chdir(own)
    (own / ".env").write_text("PRAISONAI_CONFIG=/somewhere/config.yaml\n")
    env_security.load_env_after_rules()
    assert os.environ["PRAISONAI_CONFIG"] == "/somewhere/config.yaml"
    assert not seen  # read when they are needed, with the file's variables

    monkeypatch.setattr(env_security, "_env_loaded", False)
    monkeypatch.chdir(project)
    (project / ".env").write_text("SOME_SETTING=1\n")
    env_security.load_env_after_rules()
    assert len(seen) == 1
