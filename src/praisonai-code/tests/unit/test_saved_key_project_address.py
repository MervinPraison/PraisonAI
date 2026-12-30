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
    monkeypatch.setattr(credentials, "_other_server_keys", set())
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
    assert build_config_list()[0]["api_key"] is None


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
