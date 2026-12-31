"""provider="gemini" must give litellm a gemini/ model even for gemini-* names."""

import pytest

from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gemini-2.0-flash", "gemini/gemini-2.0-flash"),
        ("gemini-1.5-pro", "gemini/gemini-1.5-pro"),
        ("pro", "gemini/pro"),
        ("gemini/gemini-2.0-flash", "gemini/gemini-2.0-flash"),
    ],
)
def test_gemini_provider_prefixes_bare_model_names(model, expected):
    agent = LocalManagedAgent(provider="gemini", config=LocalManagedConfig(model=model))
    assert agent._resolve_model() == expected
