"""A config file whose ``plugins:`` or ``defaults:`` section is empty."""

import pytest

from praisonaiagents.config import loader


@pytest.fixture(autouse=True)
def _clear_cache():
    loader.clear_config_cache()
    yield
    loader.clear_config_cache()


def _use_project_config(tmp_path, monkeypatch, text):
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (project / ".praisonai").mkdir(parents=True)
    (project / ".praisonai" / "config.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.delenv("PRAISONAI_PLUGINS", raising=False)
    monkeypatch.chdir(project)


def test_empty_plugins_section_keeps_the_defaults(tmp_path, monkeypatch):
    _use_project_config(
        tmp_path,
        monkeypatch,
        "plugins:\n  # enabled: true\ndefaults:\n  model: gpt-4o-mini\n",
    )
    assert loader.is_plugins_enabled() is False
    assert loader.get_default("model") == "gpt-4o-mini"


def test_empty_defaults_section_reads_as_no_defaults(tmp_path, monkeypatch):
    _use_project_config(
        tmp_path,
        monkeypatch,
        "defaults:\n  # model: gpt-4o-mini\nplugins:\n  enabled: true\n",
    )
    assert loader.get_default("model") is None
    assert loader.apply_config_defaults("memory", None) is None
    assert loader.is_plugins_enabled() is True
