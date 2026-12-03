"""Deprecated ``praisonai.ui.database_config`` keeps its behaviour until removal."""

import importlib

import pytest

_MODULE = "praisonai.ui.database_config"


@pytest.fixture
def dbc(monkeypatch):
    for name in ("FORCE_SQLITE", "DATABASE_URL", "SUPABASE_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    return importlib.import_module(_MODULE)


def test_import_emits_deprecation_warning(dbc):
    with pytest.warns(DeprecationWarning, match="praisonai.ui.database_config"):
        importlib.reload(dbc)


def test_defaults_without_env(dbc):
    assert dbc.should_force_sqlite() is False
    assert dbc.get_database_url_with_sqlite_override() is None
    assert dbc.get_database_config_for_sqlalchemy() == (None, None)


def test_force_sqlite_true_ignores_urls(dbc, monkeypatch):
    monkeypatch.setenv("FORCE_SQLITE", "TRUE")
    monkeypatch.setenv("DATABASE_URL", "postgres://test")
    monkeypatch.setenv("SUPABASE_DATABASE_URL", "postgres://supabase")
    assert dbc.should_force_sqlite() is True
    assert dbc.get_database_url_with_sqlite_override() is None
    assert dbc.get_database_config_for_sqlalchemy() == (None, None)


def test_supabase_url_takes_precedence(dbc, monkeypatch):
    monkeypatch.setenv("FORCE_SQLITE", "false")
    monkeypatch.setenv("DATABASE_URL", "postgres://test")
    assert dbc.get_database_url_with_sqlite_override() == "postgres://test"
    monkeypatch.setenv("SUPABASE_DATABASE_URL", "postgres://supabase")
    assert dbc.get_database_url_with_sqlite_override() == "postgres://supabase"
    assert dbc.get_database_config_for_sqlalchemy() == (
        "postgres://supabase",
        "postgres://supabase",
    )
