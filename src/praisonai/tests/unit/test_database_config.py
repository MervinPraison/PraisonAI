"""Deprecated ``praisonai.ui.database_config`` keeps its behaviour until removal."""

import importlib
import sys
import warnings

import pytest

_MODULE = "praisonai.ui.database_config"


@pytest.fixture
def dbc(monkeypatch):
    for name in ("FORCE_SQLITE", "DATABASE_URL", "SUPABASE_DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    sys.modules.pop(_MODULE, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = importlib.import_module(_MODULE)
    module._caught = caught
    yield module
    sys.modules.pop(_MODULE, None)


def test_import_emits_deprecation_warning(dbc):
    assert any(issubclass(w.category, DeprecationWarning) for w in dbc._caught)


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
