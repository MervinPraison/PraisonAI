"""Regression tests for ``praisonai.cli.commands`` lazy attribute access."""

import importlib
import warnings

import pytest

commands = importlib.import_module("praisonai.cli.commands")


def test_submodule_attribute_access_returns_module(monkeypatch):
    run_module = importlib.import_module("praisonai.cli.commands.run")
    monkeypatch.delattr(commands, "run")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert commands.run is run_module


def test_wildcard_import_preserves_legacy_app_exports():
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        exec("from praisonai.cli.commands import *", namespace)
    assert len(commands.__all__) == 25
    assert {name for name in namespace if not name.startswith("__")} == set(commands.__all__)
    assert namespace["env_app"] is importlib.import_module(
        "praisonai.cli.commands.environment"
    ).app


def test_missing_command_dependency_is_reported(monkeypatch):
    def import_command(name, package):
        assert (name, package) == (".config", "praisonai.cli.commands")
        raise ModuleNotFoundError(name="optional_command_dependency")

    monkeypatch.setattr(importlib, "import_module", import_command)
    with pytest.raises(ModuleNotFoundError) as caught:
        commands.__getattr__("config")
    assert caught.value.name == "optional_command_dependency"


@pytest.mark.parametrize(
    "legacy_name, module_name",
    [("run_app", "run"), ("env_app", "environment"), ("rag_app", "rag")],
)
def test_legacy_app_accessor_is_deprecated_alias(legacy_name, module_name):
    module = importlib.import_module(f"praisonai.cli.commands.{module_name}")
    with pytest.warns(DeprecationWarning, match=legacy_name):
        app = getattr(commands, legacy_name)
    assert app is module.app


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        commands.definitely_not_a_command
    with pytest.raises(AttributeError):
        commands.definitely_not_a_command_app
    with pytest.raises(AttributeError):
        commands.dashboard_app
