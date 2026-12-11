"""Regression tests for ``praisonai.cli.commands`` lazy attribute access."""

import importlib
import warnings

import pytest

commands = importlib.import_module("praisonai.cli.commands")


def test_submodule_attribute_access_returns_module():
    run_module = importlib.import_module("praisonai.cli.commands.run")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert commands.run is run_module


def test_no_parallel_hand_written_registry():
    assert not hasattr(commands, "__all__")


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
