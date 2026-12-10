"""The ``recipe create/list/run/install`` Typer commands call the recipe
handler directly with the parsed values, without rebuilding ``sys.argv`` and
re-entering the legacy ``PraisonAI().main()`` parser (which consumed flags
such as ``--tools`` and ``--output`` before the handler saw them)."""

import importlib
import sys

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands.recipe import app


@pytest.fixture
def handler(monkeypatch):
    calls = []
    feature = importlib.import_module("praisonai.cli.features.recipe")

    def fake(args):
        calls.append(list(args))
        return fake.exit_code

    fake.exit_code = 0
    fake.calls = calls
    monkeypatch.setattr(feature, "handle_recipe_command", fake)
    return fake


def _invoke(*args):
    argv_before = list(sys.argv)
    result = CliRunner().invoke(app, list(args))
    assert sys.argv == argv_before
    return result


def test_create_forwards_all_options(handler):
    result = _invoke(
        "create", "Research AI", "-o", "out", "--no-optimize",
        "--iterations", "5", "--threshold", "7.5",
        "--agents", "r:role=R", "--tools", "r:internet_search",
        "--agent-types", "r:image",
    )
    assert result.exit_code == 0, result.output
    assert handler.calls == [[
        "create", "Research AI", "--output", "out", "--no-optimize",
        "--iterations", "5", "--threshold", "7.5",
        "--agents", "r:role=R", "--tools", "r:internet_search",
        "--agent-types", "r:image",
    ]]


def test_create_defaults_forward_only_goal(handler):
    assert _invoke("create", "Goal").exit_code == 0
    assert handler.calls == [["create", "Goal"]]


def test_list(handler):
    assert _invoke("list").exit_code == 0
    assert handler.calls == [["list"]]


def test_run_forwards_options(handler):
    result = _invoke(
        "run", "my-recipe", "--var", "topic=AI", "--var", "style=x",
        "--save", "--name", "run-1", "-v", "--output", "silent", "--debug",
        "--profile", "--deep-profile", "--dry-run", "--force", "--json",
    )
    assert result.exit_code == 0, result.output
    assert handler.calls == [[
        "run", "my-recipe", "--var", "topic=AI", "--var", "style=x",
        "--save", "--name", "run-1", "--verbose", "--output", "silent",
        "--debug", "--profile", "--deep-profile", "--dry-run", "--force",
        "--json",
    ]]


def test_run_model_is_not_turned_into_input(handler):
    result = _invoke("run", "my-recipe", "--model", "gpt-4o")
    assert result.exit_code == 0
    assert handler.calls == [["run", "my-recipe"]]
    assert "--model is not applied" in result.output


def test_install(handler):
    assert _invoke("install", "./src").exit_code == 0
    assert handler.calls == [["install", "./src"]]


def test_handler_exit_code_is_propagated(handler):
    handler.exit_code = 2
    assert _invoke("list").exit_code == 2
