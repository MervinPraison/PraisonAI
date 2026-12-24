"""Cover the real Typer-to-recipe dispatch without model requests."""

import importlib
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands.recipe import app


def test_create_keeps_project_environment_output_and_tools(monkeypatch, tmp_path):
    from praisonai_code.cli.legacy import env_security

    recipe_creator = importlib.import_module("praisonai.cli.features.recipe_creator")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env_security, "_env_loaded", False)
    monkeypatch.setenv("RECIPE_TEST_MODEL", "")
    monkeypatch.delenv("RECIPE_TEST_MODEL")
    (tmp_path / ".env").write_text("RECIPE_TEST_MODEL=local-test\n", encoding="utf-8")
    creator = Mock()
    creator.create.return_value = Path("out/example")

    def check_constructor():
        assert os.environ["RECIPE_TEST_MODEL"] == "local-test"
        return creator

    monkeypatch.setattr(recipe_creator, "RecipeCreator", check_constructor)

    result = CliRunner().invoke(app, [
        "create", "Research AI", "--output", "out", "--no-optimize",
        "--agents", "r:role=Researcher", "--tools", "r:internet_search",
        "--agent-types", "r:image",
    ])

    assert result.exit_code == 0, result.output
    creator.create.assert_called_once_with(
        "Research AI", output_dir=Path("out"), agents={"r": {"role": "Researcher"}},
        tools={"r": ["internet_search"]}, agent_types={"r": "image"},
    )


def test_list_propagates_handler_failure(monkeypatch):
    from praisonai.cli.features.recipe import RecipeHandler

    monkeypatch.setattr(RecipeHandler, "cmd_list", lambda self, args: 2)
    result = CliRunner().invoke(app, ["list"])

    assert result.exit_code == 2


@pytest.fixture
def isolated_recipe_dispatch(monkeypatch, tmp_path):
    from praisonai_code.cli import main as legacy_cli
    from praisonai_code.cli.legacy import env_security

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(env_security, "_env_loaded", True)
    monkeypatch.setattr(
        legacy_cli, "PraisonAI", Mock(side_effect=AssertionError("Entered legacy CLI"))
    )


@pytest.mark.parametrize("exit_code", [0, 5])
def test_run_forwards_options_and_exit_code(monkeypatch, isolated_recipe_dispatch, exit_code):
    from praisonai import recipe as recipe_api
    from praisonai.cli.features import recipe

    original_argv = sys.argv
    handle_recipe_command = recipe.handle_recipe_command
    run = Mock()
    run.return_value.to_dict.return_value = {"ok": exit_code == 0}
    run.return_value.to_exit_code.return_value = exit_code
    monkeypatch.setattr(recipe_api, "run", run)

    def handle(args):
        assert sys.argv is original_argv
        return handle_recipe_command(args)

    handler = Mock(side_effect=handle)
    monkeypatch.setattr(recipe, "handle_recipe_command", handler)
    args = [
        "run", "blog-writer", "--model", "openai/gpt-4o-mini",
        "--var", "topic=Python recipes", "--var", "style=short",
        "--save", "--name", "example run", "--verbose", "--output", "status",
        "--debug", "--profile", "--deep-profile", "--dry-run", "--force", "--json",
    ]

    result = CliRunner().invoke(app, args)

    assert result.exit_code == exit_code, result.exception
    handler.assert_called_once_with(args)
    run.assert_called_once()
    assert run.call_args.kwargs["input"] == {"topic": "Python recipes", "style": "short"}
    assert run.call_args.kwargs["options"]["dry_run"] is True


def test_legacy_run_accepts_positional_input_after_options(monkeypatch, isolated_recipe_dispatch):
    from praisonai import recipe as recipe_api
    from praisonai.cli.features.recipe import handle_recipe_command

    run = Mock()
    run.return_value.to_dict.return_value = {"ok": True}
    run.return_value.to_exit_code.return_value = 0
    monkeypatch.setattr(recipe_api, "run", run)

    exit_code = handle_recipe_command(["run", "blog-writer", "--output", "status", "draft", "--json"])

    assert exit_code == 0
    run.assert_called_once()
    assert run.call_args.kwargs["input"] == {"input": "draft"}


@pytest.mark.parametrize("source", ["recipes/local bundle.tar.gz", "https://example.com/recipe"])
def test_install_forwards_source_and_exit_code(monkeypatch, isolated_recipe_dispatch, source):
    from praisonai.cli.features import recipe

    handler = Mock(return_value=recipe.RecipeHandler.EXIT_GENERAL_ERROR)
    monkeypatch.setattr(recipe, "handle_recipe_command", handler)

    result = CliRunner().invoke(app, ["install", source])

    assert result.exit_code == recipe.RecipeHandler.EXIT_GENERAL_ERROR, result.exception
    handler.assert_called_once_with(["install", source])


def test_judge_rejects_nonpositive_chunk_size(monkeypatch):
    from praisonai import replay

    reader = Mock()
    monkeypatch.setattr(replay, "ContextTraceReader", reader)

    result = CliRunner().invoke(app, ["judge", "run-test", "--chunk-size", "0"])

    assert result.exit_code == 2, result.output
    reader.assert_not_called()
