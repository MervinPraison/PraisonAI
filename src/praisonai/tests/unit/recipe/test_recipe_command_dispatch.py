"""Cover the real Typer-to-recipe dispatch without model requests."""

import importlib
import os
from pathlib import Path
from unittest.mock import Mock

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


def test_judge_rejects_nonpositive_chunk_size(monkeypatch):
    from praisonai import replay

    reader = Mock()
    monkeypatch.setattr(replay, "ContextTraceReader", reader)

    result = CliRunner().invoke(app, ["judge", "run-test", "--chunk-size", "0"])

    assert result.exit_code == 2, result.output
    reader.assert_not_called()
