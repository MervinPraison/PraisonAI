"""TodoTools keeps its default store under PRAISONAI_HOME."""

import json

import pytest

from praisonaiagents import paths


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "praisonai-home"
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user"))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    monkeypatch.chdir(tmp_path)
    paths._clear_cache()
    yield home
    paths._clear_cache()


def test_default_todo_file_follows_praisonai_home(isolated_home, tmp_path):
    from praisonaiagents.tools.todo_tools import TodoTools

    tools = TodoTools()
    result = json.loads(tools.todo_add("write report"))

    assert result["success"] is True
    assert tools._get_todo_file() == str(isolated_home / "todos.json")
    assert (isolated_home / "todos.json").is_file()
    assert not (tmp_path / "user" / ".praisonai" / "todos.json").exists()


def test_relative_praisonai_home_resolves_against_cwd(
    isolated_home, tmp_path, monkeypatch
):
    from praisonaiagents.tools.todo_tools import TodoTools

    monkeypatch.setenv("PRAISONAI_HOME", ".")
    tools = TodoTools()
    result = json.loads(tools.todo_add("write report"))

    assert result["success"] is True
    assert tools._get_todo_file() == str(tmp_path / "todos.json")
    assert (tmp_path / "todos.json").is_file()


def test_unset_home_keeps_runtime_store_apart_from_legacy_cli_dir(
    isolated_home, tmp_path, monkeypatch
):
    from praisonaiagents.tools.todo_tools import TodoTools

    monkeypatch.delenv("PRAISONAI_HOME")
    (tmp_path / "user" / ".praison").mkdir(parents=True)
    tools = TodoTools()

    assert tools._get_todo_file() == str(
        tmp_path / "user" / ".praisonai" / "todos.json"
    )


def test_blank_praisonai_home_falls_back_to_default(
    isolated_home, tmp_path, monkeypatch
):
    from praisonaiagents.tools.todo_tools import TodoTools

    monkeypatch.setenv("PRAISONAI_HOME", "   ")
    tools = TodoTools()

    assert tools._get_todo_file() == str(
        tmp_path / "user" / ".praisonai" / "todos.json"
    )
