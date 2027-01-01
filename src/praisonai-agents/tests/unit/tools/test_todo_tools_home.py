"""TodoTools keeps its default store under PRAISONAI_HOME."""

import json

import pytest

from praisonaiagents import paths


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "praisonai-home"
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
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
