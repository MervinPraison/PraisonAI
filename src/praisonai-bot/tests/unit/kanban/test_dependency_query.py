import json

from typer.testing import CliRunner

from praisonai_bot.cli.commands import kanban
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


def test_show_unfinished_dependencies(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    child = store.create_task({"title": "Deploy", "status": "todo"})
    parent = store.create_task({"title": "[docs] Review :warning:", "status": "ready"})
    completed = store.create_task({"title": "Build", "status": "done"})
    archived = store.create_task({"title": "Previous review", "status": "archived"})
    for task in (parent, completed, archived):
        store.add_link(task.id, child.id)

    runner = CliRunner()
    args = ["show", child.id]
    result = runner.invoke(kanban.app, [*args, "--dependencies", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["unfinished_dependencies"] == [
        {"id": parent.id, "title": "[docs] Review :warning:", "status": "ready"},
    ]
    assert store.get_task(child.id).status.value == "todo"
    assert store.recompute_ready() == []

    human = runner.invoke(kanban.app, [*args, "--dependencies"])
    assert human.exit_code == 0, human.output
    assert f"{parent.id} [ready] [docs] Review :warning:" in human.output

    ordinary = runner.invoke(kanban.app, [*args, "--json"])
    assert ordinary.exit_code == 0, ordinary.output
    assert "unfinished_dependencies" not in json.loads(ordinary.output)

    store.move_task(parent.id, "done")
    result = runner.invoke(kanban.app, [*args, "--dependencies", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["unfinished_dependencies"] == []

    result = runner.invoke(kanban.app, ["show", "missing", "--dependencies", "--json"])
    assert result.exit_code == 1, result.output
