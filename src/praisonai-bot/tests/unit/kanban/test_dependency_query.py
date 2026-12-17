import json
from contextlib import contextmanager

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import kanban
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


def test_show_unfinished_dependencies(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    child = store.create_task({"title": "Deploy", "status": "todo"})
    title = "[docs] Review :warning:\r\nsecond\tline\x08OK\x9f✓"
    parent_id = "review\nstep\t1"
    parent = store.create_task({"id": parent_id, "title": title, "status": "ready"})
    completed = store.create_task({"title": "Build", "status": "done"})
    archived = store.create_task({"title": "Previous review", "status": "archived"})
    for task in (parent, completed, archived):
        store.add_link(task.id, child.id)

    runner = CliRunner()
    args = ["show", child.id]
    result = runner.invoke(kanban.app, [*args, "--dependencies", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["unfinished_dependencies"] == [
        {"id": parent_id, "title": title, "status": "ready"},
    ]
    assert store.get_task(child.id).status.value == "todo"
    assert store.recompute_ready() == []

    human = runner.invoke(kanban.app, [*args, "--dependencies"])
    assert human.exit_code == 0, human.output
    assert "review step 1 [ready] [docs] Review :warning: second line OK ✓" in human.output

    ordinary = runner.invoke(kanban.app, [*args, "--json"])
    assert ordinary.exit_code == 0, ordinary.output
    assert "unfinished_dependencies" not in json.loads(ordinary.output)

    store.move_task(parent.id, "done")
    result = runner.invoke(kanban.app, [*args, "--dependencies", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["unfinished_dependencies"] == []

    result = runner.invoke(kanban.app, ["show", "missing", "--dependencies", "--json"])
    assert result.exit_code == 1, result.output


@pytest.mark.parametrize("statement", ["SELECT", "UPDATE"])
def test_ready_scan_sees_new_parent_before_promotion(tmp_path, monkeypatch, statement):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    writer = SQLiteKanbanStore()
    first = store.create_task({"title": "First", "priority": 10})
    second = store.create_task({"title": "Second"})
    done = store.create_task({"title": "Done", "status": "done"})
    store.add_link(done.id, second.id)
    parent = store.create_task({"title": "Review", "status": "ready"})
    other = store.create_task({"title": "Build", "status": "ready"})
    store.add_link(parent.id, first.id)
    store.add_link(other.id, first.id)

    # Commit on a second WAL connection just before the check or the write.
    linked = []

    def link_before_check(sql):
        if sql.lstrip().startswith(statement) and second.id in sql and not linked:
            linked.append(writer.add_link(parent.id, second.id))

    connect = store._get_connection

    @contextmanager
    def traced_connection():
        with connect() as conn:
            conn.set_trace_callback(link_before_check)
            yield conn

    monkeypatch.setattr(store, "_get_connection", traced_connection)
    assert store.recompute_ready() == []
    assert linked
    assert writer.get_task(second.id).status.value == "todo"
