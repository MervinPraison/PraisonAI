import json

from typer.testing import CliRunner

from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore
from praisonai_bot.cli.commands import kanban


def test_claimable_query_matches_claim_and_combines_filters(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "board.db"))
    store = SQLiteKanbanStore()
    ready = store.create_task({"title": "ready", "status": "ready", "assignee": "alice"})
    store.create_task({"title": "todo", "status": "todo", "assignee": "alice"})
    other = store.create_task({"title": "other", "status": "ready", "assignee": "bob"})
    locked = store.create_task({"title": "locked", "status": "ready", "assignee": "alice"})
    with store._get_connection() as conn:
        conn.execute("UPDATE tasks SET claim_lock = ? WHERE id = ?", ("worker", locked.id))

    filters = {"claimable": True, "assignee": "alice", "board": "default"}
    assert [task.id for task in store.list_tasks(filters)] == [ready.id]
    assert store.list_tasks({**filters, "status": "todo"}) == []
    assert store.claim_task(ready.id, "worker")
    assert store.list_tasks(filters) == []
    assert [task.id for task in store.list_tasks({"claimable": True})] == [other.id]


def test_cli_claimable_json(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "board.db"))
    store = SQLiteKanbanStore()
    task = store.create_task({"title": "ready", "status": "ready"})
    store.create_task({"title": "todo", "status": "todo"})
    monkeypatch.setattr(kanban, "_get_kanban_store", lambda: store)
    result = CliRunner().invoke(kanban.app, ["list", "--claimable", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [item["id"] for item in data["tasks"]] == [task.id]
    assert data["filters"]["claimable"] is True
