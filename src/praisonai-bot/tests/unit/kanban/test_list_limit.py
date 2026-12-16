import json

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import kanban
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


@pytest.fixture
def board(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    for title in ("First", "Second"):
        store.create_task({"title": title})


@pytest.mark.parametrize(
    ("limit", "count", "limited"),
    [(0, 0, True), (1, 1, True), (2, 2, False), (3, 2, False)],
)
def test_list_reports_actual_truncation(board, limit, count, limited):
    runner = CliRunner()
    args = ["list", "--limit", str(limit)]
    result = runner.invoke(kanban.app, [*args, "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["count"] == len(data["tasks"]) == count
    assert data["limited"] is limited

    human = runner.invoke(kanban.app, args)
    assert human.exit_code == 0, human.output
    assert ("(limited)" in human.output) is limited


def test_list_rejects_negative_limit(board):
    result = CliRunner().invoke(kanban.app, ["list", "--limit", "-1", "--json"])
    assert result.exit_code == 2, result.output
