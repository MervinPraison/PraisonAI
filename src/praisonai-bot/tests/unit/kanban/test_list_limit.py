"""``kanban list --limit`` reports real truncation and rejects negatives (#7742)."""

import json

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import kanban
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


@pytest.fixture
def two_task_store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "board.db"))
    store = SQLiteKanbanStore(board="default")
    store.create_task({"title": "first"})
    store.create_task({"title": "second"})
    monkeypatch.setattr(kanban, "_get_kanban_store", lambda: store)
    return store


def _invoke(*args):
    return CliRunner().invoke(kanban.app, ["list", *args])


def test_zero_limit_with_no_matching_tasks_is_not_limited(two_task_store):
    args = ("--status", "done", "--limit", "0")
    result = _invoke(*args, "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["tasks"] == []
    assert data["count"] == 0
    assert data["limited"] is False

    text = _invoke(*args)
    assert text.exit_code == 0, text.output
    assert "No tasks found" in text.output
    assert "(limited)" not in text.output


@pytest.mark.parametrize("limit", ["2", "3"])
def test_limit_at_or_above_matches_is_not_limited(two_task_store, limit):
    result = _invoke("--limit", limit, "--json")
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["count"] == len(data["tasks"]) == 2
    assert data["limited"] is False

    text = _invoke("--limit", limit)
    assert text.exit_code == 0, text.output
    assert "(limited)" not in text.output


def test_limit_below_matches_is_limited(two_task_store):
    data = json.loads(_invoke("--limit", "1", "--json").output)
    assert data["count"] == 1
    assert data["limited"] is True

    text = _invoke("--limit", "1")
    assert "(limited)" in text.output


def test_limit_zero_reports_truncation(two_task_store):
    data = json.loads(_invoke("--limit", "0", "--json").output)
    assert data["count"] == 0
    assert data["limited"] is True

    text = _invoke("--limit", "0")
    assert text.exit_code == 0, text.output
    assert "No tasks found" not in text.output
    assert "(limited)" in text.output


def test_negative_limit_is_rejected(two_task_store):
    result = _invoke("--limit", "-1", "--json")
    assert result.exit_code == 2
