"""Tasks created through the web bridge kanban store are recorded as served."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
from unittest.mock import patch

import pytest

from praisonai_bot.gateway.kanban_dispatcher import KanbanDispatcher
from praisonai_bot.integration.bridges.kanban_bridge import get_kanban_store_factory
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


@pytest.fixture
def isolated_board(tmp_path, monkeypatch):
    """Point kanban storage at a temporary SQLite file with local rule defaults."""
    db_path = tmp_path / "kanban.db"
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(db_path))
    monkeypatch.delenv("PRAISONAI_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_ALLOW_RULES", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_SERVED", raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    return db_path


def test_web_bridge_store_marks_created_tasks_as_served(isolated_board):
    factory = get_kanban_store_factory()
    assert factory is not None

    store = factory()
    task = store.create_task({"title": "Web card", "status": "ready"})

    assert store.made_for_others(task.id) is True
    with sqlite3.connect(isolated_board) as conn:
        row = conn.execute(
            "SELECT task_id FROM task_served WHERE task_id = ?", (task.id,)
        ).fetchone()
    assert row == (task.id,)

    # A separate store instance (such as the dispatcher) reads the same marker.
    observer = SQLiteKanbanStore()
    assert observer.made_for_others(task.id) is True


def test_web_bridge_store_does_not_mark_local_store_tasks(isolated_board):
    from praisonaiagents.permissions.user_rules import user_rules_approve

    factory = get_kanban_store_factory()
    assert factory is not None

    bridged = factory()
    bridged_task = bridged.create_task({"title": "From web", "status": "ready"})

    local = SQLiteKanbanStore()
    local_task = local.create_task({"title": "From cli", "status": "ready"})

    assert user_rules_approve() is True
    assert local.made_for_others(bridged_task.id) is True
    assert local.made_for_others(local_task.id) is False


def test_web_bridge_task_sets_served_env_for_dispatched_worker(isolated_board, monkeypatch):
    factory = get_kanban_store_factory()
    assert factory is not None

    store = factory()
    task = store.create_task({"title": "Dispatch card", "status": "ready"})

    started = {}

    class _Process:
        def __init__(self, *args, **kwargs):
            started.update(kwargs)

    monkeypatch.setattr(subprocess, "Popen", _Process)
    dispatcher = KanbanDispatcher()
    assert asyncio.run(dispatcher._spawn_worker(store.get_task(task.id), SQLiteKanbanStore()))
    assert started["env"]["PRAISONAI_KANBAN_SERVED"] == "1"


def test_web_bridge_factory_constructs_sqlite_store():
    with patch("praisonai_bot.kanban.sqlite_store.SQLiteKanbanStore") as mock_store:
        factory = get_kanban_store_factory()
        assert factory is not None
        store = factory()
        mock_store.assert_called_once_with()
        assert store is mock_store.return_value
