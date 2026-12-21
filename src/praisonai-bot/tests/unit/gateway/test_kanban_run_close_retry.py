"""Run-result persistence retries must retain the worker's actual outcome."""

from types import SimpleNamespace

import pytest

from praisonai_bot.gateway.kanban_dispatcher import KanbanDispatcher
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


@pytest.mark.parametrize("return_code", [0, 7])
@pytest.mark.parametrize("write_failures", [1, 2])
def test_completed_worker_close_retry_preserves_result(
    tmp_path, monkeypatch, return_code, write_failures,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic worker", "status": "running"})
    run_id = store.start_run(task.id)
    log = tmp_path / "worker.log"
    log.write_text("synthetic output\n", encoding="utf-8")
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(
        poll=lambda: return_code, returncode=return_code,
    )
    dispatcher._task_runs[task.id] = run_id
    dispatcher._temp_logs = {task.id: str(log)}
    close_run = store.close_run
    attempts = []

    def transient_close(run_id, outcome, **fields):
        attempts.append((outcome, fields))
        if len(attempts) <= write_failures:
            raise RuntimeError("synthetic transient write failure")
        return close_run(run_id, outcome, **fields)

    monkeypatch.setattr(store, "close_run", transient_close)
    dispatcher._cleanup_completed_tasks(store)
    assert not dispatcher.running_tasks
    assert store.get_runs(task.id)[0].ended_at is None
    for _ in range(write_failures):
        dispatcher._cleanup_completed_tasks(store)

    # Reopen the real database: the result must survive beyond dispatcher memory.
    reopened = SQLiteKanbanStore(board="result-retry")
    run = reopened.get_runs(task.id)[0]
    assert run.outcome == ("completed" if return_code == 0 else "failed")
    assert run.metadata == {"return_code": return_code}
    assert run.summary == ("synthetic output" if return_code == 0 else "")
    assert run.error == (
        "" if return_code == 0 else "exit code 7: synthetic output\n"
    )
    assert all(attempt == attempts[0] for attempt in attempts)
    assert reopened.get_task(task.id).consecutive_failures == (0 if return_code == 0 else 1)
    assert task.id not in dispatcher._task_runs


@pytest.mark.parametrize("outcome", ["failed", "blocked"])
def test_old_run_close_retry_does_not_replace_new_attempt(tmp_path, monkeypatch, outcome):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic retry", "status": "running"})
    old_run = store.start_run(task.id)
    dispatcher = KanbanDispatcher()
    close_run = store.close_run

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    monkeypatch.setattr(store, "close_run", unavailable)
    assert not dispatcher._close_run_safe(store, old_run, outcome, error="original failure")
    # A caller may discard the task mapping, or replace it with the next attempt.
    new_run = store.start_run(task.id)
    dispatcher._task_runs[task.id] = new_run
    monkeypatch.setattr(store, "close_run", close_run)
    dispatcher._retry_pending_run_closes(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    old, new = reopened.get_runs(task.id)
    assert old.outcome == outcome
    assert old.error == "original failure"
    assert new.ended_at is None
    assert reopened.get_task(task.id).current_run_id == new_run
    assert dispatcher._task_runs[task.id] == new_run
    assert not dispatcher._pending_run_closes
