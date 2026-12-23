"""Run-result persistence retries must retain the worker's actual outcome."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from praisonai_bot.gateway.kanban_dispatcher import KanbanDispatcher
from praisonai_bot.kanban.models import TaskRun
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


def test_stale_completed_close_replay_preserves_newer_failure_count(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic stale replay", "status": "running"})
    old_run = store.start_run(task.id)
    log = tmp_path / "worker.log"
    log.write_text("first attempt ok\n", encoding="utf-8")
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 0, returncode=0)
    dispatcher._task_runs[task.id] = old_run
    dispatcher._temp_logs = {task.id: str(log)}
    close_run = store.close_run

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    monkeypatch.setattr(store, "close_run", unavailable)
    dispatcher._cleanup_completed_tasks(store)
    assert old_run in dispatcher._pending_run_closes

    # Task is reopened, a newer attempt runs, fails, and closes (clearing current_run_id).
    monkeypatch.setattr(store, "close_run", close_run)
    store.move_task(task.id, "ready")
    store.move_task(task.id, "running")
    new_run = store.start_run(task.id)
    store.close_run(new_run, "failed", error="newer failure")
    assert store.record_failure(task.id, error="newer failure") is False
    assert store.get_task(task.id).current_run_id is None
    assert store.get_task(task.id).consecutive_failures == 1

    # Replaying the older completion must close old_run without erasing newer failures.
    dispatcher._retry_pending_run_closes(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    old, new = reopened.get_runs(task.id)
    assert old.outcome == "completed"
    assert old.summary == "first attempt ok"
    assert new.outcome == "failed"
    assert reopened.get_task(task.id).current_run_id is None
    assert reopened.get_task(task.id).consecutive_failures == 1
    assert not dispatcher._pending_run_closes


def test_latest_completed_close_replay_resets_prior_failures(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic latest replay", "status": "running"})
    failed_run = store.start_run(task.id)
    store.close_run(failed_run, "failed", error="prior failure")
    assert store.record_failure(task.id, error="prior failure") is False
    assert store.get_task(task.id).consecutive_failures == 1

    latest_run = store.start_run(task.id)
    dispatcher = KanbanDispatcher()
    close_run = store.close_run

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    monkeypatch.setattr(store, "close_run", unavailable)
    assert not dispatcher._close_run_safe(store, latest_run, "completed", summary="fixed")

    monkeypatch.setattr(store, "close_run", close_run)
    dispatcher._retry_pending_run_closes(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    assert reopened.get_runs(task.id)[1].outcome == "completed"
    assert reopened.get_task(task.id).consecutive_failures == 0
    assert not dispatcher._pending_run_closes


def test_cleanup_failure_before_close_retains_retry_recovery(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic move failure", "status": "running"})
    old_run = store.start_run(task.id)
    log = tmp_path / "worker.log"
    log.write_text("finished output\n", encoding="utf-8")
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 0, returncode=0)
    dispatcher._task_runs[task.id] = old_run
    dispatcher._temp_logs = {task.id: str(log)}
    close_run = store.close_run

    def failing_move(*args, **kwargs):
        raise RuntimeError("synthetic move_task failure")

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    monkeypatch.setattr(store, "move_task", failing_move)
    monkeypatch.setattr(store, "close_run", unavailable)
    dispatcher._cleanup_completed_tasks(store)
    assert not dispatcher.running_tasks
    assert old_run in dispatcher._pending_run_closes
    assert store.get_runs(task.id)[0].ended_at is None

    # Even if a replacement attempt overwrites _task_runs[task.id], old_run still recovers.
    new_run = store.start_run(task.id)
    dispatcher._task_runs[task.id] = new_run
    monkeypatch.setattr(store, "close_run", close_run)
    dispatcher._cleanup_completed_tasks(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    old, new = reopened.get_runs(task.id)
    assert old.outcome == "failed"
    assert "synthetic move_task failure" in old.error
    assert new.ended_at is None
    assert reopened.get_task(task.id).current_run_id == new_run
    assert dispatcher._task_runs[task.id] == new_run
    assert not dispatcher._pending_run_closes


def test_cleanup_error_after_failed_close_preserves_queued_outcome(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "synthetic comment failure", "status": "running"})
    run_id = store.start_run(task.id)
    log = tmp_path / "worker.log"
    log.write_text("completed output\n", encoding="utf-8")
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 0, returncode=0)
    dispatcher._task_runs[task.id] = run_id
    dispatcher._temp_logs = {task.id: str(log)}
    close_run = store.close_run

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    def failing_comment(*args, **kwargs):
        raise RuntimeError("synthetic add_comment failure")

    monkeypatch.setattr(store, "close_run", unavailable)
    monkeypatch.setattr(store, "add_comment", failing_comment)
    dispatcher._cleanup_completed_tasks(store)
    assert dispatcher._pending_run_closes[run_id]["outcome"] == "completed"

    monkeypatch.setattr(store, "close_run", close_run)
    dispatcher._cleanup_completed_tasks(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    run = reopened.get_runs(task.id)[0]
    assert run.outcome == "completed"
    assert run.summary == "completed output"
    assert run.metadata == {"return_code": 0}
    assert not dispatcher._pending_run_closes
    assert task.id not in dispatcher._task_runs


def test_completed_successor_clears_failure_counted_after_it_started(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "successor attempt", "status": "running"})
    old_run = store.start_run(task.id)
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 7, returncode=7)
    dispatcher._task_runs[task.id] = old_run
    close_run = store.close_run
    successor = None

    def close_then_start_successor(run_id, outcome, **fields):
        nonlocal successor
        closed = close_run(run_id, outcome, **fields)
        store.move_task(task.id, "ready")
        store.move_task(task.id, "running")
        successor = store.start_run(task.id)
        return closed

    monkeypatch.setattr(store, "close_run", close_then_start_successor)
    dispatcher._cleanup_completed_tasks(store)
    assert successor is not None
    assert store.get_task(task.id).consecutive_failures == 1

    store.move_task(task.id, "done")
    close_run(successor, "completed")
    refreshed = store.get_task(task.id)
    assert refreshed.status.value == "done"
    assert refreshed.consecutive_failures == 0


def test_completed_successor_clears_reclaim_failure_counted_after_it_started(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    monkeypatch.setattr(store, "_pid_alive", lambda pid: False)
    task = store.create_task({"title": "reclaimed attempt", "status": "ready"})
    assert store.claim_task(task.id, "original", ttl_seconds=0)
    abandoned = store.start_run(task.id)

    reclaimed = store.reclaim_stale_claims_with_runs()
    assert reclaimed == {task.id: abandoned}
    assert store.claim_task(task.id, "successor", ttl_seconds=60)
    successor = store.start_run(task.id)
    store.record_failure(task.id, error="synthetic reclaimed attempt", run_id=reclaimed[task.id])
    assert store.get_task(task.id).consecutive_failures == 1
    assert store.get_task(task.id).current_run_id == successor

    store.move_task(task.id, "done")
    store.close_run(successor, "completed")
    assert store.get_task(task.id).consecutive_failures == 0
    runs = {run.id: run for run in store.get_runs(task.id)}
    assert runs[abandoned].outcome == "crashed"
    assert runs[successor].outcome == "completed"


def test_delayed_success_preserves_block_while_successor_is_in_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "active successor", "status": "running", "max_retries": 1})
    old_run = store.start_run(task.id)
    store.close_run(old_run, "failed")
    success = store.start_run(task.id)
    store.move_task(task.id, "done")
    store.move_task(task.id, "ready")
    store.move_task(task.id, "running")
    successor = store.start_run(task.id)

    assert store.record_failure(task.id, run_id=old_run) is True
    assert store.get_task(task.id).status.value == "blocked"
    store.close_run(success, "completed")

    refreshed = store.get_task(task.id)
    assert refreshed.consecutive_failures == 0
    assert refreshed.current_run_id == successor
    assert refreshed.status.value == "blocked"
    runs = {run.id: run for run in store.get_runs(task.id)}
    assert runs[success].outcome == "completed"
    assert runs[successor].ended_at is None


@pytest.mark.parametrize("manual_block", [False, True], ids=["automatic", "manual"])
def test_delayed_completed_close_reconciles_prior_failures_and_stale_circuit_break(
    tmp_path, monkeypatch, manual_block,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({
        "title": "synthetic stale circuit break",
        "status": "running",
        "max_retries": 3,
    })

    # Two failures predate the successful run.
    for idx in range(1, 3):
        prior_run = store.start_run(task.id)
        store.close_run(prior_run, "failed", error=f"prior failure {idx}")
        assert store.record_failure(task.id, error=f"prior failure {idx}") is False
    assert store.get_task(task.id).consecutive_failures == 2

    # Run A completes, but its close write fails transiently.
    run_a = store.start_run(task.id)
    log = tmp_path / "worker.log"
    log.write_text("run A succeeded\n", encoding="utf-8")
    dispatcher = KanbanDispatcher()
    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 0, returncode=0)
    dispatcher._task_runs[task.id] = run_a
    dispatcher._temp_logs = {task.id: str(log)}
    close_run = store.close_run

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic transient write failure")

    monkeypatch.setattr(store, "close_run", unavailable)
    dispatcher._cleanup_completed_tasks(store)
    assert run_a in dispatcher._pending_run_closes
    assert store.get_task(task.id).consecutive_failures == 2

    # Before Run A's close replays, task is reopened and Run B fails,
    # tripping the circuit breaker only because the two pre-A failures remained.
    monkeypatch.setattr(store, "close_run", close_run)
    store.move_task(task.id, "ready")
    store.move_task(task.id, "running")
    run_b = store.start_run(task.id)
    if manual_block:
        store.move_task(task.id, "blocked")
    store.close_run(run_b, "failed", error="run B failure")
    assert store.record_failure(task.id, error="run B failure") is True
    assert store.get_task(task.id).consecutive_failures == 3
    assert store.get_task(task.id).status.value == "blocked"

    # Replaying Run A keeps only Run B's failure and clears an automatic block.
    dispatcher._retry_pending_run_closes(store)

    reopened = SQLiteKanbanStore(board="result-retry")
    refreshed = reopened.get_task(task.id)
    assert refreshed.consecutive_failures == 1
    assert refreshed.status.value == ("blocked" if manual_block else "ready")
    assert refreshed.claim_lock is None
    runs = {r.id: r for r in reopened.get_runs(task.id)}
    assert runs[run_a].outcome == "completed"
    assert runs[run_b].outcome == "failed"
    assert not dispatcher._pending_run_closes


def test_delayed_completed_close_preserves_manual_block_and_real_post_success_block(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")

    # Case 1: Explicitly moved to blocked after stale circuit break -> keep blocked,
    # but still reconcile consecutive_failures to only post-success failures.
    manual = store.create_task({
        "title": "manual block preserved",
        "status": "running",
        "max_retries": 3,
    })
    for idx in range(2):
        r = store.start_run(manual.id)
        store.close_run(r, "failed", error=f"prior {idx}")
        store.record_failure(manual.id, error=f"prior {idx}")
    run_a = store.start_run(manual.id)
    dispatcher = KanbanDispatcher()
    close_run = store.close_run
    monkeypatch.setattr(
        store, "close_run",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("transient")),
    )
    assert not dispatcher._close_run_safe(store, run_a, "completed", summary="ok")
    monkeypatch.setattr(store, "close_run", close_run)
    run_b = store.start_run(manual.id)
    store.close_run(run_b, "failed", error="after A")
    assert store.record_failure(manual.id, error="after A") is True
    store.move_task(manual.id, "blocked")
    dispatcher._retry_pending_run_closes(store)
    manual_after = store.get_task(manual.id)
    assert manual_after.consecutive_failures == 1
    assert manual_after.status.value == "blocked"

    # Case 2: Enough post-success failures to legitimately hit max_retries -> keep blocked.
    legit = store.create_task({
        "title": "post-success block preserved",
        "status": "running",
        "max_retries": 2,
    })
    r0 = store.start_run(legit.id)
    store.close_run(r0, "failed", error="prior")
    store.record_failure(legit.id, error="prior")
    run_ok = store.start_run(legit.id)
    monkeypatch.setattr(
        store, "close_run",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("transient")),
    )
    assert not dispatcher._close_run_safe(store, run_ok, "completed", summary="ok")
    monkeypatch.setattr(store, "close_run", close_run)
    for idx in range(2):
        store.move_task(legit.id, "running")
        rf = store.start_run(legit.id)
        store.close_run(rf, "failed", error=f"after ok {idx}")
        store.record_failure(legit.id, error=f"after ok {idx}")
    assert store.get_task(legit.id).consecutive_failures == 3
    assert store.get_task(legit.id).status.value == "blocked"
    dispatcher._retry_pending_run_closes(store)
    legit_after = store.get_task(legit.id)
    assert legit_after.consecutive_failures == 2
    assert legit_after.status.value == "blocked"




def test_late_failure_does_not_reblock_after_newer_success(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "retry ordering", "status": "running", "max_retries": 1})

    old_run = store.start_run(task.id)
    store.close_run(old_run, "failed", error="original attempt")
    succeeding_run = store.start_run(task.id)
    store.close_run(succeeding_run, "completed", summary="fixed")
    store.move_task(task.id, "ready")

    assert store.record_failure(task.id, run_id=old_run) is False
    # A duplicate failure notification for the persisted successful run is stale too.
    assert store.record_failure(task.id, run_id=succeeding_run) is False
    current = store.get_task(task.id)
    assert current.status.value == "ready"
    assert current.consecutive_failures == 0

    store.move_task(task.id, "running")
    latest_run = store.start_run(task.id)
    store.close_run(latest_run, "failed", error="new failure")
    assert store.record_failure(task.id, run_id=latest_run) is True
    assert store.get_task(task.id).status.value == "blocked"


def test_concurrent_close_preserves_first_committed_outcome(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    task = store.create_task({"title": "concurrent completion", "status": "running"})
    run_id = store.start_run(task.id)
    prior_read = Event()
    prior_committed = Event()
    main_thread = get_ident()
    from_row = TaskRun.from_row

    def wait_after_read(cls, row):
        if get_ident() != main_thread and row["id"] == run_id and not row["ended_at"]:
            prior_read.set()
            assert prior_committed.wait(5)
        return from_row(row)

    monkeypatch.setattr(TaskRun, "from_row", classmethod(wait_after_read))
    with ThreadPoolExecutor(max_workers=1) as executor:
        delayed = executor.submit(store.close_run, run_id, "failed", error="late notification")
        try:
            assert prior_read.wait(5)
            winner = store.close_run(
                run_id, "completed", summary="worker finished", metadata={"return_code": 0}
            )
        finally:
            prior_committed.set()
        assert delayed.result(timeout=5) == winner

    reopened = SQLiteKanbanStore(board="result-retry")
    assert reopened.get_runs(task.id) == [winner]
    assert winner.outcome == "completed"
    assert winner.summary == "worker finished"
    assert winner.metadata == {"return_code": 0}
    close_events = [event for event in reopened.list_events() if event.event_type == "run_closed"]
    assert len(close_events) == 1
    assert close_events[0].data == {"run_id": run_id, "outcome": "completed"}


@pytest.mark.parametrize("successor_outcome", ["completed", "failed"])
def test_delayed_reclaim_failure_cannot_interrupt_successor(
    tmp_path, monkeypatch, successor_outcome,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    monkeypatch.setattr(store, "_pid_alive", lambda pid: False)
    task = store.create_task({"title": "retry ownership", "status": "ready", "max_retries": 1})

    assert store.claim_task(task.id, "original", ttl_seconds=0)
    original = store.start_run(task.id)
    assert store.reclaim_stale_claims_with_runs() == {task.id: original}
    assert store.claim_task(task.id, "successor", ttl_seconds=60)
    successor = store.start_run(task.id)

    assert store.record_failure(task.id, run_id=original) is False
    running = store.get_task(task.id)
    assert running.status.value == "running"
    assert running.claim_lock == "successor"
    assert running.current_run_id == successor
    assert running.consecutive_failures == 1

    store.close_run(successor, successor_outcome)
    if successor_outcome == "completed":
        assert store.get_task(task.id).consecutive_failures == 0
    else:
        assert store.record_failure(task.id, run_id=successor) is True
        assert store.get_task(task.id).status.value == "blocked"


def test_late_dispatcher_failure_cannot_release_same_worker_successor(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    store = SQLiteKanbanStore(board="result-retry")
    monkeypatch.setattr(store, "_pid_alive", lambda pid: False)
    task = store.create_task({"title": "stale dispatcher worker", "status": "ready", "max_retries": 1})
    dispatcher = KanbanDispatcher()

    assert store.claim_task(task.id, dispatcher.worker_id, ttl_seconds=0)
    original = store.start_run(task.id)
    assert store.reclaim_stale_claims_with_runs() == {task.id: original}
    assert store.claim_task(task.id, dispatcher.worker_id, ttl_seconds=60)
    successor = store.start_run(task.id)

    dispatcher.running_tasks[task.id] = SimpleNamespace(poll=lambda: 7, returncode=7)
    dispatcher._task_runs[task.id] = original
    dispatcher._cleanup_completed_tasks(store)

    running = store.get_task(task.id)
    assert running.status.value == "running"
    assert running.claim_lock == dispatcher.worker_id
    assert running.current_run_id == successor
    assert running.consecutive_failures == 1
