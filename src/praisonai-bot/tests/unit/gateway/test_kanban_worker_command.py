"""The command of a kanban worker must be one that `praisonai-code run` accepts."""
import asyncio
import subprocess
import sys

import pytest

from praisonai_bot.gateway.kanban_dispatcher import KanbanDispatcher
from praisonai_bot.kanban.models import Task
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore


@pytest.mark.parametrize("found", ["/bin/praisonai-code", None])
def test_the_card_is_passed_as_the_prompt_argument(monkeypatch, found):
    monkeypatch.setattr("shutil.which", lambda name: found)
    command = KanbanDispatcher()._build_execution_command(Task(id="t", title="Tidy", body="Do it"))
    start = [found] if found else [sys.executable, "-m", "praisonai_code"]
    assert command == [*start, "run", "--output", "json", "Task: Tidy\n\nDetails: Do it"]


def test_the_command_line_of_praisonai_code_accepts_it(tmp_path, monkeypatch):
    pytest.importorskip("praisonai_code")
    monkeypatch.setattr("shutil.which", lambda name: None)
    command = KanbanDispatcher()._build_execution_command(Task(id="t", title="Tidy", body="Do it"))
    # --dry-run reads all arguments and then ends without a model request.
    command.insert(command.index("run") + 1, "--dry-run")
    result = subprocess.run(
        command, cwd=tmp_path, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=50,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_worker_does_not_wait_for_the_stdin_of_the_gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    store = SQLiteKanbanStore()
    store.create_task({"id": "t1", "title": "Tidy", "status": "ready", "workspace_kind": "default"})
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda task: [
        sys.executable, "-c", "import sys; assert sys.stdin.read() == ''; print('done')",
    ]
    started = {}
    popen = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.update(k) or popen(*a, **k))

    async def main():
        await dispatcher.dispatch_once()
        await asyncio.to_thread(dispatcher.running_tasks["t1"].wait, 30)
        await dispatcher.dispatch_once()

    asyncio.run(main())
    assert started["stdin"] == subprocess.DEVNULL
    assert store.get_task("t1").status.value == "done"


def _worker_env(store, task_id, monkeypatch):
    """The environment a worker of ``task_id`` is started with."""
    dispatcher, started = KanbanDispatcher(), {}

    class _Process:
        def __init__(self, *args, **kwargs):
            started.update(kwargs)

    monkeypatch.setattr(subprocess, "Popen", _Process)
    assert asyncio.run(dispatcher._spawn_worker(store.get_task(task_id), store))
    return started["env"]


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.delenv("PRAISONAI_KANBAN_ALLOW_RULES", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_SERVED", raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    return SQLiteKanbanStore()


def test_a_card_of_the_operator_keeps_their_allow_rules(store, monkeypatch):
    task = store.create_task({"title": "Tidy", "status": "ready"})
    monkeypatch.setenv("PRAISONAI_KANBAN_SERVED", "1")  # left over in the gateway's own environment
    assert "PRAISONAI_KANBAN_SERVED" not in _worker_env(store, task.id, monkeypatch)


def test_a_card_made_by_a_bot_or_server_does_not(store, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", False)
    task = store.create_task({"title": "Tidy", "status": "ready"})
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)  # the gateway may be another process
    store.update_task(task.id, {"metadata": {}, "status": "ready"})
    assert _worker_env(store, task.id, monkeypatch)["PRAISONAI_KANBAN_SERVED"] == "1"

    monkeypatch.setenv("PRAISONAI_KANBAN_ALLOW_RULES", "true")
    assert "PRAISONAI_KANBAN_SERVED" not in _worker_env(store, task.id, monkeypatch)


def test_a_deleted_card_leaves_no_mark(store, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", False)
    store.create_task({"id": "x", "title": "Tidy", "status": "ready"})
    store.delete_task("x")
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    store.create_task({"id": "x", "title": "Tidy", "status": "ready"})
    assert "PRAISONAI_KANBAN_SERVED" not in _worker_env(store, "x", monkeypatch)


def test_a_card_made_in_a_chat_does_not(store, monkeypatch):
    from praisonaiagents.session.context import clear_session_context, set_session_context

    token = set_session_context(platform="telegram", chat_id="100")
    try:
        task = store.create_task({"title": "Tidy", "status": "ready"})
    finally:
        clear_session_context(token)
    assert _worker_env(store, task.id, monkeypatch)["PRAISONAI_KANBAN_SERVED"] == "1"
