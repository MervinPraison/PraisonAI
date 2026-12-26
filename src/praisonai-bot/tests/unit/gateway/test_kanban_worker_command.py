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
    assert command == [*start, "run", "Task: Tidy\n\nDetails: Do it"]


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
