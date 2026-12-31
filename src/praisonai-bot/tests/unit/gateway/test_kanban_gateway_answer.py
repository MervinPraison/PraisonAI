"""TRI-32b: Run kanban cards in the gateway (opt-in) and send only the clean answer."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import praisonaiagents.scheduler as scheduler_pkg
from praisonaiagents.scheduler import FileScheduleStore
from praisonaiagents.secrets import register_secret_for_redaction
from praisonaiagents.session.context import clear_session_context, set_session_context
from praisonai_bot.bots import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.gateway import kanban_delivery, kanban_dispatcher
from praisonai_bot.gateway.kanban_delivery import _outcome_text, deliver_outcomes
from praisonai_bot.gateway.kanban_dispatcher import (
    KanbanDispatcher,
    _is_dispatcher_enabled,
    is_dispatcher_running,
    start_kanban_dispatcher,
    stop_kanban_dispatcher,
)
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore
from praisonai_bot.scheduler import _handoff


class _Bot:
    def __init__(self, platform: str = "telegram"):
        self.platform = platform
        self.is_running = True
        self.sent = []

    async def send_message(self, channel_id, text, thread_id=None):
        self.sent.append((channel_id, thread_id, text))
        return SimpleNamespace(message_id="1")


def _gateway(**bots):
    gw = WebSocketGateway()
    gw._channel_bots.update(bots)
    gw._scheduled_outbox = OutboundQueue(
        _handoff.outbox_path(), backoff=BackoffPolicy(initial_ms=0)
    )
    gw._scheduler_task = SimpleNamespace(done=lambda: False)
    return gw


@contextmanager
def _chat(platform: str = "telegram", chat_id: str = "100", **kwargs):
    token = set_session_context(platform=platform, chat_id=chat_id, **kwargs)
    try:
        yield
    finally:
        clear_session_context(token)


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.delenv("PRAISONAI_KANBAN_DISPATCH", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_ALLOW_RULES", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_SERVED", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kanban_delivery, "_SETTLE_SECONDS", 0)
    monkeypatch.setattr(
        scheduler_pkg, "get_default_store", lambda: FileScheduleStore(str(tmp_path / "jobs.json"))
    )


@pytest.mark.parametrize("value", [None, "", "0", "false", "no", "off", "random"])
def test_dispatcher_is_opt_in_disabled_by_default(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("PRAISONAI_KANBAN_DISPATCH", raising=False)
    else:
        monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", value)
    assert _is_dispatcher_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_dispatcher_enables_only_when_explicitly_opted_in(monkeypatch, value):
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", value)
    assert _is_dispatcher_enabled() is True


def test_start_kanban_dispatcher_does_not_start_without_opt_in(monkeypatch):
    monkeypatch.delenv("PRAISONAI_KANBAN_DISPATCH", raising=False)

    async def main():
        await stop_kanban_dispatcher()
        await start_kanban_dispatcher(poll_interval=60.0)
        assert is_dispatcher_running() is False

    asyncio.run(main())


def test_start_kanban_dispatcher_starts_and_stops_when_opted_in(monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "1")
    monkeypatch.setattr(KanbanDispatcher, "dispatch_once", lambda self: asyncio.sleep(0, result=0))

    async def main():
        await stop_kanban_dispatcher()
        try:
            await start_kanban_dispatcher(poll_interval=60.0)
            assert is_dispatcher_running() is True
        finally:
            await stop_kanban_dispatcher()
        assert is_dispatcher_running() is False

    asyncio.run(main())


def test_disabling_opt_in_reaps_inflight_worker_without_spawning_new_cards(monkeypatch):
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "1")
    store = SQLiteKanbanStore()
    with _chat(chat_id="555"):
        first = store.create_task({"title": "First", "status": "ready", "workspace_kind": "default"})
    script = "import json; print(json.dumps({'result': 'First done', 'status': 'ok'}))"
    monkeypatch.setattr(
        KanbanDispatcher,
        "_build_execution_command",
        lambda self, t: [sys.executable, "-c", script],
    )

    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)

    async def main():
        await deliver_outcomes(gw)
        assert first.id in gw._kanban_dispatcher.running_tasks
        await asyncio.to_thread(gw._kanban_dispatcher.running_tasks[first.id].wait, 30)

        # Operator disables dispatch and a second card arrives: first still finishes
        # and delivers, second is never claimed or run.
        monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "0")
        with _chat(chat_id="555"):
            second = store.create_task({"title": "Second", "status": "ready", "workspace_kind": "default"})
        await deliver_outcomes(gw)
        return second

    second = asyncio.run(main())
    assert store.get_task(first.id).status.value == "done"
    assert store.get_task(second.id).status.value == "ready"
    assert bot.sent == [("555", None, "First is done\n\nFirst done")]


def test_terminate_unowned_cleans_up_both_stdout_and_stderr_temp_logs(tmp_path):
    store = SQLiteKanbanStore()
    task = store.create_task({"id": "unown1", "title": "Job", "status": "ready", "workspace_kind": "default"})
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda t: [sys.executable, "-c", "import time; time.sleep(30)"]

    async def main():
        assert await dispatcher.dispatch_once() == 1
        out_path = dispatcher._temp_logs["unown1"]
        err_path = dispatcher._temp_err_logs["unown1"]
        assert os.path.exists(out_path) and os.path.exists(err_path)
        store.release_claim("unown1", dispatcher.worker_id)
        dispatcher._heartbeat_children(store)
        assert not os.path.exists(out_path)
        assert not os.path.exists(err_path)
        assert "unown1" not in dispatcher._temp_logs
        assert "unown1" not in dispatcher._temp_err_logs

    asyncio.run(main())


def test_gateway_never_dispatches_cards_without_opt_in(monkeypatch):
    store = SQLiteKanbanStore()
    with _chat():
        task = store.create_task({"title": "Check status", "status": "ready"})

    spawned = []
    monkeypatch.setattr(
        KanbanDispatcher,
        "_build_execution_command",
        lambda self, t: spawned.append(t.id) or [sys.executable, "-c", "print('ok')"],
    )

    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    asyncio.run(deliver_outcomes(gw))

    assert spawned == []
    assert store.get_task(task.id).status.value == "ready"
    assert bot.sent == []


def test_gateway_runs_card_when_opted_in_and_sends_only_the_answer(monkeypatch):
    """End-to-end: opt-in gateway runs a chat card, strips stderr/JSON noise, sends only the answer."""
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "1")
    store = SQLiteKanbanStore()
    with _chat(chat_id="4242"):
        task = store.create_task({
            "title": "Math",
            "body": "What is 6*7?",
            "status": "ready",
            "workspace_kind": "default",
        })

    # Simulate realistic `praisonai-code run --output json` output:
    # >500 chars of stderr noise (upgrade banner, warnings, logs) + JSON envelope on stdout.
    worker_script = (
        "import json, os, sys\n"
        "assert sys.stdin.read() == ''\n"
        "assert os.environ.get('PRAISONAI_KANBAN_SERVED') == '1'\n"
        "sys.stderr.write('A newer PraisonAI is available: 0.3.17 -> 4.14.0. Run: praisonai upgrade\\n')\n"
        "sys.stderr.write('/app/resolver.py:719: UserWarning: Unknown config key\\n  self._validate(data)\\n')\n"
        "sys.stderr.write('2026-12-31 21:42:42,379 - WARNING - ' + 'noise ' * 100 + '\\n')\n"
        "sys.stdout.write(json.dumps({'result': 'The answer is 42.', 'status': 'ok'}) + '\\n')\n"
    )
    monkeypatch.setattr(
        KanbanDispatcher,
        "_build_execution_command",
        lambda self, t: [sys.executable, "-c", worker_script],
    )

    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)

    async def run_gateway():
        gw._start_scheduler_tick(interval=0.05)
        try:
            async def wait_sent():
                while not bot.sent:
                    await asyncio.sleep(0.02)

            await asyncio.wait_for(wait_sent(), 15)
        finally:
            gw._scheduler_task.cancel()
            try:
                await gw._scheduler_task
            except asyncio.CancelledError:
                pass

    asyncio.run(run_gateway())

    assert store.get_task(task.id).status.value == "done"
    runs = store.get_runs(task.id)
    assert len(runs) == 1
    assert runs[0].summary == "The answer is 42."
    assert bot.sent == [("4242", None, "Math is done\n\nThe answer is 42.")]
    # Neither stderr noise nor JSON envelope leaked into comments or chat.
    for comment in store.get_comments(task.id):
        assert "UserWarning" not in comment.text
        assert "A newer PraisonAI" not in comment.text
        assert '{"result"' not in comment.text


def test_dispatcher_separates_stderr_and_cleans_up_temp_files(monkeypatch):
    store = SQLiteKanbanStore()
    task = store.create_task({
        "id": "sep1",
        "title": "Clean",
        "status": "ready",
        "workspace_kind": "default",
    })
    script = (
        "import json, sys\n"
        "sys.stderr.write('STDERR_NOISE_SHOULD_NEVER_APPEAR\\n' * 30)\n"
        "sys.stdout.write('stray banner\\n')\n"
        "sys.stdout.write(json.dumps({'result': '\\x1b[32mOnly the answer\\x1b[0m', 'status': 'ok'}) + '\\n')\n"
    )
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda t: [sys.executable, "-c", script]

    async def main():
        assert await dispatcher.dispatch_once() == 1
        out_path = dispatcher._temp_logs["sep1"]
        err_path = dispatcher._temp_err_logs["sep1"]
        await asyncio.to_thread(dispatcher.running_tasks["sep1"].wait, 30)
        await dispatcher.dispatch_once()
        assert not os.path.exists(out_path)
        assert not os.path.exists(err_path)

    asyncio.run(main())
    assert store.get_task("sep1").status.value == "done"
    run = store.get_runs("sep1")[0]
    assert run.summary == "Only the answer"
    assert "STDERR_NOISE" not in run.summary
    assert "stray banner" not in run.summary


def test_dispatcher_failed_json_worker_uses_concise_stderr_reason(monkeypatch):
    store = SQLiteKanbanStore()
    task = store.create_task({
        "id": "fail1",
        "title": "Broken",
        "status": "ready",
        "max_retries": 1,
        "workspace_kind": "default",
    })
    script = (
        "import json, sys\n"
        "sys.stderr.write('A newer PraisonAI is available: 0.3.17 -> 4.14.0\\n')\n"
        "sys.stderr.write('Traceback (most recent call last):\\n')\n"
        "sys.stderr.write('  File \"/internal/secret/path.py\", line 99, in run\\n')\n"
        "sys.stderr.write('    raise RuntimeError(\"missing API key\")\\n')\n"
        "sys.stderr.write('RuntimeError: missing API key\\n')\n"
        "sys.stdout.write(json.dumps({'result': None, 'status': 'failed'}) + '\\n')\n"
        "sys.exit(1)\n"
    )
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda t: [sys.executable, "-c", script]

    async def main():
        assert await dispatcher.dispatch_once() == 1
        await asyncio.to_thread(dispatcher.running_tasks["fail1"].wait, 30)
        await dispatcher.dispatch_once()

    asyncio.run(main())
    assert store.get_task("fail1").status.value == "blocked"
    run = store.get_runs("fail1")[0]
    assert "Traceback" not in run.error
    assert "/internal/secret/path.py" not in run.error
    assert '{"result"' not in run.error
    assert "missing API key" in run.error


def test_delivery_strips_chrome_ansi_json_and_tracebacks():
    bot = _Bot("telegram")

    # 1. Raw JSON envelope with leading CLI banners/warnings
    noisy_done = (
        "A newer PraisonAI is available: 0.3.17 -> 4.14.0. Run: praisonai upgrade\n"
        "/app/resolver.py:719: UserWarning: Unknown config key 'provider'\n"
        "  self._validate(data, str(config_path))\n"
        '{"result": "\\u001b[32m14 tests pass\\u001b[0m", "status": "ok"}\n'
    )
    assert _outcome_text(
        {"title": "Fix login", "status": "done", "detail": noisy_done}, bot
    ) == "Fix login is done\n\n14 tests pass"

    # 2. Rich box-framed plain output with ANSI escapes
    rich_box = (
        "╭─ Response ──────────╮\n"
        "│ \x1b[1mAll checks green\x1b[0m │\n"
        "╰─────────────────────╯\n"
    )
    assert _outcome_text(
        {"title": "CI", "status": "done", "detail": rich_box}, bot
    ) == "CI is done\n\nAll checks green"

    # 3. Blocked card with raw traceback does not leak stack frames or file paths
    tb = (
        "exit code 1: Traceback (most recent call last):\n"
        '  File "/Users/op/secret/app.py", line 42, in main\n'
        "    boom()\n"
        "ValueError: invalid token format\n"
    )
    delivered = _outcome_text({"title": "Sync", "status": "blocked", "detail": tb}, bot)
    assert "Traceback" not in delivered
    assert "/Users/op/secret/app.py" not in delivered
    assert delivered == "Sync is blocked\n\nValueError: invalid token format"


def test_delivery_redacts_secret_inside_json_envelope_before_cut():
    secret = "kanban-json-secret-0123456789"
    register_secret_for_redaction(secret)
    envelope = json.dumps({"result": "x" * 465 + secret + "y" * 500, "status": "ok"})
    text = _outcome_text(
        {"title": "Fix login", "status": "done", "detail": envelope}, _Bot("telegram")
    )
    assert len(text) <= 500
    assert secret[:8] not in text
    assert '{"result"' not in text


def test_gateway_stop_shuts_down_kanban_dispatcher_workers_runs_and_temp_files(monkeypatch):
    """WebSocketGateway.stop() shuts down _kanban_dispatcher, terminates workers, closes runs, and removes temp logs."""
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "1")
    store = SQLiteKanbanStore()
    with _chat(chat_id="777"):
        task = store.create_task({
            "id": "stop1",
            "title": "Long running job",
            "status": "ready",
            "workspace_kind": "default",
        })

    monkeypatch.setattr(
        KanbanDispatcher,
        "_build_execution_command",
        lambda self, t: [sys.executable, "-c", "import time; time.sleep(60)"],
    )

    gw = _gateway(telegram=_Bot("telegram"))
    gw._is_running = True

    shutdown_called = []
    orig_shutdown = KanbanDispatcher._shutdown

    async def spy_shutdown(self, timeout=30.0):
        shutdown_called.append(timeout)
        return await orig_shutdown(self, timeout=timeout)

    monkeypatch.setattr(KanbanDispatcher, "_shutdown", spy_shutdown)

    async def main():
        await deliver_outcomes(gw)
        dispatcher = gw._kanban_dispatcher
        assert dispatcher is not None
        assert task.id in dispatcher.running_tasks
        proc = dispatcher.running_tasks[task.id]
        out_path = dispatcher._temp_logs[task.id]
        err_path = dispatcher._temp_err_logs[task.id]
        assert proc.poll() is None
        assert os.path.exists(out_path) and os.path.exists(err_path)

        await gw.stop(drain_timeout=0.0)

        assert gw._kanban_dispatcher is None
        assert len(shutdown_called) == 1
        assert proc.poll() is not None
        assert not dispatcher.running_tasks
        assert not os.path.exists(out_path)
        assert not os.path.exists(err_path)

    asyncio.run(main())

    runs = store.get_runs(task.id)
    assert len(runs) == 1
    assert runs[0].ended_at is not None
    assert runs[0].outcome == "failed"
    assert "shutdown" in (runs[0].error or "").lower()


def test_gateway_stop_also_stops_global_kanban_dispatcher(monkeypatch):
    """WebSocketGateway.stop() stops the global kanban dispatcher if it was started."""
    monkeypatch.setenv("PRAISONAI_KANBAN_DISPATCH", "1")
    monkeypatch.setattr(KanbanDispatcher, "dispatch_once", lambda self: asyncio.sleep(0, result=0))

    gw = _gateway(telegram=_Bot("telegram"))
    gw._is_running = True

    async def main():
        await stop_kanban_dispatcher()
        await start_kanban_dispatcher(poll_interval=60.0)
        assert is_dispatcher_running() is True
        await gw.stop(drain_timeout=0.0)
        assert is_dispatcher_running() is False

    asyncio.run(main())


def test_dispatcher_failed_non_json_stdout_stores_cleaned_error_reason():
    """Non-JSON failure stdout with banner and long traceback stores concise cleaned error reason."""
    store = SQLiteKanbanStore()
    store.create_task({
        "id": "nonjson1",
        "title": "Crash on stdout",
        "status": "ready",
        "max_retries": 1,
        "workspace_kind": "default",
    })
    # >500 chars of banner/warning/stack frames before the actual exception line on stdout.
    frames = "".join(
        f'  File "/internal/secret/module_{i}.py", line {10 + i}, in step_{i}\n'
        f'    call_next_layer_with_long_name_{i}()\n'
        for i in range(10)
    )
    script = (
        "import sys\n"
        "sys.stdout.write('A newer PraisonAI is available: 0.3.17 -> 4.14.0. Run: praisonai upgrade\\n')\n"
        "sys.stdout.write('/app/resolver.py:719: UserWarning: Unknown config key\\n  self._validate(data)\\n')\n"
        "sys.stdout.write('Traceback (most recent call last):\\n')\n"
        f"sys.stdout.write({frames!r})\n"
        "sys.stdout.write('ValueError: invalid provider credentials\\n')\n"
        "sys.exit(1)\n"
    )
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda t: [sys.executable, "-c", script]

    async def main():
        assert await dispatcher.dispatch_once() == 1
        await asyncio.to_thread(dispatcher.running_tasks["nonjson1"].wait, 30)
        await dispatcher.dispatch_once()

    asyncio.run(main())

    assert store.get_task("nonjson1").status.value == "blocked"
    run = store.get_runs("nonjson1")[0]
    assert run.error == "exit code 1: ValueError: invalid provider credentials"
    assert "Traceback" not in run.error
    assert "/internal/secret/" not in run.error
    assert "A newer PraisonAI" not in run.error
    assert "UserWarning" not in run.error
    for comment in store.get_comments("nonjson1"):
        assert "Traceback" not in comment.text
        assert "/internal/secret/" not in comment.text
        assert "ValueError: invalid provider credentials" in comment.text


def test_dispatcher_failed_chrome_only_stdout_falls_back_to_stderr_reason():
    """When non-JSON failure stdout only contains CLI banners, fall back to cleaned stderr reason."""
    store = SQLiteKanbanStore()
    store.create_task({
        "id": "chrome1",
        "title": "Banner stdout stderr boom",
        "status": "ready",
        "max_retries": 1,
        "workspace_kind": "default",
    })
    script = (
        "import sys\n"
        "sys.stdout.write('A newer PraisonAI is available: 0.3.17 -> 4.14.0\\n')\n"
        "sys.stderr.write('Traceback (most recent call last):\\n')\n"
        "sys.stderr.write('  File \"/secret/runner.py\", line 8, in main\\n')\n"
        "sys.stderr.write('RuntimeError: upstream 503\\n')\n"
        "sys.exit(2)\n"
    )
    dispatcher = KanbanDispatcher()
    dispatcher._get_kanban_store = lambda: store
    dispatcher._build_execution_command = lambda t: [sys.executable, "-c", script]

    async def main():
        assert await dispatcher.dispatch_once() == 1
        await asyncio.to_thread(dispatcher.running_tasks["chrome1"].wait, 30)
        await dispatcher.dispatch_once()

    asyncio.run(main())

    assert store.get_task("chrome1").status.value == "blocked"
    run = store.get_runs("chrome1")[0]
    assert run.error == "exit code 2: RuntimeError: upstream 503"
    assert "A newer PraisonAI" not in run.error
    assert "/secret/runner.py" not in run.error
