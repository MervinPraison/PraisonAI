"""A kanban task created in a chat reports its outcome there, once (#6045)."""

import asyncio
import json
import sqlite3
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

import praisonaiagents.scheduler as scheduler_pkg
from praisonaiagents.scheduler import FileScheduleStore
from praisonaiagents.secrets import register_secret_for_redaction
from praisonaiagents.session.context import clear_session_context, set_session_context
from praisonai_bot.bots import OutboundQueue
from praisonai_bot.bots._resilience import BackoffPolicy
from praisonai_bot.gateway import kanban_delivery
from praisonai_bot.gateway.kanban_delivery import deliver_outcomes
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.kanban.sqlite_store import SQLiteKanbanStore
from praisonai_bot.scheduler import _handoff


class _Bot:
    def __init__(self, platform, fail_times=0):
        self.platform, self.is_running, self.fail_times = platform, True, fail_times
        self.sent = []

    async def send_message(self, channel_id, text, thread_id=None):
        if self.fail_times:
            self.fail_times -= 1
            raise RuntimeError("not connected")
        self.sent.append((channel_id, thread_id, text))
        return SimpleNamespace(message_id="1")


def _gateway(**bots):
    gw = WebSocketGateway()
    gw._channel_bots.update(bots)
    gw._scheduled_outbox = OutboundQueue(_handoff.outbox_path(), backoff=BackoffPolicy(initial_ms=0))
    gw._scheduler_task = SimpleNamespace(done=lambda: False)
    return gw


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("PRAISONAI_KANBAN_DB", str(tmp_path / "kanban.db"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(kanban_delivery, "_SETTLE_SECONDS", 0)


@pytest.fixture
def store(home):
    return SQLiteKanbanStore()


@contextmanager
def _chat(platform="telegram", chat_id="100", **kwargs):
    token = set_session_context(platform=platform, chat_id=chat_id, **kwargs)
    try:
        yield
    finally:
        clear_session_context(token)


def _create(store, title="Fix login", **data):
    with _chat():
        return store.create_task({"title": title, **data})


def _origins(store):
    with closing(sqlite3.connect(store.db_path)) as conn:
        return [json.loads(row[0]) for row in conn.execute("SELECT origin FROM task_origins")]


def _finish(store, task, status="done", **run):
    """The order in which the dispatcher ends a run."""
    run_id = store.start_run(task.id)
    store.move_task(task.id, status)
    store.close_run(run_id, "completed" if status == "done" else "blocked", **run)


def test_origin_keeps_thread_and_account(store):
    with _chat(thread_id="7", account="work", user_id="5", user_name="ann"):
        store.create_task({"title": "t"})
    assert _origins(store) == [{
        "channel": "telegram", "channel_id": "100", "thread_id": "7", "account": "work",
        "user_id": "5", "user_name": "ann",
    }]


@pytest.mark.parametrize("context", [
    {}, {"platform": "telegram", "chat_id": ""}, {"platform": "", "chat_id": "100"},
])
def test_no_chat_no_origin(store, context):
    """The caller's data cannot name a chat either."""
    data = {
        "title": "t", "status": "done", "platform": "telegram", "chat_id": "1",
        "origin": {"channel": "telegram", "channel_id": "1"},
    }
    if context:
        with _chat(**context):
            store.create_task(data)
    else:
        store.create_task(data)
    assert _origins(store) == [] and store.pending_outcomes() == []


def test_repeated_create_keeps_the_first_origin(store):
    for chat_id in ("100", "200"):
        with _chat(chat_id=chat_id):
            store.create_task({"title": "t"}, idempotency_key="k")
    assert [origin["channel_id"] for origin in _origins(store)] == ["100"]


def test_origin_is_not_part_of_the_task(store):
    with _chat(chat_id="chat-4711"):
        created = store.create_task({"title": "t"})
    for task in (created, store.get_task(created.id), *store.list_tasks()):
        assert "chat-4711" not in json.dumps(task.to_dict())
    assert "chat-4711" not in json.dumps([event.data for event in store.list_events()])


def test_deleted_task_leaves_no_origin(store):
    store.delete_task(_create(store).id)
    assert _origins(store) == []


@pytest.mark.parametrize("status, run, text", [
    ("done", {"summary": "14 tests pass"}, "Fix login is done\n\n14 tests pass"),
    ("blocked", {"error": "merge conflict"}, "Fix login is blocked\n\nmerge conflict"),
])
def test_outcome_is_sent_once_to_its_chat(store, status, run, text):
    with _chat(chat_id="200"):
        other = store.create_task({"title": "Other"})
    _finish(store, _create(store), status, **run)
    _finish(store, other, summary="ok")
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    asyncio.run(deliver_outcomes(gw))
    assert bot.sent == [("100", None, text), ("200", None, "Other is done\n\nok")]

    asyncio.run(deliver_outcomes(gw))
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    assert len(bot.sent) == 2 and store.pending_outcomes() == []


def test_only_the_failure_that_blocks_the_task_is_reported(store):
    task = _create(store, max_retries=2)
    for error in ("first", "second"):
        assert store.pending_outcomes() == []
        run_id = store.start_run(task.id)
        store.close_run(run_id, "failed", error=error)
        store.record_failure(task.id, error=error, run_id=run_id)
    assert [(o["status"], o["detail"]) for o in store.pending_outcomes()] == [("blocked", "second")]


def test_gateway_that_died_before_marking_does_not_send_again(store):
    _finish(store, _create(store), summary="ok")
    bot = _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("UPDATE task_origins SET notified = NULL")
        conn.commit()
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    assert len(bot.sent) == 1 and store.pending_outcomes() == []


def test_thread_and_account_of_the_chat_are_used(store):
    with _chat(thread_id="7", account="work"):
        task = store.create_task({"title": "t"})
    _finish(store, task, summary="ok")
    work, other = _Bot("telegram"), _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(work=work, telegram=other)))
    assert work.sent == [("100", "7", "t is done\n\nok")] and other.sent == []


def test_nothing_is_sent_while_a_run_is_open(store):
    task = _create(store)
    run_id = store.start_run(task.id)
    store.move_task(task.id, "done")
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    asyncio.run(deliver_outcomes(gw))
    assert bot.sent == []
    store.close_run(run_id, "completed", summary="ok")
    asyncio.run(deliver_outcomes(gw))
    assert bot.sent == [("100", None, "Fix login is done\n\nok")]


def test_summary_saved_just_after_the_move_is_in_the_only_message(store, monkeypatch):
    """``kanban_complete`` moves a task without a run first, then records the run."""
    task = _create(store)
    store.move_task(task.id, "done")
    pending = SQLiteKanbanStore.pending_outcomes

    def then_record(self):
        found = pending(self)
        if not store.get_runs(task.id):
            store.record_run(task.id, "completed", summary="14 tests pass")
        return found

    monkeypatch.setattr(SQLiteKanbanStore, "pending_outcomes", then_record)
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    for _ in range(3):
        asyncio.run(deliver_outcomes(gw))
    assert bot.sent == [("100", None, "Fix login is done\n\n14 tests pass")]


def test_task_finished_again_with_a_new_run_is_sent_again(store):
    task = _create(store)
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    for summary in ("first", "second"):
        store.move_task(task.id, "ready")
        _finish(store, task, summary=summary)
        asyncio.run(deliver_outcomes(gw))
    assert [text for _, _, text in bot.sent] == [
        "Fix login is done\n\nfirst", "Fix login is done\n\nsecond",
    ]


def test_without_a_run_the_last_comment_is_used(store):
    task = _create(store)
    store.move_task(task.id, "blocked")  # as ``kanban_block`` does
    store.add_comment(task.id, "agent", "earlier")
    store.add_comment(task.id, "agent", "Blocked: needs a key")
    bot = _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    assert bot.sent == [("100", None, "Fix login is blocked\n\nBlocked: needs a key")]


def test_run_without_a_result_uses_only_a_comment_made_after_the_end(store):
    task = _create(store)
    _finish(store, task)
    store.move_task(task.id, "ready")
    store.add_comment(task.id, "agent", "Task attempt failed (will retry)")
    store.move_task(task.id, "blocked")
    assert [outcome["detail"] for outcome in store.pending_outcomes()] == [""]
    store.add_comment(task.id, "agent", "Blocked: needs a key")
    assert [outcome["detail"] for outcome in store.pending_outcomes()] == ["Blocked: needs a key"]


def test_text_is_short_and_a_secret_is_masked_before_the_cut(store):
    secret = "kanban-test-secret-0123456789"
    register_secret_for_redaction(secret)
    _finish(store, _create(store), summary="x" * 465 + secret + "y" * 500)
    bot = _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    ((_, _, text),) = bot.sent
    assert len(text) <= 500 and secret[:8] not in text


def test_channel_that_is_not_configured_keeps_the_outcome(store):
    _finish(store, _create(store), summary="ok")
    slack = _Bot("slack")
    gw = _gateway(slack=slack)
    asyncio.run(deliver_outcomes(gw))
    assert slack.sent == [] and len(store.pending_outcomes()) == 1
    assert gw._scheduled_outbox.size() == 0

    telegram = _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(telegram=telegram)))
    assert len(telegram.sent) == 1


def test_account_that_is_not_configured_uses_no_other_account(store):
    with _chat(account="work"):
        task = store.create_task({"title": "t"})
    _finish(store, task, summary="ok")
    bot = _Bot("telegram")
    asyncio.run(deliver_outcomes(_gateway(telegram=bot)))
    assert bot.sent == [] and len(store.pending_outcomes()) == 1


@pytest.mark.parametrize("entry", ["5", "@Ann"])
def test_blocked_creator_gets_nothing(store, entry):
    for user, name in (("5", "ann"), ("6", "bob")):
        with _chat(chat_id=user, user_id=user, user_name=name):
            task = store.create_task({"title": "t"})
        _finish(store, task, summary="ok")
    bot = _Bot("telegram")
    gw = _gateway(telegram=bot)
    gw._loaded_config = {"channels": {"telegram": {"platform": "telegram", "blocklist": [entry]}}}
    asyncio.run(deliver_outcomes(gw))
    assert [chat for chat, _, _ in bot.sent] == ["6"] and store.pending_outcomes() == []


def test_send_that_hangs_does_not_hold_up_the_next_task(store, monkeypatch):
    class _Hangs(_Bot):
        async def send_message(self, channel_id, text, thread_id=None):
            await asyncio.Event().wait()

    monkeypatch.setattr(kanban_delivery, "_SEND_SECONDS", 2)
    _finish(store, _create(store), summary="ok")
    with _chat("slack", "200"):
        other = store.create_task({"title": "Other"})
    _finish(store, other, summary="ok")
    slack = _Bot("slack")
    gw = _gateway(telegram=_Hangs("telegram"), slack=slack)
    asyncio.run(asyncio.wait_for(deliver_outcomes(gw), 20))
    assert slack.sent == [("200", None, "Other is done\n\nok")]
    # The outbox has the first one and repeats it later by itself.
    assert store.pending_outcomes() == [] and gw._scheduled_outbox.size() == 2


def test_failed_send_is_left_to_the_outbox(store):
    _finish(store, _create(store), summary="ok")
    bot = _Bot("telegram", fail_times=1)
    gw = _gateway(telegram=bot)
    asyncio.run(deliver_outcomes(gw))
    assert bot.sent == [] and store.pending_outcomes() == []
    asyncio.run(gw._drain_scheduled_outbox())
    asyncio.run(deliver_outcomes(gw))
    assert len(bot.sent) == 1


def test_without_an_outbox_a_failed_send_is_tried_again(store):
    """One task that raises does not hold up the next one either."""
    _finish(store, _create(store, "A"), summary="ok")
    _finish(store, _create(store, "B"), summary="ok")
    calls = []

    async def deliver(target, text, authored_by="agent", run_key=None):
        calls.append(text[0])
        if calls == ["A"]:
            raise RuntimeError("broken")
        return len(calls) > 2

    gw = SimpleNamespace(
        _channel_bots={}, _loaded_config=None,
        _delivery_channel=lambda target: target.channel,
        _resolve_channel_bot=lambda name: object(),
        _deliver_scheduled_result=deliver,
        scheduled_outbox=None,
    )
    asyncio.run(deliver_outcomes(gw))
    assert calls == ["A", "B"] and len(store.pending_outcomes()) == 2
    asyncio.run(deliver_outcomes(gw))
    assert calls == ["A", "B", "A", "B"] and store.pending_outcomes() == []


def test_database_without_the_table_gets_it_on_open(store):
    task = store.create_task({"title": "old"})
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.execute("DROP TABLE task_origins")
        conn.commit()
    store = SQLiteKanbanStore()
    assert store.get_task(task.id).title == "old" and store.pending_outcomes() == []
    _create(store)
    assert len(_origins(store)) == 1


def test_missing_board_is_not_created(tmp_path):
    asyncio.run(deliver_outcomes(_gateway(telegram=_Bot("telegram"))))
    assert not (tmp_path / "kanban.db").exists()


@pytest.fixture
def no_jobs(tmp_path, monkeypatch):
    jobs = FileScheduleStore(str(tmp_path / "jobs.json"))
    monkeypatch.setattr(scheduler_pkg, "get_default_store", lambda: jobs)


async def _tick_until(gw, condition):
    async def wait():
        while not condition():
            await asyncio.sleep(0.01)

    gw._start_scheduler_tick(interval=0.01)
    try:
        await asyncio.wait_for(wait(), 20)
    finally:
        gw._scheduler_task.cancel()


def test_scheduler_tick_sends_outcomes(store, no_jobs):
    _finish(store, _create(store), summary="ok")
    bot = _Bot("telegram")
    asyncio.run(_tick_until(_gateway(telegram=bot), lambda: not store.pending_outcomes()))
    assert bot.sent == [("100", None, "Fix login is done\n\nok")]


def test_scheduler_tick_runs_one_sweep_at_a_time_and_survives_an_error(no_jobs, monkeypatch):
    running, most, sweeps = 0, 0, 0

    async def sweep(gateway):
        nonlocal running, most, sweeps
        running, sweeps = running + 1, sweeps + 1
        most = max(most, running)
        try:
            await asyncio.sleep(0.05)
            raise RuntimeError("broken")
        finally:
            running -= 1

    monkeypatch.setattr(kanban_delivery, "deliver_outcomes", sweep)
    asyncio.run(_tick_until(_gateway(), lambda: sweeps >= 3))
    assert most == 1
