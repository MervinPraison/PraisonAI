"""Standalone scheduler to live gateway delivery (issue #6691)."""

import asyncio
import sqlite3
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.scheduler.models import DeliveryTarget, Schedule, ScheduleJob
from praisonai_bot.gateway.port_utils import resolve_state_dir, state_lock
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.scheduler import _handoff, _standalone_sender
from praisonai_bot.scheduler._handoff import SQLiteHandoff
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("HOME", "USERPROFILE", "PRAISONAI_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "test-only")
    monkeypatch.setattr("praisonai_bot.gateway.pairing._DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    state = resolve_state_dir()
    # A gateway with this channel has run here before.
    SQLiteHandoff(state).publish_routes({}, {"relay": "relay"})
    return state


def job_for(destination):
    job = ScheduleJob(name="daily", schedule=Schedule(kind="every", every_seconds=60),
                      message="report", delivery=DeliveryTarget.parse(destination))
    job.last_run_at = 123.0
    job._run_counted = True
    return job


@pytest.mark.asyncio
async def test_offline_adapter_survives_tick_exit(home, monkeypatch):
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _, **k: None)
    job = job_for("relay:room:42")
    executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
    result = await executor._execute_one(job)
    assert not result.delivered and result.delivery_error is None

    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    gateway._channel_bots["relay"] = bot = Mock(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id="99")),
        _record_delivery_source=AsyncMock(),
    )
    queue = SQLiteHandoff(home)
    await gateway._drain_handoff(queue)
    await gateway._drain_handoff(queue)
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="42")
    bot._record_delivery_source.assert_awaited_once_with("room", "99", "scheduled")
    assert queue.status(f"{job.id}:123.0") == "delivered"


@pytest.mark.asyncio
async def test_resident_gateway_beats_http_and_live_handler_still_wins(home, monkeypatch):
    sender = AsyncMock()
    monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _, **k: sender)
    lock = state_lock(home)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        job = job_for("telegram:123")
        executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
        result = await executor._execute_one(job)
        assert not result.delivered and result.delivery_error is None
        sender.assert_not_called()
        live = AsyncMock(return_value=True)
        direct = ScheduledAgentExecutor(
            Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"), delivery_handler=live,
        )
        assert (await direct._execute_one(job_for("telegram:123"))).delivered
        live.assert_awaited_once()
    finally:
        lock.release_lock()
    # Replaying this occurrence after the gateway stops must not fall back to HTTP.
    await executor._execute_one(job)
    sender.assert_not_called()
    job.last_run_at = 124.0
    assert (await executor._execute_one(job)).delivered
    sender.assert_awaited_once()


def claim_one_shot(home, target):
    """One-shot job as claimed by a first run, and a function that claims it again after a crash."""
    from praisonaiagents.scheduler.store import FileScheduleStore

    store = FileScheduleStore(str(home))
    store.add(ScheduleJob(name="once", schedule=Schedule(kind="every", every_seconds=60),
                          delete_after_run=True, message="report", delivery=DeliveryTarget.parse(target)))
    first, = store.claim_due(123.0, owner_id="first", lease_seconds=1)
    return first, lambda: FileScheduleStore(str(home)).claim_due(125.0, owner_id="next")[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("live", [True, False])
async def test_one_shot_killed_while_sending_is_sent_after_restart(home, telegram, live):
    """Direct sends keep the job store's rule: a crashed one-shot runs once more."""
    first, again = claim_one_shot(home, "telegram:123")
    send = AsyncMock(return_value=True) if live else telegram
    executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"),
                                      delivery_handler=send if live else None)
    send.side_effect = asyncio.CancelledError  # nothing after the send runs, as when killed
    with pytest.raises(asyncio.CancelledError):
        await executor._execute_one(first)
    send.side_effect = None
    result = await executor._execute_one(again())
    assert result.delivered and result.delivery_error is None
    assert send.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome, error", [
    ("pending", None), ("delivered", None), ("suppressed", None),
    ("failed", "'failed'"), ("unknown", "'unknown'"),
])
async def test_queued_one_shot_is_queued_once_and_reports_a_loss(home, outcome, error):
    first, again = claim_one_shot(home, "relay:room")
    assert (await news_executor()._execute_one(first)).queued
    queue = SQLiteHandoff(home)
    row = queue.claim_next(owner="gateway", channels=["relay"])
    queue.settle(row["key"], outcome, owner="gateway")

    result = await news_executor()._execute_one(again())
    assert result.queued == (outcome == "pending")
    assert result.delivered == (outcome in ("delivered", "suppressed"))
    assert error in result.delivery_error if error else result.delivery_error is None
    left = queue.claim_next(owner="gateway", channels=["relay"])
    assert bool(left) == (outcome == "pending")
    assert queue.claim_next(owner="gateway", channels=["relay"]) is None


@pytest.mark.asyncio
async def test_one_claim_across_connections_and_no_replay_after_crash(home):
    first, second = SQLiteHandoff(home), SQLiteHandoff(home)
    target = DeliveryTarget.parse("relay:room")
    first.enqueue(target, "first", idempotency_key="run")
    second.enqueue(target, "duplicate", idempotency_key="run")
    claims = await asyncio.gather(*(
        asyncio.to_thread(queue.claim_next, owner=owner, channels=("relay",))
        for queue, owner in ((first, "a"), (second, "b"))
    ))
    assert [row["text"] for row in claims if row] == ["first"]
    restarted = SQLiteHandoff(home)
    assert restarted.status("run") == "unknown"
    assert restarted.claim_next(owner="c", channels=("relay",)) is None
    restarted.settle("run", "delivered", owner="c")
    assert restarted.status("run") == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("accepted", [False, True])
async def test_adapter_outcome_and_media(home, accepted):
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay:room:17"), "report",
                  idempotency_key="run", media=["report.pdf"])
    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    gateway._channel_bots["relay"] = Mock(send_message=AsyncMock(return_value=accepted))
    router = gateway.delivery_router
    router.send_media = AsyncMock(return_value=True)
    await gateway._drain_handoff(queue)
    assert queue.status("run") == ("delivered" if accepted else "failed")
    if accepted:
        assert router.send_media.await_args.kwargs["origin"].thread_id == "17"
    else:
        router.send_media.assert_not_called()


@pytest.mark.asyncio
async def test_web_mode_uses_existing_session(home):
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    bot = WhatsAppBot(mode="web")
    bot._is_running = True
    bot._web_adapter = Mock(is_connected=False, send_message=AsyncMock(return_value="msg-id"))
    gateway._channel_bots["whatsapp"] = bot
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("whatsapp:123"), "report", idempotency_key="daily")
    await gateway._drain_handoff(queue)
    assert queue.status("daily") == "pending"
    bot._web_adapter.is_connected = True
    await gateway._drain_handoff(queue)
    bot._web_adapter.send_message.assert_awaited_once_with("123", "report")
    assert queue.status("daily") == "delivered"
    assert gateway._seed_continuable_session.call_args.args[0].channel_id == "123@s.whatsapp.net"
    with pytest.raises(ValueError):
        await bot.send_message("123", "")


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["origin", "relay:room:8"])
async def test_saved_route_reaches_named_adapter_after_temporary_drain(home, monkeypatch, token):
    job = job_for("relay:old")
    job.delivery.deliver = token
    job.delivery.continuable = False
    job.origin = DeliveryTarget.parse("relay:room:8")
    executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
    await executor._execute_one(job)
    gateway = WebSocketGateway()
    gateway._is_running = gateway._draining = True
    gateway._channel_bots["work"] = bot = Mock(platform="relay", send_message=AsyncMock(return_value=True))
    gateway._seed_continuable_session = Mock()

    async def advance(_):
        if gateway._draining:
            gateway._draining = False
        else:
            gateway._is_running = False

    monkeypatch.setattr(asyncio, "sleep", advance)
    await gateway._run_handoff()
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="8")
    target = gateway._seed_continuable_session.call_args.args[0]
    assert not target.continuable


@pytest.mark.asyncio
async def test_stop_joins_handoff_before_unlock(home):
    gateway = WebSocketGateway()
    task = asyncio.create_task(asyncio.Event().wait())
    gateway._is_running = True
    gateway._handoff_task = task
    released = []
    gateway._release_locks = lambda: released.append(task.done())
    try:
        await gateway.stop()
        assert released == [True]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_claim_cancelled_before_send_is_released(home, monkeypatch, cancel):
    import threading
    from contextlib import closing

    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay:room:7"), "text", idempotency_key="job")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = bot = Mock(send_message=AsyncMock(return_value=True))
    started, resume = threading.Event(), threading.Event()
    claim = queue.claim_next

    def blocked(**kwargs):
        row = claim(**kwargs)
        started.set()
        assert resume.wait(5)
        return row

    settle = queue.settle

    def locked_once(key, outcome, *, owner):
        if outcome == "pending" and queue.settle.call_count == 1:
            # Another writer holds the database for the first release only.
            with closing(sqlite3.connect(queue.path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                return settle(key, outcome, owner=owner)
        return settle(key, outcome, owner=owner)

    monkeypatch.setattr(queue, "settle", Mock(side_effect=locked_once))
    monkeypatch.setattr(queue, "claim_next", blocked)
    task = asyncio.create_task(gateway._drain_handoff(queue))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        if cancel:
            task.cancel()
        else:
            gateway._draining = True
    finally:
        resume.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
        gateway._draining = False
    bot.send_message.assert_not_called()
    assert queue.settle.call_count == 2
    assert queue.status("job") == "pending"
    await gateway._drain_handoff(queue)
    bot.send_message.assert_awaited_once_with("room", "text", thread_id="7")


@pytest.mark.asyncio
@pytest.mark.parametrize("error, deadline", [("database is locked", 0), ("disk I/O error", None)])
async def test_release_stops_on_deadline_or_non_lock_error(home, error, deadline):
    gateway = WebSocketGateway()
    gateway._shutdown_deadline_at = deadline
    queue = Mock()
    queue.settle.side_effect = sqlite3.OperationalError(error)
    await gateway._release_handoff(queue, "job", "owner")
    queue.settle.assert_called_once_with("job", "pending", owner="owner")


@pytest.mark.asyncio
async def test_repeated_shutdown_waits_for_release(home, monkeypatch):
    gateway = WebSocketGateway()
    queue = Mock()
    queue.settle.side_effect = [sqlite3.OperationalError("database is locked"), None]
    retrying, resume = asyncio.Event(), asyncio.Event()
    sleep = asyncio.sleep

    async def backoff(_):
        retrying.set()
        await resume.wait()

    monkeypatch.setattr(asyncio, "sleep", backoff)
    task = asyncio.create_task(gateway._release_handoff(queue, "job", "owner"))
    await asyncio.wait_for(retrying.wait(), 5)
    for _ in range(2):
        task.cancel()
        await sleep(0)
    resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert queue.settle.call_count == 2


@pytest.mark.asyncio
async def test_cancel_during_rate_limit_releases_unstarted_handoff(home, monkeypatch):
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay:room:7"), "news", idempotency_key="job")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = bot = Mock(send_message=AsyncMock(return_value=True))
    waiting = asyncio.Event()

    async def acquire(channel_id):
        waiting.set()
        await asyncio.Event().wait()

    router = gateway.delivery_router
    monkeypatch.setattr(router, "_rate_limiter_for", lambda *a, **k: Mock(acquire=acquire))
    gateway._handoff_task = asyncio.create_task(gateway._drain_handoff(queue))
    try:
        await asyncio.wait_for(waiting.wait(), 5)
    finally:
        await gateway._cancel_handoff()
    bot.send_message.assert_not_called()
    assert queue.status("job") == "pending"

    monkeypatch.setattr(router, "_rate_limiter_for", lambda *a, **k: None)
    await gateway._drain_handoff(queue)
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="7")
    assert queue.status("job") == "delivered"


@pytest.mark.asyncio
async def test_reload_waits_for_send_and_started_send_stays_unknown(home):
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay:room"), "text", idempotency_key="job")
    gateway = WebSocketGateway()
    gateway._reload_lock = asyncio.Lock()
    started = asyncio.Event()

    async def send(*args):
        started.set()
        await asyncio.Event().wait()

    gateway._channel_bots["relay"] = Mock(send_message=send)
    task = asyncio.create_task(gateway._drain_handoff(queue))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert gateway._reload_lock.locked()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert not gateway._reload_lock.locked()
    assert queue.status("job") == "unknown"


@pytest.mark.asyncio
async def test_bound_account_and_sender_fallback(home, monkeypatch):
    queue = SQLiteHandoff(home)
    gateway = WebSocketGateway()
    work = Mock(platform="telegram", send_message=AsyncMock(return_value=True))
    personal = Mock(platform="telegram", send_message=AsyncMock(return_value=True))
    gateway._channel_bots["work"] = work
    lock = state_lock(home)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        queue.publish_routes(lock.get_lock_info(), gateway._handoff_routes())
        sender = AsyncMock()
        monkeypatch.setattr(_standalone_sender, "resolve_standalone_sender", lambda _, **k: sender)
        monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "room")
        executor = ScheduledAgentExecutor(Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))
        job = job_for("telegram")
        await executor._execute_one(job)
        sender.assert_not_called()
        assert (await executor._execute_one(job_for("slack:other"))).delivered
        sender.assert_awaited_once()
        gateway._channel_bots.clear()
        gateway._channel_bots["personal"] = personal
        await gateway._drain_handoff(queue)
        assert queue.status(f"{job.id}:123.0") == "pending"
        gateway._channel_bots["work"] = work
        await gateway._drain_handoff(queue)
        personal.send_message.assert_not_called()
        work.send_message.assert_awaited_once_with("room", "news")
    finally:
        lock.release_lock()


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["relay", "ReLaY"])
async def test_alias_notification_policy_suppresses_text_and_media(home, platform):
    from collections import UserList

    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse(f"{platform}:Room"), "news", idempotency_key="job",
                  media=UserList(["report.pdf"]))
    gateway = WebSocketGateway()
    gateway._channel_bots["work"] = bot = Mock(platform="relay", send_message=AsyncMock())
    gateway.delivery_router.set_notifications({
        "defaults": {"categories": ["agent_finished"]},
        "recipients": {"relay:Room": {"categories": []}, "relay:room": {"categories": ["agent_finished"]}},
    })
    gateway.delivery_router.send_media = AsyncMock()
    gateway._seed_continuable_session = Mock()
    await gateway._drain_handoff(queue)
    assert queue.status("job") == "suppressed"
    bot.send_message.assert_not_called()
    gateway.delivery_router.send_media.assert_not_called()
    gateway._seed_continuable_session.assert_not_called()


def test_private_database_in_existing_state_dir(home):
    import os
    import stat

    if os.name != "posix":
        pytest.skip("POSIX mode bits")
    queue = SQLiteHandoff(home)
    queue.path.parent.mkdir(parents=True, exist_ok=True)
    queue.path.parent.chmod(0o755)
    with queue._db() as db:
        db.execute("BEGIN IMMEDIATE")
        for path in queue.path.parent.glob(queue.path.name + "*"):
            assert stat.S_IMODE(path.stat().st_mode) & 0o077 == 0


@pytest.mark.asyncio
async def test_origin_reaches_live_gateway_with_saved_thread(home):
    job = job_for("origin")
    job.origin = DeliveryTarget.parse("relay:room:12")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = bot = Mock(send_message=AsyncMock(return_value=True))
    gateway._seed_continuable_session = Mock()
    executor = ScheduledAgentExecutor(
        Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"),
        delivery_handler=gateway._deliver_scheduled_result,
    )
    assert (await executor._execute_one(job)).delivered
    bot.send_message.assert_awaited_once_with("room", "news", thread_id="12")


@pytest.mark.asyncio
async def test_home_lookup_error_does_not_block_next_result(home, monkeypatch):
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay"), "no home", idempotency_key="a")
    queue.enqueue(DeliveryTarget.parse("relay:room"), "next", idempotency_key="b")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = bot = Mock(send_message=AsyncMock(return_value=True))
    monkeypatch.setattr("praisonai_bot.gateway.home_channels.HomeChannelRegistry",
                        Mock(side_effect=OSError("home unavailable")))
    await gateway._drain_handoff(queue)
    assert queue.status("a") == "failed"
    assert queue.status("b") == "delivered"
    bot.send_message.assert_awaited_once_with("room", "next")


@pytest.mark.asyncio
async def test_undelivered_queued_result_is_logged(home, caplog):
    """The scheduler only recorded "queued", so the gateway log must show the loss."""
    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("relay"), "no home", idempotency_key="a")
    queue.enqueue(DeliveryTarget.parse("relay:room"), "refused", idempotency_key="b")
    gateway = WebSocketGateway()
    gateway._channel_bots["relay"] = Mock(send_message=AsyncMock(return_value=False))
    await gateway._drain_handoff(queue)
    assert queue.status("a") == queue.status("b") == "failed"
    lost = [r.getMessage() for r in caplog.records if "was not delivered" in r.getMessage()]
    assert len(lost) == 2
    assert "result a " in lost[0] and "no home chat is set" in lost[0]
    assert "result b " in lost[1] and "home chat" not in lost[1]


@pytest.mark.asyncio
async def test_blocked_recipient_is_scoped_to_selected_account(home):
    queue = SQLiteHandoff(home)
    gateway = WebSocketGateway()
    work = Mock(platform="telegram", send_message=AsyncMock(side_effect=RuntimeError("bot was blocked")))
    personal = Mock(platform="telegram", send_message=AsyncMock(return_value=True))
    gateway._channel_bots["work"] = work
    target = DeliveryTarget.parse("telegram:123")
    queue.enqueue(target, "first", idempotency_key="a")
    await gateway._drain_handoff(queue)
    assert queue.status("a") == "failed"
    gateway._channel_bots.clear()
    gateway._channel_bots["personal"] = personal
    queue.enqueue(target, "next", idempotency_key="b")
    await gateway._drain_handoff(queue)
    assert queue.status("b") == "delivered"
    assert gateway.delivery_router._dead_targets.is_dead("telegram/work", "123")
    personal.send_message.assert_awaited_once_with("123", "next")


def news_executor(runner=None):
    return ScheduledAgentExecutor(runner or Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"))


@pytest.fixture
def telegram(monkeypatch):
    """The offline Telegram sender, without the network."""
    sender = AsyncMock(return_value=None)
    monkeypatch.setitem(_standalone_sender._STANDALONE_SENDERS, "telegram", sender)
    return sender


@pytest.mark.asyncio
@pytest.mark.parametrize("token, thread", [
    ("telegram", "7"), ("Telegram:123", "7"), ("telegram:123:9", "9"), ("telegram:456", None),
])
async def test_token_keeps_what_the_saved_chat_adds(home, telegram, token, thread):
    job = job_for(token)
    job.delivery = DeliveryTarget(channel="telegram", channel_id="123", thread_id="7", deliver=token)
    assert (await news_executor()._execute_one(job)).delivered
    target = telegram.await_args.args[0]
    assert (target.channel_id, target.thread_id) == ("456" if "456" in token else "123", thread)


@pytest.mark.asyncio
async def test_token_keeps_saved_account_and_origin_brings_its_own(home, telegram):
    queue = SQLiteHandoff(home)
    queue.publish_routes({}, {queue._bound("telegram", name): name for name in ("work", "personal")})
    job = job_for("telegram")
    job.delivery.channel_id, job.delivery.account = "123", "work"
    assert (await news_executor()._execute_one(job)).queued
    job.delivery.deliver, job.last_run_at = "origin", 124.0
    job.origin = DeliveryTarget(channel="telegram", channel_id="9", account="personal")
    assert (await news_executor()._execute_one(job)).queued
    telegram.assert_not_called()
    rows = [queue.claim_next(owner="gateway", channels=[queue._bound("telegram", name)])["target"]
            for name in ("work", "personal")]
    assert [(row.channel_id, row.account) for row in rows] == [("123", "work"), ("9", "personal")]


@pytest.mark.asyncio
async def test_damaged_database_does_not_stop_offline_send(home, telegram):
    SQLiteHandoff(home).path.write_bytes(b"not a database" * 100)
    result = await news_executor()._execute_one(job_for("telegram:123"))
    assert result.delivered and result.delivery_error is None
    telegram.assert_awaited_once()
    # A channel that needs the gateway cannot be queued, and says why.
    result = await news_executor()._execute_one(job_for("linear:room"))
    assert not result.queued and "Cannot queue for the gateway" in result.delivery_error


@pytest.mark.asyncio
async def test_unusable_state_folder_does_not_stop_a_direct_send(home, telegram):
    import shutil

    folder = SQLiteHandoff(home).path.parent
    shutil.rmtree(folder)
    folder.write_text("not a folder")
    live = AsyncMock(return_value=True)
    for handler, sender in ((None, telegram), (live, live)):
        executor = ScheduledAgentExecutor(
            Mock(), lambda _: SimpleNamespace(chat=lambda text: "news"), delivery_handler=handler,
        )
        result = await executor._execute_one(job_for("telegram:123"))
        assert result.delivered and result.delivery_error is None
        sender.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("target, account, error", [
    ("telegrm:123", None, "Unknown channel 'telegrm'"),
    ("telegram:123", "wrok", "'wrok' on 'telegram' is not configured"),
    ("telegram/wrok:123", None, "'wrok' on 'telegram' is not configured"),
    ("whatsapp:123", None, "has several accounts"),
])
async def test_destination_no_gateway_has_fails_clearly(home, monkeypatch, target, account, error):
    monkeypatch.setitem(_standalone_sender._STANDALONE_SENDERS, "whatsapp", None)
    gateway = WebSocketGateway()
    for name, platform in (("work", "telegram"), ("wa1", "whatsapp"), ("wa2", "whatsapp")):
        gateway._channel_bots[name] = Mock(platform=platform)
    queue = SQLiteHandoff(home)
    queue.publish_routes({}, gateway._handoff_routes())
    job = job_for(target)
    job.delivery.account = account
    result = await news_executor()._execute_one(job)
    assert not result.queued
    assert error in result.delivery_error
    assert queue.status(f"{job.id}:123.0") is None


@pytest.mark.asyncio
async def test_account_reaches_only_its_own_channel(home):
    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    bots = {
        name: Mock(platform=platform, send_message=AsyncMock(return_value=True))
        for name, platform in (("work", "slack"), ("personal", "telegram"), ("telegram/team", "telegram"))
    }
    gateway._channel_bots.update(bots)
    queue = SQLiteHandoff(home)
    sends = {
        "personal": DeliveryTarget(channel="telegram", channel_id="1", account="Personal"),
        "telegram/team": DeliveryTarget(channel="telegram", channel_id="2", account="team"),
        "work": DeliveryTarget.parse("slack/work:3"),
        # The channel named "work" is on Slack, so it is not Telegram's.
        None: DeliveryTarget(channel="telegram", channel_id="4", account="work"),
    }
    for name, target in sends.items():
        queue.enqueue(target, "news", idempotency_key=str(name))
    await gateway._drain_handoff(queue)
    for name, chat in (("personal", "1"), ("telegram/team", "2"), ("work", "3")):
        bots[name].send_message.assert_awaited_once_with(chat, "news")
        assert queue.status(name) == "delivered"
    assert queue.status("None") == "pending"
    seeded = [call.args[0] for call in gateway._seed_continuable_session.call_args_list]
    assert [(t.channel, t.account) for t in seeded] == [
        ("telegram", "personal"), ("telegram", "telegram/team"), ("slack", "work"),
    ]


@pytest.mark.asyncio
async def test_named_account_uses_its_own_home(home):
    from praisonai_bot.gateway.home_channels import HomeChannelRegistry

    registry = HomeChannelRegistry()
    registry.set_home("telegram", "other-account-chat")
    gateway = WebSocketGateway()
    gateway._seed_continuable_session = Mock()
    gateway._channel_bots["work"] = bot = Mock(platform="telegram", send_message=AsyncMock(return_value=True))
    queue = SQLiteHandoff(home)
    target = DeliveryTarget(channel="telegram", account="work")
    queue.enqueue(target, "a", idempotency_key="a")
    await gateway._drain_handoff(queue)
    assert queue.status("a") == "failed"
    registry.set_home("telegram/work", "own-chat", "5")
    queue.enqueue(target, "b", idempotency_key="b")
    await gateway._drain_handoff(queue)
    bot.send_message.assert_awaited_once_with("own-chat", "b", thread_id="5")


@pytest.mark.asyncio
async def test_queued_result_is_visible_in_history(home):
    from praisonaiagents.scheduler import ScheduleRunner
    from praisonaiagents.scheduler.store import FileScheduleStore

    store = FileScheduleStore(str(home))
    job = job_for("relay:room")
    store.add(job)
    result = await news_executor(ScheduleRunner(store))._execute_one(job)
    assert result.queued and not result.delivered
    record, = FileScheduleStore(str(home)).get_history(job_id=job.id)
    assert record.queued and not record.delivered


def test_old_results_expire_instead_of_being_sent(home, monkeypatch):
    queue = SQLiteHandoff(home)
    now = time.time()
    monkeypatch.setattr(_handoff.time, "time", lambda: now - _handoff._PENDING_TTL - 1)
    queue.enqueue(DeliveryTarget.parse("relay:room"), "old", idempotency_key="old")
    queue.enqueue(DeliveryTarget.parse("gone:room"), "old", idempotency_key="other")
    monkeypatch.setattr(_handoff.time, "time", lambda: now)
    queue.enqueue(DeliveryTarget.parse("relay:room"), "new", idempotency_key="new")
    assert queue.claim_next(owner="gateway", channels=["relay"])["text"] == "new"
    assert queue.status("old") == queue.status("other") == "expired"


def test_finished_rows_are_removed_after_a_week(home, monkeypatch):
    queue, target = SQLiteHandoff(home), DeliveryTarget.parse("relay:room")
    now = time.time()
    monkeypatch.setattr(_handoff.time, "time", lambda: now - _handoff._FINISHED_TTL - 1)
    for key in ("sent", "crashed", "waiting"):
        queue.enqueue(target, "old", idempotency_key=key)
    queue.settle(queue.claim_next(owner="gateway", channels=["relay"])["key"], "delivered", owner="gateway")
    queue.claim_next(owner="gateway", channels=["relay"])
    monkeypatch.setattr(_handoff.time, "time", lambda: now)
    queue.enqueue(target, "new", idempotency_key="new")
    assert queue.status("sent") is queue.status("crashed") is None
    assert queue.status("waiting") == queue.status("new") == "pending"


def test_idle_poll_takes_no_write_lock(home):
    from contextlib import closing

    queue = SQLiteHandoff(home)
    queue.enqueue(DeliveryTarget.parse("other:room"), "text", idempotency_key="other")
    with closing(sqlite3.connect(queue.path)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert queue.claim_next(owner="gateway", channels=["relay"]) is None


@pytest.mark.asyncio
async def test_gateway_that_never_reads_the_queue_does_not_hold_results(home, telegram, monkeypatch):
    lock = state_lock(home)
    assert lock.acquire_lock("127.0.0.1", 8765)
    try:
        assert (await news_executor()._execute_one(job_for("telegram:123"))).queued
        now = time.time()
        monkeypatch.setattr(_handoff.time, "time", lambda: now + _handoff._STARTUP_GRACE + 2)
        assert (await news_executor()._execute_one(job_for("telegram:123"))).delivered
    finally:
        lock.release_lock()


@pytest.mark.asyncio
async def test_starting_gateway_keeps_known_channels_and_logs_a_fault_once(home, monkeypatch, caplog):
    gateway = WebSocketGateway()
    gateway._is_running = True
    gateway._state_lock = lock = state_lock(home)
    assert lock.acquire_lock("127.0.0.1", 8765)
    queue = SQLiteHandoff(home)
    polls = []

    async def advance(_):
        polls.append(queue._last_routes() if len(polls) == 0 else None)
        if len(polls) == 1:
            gateway._channel_bots["relay"] = Mock(platform="relay")
            queue.path.write_bytes(b"not a database" * 100)
        elif len(polls) == 4:
            gateway._is_running = False

    monkeypatch.setattr(asyncio, "sleep", advance)
    try:
        await gateway._run_handoff()
    finally:
        lock.release_lock()
    assert polls[0] == {"relay": "relay"}
    assert caplog.text.count("Scheduled delivery handoff failed") == 1
