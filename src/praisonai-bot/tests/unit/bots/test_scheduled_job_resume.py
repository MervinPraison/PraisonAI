"""Scheduled results are available to the next reply on their delivery route."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonai_bot.bots.bot import Bot
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.bots.delivery import DeliveryRouter, SessionSource
from praisonaiagents.scheduler.models import DeliveryTarget

SENDER = "555000111"
CHAT = "-1001234567890"
THREAD = "42"
ACCOUNT = "acct-work"


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))


def _job(*, continuable: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        name="daily",
        message="generate the report",
        agent_id="agent-1",
        delivery=DeliveryTarget.from_dict({
            "deliver": "origin", "continuable": continuable,
        }),
        origin=DeliveryTarget.from_dict({
            "channel": "telegram", "channel_id": CHAT, "thread_id": THREAD,
        }),
    )


class _SessionBot:
    """Bot stub exposing a real BotSessionManager and a gateway account."""

    def __init__(self, session: BotSessionManager):
        self._platform = "telegram"
        self._session = session
        self.config = SimpleNamespace(account=ACCOUNT)
        self.sent = []
        self._outbound_redactor = SimpleNamespace(
            redact=lambda text: text.replace("raw report", "delivered report"),
        )

    async def send_message(self, channel_id, text, *, reply_to=None, thread_id=None):
        self.sent.append((channel_id, text, thread_id))


def _bind(session: BotSessionManager):
    bot = _SessionBot(session)
    wrapper = Bot("telegram", token="123:synthetic")
    wrapper._adapter = bot
    wrapper._outbound_redactor = bot._outbound_redactor
    os_like = SimpleNamespace(get_bot=lambda platform: wrapper if platform == "telegram" else None)
    os_like._bots = {"agent-1": SimpleNamespace(get_agent=lambda: SimpleNamespace(
        name="agent-1", chat=lambda message: "raw report",
    ))}
    os_like._enforce_pinned_model = lambda job, agent: None
    os_like._delivery_router = DeliveryRouter(os_like)
    os_like._deliver_job_text = BotOS._deliver_job_text.__get__(os_like, BotOS)
    return os_like, bot


class _RecordingAgent:
    """Minimal agent that records the history handed to chat()."""

    def __init__(self):
        self.chat_history = []
        self.prompts = []
        self.seen_history = []

    def chat(self, prompt):
        self.prompts.append(prompt)
        self.seen_history.append(list(self.chat_history))
        self.chat_history = list(self.chat_history) + [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "reply"},
        ]
        return "reply"


class _BlockingAgent(_RecordingAgent):
    """Freezes inside chat() so a scheduled delivery races an in-flight turn."""

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def chat(self, prompt):
        self.entered.set()
        if not self.release.wait(5):
            raise TimeoutError("inbound turn was never released")
        return super().chat(prompt)


async def _seed(session: BotSessionManager, job) -> None:
    await BotOS._seed_continuable_schedule_session(
        _SessionBot(session), SessionSource("telegram", CHAT, user_id=SENDER, thread_id=THREAD),
        "the report is ready", prompt=job.message,
    )


def test_reply_resumes_scheduled_transcript_with_sender_chat_thread_account():
    """The real inbound reply path sees the job exchange plus prior turns."""
    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    prior = [
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
    ]
    key = session._storage_key(
        SENDER, account=ACCOUNT, chat_id=CHAT, thread_id=THREAD
    )
    session.seed_history(key, prior)

    asyncio.run(_seed(session, _job()))

    # Different sender, same chat/thread/account -> same shared transcript.
    agent = _RecordingAgent()
    reply = asyncio.run(session.chat(
        agent, "another-sender", "what did the job say?",
        chat_id=CHAT, thread_id=THREAD, account=ACCOUNT,
    ))
    assert reply == "reply"
    assert agent.prompts and "what did the job say?" in agent.prompts[-1]
    contents = [m.get("content") for m in agent.seen_history[-1]]
    assert {"earlier question", "earlier answer", "generate the report",
            "the report is ready"}.issubset(set(contents)), contents
    # The flat handoff key is not where a reply looks.
    assert "telegram:%s:%s" % (CHAT, THREAD) not in session.get_user_ids()


def test_seed_key_namespaces_gateway_account():
    """A reply on a different gateway account must not see the seeded turn."""
    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    asyncio.run(_seed(session, _job()))

    agent = _RecordingAgent()
    asyncio.run(session.chat(
        agent, SENDER, "ping", chat_id=CHAT, thread_id=THREAD,
        account="another-account",
    ))
    contents = [m.get("content") for m in agent.seen_history[-1]]
    assert "the report is ready" not in contents
    assert "generate the report" not in contents


def test_concurrent_inbound_turn_keeps_both_messages():
    """A delivery racing an in-flight turn must not be overwritten by its save."""
    async def scenario():
        session = BotSessionManager(platform="telegram", session_scope="per_chat")
        key = session._storage_key(
            SENDER, account=ACCOUNT, chat_id=CHAT, thread_id=THREAD
        )
        session.seed_history(key, [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "earlier answer"},
        ])
        agent = _BlockingAgent()
        turn = asyncio.create_task(session.chat(
            agent, SENDER, "inbound reply",
            chat_id=CHAT, thread_id=THREAD, account=ACCOUNT,
        ))
        seed = None
        try:
            assert await asyncio.to_thread(agent.entered.wait, 5)
            seed = asyncio.create_task(_seed(session, _job()))
            await asyncio.sleep(0)
            assert not seed.done()
        finally:
            agent.release.set()
        assert await asyncio.wait_for(turn, 5) == "reply"
        await asyncio.wait_for(seed, 5)
        contents = [m.get("content") for m in session.export_history(key)]
        # per_chat turns are attributed, e.g. "[555000111] inbound reply".
        assert any("inbound reply" in (c or "") for c in contents), contents
        assert "the report is ready" in contents, contents
    asyncio.run(scenario())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token", "continuable", "accepted", "chat_id", "thread"),
    [
        ("origin", True, True, CHAT, THREAD),
        ("origin", False, True, CHAT, THREAD),
        ("origin", True, False, CHAT, THREAD),
        (f"telegram:{CHAT}:{THREAD}", True, True, CHAT, THREAD),
    ],
)
async def test_scheduled_reply_receives_only_the_delivered_result(
    token, continuable, accepted, chat_id, thread,
):
    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    os_like, bot = _bind(session)
    real_send = bot.send_message

    async def send_message(channel_id, text, reply_to=None, thread_id=None):
        await real_send(channel_id, text, reply_to=reply_to, thread_id=thread_id)
        return accepted

    bot.send_message = send_message
    os_like._delivery_router.directory.set_home_channel("telegram", CHAT)
    job = _job(continuable=continuable)
    job.delivery.deliver = token

    result = await BotOS._execute_schedule_job(os_like, job)
    assert result == ("raw report", accepted)
    assert bot.sent == [(chat_id, "delivered report", thread)]

    agent = _RecordingAgent()
    await session.chat(
        agent, SENDER, "what did the job say?", account=ACCOUNT,
        chat_id=chat_id, thread_id=thread or "",
    )
    history = [entry["content"] for entry in agent.seen_history[-1]]
    assert ("delivered report" in history) == (token == "origin" and continuable and accepted)
    assert "raw report" not in history


@pytest.mark.asyncio
async def test_a_failed_history_read_does_not_overwrite_the_transcript():
    class FailedRead:
        def get_chat_history(self, key):
            raise OSError("temporary storage failure")

        def set_chat_history(self, key, history):
            pytest.fail("a failed read must not be followed by a write")

    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    session._store = FailedRead()
    os_like, bot = _bind(session)

    assert await BotOS._execute_schedule_job(os_like, _job()) == ("raw report", True)
    assert bot.sent == [(CHAT, "delivered report", THREAD)]
    assert session.active_sessions == 0


@pytest.mark.asyncio
async def test_an_origin_delivery_continues_the_scheduling_users_session():
    session = BotSessionManager(platform="telegram", session_scope="per_user")
    os_like, _ = _bind(session)
    job = _job()
    job.principal = session._storage_key(SENDER)
    await BotOS._execute_schedule_job(os_like, job)

    assert session.export_history(job.principal)[-1]["content"] == "delivered report"
    assert session.export_history(session._storage_key("someone-else")) == []


@pytest.mark.asyncio
async def test_scheduler_records_delivery_while_the_destination_is_busy(monkeypatch):
    from praisonaiagents import scheduler
    from praisonaiagents.tools import schedule_tools

    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    os_like, _ = _bind(session)
    os_like._poll_due_schedules = BotOS._poll_due_schedules.__get__(os_like, BotOS)
    os_like._apply_schedule_quota_hold = lambda *args, **kwargs: None
    job = _job()
    job.id = "daily-job"
    other = _job()
    other.id = "unrelated-job"
    completed = []
    recorded = asyncio.Event()
    other_started = asyncio.Event()

    async def execute(job, **kwargs):
        if job is other:
            other_started.set()
            await asyncio.Future()
        return await BotOS._execute_schedule_job(os_like, job, **kwargs)

    os_like._execute_schedule_job = execute

    def mark_run(job, **result):
        completed.append("recorded")
        assert result["delivered"] is True
        recorded.set()

    runner = SimpleNamespace(
        supports_atomic_claim=lambda: True,
        claim_due_jobs=lambda *args, **kwargs: [job, other],
        complete_run=lambda job_id, owner: completed.append(job_id),
        mark_run=mark_run,
    )
    monkeypatch.setattr(scheduler, "ScheduleRunner", lambda store: runner)
    monkeypatch.setattr(schedule_tools, "_get_store", lambda: None)
    lock = session._get_lock(SENDER, account=ACCOUNT, chat_id=CHAT, thread_id=THREAD)
    key = session._storage_key(SENDER, account=ACCOUNT, chat_id=CHAT, thread_id=THREAD)
    async def wait_for_history():
        while not session.export_history(key):
            await asyncio.sleep(0)

    task = asyncio.create_task(BotOS._run_schedule_loop(os_like))
    try:
        async with lock:
            await asyncio.wait_for(recorded.wait(), timeout=2)
            await asyncio.wait_for(other_started.wait(), timeout=2)
            assert completed == ["recorded", job.id]
            assert session.export_history(key) == []
        await asyncio.wait_for(wait_for_history(), timeout=2)
        assert session.export_history(key)[-1]["content"] == "delivered report"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
