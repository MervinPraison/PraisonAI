"""Issue #6938 / PR #6942 iteration 4 - resumable scheduled conversation.

The delivery-token routing portion of this fix was merged upstream in #6977.
This file covers the remaining contract: a successful continuable delivery
seeds the session that a REAL inbound BotSessionManager.chat() reply resolves
to, and the seed is serialised with that turn so neither message is lost when
delivery races an in-flight reply (maintainer review on PR #6942).
"""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

from praisonai_bot.bots.botos import BotOS
from praisonai_bot.bots._session import BotSessionManager
from praisonaiagents.scheduler.models import DeliveryTarget

SENDER = "555000111"
CHAT = "-1001234567890"
THREAD = "42"
ACCOUNT = "acct-work"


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

    async def send_message(self, channel_id, text, thread_id=None):
        return {"ok": True}


def _bind(session: BotSessionManager):
    bot = _SessionBot(session)
    os_like = SimpleNamespace(get_bot=lambda platform: bot if platform == "telegram" else None)
    os_like._find_session_manager = BotOS._find_session_manager
    os_like._seed_continuable_schedule_session = (
        BotOS._seed_continuable_schedule_session.__get__(os_like, BotOS)
    )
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


async def _seed(session: BotSessionManager, job, result: str = "the report is ready") -> bool:
    os_like, _bot = _bind(session)
    return bool(
        await os_like._seed_continuable_schedule_session(
            SimpleNamespace(
                platform="telegram", channel_id=CHAT, thread_id=THREAD, user_id=SENDER,
            ),
            job,
            result,
        )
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

    assert asyncio.run(_seed(session, _job())) is True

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
    assert asyncio.run(_seed(session, _job())) is True

    agent = _RecordingAgent()
    asyncio.run(session.chat(
        agent, SENDER, "ping", chat_id=CHAT, thread_id=THREAD,
        account="another-account",
    ))
    contents = [m.get("content") for m in agent.seen_history[-1]]
    assert "the report is ready" not in contents
    assert "generate the report" not in contents


def test_non_continuable_delivery_is_fire_and_forget():
    """continuable=False leaves no transcript for the next reply."""
    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    assert asyncio.run(_seed(session, _job(continuable=False))) is False
    assert session.active_sessions == 0

    agent = _RecordingAgent()
    asyncio.run(session.chat(
        agent, SENDER, "ping", chat_id=CHAT, thread_id=THREAD, account=ACCOUNT,
    ))
    contents = [m.get("content") for m in agent.seen_history[-1]]
    assert "the report is ready" not in contents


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
        await asyncio.wait_for(asyncio.to_thread(agent.entered.wait), 5)
        seed = asyncio.create_task(_seed(session, _job()))
        await asyncio.sleep(0.05)
        # The seed must wait for the turn's per-conversation lock.
        assert not seed.done()
        agent.release.set()
        assert await asyncio.wait_for(turn, 5) == "reply"
        assert await asyncio.wait_for(seed, 5) is True
        contents = [m.get("content") for m in session.export_history(key)]
        # per_chat turns are attributed, e.g. "[555000111] inbound reply".
        assert any("inbound reply" in (c or "") for c in contents), contents
        assert "the report is ready" in contents, contents
    asyncio.run(scenario())


def test_successful_delivery_invokes_seeding():
    """_execute_schedule_job wires the hook on a successful delivery."""
    sent = []

    class FakeBot:
        def __init__(self):
            self._platform = "telegram"
            self._session = session
            self.config = SimpleNamespace(account=ACCOUNT)

        async def send_message(self, channel_id, text, thread_id=None):
            sent.append((channel_id, text, thread_id))

    session = BotSessionManager(platform="telegram", session_scope="per_chat")
    bot = FakeBot()

    class FakeBotOS:
        def get_bot(self, platform):
            return bot if platform == "telegram" else None

    os_like = SimpleNamespace()

    async def fake_deliver(target, text, origin):
        sent.append((target, text, origin))
        return True

    os_like._deliver_job_text = fake_deliver
    os_like._find_session_manager = BotOS._find_session_manager
    os_like._seed_continuable_schedule_session = (
        BotOS._seed_continuable_schedule_session.__get__(os_like, BotOS)
    )
    os_like.get_bot = FakeBotOS().get_bot
    os_like._bots = {"agent-1": SimpleNamespace(
        get_agent=lambda: SimpleNamespace(name="agent-1", chat=lambda msg: "the report is ready"),
    )}
    os_like._enforce_pinned_model = lambda job, agent: None

    job = _job()
    job.delivery = DeliveryTarget.from_dict({
        "deliver": "origin", "continuable": True,
    })
    result, delivered = asyncio.run(BotOS._execute_schedule_job(os_like, job))
    assert delivered is True and result == "the report is ready"
    assert sent and sent[0][1] == "the report is ready"
    key = session._storage_key(SENDER, account=ACCOUNT, chat_id=CHAT, thread_id=THREAD)
    assert any(m.get("content") == "the report is ready"
               for m in session.export_history(key))


if __name__ == "__main__":
    for fn in sorted(n for n in dir() if n.startswith("test_")):
        globals()[fn]()
        print("PASS", fn)
