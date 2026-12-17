"""Per-store init isolation for PraisonAIDB (#7780, gap 3).

A transient failure while building one store (e.g. the knowledge/vector store)
must not block hooks that only need a healthy store, and the cool-down must
apply only to the failed store.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from praisonai.db.adapter import PraisonAIDB


def _db():
    return PraisonAIDB(
        database_backend="fake-conv",
        state_backend="fake-state",
        knowledge_backend="fake-knowledge",
        init_retry_cooldown=60.0,
    )


@pytest.fixture
def factories():
    conv, state = MagicMock(name="conv"), MagicMock(name="state")
    knowledge_calls = {"n": 0}

    def make_knowledge(*_a, **_k):
        knowledge_calls["n"] += 1
        raise ConnectionError("qdrant blip")

    with patch("praisonai.persistence.factory.create_conversation_store", return_value=conv) as c, \
         patch("praisonai.persistence.factory.create_state_store", return_value=state) as s, \
         patch("praisonai.persistence.factory.create_knowledge_store", side_effect=make_knowledge):
        yield {"conv": conv, "state": state, "c": c, "s": s, "knowledge_calls": knowledge_calls}


def test_knowledge_outage_does_not_block_conversation_or_state_hooks(factories):
    db = _db()

    db.on_user_message("sess-1", "hi")
    db.on_agent_message("sess-1", "hello")
    db.on_run_start("sess-1", "run-1")

    assert factories["conv"].add_message.call_count == 2
    factories["state"].set.assert_called_once()
    # Healthy stores were built exactly once; the knowledge store never ran.
    assert factories["c"].call_count == 1
    assert factories["s"].call_count == 1
    assert factories["knowledge_calls"]["n"] == 0


def test_cooldown_is_scoped_to_the_failed_store(factories):
    db = _db()

    # Full init (legacy no-arg path) surfaces the knowledge failure...
    with pytest.raises(ConnectionError):
        db._init_stores()
    assert factories["knowledge_calls"]["n"] == 1
    assert db._initialized is False

    # ...the knowledge store is cooled down (no retry hammering)...
    with pytest.raises(ConnectionError):
        db._init_stores("knowledge")
    assert factories["knowledge_calls"]["n"] == 1

    # ...but conversation writes keep working during the cool-down.
    db.on_user_message("sess-1", "still here?")
    factories["conv"].add_message.assert_called_once()


def test_failed_store_recovers_after_cooldown(factories):
    db = _db()
    with pytest.raises(ConnectionError):
        db._init_stores("knowledge")

    db._init_retry_cooldown = 0.0
    knowledge = MagicMock(name="knowledge")
    with patch("praisonai.persistence.factory.create_knowledge_store", return_value=knowledge):
        db._init_stores()

    assert db._knowledge_store is knowledge
    assert db._initialized is True


def test_async_hooks_are_isolated_too(factories):
    db = _db()
    asyncio.run(db.aon_user_message("sess-1", "hi"))
    factories["conv"].add_message.assert_called_once()
    assert factories["knowledge_calls"]["n"] == 0


def test_fatal_error_is_not_memoized():
    db = PraisonAIDB(knowledge_backend="fake-knowledge")
    with patch(
        "praisonai.persistence.factory.create_knowledge_store",
        side_effect=ValueError("bad config"),
    ) as mk:
        for _ in range(2):
            with pytest.raises(ValueError):
                db._init_stores("knowledge")
    assert mk.call_count == 2


@pytest.mark.asyncio
async def test_state_init_outage_preserves_async_conversation_history(tmp_path):
    from praisonai.persistence.conversation.sqlite import SQLiteConversationStore

    store = SQLiteConversationStore(str(tmp_path / "conversation.db"))
    db = PraisonAIDB(
        database_backend="sqlite",
        state_backend="temporarily-unavailable",
    )
    with patch("praisonai.persistence.factory.create_conversation_store", return_value=store):
        assert db.on_agent_start("agent", "session") == []
        db.on_user_message("session", "previous message")

    try:
        with patch(
            "praisonai.persistence.factory.create_state_store",
            side_effect=ConnectionError("temporary outage"),
        ) as state:
            messages = await db.aon_agent_start("agent", "session")
            assert [message.content for message in messages] == ["previous message"]
            await db.aon_agent_end("session")
            session = db._conversation_store.get_session("session")
            assert "ended_at" in session.metadata
            state.assert_called_once()
    finally:
        await db.aclose()
