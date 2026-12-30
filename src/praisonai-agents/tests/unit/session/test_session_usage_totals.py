"""The saved token and cost totals of a session add up over agents and restarts."""
import functools
import threading
import time

import pytest

from praisonaiagents import Agent
from praisonaiagents.session.hierarchy import HierarchicalSessionStore
from praisonaiagents.session.sqlite_store import SqliteSessionStore
from praisonaiagents.session.sqlite_transcript_store import SqliteTranscriptStore
from praisonaiagents.session.store import DefaultSessionStore

STORES = {
    "json": lambda path: DefaultSessionStore(session_dir=str(path)),
    "hierarchy": lambda path: HierarchicalSessionStore(session_dir=str(path)),
    "sqlite-index": lambda path: SqliteSessionStore(session_dir=str(path), db_path=str(path / "i.sqlite3")),
    "sqlite": lambda path: SqliteTranscriptStore(session_dir=str(path), db_path=str(path / "t.sqlite3")),
}


def _agent(store, session_id="s"):
    agent = Agent(name="t", instructions="t", llm="gpt-4o-mini")
    agent._db = None
    agent._session_store = store
    agent._session_id = session_id
    return agent


def _turn(agent, text="hi", tokens=15, cost=0.5):
    agent._record_llm_usage(tokens - 5, 5, cost)
    agent._persist_message("user", text)
    agent._persist_message("assistant", f"answer to {text}")


def _totals(store, session_id="s"):
    session = store.get_session(session_id)
    assert session.to_dict()["total_tokens"] == session.metadata["total_tokens"]
    return session.metadata["total_tokens"], session.metadata["cost"]


@pytest.mark.parametrize("kind", STORES)
def test_a_new_agent_adds_to_the_totals_of_the_session(tmp_path, kind):
    store = STORES[kind](tmp_path)
    first = _agent(store)
    for text in ("one", "two", "three"):
        _turn(first, text)
    assert _totals(store) == (45, 1.5)

    _turn(_agent(STORES[kind](tmp_path)), "four")
    store.invalidate_cache()
    assert _totals(store) == (60, 2.0)
    assert store.get_session("s").metadata["model"] == "gpt-4o-mini"


@pytest.mark.parametrize("kind", STORES)
def test_a_prompt_and_its_reply_written_together_count_once(tmp_path, kind):
    store = STORES[kind](tmp_path)
    agent = _agent(store)
    for _ in range(2):
        agent._record_llm_usage(10, 5, 0.5)
        agent._persist_messages([
            {"role": "user", "content": "hi", "_staged_at": time.time()},
            {"role": "assistant", "content": "hello"},
        ])
    assert _totals(store) == (30, 1.0)
    assert len(store.get_chat_history("s")) == 4


def test_saving_again_without_new_spend_adds_nothing(tmp_path):
    store = STORES["json"](tmp_path)
    agent = _agent(store)
    _turn(agent)
    agent._persist_session_stats()
    agent._finalize_assistant_turn("streamed")
    assert _totals(store) == (15, 0.5)


def test_two_agents_take_turns_in_one_session(tmp_path):
    store = STORES["json"](tmp_path)
    one, two = _agent(store), _agent(store)
    for agent in (one, two, one, two):
        _turn(agent)
    assert _totals(store) == (60, 2.0)


def test_one_agent_that_moves_to_another_session_leaves_its_spend_behind(tmp_path):
    store = STORES["json"](tmp_path)
    agent = _agent(store, "a")
    _turn(agent)
    agent._session_id = "b"
    _turn(agent, tokens=20, cost=1.0)
    assert _totals(store, "a") == (15, 0.5)
    assert _totals(store, "b") == (20, 1.0)
    assert agent.cost_summary["cost"] == 1.5


def test_threads_that_save_at_the_same_time_lose_and_double_nothing(tmp_path):
    store = STORES["json"](tmp_path)
    agents = [_agent(store), _agent(store)]
    threads = [threading.Thread(target=lambda a=a: [_turn(a) for _ in range(5)])
               for a in agents for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert _totals(store) == (300, 10.0)


@pytest.mark.parametrize("failure", ["refused", "raised"])
def test_spend_of_a_failed_write_is_added_by_the_next_one(tmp_path, monkeypatch, failure):
    store = STORES["json"](tmp_path)
    agent = _agent(store)
    _turn(agent)
    modify = store._modify_session_locked

    def fail(*args, **kwargs):
        if failure == "raised":
            raise OSError("disk full")
        return False

    agent._record_llm_usage(10, 5, 0.5)
    monkeypatch.setattr(store, "_modify_session_locked", fail)
    agent._persist_session_stats()
    monkeypatch.setattr(store, "_modify_session_locked", modify)
    assert _totals(store) == (15, 0.5)

    _turn(agent)
    assert _totals(store) == (45, 1.5)


def test_a_store_with_its_own_metadata_method_gets_the_totals_of_the_agent(tmp_path):
    seen = []

    class Watching(DefaultSessionStore):
        @functools.wraps(DefaultSessionStore.update_session_metadata)
        def update_session_metadata(self, session_id, **fields):
            seen.append((fields["total_tokens"], fields["cost"]))
            return super().update_session_metadata(session_id, **fields)

    agent = _agent(Watching(session_dir=str(tmp_path)))
    _turn(agent)
    _turn(agent)
    assert seen[-1] == (30, 1.0)


def test_agents_add_up_in_an_encrypted_store(tmp_path):
    pytest.importorskip("cryptography")
    from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key

    store = EncryptedSessionStore(STORES["json"](tmp_path), generate_session_key())
    _turn(_agent(store))
    _turn(_agent(store))
    assert _totals(store) == (30, 1.0)


def test_a_fork_starts_without_the_spend_of_its_parent(tmp_path):
    store = STORES["hierarchy"](tmp_path)
    _turn(_agent(store))
    store.update_session_metadata("s", token_count=15, usage={"requests": 1}, tool_stats={"look": {"calls": 1}}, topic="x")

    fork = store.fork_session("s")
    assert store.get_session(fork).metadata == {
        k: v for k, v in store.get_session("s").metadata.items()
        if k not in ("total_tokens", "token_count", "cost", "usage", "tool_stats")
    }
    _turn(_agent(store, fork))
    assert _totals(store, fork) == (15, 0.5)
    assert _totals(store) == (15, 0.5)


def test_the_count_of_an_older_session_goes_on(tmp_path):
    store = STORES["hierarchy"](tmp_path)
    store.update_session_metadata("s", token_count=5000)
    _turn(_agent(store))
    assert store.get_session("s").metadata["total_tokens"] == 5015


def test_a_spilled_exchange_keeps_its_usage_for_the_next_write(tmp_path, monkeypatch):
    store = STORES["json"](tmp_path)
    agent = _agent(store)

    def exchange(text):
        agent._record_llm_usage(10, 5, 0.5)
        agent._persist_messages([
            {"role": "user", "content": text, "_staged_at": time.time()},
            {"role": "assistant", "content": f"answer to {text}"},
        ])
    with monkeypatch.context() as patch:
        patch.setattr(store, "_modify_session_locked", lambda *args, **kwargs: False)
        exchange("one")
    exchange("two")
    assert _totals(store) == (30, 1.0)
    store.invalidate_cache()
    assert [m["content"] for m in store.get_chat_history("s")] == ["one", "answer to one", "two", "answer to two"]
