"""MemoryConfig(auto_save=...) keeps the conversation of arun()/astart() as it does for run()/start()."""

import asyncio

import pytest
from openai.resources.chat.completions import AsyncCompletions, Completions
from openai.types.chat import ChatCompletion

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.session import DefaultSessionStore


def _reply(self, **kwargs):
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "answer"}}],
    })


async def _areply(self, **kwargs):
    return _reply(self)


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("entry", ["run", "start", "arun", "astart"])
def test_each_run_adds_its_turn_to_the_saved_session(tmp_path, monkeypatch, entry, history):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # chat completions, never reached
    monkeypatch.setattr(Completions, "create", _reply)
    monkeypatch.setattr(AsyncCompletions, "create", _areply)
    monkeypatch.chdir(tmp_path)
    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(
        name="a", instructions="x", model="gpt-4o-mini", output="silent",
        memory=MemoryConfig(history=history, auto_save="s1", user_id="u1"),
    )
    if history:
        agent._session_store = store

    def saved():
        if history:
            return [m.content for m in store.get_session("s1").messages]
        return [m["content"] for m in agent._memory_instance.resume_session("s1")["conversation_history"]]

    for number in (1, 2):
        result = getattr(agent, entry)(f"question {number}")
        if asyncio.iscoroutine(result):
            result = asyncio.run(result)
        assert result == "answer"
        assert saved() == [
            text for n in range(1, number + 1) for text in (f"question {n}", "answer")
        ]


@pytest.mark.parametrize("history", [False, True])
def test_overlapping_runs_save_each_message_once(tmp_path, monkeypatch, history):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # chat completions, never reached
    monkeypatch.setattr(AsyncCompletions, "create", _areply)
    monkeypatch.chdir(tmp_path)
    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(
        name="a", instructions="x", model="gpt-4o-mini", output="silent",
        memory=MemoryConfig(history=history, auto_save="s1", user_id="u1"),
    )
    if history:
        agent._session_store = store

    async def overlap():
        await asyncio.gather(*(agent.arun(f"question {n}") for n in range(8)))

    asyncio.run(overlap())
    if history:
        saved = [m.content for m in store.get_session("s1").messages]
    else:
        saved = [m["content"] for m in agent._memory_instance.resume_session("s1")["conversation_history"]]
    assert sorted(saved) == sorted([f"question {n}" for n in range(8)] + ["answer"] * 8)


@pytest.mark.parametrize("entry", ["run", "arun"])
def test_a_session_kept_by_history_is_not_saved_twice(tmp_path, monkeypatch, entry):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # chat completions, never reached
    monkeypatch.setattr(Completions, "create", _reply)
    monkeypatch.setattr(AsyncCompletions, "create", _areply)
    monkeypatch.chdir(tmp_path)
    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(
        name="a", instructions="x", model="gpt-4o-mini", output="silent",
        memory=MemoryConfig(history=True, auto_save="s1", session_id="s1", user_id="u1"),
    )
    agent._session_store = store

    result = getattr(agent, entry)("question")
    if asyncio.iscoroutine(result):
        asyncio.run(result)

    assert [m.content for m in store.get_session("s1").messages] == ["question", "answer"]
