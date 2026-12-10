"""arun()/astart() must auto-save the session and output_file like run()/start()."""

import asyncio
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import MemoryConfig, OutputConfig
from praisonaiagents.session import DefaultSessionStore


@pytest.fixture(autouse=True)
def isolated_project(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_PROJECT_ROOT", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(monkeypatch, *, auto_save="test-session"):
    agent = Agent(instructions="test", output="silent")
    agent.auto_save = auto_save
    saves = []

    async def fake_achat(prompt, **kwargs):
        return "reply"

    monkeypatch.setattr(agent, "achat", fake_achat)
    monkeypatch.setattr(agent, "_auto_save_session", lambda: saves.append(1))
    return agent, saves


@pytest.mark.parametrize("method", ["arun", "astart"])
def test_async_entry_points_auto_save_session(monkeypatch, method):
    agent, saves = _agent(monkeypatch)

    result = asyncio.run(getattr(agent, method)("hi"))

    assert result == "reply"
    assert saves == [1]


def test_astart_saves_output_file(monkeypatch):
    agent, _ = _agent(monkeypatch)
    written = []
    agent._output_file = "out.txt"
    monkeypatch.setattr(agent, "_save_output_to_file", written.append)

    asyncio.run(agent.astart("hi"))

    assert written == ["reply"]


def test_disabled_auto_save_skips_the_worker(monkeypatch):
    agent, saves = _agent(monkeypatch, auto_save=None)

    assert asyncio.run(agent.arun("hi")) == "reply"
    assert saves == []


def test_managed_backend_saves_only_once(monkeypatch):
    class Backend:
        async def execute(self, prompt, **kwargs):
            return "reply"

    agent = Agent(instructions="test", backend=Backend(), output="silent")
    agent.auto_save = "test-session"
    saves = []
    monkeypatch.setattr(agent, "_auto_save_session", lambda: saves.append(1))

    assert asyncio.run(agent.arun("hi")) == "reply"
    assert saves == [1]



@pytest.mark.asyncio
@pytest.mark.parametrize(("save", "cancel_first"), [
    ("session", False),
    ("output", False),
    ("output", True),
])
async def test_next_turn_waits_for_async_persistence(monkeypatch, tmp_path, save, cancel_first):
    memory = MemoryConfig(history=True, auto_save="test-session") if save == "session" else None
    output = OutputConfig(output_file="out.txt") if save == "output" else "silent"
    agent = Agent(instructions="test", memory=memory, output=output)
    prompts = []
    first_write = asyncio.Event()
    release_write = threading.Event()
    loop = asyncio.get_running_loop()

    async def complete_turn(prompt, **kwargs):
        prompts.append(prompt)
        result = f"reply to {prompt}"
        agent._append_to_chat_history({"role": "user", "content": prompt})
        agent._append_to_chat_history({"role": "assistant", "content": result})
        return result

    def wait_before_first_write(*args):
        if not first_write.is_set():
            loop.call_soon_threadsafe(first_write.set)
            assert release_write.wait(timeout=5)
        return writer(*args)

    monkeypatch.setattr(agent, "_achat_impl", complete_turn)
    if save == "session":
        agent._session_store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
        writer = agent._auto_save_session
        monkeypatch.setattr(agent, "_auto_save_session", wait_before_first_write)
        first = asyncio.create_task(agent.arun("first"))
    else:
        writer = agent._save_output_to_file
        monkeypatch.setattr(agent, "_save_output_to_file", wait_before_first_write)
        first = asyncio.create_task(agent.astart("first"))

    tasks = [first]
    second_started = asyncio.Event()

    async def start_second():
        second_started.set()
        return await agent.astart("second")

    try:
        await asyncio.wait_for(first_write.wait(), timeout=5)
        if cancel_first:
            first.cancel()
        tasks.append(asyncio.create_task(start_second()))
        await asyncio.wait_for(second_started.wait(), timeout=5)
        assert prompts == ["first"]
    finally:
        release_write.set()
        results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=5)

    if cancel_first:
        assert isinstance(results[0], asyncio.CancelledError)
    else:
        assert results[0] == "reply to first"
    assert results[1] == "reply to second"
    if save == "session":
        history = agent._session_store.get_chat_history("test-session")
        assert [message["content"] for message in history] == [
            "first", "reply to first", "second", "reply to second",
        ]
    else:
        assert (tmp_path / "out.txt").read_text() == "reply to second"
