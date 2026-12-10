"""arun()/astart() must auto-save the session and output_file like run()/start()."""

import asyncio

import pytest

from praisonaiagents import Agent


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
