"""arun()/astart() must auto-save the session and output_file like run()/start()."""

import asyncio

import pytest

from praisonaiagents import Agent


def _agent(monkeypatch):
    agent = Agent(instructions="test", output="silent")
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
