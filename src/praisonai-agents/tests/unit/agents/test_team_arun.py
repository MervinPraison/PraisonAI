"""D-10: AgentTeam and AutoAgents have arun(), like Agent and AgentFlow.

run() is the silent counterpart of start(); the async family had astart()
but no arun(). arun() is an alias of astart() (the async path never shows
start()'s verbose panels), so nothing changes for existing callers.
"""

import asyncio
import inspect

import pytest

from praisonaiagents import AgentTeam


def test_team_and_autoagents_have_arun():
    from praisonaiagents import AutoAgents

    for cls in (AgentTeam, AutoAgents):
        assert inspect.iscoroutinefunction(cls.arun), cls


def test_arun_returns_what_astart_returns(monkeypatch):
    calls = []

    async def fake_astart(self, content=None, return_dict=False, **kwargs):
        calls.append((content, return_dict, kwargs))
        return "done"

    monkeypatch.setattr(AgentTeam, "astart", fake_astart)
    team = AgentTeam.__new__(AgentTeam)
    assert asyncio.run(team.arun("ctx", return_dict=True, extra=1)) == "done"
    assert calls == [("ctx", True, {"extra": 1})]


def _count_token_summaries(monkeypatch, method, metrics):
    from praisonaiagents import Agent, OutputConfig, Task

    async def achat(self, prompt, **kwargs):
        return "ok"

    monkeypatch.setattr(Agent, "chat", lambda self, prompt, **kwargs: "ok")
    monkeypatch.setattr(Agent, "achat", achat)
    shown = []
    monkeypatch.setattr(AgentTeam, "display_token_usage", lambda self: shown.append(1))
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", api_key="sk-test",
                  output=OutputConfig(metrics=metrics))
    team = AgentTeam(agents=[agent], tasks=[Task(description="d", agent=agent)], output="silent")
    result = getattr(team, method)()
    assert (asyncio.run(result) if inspect.isawaitable(result) else result) == "ok"
    return len(shown)


@pytest.mark.parametrize("method", ["start", "run", "astart", "arun"])
def test_the_token_summary_is_shown_once_when_an_agent_asks_for_it(monkeypatch, method):
    assert _count_token_summaries(monkeypatch, method, metrics=True) == 1
    assert _count_token_summaries(monkeypatch, method, metrics=False) == 0


def test_a_failing_token_summary_does_not_fail_the_run(monkeypatch):
    def broken(self):
        raise RuntimeError("no summary")

    team = AgentTeam.__new__(AgentTeam)
    team.agents = [type("A", (), {"metrics": True})()]
    monkeypatch.setattr(AgentTeam, "display_token_usage", broken)
    team._show_token_usage_if_asked()
