"""``async_execution`` tasks that share one Agent overlap and keep their prompts apart."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, AgentTeam, Task

TOPICS = ("ALPHA", "BETA", "GAMMA")


def _answer(text):
    message = SimpleNamespace(content=text, tool_calls=None, role="assistant")
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None, model="m")


def _topics(messages, role="user"):
    text = " ".join(str(m["content"]) for m in messages if m["role"] == role)
    return [topic for topic in TOPICS if topic in text]


def _team(agent, **task_options):
    tasks = [
        Task(name=topic, description=f"Write about {topic}", agent=agent, expected_output="text",
             async_execution=True, **task_options)
        for topic in TOPICS
    ]
    return AgentTeam(agents=[agent], tasks=tasks)


def _agent(**options):
    return Agent(name="researcher", instructions="x", model="gpt-4o-mini", **options)


def test_tasks_overlap_and_see_only_their_own_prompt(monkeypatch):
    requests = []

    async def run():
        together = asyncio.Event()

        async def complete(self, messages, *args, **kwargs):
            requests.append(_topics(messages))
            if len(requests) == len(TOPICS):
                together.set()
            await asyncio.wait_for(together.wait(), 10)  # ends only if all tasks are in here at once
            return _answer(f"about {requests[-1]}")

        monkeypatch.setattr(Agent, "_achat_completion_with_retry", complete)
        agent = _agent()
        agent.chat_history = [{"role": "user", "content": "earlier"}]
        team = _team(agent)
        await team.astart()
        return agent, team

    agent, team = asyncio.run(run())

    assert sorted(requests) == [["ALPHA"], ["BETA"], ["GAMMA"]]
    assert [task.status for task in team.tasks.values()] == ["completed"] * 3
    # The agent itself keeps every turn, in task order.
    assert [m["role"] for m in agent.chat_history] == ["user"] + ["user", "assistant"] * 3
    assert [_topics([m]) for m in agent.chat_history[1::2]] == [["ALPHA"], ["BETA"], ["GAMMA"]]


def test_an_agent_with_a_session_keeps_its_transcript_in_order(monkeypatch):
    running = 0

    async def complete(self, messages, *args, **kwargs):
        nonlocal running
        running += 1
        assert running == 1
        await asyncio.sleep(0)
        running -= 1
        return _answer("ok")

    monkeypatch.setattr(Agent, "_achat_completion_with_retry", complete)
    agent = _agent()
    agent._session_id = "s1"
    agent._session_store_initialized = True
    team = _team(agent)
    asyncio.run(team.astart())

    assert [task.status for task in team.tasks.values()] == ["completed"] * 3
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant"] * 3


def test_a_retry_stays_on_the_fork_of_its_task(monkeypatch):
    agents = {}

    async def achat(self, prompt, **kwargs):
        [topic] = _topics([{"role": "user", "content": prompt}])
        agents.setdefault(topic, []).append(self)
        return "ok"

    def reject_first_beta(output):
        return (len(agents["BETA"]) > 1 or "BETA" not in agents, "again")

    monkeypatch.setattr(Agent, "achat", achat)
    agent = _agent()
    team = _team(agent, retry_delay=0)
    team.tasks[1].guardrail = team.tasks[1]._guardrail_fn = reject_first_beta
    asyncio.run(team.astart())

    first, second = agents["BETA"]
    assert first is second is not agent
    assert first is not agents["ALPHA"][0]
    assert team._task_forks == {}


@pytest.mark.parametrize("process", ["sequential", "workflow"])
def test_one_task_per_agent_runs_on_the_agent_itself(monkeypatch, process):
    used = []

    async def achat(self, prompt, **kwargs):
        used.append(self)
        return "ok"

    monkeypatch.setattr(Agent, "achat", achat)
    agent = _agent()
    task = Task(name="only", description="ALPHA", agent=agent, expected_output="text", async_execution=True)
    asyncio.run(AgentTeam(agents=[agent], tasks=[task], process=process).astart())
    assert used == [agent]
