"""A loop keeps the turns of a Session's agent, as a plain step does, and no item sees another's."""
import threading

import pytest

from praisonaiagents import Agent, Session
from praisonaiagents.workflows import AgentFlow, loop


def _scripted(agent, seen):
    """``chat()`` that records what the model would be sent and keeps the turn."""
    def chat(prompt, *args, **kwargs):
        seen.append([m["content"] for m in agent_of().chat_history])
        agent_of()._append_to_chat_history(
            {"role": "user", "content": prompt}, {"role": "assistant", "content": f"re {prompt}"})
        return f"re {prompt}"

    local = threading.local()

    def agent_of():
        return local.agent

    def bound(self, prompt, *args, **kwargs):
        local.agent = self
        return chat(prompt)

    return bound


def _asked(agent):
    return [m["content"] for m in agent.chat_history if m["role"] == "user"]


@pytest.mark.parametrize("parallel", [False, True])
def test_a_session_agent_keeps_every_item(monkeypatch, tmp_path, parallel):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    agent = Session(session_id="s-loop", memory_config={"provider": "sqlite"}).Agent(name="A", role="r", llm="gpt-4o-mini")
    monkeypatch.setattr(Agent, "chat", _scripted(agent, seen))
    flow = AgentFlow(steps=[loop(agent, over="items", parallel=parallel)], variables={"items": ["one", "two"]})

    flow.start("go")

    asked = _asked(agent)
    assert len(asked) == 2 and asked[0] == "go"
    # A sequential loop hands the first output to the second item, in the prompt.
    assert parallel or "re go" in asked[1]
    assert seen == [[], []]  # neither item was sent the other's turn


@pytest.mark.parametrize("parallel", [False, True])
def test_an_agent_without_a_session_keeps_none(monkeypatch, tmp_path, parallel):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    agent = Agent(name="A", role="r", llm="gpt-4o-mini")
    monkeypatch.setattr(Agent, "chat", _scripted(agent, seen))

    AgentFlow(steps=[loop(agent, over="items", parallel=parallel)],
              variables={"items": ["one", "two"]}).start("go")

    assert agent.chat_history == [] and seen == [[], []]


@pytest.mark.parametrize("inner_parallel", [False, True])
def test_a_loop_inside_a_parallel_loop_keeps_each_turn_once(monkeypatch, tmp_path, inner_parallel):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    agent = Session(session_id="s-nested", memory_config={"provider": "sqlite"}).Agent(name="A", role="r", llm="gpt-4o-mini")
    monkeypatch.setattr(Agent, "chat", _scripted(agent, seen))
    inner = loop(agent, over="parts", parallel=inner_parallel, var_name="part")

    AgentFlow(steps=[loop(inner, over="items", parallel=True)],
              variables={"items": ["one", "two"], "parts": ["x", "y"]}).start("go {{item}}")

    asked = _asked(agent)
    assert len(asked) == 4 and len({id(m) for m in agent.chat_history}) == len(agent.chat_history)
    # No inner item was sent a turn of the other outer item.
    assert all(len(sent) == 0 for sent in seen)


@pytest.mark.parametrize("inner_parallel", [False, True])
def test_a_loop_inside_a_parallel_branch_keeps_session_agent_turns(monkeypatch, tmp_path, inner_parallel):
    from praisonaiagents.workflows import parallel
    from praisonaiagents.task.task import Task

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    agent = Session(session_id="s-par-loop", memory_config={"provider": "sqlite"}).Agent(
        name="A", role="r", llm="gpt-4o-mini"
    )
    monkeypatch.setattr(Agent, "chat", _scripted(agent, seen))

    branch_0 = loop(Task(agent=agent, action="item-{{item}}"), over="items", parallel=inner_parallel)
    branch_1 = Task(agent=agent, action="sibling-branch")
    AgentFlow(
        steps=[parallel([branch_0, branch_1])],
        variables={"items": ["one", "two"]},
    ).start("go")

    asked = _asked(agent)
    assert len(asked) == 3
    assert asked[0].startswith("item-one")
    assert asked[1].startswith("item-two")
    assert asked[2].startswith("sibling-branch")
    assert len({id(m) for m in agent.chat_history}) == len(agent.chat_history)
    # Parallel branches and loop items stay isolated from each other while running.
    assert seen == [[], [], []]


@pytest.mark.parametrize("inner_parallel", [False, True])
def test_a_loop_inside_a_parallel_branch_for_non_session_agent_keeps_none(monkeypatch, tmp_path, inner_parallel):
    from praisonaiagents.workflows import parallel
    from praisonaiagents.task.task import Task

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []
    agent = Agent(name="A", role="r", llm="gpt-4o-mini")
    monkeypatch.setattr(Agent, "chat", _scripted(agent, seen))

    branch_0 = loop(Task(agent=agent, action="item-{{item}}"), over="items", parallel=inner_parallel)
    branch_1 = Task(agent=agent, action="sibling-branch")
    AgentFlow(
        steps=[parallel([branch_0, branch_1])],
        variables={"items": ["one", "two"]},
    ).start("go")

    assert agent.chat_history == []
    assert seen == [[], [], []]

