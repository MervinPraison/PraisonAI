"""A team's default user does not replace a user that an agent named itself."""

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.agent import _knowledge_scope
from praisonaiagents.knowledge import Knowledge


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)


def _agent(user=None, **kwargs):
    if user:
        kwargs["memory"] = {"user_id": user}
    return Agent(name="a", instructions="x", llm="gpt-4o-mini", api_key="sk-test", output="silent", **kwargs)


def _team(agent, user=None):
    memory = {"memory": {"user_id": user}} if user else {}
    return AgentTeam(agents=[agent], tasks=[Task(description="d", agent=agent)], output="silent", **memory)


@pytest.mark.parametrize("own, team, expected", [
    (None, None, "praison"),
    ("alice", None, "alice"),
    (None, "bob", "bob"),
    ("alice", "bob", "bob"),
])
def test_which_user_an_agent_works_for(own, team, expected):
    agent = _agent(own)
    assert _team(agent, team).user_id == (team or "praison")
    assert agent.user_id == expected
    assert agent.clone_for_channel().user_id == expected


def test_an_agent_gets_its_own_user_back_in_a_later_team():
    alice, nobody = _agent("alice"), _agent()
    for agent in (alice, nobody):
        _team(agent, "bob")
        assert agent.user_id == "bob"
        _team(agent)
    assert alice.user_id == "alice"
    assert nobody.user_id == "praison"


def test_the_db_adapter_and_a_shared_knowledge_get_the_agents_user(tmp_path):
    seen = {}

    class Adapter:
        def on_agent_start(self, **kwargs):
            seen.update(kwargs)
            return []

    store = {"vector_store": {"provider": "sqlite", "config": {"db_path": str(tmp_path / "k.db")}}}
    agent = _agent("alice", knowledge=Knowledge(config=store))
    agent._db = Adapter()
    _team(agent)
    agent._init_db_session()
    assert seen["user_id"] == "alice"
    assert _knowledge_scope(agent)["user_id"] == "alice"
