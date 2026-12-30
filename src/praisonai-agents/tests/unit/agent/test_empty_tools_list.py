"""An empty tools list means no tools; None means the default ones."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, AutoAgents
from praisonaiagents.agent.router_agent import RouterAgent


def lookup(key: str) -> str:
    """Look a key up."""
    return key


def _chunk(text, finish=None):
    delta = SimpleNamespace(content=text, tool_calls=None, role="assistant", reasoning_content=None)
    return SimpleNamespace(
        id="1", model="m", usage=None,
        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=finish)])


def _reply():
    message = SimpleNamespace(content="done", tool_calls=None, role="assistant", reasoning_content=None)
    return SimpleNamespace(
        id="1", model="m", usage=None,
        choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")])


@pytest.fixture
def requests(monkeypatch):
    """The parameters of each model request, answered without a network."""
    import litellm

    seen = []

    def completion(**params):
        seen.append(params)
        return iter([_chunk("done"), _chunk(None, "stop")]) if params.get("stream") else _reply()

    async def acompletion(**params):
        seen.append(params)
        if not params.get("stream"):
            return _reply()

        async def chunks():
            yield _chunk("done")
            yield _chunk(None, "stop")
        return chunks()

    monkeypatch.setattr(litellm, "completion", completion)
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return seen


CALLS = {
    "chat": lambda agent, **kw: agent.chat("hi", **kw),
    "achat": lambda agent, **kw: asyncio.run(agent.achat("hi", **kw)),
    "iter_stream": lambda agent, **kw: "".join(agent.iter_stream("hi", **kw)),
    "start": lambda agent, **kw: "".join(agent.start("hi", stream=True, **kw)),
}


def _agent(kind):
    options = dict(name="a", instructions="x", tools=[lookup], output="silent")
    if kind == "router":
        return RouterAgent(models=["anthropic/claude-haiku-4-5"], **options)
    return Agent(llm="anthropic/claude-haiku-4-5", **options)


@pytest.mark.parametrize("kind", ["agent", "router"])
@pytest.mark.parametrize("call", CALLS)
def test_an_empty_list_offers_no_tool_for_the_turn(requests, kind, call):
    agent = _agent(kind)
    CALLS[call](agent, tools=[])
    assert requests and not any(params.get("tools") for params in requests)
    requests.clear()
    for given in ({}, {"tools": None}):
        CALLS[call](agent, **given)
        assert [t["function"]["name"] for t in requests[-1]["tools"]] == ["lookup"]


def test_a_streamed_turn_with_an_empty_list_runs_no_tool(requests):
    agent = _agent("agent")
    scopes = []
    enter = agent._enter_turn_tool_scope
    agent._enter_turn_tool_scope = lambda tools: scopes.append(tools) or enter(tools)
    list(agent.iter_stream("hi", tools=[]))
    assert all(scope == [] for scope in scopes)


def test_autonomy_adds_its_tools_only_when_none_were_given():
    assert Agent(instructions="x", autonomy=True).tools
    assert Agent(instructions="x", autonomy=True, tools=None).tools
    for empty in ([], ()):
        agent = Agent(instructions="x", autonomy=True, tools=empty)
        assert not agent.tools
        assert not agent.clone_for_channel().tools


def test_a_step_with_an_empty_list_gets_no_tools():
    from praisonaiagents import Task, Workflow

    flow = Workflow(steps=[], autonomy=True, default_agent_config={"tools": [lookup]})
    assert flow._action_agent(Task(name="a", action="x"), "gpt-6-luna").tools == [lookup]
    assert not flow._action_agent(Task(name="a", action="x", tools=[]), "gpt-6-luna").tools
    flow.default_agent_config = None
    assert flow._action_agent(Task(name="a", action="x"), "gpt-6-luna").tools
    assert not flow._action_agent(Task(name="a", action="x", tools=[]), "gpt-6-luna").tools


def test_tools_named_for_autonomy_are_still_added():
    agent = Agent(instructions="x", tools=[], autonomy={"default_tools": [lookup]})
    assert agent.tools == [lookup]


def test_auto_agents_tell_an_empty_list_from_none(monkeypatch):
    from praisonaiagents.agents.autoagents import AgentConfig, AutoAgentsConfig, TaskConfig

    plan = AutoAgentsConfig(main_instruction="x", process_type="sequential", agents=[AgentConfig(
        name="w", role="w", goal="g", backstory="b", tools=[],
        tasks=[TaskConfig(name="t", description="d", expected_output="o", tools=[])])])
    monkeypatch.setattr(AutoAgents, "_generate_config", lambda self: plan)
    assert AutoAgents(instructions="x", autonomy=True).agents[0].tools
    assert not AutoAgents(instructions="x", autonomy=True, tools=[]).agents[0].tools
