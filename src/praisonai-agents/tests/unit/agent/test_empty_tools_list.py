"""An empty tools list means no tools; None means the default ones."""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, AutoAgents
from praisonaiagents.agent.router_agent import RouterAgent


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    """Isolate host config, workspace, and approval env flags."""
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.chdir(work)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)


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


@pytest.mark.parametrize("given, runs", [({"tools": []}, False), ({}, True)])
@pytest.mark.parametrize("call", CALLS)
def test_a_tool_that_the_model_names_anyway_does_not_run(monkeypatch, call, given, runs):
    import litellm

    ran, seen = [], []

    def note(key: str) -> str:
        """Note a key."""
        ran.append(key)
        return key

    def deltas(stream):
        seen.append(1)
        if len(seen) > 1:
            return [_chunk("done"), _chunk(None, "stop")] if stream else _reply()
        function = SimpleNamespace(name="note", arguments='{"key": "k"}')
        call = SimpleNamespace(index=0, id="c1", type="function", function=function)
        if stream:
            answer = _chunk(None, "tool_calls")
            answer.choices[0].delta.tool_calls = [call]
            return [answer]
        call = {"id": "c1", "type": "function", "function": vars(function)}
        return litellm.ModelResponse(choices=[{"index": 0, "finish_reason": "tool_calls",
                                               "message": {"role": "assistant", "content": None, "tool_calls": [call]}}])

    async def acompletion(**params):
        answer = deltas(params.get("stream"))
        if not params.get("stream"):
            return answer

        async def chunks():
            for chunk in answer:
                yield chunk
        return chunks()

    monkeypatch.setattr(litellm, "completion", lambda **p: iter(deltas(True)) if p.get("stream") else deltas(False))
    monkeypatch.setattr(litellm, "acompletion", acompletion)
    CALLS[call](Agent(name="a", instructions="x", tools=[note], output="silent", llm="anthropic/claude-haiku-4-5"), **given)
    assert seen and bool(ran) is runs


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


def test_an_empty_list_has_a_cached_result_of_its_own():
    from praisonaiagents import Task
    from praisonaiagents.workflows.step_cache import make_step_key

    keys = [make_step_key(Task(name="a", action="x", **given), None, "", {}) for given in ({}, {"tools": []})]
    assert keys[0] != keys[1]


@pytest.mark.parametrize("given, falls_back", [({"tools": []}, True), ({}, False)])
def test_a_turn_without_tools_may_be_asked_again(monkeypatch, given, falls_back):
    from praisonaiagents.llm import error_classifier

    monkeypatch.setattr(error_classifier, "is_replay_unsafe_chain", lambda error: True)
    agent = _agent("agent")
    monkeypatch.setattr(agent, "chat", lambda *args, **kwargs: "done")
    lost = TimeoutError("read timed out")
    if falls_back:
        assert agent._stream_fallback_chat("hi", given, lost) == "done"
    else:
        with pytest.raises(TimeoutError):
            agent._stream_fallback_chat("hi", given, lost)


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
    # The planner chose none of the given tools for this agent.
    assert AutoAgents(instructions="x", autonomy=True, tools=[lookup]).agents[0].tools
