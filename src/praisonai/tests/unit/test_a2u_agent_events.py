"""The A2U stream carries the events of the agents that ``serve unified`` runs."""

import asyncio

import pytest

pytest.importorskip("starlette")

from praisonaiagents import Agent
from praisonaiagents.hooks.registry import HookRegistry, get_default_registry, set_default_registry

from praisonai.cli.features.serve import ServeHandler
from praisonai.endpoints import a2u_server


@pytest.fixture
def bus(monkeypatch):
    before = get_default_registry()
    set_default_registry(HookRegistry())
    monkeypatch.setattr(a2u_server, "_agent_hooks_added", False)
    monkeypatch.setattr(a2u_server, "_event_bus", None)
    yield a2u_server.get_event_bus()
    set_default_registry(before)


def _served(work):
    """Run ``work`` as the unified server does and return the events of a connected client."""

    async def go():
        bus = a2u_server.get_event_bus()
        subscription = bus.subscribe().subscription_id
        seen = []

        async def client():
            async for event in bus.get_events(subscription):
                seen.append((event.event_type, event.data))
                if event.event_type in ("agent.completed", "agent.error"):
                    return

        listening = asyncio.create_task(client())
        await asyncio.sleep(0)  # the client is connected
        try:
            await ServeHandler._published_runner(work)("What is 2 + 2?")
        except RuntimeError:
            pass
        await listening
        # Every event of the run names it, so that runs at the same time can be told apart.
        assert len({data.pop("run_id") for _, data in seen}) == 1
        return seen

    return asyncio.run(asyncio.wait_for(go(), timeout=20))


async def _model(self, **kwargs):
    """The provider: it asks for one tool call, then answers."""
    from openai.types.chat import ChatCompletion

    message = {"role": "assistant", "content": "It is 4."}
    if not any(m["role"] == "tool" for m in kwargs["messages"]):
        message = {"role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 2, "b": 2}'}}]}
    return ChatCompletion.model_validate({
        "id": "c", "created": 1, "model": "m", "object": "chat.completion",
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "stop" if message["content"] else "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })


def _ask(query):
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    return Agent(name="Adder", instructions="Add.", tools=[add], llm="gpt-4o-mini").chat(query, stream=False)


@pytest.mark.parametrize("on_the_loop", [False, True])
def test_a_run_is_reported_from_start_to_answer(bus, monkeypatch, on_the_loop):
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setattr(openai.resources.chat.AsyncCompletions, "create", _model)

    async def work(query):
        # An agent that holds the loop of the client must not wait for that loop.
        return _ask(query) if on_the_loop else await asyncio.to_thread(_ask, query)

    who = {"agent_id": "Adder", "agent_name": "Adder"}
    assert _served(work) == [
        ("agent.started", who),
        ("agent.tool_call", {**who, "tool_name": "add", "arguments": {"a": 2, "b": 2}}),
        ("agent.response", {"agent_id": "agents", "response": "It is 4."}),
        ("agent.completed", {"agent_id": "agents", "result": "It is 4."}),
    ]


def test_runs_at_the_same_time_have_their_own_id(bus):
    async def work(query):
        first = a2u_server.current_run_id.get()
        await asyncio.sleep(0)
        assert a2u_server.current_run_id.get() == first
        return first

    async def go():
        run = ServeHandler._published_runner(work)
        return await asyncio.gather(run("a"), run("b"))

    ids = asyncio.run(go())
    assert len(set(ids)) == 2 and None not in ids


def test_a_failed_run_is_an_error_without_details(bus):
    async def work(query):
        raise RuntimeError("a private detail")

    assert _served(work) == [("agent.error", {"agent_id": "agents", "error": "Agent invocation failed"})]


def test_a_workflow_that_returns_its_failure_is_an_error(bus, monkeypatch, tmp_path):
    import praisonai
    from praisonai.agents_generator import _FailedWorkflowOutput

    async def arun(**kwargs):
        return _FailedWorkflowOutput("step 2 failed: a private detail")

    monkeypatch.setattr(praisonai, "arun", arun)
    path = tmp_path / "agents.yaml"
    path.write_text("process: workflow\n")
    run = ServeHandler._yaml_query_runner(str(path))
    assert _served(run) == [("agent.error", {"agent_id": "agents", "error": "Agent invocation failed"})]


def test_the_hooks_are_added_once(bus):
    a2u_server.publish_agent_events()
    a2u_server.publish_agent_events()
    assert len(get_default_registry()) == 2


def test_arguments_that_json_does_not_know_do_not_end_the_stream():
    assert "Path" in a2u_server.A2UEvent("agent.tool_call", {"arguments": {"x": type("Path", (), {})()}}).to_sse()
