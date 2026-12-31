"""The A2U stream carries the events of the agents that ``serve unified`` runs."""

import asyncio
import json
import threading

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


async def _responses_model(self, **kwargs):
    """Responses API counterpart to ``_model``: asks for one tool call, then answers."""
    from openai.types.responses import Response

    has_tool_result = any(
        isinstance(item, dict) and item.get("type") == "function_call_output"
        for item in kwargs.get("input", ())
    )
    if has_tool_result:
        output = [{
            "type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": "It is 4.", "annotations": []}],
        }]
    else:
        output = [{
            "type": "function_call", "id": "fc_1", "call_id": "call_1",
            "status": "completed", "name": "add", "arguments": '{"a": 2, "b": 2}',
        }]
    return Response.model_validate({
        "id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
        "model": "gpt-4o-mini", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "output": output,
        "usage": {
            "input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    })


def _ask(query):
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    return Agent(name="Adder", instructions="Add.", tools=[add], llm="gpt-4o-mini").chat(query, stream=False)


@pytest.mark.parametrize("on_the_loop", [False, True])
def test_a_run_is_reported_from_start_to_answer(bus, monkeypatch, on_the_loop):
    pytest.importorskip("openai")
    from openai.resources.chat import AsyncCompletions
    from openai.resources.responses import AsyncResponses

    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL_NAME", "MODEL_NAME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(AsyncCompletions, "create", _model)
    monkeypatch.setattr(AsyncResponses, "create", _responses_model)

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


def test_arguments_with_strange_keys_or_a_loop_do_not_end_the_stream():
    loop = {"a": 1}
    loop["self"] = loop
    for arguments in ({(1, 2): "pair"}, loop):
        text = a2u_server.A2UEvent("agent.tool_call", {"tool": "t", "arguments": arguments}).to_sse()
        data = json.loads(text.split("data: ", 1)[1].split("\n", 1)[0])
        assert data == {"tool": "t", "arguments": str(arguments)}


def test_a_blocked_server_holds_a_limited_number_of_events(bus, monkeypatch):
    monkeypatch.setattr(a2u_server, "_QUEUE_MAX", 5)

    async def go():
        scheduled = []
        subscription = bus.subscribe().subscription_id
        events = bus.get_events(subscription)
        first = asyncio.create_task(events.__anext__())
        await asyncio.sleep(0)
        loop = asyncio.get_running_loop()
        schedule = loop.call_soon_threadsafe
        monkeypatch.setattr(loop, "call_soon_threadsafe", lambda *args: (scheduled.append(1), schedule(*args)))

        def flood():
            for number in range(50):
                bus.post(a2u_server.A2UEvent("n", {"number": number}))
        thread = threading.Thread(target=flood)
        thread.start()
        thread.join()  # the loop is blocked while the events come
        assert len(scheduled) == 5
        got = [(await first).data["number"]] + [(await events.__anext__()).data["number"] for _ in range(4)]
        assert got == [0, 1, 2, 3, 4]
        flood_again = threading.Thread(target=bus.post, args=(a2u_server.A2UEvent("n", {"number": 99}),))
        flood_again.start()
        flood_again.join()
        assert (await events.__anext__()).data["number"] == 99
        await events.aclose()

    asyncio.run(asyncio.wait_for(go(), timeout=20))
