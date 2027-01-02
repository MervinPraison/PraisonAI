"""What every model route sends and reports, compared with a stored record.

The loops in ``llm/llm.py``, ``llm/openai_client.py`` and ``agent/chat_mixin.py``
do one job in several copies. This test records each turn completely, so a change
that joins two copies can show that nothing else moved. It runs only by hand:
name a file in ``PRAISONAI_ROUTE_RECORD``. A turn that is not in the file yet is
written to it, a turn that is there is compared. So run it once on the code
before the change and once after it, with the same file. Do not run it with
``-n``: parallel workers would overwrite each other's entries.
"""

import asyncio
import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel

from praisonaiagents.config.feature_configs import ExecutionConfig
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, stub,
)

# Resolved now: the stub server fixture changes the working directory for each test.
RECORD = os.path.abspath(os.environ["PRAISONAI_ROUTE_RECORD"]) if os.environ.get("PRAISONAI_ROUTE_RECORD") else None
pytestmark = pytest.mark.skipif(not RECORD, reason="PRAISONAI_ROUTE_RECORD names no file")
KINDS = ("interaction", "instruction", "tool_call", "llm_start", "llm_end", "llm_content",
         "self_reflection", "error", "generating", "retry")
CLOCK = {"timestamp", "generation_time", "latency_ms", "elapsed_time", "elapsed_ms", "duration_ms",
         "usage", "console", "agent_id", "extra_headers", "user"}


class Answer(BaseModel):
    text: str


def lookup(query: str) -> str:
    """Look something up."""
    if query == "boom":
        raise ValueError("no such thing")
    return f"found {query}"


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items() if k not in CLOCK}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, BaseModel):
        return _plain(value.model_dump())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return type(value).__name__


def _event(event):
    kept = {"type": event.type.value}
    for name in ("content", "is_reasoning", "tool_call", "metadata", "error"):
        if getattr(event, name, None):
            kept[name] = _plain(getattr(event, name))
    return kept


SCENARIOS = {
    # name: (server state, arguments of the tool calls, limits, options of the turn)
    "answer": ({"tool_rounds": 0}, None, {}, {}),
    "two-rounds-of-two": ({"tool_rounds": 2, "tool_batch": 2}, None, {}, {}),
    "parallel": ({"tool_batch": 2}, None, {"parallel_tool_calls": True}, {}),
    "tool-raises": ({}, '{"query": "boom"}', {}, {}),
    "broken-arguments": ({}, '{"query": ', {}, {}),
    "step-limit": ({"tool_rounds": 5}, None, {"max_steps": 2}, {}),
    "tool-limit": ({"tool_rounds": 3, "tool_batch": 2}, None, {"max_tool_calls_per_turn": 3}, {}),
    "schema": ({}, None, {}, {"output_pydantic": Answer}),
}
AGENT_ROUTES = ("openai_client", "litellm_chat", "litellm_responses")
# The provider that cannot stream with tools and the Ollama message shapes have code of their own.
LLM_ROUTES = ("litellm_chat", "litellm_responses", "no_streamed_tools", "ollama")


@pytest.fixture
def seen(monkeypatch, stub):  # noqa: F811
    from praisonaiagents import main
    events = []
    for kind in KINDS:
        monkeypatch.setitem(main.sync_display_callbacks, kind,
                            lambda _kind=kind, **kw: events.append([_kind, _plain(kw)]))
    return events


@pytest.fixture
def arguments(monkeypatch):
    """Give each call its own arguments, or the broken ones a scenario asks for."""
    chat, responses = contract._chat_reply, contract._responses_output
    fixed = {}

    def chat_reply(req):
        message, finish = chat(req)
        for call in message.get("tool_calls") or ():
            call["function"]["arguments"] = fixed.get("all") or json.dumps({"query": call["id"]})
        if message.get("content") and fixed.get("text"):
            message["content"] = fixed["text"]
        return message, finish

    def responses_output(req):
        items = responses(req)
        for item in items:
            if item["type"] == "function_call":
                item["arguments"] = fixed.get("all") or json.dumps({"query": item["call_id"]})
            elif item["type"] == "message" and fixed.get("text"):
                item["content"][0]["text"] = fixed["text"]
        return items
    monkeypatch.setattr(contract, "_chat_reply", chat_reply)
    monkeypatch.setattr(contract, "_responses_output", responses_output)
    return fixed


def _drain(run):
    """The pieces a caller gets, or the error it gets."""
    try:
        out = run()
        return [str(piece) for piece in out] if hasattr(out, "__next__") else _plain(out)
    except Exception as error:
        return f"{type(error).__name__}: {error}"


def _compare(key, got):
    got = json.loads(json.dumps(got).replace(os.environ["OPENAI_BASE_URL"], "http://stub/v1"))
    path = Path(RECORD)
    record = json.loads(path.read_text()) if path.exists() else {}
    if key not in record:
        record[key] = got
        path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    assert got == record[key]


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("route", AGENT_ROUTES)
@pytest.mark.parametrize("mode", ["chat", "achat", "stream"])
def test_agent_turn(stub, seen, arguments, mode, route, scenario):  # noqa: F811
    state, args, limits, options = SCENARIOS[scenario]
    STATE.update(state)
    arguments["all"] = args
    if "output_pydantic" in options:
        arguments["text"] = '{"text": "hello"}'  # the reply has to parse as the schema
    agent = _agent(route, stub, tools=[lookup], execution=ExecutionConfig(**limits))
    events = []
    agent.stream_emitter.add_callback(lambda event: events.append(_event(event)))
    run = {"chat": lambda: agent.chat("go", **options),
           "achat": lambda: asyncio.run(agent.achat("go", **options)),
           "stream": lambda: agent.iter_stream("go", **options)}[mode]
    returned = _drain(run)
    if limits.get("parallel_tool_calls"):  # threads finish in any order
        events.sort(key=str), seen.sort(key=str)
    _compare(f"agent {mode} {route} {scenario}", {
        "returned": returned, "requests": _plain(REQUESTS), "callbacks": seen, "events": events,
        "history": _plain(agent.chat_history), "stop": agent.last_stop_reason,
        "tokens": [agent._total_tokens_in, agent._total_tokens_out]})


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("verbose", [False, True], ids=["quiet", "verbose"])
@pytest.mark.parametrize("stream", [False, True], ids=["whole", "streamed"])
@pytest.mark.parametrize("route", LLM_ROUTES)
@pytest.mark.parametrize("method", ["get_response", "get_response_async", "get_response_stream"])
def test_llm_call(stub, seen, arguments, monkeypatch, method, route, stream, verbose, scenario):  # noqa: F811
    if method == "get_response_stream" and not stream:
        pytest.skip("it always streams")
    from praisonaiagents.llm.llm import LLM
    state, args, limits, options = SCENARIOS[scenario]
    STATE.update(state)
    arguments["all"] = args
    if "output_pydantic" in options:
        arguments["text"] = '{"text": "hello"}'  # the reply has to parse as the schema
    llm = LLM(model="openai/gpt-4o-mini" if route == "litellm_responses" else "openai/local-model",
              base_url=stub, api_key="sk-local-fake")
    if route == "no_streamed_tools":
        monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: False)
    if route == "ollama":
        monkeypatch.setattr(LLM, "_is_ollama_provider", lambda self: True)
    ran, events = [], []

    def execute(name, arguments, tool_call_id=None):
        ran.append([name, dict(arguments), tool_call_id])
        return lookup(**arguments)
    kwargs = dict(options, tools=[lookup], execute_tool_fn=execute, verbose=verbose, agent_name="c")
    if "max_steps" in limits:
        kwargs["max_iterations"] = limits["max_steps"]
    for name in ("max_tool_calls_per_turn", "parallel_tool_calls"):
        if name in limits:
            kwargs[name] = limits[name]
    if method != "get_response_stream":
        kwargs.update(stream=stream, emit_events=True, stream_callback=lambda event: events.append(_event(event)))
    call = getattr(llm, method)
    returned = _drain(lambda: asyncio.run(call("go", **kwargs)) if method.endswith("async") else call("go", **kwargs))
    if limits.get("parallel_tool_calls"):
        ran.sort(key=str), events.sort(key=str), seen.sort(key=str)
    _compare(f"llm {method} {route} {'streamed' if stream else 'whole'} {'verbose' if verbose else 'quiet'} {scenario}", {
        "returned": returned, "requests": _plain(REQUESTS), "tools": ran, "callbacks": seen,
        "events": events, "stop": llm._last_stop_reason})
