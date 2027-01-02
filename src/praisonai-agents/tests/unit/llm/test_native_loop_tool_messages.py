"""The native client's two tool loops give the model the same messages.

``achat_completion_with_tools`` and ``chat_completion_with_tools_stream`` turn a
tool result into messages, and ``create_completion`` and ``acreate_completion``
build the request, with shared code.
"""

import asyncio
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

import praisonaiagents.llm.openai_client as oc
from praisonaiagents.llm.openai_client import OpenAIClient, ToolCall

MODEL = "gpt-4o-mini"


@dataclass
class Picture:
    content: list
    note: object = None


OPAQUE = object()
IMAGE = {"type": "image", "mimeType": "image/png", "data": "YWJj"}
RESULTS = {
    "a_dict": {"total": 1},
    "nothing": None,
    "zero": 0,
    "raw_bytes": b"abc",
    "opaque": OPAQUE,
    "failed": {"error": "nope"},
    "picture": Picture([IMAGE]),
    # JSON cannot hold a tuple key, with media or without.
    "unencodable": {(1, 2): 3},
    "unencodable_picture": Picture([IMAGE], {(1, 2): 3}),
}
NAMES = [*RESULTS, "boom", "broken_arguments"]
TOOLS = [{"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}
         for name in NAMES]


@pytest.fixture(autouse=True)
def isolate_client_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def execute(name, arguments, **kwargs):
    if name == "boom":
        raise ValueError("no such thing")
    return RESULTS[name]


def tool_call(kind, name):
    arguments = "{" if name == "broken_arguments" else "{}"
    function = {"name": name, "arguments": arguments}
    if kind == "dataclass":
        return ToolCall(id=f"call-{name}", type="function", function=function)
    return SimpleNamespace(id=f"call-{name}", type="function", function=SimpleNamespace(**function))


def reply(content, tool_calls):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(role="assistant", content=content, tool_calls=tool_calls),
        finish_reason="tool_calls" if tool_calls else "stop")])


def client_for(create):
    # Not an OpenAI URL, so the request is a Chat Completions one.
    client = OpenAIClient(api_key="sk-test-not-real", base_url="http://127.0.0.1:9/v1")

    async def acreate(**kwargs):
        return create(**kwargs)

    client._sync_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client._async_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=acreate)))
    return client


def run_loop(monkeypatch, loop, calls):
    """The messages of the loop's last request."""
    replies = iter([reply(None, calls), reply("done", None)])
    requests = []

    def create(**kwargs):
        requests.append(deepcopy(kwargs["messages"]))
        return [SimpleNamespace(choices=[])] if loop == "stream" else next(replies)

    client = client_for(create)
    kwargs = dict(messages=[{"role": "user", "content": "go"}], model=MODEL, tools=TOOLS,
                  execute_tool_fn=execute, verbose=False)
    if loop == "stream":
        with monkeypatch.context() as patch:
            patch.setattr(oc, "process_stream_chunks", lambda chunks: next(replies))
            list(client.chat_completion_with_tools_stream(**kwargs))
    else:
        asyncio.run(client.achat_completion_with_tools(stream=False, **kwargs))
    assert len(requests) == 2
    return requests[-1]


@pytest.mark.parametrize("kind", ["dataclass", "object"])
def test_both_loops_build_the_same_messages(monkeypatch, kind):
    calls = [tool_call(kind, name) for name in NAMES]
    whole = run_loop(monkeypatch, "whole", calls)
    assert run_loop(monkeypatch, "stream", calls) == whole

    assistant, replies, followups = whole[1], whole[2:2 + len(NAMES)], whole[2 + len(NAMES):]
    assert assistant["tool_calls"] == [
        {"id": c.id, "type": c.type, "function": c.function} if isinstance(c, ToolCall) else c
        for c in calls]
    # Every tool message comes before the media message of the picture.
    assert [m["tool_call_id"] for m in replies] == [f"call-{name}" for name in NAMES]
    assert [m["role"] for m in followups] == ["user", "user"]
    content = {name: m["content"] for name, m in zip(NAMES, replies)}
    assert content["a_dict"] == '{"total": 1}'
    assert content["nothing"] == "Function returned an empty output"
    assert content["zero"] == "0"
    assert content["raw_bytes"] == '"b\'abc\'"'
    assert content["opaque"] == '"%s"' % OPAQUE
    assert content["unencodable"] == '{"result": "{(1, 2): 3}"}'
    # The sibling field is kept only when JSON can hold the whole result.
    assert content["picture"] == '{"note": null}'
    assert content["unencodable_picture"] == "[tool returned media; see attached content]"
    assert content["failed"] == '{"error": "nope"}'
    assert content["boom"] == '{"error": "no such thing"}'
    assert "Invalid arguments JSON" in content["broken_arguments"]


@pytest.mark.parametrize("temperature", [None, 0.5])
@pytest.mark.parametrize("tools", [None, TOOLS[:1]], ids=["no-tools", "tools"])
@pytest.mark.parametrize("tool_choice", [None, "required"])
def test_sync_and_async_send_the_same_request(temperature, tools, tool_choice):
    requests = []
    client = client_for(lambda **kwargs: requests.append(deepcopy(kwargs)))
    messages = [{"role": "user", "content": "go"}]
    kwargs = dict(messages=messages, model=MODEL, temperature=temperature, tools=tools,
                  tool_choice=tool_choice, seed=7, max_tokens=None)
    client.create_completion(**kwargs)
    asyncio.run(client.acreate_completion(**kwargs))

    expected = {"model": MODEL, "messages": messages, "stream": False, "seed": 7}
    if temperature is not None:
        expected["temperature"] = temperature
    if tools:
        expected["tools"] = tools
        if tool_choice is not None:
            expected["tool_choice"] = tool_choice
    assert requests == [expected, expected]
    assert [list(request) for request in requests] == [list(expected)] * 2
