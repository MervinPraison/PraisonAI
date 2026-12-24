"""A streaming tool call that SUCCEEDS but returns a non-JSON-serializable
value must not be reported to the model as an execution error.

The non-streaming sync/async loops in ``openai_client.py`` guard JSON
serialization separately from tool execution, so a tool returning a
``bytes`` value falls into the
``except (TypeError, ValueError)`` branch and is stringified. The streaming
loop, ``chat_completion_with_tools_stream``, previously wrapped execution *and*
serialization in one ``try`` with only a generic ``except Exception`` -- so the
same successful tool call was mislabelled ``"Error executing function: ..."``.

This test drives the streaming loop with a tool that succeeds and returns a
``bytes`` value and asserts the tool result carried to the model contains the
serialized value, not an error string.
"""
import json
import types

import pytest

from praisonaiagents.llm.openai_client import OpenAIClient
import praisonaiagents.llm.openai_client as oc
from praisonaiagents.llm.llm import LLMResponseError


class _Fn:
    def __init__(self, name, args):
        self.name = name
        self.arguments = json.dumps(args)


class _ToolCall:
    def __init__(self, id, name, args):
        self.id = id
        self.type = "function"
        self.function = _Fn(name, args)


class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls


class _FinalResp:
    def __init__(self, msg):
        self.choices = [types.SimpleNamespace(message=msg, finish_reason="tool_calls")]


class _Stream:
    def __iter__(self):
        return iter((types.SimpleNamespace(choices=[]),))


class _Completions:
    def create(self, **kwargs):
        return _Stream()


def test_streaming_non_serializable_success_is_not_reported_as_error(monkeypatch):
    client = OpenAIClient(api_key="sk-not-a-real-key")

    tool_call = _ToolCall("c1", "read_payload", {})
    scripted = iter([
        _FinalResp(_Msg(tool_calls=[tool_call])),
        _FinalResp(_Msg(content="done", tool_calls=None)),
    ])

    fake_sync = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions())
    )
    monkeypatch.setattr(type(client), "sync_client",
                        property(lambda self: fake_sync))
    monkeypatch.setattr(oc, "process_stream_chunks",
                        lambda chunks: next(scripted))

    def execute_tool_fn(name, arguments, **kwargs):
        # Tool SUCCEEDS and returns a non-JSON-serializable value.
        return {"data": b"sample"}

    messages = [{"role": "user", "content": "read the payload"}]
    list(client.chat_completion_with_tools_stream(
        messages=messages,
        model="gpt-4o-mini",
        tools=[lambda: None],
        execute_tool_fn=execute_tool_fn,
        verbose=False,
        max_iterations=2,
    ))

    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert tool_msgs, "no tool result message was appended for the model"
    content = tool_msgs[-1]["content"]
    assert not content.startswith("Error executing function"), (
        f"successful tool wrongly reported as an error: {content!r}"
    )
    # All loops now share one result serializer (Issue #7570): a bytes leaf
    # keeps its repr inside the JSON payload instead of the old repr-wrapped
    # {"result": "..."} fallback.
    payload = json.loads(content)
    assert payload == {"data": "b'sample'"}


def test_streaming_tool_execution_failure_still_reported_as_error(monkeypatch):
    """A tool that genuinely raises must still surface an execution error --
    the split try/except must not swallow real failures."""
    client = OpenAIClient(api_key="sk-not-a-real-key")

    tool_call = _ToolCall("c1", "boom", {})
    scripted = iter([
        _FinalResp(_Msg(tool_calls=[tool_call])),
        _FinalResp(_Msg(content="done", tool_calls=None)),
    ])
    fake_sync = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions())
    )
    monkeypatch.setattr(type(client), "sync_client",
                        property(lambda self: fake_sync))
    monkeypatch.setattr(oc, "process_stream_chunks",
                        lambda chunks: next(scripted))

    def execute_tool_fn(name, arguments, **kwargs):
        raise RuntimeError("kaboom")

    messages = [{"role": "user", "content": "explode"}]
    list(client.chat_completion_with_tools_stream(
        messages=messages,
        model="gpt-4o-mini",
        tools=[lambda: None],
        execute_tool_fn=execute_tool_fn,
        verbose=False,
        max_iterations=2,
    ))

    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    assert tool_msgs, "no tool result message was appended for the model"
    content = tool_msgs[-1]["content"]
    payload = json.loads(content)
    assert "error" in payload
    assert "kaboom" in payload["error"]


def _run_stream(monkeypatch, arguments, stream_error=None):
    client, ran = OpenAIClient(api_key="sk-not-a-real-key"), []
    call = _ToolCall("c1", "read_payload", {})
    call.function.arguments = arguments
    replies = iter([_FinalResp(_Msg(tool_calls=[call])), _FinalResp(_Msg(content="done"))])
    monkeypatch.setattr(type(client), "sync_client", property(lambda self: types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=_Completions()))))

    def process(chunks):
        if stream_error:
            raise stream_error
        return next(replies)

    monkeypatch.setattr(oc, "process_stream_chunks", process)
    messages = [{"role": "user", "content": "read the payload"}]
    out = list(client.chat_completion_with_tools_stream(
        messages=messages, model="gpt-4o-mini", tools=[lambda: None], verbose=False,
        execute_tool_fn=lambda *args, **kwargs: ran.append(args), max_iterations=2,
    ))
    return out, ran, messages


@pytest.mark.parametrize("arguments", ["null", "[1]", "{broken"])
def test_streaming_bad_arguments_go_back_to_the_model(monkeypatch, arguments):
    out, ran, messages = _run_stream(monkeypatch, arguments)
    replies = [m for m in messages if m.get("role") == "tool"]
    assert ran == [] and not any("Error" in text for text in out)
    assert [r["tool_call_id"] for r in replies] == ["c1"]
    assert "Invalid arguments JSON" in replies[0]["content"]


@pytest.mark.parametrize("error", [LLMResponseError("cut"), ConnectionError("connection lost")])
def test_streaming_a_failed_model_reply_raises_instead_of_becoming_answer_text(monkeypatch, error):
    with pytest.raises(type(error)):
        _run_stream(monkeypatch, "{}", stream_error=error)
