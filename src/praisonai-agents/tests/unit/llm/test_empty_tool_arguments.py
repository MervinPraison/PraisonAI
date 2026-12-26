"""A tool call with no arguments ("" or null) means "call it with {}".

Anthropic-style streams and several OpenAI-compatible servers send a
parameterless tool call with an empty ``arguments`` string. The LiteLLM path
already treats that as ``{}``; the OpenAI client path and the repair check
reported it as invalid JSON instead.
"""
import types

from praisonaiagents.llm import LLM
from praisonaiagents.llm.openai_client import (
    ToolCall,
    _extract_tool_call_name_and_args,
    process_stream_chunks,
)

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Current time",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}]


def _chunk(tool_calls=None, finish=None):
    delta = types.SimpleNamespace(content=None, reasoning_content=None, tool_calls=tool_calls)
    choice = types.SimpleNamespace(delta=delta, finish_reason=finish, index=0)
    return types.SimpleNamespace(id="c", created=0, model="m", system_fingerprint=None,
                                 choices=[choice], usage=None)


def _tc(arguments):
    return types.SimpleNamespace(
        index=0, id="call_1", type="function",
        function=types.SimpleNamespace(name="get_time", arguments=arguments))


def test_streamed_call_without_arguments_parses_as_empty_dict():
    resp = process_stream_chunks([_chunk([_tc("")]), _chunk(finish="tool_calls")])
    (tc,) = resp.choices[0].message.tool_calls
    name, args, call_id, err = _extract_tool_call_name_and_args(tc)
    assert err is None
    assert (name, args, call_id) == ("get_time", {}, "call_1")


def test_empty_and_null_arguments_parse_as_empty_dict():
    for raw in ("", "  ", None):
        tc = ToolCall(id="call_1", type="function",
                      function={"name": "get_time", "arguments": raw})
        assert _extract_tool_call_name_and_args(tc) == ("get_time", {}, "call_1", None)


def test_broken_arguments_still_fail():
    tc = ToolCall(id="call_1", type="function",
                  function={"name": "get_time", "arguments": '{"tz": '})
    assert _extract_tool_call_name_and_args(tc)[3] is not None


def test_repair_check_accepts_call_without_arguments():
    # _validate_tool_call reads no instance state; skip __init__ so the
    # test does not touch provider setup or global config.
    llm = LLM.__new__(LLM)
    for raw in ("", None, "{}"):
        call = {"id": "call_1", "function": {"name": "get_time", "arguments": raw}}
        assert llm._validate_tool_call(call, TOOLS) is None
    bad = {"id": "call_1", "function": {"name": "get_time", "arguments": "{"}}
    assert llm._validate_tool_call(bad, TOOLS).startswith("Invalid arguments JSON")
