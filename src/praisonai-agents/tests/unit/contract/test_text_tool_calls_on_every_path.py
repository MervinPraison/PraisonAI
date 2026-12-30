"""A tool call that a model writes as ``<tool_call>`` text runs on every LiteLLM path."""

import json

import pytest

from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import REQUESTS, _agent, _turn, stub  # noqa: F401

PATHS = [("chat", {}), ("achat", {}), ("achat", {"stream": True}), ("stream", {})]


@pytest.fixture
def ran():
    return []


@pytest.fixture
def weather(ran):
    def weather(city: str) -> str:
        """Tell the weather of a city."""
        ran.append(city)
        return "sunny"
    return weather


def _model_writes(monkeypatch, text):
    """The first reply is ``text``, the one after a tool result is "hello"."""
    def reply(request):
        done = any("sunny" in str(m.get("content")) for m in request["messages"])
        return {"role": "assistant", "content": "hello" if done else text}, "stop"

    monkeypatch.setattr(contract, "_chat_reply", reply)


CALL = '<tool_call>{"name": "%s", "arguments": {"city": "Paris"}}</tool_call>'


@pytest.mark.parametrize("mode, options", PATHS)
@pytest.mark.parametrize("model", ["openai/local-model", "openai/qwen3"])
def test_the_tool_runs_and_the_answer_follows(stub, monkeypatch, ran, weather, mode, options, model):
    _model_writes(monkeypatch, "Let me look. " + CALL % "weather")
    answer = _turn(_agent("litellm_chat", stub, llm=model, tools=[weather]), mode, **options)
    assert ran == ["Paris"]
    assert answer.endswith("hello")
    assert len(REQUESTS) == 2


@pytest.mark.parametrize("mode, options", PATHS)
@pytest.mark.parametrize("text", [
    "Example:\n```\n" + CALL % "weather" + "\n```",      # shown, not meant
    CALL % "delete_all",                                   # not a tool of this agent
    json.dumps({"name": "weather", "arguments": {}}),     # a plain JSON answer
])
def test_other_text_stays_an_answer(stub, monkeypatch, ran, weather, mode, options, text):
    _model_writes(monkeypatch, text)
    agent = _agent("litellm_chat", stub, llm="openrouter/qwen/qwen3-32b", tools=[weather])
    answer = _turn(agent, mode, **options)
    assert ran == []
    assert answer.strip() == text
    assert len(REQUESTS) == 1


@pytest.mark.parametrize("streams_tools", [True, False])
@pytest.mark.parametrize("mode, options", PATHS)
def test_a_second_call_after_a_tool_result_runs_too(stub, monkeypatch, ran, weather, mode, options, streams_tools):
    from praisonaiagents.llm.llm import LLM

    def reply(request):
        cities = ["Paris", "Rome"][sum("sunny" in str(m.get("content")) for m in request["messages"]):]
        call = 'Next city. <tool_call>{"name": "weather", "arguments": {"city": "%s"}}</tool_call> One moment.'
        return {"role": "assistant", "content": call % cities[0] if cities else "hello"}, "stop"

    monkeypatch.setattr(contract, "_chat_reply", reply)
    monkeypatch.setattr(LLM, "_supports_streaming_tools", lambda self: streams_tools)
    answer = _turn(_agent("litellm_chat", stub, llm="openai/local-model", tools=[weather]), mode, **options)
    assert ran == ["Paris", "Rome"]
    assert answer.endswith("hello") and "Rome" not in answer
    if mode == "stream":  # the text around the call reaches the caller
        assert answer.endswith("Next city.  One moment.hello")
    assert len(REQUESTS) == 3


@pytest.mark.parametrize("text, rest", [
    ('{"name": "weather", "arguments": {}}', ""),
    ('A <tool_call>{"name": "weather"}</tool_call> B <function=weather>{}</function> C', "A  B  C"),
    ('Thought: look.\nAction: weather\nAction Input: {"city": "Rome"}\nDone.', "Thought: look.\n\nDone."),
    ('See\n```\n<tool_call>{"name": "x"}</tool_call>\n```\n<|python_tag|>{"name": "weather", "parameters": {}}',
     'See\n```\n<tool_call>{"name": "x"}</tool_call>\n```'),
])
def test_the_text_around_a_recovered_call(text, rest):
    from praisonaiagents.llm.adapters import _text_without_tool_calls
    assert _text_without_tool_calls(text) == rest
