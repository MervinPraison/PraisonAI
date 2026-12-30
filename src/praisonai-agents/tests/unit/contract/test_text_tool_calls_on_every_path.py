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
