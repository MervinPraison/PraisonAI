"""``context=True`` shortens a prompt that is too long, and every route sends the short one only."""

import pytest

from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _cells, _turn, stub,
)

LONG = "word and more " * 60000
PIXEL = "data:image/png;base64,iVBORw0KGgo="


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


def _user_messages():
    """What each request of the turn sends in the user's name."""
    return [[m["content"] for m in request.get("messages") or request["input"] if m.get("role") == "user"]
            for _, request in REQUESTS]


@pytest.mark.parametrize("rounds", [0, 1], ids=["no-tool", "tool"])
@pytest.mark.parametrize("mode,route", _cells())
def test_a_long_prompt_is_sent_once_and_shortened(stub, mode, route, rounds):
    STATE["tool_rounds"] = rounds
    agent = _agent(route, stub, context=True, tools=[lookup])
    assert _turn(agent, mode, LONG) == "hello"
    assert len(REQUESTS) == rounds + 1
    for sent in _user_messages():
        assert len(sent) == 1
        assert 0 < len(sent[0]) < len(LONG)
    assert [m["content"] for m in agent.chat_history if m["role"] == "user"] == [LONG]


@pytest.mark.parametrize("context", [True, False])
@pytest.mark.parametrize("mode,route", _cells())
def test_a_short_prompt_and_the_history_are_sent_unchanged(stub, mode, route, context):
    agent = _agent(route, stub, context=context)
    _turn(agent, mode, "first")
    _turn(agent, mode, "second")
    assert _user_messages() == [["first"], ["first", "second"]]


@pytest.mark.parametrize("mode,route", _cells())
def test_a_long_prompt_after_earlier_turns_is_sent_once(stub, mode, route):
    agent = _agent(route, stub, context=True)
    _turn(agent, mode, "first")
    _turn(agent, mode, LONG)
    sent = _user_messages()[-1]
    assert [text for text in sent if text != "first"] == [sent[-1]]
    assert len(sent[-1]) < len(LONG)


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_a_failing_context_step_sends_the_full_prompt_once(stub, monkeypatch, mode, route):
    agent = _agent(route, stub, context=True)

    def broken(*args, **kwargs):
        raise RuntimeError("context step failed")
    monkeypatch.setattr(agent.context_manager, "process", broken)
    monkeypatch.setattr(agent.context_manager, "emergency_truncate", broken)
    assert _turn(agent, mode, LONG) == "hello"
    assert _user_messages() == [[LONG]]


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_a_prompt_with_a_picture_is_sent_once(stub, mode, route):
    prompt = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": PIXEL}}]
    assert _turn(_agent(route, stub, context=True), mode, prompt) == "hello"
    sent, = _user_messages()
    assert len(sent) == 1
    assert PIXEL in str(sent[0]) and "what is this?" in str(sent[0])
