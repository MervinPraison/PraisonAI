"""``reasoning_steps=True`` returns the answer of a LiteLLM model, with and without reasoning in the reply."""

import pytest

from praisonaiagents.config.feature_configs import OutputConfig
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, STATE, _agent, _tool_outputs, _turn, stub,
)


@pytest.fixture(params=[None, "I counted."], ids=["plain", "reasoned"])
def reasoning(request, monkeypatch):
    reply = server._chat_reply

    def with_reasoning(req):
        message, finish = reply(req)
        return (dict(message, reasoning_content=request.param) if request.param else message), finish
    monkeypatch.setattr(server, "_chat_reply", with_reasoning)
    return request.param


def lookup(query: str) -> str:
    """Look something up."""
    return "found it"


@pytest.mark.parametrize("rounds", [0, 1], ids=["no-tool", "tool"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ["litellm_chat", "litellm_responses"])
def test_reasoning_steps_returns_the_answer(stub, reasoning, mode, route, rounds):
    STATE["tool_rounds"] = rounds
    agent = _agent(route, stub, tools=[lookup], output=OutputConfig(reasoning_steps=True, verbose=False))
    assert _turn(agent, mode) == "hello"
    assert ["found it" in out for out in _tool_outputs()] == [True] * rounds
    assert len(REQUESTS) == rounds + 1
    assert all(request["tools"] and not request.get("stream") for _, request in REQUESTS)


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_output_debug_answers(stub, reasoning, mode):
    """The preset "debug" switches reasoning_steps on."""
    assert _turn(_agent("litellm_chat", stub, output="debug"), mode) == "hello"


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_verbose_output_shows_the_reasoning(stub, monkeypatch, reasoning, mode):
    from praisonaiagents.llm.llm import _get_display_functions
    shown = []
    monkeypatch.setitem(_get_display_functions(), "display_interaction",
                        lambda message, response, **kw: shown.append((kw.get("_display_prefix"), response)))
    agent = _agent("litellm_chat", stub, output=OutputConfig(reasoning_steps=True, verbose=True))
    assert _turn(agent, mode) == "hello"
    assert shown == [(f"Reasoning:\n{reasoning}", "Answer:\nhello") if reasoning else (None, "hello")]


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_verbose_output_shows_the_reasoning_of_a_tool_round(stub, monkeypatch, reasoning, mode):
    from praisonaiagents.llm.llm import _get_display_functions
    STATE["tool_rounds"], shown = 1, []
    monkeypatch.setitem(_get_display_functions(), "display_interaction",
                        lambda message, response, **kw: shown.append((response, kw.get("_intermediate", False))))
    agent = _agent("litellm_chat", stub, tools=[lookup], output=OutputConfig(reasoning_steps=True, verbose=True))
    assert _turn(agent, mode) == "hello"
    if reasoning:
        assert shown[:2] == [(f"Reasoning:\n{reasoning}", True), ("Answer:\nhello", False)]
    assert not any(response == "Answer:\n" for response, _ in shown)
