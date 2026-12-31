"""With output="verbose" the task and the answer stand on the screen once, whoever sends the request."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.main import display_interaction
from praisonaiagents.model_harness import ScriptedModel, ScriptedReply, ScriptedToolCall

WAYS = {
    "chat": lambda agent, prompt: agent.chat(prompt),
    "achat": lambda agent, prompt: asyncio.run(agent.achat(prompt)),
}


def _agent(model, **options):
    return Agent(name="a", instructions="x", llm=model, output="verbose", **options)


@pytest.mark.parametrize("way", WAYS)
def test_agent(way, capsys):
    assert WAYS[way](_agent(ScriptedModel(["the answer"])), "the question") == "the answer"
    out = capsys.readouterr().out
    assert (out.count("the question"), out.count("the answer")) == (1, 1)


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("reasoning_steps", [False, True])
def test_agent_with_a_tool(way, reasoning_steps, capsys):
    def look():
        """Look."""
        return "found"

    first = ScriptedReply(text="I look first", tool_calls=(ScriptedToolCall("look"),))
    agent = _agent(ScriptedModel([first, "the answer"]), tools=[look])
    if way == "chat":
        agent.chat("the question", reasoning_steps=reasoning_steps)
    else:
        asyncio.run(agent.achat("the question", reasoning_steps=reasoning_steps))
    out = capsys.readouterr().out
    assert (out.count("the question"), out.count("I look first"), out.count("the answer")) == (1, 1, 1)


def test_the_approved_answer_is_shown(capsys):
    agent = _agent(ScriptedModel(["the draft"]), guardrails=lambda output: (True, "the better answer"))
    assert agent.chat("the question") == "the better answer"
    out = capsys.readouterr().out
    assert "the better answer" in out and "the draft" not in out


def test_an_llm_object_shows_its_own_answers(capsys):
    helper = ScriptedModel(["from the helper"])

    def ask():
        """Ask the helper."""
        return helper.get_response("a side question")

    assert ScriptedModel(["alone"]).get_response("hi") == "alone"
    assert "alone" in capsys.readouterr().out
    _agent(ScriptedModel([ScriptedModel.tool_call("ask"), "the answer"]), tools=[ask]).chat("the question")
    out = capsys.readouterr().out
    assert out.count("a side question") == 1 and out.count("the answer") == 1


def test_reasoning_stays_on_the_screen(capsys):
    display_interaction("the question", "Reasoning:\nbecause\n\nAnswer:\nthe answer", _answer_follows=True)
    out = capsys.readouterr().out
    assert "because" in out and "the answer" not in out and "the question" not in out


def test_callbacks_still_run(capsys):
    from praisonaiagents.main import register_display_callback, sync_display_callbacks

    seen = []
    before = sync_display_callbacks.get("interaction")
    register_display_callback("interaction", lambda response=None, **_: seen.append(response))
    try:
        display_interaction("the question", "the answer", _answer_follows=True)
    finally:
        sync_display_callbacks.pop("interaction")
        if before is not None:
            sync_display_callbacks["interaction"] = before
    assert seen == ["the answer"] and capsys.readouterr().out == ""
