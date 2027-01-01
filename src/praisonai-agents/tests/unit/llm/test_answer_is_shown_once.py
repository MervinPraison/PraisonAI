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


def test_standalone_llm_with_cancel_token_shows_its_own_answer(capsys):
    from praisonaiagents.agent.interrupt import InterruptController

    assert (
        ScriptedModel(["alone"]).get_response(
            "hi", stream=False, cancel_token=InterruptController()
        )
        == "alone"
    )
    out = capsys.readouterr().out
    assert "hi" in out and "alone" in out


def test_helper_llm_sharing_console_with_agent_still_shows_its_own_answer(capsys):
    main_model = ScriptedModel([ScriptedModel.tool_call("ask"), "the answer"])
    helper = ScriptedModel(["from the helper"])
    # Share the exact same console instance as the agent's LLM.
    helper._console = main_model.console

    def ask():
        """Ask the helper."""
        return helper.get_response("a side question", stream=False)

    _agent(main_model, tools=[ask]).chat("the question")
    out = capsys.readouterr().out
    assert out.count("a side question") == 1
    assert out.count("from the helper") == 2  # once in helper's own display, once in tool return
    assert out.count("the answer") == 1


def test_verbose_planner_model_still_prints_plan_while_chat_suppresses_duplicate(capsys):
    from types import SimpleNamespace

    planner_llm = ScriptedModel(["Step 1: inspect files"])
    planner = SimpleNamespace(_get_llm=lambda: planner_llm, llm_model=planner_llm.model)
    agent = _agent(ScriptedModel(["the final answer"]))

    plan = agent._ask_planner_model(planner, {"prompt": "make a plan"})
    assert plan == "Step 1: inspect files"
    plan_out = capsys.readouterr().out
    assert "make a plan" in plan_out
    assert "Step 1: inspect files" in plan_out

    assert agent.chat("the question") == "the final answer"
    chat_out = capsys.readouterr().out
    assert (chat_out.count("the question"), chat_out.count("the final answer")) == (1, 1)
