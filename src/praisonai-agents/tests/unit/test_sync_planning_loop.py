"""Sync planning (``Agent(planning=True).run/start``) matches the async loop:
a failed or blocked step stops the plan, and ``run()`` omits the plan panels."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.llm.openai_client import OpenAIClient
from praisonaiagents.planning.plan import Plan, PlanStep


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


class _FakePlanner:
    def create_plan_sync(self, request, agents):
        return Plan(name="n", steps=[PlanStep(description=f"step {i}") for i in (1, 2, 3)])


def _agent(chat):
    agent = Agent(name="planner", instructions="x", planning=True)
    agent._get_planning_agent = lambda: _FakePlanner()
    agent.chat = chat
    return agent


def test_run_completes_plan_silently(capsys):
    prompts = []

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        return f"RESULT{len(prompts)}"

    agent = _agent(chat)
    assert agent.run("do it") == "RESULT4"
    assert len(prompts) == 4  # three steps + compile
    assert agent.last_stop_reason == "completed"
    assert capsys.readouterr().out == ""


def test_failed_step_stops_the_plan(capsys):
    prompts = []

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        return None if len(prompts) == 2 else f"RESULT{len(prompts)}"

    agent = _agent(chat)
    outcome = agent.run("do it", return_outcome=True)
    assert outcome.reason == "failed"
    assert len(prompts) == 2  # no step 3, no compile turn with a literal "None"
    assert agent.last_stop_reason == "planning_failed"
    assert capsys.readouterr().out == ""


def test_blocked_step_stops_the_plan():
    prompts = []
    holder = {}

    def chat(prompt, **kwargs):
        prompts.append(prompt)
        if len(prompts) == 1:
            holder["agent"]._mark_planned_turn_blocked()
            return "blocked text"
        return "ok"

    agent = _agent(chat)
    holder["agent"] = agent
    assert agent.run("do it") == "blocked text"
    assert len(prompts) == 1
    assert agent.last_stop_reason == "planning_failed"


def test_run_does_not_render_plan_with_real_step_turns(monkeypatch, capsys):
    from praisonaiagents.model_harness import ScriptedModel

    def render_plan(_plan):
        pytest.fail("run() rendered an unused plan")

    monkeypatch.setattr(Plan, "to_markdown", render_plan)
    model = ScriptedModel(["one", "two", "three", "summary"])
    agent = Agent(instructions="Complete each step", model=model, planning=True, output="silent", rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.run("do it") == "summary"
    assert model.request_count == 4
    assert capsys.readouterr().out == ""


def test_start_keeps_legacy_planning_panels(monkeypatch, capsys):
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel(["one", "two", "three", "summary"])
    agent = Agent(instructions="Complete each step", model=model, planning=True, rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.start("do it", stream=False) == "summary"
    assert "Generated Plan" in capsys.readouterr().out


def test_failed_direct_fallback_reports_failure(monkeypatch):
    agent = _agent(lambda _prompt, **_kwargs: None)
    monkeypatch.setattr(_FakePlanner, "create_plan_sync", lambda *_args, **_kwargs: None)

    assert agent.run("do it", return_outcome=True).reason == "failed"


def test_run_preserves_provider_content_filter(monkeypatch):
    from praisonaiagents.model_harness import ScriptedModel

    model = ScriptedModel([{"finish_reason": "content_filter"}])
    agent = Agent(instructions="Complete each step", model=model, planning=True, rules=False)
    monkeypatch.setattr(agent, "_get_planning_agent", lambda: _FakePlanner())

    assert agent.run("do it", return_outcome=True).reason == "content_filtered"
    assert model.request_count == 1


@pytest.mark.parametrize("agent_output, start_options, shown", [
    (None, {}, True),
    ("silent", {}, False),
    ("json", {}, False),
    (None, {"output": "silent"}, False),
    ("status", {}, True),
    ("silent", {"output": "verbose"}, True),
    (None, {"show_progress": False}, False),
    ("silent", {"show_progress": True}, True),
])
def test_start_plan_progress_respects_output_and_explicit_override(capsys, agent_output, start_options, shown):
    options = {"output": agent_output} if agent_output else {}
    agent = Agent(name="planner", instructions="x", planning=True, rules=False, **options)
    agent._get_planning_agent = lambda: _FakePlanner()
    agent.chat = lambda prompt, **kwargs: "ok"

    assert agent.start("do it", **start_options) == "ok"

    out = capsys.readouterr().out
    assert ("Generated Plan" in out) is shown
    if not shown:
        assert out == ""


@pytest.mark.parametrize("method, default", [("start", True), ("run", False)])
def test_show_progress_of_the_call_decides(capsys, method, default):
    for options, shown in (({}, default), ({"show_progress": False}, False), ({"show_progress": True}, True)):
        assert getattr(_agent(lambda prompt, **kwargs: "ok"), method)("do it", **options) == "ok"
        assert ("Generated Plan" in capsys.readouterr().out) is shown


@pytest.mark.parametrize("method", ["arun", "astart"])
def test_async_planning_accepts_show_progress(method):
    agent, requests = _scripted(["one", "two", "three", "summary"])
    assert asyncio.run(getattr(agent, method)("do it", stream=False, show_progress=False)) == "summary"
    assert len(requests) == 5


class _Report(BaseModel):
    title: str


def _run_plan(agent, asynchronous, **kwargs):
    if asynchronous:
        return asyncio.run(agent.arun("do it", **kwargs))
    return agent.run("do it", **kwargs)


def _scripted(replies, steps=3):
    """An agent with a mocked OpenAI client: the first reply is the plan."""
    plan = json.dumps({"steps": [{"description": f"step {i}"} for i in range(1, steps + 1)]})
    script = iter([plan, *replies])
    requests = []

    def answer(**kwargs):
        requests.append([dict(m) for m in kwargs["messages"]])
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=next(script), tool_calls=None), finish_reason="stop")], usage=None)

    agent = Agent(name="planner", instructions="x", llm="gpt-4o-mini", planning=True, rules=False)
    client = OpenAIClient(api_key="test", base_url="http://localhost:1/v1")
    client._sync_client, client._async_client = MagicMock(), MagicMock()
    client._sync_client.chat.completions.create = MagicMock(side_effect=answer)
    client._async_client.chat.completions.create = AsyncMock(side_effect=answer)
    agent._Agent__openai_client = client
    return agent, requests


@pytest.mark.parametrize("asynchronous", [False, True], ids=["run", "arun"])
def test_each_step_result_is_sent_once(asynchronous):
    agent, requests = _scripted(["RESULT-ONE", "RESULT-TWO", "RESULT-THREE", "summary"])

    assert _run_plan(agent, asynchronous) == "summary"

    third_step = json.dumps(requests[3])
    assert "step 3" in third_step
    assert third_step.count("RESULT-ONE") == third_step.count("RESULT-TWO") == 1


@pytest.mark.parametrize("asynchronous", [False, True], ids=["run", "arun"])
@pytest.mark.parametrize("managed", [False, True], ids=["history", "context"])
def test_a_step_gets_the_results_that_may_leave_the_history(asynchronous, managed):
    agent, requests = _scripted(["RESULT-ONE", "RESULT-TWO", "RESULT-THREE", "summary"])
    if managed:
        agent._context_param = True  # context management may drop old turns
    else:
        agent._append_to_chat_history = lambda *messages: None

    _run_plan(agent, asynchronous)

    third_prompt = requests[3][-1]["content"]
    assert "Step 1 result: RESULT-ONE" in third_prompt
    assert "Step 2 result: RESULT-TWO" in third_prompt


@pytest.mark.parametrize("asynchronous", [False, True], ids=["run", "arun"])
@pytest.mark.parametrize("steps, expected", [(3, [None, None, None, _Report]), (1, [_Report])])
def test_the_output_schema_applies_to_the_final_answer_only(asynchronous, steps, expected):
    agent, _ = _scripted([], steps)
    schemas = []

    def chat(prompt, **kwargs):
        schemas.append(kwargs.get("output_pydantic"))
        return "ok"

    async def achat(prompt, **kwargs):
        return chat(prompt, **kwargs)

    agent.chat, agent.achat = chat, achat
    _run_plan(agent, asynchronous, output_pydantic=_Report)

    assert schemas == expected
