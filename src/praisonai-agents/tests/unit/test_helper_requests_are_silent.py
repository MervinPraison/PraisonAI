"""Questions that the SDK asks a model for itself are not printed on the user's screen."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.guardrails import LLMGuardrail
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.process import Process
from praisonaiagents.workflows import Workflow

NOTHING_LEARNED = json.dumps({"persona": [], "insights": [], "patterns": [], "improvements": []})


@pytest.fixture(autouse=True)
def _own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _agent(**options):
    options.setdefault("llm", ScriptedModel(["hello"]))
    return Agent(name="a", instructions="x", output="silent", **options)


def test_text_guardrail_of_an_agent(capsys):
    model = ScriptedModel(["hello", "PASS"])
    assert _agent(llm=model, guardrails="Be polite").chat("hi") == "hello"
    assert len(model.requests) == 2
    assert capsys.readouterr().out == ""


def test_text_guardrail_object(capsys):
    judge = LLMGuardrail("Be polite", llm=ScriptedModel(["PASS"]))
    assert judge("hello") == (True, "hello")
    assert capsys.readouterr().out == ""


def test_text_guardrail_with_a_model_class_of_your_own():
    class Own:
        def get_response(self, prompt, temperature):
            return "PASS"

    assert LLMGuardrail("Be polite", llm=Own())("hello") == (True, "hello")


class Order(BaseModel):
    task_id: int
    agent_name: str
    action: str


@pytest.mark.parametrize("asynchronous", [False, True])
def test_manager_of_a_hierarchical_team(capsys, monkeypatch, asynchronous):
    process = Process(tasks={}, agents=[], manager_llm="scripted/model")
    # The first reply is not JSON, so the manager is asked a second time.
    model = ScriptedModel(["not JSON", '{"task_id": 0, "agent_name": "a", "action": "execute"}'])
    monkeypatch.setattr(process, "_create_llm_instance", lambda: model)
    task = SimpleNamespace(description="Manage")
    if asynchronous:
        order = asyncio.run(process._get_manager_instructions_with_fallback_async(task, "Next?", Order))
    else:
        order = process._get_manager_instructions_with_fallback(task, "Next?", Order)
    assert (order.action, len(model.requests)) == ("execute", 2)
    assert capsys.readouterr().out == ""


def test_manager_of_a_hierarchical_workflow(capsys, monkeypatch):
    agent = _agent()
    model = ScriptedModel(['{"approved": true, "reason": "fine"}'])
    monkeypatch.setattr("praisonaiagents.llm.LLM", lambda **options: model)
    flow = Workflow(steps=[agent], process="hierarchical", manager_llm="scripted/model", output="silent")
    assert (flow.start("hi")["output"], len(model.requests)) == ("hello", 1)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("asynchronous", [False, True])
def test_learning_from_a_conversation(capsys, monkeypatch, tmp_path, asynchronous):
    from praisonaiagents.memory.learn import LearnManager

    model = ScriptedModel([NOTHING_LEARNED])
    monkeypatch.setattr("praisonaiagents.llm.LLM", lambda **options: model)
    manager = LearnManager(user_id="u", store_path=str(tmp_path))
    messages = [{"role": "user", "content": "hi"}]
    if asynchronous:
        asyncio.run(manager.aprocess_conversation(messages, llm="scripted/model"))
    else:
        manager.process_conversation(messages, llm="scripted/model")
    assert len(model.requests) == 1
    assert capsys.readouterr().out == ""
