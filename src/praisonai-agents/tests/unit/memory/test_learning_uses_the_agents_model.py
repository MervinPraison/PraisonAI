"""Automatic learning asks the agent's own server with the agent's key (#7479, part 3b)."""
import json
import sys

import pytest

from praisonaiagents import ExecutionConfig
from praisonaiagents.config.feature_configs import LearnConfig
from tests.unit.contract import test_chat_path_contract as contract
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401
    MODES, REQUESTS, _agent, _turn, stub,
)

LEARNED = json.dumps({"persona": ["likes tea"], "insights": ["runs a cafe"]})


@pytest.fixture
def learner(stub, monkeypatch):  # noqa: F811
    """Build a learning agent. The server answers the learning request with fenced JSON."""
    keys = []

    def reply(request):
        learning = "extract learnings" in str(request["messages"])
        return {"role": "assistant", "content": f"```json\n{LEARNED}\n```" if learning else "hello"}, "stop"

    serve = contract._Handler.do_POST

    def do_post(handler):
        keys.append(handler.headers.get("authorization"))
        return serve(handler)

    # Learning is under test, not the memory's vector store: without it no turn is embedded.
    monkeypatch.setitem(sys.modules, "chromadb", None)
    monkeypatch.setattr(contract, "_chat_reply", reply)
    monkeypatch.setattr(contract._Handler, "do_POST", do_post)

    def build(route, mode="agentic", llm=None, **kwargs):
        agent = _agent(route, stub, learn=LearnConfig(mode=mode, llm=llm), **kwargs)
        if route != "openai_client":  # this agent has a server and key of its own
            monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
            monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:9/v1")
        return agent

    build.keys = keys
    return build


def _chat_requests():
    return [request for path, request in REQUESTS if path != "/embeddings"]


def _persona(agent):
    return [entry.content for entry in agent._memory_instance.learn._stores["persona"].list_all()]


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", MODES)
def test_learning_goes_to_the_agents_server(learner, mode, route):
    agent = learner(route)
    assert _turn(agent, mode) == "hello"
    turn, learning = _chat_requests()
    assert "extract learnings" in learning["messages"][-1]["content"]
    assert learning["model"] == turn["model"]
    assert len(set(learner.keys)) == 1
    assert _persona(agent) == ["likes tea"]
    assert agent.cost_summary["llm_calls"] == 2
    assert agent.last_stop_reason == "completed"
    assert "extract learnings" not in str(agent.chat_history)


def test_learning_needs_no_litellm_for_a_plain_openai_model(learner, monkeypatch):
    monkeypatch.setitem(sys.modules, "litellm", None)  # "import litellm" fails
    agent = learner("openai_client")
    assert _turn(agent, "chat") == "hello"
    assert _persona(agent) == ["likes tea"]


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
def test_a_learning_model_is_asked_at_the_same_server(learner, route):
    agent = learner(route, llm="openai/cheap-model")
    assert _turn(agent, "chat") == "hello"
    assert _chat_requests()[-1]["model"] == "cheap-model"
    assert _persona(agent) == ["likes tea"]


def test_proposed_learnings_wait_for_approval(learner):
    agent = learner("openai_client", mode="propose")
    assert _turn(agent, "chat") == "hello"
    assert _persona(agent) == []
    assert "likes tea" in str(agent._memory_instance.learn.pending_learnings)


def test_a_budget_spent_by_learning_keeps_the_answer(learner, monkeypatch):
    agent = learner("openai_client", execution=ExecutionConfig(max_budget=0.015))
    monkeypatch.setattr(agent, "_estimate_min_call_cost", lambda *args: 0.0)
    monkeypatch.setattr(agent, "_calculate_llm_cost", lambda *args, **kwargs: 0.01)
    assert _turn(agent, "chat") == "hello"
    assert agent.cost_summary["cost"] == pytest.approx(0.02)


def test_a_function_can_answer_for_the_model(stub):  # noqa: F811
    from praisonaiagents.memory.learn import LearnManager

    asked = []
    result = LearnManager(user_id="u").process_conversation(
        [{"role": "user", "content": "I like tea"}],
        llm=lambda prompt: asked.append(prompt) or LEARNED, extract_only=True)
    assert result["persona"] == ["likes tea"] and "I like tea" in asked[0]


@pytest.mark.parametrize("route", ["openai_client", "litellm_chat"])
@pytest.mark.parametrize("mode", MODES)
def test_learning_requests_json_response_format(learner, mode, route):
    agent = learner(route)
    assert _turn(agent, mode) == "hello"
    _turn_req, learning = _chat_requests()
    fmt = learning.get("response_format") or (learning.get("text") or {}).get("format")
    assert fmt == {"type": "json_object"}, f"Expected json_object format in learning request, got: {learning}"
    assert _persona(agent) == ["likes tea"]


def test_callable_accepting_response_format_receives_json_object():
    from praisonaiagents.memory.learn import LearnManager

    seen = []

    def ask(prompt, *, response_format=None):
        seen.append((prompt, response_format))
        return LEARNED

    result = LearnManager(user_id="u").process_conversation(
        [{"role": "user", "content": "I like tea"}],
        llm=ask,
        extract_only=True,
    )
    assert result["persona"] == ["likes tea"]
    assert len(seen) == 1
    assert seen[0][1] == {"type": "json_object"}
