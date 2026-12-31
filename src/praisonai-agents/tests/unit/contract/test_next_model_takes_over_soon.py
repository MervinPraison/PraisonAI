"""A LiteLLM agent with another model in ``fallback_models`` moves to it without the long retry waits."""

from dataclasses import replace

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.llm.llm import LLM  # noqa: E402
from tests.unit.contract.test_failure_contract import (  # noqa: E402, F401  (fixture)
    MODELS, MODES, _after_tool, _agent, _always, _status, _turn, server, stub,
)

ROUTE = "litellm_chat"
FIRST, SECOND, THIRD = MODELS[ROUTE]
USUAL = [30.0, 30.0, 30.0, "end"]  # four tries of the agent and the long waits between them


@pytest.fixture
def tries(server, monkeypatch):
    """What the retry loop decided after each failed try, as (model, wait or "end"). Nothing really waits."""
    log, decide, handle = [], LLM.resolve_failover_decision, LLM._handle_retry_exception

    def slow(self, error, context):
        decision = decide(self, error, context)
        return replace(decision, backoff_ms=30000)

    def record(self, error, attempt, kwargs, **more):
        ends, category, wait, *rest = handle(self, error, attempt, kwargs, **more)
        log.append((kwargs["model"], "end" if ends or attempt >= self._max_retries else wait))
        return (ends, category, 0.0, *rest)

    monkeypatch.setattr(LLM, "resolve_failover_decision", slow)
    monkeypatch.setattr(LLM, "_handle_retry_exception", record)
    return log


def _of(tries, model):
    return [wait for name, wait in tries if name == model]


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("mode", MODES)
def test_the_first_model_gets_one_more_try_and_no_long_wait(server, tries, monkeypatch, mode, status):
    agent = _agent(ROUTE, server, monkeypatch, fallbacks=True)
    turn = _turn(agent, mode, lambda n, req: _status(status) if req["model"].endswith("local-1") else None, "go")
    assert (turn.text, turn.error) == ("hello", None)
    waits = _of(tries, FIRST)
    assert waits[:2] == [1.0, "end"]
    assert 30.0 not in waits
    if mode != "stream":  # a stream asks the first model again in its fallback to chat()
        assert len(waits) == 2


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_the_last_model_keeps_the_usual_retries(server, tries, monkeypatch, mode):
    agent = _agent(ROUTE, server, monkeypatch, fallbacks=True)
    turn = _turn(agent, mode, _always(_status(503)), "go")
    assert turn.error is not None
    assert _of(tries, FIRST) == _of(tries, SECOND) == [1.0, "end"]
    assert _of(tries, THIRD)[:4] == USUAL


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_without_another_model_nothing_changes(server, tries, monkeypatch, mode):
    agent = _agent(ROUTE, server, monkeypatch, fallbacks=False)
    turn = _turn(agent, mode, _always(_status(503)), "go")
    assert turn.error is not None
    assert _of(tries, FIRST)[:4] == USUAL


@pytest.mark.parametrize("mode", MODES)
def test_after_a_tool_has_run_the_usual_retries_stay(server, tries, monkeypatch, mode):
    """The agent does not switch models then, so the retries are all that can save the turn."""
    ran = []

    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found it"

    agent = _agent(ROUTE, server, monkeypatch, fallbacks=True, tools=[lookup])
    _turn(agent, mode, _after_tool(_status(503)), "go")
    assert ran == ["x"]
    assert _of(tries, FIRST)[:4] == USUAL
    assert _of(tries, SECOND) == []


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_an_agent_inside_a_tool_keeps_its_own_retries(server, tries, monkeypatch, mode):
    def ask(query: str) -> str:
        """Ask another agent."""
        inner = Agent(name="inner", instructions="inner", output="silent",
                      llm={"model": "openai/inner", "base_url": server, "api_key": "sk-local-fake"})
        return str(inner.chat(query))

    agent = _agent(ROUTE, server, monkeypatch, fallbacks=True, tools=[ask])
    turn = _turn(agent, mode, lambda n, req: _status(503) if req["model"].endswith("inner") else None, "go")
    assert turn.text == "hello"
    assert _of(tries, "openai/inner")[:4] == USUAL


def test_only_the_bound_model_is_affected():
    from praisonaiagents.llm.llm import _bind_next_model

    class Down(Exception):
        status_code = 503

    bound, other = LLM(model="openai/a", api_key="k"), LLM(model="openai/b", api_key="k")
    with _bind_next_model(bound, lambda error: True):
        assert bound._handle_retry_exception(Down("x"), 0, {})[0] is False
        assert bound._handle_retry_exception(Down("x"), 1, {})[0] is True
        assert other._handle_retry_exception(Down("x"), 1, {})[0] is False
    with _bind_next_model(bound, lambda error: False):
        assert bound._handle_retry_exception(Down("x"), 1, {})[0] is False
    assert bound._handle_retry_exception(Down("x"), 1, {})[0] is False
