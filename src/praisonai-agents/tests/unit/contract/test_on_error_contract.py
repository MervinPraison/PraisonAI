"""``agent.on_error`` is called once for a failed turn, on every route, and never for one that recovers.

It gets an ``LLMError`` with the error category, and the provider's error already set as the cause.
"""

from functools import partial

import pytest

from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from praisonaiagents.errors import BudgetExceededError, LLMError, ToolExecutionError
from tests.unit.contract import test_failure_contract as faults
from tests.unit.contract.test_chat_path_contract import stub  # noqa: F401  (fixture)
from tests.unit.contract.test_failure_contract import server  # noqa: F401  (fixture)

POLICY = RetryBackoffConfig(max_retries=2)


def _calls(agent):
    """The error and the provider's status code of each call, as the callback saw them."""
    seen = []
    agent.on_error = lambda error: seen.append((error, getattr(error.__cause__, "status_code", None)))
    return seen


@pytest.mark.parametrize("fails", [True, None], ids=["recovers", "keeps_failing"])
@pytest.mark.parametrize("mode,retry", [("chat", POLICY), ("achat", POLICY), ("stream", POLICY),
                                        ("chat", False), ("achat", False)])
@pytest.mark.parametrize("route", ["native_chat", "native_responses"])
def test_on_error_is_called_once_and_only_for_a_failed_turn(server, monkeypatch, route, mode, retry, fails):  # noqa: F811
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff", lambda *a, **k: 0)
    failed = []
    if fails:  # more than the first attempt sends, less than all of them
        fails = 4 if route == "native_chat" else 7

    def fault(n, req):
        if fails is None or len(failed) < fails:
            failed.append(n)
            return faults._status(500)
        return None

    agent = faults._agent(route, server, monkeypatch, fallbacks=False, retry=retry)
    seen = _calls(agent)
    turn = faults._turn(agent, mode, fault, "go")
    recovers = bool(fails and retry)
    assert (turn.error is None) is recovers
    assert seen == ([] if recovers else [(agent._last_error, 500)])


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_on_error_is_called_once_when_the_request_after_a_tool_fails(server, monkeypatch, mode):  # noqa: F811
    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = faults._agent("native_chat", server, monkeypatch, fallbacks=False, retry=False, tools=[lookup])
    seen = _calls(agent)
    faults._turn(agent, mode, faults._after_tool(faults._status(503)), "go")
    assert seen == [(agent._last_error, 503)]


@pytest.mark.parametrize("fault", [faults._always(faults._status(500)), faults._after_tool(faults._status(503))],
                         ids=["first_request", "after_a_tool"])
@pytest.mark.parametrize("retry", [POLICY, False], ids=["retry", "no_retry"])
@pytest.mark.parametrize("route", ["native_chat", "native_responses"])
def test_on_error_is_called_once_for_achat_with_stream(server, monkeypatch, route, retry, fault):  # noqa: F811
    """The streaming client only logs the provider's error, so there may be no cause here."""
    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = faults._agent(route, server, monkeypatch, fallbacks=False, retry=retry, tools=[lookup])
    monkeypatch.setattr(agent, "achat", partial(agent.achat, stream=True))
    seen = _calls(agent)
    faults._turn(agent, "achat", fault, "go")
    assert [error for error, _ in seen] == [agent._last_error] != [None]


@pytest.mark.parametrize("status,categories", [(500, {"overloaded"}), (404, {"model_error", "permanent"})])
@pytest.mark.parametrize("at", [faults._always, faults._after_tool], ids=["first_request", "after_a_tool"])
@pytest.mark.parametrize("mode", faults.MODES)
@pytest.mark.parametrize("route", faults.ROUTES)
def test_on_error_is_called_once_on_every_route(server, monkeypatch, route, mode, at, status, categories):  # noqa: F811
    """A 404 is raised to the caller, any other error makes chat() and achat() return None."""
    if route == "litellm_chat":
        pytest.importorskip("litellm")

    def lookup(query: str) -> str:
        """Look something up."""
        return "found it"

    agent = faults._agent(route, server, monkeypatch, fallbacks=False, retry=False, tools=[lookup])
    seen = []
    agent.on_error = seen.append
    turn = faults._turn(agent, mode, at(faults._status(status)), "go")
    assert turn.error is not None
    (error,) = seen
    assert isinstance(error, LLMError)
    assert error.context["error_category"] in categories
    assert (error.agent_id, error.model_name) == ("c", agent.llm)


@pytest.mark.parametrize("mode", faults.MODES)
def test_on_error_is_not_called_when_a_fallback_model_answers(server, monkeypatch, mode):  # noqa: F811
    pytest.importorskip("litellm")
    agent = faults._agent("litellm_chat", server, monkeypatch, fallbacks=True)
    seen = _calls(agent)
    assert faults._turn(agent, mode, faults._only_last_model_up, "go").error is None
    assert seen == []


@pytest.mark.parametrize("mode", ["chat", "achat"])
@pytest.mark.parametrize("route", ["native_chat", "litellm_chat"])
def test_on_error_is_called_once_when_the_answer_after_a_guardrail_fails(server, monkeypatch, route, mode):  # noqa: F811
    if route == "litellm_chat":
        pytest.importorskip("litellm")
    agent = faults._agent(route, server, monkeypatch, fallbacks=False, retry=False,
                          guardrails=lambda output: (False, "too short"))
    monkeypatch.setattr(agent, "_guardrail_retry_delay", lambda *a: 0)
    seen = _calls(agent)
    faults._turn(agent, mode, lambda n, req: faults._status(500) if n else None, "go")
    assert len(seen) == 1


@pytest.mark.parametrize("stop", [BudgetExceededError("spent"), InterruptedError("stop"), ToolExecutionError("no")],
                         ids=["budget", "cancel", "tool"])
@pytest.mark.parametrize("mode", faults.MODES)
def test_on_error_is_not_called_for_a_stop(server, monkeypatch, mode, stop):  # noqa: F811
    pytest.importorskip("litellm")
    agent = faults._agent("litellm_chat", server, monkeypatch, fallbacks=False, retry=False)
    seen = _calls(agent)

    def raise_stop(*args, **kwargs):
        raise stop

    for name in ("get_response", "get_response_async", "get_response_stream"):
        monkeypatch.setattr(agent.llm_instance, name, raise_stop)
    assert faults._turn(agent, mode, lambda n, req: None, "go").error is stop
    assert seen == []


def test_on_error_may_use_the_agent_and_the_error_stays(server, monkeypatch):  # noqa: F811
    """A turn started by the callback resets the agent's state; the failed turn's error is kept."""
    pytest.importorskip("litellm")
    agent = faults._agent("litellm_chat", server, monkeypatch, fallbacks=False, retry=False)
    replies = []

    def report(error):
        agent.on_error = None
        faults._FaultyHandler.fault = staticmethod(lambda n, req: None)
        replies.append(agent.chat("what went wrong?"))

    agent.on_error = report
    turn = faults._turn(agent, "chat", faults._always(faults._status(500)), "go")
    assert replies == ["hello"]
    assert turn.error is not None
    assert agent._last_stop_reason == "error"


def test_a_turn_of_the_callback_leaves_no_error_of_its_own():
    from praisonaiagents import Agent
    agent = Agent(name="a", instructions="x")
    before = agent._last_error = ValueError("the failed turn")

    def ask_again(error):
        agent._last_error, agent._last_stop_reason = RuntimeError("the callback's turn"), "completed"

    agent.on_error, agent._last_stop_reason = ask_again, "error"
    agent._call_on_error(before)
    assert (agent._last_error, agent._last_stop_reason) == (before, "error")


@pytest.mark.parametrize("mode", faults.MODES)
def test_on_error_is_called_once_when_the_knowledge_search_fails(server, monkeypatch, mode):  # noqa: F811
    agent = faults._agent("native_chat", server, monkeypatch, fallbacks=False, retry=False)
    seen = _calls(agent)

    def search(*args, **kwargs):
        raise RuntimeError("store is down")

    agent.knowledge = object()
    monkeypatch.setattr(agent, "_add_knowledge_context", search)
    assert str(faults._turn(agent, mode, lambda n, req: None, "go").error) == "store is down"
    assert [str(error.__cause__) for error, _ in seen] == ["store is down"]
