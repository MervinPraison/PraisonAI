"""``agent.on_error`` is called once for a failed turn of the OpenAI client route, and never for one that recovers.

It gets the turn's error, with the provider's error already set as the cause.
"""

from functools import partial

import pytest

from praisonaiagents.agent.retry_utils import RetryBackoffConfig
from tests.unit.contract import test_failure_contract as faults
from tests.unit.contract.test_chat_path_contract import stub  # noqa: F401  (fixture)
from tests.unit.contract.test_failure_contract import server  # noqa: F401  (fixture)

POLICY = RetryBackoffConfig(max_retries=2)


def _calls(agent):
    """The error and the provider's status code of each call, as the callback saw them."""
    seen = []
    agent.on_error = lambda error: seen.append((error, getattr(error.__cause__, "status_code", None)))
    return seen


@pytest.mark.parametrize("fails", [7, None], ids=["recovers", "keeps_failing"])  # 7: more than one attempt sends
@pytest.mark.parametrize("mode,retry", [("chat", POLICY), ("achat", POLICY), ("stream", POLICY),
                                        ("chat", False), ("achat", False)])
@pytest.mark.parametrize("route", ["native_chat", "native_responses"])
def test_on_error_is_called_once_and_only_for_a_failed_turn(server, monkeypatch, route, mode, retry, fails):  # noqa: F811
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff", lambda *a, **k: 0)
    failed = []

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
