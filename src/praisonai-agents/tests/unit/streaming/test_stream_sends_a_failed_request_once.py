"""A streamed turn does not repeat a request that fails for good.

Same routes and stub server as tests/unit/contract/test_chat_path_contract.py. A refused key,
account or model is final. After any other refusal the turn is asked once without streaming.
"""

import json
import logging

import pytest

from praisonaiagents.llm.error_classifier import stream_request_is_final
from tests.unit.contract import test_chat_path_contract as server
from tests.unit.contract.test_chat_path_contract import (  # noqa: F401  (fixture)
    REQUESTS, ROUTES, _agent, _turn, stub,
)

every_route = pytest.mark.parametrize("route", ROUTES)


@pytest.fixture
def refuse(monkeypatch):
    """Answer with ``status`` whenever ``when(request)`` is true."""
    send = server._Handler._send

    def install(status, message="refused", when=lambda request: True):
        def answer(handler, code, *args):
            if when(REQUESTS[-1][1]):
                return send(handler, status, json.dumps({"error": {"message": message}}))
            return send(handler, code, *args)
        monkeypatch.setattr(server._Handler, "_send", answer)
    return install


def _streamed(route, base, **kwargs):
    """Whether each request of one iter_stream() turn was streamed."""
    REQUESTS.clear()
    try:
        _turn(_agent(route, base, **kwargs), "stream")
    except Exception as error:  # noqa: BLE001 - only the requests matter here
        logging.getLogger(__name__).debug("The turn failed: %s", error)
    return [bool(request.get("stream")) for _path, request in REQUESTS]


@every_route
@pytest.mark.parametrize("retry", [None, False], ids=["default", "no retry"])
@pytest.mark.parametrize("status", [401, 403, 400])
def test_a_refused_request_is_not_repeated(stub, refuse, route, status, retry):
    refuse(status)
    sent = _streamed(route, stub, retry=retry)
    if status != 400 or (route, retry) == ("openai_client", False):
        assert sent == [True]
    else:  # the server may refuse the stream alone, without saying so
        assert sent == [True, False]


@every_route
@pytest.mark.parametrize("message", ["This model does not support streaming", "refused"])
def test_a_server_that_cannot_stream_is_asked_without_streaming(stub, refuse, route, message):
    refuse(400, message, when=lambda request: request.get("stream"))
    agent = _agent(route, stub)
    assert _turn(agent, "stream").strip() == "hello"
    assert not REQUESTS[-1][1].get("stream")
    assert [m["role"] for m in agent.chat_history] == ["user", "assistant"]


@every_route
def test_a_failed_stream_ends_as_a_failed_chat(stub, refuse, route):
    """The error is kept on the agent, and no unanswered message stays in the history."""
    refuse(401, "bad key")
    ends = []
    for mode in ("chat", "stream"):
        agent = _agent(route, stub)
        ends.append((_turn(agent, mode) or None, "bad key" in str(agent._last_error), agent.chat_history,
                     agent.last_stop_reason))
    assert ends[0] == ends[1] == (None, True, [], "error")


class _Refused(Exception):
    def __init__(self, message="no", status=400, request="stream", spent=False):
        super().__init__(message)
        self.status_code = status
        self._praisonai_request_failed = request
        self._praisonai_retries_spent = spent


@pytest.mark.parametrize("error,other_endpoint,final", [
    (_Refused(status=401), False, True),
    (_Refused(status=401), True, True),
    (_Refused("Missing scopes: api.responses.write", 401), True, False),
    (_Refused("your organization must be verified to stream this model", 403), False, False),
    (_Refused(status=404), False, True),
    (_Refused(status=404), True, False),
    (_Refused(), False, False),
    (_Refused(request="plain"), False, True),
    (_Refused(request="plain"), True, False),
    (_Refused(status=503, request="plain"), False, False),
    (_Refused(status=401, spent=True), False, False),
    (_Refused(status=401, request=None), False, False),  # the stream had begun
])
def test_which_failures_are_final(error, other_endpoint, final):
    assert stream_request_is_final(error, other_endpoint=other_endpoint) is final
    wrapped = RuntimeError("the turn failed")
    wrapped.__cause__ = error
    assert stream_request_is_final(wrapped, other_endpoint=other_endpoint) is final


@every_route
def test_a_turn_started_by_a_hook_sends_its_own_request(stub, refuse, route):
    """The error of the outer turn stays with that turn."""
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    refuse(401, "bad key", when=lambda request: "outer" in json.dumps(request))
    hooks, inner = HookRegistry(), []
    agent = _agent(route, stub, hooks=hooks)

    def before_llm(_data):
        if len(inner) == 1 and inner[0] is None:  # the stream's own gate came first
            inner[0] = ""
            agent_history, agent.chat_history = agent.chat_history, []
            inner[0] = agent.chat("inner", stream=False)
            agent.chat_history = agent_history
        elif not inner:
            inner.append(None)
        return HookResult.allow()

    hooks.register_function(HookEvent.BEFORE_LLM, before_llm)
    REQUESTS.clear()
    assert not _turn(agent, "stream", "outer")
    assert inner[0].strip() == "hello"
    assert sum("outer" in json.dumps(request) for _path, request in REQUESTS) == 1
