"""A failed model call is classified and reported the same way by ``chat()`` and ``achat()``.

Runs the OpenAI-client route against the local stub of the failure contract.
"""

import re

import pytest

from praisonaiagents.errors import LLMError
from praisonaiagents.hooks import HookEvent, HookRegistry
from tests.unit.contract.test_failure_contract import (  # noqa: F401  (fixtures)
    CONTEXT, _agent, _always, _status, _turn, server, stub,
)

OVERFLOW = _status(400, CONTEXT)


def _error(code, message, name):
    return _status(code, {"error": {"message": message, "type": "invalid_request_error", "code": name}})


# name: (reply, fallback_models configured, category, end of the user message, is_retryable by mode)
CASES = {
    "wrong_key": (_error(401, "Incorrect API key provided", "invalid_api_key"), False, "auth",
                  " Credential rotation is not yet implemented.", {"chat": False, "achat": False}),
    "unknown_model": (_error(404, "The model does not exist", "model_not_found"), False, "model_error",
                      " No fallback models configured.", {"chat": False, "achat": False}),
    "fallbacks_used_up": (_status(503), True, "overloaded",
                          " All 2 fallback models exhausted.", {"chat": True, "achat": True}),
    "rate_limit": (_error(429, "Rate limit reached", "rate_limit_exceeded"), False, "rate_limit",
                   " No fallback models configured.", {"chat": True, "achat": True}),
    # Only the async retry loop would resend it, so only there is it final.
    "context_overflow": (OVERFLOW, False, "context_overflow", " Compressing context and retrying.",
                         {"chat": True, "achat": False}),
}


def _failed_turn(url, monkeypatch, mode, reply, fallbacks):
    agent = _agent("native_chat", url, monkeypatch, fallbacks=fallbacks, retry=False)
    seen = []
    agent.on_error = seen.append
    turn = _turn(agent, mode, _always(reply), "go")
    assert len(seen) == 1
    error = seen[0]
    assert turn.error is not None
    return error


def _report(error):
    context = {k: v for k, v in error.context.items() if k != "session_id"}
    text = re.sub(r"run: [0-9a-f-]+", "run:", str(error))  # each error has its own run id
    return type(error), text, context, type(error.__cause__), str(error.__cause__)


@pytest.mark.parametrize("case", CASES)
def test_chat_and_achat_report_the_same_error(server, monkeypatch, case):
    reply, fallbacks, category, hint, retryable = CASES[case]
    errors = {mode: _failed_turn(server, monkeypatch, mode, reply, fallbacks) for mode in ("chat", "achat")}
    assert _report(errors["chat"]) == _report(errors["achat"])
    for mode, error in errors.items():
        assert type(error) is LLMError
        assert error.__cause__ is not None
        assert error.context["error_category"] == category
        assert error.context["user_message"].endswith(hint)
        assert error.is_retryable is retryable[mode]


def test_both_routes_tell_on_retry_the_same(server, monkeypatch):
    seen = {}
    for mode in ("chat", "achat"):
        registry, inputs = HookRegistry(), []
        registry.register_function(HookEvent.ON_RETRY, inputs.append)
        agent = _agent("native_chat", server, monkeypatch, fallbacks=False, hooks=registry)
        # The SDK client tries a request three times before the agent's own retry is asked.
        turn = _turn(agent, mode, lambda n, req: _status(503) if n < 3 else None, "go")
        assert (turn.text, turn.error) == ("hello", None)
        seen[mode] = inputs
    rows = {mode: [(i.retry_count, i.attempt, i.max_retries) for i in inputs] for mode, inputs in seen.items()}
    assert rows["chat"] == rows["achat"] != []
    assert {i.operation for i in seen["chat"]} == {"llm_request"}
    assert {i.operation for i in seen["achat"]} == {"async_llm_request"}
    # chat() retries on the provider's error, achat() on the LLMError made from it.
    assert [i.error_message for i in seen["chat"]] == ["Error code: 503 - mock 503"]
    assert seen["achat"][0].error_message.startswith("[unknown] Error code: 503 - mock 503 (agent: c, run: ")
