"""A model call that failed on a plain programming error is not retried (#5755).

A ``TypeError`` (e.g. an unexpected keyword argument) was classified "unknown"
and called two more times, although each call fails the same way.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from praisonaiagents.llm.llm import LLM


class UnavailableTypeError(TypeError):
    """A provider's own error that happens to be a TypeError."""
    status_code = 503


class RetryableTypeError(TypeError):
    is_retryable = True


def _run(monkeypatch, is_async, error):
    """Drive one retry loop with a call that always raises; return (calls, sleeps)."""
    llm = LLM(model="openai/gpt-4o-mini")
    calls, sleeps = [], []

    def fail():
        calls.append(True)
        raise error

    async def afail():
        fail()

    # The patches reach every thread, and one left by an earlier test may sleep too.
    this_thread, real_sleep, real_asleep = threading.get_ident(), time.sleep, asyncio.sleep

    def sleep(seconds):
        if threading.get_ident() != this_thread:
            return real_sleep(seconds)
        sleeps.append(seconds)

    async def asleep(seconds, *args):
        if threading.get_ident() != this_thread:
            return await real_asleep(seconds, *args)
        sleeps.append(seconds)

    monkeypatch.setattr("praisonaiagents.llm.llm.time.sleep", sleep)
    monkeypatch.setattr("praisonaiagents.llm.llm.asyncio.sleep", asleep)
    with pytest.raises(type(error)) as raised:
        if is_async:
            asyncio.run(llm._call_with_retry_async(afail))
        else:
            llm._call_with_retry(fail)
    assert raised.value is error
    return len(calls), sleeps


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("error", [
    TypeError("got an unexpected keyword argument 'x'"),
    TypeError("got an unexpected keyword argument 'timeout'"),
    NameError("name 'x' is not defined"),
    AttributeError("'NoneType' object has no attribute 'x'"),
    ImportError("cannot import name 'x'"),
], ids=["type", "type-naming-timeout", "name", "attribute", "import"])
def test_programming_error_is_raised_after_one_call(monkeypatch, is_async, error):
    assert _run(monkeypatch, is_async, error) == (1, [])


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("error,calls", [
    (ValueError("something odd"), 3),
    (RetryableTypeError("something odd"), 3),
    (UnavailableTypeError("something odd"), 4),
], ids=["value", "marked-retryable", "status-503"])
def test_errors_that_may_pass_are_still_retried(monkeypatch, is_async, error, calls):
    made, sleeps = _run(monkeypatch, is_async, error)
    assert made == calls
    assert len(sleeps) == calls - 1


def test_decision_surfaces_a_programming_error():
    decision = LLM(model="openai/gpt-4o-mini").resolve_failover_decision(
        TypeError("bad call"), {"attempt": 1, "max_retries": 3})
    assert decision.action == "surface_error"
    assert decision.is_retryable is False


@pytest.mark.parametrize("as_dict", [False, True])
def test_null_content_in_a_responses_answer_is_no_type_error(as_dict):
    """A provider's null is read as no text: it must not look like a mistake in the code."""
    item = {"type": "message", "content": None}
    response = {"status": "completed", "output": [item if as_dict else SimpleNamespace(**item)]}
    text, calls, _ = LLM(model="openai/gpt-4o-mini")._extract_from_responses_output(response)
    assert text == "" and not calls
