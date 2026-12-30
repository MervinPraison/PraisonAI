"""Digits in an error text count as a status code only when they stand alone."""
import pytest

from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error
from praisonaiagents.llm.llm import LLM, _sdk_retry_delay

ALONE = [("Error code: 503 - busy", ErrorCategory.TRANSIENT, "overloaded"),
         ("HTTP500", ErrorCategory.TRANSIENT, "overloaded"),
         ("(502)", ErrorCategory.TRANSIENT, "overloaded"),
         ("status=429.", ErrorCategory.RATE_LIMIT, "rate_limit")]
INSIDE = ["port 5000 is in use", "bad id 4290", "bad id 14290", "paid 0.500 so far", "row 1,500 is empty",
          "took 500.25 ms", "key 4f429ab is taken", "line_503"]


@pytest.mark.parametrize("text, category, kind", ALONE)
def test_a_status_code_that_stands_alone_counts(text, category, kind):
    assert classify_error(RuntimeError(text)) is category
    assert LLM(model="gpt-4o-mini").classify_error_kind(RuntimeError(text)) == kind


@pytest.mark.parametrize("text", INSIDE)
def test_digits_inside_something_else_do_not_count(text):
    llm = LLM(model="gpt-4o-mini")
    assert classify_error(RuntimeError(text)) is ErrorCategory.PERMANENT
    assert llm.classify_error_kind(RuntimeError(text)) == "unknown"
    assert not llm._is_rate_limit_error(RuntimeError(text))


@pytest.mark.parametrize("code, repeated", [("rate_limit_exceeded", True), ("insufficient_quota", False)])
def test_a_turn_with_a_time_limit_does_not_repeat_a_request_without_credit(code, repeated):
    openai = pytest.importorskip("openai")
    httpx = pytest.importorskip("httpx")
    response = httpx.Response(429, request=httpx.Request("POST", "http://test"))
    error = openai.RateLimitError("refused", response=response, body={"code": code, "type": code})
    assert (_sdk_retry_delay(error, 1) is not None) is repeated
