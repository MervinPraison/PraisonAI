"""Invalid provider retry hints must not produce invalid delays or holds."""

import math

import pytest

from praisonaiagents.llm.error_classifier import classify_llm_error, extract_retry_after


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-1"])
def test_invalid_header_is_ignored(value):
    error = Exception("rate limited")
    error.headers = {"retry-after": value}
    assert extract_retry_after(error) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_invalid_attribute_is_ignored(value):
    error = Exception("rate limited")
    error.retry_after = value
    assert extract_retry_after(error) is None


def test_invalid_header_falls_through_to_valid_attribute():
    error = Exception("rate limited")
    error.headers = {"retry-after": "nan"}
    error.retry_after = 7
    assert extract_retry_after(error) == 7


def test_invalid_attribute_falls_through_to_valid_message():
    error = Exception("rate limited; retry after 12 seconds")
    error.retry_after = float("nan")
    assert extract_retry_after(error) == 12


def test_nan_hint_does_not_poison_classified_backoff():
    error = Exception("rate limited")
    error.headers = {"retry-after": "nan"}
    result = classify_llm_error(error, provider="openai", model="gpt-4o-mini")
    assert math.isfinite(result.backoff_seconds)
    assert result.backoff_seconds >= 0


def test_nan_hint_does_not_poison_scheduler_hold():
    from praisonaiagents.scheduler.due import quota_hold_from_failure

    error = Exception("rate limited")
    error.headers = {"retry-after": "nan"}
    assert quota_hold_from_failure(error, now=1000) is None


@pytest.mark.parametrize("value", ["0", "0.5", "9999"])
def test_valid_header_keeps_zero_fraction_and_cap(value):
    error = Exception("rate limited")
    error.headers = {"retry-after": value}
    assert extract_retry_after(error) == min(float(value), 300)


@pytest.mark.parametrize(
    "message",
    [
        "rate limited; retry after -1 seconds",
        "rate limited; retry-after: -3600 seconds",
        "please wait -5 seconds",
    ],
)
def test_negative_message_hint_is_ignored(message):
    assert extract_retry_after(Exception(message)) is None


def test_negative_message_hint_does_not_poison_scheduler_hold():
    from praisonaiagents.scheduler.due import quota_hold_from_failure

    error = Exception("rate limited; retry after -3600 seconds")
    assert quota_hold_from_failure(error, now=1000) is None


def test_valid_fractional_message_hint_is_preserved():
    assert extract_retry_after(Exception("retry after 2.5 seconds")) == 2.5


@pytest.mark.parametrize("token, expected", [
    ("-.5", None), (".5", 0.5), ("+.5", 0.5),
    ("-1e3", None), ("1e309", None), ("1e-1", 0.1),
    ("1.2.3", None), ("+-.5", None), ("0", 0),
])
@pytest.mark.parametrize("prefix", ["wait ", "retry after ", "retry: ", ""])
def test_message_numeric_token_is_not_partially_matched(token, expected, prefix):
    assert extract_retry_after(Exception(f"rate limited; {prefix}{token} seconds")) == expected


def test_negative_leading_dot_hint_does_not_create_scheduler_hold():
    from praisonaiagents.scheduler.due import quota_hold_from_failure

    error = Exception("rate limited; wait -.5 seconds")
    error.headers = {"retry-after": "-.5"}
    assert quota_hold_from_failure(error, now=1000) is None


def test_message_delay_without_space_before_unit_is_preserved():
    assert extract_retry_after(Exception("wait 5seconds")) == 5


def test_openai_names_the_wait_in_milliseconds():
    error = Exception("rate limited")
    error.headers = {"retry-after-ms": "1500", "retry-after": "2"}
    assert extract_retry_after(error) == 1.5
    for useless in ("soon", "nan", "inf", "-1"):
        error.headers["retry-after-ms"] = useless
        assert extract_retry_after(error) == 2
