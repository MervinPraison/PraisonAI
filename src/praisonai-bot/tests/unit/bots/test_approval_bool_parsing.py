"""Regression tests for issue #7947.

Approval decisions that arrive as strings (gateway JSON body, webhook
service reply, LLM classifier output) must not be read by truthiness:
``bool("false")`` is ``True``, which turned a reviewer's denial into an
approval.
"""

import pytest

from praisonai_bot.bots._approval_base import parse_approval_bool


@pytest.mark.parametrize(
    "value",
    [True, 1, "true", "True", " yes ", "approved", "allow", "1", "on"],
)
def test_explicit_affirmatives_approve(value):
    assert parse_approval_bool(value) is True


@pytest.mark.parametrize(
    "value",
    [False, 0, "false", "False", "no", "denied", "reject", "0", "off", ""],
)
def test_denials_do_not_approve(value):
    assert parse_approval_bool(value) is False


@pytest.mark.parametrize("value", [None, "maybe", "2", 2, [], {}])
def test_unrecognised_values_fail_closed(value):
    assert parse_approval_bool(value) is False


def test_unrecognised_values_use_caller_default():
    assert parse_approval_bool("maybe", default=True) is True
    # A recognised denial still wins over a permissive default.
    assert parse_approval_bool("false", default=True) is False
