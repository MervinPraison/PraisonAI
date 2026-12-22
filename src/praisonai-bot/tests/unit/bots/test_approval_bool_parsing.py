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


def _manager_with_pending():
    from praisonai_bot.gateway.exec_approval import (
        ExecApprovalManager,
        PendingRequest,
    )

    manager = ExecApprovalManager(durable=False)
    manager._pending["req-1"] = PendingRequest(
        request_id="req-1",
        tool_name="shell",
        arguments={"cmd": "ls"},
        agent_name="agent-a",
    )
    return manager


def test_denied_resolution_does_not_retain_allow_always_grant():
    from praisonai_bot.gateway.exec_approval import Resolution

    manager = _manager_with_pending()
    assert manager.resolve(
        "req-1", Resolution(approved=False, allow_always=True)
    ) is True
    assert manager.allowlist.allows(agent_id="agent-a", tool_name="shell") is False


def test_approved_resolution_retains_allow_always_grant():
    from praisonai_bot.gateway.exec_approval import Resolution

    manager = _manager_with_pending()
    assert manager.resolve(
        "req-1", Resolution(approved=True, allow_always=True)
    ) is True
    assert manager.allowlist.allows(agent_id="agent-a", tool_name="shell") is True
