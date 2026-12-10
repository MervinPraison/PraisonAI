"""Unit tests for gateway graceful-drain on shutdown (Issue #2375).

Covers the pure, core-side decision predicate of DrainTimeoutPolicy and
conformance with the GatewayDrainPolicy protocol.
"""

import pytest

from praisonaiagents.gateway import (
    DrainDecision,
    DrainTimeoutPolicy,
    GatewayDrainPolicyProtocol,
)


def test_protocol_conformance():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    assert isinstance(policy, GatewayDrainPolicyProtocol)


def test_invalid_timeout_raises():
    with pytest.raises(ValueError):
        DrainTimeoutPolicy(drain_timeout_seconds=-1)


def test_zero_timeout_disables_drain():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=0)
    decision = policy.should_keep_draining(running_turns=3, seconds_elapsed=0.0)
    assert isinstance(decision, DrainDecision)
    assert decision.keep_draining is False
    assert "disabled" in decision.reason


def test_keeps_draining_with_turns_in_flight():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    decision = policy.should_keep_draining(running_turns=2, seconds_elapsed=5.0)
    assert decision.keep_draining is True
    assert "in flight" in decision.reason


def test_stops_draining_when_no_turns():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    decision = policy.should_keep_draining(running_turns=0, seconds_elapsed=5.0)
    assert decision.keep_draining is False
    assert "no agent turns" in decision.reason


def test_stops_draining_at_timeout_with_abandoned_turns():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    decision = policy.should_keep_draining(running_turns=1, seconds_elapsed=30.0)
    assert decision.keep_draining is False
    assert "drain timeout" in decision.reason


def test_stops_draining_past_timeout():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    decision = policy.should_keep_draining(running_turns=4, seconds_elapsed=45.0)
    assert decision.keep_draining is False


def test_in_flight_inventory_is_optional_and_reported():
    """Issue #7013: the policy accepts a categorised inventory."""
    from praisonaiagents.gateway import WorkInventory

    policy = DrainTimeoutPolicy(drain_timeout_seconds=30)
    inv = WorkInventory(by_kind={"agent_run": 1, "background_job": 3, "idle": 0})
    decision = policy.should_keep_draining(
        running_turns=4, seconds_elapsed=5.0, in_flight=inv
    )
    assert decision.keep_draining is True
    assert "agent_run=1" in decision.reason
    assert "background_job=3" in decision.reason
    assert "idle" not in decision.reason

    timed_out = policy.should_keep_draining(
        running_turns=1, seconds_elapsed=31.0, in_flight=inv
    )
    assert timed_out.keep_draining is False
    assert "agent_run=1" in timed_out.reason


def test_category_aware_custom_policy_conforms():
    """A policy can decide per kind using the inventory."""
    from praisonaiagents.gateway import WorkInventory

    class AgentRunsOnly:
        def should_keep_draining(self, *, running_turns, seconds_elapsed, in_flight=None):
            busy = in_flight.count("agent_run") if in_flight else running_turns
            return DrainDecision(keep_draining=busy > 0)

    policy = AgentRunsOnly()
    assert isinstance(policy, GatewayDrainPolicyProtocol)
    inv = WorkInventory(by_kind={"background_job": 3})
    assert policy.should_keep_draining(
        running_turns=3, seconds_elapsed=1.0, in_flight=inv
    ).keep_draining is False


def test_work_inventory_shape():
    from praisonaiagents.gateway import WorkInventory

    empty = WorkInventory()
    assert empty.total == 0
    assert empty.count("agent_run") == 0
    assert empty.as_dict() == {"by_kind": {}}

    inv = WorkInventory(
        by_kind={"agent_run": 2, "outbox_flush": 1, "none": 0},
        oldest_age_s={"agent_run": 12.5},
    )
    assert inv.total == 3
    assert inv.as_dict() == {
        "by_kind": {"agent_run": 2, "outbox_flush": 1},
        "oldest_age_s": {"agent_run": 12.5},
    }


def test_timeout_seconds_stored_as_float():
    policy = DrainTimeoutPolicy(drain_timeout_seconds=15)
    assert policy.drain_timeout_seconds == 15.0
    assert isinstance(policy.drain_timeout_seconds, float)
