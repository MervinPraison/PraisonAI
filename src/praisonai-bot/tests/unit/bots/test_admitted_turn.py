"""Frozen admission authority round-trips through durable storage (Issue #7159)."""

import json

import pytest

from praisonai_bot.bots._ingress import _AdmittedTurn
from praisonaiagents.gateway.protocols import RouteBinding, ToolPolicy


def test_round_trip_preserves_tool_policy():
    policy = RouteBinding(
        agent="a", trust="untrusted", allow_tools=["web_search"], deny_tools=["x"]
    ).tool_policy()
    grant = _AdmittedTurn(agent="support", tool_policy=policy)

    restored = _AdmittedTurn.from_dict(json.loads(json.dumps(grant.to_dict())))

    assert restored == grant
    assert restored.tool_policy.filter_tools(
        [{"name": "web_search"}, {"name": "run_shell"}]
    ) == [{"name": "web_search"}]


def test_full_toolset_round_trips_as_none():
    restored = _AdmittedTurn.from_dict(_AdmittedTurn(agent="a").to_dict())
    assert restored == _AdmittedTurn(agent="a", tool_policy=None)


def test_allow_all_distinct_from_allow_nothing():
    grant = _AdmittedTurn(tool_policy=ToolPolicy(allow_tools=set()))
    restored = _AdmittedTurn.from_dict(grant.to_dict())
    assert restored.tool_policy.allow_tools == set()
    assert restored.tool_policy.filter_tools([{"name": "t"}]) == []


def test_missing_or_malformed_grant_is_none():
    assert _AdmittedTurn.from_dict(None) is None
    assert _AdmittedTurn.from_dict("nope") is None
    assert _AdmittedTurn.from_dict({"agent": "a", "tool_policy": "bad"}) is None


@pytest.mark.parametrize(
    "policy",
    [{"allow_tools": 1}, {"allow_tools": "web_search"}, {"deny_tools": [1]}, {"deny_substrings": "x"}],
)
def test_malformed_policy_fields_read_as_no_record(policy):
    from praisonai_bot.bots._ingress import _AdmittedTurn

    assert _AdmittedTurn.from_dict({"agent": "a", "tool_policy": policy}) is None
