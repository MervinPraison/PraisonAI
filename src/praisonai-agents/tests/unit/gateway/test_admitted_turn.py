"""Frozen admission authority round-trips through durable storage (Issue #7159)."""

import json

from praisonaiagents.gateway.protocols import AdmittedTurn, RouteBinding, ToolPolicy


def test_round_trip_preserves_tool_policy():
    policy = RouteBinding(
        agent="a", trust="untrusted", allow_tools=["web_search"], deny_tools=["x"]
    ).tool_policy()
    grant = AdmittedTurn(agent="support", tool_policy=policy)

    restored = AdmittedTurn.from_dict(json.loads(json.dumps(grant.to_dict())))

    assert restored == grant
    assert restored.tool_policy.filter_tools(
        [{"name": "web_search"}, {"name": "run_shell"}]
    ) == [{"name": "web_search"}]


def test_full_toolset_round_trips_as_none():
    restored = AdmittedTurn.from_dict(AdmittedTurn(agent="a").to_dict())
    assert restored == AdmittedTurn(agent="a", tool_policy=None)


def test_allow_all_distinct_from_allow_nothing():
    grant = AdmittedTurn(tool_policy=ToolPolicy(allow_tools=set()))
    restored = AdmittedTurn.from_dict(grant.to_dict())
    assert restored.tool_policy.allow_tools == set()
    assert restored.tool_policy.filter_tools([{"name": "t"}]) == []


def test_missing_or_malformed_grant_is_none():
    assert AdmittedTurn.from_dict(None) is None
    assert AdmittedTurn.from_dict("nope") is None
    assert AdmittedTurn.from_dict({"agent": "a", "tool_policy": "bad"}) is None
