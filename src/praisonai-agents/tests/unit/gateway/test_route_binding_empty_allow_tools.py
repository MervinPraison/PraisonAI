from praisonaiagents.gateway.protocols import RouteBinding


def test_empty_allow_tools_exposes_no_tools():
    for binding in (
        RouteBinding(agent="support", allow_tools=[]),
        RouteBinding.from_dict({"agent": "support", "allow_tools": []}),
    ):
        assert binding.tool_policy().filter_tools([{"name": "search"}]) == []


def test_unset_allow_tools_stays_unconstrained():
    assert RouteBinding(agent="support").tool_policy() is None
    assert RouteBinding.from_dict({"agent": "support", "deny_tools": []}).tool_policy() is None
