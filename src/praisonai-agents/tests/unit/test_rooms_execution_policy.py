"""Room-wide execution policy applied to member turns (Issue #7984)."""

import pytest

from praisonaiagents.rooms import RoomConfig, RoomExecutionPolicy, bind_room_execution_policy


def test_policy_validation_and_yaml_round_trip():
    cfg = RoomConfig.from_dict(
        "s", {"roster": ["a"], "execution_policy": {"max_iterations": 6, "tools": ["web_search"]}}
    )
    assert cfg.execution_policy == RoomExecutionPolicy(max_iterations=6, tools=("web_search",))
    assert cfg.to_dict()["execution_policy"] == {"max_iterations": 6, "tools": ["web_search"]}
    assert RoomConfig(name="s").execution_policy is None
    assert RoomConfig(name="s").to_dict()["execution_policy"] is None

    for bad in ({"max_iterations": 0}, {"max_iterations": True}, {"tools": "web_search"},
                {"approval_mode": "manual"}, ["max_iterations"]):
        with pytest.raises(ValueError, match="execution_policy"):
            RoomConfig(name="s", execution_policy=bad)


def _agent(**kw):
    from praisonaiagents import Agent, ExecutionConfig

    def web_search(query: str) -> str:
        """Search."""
        return query

    def take_note(text: str) -> str:
        """Note."""
        return text

    return Agent(name="m", instructions="x", llm="gpt-4o-mini", tools=[web_search, take_note],
                 execution=ExecutionConfig(max_iter=20), **kw)


def test_policy_caps_iterations_and_enforces_tools_for_one_turn():
    agent = _agent()
    original_execution = agent.execution
    policy = RoomExecutionPolicy(max_iterations=3, tools=["web_search"])

    with bind_room_execution_policy(policy, agent):
        assert agent._resolve_max_steps() == 3
        assert agent._tool_name_allowed("web_search")
        assert not agent._tool_name_allowed("take_note")
        blocked = agent._check_tool_approval_sync("take_note", {"text": "hi"})
        assert blocked["permission_denied"] is True

    # Restored after the turn; the member's own config object was never mutated.
    assert agent.execution is original_execution
    assert original_execution.max_steps is None
    assert agent._resolve_max_steps() == 20
    assert agent._tool_name_allowed("take_note")


def test_policy_only_tightens_the_member():
    agent = _agent()
    agent.execution.max_steps = 2
    agent._perm_allow = frozenset({"take_note"})
    policy = RoomExecutionPolicy(max_iterations=10, tools=["web_search", "take_note"])
    with bind_room_execution_policy(policy, agent):
        assert agent._resolve_max_steps() == 2  # a room never raises a member's budget
        assert agent._perm_allow == frozenset({"take_note"})  # nor widens its tools
    assert agent._perm_allow == frozenset({"take_note"})


def test_no_policy_is_a_no_op_and_restores_on_error():
    agent = _agent()
    with bind_room_execution_policy(None, agent):
        assert agent._resolve_max_steps() == 20
    with pytest.raises(RuntimeError):
        with bind_room_execution_policy(RoomExecutionPolicy(max_iterations=1, tools=[]), agent):
            assert not agent._tool_name_allowed("web_search")
            raise RuntimeError("turn failed")
    assert agent._resolve_max_steps() == 20
    assert agent._perm_allow is None
