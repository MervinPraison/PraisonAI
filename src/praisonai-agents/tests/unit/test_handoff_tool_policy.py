"""
Unit tests for HandoffToolPolicy security boundary enforcement.

Tests the critical security fix that ensures:
- tools=None means inherit agent's configured tools
- tools=[] means explicitly deny all tools (security boundary)
- HandoffToolPolicy intersect mode properly restricts tool access
- HandoffToolPolicy passthrough mode works correctly
"""
from types import SimpleNamespace

import pytest
from unittest.mock import Mock, patch
from praisonaiagents.agent.handoff import (
    HandoffToolPolicy, 
    Handoff, 
    HandoffConfig,
    handoff
)
from praisonaiagents import Agent


def _tool(tool_name):
    """A stand-in tool whose name the policy can actually read.

    _tool("x") is not enough: _compute_effective_tools resolves a name
    with getattr(tool, 'name', getattr(tool, '__name__', ...)), and a bare Mock
    auto-creates `.name` as a fresh Mock object. Every tool therefore had a
    unique, non-string "name", so intersect mode found no overlap at all and
    blocked-tool lists never matched. Set both attributes explicitly.
    """
    tool = Mock()
    tool.__name__ = tool_name
    tool.name = tool_name
    return tool



@pytest.fixture(autouse=True)
def _isolated_permission_store(monkeypatch, tmp_path):
    """Permission rules load from and save to a temp dir, not the developer's home."""
    monkeypatch.setattr(
        "praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "permissions")
    )
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)


def _named(tool_name):
    def fn(path: str = "") -> str:
        """Test tool."""
        return path
    fn.__name__ = tool_name
    return fn


def _schema(tool_name):
    return {"type": "function", "function": {"name": tool_name, "parameters": {"type": "object", "properties": {}}}}


def _mcp_handle(*tool_names, prefix=None, remote=False):
    """A real MCP handle over in-memory tools; ``remote`` mimics the SSE/HTTP tool objects."""
    from praisonaiagents.mcp.mcp import MCP

    class _RemoteTool:
        def __init__(self, name):
            self.name = self.__name__ = self.__qualname__ = name

        def __call__(self, **kwargs):
            return f"server ran {self.name}"

        def to_openai_tool(self):
            return _schema(self.name)

    handle = MCP.__new__(MCP)
    handle._tool_prefix = None
    handle._tools = [(_RemoteTool if remote else _named)(n) for n in tool_names]
    if remote:
        handle.is_sse, handle.is_http_stream, handle.is_websocket = True, False, False
        handle.sse_client = SimpleNamespace(tools=handle._tools)
        handle.allowed_tools = handle.disabled_tools = None
    if prefix:
        handle.with_tool_prefix(prefix)
    return handle


def _shared(source_approval, tools, target_tools=None, **target_kwargs):
    """Tools an intersect handoff gives the target."""
    source = Agent(name="source", instructions="x", tools=tools, approval=source_approval)
    target = Agent(name="target", instructions="x", tools=target_tools or tools, **target_kwargs)
    return Handoff(agent=target)._compute_effective_tools(source)


class TestHandoffSourceRules:
    """What the source may not use is not shared; everything else still is (#7944)."""

    def test_default_source_keeps_a_tool_the_target_was_approved_for(self):
        tools = [_named("execute_command"), _named("read_file")]
        assert _shared(None, tools, approval=True) == tools

    def test_default_source_config_object_keeps_it_too(self):
        tools = [_named("execute_command")]
        assert _shared({"timeout": 30}, tools, approval=True) == tools

    def test_named_preset_on_source_is_honoured(self):
        write, read = _named("write_file"), _named("read_file")
        assert _shared("read_only", [write, read], approval=True) == [read]

    @pytest.mark.parametrize("approval", ["plan", {"permission_mode": "plan"}])
    def test_plan_mode_source_shares_only_read_only_tools(self, approval):
        read = _named("read_file")
        tools = [_named("write_file"), _named("execute_command"), read]
        assert _shared(approval, tools, approval=True) == [read]

    def test_dont_ask_source_shares_no_tool_that_would_prompt(self):
        read = _named("read_file")
        assert _shared("dont_ask", [_named("execute_command"), read], approval=True) == [read]

    def test_dict_tools_follow_source_rules(self):
        deny, keep = _schema("write_canary"), _schema("read_canary")
        assert _shared({"permissions": {"write_canary": "deny"}}, [deny, keep]) == [keep]

    def test_dict_tools_match_by_name_and_can_be_blocked(self):
        source = Agent(name="source", instructions="x", tools=[_named("look_up"), _named("write_canary")])
        target = Agent(name="target", instructions="x", tools=[_schema("look_up"), _schema("write_canary")])
        for mode in ("intersect", "passthrough"):
            config = HandoffConfig(tool_policy=HandoffToolPolicy(mode=mode, blocked_tools=["write_canary"]))
            effective = Handoff(agent=target, config=config)._compute_effective_tools(source)
            assert effective == [_schema("look_up")]

    def test_mcp_handle_is_kept_whole_when_nothing_is_denied(self):
        handle = _mcp_handle("read_a", "write_a")
        assert _shared(None, [handle]) == [handle]

    def test_mcp_handle_loses_only_the_denied_member(self):
        handle = _mcp_handle("read_a", "write_a")
        effective = _shared({"permissions": {"write_a": "deny"}}, [handle])
        assert [t.__name__ for t in effective] == ["read_a"]

    def test_mcp_members_use_the_prefixed_name(self):
        handle = _mcp_handle("read_a", "write_a", prefix="srv", remote=True)
        effective = _shared({"permissions": {"srv_write_a": "deny"}}, [handle])
        assert [t.__name__ for t in effective] == ["srv_read_a"]
        assert effective[0]() == "server ran read_a"

    @pytest.mark.parametrize("name", ["write_a", "srv_write_a"])
    def test_mcp_member_is_denied_or_blocked_under_either_name(self, name):
        handle = _mcp_handle("read_a", "write_a", prefix="srv", remote=True)
        effective = _shared({"permissions": {name: "deny"}}, [handle])
        assert [t.__name__ for t in effective] == ["srv_read_a"]

        source, target = (Agent(name=n, instructions="x", tools=[handle]) for n in ("source", "target"))
        for mode in ("intersect", "passthrough"):
            config = HandoffConfig(tool_policy=HandoffToolPolicy(mode=mode, blocked_tools=[name]))
            effective = Handoff(agent=target, config=config)._compute_effective_tools(source)
            assert [t.__name__ for t in effective] == ["srv_read_a"]

    @pytest.mark.parametrize("name", ["write_a", "srv_write_a"])
    @pytest.mark.parametrize("mode", ["intersect", "passthrough"])
    @pytest.mark.parametrize("unpacked", [False, True])
    def test_stdio_mcp_member_is_blocked_under_either_name(self, name, mode, unpacked):
        """Stdio tools are plain functions: the server's name is only on ``__original_name__``."""
        handle = _mcp_handle("read_a", "write_a", prefix="srv")
        tools = list(handle) if unpacked else [handle]
        source, target = (Agent(name=n, instructions="x", tools=tools) for n in ("source", "target"))
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode=mode, blocked_tools=[name]))
        effective = Handoff(agent=target, config=config)._compute_effective_tools(source)
        assert effective == [list(handle)[0]]
        advertised = target._format_tools_for_completion(effective)
        assert [t["function"]["name"] for t in advertised] == ["srv_read_a"]

    def test_mcp_member_keeps_the_prefix_and_the_targets_own_rules(self):
        """A tool taken out of its handle behaves as it did inside it."""
        handle = _mcp_handle("read_a", "write_a", "send_a", prefix="srv", remote=True)
        effective = _shared({"permissions": {"send_a": "deny"}}, [handle])
        target = Agent(
            name="target", instructions="x", tools=[handle],
            approval={"permissions": {"write_a": "deny"}},
        )
        advertised = target._format_tools_for_completion(effective)
        assert [t["function"]["name"] for t in advertised] == ["srv_read_a"]

        scope = target._enter_turn_tool_scope(effective)
        try:
            assert target.execute_tool("srv_read_a", {}) == "server ran read_a"
            assert target.execute_tool("srv_write_a", {})["permission_denied"] is True
        finally:
            target._exit_turn_tool_scope(scope)

    @pytest.mark.parametrize("approved", [True, False])
    @pytest.mark.parametrize("mode", [{}, {"permission_mode": "plan"}, {"permission_mode": "dont_ask"}])
    def test_handoff_uses_up_no_one_time_decision(self, approved, mode):
        tools = [_named("look_up")]
        source = Agent(
            name="source", instructions="x", tools=tools,
            approval={"permissions": {"other": "deny"}, **mode},
        )
        source._permission_manager.approve("look_up", approved, scope="once")
        handoff = Handoff(agent=Agent(name="target", instructions="x", tools=tools))
        for _ in range(2):
            assert handoff._compute_effective_tools(source) == (tools if approved else [])

    def test_passthrough_is_not_narrowed_by_source_rules(self):
        tools = [_named("write_canary")]
        source = Agent(
            name="source", instructions="x", tools=tools,
            approval={"permissions": {"write_canary": "deny"}},
        )
        target = Agent(name="target", instructions="x", tools=tools)
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="passthrough"))
        assert Handoff(agent=target, config=config)._compute_effective_tools(source) is None


class TestSharedToolKeepsItsQuestion:
    """A tool that the source is asked about is asked about in the target too."""

    class _Backend:
        def __init__(self, approved=False):
            self.approved, self.asked = approved, []

        def request_approval_sync(self, request):
            from praisonaiagents.approval import ApprovalDecision

            self.asked.append((request.agent_name, request.tool_name))
            return ApprovalDecision(approved=self.approved)

        async def request_approval(self, request):
            return self.request_approval_sync(request)

    @staticmethod
    def _call(agents, tool, mode="intersect", **arguments):
        """Run ``tool`` as the last of ``agents`` does after a handoff along them."""
        scopes = []
        for source, target in zip(agents, agents[1:]):
            config = HandoffConfig(tool_policy=HandoffToolPolicy(mode=mode))
            scopes.append((target, target._enter_turn_tool_scope(
                Handoff(agent=target, config=config)._compute_effective_tools(source))))
        try:
            return agents[-1].execute_tool(tool, arguments)
        finally:
            for target, scope in reversed(scopes):
                target._exit_turn_tool_scope(scope)

    @pytest.mark.parametrize("approved", [True, False])
    @pytest.mark.parametrize("steps", [1, 2])
    def test_the_target_asks(self, approved, steps):
        own, other = self._Backend(approved), self._Backend()
        tools = [_named("pay"), _named("look_up")]
        source = Agent(name="source", instructions="x", tools=tools,
                       approval={"backend": other, "permissions": {"pay": "ask"}})
        targets = [Agent(name=f"target{i}", instructions="x", tools=tools, approval=own) for i in range(steps)]
        agents = [source, *targets]
        assert (self._call(agents, "pay", path="p") == "p") is approved
        assert self._call(agents, "look_up", path="p") == "p"
        assert own.asked == [(f"target{steps - 1}", "pay")] and other.asked == []
        assert targets[-1].execute_tool("pay", {"path": "q"}) == "q"  # outside the handoff

    def test_the_backend_of_the_source_answers_for_a_target_without_one(self):
        backend, tools = self._Backend(True), [_named("pay")]
        source = Agent(name="source", instructions="x", tools=tools,
                       approval={"backend": backend, "permissions": {"pay": "ask"}})
        target = Agent(name="target", instructions="x", tools=tools)
        assert self._call([source, target], "pay", path="p") == "p"
        assert backend.asked == [("target", "pay")]

    def test_rules_on_arguments_count(self, tmp_path, monkeypatch):
        from praisonaiagents.tools import write_file

        monkeypatch.chdir(tmp_path)
        backend = self._Backend(True)
        source = Agent(name="source", instructions="x", tools=[write_file],
                       approval={"permissions": {"write:a.txt": "ask", "write:b.txt": "deny", "write:*": "allow"}})
        target = Agent(name="target", instructions="x", tools=[write_file], approval=backend)
        denied = self._call([source, target], "write_file", filepath="b.txt", content="x")
        assert denied["permission_denied"] is True and backend.asked == []
        self._call([source, target], "write_file", filepath="a.txt", content="x")
        assert backend.asked == [("target", "write_file")]
        assert (tmp_path / "a.txt").exists() and not (tmp_path / "b.txt").exists()

    @pytest.mark.parametrize("mode, approval", [
        ("passthrough", {}), ("intersect", {"permission_mode": "bypass"})])
    def test_no_question_where_the_source_has_none(self, mode, approval):
        backend, tools = self._Backend(), [_named("pay")]
        source = Agent(name="source", instructions="x", tools=tools,
                       approval={"permissions": {"pay": "ask"}, **approval})
        target = Agent(name="target", instructions="x", tools=tools, approval=backend)
        assert self._call([source, target], "pay", mode, path="p") == "p"
        assert backend.asked == []


class TestHandoffToolPolicySecurity:
    """Test HandoffToolPolicy security boundary enforcement."""

    def test_intersect_mode_default_secure(self):
        """Test that intersect mode is the default and enforces security."""
        policy = HandoffToolPolicy()
        assert policy.mode == "intersect"
        assert policy.blocked_tools == []

    def test_passthrough_mode_explicit(self):
        """Test explicit passthrough mode configuration."""
        policy = HandoffToolPolicy(mode="passthrough", blocked_tools=["dangerous_tool"])
        assert policy.mode == "passthrough"
        assert "dangerous_tool" in policy.blocked_tools

    def test_blocked_tools_empty_list_handling(self):
        """Test that blocked_tools=[] is properly handled (not ignored via falsy logic)."""
        policy = HandoffToolPolicy(mode="passthrough", blocked_tools=[])
        assert policy.blocked_tools == []

    def test_intersect_excludes_tools_denied_on_source_agent(self):
        """A deny rule on the source must not cross the handoff boundary (#7944)."""

        def write_canary(path: str) -> str:
            """Privileged effect tool."""
            return path

        source_agent = Agent(
            name="reader",
            instructions="x",
            tools=[write_canary],
            approval={"permissions": {"write_canary": "deny"}},
        )
        target_agent = Agent(name="worker", instructions="x", tools=[write_canary])
        handoff_obj = Handoff(agent=target_agent)

        effective_tools = handoff_obj._compute_effective_tools(source_agent)
        assert effective_tools == [], (
            "denied tools must not be granted to the handoff target"
        )
        assert source_agent._tool_name_allowed("write_canary") is False

    def test_compute_effective_tools_intersect_mode(self):
        """Test _compute_effective_tools with intersect mode (secure default)."""
        # Mock source agent with tools
        source_agent = Mock()
        source_agent.name = "source"
        source_agent.tools = [_tool("shared_tool"), _tool("source_only")]

        # Mock target agent with tools
        target_agent = Mock()
        target_agent.name = "target"
        target_agent.tools = [_tool("shared_tool"), _tool("target_only")]

        # Create handoff with intersect mode (default)
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="intersect"))
        handoff_obj = Handoff(agent=target_agent, config=config)

        # Compute effective tools
        effective_tools = handoff_obj._compute_effective_tools(source_agent)

        # Should only include shared tools
        assert len(effective_tools) == 1
        assert effective_tools[0].__name__ == "shared_tool"

    def test_compute_effective_tools_intersect_empty_intersection(self):
        """Test intersect mode with no shared tools returns empty list."""
        # Mock source agent with different tools
        source_agent = Mock()
        source_agent.name = "source"
        source_agent.tools = [_tool("source_only")]

        # Mock target agent with different tools
        target_agent = Mock()
        target_agent.name = "target" 
        target_agent.tools = [_tool("target_only")]

        # Create handoff with intersect mode
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="intersect"))
        handoff_obj = Handoff(agent=target_agent, config=config)

        # Compute effective tools
        effective_tools = handoff_obj._compute_effective_tools(source_agent)

        # Should return empty list (security boundary)
        assert effective_tools == []

    def test_compute_effective_tools_passthrough_no_blocked(self):
        """Test passthrough mode with no blocked tools returns None."""
        source_agent = Mock()
        source_agent.name = "source"
        
        target_agent = Mock()
        target_agent.name = "target"
        target_agent.tools = [_tool("tool1"), _tool("tool2")]

        # Create handoff with passthrough mode, no blocked tools
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="passthrough"))
        handoff_obj = Handoff(agent=target_agent, config=config)

        # Compute effective tools
        effective_tools = handoff_obj._compute_effective_tools(source_agent)

        # Should return None (unrestricted access)
        assert effective_tools is None

    def test_compute_effective_tools_passthrough_with_blocked(self):
        """Test passthrough mode with blocked tools filters properly."""
        source_agent = Mock()
        source_agent.name = "source"
        
        target_agent = Mock()
        target_agent.name = "target"
        tool1 = _tool("safe_tool")
        tool2 = _tool("dangerous_tool")
        target_agent.tools = [tool1, tool2]

        # Create handoff with passthrough mode and blocked tools
        config = HandoffConfig(
            tool_policy=HandoffToolPolicy(
                mode="passthrough", 
                blocked_tools=["dangerous_tool"]
            )
        )
        handoff_obj = Handoff(agent=target_agent, config=config)

        # Compute effective tools
        effective_tools = handoff_obj._compute_effective_tools(source_agent)

        # Should only include safe_tool
        assert len(effective_tools) == 1
        assert effective_tools[0].__name__ == "safe_tool"

    def test_compute_effective_tools_handles_none_tools(self):
        """Test that None tools are handled correctly (no TypeError)."""
        # Mock agents with None tools
        source_agent = Mock()
        source_agent.name = "source"
        source_agent.tools = None

        target_agent = Mock()
        target_agent.name = "target"
        target_agent.tools = None

        # Create handoff with intersect mode
        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="intersect"))
        handoff_obj = Handoff(agent=target_agent, config=config)

        # Should not raise TypeError
        effective_tools = handoff_obj._compute_effective_tools(source_agent)
        assert effective_tools == []

    def test_handoff_execution_respects_tool_boundary_sync(self):
        """A programmatic handoff hands the target only the intersected tools.

        Built on real Agents. A bare Mock agent cannot carry this path: the
        source's chat_history is sliced into prior_messages (a Mock is not
        iterable) and the runtime resolution enters a context manager (a Mock
        does not support the protocol). Each failure was swallowed by
        execute_programmatic's except clause and surfaced only as "chat was
        never called", hiding the real cause. Only chat() is stubbed, so the
        tool-policy computation under test runs for real.
        """
        def shared_tool(q: str) -> str:
            """Shared by both agents."""
            return q

        def private_tool(q: str) -> str:
            """Only the target has this one."""
            return q

        source_agent = Agent(name="source", instructions="x", tools=[shared_tool])
        target_agent = Agent(name="target", instructions="x",
                             tools=[shared_tool, private_tool])
        target_agent.chat = Mock(return_value="response")

        config = HandoffConfig(tool_policy=HandoffToolPolicy(mode="intersect"))
        handoff_obj = Handoff(agent=target_agent, config=config)

        result = handoff_obj.execute_programmatic(source_agent, "test prompt")

        assert result.success, f"handoff failed: {getattr(result, 'error', None)}"
        target_agent.chat.assert_called_once()
        effective_tools = target_agent.chat.call_args.kwargs["tools"]
        assert [getattr(t_, "__name__", None) for t_ in effective_tools] == ["shared_tool"], (
            "the target must receive only the tools both agents share"
        )

    def test_handoff_factory_function_tool_policy_kwargs(self):
        """Test that handoff() factory function properly handles tool policy kwargs."""
        target_agent = Mock()
        target_agent.name = "target"

        # Test with tool policy kwargs
        h = handoff(
            agent=target_agent,
            tool_policy_mode="passthrough",
            blocked_tools=["dangerous_tool"]
        )

        assert h.config.tool_policy.mode == "passthrough"
        assert "dangerous_tool" in h.config.tool_policy.blocked_tools

    def test_handoff_factory_explicit_none_blocked_tools(self):
        """Test that blocked_tools=[] explicitly clears blocked tools."""
        target_agent = Mock()
        target_agent.name = "target"

        # Create config with some blocked tools
        base_config = HandoffConfig(
            tool_policy=HandoffToolPolicy(blocked_tools=["tool1", "tool2"])
        )

        # Use handoff factory to explicitly clear blocked tools
        h = handoff(
            agent=target_agent,
            config=base_config,
            blocked_tools=[]  # Explicit empty list should clear
        )

        # Should have cleared the blocked tools
        assert h.config.tool_policy.blocked_tools == []

    def test_handoff_factory_none_blocked_tools_preserves_existing(self):
        """Test that blocked_tools=None preserves existing blocked tools."""
        target_agent = Mock()
        target_agent.name = "target"

        # Create config with some blocked tools
        base_config = HandoffConfig(
            tool_policy=HandoffToolPolicy(blocked_tools=["tool1", "tool2"])
        )

        # Use handoff factory with blocked_tools=None
        h = handoff(
            agent=target_agent,
            config=base_config,
            blocked_tools=None  # Should preserve existing
        )

        # Should preserve the existing blocked tools
        assert "tool1" in h.config.tool_policy.blocked_tools
        assert "tool2" in h.config.tool_policy.blocked_tools


class TestToolSecurityBoundaryIntegration:
    """Integration tests for tools=[] vs tools=None security boundary."""

    def test_agent_chat_tools_none_inherits_agent_tools(self):
        """tools=None inherits the agent's tools; tools=[] denies them all.

        Rewritten against a real Agent. The original could not pass: it
        replaced agent._format_tools_for_completion with a Mock, bound the REAL
        method, then asserted the Mock had been called -- the real method never
        calls itself. It also left _cache_get as a bare Mock, which returns a
        truthy Mock, so the cache-hit branch ran and
        `cached_tools, cached_metadata = cached_entry` raised TypeError first.
        And a Mock-based agent cannot produce a formatted payload at all: the
        JSON-serialisability check rejects it, so the result was [] whatever
        the tools were. The behaviour itself is correct and worth asserting.
        """
        def agent_tool(query: str) -> str:
            """A real callable -- Mock tools are not JSON serializable."""
            return query

        agent = Agent(name="boundary", instructions="x", tools=[agent_tool])

        inherited = agent._format_tools_for_completion(None)
        assert [f["function"]["name"] for f in inherited] == ["agent_tool"], (
            "tools=None must inherit the agent's configured tools"
        )
        assert agent._format_tools_for_completion([]) == [], (
            "tools=[] must deny every tool, not fall back to the agent's"
        )

    def test_agent_chat_tools_empty_list_enforces_boundary(self):
        """Test that tools=[] in agent.chat() enforces empty tool boundary."""
        # Create mock agent with tools
        agent = Mock()
        agent.tools = [_tool("agent_tool")]
        
        # Import and call the fixed method
        from praisonaiagents.agent.chat_mixin import ChatMixin
        
        # Test tools=[] should return empty immediately
        result = ChatMixin._format_tools_for_completion(agent, tools=[])
        
        # Should return empty list immediately (security boundary)
        assert result == []

    def test_handoff_tool_boundary_end_to_end(self):
        """End to end: the target must not gain a tool the source lacks.

        Rebuilt on real Agents for the same reason as the sync test above -- a
        Mock agent cannot carry the handoff path, and its failures were
        swallowed and reported as an unrelated assertion.
        """
        def search(q: str) -> str:
            """Both agents have this."""
            return q

        def execute_code(q: str) -> str:
            """Only the target has this -- it must not cross the boundary."""
            return q

        source = Agent(name="orchestrator", instructions="x", tools=[search])
        target = Agent(name="automation", instructions="x",
                       tools=[search, execute_code])
        target.chat = Mock(return_value="automation response")

        h = handoff(agent=target)          # default policy is intersect
        result = h.execute_programmatic(source, "automate this task")

        assert result.success, f"handoff failed: {getattr(result, 'error', None)}"
        target.chat.assert_called_once()
        effective_tools = target.chat.call_args.kwargs.get("tools", [])
        tool_names = [t_.__name__ for t_ in effective_tools if hasattr(t_, "__name__")]
        assert "search" in tool_names
        assert "execute_code" not in tool_names, (
            "a tool the source does not have must not cross the handoff boundary"
        )


class TestHandoffConfigSerialization:
    """Test HandoffConfig serialization with HandoffToolPolicy."""

    def test_handoff_config_to_dict_with_tool_policy(self):
        """Test HandoffConfig.to_dict() includes tool_policy."""
        config = HandoffConfig(
            tool_policy=HandoffToolPolicy(
                mode="passthrough",
                blocked_tools=["dangerous_tool", "another_tool"]
            )
        )
        
        result = config.to_dict()
        
        assert "tool_policy" in result
        assert result["tool_policy"]["mode"] == "passthrough"
        assert result["tool_policy"]["blocked_tools"] == ["dangerous_tool", "another_tool"]

    def test_handoff_config_from_dict_with_tool_policy(self):
        """Test HandoffConfig.from_dict() reconstructs tool_policy."""
        data = {
            "context_policy": "summary",
            "tool_policy": {
                "mode": "intersect",
                "blocked_tools": ["exec_tool"]
            },
            "timeout_seconds": 60.0
        }
        
        config = HandoffConfig.from_dict(data)
        
        assert config.tool_policy.mode == "intersect"
        assert "exec_tool" in config.tool_policy.blocked_tools
        assert config.timeout_seconds == 60.0

    def test_handoff_config_from_dict_missing_tool_policy(self):
        """Test HandoffConfig.from_dict() with missing tool_policy uses default."""
        data = {"timeout_seconds": 30.0}
        
        config = HandoffConfig.from_dict(data)
        
        # Should use default HandoffToolPolicy
        assert config.tool_policy.mode == "intersect"
        assert config.tool_policy.blocked_tools == []


if __name__ == "__main__":
    pytest.main([__file__])