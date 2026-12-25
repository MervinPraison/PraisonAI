"""
Unit tests for the Hooks module.

Tests cover:
- HookRegistry registration and lookup
- HookRunner execution (function and command hooks)
- Event types and inputs
- Decision handling (allow, deny, block)
"""

import pytest
import asyncio
import json
import os
import shlex
import subprocess
import threading
import sys
import tempfile
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock, patch

# Import hook types
from praisonaiagents.hooks.types import (
    HookEvent, HookResult, HookInput, HookOutput,
    HookDefinition, CommandHook, FunctionHook, HookExecutionResult
)
from praisonaiagents.hooks.events import (
    BeforeToolInput, AfterToolInput, BeforeAgentInput,
    AfterAgentInput, SessionStartInput, SessionEndInput
)
from praisonaiagents.hooks.registry import HookRegistry, get_default_registry
from praisonaiagents.hooks.runner import HookRunner


# =============================================================================
# HookResult Tests
# =============================================================================

class TestHookEvent:
    """Tests for HookEvent enum - Claude Code parity."""
    
    def test_claude_code_parity_events(self):
        """Only parity events with a real emission site are declared.

        SUBAGENT_STOP is emitted from ``tools/subagent_tool.py`` when a spawned
        subagent reaches a terminal state. USER_PROMPT_SUBMIT, NOTIFICATION and
        SETUP were aspirational names nothing ever emitted; they were removed so
        registering on one raises instead of silently doing nothing.
        """
        assert HookEvent.SUBAGENT_STOP.value == "subagent_stop"
        for removed in ("USER_PROMPT_SUBMIT", "NOTIFICATION", "SETUP"):
            assert not hasattr(HookEvent, removed)
    
    def test_existing_events_unchanged(self):
        """Verify existing events are unchanged (backward compatibility)."""
        assert HookEvent.BEFORE_TOOL.value == "before_tool"
        assert HookEvent.AFTER_TOOL.value == "after_tool"
        assert HookEvent.BEFORE_AGENT.value == "before_agent"
        assert HookEvent.AFTER_AGENT.value == "after_agent"
        assert HookEvent.SESSION_START.value == "session_start"
        assert HookEvent.SESSION_END.value == "session_end"
        assert HookEvent.BEFORE_LLM.value == "before_llm"
        assert HookEvent.AFTER_LLM.value == "after_llm"
        assert HookEvent.ON_ERROR.value == "on_error"
        assert HookEvent.ON_RETRY.value == "on_retry"


class TestHookResult:
    """Tests for HookResult class."""
    
    def test_allow_result(self):
        """Test creating an allow result."""
        result = HookResult.allow("Allowed by policy")
        assert result.decision == "allow"
        assert result.reason == "Allowed by policy"
        assert result.is_allowed()
        assert not result.is_denied()
    
    def test_deny_result(self):
        """Test creating a deny result."""
        result = HookResult.deny("Blocked by policy")
        assert result.decision == "deny"
        assert result.reason == "Blocked by policy"
        assert not result.is_allowed()
        assert result.is_denied()
    
    def test_block_result(self):
        """Test creating a block result."""
        result = HookResult.block("Security violation")
        assert result.decision == "block"
        assert result.reason == "Security violation"
        assert result.is_denied()
    
    def test_ask_result(self):
        """Test creating an ask result."""
        result = HookResult.ask("Requires confirmation")
        assert result.decision == "ask"
        assert result.reason == "Requires confirmation"
    
    def test_default_result(self):
        """Test default result is allow."""
        result = HookResult()
        assert result.decision == "allow"
        assert result.is_allowed()


# =============================================================================
# HookDefinition Tests
# =============================================================================

class TestHookDefinition:
    """Tests for HookDefinition class."""
    
    def test_definition_creation(self):
        """Test creating a hook definition."""
        hook = HookDefinition(
            event=HookEvent.BEFORE_TOOL,
            name="test_hook",
            matcher="write_*"
        )
        assert hook.event == HookEvent.BEFORE_TOOL
        assert hook.name == "test_hook"
        assert hook.matcher == "write_*"
        assert hook.enabled
    
    def test_matcher_regex(self):
        """Test regex matching."""
        hook = HookDefinition(matcher="write_.*")
        assert hook.matches("write_file")
        assert hook.matches("write_data")
        assert not hook.matches("read_file")
    
    def test_matcher_none(self):
        """Test that None matcher matches everything."""
        hook = HookDefinition(matcher=None)
        assert hook.matches("anything")
        assert hook.matches("write_file")
    
    def test_command_hook(self):
        """Test CommandHook creation."""
        hook = CommandHook(
            event=HookEvent.BEFORE_TOOL,
            command="python validator.py",
            env={"API_KEY": "test"}
        )
        assert hook.command == "python validator.py"
        assert hook.env == {"API_KEY": "test"}
        assert hook.shell
    
    def test_function_hook(self):
        """Test FunctionHook creation."""
        def my_hook(data):
            return HookResult.allow()
        
        hook = FunctionHook(
            event=HookEvent.BEFORE_TOOL,
            func=my_hook
        )
        assert hook.func == my_hook
        assert hook.name == "my_hook"


# =============================================================================
# HookRegistry Tests
# =============================================================================

class TestHookRegistry:
    """Tests for HookRegistry class."""
    
    def test_registry_creation(self):
        """Test creating a registry."""
        registry = HookRegistry()
        assert registry.enabled
        assert len(registry) == 0
    
    def test_register_function(self):
        """Test registering a function hook."""
        registry = HookRegistry()
        
        def my_hook(data):
            return HookResult.allow()
        
        hook_id = registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=my_hook,
            name="my_hook"
        )
        
        assert hook_id is not None
        assert len(registry) == 1
        
        hooks = registry.get_hooks(HookEvent.BEFORE_TOOL)
        assert len(hooks) == 1
        assert hooks[0].name == "my_hook"
    
    def test_register_command(self):
        """Test registering a command hook."""
        registry = HookRegistry()
        
        hook_id = registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="python validator.py",
            name="validator"
        )
        
        assert hook_id is not None
        hooks = registry.get_hooks(HookEvent.BEFORE_TOOL)
        assert len(hooks) == 1
        assert isinstance(hooks[0], CommandHook)
    
    def test_decorator_registration(self):
        """Test decorator-based registration."""
        registry = HookRegistry()
        
        @registry.on(HookEvent.BEFORE_TOOL)
        def validate_tool(data):
            return HookResult.allow()
        
        hooks = registry.get_hooks(HookEvent.BEFORE_TOOL)
        assert len(hooks) == 1
        assert hooks[0].name == "validate_tool"
    
    def test_unregister(self):
        """Test unregistering a hook."""
        registry = HookRegistry()
        
        hook_id = registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="echo test"
        )
        
        assert len(registry) == 1
        assert registry.unregister(hook_id)
        assert len(registry) == 0
    
    def test_get_hooks_with_matcher(self):
        """Test getting hooks filtered by target."""
        registry = HookRegistry()
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=lambda d: HookResult.allow(),
            matcher="write_.*",
            name="write_hook"
        )
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=lambda d: HookResult.allow(),
            matcher="read_.*",
            name="read_hook"
        )
        
        write_hooks = registry.get_hooks(HookEvent.BEFORE_TOOL, "write_file")
        assert len(write_hooks) == 1
        assert write_hooks[0].name == "write_hook"
        
        read_hooks = registry.get_hooks(HookEvent.BEFORE_TOOL, "read_file")
        assert len(read_hooks) == 1
        assert read_hooks[0].name == "read_hook"
    
    def test_get_hooks_orders_by_priority(self):
        """Lower priority runs earlier; equal priority keeps registration order."""
        registry = HookRegistry()

        registry.register_function(
            event=HookEvent.AFTER_LLM,
            func=lambda d: HookResult.allow(),
            name="trace",
            priority=90,
        )
        registry.register_function(
            event=HookEvent.AFTER_LLM,
            func=lambda d: HookResult.allow(),
            name="redact",
            priority=10,
        )

        hooks = registry.get_hooks(HookEvent.AFTER_LLM)
        assert [h.name for h in hooks] == ["redact", "trace"]

    def test_get_hooks_stable_tie_break(self):
        """Equal (default) priority falls back to deterministic registration order."""
        registry = HookRegistry()
        for name in ("a", "b", "c"):
            registry.register_function(
                event=HookEvent.BEFORE_TOOL,
                func=lambda d: HookResult.allow(),
                name=name,
            )

        hooks = registry.get_hooks(HookEvent.BEFORE_TOOL)
        assert [h.name for h in hooks] == ["a", "b", "c"]

    def test_priority_default_is_backward_compatible(self):
        """Unset priority uses the default bucket so old callers are unaffected."""
        registry = HookRegistry()
        hook_id = registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=lambda d: HookResult.allow(),
            name="default",
        )
        hook = registry.get_hooks(HookEvent.BEFORE_TOOL)[0]
        assert hook.id == hook_id
        assert hook.priority == 100

    def test_list_hooks_exposes_priority_in_order(self):
        """list_hooks() surfaces priority and reflects effective execution order."""
        registry = HookRegistry()
        registry.register_function(
            event=HookEvent.AFTER_LLM,
            func=lambda d: HookResult.allow(),
            name="late",
            priority=90,
        )
        registry.register_function(
            event=HookEvent.AFTER_LLM,
            func=lambda d: HookResult.allow(),
            name="early",
            priority=10,
        )

        listed = registry.list_hooks()[HookEvent.AFTER_LLM.value]
        assert [h["name"] for h in listed] == ["early", "late"]
        assert [h["priority"] for h in listed] == [10, 90]

    def test_add_hook_default_priority_matches_register_function(self):
        """Simplified add_hook and register_function share the default bucket.

        A hook added via the beginner-friendly ``add_hook`` and one added via
        ``register_function`` must not reorder relative to each other when
        neither caller asked for a priority — both land in the 100 bucket and
        keep registration order.
        """
        from praisonaiagents.hooks.registry import (
            add_hook, get_default_registry, set_default_registry,
        )
        set_default_registry(HookRegistry())
        try:
            add_hook(HookEvent.BEFORE_TOOL, lambda d: HookResult.allow())
            reg = get_default_registry()
            reg.register_function(
                event=HookEvent.BEFORE_TOOL,
                func=lambda d: HookResult.allow(),
                name="direct",
            )
            hooks = reg.get_hooks(HookEvent.BEFORE_TOOL)
            assert [h.priority for h in hooks] == [100, 100]
            assert hooks[1].name == "direct"
        finally:
            set_default_registry(HookRegistry())

    def test_runner_honors_priority_across_parallel_sequential(self):
        """A lower-priority sequential hook runs before a higher-priority parallel one.

        Regression for the runner splitting all parallel hooks to the front,
        which leaked unredacted input to a tracer that should have observed the
        sequential redaction first.
        """
        registry = HookRegistry()
        order = []

        def redact(data):
            order.append("redact")
            return HookResult.allow()

        def trace(data):
            order.append("trace")
            return HookResult.allow()

        registry.register_function(
            event=HookEvent.AFTER_LLM, func=redact, name="redact",
            sequential=True, priority=10,
        )
        registry.register_function(
            event=HookEvent.AFTER_LLM, func=trace, name="trace",
            sequential=False, priority=20,
        )

        runner = HookRunner(registry)
        input_data = HookInput(
            session_id="s", cwd="/tmp", event_name="after_llm", timestamp="0",
        )
        asyncio.run(runner.execute(HookEvent.AFTER_LLM, input_data))
        assert order == ["redact", "trace"]

    def test_disable_enable_hook(self):
        """Test disabling and enabling hooks."""
        registry = HookRegistry()
        
        hook_id = registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="echo test"
        )
        
        assert len(registry.get_hooks(HookEvent.BEFORE_TOOL)) == 1
        
        registry.disable_hook(hook_id)
        assert len(registry.get_hooks(HookEvent.BEFORE_TOOL)) == 0
        
        registry.enable_hook(hook_id)
        assert len(registry.get_hooks(HookEvent.BEFORE_TOOL)) == 1
    
    def test_clear_hooks(self):
        """Test clearing hooks."""
        registry = HookRegistry()
        
        registry.register_command(HookEvent.BEFORE_TOOL, "echo 1")
        registry.register_command(HookEvent.AFTER_TOOL, "echo 2")
        
        assert len(registry) == 2
        
        registry.clear(HookEvent.BEFORE_TOOL)
        assert len(registry) == 1
        
        registry.clear()
        assert len(registry) == 0
    
    def test_list_hooks(self):
        """Test listing all hooks."""
        registry = HookRegistry()
        
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="echo test",
            name="test_hook"
        )
        
        hooks_list = registry.list_hooks()
        assert "before_tool" in hooks_list
        assert len(hooks_list["before_tool"]) == 1
        assert hooks_list["before_tool"][0]["name"] == "test_hook"

    def test_has_hooks_matches_get_hooks(self):
        """has_hooks() honours per-hook and global enable flags like get_hooks()."""
        registry = HookRegistry()
        assert not registry.has_hooks(HookEvent.BEFORE_TOOL)

        hook_id = registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=lambda data: HookResult.allow(),
            matcher="write_*"
        )
        assert registry.has_hooks(HookEvent.BEFORE_TOOL)
        assert not registry.has_hooks(HookEvent.AFTER_TOOL)

        registry.disable_hook(hook_id)
        assert not registry.has_hooks(HookEvent.BEFORE_TOOL)

        registry.enable_hook(hook_id)
        registry.enabled = False
        assert not registry.has_hooks(HookEvent.BEFORE_TOOL)

        registry.enabled = True
        registry.unregister(hook_id)
        assert not registry.has_hooks(HookEvent.BEFORE_TOOL)


# =============================================================================
# Event Input Tests
# =============================================================================

class TestEventInputs:
    """Tests for event-specific input classes."""
    
    def test_before_tool_input(self):
        """Test BeforeToolInput."""
        input_data = BeforeToolInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="before_tool",
            timestamp="2024-01-01T00:00:00",
            tool_name="write_file",
            tool_input={"path": "/tmp/test.txt", "content": "hello"}
        )
        
        assert input_data.tool_name == "write_file"
        assert input_data.tool_input["path"] == "/tmp/test.txt"
        
        data_dict = input_data.to_dict()
        assert data_dict["tool_name"] == "write_file"
    
    def test_after_tool_input(self):
        """Test AfterToolInput."""
        input_data = AfterToolInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="after_tool",
            timestamp="2024-01-01T00:00:00",
            tool_name="write_file",
            tool_output="File written successfully",
            execution_time_ms=100.5
        )
        
        assert input_data.tool_output == "File written successfully"
        assert input_data.execution_time_ms == 100.5
    
    def test_before_agent_input(self):
        """Test BeforeAgentInput."""
        input_data = BeforeAgentInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="before_agent",
            timestamp="2024-01-01T00:00:00",
            prompt="Write a file",
            tools_available=["write_file", "read_file"]
        )
        
        assert input_data.prompt == "Write a file"
        assert "write_file" in input_data.tools_available
    
    def test_session_start_input(self):
        """Test SessionStartInput."""
        input_data = SessionStartInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="session_start",
            timestamp="2024-01-01T00:00:00",
            source="startup"
        )
        
        assert input_data.source == "startup"


# =============================================================================
# HookRunner Tests
# =============================================================================

class TestHookRunner:
    """Tests for HookRunner class."""
    
    def _create_sample_input(self):
        """Create sample input data."""
        return BeforeToolInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="before_tool",
            timestamp="2024-01-01T00:00:00",
            tool_name="write_file",
            tool_input={"path": "/tmp/test.txt"}
        )
    
    @pytest.mark.asyncio
    async def test_execute_function_hook_allow(self):
        """Test executing a function hook that allows."""
        registry = HookRegistry()
        
        def allow_hook(data):
            return HookResult.allow("Allowed")
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=allow_hook
        )
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].success
        assert results[0].output.is_allowed()
    
    @pytest.mark.asyncio
    async def test_execute_function_hook_deny(self):
        """Test executing a function hook that denies."""
        registry = HookRegistry()
        
        def deny_hook(data):
            return HookResult.deny("Not allowed")
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=deny_hook
        )
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].success
        assert results[0].output.is_denied()
        assert HookRunner.is_blocked(results)
    
    @pytest.mark.asyncio
    async def test_execute_async_function_hook(self):
        """Test executing an async function hook."""
        registry = HookRegistry()
        
        async def async_hook(data):
            await asyncio.sleep(0.01)
            return HookResult.allow("Async allowed")
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=async_hook,
            is_async=True
        )
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].success
    
    @pytest.mark.asyncio
    async def test_execute_multiple_hooks_parallel(self):
        """Test executing multiple hooks in parallel."""
        registry = HookRegistry()
        call_order = []
        
        def hook1(data):
            call_order.append(1)
            return HookResult.allow()
        
        def hook2(data):
            call_order.append(2)
            return HookResult.allow()
        
        registry.register_function(HookEvent.BEFORE_TOOL, hook1, sequential=False)
        registry.register_function(HookEvent.BEFORE_TOOL, hook2, sequential=False)
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 2
        assert all(r.success for r in results)
    
    @pytest.mark.asyncio
    async def test_execute_sequential_hooks(self):
        """Test executing hooks sequentially."""
        registry = HookRegistry()
        call_order = []
        
        def hook1(data):
            call_order.append(1)
            return HookResult.allow()
        
        def hook2(data):
            call_order.append(2)
            return HookResult.allow()
        
        registry.register_function(HookEvent.BEFORE_TOOL, hook1, sequential=True)
        registry.register_function(HookEvent.BEFORE_TOOL, hook2, sequential=True)
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 2
        assert call_order == [1, 2]
    
    @pytest.mark.asyncio
    async def test_sequential_stops_on_deny(self):
        """Test that sequential execution stops on deny."""
        registry = HookRegistry()
        call_order = []
        
        def hook1(data):
            call_order.append(1)
            return HookResult.deny("Blocked")
        
        def hook2(data):
            call_order.append(2)
            return HookResult.allow()
        
        registry.register_function(HookEvent.BEFORE_TOOL, hook1, sequential=True)
        registry.register_function(HookEvent.BEFORE_TOOL, hook2, sequential=True)
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1  # Only first hook executed
        assert call_order == [1]
        assert HookRunner.is_blocked(results)
    
    @pytest.mark.asyncio
    async def test_hook_timeout(self):
        """Test hook timeout handling."""
        registry = HookRegistry()
        
        async def slow_hook(data):
            await asyncio.sleep(10)  # Very slow
            return HookResult.allow()
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=slow_hook,
            is_async=True,
            timeout=0.1  # 100ms timeout
        )
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert not results[0].success
        assert "timed out" in results[0].error
    
    @pytest.mark.asyncio
    async def test_hook_exception_handling(self):
        """Test hook exception handling."""
        registry = HookRegistry()
        
        def failing_hook(data):
            raise ValueError("Hook failed")
        
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=failing_hook
        )
        
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert not results[0].success
        assert "Hook failed" in results[0].error
    
    @pytest.mark.asyncio
    async def test_no_hooks_returns_empty(self):
        """Test that no hooks returns empty list."""
        registry = HookRegistry()
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        assert results == []
    
    @pytest.mark.asyncio
    async def test_disabled_registry(self):
        """Test that disabled registry returns no hooks."""
        registry = HookRegistry()
        registry.register_function(
            event=HookEvent.BEFORE_TOOL,
            func=lambda d: HookResult.allow()
        )
        
        registry.enabled = False
        runner = HookRunner(registry)
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert results == []
    
    def test_is_blocked_helper(self):
        """Test is_blocked helper method."""
        allow_result = HookExecutionResult(
            hook_id="1",
            hook_name="test",
            event=HookEvent.BEFORE_TOOL,
            success=True,
            output=HookResult.allow()
        )
        
        deny_result = HookExecutionResult(
            hook_id="2",
            hook_name="test",
            event=HookEvent.BEFORE_TOOL,
            success=True,
            output=HookResult.deny("Blocked")
        )
        
        assert not HookRunner.is_blocked([allow_result])
        assert HookRunner.is_blocked([deny_result])
        assert HookRunner.is_blocked([allow_result, deny_result])
    
    def test_get_blocking_reason(self):
        """Test get_blocking_reason helper method."""
        deny_result = HookExecutionResult(
            hook_id="1",
            hook_name="test",
            event=HookEvent.BEFORE_TOOL,
            success=True,
            output=HookResult.deny("Security violation")
        )
        
        reason = HookRunner.get_blocking_reason([deny_result])
        assert reason == "Security violation"
    
    def test_aggregate_context(self):
        """Test aggregate_context helper method."""
        result1 = HookExecutionResult(
            hook_id="1",
            hook_name="test1",
            event=HookEvent.BEFORE_TOOL,
            success=True,
            output=HookResult(additional_context="Context 1")
        )
        
        result2 = HookExecutionResult(
            hook_id="2",
            hook_name="test2",
            event=HookEvent.BEFORE_TOOL,
            success=True,
            output=HookResult(additional_context="Context 2")
        )
        
        context = HookRunner.aggregate_context([result1, result2])
        assert "Context 1" in context
        assert "Context 2" in context


# =============================================================================
# Command Hook Tests
# =============================================================================

class TestCommandHooks:
    """Tests for command hook execution."""
    
    def _create_sample_input(self):
        return BeforeToolInput(
            session_id="test-session",
            cwd="/tmp",
            event_name="before_tool",
            timestamp="2024-01-01T00:00:00",
            tool_name="write_file",
            tool_input={"path": "/tmp/test.txt"}
        )
    
    @pytest.mark.asyncio
    async def test_command_hook_success(self):
        """Test successful command hook execution."""
        registry = HookRegistry()
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command='echo \'{"decision": "allow"}\'',
            name="allow_hook"
        )
        
        runner = HookRunner(registry, cwd="/tmp")
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].success
        assert results[0].output.decision == "allow"
    
    @pytest.mark.asyncio
    async def test_command_hook_deny(self):
        """Test command hook that denies."""
        registry = HookRegistry()
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command='echo \'{"decision": "deny", "reason": "Blocked"}\''
        )
        
        runner = HookRunner(registry, cwd="/tmp")
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].output.decision == "deny"
        assert results[0].output.reason == "Blocked"
    
    @pytest.mark.asyncio
    async def test_command_hook_exit_code_2(self):
        """Test command hook with blocking exit code."""
        registry = HookRegistry()
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="exit 2"
        )
        
        runner = HookRunner(registry, cwd="/tmp")
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert results[0].exit_code == 2
        assert results[0].output.decision == "deny"

    def test_parse_output_allow_json_unexpected_exit_denies(self):
        """Fail closed: allow-JSON must not bypass an unexpected exit code."""
        runner = HookRunner(HookRegistry(), cwd="/tmp")
        result = runner._parse_command_output(
            '{"decision": "allow"}', "not found", 127
        )
        assert result.decision == "deny"
        assert "127" in result.reason

    def test_parse_output_allow_json_clean_exit_allows(self):
        """Allow-JSON with a clean exit still allows."""
        runner = HookRunner(HookRegistry(), cwd="/tmp")
        result = runner._parse_command_output('{"decision": "allow"}', "", 0)
        assert result.decision == "allow"

    def test_parse_output_deny_json_unexpected_exit_keeps_reason(self):
        """Explicit deny-JSON is respected even on an unexpected exit code."""
        runner = HookRunner(HookRegistry(), cwd="/tmp")
        result = runner._parse_command_output(
            '{"decision": "deny", "reason": "policy"}', "", 127
        )
        assert result.decision == "deny"
        assert result.reason == "policy"

    @pytest.mark.asyncio
    async def test_command_hook_timeout(self):
        """Test command hook timeout."""
        registry = HookRegistry()
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            command="sleep 1",
            timeout=0.1
        )
        
        runner = HookRunner(registry, cwd="/tmp")
        sample_input = self._create_sample_input()
        results = await runner.execute(HookEvent.BEFORE_TOOL, sample_input)
        
        assert len(results) == 1
        assert not results[0].success
        assert "timed out" in results[0].error

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="POSIX shell command")
    async def test_command_hook_cancel_kills_process(self):
        """Cancelling a running command hook must not orphan the child process."""
        registry = HookRegistry()
        registry.register_command(
            event=HookEvent.BEFORE_TOOL,
            # ``exec`` so the shell is the sleep itself (dash forks otherwise).
            command="exec sleep 10",
            timeout=30
        )
        spawned = []
        real_spawn = asyncio.create_subprocess_shell

        async def spy(*args, **kwargs):
            proc = await real_spawn(*args, **kwargs)
            spawned.append(proc)
            return proc

        runner = HookRunner(registry, cwd="/tmp")
        with patch("asyncio.create_subprocess_shell", spy):
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(
                    runner.execute(HookEvent.BEFORE_TOOL, self._create_sample_input()),
                    timeout=0.3,
                )

        assert len(spawned) == 1
        await asyncio.wait_for(spawned[0].wait(), timeout=2)
        assert spawned[0].returncode is not None

    def _hang_until_released(self, tmp_path, *, leave_group):
        """A command whose grandchild holds all three pipes until ``release`` exists.

        The grandchild writes its pid, so a test can wait for it and look it up.
        """
        child = tmp_path / "child.py"
        child.write_text(
            "import os, sys, time\n"
            + ("os.setsid()\n" if leave_group else "")
            + "open('pid.tmp', 'w').write(str(os.getpid()))\n"
            "os.rename('pid.tmp', 'pid')\n"
            "end = time.monotonic() + 60\n"
            "while not os.path.exists('release') and time.monotonic() < end:\n"
            "    time.sleep(0.05)\n"
        )
        return f"{shlex.quote(sys.executable)} child.py; true"

    async def _run_until_grandchild_runs(self, tmp_path, command, *, how, sync=False):
        """End the hook by timeout or cancellation once its grandchild is running.

        ``wait_for`` around ``communicate()`` is replaced, so no clock decides when
        the hook times out. Returns the hook's process, its results and the grandchild pid.
        """
        from praisonaiagents.hooks import runner as module

        spawned = []
        real_spawn, real_wait_for = asyncio.create_subprocess_shell, asyncio.wait_for

        async def spy(*args, **kwargs):
            spawned.append(await real_spawn(*args, **kwargs))
            return spawned[-1]

        async def wait_for(awaitable, timeout):
            if timeout != 1234:
                return await real_wait_for(awaitable, timeout)
            task = asyncio.ensure_future(awaitable)
            while not (tmp_path / "pid").exists():
                await asyncio.sleep(0.02)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise asyncio.TimeoutError if how == "timeout" else asyncio.CancelledError

        registry = HookRegistry()
        registry.register_command(event=HookEvent.BEFORE_TOOL, command=command, timeout=1234)
        runner = HookRunner(registry, cwd=str(tmp_path))
        sample = self._create_sample_input()
        # More than a pipe holds: the grandchild never reads it.
        sample.tool_input = {"content": "x" * 300_000}
        results = None
        with patch.object(module.asyncio, "create_subprocess_shell", spy), \
             patch.object(module.asyncio, "wait_for", wait_for):
            try:
                if sync:
                    results = await asyncio.to_thread(
                        runner.execute_sync, HookEvent.BEFORE_TOOL, sample)
                else:
                    results = await runner.execute(HookEvent.BEFORE_TOOL, sample)
            except asyncio.CancelledError:
                assert how == "cancel"
        return spawned[0], results, int((tmp_path / "pid").read_text())

    @staticmethod
    def _running(pid):
        """Whether ``pid`` still runs. A zombie that init has yet to collect does not."""
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)],
                               capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
    @pytest.mark.parametrize("how, sync", [("timeout", False), ("timeout", True), ("cancel", False)])
    async def test_command_hook_ends_grandchildren(self, tmp_path, how, sync):
        """The whole process group ends with the hook, not only the shell."""
        command = self._hang_until_released(tmp_path, leave_group=False)
        try:
            process, results, grandchild = await self._run_until_grandchild_runs(
                tmp_path, command, how=how, sync=sync)
            assert process.returncode is not None  # collected, so no zombie
            for _ in range(500):  # the signal is sent; its delivery may take a moment
                if not self._running(grandchild):
                    break
                await asyncio.sleep(0.02)
            assert not self._running(grandchild)
        finally:
            (tmp_path / "release").touch()
        if how == "timeout":
            assert "timed out" in results[0].error
            assert HookRunner.is_blocked(results)

    @pytest.mark.asyncio
    @pytest.mark.skipif(os.name == "nt", reason="POSIX process group")
    @pytest.mark.parametrize("sync", [False, True])
    async def test_command_hook_timeout_ignores_held_pipes(self, tmp_path, sync, caplog):
        """A grandchild that left the group keeps the pipes, but not the runner."""
        command = self._hang_until_released(tmp_path, leave_group=True)
        try:
            process, results, grandchild = await self._run_until_grandchild_runs(
                tmp_path, command, how="timeout", sync=sync)
            assert self._running(grandchild)  # so the runner did not wait for it
            assert process.returncode is not None
            assert process.stdin.transport.get_write_buffer_size() == 0  # no pipe waits for a reader
            assert "did not end" not in caplog.text
            assert "timed out" in results[0].error
        finally:
            (tmp_path / "release").touch()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [None, RuntimeError("access denied")])
    async def test_command_hook_timeout_on_windows_ends_the_tree(self, error):
        """Without process groups, the helper of the shell tool ends the tree.

        It may block, so it runs outside the loop's thread, and an error in it
        does not keep the pipes open.
        """
        from praisonaiagents.hooks import runner as module
        from praisonaiagents.tools.shell_tools import ShellTools

        process = MagicMock(pid=4321, returncode=1)
        threads = []

        def end_tree(_):
            threads.append(threading.current_thread())
            if error:
                raise error

        with patch.object(module, "os", MagicMock(wraps=os)) as fake_os, \
             patch.object(ShellTools, "_kill_process_tree", side_effect=end_tree) as kill:
            fake_os.name = "nt"
            fake_os.killpg = MagicMock()  # Windows has none
            await HookRunner._end_command(process)
        kill.assert_called_once_with(process)
        fake_os.killpg.assert_not_called()
        assert threads and threads[0] is not threading.current_thread()
        process._transport.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_command_hook_starts_nothing_for_input_that_is_not_json(self):
        """An input that cannot be sent denies the call before a process exists."""
        registry = HookRegistry()
        registry.register_command(event=HookEvent.BEFORE_TOOL, command="exit 0")
        sample = self._create_sample_input()
        sample.tool_input = {"value": object()}
        with patch("asyncio.create_subprocess_shell") as spawn:
            results = await HookRunner(registry, cwd="/tmp").execute(HookEvent.BEFORE_TOOL, sample)
        spawn.assert_not_called()
        assert HookRunner.is_blocked(results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
