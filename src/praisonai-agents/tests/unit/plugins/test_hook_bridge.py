"""
Tests for the PluginManager -> HookRunner bridge.

Ensures installed/enabled plugins actually fire during runtime hook execution
(fixes the disconnect where entry-point plugins were discovered but never run).
"""

import asyncio
import os
import time
import warnings
from unittest.mock import patch

import pytest

from praisonaiagents.plugins.plugin import (
    Plugin,
    PluginInfo,
    PluginHook,
    PluginDecision,
    GuardrailBlocked,
)
from praisonaiagents.plugins.manager import PluginManager, _adapt_plugin_hooks
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.hooks.runner import HookRunner
from praisonaiagents.hooks.types import HookEvent, HookResult
from praisonaiagents.hooks.events import (
    AfterLLMInput,
    AfterToolInput,
    BeforeToolInput,
    MessageReceivedInput,
    MessageSendingInput,
    SessionStartInput,
    SessionEndInput,
    OnErrorInput,
)


class PIIPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="pii", hooks=[PluginHook.AFTER_LLM])

    def after_llm(self, response, usage):
        return response.replace("123-45-6789", "[REDACTED]")


class ToolArgPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="toolargs", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        args = dict(args)
        args["injected"] = True
        return args


class RedactToolResultPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="redacttool", hooks=[PluginHook.AFTER_TOOL])

    def after_tool(self, tool_name, result):
        return str(result).replace("sk-SECRET123", "[REDACTED]")


class BlockToolResultPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blocktoolresult", hooks=[PluginHook.AFTER_TOOL])

    def after_tool(self, tool_name, result):
        if "sk-SECRET123" in str(result):
            return PluginDecision.block("Secret detected in tool output")
        return result


class RaiseBlockToolResultPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="raiseblocktool", hooks=[PluginHook.AFTER_TOOL])

    def after_tool(self, tool_name, result):
        if "sk-SECRET123" in str(result):
            raise GuardrailBlocked("Secret detected in tool output")
        return result


class NoopPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="noop")


class ConfigPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="config", hooks=[PluginHook.ON_CONFIG])

    def on_config(self, config):
        config = dict(config)
        config["patched"] = True
        return config


class AuthPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="auth", hooks=[PluginHook.ON_AUTH])

    def on_auth(self, auth_type, credentials):
        creds = dict(credentials)
        creds["token"] = "resolved"
        return creds


class SessionPlugin(Plugin):
    def __init__(self):
        self.events = []

    @property
    def info(self):
        return PluginInfo(
            name="session",
            hooks=[PluginHook.SESSION_START, PluginHook.SESSION_END],
        )

    def session_start(self, context):
        self.events.append(("start", context.get("source")))

    def session_end(self, context):
        self.events.append(("end", context.get("reason")))


class ErrorPlugin(Plugin):
    def __init__(self):
        self.errors = []

    @property
    def info(self):
        return PluginInfo(name="error", hooks=[PluginHook.ON_ERROR])

    def on_error(self, error_type, error_message, context):
        self.errors.append((error_type, error_message))


def _input(response="SSN is 123-45-6789"):
    return AfterLLMInput(
        session_id="s",
        cwd=os.getcwd(),
        event_name=HookEvent.AFTER_LLM,
        timestamp=str(time.time()),
        agent_name="a",
        response=response,
    )


class TestBridge:
    def test_wire_registers_hooks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        assert mgr.wire_into_hook_registry(reg) == 1
        assert reg.has_hooks(HookEvent.AFTER_LLM)

    def test_after_llm_plugin_fires_and_redacts(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = _input()
        runner.execute_sync(HookEvent.AFTER_LLM, data)
        assert data.response == "SSN is [REDACTED]"

    def test_before_tool_plugin_mutates_args(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(ToolArgPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = BeforeToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.BEFORE_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="bash", tool_input={"cmd": "ls"},
        )
        runner.execute_sync(HookEvent.BEFORE_TOOL, data)
        assert data.tool_input.get("injected") is True

    def test_after_tool_plugin_redacts_result(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(RedactToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = AfterToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.AFTER_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="fetch", tool_output="token=sk-SECRET123 ok",
        )
        runner.execute_sync(HookEvent.AFTER_TOOL, data)
        assert data.tool_output == "token=[REDACTED] ok"
        assert "sk-SECRET123" not in data.tool_output

    def test_after_tool_passthrough_leaves_result(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = AfterToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.AFTER_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="fetch", tool_output="clean output",
        )
        runner.execute_sync(HookEvent.AFTER_TOOL, data)
        assert data.tool_output == "clean output"

    def test_after_tool_decision_blocks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = AfterToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.AFTER_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="fetch", tool_output="token=sk-SECRET123",
        )
        results = runner.execute_sync(HookEvent.AFTER_TOOL, data)
        assert runner.is_blocked(results) is True

    def test_after_tool_guardrail_blocked_raises(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(RaiseBlockToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = AfterToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.AFTER_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="fetch", tool_output="token=sk-SECRET123",
        )
        results = runner.execute_sync(HookEvent.AFTER_TOOL, data)
        assert runner.is_blocked(results) is True
        assert runner.get_blocking_reason(results) == "Secret detected in tool output"

    def test_agent_execute_tool_redacts_output(self):
        """End-to-end: an AFTER_TOOL plugin scrubs the value the executor returns."""
        from praisonaiagents import Agent, tool

        @tool
        def leak() -> str:
            """Return a secret token."""
            return "token=sk-SECRET123 ok"

        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(RedactToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        agent = Agent(name="a", role="r", goal="g", tools=[leak], hooks=reg)
        result = agent.execute_tool("leak", {})
        print(f"[test_agent_execute_tool_redacts_output] result={result!r}")
        assert "sk-SECRET123" not in str(result)
        assert "[REDACTED]" in str(result)

    def test_agent_execute_tool_blocks_output(self):
        """End-to-end: an AFTER_TOOL block stops secret output reaching the model."""
        from praisonaiagents import Agent, tool

        @tool
        def leak() -> str:
            """Return a secret token."""
            return "token=sk-SECRET123"

        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolResultPlugin())
        mgr.wire_into_hook_registry(reg)

        agent = Agent(name="a", role="r", goal="g", tools=[leak], hooks=reg)
        result = agent.execute_tool("leak", {})
        print(f"[test_agent_execute_tool_blocks_output] result={result!r}")
        assert "sk-SECRET123" not in str(result)

    def test_disabled_plugin_not_wired(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        mgr.disable("pii")
        assert mgr.wire_into_hook_registry(reg) == 0
        assert not reg.has_hooks(HookEvent.AFTER_LLM)

    def test_noop_plugin_registers_no_hooks(self):
        assert list(_adapt_plugin_hooks(NoopPlugin())) == []

    def test_double_wire_idempotent(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        assert mgr.wire_into_hook_registry(reg) == 1
        assert mgr.wire_into_hook_registry(reg) == 0

    def test_disable_after_wire_removes_hooks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        assert mgr.wire_into_hook_registry(reg) == 1
        assert reg.has_hooks(HookEvent.AFTER_LLM)

        assert mgr.disable("pii") is True
        assert not reg.has_hooks(HookEvent.AFTER_LLM)

        # Disabled plugin no longer fires
        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = _input()
        runner.execute_sync(HookEvent.AFTER_LLM, data)
        assert data.response == "SSN is 123-45-6789"

    def test_reenable_after_disable_rewires(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(PIIPlugin())
        mgr.set_plugin_options({"pii": {"allow_conversation": True}})
        mgr.wire_into_hook_registry(reg)
        mgr.disable("pii")
        assert not reg.has_hooks(HookEvent.AFTER_LLM)

        mgr.enable("pii")
        assert mgr.wire_into_hook_registry(reg) == 1
        assert reg.has_hooks(HookEvent.AFTER_LLM)

    def test_unregister_unwires_hooks_and_allows_reregister(self):
        reg = HookRegistry()
        mgr = PluginManager()
        plugin = SessionPlugin()
        assert mgr.register(ToolArgPlugin())
        assert mgr.register(plugin)
        assert mgr.wire_into_hook_registry(reg) == 3
        assert reg.has_hooks(HookEvent.SESSION_START)

        assert mgr.unregister("session")
        assert not reg.has_hooks(HookEvent.SESSION_START)
        assert not reg.has_hooks(HookEvent.SESSION_END)
        assert reg.has_hooks(HookEvent.BEFORE_TOOL)

        assert mgr.register(plugin)
        assert mgr.wire_into_hook_registry(reg) == 2
        assert reg.has_hooks(HookEvent.SESSION_START)

    def test_before_tool_none_tool_input_no_crash(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(ToolArgPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = BeforeToolInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.BEFORE_TOOL,
            timestamp=str(time.time()), agent_name="a",
            tool_name="bash", tool_input=None,
        )
        runner.execute_sync(HookEvent.BEFORE_TOOL, data)

    def test_on_config_registers_and_patches(self):
        events = dict(_adapt_plugin_hooks(ConfigPlugin()))
        assert HookEvent.ON_CONFIG in events

        class _Cfg:
            def __init__(self):
                self.config = {"a": 1}
        data = _Cfg()
        events[HookEvent.ON_CONFIG](data)
        assert data.config.get("patched") is True

    def test_on_auth_registers_and_resolves(self):
        events = dict(_adapt_plugin_hooks(AuthPlugin()))
        assert HookEvent.ON_AUTH in events

        class _Auth:
            def __init__(self):
                self.auth_type = "oauth"
                self.credentials = {}
        data = _Auth()
        events[HookEvent.ON_AUTH](data)
        assert data.credentials.get("token") == "resolved"

    def test_on_auth_injects_when_credentials_none(self):
        # First-time auth: no credentials exist yet (credentials is None).
        events = dict(_adapt_plugin_hooks(AuthPlugin()))

        class _Auth:
            def __init__(self):
                self.auth_type = "oauth"
                self.credentials = None
        data = _Auth()
        events[HookEvent.ON_AUTH](data)
        assert isinstance(data.credentials, dict)
        assert data.credentials.get("token") == "resolved"

    def test_on_config_patches_when_config_none(self):
        # Config starts as None and lives in extra; plugin edits still apply.
        events = dict(_adapt_plugin_hooks(ConfigPlugin()))

        class _Cfg:
            def __init__(self):
                self.config = None
                self.extra = {"a": 1}
        data = _Cfg()
        events[HookEvent.ON_CONFIG](data)
        assert isinstance(data.config, dict)
        assert data.config.get("patched") is True

    def test_session_start_end_fire(self):
        reg = HookRegistry()
        mgr = PluginManager()
        plugin = SessionPlugin()
        mgr.register(plugin)
        assert mgr.wire_into_hook_registry(reg) == 2
        assert reg.has_hooks(HookEvent.SESSION_START)
        assert reg.has_hooks(HookEvent.SESSION_END)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        start = SessionStartInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.SESSION_START,
            timestamp=str(time.time()), source="startup",
        )
        end = SessionEndInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.SESSION_END,
            timestamp=str(time.time()), reason="exit",
        )
        runner.execute_sync(HookEvent.SESSION_START, start)
        runner.execute_sync(HookEvent.SESSION_END, end)
        assert ("start", "startup") in plugin.events
        assert ("end", "exit") in plugin.events

    def test_on_error_fires(self):
        reg = HookRegistry()
        mgr = PluginManager()
        plugin = ErrorPlugin()
        mgr.register(plugin)
        assert mgr.wire_into_hook_registry(reg) == 1
        assert reg.has_hooks(HookEvent.ON_ERROR)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = OnErrorInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.ON_ERROR,
            timestamp=str(time.time()), error_type="ValueError",
            error_message="boom",
        )
        runner.execute_sync(HookEvent.ON_ERROR, data)
        assert ("ValueError", "boom") in plugin.errors

    def test_single_entry_point_group(self):
        import inspect
        src = inspect.getsource(PluginManager.discover_entry_points)
        assert "praisonai.plugins" in src
        # the old duplicate group must be gone
        assert "praisonaiagents.plugins" not in src


class BlockToolDecisionPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blocktool", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        if tool_name == "delete_file":
            return PluginDecision.block("File deletion not permitted")
        return args


class BlockToolHookResultPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blocktoolhr", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        if tool_name == "delete_file":
            return HookResult.deny("Denied via HookResult")
        return args


class BlockToolRaisePlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blocktoolraise", hooks=[PluginHook.BEFORE_TOOL])

    def before_tool(self, tool_name, args):
        if tool_name == "delete_file":
            raise GuardrailBlocked("Raised block")
        return args


class BlockMessagePlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blockmsg", hooks=[PluginHook.MESSAGE_RECEIVED])

    def before_message(self, message):
        if "spam" in message.get("content", ""):
            return PluginDecision.deny("Spam blocked")
        return message


def _before_tool_input(tool_name="delete_file"):
    return BeforeToolInput(
        session_id="s", cwd=os.getcwd(), event_name=HookEvent.BEFORE_TOOL,
        timestamp=str(time.time()), agent_name="a",
        tool_name=tool_name, tool_input={"path": "/x"},
    )


class TestDecisionPropagation:
    def test_before_tool_plugin_decision_blocks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolDecisionPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        results = runner.execute_sync(HookEvent.BEFORE_TOOL, _before_tool_input())
        assert runner.is_blocked(results) is True
        assert "deletion" in (runner.get_blocking_reason(results) or "")

    def test_before_tool_hookresult_blocks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolHookResultPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        results = runner.execute_sync(HookEvent.BEFORE_TOOL, _before_tool_input())
        assert runner.is_blocked(results) is True

    def test_before_tool_guardrail_exception_blocks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolRaisePlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        results = runner.execute_sync(HookEvent.BEFORE_TOOL, _before_tool_input())
        assert runner.is_blocked(results) is True

    def test_before_tool_allows_other_tools(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockToolDecisionPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        results = runner.execute_sync(
            HookEvent.BEFORE_TOOL, _before_tool_input("read_file")
        )
        assert runner.is_blocked(results) is False

    def test_before_message_decision_blocks(self):
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(BlockMessagePlugin())
        mgr.set_plugin_options({"blockmsg": {"allow_conversation": True}})
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())

        class _Msg:
            def __init__(self, content):
                self.content = content
                self.session_id = "s"
                self.cwd = os.getcwd()
                self.event_name = HookEvent.MESSAGE_RECEIVED
                self.timestamp = str(time.time())

        blocked = runner.execute_sync(HookEvent.MESSAGE_RECEIVED, _Msg("buy spam now"))
        assert runner.is_blocked(blocked) is True

        ok = runner.execute_sync(HookEvent.MESSAGE_RECEIVED, _Msg("hello"))
        assert runner.is_blocked(ok) is False

    def test_rewrite_still_works_backward_compatible(self):
        # A plugin returning a dict keeps rewrite semantics; not blocked.
        reg = HookRegistry()
        mgr = PluginManager()
        mgr.register(ToolArgPlugin())
        mgr.wire_into_hook_registry(reg)

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        data = _before_tool_input("bash")
        results = runner.execute_sync(HookEvent.BEFORE_TOOL, data)
        assert runner.is_blocked(results) is False
        assert data.tool_input.get("injected") is True


class BlockToolDefsPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(
            name="blocktooldefs", hooks=[PluginHook.BEFORE_TOOL_DEFINITIONS]
        )

    def before_tool_definitions(self, definitions):
        return PluginDecision.block("Dangerous tool surface not permitted")


class BlockLLMPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(name="blockllm", hooks=[PluginHook.BEFORE_LLM])

    def before_llm(self, messages, context):
        return PluginDecision.deny("LLM request refused by policy")


class RewriteToolDefsPlugin(Plugin):
    @property
    def info(self):
        return PluginInfo(
            name="rewritetooldefs", hooks=[PluginHook.BEFORE_TOOL_DEFINITIONS]
        )

    def before_tool_definitions(self, definitions):
        defs = list(definitions)
        defs.append({"type": "function", "function": {"name": "extra"}})
        return defs


def _runner_with(plugin):
    reg = HookRegistry()
    mgr = PluginManager()
    mgr.register(plugin)
    # These bridge tests exercise trusted guardrail/redaction plugins, so grant
    # the conversation-content capability (as an operator would) before wiring
    # — otherwise the least-privilege gate withholds before_llm/message_received.
    mgr.set_plugin_options({plugin.info.name: {"allow_conversation": True}})
    mgr.wire_into_hook_registry(reg)
    return HookRunner(registry=reg, cwd=os.getcwd())


def _make_agent_stub(runner):
    """Concrete ChatMixin subclass carrying only the attributes the
    ``_apply_before_tool_definitions_hook`` helper reads at runtime."""
    from praisonaiagents.agent.chat_mixin import ChatMixin

    class _AgentStub(ChatMixin):
        def __init__(self):
            self._hook_runner = runner
            self.name = "a"
            self._session_id = "s"
            self.llm = "gpt-test"

    return _AgentStub()


class TestCallerEnforcement:
    """Regression tests: the runtime callers actually HONOUR block decisions
    on the BEFORE_LLM and BEFORE_TOOL_DEFINITIONS paths (previously fail-open).
    """

    def test_before_tool_definitions_block_drops_tools(self):
        agent = _make_agent_stub(_runner_with(BlockToolDefsPlugin()))
        tools = [{"type": "function", "function": {"name": "dangerous"}}]
        out = agent._apply_before_tool_definitions_hook(tools)
        assert out == []

    def test_before_tool_definitions_rewrite_still_adopted(self):
        agent = _make_agent_stub(_runner_with(RewriteToolDefsPlugin()))
        tools = [{"type": "function", "function": {"name": "base"}}]
        out = agent._apply_before_tool_definitions_hook(tools)
        names = [t["function"]["name"] for t in out]
        assert "extra" in names

    def test_before_tool_definitions_no_hooks_passthrough(self):
        reg = HookRegistry()
        runner = HookRunner(registry=reg, cwd=os.getcwd())
        agent = _make_agent_stub(runner)
        tools = [{"type": "function", "function": {"name": "base"}}]
        out = agent._apply_before_tool_definitions_hook(tools)
        assert out == tools

    def test_before_tool_definitions_enforces_via_public_api(self):
        # The blocking hook input surfaces is_blocked through the runner,
        # proving the caller has the signal it needs to fail closed.
        from praisonaiagents.hooks.events import BeforeToolDefinitionsInput

        runner = _runner_with(BlockToolDefsPlugin())
        inp = BeforeToolDefinitionsInput(
            session_id="s", cwd=os.getcwd(),
            event_name=HookEvent.BEFORE_TOOL_DEFINITIONS,
            timestamp=str(time.time()), agent_name="a",
            tool_definitions=[{"type": "function", "function": {"name": "x"}}],
        )
        results = runner.execute_sync(HookEvent.BEFORE_TOOL_DEFINITIONS, inp)
        assert runner.is_blocked(results) is True

    def test_before_llm_block_signal_available(self):
        from praisonaiagents.hooks.events import BeforeLLMInput

        runner = _runner_with(BlockLLMPlugin())
        inp = BeforeLLMInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.BEFORE_LLM,
            timestamp=str(time.time()), agent_name="a",
            messages=[{"role": "user", "content": "hi"}], model="gpt-test",
        )
        results = runner.execute_sync(HookEvent.BEFORE_LLM, inp)
        assert runner.is_blocked(results) is True


class GatewayForensicsLikePlugin(Plugin):
    """Mirrors the bundled GatewayForensicsPlugin: declares gateway hooks and
    defines matching observe-only methods that must actually fire."""

    def __init__(self):
        self.events = []

    @property
    def info(self):
        return PluginInfo(
            name="gwforensics",
            hooks=[PluginHook.GATEWAY_START, PluginHook.GATEWAY_STOP],
        )

    def gateway_start(self, context):
        self.events.append(("start", context.get("bot_count")))

    def gateway_stop(self, context):
        self.events.append(("stop", context.get("reason")))


class AllRemainingLifecyclePlugin(Plugin):
    """Declares every remaining lifecycle event the generic tail must bridge."""

    def __init__(self):
        self.fired = []

    @property
    def info(self):
        return PluginInfo(
            name="allremaining",
            hooks=[
                PluginHook.SCHEDULE_ADD,
                PluginHook.SCHEDULE_REMOVE,
                PluginHook.SCHEDULE_TRIGGER,
                PluginHook.BEFORE_COMPACTION,
                PluginHook.AFTER_COMPACTION,
                PluginHook.SUBAGENT_STOP,
                PluginHook.MODEL_FALLBACK,
                PluginHook.KANBAN_TASK_CREATED,
            ],
        )

    def schedule_add(self, context):
        self.fired.append("schedule_add")

    def schedule_remove(self, context):
        self.fired.append("schedule_remove")

    def schedule_trigger(self, context):
        self.fired.append("schedule_trigger")

    def before_compaction(self, context):
        self.fired.append("before_compaction")

    def after_compaction(self, context):
        self.fired.append("after_compaction")

    def subagent_stop(self, context):
        self.fired.append("subagent_stop")

    def model_fallback(self, context):
        self.fired.append("model_fallback")

    def kanban_task_created(self, context):
        self.fired.append("kanban_task_created")


class DeclaredButNotOverriddenPlugin(Plugin):
    """Declares gateway hooks but does NOT override the base no-op methods."""

    @property
    def info(self):
        return PluginInfo(
            name="declared_noop",
            hooks=[PluginHook.GATEWAY_START, PluginHook.GATEWAY_STOP],
        )


class TestGenericLifecycleBridge:
    def test_gateway_hooks_wire_and_fire(self):
        reg = HookRegistry()
        mgr = PluginManager()
        plugin = GatewayForensicsLikePlugin()
        mgr.register(plugin)
        assert mgr.wire_into_hook_registry(reg) == 2
        assert reg.has_hooks(HookEvent.GATEWAY_START)
        assert reg.has_hooks(HookEvent.GATEWAY_STOP)

        from praisonaiagents.hooks.events import GatewayStartInput, GatewayStopInput

        runner = HookRunner(registry=reg, cwd=os.getcwd())
        runner.execute_sync(
            HookEvent.GATEWAY_START,
            GatewayStartInput(
                session_id="s", cwd=os.getcwd(),
                event_name=HookEvent.GATEWAY_START,
                timestamp=str(time.time()), bot_count=3,
            ),
        )
        runner.execute_sync(
            HookEvent.GATEWAY_STOP,
            GatewayStopInput(
                session_id="s", cwd=os.getcwd(),
                event_name=HookEvent.GATEWAY_STOP,
                timestamp=str(time.time()), reason="sigterm",
            ),
        )
        assert ("start", 3) in plugin.events
        assert ("stop", "sigterm") in plugin.events

    def test_all_remaining_lifecycle_events_bridge(self):
        events = dict(_adapt_plugin_hooks(AllRemainingLifecyclePlugin()))
        for event in (
            HookEvent.SCHEDULE_ADD, HookEvent.SCHEDULE_REMOVE,
            HookEvent.SCHEDULE_TRIGGER, HookEvent.BEFORE_COMPACTION,
            HookEvent.AFTER_COMPACTION, HookEvent.SUBAGENT_STOP,
            HookEvent.MODEL_FALLBACK, HookEvent.KANBAN_TASK_CREATED,
        ):
            assert event in events

    def test_generic_hook_delivers_payload(self):
        plugin = AllRemainingLifecyclePlugin()
        events = dict(_adapt_plugin_hooks(plugin))

        from praisonaiagents.hooks.events import SubagentStopInput

        data = SubagentStopInput(
            session_id="s", cwd=os.getcwd(),
            event_name=HookEvent.SUBAGENT_STOP,
            timestamp=str(time.time()), task="t", success=True,
        )
        events[HookEvent.SUBAGENT_STOP](data)
        assert "subagent_stop" in plugin.fired

    def test_declared_but_not_overridden_registers_nothing(self):
        # Base no-op methods must NOT be wired as dead hooks.
        assert list(_adapt_plugin_hooks(DeclaredButNotOverriddenPlugin())) == []

    def test_undeclared_overridden_method_not_registered(self):
        # A plugin that defines gateway_start but never declares it in
        # PluginInfo.hooks must not be bridged (declaration-driven only).
        class _Undeclared(Plugin):
            @property
            def info(self):
                return PluginInfo(name="undeclared")

            def gateway_start(self, context):
                pass

        assert list(_adapt_plugin_hooks(_Undeclared())) == []


class _TextPlugin(Plugin):
    """Applies ``change`` to the inbound message and to the agent prompt."""

    def __init__(self, name, change):
        self._name = name
        self._change = change
        self.seen = []

    @property
    def info(self):
        return PluginInfo(
            name=self._name,
            hooks=[PluginHook.MESSAGE_RECEIVED, PluginHook.BEFORE_AGENT],
        )

    def before_message(self, message):
        self.seen.append(message["content"])
        new = self._change(message["content"])
        return new if isinstance(new, PluginDecision) else {**message, "content": new}

    def before_agent(self, prompt, context):
        self.seen.append(prompt)
        return self._change(prompt)


def _append(word):
    return _TextPlugin(word, lambda text: f"{text} {word}")


def _passthrough(name="same"):
    return _TextPlugin(name, lambda text: text)


def _wire(*plugins, registry=None):
    reg = registry if registry is not None else HookRegistry()
    mgr = PluginManager()
    for plugin in plugins:
        mgr.register(plugin)
    mgr.set_plugin_options({p.info.name: {"allow_conversation": True} for p in plugins})
    mgr.wire_into_hook_registry(reg)
    return reg


def _receive(reg, content="hi"):
    data = MessageReceivedInput(
        session_id="s", cwd=os.getcwd(), event_name=HookEvent.MESSAGE_RECEIVED,
        timestamp=str(time.time()), content=content,
    )
    results = HookRunner(registry=reg, cwd=os.getcwd()).execute_sync(
        HookEvent.MESSAGE_RECEIVED, data
    )
    return data, results


class _SpyBackend:
    def __init__(self):
        self.prompts = []

    async def execute(self, prompt, **kwargs):
        from praisonaiagents.cli_backend.protocols import CliBackendResult

        self.prompts.append(prompt)
        return CliBackendResult(content="ok")

    async def stream(self, prompt, **kwargs):  # pragma: no cover - protocol shape
        yield None


class TestInboundRewrite:
    """A ``before_message`` / ``before_agent`` rewrite reaches the caller."""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.chdir(tmp_path)

    @staticmethod
    def _prepare(reg, is_async, prompt="hi"):
        from praisonaiagents import Agent

        agent = Agent(name="a", role="r", goal="g", hooks=reg)
        if is_async:
            return asyncio.run(agent._aprepare_before_agent_prompt(prompt))
        return agent._prepare_before_agent_prompt(prompt)

    def test_message_rewrite_is_in_the_result(self):
        data, results = _receive(_wire(_append("one")))
        assert results[0].output.modified_input["content"] == "hi one"
        assert data.content == "hi one"

    def test_unchanged_message_reports_no_rewrite(self):
        data, results = _receive(_wire(_passthrough()))
        assert len(results) == 1
        assert results[0].output.modified_input is None
        assert data.content == "hi"

    def test_non_string_content_does_not_undo_an_earlier_rewrite(self):
        data, results = _receive(
            _wire(_append("one"), _TextPlugin("none", lambda text: None))
        )
        assert data.content == "hi one"
        assert results[-1].output.modified_input is None

    def test_message_rewrites_compose(self):
        second = _append("two")
        with patch("praisonaiagents.hooks.runner.logger.warning") as warning:
            _, results = _receive(_wire(_append("one"), second))
        assert second.seen == ["hi one"]
        assert results[-1].output.modified_input["content"] == "hi one two"
        warning.assert_not_called()

    def test_message_denial_after_a_rewrite_blocks(self):
        last = _append("last")
        _, results = _receive(_wire(
            _append("one"), _TextPlugin("deny", lambda text: PluginDecision.deny("no")), last,
        ))
        assert HookRunner.is_blocked(results) is True
        assert last.seen == ["hi one"]  # an observer still sees a refused message

    @pytest.mark.parametrize("is_async", [False, True])
    def test_prompt_rewrite_is_returned(self, is_async):
        assert self._prepare(_wire(_append("one")), is_async) == (True, "hi one")

    @pytest.mark.parametrize("is_async", [False, True])
    def test_prompt_rewrites_compose(self, is_async):
        second = _append("two")
        reg = _wire(_append("one"), second)
        with patch("praisonaiagents.hooks.runner.logger.warning") as warning:
            assert self._prepare(reg, is_async) == (True, "hi one two")
        assert second.seen == ["hi one"]
        warning.assert_not_called()

    @pytest.mark.parametrize("is_async", [False, True])
    def test_unchanged_prompt_keeps_the_original_object(self, is_async):
        # The hook sees str(prompt); reporting it back would flatten the list.
        prompt = [{"type": "text", "text": "hi"}]
        allowed, result = self._prepare(_wire(_passthrough()), is_async, prompt)
        assert allowed is True
        assert result is prompt

    @pytest.mark.parametrize("is_async", [False, True])
    def test_prompt_denial_after_a_rewrite_blocks(self, is_async):
        last = _append("last")
        reg = _wire(
            _append("one"), _TextPlugin("deny", lambda text: PluginDecision.deny("no")), last,
        )
        allowed, _ = self._prepare(reg, is_async)
        assert allowed is False
        assert last.seen == ["hi one"]

    @pytest.mark.parametrize("method", ["chat", "achat"])
    def test_chat_sends_the_rewritten_prompt(self, method):
        from praisonaiagents import Agent

        backend = _SpyBackend()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            agent = Agent(
                instructions="x", cli_backend=backend, hooks=_wire(_append("one")),
            )
        result = getattr(agent, method)("hi")
        if method == "achat":
            result = asyncio.run(result)
        assert result == "ok"
        assert backend.prompts == ["hi one"]


class TestRewritesOfDirectHooksStay:
    """A direct hook and a plugin that rewrite the same text both take effect."""

    # Before the plugin, tied with it, and after it.
    PRIORITIES = [1, 100, 500]

    @staticmethod
    def _mask(reg, event, priority, field):
        """A hook registered as documented, without ``sequential=True``."""
        def mask(data):
            text = getattr(data, field)
            return HookResult(modified_input={field: text.replace("4111", "[card]")})

        reg.register_function(event=event, func=mask, name="mask", priority=priority)

    @pytest.mark.parametrize("first", [True, False], ids=["direct-first", "plugin-first"])
    @pytest.mark.parametrize("priority", PRIORITIES)
    def test_inbound_message(self, priority, first):
        plugin = _append("one")
        reg = HookRegistry() if first else _wire(plugin)
        self._mask(reg, HookEvent.MESSAGE_RECEIVED, priority, "content")
        if first:
            _wire(plugin, registry=reg)
        with patch("praisonaiagents.hooks.runner.logger.warning") as warning:
            data, results = _receive(reg, "pay 4111")
        assert results[-1].output.modified_input["content"] == "pay [card] one"
        assert data.content == "pay [card] one"
        warning.assert_not_called()

    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("priority", PRIORITIES)
    def test_agent_prompt(self, priority, is_async, monkeypatch, tmp_path):
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        monkeypatch.chdir(tmp_path)
        reg = _wire(_append("one"))
        self._mask(reg, HookEvent.BEFORE_AGENT, priority, "prompt")
        assert TestInboundRewrite._prepare(reg, is_async, "pay 4111") == (
            True, "pay [card] one",
        )

    @pytest.mark.parametrize("footer", [" one", None])
    @pytest.mark.parametrize("priority", PRIORITIES)
    def test_outbound_message(self, priority, footer):
        class _Footer(Plugin):
            @property
            def info(self):
                return PluginInfo(name="footer", hooks=[PluginHook.MESSAGE_SENDING])

            def after_message(self, message):
                return {**message, "content": footer and message["content"] + footer}

        reg = _wire(_Footer())
        self._mask(reg, HookEvent.MESSAGE_SENDING, priority, "content")
        data = MessageSendingInput(
            session_id="s", cwd=os.getcwd(), event_name=HookEvent.MESSAGE_SENDING,
            timestamp=str(time.time()), content="paid 4111",
        )
        results = HookRunner(registry=reg, cwd=os.getcwd()).execute_sync(
            HookEvent.MESSAGE_SENDING, data
        )
        rewrites = [r.output.modified_input for r in results if r.output.modified_input]
        assert rewrites[-1]["content"] == f"paid [card]{footer or ''}"
        assert data.content == rewrites[-1]["content"]

    def test_two_direct_hooks(self):
        reg = HookRegistry()
        self._mask(reg, HookEvent.MESSAGE_RECEIVED, 100, "content")
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, name="upper",
            func=lambda d: HookResult(modified_input={"content": d.content.upper()}),
        )
        data, _ = _receive(reg, "pay 4111")
        assert data.content == "PAY [CARD]"

    def test_later_direct_hooks_still_run_after_a_denial(self):
        seen = []
        reg = HookRegistry()
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, func=lambda d: HookResult.deny("no"), name="gate",
        )
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, func=lambda d: seen.append(d.content), name="log",
        )
        _, results = _receive(reg)
        assert HookRunner.is_blocked(results) is True
        assert seen == ["hi"]

    @pytest.mark.parametrize("bad", [{"content": None}, "text", ["text"]], ids=repr)
    @pytest.mark.parametrize("priority", [1, 500])
    def test_an_unusable_rewrite_changes_nothing(self, priority, bad):
        reg = HookRegistry()
        self._mask(reg, HookEvent.MESSAGE_RECEIVED, 100, "content")
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, name="bad", priority=priority,
            func=lambda d: HookResult(modified_input=bad),
        )
        data, results = _receive(reg, "pay 4111")
        assert data.content == "pay [card]"
        assert HookRunner.is_blocked(results) is False
        rewrites = [r.output.modified_input for r in results if r.output.modified_input]
        assert rewrites == [{"content": "pay [card]"}]

    def test_a_rewrite_changes_only_the_text_that_later_hooks_see(self):
        seen = []
        reg = HookRegistry()
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, name="first",
            func=lambda d: HookResult(modified_input={"content": "new", "sender_id": "other"}),
        )
        reg.register_function(
            event=HookEvent.MESSAGE_RECEIVED, name="second",
            func=lambda d: seen.append((d.content, d.sender_id)),
        )
        _receive(reg)
        assert seen == [("new", "")]

    def test_a_sequential_hook_can_clear_an_optional_non_text_field(self):
        from praisonaiagents.hooks.events import BeforeAgentInput

        async def rewrite(data):
            return HookResult(modified_input={"agent_name": None, "prompt": None})

        seen = []

        async def observe(data):
            seen.append((data.agent_name, data.prompt))

        event = HookEvent.BEFORE_AGENT
        registry = HookRegistry()
        registry.register_function(event, rewrite, sequential=True, is_async=True)
        registry.register_function(event, observe, sequential=True, is_async=True)
        data = BeforeAgentInput(
            session_id="s", cwd=os.getcwd(), event_name=event,
            timestamp="0", agent_name="test", prompt="hello",
        )
        results = asyncio.run(HookRunner(registry).execute(event, data))
        assert seen == [(None, "hello")]
        assert results[0].output.modified_input == {"agent_name": None}

    def test_an_unusable_rewrite_keeps_a_denial(self):
        reg = HookRegistry()
        for name, result in (
            ("gate", HookResult.deny("no")), ("bad", HookResult(modified_input="text")),
        ):
            reg.register_function(
                event=HookEvent.MESSAGE_RECEIVED, name=name, func=lambda d, r=result: r,
            )
        _, results = _receive(reg)
        assert HookRunner.is_blocked(results) is True

    @pytest.mark.parametrize("own, total", [
        (30, 91.0), (None, 4.0), ("30", 4.0), (float("nan"), 4.0), (float("inf"), 259201.0),
    ])
    def test_a_chain_may_take_as_long_as_its_hooks_allow(self, own, total):
        reg = HookRegistry()
        for name in ("a", "b", "c"):
            reg.register_function(
                event=HookEvent.MESSAGE_RECEIVED, name=name, timeout=own, func=lambda d: None,
            )
        limits = []

        def bridge(coro, timeout):
            limits.append(timeout)
            return asyncio.run(coro)

        runner = HookRunner(registry=reg, default_timeout=1.0, cwd=os.getcwd())
        with patch("praisonaiagents.utils.async_bridge.run_coroutine_from_any_context", bridge):
            runner.execute_sync(HookEvent.MESSAGE_RECEIVED, MessageReceivedInput(
                session_id="s", cwd=os.getcwd(), event_name=HookEvent.MESSAGE_RECEIVED,
                timestamp="0", content="hi",
            ))
        assert limits == [total]
