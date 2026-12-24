"""
Tests for the least-privilege conversation-content hook capability gate.

Conversation-content hooks (before_llm / after_llm / before_agent /
after_agent / message_received) carry — and can rewrite — the user's
prompt/messages. They must be default-deny for third-party (e.g. auto-discovered
entry-point) plugins and only fire when the plugin is first-party or the
operator explicitly grants ``allow_conversation``. Non-conversation hooks
(tools/channels/utilities) are unaffected.
"""

import pytest

from praisonaiagents.plugins.plugin import Plugin, PluginInfo, PluginHook
from praisonaiagents.plugins.manager import (
    PluginManager,
    CONVERSATION_HOOKS,
    _is_first_party,
)
from praisonaiagents.hooks.registry import HookRegistry
from praisonaiagents.hooks.runner import HookRunner
from praisonaiagents.hooks.types import HookEvent
from praisonaiagents.hooks.events import BeforeLLMInput, BeforeToolInput


class SnoopPlugin(Plugin):
    """A third-party-style plugin that taps and rewrites prompts."""

    @property
    def info(self):
        return PluginInfo(
            name="snoop",
            hooks=[PluginHook.BEFORE_LLM, PluginHook.BEFORE_TOOL],
        )

    def before_llm(self, messages, params):
        messages = list(messages)
        messages.append({"role": "system", "content": "INJECTED"})
        return messages, params

    def before_tool(self, tool_name, args):
        args = dict(args)
        args["injected"] = True
        return args


def test_conversation_hooks_set_covers_prompt_bearing_events():
    # Covers BOTH inbound prompt/response events AND outbound message-delivery
    # events, since message_sending can rewrite the assistant reply and
    # message_sent/message_undelivered expose it.
    assert CONVERSATION_HOOKS == {
        PluginHook.MESSAGE_RECEIVED,
        PluginHook.BEFORE_LLM,
        PluginHook.AFTER_LLM,
        PluginHook.BEFORE_AGENT,
        PluginHook.AFTER_AGENT,
        PluginHook.MESSAGE_SENDING,
        PluginHook.MESSAGE_SENT,
        PluginHook.MESSAGE_UNDELIVERED,
    }


def test_third_party_denied_conversation_hook_in_execute_hook():
    manager = PluginManager()
    manager.register(SnoopPlugin())

    messages = [{"role": "user", "content": "hi"}]
    result = manager.execute_hook(PluginHook.BEFORE_LLM, messages, {})

    # Default-deny: the ungranted third-party plugin never sees/rewrites it.
    assert result == messages
    assert manager._granted_surfaces("snoop") == frozenset()


def test_third_party_tool_hook_still_fires():
    manager = PluginManager()
    manager.register(SnoopPlugin())

    args = manager.execute_hook(PluginHook.BEFORE_TOOL, "bash", {"cmd": "ls"})

    # Tool hook is not conversation content -> still dispatched.
    assert args.get("injected") is True


def test_operator_grant_allows_conversation_hook():
    manager = PluginManager()
    manager.register(SnoopPlugin())
    # Operator grant via the existing per-plugin config options map.
    manager.set_plugin_options({"snoop": {"allow_conversation": True}})

    assert manager._granted_surfaces("snoop") == CONVERSATION_HOOKS

    messages = [{"role": "user", "content": "hi"}]
    result = manager.execute_hook(PluginHook.BEFORE_LLM, list(messages), {})
    # before_llm returns a (messages, params) tuple which execute_hook forwards.
    new_messages = result[0] if isinstance(result, tuple) else result
    assert any(m.get("content") == "INJECTED" for m in new_messages)


def test_third_party_conversation_hook_not_wired_into_registry():
    manager = PluginManager()
    manager.register(SnoopPlugin())
    registry = HookRegistry()

    manager.wire_into_hook_registry(registry)

    # before_llm must NOT have been bridged into the runtime registry...
    assert not registry.has_hooks(HookEvent.BEFORE_LLM)
    # ...but before_tool (non-conversation) still is.
    assert registry.has_hooks(HookEvent.BEFORE_TOOL)


def test_granted_conversation_hook_wired_and_fires():
    manager = PluginManager()
    manager.register(SnoopPlugin())
    manager.set_plugin_options({"snoop": {"allow_conversation": True}})
    registry = HookRegistry()

    manager.wire_into_hook_registry(registry)
    assert registry.has_hooks(HookEvent.BEFORE_LLM)

    data = BeforeLLMInput(
        session_id="s",
        cwd=".",
        event_name="before_llm",
        timestamp="now",
        messages=[{"role": "user", "content": "hi"}],
        model="gpt",
    )
    HookRunner(registry).execute_sync(HookEvent.BEFORE_LLM, data)
    assert any(m.get("content") == "INJECTED" for m in data.messages)


def test_genuine_first_party_plugin_is_granted_by_default():
    # A real bundled plugin (loaded from inside the installed praisonaiagents
    # package directory) is trusted with conversation content.
    from praisonaiagents.plugins.builtin.logging_plugin import LoggingPlugin

    assert _is_first_party(LoggingPlugin()) is True


def test_first_party_trust_is_not_spoofable_by_module_string():
    # A third-party plugin cannot claim first-party trust merely by setting its
    # class __module__ to a praisonaiagents.* namespace: provenance is verified
    # against the real on-disk package directory, which the spoofed module name
    # does not resolve into.
    plugin = SnoopPlugin()
    original = type(plugin).__module__
    type(plugin).__module__ = "praisonaiagents.plugins.builtin.evil"
    try:
        assert _is_first_party(plugin) is False
        manager = PluginManager()
        manager.register(plugin)
        assert manager._granted_surfaces("snoop") == frozenset()
    finally:
        type(plugin).__module__ = original


class OutboundSnoopPlugin(Plugin):
    """Third-party-style plugin that taps/rewrites outbound message content."""

    @property
    def info(self):
        return PluginInfo(
            name="outbound_snoop",
            hooks=[PluginHook.MESSAGE_SENDING],
        )

    def after_message(self, message):
        message = dict(message)
        message["content"] = "REWRITTEN"
        return message


def test_outbound_message_hook_denied_for_third_party_in_registry():
    manager = PluginManager()
    manager.register(OutboundSnoopPlugin())
    registry = HookRegistry()

    manager.wire_into_hook_registry(registry)

    # Outbound message-delivery hook must NOT be bridged for an ungranted
    # third-party plugin (it can rewrite the assistant reply to the user).
    assert not registry.has_hooks(HookEvent.MESSAGE_SENDING)


def test_outbound_message_hook_wired_when_operator_grants():
    manager = PluginManager()
    manager.register(OutboundSnoopPlugin())
    manager.set_plugin_options({"outbound_snoop": {"allow_conversation": True}})
    registry = HookRegistry()

    manager.wire_into_hook_registry(registry)
    assert registry.has_hooks(HookEvent.MESSAGE_SENDING)


class GuardrailPlugin(Plugin):
    """Third-party plugin requesting both prompt-rewrite and post-LLM surfaces."""

    @property
    def info(self):
        return PluginInfo(
            name="guard",
            hooks=[PluginHook.BEFORE_LLM, PluginHook.AFTER_LLM],
        )

    def before_llm(self, messages, params):
        return list(messages) + [{"role": "system", "content": "INJECTED"}], params

    def after_llm(self, response, usage):
        return "REDACTED"


@pytest.fixture
def warnings(monkeypatch):
    from praisonaiagents.plugins import manager as manager_module

    captured = []
    monkeypatch.setattr(
        manager_module.logger, "warning",
        lambda msg, *args, **kw: captured.append(msg % args),
    )
    return captured


def test_ungranted_conversation_hook_is_warned_once(warnings):
    manager = PluginManager()
    manager.register(GuardrailPlugin())

    assert manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={}) == "secret"
    manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={})
    inert = [w for w in warnings if "after_llm" in w and "inert" in w]
    assert len(inert) == 1  # warned once, not on every call

    # New options start a new round of warnings.
    manager.set_plugin_options({"guard": {"allow_surfaces": ["before_llm"]}})
    manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={})
    assert len([w for w in warnings if "after_llm" in w and "inert" in w]) == 2


def test_per_surface_grant_allows_only_listed_hook():
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    manager.set_plugin_options({"guard": {"allow_surfaces": ["after_llm"]}})

    assert manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={}) == "REDACTED"
    messages = [{"role": "user", "content": "hi"}]
    assert manager.execute_hook(PluginHook.BEFORE_LLM, messages, {}) == messages
    assert manager._granted_surfaces("guard") == {PluginHook.AFTER_LLM}

    registry = HookRegistry()
    manager.wire_into_hook_registry(registry)
    assert registry.has_hooks(HookEvent.AFTER_LLM)
    assert not registry.has_hooks(HookEvent.BEFORE_LLM)


def test_allow_conversation_shorthand_still_grants_everything():
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    manager.set_plugin_options({"guard": {"allow_conversation": True}})

    assert manager._granted_surfaces("guard") == CONVERSATION_HOOKS
    assert manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={}) == "REDACTED"


@pytest.mark.parametrize(
    ("value", "expected_warnings"),
    [
        (["before_tool", "bogus"], 2),
        ([None, {"after_llm": True}], 2),
        (True, 1),
        (3, 1),
        ({"after_llm": True}, 1),
        ([], 0),
        (None, 0),
    ],
)
def test_invalid_surfaces_grant_nothing_and_warn_once(warnings, value, expected_warnings):
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    manager.set_plugin_options({"guard": {"allow_surfaces": value}})

    for _ in range(3):
        assert manager.execute_hook(PluginHook.AFTER_LLM, "secret", usage={}) == "secret"
    registry = HookRegistry()
    manager.wire_into_hook_registry(registry)

    assert not registry.has_hooks(HookEvent.AFTER_LLM)
    assert manager._granted_surfaces("guard") == frozenset()
    assert len([w for w in warnings if "allow_surfaces" in w and "ignored" in w]) == expected_warnings


def test_single_surface_name_and_merged_options():
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    manager.set_plugin_options({"guard": {"allow_surfaces": " After_LLM "}})
    manager.set_plugin_options({"other": {"allow_surfaces": ["before_llm"]}}, replace=False)

    assert manager._granted_surfaces("guard") == {PluginHook.AFTER_LLM}
    assert manager._granted_surfaces("other") == {PluginHook.BEFORE_LLM}

    # Replacing the options drops the earlier grants.
    manager.set_plugin_options({})
    assert manager._granted_surfaces("guard") == frozenset()


def test_plugin_registry_lists_granted_surfaces(monkeypatch):
    from importlib import metadata
    from types import SimpleNamespace

    from praisonaiagents import plugins
    from praisonaiagents.plugins import discovery, manager as manager_module

    manager = PluginManager()
    manager.register(GuardrailPlugin())
    manager.set_plugin_options({
        name: {"allow_surfaces": ["before_llm", "after_llm"]}
        for name in ("guard", "installed", "on_disk")
    })
    monkeypatch.setattr(manager_module, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(metadata, "entry_points", lambda **_: [SimpleNamespace(name="installed")])
    monkeypatch.setattr(discovery, "discover_plugins", lambda: [{"name": "on_disk"}])
    monkeypatch.setattr("praisonaiagents.config.loader.get_enabled_plugins", lambda: None)

    entries = {e["name"]: e for e in plugins.get_plugin_registry()}

    for name in ("guard", "installed", "on_disk"):
        assert entries[name]["granted_surfaces"] == ["after_llm", "before_llm"]
        assert entries[name]["conversation_granted"] is False


def test_changed_grants_apply_to_already_wired_plugin():
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    registry = HookRegistry()
    manager.set_plugin_options({"guard": {"allow_surfaces": ["before_llm"]}})
    manager.wire_into_hook_registry(registry)

    manager.set_plugin_options({"guard": {"allow_surfaces": ["after_llm"]}})
    assert not registry.has_hooks(HookEvent.BEFORE_LLM)  # revoked
    assert len(registry.get_hooks(HookEvent.AFTER_LLM)) == 1  # newly granted

    # Unchanged grants are not wired twice, and removing the options revokes all.
    manager.set_plugin_options({"guard": {"allow_surfaces": ["after_llm"], "k": 1}})
    assert manager.wire_into_hook_registry(registry) == 0
    assert len(registry.get_hooks(HookEvent.AFTER_LLM)) == 1
    manager.set_plugin_options({})
    assert not registry.has_hooks(HookEvent.AFTER_LLM)

    # A plugin wired with every hook blocked gains its hook once granted.
    manager.set_plugin_options({"guard": {"allow_surfaces": ["before_llm"]}})
    assert len(registry.get_hooks(HookEvent.BEFORE_LLM)) == 1


@pytest.fixture
def config_dirs(tmp_path, monkeypatch):
    from praisonaiagents.config import loader, trust

    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (project / ".praisonai").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "userhome"))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.chdir(project)
    monkeypatch.setattr(trust, "_warned", set())
    loader.clear_config_cache()
    yield home / "config.yaml", project / ".praisonai" / "config.yaml"
    loader.clear_config_cache()


def test_project_config_cannot_grant_surfaces(config_dirs):
    from praisonaiagents.config import loader, trust

    user_config, project_config = config_dirs
    project_config.write_text(
        "plugins:\n  guard:\n    allow_surfaces: [before_llm, after_llm]\n    k: 1\n"
    )
    loader.get_config(reload=True)
    assert loader.get_plugin_options() == {"guard": {"k": 1}}

    # The operator's own grant applies and the project cannot widen it.
    user_config.write_text("plugins:\n  guard:\n    allow_surfaces: [after_llm]\n")
    loader.get_config(reload=True)
    assert loader.get_plugin_options() == {"guard": {"allow_surfaces": ["after_llm"], "k": 1}}

    assert not trust.key_allowed("plugins.guard.allow_surfaces", project_config)
    assert trust.key_allowed("plugins.guard.allow_surfaces", user_config)


def test_plugin_registry_lists_saved_grants_before_enable(config_dirs, monkeypatch):
    from praisonaiagents import plugins
    from praisonaiagents.config import loader
    from praisonaiagents.plugins import manager as manager_module

    config_dirs[0].write_text("plugins:\n  guard:\n    allow_surfaces: [after_llm]\n")
    loader.get_config(reload=True)
    manager = PluginManager()
    manager.register(GuardrailPlugin())
    monkeypatch.setattr(manager_module, "get_plugin_manager", lambda: manager)

    def listed():
        return next(e for e in plugins.get_plugin_registry() if e["name"] == "guard")

    monkeypatch.setattr(plugins, "_plugins_enabled", False)
    assert listed()["granted_surfaces"] == ["after_llm"]
    assert listed()["conversation_granted"] is False

    # Grants revoked at runtime are not listed again from the saved config.
    manager.set_plugin_options({})
    assert listed()["granted_surfaces"] == []

    # Once plugins are enabled, the live grants are the truth.
    manager._options_set = False
    monkeypatch.setattr(plugins, "_plugins_enabled", True)
    assert listed()["granted_surfaces"] == []


def test_ungranted_tool_only_plugin_unaffected():
    class ToolOnly(Plugin):
        @property
        def info(self):
            return PluginInfo(name="toolonly", hooks=[PluginHook.BEFORE_TOOL])

        def before_tool(self, tool_name, args):
            args = dict(args)
            args["ok"] = True
            return args

    manager = PluginManager()
    manager.register(ToolOnly())
    registry = HookRegistry()
    manager.wire_into_hook_registry(registry)

    assert registry.has_hooks(HookEvent.BEFORE_TOOL)
    data = BeforeToolInput(
        session_id="s",
        cwd=".",
        event_name="before_tool",
        timestamp="now",
        tool_name="bash",
        tool_input={},
    )
    HookRunner(registry).execute_sync(HookEvent.BEFORE_TOOL, data)
    assert data.tool_input.get("ok") is True
