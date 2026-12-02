"""Unit tests for PluginScope temporal/spatial composability and unregister cleanup."""

from __future__ import annotations

import pytest


class TestPluginScope:
    def test_lifo_disposal_idempotence_and_error_resilience(self):
        from praisonaiagents.plugins import PluginScope

        order = []
        scope = PluginScope("root")
        scope.on_dispose(lambda: order.append("first"))

        def boom():
            order.append("boom")
            raise RuntimeError("cleanup error")

        scope.on_dispose(boom)
        scope.on_dispose(lambda: order.append("last"))

        scope.dispose()
        assert order == ["last", "boom", "first"]
        assert scope.disposed is True

        # Idempotent second dispose does nothing.
        scope.dispose()
        assert order == ["last", "boom", "first"]

    @pytest.mark.parametrize("direct", [False, True])
    def test_child_scope_inheritance_and_cascading_dispose(self, direct):
        from praisonaiagents.plugins import PluginScope

        events = []
        root = PluginScope("root")
        root.set("model", "gpt-4o")
        root.set("timeout", 30)
        root.on_dispose(lambda: events.append("root"))

        child = PluginScope("worker-1", parent=root) if direct else root.child("worker-1")
        child.set("timeout", 5)  # shadows parent
        child.on_dispose(lambda: events.append("child"))

        assert child.get("model") == "gpt-4o"
        assert child.get("timeout") == 5
        assert root.get("timeout") == 30

        # Disposing parent disposes child first, then parent.
        root.dispose()
        assert child.disposed is True
        assert events == ["child", "root"]
        assert child.get("model") is None

    def test_scope_subscribe_unsubscribes_from_event_bus(self):
        from praisonaiagents.bus import EventBus
        from praisonaiagents.plugins import PluginScope

        bus = EventBus()
        seen = []
        scope = PluginScope("listener")
        scope.subscribe(bus, lambda ev: seen.append(ev.type))

        assert bus.subscriber_count == 1
        scope.dispose()
        assert bus.subscriber_count == 0


class TestPluginManagerCleanupAndRequires:
    def test_unregister_unwires_hooks_and_disposes_scope(self):
        from praisonaiagents.hooks.registry import HookRegistry
        from praisonaiagents.plugins import Plugin, PluginHook, PluginInfo, PluginManager

        class _HookPlug(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="hook_plug", hooks=[PluginHook.BEFORE_TOOL])

            def before_tool(self, tool_name, args):
                return args

        mgr = PluginManager()
        plug = _HookPlug()
        assert mgr.register(plug) is True

        disposed = []
        mgr.get_scope("hook_plug").on_dispose(lambda: disposed.append(True))

        reg = HookRegistry()
        mgr.wire_into_hook_registry(reg)
        assert len(reg._hooks.get(PluginHook.BEFORE_TOOL, [])) > 0

        assert mgr.unregister("hook_plug") is True
        assert disposed == [True]
        assert len(reg._hooks.get(PluginHook.BEFORE_TOOL, [])) == 0

    def test_disable_and_unregister_cascade_to_requires_dependents(self):
        from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager

        class _Base(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="base_cap")

        class _Mid(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="mid_cap", requires=["base_cap"])

        class _Leaf(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="leaf_cap", requires=["mid_cap"])

        mgr = PluginManager()
        mgr.register(_Base())
        mgr.register(_Mid())
        mgr.register(_Leaf())

        mid_disposed = []
        mgr.get_scope("mid_cap").on_dispose(lambda: mid_disposed.append(True))

        assert mgr.is_enabled("base_cap")
        assert mgr.is_enabled("mid_cap")
        assert mgr.is_enabled("leaf_cap")

        mgr.disable("base_cap")
        assert not mgr.is_enabled("base_cap")
        assert not mgr.is_enabled("mid_cap")
        assert not mgr.is_enabled("leaf_cap")
        assert mid_disposed == [True]

        # Re-enabling base_cap automatically re-activates waiting dependents.
        mgr.enable("base_cap")
        assert mgr.is_enabled("base_cap")
        assert mgr.is_enabled("mid_cap")
        assert mgr.is_enabled("leaf_cap")

    def test_on_init_receives_scope_and_rolls_back_on_failure(self):
        from praisonaiagents.bus import EventBus
        from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager

        bus = EventBus()

        class _GoodPlugin(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="good_scoped")

            def on_init(self, context):
                assert context["manager"] is mgr
                context["scope"].subscribe(bus, lambda ev: None)

        class _FailingPlugin(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="bad_scoped")

            def on_init(self, context):
                context["scope"].subscribe(bus, lambda ev: None)
                raise RuntimeError("boom during init")

        mgr = PluginManager()
        assert mgr.register(_GoodPlugin()) is True
        assert bus.subscriber_count == 1

        # Failing on_init rolls back its EventBus subscription cleanly!
        assert mgr.register(_FailingPlugin()) is False
        assert bus.subscriber_count == 1

        mgr.unregister("good_scoped")
        assert bus.subscriber_count == 0

    def test_out_of_order_registration_activates_when_dependency_arrives(self):
        from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager

        class _Dependent(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="dep_first", requires=["base_later"])

        class _Base(Plugin):
            @property
            def info(self) -> PluginInfo:
                return PluginInfo(name="base_later")

        mgr = PluginManager()
        assert mgr.register(_Dependent()) is True
        assert mgr.is_enabled("dep_first") is False

        assert mgr.register(_Base()) is True
        assert mgr.is_enabled("base_later") is True
        assert mgr.is_enabled("dep_first") is True


def test_required_plugin_scope_starts_and_resumes_with_dependency():
    from praisonaiagents.bus import EventBus
    from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager

    manager = PluginManager()
    bus = EventBus()

    class Consumer(Plugin):
        info = PluginInfo(name="consumer", requires=["provider"])

        def on_init(self, context):
            context["scope"].subscribe(bus, lambda event: None)

    class Provider(Plugin):
        info = PluginInfo(name="provider")

    assert manager.register(Consumer())
    assert not manager.enable("consumer")
    assert bus.subscriber_count == 0
    assert manager.register(Provider())
    assert bus.subscriber_count == 1
    assert manager.disable("provider")
    assert bus.subscriber_count == 0
    assert manager.enable("provider")
    assert bus.subscriber_count == 1
    assert manager.disable("consumer")
    assert manager.disable("provider")
    assert manager.enable("provider")
    assert not manager.is_enabled("consumer")
    assert bus.subscriber_count == 0


def test_failed_init_preserves_replacement_scope():
    from praisonaiagents.bus import EventBus
    from praisonaiagents.plugins import Plugin, PluginInfo, PluginManager

    manager = PluginManager()
    bus = EventBus()

    class Replacement(Plugin):
        info = PluginInfo(name="example")

        def on_init(self, context):
            context["scope"].subscribe(bus, lambda event: None)

    replacement = Replacement()

    class Failing(Plugin):
        info = PluginInfo(name="example")

        def on_init(self, context):
            assert manager.unregister("example")
            assert manager.register(replacement)
            raise RuntimeError("original plugin failed")

    assert not manager.register(Failing())
    assert manager.get_plugin("example") is replacement
    assert manager.is_enabled("example")
    assert bus.subscriber_count == 1
