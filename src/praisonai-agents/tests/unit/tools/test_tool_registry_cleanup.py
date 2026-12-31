"""FLOW-21: a core test forgets the tools it registered in the global ToolRegistry.

``@tool``, ``register_tool()``, and ``get_registry().register()`` mutate the
process-global ``ToolRegistry``. Without restoring it after each test, tools,
``clear()`` calls, and availability tuning leak into later tests on the same
worker.
"""

import sys

from praisonaiagents.tools import get_registry, register_tool, tool
from praisonaiagents.tools.registry import ToolRegistry
from tests.conftest import _restore_tool_registry, _snapshot_tool_registry


def test_registered_tools_first_sees_none_from_second():
    registry = get_registry()
    assert "_flow21_second_decorated" not in registry.list_tools()

    @tool
    def _flow21_first_decorated(x: str) -> str:
        """Decorated test tool."""
        return x

    def _flow21_first_helper(x: str) -> str:
        """Helper-registered test tool."""
        return x

    def _flow21_first_direct(x: str) -> str:
        """Directly registered test tool."""
        return x

    register_tool(_flow21_first_helper)
    registry.register(_flow21_first_direct)

    registered = set(registry.list_tools())
    assert {
        "_flow21_first_decorated",
        "_flow21_first_helper",
        "_flow21_first_direct",
    } <= registered


def test_registered_tools_second_sees_none_from_first():
    registry = get_registry()
    leaked = set(registry.list_tools()) & {
        "_flow21_first_decorated",
        "_flow21_first_helper",
        "_flow21_first_direct",
    }
    assert leaked == set(), f"Leaked tools from earlier test: {sorted(leaked)}"

    @tool
    def _flow21_second_decorated(x: str) -> str:
        """Second decorated test tool."""
        return x

    assert "_flow21_second_decorated" in registry.list_tools()


def test_restore_undoes_clear_overwrite_and_tuning():
    import praisonaiagents.tools.registry as reg_mod

    def baseline(x: str) -> str:
        return f"baseline:{x}"

    def replacement(x: str) -> str:
        return f"replacement:{x}"

    def leaked(x: str) -> str:
        return f"leaked:{x}"

    reg = get_registry()
    reg.register(baseline, name="_flow21_baseline", overwrite=True)
    reg._availability_cache["_flow21_baseline"] = (True, 123.0)
    reg._availability_last_success["_flow21_baseline"] = 123.0
    reg._availability_grace = 42.0
    reg._availability_cache_ttl = 17.0
    reg._discovered = True

    snapshot = _snapshot_tool_registry()

    # Mutate everything: overwrite, register, clear, tweak tuning, replace singleton
    reg.register(replacement, name="_flow21_baseline", overwrite=True)
    reg.register(leaked, name="_flow21_leaked")
    reg._availability_grace = 0.0
    reg._availability_cache_ttl = 0.0
    reg.clear()
    reg_mod._global_registry = ToolRegistry(discovery_enabled=False)

    _restore_tool_registry(snapshot)

    restored = get_registry()
    assert restored is reg
    assert restored.get("_flow21_baseline") is baseline
    assert "_flow21_leaked" not in restored.list_tools()
    assert restored._availability_cache == {"_flow21_baseline": (True, 123.0)}
    assert restored._availability_last_success == {"_flow21_baseline": 123.0}
    assert restored._availability_grace == 42.0
    assert restored._availability_cache_ttl == 17.0
    assert restored._discovered is True


def test_restore_resets_singleton_when_absent_before_test():
    import praisonaiagents.tools.registry as reg_mod

    reg_mod._global_registry = None
    assert _snapshot_tool_registry() is None

    created = get_registry()
    created.register(lambda: "x", name="_flow21_temp")
    assert "_flow21_temp" in created.list_tools()

    _restore_tool_registry(None)

    assert reg_mod._global_registry is None
    assert created.list_tools() == []


def test_snapshot_and_restore_do_not_import_registry_module(monkeypatch):
    monkeypatch.delitem(sys.modules, "praisonaiagents.tools.registry", raising=False)
    snap = _snapshot_tool_registry()
    assert snap is None
    assert "praisonaiagents.tools.registry" not in sys.modules
    _restore_tool_registry(snap)
    assert "praisonaiagents.tools.registry" not in sys.modules
