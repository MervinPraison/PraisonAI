"""Issue #8133: unreferenced symbols are removed; their live neighbours remain."""

import importlib

import pytest


@pytest.mark.parametrize(
    "module, removed, kept",
    [
        ("praisonaiagents.config.resolver", "ConfigProtocol",
         ["EnvironmentConfigProvider", "ConfigRegistry", "ConfigScope", "get_config"]),
        ("praisonaiagents.mcp.mcp_utils", "functions_to_mcp_tools",
         ["function_to_mcp_schema", "get_tool_metadata", "python_type_to_json_schema"]),
        ("praisonaiagents.skills.protocols", "list_skills_for_api",
         ["SkillsCatalogProtocol"]),
    ],
)
def test_dead_symbol_removed_live_symbols_kept(module, removed, kept):
    mod = importlib.import_module(module)
    assert not hasattr(mod, removed)
    for name in kept:
        assert hasattr(mod, name), f"{module}.{name} must stay"


def test_function_to_mcp_schema_still_works():
    from praisonaiagents.mcp.mcp_utils import function_to_mcp_schema

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    schema = function_to_mcp_schema(add)
    assert schema["name"] == "add"
    assert schema["inputSchema"]["required"] == ["a", "b"]
