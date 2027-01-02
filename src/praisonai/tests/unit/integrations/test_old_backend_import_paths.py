"""Import paths of the agent backends that shipped in earlier releases."""

import importlib

import pytest


@pytest.mark.parametrize("module, name", [
    ("local_agent", "LocalManagedAgent"),
    ("local_agent", "LocalManagedConfig"),
    ("hosted_agent", "AnthropicManagedAgent"),
    ("hosted_agent", "ManagedConfig"),
    ("managed_local", "TOOL_ALIAS_MAP"),
    ("managed_local", "ManagedBackendBase"),
    ("managed_local", "caller_loop"),
])
def test_old_import_path_still_works(module, name):
    mod = importlib.import_module(f"praisonai.integrations.{module}")
    assert getattr(mod, name) is not None
