"""Deprecated duplicate managed-backend names warn but keep returning the same object.

``SandboxedAgent``, ``SandboxedAgentConfig``, ``ManagedAgentIntegration`` and
``ManagedBackendConfig`` duplicate existing exports. They stay importable (no
feature removed) but now emit a ``DeprecationWarning`` that points at the
canonical name, from every public import path.
"""
import importlib
import warnings

import pytest

from praisonai.integrations.managed_agents import ManagedAgent, ManagedConfig
from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig

_CASES = [
    ("SandboxedAgent", LocalManagedAgent, "LocalAgent"),
    ("SandboxedAgentConfig", LocalManagedConfig, "LocalAgentConfig"),
    ("ManagedAgentIntegration", ManagedAgent, "HostedAgent"),
    ("ManagedBackendConfig", ManagedConfig, "HostedAgentConfig"),
]

_SANDBOXED = {"SandboxedAgent", "SandboxedAgentConfig"}


def _paths(name):
    paths = ["praisonai", "praisonai.integrations"]
    if name in _SANDBOXED:
        paths.append("praisonai.integrations.sandboxed_agent")
    return paths


@pytest.mark.parametrize("name,expected,replacement", _CASES)
def test_deprecated_alias_warns_and_returns_same_object(name, expected, replacement):
    for module_name in _paths(name):
        module = importlib.import_module(module_name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            obj = getattr(module, name)
        assert obj is expected, module_name
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert deprecations, f"{module_name}.{name} did not warn"
        message = str(deprecations[0].message)
        assert name in message and replacement in message
        # stacklevel points at the caller (this file), not the package internals.
        assert deprecations[0].filename == __file__


@pytest.mark.parametrize("name", [c[0] for c in _CASES])
def test_from_import_still_works(name):
    for module_name in _paths(name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            namespace = {}
            exec(f"from {module_name} import {name}", namespace)
        assert namespace[name] is not None


@pytest.mark.parametrize(
    "name",
    ["HostedAgent", "HostedAgentConfig", "LocalAgent", "LocalAgentConfig",
     "ManagedAgent", "ManagedConfig", "LocalManagedAgent", "LocalManagedConfig"],
)
def test_live_names_do_not_warn(name):
    for module_name in ("praisonai", "praisonai.integrations"):
        module = importlib.import_module(module_name)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            getattr(module, name)
        assert not [w for w in caught if issubclass(w.category, DeprecationWarning)
                    and name in str(w.message)]


def test_wildcard_import_preserves_existing_aliases():
    import praisonai

    # Legacy deprecated aliases stay lazily importable via __getattr__ on the
    # top-level package while __all__ advertises only canonical names.
    assert _SANDBOXED.isdisjoint(praisonai.__all__)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for name in _SANDBOXED:
            assert getattr(praisonai, name) is not None
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        exec("from praisonai.integrations import *", namespace)
    for name, expected, _ in _CASES:
        assert namespace[name] is expected
