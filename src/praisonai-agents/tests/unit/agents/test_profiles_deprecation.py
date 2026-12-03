"""The unwired ``praisonaiagents.agents.profiles`` module is deprecated (#6869)."""

import importlib
import sys

import pytest

_MODULE = "praisonaiagents.agents.profiles"


def test_importing_agent_profiles_warns_deprecation():
    import praisonaiagents.agents as agents_pkg

    saved_module = sys.modules.pop(_MODULE, None)
    had_attr = hasattr(agents_pkg, "profiles")
    saved_attr = getattr(agents_pkg, "profiles", None)
    try:
        with pytest.warns(DeprecationWarning, match="agents.profiles is deprecated"):
            module = importlib.import_module(_MODULE)
        # Behaviour is unchanged during the deprecation window.
        assert module.get_profile("explorer") is not None
    finally:
        if saved_module is not None:
            sys.modules[_MODULE] = saved_module
        else:
            sys.modules.pop(_MODULE, None)
        if had_attr:
            agents_pkg.profiles = saved_attr
        elif hasattr(agents_pkg, "profiles"):
            delattr(agents_pkg, "profiles")
