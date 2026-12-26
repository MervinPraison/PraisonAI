"""Lazy access to praisonai-sandbox from praisonaiagents."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any, TypeVar

T = TypeVar("T")

_INSTALL_HINT = "Install sandbox backends: pip install praisonai-sandbox"

_EXTRA_HINTS = {
    "docker": 'pip install "praisonai-sandbox[docker]"',
    "e2b": 'pip install "praisonai-sandbox[e2b]"',
    "sandlock": 'pip install "praisonai-sandbox[sandlock]"',
    "ssh": 'pip install "praisonai-sandbox[ssh]"',
    "modal": 'pip install "praisonai-sandbox[modal]"',
    "daytona": 'pip install "praisonai-sandbox[daytona]"',
    "novita": 'pip install "praisonai-sandbox[novita]"',
}

# Backend -> (import name of its package, environment variable with its key)
_BACKEND_NEEDS = {
    "e2b": ("e2b_code_interpreter", "E2B_API_KEY"),
    "novita": ("novita_sandbox", "NOVITA_API_KEY"),
    "daytona": ("daytona_sdk", "DAYTONA_API_KEY"),
    "modal": ("modal", None),
    "ssh": ("asyncssh", None),
    "sandlock": ("sandlock", None),
}


def sandbox_package_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("praisonai_sandbox") is not None


def import_sandbox_module(name: str) -> ModuleType:
    if not name.startswith("praisonai_sandbox"):
        raise ValueError(f"Expected praisonai_sandbox module name, got {name!r}")
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(f"{name} requires praisonai-sandbox. {_INSTALL_HINT}") from exc


def get_sandbox_registry():
    """Return the SandboxRegistry class from praisonai-sandbox (or legacy shim)."""
    if sandbox_package_available():
        return import_sandbox_module("praisonai_sandbox._registry").SandboxRegistry
    try:
        return importlib.import_module("praisonai.sandbox._registry").SandboxRegistry
    except ImportError as exc:
        raise ImportError(
            f"Sandbox backends not available. {_INSTALL_HINT}"
        ) from exc


def resolve_sandbox_class(name: str) -> type:
    """Resolve a sandbox implementation class by type name."""
    registry_cls = get_sandbox_registry()
    registry = registry_cls.default()
    return registry.resolve(name.lower())


def sandbox_install_hint(sandbox_type: str) -> str:
    key = sandbox_type.lower()
    if key == "local":
        key = "subprocess"
    return _EXTRA_HINTS.get(key, _INSTALL_HINT)


def _package_installed(import_name: str) -> bool:
    """Look for a package without importing it."""
    import importlib.util

    try:
        return importlib.util.find_spec(import_name) is not None
    except ValueError:  # already imported, but without a __spec__
        return True


def backend_package_installed(name: str) -> bool:
    """Whether the package a built-in backend needs is installed.

    False for a name that is not in the table: nothing is known about it.
    """
    needs = _BACKEND_NEEDS.get(name.lower())
    return needs is not None and _package_installed(needs[0])


def sandbox_setup_hint(name: str) -> str:
    """Say what an unavailable backend is missing: the first thing to fix.

    Names an environment variable, never its value.
    """
    import os
    import shutil

    key = name.lower()
    if key in ("local", "subprocess") or not sandbox_package_available():
        return sandbox_install_hint(key)
    if key == "docker":
        if shutil.which("docker") is None:
            return "install Docker"
        return "start Docker (check with: docker info)"
    if key not in _BACKEND_NEEDS:
        return "see the setup notes of the plugin that provides it"
    if not backend_package_installed(key):
        return sandbox_install_hint(key)
    env_var = _BACKEND_NEEDS[key][1]
    if env_var and not os.environ.get(env_var, "").strip():
        return f"set {env_var}"
    if key == "sandlock":
        # It also refuses a working folder that holds a blocked path like ~/.ssh.
        return "needs Linux with Landlock support, run from a project folder (not / or home)"
    # Installed and configured, but it does not load: install it again.
    return sandbox_install_hint(key)


def optional_sandbox_attr(module_name: str, attr: str, default: T | None = None) -> Any | T | None:
    if not sandbox_package_available():
        return default
    try:
        return getattr(import_sandbox_module(module_name), attr)
    except (ImportError, AttributeError):
        return default
