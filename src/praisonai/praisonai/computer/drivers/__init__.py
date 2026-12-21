"""OS and IPC drivers for praisonai.computer."""

from __future__ import annotations

import os
import sys
from typing import Any

from praisonai.computer.drivers.base import BaseComputerDriver, MockComputerDriver
from praisonai.computer.drivers.bridge import DesktopBridgeDriver
from praisonai.computer.drivers.bridge_overlay import DesktopBridgeOverlay
from praisonai.computer.drivers.linux import LinuxComputerDriver
from praisonai.computer.drivers.macos import MacOSComputerDriver
from praisonai.computer.drivers.sandbox import SandboxComputerDriver
from praisonai.computer.drivers.windows import WindowsComputerDriver


def create_driver(name: str = "auto", **kwargs: Any) -> BaseComputerDriver:
    """Instantiate a computer driver by name or auto-detect the current OS.

    Supported ``name`` values:
    - ``"auto"``: checks ``PRAISONAI_COMPUTER_DRIVER`` / ``PRAISONAI_COMPUTER_SOCKET``,
      then selects macOS / Windows / Linux based on ``sys.platform``.
    - ``"mock"``: deterministic ``MockComputerDriver`` for CI/testing.
    - ``"bridge"``: ``DesktopBridgeDriver`` over local UDS / Named Pipe.
    - ``"macos"`` / ``"darwin"``: ``MacOSComputerDriver``.
    - ``"windows"`` / ``"win32"``: ``WindowsComputerDriver``.
    - ``"linux"``: ``LinuxComputerDriver``.
    - ``"docker"``: ``SandboxComputerDriver(backend="docker")``.
    - ``"lume"``: ``SandboxComputerDriver(backend="lume")``.
    """
    choice = (name or "auto").strip().lower()
    if choice == "auto":
        env_driver = os.environ.get("PRAISONAI_COMPUTER_DRIVER", "").strip().lower()
        if env_driver:
            choice = env_driver
        elif os.environ.get("PRAISONAI_COMPUTER_SOCKET", "").strip():
            choice = "bridge"
        elif sys.platform == "darwin":
            choice = "macos"
        elif sys.platform == "win32":
            choice = "windows"
        elif sys.platform.startswith("linux"):
            choice = "linux"
        else:
            choice = "mock"

    if choice == "mock":
        return MockComputerDriver(**kwargs)
    if choice == "bridge":
        return DesktopBridgeDriver(**kwargs)
    if choice in ("macos", "darwin"):
        return MacOSComputerDriver(**kwargs)
    if choice in ("windows", "win32"):
        return WindowsComputerDriver(**kwargs)
    if choice == "linux":
        return LinuxComputerDriver(**kwargs)
    if choice in ("docker", "lume"):
        return SandboxComputerDriver(backend=choice, **kwargs)
    raise ValueError(f"Unknown computer driver: {name!r}")


__all__ = [
    "BaseComputerDriver",
    "MockComputerDriver",
    "DesktopBridgeDriver",
    "DesktopBridgeOverlay",
    "MacOSComputerDriver",
    "WindowsComputerDriver",
    "LinuxComputerDriver",
    "SandboxComputerDriver",
    "create_driver",
]
