"""Plugin registry base for praisonai-sandbox.

Re-exports the shared registry from core, so the package runs without
praisonai-code.
"""

from __future__ import annotations

from praisonaiagents.plugins.registry import (
    PluginRegistry,
    create_lazy_getattr,
    logger,
)

__all__ = ["PluginRegistry", "create_lazy_getattr", "logger"]
