"""Plugin registry base for praisonai-bot.

Re-exports the shared registry from core (praisonaiagents 1.9.3+), so the
bot runs without praisonai-code.
"""

from __future__ import annotations

from praisonaiagents.plugins.registry import (
    PluginRegistry,
    create_lazy_getattr,
    logger,
)

__all__ = ["PluginRegistry", "create_lazy_getattr", "logger"]
