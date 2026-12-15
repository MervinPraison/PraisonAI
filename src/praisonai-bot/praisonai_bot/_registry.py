"""Plugin registry base for praisonai-bot (shared from core)."""

from praisonaiagents.plugins.registry import (  # noqa: F401
    PluginRegistry,
    create_lazy_getattr,
    logger,
)

__all__ = ["PluginRegistry", "create_lazy_getattr", "logger"]
