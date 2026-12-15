"""Plugin registry base for praisonai-bot.

Uses the shared registry in core (praisonaiagents 1.9.3+), so the bot runs
without praisonai-code. Older cores fall back to praisonai-code's copy.
"""

from __future__ import annotations

try:
    from praisonaiagents.plugins.registry import (
        PluginRegistry,
        create_lazy_getattr,
        logger,
    )
except ImportError:  # core older than 1.9.3
    from praisonai_bot._code_bridge import import_code_module

    _registry = import_code_module("praisonai_code._registry")
    PluginRegistry = _registry.PluginRegistry
    create_lazy_getattr = _registry.create_lazy_getattr
    logger = _registry.logger

__all__ = ["PluginRegistry", "create_lazy_getattr", "logger"]
