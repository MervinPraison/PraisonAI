"""Plugin registry: re-exported from :mod:`praisonaiagents.plugins.registry`.

The implementation moved to core so packages that must not depend on
``praisonai-code`` (such as ``praisonai-bot``) can share it.
"""

from praisonaiagents.plugins.registry import (  # noqa: F401
    PluginRegistry,
    create_lazy_getattr,
    logger,
)

__all__ = ["PluginRegistry", "create_lazy_getattr", "logger"]
