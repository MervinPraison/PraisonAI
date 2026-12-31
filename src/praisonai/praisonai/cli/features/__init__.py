"""
CLI Features Module for PraisonAI (compatibility shim).

The agentic feature modules were extracted to ``praisonai_code.cli.features``
as part of the incremental C0–C6 migration (issue #2512). This package now acts
as a **compatibility shim**:

- Modules present in this directory take precedence. ``workflow``, ``tools``,
  ``recipe``, ``templates``, ``endpoints``, ``eval``, ``serve`` and others are
  implemented here. ``gateway``, ``bots_cli``, ``onboard`` and ``approval`` are
  shims for ``praisonai_bot.cli.features``.
- Every other feature submodule (``mcp``, ``doctor`` …) is resolved from
  ``praisonai_code.cli.features`` by extending ``__path__`` to include that
  package's directory.
- Attribute access (lazy handler loaders such as ``MCPHandler``) is delegated to
  ``praisonai_code.cli.features``, except for the handlers listed in
  ``_WRAPPER_LOCAL_HANDLERS``.

This preserves every public import such as
``from praisonai.cli.features.mcp import MCPHandler`` and
``from praisonai.cli.features import MCPHandler`` without touching call sites.
"""

import os as _os

# Extend the package search path so that feature submodules living in
# ``praisonai_code.cli.features`` are importable under the historical
# ``praisonai.cli.features`` namespace. The local directory stays first, so the
# modules present here take precedence.
try:  # pragma: no cover - defensive
    import praisonai_code.cli.features as _code_features

    for _code_dir in getattr(_code_features, "__path__", []):
        if _code_dir not in __path__:
            __path__.append(_code_dir)
except ImportError:  # pragma: no cover - code package optional at import time
    _code_features = None


# Handler names re-exported for ``from praisonai.cli.features import X`` access.
__all__ = [
    'GuardrailHandler',
    'MetricsHandler',
    'ImageHandler',
    'TelemetryHandler',
    'MCPHandler',
    'FastContextHandler',
    'KnowledgeHandler',
    'SessionHandler',
    'ToolsHandler',
    'HandoffHandler',
    'AutoMemoryHandler',
    'TodoHandler',
    'RouterHandler',
    'FlowDisplayHandler',
    'WorkflowHandler',
    'N8nHandler',
    'ExternalAgentsHandler',
    'SlashCommandHandler',
    'AutonomyModeHandler',
    'CostTrackerHandler',
    'RepoMapHandler',
    'InteractiveTUIHandler',
    'GitIntegrationHandler',
    'SandboxExecutorHandler',
    'MessageQueueHandler',
    'AtMentionCompleter',
    'CombinedCompleter',
    'FileSearchService',
    'EvalHandler',
    'CompareHandler',
    'SkillsHandler',
    'HooksHandler',
    'CheckpointsHandler',
    'BackgroundHandler',
    'ThinkingHandler',
    'CompactionHandler',
    'OutputStyleHandler',
    'CapabilitiesHandler',
    'PerformanceHandler',
    'BenchmarkHandler',
    'LiteHandler',
    'create_agent_centric_tools',
    'InteractiveRuntime',
    'RuntimeConfig',
    'CodeIntelligenceRouter',
    'ActionOrchestrator',
    'get_interactive_tools',
    'resolve_tool_groups',
    'ToolConfig',
    'TOOL_GROUPS',
]


_WRAPPER_LOCAL_HANDLERS = {
    "ToolsHandler": "tools",
    "WorkflowHandler": "workflow",
}


def __getattr__(name):
    """Resolve repatriated handlers locally, then delegate to code features."""
    submodule = _WRAPPER_LOCAL_HANDLERS.get(name)
    if submodule is not None:
        import importlib

        mod = importlib.import_module(f"{__name__}.{submodule}")
        return getattr(mod, name)
    if _code_features is not None:
        try:
            return getattr(_code_features, name)
        except AttributeError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    base = set(globals().keys()) | set(__all__)
    if _code_features is not None:
        base |= set(dir(_code_features))
    return sorted(base)


del _os
