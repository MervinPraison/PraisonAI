"""
CLI Features Module for PraisonAI (wrapper features & compatibility layer).

Agentic feature modules were extracted to ``praisonai_code.cli.features``
(and bot/deploy features to ``praisonai_bot`` / ``praisonai_deploy``), while
wrapper-owned features remain here. This package preserves the historical
``praisonai.cli.features`` namespace:

- The local directory stays first on ``__path__``, so files physically present
  here take precedence:
  - Wrapper-resident implementations (e.g. ``serve``, ``recipe``,
    ``templates``, ``workflow``, ``tools``, ``endpoints``, ``eval``, plus the
    hybrid ``tui/`` package).
  - Compatibility shims for extracted packages (``gateway``, ``bots_cli``,
    ``onboard``, ``approval`` -> ``praisonai_bot``; ``deploy`` ->
    ``praisonai_deploy``; ``agent_tools``, ``autonomy_mode`` ->
    ``praisonai_code``).
- Feature submodules absent locally (e.g. ``mcp``, ``doctor``) resolve from
  ``praisonai_code.cli.features`` via the extended ``__path__``.
- Attribute access via ``__getattr__`` resolves ``_WRAPPER_LOCAL_HANDLERS``
  (``ToolsHandler``, ``WorkflowHandler``) locally first, then delegates to
  ``praisonai_code.cli.features``.

This preserves every public import such as
``from praisonai.cli.features.mcp import MCPHandler`` and
``from praisonai.cli.features import MCPHandler`` without touching call sites.
"""

import os as _os

# Extend the package search path so that feature submodules absent locally
# resolve from ``praisonai_code.cli.features`` under the historical
# ``praisonai.cli.features`` namespace. The local directory stays first, so
# wrapper-resident modules and local compatibility shims take precedence.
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
