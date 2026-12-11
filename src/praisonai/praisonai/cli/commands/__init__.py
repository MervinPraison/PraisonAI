"""
PraisonAI CLI Commands Module.

This module contains all Typer command groups and subcommands.
Each file represents a command group (e.g., config, traces, session).

Command dispatch is owned by ``_LAZY_COMMANDS`` in ``praisonai_code/cli/app.py``,
which imports each ``praisonai.cli.commands.<name>`` submodule directly. This
package lazily resolves command submodules and legacy app aliases.
"""

import importlib


# Keep the legacy app exports available during deprecation.
__all__ = [
    'run_app',
    'config_app',
    'traces_app',
    'env_app',
    'session_app',
    'schedule_app',
    'serve_app',
    'completion_app',
    'version_app',
    'debug_app',
    'lsp_app',
    'diag_app',
    'doctor_app',
    'setup_app',
    'onboard_app',
    'acp_app',
    'mcp_app',
    'rag_app',
    'test_app',
    'examples_app',
    'replay_app',
    'github_app',
    'langextract_app',
    'agent_app',
    'command_app',
]


def __getattr__(name: str):
    """Resolve legacy app exports and command submodules lazily."""
    if name in __all__:
        import warnings

        module_name = "environment" if name == "env_app" else name[:-4]
        module = importlib.import_module(f".{module_name}", __package__)
        app = module.app
        warnings.warn(
            f"{__name__}.{name} is deprecated; use {module.__name__}.app instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return app

    # Allow direct submodule access and preserve internal dependency errors.
    module_name = f"{__package__}.{name}"
    try:
        return importlib.import_module(f".{name}", __package__)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
