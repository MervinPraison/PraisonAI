"""
PraisonAI CLI Commands Module.

This module contains all Typer command groups and subcommands.
Each file represents a command group (e.g., config, traces, session).

Command dispatch is owned by ``_LAZY_COMMANDS`` in ``praisonai_code/cli/app.py``,
which imports each ``praisonai.cli.commands.<name>`` submodule directly. This
package only resolves submodule attribute access lazily.
"""

# Legacy ``<name>_app`` accessors whose submodule name differs from the stem.
_DEPRECATED_APP_ALIASES = {"env": "environment"}


def __getattr__(name: str):
    """Lazily resolve ``praisonai.cli.commands.<name>`` submodules."""
    import importlib

    # C8: allow ``praisonai.cli.commands.<name>`` attribute access for patching
    try:
        return importlib.import_module(f".{name}", __package__)
    except ModuleNotFoundError:
        pass

    # Deprecated: ``from praisonai.cli.commands import run_app`` style access.
    if name.endswith("_app") and not name.startswith("_"):
        stem = name[: -len("_app")]
        module_name = _DEPRECATED_APP_ALIASES.get(stem, stem)
        try:
            module = importlib.import_module(f".{module_name}", __package__)
        except ModuleNotFoundError:
            module = None
        app = getattr(module, "app", None) if module is not None else None
        if app is not None:
            import warnings

            warnings.warn(
                f"praisonai.cli.commands.{name} is deprecated; use "
                f"praisonai.cli.commands.{module_name}.app instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return app

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
