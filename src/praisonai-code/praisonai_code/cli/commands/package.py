"""
Package command group for PraisonAI CLI.

Provides package management commands (pip-like).
"""

import typer

from ._forward import forward_commands

app = typer.Typer(help="Package management")


def _run(argv):
    """Dispatch to the package feature handler and exit with its code."""
    from praisonai_code.cli.features.package import PackageHandler

    raise typer.Exit(PackageHandler().handle(argv))


COMMANDS = (
    ("install", "PACKAGE...", "Install packages.",
     {"--upgrade": "", "-U": "", "--index-url": "URL", "--extra-index-url": "URL", "--allow-extra-index": "",
      "--python": "PATH", "--no-deps": "", "--json": ""}),
    ("uninstall", "PACKAGE...", "Uninstall packages.", {"--yes": "", "-y": "", "--python": "PATH", "--json": ""}),
    ("list", "", "List installed packages.", {"--outdated": "", "--python": "PATH", "--json": ""}),
    ("search", "NAME", "Look up a package by its exact name on PyPI.", {"--json": ""}),
    ("index", "show|set URL|add URL|remove", "Show or change the package index.", {"--json": ""}),
)
forward_commands(app, _run, COMMANDS)
