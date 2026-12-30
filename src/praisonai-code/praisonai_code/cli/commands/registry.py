"""
Registry command group for PraisonAI CLI.

Provides registry management commands. Handlers dispatch directly to
``handle_registry_command`` in ``praisonai_code.cli.features.registry``
(bridged from the praisonai wrapper) instead of re-entering the legacy CLI.
"""

import sys

import typer

from ._forward import forward_commands

app = typer.Typer(help="Registry management")


def _run(argv):
    """Dispatch to the registry feature handler and exit with its code.

    On a standalone ``pip install praisonai-code`` (no ``praisonai`` wrapper)
    the feature handler import raises a Rich ``ImportError`` traceback (issue
    #2837). Guard that path so it fails fast with a single-line install hint.
    """
    from praisonai_code._wrapper_bridge import wrapper_available

    if not wrapper_available():
        from praisonai_code._wrapper_bridge import _INSTALL_HINT

        print(f"registry requires the full wrapper. {_INSTALL_HINT}", file=sys.stderr)
        raise typer.Exit(1)

    from praisonai_code.cli.features.registry import handle_registry_command

    raise typer.Exit(handle_registry_command(argv))


COMMANDS = (
    ("list", "", "List registry entries.", {"--dir": "PATH", "--tags": "A,B", "--json": ""}),
    ("status", "", "Check a registry server.", {"--registry": "URL", "--json": ""}),
)
forward_commands(app, _run, COMMANDS)


@app.command("serve")
def registry_serve(
    port: int = typer.Option(7777, "--port", "-p", help="Port to serve on"),
):
    """Start registry server.

    DEPRECATED: Use `praisonai serve registry` instead.
    """
    print("\n\033[93m⚠ DEPRECATION WARNING:\033[0m", file=sys.stderr)
    print("\033[93m'praisonai registry serve' is deprecated and will be removed in a future version.\033[0m", file=sys.stderr)
    print("\033[93mPlease use 'praisonai serve registry' instead.\033[0m\n", file=sys.stderr)

    _run(["serve", "--port", str(port)])
