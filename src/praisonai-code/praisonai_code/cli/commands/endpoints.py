"""
Endpoints command group for PraisonAI CLI.

Provides API endpoint management commands. Handlers dispatch directly to
``handle_endpoints_command`` in ``praisonai_code.cli.features.endpoints``
(bridged from the praisonai wrapper) instead of re-entering the legacy CLI.
"""

from typing import Optional

import typer

from ._forward import forward_commands

app = typer.Typer(help="API endpoint management")


def _run(argv):
    """Dispatch to the endpoints feature handler and exit with its code."""
    from praisonai_code.cli.features.endpoints import handle_endpoints_command

    raise typer.Exit(handle_endpoints_command(argv))


COMMANDS = (
    ("list", "", "List available endpoints.",
     {"--url": "URL", "--api-key": "KEY", "--type": "TYPE", "--tags": "A,B", "--format": "table|json"}),
    ("describe", "NAME", "Show details of an endpoint.",
     {"--schema": "", "--url": "URL", "--api-key": "KEY", "--type": "TYPE"}),
    ("invoke", "NAME", "Call an endpoint.",
     {"--input": "TEXT|FILE", "-i": "TEXT|FILE", "--input-json": "JSON",
      "--config": "KEY=VALUE", "--type": "TYPE", "--url": "URL", "--api-key": "KEY",
      "--stream": "", "--dry-run": "", "--json": ""}),
    ("health", "", "Check the health of the server.", {"--url": "URL", "--api-key": "KEY", "--format": "table|json"}),
    ("types", "", "List the supported provider types.", {"--api-key": "KEY", "--format": "table|json"}),
    ("discovery", "", "Show the raw discovery document.", {"--url": "URL", "--api-key": "KEY"}),
)
forward_commands(app, _run, COMMANDS)


@app.command("test")
def endpoints_test(
    endpoint: str = typer.Argument(..., help="Endpoint to test"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key of the server"),
):
    """Test an endpoint by invoking it."""
    _run(["invoke", endpoint, *(["--api-key", api_key] if api_key else [])])
