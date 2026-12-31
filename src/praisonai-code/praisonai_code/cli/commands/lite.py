"""
Lite command group for PraisonAI CLI.

Runs the small agent of ``praisonaiagents.lite``, which needs only the SDK of the
model provider.
"""

from typing import Optional

import typer

app = typer.Typer(help="Small agent without heavy dependencies", no_args_is_help=True)


def _run(action: str, **options) -> None:
    from ..features.lite import LiteHandler

    raise typer.Exit(0 if LiteHandler().handle(action, **options) else 1)


@app.command("info")
def lite_info():
    """Show what the lite package offers."""
    _run("info")


@app.command("example")
def lite_example():
    """Print example code."""
    _run("example")


@app.command("run")
def lite_run(
    prompt: str = typer.Argument(..., help="Prompt for the agent"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model (default: the provider's default)"),
    provider: str = typer.Option("openai", "--provider", help="openai or anthropic"),
):
    """Send a prompt to a lite agent.

    Examples:
        praisonai lite run "What is 2+2?"
        praisonai lite run "Write a haiku" --provider anthropic
    """
    _run("run", prompt=prompt, model=model, provider=provider)
