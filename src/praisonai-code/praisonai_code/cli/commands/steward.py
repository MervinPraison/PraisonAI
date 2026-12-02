"""``praisonai steward``: watch a PR and fix checks, conflicts, and review threads."""

import subprocess
from typing import List, Optional

import typer

app = typer.Typer(help="Watch a PR and fix checks, conflicts, and review threads (never merges)")


@app.command()
def steward_main(
    pr: Optional[str] = typer.Argument(None, help="PR number or URL (defaults to current branch's PR)"),
    interval: float = typer.Option(60.0, "--interval", help="Poll interval in seconds"),
    max_days: float = typer.Option(7.0, "--max-days", help="Stop after this many days"),
    max_attempts: int = typer.Option(3, "--max-attempts", help="Max attempts per failing check or thread"),
    once: bool = typer.Option(False, "--once", help="Run a single check/fix cycle and exit (for CI)"),
    observe: bool = typer.Option(False, "--observe", help="Dry-run: record what steward would do without running the LLM or pushing"),
    allow_author: Optional[List[str]] = typer.Option(None, "--allow-author", help="Allowed GitHub login(s) for review threads and @praisonai directives (repeatable or comma-separated)"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model name (e.g. gpt-4o-mini, ollama/llama3.2)"),
):
    """Watch a pull request and fix failing checks, conflicts, and review threads. Never merges."""
    from praisonai_code.ship.flow import ShipRefused
    from praisonai_code.ship.steward_loop import watch_pr

    kwargs = {}
    if observe is True:
        kwargs["observe"] = True
    if isinstance(allow_author, list) and allow_author:
        kwargs["allowed_authors"] = allow_author

    try:
        watch_pr(pr, interval=interval, max_days=max_days, max_attempts=max_attempts,
                 once=once, llm=model, on_event=typer.echo, **kwargs)
    except (ShipRefused, ValueError, subprocess.CalledProcessError) as exc:
        msg = (exc.stderr or exc.stdout or str(exc)).strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        typer.echo(f"steward: {msg}", err=True)
        raise typer.Exit(1)
