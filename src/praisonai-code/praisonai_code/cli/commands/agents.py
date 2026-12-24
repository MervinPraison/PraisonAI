"""
Agents command group for PraisonAI CLI.

Provides agent management commands.
"""

import typer

app = typer.Typer(help="Agent management")


@app.command("list")
def agents_list(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed info"),
):
    """List available agents."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['agents', 'list']
    if verbose:
        argv.append('--verbose')
    
    run_wrapper_command(argv, feature="agents")


@app.command("create")
def agents_create(
    name: str = typer.Argument(..., help="Agent name"),
    template: str = typer.Option(None, "--template", "-t", help="Template to use (not supported)"),
):
    """Create a new agent (same as ``praisonai agent create``)."""
    from .agent import create

    if template:
        typer.echo(
            "Error: agent templates are not supported. "
            f"Run 'praisonai agent create {name} --describe \"...\"' instead.",
            err=True,
        )
        raise typer.Exit(1)

    # The legacy parser only knows ``run`` and ``list``. Pass every option:
    # called directly, Typer defaults would arrive as OptionInfo objects.
    create(
        name=name,
        describe=None,
        model=None,
        permission=None,
        global_=False,
        force=False,
        yes=False,
    )


@app.command("info")
def agents_info(
    name: str = typer.Argument(..., help="Agent name"),
):
    """Show agent information (same as ``praisonai agent show``)."""
    from .agent import show

    show(name=name)
