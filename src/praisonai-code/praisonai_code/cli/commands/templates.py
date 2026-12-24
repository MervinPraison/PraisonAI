"""
Templates command group for PraisonAI CLI.

Provides template management commands.
"""

import typer

app = typer.Typer(help="Template management")


@app.command("list")
def templates_list():
    """List available templates."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['templates', 'list']
    
    run_wrapper_command(argv, feature="templates")


@app.command("create")
def templates_create(
    name: str = typer.Argument(..., help="Template name"),
    source: str = typer.Option(None, "--source", "-s", help="Source file to create template from"),
):
    """Create a new template (not available)."""
    typer.echo(
        "Error: 'praisonai templates create' is not available. "
        f"Add a TEMPLATE.yaml under .praison/templates/{name}/ instead, "
        f"then run it with 'praisonai templates run {name}' "
        "(needs the full package: pip install praisonai).",
        err=True,
    )
    raise typer.Exit(1)


@app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def templates_run(ctx: typer.Context, template: str = typer.Argument(..., help="Template directory or URI")):
    """Run a template, forwarding tool overrides and template arguments."""
    from praisonai_code._wrapper_bridge import import_wrapper_module, wrapper_available

    if not wrapper_available():
        typer.echo("templates requires the full wrapper. Install the full wrapper: pip install praisonai", err=True)
        raise typer.Exit(1)

    handler = import_wrapper_module("praisonai.cli.features.templates").handle_templates_command
    raise typer.Exit(handler(["run", template, *ctx.args]))
