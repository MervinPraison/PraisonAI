"""
Templates command group for PraisonAI CLI.

Provides template management commands.
"""

import typer

app = typer.Typer(help="Template management")

# The wrapper's handler parses its own options, so they are passed on untouched.
_FORWARD = {"allow_extra_args": True, "ignore_unknown_options": True}
_TAKES_VALUE = {"--source", "--custom-dir", "--template", "--url", "--out", "--config", "--cache-dir"}


def _run_handler(argv: list[str]) -> None:
    """Run the wrapper's templates handler and exit with its status."""
    from praisonai_code._wrapper_bridge import import_wrapper_module, wrapper_available

    if not wrapper_available():
        typer.echo("templates requires the full wrapper. Install the full wrapper: pip install praisonai", err=True)
        raise typer.Exit(1)

    handler = import_wrapper_module("praisonai.cli.features.templates").handle_templates_command
    raise typer.Exit(handler(argv))


def _forward(ctx: typer.Context) -> None:
    # The handler looks options up by exact token, and ignores one without a value.
    args = [part for arg in ctx.args for part in (arg.split("=", 1) if arg.startswith("--") else [arg])]
    for arg, value in zip(args, [*args[1:], "--"]):
        if arg in _TAKES_VALUE and value.startswith("--"):
            ctx.fail(f"Option '{arg}' requires an argument.")
    _run_handler([ctx.info_name, *args])


for _name, _usage, _help in (
    ("list", "[--source SOURCE] [--custom-dir DIR] [--paths]", "List available templates."),
    ("info", "TEMPLATE [--custom-dir DIR] [--offline]", "Show template details."),
    ("init", "NAME --template TEMPLATE [--offline]", "Create a project from a template."),
    ("add", "SOURCE", "Add a template from GitHub (github:user/repo/name) or a local path."),
    ("cache", "clear|list|size", "Clear, list or measure the template cache."),
    ("browse", "[--print] [--url URL]", "Open the template catalog in a browser."),
    ("catalog", "build|sync [OPTIONS]", "Build or sync the template catalog."),
    ("validate", "[--source TEMPLATES_DIR] [--strict] [--json]", "Validate template YAML files."),
):
    app.command(_name, help=_help, options_metavar=_usage, context_settings=_FORWARD)(_forward)


def _unavailable(ctx: typer.Context) -> None:
    hint = "Use 'praisonai templates list' and 'praisonai templates add github:user/repo/name' instead."
    typer.echo(f"Error: 'praisonai templates {ctx.info_name}' is not available. {hint}", err=True)
    raise typer.Exit(1)


for _name in ("search", "install", "add-sources", "remove-sources"):
    app.command(_name, help="Not available; use 'list' and 'add'.", context_settings=_FORWARD)(_unavailable)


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


@app.command("run", context_settings=_FORWARD)
def templates_run(ctx: typer.Context, template: str = typer.Argument(..., help="Template directory or URI")):
    """Run a template, forwarding tool overrides and template arguments."""
    _run_handler(["run", template, *ctx.args])
