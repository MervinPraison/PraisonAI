"""
Debug command group for PraisonAI CLI.

Wraps existing debug functionality from features/debug.py.
Provides debug commands for testing interactive flows.
"""

from typing import List, Optional

import typer

from ..output.console import get_output_controller

app = typer.Typer(help="Debug and test interactive flows")


def _run(args: List[str]) -> None:
    """Hand ``args`` to run_debug_command and exit with its code."""
    try:
        from praisonai_code.cli.features.debug import run_debug_command
        exit_code = run_debug_command(args)
        raise typer.Exit(exit_code)
    except ImportError as e:
        output = get_output_controller()
        output.print_error(f"Debug module not available: {e}")
        raise typer.Exit(4)


@app.command("interactive")
def debug_interactive(
    prompt: str = typer.Option(..., "--prompt", "-p", help="Prompt to execute"),
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace root directory"),
    lsp: bool = typer.Option(True, "--lsp/--no-lsp", help="Enable/disable LSP"),
    acp: bool = typer.Option(True, "--acp/--no-acp", help="Enable/disable ACP"),
    approval: str = typer.Option("auto", "--approval", help="Approval mode: manual, auto, scoped"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON trace"),
    trace_file: Optional[str] = typer.Option(None, "--trace-file", help="Save trace to file"),
    timeout: float = typer.Option(60.0, "--timeout", help="Timeout in seconds"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
):
    """Run single interactive turn non-interactively."""
    # Build args for existing handler
    args = [
        "interactive",
        "--prompt", prompt,
        "--workspace", workspace,
        "--approval", approval,
        "--timeout", str(timeout),
    ]
    
    if not lsp:
        args.append("--no-lsp")
    if not acp:
        args.append("--no-acp")
    if json_output:
        args.append("--json")
    if trace_file:
        args.extend(["--trace-file", trace_file])
    if model:
        args.extend(["--model", model])
    
    _run(args)


# The parser in ``features/debug.py`` owns the subcommands and their options, so
# these commands pass on what was typed, including ``--help``.
_PASS_THROUGH = {"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []}


def _run_debug_group(group: str, args: List[str], default: str) -> None:
    """Run ``praisonai debug GROUP ARGS``; without a subcommand, run ``default``."""
    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        args = [default, *args]
    try:
        from praisonai_code.cli.features.debug import run_debug_command
    except ImportError as e:
        get_output_controller().print_error(f"Debug module not available: {e}")
        raise typer.Exit(4)
    raise typer.Exit(run_debug_command([group, *args]))


@app.command("lsp", context_settings=_PASS_THROUGH)
def debug_lsp(ctx: typer.Context):
    """Direct LSP probes: status, symbols, definition, references, diagnostics."""
    _run_debug_group("lsp", ctx.args, default="status")


@app.command("acp", context_settings=_PASS_THROUGH)
def debug_acp(ctx: typer.Context):
    """Direct ACP probes: status, plan, apply."""
    _run_debug_group("acp", ctx.args, default="status")


@app.command("trace", context_settings=_PASS_THROUGH)
def debug_trace(ctx: typer.Context):
    """Trace record, replay, diff."""
    _run_debug_group("trace", ctx.args, default="--help")


@app.callback(invoke_without_command=True)
def debug_callback(ctx: typer.Context):
    """Show debug help."""
    if ctx.invoked_subcommand is None:
        output = get_output_controller()
        output.print_panel(
            "Debug commands for testing interactive coding assistant flows.\n\n"
            "Commands:\n"
            "  interactive  Run single interactive turn\n"
            "  lsp          Direct LSP probes\n"
            "  acp          Direct ACP probes\n"
            "  trace        Trace record/replay/diff",
            title="Debug Commands"
        )
