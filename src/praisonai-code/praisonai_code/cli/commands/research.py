"""
Research command group for PraisonAI CLI.

Provides research and analysis commands.
"""

from pathlib import Path

import typer

app = typer.Typer(help="Research and analysis")


@app.callback(invoke_without_command=True, context_settings={"allow_interspersed_args": True})
def research_main(
    ctx: typer.Context,
    query: str = typer.Argument(None, help="Research query"),
    model: str = typer.Option(None, "--model", "-m", help="LLM model to use"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    output: str = typer.Option(None, "--output", "-o", help="Write the report to this file"),
    save: bool = typer.Option(False, "--save", "-s", help="Write the report to output/research/"),
    tools: str = typer.Option(None, "--tools", "-t", help="Tool names (comma-separated) or a tools.py file to gather information with first"),
    query_rewrite: bool = typer.Option(False, "--query-rewrite", help="Improve the query before the research"),
    rewrite_tools: str = typer.Option(None, "--rewrite-tools", help="Tool names or a tools.py file for --query-rewrite"),
):
    """
    Run research and analysis tasks.
    
    Examples:
        praisonai research "What are the latest AI trends?"
        praisonai research --model gpt-5.6-sol "Analyze market data"
    """
    from praisonai_code._wrapper_bridge import run_wrapper_command, wrapper_available

    if not query:
        typer.echo('Usage: praisonai research "Your research query"', err=True)
        raise typer.Exit(1)
    if not wrapper_available():
        run_wrapper_command(["research"], feature="research")  # prints how to install it and exits

    from praisonai_code.cli.main import PraisonAI

    report = PraisonAI().handle_research_command(
        query, model, verbose, save, query_rewrite, tools, rewrite_tools
    )
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report or "", encoding="utf-8")
        typer.echo(f"Report written to {output}")
