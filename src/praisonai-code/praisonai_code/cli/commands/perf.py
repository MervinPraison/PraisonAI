"""
Perf command group for PraisonAI CLI.

Measures how fast ``praisonaiagents`` loads and compares it with fixed targets.
"""

import typer

app = typer.Typer(help="Check import time and memory of praisonaiagents", no_args_is_help=True)


def _run(check: str) -> None:
    """Run one check. Exit code 1 means: too slow, too large, or not measured."""
    from ..features.performance import PerformanceHandler

    result = PerformanceHandler().handle(check)
    if isinstance(result, dict):
        if "error" in result:
            typer.echo(f"Error: {result['error']}", err=True)
            raise typer.Exit(1)
        result = result.get("overall_pass", not result.get("hard_fail", False))
    raise typer.Exit(0 if result else 1)


@app.command("benchmark")
def perf_benchmark():
    """Measure import time, memory and lazy imports."""
    _run("benchmark")


@app.command("import-time")
def perf_import_time():
    """Measure the import time only."""
    _run("import-time")


@app.command("memory")
def perf_memory():
    """Measure the memory use only."""
    _run("memory")


@app.command("lazy-check")
def perf_lazy_check():
    """Check that heavy packages are not loaded at import."""
    _run("lazy-check")


@app.command("check")
def perf_check():
    """Run all checks for a CI job: exit code 0 or 1."""
    _run("check")
