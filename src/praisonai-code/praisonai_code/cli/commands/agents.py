"""
Agents command group for PraisonAI CLI.

Provides agent management commands.
"""

from types import SimpleNamespace
from typing import List, Optional

import typer

from ..output.console import get_output_controller

app = typer.Typer(help="Agent management")


@app.command("run")
def agents_run(
    agent: List[str] = typer.Option(
        ..., "--agent", "-a",
        help="Agent definition (format: name:role:tools). Can be used multiple times.",
    ),
    task: str = typer.Option(..., "--task", "-t", help="Task for the agents to complete"),
    process: str = typer.Option(
        "sequential", "--process", "-p", help="Execution process (only 'sequential' is available)"
    ),
    llm: Optional[str] = typer.Option(None, "--llm", "-m", help="LLM model to use for all agents"),
    instructions: Optional[str] = typer.Option(
        None, "--instructions", "-i", help="Additional instructions for all agents"
    ),
):
    """Run multiple agents with a task."""
    if process != "sequential":
        # AgentTeam has no such process, so say so before any agent is built.
        get_output_controller().print_error(
            f"Process '{process}' is not available for 'praisonai agents run'.",
            remediation="Leave out --process to run the agents one after another.",
        )
        raise typer.Exit(1)

    from ..features.agents import handle_agents_command

    exit_code = handle_agents_command(
        SimpleNamespace(
            agents_command="run",
            agent=agent,
            task=task,
            process=process,
            llm=llm,
            instructions=instructions,
        )
    )
    if exit_code:
        raise typer.Exit(exit_code)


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

    if template is not None:
        get_output_controller().print_error(
            "Agent templates are not supported.",
            remediation=f"Run 'praisonai agent create {name} --describe \"...\"' instead.",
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
