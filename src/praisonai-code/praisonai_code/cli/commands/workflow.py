"""
Workflow command group for PraisonAI CLI.

Provides workflow management commands.
"""

from typing import List, Optional

import typer

app = typer.Typer(help="Workflow management")


@app.command("run", context_settings={"allow_extra_args": True, "allow_interspersed_args": True, "ignore_unknown_options": True})
def workflow_run(
    ctx: typer.Context,
    file: str = typer.Argument(..., help="Workflow file path"),
    model: str = typer.Option(None, "--model", "-m", help="LLM model to use"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview steps without executing (job workflows only)"),
    resume: bool = typer.Option(False, "--resume", help="Resume from the last saved checkpoint"),
    checkpoint: str = typer.Option(None, "--checkpoint", help="Checkpoint name to save/resume under"),
    rebase_checkpoint: bool = typer.Option(False, "--rebase-checkpoint", help="Force resume at the same step index despite a workflow definition change"),
    allow: Optional[List[str]] = typer.Option(None, "--allow", help="Permission pattern to allow (e.g., 'read:*', 'bash:git *'). Can be repeated."),
    deny: Optional[List[str]] = typer.Option(None, "--deny", help="Permission pattern to deny (e.g., 'bash:rm *'). Can be repeated."),
    permissions: Optional[str] = typer.Option(None, "--permissions", help="Permission file path (YAML or JSON) with allow/deny rules"),
    permission_default: Optional[str] = typer.Option(None, "--permission-default", help="Default action for unmatched patterns: allow, deny, ask (default: ask)"),
):
    """Run a workflow.
    
    Use --var key=value to pass variables to YAML workflows.
    Use --dry-run to preview job workflows without executing.
    Use --resume to continue an interrupted run from its last checkpoint.
    Can be specified multiple times.
    
    Example:
        praisonai workflow run my_workflow.yaml --var topic="AI Tools"
        praisonai workflow run release-notes.md --resume
    """
    from praisonai_code._wrapper_bridge import run_wrapper_command

    if allow or deny or permissions or permission_default:
        from praisonai_code.cli.commands.run import _parse_permissions
        from praisonai_code.cli.features._approval_bridge import apply_user_permissions
        apply_user_permissions(_parse_permissions(allow, deny, permissions, permission_default), ctx)

    from praisonai_code.cli.features._approval_bridge import note_ignored_file_permissions
    note_ignored_file_permissions(file)

    if any(arg == "--tool-timeout" or arg.startswith("--tool-timeout=") for arg in ctx.args):
        typer.echo("Warning: workflow run does not apply --tool-timeout.", err=True)

    argv = ['workflow', 'run', file]
    # Pass through extra args (includes --var arguments and custom flags)
    argv.extend(ctx.args)
    if model:
        argv.extend(['--model', model])
    if verbose:
        argv.append('--verbose')
    if dry_run:
        argv.append('--dry-run')
    if resume:
        argv.append('--resume')
    if checkpoint:
        argv.extend(['--checkpoint', checkpoint])
    if rebase_checkpoint:
        argv.append('--rebase-checkpoint')
    
    run_wrapper_command(argv, feature="workflow")


@app.command("checkpoints")
def workflow_checkpoints(
    delete: str = typer.Option(None, "--delete", help="Delete the named checkpoint"),
):
    """List saved workflow checkpoints, or delete one with --delete."""
    from praisonai_code._wrapper_bridge import run_wrapper_command

    argv = ['workflow', 'checkpoints']
    if delete:
        argv.extend(['--delete', delete])

    run_wrapper_command(argv, feature="workflow")


@app.command("list")
def workflow_list():
    """List available workflows."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['workflow', 'list']
    
    run_wrapper_command(argv, feature="workflow")


@app.command("validate")
def workflow_validate(
    file: str = typer.Argument(..., help="Workflow file path"),
):
    """Validate a workflow file."""
    from praisonai_code._wrapper_bridge import run_wrapper_command

    argv = ['workflow', 'validate', file]

    run_wrapper_command(argv, feature="workflow")


@app.command("show")
def workflow_show(name: str = typer.Argument(..., help="Name of a workflow in .praison/workflows/")):
    """Show the steps of a workflow."""
    from praisonai_code._wrapper_bridge import run_wrapper_command

    run_wrapper_command(['workflow', 'show', name], feature="workflow")


def _write_workflow(action: str, argv: list) -> None:
    """Let ``WorkflowHandler`` write a YAML file.

    Called directly, because the options of the older command line include an
    ``--output`` with another meaning.
    """
    from praisonai_code._wrapper_bridge import import_wrapper_module, wrapper_available

    if not wrapper_available():
        typer.echo("workflow requires the full wrapper. Install the full wrapper: pip install praisonai", err=True)
        raise typer.Exit(1)
    handler = import_wrapper_module("praisonai.cli.features.workflow").WorkflowHandler()
    if not getattr(handler, action)(argv):
        raise typer.Exit(1)


@app.command("template")
def workflow_template(
    template: str = typer.Argument(..., help="simple, routing, parallel, loop, evaluator-optimizer or model-routing"),
    output: str = typer.Option(None, "--output", "-o", help="File to write (default: TEMPLATE_workflow.yaml)"),
):
    """Write a YAML workflow from a template."""
    _write_workflow("action_create", ['--template', template, *(['--output', output] if output else [])])


@app.command("auto")
def workflow_auto(
    topic: str = typer.Argument(..., help="What the workflow is for"),
    pattern: str = typer.Option("sequential", "--pattern", help="sequential, routing, parallel, loop, orchestrator-workers or evaluator-optimizer"),
    output: str = typer.Option(None, "--output", "-o", help="File to write (default: named after the topic)"),
    workflow_type: str = typer.Option("agent", "--type", help="agent or job"),
    judge: bool = typer.Option(False, "--judge", help="Add a judge step (only with --type job)"),
    approve: bool = typer.Option(False, "--approve", help="Add an approval step (only with --type job)"),
):
    """Let a model write a YAML workflow for a topic."""
    from praisonai_code.cli.legacy.env_security import load_env_after_rules

    load_env_after_rules()  # the other workflow commands do not call a model here
    argv = [topic, '--pattern', pattern, '--type', workflow_type]
    if output:
        argv.extend(['--output', output])
    if judge:
        argv.append('--judge')
    if approve:
        argv.append('--approve')
    _write_workflow("action_auto", argv)


@app.command("create")
def workflow_create(
    name: str = typer.Argument(None, help="Workflow name"),
    template: str = typer.Option(None, "--template", "-t", help="Write a YAML file from this template instead"),
    output: str = typer.Option(None, "--output", "-o", help="File to write with --template"),
):
    """Create a new workflow in .praison/workflows/, or a YAML file with --template."""
    if template:
        workflow_template(template, output or (f"{name}.yaml" if name else None))
        return
    if not name:
        typer.echo("Error: give a workflow name or --template", err=True)
        raise typer.Exit(2)

    from praisonai_code._wrapper_bridge import run_wrapper_command

    run_wrapper_command(['workflow', 'create', name], feature="workflow")
