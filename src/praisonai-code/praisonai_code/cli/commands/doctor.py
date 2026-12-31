"""
Doctor command group for PraisonAI CLI.

Wraps existing doctor functionality from features/doctor/.
Provides health checks and diagnostics.
"""

from math import isfinite
from typing import Optional

import typer

from ..output.console import get_output_controller

app = typer.Typer(help="Health checks and diagnostics")


@app.callback(invoke_without_command=True)
def doctor_main(
    ctx: typer.Context,
    quick: bool = typer.Option(False, "--quick", help="Fast env-only checks (alias for 'doctor env')"),
    live: bool = typer.Option(False, "--live", help="Include live provider pings (validate keys, not just presence)"),
    deep: bool = typer.Option(False, "--deep", help="Enable deeper probes"),
    strict: bool = typer.Option(False, "--strict", help="Treat warnings as failures"),
    json_output: bool = typer.Option(False, "--json", help="Output machine-readable JSON"),
    timeout: Optional[float] = typer.Option(
        None, "--timeout", help="Per-check timeout in seconds for the full report or --quick (default: 10)"
    ),
    only: Optional[str] = typer.Option(None, "--only", help="Only run these check IDs (comma-separated)"),
    skip: Optional[str] = typer.Option(None, "--skip", help="Skip these check IDs (comma-separated)"),
    list_checks: bool = typer.Option(False, "--list-checks", help="List the check IDs"),
    output_format: Optional[str] = typer.Option(None, "--format", help="Output format: text or json"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Write the report to a file"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Minimal output"),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colors"),
):
    """Run a full setup report when no subcommand is given.

    ``praisonai doctor`` (no subcommand) now runs a comprehensive first-run /
    operator troubleshooting report instead of failing with "Missing command".
    Use ``praisonai doctor env`` (or ``--quick``) for the fast, CI-friendly path.
    """
    if ctx.invoked_subcommand is not None:
        if timeout is not None:
            raise typer.BadParameter("use with the full report or --quick", param_hint="--timeout")
        if quick:
            raise typer.BadParameter("cannot be used with a subcommand", param_hint="--quick")
        for name, value in (
            ("--only", only), ("--skip", skip), ("--output", output_file), ("--format", output_format),
            ("--live", live or None), ("--deep", deep or None), ("--strict", strict or None),
            ("--json", json_output or None), ("--list-checks", list_checks or None), ("--quiet", quiet or None),
            ("--no-color", no_color or None),
        ):
            if value is not None:
                raise typer.BadParameter("write it after the name of the subcommand", param_hint=name)
        return

    args: list = []
    if quick:
        args.append("env")
    if live:
        args.append("--live")
    if deep:
        args.append("--deep")
    if strict:
        args.append("--strict")
    if json_output:
        args.append("--json")
    if timeout is not None:
        if not isfinite(timeout) or timeout <= 0:
            raise typer.BadParameter("must be a positive finite number", param_hint="--timeout")
        args.extend(["--timeout", str(timeout)])
    for name, value in (("--only", only), ("--skip", skip), ("--output", output_file), ("--format", output_format)):
        if value is not None:
            args.extend([name, value])
    for name, value in (("--list-checks", list_checks), ("--quiet", quiet), ("--no-color", no_color)):
        if value:
            args.append(name)
    raise typer.Exit(_run_doctor(args))


def _run_doctor(args: list) -> int:
    """Run doctor command with args."""
    try:
        from praisonai_code.cli.features.doctor.handler import DoctorHandler
        handler = DoctorHandler()
        # DoctorHandler uses execute(action, action_args) pattern
        action = args[0] if args else None
        action_args = args[1:] if len(args) > 1 else []
        return handler.execute(action, action_args)
    except ImportError as e:
        output = get_output_controller()
        output.print_error(f"Doctor module not available: {e}")
        return 4
    except Exception as e:
        output = get_output_controller()
        output.print_error(f"Doctor command failed: {e}")
        return 1


# name: (arguments of DoctorHandler, help). The handler parses the options.
_CHECKS = {
    "env": (["env"], "Check environment variables."),
    "config": (["config"], "Validate configuration files."),
    "tools": (["tools"], "Check tool availability and dependencies."),
    "bots": (["bots"], "Check bot and gateway configuration."),
    "db": (["db"], "Check database drivers and connectivity."),
    "mcp": (["mcp"], "Check MCP server connectivity and health."),
    "obs": (["obs"], "Check observability providers."),
    "skills": (["skills"], "Check skills capabilities and requirements."),
    "memory": (["memory"], "Check memory storage and sessions."),
    "permissions": (["permissions"], "Check permissions of the folders in use."),
    "network": (["network"], "Check network connectivity."),
    "performance": (["performance"], "Check performance metrics."),
    "packaging": (["packaging"], "Check packaging and entry points."),
    "selftest": (["selftest"], "Run self-test."),
    "ci": (["ci"], "Run all fast checks and print JSON, for build servers."),
    "docker": (["--only", "docker_available"], "Check Docker installation."),
    "llm-providers": (
        ["--only", "openai_api_key,anthropic_api_key,google_api_key,model_env_vars,network_openai_base_url"],
        "Check LLM providers configuration.",
    ),
    "memory-store": (["memory"], "Same as 'memory'."),
    "metadata-store": (["db"], "Same as 'db'."),
}


def _run_check(ctx: typer.Context) -> None:
    raise typer.Exit(_run_doctor([*_CHECKS[ctx.info_name][0], *ctx.args]))


for _name, (_, _help) in _CHECKS.items():
    # The handler prints the help too, because it knows the options.
    app.command(
        _name,
        help=_help,
        context_settings={"allow_extra_args": True, "ignore_unknown_options": True, "help_option_names": []},
    )(_run_check)


@app.command("cleanup")
def doctor_cleanup(
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Show what would be removed without removing"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation prompt"),
):
    """
    Clean up stale package artifacts that can cause import errors.
    
    This removes stale praisonaiagents directories from site-packages that
    lack an __init__.py file (namespace package artifacts).
    
    Examples:
        praisonai doctor cleanup           # Show what would be removed
        praisonai doctor cleanup --execute # Actually remove stale artifacts
    """
    import os
    import site
    import shutil
    
    output = get_output_controller()
    
    stale_dirs = []
    
    # Check all site-packages directories
    try:
        site_packages = site.getsitepackages()
    except AttributeError:
        site_packages = []
    
    # Also check user site-packages
    user_site = site.getusersitepackages() if hasattr(site, 'getusersitepackages') else None
    if user_site:
        site_packages = list(site_packages) + [user_site]
    
    for sp in site_packages:
        praisonai_dir = os.path.join(sp, 'praisonaiagents')
        if os.path.isdir(praisonai_dir):
            init_path = os.path.join(praisonai_dir, '__init__.py')
            if not os.path.exists(init_path):
                stale_dirs.append(praisonai_dir)
    
    if not stale_dirs:
        output.print_success("No stale package artifacts found. Environment is clean.")
        raise typer.Exit(0)
    
    output.print_warning(f"Found {len(stale_dirs)} stale praisonaiagents directory(ies):")
    for d in stale_dirs:
        output.console.print(f"  • {d}")
    
    if dry_run:
        output.console.print("\n[dim]Run with --execute to remove these directories.[/dim]")
        raise typer.Exit(0)
    
    # Confirm before removing
    if not force:
        confirm = typer.confirm("\nRemove these directories?")
        if not confirm:
            output.print_info("Aborted.")
            raise typer.Exit(0)
    
    # Remove stale directories
    removed = 0
    for d in stale_dirs:
        try:
            shutil.rmtree(d)
            output.print_success(f"Removed: {d}")
            removed += 1
        except Exception as e:
            output.print_error(f"Failed to remove {d}: {e}")
    
    if removed == len(stale_dirs):
        output.print_success(f"\nSuccessfully cleaned up {removed} stale directory(ies).")
        output.console.print("[dim]Run 'pip install praisonaiagents' to reinstall if needed.[/dim]")
    else:
        output.print_warning(f"\nCleaned up {removed}/{len(stale_dirs)} directories.")
    
    raise typer.Exit(0 if removed == len(stale_dirs) else 1)


@app.command("runtime")
def doctor_runtime(
    team: str = typer.Option(None, "--team", help="Team YAML file to validate"),
    workflow: str = typer.Option(None, "--workflow", help="Workflow YAML file to validate (future)"),
    fix: bool = typer.Option(False, "--fix", help="Apply migration fixes automatically"),
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Show what would be fixed without applying changes"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
    deep: bool = typer.Option(False, "--deep", help="Enable deeper probes"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="Config file to check (default: search for agents.yaml)"),
):
    """Check runtime configuration and migrate legacy cli_backend settings."""
    args = ["runtime"]
    if team:
        args.extend(["--team", team])
    if workflow:
        args.extend(["--workflow", workflow])
    if fix:
        args.append("--fix")
    if not dry_run:
        args.append("--execute")
    if json_output:
        args.append("--json")
    if deep:
        args.append("--deep")
    if file:
        args.extend(["--file", file])
    raise typer.Exit(_run_doctor(args))


@app.command("fix")
def doctor_fix(
    dry_run: bool = typer.Option(True, "--dry-run/--execute", help="Show proposed changes without applying them (default: dry-run)"),
    no_backup: bool = typer.Option(False, "--no-backup", help="Skip creating backup files before applying fixes"),
    file: Optional[str] = typer.Option(None, "--file", "-f", help="Config file to fix (default: search for YAML files in the current directory)"),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Minimal output"),
):
    """
    Run safe auto-remediation for common setup issues.

    Dry-run by default: lists proposed changes without modifying anything.
    Use --execute to apply fixes (a .bak backup is created unless --no-backup).

    Scope (phase 1):
      • Remove the notes that earlier versions wrote next to cli_backend
        (migration_info and _migration_note); cli_backend itself stays

    Examples:
        praisonai doctor fix             # Dry-run: list proposed changes
        praisonai doctor fix --execute   # Apply safe fixes with backup
    """
    args = ["fix"]
    if not dry_run:
        args.append("--execute")
    if no_backup:
        args.append("--no-backup")
    if file:
        args.extend(["--file", file])
    if quiet:
        args.append("--quiet")
    raise typer.Exit(_run_doctor(args))


@app.command("troubleshoot")
def doctor_troubleshoot():
    """
    Show troubleshooting information for common import errors.
    
    This command provides detailed troubleshooting steps for:
    - ImportError: cannot import name 'Agent' from 'praisonaiagents'
    - ModuleNotFoundError: No module named 'praisonaiagents'
    - Other common environment issues
    """
    output = get_output_controller()
    
    output.console.print("[bold cyan]PraisonAI Import Troubleshooting Guide[/bold cyan]\n")
    
    # Provide troubleshooting steps
    output.console.print("[bold]If you're seeing import errors:[/bold]\n")
    
    output.console.print("1. [yellow]Check for stale package artifacts:[/yellow]")
    output.console.print("   praisonai doctor cleanup --execute\n")
    
    output.console.print("2. [yellow]Reinstall praisonaiagents:[/yellow]")
    output.console.print("   pip uninstall praisonaiagents -y")
    output.console.print("   pip install praisonaiagents\n")
    
    output.console.print("3. [yellow]Check installation location:[/yellow]")
    output.console.print("   pip show praisonaiagents\n")
    
    output.console.print("4. [yellow]Verify Python path:[/yellow]")
    output.console.print("   python -c \"import sys; print('\\n'.join(sys.path))\"\n")
    
    output.console.print("5. [yellow]For editable installs, reinstall from source:[/yellow]")
    output.console.print("   git clone https://github.com/MervinPraison/PraisonAI.git")
    output.console.print("   cd PraisonAI/src/praisonai-agents")
    output.console.print("   pip install -e .\n")
    
    output.console.print("[dim]For more help, visit: https://github.com/MervinPraison/PraisonAI[/dim]")
    
    raise typer.Exit(0)