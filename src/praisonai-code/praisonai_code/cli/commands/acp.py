"""
ACP command group for PraisonAI CLI.

Wraps existing ACP functionality from features/acp.py.
Provides Agent Client Protocol server for IDE integration.
"""

from typing import List, Optional

import typer

from ..output.console import get_output_controller

app = typer.Typer(help="Agent Client Protocol server")


@app.callback(invoke_without_command=True)
def acp_main(
    ctx: typer.Context,
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace root directory"),
    agent: str = typer.Option("default", "--agent", "-a", help="Not supported yet: only the built-in agent, 'default'"),
    agents_file: Optional[str] = typer.Option(None, "--agents", help="Not supported yet"),
    router: bool = typer.Option(False, "--router", help="Not supported yet"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    resume: Optional[str] = typer.Option(None, "--resume", "-r", help="Continue the saved session with this ID"),
    last: bool = typer.Option(False, "--last", help="Continue the last session of the project folder"),
    approve: str = typer.Option("manual", "--approve", help="Approval mode: manual, auto, scoped"),
    read_only: bool = typer.Option(True, "--read-only/--allow-write", help="Read-only mode"),
    allow_shell: bool = typer.Option(False, "--allow-shell", help="Allow shell command execution"),
    allow_network: bool = typer.Option(False, "--allow-network", help="Allow network requests"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug logging"),
    profile: Optional[str] = typer.Option(None, "--profile", help="Not supported yet"),
    allow: Optional[List[str]] = typer.Option(None, "--allow", help="Permission pattern to allow (e.g., 'read:*', 'bash:git *'). Can be repeated."),
    deny: Optional[List[str]] = typer.Option(None, "--deny", help="Permission pattern to deny (e.g., 'bash:rm *'). Can be repeated."),
    permissions: Optional[str] = typer.Option(None, "--permissions", help="Permission file path (YAML or JSON) with allow/deny rules"),
    permission_default: Optional[str] = typer.Option(None, "--permission-default", help="Default action for unmatched patterns: allow, deny, ask (default: ask)"),
    max_tool_calls: Optional[int] = typer.Option(None, "--max-tool-calls", min=1, help="Maximum tool calls per prompt (default: 10)"),
):
    """Start ACP server for IDE integration.
    
    DEPRECATED: Use `praisonai serve acp` instead.
    """
    import sys
    
    # Print deprecation warning
    print("\n\033[93m⚠ DEPRECATION WARNING:\033[0m", file=sys.stderr)
    print("\033[93m'praisonai acp' is deprecated and will be removed in a future version.\033[0m", file=sys.stderr)
    print("\033[93mPlease use 'praisonai serve acp' instead.\033[0m\n", file=sys.stderr)
    
    if allow or deny or permissions or permission_default:
        from praisonai_code.cli.commands.run import _parse_permissions
        from praisonai_code.cli.features._approval_bridge import apply_user_permissions
        apply_user_permissions(_parse_permissions(allow, deny, permissions, permission_default), ctx)
    from praisonai_code.cli.features._approval_bridge import check_user_permissions
    check_user_permissions()

    # Build args for existing handler
    args = [
        "--workspace", workspace,
        "--agent", agent,
        "--approve", approve,
    ]
    
    if agents_file:
        args.extend(["--agents", agents_file])
    if router:
        args.append("--router")
    if model:
        args.extend(["--model", model])
    if resume:
        args.extend(["--resume", resume])
    if last:
        args.append("--last")
    if not read_only:
        args.append("--allow-write")
    if allow_shell:
        args.append("--allow-shell")
    if allow_network:
        args.append("--allow-network")
    if debug:
        args.append("--debug")
    if profile:
        args.extend(["--profile", profile])
    if max_tool_calls is not None:
        args.extend(["--max-tool-calls", str(max_tool_calls)])
    
    try:
        # The ACP handler stays in the praisonai wrapper (its dependency
        # `praisonai.acp.serve` lives there), so reach it through the wrapper
        # bridge, the same pattern used for `recipe` in legacy/praison_ai.py.
        from praisonai_code._wrapper_bridge import import_wrapper_module

        run_acp_command = import_wrapper_module("praisonai.cli.features.acp").run_acp_command
        exit_code = run_acp_command(args)
        raise typer.Exit(exit_code)
    except ImportError as e:
        output = get_output_controller()
        output.print_error(f"ACP module not available: {e}")
        raise typer.Exit(4)
