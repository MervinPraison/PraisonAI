"""
Serve command group for PraisonAI CLI.

Provides unified server management for ALL PraisonAI server types.
All server commands are consolidated under `praisonai serve <type>`.

Server Types:
- agents: HTTP REST API for agents
- gateway: WebSocket multi-agent coordination
- mcp: MCP server (Model Context Protocol)
- acp: ACP server (Agent Client Protocol for IDEs)
- lsp: Language Server Protocol
- ui: Web UI (aiui)
- rag: RAG query server
- registry: Package registry server
- docs: Documentation preview server
- scheduler: Background job scheduler
- recipe: Recipe runner server
- a2a: Agent-to-Agent protocol
- a2u: Agent-to-User event stream
- jobs: Async jobs API server
- unified: All providers combined
- openai: OpenAI API compatibility layer
"""

from typing import Optional
import re

import typer

from ..output.console import get_output_controller

app = typer.Typer(
    help="Unified server management - start any PraisonAI server",
    no_args_is_help=False,
)

# Transports `praisonai serve mcp` can actually start. ``ToolsMCPServer`` in
# praisonaiagents only implements ``run_stdio()`` and ``run_sse()``, so these
# are the only two values this command can honour.
MCP_SUPPORTED_TRANSPORTS = ("stdio", "sse")

# Transports that are advertised elsewhere in the docs but that this command
# cannot serve. They are rejected explicitly instead of silently aliasing to
# SSE, which is a different wire protocol.
MCP_UNIMPLEMENTED_TRANSPORTS = {
    "http-stream": (
        "Streamable HTTP is not implemented by 'praisonai serve mcp'. "
        "Use 'praisonai mcp serve --transport http-stream' instead."
    ),
}


def _validate_mcp_transport(transport: str, output) -> None:
    """Reject unknown/unimplemented MCP transports before anything binds.

    Without this, every value other than the exact string ``"stdio"`` fell
    through to the SSE branch, so a typo such as ``--transport stido`` opened a
    listening socket instead of staying on the stdio pipe.
    """
    if transport in MCP_SUPPORTED_TRANSPORTS:
        return

    valid = ", ".join(MCP_SUPPORTED_TRANSPORTS)
    reason = MCP_UNIMPLEMENTED_TRANSPORTS.get(transport)
    if reason is not None:
        output.print_error(f"Unsupported transport: {transport!r}. {reason}")
    else:
        output.print_error(
            f"Invalid transport: {transport!r}. Valid transports are: {valid}."
        )
    raise typer.Exit(2)


@app.command("start")
def serve_start(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind to"),
    agents_file: Optional[str] = typer.Option(None, "--agents", "-a", help="Agents YAML file"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
    workers: int = typer.Option(1, "--workers", "-w", help="Number of workers"),
):
    """Start API server."""
    output = get_output_controller()
    
    # Build args for existing handler
    args = [
        "start",
        "--host", host,
        "--port", str(port),
        "--workers", str(workers),
    ]
    
    if agents_file:
        args.extend(["--agents", agents_file])
    if reload:
        args.append("--reload")
    
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output.print_error(f"Serve module not available: {e}")
        raise typer.Exit(4)


@app.command("stop")
def serve_stop():
    """Stop API server."""
    output = get_output_controller()
    
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        exit_code = handle_serve_command(["stop"])
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output.print_error(f"Serve module not available: {e}")
        raise typer.Exit(4)


@app.command("status")
def serve_status(
    json_output: bool = typer.Option(False, "--json", help="Output JSON"),
):
    """Show server status."""
    output = get_output_controller()
    
    args = ["status"]
    if json_output:
        args.append("--json")
    
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output.print_error(f"Serve module not available: {e}")
        raise typer.Exit(4)


@app.callback(invoke_without_command=True)
def serve_callback(ctx: typer.Context):
    """Show all available serve commands."""
    if ctx.invoked_subcommand is None:
        help_text = """
[bold cyan]PraisonAI Serve - Unified Server Management[/bold cyan]

Start any PraisonAI server with: praisonai serve <type>

[bold]Server Types:[/bold]
  [green]agents[/green]      HTTP REST API for agents (port 8000)
  [green]gateway[/green]     WebSocket multi-agent coordination (port 8765)
  [green]ui-gateway[/green]  Integrated UI-Gateway (Pattern C) (port 8765)
  [green]mcp[/green]         MCP server for Claude/Cursor (port 8080)
  [green]acp[/green]         Agent Client Protocol for IDEs (STDIO)
  [green]lsp[/green]         Language Server Protocol (STDIO)
  [green]ui[/green]          aiui web interface (port 8082)
  [green]rag[/green]         RAG query server (port 9000)
  [green]registry[/green]    Package registry server (port 7777)
  [green]docs[/green]        Documentation preview (port 3000)
  [green]scheduler[/green]   Background job scheduler
  [green]recipe[/green]      Recipe runner server (port 8765)
  [green]a2a[/green]         Agent-to-Agent protocol (port 8001)
  [green]a2u[/green]         Agent-to-User events (port 8002)
  [green]jobs[/green]        Async jobs API server (port 8005)
  [green]unified[/green]     All providers combined (port 8765)
  [green]openai[/green]      OpenAI API compatibility layer (port 8765)

[bold]Management:[/bold]
  [yellow]start[/yellow]       Start legacy API server
  [yellow]stop[/yellow]        Stop running server
  [yellow]status[/yellow]      Show server status

[bold]Examples:[/bold]
  praisonai serve agents --port 8000
  praisonai serve gateway --port 8765
  praisonai serve mcp --transport sse
  praisonai serve unified

[bold]Discovery:[/bold]
  All HTTP servers expose /__praisonai__/discovery for endpoint discovery.
"""
        try:
            from rich import print as rprint
            rprint(help_text)
        except ImportError:
            plain = re.sub(r'\[/?[^\]]+\]', '', help_text)
            print(plain)


# =============================================================================
# UNIFIED SERVER COMMANDS - All server types under `praisonai serve <type>`
# =============================================================================

@app.command("agents")
def serve_agents(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind to"),
    file: str = typer.Option("agents.yaml", "--file", "-f", help="Agents YAML file"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key for authentication"),
):
    """Start agents as HTTP REST API server.
    
    Examples:
        praisonai serve agents
        praisonai serve agents --file my-agents.yaml --port 8000
    """
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        args = ["agents", "--host", host, "--port", str(port), "--file", file]
        if reload:
            args.append("--reload")
        if api_key:
            args.extend(["--api-key", api_key])
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output = get_output_controller()
        output.print_error(f"Serve module not available: {e}")
        raise typer.Exit(4)


@app.command("gateway")
def serve_gateway(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8765, "--port", "-p", help="Port to bind to"),
    agents_file: Optional[str] = typer.Option(None, "--agents", "-a", help="Agents YAML file"),
):
    """Start WebSocket gateway for multi-agent coordination.
    
    The gateway provides real-time bidirectional communication for
    multi-agent systems with session management.
    
    Examples:
        praisonai serve gateway
        praisonai serve gateway --port 8765 --agents agents.yaml
    """
    output = get_output_controller()
    
    try:
        from praisonai_code._bot_bridge import import_bot_module

        _mod = import_bot_module("praisonai_bot.cli.features.gateway")
        GatewayHandler = getattr(_mod, "GatewayHandler")
        handler = GatewayHandler()
        # ``start`` returns a sysexits-based exit code (0 OK, 75 restart,
        # 78 fatal config) so supervisors react correctly; propagate it
        # instead of swallowing fatal/transient failures as success (#2437).
        exit_code = handler.start(host=host, port=port, agent_file=agents_file)
        raise typer.Exit(exit_code or 0)
    except ImportError as e:
        output.print_error(f"Gateway module not available: {e}")
        output.print("Install with: pip install praisonai-bot[gateway]")
        raise typer.Exit(4)


@app.command("mcp")
def serve_mcp(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8080, "--port", "-p", help="Port to bind to"),
    transport: str = typer.Option("stdio", "--transport", "-T", help="Transport: stdio, sse"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Server name from config"),
):
    """Start MCP server (Model Context Protocol).
    
    Exposes tools to Claude Desktop, Cursor, and other MCP clients.
    
    Examples:
        praisonai serve mcp --transport stdio
        praisonai serve mcp --transport sse --port 8080
        praisonai serve mcp --name my-server
    """
    output = get_output_controller()

    # Validate before any branch can bind a socket: an unrecognised value must
    # never be treated as "not stdio, therefore SSE".
    _validate_mcp_transport(transport, output)

    if name:
        # Run configured server
        try:
            from ..configuration.loader import get_config_loader
            loader = get_config_loader()
            config = loader.load()
            
            if name not in config.mcp.servers:
                output.print_error(f"Server not found: {name}")
                raise typer.Exit(1)
            
            server = config.mcp.servers[name]
            import subprocess
            import os
            import sys
            
            cmd = [server.command] + server.args
            env = os.environ.copy()
            if server.env:
                env.update(server.env)
            
            output.print_info(f"Starting MCP server: {name}")
            output.print(f"  Command: {server.command} {' '.join(server.args)}")
            output.print(f"  Transport: {transport}")
            
            if transport == "stdio":
                proc = subprocess.Popen(cmd, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr, env=env)
                proc.wait()
            else:  # transport == "sse", guaranteed by _validate_mcp_transport
                from praisonaiagents.mcp import MCP, ToolsMCPServer
                mcp = MCP.from_config({"command": server.command, "args": server.args,
                                       "env": server.env, "timeout": 60}, name=name)
                tools = mcp.get_tools()
                output.print(f"  Exposing {len(tools)} tools via {transport}")
                mcp_server = ToolsMCPServer(name=name, tools=tools)
                mcp_server.run_sse(host=host, port=port)
                
        except ImportError as e:
            output.print_error(f"MCP module not available: {e}")
            output.print("Install with: pip install praisonaiagents[mcp]")
            raise typer.Exit(4)
    else:
        # Start default MCP server
        try:
            from praisonaiagents.mcp import ToolsMCPServer
            output.print_info(f"Starting MCP server on {host}:{port}")
            output.print(f"  Transport: {transport}")
            
            mcp_server = ToolsMCPServer(name="praisonai-mcp")
            if transport == "stdio":
                mcp_server.run()
            else:  # transport == "sse", guaranteed by _validate_mcp_transport
                mcp_server.run_sse(host=host, port=port)
        except ImportError as e:
            output.print_error(f"MCP module not available: {e}")
            output.print("Install with: pip install praisonaiagents[mcp]")
            raise typer.Exit(4)


@app.command("acp")
def serve_acp(
    workspace: str = typer.Option(".", "--workspace", "-w", help="Workspace root directory"),
    agent: str = typer.Option("default", "--agent", "-a", help="Agent name or config file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug logging"),
):
    """Start ACP server (Agent Client Protocol for IDEs).
    
    Provides IDE integration for Windsurf, Cursor, and other editors.
    
    Examples:
        praisonai serve acp
        praisonai serve acp --workspace ./my-project
        praisonai serve acp --model gpt-4o
    """
    output = get_output_controller()
    
    try:
        # The ACP handler stays in the praisonai wrapper (its dependency
        # `praisonai.acp.serve` lives there), so reach it through the wrapper
        # bridge, the same pattern used for `recipe` in legacy/praison_ai.py.
        from praisonai_code._wrapper_bridge import import_wrapper_module

        ACPHandler = import_wrapper_module("praisonai.cli.features.acp").ACPHandler
        args_list = ["--workspace", workspace, "--agent", agent]
        if model:
            args_list.extend(["--model", model])
        if debug:
            args_list.append("--debug")
        
        import argparse
        parser = argparse.ArgumentParser()
        ACPHandler.add_arguments(parser)
        args = parser.parse_args(args_list)
        exit_code = ACPHandler.handle(args)
        raise typer.Exit(exit_code)
    except ImportError as e:
        output.print_error(f"ACP module not available: {e}")
        output.print("Install with: pip install praisonai[acp]")
        raise typer.Exit(4)


@app.command("lsp")
def serve_lsp(
    language: str = typer.Option("python", "--language", "-l", help="Language server type"),
):
    """Start Language Server Protocol server.
    
    Examples:
        praisonai serve lsp
        praisonai serve lsp --language python
    """
    output = get_output_controller()
    
    try:
        from praisonai_code.cli.features.lsp_cli import handle_lsp_command
        import argparse
        args = argparse.Namespace(lsp_command="start", language=language)
        handle_lsp_command(args)
    except ImportError as e:
        output.print_error(f"LSP module not available: {e}")
        raise typer.Exit(4)


@app.command("ui")
def serve_ui(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8082, "--port", "-p", help="Port to bind to"),
    ui_type: str = typer.Option("agents", "--type", "-t", help="UI type: agents, chat, code, realtime"),
):
    """Start aiui web UI server.
    
    Examples:
        praisonai serve ui
        praisonai serve ui --type chat --port 8084
        praisonai serve ui --type code --port 8086
    """
    output = get_output_controller()
    
    try:
        from .ui import _launch_aiui_app
        _launch_aiui_app(f"ui_{ui_type}", f"ui_{ui_type}", port, host, None, False, ui_type)
    except ImportError as e:
        output.print_error(f"UI module not available: {e}")
        output.print("Install with: pip install praisonai[ui]")
        raise typer.Exit(4)


def _load_gateway_agents(agents_file: str, output):
    """Load an agents YAML file into a list of ``Agent`` objects.

    The integrated gateway host forwards ``agents`` (a parsed list) to
    ``configure_host``; it does not accept a file path. Parse the YAML here and
    fail loudly (exit 2) on a missing/malformed/empty file rather than silently
    starting an empty gateway.
    """
    import os
    import yaml

    if not os.path.exists(agents_file):
        output.print_error(f"Agent file not found: {agents_file}")
        raise typer.Exit(2)
    try:
        with open(agents_file, "r") as f:
            config = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        output.print_error(f"Could not read agent file {agents_file}: {e}")
        raise typer.Exit(2)

    agents_cfg = config.get("agents") if isinstance(config, dict) else None
    if not isinstance(agents_cfg, list) or not agents_cfg:
        output.print_error(f"Agent file {agents_file} has no 'agents' list")
        raise typer.Exit(2)

    from praisonaiagents import Agent

    agents = []
    for entry in agents_cfg:
        if not isinstance(entry, dict):
            output.print_error(
                f"Agent file {agents_file} contains a non-mapping agent entry"
            )
            raise typer.Exit(2)
        agents.append(
            Agent(
                name=entry.get("name", "agent"),
                instructions=entry.get("instructions", ""),
                llm=entry.get("llm"),
            )
        )
    return agents


@app.command("ui-gateway")
def serve_ui_gateway(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8765, "--port", "-p", help="Port to bind to"),
    title: str = typer.Option("PraisonAI", "--title", "-t", help="Application title"),
    style: str = typer.Option("app", "--style", "-s", help="UI style: app (default; Chat + Canvas), dashboard, chat"),
    agents_file: Optional[str] = typer.Option(None, "--agents", "-a", help="Agents YAML file"),
):
    """Start integrated UI-Gateway (Pattern C) - aiui with backend bridges.
    
    Combines PraisonAI host integration with AIUIGateway for unified dashboard + chat.
    
    Examples:
        praisonai serve ui-gateway
        praisonai serve ui-gateway --style chat --port 8765
        praisonai serve ui-gateway --agents agents.yaml --title "My App"
    """
    output = get_output_controller()
    
    try:
        from praisonai_code._bot_bridge import import_bot_module

        _mod = import_bot_module("praisonai_bot.integration.gateway_host")
        run_integrated_gateway = getattr(_mod, "run_integrated_gateway")
        kwargs = dict(host=host, port=port, title=title, style=style)
        # `--agents` was declared (and used in this command's own docstring
        # example) but never forwarded. The gateway host forwards **kwargs to
        # ``configure_host``, which accepts a parsed ``agents`` list (not a
        # file path), so load the YAML here and pass ``agents=[...]``.
        if agents_file:
            kwargs["agents"] = _load_gateway_agents(agents_file, output)
        run_integrated_gateway(**kwargs)
    except ImportError as e:
        output.print_error(f"UI-Gateway module not available: {e}")
        output.print("Install with: pip install praisonai-bot[gateway]")
        raise typer.Exit(4)
    except Exception as e:
        output.print_error(f"Failed to start UI-Gateway: {e}")
        raise typer.Exit(1)


@app.command("rag")
def serve_rag(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(9000, "--port", "-p", help="Port to bind to"),
    collection: str = typer.Option("default", "--collection", "-c", help="Collection name"),
):
    """Start RAG query server.
    
    Examples:
        praisonai serve rag
        praisonai serve rag --collection research --port 9000
    """
    output = get_output_controller()
    
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module

        _mod = import_wrapper_module("praisonai.cli.commands.rag")
        _mod._run_rag_server(host=host, port=port, collection=collection)
    except typer.Exit:
        raise
    except ImportError as e:
        output.print_error(f"RAG module not available: {e}")
        raise typer.Exit(4)
    except Exception as e:
        output.print_error(f"Failed to start RAG server: {e}")
        raise typer.Exit(1)


@app.command("registry")
def serve_registry(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(7777, "--port", "-p", help="Port to bind to"),
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Authentication token"),
    read_only: bool = typer.Option(False, "--read-only", help="Read-only mode"),
):
    """Start package registry server.
    
    Examples:
        praisonai serve registry
        praisonai serve registry --port 7777 --token mysecret
    """
    output = get_output_controller()
    
    try:
        from praisonai_code.cli.features.registry import RegistryHandler
        handler = RegistryHandler()
        args = ["--host", host, "--port", str(port)]
        if token:
            args.extend(["--token", token])
        if read_only:
            args.append("--read-only")
        exit_code = handler.cmd_serve(args)
        raise typer.Exit(exit_code)
    except ImportError as e:
        output.print_error(f"Registry module not available: {e}")
        raise typer.Exit(4)


@app.command("docs")
def serve_docs(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(3000, "--port", "-p", help="Port to bind to"),
    path: str = typer.Option(".", "--path", help="Documentation path"),
):
    """Start documentation preview server.
    
    Examples:
        praisonai serve docs
        praisonai serve docs --port 3000 --path ./docs
    """
    output = get_output_controller()
    
    try:
        from .docs import docs_serve
        docs_serve(host=host, port=port, path=path)
    except ImportError as e:
        output.print_error(f"Docs module not available: {e}")
        raise typer.Exit(4)
    except Exception as e:
        output.print_error(f"Failed to start docs server: {e}")
        raise typer.Exit(1)


@app.command("scheduler")
def serve_scheduler(
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Scheduler config file"),
    daemon: bool = typer.Option(False, "--daemon", "-d", help="Run as daemon"),
):
    """Start background job scheduler.
    
    Examples:
        praisonai serve scheduler
        praisonai serve scheduler --config schedule.yaml --daemon
    """
    output = get_output_controller()
    
    try:
        from .schedule import schedule_start
        schedule_start(config=config, daemon=daemon)
    except ImportError as e:
        output.print_error(f"Scheduler module not available: {e}")
        raise typer.Exit(4)
    except Exception as e:
        output.print_error(f"Failed to start scheduler: {e}")
        raise typer.Exit(1)


@app.command("recipe")
def serve_recipe(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8765, "--port", "-p", help="Port to bind to"),
    recipe: Optional[str] = typer.Option(None, "--recipe", "-r", help="Recipe name to execute"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Config file path"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start recipe runner server.
    
    Examples:
        praisonai serve recipe
        praisonai serve recipe --port 8765 --reload
    """
    output = get_output_controller()
    try:
        if config or reload:
            from praisonai_code._wrapper_bridge import import_wrapper_module

            _mod = import_wrapper_module("praisonai.cli.features.serve")
            handle_serve_command = getattr(_mod, "handle_serve_command")
            args = ["recipe", "--host", host, "--port", str(port)]
            if recipe:
                args.extend(["--recipe", recipe])
            if config:
                args.extend(["--config", config])
            if reload:
                args.append("--reload")
            raise typer.Exit(handle_serve_command(args) or 0)
        if not recipe:
            output.print_error("A recipe name is required (e.g. --recipe my-recipe)")
            raise typer.Exit(2)
        from praisonai_code._bot_bridge import import_bot_module

        recipe_mod = import_bot_module("praisonai_bot.cli.features.recipe_gateway")
        exit_code = recipe_mod.run_recipe_gateway(
            host=host, port=port, recipe_name=recipe
        )
        raise typer.Exit(exit_code)
    except typer.Exit:
        raise
    except ImportError as e:
        output.print_error(f"Recipe serve module not available: {e}")
        raise typer.Exit(4)


@app.command("a2a")
def serve_a2a(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8001, "--port", "-p", help="Port to bind to"),
    file: str = typer.Option("agents.yaml", "--file", "-f", help="Agents YAML file"),
):
    """Start Agent-to-Agent protocol server.
    
    Enables agent-to-agent communication via JSON-RPC.
    
    Examples:
        praisonai serve a2a
        praisonai serve a2a --port 8001
    """
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        args = ["a2a", "--host", host, "--port", str(port), "--file", file]
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output = get_output_controller()
        output.print_error(f"A2A serve module not available: {e}")
        raise typer.Exit(4)


@app.command("a2u")
def serve_a2u(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8002, "--port", "-p", help="Port to bind to"),
):
    """Start Agent-to-User event stream server.
    
    Provides SSE event streaming for UI integration.
    
    Examples:
        praisonai serve a2u
        praisonai serve a2u --port 8002
    """
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        args = ["a2u", "--host", host, "--port", str(port)]
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output = get_output_controller()
        output.print_error(f"A2U serve module not available: {e}")
        raise typer.Exit(4)


@app.command("jobs")
def serve_jobs(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8005, "--port", "-p", help="Port to bind to"),
    db: Optional[str] = typer.Option(None, "--db", help="SQLite path for job persistence"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start the async jobs API server.

    Exposes POST /api/v1/runs plus status/result/cancel and SSE stream for
    long-running agent tasks.

    Examples:
        praisonai serve jobs
        praisonai serve jobs --port 8005 --db /var/lib/praisonai/jobs.db
    """
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        args = ["jobs", "--host", host, "--port", str(port)]
        if db:
            args.extend(["--db", db])
        if reload:
            args.append("--reload")
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output = get_output_controller()
        output.print_error(f"Jobs serve module not available: {e}")
        raise typer.Exit(4)


@app.command("unified")
def serve_unified(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8765, "--port", "-p", help="Port to bind to"),
    file: str = typer.Option("agents.yaml", "--file", "-f", help="Agents YAML file"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start unified server with all providers.
    
    Combines agents-api, recipe, mcp, a2a, and a2u in one server.
    
    Examples:
        praisonai serve unified
        praisonai serve unified --port 8765 --reload
    """
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        handle_serve_command = getattr(_mod, 'handle_serve_command')
        args = ["unified", "--host", host, "--port", str(port), "--file", file]
        if reload:
            args.append("--reload")
        exit_code = handle_serve_command(args)
        raise typer.Exit(exit_code)
    except (ImportError, AttributeError) as e:
        output = get_output_controller()
        output.print_error(f"Unified serve module not available: {e}")
        raise typer.Exit(4)


@app.command("openai")
def serve_openai(
    host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to"),
    port: int = typer.Option(8765, "--port", "-p", help="Port to bind to"),
    agents_url: str = typer.Option("http://127.0.0.1:8000", "--agents-url", help="URL of the running Agents API server"),
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key for authentication"),
    reload: bool = typer.Option(False, "--reload", help="Enable auto-reload"),
):
    """Start OpenAI API compatibility server.
    
    Provides OpenAI-compatible endpoints like /v1/chat/completions for
    drop-in compatibility with OpenAI client libraries.
    
    Examples:
        praisonai serve openai
        praisonai serve openai --port 8765 --api-key mykey
    """
    output = get_output_controller()
    
    try:
        import uvicorn
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.endpoints.providers')
        OpenAICompatProvider = getattr(_mod, 'OpenAICompatProvider')
        AgentsAPIProvider = getattr(_mod, 'AgentsAPIProvider')
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.endpoints.server')
        create_unified_app = getattr(_mod, 'create_unified_app')
        mount_provider_routes = getattr(_mod, 'mount_provider_routes')
        from praisonai_code._wrapper_bridge import import_wrapper_module
        _mod = import_wrapper_module('praisonai.cli.features.serve')
        _install_api_key_middleware = getattr(_mod, '_install_api_key_middleware')
        
        from praisonaiagents.agent.launch_security import require_bind_token
        from praisonaiagents.agent.origin_guard import guard_loopback_requests

        require_bind_token(host, api_key, server="praisonai serve openai", hint="Pass --api-key")
        output.print_info(f"Starting OpenAI-compatible server on {host}:{port}")
        
        # Create providers
        agents_provider = AgentsAPIProvider(base_url=agents_url)
        openai_provider = OpenAICompatProvider(
            base_url=f"http://{host}:{port}",
            api_key=api_key,
            agent_provider=agents_provider
        )
        
        # Create server, mount provider routes, and apply shared auth middleware
        # (same gate used by cmd_agents / cmd_unified).
        app = create_unified_app(server_name="PraisonAI OpenAI API")
        mount_provider_routes(app, openai_provider)
        _install_api_key_middleware(app, api_key)
        
        output.print("OpenAI-compatible endpoints available:")
        output.print("  POST /v1/chat/completions")
        output.print("  POST /v1/completions") 
        output.print("  GET /v1/models")
        output.print("  POST /v1/tools/invoke")
        
        # Start server
        uvicorn.run(
            guard_loopback_requests(app, host),
            host=host,
            port=port,
            reload=reload,
            access_log=False,
        )
        
    except (ImportError, AttributeError) as e:
        output.print_error(f"OpenAI compatibility module not available: {e}")
        output.print("Install with: pip install praisonai[api]")
        raise typer.Exit(4)
    except Exception as e:
        output.print_error(f"Failed to start OpenAI server: {e}")
        raise typer.Exit(1)
