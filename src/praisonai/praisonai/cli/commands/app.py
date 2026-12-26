"""
CLI command for AgentOS - production deployment of AI agents.

Usage:
    praisonai app                    # Start server with default config
    praisonai app --port 9000        # Start on custom port
    praisonai app --config app.yaml  # Load from config file
    praisonai app --reload           # Enable auto-reload for development
"""

from pathlib import Path
from typing import Optional

import typer

# A Typer app, not a plain click command: Typer 0.26+ ships its own copy of
# click and does not recognise the exit and error signals of the real one.
app = typer.Typer(add_completion=False)


@app.command("app")
def app_command(
    port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
    host: str = typer.Option("127.0.0.1", "--host", "-h",
                             help="Host to bind to (pass 0.0.0.0 to expose; requires an API key)"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", exists=True,
                                          path_type=str,  # an empty value is an error, not "."
                                          help="Path to config file (YAML)"),
    reload: bool = typer.Option(False, "--reload", "-r", help="Enable auto-reload for development"),
    debug: bool = typer.Option(False, "--debug", "-d", help="Enable debug mode"),
    name: str = typer.Option("PraisonAI App", "--name", "-n", help="Application name"),
):
    """
    Start an AgentOS server for production deployment.
    
    AgentOS provides a FastAPI-based web service for deploying AI agents
    with REST and WebSocket endpoints.
    
    Examples:
    
        # Start with defaults (port 8000)
        praisonai app
        
        # Start on custom port
        praisonai app --port 9000
        
        # Enable auto-reload for development
        praisonai app --reload
        
        # Load agents from config file
        praisonai app --config agents.yaml
    """
    from rich.console import Console
    console = Console()
    
    try:
        from praisonai import AgentOS
        from praisonaiagents import AgentOSConfig
    except ImportError as e:
        console.print(f"[red]Error importing AgentOS: {e}[/red]")
        console.print("[yellow]Install with: pip install 'praisonai\\[api]'[/yellow]")
        raise typer.Abort()
    
    from praisonai_code.cli.features._approval_bridge import mark_served_to_others

    mark_served_to_others()  # before an agent is built: a file's deny then stays above the user's allow
    # Load agents from config file if provided
    agents = []
    if config:
        agents = _load_agents_from_config(str(config), console)
    
    # Create config
    app_config = AgentOSConfig(
        name=name,
        host=host,
        port=port,
        reload=reload,
        debug=debug,
    )
    
    # Create and start app
    console.print(f"\n[bold green]🚀 Starting {name}[/bold green]")
    console.print(f"[dim]Host: {host}:{port}[/dim]")
    if agents:
        console.print(f"[dim]Agents: {len(agents)}[/dim]")
    if reload:
        console.print(
            "[yellow]--reload requested; note auto-reload is not supported for a "
            "programmatically-built AgentOS (the reload worker runs in a separate "
            "process). Serving without reload.[/yellow]"
        )
    console.print()
    
    try:
        agent_app = AgentOS(
            name=name,
            agents=agents,
            config=app_config,
        )
        agent_app.serve()
    except ImportError as e:
        console.print(f"[red]Missing dependency: {e}[/red]")
        console.print("[yellow]Install with: pip install 'praisonai\\[api]'[/yellow]")
        raise typer.Abort()
    except Exception as e:
        console.print(f"[red]Error starting server: {e}[/red]")
        raise typer.Abort()


def _load_agents_from_config(config_path: str, console) -> list:
    """Load agents from a YAML config file."""
    import yaml
    from pathlib import Path
    
    try:
        from praisonaiagents.utils.text_file import open_text
        with open_text(config_path) as f:
            config_data = yaml.safe_load(f)
    except Exception as e:
        console.print(f"[red]Error loading config: {e}[/red]")
        return []
    
    if not config_data:
        return []
    
    agents = []
    
    # Try to load agents from config
    agents_config = config_data.get('agents', [])
    if not agents_config and 'agent' in config_data:
        agents_config = [config_data['agent']]
    
    if agents_config:
        try:
            from praisonaiagents import Agent
            from praisonai._approval_spec import attach_file_permissions
            
            for agent_data in agents_config:
                if isinstance(agent_data, dict):
                    agent = Agent(
                        name=agent_data.get('name', 'Agent'),
                        role=agent_data.get('role'),
                        instructions=agent_data.get('instructions', agent_data.get('goal', '')),
                        llm=agent_data.get('llm'),
                    )
                    attach_file_permissions(agent, agent_data, config_data)
                    agents.append(agent)
                    console.print(f"[green]✓ Loaded agent: {agent.name}[/green]")
        except Exception as e:
            console.print(f"[yellow]Warning: Could not load agents from config: {e}[/yellow]")
    
    return agents
