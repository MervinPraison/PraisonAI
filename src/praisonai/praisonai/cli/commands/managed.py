"""
Managed Agents command group for PraisonAI CLI.

Provides commands for Anthropic Managed Agents (cloud-hosted agent backend).

Sub-command groups:
  praisonai managed "prompt"          — run a single prompt
  praisonai managed multi             — interactive multi-turn chat
  praisonai managed sessions ...      — list / get / resume / delete sessions
                                        (--db or --provider local: your own store)
  praisonai managed agents ...        — list / get / update agents
  praisonai managed envs ...          — list / get environments
  praisonai managed ids ...           — save / restore / show ID snapshots
  praisonai managed deployments ...   — schedules that Anthropic runs, and their runs
"""

import json
import pathlib
from contextlib import contextmanager
from typing import Optional

import typer

app = typer.Typer(help="Managed Agents (Anthropic cloud or local provider)")

# ── sub-app registrations (defined below, registered after) ──
sessions_app = typer.Typer(help="Manage sessions")
agents_app   = typer.Typer(help="Manage agents")
envs_app     = typer.Typer(help="Manage environments")
ids_app      = typer.Typer(help="Save / restore assigned IDs")
deployments_app = typer.Typer(help="Manage scheduled deployments (Anthropic runs the schedule)")


@app.callback()
def managed_callback(ctx: typer.Context):
    """Managed Agents — Anthropic cloud-hosted backend.

    Run a prompt:
        praisonai managed run "Say hello"
        praisonai managed run --stream "Explain decorators"

    Manage resources:
        praisonai managed sessions list agent_01...
        praisonai managed agents list
        praisonai managed envs list
        praisonai managed ids show
        praisonai managed deployments list
    """


def _reject_hosted_db():
    """Exit because ``--db`` was combined with the hosted Anthropic service."""
    typer.echo(
        "Error: hosted sessions are kept by Anthropic. --db needs --provider local."
    )
    raise typer.Exit(2)


def _build_managed(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    system: Optional[str] = None,
    name: Optional[str] = None,
    packages: Optional[str] = None,
    networking: bool = True,
    database_url: Optional[str] = None,
):
    """Build a ManagedAgent instance from CLI arguments."""
    try:
        from praisonai import ManagedAgent, ManagedConfig
    except ImportError:
        typer.echo("Error: praisonai with managed agents support is required.")
        typer.echo("Install with: pip install 'praisonai[managed]'")
        raise typer.Exit(1)

    # Build DB adapter if --db URL was provided
    db_adapter = None
    if database_url:
        from praisonai import DB
        db_adapter = DB(database_url=database_url)

    # Determine effective provider
    resolved_provider = provider
    if resolved_provider is None:
        import os
        if os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY"):
            resolved_provider = "anthropic"
        else:
            resolved_provider = "local"

    if resolved_provider == "anthropic":
        if database_url:
            _reject_hosted_db()
        cfg_kwargs = {}
        if model:
            cfg_kwargs["model"] = model
        if system:
            cfg_kwargs["system"] = system
        if name:
            cfg_kwargs["name"] = name
        if packages:
            cfg_kwargs["packages"] = {"pip": [p.strip() for p in packages.split(",")]}
        if not networking:
            cfg_kwargs["networking"] = {"type": "limited"}
        config = ManagedConfig(**cfg_kwargs) if cfg_kwargs else None
        return ManagedAgent(provider="anthropic", config=config)
    else:
        from praisonai import LocalManagedConfig
        cfg_kwargs = {}
        if model:
            cfg_kwargs["model"] = model
        if system:
            cfg_kwargs["system"] = system
        if name:
            cfg_kwargs["name"] = name
        if packages:
            cfg_kwargs["packages"] = {"pip": [p.strip() for p in packages.split(",")]}
        if not networking:
            cfg_kwargs["networking"] = {"type": "limited"}
        config = LocalManagedConfig(**cfg_kwargs) if cfg_kwargs else None
        return ManagedAgent(provider=resolved_provider, config=config, db=db_adapter)


@app.command("run")
def managed_main(
    prompt: str = typer.Argument(..., help="Prompt to send to the managed agent"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to use"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Agent name"),
    stream: bool = typer.Option(False, "--stream", help="Stream response token by token"),
    packages: Optional[str] = typer.Option(None, "--packages", "-p", help="Comma-separated pip packages to install"),
    networking: bool = typer.Option(True, "--networking/--no-networking", help="Enable unrestricted networking"),
    provider: Optional[str] = typer.Option(None, "--provider", help="Provider: anthropic, local, openai, ollama, gemini (auto-detects if not set)"),
    database_url: Optional[str] = typer.Option(None, "--db", help="Database URL for persistence (e.g. sqlite:///data.db, postgresql://...)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Run a single prompt on a managed agent.

    Auto-detects provider: Anthropic if ANTHROPIC_API_KEY is set, local otherwise.
    Use --provider to override.

    Examples:
        praisonai managed run "Say hello"
        praisonai managed run "Write fibonacci" --model claude-sonnet-4-6
        praisonai managed run "Analyze data" --provider local --model gpt-6-luna
        praisonai managed run --stream --provider ollama --model llama3 "Explain decorators"
    """
    managed = _build_managed(provider=provider, model=model, system=system, name=name, packages=packages, networking=networking, database_url=database_url)

    from praisonai import Agent
    agent = Agent(name=name or "managed-agent", backend=managed)

    if verbose:
        typer.echo(f"Provider: {managed.provider}")
        typer.echo(f"Model: {managed._cfg.get('model', 'unknown')}")
        typer.echo(f"System: {managed._cfg.get('system', 'default')}")
        if packages:
            typer.echo(f"Packages: {packages}")
        if database_url:
            typer.echo(f"DB: {database_url}")
        typer.echo("")

    result = agent.start(prompt, stream=stream)

    if result and not stream:
        print(result)

    if verbose:
        typer.echo(f"\nAgent ID: {managed.agent_id}")
        typer.echo(f"Session ID: {getattr(managed, 'session_id', None)}")
        typer.echo(f"Input tokens: {managed.total_input_tokens}")
        typer.echo(f"Output tokens: {managed.total_output_tokens}")


@app.command("multi")
def managed_multi(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model to use"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Agent name"),
    provider: Optional[str] = typer.Option(None, "--provider", help="Provider: anthropic, local, openai, ollama, gemini"),
    database_url: Optional[str] = typer.Option(None, "--db", help="Database URL for persistence (e.g. sqlite:///data.db, postgresql://...)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """
    Start multi-turn conversation with a managed agent.

    Examples:
        praisonai managed multi
        praisonai managed multi --model claude-sonnet-4-6
        praisonai managed multi --provider local --model gpt-6-luna
    """
    managed = _build_managed(provider=provider, model=model, system=system, name=name, database_url=database_url)

    from praisonai import Agent
    agent = Agent(name=name or "managed-agent", backend=managed)

    typer.echo(f"Managed Agent multi-turn session — provider: {managed.provider} (type 'exit' to stop)")
    typer.echo(f"Model: {managed._cfg.get('model', 'default')}")
    if database_url:
        typer.echo(f"DB: {database_url}")
    typer.echo("")

    turn = 0
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nSession ended.")
            break

        if user_input.lower() in ("exit", "quit", "q"):
            typer.echo("Session ended.")
            break

        if not user_input:
            continue

        turn += 1
        result = agent.start(user_input, stream=True)
        if result:
            print(f"\nAgent: {result}\n")

    if verbose:
        typer.echo(f"\nTurns: {turn}")
        typer.echo(f"Input tokens: {managed.total_input_tokens}")
        typer.echo(f"Output tokens: {managed.total_output_tokens}")


# ─────────────────────────────────────────────────────────────────────────────
# sessions sub-commands
# ─────────────────────────────────────────────────────────────────────────────

def _get_client():
    """Return an Anthropic client using env API key."""
    try:
        import anthropic
    except ImportError:
        import sys

        typer.echo(
            "Error: the anthropic package is not installed for the Python running this CLI.\n"
            f"  Interpreter: {sys.executable}\n"
            "Fix either:\n"
            "  • pip install 'anthropic>=0.94.0' into that environment, or\n"
            "  • use the same interpreter that already has anthropic, e.g.\n"
            "      python -m praisonai managed envs list"
        )
        raise typer.Exit(1)
    import os
    api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")
    if not api_key:
        typer.echo("Error: ANTHROPIC_API_KEY not set.")
        raise typer.Exit(1)
    return anthropic.Anthropic(api_key=api_key)


#: Options shared by the ``sessions`` commands.
_SESSIONS_PROVIDER = typer.Option(None, "--provider", help="anthropic for hosted sessions; local, openai, ollama, gemini, ... for your own store (default: hosted; resume without an Anthropic key: local)")
_SESSIONS_DB = typer.Option(None, "--db", help="Database URL of your own session store (e.g. sqlite:///data.db, postgresql://...)")

#: Large enough for "all": the managed-session filter runs before ``--limit``.
_ALL_SESSIONS = 10**9


def _own_store(provider: Optional[str], database_url: Optional[str]):
    """Return the user's own session store, or ``None`` for the hosted service."""
    if database_url is not None:
        if provider == "anthropic":
            _reject_hosted_db()
        from praisonai import DB
        from praisonai.integrations.db_session_adapter import DbSessionAdapter

        store = DbSessionAdapter(DB(database_url=database_url))
        # get_metadata() hides connection errors; without this check a database
        # that is down would be reported as "Session not found".
        _own_rows(store, 1)
        return store
    if provider is None or provider == "anthropic":
        return None
    from praisonaiagents.session.store import get_default_session_store

    return get_default_session_store()


def _own_rows(store, limit: int) -> list:
    """List rows of the user's own store; exit with code 1 if it is unreadable."""
    try:
        return store.list_sessions(limit=limit)
    except (RuntimeError, OSError) as e:
        typer.echo(f"Error: {e}")
        raise typer.Exit(1)


def _is_managed_session(metadata) -> bool:
    """True for sessions of a managed agent; the store holds chat sessions too."""
    return bool(
        isinstance(metadata, dict)
        and isinstance(metadata.get("config"), dict)
        and metadata.get("environment_id")
    )


def _own_session(store, session_id: str) -> Optional[dict]:
    """Return the metadata of a managed session, or ``None`` if there is none."""
    metadata = None
    if hasattr(store, "get_metadata"):
        metadata = store.get_metadata(session_id)
    elif store.session_exists(session_id):
        try:
            metadata = store.get_session(session_id).metadata
        except OSError as e:  # the session file is locked
            typer.echo(f"Error: {e}")
            raise typer.Exit(1)
    return metadata if _is_managed_session(metadata) else None


def _require_own_session(store, session_id: str) -> dict:
    """Like ``_own_session``, but exit with code 1 for an unknown ID.

    Call this before reading the history: for an unknown ID, that would create
    the session in a database.
    """
    metadata = _own_session(store, session_id)
    if metadata is None:
        typer.echo(f"Session not found: {session_id}")
        raise typer.Exit(1)
    return metadata


def _format_updated(value) -> str:
    """Format an epoch number (database) or an ISO string (file store)."""
    from datetime import datetime

    try:
        if isinstance(value, (int, float)):
            when = datetime.fromtimestamp(value)
        else:
            when = datetime.fromisoformat(value).astimezone()
    except (TypeError, ValueError, OverflowError, OSError):
        return str(value or "-")
    return when.strftime("%Y-%m-%d %H:%M")


def _list_own_sessions(store, agent_id: Optional[str], limit: int) -> None:
    """Print the managed sessions in the user's own store."""
    found = []
    for row in _own_rows(store, _ALL_SESSIONS):
        if len(found) >= limit:
            break
        session_id = row["session_id"]
        if "metadata" in row:
            metadata = row["metadata"] if _is_managed_session(row["metadata"]) else None
        elif row.get("agent_id"):
            metadata = _own_session(store, session_id)
        else:
            # A chat session of the file store: do not read the file again.
            continue
        if metadata is None:
            continue
        if agent_id is not None and metadata.get("agent_id") != agent_id:
            continue
        found.append((session_id, metadata.get("agent_id") or "", row))
    if not found:
        typer.echo("No sessions found.")
        return
    typer.echo(f"{'ID':<40} {'AGENT':<20} {'UPDATED':<17} TITLE")
    typer.echo("-" * 85)
    for session_id, owner, row in found:
        typer.echo(
            f"{session_id:<40} {owner:<20} "
            f"{_format_updated(row.get('updated_at')):<17} {row.get('title') or ''}"
        )


@sessions_app.command("list")
def sessions_list(
    agent_id: Optional[str] = typer.Argument(None, help="Only sessions of this agent ID (agent_01...)"),
    limit: int = typer.Option(10, "--limit", "-l", help="Max sessions to return"),
    provider: Optional[str] = _SESSIONS_PROVIDER,
    database_url: Optional[str] = _SESSIONS_DB,
):
    """List sessions, optionally only those of one agent.

    Example:
        praisonai managed sessions list agent_01AbCdEf
        praisonai managed sessions list --provider local
        praisonai managed sessions list --db sqlite:///sessions.db
    """
    store = _own_store(provider, database_url)
    if store is not None:
        _list_own_sessions(store, agent_id, limit)
        return

    client = _get_client()
    # An empty ID (an unset shell variable) must not widen the list to all agents.
    filters = {} if agent_id is None else {"agent_id": agent_id}
    sessions = client.beta.sessions.list(limit=limit, **filters)
    rows = getattr(sessions, "data", sessions)
    if not rows:
        typer.echo("No sessions found.")
        return
    typer.echo(f"{'ID':<40} {'STATUS':<10} TITLE")
    typer.echo("-" * 70)
    for s in rows:
        typer.echo(f"{s.id:<40} {getattr(s,'status',''):<10} {getattr(s,'title','')}")


@sessions_app.command("get")
def sessions_get(
    session_id: str = typer.Argument(..., help="Session ID (sesn_01...)"),
    provider: Optional[str] = _SESSIONS_PROVIDER,
    database_url: Optional[str] = _SESSIONS_DB,
):
    """Get details and usage for a session.

    Example:
        praisonai managed sessions get sesn_01AbCdEf
        praisonai managed sessions get session_1a2b3c --db sqlite:///sessions.db
    """
    store = _own_store(provider, database_url)
    if store is not None:
        metadata = _require_own_session(store, session_id)
        messages = len(store.get_chat_history(session_id))
        typer.echo(f"ID      : {session_id}")
        typer.echo(f"Agent   : {metadata.get('agent_id') or ''}")
        typer.echo(f"Model   : {metadata['config'].get('model') or 'default'}")
        typer.echo(f"Messages: {messages}")
        typer.echo(f"Input tokens : {metadata.get('total_input_tokens') or 0}")
        typer.echo(f"Output tokens: {metadata.get('total_output_tokens') or 0}")
        return

    client = _get_client()
    sess = client.beta.sessions.retrieve(session_id)
    typer.echo(f"ID      : {sess.id}")
    typer.echo(f"Status  : {getattr(sess, 'status', 'unknown')}")
    typer.echo(f"Title   : {getattr(sess, 'title', '')}")
    usage = getattr(sess, "usage", None)
    if usage:
        typer.echo(f"Input tokens : {getattr(usage, 'input_tokens', 0)}")
        typer.echo(f"Output tokens: {getattr(usage, 'output_tokens', 0)}")


@sessions_app.command("resume")
def sessions_resume(
    session_id: str = typer.Argument(..., help="Session ID to resume (sesn_01...)"),
    prompt: str = typer.Argument(..., help="Prompt to send to the resumed session"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream response"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Model (only used if agent needs re-creating)"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="System prompt override"),
    provider: Optional[str] = _SESSIONS_PROVIDER,
    database_url: Optional[str] = _SESSIONS_DB,
):
    """Resume an existing session by ID and send a prompt.

    Example:
        praisonai managed sessions resume sesn_01AbCdEf "Continue the task"
        praisonai managed sessions resume sesn_01AbCdEf "What did we do?" --stream
        praisonai managed sessions resume session_1a2b3c "Go on" --db sqlite:///sessions.db
    """
    try:
        from praisonai import Agent, ManagedAgent, ManagedConfig
    except ImportError:
        typer.echo("Error: pip install praisonai")
        raise typer.Exit(1)

    store = _own_store(provider, database_url)
    if store is not None:
        metadata = _require_own_session(store, session_id)
        # A config object fills in defaults, which would win over the saved
        # values in resume_session(), so pass the saved ones on.
        saved = metadata["config"]
        try:
            managed = _build_managed(
                provider=provider or "local",
                model=model or saved.get("model"),
                system=system or saved.get("system"),
                name=saved.get("name"),
                database_url=database_url,
            )
        except (ImportError, ValueError) as e:  # missing sandbox package, unknown provider
            typer.echo(f"Error: {e}")
            raise typer.Exit(1)
        sandbox = metadata.get("compute_provider")
        if sandbox not in (None, "local"):
            if provider != "local" and getattr(managed, "_compute", None) is None:
                # Do not move the tools to this machine without being told. A
                # model provider such as openai says nothing about the tools.
                typer.echo(
                    f"Error: this session ran its tools on {sandbox}. Add --provider with "
                    "the sandbox to use, or --provider local to run them on this machine."
                )
                raise typer.Exit(2)
            typer.echo(
                f"Note: this session ran its tools on {sandbox}. They now run with "
                f"--provider {provider}, without the files of that sandbox."
            )
    else:
        cfg_kwargs = {}
        if model:
            cfg_kwargs["model"] = model
        if system:
            cfg_kwargs["system"] = system
        managed = ManagedAgent(
            provider=provider, config=ManagedConfig(**cfg_kwargs) if cfg_kwargs else None
        )
    managed.resume_session(session_id)
    if store is not None:
        # A sandbox is known only to the process that started it. With the old
        # ID every tool call would fail; without it a new sandbox is started.
        managed._compute_instance_id = None

    agent = Agent(name="managed-agent", backend=managed)
    result = agent.start(prompt, stream=stream)
    if result and not stream:
        print(result)


@sessions_app.command("delete")
def sessions_delete(
    session_id: str = typer.Argument(..., help="Session ID to delete (sesn_01...)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
    provider: Optional[str] = _SESSIONS_PROVIDER,
    database_url: Optional[str] = _SESSIONS_DB,
):
    """Delete a session.

    Example:
        praisonai managed sessions delete sesn_01AbCdEf
        praisonai managed sessions delete sesn_01AbCdEf --yes
        praisonai managed sessions delete session_1a2b3c --db sqlite:///sessions.db
    """
    store = _own_store(provider, database_url)
    if store is not None:
        _require_own_session(store, session_id)

    if not yes:
        confirm = typer.confirm(f"Are you sure you want to delete session {session_id}?")
        if not confirm:
            typer.echo("Deletion cancelled.")
            raise typer.Exit(0)

    if store is not None:
        # The database adapter reports success even if the delete failed, and
        # hides read errors: check that the store still answers, then look.
        deleted = store.delete_session(session_id)
        _own_rows(store, 1)
        if not deleted or _own_session(store, session_id) is not None:
            typer.echo(f"Error deleting session: {session_id} is still in the store.")
            raise typer.Exit(1)
        typer.echo(f"Session {session_id} deleted successfully.")
        return

    client = _get_client()
    try:
        client.beta.sessions.delete(session_id)
        typer.echo(f"Session {session_id} deleted successfully.")
    except Exception as e:
        typer.echo(f"Error deleting session: {e}")
        raise typer.Exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# agents sub-commands
# ─────────────────────────────────────────────────────────────────────────────

@agents_app.command("list")
def agents_list(
    limit: int = typer.Option(10, "--limit", "-l", help="Max agents to return"),
):
    """List managed agents on your Anthropic account.

    Example:
        praisonai managed agents list
        praisonai managed agents list --limit 20
    """
    client = _get_client()
    agents = client.beta.agents.list(limit=limit)
    rows = getattr(agents, "data", agents)
    if not rows:
        typer.echo("No agents found.")
        return
    typer.echo(f"{'ID':<40} {'VER':<5} {'MODEL':<25} NAME")
    typer.echo("-" * 85)
    for a in rows:
        model_obj = getattr(a, 'model', '')
        model_str = getattr(model_obj, 'id', str(model_obj))
        typer.echo(
            f"{a.id:<40} {str(getattr(a,'version','')):<5} "
            f"{model_str:<25} {getattr(a,'name','')}"
        )


@agents_app.command("get")
def agents_get(
    agent_id: str = typer.Argument(..., help="Agent ID (agent_01...)"),
):
    """Get details for a specific agent.

    Example:
        praisonai managed agents get agent_01AbCdEf
    """
    client = _get_client()
    a = client.beta.agents.retrieve(agent_id)
    typer.echo(f"ID     : {a.id}")
    typer.echo(f"Name   : {getattr(a, 'name', '')}")
    model_obj = getattr(a, 'model', '')
    typer.echo(f"Model  : {getattr(model_obj, 'id', str(model_obj))}")
    typer.echo(f"Version: {getattr(a, 'version', '')}")
    typer.echo(f"System : {getattr(a, 'system', '')[:120]}")


@agents_app.command("update")
def agents_update(
    agent_id: str = typer.Argument(..., help="Agent ID (agent_01...)"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="New agent name"),
    system: Optional[str] = typer.Option(None, "--system", "-s", help="New system prompt"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="New model"),
    version: Optional[int] = typer.Option(None, "--version", help="Agent version (required by API)"),
):
    """Update an existing agent's name, system prompt, or model.

    Example:
        praisonai managed agents update agent_01AbCdEf --name "New Name" --version 1
        praisonai managed agents update agent_01AbCdEf --system "You are a data analyst." --version 2
    """
    client = _get_client()
    kwargs = {}
    if name:
        kwargs["name"] = name
    if system:
        kwargs["system"] = system
    if model:
        kwargs["model"] = model
    if version is not None:
        kwargs["version"] = version
    if not kwargs:
        typer.echo("Nothing to update. Pass --name, --system, or --model.")
        raise typer.Exit(0)
    updated = client.beta.agents.update(agent_id, **kwargs)
    typer.echo(f"Updated agent: {updated.id} (v{getattr(updated,'version','')})")


@agents_app.command("delete")
def agents_delete(
    agent_id: str = typer.Argument(..., help="Agent ID to delete (agent_01...)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
):
    """Delete an agent.

    Example:
        praisonai managed agents delete agent_01AbCdEf
        praisonai managed agents delete agent_01AbCdEf --yes
    """
    if not yes:
        confirm = typer.confirm(f"Are you sure you want to delete agent {agent_id}?")
        if not confirm:
            typer.echo("Deletion cancelled.")
            raise typer.Exit(0)

    client = _get_client()
    try:
        client.beta.agents.delete(agent_id)
        typer.echo(f"Agent {agent_id} deleted successfully.")
    except Exception as e:
        typer.echo(f"Error deleting agent: {e}")
        raise typer.Exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# envs sub-commands
# ─────────────────────────────────────────────────────────────────────────────

@envs_app.command("list")
def envs_list(
    limit: int = typer.Option(10, "--limit", "-l", help="Max environments to return"),
):
    """List sandbox environments on your Anthropic account.

    Example:
        praisonai managed envs list
    """
    client = _get_client()
    envs = client.beta.environments.list(limit=limit)
    rows = getattr(envs, "data", envs)
    if not rows:
        typer.echo("No environments found.")
        return
    typer.echo(f"{'ID':<40} {'STATUS':<12} NAME")
    typer.echo("-" * 70)
    for e in rows:
        typer.echo(f"{e.id:<40} {getattr(e,'status',''):<12} {getattr(e,'name','')}")


@envs_app.command("get")
def envs_get(
    env_id: str = typer.Argument(..., help="Environment ID (env_01...)"),
):
    """Get details for a specific environment.

    Example:
        praisonai managed envs get env_01AbCdEf
    """
    client = _get_client()
    e = client.beta.environments.retrieve(env_id)
    typer.echo(f"ID    : {e.id}")
    typer.echo(f"Name  : {getattr(e, 'name', '')}")
    typer.echo(f"Status: {getattr(e, 'status', '')}")
    cfg = getattr(e, "config", None)
    if cfg:
        typer.echo(f"Config: {cfg}")


@envs_app.command("update")
def envs_update(
    env_id: str = typer.Argument(..., help="Environment ID (env_01...)"),
    packages: Optional[str] = typer.Option(None, "--packages", "-p", help="Comma-separated pip packages"),
    networking: Optional[str] = typer.Option(None, "--networking", help="Networking type: 'full' or 'limited'"),
):
    """Update an environment's configuration.

    Example:
        praisonai managed envs update env_01AbCdEf --packages "numpy,pandas"
        praisonai managed envs update env_01AbCdEf --networking limited
    """
    client = _get_client()
    kwargs = {}
    
    if packages:
        pkg_list = [p.strip() for p in packages.split(",") if p.strip()]
        if not pkg_list:
            typer.echo("Error: --packages must include at least one package name")
            raise typer.Exit(1)
        kwargs["packages"] = {"pip": pkg_list}
    
    if networking:
        if networking not in ["full", "limited"]:
            typer.echo("Error: --networking must be 'full' or 'limited'")
            raise typer.Exit(1)
        kwargs["networking"] = {"type": networking}
    
    if not kwargs:
        typer.echo("Nothing to update. Pass --packages or --networking.")
        raise typer.Exit(0)
    
    try:
        updated = client.beta.environments.update(env_id, **kwargs)
        typer.echo(f"Updated environment: {updated.id}")
    except Exception as e:
        typer.echo(f"Error updating environment: {e}")
        raise typer.Exit(1)


@envs_app.command("delete")
def envs_delete(
    env_id: str = typer.Argument(..., help="Environment ID to delete (env_01...)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
):
    """Delete an environment.

    Example:
        praisonai managed envs delete env_01AbCdEf
        praisonai managed envs delete env_01AbCdEf --yes
    """
    if not yes:
        confirm = typer.confirm(f"Are you sure you want to delete environment {env_id}?")
        if not confirm:
            typer.echo("Deletion cancelled.")
            raise typer.Exit(0)

    client = _get_client()
    try:
        client.beta.environments.delete(env_id)
        typer.echo(f"Environment {env_id} deleted successfully.")
    except Exception as e:
        typer.echo(f"Error deleting environment: {e}")
        raise typer.Exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# ids sub-commands  (save / restore / show — no Anthropic IDs are user-defined)
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_IDS_FILE = pathlib.Path("managed_ids.json")


@ids_app.command("show")
def ids_show(
    file: pathlib.Path = typer.Option(_DEFAULT_IDS_FILE, "--file", "-f", help="IDs file path"),
):
    """Show saved Anthropic-assigned IDs from a JSON file.

    Example:
        praisonai managed ids show
        praisonai managed ids show --file /tmp/my_ids.json
    """
    if not file.exists():
        typer.echo(f"No IDs file found at {file}. Run a prompt first or use 'ids save'.")
        raise typer.Exit(1)
    ids = json.loads(file.read_text())
    typer.echo(f"File: {file}")
    for k, v in ids.items():
        typer.echo(f"  {k:<20}: {v}")


@ids_app.command("save")
def ids_save(
    agent_id: str = typer.Argument(..., help="Agent ID (agent_01...)"),
    environment_id: str = typer.Argument(..., help="Environment ID (env_01...)"),
    session_id: str = typer.Argument(..., help="Session ID (sesn_01...)"),
    agent_version: Optional[int] = typer.Option(None, "--version", help="Agent version"),
    file: pathlib.Path = typer.Option(_DEFAULT_IDS_FILE, "--file", "-f", help="Output file path"),
):
    """Save Anthropic-assigned IDs to a JSON file for later restore.

    Anthropic assigns all IDs — you cannot define your own.
    Use this to persist them so you can skip re-creating resources.

    Example:
        praisonai managed ids save agent_01... env_01... sesn_01... --version 1
    """
    ids = {
        "agent_id": agent_id,
        "agent_version": agent_version,
        "environment_id": environment_id,
        "session_id": session_id,
    }
    file.write_text(json.dumps(ids, indent=2))
    typer.echo(f"Saved IDs to {file}:")
    for k, v in ids.items():
        typer.echo(f"  {k}: {v}")


@ids_app.command("restore")
def ids_restore(
    prompt: str = typer.Argument(..., help="Prompt to send after restoring IDs"),
    file: pathlib.Path = typer.Option(_DEFAULT_IDS_FILE, "--file", "-f", help="IDs file to restore from"),
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream response"),
):
    """Restore saved IDs and run a prompt — skips creating agent/env/session.

    Example:
        praisonai managed ids restore "Continue the previous task"
        praisonai managed ids restore "What did we do?" --file /tmp/my_ids.json
    """
    if not file.exists():
        typer.echo(f"No IDs file at {file}. Run 'praisonai managed ids save ...' first.")
        raise typer.Exit(1)

    try:
        from praisonai import Agent, ManagedAgent
    except ImportError:
        typer.echo("Error: pip install praisonai")
        raise typer.Exit(1)

    ids = json.loads(file.read_text())
    typer.echo(f"Restoring IDs from {file}:")
    for k, v in ids.items():
        typer.echo(f"  {k}: {v}")
    typer.echo("")

    managed = ManagedAgent()
    managed.restore_ids(ids)

    agent = Agent(name="managed-agent", backend=managed)
    result = agent.start(prompt, stream=stream)
    if result and not stream:
        print(result)


# ─────────────────────────────────────────────────────────────────────────────
# deployments sub-commands  (schedules that Anthropic runs)
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def _deployments(action: str):
    """Yield a ``DeploymentManager``; report any failure and exit with code 1."""
    from praisonai.integrations.managed_agents import DeploymentManager

    manager = DeploymentManager(_get_client())
    try:
        yield manager
    except Exception as e:
        typer.echo(f"Error {action}: {e}")
        raise typer.Exit(1)


def _format_run_time(value, timezone: Optional[str]) -> str:
    """Format an API time in the schedule's own zone, and name that zone."""
    from zoneinfo import ZoneInfo

    if value is None:
        return "-"
    try:
        return value.astimezone(ZoneInfo(timezone or "UTC")).strftime("%Y-%m-%d %H:%M %Z")
    except (AttributeError, KeyError, ValueError, OSError):  # a string, or no zone data
        return str(value)


def _describe_deployment(d: dict) -> dict:
    """Return the printed form of a deployment's state, times and budget."""
    schedule = d["schedule"] or {}
    zone = schedule.get("timezone")
    # An archived deployment still reports "active".
    status = "archived" if d["archived_at"] else d["status"] or "-"
    upcoming = schedule.get("upcoming_runs_at") if status == "active" else None
    cost = (d["budget"] or {}).get("max_list_cost")
    return {
        "status": status,
        "next": _format_run_time(upcoming[0] if upcoming else None, zone),
        "last": _format_run_time(schedule.get("last_run_at"), zone),
        "zone": zone or "-",
        "budget": f"{float(cost['amount']) / 100:.2f} {cost['currency']}" if cost else "-",
    }


def _print_deployment(d: dict) -> None:
    text = _describe_deployment(d)
    typer.echo(f"ID       : {d['id']}")
    typer.echo(f"Name     : {d['name'] or ''}")
    typer.echo(f"Status   : {text['status']}")
    reason = d["paused_reason"]
    if reason:
        error = reason.get("error") if isinstance(reason, dict) else None
        # {"type": "error", "error": {...}}: a failed run paused it, not a person.
        cause = f"failed run ({error['type']})" if error else reason.get("type")
        typer.echo(f"Paused   : {cause}")
    typer.echo(f"Cron     : {(d['schedule'] or {}).get('expression') or '-'}")
    typer.echo(f"Time zone: {text['zone']}")
    typer.echo(f"Next run : {text['next']}")
    typer.echo(f"Last run : {text['last']}")
    typer.echo(f"Budget   : {text['budget']}{' for each run' if d['budget'] else ''}")


def _note_full_page(rows: list, limit: int) -> None:
    """Say that a full page may not be everything."""
    if len(rows) >= limit:
        typer.echo(f"Showing the first {len(rows)}. There may be more: use a larger --limit.")


@deployments_app.command("list")
def deployments_list(
    limit: int = typer.Option(10, "--limit", "-l", help="Max deployments to return"),
    include_archived: bool = typer.Option(False, "--include-archived", help="Also list archived deployments"),
):
    """List scheduled deployments on your Anthropic account.

    Example:
        praisonai managed deployments list
        praisonai managed deployments list --include-archived
    """
    filters = {"include_archived": True} if include_archived else {}
    with _deployments("listing deployments") as manager:
        rows = manager.list(limit=limit, **filters)
    if not rows:
        typer.echo("No deployments found.")
        return
    typer.echo(f"{'ID':<34} {'STATUS':<9} {'NEXT RUN':<21} {'LAST RUN':<21} {'TIME ZONE':<20} {'BUDGET':<11} NAME")
    typer.echo("-" * 126)
    for d in rows:
        text = _describe_deployment(d)
        typer.echo(
            f"{d['id']:<34} {text['status']:<9} {text['next']:<21} {text['last']:<21} "
            f"{text['zone']:<20} {text['budget']:<11} {d['name'] or ''}"
        )
    _note_full_page(rows, limit)


@deployments_app.command("get")
def deployments_get(
    deployment_id: str = typer.Argument(..., help="Deployment ID"),
):
    """Get the schedule, state and budget of a deployment.

    Example:
        praisonai managed deployments get DEPLOYMENT_ID
    """
    with _deployments("reading deployment") as manager:
        deployment = manager.retrieve(deployment_id)
    _print_deployment(deployment)


@deployments_app.command("create")
def deployments_create(
    name: str = typer.Argument(..., help="Deployment name"),
    prompt: str = typer.Option(..., "--prompt", help="Message that starts each session"),
    cron: str = typer.Option(..., "--cron", help="Five cron fields, e.g. '0 20 * * 5'"),
    timezone: str = typer.Option(..., "--timezone", help="IANA time zone, e.g. America/New_York"),
    agent_id: str = typer.Option(..., "--agent", help="Agent ID (agent_01...)"),
    environment_id: str = typer.Option(..., "--env", help="Environment ID (env_01...)"),
    budget_usd: Optional[float] = typer.Option(None, "--budget-usd", help="Limit in US dollars for each single run"),
):
    """Create a scheduled deployment.

    Anthropic runs the schedule. Each run is a new session. The local
    'praisonai schedule' timer is not involved.

    The request is not repeated by itself. After a lost connection, check
    'praisonai managed deployments list' before you try again.

    Example:
        praisonai managed deployments create "Weekly report" --prompt "Write the report" --cron "0 20 * * 5" --timezone America/New_York --agent agent_01... --env env_01... --budget-usd 20
    """
    with _deployments("creating deployment") as manager:
        try:
            deployment = manager.create(
                name, prompt, cron, timezone, agent_id, environment_id, budget_usd=budget_usd
            )
        except (ValueError, RuntimeError, TypeError):  # refused here, nothing was sent
            raise
        except Exception as e:
            if not 400 <= (getattr(e, "status_code", None) or 0) < 500:
                typer.echo(
                    "The deployment may exist already. Check "
                    "'praisonai managed deployments list' before you try again."
                )
            raise
    typer.echo("Deployment created.")
    _print_deployment(deployment)


@deployments_app.command("pause")
def deployments_pause(
    deployment_id: str = typer.Argument(..., help="Deployment ID"),
):
    """Stop future scheduled runs. Sessions already started continue.

    Example:
        praisonai managed deployments pause DEPLOYMENT_ID
    """
    with _deployments("pausing deployment") as manager:
        manager.pause(deployment_id)
    typer.echo(f"Deployment {deployment_id} paused. Sessions already started continue.")


@deployments_app.command("unpause")
def deployments_unpause(
    deployment_id: str = typer.Argument(..., help="Deployment ID"),
):
    """Let a paused deployment run on its schedule again.

    Example:
        praisonai managed deployments unpause DEPLOYMENT_ID
    """
    with _deployments("unpausing deployment") as manager:
        manager.unpause(deployment_id)
    typer.echo(f"Deployment {deployment_id} unpaused.")


@deployments_app.command("archive")
def deployments_archive(
    deployment_id: str = typer.Argument(..., help="Deployment ID"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
):
    """Archive a deployment. This is final.

    Example:
        praisonai managed deployments archive DEPLOYMENT_ID
        praisonai managed deployments archive DEPLOYMENT_ID --yes
    """
    if not yes:
        confirm = typer.confirm(f"Archive deployment {deployment_id}? This is final.")
        if not confirm:
            typer.echo("Archiving cancelled.")
            raise typer.Exit(0)

    with _deployments("archiving deployment") as manager:
        manager.archive(deployment_id)
    typer.echo(f"Deployment {deployment_id} archived.")


@deployments_app.command("runs")
def deployments_runs(
    deployment_id: str = typer.Argument(..., help="Deployment ID"),
    limit: int = typer.Option(10, "--limit", "-l", help="Max runs to return"),
):
    """List the runs of a deployment.

    A run says whether a session was started, not whether its work finished.
    Look at the session with 'praisonai managed sessions get'.

    Example:
        praisonai managed deployments runs DEPLOYMENT_ID
    """
    with _deployments("listing runs") as manager:
        rows = manager.runs(deployment_id, limit=limit)
    if not rows:
        typer.echo("No runs found.")
        return
    typer.echo(f"{'RUN ID':<34} {'SESSION ID':<34} {'CREATED':<21} {'TRIGGER':<9} RESULT")
    typer.echo("-" * 118)
    for run in rows:
        error = run["error"]
        result = "session started"
        if error:
            result = ": ".join(filter(None, (error["type"] or "error", error["message"])))
        typer.echo(
            f"{run['id']:<34} {run['session_id'] or '-':<34} "
            f"{_format_run_time(run['created_at'], None):<21} {run['trigger'] or '-':<9} {result}"
        )
    _note_full_page(rows, limit)


# ─────────────────────────────────────────────────────────────────────────────
# Register sub-apps onto main app
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# sandbox lifecycle: ps / stop
# ─────────────────────────────────────────────────────────────────────────────

# Places worth polling for running sandboxes, derived from the registry rather
# than restated here. A hardcoded tuple meant a place contributed by another
# package could be provisioned but never listed or reclaimed -- and an
# unreclaimable cloud sandbox is a bill nobody sees.
#
# Excluded on purpose: "local" and "subprocess" run on this machine and have
# nothing to reclaim; "ssh" is someone else's machine, which is not ours to
# stop; "sandlock" is a process, not an instance; adapter-backed places have no
# cross-process registry to enumerate (see SandboxComputeAdapter).
_PS_EXCLUDED = frozenset({"local", "subprocess", "sandlock", "ssh", "native", "novita"})


def _ps_providers() -> tuple:
    """Places that can be listed and stopped, from the live registry."""
    try:
        from praisonaiagents.managed._compute_bridge import available_providers

        return tuple(p for p in available_providers() if p not in _PS_EXCLUDED)
    except Exception:
        return ("docker", "e2b", "modal", "daytona", "flyio", "tenki")


#: Optional override (tests patch it); ``None`` polls the live registry on each
#: call instead of walking it at import time and freezing a stale snapshot.
_PS_PROVIDERS: Optional[tuple] = None


def _discover_instances(provider_filter: Optional[str] = None):
    """Return (instances, errors) for reachable providers.

    ``instances`` is [(provider_name, InstanceInfo), ...].
    ``errors`` is [(provider_name, message), ...] for providers that were
    *available* (installed + configured) but failed while listing — those must
    surface, otherwise ``ps``/``stop --all`` would wrongly report an empty,
    successful inventory while sandboxes keep running.

    Providers that are not installed or not configured are skipped silently --
    absence of an E2B key is a normal state, not an error worth printing.
    """
    import asyncio

    from praisonaiagents.managed._compute_bridge import resolve_compute

    names = [provider_filter] if provider_filter else list(
        _PS_PROVIDERS if _PS_PROVIDERS is not None else _ps_providers()
    )
    found = []
    errors = []

    async def _collect():
        for name in names:
            try:
                provider = resolve_compute(name)
            except Exception:
                # Not installed / unknown provider. Silent unless explicitly
                # requested, where the user deserves to know it went nowhere.
                if provider_filter:
                    errors.append((name, "provider not installed or unknown"))
                continue
            try:
                if not getattr(provider, "is_available", True):
                    continue  # daemon down / no credentials — a normal state
            except Exception:
                continue
            try:
                for info in await provider.list_instances():
                    found.append((name, info))
            except Exception as e:
                # Available but listing failed: real error, never hide it.
                errors.append((name, str(e)))

    from praisonai._async_bridge import run_cli_coro
    run_cli_coro(_collect())
    return found, errors


def _format_uptime(created_at: float) -> str:
    import time

    if not created_at:
        return "-"
    seconds = max(0, int(time.time() - created_at))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    if seconds < 86400:
        return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"
    return f"{seconds // 86400}d{(seconds % 86400) // 3600:02d}h"


@app.command("ps")
def managed_ps(
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Only this provider (docker, e2b, modal, ...)"
    ),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output"),
):
    """List running agent sandboxes.

    Sandboxes normally shut themselves down when a run finishes, but a crashed
    or killed run can leave one behind. This shows what is still up, so nothing
    keeps burning resources unnoticed.

    Example:
        praisonai managed ps
        praisonai managed ps --provider docker
        praisonai managed ps --json
    """
    rows, errors = _discover_instances(provider)

    if as_json:
        typer.echo(json.dumps({
            "sandboxes": [
                {
                    "provider": name,
                    "instance_id": info.instance_id,
                    "status": getattr(info.status, "value", str(info.status)),
                    "endpoint": info.endpoint,
                    "created_at": info.created_at,
                    "metadata": info.metadata,
                }
                for name, info in rows
            ],
            "errors": [{"provider": name, "error": msg} for name, msg in errors],
        }, indent=2))
        raise typer.Exit(1 if errors else 0)

    if not rows:
        typer.echo("No running sandboxes.")
    else:
        typer.echo(f"{'INSTANCE ID':<26} {'PROVIDER':<10} {'STATUS':<10} {'UPTIME':<8} IMAGE")
        typer.echo("-" * 78)
        for name, info in rows:
            status = getattr(info.status, "value", str(info.status))
            image = (info.metadata or {}).get("image") or info.endpoint or ""
            typer.echo(
                f"{info.instance_id:<26} {name:<10} {status:<10} "
                f"{_format_uptime(info.created_at):<8} {image}"
            )
        typer.echo(f"\n{len(rows)} running. Stop with: praisonai managed stop <instance-id>")

    if errors:
        typer.echo("\nSome providers could not be queried (sandboxes may still be running):")
        for name, msg in errors:
            typer.echo(f"  {name}: {msg}")
        raise typer.Exit(1)


@app.command("stop")
def managed_stop(
    instance_id: Optional[str] = typer.Argument(None, help="Instance ID to stop"),
    all_instances: bool = typer.Option(False, "--all", help="Stop every running sandbox"),
    provider: Optional[str] = typer.Option(
        None, "--provider", "-p", help="Only this provider"
    ),
):
    """Stop a running agent sandbox (or all of them).

    Example:
        praisonai managed stop docker_a1b2c3d4
        praisonai managed stop --all
        praisonai managed stop --all --provider docker
    """
    import asyncio

    from praisonaiagents.managed._compute_bridge import resolve_compute

    if not instance_id and not all_instances:
        typer.echo("Give an instance ID or --all. See: praisonai managed ps")
        raise typer.Exit(1)

    rows, errors = _discover_instances(provider)
    if instance_id:
        rows = [r for r in rows if r[1].instance_id == instance_id]
        if not rows:
            typer.echo(f"No running sandbox with ID {instance_id!r}. See: praisonai managed ps")
            raise typer.Exit(1)

    if not rows and not errors:
        typer.echo("No running sandboxes.")
        return

    from praisonai._async_bridge import run_cli_coro
    stopped, failed = 0, 0
    for name, info in rows:
        try:
            run_cli_coro(resolve_compute(name).shutdown(info.instance_id))
            typer.echo(f"Stopped {info.instance_id} ({name})")
            stopped += 1
        except Exception as e:
            typer.echo(f"Failed to stop {info.instance_id} ({name}): {e}")
            failed += 1

    typer.echo(f"\n{stopped} stopped" + (f", {failed} failed" if failed else ""))

    if errors:
        # A provider we could not even inventory may still hold live sandboxes
        # we never got the chance to stop. Never claim a clean sweep.
        typer.echo("\nSome providers could not be queried (sandboxes may still be running):")
        for name, msg in errors:
            typer.echo(f"  {name}: {msg}")

    if failed or errors:
        raise typer.Exit(1)


app.add_typer(sessions_app, name="sessions")
app.add_typer(agents_app,   name="agents")
app.add_typer(envs_app,     name="envs")
app.add_typer(ids_app,      name="ids")
app.add_typer(deployments_app, name="deployments")
