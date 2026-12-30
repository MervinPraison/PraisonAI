"""
Memory command group for PraisonAI CLI.

Provides memory management commands.
"""

import typer

app = typer.Typer(help="Memory management")


@app.command("show")
def memory_show(
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of memories to show"),
):
    """Show stored memories."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['memory', 'show']
    if user_id:
        argv.extend(['--user-id', user_id])
    if limit is not None:
        argv.extend(['--limit', str(limit)])
    
    run_wrapper_command(argv, feature="memory")


@app.command("list")
def memory_list(
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of memories to show"),
):
    """List stored memories (alias for 'show')."""
    memory_show(user_id=user_id, limit=limit)


@app.command("add")
def memory_add(
    content: str = typer.Argument(..., help="Memory content to add"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Add a memory."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['memory', 'add', content]
    if user_id:
        argv.extend(['--user-id', user_id])
    
    run_wrapper_command(argv, feature="memory")


@app.command("search")
def memory_search(
    query: str = typer.Argument(..., help="Search query"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Search memories."""
    from praisonai_code._wrapper_bridge import run_wrapper_command
    
    argv = ['memory', 'search', query]
    if user_id:
        argv.extend(['--user-id', user_id])
    
    run_wrapper_command(argv, feature="memory")


@app.command("clear")
def memory_clear(
    target: str = typer.Argument(
        "short",
        help="What to clear: 'short' (short-term only) or 'all' (everything)",
    ),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip the confirmation prompt"),
):
    """Clear memories (short-term by default, everything with 'all').

    `--force` used to be declared and dropped: the command wiped memory with no
    prompt at all while advertising a safety flag. It now confirms first --
    matching the `memory learn clear` sibling in this same file -- and only
    `--force` (or a non-interactive stdin) skips the prompt.

    The `all` target was likewise unreachable: the docstring said "Clear all
    memories" while the command could only ever clear short-term.

    Examples:
        praisonai memory clear
        praisonai memory clear all --force
    """
    from praisonai_code._wrapper_bridge import run_wrapper_command

    target = (target or "short").lower()
    if target not in ("short", "all"):
        typer.echo(f"Unknown target: {target!r}. Use 'short' or 'all'.", err=True)
        raise typer.Exit(2)

    if not force:
        scope = "ALL memories" if target == "all" else "short-term memory"
        who = f" for user {user_id}" if user_id else ""
        if not typer.confirm(f"Clear {scope}{who}? This cannot be undone."):
            typer.echo("Cancelled.")
            raise typer.Exit(1)

    argv = ['memory', 'clear', target]
    if user_id:
        argv.extend(['--user-id', user_id])

    run_wrapper_command(argv, feature="memory")


def _file_memory(user_id):
    """The store that ``memory add`` and ``memory search`` use."""
    from praisonaiagents.memory import FileMemory

    return FileMemory(user_id=user_id or "default")


def _fail(message: str) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


@app.command("save")
def memory_save(
    name: str = typer.Argument(..., help="Session name"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Save the current memory as a named session."""
    try:
        _file_memory(user_id).save_session(name)
    except ValueError as exc:
        _fail(str(exc))
    typer.echo(f"Session saved: {name}")


@app.command("resume")
def memory_resume(
    name: str = typer.Argument(..., help="Session name"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Load the short-term memory of a saved session."""
    try:
        _file_memory(user_id).resume_session(name)
    except (ValueError, FileNotFoundError) as exc:
        _fail(str(exc))
    typer.echo(f"Session resumed: {name}")


@app.command("sessions")
def memory_sessions(
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """List saved sessions."""
    sessions = _file_memory(user_id).list_sessions()
    for session in sessions:
        typer.echo(f"{session['name']} (saved: {session['saved_at']})")
    if not sessions:
        typer.echo("No saved sessions found.")


@app.command("checkpoint")
def memory_checkpoint(
    name: str = typer.Argument(None, help="Checkpoint name (default: a generated one)"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Save a copy of the whole memory."""
    try:
        checkpoint_id = _file_memory(user_id).create_checkpoint(name)
    except ValueError as exc:
        _fail(str(exc))
    typer.echo(f"Checkpoint created: {checkpoint_id}")


@app.command("restore")
def memory_restore(
    checkpoint_id: str = typer.Argument(..., help="Checkpoint name"),
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """Replace the memory by the copy in a checkpoint."""
    try:
        restored = _file_memory(user_id).restore_checkpoint(checkpoint_id)
    except ValueError as exc:
        _fail(str(exc))
    if not restored:
        _fail(f"Checkpoint '{checkpoint_id}' not found")
    typer.echo(f"Checkpoint restored: {checkpoint_id}")


@app.command("checkpoints")
def memory_checkpoints(
    user_id: str = typer.Option(None, "--user-id", help="User ID for memory isolation"),
):
    """List checkpoints."""
    checkpoints = _file_memory(user_id).list_checkpoints()
    for checkpoint in checkpoints:
        typer.echo(f"{checkpoint['id']} (created: {checkpoint['created_at']})")
    if not checkpoints:
        typer.echo("No checkpoints found.")


# Learn subcommand group
learn_app = typer.Typer(help="Continuous learning management")
app.add_typer(learn_app, name="learn")


@learn_app.command("status")
def learn_status(
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    scope: str = typer.Option("private", "--scope", "-s", help="Scope (private/shared)"),
):
    """Show learning status and statistics."""
    from praisonaiagents.memory.learn import LearnManager
    from praisonaiagents.config.feature_configs import LearnConfig
    
    config = LearnConfig()
    manager = LearnManager(config=config, user_id=user_id)
    stats = manager.get_stats()
    
    typer.echo(f"\n📚 Learning Status for user: {user_id}")
    typer.echo(f"   Scope: {scope}")
    typer.echo("-" * 40)
    
    if not stats:
        typer.echo("No learning stores enabled.")
        return
    
    total = 0
    for store_name, count in stats.items():
        typer.echo(f"   {store_name}: {count} entries")
        total += count
    
    typer.echo("-" * 40)
    typer.echo(f"   Total: {total} entries")


@learn_app.command("show")
def learn_show(
    store: str = typer.Argument("all", help="Store to show (persona/insights/threads/patterns/decisions/feedback/improvements/all)"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of entries to show"),
):
    """Show learned entries."""
    from praisonaiagents.memory.learn import LearnManager
    from praisonaiagents.config.feature_configs import LearnConfig
    
    config = LearnConfig(
        persona=True,
        insights=True,
        thread=True,
        patterns=True,
        decisions=True,
        feedback=True,
        improvements=True,
    )
    manager = LearnManager(config=config, user_id=user_id)
    
    if store == "all":
        context = manager.get_learning_context(limit_per_store=limit)
        for store_name, entries in context.items():
            if entries:
                typer.echo(f"\n📁 {store_name.upper()}")
                typer.echo("-" * 40)
                for entry in entries:
                    typer.echo(f"  [{entry['id'][:20]}...] {entry['content'][:60]}...")
    else:
        context = manager.get_learning_context(limit_per_store=limit)
        if store in context:
            entries = context[store]
            typer.echo(f"\n📁 {store.upper()}")
            typer.echo("-" * 40)
            for entry in entries:
                typer.echo(f"  [{entry['id'][:20]}...] {entry['content']}")
        else:
            typer.echo(f"Store '{store}' not found or empty.")


@learn_app.command("add")
def learn_add(
    content: str = typer.Argument(..., help="Content to learn"),
    store: str = typer.Option("insights", "--store", "-s", help="Store type (persona/insights/patterns)"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
):
    """Add a learning entry."""
    from praisonaiagents.memory.learn import LearnManager
    from praisonaiagents.config.feature_configs import LearnConfig
    
    config = LearnConfig(
        persona=(store == "persona"),
        insights=(store == "insights"),
        patterns=(store == "patterns"),
        thread=(store == "threads"),
        decisions=(store == "decisions"),
        feedback=(store == "feedback"),
        improvements=(store == "improvements"),
    )
    manager = LearnManager(config=config, user_id=user_id)
    
    entry = None
    if store == "persona":
        entry = manager.capture_persona(content)
    elif store == "insights":
        entry = manager.capture_insight(content)
    elif store == "patterns":
        entry = manager.capture_pattern(content)
    elif store == "decisions":
        entry = manager.capture_decision(content)
    elif store == "feedback":
        entry = manager.capture_feedback(content)
    elif store == "improvements":
        entry = manager.capture_improvement(content)
    else:
        typer.echo(f"Unknown store: {store}")
        raise typer.Exit(1)
    
    if entry:
        typer.echo(f"✅ Added to {store}: {entry.id}")
    else:
        typer.echo(f"❌ Failed to add to {store}")


@learn_app.command("search")
def learn_search(
    query: str = typer.Argument(..., help="Search query"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    limit: int = typer.Option(10, "--limit", "-l", help="Max results per store"),
):
    """Search across all learning stores."""
    from praisonaiagents.memory.learn import LearnManager
    from praisonaiagents.config.feature_configs import LearnConfig
    
    config = LearnConfig(
        persona=True,
        insights=True,
        thread=True,
        patterns=True,
        decisions=True,
        feedback=True,
        improvements=True,
    )
    manager = LearnManager(config=config, user_id=user_id)
    
    results = manager.search(query, limit=limit)
    
    if not results:
        typer.echo(f"No results found for: {query}")
        return
    
    typer.echo(f"\n🔍 Search results for: {query}")
    for store_name, entries in results.items():
        typer.echo(f"\n📁 {store_name.upper()}")
        typer.echo("-" * 40)
        for entry in entries:
            typer.echo(f"  {entry['content'][:80]}...")


@learn_app.command("clear")
def learn_clear(
    store: str = typer.Argument("all", help="Store to clear (or 'all')"),
    user_id: str = typer.Option("default", "--user-id", "-u", help="User ID"),
    force: bool = typer.Option(False, "--force", "-f", help="Skip confirmation"),
):
    """Clear learning entries."""
    from praisonaiagents.memory.learn import LearnManager
    from praisonaiagents.config.feature_configs import LearnConfig
    
    if not force:
        confirm = typer.confirm(f"Clear {store} learning data for user {user_id}?")
        if not confirm:
            typer.echo("Cancelled.")
            return
    
    config = LearnConfig(
        persona=True,
        insights=True,
        thread=True,
        patterns=True,
        decisions=True,
        feedback=True,
        improvements=True,
    )
    manager = LearnManager(config=config, user_id=user_id)
    
    cleared = manager.clear_all()
    
    typer.echo("\n🗑️  Cleared learning data:")
    for store_name, count in cleared.items():
        typer.echo(f"   {store_name}: {count} entries")
