"""
PraisonAI CLI Typer Application.

Main Typer app that registers all command groups and handles global options.
"""

import copy
import importlib
from enum import Enum
from typing import Optional, Dict, Tuple, List

import typer
import click
from typer.core import TyperGroup
from typer.main import get_command as typer_get_command

from .output.console import OutputController, OutputMode, set_output_controller
from .state.identifiers import create_context
from .help_categories import category_for

# Single source of truth for the terminal fallback model; entry points route
# through resolve_default_model() and never re-declare this literal.
from praisonai_code.llm.env import DEFAULT_FALLBACK_MODEL as _DEFAULT_MODEL


def _setup_langfuse_observability(*, verbose: bool = False) -> None:
    """Set up Langfuse observability by wiring TraceSink to action emitter."""
    try:
        from praisonai_code._wrapper_bridge import import_wrapper_module
        langfuse = import_wrapper_module("praisonai.observability.langfuse")
        if langfuse is None:
            return
        LangfuseSink = langfuse.LangfuseSink
        from praisonaiagents.trace.protocol import TraceEmitter, set_default_emitter
        from praisonaiagents.trace.context_events import ContextTraceEmitter, set_context_emitter
        import atexit
        
        # Create LangfuseSink (auto-reads env vars)
        sink = LangfuseSink()
        
        # Set up action-level trace emitter (covers RouterAgent / PlanningAgent)
        emitter = TraceEmitter(sink=sink, enabled=True)
        set_default_emitter(emitter)
        
        # Set up context-level trace emitter (captures Agent.start() lifecycle)
        context_emitter = ContextTraceEmitter(sink=sink.context_sink(), enabled=True)
        set_context_emitter(context_emitter)
        
        # Register atexit close for the sink
        atexit.register(sink.close)
        
    except ImportError:
        # Gracefully degrade if Langfuse not installed
        pass
    except Exception as e:
        # Avoid breaking CLI if observability setup fails
        if verbose:
            typer.echo(f"Warning: failed to initialize Langfuse observability: {e}", err=True)


def _setup_langextract_observability(*, verbose: bool = False) -> None:
    """Set up Langextract observability by wiring TraceSink to action emitter."""
    try:
        import importlib.util
        
        # Explicitly check if langextract is available before attempting to use it
        if importlib.util.find_spec('langextract') is None:
            if verbose:
                typer.echo("Warning: langextract is not installed. Install with: pip install 'praisonai[langextract]'", err=True)
            return
        
        from praisonai_code._wrapper_bridge import import_wrapper_module
        langextract_mod = import_wrapper_module("praisonai.observability.langextract")
        if langextract_mod is None:
            return
        LangextractSink = langextract_mod.LangextractSink
        LangextractSinkConfig = langextract_mod.LangextractSinkConfig
        from praisonaiagents.trace.protocol import TraceEmitter, set_default_emitter
        import os
        import atexit
        
        # Build LangextractSinkConfig from env vars
        config = LangextractSinkConfig(
            output_path=os.getenv("PRAISONAI_LANGEXTRACT_OUTPUT", "praisonai-trace.html"),
            auto_open=os.getenv("PRAISONAI_LANGEXTRACT_AUTO_OPEN", "false").lower() == "true",
        )
        
        # Create LangextractSink
        sink = LangextractSink(config=config)
        
        # Ensure sink is closed on exit to write the trace file
        atexit.register(sink.close)
        
        # Set up action-level trace emitter (covers RouterAgent / PlanningAgent)
        emitter = TraceEmitter(sink=sink, enabled=True)
        set_default_emitter(emitter)

        # Bridge the context emitter so regular Agent.start / tool calls / LLM
        # responses are captured as well.  Without this, typical single-agent
        # flows produce an empty trace (no agent_start/end, no tool events).
        def warn_handler(msg: str):
            if verbose:
                typer.echo(f"Warning: {msg}", err=True)
                
        LangextractSink.bridge_context_events(
            sink=sink,
            session_id="praisonai-cli",
            warn_callback=warn_handler
        )

    except ImportError:
        # Gracefully degrade if langextract not installed
        if verbose:
            typer.echo("Warning: langextract is not installed. Install with: pip install 'praisonai[langextract]'", err=True)
    except Exception as e:
        # Avoid breaking CLI if observability setup fails
        if verbose:
            typer.echo(f"Warning: failed to initialize langextract observability: {e}", err=True)


def _help_panel_unset(command: click.Command) -> bool:
    """Return True when ``command`` has no explicit ``rich_help_panel``.

    Typer leaves the attribute as a ``DefaultPlaceholder`` (not ``None``) for
    commands that don't set one, so both cases must be treated as "unset" before
    we assign a category.
    """
    panel = getattr(command, "rich_help_panel", None)
    if panel is None:
        return True
    # ``DefaultPlaceholder`` is Typer's sentinel for "value not provided".
    return type(panel).__name__ == "DefaultPlaceholder"


class OutputFormat(str, Enum):
    """Output format options."""
    text = "text"
    json = "json"
    stream_json = "stream-json"


# Command registry for lazy loading
_LAZY_COMMANDS: Dict[str, Tuple[str, str, str]] = {
    # Core commands
    "init": (".commands.init", "app", "Initialise the .praisonai/ project convention"),
    "config": (".commands.config", "app", "Configuration management"),
    "traces": (".commands.traces", "app", "Trace collection management"),
    "env": (".commands.environment", "app", "Environment and diagnostics"),
    "auth": (".commands.auth", "app", "Credential management"),
    "session": (".commands.session", "app", "Session management"),
    "usage": (".commands.usage", "app", "Local token/cost usage reporting"),
    "completion": (".commands.completion", "app", "Shell completion scripts"),
    "version": (".commands.version", "app", "Version information"),
    "upgrade": (".commands.upgrade", "app", "Update the managed PraisonAI CLI install"),
    "uninstall": (".commands.uninstall", "app", "Remove the managed PraisonAI CLI install"),
    "debug": (".commands.debug", "app", "Debug and test interactive flows"),
    "lsp": (".commands.lsp", "app", "LSP service lifecycle"),
    "diag": (".commands.diag", "app", "Diagnostics export"),
    "doctor": (".commands.doctor", "app", "Health checks and diagnostics"),
    "setup": (".commands.setup", "app", "Interactive onboarding / configuration wizard"),
    "onboard": ("praisonai_bot.cli.commands.onboard", "app", "Messaging bot onboarding wizard"),
    "obs": (".commands.obs", "app", "Observability diagnostics and management"),
    "validate": ("praisonai.cli.commands.validate", "app", "Validate YAML configuration files"),
    "acp": (".commands.acp", "app", "Agent Client Protocol server"),
    "mcp": ("praisonai_mcp.cli.commands.mcp", "app", "MCP server management"),
    "connectors": ("praisonai_mcp.cli.commands.connectors", "app", "Connect remote MCP services (GitHub, Linear, Notion...)"),
    "connect": ("praisonai_mcp.cli.commands.connect", "app", "Connect editors and agents (Cursor, Claude, Codex...) to PraisonAI"),
    "serve": (".commands.serve", "app", "API server management"),
    "daemon": (".commands.daemon", "app", "Warm local runtime (keeps MCP/provider clients hot)"),
    "attach": (".commands.attach", "app", "Attach to a live session on the warm runtime"),
    "schedule": ("praisonai.cli.commands.schedule", "app", "Scheduler management"),
    "run": (".commands.run", "app", "Run agents"),
    "checkpoint": (".commands.checkpoint", "app", "File-level checkpoint management (save/restore/diff)"),
    "profile": ("praisonai.cli.commands.profile", "app", "Performance profiling and diagnostics"),
    "benchmark": (".commands.benchmark", "app", "Comprehensive performance benchmarking"),
    "perf": (".commands.perf", "app", "Check import time and memory of praisonaiagents"),
    "lite": (".commands.lite", "app", "Small agent without heavy dependencies"),
    "paths": (".commands.paths", "app", "Storage path inspection and migration"),
    
    # Terminal-native commands
    "chat": (".commands.chat", "app", "Terminal-native interactive chat (REPL)"),
    "code": (".commands.code", "app", "Terminal-native code assistant"),
    "call": (".commands.call", "app", "Voice/call interaction mode"),
    "realtime": ("praisonai.cli.commands.realtime", "app", "Realtime interaction mode"),
    "train": ("praisonai_train.cli.commands.train", "app", "Model training and fine-tuning"),
    "ui": (".commands.ui", "app", "Clean Chat UI (praisonaiui)"),
    "context": ("praisonai.cli.commands.context", "app", "Context management"),
    "research": (".commands.research", "app", "Research and analysis"),
    "memory": (".commands.memory", "app", "Memory management"),
    "workflow": (".commands.workflow", "app", "Workflow management"),
    "tools": (".commands.tools", "app", "Tool management"),
    "n8n": ("praisonai.cli.commands.n8n", "app", "n8n visual workflow editor integration"),
    "knowledge": ("praisonai.cli.commands.knowledge", "app", "Knowledge base management (legacy)"),
    "rag": ("praisonai.cli.commands.rag", "app", "RAG commands (legacy - use index/query instead)"),
    "agents": (".commands.agents", "app", "Agent management"),
    "agent": (".commands.agent", "app", "Custom agent definitions management"),
    "command": (".commands.command", "app", "Custom command definitions management"),
    "skills": (".commands.skills", "app", "Skill management"),
    "eval": (".commands.eval", "app", "Evaluation and testing"),
    "templates": (".commands.templates", "app", "Template management"),
    "recipe": ("praisonai.cli.commands.recipe", "app", "Recipe management"),
    "todo": (".commands.todo", "app", "Todo/task management"),
    "docs": ("praisonai.cli.commands.docs", "app", "Documentation management"),
    "commit": (".commands.commit", "app", "AI-assisted git commits"),
    "ship": (".commands.ship", "app", "Commit, push and open a draft PR (never merges)"),
    "steward": (".commands.steward", "app", "Watch a PR and fix checks, conflicts and comments (never merges)"),
    "approvals": (".commands.approvals", "app", "Check a PR against .praisonai/approvals.yml"),
    "publish": (".commands.publish", "app", "Package publishing"),
    "hooks": (".commands.hooks", "app", "Hook management"),
    "rules": (".commands.rules", "app", "Rules management"),
    "permissions": (".commands.permissions", "permissions", "Tool approval and permission management"),
    "registry": (".commands.registry", "app", "Registry management"),
    "package": (".commands.package", "app", "Package management"),
    "endpoints": (".commands.endpoints", "app", "API endpoint management"),
    "test": (".commands.test", "app", "Run test suite with tier and provider options"),
    "examples": ("praisonai.cli.commands.examples", "app", "Run and manage example files"),
    "batch": ("praisonai.cli.commands.batch", "app", "Run all PraisonAI scripts in current folder"),
    "replay": ("praisonai.cli.commands.replay", "app", "Context replay for debugging agent execution"),
    "loop": (".commands.loop", "app", "Autonomous agent execution loops"),
    "tracker": (".commands.tracker", "app", "Autonomous agent tracking with step-by-step analysis"),
    "github": (".commands.github", "app", "GitHub native context tracking and Issue triage"),
    "audit": ("praisonai.cli.commands.audit", "audit", "Compliance auditing"),
    "managed": ("praisonai.cli.commands.managed", "app", "Managed Agents (Anthropic cloud-hosted backend)"),
    "models": (".commands.models", "app", "List and describe available models"),
    "decisions": (".commands.decisions", "app", "System One / Jev typed decision models"),
    "backends": (".commands.backends", "app", "List registered CLI backends"),

    # Resident commands — see ``_*_RESIDENT_COMMANDS`` below. Their implementation
    # lives in a sibling package, so the entry carries that package's absolute
    # module path (the dispatcher imports exactly what is written here). The
    # entry itself is what advertises the command in ``--help``; when that
    # package is missing the command is listed with an install hint instead.
    "bot": ("praisonai_bot.cli.commands.bot", "app", "Messaging bots with full agent capabilities"),
    "gateway": ("praisonai_bot.cli.commands.gateway", "app", "Multi-bot WebSocket gateway server"),
    "pairing": ("praisonai_bot.cli.commands.pairing", "app", "Manage bot user pairing"),
    "identity": ("praisonai_bot.cli.commands.identity", "app", "Manage cross-platform user identity links"),
    "kanban": ("praisonai_bot.cli.commands.kanban", "app", "Kanban task management"),
    "claw": ("praisonai_bot.cli.commands.claw", "app", "Deprecated: use 'praisonai dashboard'"),
    "mint_link": ("praisonai_bot.cli.commands.mint_link", "app", "Generate gateway magic links"),
    "dashboard": ("praisonai.cli.commands.dashboard", "app", "PraisonAI Dashboard: chat, agents, memory, knowledge, cron and more"),

    "browser": ("praisonai_browser.cli.commands.browser", "app", "Browser automation (extension bridge, CDP, Playwright)"),
    "browser-tool": (".commands.browser_tool", "app", "praisonai-tools browser automation (snapshot/click/navigate)"),
    "computer": ("praisonai.cli.commands.computer", "app", "Real-time desktop visual guidance and computer-use agent"),
    "plugins": (".commands.plugins", "app", "Plugin management and inspection"),
    "sandbox": (".commands.sandbox", "app", "Sandbox container management"),
    "flow": ("praisonai.cli.commands.flow", "app", "Visual workflow builder (Langflow)"),
    "langfuse": ("praisonai.cli.commands.langfuse", "app", "Langfuse observability platform"),
    "langextract": ("praisonai.cli.commands.langextract", "app", "Langextract visual trace layer"),
    "port": (".commands.port", "app", "Manage port usage and resolve conflicts"),
    "up": (".commands.up", "app", "Start unified PraisonAI stack (Langfuse + Langflow)"),
}

# Commands that never build an agent skip loading the permission rules, which may
# fetch a managed config. ``run`` loads them itself, with its flags on top.
_SKIP_PERMISSION_RULES = frozenset({
    "auth", "backends", "completion", "config", "models", "paths", "port",
    "run", "traces", "uninstall", "upgrade", "usage", "version",
})

# Commands that call a model and read the ``.env`` of the working directory before
# they look for a key (``None``: plain ``praisonai``). Commands left out read it
# themselves (``run``, after its own flags) or must not: ``gateway`` lets ``~/.praisonai/.env`` win over it.
_PROJECT_ENV_COMMANDS = frozenset({None, "chat", "code", "loop", "tracker", "eval", "research", "schedule"})

# C9: Bot/channel commands implemented in ``praisonai_bot.cli.commands.*``.
# Their ``_LAZY_COMMANDS`` entries point there; ``get_command()`` serves them only
# when the bot package is installed; standalone ``praisonai-code`` hides them from ``--help``.
_BOT_RESIDENT_COMMANDS = frozenset({
    "bot",
    "gateway",
    "pairing",
    "identity",
    "onboard",
    "kanban",
    "claw",
    "mint_link",
})

# C8: Typer modules whose implementation lives in ``praisonai.cli.commands.*`` only
# (no ``praisonai_code.cli.commands.*`` copy). ``get_command()`` loads these via
# absolute import when the wrapper is installed; standalone installs hide them from
# ``--help``. Add names here as commands are repatriated from praisonai-code.
_WRAPPER_RESIDENT_COMMANDS = frozenset({
    "dashboard",
    # C8.2 Batch A — observability / integrations
    "langfuse",
    "langextract",
    "flow",
    "n8n",
    "replay",
    # C8.2 Batch B — managed / examples (train extracted to praisonai-train in C10)
    "managed",
    "examples",
    "standardise",
    # C8.2 Batch C — docs / schedule / batch
    "docs",
    "schedule",
    "batch",
    # C8.2 Batch D — legacy / RAG / profile
    "rag",
    "knowledge",
    "realtime",
    "profile",
    "audit",
    "app",
    # C8.3 — feature-heavy commands
    "context",
    "recipe",
    "validate",
    "computer",
})

# C10: Training commands implemented in ``praisonai_train.cli.commands.*``.
# Their ``_LAZY_COMMANDS`` entries point there; ``get_command()`` serves them only
# when the train package is installed; standalone ``praisonai-code`` hides them from ``--help``.
_TRAIN_RESIDENT_COMMANDS = frozenset({
    "train",
})

# C14: Deploy commands implemented in ``praisonai_deploy.cli.commands.*``.
_DEPLOY_RESIDENT_COMMANDS = frozenset({
    "deploy",
})

# C11: Browser automation commands implemented in ``praisonai_browser.cli.commands.*``.
# Their ``_LAZY_COMMANDS`` entries point there; ``get_command()`` serves them only
# when the browser package is installed; standalone ``praisonai-code`` hides them from ``--help``.
_BROWSER_RESIDENT_COMMANDS = frozenset({
    "browser",
})

# C12: MCP server commands implemented in ``praisonai_mcp.cli.commands.*``.
_MCP_RESIDENT_COMMANDS = frozenset({
    "mcp",
    "connectors",
    "connect",
})

# Backward-compatible alias (C7.1 name).
_WRAPPER_COMMANDS = _WRAPPER_RESIDENT_COMMANDS

# Special commands that need custom handling
_SPECIAL_COMMANDS = {
    "tui": (".features.tui.debug", "create_debug_app", "Interactive TUI and simulation"),
    "queue": (".features.tui.cli", "create_queue_app", "Queue management"),
}


from praisonai_code._wrapper_bridge import wrapper_available
from praisonai_code._bot_bridge import bot_package_available
from praisonai_code._train_bridge import train_package_available
from praisonai_code._browser_bridge import browser_package_available
from praisonai_code._mcp_bridge import mcp_package_available
from praisonai_code._deploy_bridge import deploy_package_available


# Resident command set -> (availability probe in this module, package to install).
# Probes are looked up by name at call time so tests can monkeypatch them here.
_RESIDENT_OWNERS = (
    (_WRAPPER_RESIDENT_COMMANDS, "wrapper_available", "praisonai"),
    (_BOT_RESIDENT_COMMANDS, "bot_package_available", "praisonai-bot"),
    (_TRAIN_RESIDENT_COMMANDS, "train_package_available", "praisonai-train"),
    (_BROWSER_RESIDENT_COMMANDS, "browser_package_available", "praisonai-browser"),
    (_MCP_RESIDENT_COMMANDS, "mcp_package_available", "praisonai-mcp"),
    (_DEPLOY_RESIDENT_COMMANDS, "deploy_package_available", "praisonai-deploy"),
)


def _missing_package(name: str) -> Optional[str]:
    """Package to install for resident command ``name``, or ``None`` if it is available."""
    for names, probe, package in _RESIDENT_OWNERS:
        if name in names and not globals()[probe]():
            return package
    return None


def _install_hint_command(name: str, package: str, description: str = "") -> click.Command:
    """A stand-in for a command whose package is not installed: one line, exit 1."""

    def _hint() -> None:
        typer.echo(f"`praisonai {name}` needs {package}: pip install {package}", err=True)
        raise SystemExit(1)

    hint = f"(needs: pip install {package})"
    help_text = f"{description}  {hint}" if description else hint
    return click.Command(
        name,
        callback=_hint,
        help=help_text,
        short_help=help_text,  # keep the hint in plain-click help, which truncates
        add_help_option=False,
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
    )


# ``ctx.meta`` key set while the group prints its own command table.
_LISTING_KEY = f"{__name__}.listing"


def _to_click_command(ctx: Optional[click.Context], sub_app) -> click.Command:
    """Turn a loaded ``sub_app`` into the click command to run or list.

    Building every subcommand's options is about a fifth of ``praisonai --help``,
    and the table shows none of them. So while listing, a group is built by Typer
    from the same app without its children: the name, help and flags still come
    from the command itself. An app Typer collapses to its only command has to be
    built in full, as that command's help is what the table shows.
    """
    if isinstance(sub_app, click.Command):
        return sub_app
    if (
        ctx is not None
        and ctx.meta.get(_LISTING_KEY)
        and isinstance(sub_app, typer.Typer)  # ``computer`` is a proxy object
    ):
        try:
            from typer.main import get_group

            if sub_app.registered_callback or len(sub_app.registered_commands) > 1:
                childless = copy.copy(sub_app)
                childless.registered_commands = []
                childless.registered_groups = []
                return get_group(childless)
        except Exception:
            pass  # only a shortcut: if Typer's internals change, build in full
    return typer_get_command(sub_app)


class LazyCommandGroup(TyperGroup):
    """Click Group that lazily loads subcommands from registry."""
    
    def format_help(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """Print the help, loading commands only as far as the table needs."""
        ctx.meta[_LISTING_KEY] = True
        try:
            super().format_help(ctx, formatter)
        finally:
            del ctx.meta[_LISTING_KEY]

    def list_commands(self, ctx: click.Context) -> List[str]:
        """Return list of available commands without importing them."""
        # Start with commands from parent (already registered commands)
        commands = set(super().list_commands(ctx))
        
        # Advertise the full command set on every install footprint. A resident
        # command whose package is missing resolves to an install-hint stub in
        # ``get_command`` (metadata only, no import), so it shows in ``--help``
        # with a ``pip install`` hint instead of vanishing.
        commands.update(_LAZY_COMMANDS)
        commands.update(_DEPLOY_RESIDENT_COMMANDS)
        commands.update(_SPECIAL_COMMANDS.keys())

        # Add retrieval commands (these are registered via register_commands)
        commands.update(["index", "query", "search"])
        commands.update(["standardise", "standardize"])

        # ``app`` is wrapper-resident (C8.2); keep it advertised only with the
        # wrapper, since its standalone fallback is a different command.
        if wrapper_available():
            commands.add("app")
        
        return sorted(list(commands))
    
    def get_command(self, ctx: click.Context, name: str) -> Optional[click.Command]:
        """Lazily import and return the command, tagged with its help category."""
        command = self._resolve_command(ctx, name)
        if command is not None:
            # ``typer_get_command`` yields ``""`` for a ``typer.Typer(help=…)``
            # declared without ``name=``, and collapses a single-command app to
            # that command's own name. Either way the resulting ``command.name``
            # does not match the registry key the user must actually type, so the
            # ``--help`` panel renders a blank or wrong name. The registry key is
            # the source of truth for the typeable name — pin it here.
            if command.name != name:
                command.name = name
            if _help_panel_unset(command):
                # Group the command into a categorised ``--help`` panel. This is
                # the single hook Typer's rich renderer reads; setting it lazily
                # here keeps the registry the source of truth without importing
                # every command up front just to categorise it. Commands that
                # explicitly declare their own ``rich_help_panel`` keep it.
                command.rich_help_panel = category_for(name)
        return command

    def _resolve_command(self, ctx: click.Context, name: str) -> Optional[click.Command]:
        """Lazily import and return the command (without category tagging)."""
        # First check if command is already registered (e.g., retrieval commands)
        existing = super().get_command(ctx, name)
        if existing is not None:
            return existing

        # Resident command whose package is not installed: serve a one-line
        # install hint (listed in ``--help``, exit 1 when invoked) and never
        # attempt the import.
        if name in _LAZY_COMMANDS or name in _DEPLOY_RESIDENT_COMMANDS or name in ("standardise", "standardize"):
            owner = "standardise" if name == "standardize" else name
            package = _missing_package(owner)
            if package is not None:
                description = _LAZY_COMMANDS[name][2] if name in _LAZY_COMMANDS else ""
                if name in _DEPLOY_RESIDENT_COMMANDS:
                    description = "Deploy agents"
                return _install_hint_command(name, package, description)

        if name in _DEPLOY_RESIDENT_COMMANDS:
            try:
                module = importlib.import_module(f"praisonai_deploy.cli.commands.{name}")
                sub_app = getattr(module, "app")
                return _to_click_command(ctx, sub_app)
            except (ImportError, AttributeError) as e:
                typer.echo(f"Error loading command '{name}': {e}", err=True)
                return None
        
        # Check regular lazy commands
        if name in _LAZY_COMMANDS:
            module_path, attr_name, _ = _LAZY_COMMANDS[name]
            try:
                # The table is the single source of truth for where a command
                # lives: resident entries carry an absolute path (``__package__``
                # is ignored for those), local ones a relative ``.commands.*``.
                # ``tests/unit/test_lazy_command_paths.py`` imports every entry
                # this same way so a dangling path fails in CI, not at first use.
                module = importlib.import_module(module_path, __package__)
                sub_app = getattr(module, attr_name)
                return _to_click_command(ctx, sub_app)
            except (ImportError, AttributeError) as e:
                typer.echo(f"Error loading command '{name}': {e}", err=True)
                return None

        # Check special commands
        if name in _SPECIAL_COMMANDS:
            module_path, func_name, _ = _SPECIAL_COMMANDS[name]
            try:
                module = importlib.import_module(module_path, __package__)
                create_func = getattr(module, func_name)
                sub_app = create_func()
                if sub_app:
                    return _to_click_command(ctx, sub_app)
            except (ImportError, AttributeError) as e:
                typer.echo(f"Error loading command '{name}': {e}", err=True)
                return None
        
        # Handle standardise/standardize — impl in wrapper (C8.2)
        if name in ["standardise", "standardize"]:
            return self._get_standardise_command()
        
        # Handle app command — impl in wrapper when installed (C8.2)
        if name == "app":
            if wrapper_available():
                try:
                    module = importlib.import_module("praisonai.cli.commands.app")
                    sub_app = getattr(module, "app")
                    return _to_click_command(ctx, sub_app)
                except (ImportError, AttributeError):
                    pass
            return self._get_app_command()
        
        return None
    
    def _standardise_impl(self):
        """Load standardise helpers from the wrapper package."""
        from praisonai_code._wrapper_bridge import import_wrapper_module
        return import_wrapper_module("praisonai.cli.commands.standardise")

    def _get_standardise_command(self) -> Optional[click.Command]:
        """Get the standardise command group."""
        try:
            standardise_app = typer.Typer()
            
            @standardise_app.command("check")
            def standardise_check(
                path: str = typer.Option(".", "--path", "-p", help="Project root path"),
                feature: str = typer.Option(None, "--feature", help="Specific feature slug"),
                scope: str = typer.Option("all", "--scope", help="Scope: all, docs, examples, sdk, cli"),
                ci: bool = typer.Option(False, "--ci", help="CI mode"),
            ):
                """Check for standardisation issues."""
                _run_check = self._standardise_impl()._run_check
                import argparse
                args = argparse.Namespace(path=path, feature=feature, scope=scope, ci=ci, dry_run=True)
                _run_check(args)
            
            @standardise_app.command("report")
            def standardise_report(
                path: str = typer.Option(".", "--path", "-p", help="Project root path"),
                format: str = typer.Option("text", "--format", "-f", help="Format: text, json, markdown"),
                output: str = typer.Option(None, "--output", "-o", help="Output file"),
                ci: bool = typer.Option(False, "--ci", help="CI mode"),
            ):
                """Generate detailed report."""
                _run_report = self._standardise_impl()._run_report
                import argparse
                args = argparse.Namespace(path=path, format=format, output=output, ci=ci, feature=None, scope="all", dry_run=True)
                _run_report(args)
            
            @standardise_app.command("fix")
            def standardise_fix(
                path: str = typer.Option(".", "--path", "-p", help="Project root path"),
                feature: str = typer.Option(None, "--feature", help="Specific feature slug"),
                apply: bool = typer.Option(False, "--apply", help="Actually apply changes"),
                no_backup: bool = typer.Option(False, "--no-backup", help="Don't create backups"),
            ):
                """Fix standardisation issues."""
                _run_fix = self._standardise_impl()._run_fix
                import argparse
                args = argparse.Namespace(path=path, feature=feature, apply=apply, no_backup=no_backup, scope="all", ci=False, dry_run=not apply)
                _run_fix(args)
            
            @standardise_app.command("init")
            def standardise_init(
                feature: str = typer.Argument(..., help="Feature slug to initialise"),
                path: str = typer.Option(".", "--path", "-p", help="Project root path"),
                apply: bool = typer.Option(False, "--apply", help="Actually create files"),
            ):
                """Initialise a new feature with all required artifacts."""
                _run_init = self._standardise_impl()._run_init
                import argparse
                args = argparse.Namespace(feature=feature, path=path, apply=apply, scope="all", ci=False, dry_run=not apply)
                _run_init(args)
            
            @standardise_app.command("ai")
            def standardise_ai(
                feature: str = typer.Argument(..., help="Feature slug to generate content for"),
                gen_type: str = typer.Option("all", "--type", "-t", help="Type: docs, examples, all"),
                apply: bool = typer.Option(False, "--apply", help="Actually create files"),
                verify: bool = typer.Option(False, "--verify", help="Verify with AI"),
                model: str = typer.Option(_DEFAULT_MODEL, "--model", help="LLM model"),
                path: str = typer.Option(".", "--path", "-p", help="Project root path"),
            ):
                """AI-powered generation of docs/examples."""
                _run_ai = self._standardise_impl()._run_ai
                import argparse
                args = argparse.Namespace(feature=feature, type=gen_type, apply=apply, verify=verify, model=model, path=path, scope="all", ci=False, dry_run=not apply)
                _run_ai(args)
            
            @standardise_app.command("checkpoint")
            def standardise_checkpoint(
                message: str = typer.Option(None, "--message", "-m", help="Checkpoint message"),
                path: str = typer.Option(".", "--path", "-p", help="Repository path"),
            ):
                """Create an undo checkpoint."""
                _run_checkpoint = self._standardise_impl()._run_checkpoint
                import argparse
                args = argparse.Namespace(message=message, path=path)
                _run_checkpoint(args)
            
            @standardise_app.command("undo")
            def standardise_undo(
                checkpoint: str = typer.Option(None, "--checkpoint", help="Checkpoint ID"),
                list_checkpoints: bool = typer.Option(False, "--list", help="List checkpoints"),
                path: str = typer.Option(".", "--path", "-p", help="Repository path"),
            ):
                """Undo to a previous checkpoint."""
                _run_undo = self._standardise_impl()._run_undo
                import argparse
                args = argparse.Namespace(checkpoint=checkpoint, list=list_checkpoints, path=path)
                _run_undo(args)
            
            @standardise_app.command("redo")
            def standardise_redo(
                path: str = typer.Option(".", "--path", "-p", help="Repository path"),
            ):
                """Redo after an undo."""
                _run_redo = self._standardise_impl()._run_redo
                import argparse
                args = argparse.Namespace(path=path)
                _run_redo(args)
            
            return typer_get_command(standardise_app)
        except Exception:
            return None
    
    def _get_app_command(self) -> Optional[click.Command]:
        """Get the app command."""
        # Create a local Typer app to avoid mutating the global app
        app_group = typer.Typer(add_completion=False)
        
        @app_group.command(name="app", context_settings={"allow_interspersed_args": False})
        def app_cmd(
            port: int = typer.Option(8000, "--port", "-p", help="Port to listen on"),
            host: str = typer.Option("127.0.0.1", "--host", "-h", help="Host to bind to (non-loopback needs an API key)"),
            config: str = typer.Option(None, "--config", "-c", help="Path to config file (YAML)"),
            reload: bool = typer.Option(False, "--reload", "-r", help="Has no effect yet; restart the server after a change"),
            debug: bool = typer.Option(False, "--debug", "-d", help="Enable debug mode"),
            name: str = typer.Option("PraisonAI App", "--name", "-n", help="Application name"),
        ):
            """
            Start an AgentOS server for production deployment.
            
            AgentOS provides a FastAPI-based web service for deploying AI agents
            with REST and WebSocket endpoints.
            """
            from rich.console import Console
            console = Console()
            
            try:
                from praisonai_code._wrapper_bridge import get_wrapper_attr
                AgentOS = get_wrapper_attr("praisonai", "AgentOS")
                from praisonaiagents import AgentOSConfig
            except ImportError as e:
                console.print(f"[red]Error importing AgentOS: {e}[/red]")
                console.print("[yellow]Install with: pip install 'praisonai\\[api]'[/yellow]")
                raise typer.Abort()
            
            # Load agents from config file if provided
            agents = []
            if config:
                agents = self._load_agents_from_config_file(config, console)
            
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
                console.print("[yellow]--reload has no effect here: restart the server after a change[/yellow]")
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
        
        # Bind the helper method to the function for later use
        app_cmd._load_agents_from_config_file = self._load_agents_from_config_file
        
        # Return the click.Command object (not the raw function)
        return typer_get_command(app_group)
    
    def _load_agents_from_config_file(self, config_path: str, console) -> list:
        """Load agents from a YAML config file."""
        import yaml
        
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
                from .features._approval_bridge import attach_file_permissions
                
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


# Create main Typer app with lazy loading group
app = typer.Typer(
    name="praisonai",
    help="PraisonAI - AI Agents Framework CLI",
    add_completion=False,  # We handle completion manually
    no_args_is_help=False,  # Allow running without args for legacy compatibility
    rich_markup_mode="rich",
    cls=LazyCommandGroup,  # Use our lazy loading command group
)


# Global state for options
class GlobalState:
    """Global state for CLI options."""
    output_format: OutputFormat = OutputFormat.text
    no_color: bool = False
    quiet: bool = False
    verbose: bool = False
    screen_reader: bool = False
    observe: Optional[str] = None
    output_controller: Optional[OutputController] = None


state = GlobalState()


def version_callback(value: bool):
    """Show version and exit."""
    if value:
        from praisonai_code._version import get_package_version
        typer.echo(f"PraisonAI Code version {get_package_version()}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=version_callback,
        is_eager=True,
        help="Show version and exit",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.text,
        "--output-format",
        "-o",
        help="Output format",
        envvar="PRAISONAI_OUTPUT_FORMAT",
    ),
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Output in JSON format (alias for --output-format json)",
    ),
    no_color: bool = typer.Option(
        False,
        "--no-color",
        help="Disable colored output",
        envvar="NO_COLOR",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Minimal output",
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Verbose output with debug details",
    ),
    screen_reader: bool = typer.Option(
        False,
        "--screen-reader",
        help="Screen reader friendly output (no spinners/panels)",
    ),
    observe: Optional[str] = typer.Option(
        None,
        "--observe",
        "-O",
        help="Enable observability (langfuse, langextract)",
        envvar="PRAISONAI_OBSERVE",
    ),
    continue_session: bool = typer.Option(
        False,
        "--continue",
        "-c",
        help="Resume the most recent session in the interactive launch",
    ),
    session: Optional[str] = typer.Option(
        None,
        "--session",
        "-s",
        help="Resume a specific session ID in the interactive launch",
    ),
    fork: bool = typer.Option(
        False,
        "--fork",
        help="Fork from the resumed session (requires --continue/--session)",
    ),
):
    """
    PraisonAI - AI Agents Framework CLI.
    
    Run agents, manage configuration, and more.
    """
    # Store global options
    state.output_format = output_format
    state.no_color = no_color
    state.quiet = quiet
    state.verbose = verbose
    state.screen_reader = screen_reader
    state.observe = observe
    
    # Handle --json alias
    if json_output:
        state.output_format = OutputFormat.json
    
    # Validate and set up observability if requested
    if observe:
        if observe == "langfuse":
            _setup_langfuse_observability(verbose=verbose)
        elif observe == "langextract":
            _setup_langextract_observability(verbose=verbose)
        else:
            raise typer.BadParameter(
                f"Unsupported observe provider: {observe}. "
                "Choose one of: langfuse, langextract."
            )
    
    # Config ``permissions`` hold for every agent this command builds.
    if ctx.invoked_subcommand not in _SKIP_PERMISSION_RULES:
        from .features._approval_bridge import apply_user_permissions
        apply_user_permissions(ctx=ctx)

    if ctx.invoked_subcommand in _PROJECT_ENV_COMMANDS:
        from .legacy.env_security import load_env_after_rules
        load_env_after_rules()

    # Determine output mode
    if state.quiet:
        mode = OutputMode.QUIET
    elif state.verbose:
        mode = OutputMode.VERBOSE
    elif state.screen_reader:
        mode = OutputMode.SCREEN_READER
    elif state.output_format == OutputFormat.json:
        mode = OutputMode.JSON
    elif state.output_format == OutputFormat.stream_json:
        mode = OutputMode.STREAM_JSON
    else:
        mode = OutputMode.TEXT
    
    # Install warning filters for CLI usage only
    from ._warnings import install_warning_filters
    install_warning_filters()
    
    # Create run context
    context = create_context()
    
    # Create and set output controller
    state.output_controller = OutputController(
        mode=mode,
        no_color=state.no_color,
        run_id=context.run_id,
        trace_id=context.trace_id,
    )
    set_output_controller(state.output_controller)

    # Non-blocking "update available" hint from the cached background check.
    # Text-mode only, opt-out via PRAISONAI_NO_UPDATE_CHECK; never blocks or
    # raises (only reads a time-boxed cache, never performs network I/O here).
    if mode == OutputMode.TEXT and not state.quiet:
        try:
            from .features.self_manage import (
                maybe_schedule_update_check,
                read_cached_hint,
            )

            hint = read_cached_hint()
            if hint:
                typer.echo(hint, err=True)
            # Warm the cache in a detached child for the next invocation. Never
            # performs network I/O here and never blocks or raises. At the end,
            # because a command may load a .env that sets the opt-out.
            ctx.call_on_close(maybe_schedule_update_check)
        except Exception:
            pass

    # If no command provided, start interactive mode
    if ctx.invoked_subcommand is None:
        # First-run credential gate before starting the TUI. Uses the shared
        # onboarding helper (issue #4024) so the bare invocation routes a
        # keyless newcomer to `setup` (or a detected keyless local endpoint)
        # identically to `run`/`code`/`chat`. Headless (non-TTY / --quiet)
        # fails fast; interactive offers the wizard and re-checks. The detected
        # local model id (if any) is discarded here because the TUI resolves its
        # own default via resolve_default_model below; the helper's side effect
        # (exporting OPENAI_BASE_URL) is what enables the keyless local path.
        import sys
        from praisonai_code.llm.credentials import ensure_configured_or_onboard

        # Validate the continuity flags up-front (parity with `run`) so an
        # invalid combination fails closed before any onboarding/model work
        # (Issue #4910).
        if fork and not (continue_session or session):
            typer.echo(
                "--fork requires --continue or --session to specify which "
                "session to fork from",
                err=True,
            )
            raise typer.Exit(1)
        if continue_session and session:
            typer.echo(
                "Cannot use both --continue and --session together", err=True
            )
            raise typer.Exit(1)

        # The interactive TUI is resident in praisonai-code, so the gate runs on
        # the lean install too — no `praisonai` wrapper required (Issue #6271).
        _headless = (not sys.stdin.isatty()) or quiet
        # Keep the gate's result: on the keyless local-first path it is the
        # detected local model and must win over a remembered cloud default.
        gated_model = ensure_configured_or_onboard(
            model=None, interactive=not _headless
        )

        from .interactive.async_tui import AsyncTUI, AsyncTUIConfig

        # Resolve a session to resume when a continuity flag is present (Issue
        # #4910), reusing the exact `run`/`chat` machinery so the bare
        # interactive surface gains --continue/--session/--fork parity without
        # duplicating persistence logic. No flag → resume_id stays None and the
        # launch is byte-identical to before (fresh session).
        resume_id: Optional[str] = None
        restored_model: Optional[str] = None
        if continue_session or session:
            try:
                from .state.project_sessions import (
                    find_last_session,
                    find_session_model,
                    session_exists_anywhere,
                )

                if session:
                    if session_exists_anywhere(session):
                        resume_id = session
                    else:
                        typer.echo(f"Session not found: {session}", err=True)
                        raise typer.Exit(1)
                else:
                    resume_id = find_last_session()
                    if not resume_id:
                        typer.echo(
                            "No previous sessions found. Starting new session.",
                            err=True,
                        )

                # Fork non-destructively so the resumed transcript is branched
                # rather than mutated in place (parity with `run --fork`). An
                # explicit --fork must fail closed: silently falling back to the
                # source session would violate the non-destructive guarantee and
                # let subsequent turns mutate the original (Issue #4910).
                if fork and resume_id:
                    try:
                        from praisonaiagents.session.hierarchy import (
                            HierarchicalSessionStore,
                        )
                        from .utils.project import get_project_sessions_dir

                        hierarchical_store = HierarchicalSessionStore(
                            str(get_project_sessions_dir())
                        )
                        forked_id = hierarchical_store.fork_session(resume_id)
                    except typer.Exit:
                        raise
                    except Exception as exc:
                        typer.echo(f"Failed to fork session: {exc}", err=True)
                        raise typer.Exit(1)
                    if not forked_id:
                        typer.echo(
                            f"Failed to fork session: {resume_id}", err=True
                        )
                        raise typer.Exit(1)
                    resume_id = forked_id

                # Restore the recorded session model so resume continues on the
                # same provider instead of the current default (Issue #3685).
                if resume_id:
                    try:
                        restored_model = find_session_model(resume_id)
                    except Exception:
                        restored_model = None
            except typer.Exit:
                raise
            except Exception as exc:
                # Continuity is best-effort and never blocks launch, but a
                # requested resume that fails must not silently drop the
                # user's context (Issue #6284).
                sid = session or resume_id
                target = f"session {sid}" if sid else "the last session"
                typer.echo(
                    f"Warning: could not resume {target} ({exc}). "
                    "Starting a new session.",
                    err=True,
                )
                resume_id = None
                restored_model = None

        # Route the bare-TUI launch through the shared resolver so a user with
        # only, say, ANTHROPIC_API_KEY set is defaulted to an appropriate model
        # rather than an OpenAI one — matching `run`, `chat`, and `init`. A
        # restored session model (when resuming) takes precedence.
        try:
            from .configuration.model_resolver import resolve_default_model
            resolved_model = resolve_default_model(None)
        except Exception:
            resolved_model = _DEFAULT_MODEL

        tui_config = AsyncTUIConfig(
            model=restored_model or gated_model or resolved_model,
            show_logo=True,
            show_status_bar=state.output_format != OutputFormat.json,
            session_id=resume_id,
            resume=bool(resume_id),
        )
        
        tui = AsyncTUI(config=tui_config)
        tui.run()


def get_output_controller() -> OutputController:
    """Get the current output controller."""
    if state.output_controller is None:
        state.output_controller = OutputController()
    return state.output_controller


# Import and register command groups
_commands_registered = False

def get_command_names():
    """Get all available command names without importing the modules.

    Derived from the authoritative ``_LAZY_COMMANDS`` registry (the single
    source of truth that also drives ``--help``) so routing can never drift
    from the advertised command set. Special and dynamically-registered
    commands that are not in ``_LAZY_COMMANDS`` are added explicitly.
    """
    names = set(_LAZY_COMMANDS.keys())
    # Bot/channel commands are already part of ``_LAZY_COMMANDS`` (re-routed to
    # the main wrapper at invocation time via ``_WRAPPER_RESIDENT_COMMANDS``).
    # Special commands with custom handling (tui, queue)
    names.update(_SPECIAL_COMMANDS.keys())
    names.update(_DEPLOY_RESIDENT_COMMANDS)
    # Inline special commands handled outside the registries
    names.update({"app", "standardise", "standardize"})
    # Dynamically registered retrieval commands (no static module entry)
    # NOTE: retrieval_module.register_commands(app) adds these commands dynamically
    names.update({"index", "query", "search"})
    return names

def register_commands():
    """Register all command groups (idempotent).

    With lazy loading, this function now only registers the retrieval commands
    that need special handling. All other commands are loaded on-demand through
    the LazyCommandGroup.
    """
    global _commands_registered
    if _commands_registered:
        return
    
    # Register retrieval commands (these need special handling)
    try:
        from .commands import retrieval as retrieval_module
        retrieval_module.register_commands(app)
    except ImportError:
        pass  # Graceful degradation
    
    # Mark registration complete
    _commands_registered = True


# Commands will be registered lazily when needed
