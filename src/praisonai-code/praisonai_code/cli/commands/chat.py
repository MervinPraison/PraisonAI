"""
Chat command group for PraisonAI CLI.

Provides terminal-native interactive chat mode.
This command NEVER opens a browser - it runs entirely in the terminal.
"""

import logging
from typing import List, Optional, Union

import typer

from praisonai_code.cli.utils.env_utils import scopes_no_plugins

app = typer.Typer(help="Terminal-native interactive chat mode")


def _one_of(*choices: str):
    """Callback for an option that takes one of a few words."""
    def check(value: Optional[str]) -> Optional[str]:
        if value is not None and value not in choices:
            raise typer.BadParameter(f"{value!r} is not one of: {', '.join(choices)}")
        return value
    return check


def _parse_memory_flag(memory: Optional[str], no_memory: bool) -> Union[bool, str, None]:
    """
    Parse memory CLI flag to value for Agent.
    
    Precedence: --no-memory > --memory=value > --memory (flag) > None
    
    Args:
        memory: Memory flag value (None, "true", preset string, or URL)
        no_memory: Whether --no-memory was specified
        
    Returns:
        - False if --no-memory
        - True if --memory (flag only)
        - str if --memory=preset or --memory=URL
        - None if neither specified
    """
    if no_memory:
        return False
    
    if memory is None:
        return None
    
    # --memory flag without value sets "true"
    if memory.lower() == "true":
        return True
    
    # --memory=false explicitly disables
    if memory.lower() == "false":
        return False
    
    # Otherwise it's a preset or URL string
    return memory


@app.callback(invoke_without_command=True, context_settings={"allow_interspersed_args": True})
@scopes_no_plugins
def chat_main(
    ctx: typer.Context,
    prompt: Optional[str] = typer.Argument(None, help="Initial prompt for chat"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
    memory: Optional[str] = typer.Option(
        None, "--memory",
        help="Enable memory. Use --memory for default, --memory=redis for preset, --memory=postgresql://... for URL",
        is_flag=False,
        flag_value="true",
    ),
    no_memory: bool = typer.Option(False, "--no-memory", help="Disable memory"),
    tools: Optional[str] = typer.Option(None, "--tools", "-t", help="Comma-separated tool names (e.g. web_search,github) or a tools.py file path"),
    toolset: Optional[str] = typer.Option(None, "--toolset", help="Named toolset groups (comma-separated, e.g., web,files)"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    session_id: Optional[str] = typer.Option(None, "--session", "-s", help="Session ID to resume"),
    continue_session: bool = typer.Option(False, "--continue", "-c", help="Continue last session"),
    file: Optional[List[str]] = typer.Option(None, "--file", "-f", help="Attach file(s) to prompt"),
    workspace: Optional[str] = typer.Option(None, "--workspace", "-w", help="Workspace directory"),
    no_acp: bool = typer.Option(False, "--no-acp", help="Disable ACP tools"),
    no_lsp: bool = typer.Option(False, "--no-lsp", help="Disable LSP tools"),
    safe_mode: bool = typer.Option(False, "--safe", help="Safe mode: require approval for file writes and commands"),
    autonomy: bool = typer.Option(True, "--autonomy/--no-autonomy", help="Enable agent autonomy for complex tasks"),
    append_system_prompt: Optional[str] = typer.Option(None, "--append-system-prompt", help="Append text (or @file) to the system prompt for this invocation only. Env fallback: PRAISONAI_APPEND_SYSTEM_PROMPT"),
    # NEW: Agent-like consolidated params for ALL GREEN consistency
    knowledge: Optional[str] = typer.Option(
        None, "--knowledge", "-k",
        help="Enable knowledge/RAG. Use --knowledge for default, --knowledge=docs/ for sources",
        is_flag=False,
        flag_value="true",
    ),
    guardrails: Optional[str] = typer.Option(
        None, "--guardrails",
        help="Enable guardrails. Use --guardrails for default, --guardrails=strict for preset",
        is_flag=False,
        flag_value="true",
    ),
    web: Optional[str] = typer.Option(
        None, "--web",
        help="Enable web search. Use --web for default, --web=duckduckgo for preset",
        is_flag=False,
        flag_value="true",
    ),
    reflection: Optional[str] = typer.Option(
        None, "--reflection",
        help="Enable self-reflection. Use --reflection for default, --reflection=thorough for preset",
        is_flag=False,
        flag_value="true",
    ),
    # NEW: Additional consolidated params for ALL GREEN feature parity
    planning: Optional[str] = typer.Option(
        None, "--planning",
        help="Enable planning mode. Use --planning for default, --planning=thorough for preset",
        is_flag=False,
        flag_value="true",
    ),
    context: Optional[str] = typer.Option(
        None, "--context",
        help="Enable context management. Use --context for default",
        is_flag=False,
        flag_value="true",
    ),
    context_auto_compact: Optional[bool] = typer.Option(
        None, "--context-auto-compact/--no-context-auto-compact", rich_help_panel="Context",
        help="Compact the conversation when it nears the limit of the model (default: on)",
    ),
    context_strategy: Optional[str] = typer.Option(
        None, "--context-strategy", rich_help_panel="Context", help="How to compact: smart (default), truncate, sliding_window, summarize, prune_tools",
        callback=_one_of("smart", "truncate", "sliding_window", "summarize", "prune_tools"),
    ),
    context_threshold: Optional[float] = typer.Option(
        None, "--context-threshold", min=0.0, max=1.0, rich_help_panel="Context",
        help="Share of the usable budget at which to compact (default: 0.8)",
    ),
    context_output_reserve: Optional[int] = typer.Option(
        None, "--context-output-reserve", min=0, rich_help_panel="Context",
        help="Tokens to keep free for the answer (default: 8000)",
    ),
    context_monitor: Optional[bool] = typer.Option(
        None, "--context-monitor", rich_help_panel="Context", help="Write a snapshot of the context to a file",
    ),
    context_monitor_path: Optional[str] = typer.Option(
        None, "--context-monitor-path", rich_help_panel="Context", help="Snapshot file (default: ./context.txt)",
    ),
    context_monitor_format: Optional[str] = typer.Option(
        None, "--context-monitor-format", rich_help_panel="Context", help="Snapshot format: human (default) or json",
        callback=_one_of("human", "json"),
    ),
    context_monitor_frequency: Optional[str] = typer.Option(
        None, "--context-monitor-frequency", rich_help_panel="Context",
        help="When to write: turn (default), overflow (near the limit) or manual (only /context dump)",
        callback=_one_of("turn", "overflow", "manual"),
    ),
    context_redact: Optional[bool] = typer.Option(
        None, "--context-redact/--no-context-redact", rich_help_panel="Context",
        help="Hide keys and passwords in snapshots (default: on)",
    ),
    context_show_config: bool = typer.Option(
        False, "--context-show-config", rich_help_panel="Context", help="Print the context settings and exit",
    ),
    output: Optional[str] = typer.Option(
        None, "--output", "-o",
        help="Output mode (default: actions). Options: actions, plain, verbose, json, silent",
    ),
    execution: Optional[str] = typer.Option(
        None, "--execution",
        help="Execution preset. Use --execution=fast, --execution=thorough, --execution=unlimited",
    ),
    hooks: Optional[str] = typer.Option(
        None, "--hooks",
        help="Hooks config file path for lifecycle callbacks",
    ),
    caching: Optional[str] = typer.Option(
        None, "--caching",
        help="Enable caching. Use --caching for default, --caching=redis for preset",
        is_flag=False,
        flag_value="true",
    ),
    approval: Optional[str] = typer.Option(None, "--approval", help="Approval backend: console, plan, accept-edits, bypass, auto, agent, slack, telegram, discord, webhook, http, none"),
    profile: bool = typer.Option(False, "--profile", help="Enable CLI profiling (timing breakdown)"),
    profile_deep: bool = typer.Option(False, "--profile-deep", help="Enable deep profiling (cProfile stats, higher overhead)"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug logging to ~/.praisonai/async_tui_debug.log"),
    # UI backend selection
    ui_backend: str = typer.Option("auto", "--ui-backend", help="UI backend: auto, plain, rich, mg (middle-ground)"),
    json_output: bool = typer.Option(False, "--json", help="Output JSON (forces plain backend)"),
    no_color: bool = typer.Option(False, "--no-color", help="Disable colors"),
    theme: str = typer.Option("default", "--theme", help="UI theme: default, dark, light, minimal"),
    compact: bool = typer.Option(False, "--compact", help="Compact output mode"),
    no_rules: bool = typer.Option(False, "--no-rules", help="Disable auto-injection of project instruction files"),
    workspace_instructions: bool = typer.Option(False, "--workspace-instructions", help="Opt-in: add workspace facts (date, working directory, platform) to the system prompt. Env fallback: PRAISON_WORKSPACE_INSTRUCTIONS"),
    git_status: bool = typer.Option(False, "--git-status", help="Opt-in: include Git branch/dirty state in workspace instructions; implies --workspace-instructions. Env fallback: PRAISON_GIT_STATUS"),
    pure: bool = typer.Option(False, "--pure", "--no-plugins", help="Skip discovery/loading of external plugins for this run only (equivalent to PRAISONAI_NO_PLUGINS=1); persisted enable/disable state is unchanged"),
):
    """
    Start terminal-native interactive chat mode.
    
    This is a terminal REPL with streaming responses, slash commands,
    and multi-turn conversation support. It NEVER opens a browser.
    
    For browser-based chat UI, use: praisonai ui chat
    
    Examples:
        praisonai chat
        praisonai chat "Hello, how are you?"
        praisonai chat --model gpt-6-luna --memory
        praisonai chat --continue  # Resume last session
        praisonai chat "Summarize this" --file README.md
        praisonai chat "What is 2+2?" --profile
    """
    import os

    _warn_about_unwired_options(ctx)

    # Ingest piped stdin so `chat` composes in Unix pipelines and CI, e.g.
    #   echo "$STACKTRACE" | praisonai chat "Explain this"
    # The prompt argument comes first, then the piped body. Non-blocking/EOF-safe
    # so the interactive TUI is never stalled.
    from praisonai_code.cli.utils.stdin import resolve_cli_input
    prompt = resolve_cli_input(prompt)

    # --file/-f attachments appear in this command's own docstring examples
    # (`praisonai chat "Summarize this" --file README.md`). Resolve them here,
    # before the credential gate and the --profile branch return, so both the
    # profiled and non-profiled single-prompt paths receive the attachment
    # instead of silently dropping it.
    from praisonai_code.cli.interactive.attachments import prepend_attachments
    prompt = prepend_attachments(prompt, file)

    # --pure / --no-plugins: suppression is scoped by the @scopes_no_plugins
    # decorator, which sets PRAISONAI_NO_PLUGINS for the duration of this call
    # and always restores the prior value on return, so it never leaks into a
    # later in-process invocation. Persisted enable/disable state is untouched.

    # Resolve --append-system-prompt (literal text or @file) and export it so
    # every downstream agent-construction path appends it to the system prompt.
    from praisonai_code.cli.utils.append_prompt import apply_append_system_prompt
    resolved_append_prompt = apply_append_system_prompt(append_system_prompt)

    # Set workspace if provided
    if workspace:
        os.environ["PRAISONAI_WORKSPACE"] = workspace

    # Opt-in workspace facts, built after the workspace is selected so they
    # describe the directory this session works in.
    from praisonai_code.integration.workspace_facts import scope_workspace_prompt
    scope_workspace_prompt(
        ctx, resolved_append_prompt, workspace_instructions, git_status,
        cwd=os.environ.get("PRAISONAI_WORKSPACE"),
    )

    # First-run credential gate (issue #4024): route a keyless newcomer to the
    # `setup` wizard (or a detected keyless local endpoint) instead of dead-
    # ending on a raw provider error at LLM call time. Shared with `run`/`code`
    # and the bare invocation so onboarding is entrypoint-independent. Headless
    # paths (--json, piped stdin) fail fast with the actionable hint and a
    # non-zero exit code rather than prompting.
    import sys as _sys
    from praisonai_code.llm.credentials import ensure_configured_or_onboard

    # Resolve the model the TUI will actually dispatch (explicit --model >
    # most-recently-used > provider-aware default) BEFORE the gate, so onboarding
    # validates that exact model. Without this the gate could pass on any present
    # key while the TUI then dispatches a recent model belonging to an
    # unconfigured provider — re-surfacing the raw auth error the gate prevents.
    # Resolved once here and reused for the TUI config below (single notice, no
    # double persist).
    try:
        from ..configuration.model_resolver import resolve_default_model
        resolved_model = resolve_default_model(model)
    except Exception:
        from praisonai_code.llm.env import DEFAULT_FALLBACK_MODEL
        resolved_model = model or DEFAULT_FALLBACK_MODEL

    from praisonai_code.cli.features.context_manager import context_overrides
    # Called as a plain function (ctx=None), the options hold Typer's defaults, not values.
    context_options = {} if ctx is None else context_overrides(
        auto_compact=context_auto_compact,
        strategy=context_strategy,
        compact_threshold=context_threshold,
        output_reserve=context_output_reserve,
        monitor_enabled=context_monitor,
        monitor_path=context_monitor_path,
        monitor_format=context_monitor_format,
        monitor_frequency=context_monitor_frequency,
        redact_sensitive=context_redact,
    )
    if context_show_config is True:
        from rich.console import Console
        from praisonai_code.cli.features.context_manager import ContextManagerHandler, handle_context_command
        handler = ContextManagerHandler(model=resolved_model, cli_overrides=context_options)
        handle_context_command(Console(), "config", {}, handler)
        return

    _headless = bool(json_output) or not _sys.stdin.isatty()

    # Both single-prompt and interactive modes run in praisonai-code (the TUI is
    # resident here), so the gate always applies — no wrapper needed (#6271).
    resolved_model = ensure_configured_or_onboard(
        model=resolved_model, interactive=not _headless
    )

    # Handle profiling for single prompt mode. Uses the gate-validated resolved
    # model so profiling exercises the same model the interactive session would.
    if prompt and (profile or profile_deep):
        _run_profiled_chat(
            prompt=prompt,
            model=resolved_model,
            verbose=verbose,
            profile_deep=profile_deep,
            # Honour --tools/--toolset in profiled single-prompt mode too, so the
            # restriction is not silently dropped on this early-return path
            # (#5140). Resolved through the same ToolResolver path as the TUI.
            tools=tools,
            toolset=toolset,
            no_rules=no_rules,
        )
        return
    
    # Warn if profiling requested without prompt (REPL mode doesn't support profiling)
    if (profile or profile_deep) and not prompt:
        typer.echo("⚠️  Profiling is only supported for single prompt mode.", err=True)
        typer.echo("   Use: praisonai chat \"your prompt\" --profile", err=True)
    
    # Parse memory flag: --no-memory takes precedence, then --memory value
    # TODO: Pass memory_value to TUI when memory support is added
    _parse_memory_flag(memory, no_memory)
    
    # Set approval mode based on --safe flag
    import os
    if safe_mode:
        os.environ["PRAISON_APPROVAL_MODE"] = "prompt"
    else:
        os.environ["PRAISON_APPROVAL_MODE"] = "auto"
    
    # Wire --approval backend via global registry; the TUI gives it to its agent too
    backend = None
    if approval:
        from praisonai_code.cli.features._approval_bridge import resolve_approval_backend
        try:
            backend = resolve_approval_backend(approval, project_dir=workspace)
            if hasattr(backend, "ready_answers_only"):
                backend.ready_answers_only = True  # deny instead of waiting on a silent stdin
            if hasattr(backend, "_events"):
                backend._events = _sys.stdout  # the TUI captures stdout during a turn
            if backend is not None:
                from praisonaiagents.approval import get_approval_registry
                get_approval_registry().set_backend(backend)
                typer.echo(f"Approval backend: {approval}")
        except ImportError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
        except ValueError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)
    
    # Use the resident async split-pane TUI (non-blocking, scrollable output).
    # This lives in praisonai-code, so `pip install praisonai-code` alone yields
    # a full interactive chat session with no `praisonai` wrapper required.
    from praisonai_code.cli.interactive.async_tui import AsyncTUI, AsyncTUIConfig

    # --continue resumes the most recent stored session. Resolved here rather
    # than inside the TUI so an explicit --session always wins, and so an empty
    # store degrades to a fresh session instead of an error. The TUI's own
    # resume path (Issue #4910) then rehydrates the agent from this id.
    # Prefer the project session index (the bare-TUI launch path) and fall back
    # to the flat unified store so either recorded a session is honoured.
    resolved_session_id = session_id
    if resolved_session_id is None and continue_session:
        try:
            from praisonai_code.cli.state.project_sessions import find_last_session

            resolved_session_id = find_last_session()
        except Exception:  # noqa: BLE001 - continuity is best-effort
            resolved_session_id = None
        if resolved_session_id is None:
            try:
                from praisonai_code.cli.session import get_session_store

                resolved_session_id = get_session_store().get_last_session_id()
            except Exception:  # noqa: BLE001 - continuity is best-effort
                resolved_session_id = None
        if resolved_session_id is None:
            typer.echo("No previous session to continue; starting a new one.", err=True)

    tui_config = AsyncTUIConfig(
        model=resolved_model,
        show_logo=not compact,
        show_status_bar=not compact,
        session_id=resolved_session_id,
        resume=bool(resolved_session_id) and (continue_session or bool(session_id)),
        workspace=workspace,
        debug=debug,
        autonomy_mode=autonomy,
        no_rules=no_rules,
        approval=backend,
        # --no-acp/--no-lsp were parsed and dropped, so there was no way to
        # turn the ACP/LSP runtimes off from `chat` (`code` already passes
        # these through to the same config).
        enable_acp=not no_acp,
        enable_lsp=not no_lsp,
        # Consolidated capability options: thread the supplied flags onto the
        # same Agent params `run`/YAML/Python use so interactive sessions honour
        # them instead of dropping them (issue #4890). Unset flags stay None so
        # the Agent's own default is preserved.
        knowledge=knowledge,
        guardrails=guardrails,
        web=web,
        reflection=reflection,
        planning=planning,
        context=context,
        context_options=context_options,
        execution=execution,
        caching=caching,
        # --tools/--toolset restrict the interactive session's callable set via
        # the same ToolResolver path `run`/YAML/Python use, so `chat --tools X`
        # is a genuine restriction rather than a silently-dropped flag (#5140).
        tools=tools,
        toolset=toolset,
    )
    
    tui = AsyncTUI(config=tui_config)

    if prompt:
        # Single prompt mode - direct response, no streaming
        response = tui.run_single(prompt)
        if response:
            print(response)
        # Propagate a non-zero exit code on failure (e.g. invalid API key)
        # so shell scripts and CI can detect authentication failures (#2562).
        if tui.execution_failed:
            raise typer.Exit(1)
    else:
        # Interactive split-pane TUI mode
        tui.run()


def _run_profiled_chat(
    prompt: str,
    model: Optional[str] = None,
    verbose: bool = False,
    profile_deep: bool = False,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    no_rules: bool = False,
):
    """Run chat with profiling enabled."""
    from praisonai_code.cli.commands.run import (
        _auto_rules_off_in_config,
        _rules_disabled,
        _start_agent,
    )
    from praisonai_code.cli.features.cli_profiler import (
        CLIProfileConfig,
        CLIProfiler,
    )
    
    config = CLIProfileConfig(enabled=True, deep=profile_deep)
    profiler = CLIProfiler(config)
    
    if profile_deep:
        typer.echo("⚠️  Deep profiling enabled - this adds significant overhead", err=True)
    
    profiler.start()
    
    # Import phase
    profiler.mark_import_start()
    try:
        from praisonaiagents import Agent
    except ImportError:
        typer.echo("Error: praisonaiagents not installed", err=True)
        raise typer.Exit(1)
    profiler.mark_import_end()
    
    # Agent initialization phase
    profiler.mark_init_start()
    agent_config = {
        "name": "ChatAgent",
        "role": "Assistant",
        "goal": "Help the user",
    }
    if verbose:
        agent_config["output"] = "verbose"
    if model:
        agent_config["llm"] = model
    if _rules_disabled(no_rules) or _auto_rules_off_in_config():
        agent_config["rules"] = False

    # Honour --tools/--toolset in profiled mode using the same resolver the TUI
    # uses, so a restriction supplied with --profile is not silently dropped
    # (#5140). Resolved through a throwaway AsyncTUIConfig to reuse one code path.
    if tools or toolset:
        from praisonai_code.cli.interactive.async_tui import (
            AsyncTUIConfig,
            _resolve_restricted_tools,
        )

        restricted = _resolve_restricted_tools(
            AsyncTUIConfig(tools=tools, toolset=toolset)
        )
        if restricted is not None:
            agent_config["tools"] = restricted

    agent = Agent(**agent_config)
    profiler.mark_init_end()
    
    # Execution phase. Capture auth failures (raised or logged-then-swallowed)
    # so profiling still runs and CI can detect the failure (#2562).
    from praisonai_code.cli.interactive.async_tui import _LogCapture

    log_capture = _LogCapture()
    root_logger = logging.getLogger()
    root_logger.addHandler(log_capture)

    response = None
    failed = False
    profiler.mark_exec_start()
    try:
        response = _start_agent(agent, prompt)
    except Exception as exc:  # noqa: BLE001 - surface any failure via exit code
        typer.echo(f"Error: {exc}", err=True)
        failed = True
    finally:
        profiler.mark_exec_end()
        root_logger.removeHandler(log_capture)

    profiler.stop()

    # Print response
    if response:
        print(response)

    # Print profiling report (always, even on failure)
    profiler.print_report()

    # Propagate failure (e.g. invalid API key) so CI can detect it (#2562).
    # An empty-but-successful response is NOT treated as a failure on its own;
    # only a raised exception or a logged auth error (with no response) exits 1.
    if failed or (not response and log_capture.find_auth_error()):
        raise typer.Exit(1)


# Options `chat` declares but never passes to the runtime. The high-value
# capability options (--knowledge/--guardrails/--web/--reflection/--planning/
# --context/--execution/--caching) are now threaded onto the AsyncTUIConfig and
# reach the same Agent params `run`/YAML/Python use (issue #4890), and
# --tools/--toolset now restrict the interactive session's callable set through
# the same ToolResolver path `run`/YAML/Python use (issue #5140), so they are no
# longer listed here. What remains is genuinely unwired: --hooks needs a hooks
# loader that does not exist, --output needs a machine-readable interactive
# transcript renderer the async TUI does not have, --user-id has no live
# consumer while interactive memory itself is still unwired, and the
# presentational options (--ui-backend, --no-color, --theme) are not honoured by
# the async TUI renderer. Saying so is one line, and stops the CLI making a
# promise it does not keep.
# test_every_listed_option_really_is_unread pins this list against the body so it
# cannot rot once an option is genuinely wired, and
# test_every_dropped_option_really_is_listed pins the other direction.
_UNWIRED_CHAT_OPTIONS = {
    "hooks": "--hooks",
    "ui_backend": "--ui-backend",
    "no_color": "--no-color",
    "theme": "--theme",
    "user_id": "--user-id",
    "output": "--output",
}


def _warn_about_unwired_options(ctx) -> None:
    """Tell the user which supplied options this command will ignore.

    Only complains about options actually supplied -- an untouched default is
    not a broken promise. Uses click's parameter source, so a value that merely
    equals the default is not mistaken for one that was typed.
    """
    try:
        supplied = sorted(
            flag for name, flag in _UNWIRED_CHAT_OPTIONS.items()
            if (ctx.get_parameter_source(name) is not None
                and ctx.get_parameter_source(name).name != "DEFAULT")
        )
    except (AttributeError, TypeError):
        return
    if supplied:
        import sys as _sys
        print(
            "warning: praisonai chat does not implement "
            + ", ".join(supplied)
            + " yet; the value was ignored.",
            file=_sys.stderr,
        )


def _run_legacy_terminal_chat(
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    verbose: bool = False,
    memory: bool = False,
    tools: Optional[str] = None,
    toolset: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    continue_session: bool = False,
    workspace: Optional[str] = None,
    no_acp: bool = False,
    no_lsp: bool = False,
):
    """Run terminal-native chat using legacy _start_interactive_mode."""
    import argparse
    
    # Build args namespace for _start_interactive_mode
    args = argparse.Namespace()
    args.llm = model
    args.verbose = verbose
    args.memory = memory
    args.tools = tools
    args.toolset = toolset
    args.user_id = user_id
    args.resume_session = session_id if session_id else ('last' if continue_session else None)
    args.no_acp = no_acp
    args.no_lsp = no_lsp
    
    # Import and run the terminal-native interactive mode
    from praisonai_code.cli.main import PraisonAI
    
    praison = PraisonAI()
    
    if prompt:
        # Single prompt mode - use _run_chat_mode
        praison._run_chat_mode(prompt, args)
    else:
        # Interactive REPL mode - use _start_interactive_mode
        praison._start_interactive_mode(args)
