"""Interactive REPL/TUI legacy path (C8.4)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import yaml
from dotenv import load_dotenv
from rich import print
from praisonai.cli.legacy.subcommand_handlers import _load_cli_project_context


def _initial_model(args, session) -> str:
    """Return the --llm flag, the session's model, OPENAI_MODEL_NAME, then the SDK default."""
    from .direct_prompt import _sdk_default_model

    return (
        getattr(args, 'llm', None)
        or session.current_model
        or os.environ.get('OPENAI_MODEL_NAME')
        or _sdk_default_model()
    )


def _start_interactive_mode(self, args):
    """
    Start interactive TUI mode with streaming responses and tool support.
    
    UX inspired by Gemini CLI, Codex CLI, and Claude Code:
    - Streaming text output (no boxes)
    - Tool status indicators
    - Built-in tools (file ops, shell, web search)
    - Autocomplete for slash commands and @file mentions
    - /compact for context compression
    - /model for model switching
    - /stats for token/cost tracking
    - /undo for reverting changes
    """
    try:
        from rich.console import Console
        import os
        
        console = Console()
        
        # Persist the caller's args (e.g. from `praisonai code`) so the
        # agent-creation path can read the named-agent profile, approval
        # config, and reasoning effort via self.args. Without this the
        # --agent/--thinking flags resolved in code.py are silently dropped.
        if args is not None:
            self.args = args
        
        # Set interactive mode flag
        self._interactive_mode = True
        
        # Initialize persistent session FIRST so the exact session that drives
        # the conversation is also the one used for workspace binding below —
        # resolving it once avoids a second, independent last-session lookup that
        # could race a concurrent CLI process and bind tools to a different dir.
        from ..session import get_session_store
        session_store = get_session_store()

        resume_session_id = getattr(args, 'resume_session', None)
        if resume_session_id == 'last':
            unified_session = session_store.get_last_session()
            if not unified_session:
                unified_session = session_store.get_or_create()
        elif resume_session_id:
            unified_session = session_store.get_or_create(resume_session_id)
        else:
            unified_session = session_store.get_or_create()

        # Session↔directory binding: when resuming a session, root the tools at
        # the directory the session started in (persisted UnifiedSession.workspace)
        # so `--continue`/`--session` resume INTO that directory instead of the
        # unrelated cwd. Only applies on resume and only when the user has not
        # already pinned a workspace via --workspace (PRAISONAI_WORKSPACE). If the
        # recorded directory no longer exists, warn and fall back to cwd. Pass the
        # already-resolved session so the binder and conversation agree exactly.
        if not os.environ.get("PRAISONAI_WORKSPACE"):
            _bind_resume_workspace(args, console, session=unified_session)
        
        # Load interactive tools
        tools_list = _load_interactive_tools(self)
        
        # Import message queue components
        from ..features.message_queue import (
            MessageQueue, StateManager, QueueDisplay, ProcessingState,
            LiveStatusDisplay
        )
        import threading
        import queue as queue_module
        
        # Create message queue and state manager
        message_queue = MessageQueue()
        state_manager = StateManager()
        queue_display = QueueDisplay(message_queue, state_manager)
        live_status = LiveStatusDisplay()
        processing_lock = threading.Lock()
        
        # Create execution queue for worker thread (TRUE ASYNC)
        execution_queue = queue_module.Queue()
        approval_request_queue = queue_module.Queue()
        approval_response_queue = queue_module.Queue()
        
        # Worker state for cross-thread communication
        # Enhanced with task-bound context for proper Q/A mapping
        worker_state = {
            'running': True,
            'current_task': None,  # Full task context object (FIFO head)
            'approval_pending': False,
            'waiting_for_approval_input': False,
            'completed_tasks': [],  # Queue of completed tasks to display (FIFO order)
            'error_tasks': [],  # Queue of error tasks to display
            'tool_activity': None,  # Current tool being used
            'last_status_line': None,  # For transient status updates
            'stream_deltas': queue_module.Queue(),  # Real streaming deltas (worker -> display)
            'stream_active': False,  # True while a turn is actively streaming
            'stream_header_shown': False,  # Whether the streaming header was printed
        }
        
        # Task counter for unique IDs (FIFO position tracking)
        task_counter = {'value': 0}
        
        # Check for verbose mode
        verbose_mode = getattr(args, 'verbose', False) if hasattr(args, 'verbose') else False
        
        # (Persistent session already resolved above, before workspace binding,
        # so the binder and the conversation share the exact same session.)
        
        # Set model from args or session
        current_model = _initial_model(args, unified_session)
        unified_session.current_model = current_model
        
        # Session state (now backed by persistent UnifiedSession)
        session_state = {
            'show_profiling': False,
            'current_model': current_model,
            'conversation_history': unified_session.get_chat_history(),
            'total_input_tokens': unified_session.total_input_tokens,
            'total_output_tokens': unified_session.total_output_tokens,
            'total_cost': unified_session.total_cost,
            'request_count': unified_session.request_count,
            'undo_stack': [],  # Stack of (prompt, response) for undo
            'message_queue': message_queue,
            'state_manager': state_manager,
            'queue_display': queue_display,
            'live_status': live_status,
            'processing_lock': processing_lock,
            'execution_queue': execution_queue,  # Queue for worker thread
            'approval_request_queue': approval_request_queue,
            'approval_response_queue': approval_response_queue,
            'worker_state': worker_state,
            'unified_session': unified_session,  # Reference to persistent session
            'session_store': session_store,  # Reference to store for saving
        }
        
        # Initialize context manager with CLI flags
        context_config = {
            'auto_compact': getattr(args, 'context_auto_compact', True),  # Default True in interactive
            'strategy': getattr(args, 'context_strategy', 'smart'),
            'threshold': getattr(args, 'context_threshold', 0.8),
            'monitor_enabled': getattr(args, 'context_monitor', False),
            'monitor_path': getattr(args, 'context_monitor_path', './context.txt'),
            'monitor_format': getattr(args, 'context_monitor_format', 'human'),
            'monitor_frequency': getattr(args, 'context_monitor_frequency', 'turn'),
            'redact_sensitive': getattr(args, 'context_redact', True),
            'output_reserve': getattr(args, 'context_output_reserve', 8000),
        }
        session_state['context_config'] = context_config

        # Wire turn-aware workspace checkpointing into the session lifecycle.
        # Reuses the core CheckpointService via CheckpointsHandler; default
        # safe (disabled unless checkpoints.auto in config or
        # PRAISONAI_CHECKPOINTS=on), so there is zero overhead when off.
        try:
            from ..features.session_checkpoints import (
                SessionCheckpointManager,
            )
            checkpoint_config = None
            try:
                from ..configuration.resolver import resolve_config
                checkpoint_config = resolve_config().extra
            except Exception:
                checkpoint_config = None
            session_checkpoints = SessionCheckpointManager.from_config(
                workspace_dir=os.environ.get("PRAISONAI_WORKSPACE") or os.getcwd(),
                config=checkpoint_config,
                verbose=verbose_mode,
            )
            if session_checkpoints.enabled:
                # Baseline checkpoint at session start.
                session_checkpoints.checkpoint_turn("session start")
        except Exception:
            session_checkpoints = None
        session_state['session_checkpoints'] = session_checkpoints

        # Start the execution worker thread (TRUE ASYNC - runs in background)
        worker_thread = _start_execution_worker(self, tools_list, console, session_state)
        
        # Try to use prompt_toolkit for autocomplete
        prompt_session = None
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
            from prompt_toolkit.history import InMemoryHistory
            from ..features.at_mentions import CombinedCompleter
            
            # Create combined completer for / commands and @ mentions
            commands = ['help', 'exit', 'quit', 'clear', 'tools', 'profile', 'model', 'stats', 'compact', 'undo', 'revert', 'queue', 'q']
            combined_completer = CombinedCompleter(
                commands=commands,
                root_dir=os.getcwd()
            )
            
            prompt_session = PromptSession(
                message="❯ ",
                completer=combined_completer,
                auto_suggest=AutoSuggestFromHistory(),
                history=InMemoryHistory(),
                complete_while_typing=True
            )
        except ImportError:
            pass  # Fall back to simple input
        
        # Print welcome message
        console.print("\n[bold cyan]PraisonAI Interactive Mode[/bold cyan]")
        console.print("[dim]Type your prompt, use /help for commands, /exit to quit[/dim]")
        console.print(f"[dim]Model: {session_state['current_model']} | Tools: {len(tools_list)} | Session: {unified_session.session_id}[/dim]")
        if unified_session.message_count > 0:
            console.print(f"[dim]Resumed session with {unified_session.message_count} messages[/dim]")
        console.print("[dim]Use @file.txt to include file content | Queue messages while processing[/dim]\n")
        
        # Start display thread for status updates (non-blocking)
        import time
        from rich.panel import Panel
        
        display_running = {'value': True}
        
        def display_loop():
            """Background thread for status display - NEVER blocks input.
            
            FIFO-aligned display:
            - Default mode: Minimal, calm output. Just show response.
            - Verbose mode: Full task lifecycle with IDs, times, word counts.
            """
            while display_running['value']:
                try:
                    # Render real streaming deltas as they arrive from the worker.
                    # This replaces the previous post-hoc simulated word replay:
                    # text now appears incrementally, in real time-to-first-token.
                    stream_deltas = worker_state.get('stream_deltas')
                    if stream_deltas is not None:
                        drained_any = False
                        while True:
                            try:
                                delta = stream_deltas.get_nowait()
                            except queue_module.Empty:
                                break
                            if delta is None:
                                continue
                            # First delta of a turn: clear status line + print header.
                            if not worker_state.get('stream_header_shown'):
                                if worker_state.get('last_status_line'):
                                    console.print("\r" + " " * 80 + "\r", end="")
                                    worker_state['last_status_line'] = None
                                console.print()  # New line before response
                                if verbose_mode:
                                    console.print("[bold blue]A:[/bold blue] ", end="")
                                worker_state['stream_header_shown'] = True
                            console.print(delta, end="")
                            sys.stdout.flush()
                            drained_any = True
                        if drained_any:
                            # Yield briefly so input/status threads stay responsive.
                            time.sleep(0.001)

                    # Check for completed tasks to display (FIFO order guaranteed).
                    # Defer finalisation until the delta queue is fully drained so the
                    # last streamed chunks are not clipped by the completion path.
                    deltas_pending = (
                        stream_deltas is not None and not stream_deltas.empty()
                    )
                    if worker_state['completed_tasks'] and not deltas_pending:
                        task = worker_state['completed_tasks'].pop(0)
                        response = task.get('response', '')
                        streamed = task.get('streamed', False)
                        
                        # Clear any transient status line
                        if worker_state.get('last_status_line'):
                            console.print("\r" + " " * 80 + "\r", end="")
                            worker_state['last_status_line'] = None
                        
                        if verbose_mode:
                            # VERBOSE: Full task lifecycle with metadata
                            question = task.get('question', '')
                            task_id = task.get('task_id', 0)
                            elapsed = task.get('elapsed', 0)
                            word_count = len(response.split()) if response else 0
                            q_display = question[:80] + "..." if len(question) > 80 else question
                            
                            if not streamed:
                                console.print()  # New line before response
                            console.print(f"\n[bold cyan]─── Task #{task_id} completed ({elapsed:.1f}s, {word_count} words) ───[/bold cyan]")
                            console.print(f"[bold green]Q:[/bold green] {q_display}")
                            if not streamed:
                                console.print(f"[bold blue]A:[/bold blue] ", end="")
                        
                        if streamed:
                            # Text already rendered live via stream_deltas; just finalise.
                            console.print()
                        else:
                            # Fallback path (streaming unavailable): print the full text.
                            console.print()  # New line before response
                            if response:
                                console.print(response, end="")
                            console.print()
                        
                        if verbose_mode:
                            task_id = task.get('task_id', 0)
                            console.print(f"[dim]─── End Task #{task_id} ───[/dim]")
                        console.print()
                    
                    # Show buffered chunks before the failure that ended the stream.
                    if worker_state['error_tasks'] and (
                        stream_deltas is None or stream_deltas.empty()
                    ):
                        task = worker_state['error_tasks'].pop(0)
                        error = task.get('error', '')
                        
                        # Clear transient status
                        if worker_state.get('last_status_line'):
                            console.print("\r" + " " * 80 + "\r", end="")
                            worker_state['last_status_line'] = None
                        
                        console.print()
                        if verbose_mode:
                            question = task.get('question', '')
                            task_id = task.get('task_id', 0)
                            q_display = question[:80] + "..." if len(question) > 80 else question
                            console.print(f"[bold red]─── Task #{task_id} failed ───[/bold red]")
                            console.print(f"[bold green]Q:[/bold green] {q_display}")
                        console.print(f"[red]Error: {error}[/red]")
                        console.print()
                    
                    # Check for approval requests
                    try:
                        approval_info = approval_request_queue.get_nowait()
                        
                        function_name = approval_info['function_name']
                        arguments = approval_info['arguments']
                        risk_level = approval_info['risk_level']
                        
                        risk_colors = {"critical": "bold red", "high": "red", "medium": "yellow", "low": "blue"}
                        risk_color = risk_colors.get(risk_level, "white")
                        
                        # Clear transient status
                        if worker_state.get('last_status_line'):
                            console.print("\r" + " " * 80 + "\r", end="")
                            worker_state['last_status_line'] = None
                        
                        console.print()
                        
                        # Show approval panel (both modes)
                        tool_info = f"[bold]Function:[/] {function_name}\n"
                        tool_info += f"[bold]Risk Level:[/] [{risk_color}]{risk_level.upper()}[/{risk_color}]\n"
                        tool_info += "[bold]Arguments:[/]\n"
                        for key, value in arguments.items():
                            str_value = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
                            tool_info += f"  {key}: {str_value}\n"
                        
                        console.print(Panel(tool_info.strip(), title="🔒 Tool Approval Required", border_style=risk_color))
                        console.print(f"[{risk_color}]Type 'y' to approve, 'n' to reject:[/{risk_color}] ", end="")
                        
                        worker_state['waiting_for_approval_input'] = True
                        
                    except queue_module.Empty:
                        pass
                    
                    # Show FIFO head status (transient, both modes)
                    current_task = worker_state.get('current_task')
                    if current_task and not worker_state.get('waiting_for_approval_input'):
                        queue_size = execution_queue.qsize()
                        prompt_preview = current_task.get('question', '')[:50]
                        if len(current_task.get('question', '')) > 50:
                            prompt_preview += "..."
                        
                        # Build status line
                        tool_activity = worker_state.get('tool_activity')
                        if tool_activity and tool_activity.get('status') == 'started':
                            tool_name = tool_activity.get('name', '')
                            status_line = f"⚙️  {tool_name}"
                        else:
                            status_line = f"⏳ Processing: {prompt_preview}"
                        
                        if queue_size > 0:
                            status_line += f" | 📋 {queue_size} waiting"
                        
                        # Only update if changed (avoid flicker)
                        if status_line != worker_state.get('last_status_line'):
                            console.print(f"\r[dim cyan]{status_line}[/dim cyan]" + " " * 20, end="\r")
                            worker_state['last_status_line'] = status_line
                    elif not current_task and worker_state.get('last_status_line'):
                        # Clear status when idle
                        console.print("\r" + " " * 80 + "\r", end="")
                        worker_state['last_status_line'] = None
                    
                    time.sleep(0.1)
                except Exception:
                    pass
        
        # Start display thread
        display_thread = threading.Thread(target=display_loop, daemon=True, name="DisplayLoop")
        display_thread.start()
        
        running = True
        while running:
            try:
                # Get user input (with autocomplete if available)
                # This is NON-BLOCKING relative to LLM execution
                # Status is shown by the display thread, not here
                if prompt_session:
                    user_input = prompt_session.prompt().strip()
                else:
                    user_input = input("❯ ").strip()
                
                if not user_input:
                    continue
                
                # Check if this is an approval response
                if worker_state.get('waiting_for_approval_input'):
                    try:
                        from praisonaiagents.approval import ApprovalDecision
                        if user_input.lower() in ['y', 'yes', 'approve']:
                            console.print("[green]✅ Approved[/green]")
                            approval_response_queue.put(ApprovalDecision(approved=True, reason="User approved"))
                        else:
                            console.print("[red]❌ Denied[/red]")
                            approval_response_queue.put(ApprovalDecision(approved=False, reason="User denied"))
                        worker_state['waiting_for_approval_input'] = False
                        continue
                    except ImportError:
                        pass
                
                # Handle slash commands
                if user_input.startswith("/"):
                    cmd_parts = user_input[1:].split(maxsplit=1)
                    cmd = cmd_parts[0].lower() if cmd_parts else ""
                    cmd_args = cmd_parts[1] if len(cmd_parts) > 1 else ""
                    
                    if cmd in ["exit", "quit", "q"]:
                        console.print("[dim]Goodbye![/dim]")
                        running = False
                        worker_state['running'] = False
                        display_running['value'] = False
                        continue
                    elif cmd == "help":
                        _print_interactive_help(self, console)
                        continue
                    elif cmd == "clear":
                        console.clear()
                        continue
                    elif cmd == "tools":
                        console.print(f"[cyan]Available tools: {len(tools_list)}[/cyan]")
                        for tool in tools_list:
                            name = getattr(tool, '__name__', str(tool))
                            console.print(f"  • {name}")
                        continue
                    elif cmd == "profile":
                        session_state['show_profiling'] = not session_state['show_profiling']
                        status = "enabled" if session_state['show_profiling'] else "disabled"
                        console.print(f"[cyan]Profiling {status}[/cyan]")
                        continue
                    elif cmd == "model":
                        _handle_model_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "stats":
                        _handle_stats_command(self, console, session_state)
                        continue
                    elif cmd == "compact":
                        _handle_compact_command(self, console, session_state)
                        continue
                    elif cmd == "context":
                        _handle_context_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "undo":
                        _handle_undo_command(self, console, session_state)
                        continue
                    elif cmd == "revert":
                        _handle_revert_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "diff":
                        _handle_diff_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "queue":
                        _handle_queue_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "tasks":
                        _handle_tasks_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "session":
                        # Show session info
                        us = session_state.get('unified_session')
                        if us:
                            console.print(f"[cyan]Session ID:[/cyan] {us.session_id}")
                            console.print(f"[cyan]Messages:[/cyan] {us.message_count}")
                            console.print(f"[cyan]Created:[/cyan] {us.created_at}")
                            console.print(f"[cyan]Updated:[/cyan] {us.updated_at}")
                            console.print(f"[cyan]Total tokens:[/cyan] {us.total_input_tokens + us.total_output_tokens}")
                            parent_id = getattr(us, 'parent_id', None)
                            if parent_id:
                                console.print(f"[cyan]Forked from:[/cyan] {parent_id}")
                            children = getattr(us, 'children_ids', None) or []
                            if children:
                                console.print(f"[cyan]Forks:[/cyan] {', '.join(children)}")
                        continue
                    elif cmd == "branch":
                        _handle_branch_command(
                            self, console, cmd_args, session_state,
                            worker_state=worker_state,
                            execution_queue=execution_queue,
                        )
                        continue
                    elif cmd == "history":
                        # Show conversation history
                        us = session_state.get('unified_session')
                        if us and us.messages:
                            console.print(f"[cyan]Conversation history ({len(us.messages)} messages):[/cyan]")
                            for i, msg in enumerate(us.messages[-10:]):  # Show last 10
                                role = msg.get('role', 'unknown')
                                content = msg.get('content', '')[:100]
                                if len(msg.get('content', '')) > 100:
                                    content += "..."
                                style = "green" if role == "user" else "blue"
                                console.print(f"  [{style}]{role}:[/{style}] {content}")
                        else:
                            console.print("[dim]No conversation history[/dim]")
                        continue
                    elif cmd == "export":
                        _handle_export_command(self, console, cmd_args, session_state)
                        continue
                    elif cmd == "new":
                        # Start a new session
                        store = session_state.get('session_store')
                        if store:
                            new_session = store.get_or_create()
                            session_state['unified_session'] = new_session
                            session_state['conversation_history'] = []
                            session_state['total_input_tokens'] = 0
                            session_state['total_output_tokens'] = 0
                            session_state['request_count'] = 0
                            console.print(f"[cyan]Started new session: {new_session.session_id}[/cyan]")
                        continue
                    elif cmd == "status":
                        # Show current processing status
                        current_task = worker_state.get('current_task')
                        current = current_task.get('question') if current_task else None
                        queue_size = execution_queue.qsize()
                        if current:
                            console.print(f"[cyan]Processing:[/cyan] {current}")
                        if queue_size > 0:
                            console.print(f"[cyan]Queued:[/cyan] {queue_size} messages")
                        if not current and queue_size == 0:
                            console.print("[dim]Idle - no messages processing[/dim]")
                        continue
                    elif cmd == "plan":
                        # Real read-only plan mode: flip the live approval
                        # backend into PermissionMode.PLAN so writes/edits/shell
                        # are denied until /plan off. Reuses the shipped
                        # enforcement layer instead of a prompt template.
                        sub = (cmd_args or "").strip().lower()
                        # Default toggle (used if the enforcement backend is
                        # unavailable). Refined below after syncing with a live
                        # backend that may already be in PLAN mode.
                        enable = False if sub == "off" else not session_state.get('plan_mode', False)
                        try:
                            from praisonaiagents.approval import get_approval_registry
                            from praisonaiagents.permissions import PermissionMode
                            backend = get_approval_registry().get_backend()
                            setter = getattr(backend, 'set_permission_mode', None)
                            enforced = callable(setter)
                            # Sync session state with the live backend so a
                            # session launched with --approval plan reports the
                            # correct toggle: without this the first no-arg
                            # /plan would re-enable an already-active PLAN mode
                            # instead of exiting it (Greptile P1: legacy startup
                            # unsynchronized).
                            if 'plan_mode' not in session_state:
                                current = getattr(backend, 'permission_mode', None)
                                if current is not None:
                                    session_state['plan_mode'] = (current == PermissionMode.PLAN)
                                    enable = False if sub == "off" else not session_state['plan_mode']
                            if enforced:
                                if enable:
                                    # Remember the launch-time policy (e.g.
                                    # accept-edits/bypass) so exiting PLAN
                                    # restores it instead of forcing DEFAULT.
                                    current = getattr(backend, 'permission_mode', None)
                                    if current is not None and current != PermissionMode.PLAN:
                                        session_state['prev_permission_mode'] = current
                                    setter(PermissionMode.PLAN)
                                else:
                                    restore = session_state.pop(
                                        'prev_permission_mode', None
                                    ) or PermissionMode.DEFAULT
                                    setter(restore)
                        except Exception:
                            enforced = False
                        session_state['plan_mode'] = enable
                        if enable:
                            console.print("[cyan][PLAN] Plan mode enabled — read-only. Writes/edits/commands denied until /plan off.[/cyan]")
                            if not enforced:
                                console.print("[dim](No interactive approval backend active; enforcement is advisory.)[/dim]")
                        else:
                            console.print("[cyan]Plan mode disabled. Writes/edits/commands allowed again.[/cyan]")
                        continue
                    else:
                        console.print(f"[yellow]Unknown command: /{cmd}. Type /help for available commands.[/yellow]")
                        continue
                
                # Process @file mentions before sending to LLM
                processed_input = _process_at_mentions(self, user_input, console)
                
                # Auto-checkpoint the workspace before a turn that may
                # mutate files, so /undo and /revert can roll it back.
                # Best-effort: never blocks or breaks the turn.
                _ckpt = session_state.get('session_checkpoints')
                if _ckpt is not None and getattr(_ckpt, 'enabled', False):
                    _ckpt.checkpoint_turn(processed_input[:60])

                # Create task with unique ID and full context
                task_counter['value'] += 1
                task_id = task_counter['value']
                
                task = {
                    'task_id': task_id,
                    'prompt': processed_input,
                    'question': processed_input,  # Full question for Q/A mapping
                    'status': 'queued',
                    'queued_at': time.time(),
                }
                
                # Submit to execution queue - THIS IS NON-BLOCKING (FIFO)
                queue_size = execution_queue.qsize()
                execution_queue.put(task)
                
                # Show queue status (minimal by default, verbose shows task IDs)
                if verbose_mode:
                    q_preview = processed_input[:60] + "..." if len(processed_input) > 60 else processed_input
                    if queue_size > 0:
                        console.print(f"[dim cyan]📋 Task #{task_id} queued (FIFO position {queue_size + 1})[/dim cyan]")
                        console.print(f"[dim]   └─ {q_preview}[/dim]")
                    else:
                        console.print(f"[dim cyan]▶ Task #{task_id} started (FIFO head)[/dim cyan]")
                        console.print(f"[dim]   └─ {q_preview}[/dim]")
                else:
                    # DEFAULT: Minimal, calm output
                    if queue_size > 0:
                        console.print(f"[dim]📋 Queued ({queue_size + 1} in queue)[/dim]")
                
            except KeyboardInterrupt:
                console.print("\n[dim]Use /exit to quit[/dim]")
            except EOFError:
                running = False
                
    except ImportError as e:
        print(f"[red]ERROR: Interactive mode requires rich: {e}[/red]")
        print("Install with: pip install rich")
        sys.exit(1)
    except Exception as e:
        print(f"[red]ERROR: Interactive mode failed: {e}[/red]")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def _bind_resume_workspace(args, console=None, session=None):
    """Root a resumed session at the directory it was created in.

    Reads back the persisted ``UnifiedSession.workspace`` for a
    ``--continue``/``--session`` resume and exports it as ``PRAISONAI_WORKSPACE``
    so the tool loader (and everything downstream) operates in that directory.
    No-op when not resuming.

    ``session`` may be passed in when the caller has already resolved the exact
    ``UnifiedSession`` that will drive the conversation, so the binder and the
    conversation are guaranteed to agree on the same session (avoids a second,
    independent last-session lookup that could race a concurrent CLI process).
    When not provided, it is resolved here as a best-effort fallback.

    If the recorded directory is gone, warn and pin ``PRAISONAI_WORKSPACE`` to
    cwd. Pinning (rather than leaving it unset) is important: an unset canonical
    var would let the legacy ``PRAISON_WORKSPACE`` leak through in the tool
    loader, contradicting the "using current directory" warning.
    """
    resume_session_id = getattr(args, 'resume_session', None) if args is not None else None
    if not resume_session_id:
        return
    if session is None:
        try:
            from ..session import get_session_store
            store = get_session_store()
            if resume_session_id == 'last':
                session = store.get_last_session()
            else:
                session = store.get_or_create(resume_session_id)
        except Exception:
            return
    workspace = getattr(session, 'workspace', None) if session else None
    if not workspace:
        return
    if not os.path.isdir(workspace):
        if console is not None:
            try:
                console.print(
                    f"[yellow]⚠ Session workspace no longer exists: {workspace} — "
                    f"using current directory instead.[/yellow]"
                )
            except Exception:
                pass
        # Pin cwd so a stray legacy PRAISON_WORKSPACE cannot override the
        # advertised current-directory fallback in the tool loader.
        os.environ["PRAISONAI_WORKSPACE"] = os.getcwd()
        return
    os.environ["PRAISONAI_WORKSPACE"] = workspace


def _load_interactive_tools(self):
    """
    Load tools for interactive mode using the canonical provider.
    
    This method uses the centralized interactive_tools module which provides:
    - ACP tools (acp_create_file, acp_edit_file, etc.) for safe file operations
    - LSP tools (lsp_list_symbols, lsp_find_definition, etc.) for code intelligence
    - Basic tools (read_file, write_file, etc.) for standard operations
    
    Tool groups can be disabled via:
    - CLI flags: --no-acp, --no-lsp
    - Env vars: PRAISON_TOOLS_DISABLE=acp,lsp
    """
    # Determine which groups to disable based on CLI args
    disable_groups = []
    if hasattr(self, 'args'):
        if getattr(self.args, 'no_acp', False):
            disable_groups.append('acp')
        if getattr(self.args, 'no_lsp', False):
            disable_groups.append('lsp')
    
    # Resolve the workspace root the agent's tools operate on.
    # Order: explicit PRAISONAI_WORKSPACE (set by `code --workspace` or by
    # resume-into-session-directory) → legacy PRAISON_WORKSPACE → cwd. Previously
    # this hardcoded os.getcwd() and then overwrote config.workspace with it,
    # which silently discarded the --workspace flag (the flag was dead).
    workspace = (
        os.environ.get("PRAISONAI_WORKSPACE")
        or os.environ.get("PRAISON_WORKSPACE")
        or os.getcwd()
    )
    
    try:
        from ..features.interactive_tools import get_interactive_tools, ToolConfig
        
        # Create config. from_env() already honours the workspace env vars; only
        # override when we resolved a concrete workspace so the two paths agree.
        config = ToolConfig.from_env()
        if workspace:
            config.workspace = workspace
        
        # Apply CLI overrides
        if 'acp' in disable_groups:
            config.enable_acp = False
        if 'lsp' in disable_groups:
            config.enable_lsp = False
        
        # Get tools from canonical provider
        tools_list = get_interactive_tools(
            config=config,
            disable=disable_groups if disable_groups else None,
        )
        
        logging.debug(f"Loaded {len(tools_list)} interactive tools (ACP: {config.enable_acp}, LSP: {config.enable_lsp})")
        return tools_list
        
    except ImportError as e:
        logging.debug(f"Interactive tools provider not available: {e}")
        # Fallback to basic tools only
        return _load_basic_tools_fallback(self, )

def _load_basic_tools_fallback(self):
    """Fallback to load basic tools when interactive_tools module unavailable."""
    tools_list = []
    try:
        from praisonaiagents.tools import (
            read_file as tool_read_file,
            write_file as tool_write_file,
            list_files as tool_list_files,
            execute_command,
            internet_search
        )
        tools_list = [tool_read_file, tool_write_file, tool_list_files, execute_command, internet_search]
    except ImportError:
        # Try individual imports
        try:
            from praisonaiagents.tools import read_file as tool_read_file
            tools_list.append(tool_read_file)
        except ImportError:
            pass
        try:
            from praisonaiagents.tools import write_file as tool_write_file
            tools_list.append(tool_write_file)
        except ImportError:
            pass
        try:
            from praisonaiagents.tools import list_files as tool_list_files
            tools_list.append(tool_list_files)
        except ImportError:
            pass
        try:
            from praisonaiagents.tools import execute_command
            tools_list.append(execute_command)
        except ImportError:
            pass
        try:
            from praisonaiagents.tools import internet_search
            tools_list.append(internet_search)
        except ImportError:
            pass
    return tools_list

def _print_interactive_help(self, console):
    """Print help for interactive mode."""
    console.print("\n[bold]Commands:[/bold]")
    console.print("  /help          - Show this help")
    console.print("  /exit          - Exit interactive mode")
    console.print("  /clear         - Clear screen")
    console.print("  /tools         - List available tools")
    console.print("  /profile       - Toggle profiling (show timing breakdown)")
    console.print("  /model [name]  - Show or change current model")
    console.print("  /stats         - Show session statistics (tokens, cost)")
    console.print("  /compact       - Compress conversation history")
    console.print("  /undo          - Undo last response (and workspace files if checkpointing on)")
    console.print("  /revert [n]    - Roll workspace back n turns (needs checkpoints.auto)")
    console.print("  /diff [--turn|<file>] - Show file changes this session (needs checkpoints.auto)")
    console.print("  /queue         - Show queued messages")
    console.print("  /queue clear   - Clear message queue")
    console.print("  /tasks         - List background tasks (status/progress)")
    console.print("  /tasks <id>    - Show background task detail")
    console.print("  /tasks cancel <id> - Cancel a background task")
    console.print("\n[bold]Session Commands:[/bold]")
    console.print("  /session       - Show current session info (incl. fork lineage)")
    console.print("  /history       - Show conversation history")
    console.print("  /export [file] - Export conversation to file")
    console.print("  /new           - Start a new session")
    console.print("  /branch [title]  - Fork the conversation here; switch to the fork")
    console.print("  /branch --at N   - Fork from N user turns back")
    console.print("\n[bold]@ Mentions:[/bold]")
    console.print("  @file.txt      - Include file content in prompt")
    console.print("  @src/          - Include directory listing")
    console.print("\n[bold]Features:[/bold]")
    console.print("  • File operations (read, write, list)")
    console.print("  • Shell command execution")
    console.print("  • Web search")
    console.print("  • Context compression for long sessions")
    console.print("  • Persistent sessions (auto-saved)")
    console.print("  • Queue messages while agent is processing")
    console.print("")

def _process_at_mentions(self, user_input, console):
    """
    Process @file mentions in user input.
    
    Supports:
    - @file.txt - Include file content
    - @path/to/file - Include file content
    - @directory/ - Include directory listing
    
    Inspired by Gemini CLI and Claude Code @file syntax.
    """
    import re
    import os
    
    # Pattern to match @path (but not email addresses)
    # Must be at start or preceded by whitespace
    pattern = r'(?:^|\s)@([^\s@]+)'
    
    matches = re.findall(pattern, user_input)
    if not matches:
        return user_input
    
    processed_input = user_input
    file_contents = []
    
    for path in matches:
        # Clean up the path
        clean_path = path.strip()
        
        # Expand ~ to home directory
        if clean_path.startswith('~'):
            clean_path = os.path.expanduser(clean_path)
        
        # Make absolute if relative
        if not os.path.isabs(clean_path):
            clean_path = os.path.abspath(clean_path)
        
        try:
            if os.path.isfile(clean_path):
                # Read file content
                with open(clean_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                
                # Truncate if too large (>50KB)
                if len(content) > 50000:
                    content = content[:50000] + "\n... [truncated, file too large]"
                
                file_contents.append(f"\n--- Content of {path} ---\n{content}\n--- End of {path} ---\n")
                console.print(f"[dim]📄 Included: {path} ({len(content)} chars)[/dim]")
                
            elif os.path.isdir(clean_path):
                # List directory contents
                try:
                    entries = os.listdir(clean_path)
                    # Filter out hidden files and common ignore patterns
                    entries = [e for e in entries if not e.startswith('.') and e not in ['node_modules', '__pycache__', 'venv', '.git']]
                    entries.sort()
                    
                    listing = "\n".join(f"  {e}" for e in entries[:50])
                    if len(entries) > 50:
                        listing += f"\n  ... and {len(entries) - 50} more files"
                    
                    file_contents.append(f"\n--- Directory listing of {path} ---\n{listing}\n--- End of {path} ---\n")
                    console.print(f"[dim]📁 Listed: {path} ({len(entries)} items)[/dim]")
                except PermissionError:
                    console.print(f"[yellow]⚠ Permission denied: {path}[/yellow]")
            else:
                console.print(f"[yellow]⚠ Not found: {path}[/yellow]")
                
        except Exception as e:
            console.print(f"[yellow]⚠ Error reading {path}: {e}[/yellow]")
    
    # Remove @mentions from the original input and append file contents
    for path in matches:
        processed_input = processed_input.replace(f"@{path}", "")
    
    processed_input = processed_input.strip()
    if file_contents:
        processed_input = processed_input + "\n" + "\n".join(file_contents)
    
    return processed_input

def _handle_branch_command(
    self, console, args, session_state, worker_state=None, execution_queue=None
):
    """Handle /branch command - fork the current conversation mid-session.

    Forks the live session at the current message index, switches the REPL to
    the fork (announcing both ids), and keeps the parent timeline resumable.
    ``/branch --at N`` forks from N user turns back; ``/branch <title>`` names
    the fork.
    """
    store = session_state.get('session_store')
    us = session_state.get('unified_session')
    if not store or not us:
        console.print("[yellow]No active session to branch from.[/yellow]")
        return

    # Refuse to branch while a turn is still executing: the async worker reads
    # ``session_state['unified_session']`` when it finishes and would otherwise
    # save the parent's in-flight turn onto the freshly-switched fork,
    # contaminating the fork and losing the parent's completed turn. Ask the
    # user to wait until the current work settles.
    #
    # Use the shared ``_worker_busy`` helper, which reads ``current_task`` and
    # the queue size under the worker's ``processing_lock``. Reimplementing the
    # check inline (unlocked) races the worker's dequeue/publish window
    # (``with processing_lock: get_nowait(); current_task = task``): between the
    # item leaving the queue and ``current_task`` being set, both an empty queue
    # and no active task are observed, so an in-flight turn would slip past.
    if _worker_busy(self, session_state):
        console.print(
            "[yellow]A response is still processing. Wait for it to finish "
            "before branching (see /status).[/yellow]"
        )
        return

    # Parse "--at N" out of the free-form argument; the remainder is the title.
    title = None
    from_message_index = None
    tokens = (args or "").split()
    remaining = []
    i = 0
    while i < len(tokens):
        if tokens[i] in ("--at", "-a") and i + 1 < len(tokens):
            try:
                turns_back = int(tokens[i + 1])
            except ValueError:
                console.print("[yellow]/branch --at expects a number of turns.[/yellow]")
                return
            if turns_back <= 0:
                console.print("[yellow]/branch --at expects a positive number.[/yellow]")
                return
            # Fork point is `turns_back` user turns back from the end: find the
            # index of the corresponding user message and truncate there.
            user_indices = [
                idx for idx, m in enumerate(us.messages)
                if m.get("role") == "user"
            ]
            if turns_back > len(user_indices):
                console.print(
                    f"[yellow]Only {len(user_indices)} user turns available; "
                    f"cannot go {turns_back} back.[/yellow]"
                )
                return
            from_message_index = user_indices[-turns_back]
            i += 2
        else:
            remaining.append(tokens[i])
            i += 1
    if remaining:
        title = " ".join(remaining)

    forked = store.fork_session(
        us.session_id,
        from_message_index=from_message_index,
        title=title,
    )
    if forked is None:
        console.print("[yellow]Could not fork the current session.[/yellow]")
        return

    parent_id = us.session_id
    # Switch the live REPL onto the fork: rebind the session and reload history
    # so the next turn continues on the new timeline.
    session_state['unified_session'] = forked
    session_state['conversation_history'] = forked.get_chat_history()

    console.print(
        f"[green]✓ Branched:[/green] {parent_id} → [cyan]{forked.session_id}[/cyan]"
    )
    if title:
        console.print(f"[dim]Title: {title}[/dim]")
    console.print(
        f"[dim]Now on fork {forked.session_id} "
        f"({forked.message_count} messages). Parent {parent_id} kept.[/dim]"
    )


def _handle_model_command(self, console, args, session_state):
    """Handle /model command - show or change current model."""
    if not args:
        # Show current model
        console.print(f"[cyan]Current model: {session_state['current_model']}[/cyan]")
        console.print("\n[dim]Available models (examples):[/dim]")
        console.print("  • gpt-6-luna, gpt-6.1-terra, gpt-6.2-sol")
        console.print("  • claude-sonnet-5-5, claude-haiku-4-5-20251001")
        console.print("  • gemini-3.8-flash, gemini-3.5-flash-lite")
        console.print("\n[dim]Usage: /model <model-name>[/dim]")
    else:
        # Change model
        new_model = args.strip()
        old_model = session_state['current_model']
        session_state['current_model'] = new_model
        console.print(f"[green]✓ Model changed: {old_model} → {new_model}[/green]")

def _handle_stats_command(self, console, session_state):
    """Handle /stats command - show session statistics."""
    from ..features.cost_tracker import get_pricing
    
    console.print("\n[bold cyan]Session Statistics[/bold cyan]")
    console.print(f"  Model:          {session_state['current_model']}")
    console.print(f"  Requests:       {session_state['request_count']}")
    console.print(f"  Input tokens:   {session_state['total_input_tokens']:,}")
    console.print(f"  Output tokens:  {session_state['total_output_tokens']:,}")
    console.print(f"  Total tokens:   {session_state['total_input_tokens'] + session_state['total_output_tokens']:,}")
    
    # Calculate estimated cost
    try:
        pricing = get_pricing(session_state['current_model'])
        cost = pricing.calculate_cost(
            session_state['total_input_tokens'],
            session_state['total_output_tokens']
        )
        console.print(f"  Estimated cost: ${cost:.4f}")
    except Exception:
        pass
    
    # Show conversation history size
    history_len = len(session_state['conversation_history'])
    console.print(f"  History turns:  {history_len}")
    console.print("")

def _handle_export_command(self, console, args, session_state):
    """Handle /export [file] command - export the current conversation.

    Delegates to the canonical session-export path (``praisonai session
    export``) when a resolvable session id is available, so the surface
    ``praisonai code`` actually runs stays in parity with the other REPLs.
    Falls back to writing the in-memory conversation history when no session
    id is resolvable or the export path is unavailable.
    """
    filename = args.strip() if args else "conversation.md"

    us = session_state.get('unified_session')
    session_id = getattr(us, 'session_id', None) if us else None

    if session_id:
        try:
            from praisonai_code.cli.state.session_resolver import export_session
            fmt = "json" if filename.endswith(".json") else "md"
            content = export_session(session_id, format=fmt)
            if content is not None:
                with open(filename, "w", encoding="utf-8") as f:
                    f.write(content)
                console.print(f"[green]✓ Exported session to {filename}[/green]")
                return
        except Exception as e:
            console.print(f"[dim]Session export unavailable ({e}); writing history[/dim]")

    # Fallback: write the in-memory conversation history.
    history = session_state.get('conversation_history') or []
    try:
        with open(filename, "w", encoding="utf-8") as f:
            for msg in history:
                f.write(f"[{msg.get('role', 'unknown')}]\n")
                f.write(f"{msg.get('content', '')}\n\n")
        console.print(f"[green]✓ Exported to {filename}[/green]")
    except Exception as e:
        console.print(f"[red]Export failed: {e}[/red]")

def _handle_compact_command(self, console, session_state):
    """
    Handle /compact command - compress conversation history.
    
    Inspired by Claude Code's /compact and Gemini CLI's /compress.
    Uses LLM to summarize older conversation turns while keeping recent ones.
    """
    history = session_state['conversation_history']
    
    if len(history) < 4:
        console.print("[yellow]Not enough conversation history to compact (need at least 4 turns)[/yellow]")
        return
    
    console.print("[dim]Compacting conversation history...[/dim]")
    
    try:
        from praisonaiagents import Agent
        
        # Keep the last 2 turns (4 messages: 2 user + 2 assistant)
        keep_count = 4
        to_compress = history[:-keep_count] if len(history) > keep_count else []
        to_keep = history[-keep_count:] if len(history) > keep_count else history
        
        if not to_compress:
            console.print("[yellow]Not enough old history to compress[/yellow]")
            return
        
        # Format history for summarization
        history_text = ""
        for i, msg in enumerate(to_compress):
            role = msg.get('role', 'unknown')
            content = msg.get('content', '')
            if len(content) > 500:
                content = content[:500] + "..."
            history_text += f"{role}: {content}\n\n"
        
        # Create summarization prompt
        summary_prompt = f"""Summarize the following conversation history into a concise state snapshot.
Focus on:
- Key facts and decisions made
- Important context that should be remembered
- Any ongoing tasks or goals

Conversation to summarize:
{history_text}

Provide a concise summary (max 200 words):"""
        
        # Use a lightweight agent for summarization
        summarizer = Agent(
            name="Summarizer",
            role="Conversation Summarizer",
            goal="Create concise summaries of conversations",
            backstory="You summarize conversations while preserving key information.",
            output="minimal",
            llm=session_state['current_model']
        )
        
        summary = summarizer.chat(summary_prompt, stream=False)
        
        # Replace old history with summary + recent turns
        new_history = [
            {"role": "system", "content": f"[Previous conversation summary]: {summary}"},
            *to_keep
        ]
        
        old_count = len(history)
        session_state['conversation_history'] = new_history
        new_count = len(new_history)
        
        console.print(f"[green]✓ Compacted {old_count} turns → {new_count} turns[/green]")
        console.print(f"[dim]Summary: {str(summary)[:100]}...[/dim]")
        
    except Exception as e:
        console.print(f"[red]Error compacting: {e}[/red]")


# Coarse per-model context-window map used only as a fallback when a precise
# lookup is unavailable. Values are conservative (input side); the output
# reserve is subtracted separately by _usable_context_budget().
_MODEL_CONTEXT_WINDOW = {
    'gpt-4o': 128000,
    'gpt-4o-mini': 128000,
    'gpt-4-turbo': 128000,
    'gpt-4': 8192,
    'gpt-3.5-turbo': 16385,
    'o1': 200000,
    'o1-mini': 128000,
    'claude-3-5-sonnet': 200000,
    'claude-3-5-haiku': 200000,
    'claude-3-opus': 200000,
    'claude-3-sonnet': 200000,
    'claude-3-haiku': 200000,
    'gemini-1.5-pro': 1000000,
    'gemini-1.5-flash': 1000000,
    'gemini-2.0-flash': 1000000,
}


def _model_context_window(model):
    """Best-effort context-window size (in tokens) for a model name.

    Prefers litellm's model registry when available, then falls back to a
    coarse built-in map, then a safe default. Never raises.
    """
    if not model:
        return 128000
    name = str(model).lower().split('/')[-1]
    try:
        import praisonaiagents.agent  # noqa: F401  (applies the project .env rule before litellm loads a .env)
        import litellm  # type: ignore
        info = litellm.get_model_info(name)
        window = info.get('max_input_tokens') or info.get('max_tokens')
        if window:
            return int(window)
    except Exception:
        pass
    for key, window in _MODEL_CONTEXT_WINDOW.items():
        if name.startswith(key) or key in name:
            return window
    return 128000


def _usable_context_budget(session_state):
    """Usable input-token budget = context window minus the output reserve."""
    config = session_state.get('context_config', {}) or {}
    model = session_state.get('current_model')
    window = _model_context_window(model)
    output_reserve = int(config.get('output_reserve', 8000) or 8000)
    # Never let the output reserve swallow the whole window; on small-context
    # models (e.g. gpt-4 with an 8192 window) an 8000-token reserve would leave
    # almost no usable input budget and trigger compaction on nearly every turn.
    output_reserve = min(output_reserve, max(1, window // 4))
    return max(1, window - output_reserve)


def _maybe_auto_compact(self, console, session_state):
    """Proactively compact conversation history when nearing the context budget.

    Honours session_state['context_config']['auto_compact'] (write-only until
    now) and the configured threshold. Reuses the existing _handle_compact_command
    summariser rather than reimplementing compaction. Returns True if a
    compaction ran, else False. Never raises.
    """
    try:
        config = session_state.get('context_config', {}) or {}
        if not config.get('auto_compact', True):
            return False

        history = session_state.get('conversation_history', []) or []
        if len(history) < 4:
            return False

        try:
            from praisonaiagents.context.tokens import estimate_messages_tokens
            used_tokens = estimate_messages_tokens(history)
        except Exception:
            used_tokens = sum(len(str(m.get('content', ''))) for m in history) // 4

        budget = _usable_context_budget(session_state)
        threshold = float(config.get('threshold', 0.8) or 0.8)

        if used_tokens < budget * threshold:
            return False

        console.print(
            f"[dim]Auto-compacting: ~{used_tokens} tokens ≈ "
            f"{int(100 * used_tokens / budget)}% of usable budget "
            f"({budget}).[/dim]"
        )
        _handle_compact_command(self, console, session_state)
        return True
    except Exception:
        return False


def _is_context_length_error(exc):
    """Heuristically detect context-window/token-limit errors from a provider."""
    message = str(exc).lower()
    markers = (
        'context length',
        'context window',
        'maximum context',
        'context_length_exceeded',
        'too many tokens',
        'reduce the length',
        'prompt is too long',
        'string too long',
    )
    return any(marker in message for marker in markers)


def _handle_context_command(self, console, args, session_state):
    """
    Handle /context command - manage context budgeting and monitoring.
    
    Usage:
    - /context              - Show context stats
    - /context show         - Show summary + budgets
    - /context stats        - Token ledger table
    - /context budget       - Budget allocation details
    - /context dump         - Write snapshot now
    - /context on           - Enable monitoring
    - /context off          - Disable monitoring
    - /context path <path>  - Set snapshot path
    - /context format <fmt> - Set format (human/json)
    - /context frequency <f>- Set frequency
    - /context compact      - Trigger optimization
    """
    try:
        from ..features.context_manager import (
            handle_context_command,
            ContextManagerHandler,
        )
        
        # Get or create context manager
        context_manager = session_state.get("context_manager")
        if context_manager is None:
            from .direct_prompt import _sdk_default_model
            context_manager = ContextManagerHandler(
                model=session_state.get("current_model") or _sdk_default_model(),
                session_id=session_state.get("session_id", ""),
            )
            session_state["context_manager"] = context_manager
        
        handle_context_command(console, args, session_state, context_manager)
        
    except Exception as e:
        console.print(f"[red]Error handling context command: {e}[/red]")

def _worker_busy(self, session_state):
    """Return True if the execution worker is processing or has queued work.

    Used to gate workspace-mutating rollbacks (/undo, /revert) so a restore
    never races a turn that is still writing files.
    """
    worker_state = session_state.get('worker_state') or {}
    queue = session_state.get('execution_queue')
    lock = session_state.get('processing_lock')

    def _check():
        if worker_state.get('current_task') is not None:
            return True
        try:
            if queue is not None and queue.qsize() > 0:
                return True
        except Exception:
            pass
        return False

    # Read current_task and queue size under the same lock the worker holds
    # when it dequeues and publishes current_task. This guarantees we never
    # observe the gap between get() (item leaves the queue) and the
    # current_task assignment, where a turn is in-flight but invisible.
    if lock is not None:
        with lock:
            return _check()
    return _check()

def _handle_undo_command(self, console, session_state):
    """
    Handle /undo command - undo the last response.
    
    Inspired by Codex CLI's /undo and Gemini CLI's /restore.
    Removes the last user prompt and assistant response from history.
    """
    history = session_state['conversation_history']
    undo_stack = session_state['undo_stack']
    
    if len(history) < 2:
        console.print("[yellow]Nothing to undo[/yellow]")
        return

    # If auto-checkpointing is active, /undo also rolls the workspace files
    # back to the pre-turn checkpoint. In that case the worker-busy check
    # MUST run *before* we mutate conversation_history: otherwise a turn that
    # is still writing files would leave history changed while the workspace
    # is untouched (and the running turn could then append its own result),
    # putting history and files permanently out of sync.
    ckpt = session_state.get('session_checkpoints')
    rollback_enabled = (
        ckpt is not None and getattr(ckpt, 'enabled', False) and ckpt.turns
    )
    if rollback_enabled and _worker_busy(self, session_state):
        console.print(
            "[yellow]A turn is still running; nothing undone.[/yellow] "
            "Wait for it to finish (/status), then retry /undo."
        )
        return
    
    # Remove last assistant response and user prompt
    if len(history) >= 2:
        removed_assistant = history.pop()
        removed_user = history.pop()
        
        # Store in undo stack for potential redo
        undo_stack.append((removed_user, removed_assistant))
        
        console.print("[green]✓ Undone last turn[/green]")
        console.print(f"[dim]Removed: {str(removed_user.get('content', ''))[:50]}...[/dim]")

        # Roll the workspace files back to the pre-turn checkpoint so /undo
        # is a true safety net, not just a conversation-history edit. The
        # worker-busy gate was already checked above before mutating history.
        if rollback_enabled:
            console.print("[dim]Reverting workspace files to the previous checkpoint...[/dim]")
            ckpt.preview(1)
            restored = ckpt.revert(1)
            if restored:
                console.print(f"[green]✓ Workspace restored to {restored.short_id}[/green]")
            else:
                console.print("[yellow]No workspace checkpoint to restore[/yellow]")
    else:
        console.print("[yellow]Not enough history to undo[/yellow]")

def _handle_revert_command(self, console, args, session_state):
    """
    Handle /revert [n] - roll the workspace back n turns (default 1).

    Shows the diff that would be undone, then restores the files via the
    session checkpoint timeline. Requires auto-checkpointing to be active
    (checkpoints.auto in config or PRAISONAI_CHECKPOINTS=on).
    """
    ckpt = session_state.get('session_checkpoints')
    if ckpt is None or not getattr(ckpt, 'enabled', False):
        console.print(
            "[yellow]Workspace checkpointing is disabled.[/yellow] "
            "Enable it with [cyan]checkpoints.auto: true[/cyan] in config "
            "or [cyan]PRAISONAI_CHECKPOINTS=on[/cyan]."
        )
        return

    if not ckpt.turns:
        console.print("[yellow]No checkpoints to revert to[/yellow]")
        return

    if _worker_busy(self, session_state):
        console.print(
            "[yellow]A turn is still running.[/yellow] "
            "Reverting now could race the agent's file writes — wait for it "
            "to finish (check /status), then retry /revert."
        )
        return

    n = 1
    if args:
        try:
            n = int(str(args).strip())
        except ValueError:
            console.print("[yellow]Usage: /revert [n][/yellow]")
            return

    if n < 1 or n > len(ckpt.turns):
        console.print(
            f"[yellow]Can only revert 1..{len(ckpt.turns)} turn(s)[/yellow]"
        )
        return

    console.print(f"[dim]Changes that will be undone (last {n} turn(s)):[/dim]")
    ckpt.preview(n)
    restored = ckpt.revert(n)
    if restored:
        console.print(
            f"[green]✓ Workspace reverted to {restored.short_id}[/green] "
            f"[dim]({restored.message})[/dim]"
        )
    else:
        console.print("[yellow]Failed to revert workspace[/yellow]")

def _handle_diff_command(self, console, args, session_state):
    """
    Handle /diff - show file changes made this session (or last turn / one file).

    Usage:
    - /diff              - all changes since session start
    - /diff --turn       - only the last turn's changes
    - /diff <file>       - changes to a single file since session start

    Requires auto-checkpointing (checkpoints.auto in config or
    PRAISONAI_CHECKPOINTS=on); reports how to enable it when disabled rather
    than failing silently.
    """
    ckpt = session_state.get('session_checkpoints')
    if ckpt is None or not getattr(ckpt, 'enabled', False):
        console.print(
            "[yellow]Workspace checkpointing is disabled, so /diff has no "
            "session baseline to compare against.[/yellow] Enable it with "
            "[cyan]checkpoints.auto: true[/cyan] in config or "
            "[cyan]PRAISONAI_CHECKPOINTS=on[/cyan]."
        )
        return

    turn_only = False
    path = None
    tokens = (args or "").split()
    for token in tokens:
        if token in ("--turn", "-t"):
            turn_only = True
        elif not token.startswith("-"):
            path = token

    scope = "turn" if turn_only else "session"
    diff = ckpt.diff(turn_only=turn_only, path=path)
    if diff is None:
        console.print(f"[dim]No checkpoints yet — nothing to diff this {scope}.[/dim]")
        return
    if not diff.files:
        target = f"'{path}'" if path else f"this {scope}"
        console.print(f"[dim]No file changes for {target}.[/dim]")
        return

    try:
        handler = ckpt._get_handler()
        handler._print_diff(diff)
    except Exception:
        console.print(ckpt.render_diff(diff, scope=scope))

def _handle_queue_command(self, console, args, session_state):
    """
    Handle /queue command - show or manage message queue.
    
    Usage:
    - /queue       - Show queued messages
    - /queue clear - Clear the queue
    - /queue remove N - Remove message at index N
    """
    message_queue = session_state.get('message_queue')
    state_manager = session_state.get('state_manager')
    queue_display = session_state.get('queue_display')
    
    if not message_queue:
        console.print("[yellow]Message queue not initialized[/yellow]")
        return
    
    args = args.strip().lower() if args else ""
    
    if args == "clear":
        count = message_queue.count
        message_queue.clear()
        console.print(f"[green]✓ Cleared {count} queued message(s)[/green]")
    elif args.startswith("remove "):
        try:
            index = int(args.split()[1])
            removed = message_queue.remove_at(index)
            if removed:
                console.print(f"[green]✓ Removed: {removed[:50]}...[/green]")
            else:
                console.print(f"[yellow]Invalid index: {index}[/yellow]")
        except (ValueError, IndexError):
            console.print("[yellow]Usage: /queue remove <index>[/yellow]")
    else:
        # Show queue status
        if state_manager:
            status = queue_display.format_status() if queue_display else ""
            if status:
                console.print(f"[cyan]{status}[/cyan]")
        
        if message_queue.is_empty:
            console.print("[dim]No messages in queue[/dim]")
        else:
            console.print(f"\n[bold cyan]Queued Messages ({message_queue.count}):[/bold cyan]")
            for i, msg in enumerate(message_queue.get_all()):
                display_msg = msg[:60] + "..." if len(msg) > 60 else msg
                console.print(f"  {i}. ↳ {display_msg}")
            console.print("\n[dim]Use /queue clear to clear, /queue remove N to remove[/dim]")

def _handle_tasks_command(self, console, args, session_state, runner=None):
    """
    Handle /tasks command - inspect background tasks without leaving the session.

    Usage:
    - /tasks             - List background tasks (id, name, status, progress)
    - /tasks <id>        - Show detail for one task (incl. result/error)
    - /tasks cancel <id> - Cancel a running background task

    Reuses the CLI ``BackgroundHandler`` renderer over the shared
    process-wide ``BackgroundRunner`` so it shows the same tasks as
    ``praisonai background list``.

    ``runner`` is an optional dependency-injection seam: when provided, the
    handler operates on exactly that ``BackgroundRunner`` instead of resolving
    the process-wide singleton. This lets tests pin a dedicated runner and
    stay deterministic under ``pytest -n`` (where a cross-file daemon can
    otherwise mutate the shared singleton mid-assertion); it is ``None`` in all
    production call sites, preserving existing behaviour.
    """
    import asyncio

    try:
        from praisonai.cli.features.background import BackgroundHandler
    except Exception as e:  # pragma: no cover - defensive import guard
        console.print(f"[yellow]Background tasks unavailable: {e}[/yellow]")
        return

    handler = BackgroundHandler(runner=runner)
    args = args.strip() if args else ""

    from praisonai._async_bridge import run_cli_coro

    try:
        if not args:
            run_cli_coro(handler.list_tasks())
        elif args.lower().startswith("cancel"):
            parts = args.split(maxsplit=1)
            task_id = parts[1].strip() if len(parts) > 1 else ""
            if not task_id:
                console.print("[yellow]Usage: /tasks cancel <id>[/yellow]")
                return
            run_cli_coro(handler.cancel_task(task_id))
        else:
            run_cli_coro(handler.get_status(args))
    except Exception as e:
        console.print(f"[yellow]Error handling /tasks: {e}[/yellow]")

def _run_chat_mode(self, prompt, args):
    """
    Run a single prompt in interactive style (non-interactive mode for testing).
    
    Usage: praisonai "your prompt" --chat
           praisonai "your prompt" --chat-mode  (alias)
    
    This runs the prompt using the same agent/tools as interactive mode
    but exits after one response (useful for testing and scripting).
    """
    from rich.console import Console
    
    console = Console()
    # Persist the caller's args (e.g. from `praisonai code`) so the
    # agent-creation path can read the named-agent profile, approval config,
    # and reasoning effort via self.args. Without this the --agent/--thinking
    # flags resolved in code.py are silently dropped.
    if args is not None:
        self.args = args
    self._interactive_mode = True  # Use interactive mode settings
    
    # Load tools
    tools_list = _load_interactive_tools(self, )
    
    console.print(f"[dim]Chat mode: {len(tools_list)} tools available[/dim]")
    console.print(f"[dim]Prompt: {prompt[:50]}{'...' if len(prompt) > 50 else ''}[/dim]\n")
    
    # Process the prompt with profiling enabled for testing
    _process_interactive_prompt(self, prompt, tools_list, console, show_profiling=True)
    
    return None

def _start_execution_worker(self, tools_list, console, session_state):
    """
    Start the background execution worker thread.
    
    This worker continuously processes messages from the queue,
    allowing the main input loop to remain non-blocking.
    """
    import threading
    import time
    import sys
    import queue as queue_module
    from rich.panel import Panel
    from ..features.message_queue import ProcessingState
    
    state_manager = session_state['state_manager']
    message_queue = session_state['message_queue']
    live_status = session_state['live_status']
    execution_queue = session_state['execution_queue']
    approval_request_queue = session_state['approval_request_queue']
    approval_response_queue = session_state['approval_response_queue']
    worker_state = session_state['worker_state']
    # Shared with _worker_busy() so dequeue+publish of current_task is
    # atomic w.r.t. the rollback gate (no lock -> fall back to a private one).
    processing_lock = session_state.get('processing_lock') or threading.Lock()
    
    # Check if trust mode is enabled (via --trust flag or PRAISON_APPROVAL_MODE=auto env var)
    trust_mode = getattr(self.args, 'trust', False) if hasattr(self, 'args') else False
    approval_mode_env = os.environ.get("PRAISON_APPROVAL_MODE", "").lower()
    if approval_mode_env == "auto":
        trust_mode = True
    
    def worker_loop():
        """Main worker loop - processes execution queue."""
        while worker_state['running']:
            try:
                # Dequeue and publish current_task atomically under the
                # shared processing_lock so _worker_busy() can never observe
                # the gap between get() (which makes the item invisible to
                # qsize()) and the current_task assignment. We use a
                # non-blocking get_nowait() inside the lock instead of a
                # blocking get(timeout=...) so the lock is held only for the
                # microsecond-scale dequeue+publish, never across the poll
                # wait (which would stall the rollback gate for up to 0.5s).
                task = None
                with processing_lock:
                    try:
                        task = execution_queue.get_nowait()
                        worker_state['current_task'] = task
                    except queue_module.Empty:
                        task = None
                if task is None:
                    # No work right now; sleep briefly to avoid busy-spin,
                    # then re-check the running flag and the queue.
                    time.sleep(0.05)
                    continue

                # Extract task context
                prompt = task.get('prompt', '')
                task_id = task.get('task_id', 0)
                question = task.get('question', prompt)
                start_time = time.time()
                
                # Set processing state with full task context
                state_manager.set_state(ProcessingState.PROCESSING)
                task['status'] = 'running'
                task['start_time'] = start_time
                live_status.clear()
                live_status.update_status(f"Task #{task_id}: Thinking...")
                
                try:
                    from praisonaiagents import Agent
                    import logging
                    import warnings
                    
                    # Suppress noisy loggers
                    for logger_name in ["httpx", "httpcore", "duckduckgo_search", "crawl4ai"]:
                        logging.getLogger(logger_name).setLevel(logging.WARNING)
                    
                    # Set up approval callback
                    try:
                        from praisonaiagents.approval import set_approval_callback, ApprovalDecision
                        
                        if trust_mode:
                            def auto_approve_all(function_name, arguments, risk_level):
                                return ApprovalDecision(approved=True, reason="Auto-approved via --trust flag")
                            set_approval_callback(auto_approve_all)
                        else:
                            def interactive_approval_callback(function_name, arguments, risk_level):
                                """Request approval from main thread via queue."""
                                approval_request_queue.put({
                                    'function_name': function_name,
                                    'arguments': arguments,
                                    'risk_level': risk_level
                                })
                                worker_state['approval_pending'] = True
                                
                                try:
                                    response = approval_response_queue.get(timeout=120)
                                    worker_state['approval_pending'] = False
                                    return response
                                except queue_module.Empty:
                                    worker_state['approval_pending'] = False
                                    return ApprovalDecision(approved=False, reason="Approval timeout")
                            
                            # The default prompt here: an ``allow`` rule of the user answers it.
                            interactive_approval_callback.attached_by_default = True
                            set_approval_callback(interactive_approval_callback)
                    except ImportError:
                        pass
                    
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore")
                        
                        model = session_state.get('current_model')

                        # Proactive auto-compaction: if the running history is
                        # nearing the model's usable context budget and
                        # auto_compact is enabled, summarise older turns before
                        # building the agent so the turn stays within budget.
                        _maybe_auto_compact(self, console, session_state)

                        live_status.update_status("Creating agent...")

                        # Auto-load AGENTS.md/CLAUDE.md project context (unless --no-context)
                        _project_context = None
                        if not getattr(getattr(self, 'args', None), 'no_context', False):
                            _project_context = _load_cli_project_context(self)

                        # Thread the resolved approval config (e.g. `code --plan`
                        # -> PermissionMode.PLAN) into the REPL worker's agent so
                        # a session advertised as read-only actually denies every
                        # mutating tool, instead of silently falling back to the
                        # legacy interactive approval prompt. Mirrors the
                        # single-prompt path in _process_interactive_prompt.
                        agent_extra_kwargs = {}
                        _agent_approval = (
                            getattr(self.args, 'agent_approval', None)
                            if hasattr(self, 'args') else None
                        )
                        if _agent_approval is not None:
                            agent_extra_kwargs['approval'] = _agent_approval
                        # Thread the coding-sized step budget (`praisonai code
                        # --max-steps`, built into args.execution by the code
                        # command) onto the wrapper-dispatched REPL agent, so the
                        # common `pip install praisonai` path does not silently
                        # keep the general-purpose core defaults (20 steps / 10
                        # tool calls per turn) and truncate a coding task.
                        _agent_execution = (
                            getattr(self.args, 'execution', None)
                            if hasattr(self, 'args') else None
                        )
                        if _agent_execution is not None:
                            agent_extra_kwargs['execution'] = _agent_execution

                        def _build_agent():
                            # Build the agent from the CURRENT conversation history
                            # so that a post-compaction retry rebuilds with the
                            # summarised (smaller) context rather than reusing the
                            # stale, oversized backstory baked in before compaction.
                            backstory = "You are a helpful AI assistant with access to tools for file operations, code intelligence, and shell commands."
                            if _project_context:
                                backstory += "\n\n# Project Context\n" + _project_context

                            history = session_state.get('conversation_history', [])
                            if history:
                                recent = history[-10:]
                                context_lines = []
                                for msg in recent:
                                    role = msg.get('role', 'unknown')
                                    content = msg.get('content', '')[:200]
                                    context_lines.append(f"{role}: {content}")
                                if context_lines:
                                    backstory += "\n\nRecent conversation context:\n" + "\n".join(context_lines)

                            return Agent(
                                name="Assistant",
                                role="Helpful AI Assistant",
                                goal="Help the user with their tasks",
                                backstory=backstory,
                                tools=tools_list if tools_list else None,
                                output="minimal",
                                llm=model,
                                **agent_extra_kwargs,
                            )

                        agent = _build_agent()

                        live_status.update_status(f"Task #{task_id}: Calling LLM...")
                        
                        # Consume REAL token streaming from core (iter_stream yields
                        # incremental chunks) and push each delta to the display thread
                        # so text renders as it is generated — real time-to-first-token
                        # instead of the previous post-hoc simulated word replay.
                        response_str = ""
                        streamed = False
                        stream_deltas = worker_state.get('stream_deltas')
                        try:
                            worker_state['stream_header_shown'] = False
                            worker_state['stream_active'] = True
                            for chunk in agent.iter_stream(prompt):
                                if chunk:
                                    response_str += chunk
                                    if stream_deltas is not None:
                                        stream_deltas.put(chunk)
                            streamed = True
                        except Exception as stream_exc:
                            # A visible partial reply cannot be replayed or committed.
                            if response_str:
                                note = f"\n\n[The reply was cut off by an error: {type(stream_exc).__name__}]"
                                if stream_deltas is not None:
                                    stream_deltas.put(note)
                                raise
                            elif getattr(stream_exc, "_praisonai_tools_ran", False):
                                raise  # a second run would repeat the finished tools
                            else:
                                try:
                                    from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
                                    response = chat_or_raise_if_cut(agent, prompt, stream=False)
                                except Exception as chat_exc:
                                    # Reactive safety net: on a context-length
                                    # error, force a compaction (ignoring the
                                    # proactive threshold) and retry the turn once
                                    # instead of surfacing the raw provider error.
                                    # Skipped when the user has disabled
                                    # auto-compaction so their history is never
                                    # rewritten without consent.
                                    _auto_compact_enabled = (
                                        session_state.get('context_config', {}) or {}
                                    ).get('auto_compact', True)
                                    if _is_context_length_error(chat_exc) and _auto_compact_enabled:
                                        console.print(
                                            "[yellow]Context limit hit; compacting "
                                            "and retrying...[/yellow]"
                                        )
                                        _handle_compact_command(self, console, session_state)
                                        # Rebuild the agent so the retry uses the
                                        # compacted history instead of the stale
                                        # oversized backstory.
                                        agent = _build_agent()
                                        from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
                                        response = chat_or_raise_if_cut(agent, prompt, stream=False)
                                    else:
                                        raise
                                response_str = str(response) if response else ""
                                streamed = False
                        finally:
                            worker_state['stream_active'] = False
                        
                        # Calculate elapsed time
                        elapsed = time.time() - start_time
                        
                        # Store completed task for display with Q/A mapping
                        completed_task = {
                            'task_id': task_id,
                            'question': task.get('question', prompt),
                            'response': response_str,
                            'elapsed': elapsed,
                            'status': 'completed',
                            'streamed': streamed,
                        }
                        worker_state['completed_tasks'].append(completed_task)
                        
                        # Update session state
                        input_tokens = len(prompt) // 4
                        output_tokens = len(response_str) // 4
                        session_state['total_input_tokens'] += input_tokens
                        session_state['total_output_tokens'] += output_tokens
                        session_state['request_count'] += 1
                        session_state['conversation_history'].append({'role': 'user', 'content': prompt})
                        session_state['conversation_history'].append({'role': 'assistant', 'content': response_str})
                        
                        # Persist to UnifiedSession
                        if 'unified_session' in session_state and 'session_store' in session_state:
                            unified_session = session_state['unified_session']
                            unified_session.add_user_message(prompt)
                            unified_session.add_assistant_message(response_str)
                            unified_session.update_stats(input_tokens, output_tokens)
                            session_state['session_store'].save(unified_session)
                
                except Exception as e:
                    # Store error task for display with Q/A mapping
                    error_task = {
                        'task_id': task_id,
                        'question': task.get('question', prompt),
                        'error': str(e),
                        'status': 'failed',
                    }
                    worker_state['error_tasks'].append(error_task)
                
                finally:
                    worker_state['current_task'] = None
                    worker_state['tool_activity'] = None
                    state_manager.set_state(ProcessingState.IDLE)
                    live_status.clear()
                    execution_queue.task_done()
            
            except Exception as e:
                import traceback
                traceback.print_exc()
    
    # Start worker thread
    worker_thread = threading.Thread(target=worker_loop, daemon=True, name="ExecutionWorker")
    worker_thread.start()
    return worker_thread

def _submit_prompt_to_worker(self, prompt, session_state):
    """
    Submit a prompt to the execution worker queue.
    
    This is NON-BLOCKING - returns immediately after queuing.
    """
    execution_queue = session_state['execution_queue']
    execution_queue.put({'prompt': prompt})

def _process_interactive_prompt(self, prompt, tools_list, console, show_profiling=False, session_state=None):
    """Process a prompt in interactive mode with streaming."""
    from rich.live import Live
    from rich.spinner import Spinner
    import sys
    import warnings
    import logging
    import time
    
    # Profiling timestamps
    timings = {}
    timings['start'] = time.time()
    
    # Store original log levels to restore later (no global impact)
    original_levels = {}
    loggers_to_suppress = ["httpx", "httpcore", "duckduckgo_search", "crawl4ai", "lib"]
    for logger_name in loggers_to_suppress:
        logger = logging.getLogger(logger_name)
        original_levels[logger_name] = logger.level
        logger.setLevel(logging.WARNING)
    
    # Temporarily filter warnings (scoped to this function)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*duckduckgo_search.*")
        warnings.filterwarnings("ignore", message=".*has been renamed.*")
    
    try:
        # Import agent
        timings['import_start'] = time.time()
        from praisonaiagents import Agent
        timings['import_end'] = time.time()
        
        # Set up auto-approval if PRAISON_APPROVAL_MODE=auto
        approval_mode_env = os.environ.get("PRAISON_APPROVAL_MODE", "").lower()
        trust_mode = getattr(self.args, 'trust', False) if hasattr(self, 'args') else False
        if approval_mode_env == "auto" or trust_mode:
            try:
                from praisonaiagents.approval import set_approval_callback, ApprovalDecision
                def auto_approve_all(function_name, arguments, risk_level):
                    return ApprovalDecision(approved=True, reason="Auto-approved via PRAISON_APPROVAL_MODE=auto")
                set_approval_callback(auto_approve_all)
            except ImportError:
                pass
        
        # Determine model to use
        model = None
        if session_state and session_state.get('current_model'):
            model = session_state['current_model']
        elif hasattr(self, 'args') and getattr(self.args, 'llm', None):
            model = self.args.llm
        
        # Optional named-agent profile (tools + permission scope) and
        # reasoning effort, surfaced by `praisonai code --agent/--thinking`.
        agent_kwargs = {}
        agent_profile = getattr(self.args, 'agent_profile', None) if hasattr(self, 'args') else None
        if agent_profile and agent_profile.get('tools'):
            # The profile's tools replace the default tool set so the
            # least-privilege scope is honoured (e.g. read-only profiles).
            tools_list = agent_profile['tools']
        agent_approval = getattr(self.args, 'agent_approval', None) if hasattr(self, 'args') else None
        if agent_approval is not None:
            agent_kwargs['approval'] = agent_approval
        # Thread the coding-sized step budget (`praisonai code --max-steps`,
        # built into args.execution by the code command) onto the
        # wrapper-dispatched single-prompt agent so it does not silently keep
        # the general-purpose core defaults (20 steps / 10 tool calls per turn).
        agent_execution = getattr(self.args, 'execution', None) if hasattr(self, 'args') else None
        if agent_execution is not None:
            agent_kwargs['execution'] = agent_execution
        thinking_budget = getattr(self.args, 'thinking_budget', None) if hasattr(self, 'args') else None

        # Show thinking indicator and create agent
        timings['agent_create_start'] = time.time()
        with Live(Spinner("dots", text="Thinking...", style="cyan"), console=console, refresh_per_second=10, transient=True):
            # Create agent with tools
            agent = Agent(
                name="Assistant",
                role="Helpful AI Assistant", 
                goal="Help the user with their tasks",
                backstory="You are a helpful AI assistant with access to tools for file operations, shell commands, and web search. Use tools when needed to complete tasks.",
                tools=tools_list if tools_list else None,
                output="minimal",  # Suppress verbose panels
                llm=model,
                **agent_kwargs,
            )
            # Reasoning effort is applied via the property setter (not a
            # constructor kwarg) to keep defaults byte-for-byte when omitted.
            if thinking_budget is not None:
                agent.thinking_budget = thinking_budget
        timings['agent_create_end'] = time.time()
        
        # Get response
        console.print()  # New line before response
        
        timings['llm_start'] = time.time()
        
        # Consume REAL token streaming from core: render each incremental chunk
        # as it is generated (real time-to-first-token) rather than replaying a
        # finished string word-by-word with fixed sleeps.
        timings['display_start'] = time.time()
        response_str = ""
        streamed = False
        try:
            for chunk in agent.iter_stream(prompt):
                if chunk:
                    response_str += chunk
                    console.print(chunk, end="")
                    sys.stdout.flush()
            streamed = True
            if response_str:
                console.print()  # Final newline
        except Exception as stream_exc:
            if response_str:
                # The partial reply is already visible. Leave it out of history.
                note = f"\n\n[The reply was cut off by an error: {type(stream_exc).__name__}]"
                console.print(note, markup=False)
                return
            elif getattr(stream_exc, "_praisonai_tools_ran", False):
                raise  # a second run would repeat the finished tools
            else:
                # Nothing streamed yet: fall back to the non-streamed path.
                from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut
                response = chat_or_raise_if_cut(agent, prompt, stream=False)
                response_str = str(response) if response else ""
                if response_str:
                    console.print(response_str)
        timings['llm_end'] = time.time()
        timings['display_end'] = time.time()
        
        # Check if tools were used by looking at agent's tool execution history
        if not streamed and hasattr(agent, '_tool_calls') and agent._tool_calls:
            for tool_call in agent._tool_calls:
                tool_name = tool_call.get('name', 'unknown')
                console.print(f"[dim]⚙ Used tool: {tool_name}[/dim]")
        
        # Update session state with token estimates and history
        if session_state is not None:
            # Estimate tokens (rough: ~4 chars per token)
            input_tokens = len(prompt) // 4
            output_tokens = len(response_str) // 4
            
            session_state['total_input_tokens'] += input_tokens
            session_state['total_output_tokens'] += output_tokens
            session_state['request_count'] += 1
            
            # Add to conversation history
            session_state['conversation_history'].append({
                'role': 'user',
                'content': prompt
            })
            session_state['conversation_history'].append({
                'role': 'assistant',
                'content': response_str
            })
            
            # Persist to UnifiedSession
            if 'unified_session' in session_state and 'session_store' in session_state:
                unified_session = session_state['unified_session']
                unified_session.add_user_message(prompt)
                unified_session.add_assistant_message(response_str)
                unified_session.update_stats(input_tokens, output_tokens)
                session_state['session_store'].save(unified_session)
        
        # Show profiling if enabled
        if show_profiling:
            timings['total'] = time.time() - timings['start']
            console.print("\n[dim]─── Profiling ───[/dim]")
            console.print(f"[dim]Import:      {(timings['import_end'] - timings['import_start'])*1000:.1f}ms[/dim]")
            console.print(f"[dim]Agent setup: {(timings['agent_create_end'] - timings['agent_create_start'])*1000:.1f}ms[/dim]")
            console.print(f"[dim]LLM call:    {(timings['llm_end'] - timings['llm_start'])*1000:.1f}ms[/dim]")
            console.print(f"[dim]Display:     {(timings['display_end'] - timings['display_start'])*1000:.1f}ms[/dim]")
            console.print(f"[dim]Total:       {timings['total']*1000:.1f}ms[/dim]")
        
    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        import traceback
        traceback.print_exc()
    finally:
        # Restore original log levels (no global impact on main package)
        for logger_name, level in original_levels.items():
            logging.getLogger(logger_name).setLevel(level)
