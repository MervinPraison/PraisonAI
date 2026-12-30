"""
Main TUI Application for PraisonAI.

Event-loop driven async TUI with multi-pane layout.
"""

import asyncio
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional

try:
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual import work
    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False
    App = object
    work = None

logger = logging.getLogger(__name__)


if TEXTUAL_AVAILABLE:
    from .screens.main import MainScreen
    from .screens.queue import QueueScreen
    from .screens.settings import SettingsScreen
    from .screens.session import SessionScreen
    from .screens.help import HelpScreen
    from .widgets.chat import ChatMessage
    from .widgets.status import StatusInfo
    from .widgets.queue_panel import QueueItem
    from ..queue import QueueManager, QueueConfig, QueuedRun, RunPriority
    from .session_store import SessionStore
    from praisonai.cli.session import get_session_store, UnifiedSession

    class TUIApp(App):
        """
        PraisonAI Terminal User Interface Application.
        
        Features:
        - Event-loop driven async UI
        - Multi-pane layout (chat, tools, queue, status)
        - Streaming output
        - Queue management
        - Session persistence
        """
        
        TITLE = "PraisonAI"
        SUB_TITLE = "AI Agent Terminal"
        
        CSS = """
        Screen {
            background: $surface;
        }
        
        /* Custom scrollbar styling */
        ScrollableContainer > .scrollbar--thumb {
            background: $accent 40%;
        }
        ScrollableContainer > .scrollbar--thumb:hover {
            background: $accent 60%;
        }
        
        /* Panel border accents */
        Vertical {
            border: none;
        }
        """
        
        # Safe default bindings - Ctrl keys only at app level for emergency exit
        # MainScreen handles all other bindings with safe defaults
        BINDINGS = [
            # Emergency quit - kept at app level for reliability
            Binding("ctrl+q", "quit", "Quit", show=False, priority=True),
            Binding("ctrl+c", "cancel", "Cancel", show=False),
        ]
        
        SCREENS = {
            "main": MainScreen,
            "queue": QueueScreen,
            "settings": SettingsScreen,
            "sessions": SessionScreen,
            "help": HelpScreen,
        }
        
        def __init__(
            self,
            workspace: Optional[str] = None,
            session_id: Optional[str] = None,
            model: Optional[str] = None,
            agent_config: Optional[Dict[str, Any]] = None,
            queue_config: Optional[QueueConfig] = None,
            enable_acp: bool = True,
            enable_lsp: bool = True,
        ):
            super().__init__()
            
            self.workspace = workspace or os.getcwd()
            self.session_id = session_id or str(uuid.uuid4())[:8]
            self.model = model or os.environ.get("OPENAI_MODEL", "gpt-6-luna")
            self.agent_config = agent_config or {}
            self.enable_acp = enable_acp
            self.enable_lsp = enable_lsp
            
            # Load default interactive tools (ACP + LSP) if not provided
            if "tools" not in self.agent_config or not self.agent_config["tools"]:
                self.agent_config["tools"] = self._load_default_tools()
            
            # Queue manager
            self.queue_config = queue_config or QueueConfig()
            self.queue_manager: Optional[QueueManager] = None
            
            # Session store for chat history persistence (uses UnifiedSession)
            self._session_store = get_session_store()
            self._unified_session = self._session_store.get_or_create(self.session_id)
            
            # State
            self._current_run_id: Optional[str] = None
            self._submit_lock = asyncio.Lock()  # A fast run waits until its answer is on screen
            self._streaming_content: str = ""
            self._last_stream_update: float = 0.0  # Throttle streaming UI to 100ms
            self._total_tokens: int = 0
            self._total_cost: float = 0.0
            
            # Slash command handlers
            self._command_handlers: Dict[str, callable] = {}
            self._setup_commands()
        
        def _load_default_tools(self) -> list:
            """
            Load default interactive tools (ACP + LSP) for TUI.
            
            Uses the canonical interactive_tools provider.
            """
            try:
                from ..interactive_tools import get_interactive_tools, ToolConfig
                
                # Build disable list based on flags
                disable = []
                if not self.enable_acp:
                    disable.append('acp')
                if not self.enable_lsp:
                    disable.append('lsp')
                
                config = ToolConfig(
                    workspace=self.workspace,
                    enable_acp=self.enable_acp,
                    enable_lsp=self.enable_lsp,
                )
                
                tools = get_interactive_tools(
                    config=config,
                    disable=disable if disable else None,
                )
                
                logger.info(f"TUI loaded {len(tools)} default tools (ACP: {self.enable_acp}, LSP: {self.enable_lsp})")
                return tools
                
            except ImportError as e:
                logger.warning(f"Could not load interactive tools: {e}")
                return []
            except Exception as e:
                logger.error(f"Error loading default tools: {e}")
                return []
        
        def _setup_commands(self) -> None:
            """Setup slash command handlers."""
            self._command_handlers = {
                "help": self._cmd_help,
                "clear": self._cmd_clear,
                "model": self._cmd_model,
                "queue": self._cmd_queue,
                "cancel": self._cmd_cancel,
                "retry": self._cmd_retry,
                "settings": self._cmd_settings,
                "sessions": self._cmd_sessions,
                "cost": self._cmd_cost,
                "exit": self._cmd_exit,
                "quit": self._cmd_exit,
                # Additional commands
                "tokens": self._cmd_tokens,
                "plan": self._cmd_plan,
                "map": self._cmd_map,
                "undo": self._cmd_undo,
                "diff": self._cmd_diff,
                "commit": self._cmd_commit,
                "tools": self._cmd_tools,
            }
        
        async def on_mount(self) -> None:
            """Handle app mount."""
            # Initialize queue manager with default tools (stored in runtime registry)
            self.queue_manager = QueueManager(
                config=self.queue_config,
                on_output=self._handle_output,
                on_complete=self._handle_complete,
                on_error=self._handle_error,
                on_tool_call=self._handle_tool_call,
                default_tools=self.agent_config.get("tools", []),
            )
            
            await self.queue_manager.start(recover=True)
            self.queue_manager.set_session(self.session_id)

            # Capture the session baseline *before* any turn edits the workspace
            # so /diff and /undo compare against the true session-start state
            # rather than an already-modified one (lazy init would snapshot late).
            self._get_session_checkpoints()

            # Push main screen
            await self.push_screen("main")
            
            # Update tools panel with available tools
            self._update_tools_panel()
            
            # Update status
            self._update_status()
        
        async def on_unmount(self) -> None:
            """Handle app unmount."""
            if self.queue_manager:
                await self.queue_manager.stop()
        
        def compose(self) -> ComposeResult:
            """Compose the app."""
            yield from ()
        
        # Event handlers
        
        def on_main_screen_message_submitted(
            self, event: MainScreen.MessageSubmitted
        ) -> None:
            """Handle message submission - dispatch to worker for non-blocking execution."""
            # Use run_worker to avoid blocking the UI
            self.run_worker(
                self._process_message_submission(event.content),
                exclusive=False,  # Allow multiple messages to queue
                exit_on_error=False,
            )
        
        @work(exclusive=False, exit_on_error=False)
        async def _process_message_submission(self, content: str) -> None:
            """Process message submission in background worker.
            
            Using @work decorator ensures the UI remains responsive.
            User can type while agent is processing.
            """
            async with self._submit_lock:
                await self._submit_message(content)
        
        async def _submit_message(self, content: str) -> None:
            """Show and queue one message, with an empty answer for the run to fill."""
            # Add user message to chat display
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_user_message(content)
                main_screen.set_processing(True)
            
            # Earlier messages for context, then save this one to the session
            session = self._session_store.get_or_create(self.session_id)
            chat_history = session.get_chat_history(max_messages=50)
            session.add_user_message(content)
            self._session_store.save(session)

            # Record a pre-turn checkpoint so /undo can roll back this turn's
            # file edits individually. Best-effort and default-safe: no-ops when
            # checkpointing is disabled and never breaks the submission path.
            try:
                ckpt = self._get_session_checkpoints()
                if ckpt is not None and getattr(ckpt, "enabled", False):
                    ckpt.checkpoint_turn(content[:60])
            except Exception:
                pass

            # Submit to queue with chat history
            # Note: tools are NOT included in config (they can't be JSON serialized)
            # Instead, they are stored in QueueManager._tools_registry and retrieved by worker
            try:
                run_id = await self.queue_manager.submit(
                    input_content=content,
                    agent_name=self.agent_config.get("name", "Assistant"),
                    session_id=self.session_id,  # Pass session_id for history
                    chat_history=chat_history,  # Pass previous messages for context
                    config={
                        "agent_config": {
                            "name": self.agent_config.get("name", "Assistant"),
                            "instructions": self.agent_config.get(
                                "instructions", 
                                "You are a helpful AI assistant."
                            ),
                            "model": self.model,
                            "verbose": False,
                            "session_id": self.session_id,  # Pass to agent for history
                            **{k: self.agent_config[k] for k in ("permissions", "approval") if k in self.agent_config},
                        }
                    }
                )
                
                self._current_run_id = run_id
                self._streaming_content = ""
                
                # IMMEDIATELY update queue panel - increment the moment message is queued
                self._update_queue_panel_live()
                
                # Add streaming placeholder
                if isinstance(main_screen, MainScreen):
                    await main_screen.add_assistant_message(
                        content="",
                        run_id=run_id,
                        agent_name=self.agent_config.get("name", "Assistant"),
                        streaming=True,
                    )
                
            except Exception as e:
                logger.error(f"Failed to submit: {e}")
                if isinstance(main_screen, MainScreen):
                    main_screen.set_processing(False)
                    await main_screen.add_assistant_message(
                        content=f"Error: {e}",
                        agent_name="System",
                    )
            
            self._update_status()
            self._update_queue_panel_live()
        
        async def on_main_screen_command_executed(
            self, event: MainScreen.CommandExecuted
        ) -> None:
            """Handle command execution."""
            command = event.command.lower()
            args = event.args
            
            handler = self._command_handlers.get(command)
            if handler:
                await handler(args)
            else:
                # Unknown command
                main_screen = self.screen
                if isinstance(main_screen, MainScreen):
                    await main_screen.add_assistant_message(
                        content=f"Unknown command: /{command}\nType /help for available commands.",
                        agent_name="System",
                    )
        
        async def _cancel_run(self, run_id: str) -> None:
            """Cancel a run. It reports nothing after that, so its empty answer is closed here."""
            if not await self.queue_manager.cancel(run_id):
                return
            async with self._submit_lock:  # until its placeholder is on the screen
                pass
            screen = next((s for s in self.screen_stack if isinstance(s, MainScreen)), None)
            if screen is not None:
                await screen.complete_streaming(run_id, "Cancelled.")
            if run_id == self._current_run_id:
                self._current_run_id = None
                self._streaming_content = ""
                if screen is not None:
                    screen.set_processing(False)
        
        async def on_main_screen_cancel_requested(
            self, event: MainScreen.CancelRequested
        ) -> None:
            """Handle cancel request."""
            if self._current_run_id:
                await self._cancel_run(self._current_run_id)
                
                main_screen = self.screen
                if isinstance(main_screen, MainScreen):
                    await main_screen.add_assistant_message(
                        content="Operation cancelled.",
                        agent_name="System",
                    )
            
            self._update_status()
        
        async def on_queue_screen_run_cancelled(
            self, event: QueueScreen.RunCancelled
        ) -> None:
            """Handle run cancellation from queue screen."""
            await self._cancel_run(event.run_id)
            self._update_queue_screen()
        
        async def on_queue_screen_run_retried(
            self, event: QueueScreen.RunRetried
        ) -> None:
            """Handle run retry from queue screen."""
            await self.queue_manager.retry(event.run_id)
            self._update_queue_screen()
        
        async def on_queue_screen_queue_cleared(
            self, event: QueueScreen.QueueCleared
        ) -> None:
            """Handle queue clear."""
            await self.queue_manager.clear_queue()
            self._update_queue_screen()
        
        async def on_settings_screen_settings_saved(
            self, event: SettingsScreen.SettingsSaved
        ) -> None:
            """Handle settings save."""
            settings = event.settings
            
            if "model" in settings:
                self.model = settings["model"]
            
            if "max_concurrent" in settings:
                self.queue_config.max_concurrent_global = settings["max_concurrent"]
            
            if "autosave_interval" in settings:
                self.queue_config.autosave_interval_seconds = settings["autosave_interval"]
            
            self._update_status()
        
        async def on_session_screen_session_selected(
            self, event: SessionScreen.SessionSelected
        ) -> None:
            """Handle session selection."""
            self.session_id = event.session_id
            self.queue_manager.set_session(self.session_id)
            self._update_status()
        
        async def on_queue_panel_widget_edit_requested(
            self, event
        ) -> None:
            """Handle queue item edit request."""
            from .widgets.queue_panel import QueuePanelWidget
            if isinstance(event, QueuePanelWidget.EditRequested):
                success = await self.queue_manager.update_input(event.run_id, event.new_content)
                if success:
                    self._update_queue_panel_live()
                    main_screen = self.screen
                    if isinstance(main_screen, MainScreen):
                        await main_screen.add_assistant_message(
                            content=f"Updated queue item {event.run_id[:8]}",
                            agent_name="System",
                        )
        
        # Queue callbacks
        
        async def _handle_output(self, run_id: str, chunk: str) -> None:
            """Handle streaming output with 100ms throttle."""
            async with self._submit_lock:
                pass
            if run_id != self._current_run_id:
                return
            
            self._streaming_content += chunk
            
            # Throttle UI updates to avoid O(n²) Markdown re-parsing
            now = time.monotonic()
            if now - self._last_stream_update < 0.1:  # 100ms throttle
                return
            self._last_stream_update = now
            
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.update_streaming(run_id, self._streaming_content)
        
        async def _handle_complete(self, run_id: str, run: QueuedRun) -> None:
            """Handle run completion."""
            async with self._submit_lock:
                pass
            output_content = run.output_content or self._streaming_content
            
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.complete_streaming(run_id, output_content)
                main_screen.set_processing(False)
            
            # Store assistant response in session store for history persistence
            if output_content and run.session_id:
                session = self._session_store.get_or_create(run.session_id)
                session.add_assistant_message(output_content)
                self._session_store.save(session)
            
            # Update metrics
            if run.metrics:
                self._total_tokens += run.metrics.get("tokens", 0)
                self._total_cost += run.metrics.get("cost", 0.0)
            
            if run_id == self._current_run_id:
                self._current_run_id = None
                self._streaming_content = ""
            
            self._update_status()
            self._update_queue_panel_live()
        
        async def _handle_error(self, run_id: str, error: Exception) -> None:
            """Handle run error."""
            async with self._submit_lock:
                pass
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                from praisonaiagents.secrets import redact_outbound
                await main_screen.complete_streaming(run_id, f"Error: {redact_outbound(str(error))}")
                main_screen.set_processing(False)
            
            if run_id == self._current_run_id:
                self._current_run_id = None
                self._streaming_content = ""
            
            self._update_status()
            self._update_queue_panel_live()
        
        # Command handlers
        
        async def _cmd_help(self, args: str) -> None:
            """Show help."""
            help_text = """
**Available Commands:**

- `/help` - Show this help
- `/clear` - Clear chat history
- `/model [name]` - Show or set model
- `/queue` - Show queue screen
- `/cancel [run_id]` - Cancel a run
- `/retry [run_id]` - Retry a failed run
- `/settings` - Show settings
- `/sessions` - Browse sessions
- `/cost` - Show cost summary
- `/exit` or `/quit` - Exit TUI

**Keyboard Shortcuts (Safe Defaults):**

- `Enter` - Send message
- `Shift+Enter` - New line
- `q` - Quit (when not typing)
- `:` - Command mode
- `?` - Help
- `Esc` - Cancel/close

**Command Mode:**

Press `:` then type a command:
- `:quit` or `:q` - Quit
- `:clear` or `:cl` - Clear chat
- `:help` or `:h` - Help
- `:tools` or `:t` - Toggle tools
- `:queue` or `:qu` - Toggle queue
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(
                    content=help_text,
                    agent_name="Help",
                )
        
        async def _cmd_clear(self, args: str) -> None:
            """Clear chat."""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.query_one("#chat-widget").clear()
        
        async def _cmd_model(self, args: str) -> None:
            """Show or set model."""
            main_screen = self.screen
            if args:
                self.model = args.strip()
                msg = f"Model set to: {self.model}"
            else:
                msg = f"Current model: {self.model}"
            
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
            
            self._update_status()
        
        async def _cmd_queue(self, args: str) -> None:
            """Show queue screen."""
            await self.push_screen("queue")
            self._update_queue_screen()
        
        async def _cmd_cancel(self, args: str) -> None:
            """Cancel a run."""
            run_id = args.strip() if args else self._current_run_id
            if run_id:
                await self._cancel_run(run_id)
                main_screen = self.screen
                if isinstance(main_screen, MainScreen):
                    await main_screen.add_assistant_message(
                        content=f"Cancelled run: {run_id}",
                        agent_name="System",
                    )
            self._update_status()
        
        async def _cmd_retry(self, args: str) -> None:
            """Retry a failed run."""
            run_id = args.strip()
            if run_id:
                new_id = await self.queue_manager.retry(run_id)
                main_screen = self.screen
                if isinstance(main_screen, MainScreen):
                    if new_id:
                        await main_screen.add_assistant_message(
                            content=f"Retrying run {run_id} as {new_id}",
                            agent_name="System",
                        )
                    else:
                        await main_screen.add_assistant_message(
                            content=f"Cannot retry run: {run_id}",
                            agent_name="System",
                        )
            self._update_status()
        
        async def _cmd_settings(self, args: str) -> None:
            """Show settings."""
            await self.push_screen(SettingsScreen(current_settings={
                "model": self.model,
                "max_concurrent": self.queue_config.max_concurrent_global,
                "autosave_interval": int(self.queue_config.autosave_interval_seconds),
            }))
        
        async def _cmd_sessions(self, args: str) -> None:
            """Show sessions."""
            await self.push_screen("sessions")
            # Load and display sessions
            await self._update_sessions_screen()
        
        async def _cmd_cost(self, args: str) -> None:
            """Show cost summary."""
            msg = f"""
**Cost Summary:**

- Total Tokens: {self._total_tokens:,}
- Total Cost: ${self._total_cost:.4f}
- Session: {self.session_id}
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        async def _cmd_exit(self, args: str) -> None:
            """Exit TUI."""
            self.exit()
        
        async def _cmd_tokens(self, args: str) -> None:
            """Show token usage breakdown."""
            msg = f"""
**Token Usage:**

- Total Tokens: {self._total_tokens:,}
- Estimated Cost: ${self._total_cost:.4f}
- Session: {self.session_id}
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        async def _cmd_plan(self, args: str) -> None:
            """Show or create a plan."""
            msg = """
**Plan Command:**

The /plan command is used to create or view task plans.
Currently, plans are managed through the agent's task execution.

Usage:
- `/plan` - View current plan
- `/plan <task>` - Create a plan for a task
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        async def _cmd_map(self, args: str) -> None:
            """Show repository map."""
            msg = """
**Repository Map:**

The /map command shows a map of the repository structure.
Use the file tools to explore the codebase.

Available tools:
- `acp_list_files` - List files in a directory
- `acp_read_file` - Read file contents
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        def _get_session_checkpoints(self):
            """
            Lazily build the shared session-checkpoint manager.

            Reuses the same :class:`SessionCheckpointManager` engine the legacy
            REPL uses, so the TUI's ``/diff`` / ``/undo`` are backed by the real
            checkpoint service rather than help-text stubs. Default-safe: when
            checkpointing is disabled the manager reports how to enable it.
            """
            existing = getattr(self, "_session_checkpoints", None)
            if existing is not None:
                return existing
            try:
                from praisonai_code.cli.features.session_checkpoints import (
                    SessionCheckpointManager,
                )

                config = None
                try:
                    from praisonai_code.cli.configuration.resolver import (
                        resolve_config,
                    )

                    config = resolve_config().extra
                except Exception:
                    config = None
                manager = SessionCheckpointManager.from_config(
                    workspace_dir=self.workspace,
                    config=config,
                )
                if manager.enabled:
                    manager.checkpoint_turn("session start")
                self._session_checkpoints = manager
            except Exception:
                self._session_checkpoints = None
            return self._session_checkpoints

        async def _cmd_undo(self, args: str) -> None:
            """Undo the last turn's file changes via the checkpoint engine."""
            ckpt = self._get_session_checkpoints()
            if ckpt is None or not getattr(ckpt, "enabled", False):
                msg = (
                    "**Undo:** Workspace checkpointing is disabled, so there is "
                    "nothing to roll back.\n\nEnable it with "
                    "`checkpoints.auto: true` in config or "
                    "`PRAISONAI_CHECKPOINTS=on`."
                )
            elif not ckpt.turns:
                msg = "**Undo:** No checkpoints yet — nothing to undo."
            else:
                restored = ckpt.revert(1)
                if restored:
                    msg = f"**Undo:** Workspace restored to `{restored.short_id}` ({restored.message})."
                else:
                    msg = "**Undo:** No workspace checkpoint to restore."
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")

        async def _cmd_diff(self, args: str) -> None:
            """Show file changes made this session via the checkpoint engine."""
            ckpt = self._get_session_checkpoints()
            if ckpt is None or not getattr(ckpt, "enabled", False):
                msg = (
                    "**Diff:** Workspace checkpointing is disabled, so /diff has "
                    "no session baseline to compare against.\n\nEnable it with "
                    "`checkpoints.auto: true` in config or "
                    "`PRAISONAI_CHECKPOINTS=on`."
                )
            else:
                turn_only = False
                path = None
                for token in (args or "").split():
                    if token in ("--turn", "-t"):
                        turn_only = True
                    elif not token.startswith("-"):
                        path = token
                scope = "turn" if turn_only else "session"
                diff = ckpt.diff(turn_only=turn_only, path=path)
                body = ckpt.render_diff(diff, scope=scope)
                msg = f"**Diff:**\n\n```\n{body}\n```"
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        async def _cmd_commit(self, args: str) -> None:
            """Commit changes."""
            msg = """
**Commit:**

The /commit command creates a git commit.
Use git commands or ask the agent to commit changes.

Tip: Ask the agent to "commit the changes with message X".
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        async def _cmd_tools(self, args: str) -> None:
            """Show available tools."""
            tools = self.agent_config.get("tools", [])
            tool_names = []
            for tool in tools:
                if hasattr(tool, '__name__'):
                    tool_names.append(tool.__name__)
                elif hasattr(tool, 'name'):
                    tool_names.append(tool.name)
                else:
                    tool_names.append(str(tool)[:30])
            
            msg = f"""
**Available Tools ({len(tools)}):**

{chr(10).join(f'- {name}' for name in tool_names[:20])}
{"..." if len(tool_names) > 20 else ""}
"""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                await main_screen.add_assistant_message(content=msg, agent_name="System")
        
        # Helper methods
        
        def _update_status(self) -> None:
            """Update status bar."""
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                main_screen.update_status(StatusInfo(
                    session_id=self.session_id,
                    model=self.model,
                    total_tokens=self._total_tokens,
                    total_cost=self._total_cost,
                    queued_count=self.queue_manager.queued_count if self.queue_manager else 0,
                    running_count=self.queue_manager.running_count if self.queue_manager else 0,
                    is_processing=self._current_run_id is not None,
                ))
        
        def _update_queue_panel_live(self) -> None:
            """Update queue panel on MainScreen with live counts."""
            from .widgets.queue_panel import QueuePanelWidget
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                try:
                    queue_panel = main_screen.query_one("#queue-panel", QueuePanelWidget)
                    # Update counts immediately
                    queue_panel.queued_count = self.queue_manager.queued_count if self.queue_manager else 0
                    queue_panel.running_count = self.queue_manager.running_count if self.queue_manager else 0
                except Exception:
                    pass
        
        def _update_queue_screen(self) -> None:
            """Update queue screen if visible."""
            if isinstance(self.screen, QueueScreen):
                runs = self.queue_manager.list_runs(limit=100)
                self.screen.update_runs([
                    {
                        "run_id": r.run_id,
                        "agent_name": r.agent_name,
                        "input": r.input_content,
                        "state": r.state.value,
                        "priority": r.priority.name.lower(),
                        "wait_time": f"{r.wait_seconds:.1f}s" if r.wait_seconds else "-",
                        "duration": f"{r.duration_seconds:.1f}s" if r.duration_seconds else "-",
                    }
                    for r in runs
                ])
        
        async def _update_sessions_screen(self) -> None:
            """Update sessions screen with session list."""
            if isinstance(self.screen, SessionScreen):
                # Get sessions from queue manager or session store
                sessions = []
                if self.queue_manager:
                    try:
                        # Try to get sessions from the persistence layer
                        from ..queue.persistence import QueuePersistence
                        persistence = QueuePersistence()
                        sessions = persistence.list_sessions(limit=50)
                    except Exception as e:
                        logger.debug(f"Could not load sessions: {e}")
                        # Fallback: show current session only
                        sessions = [{
                            "session_id": self.session_id,
                            "created_at": "-",
                            "updated_at": "-",
                            "run_count": self.queue_manager.queued_count + self.queue_manager.running_count,
                        }]
                
                self.screen.update_sessions(sessions)
        
        def _update_tools_panel(self) -> None:
            """Update tools panel with available tools."""
            from .widgets.tool_panel import ToolPanelWidget
            main_screen = self.screen
            if isinstance(main_screen, MainScreen):
                try:
                    tool_panel = main_screen.query_one("#tool-panel", ToolPanelWidget)
                    tools = self.agent_config.get("tools", [])
                    tool_panel.set_available_tools(tools)
                except Exception:
                    pass
        
        def _handle_tool_call(self, run_id: str, tool_name: str, tool_input: dict, tool_output: str) -> None:
            """Handle tool call events from agent execution and display in ToolPanel."""
            from .widgets.tool_panel import ToolPanelWidget, ToolCall
            import uuid
            
            main_screen = self.screen
            if not isinstance(main_screen, MainScreen):
                return
            
            try:
                tool_panel = main_screen.query_one("#tool-panel", ToolPanelWidget)
                call_id = str(uuid.uuid4())[:8]
                status = "completed" if tool_output is not None else "running"
                
                args_preview = ""
                if tool_input:
                    args_preview = str(tool_input)[:100]
                
                result_preview = None
                if tool_output is not None:
                    result_preview = str(tool_output)[:100]
                
                call = ToolCall(
                    call_id=call_id,
                    tool_name=tool_name or "unknown",
                    args_preview=args_preview,
                    status=status,
                    result_preview=result_preview,
                )
                
                # Use call_from_thread to safely update the widget from the worker thread
                self.call_from_thread(tool_panel.add_call, call)
            except Exception:
                pass
        
        def action_quit(self) -> None:
            """Quit the application."""
            self.exit()
        
        async def action_cancel(self) -> None:
            """Cancel current operation."""
            if self._current_run_id and self.queue_manager:
                await self._cancel_run(self._current_run_id)

else:
    class TUIApp:
        """Placeholder when Textual is not available."""
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "Textual is required for TUI. Install with: pip install praisonai[tui]"
            )


def run_tui(
    workspace: Optional[str] = None,
    session_id: Optional[str] = None,
    model: Optional[str] = None,
    agent_config: Optional[Dict[str, Any]] = None,
    enable_acp: bool = True,
    enable_lsp: bool = True,
) -> None:
    """
    Run the PraisonAI TUI.
    
    Args:
        workspace: Working directory.
        session_id: Session ID to resume.
        model: Default model.
        agent_config: Agent configuration.
        enable_acp: Enable ACP tools (default: True).
        enable_lsp: Enable LSP tools (default: True).
    """
    if not TEXTUAL_AVAILABLE:
        raise ImportError(
            "Textual is required for TUI. Install with: pip install praisonai[tui]"
        )
    
    app = TUIApp(
        workspace=workspace,
        session_id=session_id,
        model=model,
        agent_config=agent_config,
        enable_acp=enable_acp,
        enable_lsp=enable_lsp,
    )
    app.run()
