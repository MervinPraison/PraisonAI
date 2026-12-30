"""
ACP Server implementation for PraisonAI.

This module implements the Agent Client Protocol server that allows
IDEs/editors to communicate with PraisonAI agents.
"""

import asyncio
import contextvars
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .config import ACPConfig
from .session import ACPSession, SessionStore
from .._async_bridge import run_cli_coro

# Configure logging to stderr only (stdout reserved for JSON-RPC)
logger = logging.getLogger(__name__)


def _setup_stderr_logging(debug: bool = False) -> None:
    """Configure logging to stderr only."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    ))
    
    root_logger = logging.getLogger("praisonai.acp")
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.DEBUG if debug else logging.INFO)


_DEFAULT_AGENT_INSTRUCTIONS = (
    "You are a coding assistant inside an editor. Use the provided tools to "
    "inspect and modify files when permitted. Keep all file operations "
    "inside the workspace. Answer every part of the request."
)

_TEST_GUIDANCE = (
    "Tests you write must import and call the project's real code, not a copy "
    "of it; say whether you ran them."
)

_EVIDENCE_GUIDANCE = (
    "Base conclusions on the files, logs and tool output: never invent an "
    "event they do not show, and label anything unproven as an assumption."
)


def _build_agent_instructions(config: ACPConfig) -> str:
    """Compose the default agent instructions for the configured capabilities.

    Disabled capabilities are named explicitly so the model does not present
    unsaved code or unrun tests as if it had saved or executed them when the
    corresponding tools were filtered out by read-only mode.
    """
    parts = [_DEFAULT_AGENT_INSTRUCTIONS, _TEST_GUIDANCE, _EVIDENCE_GUIDANCE]
    if not config.can_write():
        parts.append(
            "File writes are disabled in this session, so you cannot save or "
            "edit files. Label any code you show as not saved."
        )
    if not config.can_execute_shell():
        parts.append(
            "Shell commands are disabled in this session, so you cannot run "
            "tests or commands. Say plainly that tests were not run instead "
            "of presenting a test as ready to pass."
        )
    if config.max_tool_calls:
        parts.append(
            f"You may make at most {config.max_tool_calls} tool calls for each "
            "message, counting every call of a parallel batch. If that is not "
            "enough, say what you could not check."
        )
    return " ".join(parts)


class _Turn:
    """One running prompt."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.allowed: List[Any] = []  # tool calls the user allowed so far
        self.cancelled = False
        self.task: Optional[asyncio.Future] = None

    def cancel(self) -> None:
        self.cancelled = True
        if self.task is not None:
            self.task.cancel()


_current_turn: contextvars.ContextVar = contextvars.ContextVar("acp_turn", default=None)


class _EditorApproval:
    """Ask the user in the editor before a gated tool runs.

    The default console prompt would use stdin and stdout, which carry the
    protocol. Anything but an explicit "allow" denies the call.
    """

    reuse_answers = False  # "Allow" is for one call, so the registry asks each time
    attached_by_default = True  # an ``allow`` rule of the user answers it

    def __init__(self, server: "ACPServer", loop: asyncio.AbstractEventLoop):
        self._server = server
        self._loop = loop

    async def request_approval(self, request: Any) -> Any:
        from praisonaiagents.approval import ApprovalDecision

        turn = _current_turn.get()
        if turn is None:
            return ApprovalDecision(approved=False, reason="No editor session to ask")
        if turn.cancelled:
            return ApprovalDecision(approved=False, reason="The prompt was cancelled")
        arguments = request.arguments or {}
        # Some tools ask again from inside the call the agent just got allowed
        # (no agent name, default arguments filled in). Ask the user only once.
        if request.agent_name is None and any(
            name == request.tool_name
            and all(key in arguments and arguments[key] == given[key] for key in given)
            for name, given in turn.allowed
        ):
            return ApprovalDecision(approved=True, reason="Already allowed in the editor")

        details = json.dumps(arguments, indent=2, default=str, ensure_ascii=False)
        try:
            # A tool may ask from a worker thread; the connection lives on this loop.
            response = await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(
                self._server._client.request_permission(
                    session_id=turn.session_id,
                    tool_call={
                        "toolCallId": request.approval_id,
                        "title": request.tool_name,
                        "status": "pending",
                        "content": [{
                            "type": "content",
                            "content": {"type": "text", "text": details},
                        }],
                    },
                    options=[
                        {"optionId": "allow", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "reject", "name": "Reject", "kind": "reject_once"},
                    ],
                ),
                self._loop,
            ))
        except Exception as e:
            logger.error(f"Could not ask the editor to approve {request.tool_name}: {e}")
            return ApprovalDecision(approved=False, reason="The editor could not be asked")
        if getattr(response.outcome, "outcome", None) == "cancelled":
            self._loop.call_soon_threadsafe(turn.cancel)
        if turn.cancelled or getattr(response.outcome, "option_id", None) != "allow":
            return ApprovalDecision(approved=False, reason="Not allowed in the editor")
        turn.allowed.append((request.tool_name, dict(arguments)))
        return ApprovalDecision(approved=True, reason="Allowed in the editor")


class ACPServer:
    """
    ACP Server that exposes PraisonAI agents to IDE clients.
    
    Implements the Agent Client Protocol (JSON-RPC 2.0 over stdio).
    """
    
    def __init__(
        self,
        config: Optional[ACPConfig] = None,
        agent: Optional[Any] = None,
        agents: Optional[Any] = None,
    ):
        """
        Initialize ACP server.
        
        Args:
            config: ACP configuration
            agent: Optional pre-configured Agent instance
            agents: Optional pre-configured Agents instance
        """
        self.config = config or ACPConfig()
        self._agent = agent
        self._agents = agents
        self._session_store = SessionStore()
        self._sessions: Dict[str, ACPSession] = {}
        self._client = None  # ACP client connection
        self._turns: Dict[str, _Turn] = {}  # running prompt per session
        self._agents_by_session: Dict[str, Any] = {}
        self._tools_by_workspace: Dict[str, List[Any]] = {}
        # --resume and --last hold for the first session that the editor opens.
        self._resume_pending = bool(self.config.resume_session or self.config.resume_last)
        
        _setup_stderr_logging(self.config.debug)
    
    def _get_agent(self, workspace: Optional[Path] = None):
        """The agent or team given to the server, else a new default agent."""
        if self._agent is not None:
            return self._agent
        
        if self._agents is not None:
            return self._agents
        
        workspace = Path(workspace or self.config.workspace).resolve()

        # Create a workspace-scoped default agent.
        try:
            from praisonaiagents import Agent
            from praisonaiagents.llm.model_providers import DEFAULT_MODEL
            tools = self._tools_by_workspace.get(str(workspace))
            if tools is None:
                tools = self._tools_by_workspace[str(workspace)] = self._filter_workspace_tools(
                    self._load_workspace_tools(workspace)
                )
            limits = {}
            if self.config.max_tool_calls is not None:
                from praisonaiagents import ExecutionConfig
                from praisonaiagents.config.loader import apply_config_defaults
                # A given ``execution`` replaces the user's configured one (such as
                # its budget), so change only the limit in that.
                execution = apply_config_defaults("execution", None, ExecutionConfig) or ExecutionConfig()
                execution.max_tool_calls_per_turn = self.config.max_tool_calls
                limits["execution"] = execution
            return Agent(
                name="PraisonAI",
                instructions=_build_agent_instructions(self.config),
                model=self.config.model or DEFAULT_MODEL,
                tools=tools,
                output="minimal",
                approval=True if self.config.approval_mode == "auto" else False,
                **limits,
            )
        except ImportError:
            logger.error("praisonaiagents not installed")
            raise RuntimeError("praisonaiagents package required")

    def _session_to_resume(self, workspace: Path) -> Optional[ACPSession]:
        """The saved session that --resume or --last asks for, once."""
        if not self._resume_pending:
            return None
        self._resume_pending = False
        if self.config.resume_session:
            session = self._session_store.load(self.config.resume_session)
        else:
            # The editor saves a session as soon as it opens, so skip empty ones.
            session = next(
                (s for s in self._session_store.list_sessions(limit=1000)
                 if s.messages and s.workspace == workspace),
                None,
            )
        if session is None:
            logger.warning("No saved session to resume, starting a new one")
            return None
        session.workspace = workspace
        session.update_activity()
        return session

    def _get_session_agent(self, session: ACPSession):
        """The session's own agent, which knows this conversation and no other."""
        if self._agent is not None or self._agents is not None:
            return self._get_agent()
        agent = self._agents_by_session.get(session.session_id)
        if agent is None:
            agent = self._get_agent(session.workspace)
            # A session saved before ``history`` existed has only the texts.
            agent.chat_history = list(session.history) or [
                {"role": m["role"], "content": m["content"]} for m in session.messages
            ]
            self._agents_by_session[session.session_id] = agent
        return agent

    def _load_workspace_tools(self, workspace: Path) -> List[Any]:
        """Load the canonical coding tools bound to an ACP session workspace."""
        from praisonai_code.cli.features.interactive_tools import (
            ToolConfig,
            get_interactive_tools,
        )

        tool_config = ToolConfig(
            workspace=str(workspace),
            # "prompt": the user is asked once, in the editor, and the tools
            # add no refusal of their own after that.
            approval_mode="auto" if self.config.approval_mode == "auto" else "prompt",
        )
        return get_interactive_tools(
            groups=["basic", "acp", "edit", "search", "lsp"],
            config=tool_config,
            workspace=str(workspace),
        )

    def _filter_workspace_tools(self, tools: List[Any]) -> List[Any]:
        """Apply ACPConfig capability gates before tools reach the model."""
        read_tools = {
            "read_file", "list_files", "grep", "glob", "ast_grep_search",
            "lsp_list_symbols", "lsp_find_definition", "lsp_find_references",
            "lsp_get_diagnostics",
        }
        write_tools = {
            "write_file", "edit_file", "apply_patch", "acp_create_file",
            "acp_edit_file", "acp_delete_file",
        }
        shell_tools = {"execute_command", "acp_execute_command"}
        network_tools = {"internet_search", "web_crawl"}

        allowed = set(read_tools)
        if self.config.can_write():
            allowed.update(write_tools)
        if self.config.can_execute_shell():
            allowed.update(shell_tools)
        if self.config.allow_network:
            allowed.update(network_tools)
        return [
            tool for tool in tools
            if getattr(tool, "__name__", "") in allowed
        ]

    @staticmethod
    def _warn_unsupported_mcp_servers(mcp_servers: Optional[List[Any]]) -> None:
        """Editors send their configured MCP servers; say that they are not started."""
        if mcp_servers:
            logger.warning(
                f"Ignoring {len(mcp_servers)} MCP server(s) from the editor: "
                "the PraisonAI ACP server does not support them yet"
            )
    
    def on_connect(self, client) -> None:
        """Called when client connects."""
        self._client = client
        logger.info("Client connected")
    
    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: Optional[Dict[str, Any]] = None,
        client_info: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Handle initialize request.
        
        Negotiate protocol version and exchange capabilities.
        """
        logger.info(f"Initialize: protocol_version={protocol_version}, client_info={client_info}")
        
        # Import here to avoid circular imports and check availability
        try:
            from acp import PROTOCOL_VERSION
        except ImportError:
            PROTOCOL_VERSION = 1
        
        return {
            "protocolVersion": min(protocol_version, PROTOCOL_VERSION),
            "agentCapabilities": {
                "loadSession": True,
                "promptCapabilities": {
                    "image": False,
                    "audio": False,
                    "embeddedContext": True,
                },
                "mcpCapabilities": {
                    "http": False,
                    "sse": False,
                },
                "sessionCapabilities": {
                    "fork": {},
                    "list": {},
                    "resume": {},
                },
            },
            "agentInfo": {
                "name": "praisonai",
                "title": "PraisonAI",
                "version": self._get_version(),
            },
            "authMethods": [],
        }
    
    async def authenticate(self, method_id: str, **kwargs: Any) -> Optional[Dict[str, Any]]:
        """Handle authenticate request (optional)."""
        logger.info(f"Authenticate: method_id={method_id}")
        return {}
    
    async def new_session(
        self,
        cwd: str,
        mcp_servers: Optional[List[Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Create a new conversation session.
        
        Args:
            cwd: Working directory for the session
            mcp_servers: MCP servers from the editor (not supported yet, ignored)
        """
        logger.info(f"New session: cwd={cwd}")

        self._warn_unsupported_mcp_servers(mcp_servers)
        
        workspace = Path(cwd).resolve()
        session = self._session_to_resume(workspace) or ACPSession.create(
            workspace=workspace,
            agent_id=self.config.agent,
        )
        
        self._sessions[session.session_id] = session
        self._session_store.save(session)
        
        logger.info(f"Opened session: {session.session_id}, {len(session.messages)} earlier messages")
        
        mode = "auto" if self.config.approval_mode == "auto" else "manual"
        return {
            "sessionId": session.session_id,
            # Only the mode in effect: set_session_mode does not change approvals.
            "modes": {"currentModeId": mode, "availableModes": [
                m for m in self._get_available_modes() if m["id"] == mode
            ]},
        }
    
    async def load_session(
        self,
        cwd: str,
        mcp_servers: List[Dict[str, Any]],
        session_id: str,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        Load an existing session.
        
        Replays conversation history via session/update notifications.
        """
        logger.info(f"Load session: session_id={session_id}")

        self._warn_unsupported_mcp_servers(mcp_servers)
        
        # Try to load from store
        session = self._session_store.load(session_id)
        if session is None:
            logger.warning(f"Session not found: {session_id}")
            return None
        
        # Update workspace
        session.workspace = Path(cwd).resolve()
        session.update_activity()
        
        self._sessions[session_id] = session
        self._agents_by_session.pop(session_id, None)  # rebuilt from the loaded history
        
        # Replay conversation history
        await self._replay_session_history(session)
        
        return {}
    
    async def list_sessions(
        self,
        cursor: Optional[str] = None,
        cwd: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """List available sessions."""
        sessions = self._session_store.list_sessions()
        
        # Filter by cwd if provided
        if cwd:
            cwd_path = Path(cwd).resolve()
            sessions = [s for s in sessions if s.workspace == cwd_path]
        
        return {
            "sessions": [
                {
                    "sessionId": s.session_id,
                    "createdAt": s.created_at,
                    "lastActivity": s.last_activity,
                }
                for s in sessions
            ],
        }
    
    async def set_session_mode(
        self,
        mode_id: str,
        session_id: str,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        """Set the operating mode for a session."""
        logger.info(f"Set session mode: session_id={session_id}, mode_id={mode_id}")
        
        session = self._sessions.get(session_id)
        if session:
            session.mode = mode_id
            self._session_store.save(session)
        
        return {}
    
    async def set_session_model(
        self,
        model_id: str,
        session_id: str,
        **kwargs: Any,
    ) -> Optional[Dict[str, Any]]:
        """Set the LLM model for a session."""
        logger.info(f"Set session model: session_id={session_id}, model_id={model_id}")
        
        session = self._sessions.get(session_id)
        if session:
            session.model = model_id
            self._session_store.save(session)
        
        return {}
    
    async def prompt(
        self,
        prompt: List[Dict[str, Any]],
        session_id: str,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Handle user prompt.
        
        This is the main interaction method where the user sends a message
        and the agent processes it.
        """
        logger.info(f"Prompt: session_id={session_id}")
        
        session = self._sessions.get(session_id)
        if session is None:
            logger.error(f"Session not found: {session_id}")
            return {"stopReason": "refusal"}
        
        # Extract text from prompt blocks
        user_message = self._extract_prompt_text(prompt)
        turn = self._turns[session_id] = _Turn(session_id)
        _current_turn.set(turn)
        
        try:
            # Get agent response
            agent = self._get_session_agent(session)
            session.add_message("user", user_message)
            
            # Send thinking update
            await self._send_update(session_id, "agent_thought_chunk", "Processing your request...")
            
            # Generate response
            if turn.cancelled:
                return {"stopReason": "cancelled"}
            turn.task = asyncio.ensure_future(
                self._generate_response(agent, user_message, session)
            )
            response = await turn.task
            if turn.cancelled:
                return {"stopReason": "cancelled"}
            
            # Send response as agent message chunks
            await self._send_update(session_id, "agent_message_chunk", response)
            
            # Save session
            session.add_message("assistant", response)
            if session_id in self._agents_by_session:
                session.history = list(agent.chat_history)  # with the tool calls and results
            self._session_store.save(session)
            
            return {"stopReason": "end_turn"}
            
        except asyncio.CancelledError:
            return {"stopReason": "cancelled"}
        except Exception as e:
            logger.exception(f"Error processing prompt: {e}")
            await self._send_update(session_id, "agent_message_chunk", f"Error: {str(e)}")
            return {"stopReason": "refusal"}
        finally:
            if self._turns.get(session_id) is turn:
                del self._turns[session_id]
    
    async def fork_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Fork an existing session."""
        logger.info(f"Fork session: session_id={session_id}")

        self._warn_unsupported_mcp_servers(mcp_servers)
        
        original = self._sessions.get(session_id)
        if original is None:
            original = self._session_store.load(session_id)
        
        if original is None:
            # Create new session if original not found
            return await self.new_session(cwd)
        
        # Create forked session
        forked = ACPSession.create(
            workspace=Path(cwd).resolve(),
            agent_id=original.agent_id,
        )
        forked.messages = original.messages.copy()
        forked.history = original.history.copy()
        
        self._sessions[forked.session_id] = forked
        self._session_store.save(forked)
        
        return {"sessionId": forked.session_id}
    
    async def resume_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Resume an existing session."""
        return await self.load_session(cwd, mcp_servers or [], session_id)
    
    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        """Stop the running prompt; without one there is nothing to cancel."""
        logger.info(f"Cancel: session_id={session_id}")
        turn = self._turns.get(session_id)
        if turn is not None:
            turn.cancel()
    
    async def ext_method(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Handle extension method calls."""
        logger.info(f"Extension method: {method}")
        return {"error": f"Unknown extension method: {method}"}
    
    async def ext_notification(self, method: str, params: Dict[str, Any]) -> None:
        """Handle extension notifications."""
        logger.info(f"Extension notification: {method}")
    
    # Helper methods
    
    def _get_version(self) -> str:
        """Get PraisonAI version."""
        try:
            from praisonai.version import __version__
            return __version__
        except ImportError:
            return "0.0.0"
    
    def _get_available_modes(self) -> List[Dict[str, Any]]:
        """Get available operating modes."""
        return [
            {
                "id": "manual",
                "name": "Manual",
                "description": "Requires approval for all actions",
            },
            {
                "id": "auto",
                "name": "Auto",
                "description": "Auto-approve within workspace",
            },
        ]
    
    def _extract_prompt_text(self, prompt: List[Any]) -> str:
        """Extract text content from prompt blocks (ACP SDK models or dicts)."""
        texts = []
        for block in prompt:
            if not isinstance(block, dict):
                block = block.model_dump(mode="json", by_alias=True)
            block_type = block.get("type", "")
            if block_type == "text":
                texts.append(block.get("text", ""))
            elif block_type == "resource":
                resource = block.get("resource", {})
                if "text" in resource:
                    texts.append(f"[File: {resource.get('uri', 'unknown')}]\n{resource['text']}")
            elif block_type == "resource_link":
                texts.append(f"[File: {block.get('uri', 'unknown')}]")
        return "\n".join(texts)
    
    async def _generate_response(
        self,
        agent: Any,
        message: str,
        session: ACPSession,
    ) -> str:
        """Generate agent response."""
        try:
            # Try async chat first
            if hasattr(agent, "achat"):
                response = await agent.achat(message)
            elif hasattr(agent, "chat"):
                # Run sync chat off the event loop. ``asyncio.to_thread`` is the
                # documented modern primitive (``get_event_loop()`` is deprecated
                # inside a running coroutine since Python 3.10).
                response = await asyncio.to_thread(agent.chat, message)
            else:
                response = "Agent does not support chat interface"
            
            return str(response) if response else ""
        except Exception as e:
            logger.exception(f"Error generating response: {e}")
            return f"Error generating response: {str(e)}"
    
    async def _send_update(self, session_id: str, kind: str, text: str) -> None:
        """Send a text chunk to the client; log it when it cannot be sent."""
        try:
            # Plain data: the SDK validates it, and its helper functions and
            # class names differ between versions.
            await self._client.session_update(session_id=session_id, update={
                "sessionUpdate": kind,
                "content": {"type": "text", "text": text},
            })
        except Exception as e:
            logger.error(f"Could not send {kind} to the client: {e}")

    async def _replay_session_history(self, session: ACPSession) -> None:
        """Replay session history to client."""
        kinds = {"user": "user_message_chunk", "assistant": "agent_message_chunk"}
        for msg in session.messages:
            kind = kinds.get(msg.get("role", ""))
            if kind:
                await self._send_update(session.session_id, kind, str(msg.get("content", "")))


async def _run_server(config: ACPConfig) -> None:
    """Run the ACP server."""
    try:
        from acp import Agent as ACPAgent, run_agent
    except ImportError:
        logger.error(
            "agent-client-protocol package not installed.\n"
            "Install with: pip install praisonai[acp]\n"
            "Or: pip install agent-client-protocol"
        )
        sys.exit(1)
    
    from praisonaiagents.approval import AutoApproveBackend, get_approval_registry

    server = ACPServer(config=config)
    
    # Process-wide, because some tools check the registry again without naming
    # their agent and would otherwise prompt on stdin and stdout.
    get_approval_registry().set_backend(
        AutoApproveBackend() if config.approval_mode == "auto"
        else _EditorApproval(server, asyncio.get_running_loop())
    )

    # Create ACP-compatible agent wrapper
    class PraisonACPAgent(ACPAgent):
        def on_connect(self, conn):
            server.on_connect(conn)
        
        async def initialize(self, protocol_version, client_capabilities=None, client_info=None, **kwargs):
            return await server.initialize(protocol_version, client_capabilities, client_info, **kwargs)
        
        async def authenticate(self, method_id, **kwargs):
            return await server.authenticate(method_id, **kwargs)
        
        async def new_session(self, cwd, mcp_servers=None, **kwargs):
            return await server.new_session(cwd, mcp_servers, **kwargs)
        
        async def load_session(self, cwd, mcp_servers, session_id, **kwargs):
            return await server.load_session(cwd, mcp_servers, session_id, **kwargs)
        
        async def list_sessions(self, cursor=None, cwd=None, **kwargs):
            return await server.list_sessions(cursor, cwd, **kwargs)
        
        async def set_session_mode(self, mode_id, session_id, **kwargs):
            return await server.set_session_mode(mode_id, session_id, **kwargs)
        
        async def set_session_model(self, model_id, session_id, **kwargs):
            return await server.set_session_model(model_id, session_id, **kwargs)
        
        async def prompt(self, prompt, session_id, **kwargs):
            return await server.prompt(prompt, session_id, **kwargs)
        
        async def fork_session(self, cwd, session_id, mcp_servers=None, **kwargs):
            return await server.fork_session(cwd, session_id, mcp_servers, **kwargs)
        
        async def resume_session(self, cwd, session_id, mcp_servers=None, **kwargs):
            return await server.resume_session(cwd, session_id, mcp_servers, **kwargs)
        
        async def cancel(self, session_id, **kwargs):
            return await server.cancel(session_id, **kwargs)
        
        async def ext_method(self, method, params):
            return await server.ext_method(method, params)
        
        async def ext_notification(self, method, params):
            return await server.ext_notification(method, params)
    
    logger.info("Starting PraisonAI ACP server...")
    await run_agent(PraisonACPAgent(), use_unstable_protocol=True)


def serve(
    workspace: Union[str, Path] = ".",
    agent: str = "default",
    model: Optional[str] = None,
    resume: Optional[str] = None,
    resume_last: bool = False,
    debug: bool = False,
    read_only: bool = True,
    allow_write: bool = False,
    allow_shell: bool = False,
    approval_mode: str = "manual",
    allow_network: bool = False,
    max_tool_calls: Optional[int] = None,
    **kwargs: Any,
) -> None:
    """
    Start the ACP server.
    
    This is the main entry point for running PraisonAI as an ACP agent.
    
    Args:
        workspace: Working directory for the session
        agent: Agent name or configuration
        model: LLM model to use
        resume: Session ID to resume in the first session the editor opens
        resume_last: Resume the last session of the editor's folder instead
        debug: Enable debug logging
        read_only: Read-only mode (default True)
        allow_write: Allow file writes
        allow_shell: Allow shell commands
        approval_mode: Approval mode (manual, auto, scoped)
        allow_network: Allow network requests (search/crawl tools)
        max_tool_calls: Tool calls the default agent may make per prompt (default 10)
    """
    config = ACPConfig(
        workspace=Path(workspace).resolve(),
        agent=agent,
        model=model,
        resume_session=resume,
        resume_last=resume_last,
        debug=debug,
        read_only=read_only,
        allow_write=allow_write,
        allow_shell=allow_shell,
        allow_network=allow_network,
        approval_mode=approval_mode,
        max_tool_calls=max_tool_calls,
    )
    
    # Route through the shared AsyncBridge so per-loop connection pools survive
    # across calls, any embedder-installed scoped_bridge() is honoured, and a
    # fresh event loop is NOT torn down on every invocation (which breaks
    # per-loop cached async clients with "Event loop is closed").
    run_cli_coro(_run_server(config))
