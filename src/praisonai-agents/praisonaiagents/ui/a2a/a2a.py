"""
A2A - Main A2A Interface Class

Exposes PraisonAI Agents via the A2A (Agent2Agent) protocol.
"""

import asyncio
from praisonaiagents._logging import get_logger
from typing import Dict, List, Optional, TYPE_CHECKING

from praisonaiagents.ui._access import access_check, cors_headers
from praisonaiagents.ui._conversations import Conversations
from praisonaiagents.ui.a2a import wire
from praisonaiagents.ui.a2a.types import AgentCard
from praisonaiagents.ui.a2a.agent_card import generate_agent_card
from praisonaiagents.ui.a2a.task_store import TaskStore, TERMINAL_STATES

if TYPE_CHECKING:
    from praisonaiagents import Agent, AgentTeam
    from fastapi import APIRouter

logger = get_logger(__name__)

class A2A:
    """
    A2A Interface for PraisonAI Agents.
    
    Exposes a PraisonAI Agent or Agents workflow via the A2A protocol,
    enabling agent-to-agent communication with other A2A-compatible systems.
    
    Usage:
        from praisonaiagents import Agent
        from praisonaiagents.ui.a2a import A2A
        from fastapi import FastAPI
        
        agent = Agent(name="Assistant", role="Helper", goal="Help users")
        a2a = A2A(agent=agent, url="http://localhost:8000/a2a")
        
        app = FastAPI()
        app.include_router(a2a.get_router())
        
        # Agent Card at: GET /.well-known/agent-card.json
        # A2A endpoint at: POST /a2a
    
    Each ``contextId`` is a conversation with a history of its own. The server
    names a new one when a message has none; send it again to go on. Whoever
    knows a contextId can continue it, so let the server name it.
    
    Args:
        agent: Single PraisonAI Agent instance
        agents: Agents instance for multi-agent workflows
        name: Name for the A2A endpoint (defaults to agent name)
        description: Description of the agent
        url: URL where the A2A endpoint is hosted
        version: Version string for the agent
        prefix: URL prefix for the router
        tags: OpenAPI tags for the router
        auth_token: Optional bearer token for authentication on POST /a2a.
                    When set, requests must include Authorization: Bearer <token>.
                    Discovery (/.well-known/agent-card.json) remains public per spec.
        allowed_origins: Origins of web pages that may call POST /a2a without a
                    token, besides pages of this machine and of the server itself.
    """
    
    def __init__(
        self,
        agent: Optional["Agent"] = None,
        agents: Optional["Agents"] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        url: str = "http://localhost:8000/a2a",
        version: str = "1.0.0",
        prefix: str = "",
        tags: Optional[List[str]] = None,
        auth_token: Optional[str] = None,
        extended_agent_card_callback: Optional[callable] = None,
        allowed_origins: Optional[List[str]] = None,
    ):
        if agent is None and agents is None:
            raise ValueError("A2A requires an agent or agents instance")
        
        self.agent = agent
        self.agents = agents
        self.url = url
        self.version = version
        self.prefix = prefix
        self.tags = tags or ["A2A"]
        self.auth_token = auth_token
        self.allowed_origins = allowed_origins
        self.extended_agent_card_callback = extended_agent_card_callback
        
        # Set name from agent if not provided
        if name:
            self.name = name
        elif agent and hasattr(agent, 'name'):
            self.name = agent.name
        elif agents and hasattr(agents, 'name'):
            self.name = agents.name
        else:
            self.name = "PraisonAI Agent"
        
        # Set description
        if description:
            self.description = description
        elif agent and hasattr(agent, 'role'):
            self.description = agent.role
        else:
            self.description = "PraisonAI Agent via A2A"
        
        # Initialize task store
        self.task_store = TaskStore()
        self._conversations = Conversations(self)
        # Strong refs to background tasks so they aren't GC'd and can be cancelled
        self._running: Dict[str, asyncio.Task] = {}
        
        # Router cache
        self._router: Optional["APIRouter"] = None
        self._agent_card: Optional[AgentCard] = None
        self._extended_agent_card: Optional[AgentCard] = None
    
    def get_agent_card(self) -> AgentCard:
        """
        Get the Agent Card for this A2A instance.
        
        Returns:
            AgentCard object for A2A discovery
        """
        if self._agent_card is None:
            self._agent_card = generate_agent_card(
                agent=self.agent,
                url=self.url,
                version=self.version,
                streaming=True,
                auth_token=self.auth_token,
            )
        return self._agent_card
    
    def serve(self, host: str = "127.0.0.1", port: int = 8000):
        """
        Start a standalone A2A server.
        
        Convenience method that creates a FastAPI app, mounts the A2A
        router, and runs it with uvicorn. For production use,
        create your own FastAPI app and use get_router().
        
        Args:
            host: Host to bind to (default: 127.0.0.1). A non-loopback host
                without ``auth_token`` uses ``PRAISONAI_LAUNCH_AUTH_TOKEN`` or
                a generated token that is printed once, like ``Agent.launch()``.
                On a loopback host without a token the server answers requests
                that name this machine only (``Host`` and any ``Origin``).
            port: Port to bind to (default: 8000)
        """
        import uvicorn
        from fastapi import FastAPI

        from praisonaiagents.agent.launch_security import launch_auth_token, require_bind_token
        from praisonaiagents.permissions.user_rules import let_user_rules_approve

        let_user_rules_approve(False)  # others call this agent
        token = require_bind_token(
            host, self.auth_token or launch_auth_token(), server="A2A.serve()",
            hint="Pass A2A(auth_token=...)", generate_into="PRAISONAI_LAUNCH_AUTH_TOKEN",
        )
        if token != self.auth_token:
            self.auth_token = token
            self._router = None
            self._agent_card = None
        
        app = FastAPI(title=self.name, version=self.version)
        app.include_router(self.get_router())
        if not token:
            from praisonaiagents.agent.origin_guard import guard_loopback_requests

            app = guard_loopback_requests(app, host)
        uvicorn.run(app, host=host, port=port)
    
    def get_router(self) -> "APIRouter":
        """
        Get the FastAPI router for this A2A instance.
        
        Returns:
            FastAPI APIRouter with A2A endpoints
        """
        if self._router is None:
            self._router = self._create_router()
        return self._router
    
    def _create_router(self) -> "APIRouter":
        """Create FastAPI router with A2A endpoints."""
        from fastapi import APIRouter, Depends, Request, Response
        from fastapi.responses import JSONResponse
        
        router = APIRouter(prefix=self.prefix, tags=self.tags)
        
        # Agent Card endpoint (well-known URI; agent.json is the name before 0.3)
        @router.get("/.well-known/agent-card.json")
        @router.get("/.well-known/agent.json")
        async def get_agent_card():
            """Return the Agent Card for discovery."""
            card = self.get_agent_card()
            return JSONResponse(content=wire.card_to_wire(card))
        
        # Status endpoint
        @router.get("/status")
        async def get_status():
            """Return server status."""
            return {
                "status": "ok",
                "name": self.name,
                "version": self.version,
            }
        
        # JSON-RPC 2.0 endpoint for A2A protocol
        # Only this endpoint checks its caller, not the discovery endpoints
        check = access_check("A2A", self.auth_token or None, self.allowed_origins)
        def cors(request: Request) -> dict:
            origin, host = request.headers.get("origin"), request.headers.get("host")
            return cors_headers(origin, host, self.allowed_origins)

        @router.options("/a2a")
        async def preflight(request: Request):
            """Tell a browser whether its page may call POST /a2a."""
            return Response(status_code=204, headers=cors(request))

        async def answer_request(request: Request):
            """
            Handle A2A JSON-RPC 2.0 requests.
            
            The A2A 1.0 names (SendMessage, GetTask, ...) are answered in the
            1.0 format, the earlier names below as before:
            - message/send: Send a message and get a response
            - message/stream: Send a message and stream the response
            - tasks/get: Get task status and history
            - tasks/cancel: Cancel a running task
            - tasks/resubscribe: Follow a running task again
            """
            try:
                body = await request.json()
            except Exception:
                return _jsonrpc_error(None, -32700, "Parse error: invalid JSON")
            
            # Validate JSON-RPC format
            if not isinstance(body, dict):
                return _jsonrpc_error(None, -32600, "Invalid Request: a single object is expected")
            if body.get("jsonrpc") != "2.0":
                return _jsonrpc_error(
                    body.get("id"), -32600, "Invalid Request: jsonrpc must be '2.0'"
                )
            
            request_id = body.get("id")
            method = body.get("method")
            params = body.get("params") or {}
            if not isinstance(method, str):
                return _jsonrpc_error(request_id, -32600, "Invalid Request: 'method' must be a string")
            if not isinstance(params, dict):
                return _jsonrpc_error(request_id, -32602, "Invalid params: an object is expected")
            version = request.headers.get("A2A-Version") or request.query_params.get("A2A-Version")
            if not wire.is_supported_version(version):
                return _jsonrpc_error(
                    request_id, wire.VERSION_NOT_SUPPORTED, f"A2A version not supported: {version}"
                )
            v1 = method in wire.METHODS
            method = wire.METHODS.get(method, method)
            problem = wire.params_problem(params) if v1 else None  # before the agent runs
            if problem:
                return _jsonrpc_error(request_id, -32602, f"Invalid params: {problem}")
            
            # Route to handler
            if method == "message/send":
                return await self._handle_message_send(request_id, params, v1)
            elif method == "message/stream":
                return await self._handle_message_stream(request_id, params, v1)
            elif method == "tasks/get":
                return self._handle_tasks_get(request_id, params, v1)
            elif method == "tasks/resubscribe":
                return self._handle_tasks_resubscribe(request_id, params, v1)
            elif method == "tasks/cancel":
                return self._handle_tasks_cancel(request_id, params, v1)
            elif method == "tasks/list":
                return self._handle_tasks_list(request_id, params, v1)
            elif method == "agent/getExtendedCard":
                return self._handle_get_extended_card(request_id, params)
            elif method in (
                "tasks/pushNotificationConfig/set",
                "tasks/pushNotificationConfig/get",
                "tasks/pushNotificationConfig/list",
                "tasks/pushNotificationConfig/delete",
            ):
                return self._handle_push_notification(request_id, method, params)
            else:
                return _jsonrpc_error(
                    request_id, -32601, f"Method not found: {method}"
                )

        @router.post("/a2a", dependencies=[Depends(check)])
        async def handle_jsonrpc(request: Request):
            response = await answer_request(request)
            response.headers.update(cors(request))  # an allowed page may read the answer
            return response

        return router
    
    def _answer(self, context_id: str, user_input: str, task_id: str):
        """Run the agent or team on ``context_id``'s own history. Returns the reply and that history."""
        from praisonaiagents.ui.a2a.conversion import chat_in_turn

        def wanted():
            return self.task_store._is_working(task_id)

        entity = self._conversations.get(context_id)
        if self.agent:
            return chat_in_turn(entity, user_input, wanted=wanted)
        return entity.start(user_input, wanted=wanted), None

    async def _handle_message_send(self, request_id, params: dict, v1: bool = False):
        """Handle message/send — create task, run agent, return result."""
        from fastapi.responses import JSONResponse
        from praisonaiagents.ui.a2a.types import (
            Message, TextPart, TaskState,
        )
        from praisonaiagents.ui.a2a.conversion import (
            extract_user_input,
            praisonai_to_a2a_message,
            create_response_artifact,
        )
        
        # Validate params
        msg_data = params.get("message")
        if not msg_data:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'message' required")
        
        # Parse the incoming message
        try:
            message = _parse_message(msg_data)
        except Exception as e:
            return _jsonrpc_error(request_id, getattr(e, "code", -32602), f"Invalid params: {e}")
        refusal = self._refuse_known_task(request_id, message) if v1 else None
        if refusal is not None:
            return refusal
        
        user_input = extract_user_input([message])
        if not user_input.strip():
            return _jsonrpc_error(request_id, -32602, "Invalid params: the message is empty")

        # Validate configuration before creating a task
        config = params.get("configuration")
        if config is None:
            config = {}
        elif not isinstance(config, dict):
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'configuration' must be an object")

        for field_name in ("return_immediately", "returnImmediately", "blocking"):
            val = config.get(field_name)
            if val is not None and not isinstance(val, bool):
                return _jsonrpc_error(
                    request_id, -32602, f"Invalid params: '{field_name}' must be true or false"
                )

        return_immediately = config.get("return_immediately")
        if return_immediately is None:
            return_immediately = config.get("returnImmediately", False)
        blocking = config.get("blocking")
        non_blocking = return_immediately is True or blocking is False

        # Create task in store
        task = self.task_store.create_task(message)
        
        if non_blocking:
            # Return task immediately in SUBMITTED state and process in background
            async def _background_process(task_id, user_input_text):
                try:
                    self.task_store.update_status(task_id, TaskState.WORKING)
                    response, history = await asyncio.to_thread(self._answer, task.context_id, user_input_text, task_id)
                    response_msg = praisonai_to_a2a_message(str(response), task_id=task_id)
                    artifact = create_response_artifact(str(response), chat_history=history)
                    self.task_store.add_to_history(task_id, response_msg)
                    self.task_store.add_artifact(task_id, artifact)
                    self.task_store.update_status(task_id, TaskState.COMPLETED)
                except asyncio.CancelledError:
                    self.task_store.update_status(task_id, TaskState.CANCELLED)
                    raise
                except Exception as e:
                    logger.error(f"Background agent error: {e}")
                    self.task_store.update_status(task_id, TaskState.FAILED)
            
            bg = asyncio.create_task(_background_process(task.id, user_input))
            self._running[task.id] = bg
            bg.add_done_callback(lambda _t, tid=task.id: self._running.pop(tid, None))
            
            return JSONResponse(content={
                "jsonrpc": "2.0",
                "id": request_id,
                "result": _sent_task(task, config, v1),
            })
        
        # Update to working
        self.task_store.update_status(task.id, TaskState.WORKING)
        # Keep the task while we wait on the agent: a cancel can make it
        # terminal (and evictable) before we build the response.
        self.task_store._pinned.add(task.id)
        
        try:
            # Run agent or agents (offload sync call to thread pool)
            response, history = await asyncio.to_thread(self._answer, task.context_id, user_input, task.id)
            
            # Create response message and artifact
            response_msg = praisonai_to_a2a_message(
                str(response), task_id=task.id
            )
            artifact = create_response_artifact(str(response), chat_history=history)
            
            # Update task store
            self.task_store.add_to_history(task.id, response_msg)
            self.task_store.add_artifact(task.id, artifact)
            updated_task = self.task_store.update_status(task.id, TaskState.COMPLETED)
            
        except Exception as e:
            logger.error(f"Agent error in message/send: {e}")
            updated_task = self.task_store.update_status(task.id, TaskState.FAILED)
        finally:
            self.task_store._pinned.discard(task.id)
        
        # Return JSON-RPC response
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": _sent_task(updated_task, config, v1),
        })
    
    async def _handle_message_stream(self, request_id, params: dict, v1: bool = False):
        """Handle message/stream — create task, stream agent response as SSE."""
        from fastapi.responses import StreamingResponse
        from praisonaiagents.ui.a2a.types import TaskState
        from praisonaiagents.ui.a2a.streaming import stream_agent_response
        from praisonaiagents.ui.a2a.conversion import extract_user_input
        
        # Validate params
        msg_data = params.get("message")
        if not msg_data:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'message' required")
        
        # Parse the incoming message
        try:
            message = _parse_message(msg_data)
        except Exception as e:
            return _jsonrpc_error(request_id, getattr(e, "code", -32602), f"Invalid params: {e}")
        refusal = self._refuse_known_task(request_id, message) if v1 else None
        if refusal is not None:
            return refusal
        
        user_input = extract_user_input([message])
        if not user_input.strip():
            return _jsonrpc_error(request_id, -32602, "Invalid params: the message is empty")

        # Create task in store
        task = self.task_store.create_task(message)
        
        # The agent or team, with the history of this conversation only
        stream_entity = await asyncio.to_thread(self._conversations.get, task.context_id)
        
        config = params.get("configuration") or {}
        # Stream the response using existing streaming helper
        return StreamingResponse(
            stream_agent_response(
                agent=stream_entity,
                user_input=user_input,
                task_id=task.id,
                context_id=task.context_id,
                task_store=self.task_store,
                running=self._running,
                encoder=wire.A2AWireEncoder(request_id, config.get("historyLength")) if v1 else None,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    
    def _handle_tasks_resubscribe(self, request_id, params: dict, v1: bool = False):
        """Handle tasks/resubscribe — stream a running task from its present state."""
        from fastapi.responses import StreamingResponse
        from praisonaiagents.ui.a2a.streaming import subscribe_task
        from praisonaiagents.ui.a2a.task_store import TERMINAL_STATES

        task_id = params.get("id")
        if not task_id:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'id' required")
        task = self.task_store.get_task(task_id)
        if not task:
            return _jsonrpc_error(request_id, wire.TASK_NOT_FOUND, f"Task not found: {task_id}")
        if task.status.state in TERMINAL_STATES:
            return _jsonrpc_error(request_id, wire.UNSUPPORTED_OPERATION, f"Task has ended: {task_id}")
        return StreamingResponse(
            subscribe_task(task_id, self.task_store,
                           wire.A2AWireEncoder(request_id) if v1 else None),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    def _handle_tasks_get(self, request_id, params: dict, v1: bool = False):
        """Handle tasks/get — return existing task."""
        from fastapi.responses import JSONResponse
        
        task_id = params.get("id")
        if not task_id:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'id' required")
        
        task = self.task_store.get_task(task_id)
        if not task:
            return _jsonrpc_error(request_id, wire.TASK_NOT_FOUND, f"Task not found: {task_id}")
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": wire.task_to_wire(task, params.get("historyLength")) if v1
            else task.model_dump(by_alias=True, exclude_none=True),
        })
    
    def _handle_tasks_cancel(self, request_id, params: dict, v1: bool = False):
        """Handle tasks/cancel — cancel existing task."""
        from fastapi.responses import JSONResponse
        
        task_id = params.get("id")
        if not task_id:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'id' required")
        
        existing = self.task_store.get_task(task_id)
        if not existing:
            return _jsonrpc_error(request_id, wire.TASK_NOT_FOUND, f"Task not found: {task_id}")
        if existing.status.state in TERMINAL_STATES:
            return _jsonrpc_error(
                request_id, -32002,
                f"Task not cancelable: already {existing.status.state.value}",
            )
        
        task = self.task_store.cancel_task(task_id)
        running = self._running.get(task_id)
        if running:
            running.cancel()
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": wire.task_to_wire(task) if v1
            else task.model_dump(by_alias=True, exclude_none=True),
        })
    
    def _refuse_known_task(self, request_id, message):
        """A message may name an existing task only; ours take one message each."""
        if not message.task_id:
            return None
        if self.task_store.get_task(message.task_id) is None:
            return _jsonrpc_error(request_id, wire.TASK_NOT_FOUND, f"Task not found: {message.task_id}")
        return _jsonrpc_error(
            request_id, wire.UNSUPPORTED_OPERATION,
            "A task takes one message. Send the next one with its contextId and without taskId",
        )
    
    def _handle_tasks_list(self, request_id, params: dict, v1: bool = False):
        """Handle tasks/list — the tasks of a context, or with a token those of all contexts."""
        from fastapi.responses import JSONResponse
        
        context_id = params.get("contextId") or params.get("context_id")
        if not context_id and not self.auth_token:
            return _jsonrpc_error(
                request_id, -32602,
                "Invalid params: 'contextId' required, a server without auth_token cannot tell its callers apart",
            )
        tasks = self.task_store.list_tasks(context_id=context_id)
        if v1:
            try:
                result = wire.list_tasks_to_wire(tasks, params)
            except (AttributeError, TypeError, ValueError) as e:
                return _jsonrpc_error(request_id, -32602, f"Invalid params: {e}")
            return JSONResponse(content={"jsonrpc": "2.0", "id": request_id, "result": result})
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": [t.model_dump(by_alias=True, exclude_none=True) for t in tasks],
        })
    
    def _handle_get_extended_card(self, request_id, params: dict):
        """Handle agent/getExtendedCard — return extended agent card (requires auth)."""
        from fastapi.responses import JSONResponse
        
        if self._extended_agent_card is None:
            base_card = self.get_agent_card()
            if self.extended_agent_card_callback:
                self._extended_agent_card = self.extended_agent_card_callback(base_card)
            else:
                self._extended_agent_card = base_card
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": wire.card_to_wire(self._extended_agent_card),
        })
    
    def _handle_push_notification(self, request_id, method: str, params: dict):
        """Handle push notification config methods — extensible hook.
        
        Returns -32003 (push notifications not supported) unless push_notifications capability
        is advertised. External providers can subclass A2A and override this
        to implement full push notification support.
        """
        card = self.get_agent_card()
        if not card.capabilities.push_notifications:
            return _jsonrpc_error(
                request_id, wire.PUSH_NOT_SUPPORTED,
                f"Push notifications not supported: {method}"
            )
        
        return _jsonrpc_error(
            request_id, -32601,
            f"Push notification method not implemented: {method}. "
            "Subclass A2A and override _handle_push_notification to provide support."
        )

# =============================================================================
# Helpers (module-level, no class dependency)
# =============================================================================

def _jsonrpc_error(request_id, code: int, message: str):
    """Create a JSON-RPC 2.0 error response."""
    from fastapi.responses import JSONResponse
    
    return JSONResponse(content={
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    })

def _sent_task(task, config: dict, v1: bool) -> dict:
    """The result of a sent message: a SendMessageResponse in 1.0, the bare task before."""
    if v1:
        return {"task": wire.task_to_wire(task, config.get("historyLength"))}
    return task.model_dump(by_alias=True, exclude_none=True)

class _ContentTypeNotSupported(ValueError):
    code = wire.CONTENT_TYPE_NOT_SUPPORTED

def _parse_message(msg_data: dict):
    """Parse a raw dict into an A2A Message object.
    
    Supports all A2A v1 Part types:
    - text: TextPart
    - url/fileWithUri: FilePart (file reference)
    - data: DataPart (structured JSON)
    """
    from praisonaiagents.ui.a2a.types import (
        Message, TextPart, FilePart, DataPart, Role,
    )
    
    if msg_data.get("role", "user") not in ("user", "ROLE_USER"):
        raise ValueError("the message must come from the user")

    parts = []
    for part_data in msg_data.get("parts", []):
        if "text" in part_data:
            parts.append(TextPart(
                text=part_data["text"],
                metadata=part_data.get("metadata"),
            ))
        elif "url" in part_data or "fileWithUri" in part_data:
            uri = part_data.get("url") or part_data.get("fileWithUri")
            parts.append(FilePart(
                file_uri=uri,
                media_type=part_data.get("mediaType") or part_data.get("media_type"),
                name=part_data.get("filename") or part_data.get("name"),
                metadata=part_data.get("metadata"),
            ))
        elif "data" in part_data:
            parts.append(DataPart(
                data=part_data["data"],
                metadata=part_data.get("metadata"),
            ))
        elif "raw" in part_data:
            raise _ContentTypeNotSupported("inline file content ('raw') is not supported, send a 'url'")
    
    if not parts:
        raise ValueError("Message must contain at least one part")
    
    return Message(
        message_id=msg_data.get("messageId", "msg-auto"),
        role=wire.role_from_wire(msg_data.get("role", "user")),
        parts=parts,
        context_id=msg_data.get("contextId"),
        task_id=msg_data.get("taskId"),
    )
