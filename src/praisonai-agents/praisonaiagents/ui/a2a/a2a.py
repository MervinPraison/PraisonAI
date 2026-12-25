"""
A2A - Main A2A Interface Class

Exposes PraisonAI Agents via the A2A (Agent2Agent) protocol.
"""

import asyncio
from praisonaiagents._logging import get_logger
from typing import Dict, List, Optional, TYPE_CHECKING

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
        
        # Agent Card at: GET /.well-known/agent.json
        # A2A endpoint at: POST /a2a
    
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
                    Discovery (/.well-known/agent.json) remains public per spec.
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
        from fastapi import APIRouter, Header, HTTPException, Request
        from fastapi.responses import JSONResponse, StreamingResponse
        
        router = APIRouter(prefix=self.prefix, tags=self.tags)
        
        # Auth dependency — only applied to POST /a2a, not discovery endpoints
        async def _verify_auth(authorization: Optional[str] = Header(None)):
            """Verify bearer token if auth_token is configured."""
            if self.auth_token is None:
                return  # No auth configured — open access
            if authorization is None:
                raise HTTPException(status_code=401, detail="Authorization required")
            from praisonaiagents.agent.launch_security import token_matches

            parts = authorization.split(" ", 1)
            if len(parts) != 2 or parts[0].lower() != "bearer" or not token_matches(parts[1], self.auth_token):
                raise HTTPException(status_code=401, detail="Invalid token")
        
        # Agent Card endpoint (well-known URI)
        @router.get("/.well-known/agent.json")
        async def get_agent_card():
            """Return the Agent Card for discovery."""
            card = self.get_agent_card()
            return JSONResponse(content=card.model_dump(by_alias=True, exclude_none=True))
        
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
        # JSON-RPC endpoint — auth-protected when auth_token is set
        from fastapi import Depends
        _a2a_deps = [Depends(_verify_auth)] if self.auth_token else []
        @router.post("/a2a", dependencies=_a2a_deps)
        async def handle_jsonrpc(request: Request):
            """
            Handle A2A JSON-RPC 2.0 requests.
            
            Supported methods:
            - message/send: Send a message and get a response
            - message/stream: Send a message and stream the response
            - tasks/get: Get task status and history
            - tasks/cancel: Cancel a running task
            """
            try:
                body = await request.json()
            except Exception:
                return _jsonrpc_error(None, -32700, "Parse error: invalid JSON")
            
            # Validate JSON-RPC format
            if body.get("jsonrpc") != "2.0":
                return _jsonrpc_error(
                    body.get("id"), -32600, "Invalid Request: jsonrpc must be '2.0'"
                )
            
            request_id = body.get("id")
            method = body.get("method")
            params = body.get("params", {})
            
            # Route to handler
            if method == "message/send":
                return await self._handle_message_send(request_id, params)
            elif method == "message/stream":
                return await self._handle_message_stream(request_id, params)
            elif method == "tasks/get":
                return self._handle_tasks_get(request_id, params)
            elif method == "tasks/cancel":
                return self._handle_tasks_cancel(request_id, params)
            elif method == "tasks/list":
                return self._handle_tasks_list(request_id, params)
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
        
        return router
    
    async def _handle_message_send(self, request_id, params: dict):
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
            return _jsonrpc_error(request_id, -32602, f"Invalid params: {e}")
        
        # Create task in store
        task = self.task_store.create_task(message)
        
        # Check for return_immediately configuration
        config = params.get("configuration") or {}
        return_immediately = config.get("return_immediately", config.get("returnImmediately", False))
        
        if return_immediately:
            # Return task immediately in SUBMITTED state and process in background
            async def _background_process(task_id, user_input_text):
                try:
                    self.task_store.update_status(task_id, TaskState.WORKING)
                    if self.agent:
                        response = await asyncio.to_thread(self.agent.chat, user_input_text)
                    elif self.agents:
                        response = await asyncio.to_thread(self.agents.start, user_input_text)
                    else:
                        raise RuntimeError("No agent or agents configured")
                    response_msg = praisonai_to_a2a_message(str(response), task_id=task_id)
                    history = getattr(self.agent, "chat_history", None) if self.agent else None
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
            
            user_input = extract_user_input([message])
            bg = asyncio.create_task(_background_process(task.id, user_input))
            self._running[task.id] = bg
            bg.add_done_callback(lambda _t, tid=task.id: self._running.pop(tid, None))
            
            return JSONResponse(content={
                "jsonrpc": "2.0",
                "id": request_id,
                "result": task.model_dump(by_alias=True, exclude_none=True),
            })
        
        # Update to working
        self.task_store.update_status(task.id, TaskState.WORKING)
        # Keep the task while we wait on the agent: a cancel can make it
        # terminal (and evictable) before we build the response.
        self.task_store._pinned.add(task.id)
        
        try:
            # Extract user input text
            user_input = extract_user_input([message])
            
            # Run agent or agents (offload sync call to thread pool)
            if self.agent:
                response = await asyncio.to_thread(self.agent.chat, user_input)
            elif self.agents:
                response = await asyncio.to_thread(self.agents.start, user_input)
            else:
                raise RuntimeError("No agent or agents configured")
            
            # Create response message and artifact
            response_msg = praisonai_to_a2a_message(
                str(response), task_id=task.id
            )
            history = getattr(self.agent, "chat_history", None) if self.agent else None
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
            "result": updated_task.model_dump(by_alias=True, exclude_none=True),
        })
    
    async def _handle_message_stream(self, request_id, params: dict):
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
            return _jsonrpc_error(request_id, -32602, f"Invalid params: {e}")
        
        # Create task in store
        task = self.task_store.create_task(message)
        
        # Extract user input
        user_input = extract_user_input([message])
        
        # Determine which entity to stream from
        stream_entity = self.agent if self.agent else self.agents
        
        # Stream the response using existing streaming helper
        return StreamingResponse(
            stream_agent_response(
                agent=stream_entity,
                user_input=user_input,
                task_id=task.id,
                context_id=task.context_id,
                task_store=self.task_store,
                running=self._running,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    
    def _handle_tasks_get(self, request_id, params: dict):
        """Handle tasks/get — return existing task."""
        from fastapi.responses import JSONResponse
        
        task_id = params.get("id")
        if not task_id:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'id' required")
        
        task = self.task_store.get_task(task_id)
        if not task:
            return _jsonrpc_error(request_id, -32000, f"Task not found: {task_id}")
        
        return JSONResponse(content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": task.model_dump(by_alias=True, exclude_none=True),
        })
    
    def _handle_tasks_cancel(self, request_id, params: dict):
        """Handle tasks/cancel — cancel existing task."""
        from fastapi.responses import JSONResponse
        
        task_id = params.get("id")
        if not task_id:
            return _jsonrpc_error(request_id, -32602, "Invalid params: 'id' required")
        
        existing = self.task_store.get_task(task_id)
        if not existing:
            return _jsonrpc_error(request_id, -32000, f"Task not found: {task_id}")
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
            "result": task.model_dump(by_alias=True, exclude_none=True),
        })
    
    def _handle_tasks_list(self, request_id, params: dict):
        """Handle tasks/list — list tasks, optionally filtered by context_id."""
        from fastapi.responses import JSONResponse
        
        context_id = params.get("contextId") or params.get("context_id")
        tasks = self.task_store.list_tasks(context_id=context_id)
        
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
            "result": self._extended_agent_card.model_dump(by_alias=True, exclude_none=True),
        })
    
    def _handle_push_notification(self, request_id, method: str, params: dict):
        """Handle push notification config methods — extensible hook.
        
        Returns -32601 (method not found) unless push_notifications capability
        is advertised. External providers can subclass A2A and override this
        to implement full push notification support.
        """
        card = self.get_agent_card()
        if not card.capabilities.push_notifications:
            return _jsonrpc_error(
                request_id, -32601,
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
    
    if not parts:
        raise ValueError("Message must contain at least one part")
    
    return Message(
        message_id=msg_data.get("messageId", "msg-auto"),
        role=msg_data.get("role", "user"),
        parts=parts,
        context_id=msg_data.get("contextId"),
        task_id=msg_data.get("taskId"),
    )
