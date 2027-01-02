"""
AGUI - Main AG-UI Interface Class

Exposes PraisonAI Agents via the AG-UI protocol.
"""

import asyncio
from contextlib import nullcontext
from praisonaiagents._logging import get_logger
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, TYPE_CHECKING

from praisonaiagents.agent.turn_lock import holding_aturn
from praisonaiagents.ui._access import access_check, cors_headers
from praisonaiagents.ui._conversations import Conversations
from praisonaiagents.ui.agui.types import (
    BaseEvent,
    RunAgentInput,
)
from praisonaiagents.ui.agui.conversion import (
    agui_messages_to_praisonai,
    validate_state,
    extract_user_input,
    earlier_messages,
    with_context,
)
from praisonaiagents.ui.agui.streaming import (
    _run_failed_event,
    create_run_error_event,
    async_stream_agent_response,
    async_stream_agents_response,
)
from praisonaiagents.ui.agui.encoder import EventEncoder

if TYPE_CHECKING:
    from praisonaiagents import Agent, AgentTeam
    from fastapi import APIRouter

logger = get_logger(__name__)


_STORE_BULK_METHODS = (
    "add_message",
    "add_user_message",
    "add_assistant_message",
    "update_session_metadata",
)


def _same_message(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return (
        a.get("role") == b.get("role")
        and (a.get("content") or "") == (b.get("content") or "")
        and a.get("tool_calls") == b.get("tool_calls")
        and a.get("tool_call_id") == b.get("tool_call_id")
    )


async def _sync_client_history(entity: Any, history: List[Dict[str, Any]]) -> None:
    """Apply AG-UI client history after DB/session init and persist new turns."""
    if getattr(entity, "_db", None) is not None and hasattr(entity, "_ainit_db_session"):
        await entity._ainit_db_session()
    elif (
        getattr(entity, "_session_id", None) is not None
        and not getattr(entity, "_session_store_initialized", True)
        and hasattr(entity, "_init_session_store")
    ):
        await asyncio.to_thread(entity._init_session_store)

    auto_save_lock = getattr(entity, "_auto_save_lock", None)
    lock_ctx = auto_save_lock if auto_save_lock is not None else nullcontext()
    with lock_ctx:
        restored = list(getattr(entity, "chat_history", ()))
        last_saved = getattr(entity, "_auto_save_last_index", 0)
        saved_prefix = restored[:last_saved]
    matched = 0
    for old_msg, new_msg in zip(saved_prefix, history):
        if not _same_message(old_msg, new_msg):
            break
        matched += 1

    entity._replace_chat_history(history)
    with lock_ctx:
        if hasattr(entity, "_auto_save_last_index"):
            entity._auto_save_last_index = matched

    has_auto_save = bool(getattr(entity, "auto_save", None))
    if has_auto_save and matched < len(history) and hasattr(entity, "_auto_save_session"):
        await asyncio.to_thread(entity._auto_save_session)

    has_db = getattr(entity, "_db", None) is not None and getattr(entity, "_db_initialized", True)
    has_session_store = (
        getattr(entity, "_session_store", None) is not None
        and getattr(entity, "_session_store_initialized", True)
    )
    if has_db or (not has_auto_save and has_session_store):
        restored_matched = 0
        for old_msg, new_msg in zip(restored, history):
            if not _same_message(old_msg, new_msg):
                break
            restored_matched += 1
        pending = list(getattr(entity, "_agui_pending_persist", ()))
        to_persist: List[Dict[str, Any]] = []
        if pending:
            hist_idx = 0
            for pmsg in pending:
                scan = hist_idx
                while scan < restored_matched and not _same_message(history[scan], pmsg):
                    scan += 1
                if scan < restored_matched:
                    to_persist.append(history[scan])
                    hist_idx = scan + 1
        if restored_matched == len(restored) and restored_matched < len(history):
            to_persist.extend(history[restored_matched:])
        remaining: List[Dict[str, Any]] = []
        if to_persist:
            if has_db and hasattr(entity, "_apersist_message"):
                for idx, msg in enumerate(to_persist):
                    ok = await entity._apersist_message(
                        msg.get("role", "user"),
                        msg.get("content") or "",
                        tool_calls=msg.get("tool_calls"),
                        tool_call_id=msg.get("tool_call_id"),
                    )
                    if ok is False:
                        remaining = to_persist[idx:]
                        break
            elif not has_auto_save and has_session_store and hasattr(entity, "_persist_messages"):
                store = getattr(entity, "_session_store", None)
                from praisonaiagents.agent.memory_mixin import _uses_built_in

                bulk_store = (
                    store is not None
                    and hasattr(type(store), "_append_messages")
                    and all(hasattr(store, name) for name in _STORE_BULK_METHODS)
                    and _uses_built_in(store, *_STORE_BULK_METHODS)
                )
                if bulk_store:
                    ok = await asyncio.to_thread(entity._persist_messages, to_persist)
                    if ok is False:
                        remaining = to_persist
                else:
                    for idx, msg in enumerate(to_persist):
                        ok = await asyncio.to_thread(entity._persist_messages, [msg])
                        if ok is False:
                            remaining = to_persist[idx:]
                            break
        entity._agui_pending_persist = remaining

class AGUI:
    """
    AG-UI Interface for PraisonAI Agents.
    
    Exposes a PraisonAI Agent or Agents workflow via the AG-UI protocol,
    enabling integration with CopilotKit and other AG-UI compatible frontends.
    
    Usage (needs FastAPI and Uvicorn: pip install "praisonaiagents[api]"):
        from praisonaiagents import Agent
        from praisonaiagents.ui.agui import AGUI
        from praisonaiagents.agent.origin_guard import guard_loopback_requests
        from fastapi import FastAPI
        import uvicorn

        agent = Agent(name="Assistant", role="Helper", goal="Help users")
        agui = AGUI(agent=agent)

        app = FastAPI()
        app.include_router(agui.get_router())

        # When the server is only for this machine, wrap the app so it refuses
        # requests whose Host or Origin names another site:
        uvicorn.run(guard_loopback_requests(app, "127.0.0.1"), host="127.0.0.1")

    Expose it to other machines only behind authentication (``auth_token``, or
    an authenticating reverse proxy); see SECURITY.md.

    Each ``threadId`` is a conversation with a history of its own. Whoever knows
    a threadId can continue it, so use ids that cannot be guessed.

    Args:
        agent: Single PraisonAI Agent instance
        agents: Agents instance for multi-agent workflows
        name: Name for the AG-UI endpoint (defaults to agent name)
        description: Description of the agent
        prefix: URL prefix for the router (e.g., "/api/v1")
        tags: OpenAPI tags for the router
        auth_token: Bearer token that POST /agui requires, sent as
            ``Authorization: Bearer <token>``
        allowed_origins: Origins of web pages that may read the answers, such as
            ``["https://app.example.com"]``. Pages of this machine and of the
            server itself always may. Without a token, other pages are refused.
    """
    
    def __init__(
        self,
        agent: Optional["Agent"] = None,
        agents: Optional["Agents"] = None,
        name: Optional[str] = None,
        description: Optional[str] = None,
        prefix: str = "",
        tags: Optional[List[str]] = None,
        auth_token: Optional[str] = None,
        allowed_origins: Optional[List[str]] = None,
    ):
        if agent is None and agents is None:
            raise ValueError("AGUI requires an agent or agents instance")
        
        self.agent = agent
        self.agents = agents
        self.prefix = prefix
        self.tags = tags or ["AGUI"]
        self.auth_token = auth_token
        self.allowed_origins = allowed_origins
        self._conversations = Conversations(self)
        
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
            self.description = "PraisonAI Agent via AG-UI"
        
        self._router: Optional["APIRouter"] = None
    
    def get_router(self) -> "APIRouter":
        """
        Get the FastAPI router for this AGUI instance.
        
        Returns:
            FastAPI APIRouter with AG-UI endpoints
        """
        from fastapi import APIRouter
        from fastapi.responses import StreamingResponse
        
        if self._router is not None:
            return self._router
        
        self._router = APIRouter(prefix=self.prefix, tags=self.tags)
        
        # Attach routes
        self._attach_routes(self._router)
        
        return self._router
    
    def _attach_routes(self, router: "APIRouter") -> None:
        """Attach AG-UI routes to the router."""
        from fastapi import Depends, Request, Response
        from fastapi.responses import StreamingResponse
        
        encoder = EventEncoder()
        check = access_check("AG-UI", self.auth_token or None, self.allowed_origins)
        
        def cors(request: Request) -> dict:
            return cors_headers(request.headers.get("origin"), request.headers.get("host"), self.allowed_origins)
        
        @router.options("/agui")
        async def preflight(request: Request):
            """Tell a browser whether its page may call POST /agui."""
            return Response(status_code=204, headers=cors(request))
        
        @router.post("/agui", dependencies=[Depends(check)])
        async def run_agent_agui(run_input: RunAgentInput, request: Request):
            """Run the agent via AG-UI protocol."""
            async def event_generator():
                async for event in self._run_agent(run_input):
                    yield encoder.encode(event)
            
            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    **cors(request),
                },
            )
        
        @router.get("/status")
        async def get_status():
            """Get agent status."""
            return {"status": "available"}
    
    async def _run_agent(self, run_input: RunAgentInput) -> AsyncIterator[BaseEvent]:
        """
        Run the agent with the given input.
        
        Args:
            run_input: AG-UI run input
            
        Yields:
            AG-UI events
        """
        run_id = run_input.run_id or str(uuid.uuid4())
        thread_id = run_input.thread_id
        
        try:
            # Convert messages
            messages = run_input.messages or []
            
            # The last user message, after the context entries of the request
            user_input = with_context(extract_user_input(messages), run_input.context)
            
            # Validate state
            session_state = validate_state(run_input.state, thread_id)
            
            # Get user_id from forwarded_props if available
            user_id = None
            if run_input.forwarded_props and isinstance(run_input.forwarded_props, dict):
                user_id = run_input.forwarded_props.get("user_id")
            
            # Run appropriate handler, with the history of this thread only
            if self.agent or self.agents:
                entity = await asyncio.to_thread(self._conversations.get, thread_id)
            if self.agent:
                # A client that sends the whole conversation decides what was
                # said; one that sends only the new message keeps our history.
                history = earlier_messages(messages)
                async with holding_aturn(entity):
                    if history and entity is not self.agent and hasattr(entity, "_replace_chat_history"):
                        await _sync_client_history(entity, history)
                    async for event in async_stream_agent_response(
                        agent=entity,
                        user_input=user_input,
                        thread_id=thread_id,
                        run_id=run_id,
                        session_state=session_state,
                        messages=agui_messages_to_praisonai(messages),
                        forwarded_props=run_input.forwarded_props,
                    ):
                        yield event
            
            elif self.agents:
                async for event in async_stream_agents_response(
                    agents=entity,
                    user_input=user_input,
                    thread_id=thread_id,
                    run_id=run_id,
                    session_state=session_state,
                    forwarded_props=run_input.forwarded_props,
                ):
                    yield event
            
            else:
                yield create_run_error_event("No agent or agents configured")
        
        except Exception as e:
            yield _run_failed_event(e, run_id)
