"""
HTTP Stream Transport for MCP Server

Implements the MCP Streamable HTTP transport (MCP 2025-11-25 spec):
- Single endpoint for all MCP communication
- POST for client→server messages
- GET for server→client SSE stream (optional)
- Session management via MCP-Session-Id header
- Supports batch (JSON) and stream (SSE) response modes
- Origin header validation for security
- MCP-Protocol-Version header support
"""

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
import hmac
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from ..server import MCPServer

logger = logging.getLogger(__name__)

# MCP Protocol Version (Updated to 2025-11-25)
PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = ["2025-11-25", "2025-03-26"]


class HTTPStreamTransport:
    """
    HTTP Stream transport for MCP server.
    
    Implements the Streamable HTTP transport per MCP 2025-11-25 spec.
    """
    
    def __init__(
        self,
        server: "MCPServer",
        host: str = "127.0.0.1",
        port: int = 8080,
        endpoint: str = "/mcp",
        cors_origins: Optional[list] = None,
        allowed_origins: Optional[list] = None,
        api_key: Optional[str] = None,
        api_key_auth: Optional[Any] = None,
        session_ttl: int = 3600,
        allow_client_termination: bool = True,
        response_mode: str = "batch",
        resumability_enabled: bool = True,
        event_history_duration: int = 300,
        oauth: Optional[Any] = None,
    ):
        """
        Initialize HTTP Stream transport.
        
        Args:
            server: MCPServer instance
            host: Server host
            port: Server port
            endpoint: MCP endpoint path
            cors_origins: CORS allowed origins
            allowed_origins: Origins allowed for security validation (None = localhost only)
            api_key: Optional API key for authentication (single wildcard-scoped key)
            api_key_auth: Optional APIKeyAuth instance for per-key scope enforcement.
                Takes precedence over api_key when provided.
            session_ttl: Session TTL in seconds
            allow_client_termination: Allow client to terminate session via DELETE
            response_mode: Default response mode ("batch" or "stream")
            resumability_enabled: Enable SSE resumability
            event_history_duration: Duration to keep event history (seconds)
        """
        self.server = server
        self.host = host
        self.port = port
        self.endpoint = endpoint
        # Environment-aware CORS origins for security
        if cors_origins is None:
            import os
            if os.getenv("ENVIRONMENT") == "production":
                # In production, require explicit configuration
                self.cors_origins = []
            else:
                # Development defaults - restrict to local origins
                self.cors_origins = [
                    "http://localhost:3000",
                    "http://127.0.0.1:3000", 
                    "http://localhost:8000",
                    "http://127.0.0.1:8000"
                ]
        else:
            # Validate provided origins to reject wildcards
            self.cors_origins = [origin for origin in cors_origins if origin != "*"]
        self.api_key = api_key
        # Scope-aware auth. Prefer an explicit APIKeyAuth (per-key scopes);
        # otherwise wrap the scalar api_key as a single wildcard-scoped key so
        # scope enforcement is driven off the same code path. When neither is
        # provided, auth (and scope enforcement) is disabled — "allow all".
        self.api_key_auth = api_key_auth
        # The built-in authorization server (auth/server.py) validates its own
        # bearer tokens through the same interface as an APIKeyAuth.
        self.oauth = oauth
        if self.api_key_auth is None and oauth is not None:
            self.api_key_auth = oauth
        if self.api_key_auth is None and api_key:
            from ..auth.api_key import APIKeyAuth
            self.api_key_auth = APIKeyAuth(allow_env_key=False)
            self.api_key_auth.add_key(api_key, name="default", scopes=["*"])
        self.session_ttl = session_ttl
        self.max_sessions = int(os.getenv("PRAISONAI_MCP_MAX_SESSIONS", "1000"))
        self.allow_client_termination = allow_client_termination
        self.response_mode = response_mode
        self.resumability_enabled = resumability_enabled
        self.event_history_duration = event_history_duration
        
        # Allowed origins for security (MCP 2025-11-25 requirement)
        # Default: only localhost if binding to localhost
        if allowed_origins is None:
            if host in ("127.0.0.1", "localhost", "::1"):
                self.allowed_origins = ["http://localhost", "http://127.0.0.1", "https://localhost", "https://127.0.0.1"]
            else:
                # External binding requires explicit origin config
                self.allowed_origins = None  # Will reject all Origin headers
                logger.warning("External binding without allowed_origins - Origin validation will reject all requests with Origin header")
        else:
            self.allowed_origins = allowed_origins

        from praisonaiagents.agent.launch_security import require_bind_token

        require_bind_token(
            host, "api_key_auth" if self.api_key_auth is not None else None,
            server="MCP HTTP-stream", hint="Pass api_key (or api_key_auth)",
        )
        
        # Session storage
        self._sessions: Dict[str, Dict[str, Any]] = {}
        
        # SSE event history for resumability
        self._event_history: Dict[str, list] = {}
        self._event_counter = 0
        self._event_timestamps: Dict[str, float] = {}
    
    def run(self) -> None:
        """Run the HTTP Stream server."""
        try:
            import uvicorn
        except ImportError:
            raise ImportError("uvicorn required. Install with: pip install uvicorn")
        
        from praisonaiagents.agent.request_limits import limit_request_body

        app = limit_request_body(self._create_app())
        
        logger.info(f"MCP server '{self.server.name}' starting on http://{self.host}:{self.port}{self.endpoint}")
        
        uvicorn.run(app, host=self.host, port=self.port, log_level="warning")
    
    def _validate_origin(self, request_origin: Optional[str]) -> bool:
        """
        Validate Origin header per MCP 2025-11-25 security requirements.
        
        Returns True if origin is valid or not present.
        Returns False if origin is present but invalid.
        """
        if request_origin is None:
            # No Origin header - allow (same-origin requests don't send Origin)
            return True
        
        if self.allowed_origins is None:
            # No allowed origins configured - reject all Origin headers
            return False

        from urllib.parse import urlparse
        from praisonaiagents.mcp.mcp_security import is_valid_origin

        allowed_hosts = []
        for origin in self.allowed_origins:
            host = urlparse(origin).hostname
            if host:
                allowed_hosts.append(host.lower())

        return is_valid_origin(request_origin, allowed_hosts, allow_missing=False)
    
    def _validate_protocol_version(self, version: Optional[str]) -> bool:
        """Validate MCP-Protocol-Version header."""
        if version is None:
            # No version header - assume 2025-03-26 for backwards compatibility
            return True
        return version in SUPPORTED_VERSIONS
    
    def _create_app(self) -> Any:
        """Create the Starlette/FastAPI application."""
        try:
            from starlette.applications import Starlette
            from starlette.middleware import Middleware
            from starlette.middleware.cors import CORSMiddleware
            from starlette.requests import Request
            from starlette.responses import JSONResponse, Response, StreamingResponse
            from starlette.routing import Route
        except ImportError:
            raise ImportError("starlette required. Install with: pip install starlette")
        
        def _caller_identity(api_key: Any, auth_header: str) -> str:
            """Derive a stable caller identifier for an authenticated principal."""
            if api_key is None:
                return "env"
            for attr in ("key_id", "grant", "id", "sub"):
                val = getattr(api_key, attr, None)
                if val:
                    return f"{attr}:{val}"
            return "tok:" + hashlib.sha256(auth_header.encode("utf-8")).hexdigest()[:16]

        def _check_auth(request: Request):
            """Check authentication for all HTTP verbs.

            Returns:
                Tuple ``(error_response, granted_scopes, caller_id)``:
                - ``error_response`` is an error Response if auth fails, else None.
                - ``granted_scopes`` is the list of scopes granted to the caller
                  (``["*"]`` for a wildcard key), or None when no auth is
                  configured (scope enforcement disabled — "allow all").
                - ``caller_id`` is a stable identifier for the authenticated
                  caller, or None when no auth is configured.
            """
            if self.api_key_auth is None:
                return None, None, None

            auth_header = request.headers.get("Authorization", "")
            is_valid, api_key = self.api_key_auth.validate_header(auth_header)
            if not is_valid:
                # Point MCP clients at the sign-in (RFC 9728 resource_metadata).
                challenge = getattr(self.api_key_auth, "www_authenticate", None)
                headers = {"WWW-Authenticate": challenge("invalid_token" if auth_header else None)} if challenge else None
                return JSONResponse({"error": "Unauthorized"}, status_code=401, headers=headers), None, None

            # api_key is None only for the env-key path, which is wildcard by
            # construction. For a resolved key, honor its configured scopes
            # exactly — an explicit empty list is a deliberate no-permission
            # grant and must NOT be widened to wildcard (privilege escalation).
            if api_key is None:
                granted = ["*"]
            else:
                granted = list(getattr(api_key, "scopes", None) or [])
            return None, granted, _caller_identity(api_key, auth_header)
        
        async def mcp_post(request: Request) -> Response:
            """Handle POST requests (client→server messages)."""
            self._cleanup_sessions()
            # Validate Origin header (MCP 2025-11-25 security requirement)
            origin = request.headers.get("Origin")
            if not self._validate_origin(origin):
                logger.warning(f"Rejected request with invalid Origin: {origin}")
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Forbidden: Invalid Origin"}},
                    status_code=403,
                )
            
            # Validate MCP-Protocol-Version header
            protocol_version = request.headers.get("MCP-Protocol-Version")
            if protocol_version and not self._validate_protocol_version(protocol_version):
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": f"Unsupported protocol version: {protocol_version}"}},
                    status_code=400,
                )
            
            # Check authentication
            auth_error, granted_scopes, caller_id = _check_auth(request)
            if auth_error is not None:
                return auth_error
            
            # Get or create session (check both header casings for compatibility)
            session_id = request.headers.get("MCP-Session-Id") or request.headers.get("Mcp-Session-Id")
            if session_id:
                session_data = self._sessions.get(session_id)
                if session_data is None or (
                    session_data.get("caller_id") is not None
                    and session_data.get("caller_id") != caller_id
                ):
                    # Unknown, expired, or owned by another caller
                    return JSONResponse(
                        {"error": "Session not found"},
                        status_code=404,
                    )
            
            # Parse request body
            try:
                body = await request.json()
            except json.JSONDecodeError:
                return JSONResponse(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                    status_code=400,
                )
            
            # Handle message (scope enforcement is a no-op when granted_scopes is None)
            response = await self.server.handle_message(
                body,
                granted_scopes=granted_scopes,
                session_id=session_id,
                caller_id=caller_id,
            )

            # Surface insufficient_scope as HTTP 403 with a WWW-Authenticate
            # challenge, per the MCP incremental-consent model.
            if response and isinstance(response, dict):
                err = response.get("error")
                if err and err.get("code") == -32001:
                    challenge_headers = {"MCP-Protocol-Version": PROTOCOL_VERSION}
                    www_auth = (err.get("data") or {}).get("www_authenticate")
                    if www_auth:
                        challenge_headers["WWW-Authenticate"] = www_auth
                    return JSONResponse(response, status_code=403, headers=challenge_headers)
            
            # Check if this is an initialize request
            if body.get("method") == "initialize":
                if len(self._sessions) >= self.max_sessions:
                    return JSONResponse(
                        {"jsonrpc": "2.0", "id": body.get("id"), "error": {"code": -32000, "message": "Too many active sessions"}},
                        status_code=503,
                    )
                # Create new session
                new_session_id = str(uuid.uuid4())
                self._sessions[new_session_id] = {
                    "created_at": time.time(),
                    "last_activity": time.time(),
                    "caller_id": caller_id,
                }
                
                # Add session ID to response headers (MCP 2025-11-25 uses MCP-Session-Id)
                headers = {
                    "MCP-Session-Id": new_session_id,
                    "MCP-Protocol-Version": PROTOCOL_VERSION,
                }
                
                if response:
                    return JSONResponse(response, headers=headers)
                return Response(status_code=202, headers=headers)
            
            # Update session activity
            if session_id and session_id in self._sessions:
                self._sessions[session_id]["last_activity"] = time.time()
            
            # Check Accept header for response mode
            accept = request.headers.get("Accept", "application/json")
            
            if "text/event-stream" in accept and response:
                # Stream mode - return SSE
                async def generate_sse():
                    event_id = self._next_event_id()
                    data = json.dumps(response)
                    yield f"id:{event_id}\ndata:{data}\n\n"
                
                return StreamingResponse(
                    generate_sse(),
                    media_type="text/event-stream",
                    headers={"MCP-Protocol-Version": PROTOCOL_VERSION},
                )
            
            # Batch mode - return JSON
            if response:
                return JSONResponse(
                    response,
                    headers={"MCP-Protocol-Version": PROTOCOL_VERSION},
                )
            
            return Response(
                status_code=202,
                headers={"MCP-Protocol-Version": PROTOCOL_VERSION},
            )
        
        async def mcp_get(request: Request) -> Response:
            """Handle GET requests (server→client SSE stream)."""
            # Check authentication first
            auth_error, _, caller_id = _check_auth(request)
            if auth_error is not None:
                return auth_error
            
            # Check both header casings for compatibility
            session_id = request.headers.get("MCP-Session-Id") or request.headers.get("Mcp-Session-Id")
            session_data = self._sessions.get(session_id) if session_id else None
            if session_data is None or (
                session_data.get("caller_id") is not None
                and session_data.get("caller_id") != caller_id
            ):
                return JSONResponse(
                    {"error": "Session required"},
                    status_code=400,
                )
            
            # Check for Last-Event-ID for resumability
            last_event_id = request.headers.get("Last-Event-ID")
            
            async def generate_sse():
                # If resuming, replay missed events
                if last_event_id and session_id in self._event_history:
                    history = self._event_history[session_id]
                    replay = False
                    for event_id, data in history:
                        if replay:
                            yield f"id:{event_id}\ndata:{data}\n\n"
                        elif event_id == last_event_id:
                            replay = True
                
                # Keep connection alive
                while True:
                    await asyncio.sleep(30)
                    yield ":keepalive\n\n"
            
            return StreamingResponse(
                generate_sse(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "MCP-Protocol-Version": PROTOCOL_VERSION,
                },
            )
        
        async def mcp_delete(request: Request) -> Response:
            """Handle DELETE requests (session termination)."""
            # Check authentication first to prevent information disclosure
            auth_error, granted_scopes, _ = _check_auth(request)
            if auth_error is not None:
                return auth_error

            # Enforce scope on the administrative session-termination action.
            # When auth is configured (granted_scopes is a list), a non-wildcard
            # key must carry the 'admin' scope; otherwise a read-only key could
            # terminate arbitrary sessions. No-auth mode (None) is unaffected.
            scope_error = self._enforce_termination_scope(granted_scopes)
            if scope_error is not None:
                return scope_error

            if not self.allow_client_termination:
                return Response(status_code=405)
            
            session_id = request.headers.get("MCP-Session-Id") or request.headers.get("Mcp-Session-Id")
            if session_id and session_id in self._sessions:
                del self._sessions[session_id]
                if session_id in self._event_history:
                    del self._event_history[session_id]
                return Response(status_code=204)
            
            return JSONResponse(
                {"error": "Session not found"},
                status_code=404,
            )
        
        async def mcp_options(request: Request) -> Response:
            """Handle OPTIONS requests for CORS preflight."""
            return Response(
                status_code=204,
                headers={
                    "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
                    "Access-Control-Allow-Headers": "Content-Type, Accept, Authorization, MCP-Session-Id, Mcp-Session-Id, MCP-Protocol-Version, Mcp-Protocol-Version, Last-Event-ID",
                },
            )
        
        async def health(request: Request) -> Response:
            """Health check endpoint."""
            return JSONResponse({
                "status": "healthy",
                "server": self.server.name,
                "version": self.server.version,
                "protocol_version": PROTOCOL_VERSION,
                "active_sessions": len(self._sessions),
            })
        
        async def root(request: Request) -> Response:
            """Root endpoint."""
            return JSONResponse({
                "message": f"PraisonAI MCP Server: {self.server.name}",
                "mcp_endpoint": self.endpoint,
                "protocol_version": PROTOCOL_VERSION,
            })
        
        # Create routes
        routes = [
            Route(self.endpoint, mcp_post, methods=["POST"]),
            Route(self.endpoint, mcp_get, methods=["GET"]),
            Route(self.endpoint, mcp_delete, methods=["DELETE"]),
            Route(self.endpoint, mcp_options, methods=["OPTIONS"]),
            Route("/health", health, methods=["GET"]),
            Route("/", root, methods=["GET"]),
        ]
        if self.oauth is not None:
            from ..auth.routes import build_routes

            routes += build_routes(self.oauth, self.endpoint)
        
        # Create middleware
        middleware = [
            Middleware(
                CORSMiddleware,
                allow_origins=self.cors_origins,
                allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
                allow_headers=["Authorization", "Content-Type", "Origin", "Accept", "Mcp-Session-Id", "Last-Event-Id"],
                expose_headers=["WWW-Authenticate", "Mcp-Session-Id"],
            ),
        ]
        
        return Starlette(routes=routes, middleware=middleware)
    
    def _next_event_id(self) -> str:
        """Generate next SSE event ID."""
        self._event_counter += 1
        return str(self._event_counter)
    
    def _cleanup_sessions(self) -> None:
        """Clean up expired sessions."""
        now = time.time()
        expired = [
            sid for sid, data in self._sessions.items()
            if now - data["last_activity"] > self.session_ttl
        ]
        for sid in expired:
            del self._sessions[sid]
            if sid in self._event_history:
                del self._event_history[sid]

    def _enforce_termination_scope(self, granted_scopes: Optional[list]) -> Optional[Any]:
        """Enforce the scope required to terminate a session via DELETE.

        Session termination is an administrative, state-changing action. When
        auth is configured (``granted_scopes`` is a list), a non-wildcard key
        must carry the ``admin`` scope. Returns a 403 JSON-RPC-style error
        response when the requirement is not met, otherwise ``None``.

        No-auth mode (``granted_scopes is None``) is a no-op ("allow all"),
        preserving backward compatibility.
        """
        # No auth configured: enforcement disabled.
        if granted_scopes is None:
            return None

        # Wildcard grant satisfies every requirement.
        if "*" in granted_scopes:
            return None

        if "admin" in granted_scopes:
            return None

        from starlette.responses import JSONResponse

        challenge = 'Bearer realm="{realm}", scope="admin", error="insufficient_scope"'.format(
            realm=getattr(self.server, "name", "mcp")
        )
        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32001,
                    "message": "insufficient_scope",
                    "data": {
                        "required_scopes": ["admin"],
                        "granted_scopes": list(granted_scopes),
                        "missing_scopes": ["admin"],
                        "error": "insufficient_scope",
                    },
                },
            },
            status_code=403,
            headers={
                "WWW-Authenticate": challenge,
                "MCP-Protocol-Version": PROTOCOL_VERSION,
            },
        )
