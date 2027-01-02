"""
Recipe HTTP Server

Provides HTTP endpoints for recipe execution.
Optional dependency - requires: pip install praisonai[api]

Endpoints:
- GET  /health              - Health check
- GET  /v1/recipes          - List recipes
- GET  /v1/recipes/{name}   - Describe recipe
- GET  /v1/recipes/{name}/schema - Get recipe schema
- POST /v1/recipes/run      - Run recipe (sync)
- POST /v1/recipes/stream   - Run recipe (SSE)
- POST /v1/recipes/validate - Validate recipe
- GET  /metrics             - Prometheus metrics (optional)
- GET  /openapi.json        - OpenAPI specification
- POST /admin/reload        - Hot reload registry (auth required)

Auth modes:
- none: No authentication (localhost only)
- api-key: X-API-Key header required
- jwt: Bearer token required

Config file (serve.yaml):
```yaml
host: 127.0.0.1
port: 8765
auth: api-key
api_key: your-secret-key  # or use PRAISONAI_API_KEY env var
recipes:
  - my-recipe
  - another-recipe
preload: true
cors_origins: "http://localhost:3000,http://localhost:8000"
rate_limit: 100           # requests per minute (0 = disabled)
max_request_size: 10485760  # 10MB default
enable_metrics: false     # Enable /metrics endpoint
enable_admin: false       # Enable /admin/* endpoints
trace_exporter: none      # none, otlp, jaeger, zipkin
```
"""

import asyncio
import contextlib
import hmac
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from file.
    
    Precedence: CLI flags > env vars > config file > defaults
    
    Raises ``FileNotFoundError`` for a missing file: without it the server would
    start without the authentication and limits written there.
    """
    config = {}
    
    if config_path and not os.path.isfile(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if config_path:
        try:
            import yaml
            with open(config_path) as f:
                config = yaml.safe_load(f) or {}
        except ImportError:
            # Fall back to JSON if yaml not available
            with open(config_path) as f:
                config = json.load(f)
    
    # Apply env var overrides
    if os.environ.get("PRAISONAI_API_KEY"):
        config["api_key"] = os.environ["PRAISONAI_API_KEY"]
    if os.environ.get("PRAISONAI_SERVE_HOST"):
        config["host"] = os.environ["PRAISONAI_SERVE_HOST"]
    if os.environ.get("PRAISONAI_SERVE_PORT"):
        config["port"] = int(os.environ["PRAISONAI_SERVE_PORT"])
    
    return config


# Default constants
DEFAULT_MAX_REQUEST_SIZE = 10 * 1024 * 1024  # 10MB
DEFAULT_RATE_LIMIT = 100  # requests per minute
DEFAULT_RATE_LIMIT_EXEMPT_PATHS = ["/health", "/metrics"]
SUPPORTED_AUTH_TYPES = frozenset({"none", "api-key", "jwt"})
# Env var used to hand the serve config to uvicorn worker subprocesses when
# workers > 1 (uvicorn spawns fresh processes that cannot see the parent's
# in-memory config, so it travels through the environment as JSON).
_SERVE_CONFIG_ENV = "PRAISONAI_RECIPE_SERVE_CONFIG"


class RateLimiter:
    """In-memory sliding-window rate limiter.

    The classic check-then-act race (two overlapping requests for the same
    client both pass the length check before either appends, letting a small
    burst exceed the limit) is closed two ways:

    * ``check`` — the original **synchronous** public API — is guarded by a
      ``threading.Lock`` so it stays safe *and* backward compatible for the
      sync callers/tests that unpack its ``(allowed, retry_after)`` tuple.
    * ``check_async`` wraps the same critical section in an ``asyncio.Lock``
      for the async middleware hot path so it never blocks the event loop on
      contention.

    ``check_sync`` is kept as an alias of ``check``.

    Note: state is per-process and in-memory. With ``workers > 1`` each worker
    holds an independent limiter; :func:`serve` compensates by dividing the
    configured limit across workers (see ``_per_worker_rate_limit``).
    """

    def __init__(self, requests_per_minute: int = DEFAULT_RATE_LIMIT):
        self.requests_per_minute = requests_per_minute
        self.window_seconds = 60
        from praisonaiagents.agent.request_limits import BoundedDict

        # Bounded: one entry per client, oldest forgotten past the cap.
        self._requests: Dict[str, List[float]] = BoundedDict()
        self._sync_lock = threading.Lock()
        self._async_lock = asyncio.Lock()

    def _check_locked(self, client_id: str) -> Tuple[bool, int]:
        """Sliding-window decision. Callers must hold a lock."""
        now = time.time()
        window_start = now - self.window_seconds

        # Clean old requests
        bucket = [t for t in self._requests.pop(client_id, []) if t > window_start]

        if len(bucket) >= self.requests_per_minute:
            self._requests[client_id] = bucket
            # Calculate retry-after
            oldest = min(bucket)
            retry_after = int(oldest + self.window_seconds - now) + 1
            return False, max(1, retry_after)

        bucket.append(now)
        self._requests[client_id] = bucket
        return True, 0

    def check(self, client_id: str) -> Tuple[bool, int]:
        """Check if request is allowed (synchronous, thread-safe).

        Returns:
            Tuple of (allowed, retry_after_seconds)
        """
        if self.requests_per_minute <= 0:
            return True, 0

        with self._sync_lock:
            return self._check_locked(client_id)

    # Backward-compatible alias.
    check_sync = check

    async def check_async(self, client_id: str) -> Tuple[bool, int]:
        """Async variant used by the middleware hot path.

        Returns:
            Tuple of (allowed, retry_after_seconds)
        """
        if self.requests_per_minute <= 0:
            return True, 0

        async with self._async_lock:
            return self._check_locked(client_id)


def create_rate_limiter(requests_per_minute: int = DEFAULT_RATE_LIMIT) -> RateLimiter:
    """Create a rate limiter instance."""
    return RateLimiter(requests_per_minute=requests_per_minute)


_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10)


class MetricsCollector:
    """Simple in-memory metrics collector for Prometheus format."""
    
    def __init__(self):
        from praisonaiagents.agent.request_limits import BoundedDict

        # Bounded label sets; durations kept as running [count, sum, *buckets].
        self._requests_total: Dict[str, int] = BoundedDict(1000)
        self._request_durations: Dict[str, List[float]] = BoundedDict(1000)
        self._errors_total: Dict[str, int] = BoundedDict(1000)
    
    def record_request(self, path: str, method: str, status: int, duration: float):
        """Record a request."""
        # Normalize path to avoid label explosion
        normalized_path = self._normalize_path(path)
        key = f'{normalized_path}|{method}|{status}'
        self._requests_total[key] = self._requests_total.get(key, 0) + 1
        dkey = f'{normalized_path}|{method}'
        agg = self._request_durations.get(dkey) or [0, 0.0] + [0] * len(_DURATION_BUCKETS)
        agg[0] += 1
        agg[1] += duration
        for i, bucket in enumerate(_DURATION_BUCKETS):
            agg[2 + i] += duration <= bucket
        self._request_durations[dkey] = agg
        
        if status >= 400:
            error_type = "client_error" if status < 500 else "server_error"
            error_key = f'{normalized_path}|{method}|{error_type}'
            self._errors_total[error_key] = self._errors_total.get(error_key, 0) + 1
    
    def _normalize_path(self, path: str) -> str:
        """Normalize path to avoid label explosion."""
        # Replace dynamic segments
        parts = path.split("/")
        normalized = []
        for i, part in enumerate(parts):
            if i > 0 and parts[i-1] == "recipes" and part not in ["run", "stream", "validate"]:
                normalized.append("{name}")
            else:
                normalized.append(part)
        return "/".join(normalized)
    
    def get_prometheus_metrics(self) -> str:
        """Get metrics in Prometheus exposition format."""
        lines = []
        
        # Requests total
        lines.append("# HELP praisonai_http_requests_total Total HTTP requests")
        lines.append("# TYPE praisonai_http_requests_total counter")
        for key, count in self._requests_total.items():
            path, method, status = key.split("|")
            lines.append(f'praisonai_http_requests_total{{path="{path}",method="{method}",status="{status}"}} {count}')
        
        # Request duration histogram (simplified - just sum and count)
        lines.append("# HELP praisonai_http_request_duration_seconds HTTP request duration")
        lines.append("# TYPE praisonai_http_request_duration_seconds histogram")
        for key, (count, total, *bucket_counts) in self._request_durations.items():
            path, method = key.split("|")
            if count:
                lines.append(f'praisonai_http_request_duration_seconds_sum{{path="{path}",method="{method}"}} {total:.6f}')
                lines.append(f'praisonai_http_request_duration_seconds_count{{path="{path}",method="{method}"}} {count}')
                # Add buckets
                for bucket, bucket_count in zip(_DURATION_BUCKETS, bucket_counts):
                    lines.append(f'praisonai_http_request_duration_seconds_bucket{{path="{path}",method="{method}",le="{bucket}"}} {bucket_count}')
                lines.append(f'praisonai_http_request_duration_seconds_bucket{{path="{path}",method="{method}",le="+Inf"}} {count}')
        
        # Errors total
        lines.append("# HELP praisonai_http_errors_total Total HTTP errors")
        lines.append("# TYPE praisonai_http_errors_total counter")
        for key, count in self._errors_total.items():
            path, method, error_type = key.split("|")
            lines.append(f'praisonai_http_errors_total{{path="{path}",method="{method}",error_type="{error_type}"}} {count}')
        
        return "\n".join(lines)


# Global metrics collector (created per app instance)
_metrics_collector: Optional[MetricsCollector] = None


def get_openapi_spec(config: Dict[str, Any]) -> Dict[str, Any]:
    """Generate OpenAPI specification."""
    spec = {
        "openapi": "3.0.3",
        "info": {
            "title": "PraisonAI Recipe Runner API",
            "description": "HTTP API for running PraisonAI recipes",
            "version": _get_version(),
        },
        "servers": [
            {"url": f"http://{config.get('host', '127.0.0.1')}:{config.get('port', 8765)}"}
        ],
        "paths": {
            "/health": {
                "get": {
                    "summary": "Health check",
                    "responses": {"200": {"description": "Server is healthy"}}
                }
            },
            "/v1/recipes": {
                "get": {
                    "summary": "List available recipes",
                    "parameters": [
                        {"name": "source", "in": "query", "schema": {"type": "string"}},
                        {"name": "tags", "in": "query", "schema": {"type": "string"}}
                    ],
                    "responses": {"200": {"description": "List of recipes"}}
                }
            },
            "/v1/recipes/{name}": {
                "get": {
                    "summary": "Describe a recipe",
                    "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Recipe details"}, "404": {"description": "Recipe not found"}}
                }
            },
            "/v1/recipes/{name}/schema": {
                "get": {
                    "summary": "Get recipe JSON schema",
                    "parameters": [{"name": "name", "in": "path", "required": True, "schema": {"type": "string"}}],
                    "responses": {"200": {"description": "Recipe schema"}}
                }
            },
            "/v1/recipes/run": {
                "post": {
                    "summary": "Run a recipe",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["recipe"],
                                    "properties": {
                                        "recipe": {"type": "string"},
                                        "input": {"type": "object"},
                                        "config": {"type": "object"},
                                        "session_id": {"type": "string"},
                                        "options": {"type": "object"}
                                    }
                                }
                            }
                        }
                    },
                    "responses": {"200": {"description": "Recipe result"}}
                }
            },
            "/v1/recipes/stream": {
                "post": {
                    "summary": "Stream recipe execution (SSE)",
                    "responses": {"200": {"description": "SSE event stream"}}
                }
            },
            "/v1/recipes/validate": {
                "post": {
                    "summary": "Validate a recipe",
                    "responses": {"200": {"description": "Validation result"}}
                }
            },
        }
    }
    
    # Add optional endpoints
    if config.get("enable_metrics"):
        spec["paths"]["/metrics"] = {
            "get": {
                "summary": "Prometheus metrics",
                "responses": {"200": {"description": "Metrics in Prometheus format"}}
            }
        }
    
    if config.get("enable_admin"):
        spec["paths"]["/admin/reload"] = {
            "post": {
                "summary": "Hot reload recipe registry",
                "security": [{"apiKey": []}],
                "responses": {"200": {"description": "Reload successful"}, "401": {"description": "Unauthorized"}}
            }
        }
    
    spec["paths"]["/openapi.json"] = {
        "get": {
            "summary": "OpenAPI specification",
            "responses": {"200": {"description": "OpenAPI JSON"}}
        }
    }
    
    return spec


def create_auth_middleware(auth_type: str, api_key: Optional[str] = None, jwt_secret: Optional[str] = None):
    """Create authentication middleware."""
    try:
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import JSONResponse
    except ImportError:
        return None
    
    class APIKeyAuthMiddleware(BaseHTTPMiddleware):
        """API Key authentication middleware."""
        
        async def dispatch(self, request, call_next):
            # Skip auth for health endpoint
            if request.url.path == "/health":
                return await call_next(request)
            
            # Check X-API-Key header
            provided_key = request.headers.get("X-API-Key")
            expected_key = api_key or os.environ.get("PRAISONAI_API_KEY")
            
            if not expected_key:
                return JSONResponse(
                    {"error": {"code": "misconfigured", "message": "API key authentication is enabled but no key is configured"}},
                    status_code=503,
                )
            
            if not provided_key or not hmac.compare_digest(provided_key, expected_key):
                return JSONResponse(
                    {"error": {"code": "unauthorized", "message": "Invalid or missing API key"}},
                    status_code=401
                )
            
            return await call_next(request)
    
    class JWTAuthMiddleware(BaseHTTPMiddleware):
        """JWT authentication middleware."""
        
        async def dispatch(self, request, call_next):
            # Skip auth for health endpoint
            if request.url.path == "/health":
                return await call_next(request)
            
            # Get JWT secret
            secret = jwt_secret or os.environ.get("PRAISONAI_JWT_SECRET")
            if not secret:
                return JSONResponse(
                    {"error": {"code": "misconfigured", "message": "JWT authentication is enabled but no secret is configured"}},
                    status_code=503,
                )
            
            # Check Authorization header
            auth_header = request.headers.get("Authorization", "")
            if not auth_header.startswith("Bearer "):
                return JSONResponse(
                    {"error": {"code": "unauthorized", "message": "Missing or invalid Authorization header"}},
                    status_code=401
                )
            
            token = auth_header[7:]  # Remove "Bearer " prefix
            
            try:
                # Lazy import jwt
                import jwt as pyjwt
                payload = pyjwt.decode(token, secret, algorithms=["HS256"])
                # Store user info in request state
                request.state.user = payload
            except ImportError:
                return JSONResponse(
                    {"error": {"code": "server_error", "message": "JWT support not installed. Run: pip install PyJWT"}},
                    status_code=500
                )
            except pyjwt.ExpiredSignatureError:
                return JSONResponse(
                    {"error": {"code": "unauthorized", "message": "Token expired"}},
                    status_code=401
                )
            except pyjwt.InvalidTokenError as e:
                return JSONResponse(
                    {"error": {"code": "unauthorized", "message": f"Invalid token: {e}"}},
                    status_code=401
                )
            
            return await call_next(request)
    
    if auth_type == "api-key":
        return APIKeyAuthMiddleware
    elif auth_type == "jwt":
        return JWTAuthMiddleware
    
    return None


def create_app(config: Optional[Dict[str, Any]] = None) -> Any:
    """
    Create ASGI application for recipe runner.
    
    Args:
        config: Optional configuration dict
        
    Returns:
        Starlette ASGI application
    """
    try:
        from starlette.applications import Starlette
        from starlette.routing import Route
        from starlette.responses import JSONResponse, Response
        from starlette.requests import Request
        from starlette.middleware import Middleware
        from starlette.middleware.cors import CORSMiddleware
    except ImportError:
        raise ImportError(
            "Serve dependencies not installed. Run: pip install praisonai[api]"
        )
    
    config = config or {}
    auth_type = config.get("auth", "none")
    if auth_type is None:
        auth_type = "none"
    if not isinstance(auth_type, str) or auth_type not in SUPPORTED_AUTH_TYPES:
        supported = ", ".join(sorted(SUPPORTED_AUTH_TYPES))
        raise ValueError(
            f"Unsupported recipe server auth mode {auth_type!r}. "
            f"Expected one of: {supported}"
        )

    raw_allowed_recipes = config.get("recipes")
    allowed_recipes: Optional[set] = None
    allowed_recipe_paths: set = set()
    if raw_allowed_recipes is not None:
        if isinstance(raw_allowed_recipes, str):
            entries = [r.strip() for r in raw_allowed_recipes.split(",") if r.strip()]
        elif isinstance(raw_allowed_recipes, (list, tuple, set)):
            if not all(isinstance(r, str) for r in raw_allowed_recipes):
                raise ValueError("Recipe server 'recipes' allowlist entries must be strings")
            entries = [r.strip() for r in raw_allowed_recipes if r.strip()]
        else:
            raise ValueError(
                "Invalid recipe server 'recipes' allowlist: expected list of strings, "
                f"got {type(raw_allowed_recipes).__name__}"
            )
        allowed_recipes = set(entries)
        for entry in entries:
            try:
                p = Path(entry).expanduser()
                if p.exists():
                    allowed_recipe_paths.add(str(p.resolve()))
            except OSError:
                pass

    def _is_recipe_allowed(recipe_name: str) -> bool:
        if allowed_recipes is None:
            return True
        if recipe_name in allowed_recipes:
            return True
        if allowed_recipe_paths:
            try:
                candidate = str(Path(recipe_name).expanduser().resolve())
                if candidate in allowed_recipe_paths:
                    return True
            except OSError:
                pass
        return False

    def _recipe_not_allowed_response(recipe_name: str) -> JSONResponse:
        return JSONResponse(
            {"error": {"code": "not_found", "message": f"Recipe not found: {recipe_name}"}},
            status_code=404,
        )
    
    async def health(request: Request) -> JSONResponse:
        """GET /health - Health check."""
        return JSONResponse({
            "status": "healthy",
            "service": "praisonai-recipe-runner",
            "version": _get_version(),
        })
    
    async def list_recipes(request: Request) -> JSONResponse:
        """GET /v1/recipes - List available recipes."""
        from praisonai import recipe
        
        source_filter = request.query_params.get("source")
        tags = request.query_params.get("tags")
        tags_list = tags.split(",") if tags else None
        
        recipes = await asyncio.to_thread(
            recipe.list_recipes,
            source_filter=source_filter,
            tags=tags_list,
        )
        if allowed_recipes is not None:
            def _listed_allowed(r: Any) -> bool:
                if getattr(r, "name", None) in allowed_recipes:
                    return True
                r_path = getattr(r, "path", None)
                if allowed_recipe_paths and r_path:
                    try:
                        return str(Path(r_path).expanduser().resolve()) in allowed_recipe_paths
                    except OSError:
                        return False
                return False

            recipes = [r for r in recipes if _listed_allowed(r)]
        
        return JSONResponse({
            "recipes": [r.to_dict() for r in recipes]
        })
    
    async def describe_recipe(request: Request) -> JSONResponse:
        """GET /v1/recipes/{name} - Describe a recipe."""
        name = request.path_params["name"]
        if not _is_recipe_allowed(name):
            return _recipe_not_allowed_response(name)
        
        from praisonai import recipe
        info = await asyncio.to_thread(recipe.describe, name)
        
        if info is None:
            return JSONResponse(
                {"error": {"code": "not_found", "message": f"Recipe not found: {name}"}},
                status_code=404
            )
        
        return JSONResponse(info.to_dict())
    
    async def get_schema(request: Request) -> JSONResponse:
        """GET /v1/recipes/{name}/schema - Get recipe JSON schema."""
        name = request.path_params["name"]
        if not _is_recipe_allowed(name):
            return _recipe_not_allowed_response(name)
        
        from praisonai import recipe
        info = await asyncio.to_thread(recipe.describe, name)
        
        if info is None:
            return JSONResponse(
                {"error": {"code": "not_found", "message": f"Recipe not found: {name}"}},
                status_code=404
            )
        
        return JSONResponse({
            "name": info.name,
            "version": info.version,
            "input_schema": info.config_schema,
            "output_schema": info.outputs,
        })
    
    async def run_recipe(request: Request) -> JSONResponse:
        """POST /v1/recipes/run - Run a recipe."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"code": "invalid_json", "message": "Invalid JSON body"}},
                status_code=400
            )
        
        recipe_name = body.get("recipe")
        if not isinstance(recipe_name, str) or not recipe_name:
            return JSONResponse(
                {"error": {"code": "missing_recipe", "message": "Recipe name required"}},
                status_code=400
            )
        if not _is_recipe_allowed(recipe_name):
            return _recipe_not_allowed_response(recipe_name)
        
        input_data = body.get("input", {})
        config_data = body.get("config", {})
        options = _request_options(body, config)
        session_id = body.get("session_id")
        
        from praisonai import recipe
        result = await asyncio.to_thread(
            recipe.run,
            recipe_name,
            input=input_data,
            config=config_data,
            session_id=session_id,
            options=options,
        )
        
        status_code = 200 if result.ok else 500
        if result.status == "policy_denied":
            status_code = 403
        elif result.status == "missing_deps":
            status_code = 424  # Failed Dependency
        elif result.status == "validation_error":
            status_code = 400
        
        return JSONResponse(result.to_dict(), status_code=status_code)
    
    async def stream_recipe(request: Request) -> Response:
        """POST /v1/recipes/stream - Stream recipe execution."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"code": "invalid_json", "message": "Invalid JSON body"}},
                status_code=400
            )
        
        recipe_name = body.get("recipe")
        if not isinstance(recipe_name, str) or not recipe_name:
            return JSONResponse(
                {"error": {"code": "missing_recipe", "message": "Recipe name required"}},
                status_code=400
            )
        if not _is_recipe_allowed(recipe_name):
            return _recipe_not_allowed_response(recipe_name)

        try:
            from sse_starlette.sse import EventSourceResponse
        except ImportError:
            return JSONResponse(
                {"error": {"code": "sse_unavailable", "message": "SSE not available"}},
                status_code=501
            )
        
        input_data = body.get("input", {})
        config_data = body.get("config", {})
        options = _request_options(body, config)
        session_id = body.get("session_id")
        
        async def event_generator():
            from praisonai import recipe
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue(maxsize=64)
            SENTINEL = object()
            stop = threading.Event()

            def pump():
                # Drive the sync generator on a worker thread and hand each
                # event back to the loop so no ``next()`` blocks the event loop.
                try:
                    for event in recipe.run_stream(
                        recipe_name,
                        input=input_data,
                        config=config_data,
                        session_id=session_id,
                        options=options,
                    ):
                        if stop.is_set():
                            break
                        try:
                            asyncio.run_coroutine_threadsafe(
                                queue.put(event), loop
                            ).result()
                        except RuntimeError:
                            # Event loop is gone (client disconnected/shutdown).
                            break
                finally:
                    with contextlib.suppress(RuntimeError):
                        asyncio.run_coroutine_threadsafe(
                            queue.put(SENTINEL), loop
                        ).result()

            worker = asyncio.create_task(asyncio.to_thread(pump))
            try:
                while True:
                    item = await queue.get()
                    if item is SENTINEL:
                        break
                    yield {
                        "event": item.event_type,
                        "data": json.dumps(item.data),
                    }
            finally:
                # Signal the producer to stop, then keep draining the queue so
                # any pending ``queue.put`` on the worker thread unblocks and the
                # generator terminates instead of leaking the thread.
                stop.set()
                while not worker.done():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        while True:
                            queue.get_nowait()
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(asyncio.shield(worker), timeout=0.1)
                with contextlib.suppress(Exception):
                    await worker
        
        return EventSourceResponse(event_generator())
    
    async def validate_recipe(request: Request) -> JSONResponse:
        """POST /v1/recipes/validate - Validate a recipe."""
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"code": "invalid_json", "message": "Invalid JSON body"}},
                status_code=400
            )
        
        recipe_name = body.get("recipe")
        if not isinstance(recipe_name, str) or not recipe_name:
            return JSONResponse(
                {"error": {"code": "missing_recipe", "message": "Recipe name required"}},
                status_code=400
            )
        if not _is_recipe_allowed(recipe_name):
            return _recipe_not_allowed_response(recipe_name)
        
        from praisonai import recipe
        result = await asyncio.to_thread(recipe.validate, recipe_name)
        
        status_code = 200 if result.valid else 400
        return JSONResponse(result.to_dict(), status_code=status_code)
    
    async def get_metrics(request: Request) -> Response:
        """GET /metrics - Prometheus metrics."""
        global _metrics_collector
        if _metrics_collector is None:
            _metrics_collector = MetricsCollector()
        
        content = _metrics_collector.get_prometheus_metrics()
        return Response(
            content=content,
            media_type="text/plain; version=0.0.4; charset=utf-8"
        )
    
    async def admin_reload(request: Request) -> JSONResponse:
        """POST /admin/reload - Hot reload recipe registry."""
        try:
            from praisonai import recipe

            def _reload():
                # Clear any cached recipes and reload
                if hasattr(recipe, '_recipe_cache'):
                    recipe._recipe_cache.clear()
                if hasattr(recipe, 'reload_registry'):
                    recipe.reload_registry()

            await asyncio.to_thread(_reload)
            
            return JSONResponse({
                "status": "reloaded",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            })
        except Exception as e:
            return JSONResponse(
                {"error": {"code": "reload_failed", "message": str(e)}},
                status_code=500
            )
    
    async def get_openapi(request: Request) -> JSONResponse:
        """GET /openapi.json - OpenAPI specification."""
        spec = get_openapi_spec(config)
        return JSONResponse(spec)
    
    # Build routes
    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/v1/recipes", list_recipes, methods=["GET"]),
        Route("/v1/recipes/run", run_recipe, methods=["POST"]),
        Route("/v1/recipes/stream", stream_recipe, methods=["POST"]),
        Route("/v1/recipes/validate", validate_recipe, methods=["POST"]),
        Route("/v1/recipes/{name}", describe_recipe, methods=["GET"]),
        Route("/v1/recipes/{name}/schema", get_schema, methods=["GET"]),
        Route("/openapi.json", get_openapi, methods=["GET"]),
    ]
    
    # Add optional endpoints
    if config.get("enable_metrics"):
        routes.append(Route("/metrics", get_metrics, methods=["GET"]))
    
    if config.get("enable_admin"):
        routes.append(Route("/admin/reload", admin_reload, methods=["POST"]))
    
    # Initialize metrics collector if enabled
    global _metrics_collector
    if config.get("enable_metrics"):
        _metrics_collector = MetricsCollector()
    
    # Create rate limiter if configured
    rate_limit = config.get("rate_limit", 0)
    rate_limiter = None
    if rate_limit > 0:
        rate_limiter = create_rate_limiter(rate_limit)
    
    # Get max request size
    max_request_size = config.get("max_request_size", DEFAULT_MAX_REQUEST_SIZE)
    
    # Exempt paths for rate limiting
    rate_limit_exempt = config.get("rate_limit_exempt_paths", DEFAULT_RATE_LIMIT_EXEMPT_PATHS)
    
    # Add CORS middleware if configured
    middleware = []
    cors_origins = config.get("cors_origins")
    if cors_origins:
        # Parse CORS configuration
        if isinstance(cors_origins, str):
            origins = [o.strip() for o in cors_origins.split(",")]
        else:
            origins = cors_origins
        
        middleware.append(
            Middleware(
                CORSMiddleware,
                allow_origins=origins,
                allow_methods=config.get("cors_methods", ["*"]),
                allow_headers=config.get("cors_headers", ["*"]),
                # Never pair credentials with a wildcard origin (matches
                # agentos/jobs servers): "*" always disables credentials.
                allow_credentials=bool(config.get("cors_credentials", False)) and "*" not in origins,
                max_age=config.get("cors_max_age", 600),
            )
        )
    
    # Add auth middleware if configured
    if auth_type != "none":
        auth_middleware = create_auth_middleware(
            auth_type,
            api_key=config.get("api_key"),
            jwt_secret=config.get("jwt_secret"),
        )
        if auth_middleware:
            middleware.append(Middleware(auth_middleware))
    
    # Create rate limit and size limit middleware
    from starlette.middleware.base import BaseHTTPMiddleware
    
    class RateLimitMiddleware(BaseHTTPMiddleware):
        """Rate limiting middleware."""
        
        async def dispatch(self, request, call_next):
            if rate_limiter is None:
                return await call_next(request)
            
            # Skip exempt paths
            if request.url.path in rate_limit_exempt:
                return await call_next(request)
            
            # Bucket only on an identity the auth layer has already validated,
            # never on a raw client-controlled header. Otherwise an attacker (or
            # any anonymous caller in auth modes 'none'/'jwt', where X-API-Key is
            # never validated) rotates X-API-Key per request and each value gets
            # its own bucket, defeating rate limiting entirely.
            user = getattr(request.state, "user", None)
            if user and isinstance(user, dict) and user.get("sub"):
                client_id = f"jwt:{user['sub']}"
            elif auth_type == "api-key":
                # Auth middleware has already validated the key for this mode,
                # so it is safe to use as a stable per-client bucket id.
                provided_key = request.headers.get("X-API-Key")
                client_id = f"apikey:{provided_key}" if provided_key else "anonymous"
            elif request.client:
                client_id = f"ip:{request.client.host}"
            else:
                client_id = "anonymous"
            
            allowed, retry_after = await rate_limiter.check_async(client_id)
            if not allowed:
                return JSONResponse(
                    {"error": {"code": "rate_limited", "message": "Too many requests"}},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)}
                )
            
            return await call_next(request)
    
    class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
        """Request size limit middleware."""
        
        async def dispatch(self, request, call_next):
            content_length = request.headers.get("content-length")
            if content_length and int(content_length) > max_request_size:
                return JSONResponse(
                    {"error": {"code": "request_too_large", "message": f"Request body too large. Max: {max_request_size} bytes"}},
                    status_code=413
                )
            return await call_next(request)
    
    class MetricsMiddleware(BaseHTTPMiddleware):
        """Metrics collection middleware."""
        
        async def dispatch(self, request, call_next):
            if _metrics_collector is None:
                return await call_next(request)
            
            start_time = time.time()
            response = await call_next(request)
            duration = time.time() - start_time
            
            _metrics_collector.record_request(
                path=request.url.path,
                method=request.method,
                status=response.status_code,
                duration=duration
            )
            
            return response
    
    # Add custom middleware (order matters - first added = outermost)
    if config.get("enable_metrics"):
        middleware.append(Middleware(MetricsMiddleware))
    
    if max_request_size > 0:
        middleware.append(Middleware(RequestSizeLimitMiddleware))
    
    if rate_limiter is not None:
        middleware.append(Middleware(RateLimitMiddleware))

    if auth_type == "none":
        # Keyless: refuse cross-site (foreign Origin) requests from web pages.
        from praisonaiagents.agent.origin_guard import guard_loopback_requests

        middleware.insert(0, Middleware(guard_loopback_requests, host=config.get("bind_host")))
    
    return Starlette(routes=routes, middleware=middleware)


def _request_options(body: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """Run options from a request; only the server config may set dangerous tools or policy."""
    options = dict(body.get("options") or {})
    options.pop("allow_dangerous_tools", None)
    options.pop("policy", None)
    if config.get("allow_dangerous_tools"):
        options["allow_dangerous_tools"] = True
    if config.get("policy"):
        options["policy"] = config["policy"]
    return options


def _per_worker_rate_limit(rate_limit: int, workers: int) -> int:
    """Split an aggregate per-minute limit across independent worker processes.

    The in-memory limiter is per-process, so N workers would otherwise permit
    ~N× the configured quota (each worker sees only the fraction of traffic the
    OS load-balances to it, yet enforces the full limit locally). Dividing the
    limit by the worker count keeps the *aggregate* rate close to the configured
    value. This is best-effort: a shared store (e.g. Redis) is required for exact
    cross-process enforcement, but that is out of scope for the built-in limiter.

    A floor of 1 is applied so a positive limit is never silently disabled.
    """
    if rate_limit <= 0 or workers <= 1:
        return rate_limit
    return max(1, rate_limit // workers)


def _app_factory():
    """Uvicorn app-factory used when ``serve(workers>1)`` spawns workers.

    Each worker is a fresh process, so the config is read back from the
    environment variable set by :func:`serve` rather than shared in memory.
    """
    from praisonai_code.cli.features._approval_bridge import apply_user_permissions, mark_served_to_others

    apply_user_permissions()  # this process did not start from the command line
    mark_served_to_others()
    raw = os.environ.get(_SERVE_CONFIG_ENV)
    config = json.loads(raw) if raw else {}
    return create_app(config)


def serve(
    host: str = "127.0.0.1",
    port: int = 8765,
    reload: bool = False,
    config: Optional[Dict[str, Any]] = None,
    workers: int = 1,
):
    """
    Start the recipe runner server.
    
    Args:
        host: Server host (default: 127.0.0.1)
        port: Server port (default: 8765)
        reload: Enable hot reload (default: False)
        config: Optional configuration dict
        workers: Number of worker processes (default: 1)
    """
    try:
        import uvicorn
    except ImportError:
        raise ImportError(
            "Serve dependencies not installed. Run: pip install praisonai[api]"
        )
    
    from praisonaiagents.agent.launch_security import require_bind_token

    cfg = config or {}
    require_bind_token(
        host,
        (cfg.get("auth") or "none") != "none"
        and (cfg.get("api_key") or cfg.get("jwt_secret") or os.environ.get("PRAISONAI_API_KEY")),
        server="praisonai recipe serve", hint="Use auth: api-key or jwt with a key",
    )

    # Initialize OpenTelemetry tracing if configured
    trace_exporter = (config or {}).get("trace_exporter", "none")
    if trace_exporter and trace_exporter != "none":
        _init_tracing(trace_exporter, config or {})
    
    # Workers > 1 requires reload=False
    if workers > 1 and reload:
        import warnings
        warnings.warn("Cannot use reload with multiple workers. Disabling reload.")
        reload = False

    if workers > 1:
        # uvicorn needs an import string (not a live app object) to spawn
        # multiple worker processes; passing the app object silently degrades
        # to a single worker. Hand it an app-factory import string and ship the
        # config to each worker via the environment.
        worker_config = {**(config or {}), "bind_host": host}
        # Each worker owns an independent in-memory limiter, so without this the
        # effective quota would be ~workers× the configured limit. Split the
        # aggregate limit across workers (best-effort) and warn that exact
        # cross-process enforcement needs a shared store.
        configured_limit = worker_config.get("rate_limit", 0) or 0
        if configured_limit > 0:
            import warnings
            per_worker = _per_worker_rate_limit(configured_limit, workers)
            worker_config["rate_limit"] = per_worker
            warnings.warn(
                "Recipe serve uses a per-process in-memory rate limiter; with "
                f"workers={workers} the configured rate_limit={configured_limit} "
                f"is split to {per_worker}/worker to approximate the aggregate "
                "limit. For exact cross-process limiting use a shared store "
                "(e.g. a reverse proxy or Redis-backed limiter).",
                stacklevel=2,
            )
        os.environ[_SERVE_CONFIG_ENV] = json.dumps(worker_config)
        uvicorn.run(
            "praisonai.recipe.serve:_app_factory",
            host=host,
            port=port,
            reload=False,
            workers=workers,
            factory=True,
        )
        return

    if reload:
        # Uvicorn needs an import string (not a live app object) to enable
        # reload; passing the instance silently drops reload. Reuse the same
        # app-factory + env-var config pattern as the multi-worker path above.
        os.environ[_SERVE_CONFIG_ENV] = json.dumps({**(config or {}), "bind_host": host})
        uvicorn.run(
            "praisonai.recipe.serve:_app_factory",
            host=host,
            port=port,
            reload=True,
            factory=True,
        )
        return

    from praisonai_code.cli.features._approval_bridge import mark_served_to_others
    from praisonaiagents.agent.origin_guard import guard_loopback_requests

    mark_served_to_others()
    uvicorn.run(guard_loopback_requests(create_app(config), host), host=host, port=port, reload=reload)


def _init_tracing(exporter: str, config: Dict[str, Any]):
    """Initialize OpenTelemetry tracing (lazy import)."""
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.resources import Resource
        
        resource = Resource.create({
            "service.name": config.get("service_name", "praisonai-recipe"),
            "service.version": _get_version(),
        })
        
        provider = TracerProvider(resource=resource)
        
        if exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
            endpoint = config.get("otlp_endpoint", "http://localhost:4317")
            span_exporter = OTLPSpanExporter(endpoint=endpoint)
        elif exporter == "jaeger":
            from opentelemetry.exporter.jaeger.thrift import JaegerExporter
            span_exporter = JaegerExporter(
                agent_host_name=config.get("jaeger_host", "localhost"),
                agent_port=config.get("jaeger_port", 6831),
            )
        elif exporter == "zipkin":
            from opentelemetry.exporter.zipkin.json import ZipkinExporter
            span_exporter = ZipkinExporter(
                endpoint=config.get("zipkin_endpoint", "http://localhost:9411/api/v2/spans")
            )
        else:
            return  # Unknown exporter
        
        provider.add_span_processor(BatchSpanProcessor(span_exporter))
        trace.set_tracer_provider(provider)
        
    except ImportError:
        import warnings
        warnings.warn(
            f"OpenTelemetry exporter '{exporter}' requested but dependencies not installed. "
            "Run: pip install opentelemetry-sdk opentelemetry-exporter-otlp"
        )


def _get_version() -> str:
    """Get PraisonAI version."""
    try:
        from praisonai.version import __version__
        return __version__
    except ImportError:
        return "unknown"
