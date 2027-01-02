"""
Serve CLI Feature Handler

Provides CLI commands for launching PraisonAI servers:
- praisonai serve agents - Launch agents as HTTP API
- praisonai serve recipe - Launch recipe runner
- praisonai serve mcp - Launch MCP server
- praisonai serve tools - Launch tools as MCP server
- praisonai serve a2a - Launch A2A server
- praisonai serve a2u - Launch A2U event stream server
- praisonai serve jobs - Launch async jobs API server
- praisonai serve unified - Launch unified server with all providers

All servers include the unified discovery endpoint at /__praisonai__/discovery.
"""

import os
import sys
import logging
import uuid
from typing import Any, Dict, List, Optional

# Upper bound on a single /agents query to avoid unbounded prompt payloads.
_MAX_QUERY_CHARS = 32_000


class ServeArgumentError(ValueError):
    """Raised when ``praisonai serve`` options cannot be parsed."""


def _query_from_body(body: Any) -> str:
    """Extract a bounded ``query``/``message`` string from a JSON request body."""
    from fastapi import HTTPException

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    query = body.get("query", "") or body.get("message", "")
    if not isinstance(query, str):
        raise HTTPException(status_code=400, detail="Invalid request")
    if len(query) > _MAX_QUERY_CHARS:
        raise HTTPException(status_code=413, detail="Query too long")
    return query


def _single_agent_yaml(yaml_path: str, agent_name: str) -> Optional[str]:
    """Return a YAML string scoped to one matching agent/role, or ``None``.

    When ``agent_name`` matches a defined agent/role in ``yaml_path`` (by exact
    key or by the disambiguated sanitized URL ID used by n8n export), return a
    filtered YAML document containing only that agent so
    ``POST /agents/{agent_name}`` runs just the requested agent through the
    standard ``AgentsGenerator`` pipeline (preserving tool_timeout, approval,
    guardrails, retry, and tool resolution).

    Returns ``None`` when ``agent_name`` does not match any defined agent (so
    legacy compatibility aliases keep running the full workflow) or when the
    YAML already defines at most one agent.
    """
    if not agent_name or not yaml_path:
        return None
    import copy
    import yaml
    from praisonaiagents.utils.text_file import open_text
    from praisonai_code.cli.features.n8n import _allocate_agent_url_ids

    with open_text(yaml_path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        return None

    agents_section = data.get("agents") if isinstance(data.get("agents"), dict) else {}
    roles_section = data.get("roles") if isinstance(data.get("roles"), dict) else {}

    ordered_keys = list(dict.fromkeys([*agents_section.keys(), *roles_section.keys()]))
    if len(ordered_keys) <= 1:
        return None

    matched_key: Optional[str] = None
    if agent_name in agents_section or agent_name in roles_section:
        matched_key = agent_name
    else:
        url_id_map = _allocate_agent_url_ids(ordered_keys)
        reverse_map = {url_id: raw_key for raw_key, url_id in url_id_map.items()}
        matched_key = reverse_map.get(agent_name.lower())

    if matched_key is None:
        return None

    filtered = copy.deepcopy(data)
    if isinstance(filtered.get("agents"), dict):
        if matched_key in filtered["agents"]:
            filtered["agents"] = {matched_key: filtered["agents"][matched_key]}
        else:
            filtered.pop("agents", None)
    if isinstance(filtered.get("roles"), dict):
        if matched_key in filtered["roles"]:
            filtered["roles"] = {matched_key: filtered["roles"][matched_key]}
        else:
            filtered.pop("roles", None)

    kept_task_ids: set[str] = set()
    for section_key in ("agents", "roles"):
        section = filtered.get(section_key)
        if isinstance(section, dict):
            entry = section.get(matched_key)
            if isinstance(entry, dict) and isinstance(entry.get("tasks"), dict):
                kept_task_ids.update(entry["tasks"].keys())
    for section_key in ("agents", "roles"):
        section = filtered.get(section_key)
        if isinstance(section, dict):
            entry = section.get(matched_key)
            if isinstance(entry, dict) and isinstance(entry.get("tasks"), dict):
                for task_cfg in entry["tasks"].values():
                    if isinstance(task_cfg, dict) and isinstance(task_cfg.get("context"), list):
                        task_cfg["context"] = [
                            c for c in task_cfg["context"] if c in kept_task_ids
                        ]

    if isinstance(filtered.get("steps"), list):
        kept_steps = [
            step for step in filtered["steps"]
            if step == matched_key
            or (isinstance(step, dict) and step.get("agent") == matched_key)
        ]
        filtered["steps"] = kept_steps if kept_steps else [{"agent": matched_key}]

    if isinstance(filtered.get("tasks"), dict):
        kept_tasks = {
            tid: tcfg for tid, tcfg in filtered["tasks"].items()
            if not isinstance(tcfg, dict)
            or tcfg.get("agent") in (None, matched_key)
        }
        if kept_tasks:
            filtered["tasks"] = kept_tasks
        else:
            filtered.pop("tasks", None)
    elif isinstance(filtered.get("tasks"), list):
        kept_tasks_list = [
            task for task in filtered["tasks"]
            if not isinstance(task, dict) or task.get("agent") in (None, matched_key)
        ]
        if kept_tasks_list:
            filtered["tasks"] = kept_tasks_list
        else:
            filtered.pop("tasks", None)

    return yaml.safe_dump(filtered, sort_keys=False)


def _log_error_id() -> str:
    """Log the active exception server-side and return its correlation id."""
    error_id = uuid.uuid4().hex
    logging.getLogger(__name__).exception("serve agents request failed [%s]", error_id)
    return error_id


def _internal_error():
    """500 response that never echoes exception text (paths, provider bodies,
    config) to clients; the cause is logged server-side under a correlation id."""
    from fastapi.responses import JSONResponse

    error_id = _log_error_id()
    return JSONResponse(
        {"error": "Internal server error", "error_id": error_id},
        status_code=500,
    )


def _classify_agents_exception(exc: Exception) -> Optional[Dict[str, Any]]:
    """Map provider failures to fixed HTTP payloads without internal details."""
    from praisonaiagents.errors import LLMError
    from praisonaiagents.llm.error_classifier import ErrorCategory, classify_error

    seen = set()
    current = exc
    while isinstance(current, Exception) and id(current) not in seen:
        seen.add(id(current))
        # Only consider explicit causes. A local error can have a provider
        # exception as implicit context simply because it was raised later.
        provider_error = (
            isinstance(current, LLMError)
            or (getattr(current, "status_code", None) is not None and hasattr(current, "response"))
            or any(
                cls.__name__ in {"AuthenticationError", "PermissionDeniedError", "RateLimitError", "NotFoundError"}
                for cls in type(current).__mro__
            )
        )
        if not provider_error:
            current = current.__cause__
            continue

        message = str(current).lower()
        context = current.__context__
        if (
            type(current).__module__.startswith("litellm.")
            and type(context).__module__.startswith("litellm.")
            and getattr(current, "status_code", None) == 404
            and getattr(context, "status_code", None) == 404
        ):
            # LiteLLM can drop the provider code while wrapping a 404. Use the
            # underlying 404 only to recover model-specific details, so a
            # missing endpoint or other resource does not imply model gating.
            message += " " + str(context).lower()
        if (
            getattr(current, "code", None) == "model_not_found"
            or getattr(current, "error_category", None) == "model_not_found"
            or "model_not_found" in message
            or "does not have access to model" in message
            or ("the model `" in message and "does not exist" in message)
        ):
            return {
                "status": 502,
                "code": "model_not_entitled",
                "error": (
                    "Configured LLM model is unavailable for this API key. "
                    "Set llm: in agents.yaml or PRAISONAI_MODEL to a model your project can use."
                ),
            }

        category = classify_error(current)
        if category == ErrorCategory.AUTH:
            return {
                "status": 502,
                "code": "auth",
                "error": "Authentication failed for the configured LLM provider",
            }
        if category == ErrorCategory.RATE_LIMIT:
            return {
                "status": 503,
                "code": "rate_limit",
                "error": "LLM provider rate limit exceeded",
            }
        current = current.__cause__

    return None


def _agents_invoke_error(exc: Exception):
    """HTTP response for ``POST /agents`` failures: classified when possible,
    otherwise opaque 500. Always logs the real cause under ``error_id``."""
    from fastapi.responses import JSONResponse

    classified = _classify_agents_exception(exc)
    if classified is None:
        return _internal_error()

    error_id = _log_error_id()
    return JSONResponse(
        {
            "error": classified["error"],
            "code": classified["code"],
            "error_id": error_id,
        },
        status_code=classified["status"],
    )


_LOCALHOST_HOSTS = {"127.0.0.1", "localhost", "::1"}

# Env var carrying the JSON-serialised {"builder": name, "config": {...}} used by
# ``_serve_app_factory`` when ``serve --reload`` hands uvicorn an import string
# instead of a live app object (uvicorn silently drops reload for instances).
_SERVE_RELOAD_ENV = "PRAISONAI_SERVE_RELOAD_SPEC"


def _serve_app_factory() -> Any:
    """Uvicorn app-factory for ``praisonai serve --reload``.

    Uvicorn requires an import string (not a live app object) to enable reload;
    passing an instance silently disables it. ``_run_server`` serialises the
    chosen app-builder + parsed config into :data:`_SERVE_RELOAD_ENV` and hands
    uvicorn ``"praisonai.cli.features.serve:_serve_app_factory"`` so reload
    actually works.
    """
    import json

    raw = os.environ.get(_SERVE_RELOAD_ENV)
    if not raw:
        raise RuntimeError(
            "_serve_app_factory called without a reload spec; "
            "_run_server must set it before enabling reload."
        )
    from praisonai_code.cli.features._approval_bridge import apply_user_permissions, mark_served_to_others

    apply_user_permissions()  # this process did not start from the command line
    mark_served_to_others()
    spec = json.loads(raw)
    handler = ServeHandler()
    builder = getattr(handler, spec["builder"])
    from praisonaiagents.agent.origin_guard import guard_loopback_requests

    return guard_loopback_requests(builder(spec["config"]), spec["config"].get("host"))


def _install_api_key_middleware(
    app: Any,
    api_key: Optional[str],
    public_paths: Optional[set] = None,
) -> None:
    """Enforce --api-key; a keyless app refuses cross-site (foreign Origin) requests."""
    if not api_key:
        from praisonaiagents.agent.origin_guard import guard_loopback_requests

        app.add_middleware(guard_loopback_requests, host=None)
        return

    from praisonai._api_auth import build_api_key_middleware

    public = public_paths or {"/health", "/", "/.well-known/agent.json", "/.well-known/agent-card.json"}

    app.add_middleware(build_api_key_middleware(api_key, public))


def _a2a_card(request: Any, config: Dict[str, Any], port: int, api_key: Optional[str],
              name: str, description: str) -> Dict[str, Any]:
    """The A2A agent card of a server whose ``POST /a2a`` does not stream."""
    from praisonaiagents.ui.a2a.types import (
        AgentCapabilities, AgentCard, HTTPAuthSecurityScheme, SecurityScheme,
    )
    from praisonaiagents.ui.a2a.wire import card_to_wire

    host = config.get("host", "localhost")
    if host in ("0.0.0.0", "::"):  # listens everywhere: name the address the client used
        url = f"{str(request.base_url).rstrip('/')}/a2a"
    else:
        url = f"http://{host}:{config.get('port', port)}/a2a"
    return card_to_wire(AgentCard(
        name=name,
        description=description,
        version="1.0.0",
        url=url,
        capabilities=AgentCapabilities(),
        security_schemes={"bearer": SecurityScheme(http=HTTPAuthSecurityScheme(scheme="bearer"))}
        if api_key else None,
        security=[{"bearer": []}] if api_key else None,
    ))


def _require_key(host: str, api_key: Optional[str], command: str, setting: str) -> None:
    """Shared bind guard; keeps the CLI's SystemExit for a keyless public bind."""
    from praisonaiagents.agent.launch_security import require_bind_token

    try:
        require_bind_token(host, api_key, server=f"praisonai serve {command}", hint=f"Set {setting}")
    except ValueError as e:
        raise SystemExit(str(e)) from None


class ServeHandler:
    """
    CLI handler for serve operations.
    
    Commands:
    - agents: Launch agents as HTTP API
    - recipe: Launch recipe runner
    - mcp: Launch MCP server
    - tools: Launch tools as MCP server
    - a2a: Launch A2A server
    - a2u: Launch A2U event stream server
    - jobs: Launch async jobs API server
    - unified: Launch unified server
    """
    
    EXIT_SUCCESS = 0
    EXIT_GENERAL_ERROR = 1
    EXIT_VALIDATION_ERROR = 2
    
    DEFAULT_HOST = "127.0.0.1"
    DEFAULT_PORT = 8765
    
    def __init__(self):
        """Initialize the handler."""
        pass
    
    def handle(self, args: List[str]) -> int:
        """
        Handle serve subcommand.
        
        Args:
            args: Command arguments
            
        Returns:
            Exit code
        """
        if not args:
            self._print_help()
            return self.EXIT_SUCCESS
        
        command = args[0]
        remaining = args[1:]
        
        commands = {
            "agents": self.cmd_agents,
            "recipe": self.cmd_recipe,
            "mcp": self.cmd_mcp,
            "tools": self.cmd_tools,
            "a2a": self.cmd_a2a,
            "a2u": self.cmd_a2u,
            "jobs": self.cmd_jobs,
            "unified": self.cmd_unified,
            "help": lambda _: self._print_help() or self.EXIT_SUCCESS,
            "--help": lambda _: self._print_help() or self.EXIT_SUCCESS,
            "-h": lambda _: self._print_help() or self.EXIT_SUCCESS,
        }
        
        if command in commands:
            try:
                return commands[command](remaining)
            except ServeArgumentError as e:
                self._print_error(str(e))
                return self.EXIT_VALIDATION_ERROR
        else:
            self._print_error(f"Unknown command: {command}")
            self._print_help()
            return self.EXIT_GENERAL_ERROR
    
    def _print_help(self):
        """Print help message."""
        help_text = """
[bold cyan]PraisonAI Serve[/bold cyan]

Launch PraisonAI servers with unified discovery support.

[bold]Usage:[/bold]
  praisonai serve <command> [options]

[bold]Commands:[/bold]
  agents            Launch agents as HTTP API
  recipe            Launch recipe runner server
  mcp               Launch MCP server (HTTP mode)
  tools             Launch tools as MCP server
  a2a               Launch A2A protocol server
  a2u               Launch A2U event stream server
  jobs              Launch async jobs API server
  unified           Launch unified server with all providers

[bold]Common Options:[/bold]
  --host <host>     Server host (default: 127.0.0.1)
  --port <port>     Server port (default: 8765)
  --reload          Enable hot reload
  --api-key <key>   API key for authentication

[bold]Agents Options:[/bold]
  --file <path>     Agents YAML file (default: agents.yaml)
  --path <path>     API endpoint path (default: /agents)

[bold]Recipe Options:[/bold]
  --config <path>   Config file path (serve.yaml)
  --preload         Preload all recipes

[bold]MCP Options:[/bold]
  --transport       Transport type: http, sse (default: http)

[bold]Examples:[/bold]
  praisonai serve agents --file agents.yaml --port 8000
  praisonai serve recipe --port 8765
  praisonai serve mcp --transport http --port 8080
  praisonai serve tools --port 8081
  praisonai serve a2a --port 8082
  praisonai serve jobs --port 8005
  praisonai serve unified --port 8765

[bold]Jobs Options:[/bold]
  --port <port>     Server port (default: 8005)
  --db <path>       SQLite path for job persistence (PRAISONAI_JOBS_DB_PATH)

[bold]Discovery:[/bold]
  All servers expose /__praisonai__/discovery for unified endpoint discovery.

[bold]A2UI / AG-UI rendering:[/bold]
  For live A2UI surfaces in a web UI, use PraisonAIUI (POST /agui SSE + /api/surfaces):
    pip install praisonaiui praisonaiagents[a2ui]
  See docs: Integrate A2UI with Your Frontend.
  Use `praisonai endpoints` to interact with any server.
"""
        self._print_rich(help_text)
    
    def _print_rich(self, text: str):
        """Print with rich formatting if available."""
        try:
            from rich import print as rprint
            rprint(text)
        except ImportError:
            import re
            plain = re.sub(r'\[/?[^\]]+\]', '', text)
            print(plain)
    
    def _print_error(self, message: str):
        """Print error message."""
        try:
            from rich import print as rprint
            from rich.markup import escape
            rprint(f"[red]Error: {escape(str(message))}[/red]")
        except ImportError:
            print(f"Error: {message}", file=sys.stderr)
    
    def _print_success(self, message: str):
        """Print success message."""
        try:
            from rich import print as rprint
            from rich.markup import escape
            rprint(f"[green]✓ {escape(str(message))}[/green]")
        except ImportError:
            print(f"✓ {message}")
    
    def _parse_args(self, args: List[str], spec: Dict[str, Any]) -> Dict[str, Any]:
        """Parse and validate ``--key value`` and ``--key=value`` options."""
        result = {key: details.get("default") for key, details in spec.items()}
        tokens = iter(args)
        for arg in tokens:
            if not arg.startswith("--"):
                raise ServeArgumentError("unexpected positional argument")

            name, separator, value = arg[2:].partition("=")
            key = name.replace("-", "_")
            if key not in spec:
                raise ServeArgumentError(f"unrecognized option: --{name}")
            option = spec[key]
            if option.get("flag"):
                if separator:
                    raise ServeArgumentError(f"option --{name} does not take a value")
                result[key] = True
                continue

            if not separator:
                value = next(tokens, None)
                if value is None or value.startswith("--"):
                    raise ServeArgumentError(f"option --{name} expects a value")
            if option.get("type") == "int":
                try:
                    value = int(value)
                except ValueError:
                    raise ServeArgumentError(
                        f"option --{name}: invalid int value: {value!r}"
                    ) from None
            result[key] = value
        return result

    def cmd_agents(self, args: List[str]) -> int:
        """Launch agents as HTTP API."""
        spec = {
            "file": {"default": "agents.yaml"},
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": self.DEFAULT_PORT, "type": "int"},
            "path": {"default": "/agents"},
            "reload": {"flag": True, "default": False},
            "api_key": {"default": None},
        }
        parsed = self._parse_args(args, spec)
        
        # Check if agents file exists
        if not os.path.exists(parsed["file"]):
            self._print_error(f"Agents file not found: {parsed['file']}")
            return self.EXIT_VALIDATION_ERROR
        
        try:
            self._print_success(f"Starting agents server on {parsed['host']}:{parsed['port']}")
            print(f"  Agents file: {parsed['file']}")
            print(f"  Endpoint: {parsed['path']}")
            print("  Discovery: /__praisonai__/discovery")
            
            # Run server. Pass a lazy builder so the app is built once: the
            # non-reload path builds it here; the reload path rebuilds it in the
            # worker process from reload_spec (so we don't build+discard here).
            self._run_server(
                None,
                parsed["host"],
                parsed["port"],
                parsed["reload"],
                reload_spec={"builder": "_create_agents_app", "config": parsed},
                app_builder=lambda: self._create_agents_app(parsed),
            )
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            print("Install with: pip install praisonai[api]")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
        
        return self.EXIT_SUCCESS
    
    def _create_agents_app(self, config: Dict[str, Any]) -> Any:
        """Create FastAPI app for agents."""
        from contextlib import asynccontextmanager

        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import JSONResponse
        from pydantic import BaseModel, Field, model_validator
        
        from praisonai.endpoints.discovery import (
            create_discovery_document,
            EndpointInfo,
            ProviderInfo,
        )
        from praisonai.endpoints.server import add_discovery_routes
        
        # Validate the agents YAML parses (file existence already checked in
        # cmd_agents); the cached generator re-reads it at startup. Capture the
        # YAML-declared framework so the cached generator honours it (crewai,
        # autogen, ...) instead of being pinned to praisonai; None -> registry
        # default, matching praisonai.run/arun.
        import yaml
        from praisonaiagents.utils.text_file import open_text
        with open_text(config["file"]) as f:
            _yaml_config = yaml.safe_load(f) or {}
        yaml_framework = _yaml_config.get("framework")

        # Security: POST /agents can drive YAML-defined tools (execute_command,
        # write_file, ...) through the LLM tool-calling loop. Refuse to bind a
        # non-localhost host without an API key, mirroring jobs/server.py.
        host = config.get("host", self.DEFAULT_HOST)
        api_key = config.get("api_key") or os.environ.get("PRAISONAI_SERVE_API_KEY")
        _require_key(host, api_key, "agents", "--api-key (or PRAISONAI_SERVE_API_KEY)")

        # Create discovery document
        discovery = create_discovery_document(server_name="praisonai-agents")
        discovery.add_provider(ProviderInfo(
            type="agents-api",
            name="Agents API",
            description="Agent HTTP API endpoints",
            capabilities=["invoke", "health"],
        ))

        # Cache one AgentsGenerator at startup, but only to keep its *immutable*
        # heavy pieces warm: the resolved adapter, config_list, tool resolver and
        # tool-timeout thread pool. Each request then builds a cheap per-request
        # generator that borrows those pieces and carries its own cli_config, so
        # concurrent requests never share mutable state and are not serialised
        # behind a lock. The cached generator owns (and later shuts down) the
        # borrowed executor; per-request generators treat it as borrowed.
        import asyncio

        @asynccontextmanager
        async def _agents_lifespan(app):
            gen = None
            try:
                from praisonai._entrypoint import _resolve_run_inputs
                from praisonai.agents_generator import AgentsGenerator
                adapter, config_list = await asyncio.to_thread(
                    _resolve_run_inputs, yaml_framework
                )
                gen = AgentsGenerator(
                    agent_file=config["file"],
                    framework=adapter.name,
                    config_list=config_list,
                    adapter=adapter,
                )
            except Exception as e:
                logging.getLogger(__name__).warning(
                    f"Could not cache AgentsGenerator, falling back to per-request "
                    f"runs: {e}"
                )
            app.state.generator = gen
            try:
                yield
            finally:
                if gen is not None:
                    gen.close()

        # Create app
        app = FastAPI(
            title="PraisonAI Agents API",
            description="HTTP API for PraisonAI Agents",
            lifespan=_agents_lifespan,
        )
        
        # Add discovery routes
        add_discovery_routes(app, discovery)
        
        # Mount agent_invoke router for n8n integration. We intentionally do NOT
        # seed the registry with hand-rolled PraisonAgent instances built from raw
        # YAML: that path silently dropped tool_timeout/approval/guardrails/retry.
        # Both /agents routes now run the cached AgentsGenerator instead, so a
        # single YAML -> agent lowering applies uniformly.
        try:
            from praisonai.api import agent_invoke
            # Only mount router if FastAPI is available and router exists
            if getattr(agent_invoke, 'FASTAPI_AVAILABLE', False) and hasattr(agent_invoke, 'router'):
                app.include_router(agent_invoke.router)
            else:
                logging.getLogger(__name__).warning("FastAPI not available, agent_invoke router not mounted")
            
        except ImportError as e:
            logging.getLogger(__name__).warning(f"Could not load agent invoke router: {e}")
        
        # Request model. ``message`` is an alias for ``query`` (same as
        # ``_query_from_body`` / POST /agents/{name}). ``agent`` is accepted for
        # backward/n8n compatibility but is not used to select a single role:
        # POST /agents runs the full YAML workflow through the cached generator
        # (see invoke_agents).
        class AgentQuery(BaseModel):
            query: str = Field("", max_length=_MAX_QUERY_CHARS)
            message: Optional[str] = Field(None, max_length=_MAX_QUERY_CHARS)
            agent: Optional[str] = Field(None, max_length=256)  # Accepted for compatibility; ignored

            @model_validator(mode="before")
            @classmethod
            def _ignore_unused_message(cls, data: Any) -> Any:
                if isinstance(data, dict) and "message" in data:
                    query, message = data.get("query"), data["message"]
                    # A legacy request with an explicit blank query runs the YAML
                    # default unless message is valid alias text.
                    if isinstance(query, str) and (
                        query or not isinstance(message, str) or len(message) > _MAX_QUERY_CHARS
                    ):
                        data = data.copy()
                        data.pop("message")
                return data

            @model_validator(mode="after")
            def _require_query_or_message(self):
                if "query" not in self.model_fields_set and self.message is None:
                    raise ValueError("Either 'query' or 'message' is required")
                return self

            @property
            def resolved_query(self) -> str:
                return self.query or self.message or ""
        
        # Create endpoint for agents
        path = config["path"]
        
        async def _run_query(
            request: Request,
            query: str,
            agent_name: Optional[str] = None,
        ) -> str:
            """Run a query on a per-request generator that borrows the cached
            generator's warm, immutable pieces (adapter, config_list, tool
            resolver, tool-timeout pool) while carrying its own cli_config. This
            keeps the same YAML -> agent lowering (ToolResolver, tool_timeout,
            approval, guardrails, retry) without sharing mutable state, so
            concurrent requests are not serialised. Falls back to praisonai.arun
            if the cached prep is unavailable."""
            cached = getattr(request.app.state, "generator", None)
            cli_cfg = {"topic": query} if query else None
            filtered_yaml = (
                await asyncio.to_thread(_single_agent_yaml, config["file"], agent_name)
                if agent_name
                else None
            )
            if cached is not None:
                from praisonai.agents_generator import AgentsGenerator
                gen = AgentsGenerator(
                    agent_file=cached.agent_file,
                    agent_yaml=filtered_yaml,
                    framework=cached.framework,
                    config_list=cached.config_list,
                    adapter=cached._adapter,
                    adapter_registry=cached._adapter_registry,
                    tool_resolver=cached.tool_resolver,
                    tool_timeout_executor=cached._get_tool_timeout_executor(),
                    cli_config=cli_cfg,
                )
                # Delegate the timeout thread-pool lifecycle to the cached owner:
                # per-request generators borrow the pool, so leak accounting and
                # recycling must happen on the owner (whose _leaked_workers is
                # actually watched). Wiring the wrapper factory/leak callback to
                # the cached generator keeps a stuck sync tool from silently
                # exhausting the shared pool across requests.
                gen._get_tool_timeout_executor = cached._get_tool_timeout_executor
                gen._note_leaked_worker = cached._note_leaked_worker
                gen._timeout_owner_key = cached._timeout_owner_key
                return await gen.agenerate_crew_and_kickoff()
            # Fallback: build a one-shot generator via the native async entrypoint.
            # framework=None lets arun honour the YAML-declared framework (or the
            # registry default), matching the cached generator above.
            import praisonai
            arun_kwargs: Dict[str, Any] = {
                "agent_file": config["file"],
                "framework": yaml_framework,
                "cli_config": cli_cfg,
            }
            if filtered_yaml is not None:
                arun_kwargs["agent_yaml"] = filtered_yaml
            return await praisonai.arun(**arun_kwargs)

        @app.post(path)
        async def invoke_agents(request: Request, query_data: AgentQuery = None):
            """Invoke agents with a query."""
            if query_data is None:
                try:
                    body = await request.json()
                except Exception:
                    raise HTTPException(status_code=400, detail="Invalid request")
                query = _query_from_body(body)
            else:
                query = query_data.resolved_query

            try:
                result = await _run_query(request, query)
                return {"response": result}
            except Exception as exc:
                return _agents_invoke_error(exc)

        # Add /agents/{agent_name} endpoint for n8n and per-agent invocation.
        # When ``agent_name`` matches a defined agent/role in the served YAML
        # (exact key or disambiguated sanitized URL ID), only that agent runs
        # through the same AgentsGenerator pipeline (preserving tool_timeout,
        # approval, guardrails, retry, and tool resolution). Unknown names fall
        # back to running the full workflow for backward compatibility.
        @app.post("/agents/{agent_name}")
        async def invoke_single_agent(agent_name: str, request: Request):
            """Invoke a defined agent from the served YAML, or the full workflow fallback."""
            try:
                body = await request.json()
            except Exception:
                raise HTTPException(status_code=400, detail="Invalid request")
            query = _query_from_body(body)

            if not query:
                raise HTTPException(status_code=400, detail="No query or message provided")

            try:
                result = await _run_query(request, query, agent_name=agent_name)
                return {"response": str(result)}
            except Exception as exc:
                return _agents_invoke_error(exc)
        
        # Add endpoint to discovery
        discovery.add_endpoint(EndpointInfo(
            name=path.lstrip("/"),
            description="Invoke agents workflow",
            provider_type="agents-api",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "message": {"type": "string", "description": "Alias for query"},
                    "agent": {"type": "string", "description": "Accepted for compatibility; ignored"},
                },
            },
            streaming=["none"],
        ))
        
        discovery.add_endpoint(EndpointInfo(
            name="agents/{agent_name}",
            description=(
                "Invoke a specific agent defined in the served YAML "
                "(falls back to the full agents workflow for unmatched names)"
            ),
            provider_type="agents-api",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "message": {"type": "string", "description": "Alias for query"},
                },
            },
            streaming=["none"],
        ))
        
        # Root endpoint. The YAML-backed workflow is served on ``path`` and its
        # ``/{agent_name}`` alias. The mounted n8n router
        # (/api/v1/agents/{agent_id}/invoke) resolves only agents added via
        # register_agent(); it is not seeded from the served YAML, so it is
        # advertised separately to avoid implying YAML roles are invokable there.
        @app.get("/")
        async def root():
            return {
                "message": "PraisonAI Agents API",
                "endpoints": [path, "/agents/{agent_name}"],
                "registry_api": "/api/v1/agents/{agent_id}/invoke",
                "discovery": "/__praisonai__/discovery",
            }

        # Enforce the resolved key (flag or PRAISONAI_SERVE_API_KEY). No-ops only
        # for a keyless localhost bind; non-localhost keyless binds already raised.
        _install_api_key_middleware(app, api_key)
        
        return app
    
    def cmd_recipe(self, args: List[str]) -> int:
        """Launch recipe runner server via WebSocketGateway."""
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": self.DEFAULT_PORT, "type": "int"},
            "recipe": {"default": None},
            # Preserve the legacy options advertised by the wrapper and Code CLI.
            "config": {"default": None},
            "preload": {"flag": True, "default": False},
            "reload": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)
        
        recipe_name = parsed.get("recipe")
        if not recipe_name:
            self._print_error("A recipe name is required (e.g. --recipe my-recipe)")
            return self.EXIT_VALIDATION_ERROR
            
        try:
            self._print_success(f"Starting recipe gateway on {parsed['host']}:{parsed['port']}")
            from praisonai_bot.cli.features.recipe_gateway import run_recipe_gateway

            return run_recipe_gateway(
                host=parsed["host"],
                port=parsed["port"],
                recipe_name=recipe_name,
            )
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            print("Install with: pip install praisonai[gateway]")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_mcp(self, args: List[str]) -> int:
        """Launch MCP server (DEPRECATED - use 'praisonai mcp serve' instead)."""
        import sys
        
        # Print deprecation warning
        print("\n[yellow]⚠ DEPRECATION WARNING:[/yellow]", file=sys.stderr)
        print("[yellow]'praisonai serve mcp' is deprecated and will be removed in a future version.[/yellow]", file=sys.stderr)
        print("[yellow]Please use 'praisonai mcp serve' instead.[/yellow]\n", file=sys.stderr)
        
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": 8080, "type": "int"},
            "transport": {"default": "http-stream"},
        }
        parsed = self._parse_args(args, spec)

        # Redirect to new MCP server CLI
        try:
            from praisonai.mcp_server.cli import handle_mcp_command

            new_args = ["serve"]
            new_args.extend(["--host", parsed["host"]])
            new_args.extend(["--port", str(parsed["port"])])
            new_args.extend(["--transport", parsed["transport"]])
            
            return handle_mcp_command(new_args)
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_tools(self, args: List[str]) -> int:
        """Launch tools as MCP server (DEPRECATED - use 'praisonai mcp serve' instead)."""
        import sys
        
        # Print deprecation warning
        print("\n[yellow]⚠ DEPRECATION WARNING:[/yellow]", file=sys.stderr)
        print("[yellow]'praisonai serve tools' is deprecated and will be removed in a future version.[/yellow]", file=sys.stderr)
        print("[yellow]Please use 'praisonai mcp serve' instead.[/yellow]\n", file=sys.stderr)
        
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": 8080, "type": "int"},
        }
        parsed = self._parse_args(args, spec)

        # Redirect to new MCP server CLI
        try:
            from praisonai.mcp_server.cli import handle_mcp_command

            new_args = ["serve"]
            new_args.extend(["--host", parsed["host"]])
            new_args.extend(["--port", str(parsed["port"])])
            new_args.extend(["--transport", "http-stream"])
            
            return handle_mcp_command(new_args)
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
    
    def cmd_a2a(self, args: List[str]) -> int:
        """Launch A2A protocol server."""
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": 8082, "type": "int"},
            "file": {"default": "agents.yaml"},
            "api_key": {"default": None},
        }
        parsed = self._parse_args(args, spec)

        if not os.path.exists(parsed["file"]):
            self._print_error(f"Agents file not found: {parsed['file']}")
            return self.EXIT_VALIDATION_ERROR

        try:
            self._print_success(f"Starting A2A server on {parsed['host']}:{parsed['port']}")
            print(f"  Agents file: {parsed['file']}")
            print("  Agent Card: /.well-known/agent.json")
            print("  Discovery: /__praisonai__/discovery")
            
            app = self._create_a2a_app(parsed)
            self._run_server(app, parsed["host"], parsed["port"], False)
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
        
        return self.EXIT_SUCCESS

    @staticmethod
    def _yaml_query_runner(agents_file: str) -> Any:
        """Return ``async run(query) -> str`` executing the agents YAML workflow."""
        import yaml
        from praisonaiagents.utils.text_file import open_text
        with open_text(agents_file) as f:
            yaml_framework = (yaml.safe_load(f) or {}).get("framework")

        async def run(query: str) -> str:
            import praisonai
            result = await praisonai.arun(
                agent_file=agents_file,
                framework=yaml_framework,
                cli_config={"topic": query} if query else None,
            )
            # The text of a failed workflow is a str that says so (workflow_status).
            return result if isinstance(result, str) else str(result)

        return run

    @staticmethod
    def _published_runner(run_query: Any) -> Any:
        """Return ``run_query``, reporting its runs to the A2U event stream."""
        from praisonai.endpoints import a2u_server

        a2u_server.publish_agent_events()

        async def run(query: str) -> str:
            failed, run_id = True, uuid.uuid4().hex[:12]
            token = a2u_server.current_run_id.set(run_id)
            try:
                answer = await run_query(query)
                failed = getattr(answer, "workflow_status", None) == "failed"
            finally:
                a2u_server.current_run_id.reset(token)
                if failed:  # the details are not for every client of the stream
                    a2u_server.emit_agent_error("agents", "Agent invocation failed", run_id=run_id)
            if failed:
                return answer
            a2u_server.emit_agent_response("agents", answer, run_id=run_id)
            a2u_server.emit_agent_completed("agents", answer, run_id=run_id)
            return answer

        return run

    @staticmethod
    def _add_a2a_route(app: Any, run_query: Any) -> None:
        """Mount ``POST /a2a`` backed by ``run_query``.

        ``SendMessage`` is answered as A2A 1.0 says, ``message/send`` as before.
        """
        from fastapi import Request

        @app.post("/a2a")
        async def a2a_endpoint(request: Request, request_data: dict):
            """Handle A2A JSON-RPC requests."""
            from praisonaiagents.ui.a2a import wire

            method = request_data.get("method")
            params = request_data.get("params", {})
            request_id = request_data.get("id")

            if method not in ("SendMessage", "message/send"):
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            version = request.headers.get("A2A-Version") or request.query_params.get("A2A-Version")
            if not wire.is_supported_version(version):
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": wire.VERSION_NOT_SUPPORTED,
                        "message": f"A2A version not supported: {version}",
                    },
                }

            message = params.get("message") if isinstance(params, dict) else None
            parts = message.get("parts") if isinstance(message, dict) else None
            text = "".join(
                p["text"] for p in (parts if isinstance(parts, list) else [])
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
            if not text:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": f"{method} requires a text part"},
                }
            if len(text) > _MAX_QUERY_CHARS:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32602, "message": "Query too long"},
                }
            try:
                reply = await run_query(text)
            except Exception:
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32603,
                        "message": "Internal server error",
                        "data": {"error_id": _log_error_id()},
                    },
                }
            if method == "SendMessage":
                answer = {
                    "messageId": f"msg-{uuid.uuid4().hex[:12]}",
                    "contextId": message.get("contextId") or f"ctx-{uuid.uuid4().hex[:12]}",
                    "role": "ROLE_AGENT",
                    "parts": [{"text": reply}],
                }
            else:
                answer = {"role": "assistant", "parts": [{"type": "text", "text": reply}]}
            return {"jsonrpc": "2.0", "id": request_id, "result": {"message": answer}}

    @staticmethod
    def _resolve_api_key(config: Dict[str, Any], command: str) -> Optional[str]:
        """Require an API key for non-localhost binds of agent-driving servers."""
        api_key = config.get("api_key") or os.environ.get("PRAISONAI_SERVE_API_KEY")
        _require_key(config.get("host", ServeHandler.DEFAULT_HOST), api_key, command,
                     "--api-key (or PRAISONAI_SERVE_API_KEY)")
        return api_key

    def _create_a2a_app(self, config: Dict[str, Any]) -> Any:
        """Create FastAPI app for A2A server."""
        from fastapi import FastAPI, Request

        from praisonai.endpoints.discovery import (
            create_discovery_document,
            EndpointInfo,
            ProviderInfo,
        )
        from praisonai.endpoints.server import add_discovery_routes

        # POST /a2a runs the YAML workflow (and its tools); gate non-localhost.
        api_key = self._resolve_api_key(config, "a2a")
        run_query = self._yaml_query_runner(config["file"])

        discovery = create_discovery_document(server_name="praisonai-a2a")
        discovery.add_provider(ProviderInfo(
            type="a2a",
            name="A2A Protocol",
            description="Agent-to-Agent communication",
            capabilities=["agent-card", "message-send"],
        ))
        
        app = FastAPI(
            title="PraisonAI A2A Server",
            description="A2A protocol server",
        )
        
        add_discovery_routes(app, discovery)
        
        # Agent card
        @app.get("/.well-known/agent-card.json")
        @app.get("/.well-known/agent.json")
        async def agent_card(request: Request):
            """Return agent card for A2A discovery."""
            return _a2a_card(request, config, 8082, api_key, "PraisonAI Agent",
                             "PraisonAI Agent via A2A protocol")
        
        @app.get("/status")
        async def status():
            """Return server status."""
            return {"status": "ok", "name": "PraisonAI A2A", "version": "1.0.0"}

        self._add_a2a_route(app, run_query)

        discovery.add_endpoint(EndpointInfo(
            name="a2a",
            description="A2A protocol endpoint",
            provider_type="a2a",
            streaming=["sse"],
        ))
        
        @app.get("/")
        async def root():
            return {
                "message": "PraisonAI A2A Server",
                "agent_card": "/.well-known/agent.json",
                "discovery": "/__praisonai__/discovery",
            }

        _install_api_key_middleware(
            app, api_key,
            {"/", "/status", "/.well-known/agent.json", "/.well-known/agent-card.json"},
        )

        return app
    
    def cmd_a2u(self, args: List[str]) -> int:
        """Launch A2U event stream server."""
        import os
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": 8083, "type": "int"},
        }
        parsed = self._parse_args(args, spec)
        host = parsed["host"]
        try:
            _require_key(host, os.environ.get("A2U_AUTH_TOKEN"), "a2u", "A2U_AUTH_TOKEN")
        except SystemExit as e:
            self._print_error(str(e))
            return 4  # POLICY_DENIED
        
        try:
            self._print_success(f"Starting A2U server on {parsed['host']}:{parsed['port']}")
            print("  Events: /a2u/events/<stream>")
            print("  Discovery: /__praisonai__/discovery")
            print("  This server runs no agents. For the events of your agents, use:")
            print("  praisonai serve unified --file agents.yaml")
            
            app = self._create_a2u_app(parsed)
            self._run_server(app, parsed["host"], parsed["port"], False)
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
        
        return self.EXIT_SUCCESS
    
    def _create_a2u_app(self, config: Dict[str, Any]) -> Any:
        """Create FastAPI app for A2U server."""
        from fastapi import FastAPI
        
        from praisonai.endpoints.discovery import (
            create_discovery_document,
            EndpointInfo,
            ProviderInfo,
        )
        from praisonai.endpoints.server import add_discovery_routes
        from praisonai.endpoints.a2u_server import create_a2u_routes
        
        discovery = create_discovery_document(server_name="praisonai-a2u")
        discovery.add_provider(ProviderInfo(
            type="a2u",
            name="A2U Event Stream",
            description="Agent-to-User event streaming",
            capabilities=["subscribe", "stream"],
        ))
        
        app = FastAPI(
            title="PraisonAI A2U Server",
            description="A2U event stream server",
        )
        
        add_discovery_routes(app, discovery)
        create_a2u_routes(app)
        
        discovery.add_endpoint(EndpointInfo(
            name="events",
            description="Agent event stream",
            provider_type="a2u",
            streaming=["sse"],
        ))
        
        @app.get("/")
        async def root():
            return {
                "message": "PraisonAI A2U Server",
                "events": "/a2u/events/<stream>",
                "discovery": "/__praisonai__/discovery",
            }
        
        return app
    
    def cmd_jobs(self, args: List[str]) -> int:
        """Launch the async jobs API server."""
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": 8005, "type": "int"},
            "db": {"default": None},
            "reload": {"flag": True, "default": False},
        }
        parsed = self._parse_args(args, spec)

        # Persist jobs and idempotency keys across restarts when --db is given.
        # start_server() reads PRAISONAI_JOBS_DB_PATH via the jobs store default.
        if parsed.get("db"):
            os.environ["PRAISONAI_JOBS_DB_PATH"] = parsed["db"]

        try:
            self._print_success(f"Starting jobs server on {parsed['host']}:{parsed['port']}")
            print("  Submit: POST /api/v1/runs")
            print("  Health: /health")

            from praisonai.jobs import start_server

            start_server(
                host=parsed["host"],
                port=parsed["port"],
                reload=parsed["reload"],
            )

        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            print("Install with: pip install praisonai[api]")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR

        return self.EXIT_SUCCESS

    def cmd_unified(self, args: List[str]) -> int:
        """Launch unified server with all providers."""
        spec = {
            "host": {"default": self.DEFAULT_HOST},
            "port": {"default": self.DEFAULT_PORT, "type": "int"},
            "file": {"default": "agents.yaml"},
            "reload": {"flag": True, "default": False},
            "api_key": {"default": None},
        }
        parsed = self._parse_args(args, spec)

        # Security: the unified server mounts tool-driving routes; refuse to bind
        # a non-localhost host without an API key, mirroring cmd_agents.
        parsed["api_key"] = self._resolve_api_key(parsed, "unified")

        try:
            self._print_success(f"Starting unified server on {parsed['host']}:{parsed['port']}")
            print(f"  Providers: {', '.join(self._unified_providers(parsed))}")
            print("  Discovery: /__praisonai__/discovery")
            
            # Lazy builder: built once (here when not reloading, or in the reload
            # worker from reload_spec) instead of building then discarding.
            self._run_server(
                None,
                parsed["host"],
                parsed["port"],
                parsed["reload"],
                reload_spec={"builder": "_create_unified_app", "config": parsed},
                app_builder=lambda: self._create_unified_app(parsed),
            )
            
        except ImportError as e:
            self._print_error(f"Missing dependency: {e}")
            print("Install with: pip install praisonai[api]")
            return self.EXIT_GENERAL_ERROR
        except Exception as e:
            self._print_error(str(e))
            return self.EXIT_GENERAL_ERROR
        
        return self.EXIT_SUCCESS

    @staticmethod
    def _unified_providers(config: Dict[str, Any]) -> List[str]:
        """Providers the unified app actually mounts.

        agents-api and a2a need the agents YAML (--file); recipe and MCP run as
        their own servers (``serve recipe`` / ``praisonai mcp serve``).
        """
        if os.path.exists(config.get("file") or ""):
            return ["agents-api", "a2a", "a2u"]
        return ["a2u"]

    def _create_unified_app(self, config: Dict[str, Any]) -> Any:
        """Create unified FastAPI app with every provider it can mount."""
        from fastapi import FastAPI, HTTPException, Request

        from praisonai.endpoints.discovery import (
            create_discovery_document,
            EndpointInfo,
            ProviderInfo,
        )
        from praisonai.endpoints.server import add_discovery_routes
        from praisonai.endpoints.a2u_server import create_a2u_routes

        providers = self._unified_providers(config)
        discovery = create_discovery_document(server_name="praisonai-unified")
        app = FastAPI(
            title="PraisonAI Unified Server",
            description="Unified server with all PraisonAI providers",
        )
        add_discovery_routes(app, discovery)

        if "agents-api" in providers:
            run_query = self._published_runner(self._yaml_query_runner(config["file"]))

            @app.post("/agents")
            async def invoke_agents(request: Request):
                """Invoke the agents YAML workflow with a query."""
                try:
                    body = await request.json()
                except Exception:
                    raise HTTPException(status_code=400, detail="Invalid request")
                query = _query_from_body(body)
                try:
                    return {"response": await run_query(query)}
                except Exception as exc:
                    return _agents_invoke_error(exc)

            self._add_a2a_route(app, run_query)
            discovery.add_provider(ProviderInfo(
                type="agents-api",
                name="Agents API",
                capabilities=["invoke"],
            ))
            discovery.add_provider(ProviderInfo(
                type="a2a",
                name="A2A Protocol",
                capabilities=["agent-card", "message-send"],
            ))
            discovery.add_endpoint(EndpointInfo(
                name="agents",
                description="Agents workflow endpoint",
                provider_type="agents-api",
            ))
            discovery.add_endpoint(EndpointInfo(
                name="a2a",
                description="A2A protocol endpoint",
                provider_type="a2a",
            ))

        create_a2u_routes(app)
        discovery.add_provider(ProviderInfo(
            type="a2u",
            name="A2U Event Stream",
            capabilities=["subscribe", "stream"],
        ))
        discovery.add_endpoint(EndpointInfo(
            name="events",
            description="Agent event stream",
            provider_type="a2u",
            streaming=["sse"],
        ))
        
        @app.get("/")
        async def root():
            return {
                "message": "PraisonAI Unified Server",
                "providers": providers,
                "discovery": "/__praisonai__/discovery",
            }

        @app.get("/.well-known/agent-card.json")
        @app.get("/.well-known/agent.json")
        async def agent_card(request: Request):
            if "a2a" in providers:
                return _a2a_card(request, config, self.DEFAULT_PORT, config.get("api_key"),
                                 "PraisonAI Unified", "PraisonAI Unified Server")
            return {
                "name": "PraisonAI Unified",
                "description": "PraisonAI Unified Server",
                "version": "1.0.0",
            }

        _install_api_key_middleware(app, config.get("api_key"))
        
        return app
    
    def _run_server(
        self,
        app: Any,
        host: str,
        port: int,
        reload: bool,
        reload_spec: Optional[Dict[str, Any]] = None,
        app_builder: Optional[Any] = None,
    ) -> None:
        """Run the server with uvicorn.

        Args:
            app: Prebuilt FastAPI app for the non-reload path. Ignored when
                ``app_builder`` is supplied. Note: a FastAPI/Starlette app is
                itself an ASGI *callable* (``app(scope, receive, send)``), so the
                builder must be passed via the explicit ``app_builder`` argument —
                a built app can never be distinguished from a zero-arg builder by
                ``callable()`` alone.
            host, port: Bind address.
            reload: Enable auto-reload.
            reload_spec: ``{"builder": <ServeHandler method name>, "config": {...}}``
                describing how to rebuild the app. Required to honour ``reload``:
                uvicorn needs an import string (not a live instance) to enable
                reload, so without a spec a reload request is silently dropped.
            app_builder: Optional zero-arg callable that builds the app on demand.
                When given, the parent builds the app only on the non-reload path
                (the reload worker rebuilds it from ``reload_spec`` in its own
                process), avoiding a redundant build (and double YAML parse).
        """
        import json
        import os
        import uvicorn

        os.environ["PRAISONAI_CALL_BIND_HOST"] = host

        if reload and reload_spec is not None:
            os.environ[_SERVE_RELOAD_ENV] = json.dumps(reload_spec)
            uvicorn.run(
                "praisonai.cli.features.serve:_serve_app_factory",
                factory=True,
                host=host,
                port=port,
                reload=True,
            )
            return

        # Non-reload path: build the app now if a lazy builder was passed.
        from praisonaiagents.agent.origin_guard import guard_loopback_requests

        resolved_app = app_builder() if app_builder is not None else app
        uvicorn.run(guard_loopback_requests(resolved_app, host), host=host, port=port, reload=reload)


def handle_serve_command(args: List[str]) -> int:
    """Entry point for serve command."""
    handler = ServeHandler()
    return handler.handle(args)
