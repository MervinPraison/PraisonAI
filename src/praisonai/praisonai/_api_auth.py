"""Shared API-key authentication middleware for PraisonAI HTTP servers.

Consolidates the bearer / ``X-API-Key`` token extraction and constant-time
comparison used by both the ``serve`` feature and the async jobs server so a
future auth fix only needs to be made in one place.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

_LIMITS = ("agents", "teams", "flows")


@dataclass(frozen=True)
class ApiCaller:
    """Who sent a request. A limit of ``None`` means all; the single key has no name."""

    name: Optional[str] = None
    agents: Optional[Tuple[str, ...]] = None
    teams: Optional[Tuple[str, ...]] = None
    flows: Optional[Tuple[str, ...]] = None

    @property
    def limited(self) -> bool:
        return any(getattr(self, kind) is not None for kind in _LIMITS)

    def may_use(self, kind: str, name: Optional[str]) -> bool:
        """``kind`` is ``"agents"``, ``"teams"`` or ``"flows"``."""
        names = getattr(self, kind)
        return names is None or name in names

    def session_id(self, client_id: Optional[str]) -> Optional[str]:
        """The id to bind for a client's id, so named callers never share a chat session."""
        return f"{self.name}:{client_id}" if self.name and client_id else client_id


def named_callers(api_keys: Any, api_key: Optional[str]) -> Dict[str, ApiCaller]:
    """Validate ``AgentOS(api_keys=...)`` and return its callers by key.

    A ``ValueError`` gives the position of the bad entry and quotes nothing from
    it: any value may be a key that was pasted in the wrong place.
    """
    from praisonaiagents.agent.launch_security import token_matches

    if not isinstance(api_keys, Mapping) or not api_keys:
        raise ValueError("api_keys must be a non-empty mapping from key to {'name': ...}")
    callers: Dict[str, ApiCaller] = {}
    for position, (key, entry) in enumerate(api_keys.items(), 1):
        if not isinstance(key, str) or not key.strip():
            problem = "the key must be a non-empty string"
        elif token_matches(key, api_key):
            problem = "its key is also the single API key"
        elif not isinstance(entry, Mapping) or not {"name", *_LIMITS}.issuperset(entry):
            problem = "expected a mapping with only 'name', 'agents', 'teams' and 'flows'"
        elif not isinstance(entry.get("name"), str) or not re.fullmatch(r"[A-Za-z0-9_-]+", entry["name"]):
            problem = "'name' is required and may hold only letters, digits, '_' and '-'"
        elif any(entry["name"] == caller.name for caller in callers.values()):
            problem = "its name is already used by another key"
        elif not all(
            isinstance(entry[kind], list) and all(isinstance(n, str) and n for n in entry[kind])
            for kind in _LIMITS if kind in entry
        ):
            problem = "'agents', 'teams' and 'flows' must be lists of names"
        else:
            # One limit closes the kinds that are left out.
            limited = any(kind in entry for kind in _LIMITS)
            limits = {kind: tuple(entry.get(kind, ())) for kind in _LIMITS} if limited else {}
            callers[key] = ApiCaller(entry["name"], **limits)
            continue
        raise ValueError(f"api_keys entry {position}: {problem}")
    return callers


def find_caller(
    token: Optional[str], api_key: Optional[str], named_keys: Optional[Mapping] = None,
) -> Optional[ApiCaller]:
    """The caller that ``token`` belongs to, or ``None``.

    Every key is compared, so the time does not show which one matched.
    """
    from praisonaiagents.agent.launch_security import token_matches

    found = ApiCaller() if token_matches(token, api_key) else None
    for key, caller in (named_keys or {}).items():
        if token_matches(token, key):
            found = caller
    return found


def build_api_key_middleware(
    api_key: Optional[str],
    public_paths: Optional[Iterable[str]] = None,
    *,
    named_keys: Optional[Mapping] = None,
) -> Any:
    """Return a configured ``BaseHTTPMiddleware`` subclass enforcing ``api_key``.

    Args:
        api_key: The expected API key; requests must present it via a
            ``Bearer`` ``Authorization`` header or ``X-API-Key`` header.
        public_paths: Paths that bypass authentication. Any request whose path
            is in this set, or is exactly ``/__praisonai__/discovery`` (the
            unauthenticated capability document), is allowed through without a
            token. The discovery path is matched exactly -- never by prefix --
            so a server whose ``api_prefix`` happens to sit under
            ``/__praisonai__`` does not silently expose its routes.
        named_keys: More accepted keys, each with its ``ApiCaller``. A request
            that passes has its caller in ``request.state.api_caller``.

    Imports of ``starlette`` are kept inside this function so callers stay
    lazy-import friendly.
    """
    import praisonaiagents.agent.launch_security  # noqa: F401  (load it now, not in the first request)
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse

    public = set(public_paths or ())
    public.add("/__praisonai__/discovery")

    class _APIKeyMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            path = request.url.path
            if path in public:
                return await call_next(request)
            auth = request.headers.get("Authorization", "")
            header_key = request.headers.get("X-API-Key", "")
            token = auth[7:] if auth.startswith("Bearer ") else header_key
            caller = find_caller(token, api_key, named_keys)
            if caller is None:
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
            request.state.api_caller = caller
            return await call_next(request)

    return _APIKeyMiddleware


def guard_browser_app(app: Any, host: str, token: Optional[str], *, server: str, token_env: str) -> Any:
    """The shared bind rule for a browser-facing server (dashboard, Replay).

    Loopback binds run keyless and answer only same-site, loopback-named
    requests. Any other bind needs ``token`` (else ``ValueError``), and every
    request must carry it: ``?token=`` once (then a cookie) or a Bearer header
    when PraisonAI UI is installed, a Bearer/``X-API-Key`` header otherwise.
    """
    from praisonaiagents.agent.launch_security import require_bind_token
    from praisonaiagents.agent.origin_guard import guard_loopback_requests

    token = require_bind_token(host, token, server=server, hint=f"Set {token_env}")
    if token:
        try:
            from praisonaiui.auth import TokenQueryMiddleware
        except ImportError:
            app = build_api_key_middleware(token, {"/health"})(app)
        else:
            app = TokenQueryMiddleware(app, expected_token=token)
    return guard_loopback_requests(app, host)
