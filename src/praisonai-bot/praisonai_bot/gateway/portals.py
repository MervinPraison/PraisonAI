"""Private, expiring links to web services that run on this machine.

An operator opens a portal for one local port. The gateway then forwards
``/portal/<id>/<token>/...`` to ``http://127.0.0.1:<port>/...`` until the
portal expires, is closed, or the gateway stops. The token in the link is the
only credential: it is returned once, kept only as a hash and never logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import secrets
import string
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import quote

from praisonaiagents.agent.launch_security import token_matches

logger = logging.getLogger(__name__)

MAX_PORTALS = 20
MIN_TTL, MAX_TTL = 60, 86_400
ANSWER_TIMEOUT = 30
MAX_ANSWER_BYTES = 20 * 1024 * 1024

_HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
    "te", "trailer", "transfer-encoding", "upgrade",
})
# Credentials and addresses of the gateway, and what aiohttp sets itself.
_REQUEST_DROP = _HOP_BY_HOP | {
    "authorization", "cookie", "host", "origin", "referer", "content-length", "expect",
    "forwarded", "x-real-ip",
}
# Replaced below, set by the server, or able to change the gateway's own origin.
_ANSWER_DROP = _HOP_BY_HOP | {
    "set-cookie", "content-security-policy", "referrer-policy", "cache-control", "content-length",
    "date", "server", "clear-site-data", "strict-transport-security", "alt-svc",
    "nel", "report-to", "reporting-endpoints", "access-control-allow-origin", "access-control-allow-credentials",
    "www-authenticate",  # a password typed for it would not reach the service
}
# A portal page shares the gateway's address. Without ``allow-same-origin`` the
# browser gives it an origin of its own, so it cannot use an operator's session.
_ANSWER_HEADERS = {
    "Content-Security-Policy": "sandbox allow-scripts allow-forms allow-popups allow-downloads",
    # So the page's own scripts and ``fetch`` calls count as foreign. They may read
    # the answers; browsers never add credentials to these, and the link is the key.
    "Access-Control-Allow-Origin": "*",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


@dataclass(frozen=True)
class Portal:
    """One published local service. It does not hold the token."""

    id: str
    name: str
    target_port: int
    created_at: float
    expires_at: float
    session_id: Optional[str] = None


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _is_int(value: Any, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


class PortalRegistry:
    """The open portals of one gateway, in memory only."""

    def __init__(self, gateway_port: Callable[[], int]):
        self._gateway_port = gateway_port
        self._portals: Dict[str, Tuple[Portal, str]] = {}  # id -> (portal, token hash)
        self._lock = threading.Lock()

    def open(
        self, target_port: int, name: str = "app", ttl: int = 3600, session_id: Optional[str] = None,
    ) -> Tuple[Portal, str]:
        """Publish ``target_port`` for ``ttl`` seconds; returns the portal and its token.

        Raises ``ValueError`` for a value that is not allowed.
        """
        if not _is_int(target_port, 1, 65535):
            raise ValueError("port must be an integer from 1 to 65535")
        if target_port == self._gateway_port():
            raise ValueError("port is the gateway's own port")
        if not _is_int(ttl, MIN_TTL, MAX_TTL):
            raise ValueError(f"ttl must be an integer from {MIN_TTL} to {MAX_TTL} seconds")
        if not isinstance(name, str) or not 1 <= len(name) <= 64 or not name.isprintable():
            raise ValueError("name must be a text of 1 to 64 printable characters")
        now = time.time()
        token = secrets.token_urlsafe(24)
        portal = Portal(secrets.token_hex(6), name, target_port, now, now + ttl, session_id)
        with self._lock:
            self._drop_expired()
            if len(self._portals) >= MAX_PORTALS:
                raise ValueError(f"{MAX_PORTALS} portals are open already; close one first")
            self._portals[portal.id] = (portal, _digest(token))
        logger.info("Portal %s opened for local port %s", portal.id, target_port)
        return portal, token

    def resolve(self, portal_id: str, token: str) -> Optional[Portal]:
        """The portal of a link, or ``None`` when it is unknown, expired or wrong."""
        with self._lock:
            portal, digest = self._portals.get(portal_id, (None, None))
        if not token_matches(_digest(token), digest) or portal.expires_at <= time.time():
            return None
        return portal

    def close(self, portal_id: str) -> bool:
        """Close one portal; ``False`` when it is not open."""
        with self._lock:
            self._drop_expired()
            return self._portals.pop(portal_id, None) is not None

    def list(self) -> List[Portal]:
        """The open portals, without their tokens."""
        with self._lock:
            self._drop_expired()
            return [portal for portal, _ in self._portals.values()]

    def close_session(self, session_id: str) -> None:
        """Close the portals that belong to ``session_id``."""
        self._keep(lambda portal: portal.session_id != session_id)

    def close_all(self) -> None:
        self._keep(lambda portal: False)

    def _keep(self, wanted: Callable[[Portal], bool]) -> None:
        with self._lock:
            self._portals = {i: entry for i, entry in self._portals.items() if wanted(entry[0])}

    def _drop_expired(self) -> None:
        """Forget expired portals. The caller holds the lock."""
        now = time.time()
        self._portals = {i: entry for i, entry in self._portals.items() if entry[0].expires_at > now}


def _listed_in_connection(values) -> set:
    """Header names that a ``Connection`` header limits to one hop."""
    return {name.strip().lower() for value in values for name in value.split(",")}


async def proxy_request(portal: Portal, request, client_address: str):
    """Forward one request to the service of ``portal`` and return its answer."""
    import aiohttp
    from starlette.responses import PlainTextResponse, Response
    from yarl import URL

    from ..bots._media import read_body

    body = await request.body()
    drop = _REQUEST_DROP | _listed_in_connection(request.headers.getlist("connection"))
    headers = [
        (name, value) for name, value in request.headers.items()
        if name not in drop and not name.startswith("x-forwarded-")  # a caller can forge them
    ]
    headers.append(("X-Forwarded-For", client_address))
    # The raw path keeps an encoded slash; the server has decoded the other one.
    raw = request.scope.get("raw_path", b"").split(b"?")[0].split(b"/", 4)
    target = raw[4] if len(raw) == 5 else quote(request.path_params["path"]).encode()
    query = request.scope.get("query_string", b"")
    if query:
        target += b"?" + query
    # The service gets the target as it was sent: ``%2F`` stays ``%2F``. Only a
    # byte that a URL cannot have is quoted.
    target = quote(target, safe=string.punctuation.replace("#", ""))
    url = URL(f"http://127.0.0.1:{portal.target_port}/{target}", encoded=True)

    problem = "The service did not answer"
    status, answer_headers, answer = 0, (), b""
    try:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=ANSWER_TIMEOUT),
            auto_decompress=False,  # the body keeps the encoding its header names
        ) as session:
            async with session.request(
                request.method, url, headers=headers, data=body or None, allow_redirects=False,
                skip_auto_headers=("Accept", "Accept-Encoding", "Content-Type", "User-Agent"),
            ) as upstream:
                answer = await read_body(upstream.content, MAX_ANSWER_BYTES)
                status, answer_headers = upstream.status, upstream.raw_headers
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
        logger.debug("Portal %s: no answer (%s)", portal.id, type(exc).__name__)
        status = 0
    if len(answer) > MAX_ANSWER_BYTES:
        status, problem = 0, "The answer of the service is too large"
    if status < 200:
        return PlainTextResponse(problem, status_code=502, headers=_ANSWER_HEADERS)

    named = [(name.decode("latin-1").lower(), value) for name, value in answer_headers]
    drop = _ANSWER_DROP | _listed_in_connection(
        value.decode("latin-1") for name, value in named if name == "connection"
    )
    response = Response(answer, status_code=status, headers=_ANSWER_HEADERS)
    if request.method == "HEAD":  # the size is the one that GET would report
        del response.headers["content-length"]
        drop = drop - {"content-length"}
    response.raw_headers.extend((name.encode("latin-1"), value) for name, value in named if name not in drop)
    return response


def portal_routes(gateway, guard, client_subject) -> list:
    """The public portal route and the operator routes that manage portals.

    ``guard`` and ``client_subject`` are the gateway's own request guard and
    caller attribution.
    """
    from praisonaiagents.gateway import OperatorScope
    from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse
    from starlette.routing import Route

    async def visit(request):
        """{GET,POST} /portal/{portal_id}/{token}/{path}: the token is the credential."""
        token = request.path_params["token"]
        portal = gateway.portals.resolve(request.path_params["portal_id"], token)
        if portal is None:
            return PlainTextResponse("Not Found", status_code=404, headers=_ANSWER_HEADERS)
        if "path" not in request.path_params:
            # Starlette's own redirect names ``http://`` behind an HTTPS proxy,
            # which would send the token in the clear.
            query = f"?{request.url.query}" if request.url.query else ""
            return RedirectResponse(f"/portal/{portal.id}/{token}/{query}", headers=_ANSWER_HEADERS)
        await request.body()  # kept by the request, for ``proxy_request``
        # A caller can hold its body back; the portal may have closed by now.
        if gateway.portals.resolve(portal.id, token) is None:
            return PlainTextResponse("Not Found", status_code=404, headers=_ANSWER_HEADERS)
        peer = request.client.host if request.client else "unknown"
        address = client_subject(peer, request.headers).removeprefix("proxy:")
        return await proxy_request(portal, request, address)

    async def open_portal(request):
        """POST /api/portals: the only answer that contains the link."""
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error": "Send a JSON object"}, status_code=400)
        try:
            portal, token = gateway.portals.open(
                body.get("port"), name=body.get("name", "app"), ttl=body.get("ttl", 3600),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({
            "id": portal.id, "path": f"/portal/{portal.id}/{token}/", "expires_at": portal.expires_at,
        })

    async def list_portals(request):
        return JSONResponse({"portals": [asdict(portal) for portal in gateway.portals.list()]})

    async def close_portal(request):
        if not gateway.portals.close(request.path_params["id"]):
            return JSONResponse({"error": "portal not found"}, status_code=404)
        return JSONResponse({"closed": True})

    admin = OperatorScope.ADMIN
    return [
        Route("/portal/{portal_id}/{token}", visit, methods=["GET"]),
        Route("/portal/{portal_id}/{token}/{path:path}", visit, methods=["GET", "POST"]),
        Route("/api/portals", guard(open_portal, admin), methods=["POST"]),
        Route("/api/portals", guard(list_portals, admin), methods=["GET"]),
        Route("/api/portals/{id}", guard(close_portal, admin), methods=["DELETE"]),
    ]
