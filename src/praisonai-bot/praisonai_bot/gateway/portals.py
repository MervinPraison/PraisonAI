"""Gateway portals: share an agent-created loopback service by URL (#6892).

A portal maps ``/portal/<id>/<token>/...`` on the gateway listener to
``127.0.0.1:<target_port>``. The per-portal token in the path is the
credential: it is checked in constant time, the gateway's own credentials are
never forwarded, and the proxied page is sandboxed so its scripts cannot call
the gateway's operator APIs from the gateway's origin.
"""

from __future__ import annotations

import logging
import secrets
import time
import uuid
from typing import Dict, List, Optional

from praisonaiagents.agent.launch_security import token_matches
from praisonaiagents.gateway.protocols import Portal

logger = logging.getLogger(__name__)

# Request headers not passed to the target: hop-by-hop, the gateway's own
# credentials, and headers that would leak the portal token (Referer).
_DROP_REQUEST = frozenset({
    "authorization", "connection", "content-length", "cookie", "host",
    "keep-alive", "origin", "proxy-authorization", "referer", "te",
    "trailers", "transfer-encoding", "upgrade",
})
_DROP_RESPONSE = frozenset({
    "connection", "content-encoding", "content-length", "keep-alive",
    "set-cookie", "transfer-encoding",
})
# No ``allow-same-origin``: the page gets an opaque origin, so its requests to
# the gateway carry ``Origin: null`` and are refused by the origin check.
_SANDBOX_CSP = "sandbox allow-scripts allow-forms allow-popups allow-downloads"


class PortalRegistry:
    """Default :class:`PortalProtocol` backend: loopback target, per-portal token."""

    def __init__(self, public_origin: str) -> None:
        self.public_origin = public_origin.rstrip("/")
        self._portals: Dict[str, Portal] = {}
        self._tokens: Dict[str, str] = {}

    async def open(
        self, target_port: int, *, name: str = "app", session_id: Optional[str] = None
    ) -> Portal:
        if isinstance(target_port, bool) or not isinstance(target_port, int) or not 0 < target_port < 65536:
            raise ValueError(f"target_port must be an int in 1..65535, got {target_port!r}")
        portal_id = uuid.uuid4().hex[:12]
        token = secrets.token_urlsafe(24)
        portal = Portal(
            id=portal_id,
            name=name,
            target_port=target_port,
            url=f"{self.public_origin}/portal/{portal_id}/{token}/",
            session_id=session_id,
            created_at=time.time(),
        )
        self._portals[portal_id] = portal
        self._tokens[portal_id] = token
        logger.info("Portal %s (%s) opened for port %d", portal_id, name, target_port)
        return portal

    async def close(self, portal_id: str) -> bool:
        return self.discard(portal_id)

    def list(self) -> List[Portal]:
        return list(self._portals.values())

    def discard(self, portal_id: str) -> bool:
        self._tokens.pop(portal_id, None)
        if self._portals.pop(portal_id, None) is None:
            return False
        logger.info("Portal %s closed", portal_id)
        return True

    def discard_session(self, session_id: str) -> int:
        """Close every portal bound to ``session_id`` (session end)."""
        ids = [p.id for p in self._portals.values() if p.session_id == session_id]
        return sum(self.discard(pid) for pid in ids)

    def discard_all(self) -> None:
        for portal_id in list(self._portals):
            self.discard(portal_id)

    def authorize(self, portal_id: str, token: str) -> Optional[Portal]:
        if not token_matches(token, self._tokens.get(portal_id)):
            return None
        return self._portals.get(portal_id)

    async def handle(self, request):
        """Starlette handler for ``/portal/{portal_id}/{token}/{path:path}``."""
        from starlette.responses import PlainTextResponse, Response

        params = request.path_params
        portal = self.authorize(params.get("portal_id", ""), params.get("token", ""))
        if portal is None:
            return PlainTextResponse("Not found", status_code=404)

        import aiohttp

        headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST}
        body = await request.body()
        url = f"http://127.0.0.1:{portal.target_port}/{params.get('path', '')}"
        try:
            async with aiohttp.ClientSession() as session:
                async with session.request(
                    request.method, url,
                    params=list(request.query_params.multi_items()),
                    headers=headers, data=body or None, allow_redirects=False,
                ) as upstream:
                    content = await upstream.read()
                    status = upstream.status
                    out = {
                        k: v for k, v in upstream.headers.items()
                        if k.lower() not in _DROP_RESPONSE
                    }
        except aiohttp.ClientError as exc:
            logger.debug("Portal %s target unavailable: %s", portal.id, exc)
            return PlainTextResponse("Portal target unavailable", status_code=502)
        out["Content-Security-Policy"] = _SANDBOX_CSP
        out["Referrer-Policy"] = "no-referrer"
        return Response(content, status_code=status, headers=out)
