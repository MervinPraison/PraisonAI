"""Who may call the A2A and AG-UI routers: a bearer token, or known origins."""

from typing import Callable, List, Optional
from urllib.parse import urlsplit

from praisonaiagents._logging import get_logger
from praisonaiagents.agent.launch_security import _is_loopback, token_matches

logger = get_logger(__name__)


def origin_allowed(origin: Optional[str], host: Optional[str], allowed: Optional[List[str]] = None) -> bool:
    """Whether a web page of ``origin`` may call this server without a token.

    Pages of this machine, of the server itself and of ``allowed`` may. A
    request without an ``Origin`` does not come from another site's page.
    """
    from praisonaiagents.agent.origin_guard import is_loopback_request

    if origin is None:
        return True
    listed = {entry.rstrip("/").lower() for entry in allowed or []}
    if "*" in listed or origin.lower() in listed:
        return True
    try:
        if is_loopback_request({"origin": origin}, check_host=False):
            return True
        return bool(host) and urlsplit(origin).netloc.lower() == host.lower()
    except ValueError:  # not an address
        return False


def access_check(server: str, auth_token: Optional[str], allowed_origins: Optional[List[str]]) -> Callable:
    """The FastAPI dependency that every route which runs the agent has."""
    from fastapi import HTTPException, Request

    warned = False

    async def check(request: Request) -> None:
        nonlocal warned
        if auth_token is not None:
            def refuse(detail: str) -> HTTPException:  # an allowed page may read why
                origin, host = request.headers.get("origin"), request.headers.get("host")
                return HTTPException(401, detail, headers=cors_headers(origin, host, allowed_origins))

            authorization = request.headers.get("authorization")
            if authorization is None:
                raise refuse("Authorization required")
            scheme, _, supplied = authorization.partition(" ")
            if scheme.lower() != "bearer" or not token_matches(supplied, auth_token):
                raise refuse("Invalid token")
            return
        if not origin_allowed(request.headers.get("origin"), request.headers.get("host"), allowed_origins):
            raise HTTPException(
                status_code=403,
                detail="Origin not allowed. Name it in allowed_origins, or use auth_token",
            )
        address = (request.scope.get("server") or (None,))[0]
        if not warned and address and not _is_loopback(address):
            warned = True
            logger.warning(
                "%s answers on %s without auth_token: everyone who reaches this address can "
                "run the agent, unless the app checks its callers itself.", server, address,
            )

    # Resolved here: a string annotation could not name the local import.
    check.__annotations__["request"] = Request
    return check


def cors_headers(origin: Optional[str], host: Optional[str], allowed: Optional[List[str]]) -> dict:
    """Response headers that let a page of ``origin`` read the answer, if it may."""
    if origin is None or not origin_allowed(origin, host, allowed):
        return {}
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Methods": "POST, GET, OPTIONS",
        "Access-Control-Allow-Headers": "authorization, content-type, a2a-version",
        "Vary": "Origin",
    }
