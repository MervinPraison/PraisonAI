"""
MCP OAuth Metadata Discovery.

Implements the discovery half of zero-config OAuth for remote MCP servers:

- Parse a ``WWW-Authenticate: Bearer resource_metadata="..."`` challenge from a
  ``401`` response (RFC 9728 / MCP authorization spec).
- Fetch protected-resource metadata (``/.well-known/oauth-protected-resource``).
- Fetch authorization-server metadata
  (``/.well-known/oauth-authorization-server`` with an OpenID configuration
  fallback), yielding ``authorization_endpoint``, ``token_endpoint`` and
  ``registration_endpoint``.

Network access is HTTPS-only (except loopback) to preserve the SSRF-safe
posture used elsewhere in the MCP transports. Requests go through
``url_safety.safe_fetch`` (imported lazily), which pins the checked address.
"""

import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

from praisonaiagents._logging import get_logger

logger = get_logger("mcp-oauth-discovery")

_LOCALHOST_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _require_https(url: str) -> None:
    """Reject OAuth URLs that are not HTTPS or that point at internal hosts.

    Loopback hosts are allowed (over HTTP too) for local testing. Any other
    host must pass :func:`~praisonaiagents.tools.url_safety.is_safe_http_url`,
    so private, link-local (cloud metadata) and ambiguous numeric hosts are
    refused even over HTTPS.
    """
    parsed = urlparse(url)
    if parsed.scheme in ("http", "https") and (parsed.hostname or "") in _LOCALHOST_HOSTS:
        return
    if parsed.scheme != "https":
        raise ValueError(
            f"Refusing OAuth request over insecure transport: {url!r}"
        )
    from ..tools.url_safety import is_safe_http_url

    if not is_safe_http_url(url):
        raise ValueError(
            f"Refusing OAuth request to a private/internal address: {url!r}"
        )


def _require_success(resp: Any) -> None:
    """Raise unless ``resp`` is 2xx (credential POSTs don't follow redirects)."""
    resp.raise_for_status()
    if not 200 <= resp.status_code < 300:
        raise ValueError(
            f"Unexpected HTTP {resp.status_code} from OAuth endpoint {resp.url!r}"
        )


def parse_www_authenticate(header: Optional[str]) -> Dict[str, str]:
    """
    Parse a ``WWW-Authenticate`` challenge header into its parameters.

    Only ``Bearer`` challenges are relevant here. Returns a dict of the
    ``key="value"`` auth-params (e.g. ``resource_metadata``, ``scope``,
    ``error``). Returns an empty dict when the header is missing or not a
    Bearer challenge.
    """
    if not header:
        return {}

    # Strip the leading scheme (e.g. "Bearer ") if present.
    stripped = header.strip()
    if stripped.lower().startswith("bearer"):
        stripped = stripped[len("bearer"):].lstrip()

    params: Dict[str, str] = {}
    for match in re.finditer(r'(\w+)\s*=\s*"([^"]*)"', stripped):
        params[match.group(1).lower()] = match.group(2)
    return params


def _send(method: str, url: str, timeout: float, **kwargs: Any) -> Any:
    """One OAuth HTTP request through the shared SSRF-safe helper.

    The URL must pass :func:`_require_https`. ``safe_fetch`` resolves the host
    once, checks and pins the address, re-checks every GET redirect hop and
    never follows a redirect for a POST, so credentials stay on this host.
    """
    from ..tools.url_safety import safe_fetch

    _require_https(url)
    return safe_fetch(url, method=method, timeout=timeout,
                      allowlist=frozenset(_LOCALHOST_HOSTS), **kwargs)


def _get_json(url: str, timeout: float = 10.0, max_redirects: int = 3) -> Dict[str, Any]:
    """Fetch and parse a JSON metadata document over HTTPS.

    Every redirect hop is checked before it is requested; the document must
    come from an HTTPS (or loopback) URL.
    """
    resp = _send("GET", url, timeout, max_redirects=max_redirects,
                 headers={"Accept": "application/json"})
    _require_https(str(resp.url))
    resp.raise_for_status()
    return resp.json()


def _normalize_http_url(url: Any) -> Optional[Tuple[str, str, int, str, str]]:
    """Return ``(scheme, host, port, path, query)`` for an HTTP(S) URL, or None."""
    if not isinstance(url, str) or not url.strip():
        return None
    parsed = urlparse(url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    if parsed.username or parsed.password or parsed.fragment:
        return None
    host = (parsed.hostname or "").lower()
    if not host:
        return None
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return None
    path = (parsed.path or "").rstrip("/")
    return (scheme, host, port, path, parsed.query or "")


def _same_origin(url_a: Any, url_b: Any) -> bool:
    """Return True if two HTTP(S) URLs share scheme, host, and effective port."""
    norm_a = _normalize_http_url(url_a)
    norm_b = _normalize_http_url(url_b)
    return norm_a is not None and norm_b is not None and norm_a[:3] == norm_b[:3]


def validate_protected_resource(server_url: str, resource: Any) -> bool:
    """Validate RFC 9728 section 3.3 ``resource`` against ``server_url``."""
    res = _normalize_http_url(resource)
    srv = _normalize_http_url(server_url)
    if res is None or srv is None:
        return False
    r_scheme, r_host, r_port, r_path, r_query = res
    s_scheme, s_host, s_port, s_path, s_query = srv
    if (r_scheme, r_host, r_port) != (s_scheme, s_host, s_port):
        return False
    if r_path and s_path != r_path and not s_path.startswith(r_path + "/"):
        return False
    if r_query and r_query != s_query:
        return False
    return True


def validate_issuer_match(expected_issuer: str, advertised_issuer: Any) -> bool:
    """Validate RFC 8414 section 3.3 / RFC 9207 issuer equality."""
    exp = _normalize_http_url(expected_issuer)
    adv = _normalize_http_url(advertised_issuer)
    if exp is None or adv is None:
        return False
    if exp[4] or adv[4]:
        return False
    return exp[:4] == adv[:4]


def _wellknown_candidates(server_url: str) -> List[str]:
    """Build ``.well-known`` metadata URL candidates for a server URL."""
    parsed = urlparse(server_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    return [
        urljoin(origin + "/", ".well-known/oauth-protected-resource"),
        urljoin(origin + "/", ".well-known/oauth-authorization-server"),
        urljoin(origin + "/", ".well-known/openid-configuration"),
    ]


def discover_protected_resource(
    server_url: str,
    resource_metadata_url: Optional[str] = None,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    """
    Discover protected-resource metadata for an MCP server.

    Args:
        server_url: The MCP server URL that returned a 401.
        resource_metadata_url: Optional explicit URL from the
            ``WWW-Authenticate: resource_metadata="..."`` challenge.
        timeout: Per-request timeout in seconds.

    Returns:
        The protected-resource metadata document, or None if unavailable.
    """
    url = resource_metadata_url or _wellknown_candidates(server_url)[0]
    try:
        metadata = _get_json(url, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - discovery is best-effort
        logger.debug(f"Protected-resource metadata unavailable at {url}: {exc}")
        return None
    if not isinstance(metadata, dict) or not validate_protected_resource(
        server_url, metadata.get("resource")
    ):
        logger.warning(
            "Ignoring protected-resource metadata from %s with mismatched resource %r for %r",
            url,
            metadata.get("resource") if isinstance(metadata, dict) else None,
            server_url,
        )
        return None
    return metadata


def discover_authorization_server(
    server_url: str,
    authorization_servers: Optional[List[str]] = None,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    """
    Discover authorization-server metadata.

    Tries, in order: any ``authorization_servers`` advertised by the
    protected-resource metadata, then the server-origin
    ``/.well-known/oauth-authorization-server`` and OpenID-configuration
    fallbacks.

    Returns the first metadata document whose ``issuer`` matches the discovered
    authorization server URL (RFC 8414 section 3.3) and that exposes at least
    an ``authorization_endpoint`` and ``token_endpoint``, or None.
    """
    candidates: List[Tuple[str, str]] = []

    for issuer in authorization_servers or []:
        if not isinstance(issuer, str) or not issuer.strip():
            continue
        expected = issuer.rstrip("/")
        parsed = urlparse(expected)
        if parsed.path:
            origin = f"{parsed.scheme}://{parsed.netloc}"
            candidates.append(
                (expected, f"{origin}/.well-known/oauth-authorization-server{parsed.path}")
            )
        candidates.append((expected, expected + "/.well-known/oauth-authorization-server"))
        candidates.append((expected, expected + "/.well-known/openid-configuration"))

    # Fall back to the resource server's own origin.
    parsed_srv = urlparse(server_url)
    srv_origin = f"{parsed_srv.scheme}://{parsed_srv.netloc}"
    for candidate in _wellknown_candidates(server_url)[1:]:
        candidates.append((srv_origin, candidate))

    for expected_issuer, url in candidates:
        try:
            metadata = _get_json(url, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - best-effort discovery
            logger.debug(f"Auth-server metadata unavailable at {url}: {exc}")
            continue
        if not isinstance(metadata, dict):
            continue
        if not validate_issuer_match(expected_issuer, metadata.get("issuer")):
            logger.warning(
                "Ignoring auth-server metadata from %s with mismatched issuer %r (expected %r)",
                url,
                metadata.get("issuer"),
                expected_issuer,
            )
            continue
        if metadata.get("authorization_endpoint") and metadata.get("token_endpoint"):
            return metadata

    return None


def discover_oauth_metadata(
    server_url: str,
    www_authenticate: Optional[str] = None,
    timeout: float = 10.0,
) -> Optional[Dict[str, Any]]:
    """
    Full metadata discovery for an OAuth-protected MCP server.

    Combines the ``WWW-Authenticate`` challenge (if any), protected-resource
    metadata, and authorization-server metadata into a single normalised dict:

        {
            "authorization_endpoint": str,
            "token_endpoint": str,
            "registration_endpoint": str | None,
            "scopes_supported": list[str] | None,
            "resource": str | None,
        }

    Returns None if a usable authorization/token endpoint pair cannot be found.
    """
    challenge = parse_www_authenticate(www_authenticate)

    resource_meta = discover_protected_resource(
        server_url,
        resource_metadata_url=challenge.get("resource_metadata"),
        timeout=timeout,
    )

    authorization_servers = None
    resource_id = None
    if resource_meta:
        if not isinstance(resource_meta, dict) or not validate_protected_resource(
            server_url, resource_meta.get("resource")
        ):
            logger.warning(
                "Ignoring protected-resource metadata with mismatched resource %r for %r",
                resource_meta.get("resource") if isinstance(resource_meta, dict) else None,
                server_url,
            )
            resource_meta = None
        else:
            authorization_servers = resource_meta.get("authorization_servers")
            resource_id = resource_meta.get("resource")

    auth_meta = discover_authorization_server(
        server_url,
        authorization_servers=authorization_servers,
        timeout=timeout,
    )
    if not auth_meta:
        return None

    # Enforce the HTTPS/loopback guard on the advertised endpoints too: an
    # HTTPS metadata document must not be able to smuggle a plaintext
    # authorization/token/registration endpoint that would later receive
    # authorization codes, PKCE verifiers, refresh tokens, or client secrets
    # over an insecure transport.
    authorization_endpoint = auth_meta["authorization_endpoint"]
    token_endpoint = auth_meta["token_endpoint"]
    registration_endpoint = auth_meta.get("registration_endpoint")
    _require_https(authorization_endpoint)
    _require_https(token_endpoint)
    if registration_endpoint:
        _require_https(registration_endpoint)

    return {
        "authorization_endpoint": authorization_endpoint,
        "token_endpoint": token_endpoint,
        "registration_endpoint": registration_endpoint,
        "issuer": auth_meta.get("issuer"),
        "authorization_response_iss_parameter_supported": bool(
            auth_meta.get("authorization_response_iss_parameter_supported")
        ),
        "scopes_supported": (
            auth_meta.get("scopes_supported")
            or (resource_meta or {}).get("scopes_supported")
        ),
        "resource": resource_id,
    }
