"""Shared URL safety checks for tool HTTP requests (SSRF mitigation)."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import ipaddress
import os
import socket
import urllib.parse
from typing import FrozenSet, Optional, Set

from ..errors import PraisonAIError


def _env_allowlist() -> Set[str]:
    raw = os.environ.get("SEARXNG_URL_ALLOWLIST", "")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}



def is_ambiguous_numeric_host(hostname: str) -> bool:
    """True for dotted numeric hosts whose labels are not plain decimal.

    Different resolvers disagree about these, and the disagreement is the
    vulnerability. glibc's inet_aton reads a leading zero as OCTAL, so
    "0177.0.0.1" is 127.0.0.1 (loopback); getaddrinfo on macOS reads the same
    label as decimal and answers 177.0.0.1, a public address. A validator that
    asks the resolver can therefore clear a host the HTTP client then connects
    to on loopback -- the parser differential behind GHSA-5c6w-wwfq-7qqm.

    Hex labels ("0x7f.0.0.1") are ambiguous the same way. Neither form has a
    legitimate use in a URL, so callers reject them outright instead of trying
    to guess which parser the transport will agree with. Canonical decimal
    dotted-quads and ordinary hostnames are unaffected.
    """
    if not hostname:
        return False
    labels = hostname.lower().rstrip(".").split(".")
    if not (2 <= len(labels) <= 4) or not all(labels):
        return False

    def _numeric(label: str) -> bool:
        return label.isdigit() or (
            label.startswith("0x")
            and len(label) > 2
            and all(c in "0123456789abcdef" for c in label[2:])
        )

    def _ambiguous(label: str) -> bool:
        return label.startswith("0x") or (
            len(label) > 1 and label.startswith("0") and label.isdigit()
        )

    return all(_numeric(l) for l in labels) and any(_ambiguous(l) for l in labels)


def is_safe_http_url(
    url: str,
    *,
    allow_local: Optional[bool] = None,
    allowlist: FrozenSet[str] = frozenset(),
) -> bool:
    """Return True when *url* is safe for server-side HTTP requests.

    *allowlist* is an explicit per-call-site override. Every resolved address
    is still classified, and an allowlisted hostname only exempts the
    *loopback* class -- private, link-local, multicast and unspecified
    addresses stay blocked even when the host is allowlisted, so an entry can
    never be abused to reach cloud metadata (169.254.169.254) or internal
    ranges.
    """
    try:
        _pin(url, allowlist, allow_local)
        return True
    except UnsafeURLError:
        return False


class UnsafeURLError(ValueError, PraisonAIError):
    """An outbound URL was refused by the SSRF guard."""


def is_blocked_ip(ip, loopback_ok: bool = False) -> bool:
    """True for a non-global or multicast address, also as IPv4 inside IPv6 (mapped, 6to4, NAT64, compat)."""
    ips = [ip] + [a for a in (getattr(ip, "ipv4_mapped", None), getattr(ip, "sixtofour", None)) if a]
    if ip.version == 6 and (ip in ipaddress.ip_network("64:ff9b::/96") or 1 < int(ip) < 2 ** 32):
        ips.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    return any(not (a.is_loopback and loopback_ok) and (not a.is_global or a.is_multicast) for a in ips)


_ip_blocked = is_blocked_ip  # private alias kept for existing callers and tests


class EgressBlockedError(UnsafeURLError):
    """An outbound host was refused by the active network egress policy."""

    policy_denied = True  # the agent reports the refusal once and does not retry the tool


# Engines in force, outermost first. Each one must allow the host.
_egress_policies: contextvars.ContextVar = contextvars.ContextVar("praisonai_egress_policies", default=())


def _governs_network(engine) -> bool:
    """True when *engine* has an enabled ``net:`` rule, so policies written only
    for tools (including ``strict_mode`` engines) never start blocking hosts."""
    if not hasattr(engine, "check_network"):
        return False
    if not getattr(getattr(engine, "config", None), "enabled", True):
        return False
    for policy in getattr(engine, "policies", None) or []:
        if getattr(policy, "enabled", True) and any(
            str(getattr(rule, "resource", None) or "").startswith("net:")
            for rule in getattr(policy, "rules", None) or []
        ):
            return True
    return False


@contextlib.contextmanager
def egress_policy_scope(engine):
    """Enforce ``engine.check_network`` on every URL checked in this context.

    The agent tool loop enters this with ``agent.policy``::

        engine = PolicyEngine()
        engine.add_policy(create_network_policy(allow_hosts=["api.example.com"]))
        agent.policy = engine

    Scopes nest: an agent called from another agent's tool can narrow the outer
    policy but not widen it. Engines without ``net:`` rules leave egress
    unchanged.

    Covers tools that check URLs through this module, ``search_web``, which
    checks each provider's API host before it sends the query, and calls of
    remote MCP tools (SSE, Streamable HTTP, WebSocket), which check the server's
    host. Not covered: the direct Tavily, Exa, You.com and DuckDuckGo tools,
    crawl provider libraries, shell commands and model calls. For MCP, also not
    covered: the connection that lists the tools when ``MCP(...)`` is created
    (no agent exists yet), the OAuth sign-in and token refresh, and local stdio
    servers. A redirect that a provider library or the MCP library follows is
    not checked, and one inside the Crawl4AI browser is checked after the
    browser followed it.

    The scope belongs to the current context. A thread that a custom tool starts
    itself does not inherit it; wrap the target in :func:`keep_egress_policy`.
    """
    if engine is None or not _governs_network(engine):
        yield
        return
    token = _egress_policies.set((*_egress_policies.get(), engine))
    try:
        yield
    finally:
        _egress_policies.reset(token)


def egress_policy_active() -> bool:
    """True when an egress policy is in force in this context."""
    return bool(_egress_policies.get())


def keep_egress_policy(func):
    """Wrap *func* so a new thread runs it under the caller's egress policy.

    Carries nothing else over. ``copy_context_to_callable`` would also hand the
    thread the caller's approval state.
    """
    policies = _egress_policies.get()

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        token = _egress_policies.set(policies)
        try:
            return func(*args, **kwargs)
        finally:
            _egress_policies.reset(token)
    return wrapper


def check_egress_host(host: str, *, purpose: str = "http") -> None:
    """Raise :class:`EgressBlockedError` if an active egress policy denies *host*."""
    for engine in _egress_policies.get():
        try:
            verdict = engine.check_network(host, {"purpose": purpose})
        except Exception as exc:  # fail closed: the operator opted into enforcement
            raise EgressBlockedError(f"Egress to {host!r} blocked: policy check failed ({exc})") from None
        if not getattr(verdict, "allowed", False):
            reason = getattr(verdict, "reason", None) or "denied by egress policy"
            message = f"Egress to {host!r} blocked: {reason}."
            # An explicit deny rule wins over allow_hosts, so only point there when
            # the host was refused for not being listed.
            if getattr(verdict, "rule_name", None) in (None, "deny_host_default"):
                message += (" To allow it, add the host to create_network_policy("
                            "allow_hosts=[...]) on the agent's policy.")
            raise EgressBlockedError(message)


def _pin(url: str, allowlist: FrozenSet[str], allow_local: Optional[bool]):
    """Resolve *url* once, check every address, return ``(dial_url, authority, host)``.
    ``dial_url`` names the checked IP so the connection cannot be rebound."""
    try:
        if any(c in url for c in "\\\r\n\t"):
            raise ValueError("backslash or control character")
        parts = urllib.parse.urlsplit(url)
        host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
        if parts.scheme not in ("http", "https") or not host or is_ambiguous_numeric_host(host):
            raise ValueError("only http(s) URLs with a plain host")
    except (OSError, TypeError, ValueError) as exc:
        raise UnsafeURLError(f"URL blocked: {url!r} ({exc})") from None
    check_egress_host(host)  # operator policy first; ALLOW_LOCAL_CRAWL does not lift it
    try:
        ips = [ipaddress.ip_address(i[4][0].split("%")[0])
               for i in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]
    except (OSError, TypeError, ValueError) as exc:
        raise UnsafeURLError(f"URL blocked: {url!r} ({exc})") from None
    if allow_local is None:  # documented local-development opt-out
        allow_local = os.environ.get("ALLOW_LOCAL_CRAWL") == "true"
    if not ips or (not allow_local and any(_ip_blocked(ip, host.lower() in allowlist) for ip in ips)):
        raise UnsafeURLError(f"URL blocked: {host} resolves to a private or internal address")
    dial = f"[{ips[0]}]" if ips[0].version == 6 else str(ips[0])
    target = urllib.parse.urlunsplit((parts.scheme, f"{dial}:{port}", parts.path or "/", parts.query, ""))
    return target, parts.netloc.rpartition("@")[2], host


def _same_server(url: str, target: str) -> bool:
    """Whether a redirect stays on the server of *url*; from http to https on the usual ports it does."""
    try:
        (old, old_host, old_port), (new, new_host, new_port) = (
            (p.scheme, p.hostname, p.port or {"http": 80, "https": 443}.get(p.scheme))
            for p in map(urllib.parse.urlsplit, (url, target)))
    except ValueError:  # a port that cannot exist; _pin refuses the URL
        return False
    return old_host == new_host and ((old, old_port) == (new, new_port)
                                     or (old, old_port, new, new_port) == ("http", 80, "https", 443))


@contextlib.contextmanager
def safe_stream(url: str, *, method: str = "GET", headers: Optional[dict] = None, allowlist: FrozenSet[str] = frozenset(),
                allow_local: Optional[bool] = None, max_redirects: int = 5, **kwargs):
    """Yield a streamed ``httpx.Response`` for an untrusted *url* (SSRF-safe).

    Every hop is checked by :func:`_pin` and dialled at the checked IP; GET
    redirects are re-checked and keep credentials only on the same server.
    ``ALLOW_LOCAL_CRAWL=true`` lifts the address check for local development.
    """
    import httpx

    client_kw = {k: kwargs.pop(k) for k in ("timeout", "verify") if k in kwargs}
    headers = dict(headers or {})
    for _ in range(max_redirects + 1):
        target, authority, host = _pin(url, allowlist, allow_local)
        with httpx.Client(follow_redirects=False, **client_kw) as client:
            request = client.build_request(method, target, headers={**headers, "Host": authority},
                                           extensions={"sni_hostname": host}, **kwargs)
            response = client.send(request, stream=True)
            try:
                location = response.headers.get("location")
                if not (response.is_redirect and location and method in ("GET", "HEAD")):
                    request.url = httpx.URL(url)
                    yield response
                    return
            finally:
                response.close()
        previous, url = url, urllib.parse.urljoin(url, location)
        if not _same_server(previous, url):
            headers = {k: v for k, v in headers.items() if k.lower() not in ("authorization", "cookie")}
    raise UnsafeURLError(f"Too many redirects: {url}")


def safe_fetch(url: str, **kwargs):
    """:func:`safe_stream`, returning the fully read ``httpx.Response``."""
    with safe_stream(url, **kwargs) as response:
        response.read()
    return response


def searxng_allowlist() -> FrozenSet[str]:
    return frozenset(_env_allowlist() | {"localhost", "127.0.0.1", "::1"})


def validate_searxng_url(url: str) -> Optional[str]:
    """Return normalised URL or None if blocked.

    SearXNG is legitimately self-hosted on loopback, so this call site opts
    into the loopback allowlist explicitly (unlike the web crawler).
    """
    if not url:
        return None
    if not is_safe_http_url(url, allowlist=searxng_allowlist()):
        return None
    return url
