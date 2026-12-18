"""Default transport for the opt-in fast path (``PRAISONAI_NATIVE=1``).

Sync requests use ``http.client`` with a keep-alive pool; async requests use
aiohttp. Both follow redirects and keep idle connections the way the openai
SDK's httpx client does, verify TLS against the same roots, and report
failures as :class:`LLMTransportError` kinds. Imported only when the flag is
set; ``http.client``, ``ssl`` and aiohttp load on first use.
"""

import asyncio
import os
import threading
import time
from urllib.parse import urljoin, urlsplit

from .._logging import get_logger
from .protocols import LLMTransportError

logger = get_logger(__name__)

_MAX_REDIRECTS = 20  # httpx default
_KEEPALIVE_EXPIRY = 5.0  # httpx default, seconds
_MAX_IDLE = 100  # openai's max_keepalive_connections
_DEFAULT_PORTS = {"http": 80, "https": 443}
_USER_AGENT = "praisonaiagents"


def _header(headers, name):
    for key, value in headers:
        if key.lower() == name:
            return value
    return None


def _decoded(headers, body):
    """Undo a gzip/deflate body the server sent anyway (httpx decodes it too)."""
    encoding = (_header(headers, "content-encoding") or "").strip().lower()
    if encoding not in ("gzip", "x-gzip", "deflate"):
        return headers, body
    import zlib
    try:
        if encoding == "deflate":
            try:
                body = zlib.decompress(body)
            except zlib.error:
                body = zlib.decompress(body, -zlib.MAX_WBITS)
        else:
            body = zlib.decompress(body, 16 + zlib.MAX_WBITS)
    except zlib.error as e:
        raise LLMTransportError("protocol", f"Error decoding {encoding} body: {e}") from e
    return [(k, v) for k, v in headers if k.lower() not in ("content-encoding", "content-length")], body


def _origin(parts):
    return parts.scheme, (parts.hostname or "").lower(), parts.port or _DEFAULT_PORTS.get(parts.scheme)


def _redirect(method, url, headers, body, status, response_headers):
    """The next request for a redirect answer, as httpx builds it, or ``None``."""
    location = _header(response_headers, "location")
    if status not in (301, 302, 303, 307, 308) or location is None:
        return None
    new_url = urljoin(url, location.strip())
    old, new = urlsplit(url), urlsplit(new_url)
    if new.scheme not in ("http", "https") or not new.hostname:
        raise LLMTransportError("protocol", f"Request URL has an unsupported protocol: {new_url!r}")
    new_method = method
    if (status in (302, 303) and method != "HEAD") or (status == 301 and method == "POST"):
        new_method = "GET"
    headers = dict(headers)
    old_origin, new_origin = _origin(old), _origin(new)
    https_upgrade = (old_origin[1] == new_origin[1] and old_origin[0] == "http" and old_origin[2] == 80
                     and new_origin[0] == "https" and new_origin[2] == 443)
    if old_origin != new_origin and not https_upgrade:
        headers = {k: v for k, v in headers.items() if k.lower() != "authorization"}
    if new_method != method:
        headers = {k: v for k, v in headers.items() if k.lower() not in ("content-length", "transfer-encoding")}
        body = None
    return new_method, new_url.split("#")[0], headers, body


def _sdk_uses_httpx2():
    try:
        from importlib.metadata import requires
        return any(r.replace(" ", "").lower().startswith("httpx2") for r in requires("openai") or ())
    except Exception:  # noqa: BLE001 - openai missing or unreadable metadata: assume httpx
        return False


def _new_ssl_context():
    """TLS roots the installed openai SDK verifies against (httpx: certifi; httpx2: the system)."""
    import ssl
    if _sdk_uses_httpx2():
        import platform
        if platform.system() in ("Windows", "Darwin"):
            try:
                import truststore
                ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            except ImportError:
                ctx = ssl.create_default_context()
        else:
            ctx = ssl.create_default_context()
    else:
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
    ctx.set_alpn_protocols(["http/1.1"])
    return ctx


class FastTransport:
    """:class:`LLMTransportProtocol` on ``http.client`` (sync) and aiohttp (async)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._idle = {}  # pool key -> [(connection, idle since)]
        self._pid = os.getpid()
        self._ssl = None
        self._sessions = {}  # event loop -> (aiohttp session, closing generator)

    def __del__(self):
        for session, _ in list(getattr(self, "_sessions", {}).values()):
            _discard(session)

    def _ssl_context(self):
        if self._ssl is None:
            self._ssl = _new_ssl_context()
        return self._ssl

    # -- sync -----------------------------------------------------------------

    def send(self, method, url, headers, json_body, timeout):
        body = json_body
        for _ in range(_MAX_REDIRECTS + 1):
            status, response_headers, data = self._send_once(method, url, headers, body, timeout)
            nxt = _redirect(method, url, headers, body, status, response_headers)
            if nxt is None:
                return status, response_headers, data
            method, url, headers, body = nxt
        raise LLMTransportError("protocol", "Exceeded maximum allowed redirects.")

    def _checkout(self, key):
        now = time.monotonic()
        with self._lock:
            if self._pid != os.getpid():  # forked: the parent owns those sockets
                self._idle, self._pid = {}, os.getpid()
            idle = self._idle.get(key)
            while idle:
                conn, since = idle.pop()
                if now - since < _KEEPALIVE_EXPIRY and _reusable(conn):
                    return conn
                conn.close()
        return None

    def _checkin(self, key, conn):
        with self._lock:
            idle = self._idle.setdefault(key, [])
            if len(idle) < _MAX_IDLE and self._pid == os.getpid():
                idle.append((conn, time.monotonic()))
                return
        conn.close()

    def _send_once(self, method, url, headers, body, timeout):
        import http.client
        parts = urlsplit(url)
        scheme, host, port = _origin(parts)
        connect_timeout, read_timeout = timeout
        key = (scheme, host, port)
        conn = self._checkout(key)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(parts.hostname, port, timeout=connect_timeout,
                                                   context=self._ssl_context())
            else:
                conn = http.client.HTTPConnection(parts.hostname, port, timeout=connect_timeout)
            try:
                conn.connect()
            except TimeoutError as e:
                conn.close()
                raise LLMTransportError("connect_timeout", str(e) or "timed out") from e
            except OSError as e:
                conn.close()
                raise LLMTransportError("connect", str(e)) from e
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        send_headers = {"User-Agent": _USER_AGENT, **headers}
        try:
            conn.sock.settimeout(read_timeout)
            try:
                conn.request(method, target, body=body, headers=send_headers)
            except TimeoutError as e:
                raise LLMTransportError("write_timeout", str(e) or "timed out") from e
            except http.client.HTTPException as e:
                raise LLMTransportError("protocol", str(e)) from e
            except OSError as e:
                raise LLMTransportError("write", str(e)) from e
            try:
                response = conn.getresponse()
                data = response.read()
            except TimeoutError as e:
                raise LLMTransportError("read_timeout", str(e) or "timed out") from e
            except (http.client.HTTPException, http.client.RemoteDisconnected) as e:
                raise LLMTransportError("protocol", str(e) or type(e).__name__) from e
            except OSError as e:
                raise LLMTransportError("read", str(e)) from e
        except BaseException:
            conn.close()
            raise
        if response.will_close:
            conn.close()
        else:
            self._checkin(key, conn)
        response_headers, data = _decoded(response.getheaders(), data)
        return response.status, response_headers, data

    # -- async ----------------------------------------------------------------

    async def asend(self, method, url, headers, json_body, timeout):
        import aiohttp
        session = await self._session(aiohttp)
        connect_timeout, read_timeout = timeout
        client_timeout = aiohttp.ClientTimeout(total=None, connect=None, sock_connect=connect_timeout,
                                               sock_read=read_timeout)
        body = json_body
        for _ in range(_MAX_REDIRECTS + 1):
            kwargs = {"ssl": self._ssl_context()} if url.startswith("https:") else {}
            try:
                async with session.request(method, url, data=body, headers=headers, allow_redirects=False,
                                           timeout=client_timeout, **kwargs) as response:
                    data = await response.read()
                    status, response_headers = response.status, list(response.headers.items())
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - mapped to a kind, or re-raised
                raise _aiohttp_error(aiohttp, e) from e
            response_headers, data = _decoded(response_headers, data)
            nxt = _redirect(method, url, headers, body, status, response_headers)
            if nxt is None:
                return status, response_headers, data
            method, url, headers, body = nxt
        raise LLMTransportError("protocol", "Exceeded maximum allowed redirects.")

    async def _session(self, aiohttp):
        """This event loop's session; closed when ``asyncio.run`` shuts the loop down."""
        loop = asyncio.get_running_loop()
        with self._lock:
            entry = self._sessions.get(loop)
            if entry is not None and not entry[0].closed:
                return entry[0]
            for other in [lp for lp in self._sessions if lp.is_closed()]:
                _discard(self._sessions.pop(other)[0])
        connector = aiohttp.TCPConnector(limit=1000, limit_per_host=0, keepalive_timeout=_KEEPALIVE_EXPIRY)
        session = aiohttp.ClientSession(connector=connector, trust_env=False, auto_decompress=False,
                                        skip_auto_headers=("Accept-Encoding",),
                                        headers={"User-Agent": _USER_AGENT})
        closer = _close_on_shutdown(session)
        await closer.__anext__()  # registers with the loop's async-generator shutdown
        with self._lock:
            self._sessions[loop] = (session, closer)
        return session


async def _close_on_shutdown(session):
    try:
        yield
    finally:
        await session.close()


def _discard(session):
    """Mark a session of a closed loop closed (its sockets die with the loop)."""
    connector = session.connector
    if connector is not None and not connector.closed:
        try:
            connector._close()
        except Exception:  # noqa: BLE001 - best effort on a dead loop
            logger.debug("Could not close a fast-path session", exc_info=True)


def _reusable(conn):
    """False if an idle pooled socket was closed by the server (as httpcore checks)."""
    import select
    sock = conn.sock
    if sock is None:
        return False
    try:
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return False
    return not readable


def _aiohttp_error(aiohttp, e):
    if isinstance(e, LLMTransportError):
        return e
    message = str(e) or type(e).__name__
    connect_timeout = getattr(aiohttp, "ConnectionTimeoutError", None)
    if isinstance(e, aiohttp.ServerTimeoutError):
        is_connect = (connect_timeout is not None and isinstance(e, connect_timeout)) \
            or "connection timeout" in message.lower()
        return LLMTransportError("connect_timeout" if is_connect else "read_timeout", message)
    if isinstance(e, (aiohttp.ClientConnectorError, aiohttp.ClientHttpProxyError)):
        return LLMTransportError("connect", message)
    if isinstance(e, (aiohttp.ServerDisconnectedError, aiohttp.ClientPayloadError, aiohttp.ClientResponseError)):
        return LLMTransportError("protocol", message)
    if isinstance(e, asyncio.TimeoutError):
        return LLMTransportError("read_timeout", message)
    if isinstance(e, OSError):
        return LLMTransportError("read", message)
    return LLMTransportError("protocol", message)
