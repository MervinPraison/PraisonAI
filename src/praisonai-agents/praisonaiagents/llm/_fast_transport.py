"""Default transport for the fast path (``PRAISONAI_NATIVE=0`` turns it off).

Sync requests use ``http.client`` and async requests generally use aiohttp.
A lone sync caller on the sync bridge (``agent.start()``) also uses
``http.client``, sharing the sync connection pool: its socket is connected on
the event loop and shut down if the call is cancelled. Both follow redirects and keep idle connections the way the openai
SDK's httpx client does, verify TLS against the same roots, and report
failures as :class:`LLMTransportError` kinds. Imported lazily when the fast
path is active (the default unless ``PRAISONAI_NATIVE=0``); ``http.client``,
``ssl`` and aiohttp load on first use.

Proxies (``HTTP_PROXY``/``HTTPS_PROXY``/``ALL_PROXY``/``NO_PROXY``, upper or
lower case) and CA overrides (``SSL_CERT_FILE``/``SSL_CERT_DIR``) are honoured
as httpx does; :meth:`FastTransport.env_reason` names any setting outside the
supported subset so the caller can use the SDK instead.
"""

import asyncio
import errno
import io
import ipaddress
import itertools
import os
import select
import socket
import sys
import threading
import time
from contextlib import suppress
from urllib.parse import urljoin, urlsplit

from .._logging import get_logger
from ..utils.async_bridge import _sync_caller_alone, close_with_loop
from .protocols import LLMTransportError

logger = get_logger(__name__)

_MAX_REDIRECTS = 20  # httpx default
_HAPPY_EYEBALLS_DELAY = 0.25  # seconds before the next address is tried, as in aiohttp and RFC 8305
_KEEPALIVE_EXPIRY = 5.0  # httpx default, seconds
_MAX_IDLE = 100  # openai's max_keepalive_connections
_WAKE_POLL_SECONDS = 0.05  # Windows select slice so stop/shutdown wakes a blocked stream read
_USE_INTERRUPTIBLE_READ = sys.platform == "win32"
_DEFAULT_PORTS = {"http": 80, "https": 443}
_USER_AGENT = "praisonaiagents"
# Sent on every request. Unlike the SDK there are no X-Stainless-* headers and the
# User-Agent names praisonaiagents, not OpenAI/Python. Compressed bodies are decoded below.
_BASE_HEADERS = {"User-Agent": _USER_AGENT, "Accept-Encoding": "gzip, deflate"}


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
        logger.debug("Could not read openai's requirements; assuming httpx", exc_info=True)
        return False


def _new_ssl_context(cafile, capath):
    """TLS roots the installed openai SDK verifies against (httpx: certifi; httpx2: the system)."""
    import ssl
    if cafile or capath:  # httpx and httpx2: SSL_CERT_FILE wins over SSL_CERT_DIR
        ctx = ssl.create_default_context(cafile=cafile or None, capath=None if cafile else capath)
    elif _sdk_uses_httpx2():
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


def _clear_tls_errors():
    """Empty this thread's OpenSSL error queue after a failed exchange.

    With some OpenSSL versions (3.5.7, for example) a TLS read that ends in a socket error
    leaves it in the queue. The next read that this thread has to wait for, on any other
    connection, then fails with that old error although its request was sent. ``ssl`` has no
    call for this; a refused cipher list clears the queue."""
    import ssl
    with suppress(ssl.SSLError):
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).set_ciphers("none")


def _mtime(path):
    try:
        return os.stat(path).st_mtime_ns if path else None
    except OSError:
        return None


def _parse_proxy_env():
    """httpx's ``get_environment_proxies``, limited to forms both httpx and httpx2 read the same way."""
    import base64
    import re
    from urllib.parse import unquote
    from urllib.request import getproxies
    found = getproxies()
    proxies = {}
    for scheme in ("http", "https", "all"):
        value = found.get(scheme)
        if not value:
            continue
        parts = urlsplit(value if "://" in value else f"http://{value}")
        if parts.scheme != "http" or not parts.hostname:
            return {}, [], f"unsupported {scheme} proxy {parts.scheme}://"
        try:
            port = parts.port or 80
        except ValueError:
            return {}, [], f"invalid {scheme} proxy port"
        auth = None
        if ":" in unquote(parts.username or ""):
            return {}, [], f"{scheme} proxy user name has a colon"  # aiohttp refuses it (RFC 7617)
        if parts.username is not None:
            raw = f"{unquote(parts.username)}:{unquote(parts.password or '')}".encode("utf-8")
            auth = "Basic " + base64.b64encode(raw).decode("ascii")
        proxies[scheme] = (parts.hostname, port, auth, f"http://{parts.netloc}")  # aiohttp reads the credentials
    rules = []  # (kind, value): "exact"/"suffix" bypass the proxy; "cidr"/"star"/"other" read differently
    for entry in (h.strip() for h in found.get("no", "").split(",")):
        if not entry:
            continue
        if entry == "*":
            return {}, [], None
        entry = entry.lower()
        try:
            address = ipaddress.ip_address(entry)
            rules.append(("exact", str(address)))
            continue
        except ValueError:
            pass
        if "/" in entry and "://" not in entry:
            rules.append(("cidr", entry))  # httpx2 matches the network; httpx only its first address
        elif entry.startswith("*.") and "*" not in entry[1:] and entry.isascii() and ":" not in entry:
            rules.append(("star", re.compile(f"^.+{re.escape(entry[1:])}$")))
        elif any(c in entry for c in ":/[*") or not entry.isascii():
            rules.append(("other", entry))
        elif entry == "localhost":
            rules.append(("exact", entry))
        elif entry.startswith("."):  # ".example.com": subdomains only
            rules.append(("suffix", re.compile(f"^.+{re.escape(entry)}$")))
        else:  # "example.com": the domain and its subdomains
            rules.append(("suffix", re.compile(f"^(.+\\.)?{re.escape(entry)}$")))
    return proxies, rules, None


def _discard(session):
    """Mark a session of a loop that will not run again closed (its sockets die with the loop)."""
    connector = session.connector
    if connector is not None and not connector.closed:
        try:
            connector._close()
        except Exception:  # noqa: BLE001 - best effort on a dead loop
            logger.debug("Could not close a fast-path session", exc_info=True)


class FastTransport:
    """:class:`LLMTransportProtocol` on ``http.client`` (sync) and aiohttp (async)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._idle = {}  # pool key -> [(connection, idle since)]
        self._pid = os.getpid()
        self._ssl = {}  # (SSL_CERT_FILE, SSL_CERT_DIR) -> context
        self._ssl_lock = threading.Lock()
        self._proxy_cache = (None, None)
        self._proxy_keys_cache = (None, ())
        self._sessions = {}  # event loop -> (aiohttp session, closing generator, thread, process)

    def __del__(self, _discard=_discard):  # module names may be gone when the interpreter exits
        for session, *_ in list(getattr(self, "_sessions", {}).values()):
            _discard(session)

    def _ssl_context(self):
        key = (os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR"))
        key += tuple(_mtime(p) for p in key)  # a CA file replaced in place gets a fresh context
        with self._ssl_lock:  # shared by every thread that uses this transport
            ctx = self._ssl.get(key)
            if ctx is None:
                ctx = _new_ssl_context(*key[:2])
                for old in [k for k in self._ssl if k[:2] == key[:2]]:
                    del self._ssl[old]  # a replaced CA file's old context is not kept forever
                self._ssl[key] = ctx
            return ctx

    def env_reason(self, url):
        """Why this request's proxy/CA environment can't be honoured here, or ``None``."""
        if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
            try:
                self._ssl_context()  # httpx fails at client creation on a bad path; let the SDK say so
            except Exception as e:  # noqa: BLE001 - reported as the reason
                return f"CA settings: {e}"
        route = self._route(urlsplit(url))
        return route if isinstance(route, str) else None

    def _proxies(self):
        """``(proxies by scheme, no-proxy rules, unsupported reason)`` from the environment, cached."""
        # Runs on every request: compare the backing key set in C so large environments are not
        # decoded on every call, while still reading proxy values and detecting any added/removed key.
        raw = getattr(os.environ, "_data", None) if isinstance(os.environ, os._Environ) else None
        if raw is not None:
            raw_keys, proxy_names = self._proxy_keys_cache
            if raw_keys is None or raw.keys() != raw_keys:
                snapshot = tuple(raw)
                raw_keys = frozenset(snapshot)
                proxy_names = tuple(sorted(
                    k for k in map(os.environ.decodekey, snapshot) if k[-6:].lower() == "_proxy"
                ))
                self._proxy_keys_cache = (raw_keys, proxy_names)
            key = tuple((k, os.environ.get(k)) for k in proxy_names) + ("REQUEST_METHOD" in os.environ,)
        else:
            key = tuple(sorted((k, os.environ.get(k)) for k in os.environ if k[-6:].lower() == "_proxy")) \
                + ("REQUEST_METHOD" in os.environ,)
        cached_key, value = self._proxy_cache
        if cached_key != key:
            value = _parse_proxy_env()
            self._proxy_cache = (key, value)
        return value

    def _route(self, parts):
        """``None`` (direct), the proxy as ``(host, port, Proxy-Authorization, url)``, or a reason (str)
        when httpx and httpx2 could decide differently for this URL."""
        proxies, rules, reason = self._proxies()
        proxy = proxies.get(parts.scheme) or proxies.get("all")
        if reason or proxy is None:
            return reason or None
        host = (parts.hostname or "").lower()
        try:
            host = str(ipaddress.ip_address(host))
            is_ip = True
        except ValueError:
            is_ip = False
        unsure = None
        for kind, rule in rules:
            if (kind == "exact" and host == rule) or (kind == "suffix" and rule.match(host)):
                return None
            if kind == "other" or (kind == "cidr" and is_ip) or (kind == "star" and rule.match(host)):
                unsure = getattr(rule, "pattern", rule)
        return f"NO_PROXY entry {unsure!r} is read differently by httpx versions" if unsure else proxy

    def _proxy_for(self, parts):
        """The proxy for this hop, ``None`` for direct; raise when the route can't be decided here.

        The first hop's reason already sent the call to the SDK (``env_reason``), so this
        only raises on a redirect hop, which is never re-sent through the SDK.
        """
        route = self._route(parts)
        if isinstance(route, str):
            err = LLMTransportError("connect", f"redirect target needs proxy routing this path can't decide ({route})")
            err.retryable = False  # the same redirect would be refused again
            raise err
        return route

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
            for other in list(self._idle):  # expire idle sockets of every destination, not just this one
                fresh = [(c, t) for c, t in self._idle[other] if now - t < _KEEPALIVE_EXPIRY or c.close()]
                if fresh:
                    self._idle[other] = fresh
                else:
                    del self._idle[other]
            idle = self._idle.get(key)
            while idle:
                conn, _ = idle.pop()
                if _reusable(conn):
                    return conn
                conn.close()
        return None

    def _checkin(self, key, conn):
        with self._lock:
            idle = self._idle.setdefault(key, [])
            if sum(map(len, self._idle.values())) < _MAX_IDLE and self._pid == os.getpid():
                idle.append((conn, time.monotonic()))
                return
        conn.close()

    def close(self):
        """Close every idle pooled connection (sync); async sessions close with their event loop."""
        with self._lock:
            idle, self._idle = self._idle, {}
        for conns in idle.values():
            for conn, _ in conns:
                conn.close()

    def _route_key(self, parts):
        """Pool key for a request: a pooled TLS socket stays with the CA settings that verified it."""
        scheme, host, port = _origin(parts)
        return scheme, host, port, self._proxy_for(parts), self._ssl_context() if scheme == "https" else None

    @staticmethod
    def _connection(parts, key, connect_timeout, sock=None):
        """A connected ``http.client`` connection for ``key``; ``sock`` is an already
        connected TCP socket to use instead of connecting here (TLS and CONNECT still run here)."""
        import http.client
        scheme, _, port, proxy, ctx = key
        if proxy is not None and scheme == "https":  # CONNECT tunnel, then TLS to the target
            conn = http.client.HTTPSConnection(proxy[0], proxy[1], timeout=connect_timeout, context=ctx)
            conn.set_tunnel(parts.hostname, port, headers={"Proxy-Authorization": proxy[2]} if proxy[2] else None)
        elif proxy is not None:
            conn = http.client.HTTPConnection(proxy[0], proxy[1], timeout=connect_timeout)
        elif scheme == "https":
            conn = http.client.HTTPSConnection(parts.hostname, port, timeout=connect_timeout, context=ctx)
        else:
            conn = http.client.HTTPConnection(parts.hostname, port, timeout=connect_timeout)
        dial = conn._create_connection
        if sock is not None:
            sock.settimeout(connect_timeout)
            conn._create_connection = lambda *_args, **_kwargs: sock
        try:
            conn.connect()
        except TimeoutError as e:
            conn.close()
            raise LLMTransportError("connect_timeout", str(e) or "timed out") from e
        except OSError as e:
            conn.close()
            raise LLMTransportError("connect", str(e)) from e
        except http.client.HTTPException as e:  # e.g. a proxy's malformed CONNECT reply
            conn.close()
            raise LLMTransportError("protocol", str(e) or type(e).__name__) from e
        finally:
            conn._create_connection = dial  # a later reconnect dials normally
        return conn

    def open_stream(self, method, url, headers, json_body, timeout):
        """Like :meth:`send`, but return ``(status, headers, body)`` with the body still on the wire."""
        body = json_body
        headers = {**headers, "Accept-Encoding": "identity"}  # a compressed stream arrives in bursts
        for _ in range(_MAX_REDIRECTS + 1):
            status, response_headers, stream = self._send_once(method, url, headers, body, timeout, stream=True)
            try:
                nxt = _redirect(method, url, headers, body, status, response_headers)
            except BaseException:
                stream.close()
                raise
            if nxt is None:
                return status, response_headers, stream
            stream.close()
            method, url, headers, body = nxt
        raise LLMTransportError("protocol", "Exceeded maximum allowed redirects.")

    def _send_once(self, method, url, headers, body, timeout, key=None, inflight=None, conn=None, sock=None,
                   deadline=None, stream=False):
        parts = urlsplit(url)
        if key is None:
            key = self._route_key(parts)
        connect_timeout, read_timeout = timeout
        if deadline is not None:  # TLS and a CONNECT tunnel get what is left of the connect timeout
            connect_timeout = max(deadline - time.monotonic(), 0.001)
        if inflight is not None and not inflight.begin():  # cancelled before it started
            raise LLMTransportError("connect", "cancelled before the request was sent")
        if conn is None and sock is None:
            conn = self._checkout(key)
        if conn is None:
            conn = self._connection(parts, key, connect_timeout, sock)
        if inflight is not None:
            conn.auto_open = False  # a connection shut down by a cancel must never redial and resend
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        send_headers = {**_BASE_HEADERS, **headers}
        proxy = key[3]
        if proxy is not None and key[0] == "http":  # forward proxy: absolute-form target
            target = url.split("#")[0]
            if proxy[2]:
                send_headers["Proxy-Authorization"] = proxy[2]
        if stream:
            used = conn.sock  # http.client forgets it when the server will close the connection
            if used is None:
                conn.connect()
                used = conn.sock
                used.settimeout(read_timeout)
            wake = threading.Event() if _USE_INTERRUPTIBLE_READ else None
            response, _ = self._exchange(conn, method, target, send_headers, body, read_timeout, stream=True, wake=wake)
            response_headers = response.getheaders()
            return response.status, response_headers, _SyncBody(self, key, conn, conn.sock or used, response, wake=wake)
        response, data = self._exchange(conn, method, target, send_headers, body, read_timeout)
        if inflight is not None and not inflight.finish():  # cancelled meanwhile: socket was shut down
            conn.close()
        elif response.will_close:
            conn.close()
        else:
            conn.auto_open = True
            self._checkin(key, conn)
        response_headers, data = _decoded(response.getheaders(), data)
        return response.status, response_headers, data

    @staticmethod
    def _exchange(conn, method, target, send_headers, body, read_timeout, stream=False, wake=None):
        """``(response, body)``; with ``stream`` the body is left unread and is ``None``."""
        import http.client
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
                if stream:
                    if wake is None:
                        return conn.getresponse(), None
                    prev_response_class = conn.response_class
                    conn.response_class = _interruptible_response_class(http.client.HTTPResponse, wake)
                    try:
                        return conn.getresponse(), None
                    finally:
                        conn.response_class = prev_response_class
                with conn.getresponse() as response:
                    data = response.read()
            except TimeoutError as e:
                raise LLMTransportError("read_timeout", str(e) or "timed out") from e
            except (http.client.HTTPException, http.client.RemoteDisconnected) as e:
                raise LLMTransportError("protocol", str(e) or type(e).__name__) from e
            except OSError as e:
                raise LLMTransportError("read", str(e)) from e
        except BaseException:
            conn.close()
            if isinstance(conn, http.client.HTTPSConnection):
                _clear_tls_errors()
            raise
        return response, data

    # -- async ----------------------------------------------------------------

    async def _connect_on_loop(self, key, deadline):
        """A TCP socket to the request's first hop (the proxy, if any), connected on the
        event loop so that cancelling the call stops the connect at once. DNS and every
        address attempt share one deadline, as aiohttp's connect timeout does."""
        loop = asyncio.get_running_loop()
        _, host, port, proxy, _ = key
        if proxy is not None:
            host, port = proxy[0], proxy[1]

        def left():
            return max(deadline - time.monotonic(), 0)

        try:
            infos = await asyncio.wait_for(loop.getaddrinfo(host, port, type=socket.SOCK_STREAM), left())
        except (TimeoutError, asyncio.TimeoutError) as e:
            raise LLMTransportError("connect_timeout", f"resolving {host} timed out") from e
        except OSError as e:
            raise LLMTransportError("connect", str(e)) from e
        # Happy eyeballs (RFC 8305), as aiohttp does: try the addresses in order, starting the
        # next one every _HAPPY_EYEBALLS_DELAY without stopping those already running, so a
        # dead address can't hold up the others and a slow working one keeps the full deadline.
        async def attempt(family, kind, proto, address):
            sock = socket.socket(family, kind, proto)
            try:
                sock.setblocking(False)
                await loop.sock_connect(sock, address)
                return sock
            except BaseException:
                sock.close()
                raise

        # Alternate address families (IPv6, IPv4, IPv6, ...) as RFC 8305 and asyncio do, so a
        # run of dead addresses of one family can't hold up the other.
        families = {}
        for info in infos:
            families.setdefault(info[0], []).append(info)
        queue = [info for group in itertools.zip_longest(*families.values()) for info in group if info]
        running, winner, errors = set(), None, []
        try:
            while (queue or running) and winner is None and left() > 0:
                if queue:
                    family, kind, proto, _, address = queue.pop(0)
                    running.add(asyncio.ensure_future(attempt(family, kind, proto, address)))
                # A short timeout still leaves every queued address a turn.
                wait = min(_HAPPY_EYEBALLS_DELAY, left() / (len(queue) + 1)) if queue else left()
                done, running = await asyncio.wait(running, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task.exception() is None:
                        if winner is None:
                            winner = task.result()
                        else:
                            task.result().close()
                    elif isinstance(task.exception(), OSError):
                        errors.append(task.exception())
                    else:
                        raise task.exception()
        except BaseException:
            if winner is not None:  # never leak a connected socket on the way out
                winner.close()
            raise
        finally:
            for task in running:
                task.cancel()
            try:
                if running:  # let them close their sockets now, not on some later turn of the loop
                    await asyncio.gather(*running, return_exceptions=True)
            except BaseException:  # cancelled while cleaning up: the winner won't be returned
                if winner is not None:
                    winner.close()
                raise
            finally:
                for task in running:  # one may have connected in the turn a cancel reached us
                    if task.done() and not task.cancelled() and task.exception() is None:
                        if task.result() is not winner:
                            task.result().close()
        if winner is not None:
            return winner
        if running or left() <= 0:
            raise LLMTransportError("connect_timeout", f"connecting to {host} timed out")
        if not errors:
            raise LLMTransportError("connect", f"no address for {host}")
        if len(errors) == 1:
            raise LLMTransportError("connect", str(errors[0])) from errors[0]
        # As anyio reports it to the SDK: the error classifier has to see every attempt, since a
        # refused connection is final only when no address answered.
        raise LLMTransportError("connect", "All connection attempts failed") from _exception_group(errors)

    async def _asend_threaded_once(self, method, url, headers, body, timeout):
        parts = urlsplit(url)
        key = self._route_key(parts)
        conn = self._checkout(key)
        sock = deadline = None
        if conn is None:
            deadline = time.monotonic() + timeout[0]
            sock = await self._connect_on_loop(key, deadline)
        try:
            inflight = _Inflight(conn.sock if conn is not None else sock)
        except OSError as e:  # e.g. out of file descriptors
            (conn or sock).close()
            raise LLMTransportError("connect", str(e)) from e
        try:
            return await asyncio.to_thread(
                self._send_once, method, url, headers, body, timeout, key, inflight, conn, sock, deadline)
        except asyncio.CancelledError:
            # Close alone does not interrupt a blocking read in the worker thread.
            if not inflight.cancel():  # the worker never started: nobody else will close these
                (conn or sock).close()
            raise
        finally:
            inflight.close()

    async def asend(self, method, url, headers, json_body, timeout):
        # A lone sync caller (agent.start()) runs the sync client in a thread instead of
        # loading aiohttp. Only with finite timeouts, so that every worker thread ends
        # by itself too, whatever a cancel could not reach. Not on Windows for now: no test
        # there yet shows a socket shutdown waking the worker as it does on Linux and macOS.
        if sys.platform == "win32" or not _sync_caller_alone() or any(t is None or not 0 < t < float("inf") for t in timeout):
            return await self._asend_aiohttp(method, url, headers, json_body, timeout)
        body = json_body
        for _ in range(_MAX_REDIRECTS + 1):
            status, response_headers, data = await self._asend_threaded_once(method, url, headers, body, timeout)
            nxt = _redirect(method, url, headers, body, status, response_headers)
            if nxt is None:
                return status, response_headers, data
            method, url, headers, body = nxt
        raise LLMTransportError("protocol", "Exceeded maximum allowed redirects.")

    async def _asend_aiohttp(self, method, url, headers, json_body, timeout):
        import aiohttp
        session = await self._session(aiohttp)
        connect_timeout, read_timeout = timeout
        client_timeout = aiohttp.ClientTimeout(total=None, connect=connect_timeout, sock_connect=connect_timeout,
                                               sock_read=read_timeout)
        body = json_body
        for _ in range(_MAX_REDIRECTS + 1):
            kwargs = {"ssl": self._ssl_context()} if url.startswith("https:") else {}
            proxy = self._proxy_for(urlsplit(url))
            if proxy is not None:
                kwargs["proxy"] = proxy[3]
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

    async def aopen_stream(self, method, url, headers, json_body, timeout):
        """Async twin of :meth:`open_stream`."""
        import aiohttp
        session = await self._session(aiohttp)
        connect_timeout, read_timeout = timeout
        client_timeout = aiohttp.ClientTimeout(total=None, connect=connect_timeout, sock_connect=connect_timeout,
                                               sock_read=read_timeout)
        body = json_body
        headers = {**headers, "Accept-Encoding": "identity"}
        for _ in range(_MAX_REDIRECTS + 1):
            kwargs = {"ssl": self._ssl_context()} if url.startswith("https:") else {}
            proxy = self._proxy_for(urlsplit(url))
            if proxy is not None:
                kwargs["proxy"] = proxy[3]
            try:
                response = await session.request(method, url, data=body, headers=headers, allow_redirects=False,
                                                 timeout=client_timeout, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - mapped to a kind, or re-raised
                raise _aiohttp_error(aiohttp, e) from e
            status, response_headers = response.status, list(response.headers.items())
            try:
                nxt = _redirect(method, url, headers, body, status, response_headers)
            except BaseException:
                response.close()
                raise
            if nxt is None:
                return status, response_headers, _AsyncBody(aiohttp, response, response_headers)
            response.close()
            method, url, headers, body = nxt
        raise LLMTransportError("protocol", "Exceeded maximum allowed redirects.")

    async def _session(self, aiohttp):
        """This event loop's session; closed when ``asyncio.run`` shuts the loop down."""
        loop = asyncio.get_running_loop()
        with self._lock:
            entry = self._sessions.get(loop)
            if entry is not None and not entry[0].closed:
                return entry[0]
            # An ended thread may leave its loop open. After a fork the parent's threads only look ended.
            for other in [lp for lp, (_, _, thread, pid) in self._sessions.items() if lp.is_closed()
                          or (pid == os.getpid() and not thread.is_alive() and not lp.is_running())]:
                _discard(self._sessions.pop(other)[0])
        connector = aiohttp.TCPConnector(limit=1000, limit_per_host=0, keepalive_timeout=_KEEPALIVE_EXPIRY)
        session = aiohttp.ClientSession(connector=connector, trust_env=False, auto_decompress=False,
                                        headers=_BASE_HEADERS,
                                        cookie_jar=aiohttp.DummyCookieJar())  # shared by clients: keep no cookies
        closer = close_with_loop(session.close)
        with self._lock:
            entry = self._sessions.get(loop)
            if entry is None or entry[0].closed:
                self._sessions[loop] = (session, closer, threading.current_thread(), os.getpid())
                return session
        await closer.aclose()  # another first call on this loop stored its session meanwhile
        return entry[0]


def _inflater(headers):
    """Undoes a compressed stream that the server sent although it was asked not to."""
    encoding = (_header(headers, "content-encoding") or "").strip().lower()
    if encoding not in ("gzip", "x-gzip", "deflate"):
        return None
    import zlib
    return zlib.decompressobj(zlib.MAX_WBITS | 32)  # gzip or zlib, by the header of the data


def _inflate(inflater, data):
    if inflater is None:
        return data
    import zlib
    try:
        return inflater.decompress(data)
    except zlib.error as e:
        raise LLMTransportError("protocol", f"Error decoding the stream: {e}") from e


_DRAIN_SECONDS = 1.0  # how long to wait for the end of a body after its last event


class _InterruptibleRawIO(io.RawIOBase):
    """Raw socket reader that polls with ``select`` so a wake event unblocks reads on Windows.

    Avoids short socket timeouts on ``socket.SocketIO`` (which permanently poison the stream
    with ``_timeout_occurred``), owns the original ``makefile`` wrapper so ``Connection: close``
    keeps the descriptor open until the body closes, and uses non-blocking ``recv_into`` on TLS
    sockets so a stalled partial TLS record still checks ``_wake``.
    """

    def __init__(self, sock, wake, poll=_WAKE_POLL_SECONDS, owner=None):
        self._sock = sock
        self._wake = wake
        self._poll = poll
        self._owner = owner

    def readable(self):
        return True

    def readinto(self, b):
        if self._wake.is_set():
            raise OSError(errno.EBADF, "stream closed")
        timeout = self._sock.gettimeout()
        pending = getattr(self._sock, "pending", None)
        is_tls = pending is not None
        if timeout == 0 or (is_tls and pending() > 0):
            return self._sock.recv_into(b)
        deadline = None if timeout is None else time.monotonic() + timeout
        want_read = None
        if is_tls:
            import ssl
            want_read = ssl.SSLWantReadError
        while True:
            if self._wake.is_set():
                raise OSError(errno.EBADF, "stream closed")
            if deadline is None:
                wait = self._poll
            else:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("timed out")
                wait = min(self._poll, remaining)
            try:
                ready, _, err = select.select([self._sock], [], [self._sock], wait)
            except (OSError, ValueError):
                if self._wake.is_set():
                    raise OSError(errno.EBADF, "stream closed") from None
                raise
            if ready or err:
                if self._wake.is_set():
                    raise OSError(errno.EBADF, "stream closed")
                if is_tls:
                    try:
                        self._sock.settimeout(0.0)
                        try:
                            return self._sock.recv_into(b)
                        finally:
                            with suppress(OSError):
                                self._sock.settimeout(timeout)
                    except (BlockingIOError, want_read):
                        continue
                try:
                    return self._sock.recv_into(b)
                except BlockingIOError:
                    continue

    def close(self):
        self._wake.set()
        try:
            super().close()
        finally:
            if self._owner is not None:
                owner, self._owner = self._owner, None
                owner.close()


def _interruptible_response_class(base_cls, wake):
    """Return an ``HTTPResponse`` subclass backed by :class:`_InterruptibleRawIO`."""

    class _InterruptibleHTTPResponse(base_cls):
        def __init__(self, sock, debuglevel=0, method=None, url=None):
            super().__init__(sock, debuglevel=debuglevel, method=method, url=url)
            self.fp = io.BufferedReader(
                _InterruptibleRawIO(sock, wake, _WAKE_POLL_SECONDS, owner=self.fp)
            )

    return _InterruptibleHTTPResponse


class _SyncBody:
    """The unread body of a streamed answer; gives its connection back once read to the end."""

    def __init__(self, transport, key, conn, sock, response, wake=None):
        self.sock = sock
        self._wake = wake
        self._transport, self._key, self._conn, self._response = transport, key, conn, response
        self._inflater = _inflater(response.getheaders())
        self._done = False

    def read_chunk(self):
        """The next bytes as they arrive; ``b""`` at the end."""
        import http.client
        while not self._done:
            try:
                data = self._response.read1(65536)
                if not data and self._response.length:  # read1() does not report a short body
                    raise LLMTransportError("protocol", "The server closed the connection before the body ended")
            except TimeoutError as e:
                self.close()
                raise LLMTransportError("read_timeout", str(e) or "timed out") from e
            except http.client.HTTPException as e:
                self.close()
                raise LLMTransportError("protocol", str(e) or type(e).__name__) from e
            except (OSError, ValueError, AttributeError) as e:  # the last two: closed while reading
                self.close()
                raise LLMTransportError("read", str(e)) from e
            except LLMTransportError:
                self.close()
                raise
            if not data:
                self._release()
                break
            data = _inflate(self._inflater, data)
            if data:
                return data
        return b""

    def drain(self):
        """Read what follows the last event, so that the connection can be used again."""
        import http.client
        deadline = time.monotonic() + _DRAIN_SECONDS  # for the whole rest, however it trickles in
        try:
            while not self._done:
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self.sock.settimeout(left)
                if not self._response.read1(65536):
                    if not self._response.length:
                        self._release()
                    break
        except (OSError, ValueError, AttributeError, http.client.HTTPException):  # as in read_chunk
            logger.debug("A finished stream's connection is not reused", exc_info=True)
        self.close()

    def _release(self):
        self._done = True
        response, conn = self._response, self._conn
        if response.will_close or not response.isclosed():
            response.close()
            conn.close()
        else:
            self._transport._checkin(self._key, conn)

    def close(self):
        """Drop the connection; does nothing once the body was read to the end."""
        if self._done:
            return
        self._done = True
        if self._wake is not None:
            self._wake.set()
        with suppress(OSError):
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes a read in another thread
        self._conn.close()
        with suppress(OSError):
            self._response.close()  # after ``Connection: close`` it holds the socket, not the connection
        if self._key[0] == "https":
            _clear_tls_errors()


class _AsyncBody:
    """Async twin of :class:`_SyncBody`, over an aiohttp response."""

    def __init__(self, aiohttp, response, headers):
        self._aiohttp, self._response = aiohttp, response
        self._inflater = _inflater(headers)

    async def read_chunk(self):
        while True:
            try:
                data = await self._response.content.readany()
            except asyncio.CancelledError:
                self.close()
                raise
            except Exception as e:  # noqa: BLE001 - mapped to a kind
                self.close()
                raise _aiohttp_error(self._aiohttp, e) from e
            if not data:
                self._response.release()
                return b""
            data = _inflate(self._inflater, data)
            if data:
                return data

    async def drain(self):
        async def rest():
            while await self.read_chunk():
                pass
        try:
            await asyncio.wait_for(rest(), _DRAIN_SECONDS)
        except (LLMTransportError, asyncio.TimeoutError):
            logger.debug("A finished stream's connection is not reused", exc_info=True)
        self.close()

    def close(self):
        if self._response.content.at_eof():
            self._response.release()
        else:
            self._response.close()


class _Inflight:
    """Lets a cancel on the event loop stop one threaded send at once.

    It holds a duplicate of the connection's socket for the whole call: a TLS wrap
    detaches the original socket object, but a shutdown of the duplicate still ends
    the shared connection, so the worker's blocking handshake, read or write fails
    at once and it closes the connection. The worker's own socket objects are never
    touched from the event loop thread."""

    __slots__ = ("_lock", "_dup", "_started", "_done", "_cancelled")

    def __init__(self, sock):
        self._lock = threading.Lock()
        self._dup = socket.socket(sock.family, sock.type, sock.proto, fileno=socket.dup(sock.fileno()))
        self._started = self._done = self._cancelled = False

    def begin(self):
        """Called by the worker before it uses the connection; False if already cancelled."""
        with self._lock:
            self._started = True
            return not self._cancelled

    def finish(self):
        """Called by the worker once the exchange is over; False if it was cancelled meanwhile."""
        with self._lock:
            self._done = True
            return not self._cancelled

    def cancel(self):
        """Stop the worker's connection if it is in use; True if the worker had started."""
        with self._lock:
            self._cancelled = True
            if self._started and not self._done:
                with suppress(OSError):
                    self._dup.shutdown(socket.SHUT_RDWR)
            return self._started

    def close(self):
        with self._lock:
            self._dup.close()


def _reusable(conn):
    """False if an idle pooled socket was closed by the server (as httpcore checks)."""
    import select
    sock = conn.sock
    if sock is None:
        return False
    try:
        # select() rejects valid descriptors above FD_SETSIZE on Unix.
        if hasattr(select, "poll"):
            poller = select.poll()
            poller.register(sock, select.POLLIN)
            return not poller.poll(0)
        readable, _, _ = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return False
    return not readable


def _exception_group(errors):
    """Keep individual address failures available to the retry classifier."""
    message = "multiple connection attempts failed"
    if sys.version_info >= (3, 11):
        return ExceptionGroup(message, errors)
    group = LLMTransportError("connect", message)
    group.exceptions = tuple(errors)
    return group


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
