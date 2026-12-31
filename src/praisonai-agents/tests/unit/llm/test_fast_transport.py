"""The built-in fast-path transport: pooling, timeouts, errors, redirects, cancellation, loading."""

import asyncio
import gc
import gzip
import logging
import select
import socket
import sys
import threading
import time

import pytest

from praisonaiagents.llm import _fast_client, _fast_transport
from praisonaiagents.llm._fast_transport import FastTransport
from praisonaiagents.llm.protocols import LLMTransportError

H = {"Content-Type": "application/json", "Authorization": "Bearer k"}


@pytest.fixture(autouse=True)
def clean_proxy_env(monkeypatch):
    import os
    for name in list(os.environ):
        if name.lower().endswith("_proxy") or name in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUEST_METHOD"):
            monkeypatch.delenv(name)


class RawServer:
    """A loopback HTTP/1.1 server; ``reply(request)`` returns raw response bytes or None (hang)."""

    def __init__(self, reply):
        self.reply, self.requests, self.peers, self.conns = reply, [], [], []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(64)
        self.port = self.sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.closed = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while True:
            try:
                conn, peer = self.sock.accept()
            except OSError:
                return
            self.conns.append(conn)
            self.peers.append(peer)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        buf = b""
        with conn:
            while True:
                while b"\r\n\r\n" not in buf:
                    chunk = conn.recv(65536)
                    if not chunk:
                        self.closed.set()
                        return
                    buf += chunk
                head, _, buf = buf.partition(b"\r\n\r\n")
                lines = head.decode("latin-1").split("\r\n")
                headers = {k.strip().lower(): v.strip() for k, v in (line.split(":", 1) for line in lines[1:])}
                length = int(headers.get("content-length", 0))
                while len(buf) < length:
                    buf += conn.recv(65536)
                body, buf = buf[:length], buf[length:]
                method, path, _ = lines[0].split(" ", 2)
                request = {"method": method, "path": path, "headers": headers, "body": body}
                self.requests.append(request)
                out = self.reply(request)
                if out is None:
                    conn.settimeout(10)
                    try:
                        conn.recv(1)  # hang until the client goes away
                    except OSError:
                        pass
                    self.closed.set()
                    return
                conn.sendall(out)
                if not out or b"connection: close" in out.lower():
                    return

    def close(self):
        self.sock.close()


def ok(body=b'{"ok":true}', status="200 OK", extra=b""):
    return b"HTTP/1.1 " + status.encode() + b"\r\ncontent-length: " + str(len(body)).encode() + b"\r\n" + extra \
        + b"\r\n" + body


@pytest.fixture
def server():
    made = []

    def make(reply):
        made.append(RawServer(reply))
        return made[-1]
    yield make
    for s in made:
        s.close()


def run(coro):
    return asyncio.run(coro)


def both(transport, url, timeout=(5, 5), headers=H, body=b"{}"):
    """``[sync result, async result]``; an error is returned, not raised."""
    out = []
    for call in (lambda: transport.send("POST", url, headers, body, timeout),
                 lambda: run(transport.asend("POST", url, headers, body, timeout))):
        try:
            out.append(call())
        except LLMTransportError as e:
            out.append(e)
    return out


def test_sends_the_request_and_returns_status_headers_body(server):
    srv = server(lambda r: ok(b'{"x":1}', "201 Created", b"x-a: 1\r\n"))
    for status, headers, body in both(FastTransport(), srv.url + "/v1/chat/completions?q=1"):
        assert status == 201 and body == b'{"x":1}' and ("x-a", "1") in [(k.lower(), v) for k, v in headers]
    for req in srv.requests:
        assert req["method"] == "POST" and req["path"] == "/v1/chat/completions?q=1" and req["body"] == b"{}"
        assert req["headers"]["authorization"] == "Bearer k"


def test_non_2xx_is_returned_not_raised(server):
    srv = server(lambda r: ok(b'{"error":{}}', "429 Too Many Requests", b"retry-after: 1\r\n"))
    assert [r[0] for r in both(FastTransport(), srv.url + "/v1")] == [429, 429]


def test_keep_alive_reuses_one_connection(server):
    srv = server(lambda r: ok())
    t = FastTransport()
    for _ in range(3):
        assert t.send("POST", srv.url + "/a", H, b"{}", (5, 5))[0] == 200
    assert len(srv.peers) == 1

    async def three():
        for _ in range(3):
            assert (await t.asend("POST", srv.url + "/a", H, b"{}", (5, 5)))[0] == 200
    run(three())
    assert len(srv.peers) == 2 and len(srv.requests) == 6


def test_idle_socket_above_select_limit_can_be_reused():
    import select
    from types import SimpleNamespace

    fcntl = pytest.importorskip("fcntl")
    if not hasattr(select, "poll"):
        pytest.skip("poll is unavailable")
    local, peer = socket.socketpair()
    with local, peer:
        try:
            fd = fcntl.fcntl(local, fcntl.F_DUPFD, 1024)
        except OSError:
            pytest.skip("process descriptor limit is too low")
        with socket.socket(fileno=fd) as high:
            conn = SimpleNamespace(sock=high)
            assert _fast_transport._reusable(conn)
            peer.close()
            assert not _fast_transport._reusable(conn)


def test_a_connection_the_server_closed_is_not_reused(server):
    srv = server(lambda r: ok(extra=b"connection: close\r\n") if len(srv.requests) == 1 else ok())
    t = FastTransport()
    assert [t.send("POST", srv.url, H, b"{}", (5, 5))[0] for _ in range(3)] == [200, 200, 200]
    assert len(srv.peers) == 2


def test_idle_connection_closed_by_the_server_is_dropped(server):
    srv = server(lambda r: ok())
    t = FastTransport()
    t.send("POST", srv.url, H, b"{}", (5, 5))
    (conn, _), = t._idle[("http", "127.0.0.1", srv.port, None, None)]
    srv.conns[0].shutdown(socket.SHUT_RDWR)  # the server closes it, without having said so
    assert select.select([conn.sock], [], [], 5)[0]  # its FIN has arrived
    assert t.send("POST", srv.url, H, b"{}", (5, 5))[0] == 200
    assert len(srv.peers) == 2


def test_pool_is_thread_safe(server):
    srv = server(lambda r: ok())
    t, errors = FastTransport(), []

    def worker():
        try:
            for _ in range(20):
                assert t.send("POST", srv.url, H, b"{}", (5, 5))[0] == 200
        except Exception as e:  # noqa: BLE001 - reported below
            errors.append(e)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors and len(srv.requests) == 160 and len(srv.peers) <= 8


def test_connection_refused_is_a_connect_error():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    for err in both(FastTransport(), f"http://127.0.0.1:{port}/v1"):
        assert isinstance(err, LLMTransportError) and err.kind == "connect"
        assert isinstance(err.__cause__, (OSError, Exception))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux listen-backlog behaviour")
def test_connect_timeout_is_its_own_kind():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(0)
    port = srv.getsockname()[1]
    filler = []
    for _ in range(3):  # fill the backlog so the next SYN goes unanswered
        s = socket.socket()
        s.setblocking(False)
        s.connect_ex(("127.0.0.1", port))
        filler.append(s)
    time.sleep(0.1)
    try:
        started = time.monotonic()
        results = both(FastTransport(), f"http://127.0.0.1:{port}/v1", timeout=(0.3, 30))
        assert time.monotonic() - started < 10  # the 30 s read timeout did not apply
        assert [getattr(e, "kind", e) for e in results] == ["connect_timeout", "connect_timeout"]
    finally:
        for s in filler:
            s.close()
        srv.close()


def test_read_timeout_applies_per_read_not_to_connect(server):
    srv = server(lambda r: None)
    started = time.monotonic()
    results = both(FastTransport(), srv.url, timeout=(30, 0.3))
    assert time.monotonic() - started < 10
    assert [getattr(e, "kind", e) for e in results] == ["read_timeout", "read_timeout"]


class DripServer(RawServer):
    """Sends a 6-byte body one byte every 0.2 s."""

    def _serve(self, conn):
        with conn:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\n\r\n")
            for ch in b"abcdef":
                time.sleep(0.2)
                conn.sendall(bytes([ch]))
            conn.recv(1)


def test_slow_but_steady_body_is_not_a_timeout():
    srv = DripServer(None)
    try:  # 1.2 s in all, each gap under the 0.5 s per-read limit
        assert [r[2] for r in both(FastTransport(), srv.url, timeout=(5, 0.5))] == [b"abcdef", b"abcdef"]
    finally:
        srv.close()


@pytest.mark.parametrize("answer", [b"", b"HTTP/1.1 200 OK\r\ncontent-length: 100\r\nconnection: close\r\n\r\npart"])
def test_disconnect_before_a_full_answer_is_a_protocol_error(server, answer):
    srv = server(lambda r: answer)
    for err in both(FastTransport(), srv.url):
        assert isinstance(err, LLMTransportError) and err.kind == "protocol", err


def test_gzip_body_is_decoded(server):
    payload = gzip.compress(b'{"a":1}')
    srv = server(lambda r: ok(payload, extra=b"content-encoding: gzip\r\n"))
    for status, headers, body in both(FastTransport(), srv.url):
        assert body == b'{"a":1}' and "content-encoding" not in [k.lower() for k, _ in headers]
    assert [r["headers"].get("accept-encoding") for r in srv.requests] == ["gzip, deflate"] * 2  # as httpx asks


# -- redirects (as httpx follows them for the openai SDK) ---------------------------

def test_307_keeps_method_and_body_and_302_becomes_get(server):
    target = server(lambda r: ok())

    def reply(r):
        code = b"307 Temporary Redirect" if r["path"] == "/keep" else b"302 Found"
        return b"HTTP/1.1 " + code + b"\r\nlocation: " + target.url.encode() + b"/next\r\ncontent-length: 0\r\n\r\n"
    origin = server(reply)
    t = FastTransport()
    for path in ("/keep", "/get"):
        assert [r[0] for r in both(t, origin.url.replace("127.0.0.1", "localhost") + path)] == [200, 200]
    keep, get = target.requests[:2], target.requests[2:]
    assert [(r["method"], r["body"]) for r in keep] == [("POST", b"{}")] * 2
    assert [(r["method"], r["body"]) for r in get] == [("GET", b"")] * 2
    # localhost -> 127.0.0.1 is another origin: the credentials stay behind
    assert all("authorization" not in r["headers"] for r in target.requests)


def test_same_origin_redirect_keeps_authorization(server):
    srv = server(lambda r: ok() if r["path"] == "/b" else
                 b"HTTP/1.1 308 Permanent Redirect\r\nlocation: /b\r\ncontent-length: 0\r\n\r\n")
    assert [r[0] for r in both(FastTransport(), srv.url + "/a")] == [200, 200]
    assert [r["headers"].get("authorization") for r in srv.requests] == ["Bearer k"] * 4


def test_redirect_loop_stops_after_twenty(server):
    srv = server(lambda r: b"HTTP/1.1 307 Temporary Redirect\r\nlocation: /again\r\ncontent-length: 0\r\n\r\n")
    for err in both(FastTransport(), srv.url):
        assert isinstance(err, LLMTransportError) and err.kind == "protocol"
    assert len(srv.requests) == 2 * 21


# -- async cancellation ---------------------------------------------------------

def test_cancelling_asend_aborts_the_request(server):
    srv = server(lambda r: None)
    t = FastTransport()

    async def go():
        task = asyncio.ensure_future(t.asend("POST", srv.url, H, b"{}", (5, 60)))
        try:
            deadline = time.monotonic() + 5
            while not srv.requests:
                assert not task.done(), f"asend ended before the request arrived: {task.exception()!r}"
                assert time.monotonic() < deadline, "the request never reached the server"
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
    started = time.monotonic()
    run(go())
    assert srv.closed.wait(5), "the connection was not closed"
    assert time.monotonic() - started < 5


# -- loading --------------------------------------------------------------------

@pytest.fixture
def default_slot(monkeypatch):
    monkeypatch.setattr(_fast_client, "_transport", _fast_client._DEFAULT)
    monkeypatch.setenv("PRAISONAI_NATIVE", "1")


def test_flag_alone_loads_the_builtin_transport(default_slot):
    assert isinstance(_fast_client.get_llm_transport(), FastTransport)
    assert _fast_client.get_llm_transport() is _fast_client.get_llm_transport()


def test_flag_off_loads_nothing(default_slot, monkeypatch):
    monkeypatch.setenv("PRAISONAI_NATIVE", "0")
    assert _fast_client.get_llm_transport() is None
    assert _fast_client._transport is _fast_client._DEFAULT


@pytest.mark.parametrize("asked", [True, False])
def test_missing_aiohttp_uses_the_sdk_and_warns_only_who_asked(default_slot, monkeypatch, caplog, asked):
    import importlib.util
    if not asked:
        monkeypatch.delenv("PRAISONAI_NATIVE")
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "aiohttp" else real(name, *a))
    with caplog.at_level(logging.WARNING, logger=_fast_client.logger.name):
        assert _fast_client.get_llm_transport() is None
        assert _fast_client.get_llm_transport() is None
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == asked
    assert all("aiohttp" in w.getMessage() for w in warnings)
    from praisonaiagents.llm.openai_client import OpenAIClient
    import openai
    assert isinstance(OpenAIClient(api_key="k", base_url="http://127.0.0.1:9/v1").sync_client, openai.OpenAI)


# -- proxies and CA settings ----------------------------------------------------

def test_tunnel_through_a_connect_proxy_with_auth_and_custom_ca(clean_proxy_env, monkeypatch, tmp_path):
    from ._fake_llm_transport import LocalProxy, ScriptedServer, completion, tls_files
    ca, cert, key = tls_files(tmp_path)
    monkeypatch.setenv("SSL_CERT_FILE", ca)
    proxy, target = LocalProxy(), ScriptedServer([(200, {}, completion())], tls=(cert, key))
    monkeypatch.setenv("https_proxy", proxy.url.replace("http://", "http://u%40x:p%3Aw@"))
    try:
        t = FastTransport()
        assert t.env_reason(target.url) is None
        for _ in range(2):
            results = both(t, target.url + "/chat/completions")
            assert [getattr(r, "kind", None) or r[0] for r in results] == [200, 200], results
    finally:
        proxy.close()
        target.close()
    # sync: one tunnel, reused; async: one per event loop (each asyncio.run here)
    assert [(m, a) for m, _, a in proxy.seen] == [("CONNECT", "Basic dUB4OnA6dw==")] * 3
    assert len(target.requests) == 4


def test_unknown_ca_is_a_connect_error(clean_proxy_env, tmp_path):
    from ._fake_llm_transport import ScriptedServer, completion, tls_files
    _, cert, key = tls_files(tmp_path)
    target = ScriptedServer([(200, {}, completion())], tls=(cert, key))
    try:
        for err in both(FastTransport(), target.url):
            assert isinstance(err, LLMTransportError) and err.kind == "connect"
    finally:
        target.close()


ENVS = [
    {"HTTP_PROXY": "http://p:1"},
    {"HTTPS_PROXY": "p:2", "http_proxy": "http://q:3"},
    {"ALL_PROXY": "http://p:1", "NO_PROXY": "127.0.0.1,localhost"},
    {"all_proxy": "http://p:1", "no_proxy": ".corp.example, example.org,::1"},
    {"HTTP_PROXY": "http://p:1", "HTTPS_PROXY": "http://p:2", "NO_PROXY": "Example.ORG"},
    {"ALL_PROXY": "http://p:1", "NO_PROXY": "10.0.0.0/8,*.svc.local"},
    {"HTTP_PROXY": "http://p:1", "NO_PROXY": "*"},
    {"HTTP_PROXY": "http://p:1", "REQUEST_METHOD": "GET"},
]
URLS = ["http://127.0.0.1:8000/v1", "http://localhost/v1", "https://api.openai.com/v1", "http://example.org/v1",
        "http://a.example.org/v1", "http://wexample.org/v1", "https://x.corp.example/v1", "http://corp.example/v1",
        "http://10.1.2.3/v1", "http://a.svc.local/v1", "http://[::1]:8000/v1", "http://host:8080/v1"]


@pytest.mark.parametrize("env", ENVS, ids=range(len(ENVS)))
def test_proxy_choice_matches_the_installed_httpx(clean_proxy_env, monkeypatch, env):
    """Wherever the transport decides (no ``env_reason``), it picks what the SDK's httpx would."""
    from openai import _base_client
    hx = getattr(_base_client, "httpx2", None) or _base_client.httpx
    utils = __import__(hx.__name__ + "._utils", fromlist=["x"])
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    patterns = sorted((utils.URLPattern(k), v) for k, v in utils.get_environment_proxies().items())
    t, decided = FastTransport(), 0
    for url in URLS:
        if t.env_reason(url):
            continue
        decided += 1
        expected = next((v for p, v in patterns if p.matches(hx.URL(url))), None)
        route = t._proxy_for(__import__("urllib.parse").parse.urlsplit(url))
        got = None if route is None else route[3]
        assert got == expected, (url, env)
    assert decided >= len(URLS) // 2


def test_entries_httpx_versions_read_differently_send_the_call_to_the_sdk(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "http://p:1")
    monkeypatch.setenv("NO_PROXY", "host:8080")
    assert FastTransport().env_reason("https://api.openai.com/v1")
    monkeypatch.setenv("NO_PROXY", "10.0.0.0/8")
    assert FastTransport().env_reason("http://10.1.2.3/v1") and not FastTransport().env_reason("http://a.b/v1")
    monkeypatch.setenv("NO_PROXY", "")
    for proxy in ("socks5://p:1", "https://p:1", "http://us%3Aer:pw@p:1"):
        monkeypatch.setenv("ALL_PROXY", proxy)
        assert FastTransport().env_reason("http://a.b/v1"), proxy


# -- review round 3 -----------------------------------------------------------------

def test_redirect_to_an_undecidable_proxy_route_is_an_error_not_a_direct_send(server, monkeypatch):
    target = server(lambda r: ok())
    origin = server(lambda r: b"HTTP/1.1 307 Temporary Redirect\r\nlocation: " + target.url.encode()
                    + b"/next\r\ncontent-length: 0\r\n\r\n")
    t = FastTransport()
    monkeypatch.setattr(t, "_route", lambda parts: None if parts.port == origin.port else "undecidable")
    for call in (lambda: t.send("POST", origin.url, H, b"{}", (5, 5)),
                 lambda: run(t.asend("POST", origin.url, H, b"{}", (5, 5)))):
        with pytest.raises(LLMTransportError) as info:
            call()
        assert info.value.kind == "connect" and info.value.retryable is False  # never retried
    assert target.requests == []


def test_a_request_reads_only_the_proxy_values_from_the_environment(clean_proxy_env, monkeypatch):
    """The proxy check runs on every request, so its cost must not grow with the environment."""
    monkeypatch.setenv("SOME_UNRELATED_SETTING", "x")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "a.test")
    t = FastTransport()
    assert t.env_reason("http://b.test/v1") is None  # parsed and cached
    environ, read = type(_fast_transport.os.environ), []
    real = environ.__getitem__
    monkeypatch.setattr(environ, "__getitem__", lambda self, key: read.append(key) or real(self, key))
    assert t.env_reason("http://b.test/v1") is None
    assert "HTTP_PROXY" in read and "SOME_UNRELATED_SETTING" not in read


@pytest.mark.skipif(sys.platform == "win32", reason="environment names have no case on Windows")
def test_a_proxy_changed_mid_process_is_seen_whatever_its_case(clean_proxy_env, monkeypatch):
    from urllib.parse import urlsplit
    t, url = FastTransport(), urlsplit("http://b.test/v1")
    assert t._route(url) is None
    monkeypatch.setenv("Http_Proxy", "http://127.0.0.1:1")
    assert t._route(url)[:2] == ("127.0.0.1", 1)
    monkeypatch.setenv("Http_Proxy", "http://127.0.0.1:2")
    assert t._route(url)[:2] == ("127.0.0.1", 2)
    monkeypatch.delenv("Http_Proxy")
    assert t._route(url) is None


def test_env_reason_tracks_mid_process_openai_and_sdk_only_env_changes(clean_proxy_env, monkeypatch):
    """Caching the environment key snapshot must stay exact on add/remove and transport differences."""
    import logging
    import os
    from praisonaiagents.llm import _fast_client

    for name in [k for k in os.environ if k.upper().startswith("OPENAI_") and k.upper() not in _fast_client._OPENAI_ENV]:
        monkeypatch.delenv(name, raising=False)
    for i in range(150):
        monkeypatch.setenv(f"EXTRA_ENV_CACHE_TEST_{i}", "v")

    loggers = [logging.getLogger(name) for name in ("openai", "httpx", "httpx2")]
    prev_levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(logging.WARNING)
    try:
        t_with = FastTransport()
        t_without = object()
        assert _fast_client._env_reason(t_with) is None
        assert _fast_client._env_reason(t_without) is None

        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        assert _fast_client._env_reason(t_with) is None
        assert _fast_client._env_reason(t_without) == "HTTP_PROXY"

        monkeypatch.setenv("OPENAI_CUSTOM_UNKNOWN_FLAG", "1")
        assert _fast_client._env_reason(t_with) == "OPENAI_CUSTOM_UNKNOWN_FLAG"
        assert _fast_client._env_reason(t_without) in ("HTTP_PROXY", "OPENAI_CUSTOM_UNKNOWN_FLAG")

        monkeypatch.delenv("OPENAI_CUSTOM_UNKNOWN_FLAG")
        assert _fast_client._env_reason(t_with) is None
        assert _fast_client._env_reason(t_without) == "HTTP_PROXY"

        monkeypatch.delenv("HTTP_PROXY")
        assert _fast_client._env_reason(t_without) is None
    finally:
        for lg, level in zip(loggers, prev_levels):
            lg.setLevel(level)


def test_async_session_keeps_no_cookies(server):
    srv = server(lambda r: ok(extra=b"set-cookie: sid=abc; Path=/\r\n"))
    t = FastTransport()

    async def go():
        await t.asend("POST", srv.url, H, b"{}", (5, 5))
        await t.asend("POST", srv.url, H, b"{}", (5, 5))
    run(go())
    assert "cookie" not in srv.requests[1]["headers"]


def test_idle_connections_expire_across_destinations_and_close(server, monkeypatch):
    a, b = server(lambda r: ok()), server(lambda r: ok())
    t = FastTransport()
    t.send("POST", a.url, H, b"{}", (5, 5))
    assert sum(map(len, t._idle.values())) == 1
    monkeypatch.setattr(_fast_transport, "_KEEPALIVE_EXPIRY", 0)
    t.send("POST", b.url, H, b"{}", (5, 5))  # checking out for b drops a's expired socket
    assert [k[2] for k in t._idle] == [b.port]
    t.close()
    assert t._idle == {}


def test_ca_file_replaced_in_place_gets_a_fresh_context(tmp_path, monkeypatch):
    import os
    ca = tmp_path / "ca.pem"
    ca.write_text("")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    t = FastTransport()
    monkeypatch.setattr(_fast_transport, "_new_ssl_context", lambda f, d: object())
    first = t._ssl_context()
    assert t._ssl_context() is first
    os.utime(ca, ns=(1, 1))
    assert t._ssl_context() is not first
    assert len(t._ssl) == 1  # the replaced file's old context is dropped


def test_ssl_context_cache_is_safe_across_threads(tmp_path, monkeypatch):
    import os
    import threading
    import time as _time
    ca = tmp_path / "ca.pem"
    ca.write_text("")
    monkeypatch.setenv("SSL_CERT_FILE", str(ca))
    t = FastTransport()

    def slow_ctx(f, d):
        _time.sleep(0.001)  # widen the window between lookup and insert
        return object()

    monkeypatch.setattr(_fast_transport, "_new_ssl_context", slow_ctx)
    errors = []

    def worker(i):
        try:
            for j in range(20):
                if i == 0:
                    os.utime(ca, ns=(j + 1, j + 1))
                t._ssl_context()
        except Exception as e:  # noqa: BLE001 - collected for the assert
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    assert len(t._ssl) == 1


def test_sessions_of_ended_threads_are_dropped(server):
    transport, live, url = FastTransport(), asyncio.new_event_loop(), server(lambda r: ok()).url

    def send(loop):
        loop.run_until_complete(transport._asend_aiohttp("POST", url + "/v1/x", H, b"{}", (5, 5)))

    try:
        send(live)
        mine = transport._sessions[live][0]
        for _ in range(5):  # threads that end without closing their loop
            thread = threading.Thread(target=lambda: send(asyncio.new_event_loop()))
            thread.start()
            thread.join()
        assert len(transport._sessions) == 2  # the live loop and the last thread, until the next new one
        assert transport._sessions[live][0] is mine and not mine.closed
        send(live)
    finally:
        live.run_until_complete(live.shutdown_asyncgens())
        live.close()
    assert mine.closed


def test_a_forked_process_leaves_its_parents_sessions_alone(monkeypatch):
    """After a fork the parent's threads look ended, but their loops share a selector with the parent."""
    import aiohttp
    transport = FastTransport()
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    thread = threading.Thread(target=lambda: first.run_until_complete(transport._session(aiohttp)))
    thread.start()
    thread.join()
    monkeypatch.setattr(_fast_transport.os, "getpid", lambda pid=_fast_transport.os.getpid(): pid + 1)
    try:
        second.run_until_complete(transport._session(aiohttp))
        assert not transport._sessions[first][0].closed
    finally:
        for loop in (first, second):
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()


def test_a_transport_dropped_as_the_interpreter_exits_is_quiet(monkeypatch):
    """Module globals can be None by then."""
    import aiohttp
    transport, loop, noise = FastTransport(), asyncio.new_event_loop(), []
    loop.run_until_complete(transport._session(aiohttp))
    session = transport._sessions[loop][0]
    monkeypatch.setattr(sys, "unraisablehook", noise.append)
    monkeypatch.setattr(_fast_transport, "_discard", None)
    del transport
    gc.collect()
    assert not noise and session.closed
    loop.close()
