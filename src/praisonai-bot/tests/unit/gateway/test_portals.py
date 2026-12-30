"""A portal publishes one local web service through the gateway with a private link."""

import asyncio
import io
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import aiohttp
import httpx
import pytest
from typer.testing import CliRunner

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from praisonaiagents.gateway import GatewayConfig, SessionConfig
from praisonai_bot.cli.commands.gateway import app as cli
from praisonai_bot.gateway import portals as portals_module
from praisonai_bot.gateway.portals import MAX_PORTALS, PortalRegistry
from praisonai_bot.gateway.server import WebSocketGateway

TOKEN = "portal-operator-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
GATEWAY_PORT = 8765


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    monkeypatch.delenv("GATEWAY_PORT", raising=False)


@pytest.fixture
def service(monkeypatch):
    """Stands in for the local web service: records requests, gives a set answer."""
    state = SimpleNamespace(
        calls=[], options=[], status=200, headers=[(b"Content-Type", b"text/html")], body=b"hello", error=None,
    )

    class Exchange:
        async def __aenter__(self):
            if state.error is not None:
                raise state.error
            source = io.BytesIO(state.body)

            async def read(size):
                return source.read(size)

            return SimpleNamespace(
                status=state.status, raw_headers=tuple(state.headers), content=SimpleNamespace(read=read),
            )

        async def __aexit__(self, *exc):
            return False

    class Session:
        def __init__(self, **options):
            state.options.append(options)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        def request(self, method, url, **options):
            state.calls.append(SimpleNamespace(method=method, url=url, **options))
            return Exchange()

    monkeypatch.setattr("aiohttp.ClientSession", Session)
    return state


async def _start(monkeypatch, scopes=None):
    """The gateway and its real app, without a socket."""
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    lock = SimpleNamespace(
        acquire_lock=Mock(return_value=True), release_lock=Mock(), get_lock_info=Mock(return_value=None),
    )
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)
    gateway = WebSocketGateway(config=GatewayConfig(
        port=GATEWAY_PORT, auth_token=TOKEN, auth_scopes=None if scopes is None else {TOKEN: scopes},
        session_config=SessionConfig(persist=False),
    ))
    await gateway.start()
    return gateway, server.app


def _client(app, peer="203.0.113.9"):
    transport = httpx.ASGITransport(app=app, client=(peer, 50000))
    return httpx.AsyncClient(transport=transport, base_url=f"http://127.0.0.1:{GATEWAY_PORT}")


def _link(portal, token, rest=""):
    return f"/portal/{portal.id}/{token}/{rest}"


# ── Registry ──


@pytest.mark.parametrize("port", [0, 65536, -1, "5173", 5173.0, True, None, GATEWAY_PORT])
def test_a_bad_port_and_the_port_of_the_gateway_are_refused(port):
    registry = PortalRegistry(lambda: GATEWAY_PORT)
    with pytest.raises(ValueError, match="port"):
        registry.open(port)
    assert registry.list() == []


@pytest.mark.parametrize("options", [
    {"ttl": 59}, {"ttl": 86401}, {"ttl": "60"}, {"ttl": True}, {"name": ""}, {"name": "x" * 65}, {"name": None},
    {"name": "a\nb"}, {"name": "\ud800"},
])
def test_a_bad_ttl_or_name_is_refused(options):
    with pytest.raises(ValueError):
        PortalRegistry(lambda: GATEWAY_PORT).open(5173, **options)


def test_only_a_hash_of_the_token_is_kept():
    registry = PortalRegistry(lambda: GATEWAY_PORT)
    portal, token = registry.open(5173)
    assert registry.resolve(portal.id, token) == portal
    assert token not in repr(vars(registry)) and token not in repr(portal)


def test_the_number_of_portals_is_limited_and_an_expired_one_makes_room(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(portals_module, "time", SimpleNamespace(time=lambda: clock.now))
    registry = PortalRegistry(lambda: GATEWAY_PORT)
    for _ in range(MAX_PORTALS):
        registry.open(5173, ttl=60)
    with pytest.raises(ValueError, match="already"):
        registry.open(5173)
    clock.now += 60
    registry.open(5173)
    assert len(registry.list()) == 1


# ── The public link ──


async def test_wrong_unknown_expired_and_closed_links_get_the_same_404(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173, ttl=60)
    other, other_token = gateway.portals.open(5174)
    closed, closed_token = gateway.portals.open(5175)
    assert gateway.portals.close(closed.id) and not gateway.portals.close(closed.id)
    async with _client(app) as client:
        assert (await client.get(_link(portal, token))).status_code == 200
        service.calls.clear()
        answers = [
            await client.get(_link(portal, "wrong")),
            await client.get(_link(portal, other_token)),
            await client.get(f"/portal/unknown/{token}/"),
            await client.get(_link(closed, closed_token)),
            await client.get(f"/portal/{portal.id}/wrong"),
            # The operator token does not open a portal.
            await client.get(_link(portal, "wrong"), headers=AUTH),
        ]
        now = portal.expires_at
        monkeypatch.setattr(portals_module, "time", SimpleNamespace(time=lambda: now))
        answers.append(await client.get(_link(portal, token)))
        answers.append(await client.post(_link(portal, token), content=b"x"))
    assert {(a.status_code, a.content) for a in answers} == {(404, b"Not Found")}
    assert service.calls == []


async def test_a_body_that_ends_after_the_portal_closed_reaches_no_service(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)

    async def slow_body():
        yield b"a"
        assert gateway.portals.close(portal.id)
        yield b"b"

    async with _client(app) as client:
        answer = await client.post(_link(portal, token), content=slow_body())
    assert (answer.status_code, answer.content) == (404, b"Not Found")
    assert service.calls == []


async def test_request_is_forwarded_without_credentials_or_gateway_addresses(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        answer = await client.post(
            _link(portal, token, "a%20b%2Fc/save?x=1&y=%2F"), content=b"payload",
            headers={
                **AUTH, "Cookie": "praisonai_session=secret", "Origin": "https://bots.example.com",
                "Referer": f"https://bots.example.com{_link(portal, token)}",
                "Connection": "keep-alive, X-Hop", "X-Hop": "1", "Upgrade": "h2c", "TE": "trailers",
                "X-Forwarded-For": "10.9.9.9", "X-Forwarded-User": "admin", "X-Real-IP": "10.9.9.9", "Forwarded": "for=10.9.9.9",
                "Proxy-Authorization": "Basic c2VjcmV0", "Expect": "100-continue",
                "Content-Type": "text/plain", "X-Custom": "kept",
            },
        )
    assert answer.content == b"hello"
    [call] = service.calls
    assert (call.method, str(call.url)) == ("POST", "http://127.0.0.1:5173/a%20b%2Fc/save?x=1&y=%2F")
    assert call.data == b"payload" and call.allow_redirects is False
    assert "Accept-Encoding" in call.skip_auto_headers
    sent = {name.lower(): value for name, value in call.headers}
    assert len(sent) == len(call.headers)
    assert sent["x-forwarded-for"] == "203.0.113.9"
    assert sent["content-type"] == "text/plain" and sent["x-custom"] == "kept"
    assert not set(sent) & {
        "authorization", "cookie", "host", "origin", "referer", "connection", "x-hop", "upgrade", "te",
        "content-length", "x-real-ip", "x-forwarded-user", "forwarded", "proxy-authorization", "expect",
    }
    assert TOKEN not in repr(call) and token not in repr(call)
    [options] = service.options
    assert options["timeout"].total == 30 and options["auto_decompress"] is False


async def test_target_and_size_are_the_ones_of_the_service(monkeypatch):
    lines = []

    async def answer(reader, writer):
        lines.append((await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")[0])
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n")
        writer.write(b"" if lines[-1].startswith(b"HEAD") else b"hello")
        writer.close()

    gateway, app = await _start(monkeypatch)
    async with await asyncio.start_server(answer, "127.0.0.1", 0) as server:
        portal, token = gateway.portals.open(server.sockets[0].getsockname()[1])
        link = _link(portal, token, "a%2Fb/%7Ec?path=%2Fx%3D%2B1&y=a+b")
        async with _client(app) as client:
            got, head = await client.get(link), await client.head(link)
    target = b"/a%2Fb/%7Ec?path=%2Fx%3D%2B1&y=a+b HTTP/1.1"
    assert lines == [b"GET " + target, b"HEAD " + target]
    assert got.content == b"hello" and head.content == b""
    assert [a.headers.get_list("content-length") for a in (got, head)] == [["5"], ["5"]]


async def test_caller_behind_a_trusted_proxy_is_named(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    gateway.config.trusted_proxies = ["203.0.113.9"]
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        await client.get(_link(portal, token), headers={"X-Forwarded-For": "198.51.100.7"})
    assert ("X-Forwarded-For", "198.51.100.7") in service.calls[0].headers


async def test_link_without_its_last_slash_redirects_on_the_same_address(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        answer = await client.get(f"/portal/{portal.id}/{token}")
        with_query = await client.get(f"/portal/{portal.id}/{token}?a=1&b=%2F")
    assert (answer.status_code, answer.headers["location"]) == (307, _link(portal, token))
    assert with_query.headers["location"] == _link(portal, token, "?a=1&b=%2F")
    assert answer.headers["referrer-policy"] == "no-referrer" and service.calls == []


async def test_port_chosen_by_the_system_is_refused_too(monkeypatch):
    gateway, _ = await _start(monkeypatch)
    gateway._port = 0
    sock = SimpleNamespace(getsockname=lambda: ("127.0.0.1", 43210))
    gateway._server.servers = [SimpleNamespace(sockets=[sock])]
    with pytest.raises(ValueError, match="own port"):
        gateway.portals.open(43210)


async def test_path_of_a_link_cannot_leave_the_local_service(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        for rest in ("@other.example/x", "/other.example/x", "http://other.example/", "%3Fa%23b"):
            await client.get(_link(portal, token, rest))
    assert len(service.calls) == 4
    assert all(httpx.URL(str(call.url)).netloc == b"127.0.0.1:5173" for call in service.calls)


async def test_answer_headers_protect_the_origin_of_the_gateway(monkeypatch, service):
    service.status = 302
    service.headers = [
        (b"Content-Type", b"text/html"), (b"Location", b"next"), (b"X-Custom", b"kept"),
        (b"Set-Cookie", b"praisonai_session=evil"), (b"Content-Security-Policy", b"default-src *"),
        (b"Referrer-Policy", b"unsafe-url"), (b"Cache-Control", b"public"), (b"Content-Length", b"999"),
        (b"Connection", b"close, X-Hop"), (b"X-Hop", b"1"), (b"Transfer-Encoding", b"chunked"),
        (b"Clear-Site-Data", b'"*"'), (b"Strict-Transport-Security", b"max-age=1"), (b"Alt-Svc", b"h3"),
        (b"NEL", b"{}"), (b"Report-To", b"{}"), (b"Server", b"dev"), (b"WWW-Authenticate", b"Basic"),
        (b"Access-Control-Allow-Origin", b"null"), (b"Access-Control-Allow-Credentials", b"true"),
    ]
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        answer = await client.get(_link(portal, token))
    assert answer.status_code == 302 and answer.content == b"hello"
    assert answer.headers["location"] == "next" and answer.headers["x-custom"] == "kept"
    assert answer.headers.get_list("content-security-policy") == [
        "sandbox allow-scripts allow-forms allow-popups allow-downloads"
    ]
    assert answer.headers.get_list("access-control-allow-origin") == ["*"]  # never with credentials
    assert answer.headers.get_list("referrer-policy") == ["no-referrer"]
    assert answer.headers.get_list("cache-control") == ["no-store"]
    assert answer.headers.get_list("content-length") == ["5"]
    assert not set(answer.headers) & {
        "set-cookie", "connection", "x-hop", "transfer-encoding", "clear-site-data",
        "strict-transport-security", "alt-svc", "nel", "report-to", "server",
        "access-control-allow-credentials", "www-authenticate",
    }


@pytest.mark.parametrize("error", [aiohttp.ClientError("refused"), asyncio.TimeoutError(), OSError("reset")])
async def test_a_service_that_does_not_answer_gives_502(monkeypatch, service, caplog, error):
    service.error = error
    gateway, app = await _start(monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="praisonai_bot"):
        portal, token = gateway.portals.open(5173)
        async with _client(app) as client:
            answer = await client.get(_link(portal, token))
    assert answer.status_code == 502
    # Only the gateway's own records: httpx, the test client, logs each URL.
    own = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("praisonai_bot"))
    assert f"Portal {portal.id}: no answer" in own and token not in own


async def test_an_answer_over_the_limit_gives_502(monkeypatch, service):
    monkeypatch.setattr(portals_module, "MAX_ANSWER_BYTES", 5)
    gateway, app = await _start(monkeypatch)
    portal, token = gateway.portals.open(5173)
    async with _client(app) as client:
        assert (await client.get(_link(portal, token))).status_code == 200
        service.body = b"hello!"
        assert (await client.get(_link(portal, token))).status_code == 502


# ── Lifetime ──


async def test_portals_close_with_their_session_and_with_the_gateway(monkeypatch, service):
    gateway, app = await _start(monkeypatch)
    gateway.create_session("agent", "client", "s1")
    bound, bound_token = gateway.portals.open(5173, session_id="s1")
    free, free_token = gateway.portals.open(5174)
    assert gateway.close_session("s1") is True
    assert gateway.portals.list() == [free]
    async with _client(app) as client:
        assert (await client.get(_link(bound, bound_token))).status_code == 404
        assert (await client.get(_link(free, free_token))).status_code == 200
        await gateway.stop(drain_timeout=0.1)
        assert gateway.portals.list() == []
        assert (await client.get(_link(free, free_token))).status_code == 404


async def test_the_portal_of_an_evicted_session_closes_when_the_session_expires(monkeypatch):
    gateway, _ = await _start(monkeypatch)
    gateway.portals.open(5173, session_id="s1")
    free, _token = gateway.portals.open(5174)
    gateway._is_running, gateway._session_store = True, MagicMock()
    gateway._session_ttls["s1"] = 0  # no longer live, and past its resume window
    ticks = []

    async def one_tick(_seconds):
        if ticks:
            raise asyncio.CancelledError
        ticks.append(True)

    monkeypatch.setattr(asyncio, "sleep", one_tick)
    await gateway._start_session_cleanup()
    await gateway._cleanup_task
    assert gateway.portals.list() == [free]


async def test_portals_close_when_a_signal_ends_the_server(monkeypatch):
    """SIGTERM unwinds ``serve()`` without a call of ``stop()``."""
    opened = []

    async def serve(self):
        opened.append(gateway.portals.open(5173))

    monkeypatch.setattr("praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None))
    monkeypatch.setattr("uvicorn.Server.serve", serve)
    gateway = WebSocketGateway(config=GatewayConfig(
        port=GATEWAY_PORT, auth_token=TOKEN, session_config=SessionConfig(persist=False),
    ))
    await gateway.start()
    try:
        assert opened and gateway.portals.list() == []
    finally:
        await gateway.stop(drain_timeout=0.1)


# ── Operator routes and CLI ──


async def test_operator_routes_open_list_and_close(monkeypatch, service):
    gateway, app = await _start(monkeypatch, scopes=["admin"])
    async with _client(app) as client:
        opened = await client.post("/api/portals", headers=AUTH, json={"port": 5173, "name": "dash", "ttl": 120})
        assert opened.status_code == 200 and set(opened.json()) == {"id", "path", "expires_at"}
        path = opened.json()["path"]
        assert (await client.get(path)).content == b"hello"

        listed = await client.get("/api/portals", headers=AUTH)
        [entry] = listed.json()["portals"]
        assert (entry["name"], entry["target_port"]) == ("dash", 5173)
        assert path.split("/")[3] not in listed.text and "token" not in listed.text

        portal_url = f"/api/portals/{entry['id']}"
        assert (await client.delete(portal_url, headers=AUTH)).status_code == 200
        assert (await client.delete(portal_url, headers=AUTH)).status_code == 404
        assert (await client.get(path)).status_code == 404

        for body in (b"{}", b"[]", b"no json", json.dumps({"port": GATEWAY_PORT}).encode()):
            assert (await client.post("/api/portals", headers=AUTH, content=body)).status_code == 400


@pytest.mark.parametrize("scopes", [[], ["read", "write", "approvals", "pairing"]])
async def test_operator_routes_need_the_admin_scope(monkeypatch, scopes):
    gateway, app = await _start(monkeypatch, scopes=scopes)
    portal, _ = gateway.portals.open(5173)
    async with _client(app) as client:
        answers = [
            await client.post("/api/portals", headers=AUTH, json={"port": 5174}),
            await client.get("/api/portals", headers=AUTH),
            await client.delete(f"/api/portals/{portal.id}", headers=AUTH),
        ]
        assert (await client.get("/api/portals")).status_code == 401
    assert [a.status_code for a in answers] == [403] * 3
    assert gateway.portals.list() == [portal]


@pytest.fixture
def operator_api(monkeypatch):
    """Records what the CLI sends to the gateway."""
    state = SimpleNamespace(calls=[], status=200, body={"id": "p1", "path": "/portal/p1/tok/", "expires_at": 2e9})

    class Connection:
        def __init__(self, host, port, timeout, **tls):
            self.address = (host, port, tls)

        def request(self, method, path, data, headers):
            state.calls.append((self.address, method, path, json.loads(data) if data else None, headers))

        def getresponse(self):
            return SimpleNamespace(status=state.status, read=lambda: json.dumps(state.body).encode())

        def close(self):
            pass

    # Like the real class, the plain one takes no TLS context.
    monkeypatch.setattr("http.client.HTTPConnection", lambda host, port, timeout: Connection(host, port, timeout))
    monkeypatch.setattr("http.client.HTTPSConnection", Connection)
    return state


@pytest.mark.parametrize("options, address, link", [
    ([], ("127.0.0.1", 8765, {}), "http://127.0.0.1:8765/portal/p1/tok/"),
    (["--port", "9000"], ("127.0.0.1", 9000, {}), "http://127.0.0.1:9000/portal/p1/tok/"),
    (["--host", "::1"], ("::1", 8765, {}), "http://[::1]:8765/portal/p1/tok/"),
    (["--public-url", "https://bots.example.com/"], ("127.0.0.1", 8765, {}),
     "https://bots.example.com/portal/p1/tok/"),
    (["--public-url", "https://bots.example.com/gateway/"], ("127.0.0.1", 8765, {}),
     "https://bots.example.com/gateway/portal/p1/tok/"),
])
def test_cli_open_prints_the_link(operator_api, options, address, link):
    result = CliRunner().invoke(cli, ["portal", "open", "5173", "--name", "dashboard", "--ttl", "600", *options])
    assert result.exit_code == 0, result.output
    assert link in result.output.splitlines()
    where = " ".join(o for o in options if "://" not in o and o != "--public-url")
    assert result.output.rstrip().endswith(f"portal close p1 {where}".rstrip())
    [(reached, method, path, payload, headers)] = operator_api.calls
    assert (reached, method, path) == (address, "POST", "/api/portals")
    assert payload == {"port": 5173, "name": "dashboard", "ttl": 600}
    assert headers["Authorization"] == f"Bearer {TOKEN}"


def test_cli_uses_https_for_a_gateway_that_serves_it(monkeypatch, operator_api):
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.local_endpoint", lambda h, p: ("https", {"context": "ctx"}))
    result = CliRunner().invoke(cli, ["portal", "open", "5173"])
    assert "https://127.0.0.1:8765/portal/p1/tok/" in result.output.splitlines()
    assert operator_api.calls[0][0] == ("127.0.0.1", 8765, {"context": "ctx"})


@pytest.mark.parametrize("url", [
    "http://evil.example\\@localhost",
    "bots.example.com",
    "http://bots.example.com",
    "https://",
    "https://[::1",
    "https://bots.example.com/?display=1",
    "https://bots.example.com/#landing",
    "https://bots.example.com/?",
    "https://bots.example.com/#",
])
def test_cli_refuses_an_invalid_public_base_address(operator_api, url):
    result = CliRunner().invoke(cli, ["portal", "open", "5173", "--public-url", url])
    assert result.exit_code == 1 and operator_api.calls == []


def test_cli_list_and_close(operator_api):
    operator_api.body = {"portals": [{"id": "p1", "name": "dash", "target_port": 5173, "expires_at": 0}]}
    listed = CliRunner().invoke(cli, ["portal", "list"])
    assert listed.exit_code == 0 and "p1" in listed.output and "5173" in listed.output

    operator_api.body = {"closed": True}
    assert CliRunner().invoke(cli, ["portal", "close", "p1"]).exit_code == 0
    assert operator_api.calls[-1][1:3] == ("DELETE", "/api/portals/p1")

    operator_api.status, operator_api.body = 404, {"error": "portal not found"}
    missing = CliRunner().invoke(cli, ["portal", "close", "p2"])
    assert missing.exit_code == 1 and "portal not found" in missing.output
