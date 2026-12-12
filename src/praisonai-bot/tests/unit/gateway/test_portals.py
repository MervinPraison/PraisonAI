"""Gateway portals expose a loopback service behind a per-portal token (#6892)."""

import asyncio
from unittest.mock import Mock

import pytest

pytest.importorskip("starlette")
httpx = pytest.importorskip("httpx")
aiohttp = pytest.importorskip("aiohttp")

from praisonaiagents.gateway import Portal, PortalProtocol
from praisonai_bot.gateway.portals import PortalRegistry


class _Upstream:
    status = 200
    headers = {"Content-Type": "text/html", "Set-Cookie": "sid=1"}

    async def read(self):
        return b"<h1>dashboard</h1>"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _Session:
    calls = []

    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def request(self, method, url, **kwargs):
        _Session.calls.append((method, url, kwargs))
        return _Upstream()


def _app(registry):
    from starlette.applications import Starlette
    from starlette.routing import Route

    return Starlette(routes=[
        Route("/portal/{portal_id}/{token}/{path:path}", registry.handle, methods=["GET", "POST"]),
    ])


async def _get(app, path, headers=None):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as c:
        return await c.get(path, headers=headers or {})


def test_open_returns_tokenised_url_and_hides_it_from_status():
    reg = PortalRegistry("http://127.0.0.1:8765/")
    portal = asyncio.run(reg.open(5173, name="dashboard", session_id="s1"))
    assert isinstance(reg, PortalProtocol)
    assert isinstance(portal, Portal)
    assert portal.url.startswith(f"http://127.0.0.1:8765/portal/{portal.id}/")
    assert portal.url.endswith("/")
    assert "url" not in portal.to_dict()
    assert reg.list() == [portal]


@pytest.mark.parametrize("port", [0, 70000, "5173", True, None])
def test_open_rejects_bad_port(port):
    with pytest.raises(ValueError):
        asyncio.run(PortalRegistry("http://x").open(port))


def test_missing_or_wrong_token_is_refused(monkeypatch):
    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    _Session.calls = []
    reg = PortalRegistry("http://127.0.0.1:8765")
    portal = asyncio.run(reg.open(5173))
    app = _app(reg)
    for path in (f"/portal/{portal.id}/wrong/", f"/portal/{portal.id}//", "/portal/nope/x/"):
        assert asyncio.run(_get(app, path)).status_code == 404
    assert _Session.calls == []


def test_valid_token_proxies_to_loopback_sandboxed(monkeypatch):
    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    _Session.calls = []
    reg = PortalRegistry("http://127.0.0.1:8765")
    portal = asyncio.run(reg.open(5173))
    path = portal.url.replace("http://127.0.0.1:8765", "") + "app.js?x=1"
    resp = asyncio.run(_get(_app(reg), path, {"Authorization": "Bearer gw", "Cookie": "praisonai_session=s"}))

    assert resp.status_code == 200
    assert resp.content == b"<h1>dashboard</h1>"
    assert resp.headers["content-security-policy"].startswith("sandbox")
    assert "allow-same-origin" not in resp.headers["content-security-policy"]
    assert resp.headers["referrer-policy"] == "no-referrer"
    assert "set-cookie" not in resp.headers
    method, url, kwargs = _Session.calls[0]
    assert (method, url) == ("GET", "http://127.0.0.1:5173/app.js")
    assert kwargs["params"] == [("x", "1")]
    sent = {k.lower() for k in kwargs["headers"]}
    assert not sent & {"authorization", "cookie", "host", "referer"}


def test_closed_portal_is_refused(monkeypatch):
    monkeypatch.setattr(aiohttp, "ClientSession", _Session)
    reg = PortalRegistry("http://127.0.0.1:8765")
    portal = asyncio.run(reg.open(5173))
    assert asyncio.run(reg.close(portal.id)) is True
    assert asyncio.run(reg.close(portal.id)) is False
    path = portal.url.replace("http://127.0.0.1:8765", "")
    assert asyncio.run(_get(_app(reg), path)).status_code == 404


def test_session_end_closes_its_portals(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    from praisonai_bot.gateway.server import WebSocketGateway

    gw = WebSocketGateway()
    a = asyncio.run(gw.portals.open(5173, session_id="s1"))
    b = asyncio.run(gw.portals.open(5174, session_id="s2"))
    gw._sessions["s1"] = Mock()
    assert gw.close_session("s1", persist=False) is True
    assert [p.id for p in gw.portals.list()] == [b.id]
    assert a.id not in {p.id for p in gw.portals.list()}

    gw.portals.discard_all()
    assert gw.portals.list() == []
