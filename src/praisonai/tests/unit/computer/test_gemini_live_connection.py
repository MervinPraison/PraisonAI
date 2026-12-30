"""The key of a Gemini Live connection stays out of the address, errors and the log."""

import asyncio
import builtins
import logging
import traceback

import pytest

from praisonai.computer.realtime.gemini_live import GeminiLiveConfig, GeminiLiveSession

KEY = "AIza-secret-test-key-123"


async def _serve(answer):
    requests = []

    async def handle(reader, writer):
        requests.append((await reader.readuntil(b"\r\n\r\n")).decode())
        writer.write(answer)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, requests, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/live"


@pytest.fixture(params=["websockets", "aiohttp"])
def library(request, monkeypatch):
    pytest.importorskip(request.param)
    real = builtins.__import__

    def without_websockets(name, *args, **kwargs):
        if name == "websockets" and request.param == "aiohttp":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_websockets)


def _everything(exc):
    seen = []
    while exc is not None:
        seen += [str(exc), repr(exc), repr(vars(exc)), "".join(traceback.format_exception(exc))]
        exc = exc.__cause__ or exc.__context__
    return "\n".join(seen)


def test_a_refused_connection_does_not_show_the_key(library, caplog):
    async def scenario():
        server, requests, url = await _serve(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
        session = GeminiLiveSession(config=GeminiLiveConfig(api_key=KEY, endpoint=url))
        async with server:
            with pytest.raises(ConnectionError, match="HTTP 401.*Check the api_key") as error:
                await session.connect()
        return session, requests, error.value

    with caplog.at_level(logging.DEBUG):
        session, requests, error = asyncio.run(scenario())
    assert session.state == "disconnected"
    first, *headers = requests[0].splitlines()
    assert first == "GET /live HTTP/1.1"
    assert f"x-goog-api-key: {KEY}" in headers
    assert KEY not in _everything(error)
    assert KEY not in caplog.text


def test_the_status_of_an_older_websockets_is_shown(monkeypatch):
    class InvalidStatusCode(Exception):
        status_code = 401

    async def connect(*args, **kwargs):
        raise InvalidStatusCode(KEY)

    monkeypatch.setattr(GeminiLiveSession, "_websockets", staticmethod(
        lambda: type("websockets", (), {"__version__": "13.1", "connect": staticmethod(connect)})))
    session = GeminiLiveSession(config=GeminiLiveConfig(api_key=KEY, endpoint="ws://127.0.0.1:9/live"))
    with pytest.raises(ConnectionError, match="HTTP 401") as error:
        asyncio.run(session.connect())
    assert KEY not in _everything(error.value)


def test_a_server_that_is_not_there_is_a_connection_error(library):
    session = GeminiLiveSession(config=GeminiLiveConfig(api_key=KEY, endpoint="ws://127.0.0.1:9/live"))
    with pytest.raises(ConnectionError) as error:
        asyncio.run(session.connect())
    assert KEY not in _everything(error.value)
    assert "api_key" not in str(error.value)
