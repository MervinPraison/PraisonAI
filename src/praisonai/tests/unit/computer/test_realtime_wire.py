"""What the Gemini Live and OpenAI Realtime sessions put on the wire and make of the answers.

A local WebSocket server plays the vendor. Every case runs through the
``websockets`` client and through the ``aiohttp`` client that replaces it.
"""

from __future__ import annotations

import array
import asyncio
import base64
import json
import sys
from types import SimpleNamespace

import pytest
from aiohttp import WSMsgType, web

from praisonai.computer.realtime import (
    GeminiLiveConfig,
    GeminiLiveSession,
    OpenAIRealtimeConfig,
    OpenAIRealtimeSession,
)

PCM = b"\x01\x00" * 160
B64_PCM = base64.b64encode(PCM).decode()
B64_JPEG = base64.b64encode(b"jpeg").decode()


@pytest.fixture(params=["websockets", "aiohttp"])
def client(request, monkeypatch):
    if request.param == "websockets":
        pytest.importorskip("websockets")
    else:
        monkeypatch.setitem(sys.modules, "websockets", None)  # makes the import fail
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    return request.param


class Vendor:
    """WebSocket server that records each connection and lets the test answer."""

    def __init__(self):
        self.requests = []  # one per connection
        self.frames = []  # the text of every frame, over all connections
        self.sockets = []
        self._changed = asyncio.Event()

    async def _handle(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.requests.append(request)
        self.sockets.append(ws)
        self._changed.set()
        async for msg in ws:
            assert msg.type == WSMsgType.TEXT
            self.frames.append(msg.data)
            self._changed.set()
        self._changed.set()
        return ws

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"ws://127.0.0.1:{self._runner.addresses[0][1]}/v1/live"
        return self

    async def __aexit__(self, *exc):
        for ws in self.sockets:
            await ws.close()
        await self._runner.cleanup()

    async def until(self, condition):
        async def _wait():
            while not condition():
                self._changed.clear()
                await self._changed.wait()

        await asyncio.wait_for(_wait(), 5)

    async def sent(self, count):
        """Return the first ``count`` frames once they arrived."""
        await self.until(lambda: len(self.frames) >= count)
        return self.frames[:count]

    def watch(self, session):
        """Collect the session's events and wake :meth:`until` for each."""
        events = []

        def _on_event(ev):
            events.append(ev)
            self._changed.set()

        session.on_event(_on_event)
        return events


class Driver:
    released = 0

    def release_all_modifiers(self):
        self.released += 1


def _gemini(url, **kw):
    config = {"api_key": "gm-test", "endpoint": url}
    config.update(kw.pop("config", {}))
    return GeminiLiveSession(GeminiLiveConfig(**config), **kw)


def _openai(url, **kw):
    config = {"api_key": "sk-test", "endpoint": url}
    config.update(kw.pop("config", {}))
    return OpenAIRealtimeSession(OpenAIRealtimeConfig(**config), **kw)


def _brief(ev):
    """An event without its raw copy and its empty fields."""
    fields = ("text", "audio_bytes", "tool_name", "tool_call_id", "tool_args")
    return (ev.kind, {f: getattr(ev, f) for f in fields if getattr(ev, f)})


def _wire(*payloads):
    return [json.dumps(p) for p in payloads]


def test_gemini_client_messages(client):
    tools = ({"functionDeclarations": [{"name": "click"}]},)

    async def scenario():
        async with Vendor() as vendor:
            session = _gemini(vendor.url, config={"system_instruction": "Be brief.", "tools": tools})
            await session.connect()
            await session.send_text("hello")
            await session.send_audio(PCM, sample_rate=16000)
            await session.send_audio(array.array("h", [500] * 960).tobytes(), sample_rate=48000)
            await session.send_audio(b"")
            await session.send_image(b"jpeg")
            await session.send_image(b"jpeg-too-soon")
            await session.send_tool_result("c1", {"ok": True})
            await session.send_tool_result("c2", "done")
            await session.cancel_response()
            frames = await vendor.sent(8)
            request = vendor.requests[0]
            assert request.path_qs == "/v1/live"
            assert request.headers["x-goog-api-key"] == "gm-test"
            assert "Authorization" not in request.headers
            resampled = json.loads(frames[3])["realtimeInput"]["audio"]["data"]
            assert len(base64.b64decode(resampled)) == 640

            def media(kind, mime, data):
                return {"realtimeInput": {kind: {"mimeType": mime, "data": data}}}

            def result(call_id, response):
                return {"toolResponse": {"functionResponses": [{"id": call_id, "response": response}]}}

            assert frames == _wire(
                {
                    "setup": {
                        "model": "models/gemini-live-1",
                        "generationConfig": {"responseModalities": ["AUDIO"]},
                        "contextWindowCompression": {"slidingWindow": {}},
                        "sessionResumption": {},
                        "systemInstruction": {"parts": [{"text": "Be brief."}]},
                        "tools": list(tools),
                    }
                },
                {
                    "clientContent": {
                        "turns": [{"role": "user", "parts": [{"text": "hello"}]}],
                        "turnComplete": True,
                    }
                },
                media("audio", "audio/pcm;rate=16000", B64_PCM),
                media("audio", "audio/pcm;rate=16000", resampled),
                media("video", "image/jpeg", B64_JPEG),
                result("c1", {"ok": True}),
                result("c2", {"result": "done"}),
                {"clientContent": {"turnComplete": False}},
            )
            assert [json.dumps(p) for p in session.sent_envelopes] == frames
            assert session.dropped_frames_fps == 1
            await session.disconnect()

    asyncio.run(scenario())


@pytest.mark.parametrize("beta", [False, True])
def test_openai_client_messages(client, beta):
    model = "my-model" if beta else "gpt-realtime-2.1-mini"
    tools = ({"type": "function", "name": "click"},)
    pcm = {"type": "audio/pcm", "rate": 24000}
    if beta:
        setup = {
            "modalities": ["audio", "text"],
            "voice": "alloy",
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
        }
    else:
        setup = {
            "type": "realtime",
            "output_modalities": ["audio"],
            "audio": {"input": {"format": pcm}, "output": {"format": pcm, "voice": "alloy"}},
        }

    async def scenario():
        async with Vendor() as vendor:
            now = [0.0]
            session = _openai(
                vendor.url,
                config={"model": model, "instructions": "Be brief.", "tools": tools, "keep_images": 1},
                clock=lambda: now[0],
            )
            await session.connect()
            await session.send_text("hello")
            await session.send_audio(PCM)
            await session.send_audio(b"")
            await session.send_image(b"jpeg")
            await session.send_image(b"jpeg-too-soon")
            now[0] = 2.0
            await session.send_image(b"jpeg", mime_type="image/png")
            await session.send_tool_result("c1", {"ok": True})
            await session.cancel_response()
            now[0] = 1500.0  # 25 minutes: the next send opens a new session first
            await session.send_audio(PCM)
            frames = await vendor.sent(12)

            def image(item_id, mime):
                url = f"data:{mime};base64,{B64_JPEG}"
                return {
                    "type": "conversation.item.create",
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_image", "image_url": url}],
                    },
                }

            update = {
                "type": "session.update",
                "session": {**setup, "instructions": "Be brief.", "tools": list(tools)},
            }
            assert frames == _wire(
                update,
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "hello"}],
                    },
                },
                {"type": "response.create"},
                {"type": "input_audio_buffer.append", "audio": B64_PCM},
                image("img_000001", "image/jpeg"),
                image("img_000002", "image/png"),
                {"type": "conversation.item.delete", "item_id": "img_000001"},
                {
                    "type": "conversation.item.create",
                    "item": {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'},
                },
                {"type": "response.create"},
                {"type": "response.cancel"},
                update,
                {"type": "input_audio_buffer.append", "audio": B64_PCM},
            )
            assert [json.dumps(p) for p in session.sent_events] == frames
            assert len(vendor.requests) == 2
            for request in vendor.requests:
                assert request.path_qs == f"/v1/live?model={model}"
                assert request.headers["Authorization"] == "Bearer sk-test"
                assert request.headers.get("OpenAI-Beta") == ("realtime=v1" if beta else None)
            assert (session.rollover_count, session.active_image_ids) == (1, ())
            await session.disconnect()

    asyncio.run(scenario())


def test_gemini_server_messages(client):
    async def scenario():
        async with Vendor() as vendor:
            session = _gemini(vendor.url)
            events = vendor.watch(session)
            await session.connect()
            await vendor.sent(1)
            ws = vendor.sockets[0]
            await ws.send_json({"setupComplete": {}})
            await ws.send_str("not json")
            await ws.send_str("[1, 2]")
            await ws.send_json({"sessionResumptionUpdate": {"newHandle": "h1", "resumable": True}})
            parts = [{"text": "hi"}, {"inlineData": {"mimeType": "audio/pcm", "data": B64_PCM}}]
            turn = {"serverContent": {"modelTurn": {"parts": parts}, "turnComplete": True}}
            await ws.send_bytes(json.dumps(turn).encode())  # Google sends binary frames
            await ws.send_json({"serverContent": {"interrupted": True}})
            await ws.send_json({"serverContent": {"turnComplete": True}})  # stale: no event
            calls = [{"id": "a", "name": "click", "args": {"x": 1}}, {"id": "b", "name": "wait"}]
            await ws.send_json({"toolCall": {"functionCalls": calls}})
            await ws.send_json({"toolCallCancellation": {"ids": ["a"]}})
            await ws.send_json({"toolCall": {"functionCalls": []}})
            await ws.send_json({"error": {"message": "quota"}})
            await ws.send_json({"goAway": {"timeLeft": "5s"}})
            await vendor.until(lambda: events and events[-1].kind == "go_away")
            assert [_brief(e) for e in events] == [
                ("error", {"text": "invalid_json:Expecting value: line 1 column 1 (char 0)"}),
                ("resumption_update", {"text": "h1"}),
                ("text", {"text": "hi"}),
                ("audio", {"audio_bytes": PCM}),
                ("turn_complete", {}),
                ("interrupted", {}),
                ("tool_call", {"tool_name": "click", "tool_call_id": "a", "tool_args": {"x": 1}}),
                ("tool_call", {"tool_name": "wait", "tool_call_id": "b"}),
                ("tool_cancelled", {"tool_call_id": "a"}),
                ("error", {"text": "malformed_tool_call:empty_or_non_list_function_calls"}),
                ("error", {"text": "quota"}),
                ("go_away", {}),
            ]
            assert events[0].raw == {"raw": "not json"}
            assert [c["id"] for c in session._tool_queue] == ["b"]
            # goAway opened a second connection that resumes the first
            await vendor.sent(2)
            assert len(vendor.requests) == 2
            assert json.loads(vendor.frames[1])["setup"]["sessionResumption"] == {"handle": "h1"}
            assert (session.state, session.reconnect_count) == ("connected", 1)
            await vendor.sockets[1].send_json({"serverContent": {"modelTurn": {"parts": [{"text": "again"}]}}})
            await vendor.until(lambda: events[-1].text == "again")
            await session.disconnect()

    asyncio.run(scenario())


def test_openai_server_messages(client):
    async def scenario():
        async with Vendor() as vendor:
            session = _openai(vendor.url)
            events = vendor.watch(session)
            await session.connect()
            await vendor.sent(1)
            ws = vendor.sockets[0]
            await ws.send_json({"type": "session.created", "session": {}})
            await ws.send_str("not json")
            await ws.send_str("[1, 2]")
            await ws.send_json({"type": "response.output_text.delta", "delta": "hi"})
            await ws.send_bytes(json.dumps({"type": "response.output_audio.delta", "delta": B64_PCM}).encode())
            call = {"type": "response.function_call_arguments.done", "name": "click", "call_id": "a"}
            await ws.send_json({**call, "arguments": '{"x": 1}'})
            await ws.send_json({"type": "error", "error": {"message": "quota"}})
            await vendor.until(lambda: events and events[-1].text == "quota")
            assert [_brief(e) for e in events] == [
                ("error", {"text": "invalid_json:Expecting value: line 1 column 1 (char 0)"}),
                ("text", {"text": "hi"}),
                ("audio", {"audio_bytes": PCM}),
                ("tool_call", {"tool_name": "click", "tool_call_id": "a", "tool_args": {"x": 1}}),
                ("error", {"text": "quota"}),
            ]
            assert events[0].raw == {"raw": "not json"}
            assert session.state == "connected"
            await session.disconnect()

    asyncio.run(scenario())


def _lost_state(session):
    """What each vendor resets when the line is lost."""
    if isinstance(session, GeminiLiveSession):
        return session.tool_queue_paused is True
    return session.connected_at is None


@pytest.mark.parametrize("make", [_gemini, _openai])
@pytest.mark.parametrize("ending", ["close_ok", "close_error", "cut"])
def test_server_ends_the_line(client, make, ending):
    async def scenario():
        async with Vendor() as vendor:
            driver = Driver()
            session = make(vendor.url, driver=driver)
            events = vendor.watch(session)
            await session.connect()
            await vendor.sent(1)
            if ending == "cut":
                vendor.requests[0].transport.abort()
            else:
                await vendor.sockets[0].close(code=1000 if ending == "close_ok" else 1011)
            await vendor.until(lambda: events)
            (event,) = events
            if ending == "close_ok" or client == "aiohttp":
                assert (event.kind, event.text) == ("disconnected", "eof")
            else:
                assert event.kind == "error"
                assert event.text.startswith("transport_closed:")
                assert event.raw["exc_type"] == "ConnectionClosedError"
            assert (session.state, session._transport, session._reader_task) == ("disconnected", None, None)
            assert (session._owns_transport, driver.released) == (False, 1)
            assert _lost_state(session)
            await session.connect()  # the session can be used again
            await vendor.sent(2)
            assert session.state == "connected"
            await session.disconnect()

    asyncio.run(scenario())


@pytest.mark.parametrize("make", [_gemini, _openai])
def test_disconnect_while_the_reader_waits(client, make):
    async def scenario():
        async with Vendor() as vendor:
            driver = Driver()
            session = make(vendor.url, driver=driver)
            events = vendor.watch(session)
            await session.connect()
            await vendor.sent(1)
            reader = session._reader_task
            assert reader.get_name() == {_gemini: "gemini-live-reader", _openai: "openai-realtime-reader"}[make]
            await session.disconnect()
            assert reader.cancelled()
            await vendor.until(lambda: vendor.sockets[0].close_code is not None)
            assert vendor.sockets[0].close_code == 1000
            assert events == []
            assert (session.state, session._transport, driver.released) == ("disconnected", None, 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("make", [_gemini, _openai])
def test_refused_connection(client, make):
    async def scenario():
        async with Vendor() as vendor:
            url = vendor.url
        session = make(url)
        with pytest.raises(OSError):
            await session.connect()
        # the OpenAI session resets the state on the aiohttp path only
        resets = make is _gemini or client == "aiohttp"
        assert session.state == ("disconnected" if resets else "connecting")
        assert session._transport is None

    asyncio.run(scenario())


@pytest.mark.parametrize("make, vendor", [(_gemini, "Gemini"), (_openai, "OpenAI Realtime")])
def test_no_websocket_package(monkeypatch, make, vendor):
    monkeypatch.setitem(sys.modules, "websockets", None)
    monkeypatch.setitem(sys.modules, "aiohttp", None)
    session = make("ws://127.0.0.1:1")
    with pytest.raises(ImportError) as info:
        asyncio.run(session.connect())
    assert str(info.value) == (
        f"websockets or aiohttp is required for live {vendor} connections. "
        "Install with: pip install websockets"
    )
    assert session.state == "disconnected"


class RawGate:
    """Frame gate that takes raw pixels only, like ``FrameGate``."""

    heartbeat_s = 30.0

    def __init__(self):
        self.calls = []

    def evaluate(self, frame, *, width=None, height=None, pixel_format="rgb", timestamp=None):
        self.calls.append((frame, width, height, pixel_format, timestamp))
        if width is None:
            raise ValueError("dimensions required")
        return SimpleNamespace(emit=frame != b"static")


@pytest.mark.parametrize("make", [_gemini, _openai])
def test_image_gates(make):
    async def scenario():
        now = [100.0]
        gate = RawGate()
        session = make("", transport=SimpleNamespace(), frame_gate=gate, clock=lambda: now[0])

        async def send(at, data, **kw):
            now[0] = at
            before = session._last_image_sent_at
            await session.send_image(data, **kw)
            return session._last_image_sent_at != before

        size = {"width": 2, "height": 1}
        assert await send(100, b"a")  # digest a
        assert not await send(100.4, b"b")  # too soon, the gate is not asked
        assert not await send(110, b"a")  # same digest
        assert await send(130, b"a")  # same digest, heartbeat due
        assert await send(140, b"b")
        assert not await send(150, b"static", **size)
        assert await send(150, b"moving", pixel_format="bgra", **size)
        assert not await send(160, b"jpeg", raw_frame=b"static", **size)
        assert (session.dropped_frames_fps, session.dropped_frames_static) == (1, 3)
        assert gate.calls == [
            (b"a", None, None, "rgb", 100),
            (b"a", None, None, "rgb", 110),
            (b"a", None, None, "rgb", 130),
            (b"b", None, None, "rgb", 140),
            (b"static", 2, 1, "rgb", 150),
            (b"moving", 2, 1, "bgra", 150),
            (b"static", 2, 1, "rgb", 160),
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "version, keyword",
    [("12.0", "extra_headers"), ("13.1", "extra_headers"), ("14.0", "additional_headers")],
)
def test_openai_header_argument_follows_the_websockets_version(monkeypatch, version, keyword):
    seen = {}

    async def connect(url, **kwargs):
        seen.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(__version__=version, connect=connect))
    asyncio.run(_openai("ws://127.0.0.1:9/v1/live")._open_websocket())
    assert list(seen) == [keyword]
    assert seen[keyword]["Authorization"] == "Bearer sk-test"
