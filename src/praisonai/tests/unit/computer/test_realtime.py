"""Deterministic unit tests for praisonai.computer.realtime."""

from __future__ import annotations

import array
import asyncio
import base64
import json
import sys
from types import SimpleNamespace

import pytest

from praisonaiagents.agent.protocols import RealtimeSessionProtocol
from praisonai.computer.drivers import MockComputerDriver
from praisonai.computer.engine.stream_guard import StreamDivergedError
from praisonai.computer.realtime import (
    RESUMPTION_HANDLE_TTL_S,
    ROLLOVER_INTERVAL_S,
    GeminiLiveConfig,
    GeminiLiveSession,
    OpenAIRealtimeConfig,
    OpenAIRealtimeSession,
    SUPPORTED_VERBS,
    StreamingVLMLoop,
    parse_action_line,
)


class _FakeTransport:
    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed = False

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    async def close(self) -> None:
        self.closed = True


class TestGeminiLiveSession:
    def test_protocol_and_mandatory_setup_compression_resumption(self) -> None:
        transport = _FakeTransport()
        session = GeminiLiveSession(transport=transport)
        assert isinstance(session, RealtimeSessionProtocol)

        asyncio.run(session.connect())
        assert len(transport.sent) == 1
        setup = transport.sent[0]["setup"]
        assert setup["contextWindowCompression"] == {"slidingWindow": {}}
        assert "sessionResumption" in setup

    def test_default_address_model_and_audio_answers(self) -> None:
        config = GeminiLiveConfig()
        assert config.endpoint == (
            "wss://generativelanguage.googleapis.com/ws/"
            "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
        )
        setup = GeminiLiveSession(transport=_FakeTransport()).build_setup_envelope()["setup"]
        assert setup["model"] == "models/gemini-live-1"
        assert setup["generationConfig"] == {"responseModalities": ["AUDIO"]}

    def test_resumption_handle_ttl_goaway_and_invalid_reset(self) -> None:
        now = [100.0]
        transport = _FakeTransport()
        driver = MockComputerDriver()
        session = GeminiLiveSession(
            transport=transport,
            driver=driver,
            clock=lambda: now[0],
        )

        async def scenario() -> None:
            await session.connect()
            await session.handle_server_message(
                {"sessionResumptionUpdate": {"newHandle": "hdl-abc"}}
            )
            assert session.resumption_handle == "hdl-abc"

            # GoAway triggers proactive reconnect carrying the valid handle & releasing modifiers
            await session.handle_server_message({"goAway": {"timeLeft": "5s"}})
            assert session.reconnect_count == 1
            assert driver.modifier_release_count >= 1
            assert transport.sent[-1]["setup"]["sessionResumption"] == {"handle": "hdl-abc"}

            # Advance past 7200s TTL -> handle expires cleanly
            now[0] += RESUMPTION_HANDLE_TTL_S + 10.0
            assert session.build_setup_envelope()["setup"]["sessionResumption"] == {}

            # Invalid-handle error resets a freshly stored handle
            await session.handle_server_message(
                {"sessionResumptionUpdate": {"newHandle": "hdl-bad"}}
            )
            await session.handle_server_message(
                {"error": {"message": "Invalid session resumption handle"}}
            )
            assert session.resumption_handle is None

        asyncio.run(scenario())

    def test_fps_clamp_audio_resampling_interrupted_and_tool_queue(self) -> None:
        now = [10.0]
        transport = _FakeTransport()
        session = GeminiLiveSession(
            config=GeminiLiveConfig(max_fps=1.0, tool_queue_max_size=64),
            transport=transport,
            clock=lambda: now[0],
        )

        async def scenario() -> None:
            await session.connect()
            # 1 FPS clamp: first frame sent, second at +0.2s dropped, third at +1.1s sent
            await session.send_image(b"jpeg-1")
            now[0] = 10.2
            await session.send_image(b"jpeg-2")
            now[0] = 11.1
            await session.send_image(b"jpeg-3")
            assert session.dropped_frames_fps == 1
            image_msgs = [
                m for m in transport.sent
                if "realtimeInput" in m
                and m["realtimeInput"].get("video", {}).get("mimeType") == "image/jpeg"
            ]
            assert len(image_msgs) == 2

            # Audio 48k -> 16k auto-resampling (960 samples -> 320 samples = 640 bytes)
            pcm_48k = array.array("h", [500] * 960).tobytes()
            await session.send_audio(pcm_48k, sample_rate=48000)
            audio_chunk = transport.sent[-1]["realtimeInput"]["audio"]
            assert audio_chunk["mimeType"] == "audio/pcm;rate=16000"
            assert len(base64.b64decode(audio_chunk["data"])) == 640

            # Interrupted clears in-flight video immediately
            session._video_in_flight = True
            events = await session.handle_server_message({"serverContent": {"interrupted": True}})
            assert any(e.kind == "interrupted" for e in events)
            assert session._video_in_flight is False
            assert session.dropped_frames_interrupted == 1

            # Serial tool queue bounded to 64 and paused on disconnect
            await session.handle_server_message(
                {"toolCall": {"functionCalls": [{"id": "c1", "name": "observe", "args": {}}]}}
            )
            assert session.pending_tool_calls == 1
            await session.disconnect()
            assert session.tool_queue_paused is True
            assert session.pop_next_tool_call() is None

        asyncio.run(scenario())


class TestOpenAIRealtimeSession:
    @pytest.mark.parametrize(
        "config, beta",
        [
            ({}, False),
            ({"model": "gpt-realtime-2.1"}, False),
            ({"model": "gpt-4o-realtime-preview"}, True),
            ({"endpoint": "wss://voice.example.com/v1/realtime", "model": "my-model"}, True),
            ({"endpoint": "wss://openai.com.example.com/v1/realtime", "model": "my-model"}, True),
            ({"endpoint": "wss://voice.example.com/v1/realtime"}, False),
        ],
    )
    def test_ga_and_beta_wire_protocol(self, monkeypatch, config, beta) -> None:
        connects = []

        async def connect(url, additional_headers):
            connects.append((url, additional_headers))
            return _FakeTransport()

        monkeypatch.setitem(sys.modules, "websockets", SimpleNamespace(connect=connect))
        session = OpenAIRealtimeSession(OpenAIRealtimeConfig(api_key="sk-test", **config))
        asyncio.run(session._open_websocket())
        update = session.build_session_update()["session"]

        url, headers = connects[0]
        assert url.endswith(f"?model={session.config.model}")
        assert headers["Authorization"] == "Bearer sk-test"
        if beta:
            assert headers["OpenAI-Beta"] == "realtime=v1"
            assert update == {
                "modalities": ["audio", "text"],
                "voice": "alloy",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
            }
        else:
            assert "OpenAI-Beta" not in headers
            pcm = {"type": "audio/pcm", "rate": 24000}
            assert update == {
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {"input": {"format": pcm}, "output": {"format": pcm, "voice": "alloy"}},
            }

    @pytest.mark.parametrize("prefix", ["response.output_", "response."])
    def test_ga_and_beta_server_events(self, prefix) -> None:
        session = OpenAIRealtimeSession(transport=_FakeTransport())
        received = []
        session.on_event(received.append)

        async def scenario() -> None:
            await session.handle_server_event({"type": f"{prefix}audio.delta", "delta": "AAA="})
            await session.handle_server_event({"type": f"{prefix}audio_transcript.delta", "delta": "hi"})
            await session.handle_server_event({"type": f"{prefix}text.delta", "delta": "there"})

        asyncio.run(scenario())
        assert [(e.kind, e.audio_bytes or e.text) for e in received] == [
            ("audio", b"\x00\x00"), ("text", "hi"), ("text", "there")
        ]

    def test_ring_eviction_delete_barge_in_rollover_and_tools(self) -> None:
        now = [0.0]
        transport = _FakeTransport()
        driver = MockComputerDriver()
        received = []
        session = OpenAIRealtimeSession(
            config=OpenAIRealtimeConfig(max_fps=0.5, keep_images=2),
            transport=transport,
            driver=driver,
            clock=lambda: now[0],
        )
        session.on_event(received.append)
        assert isinstance(session, RealtimeSessionProtocol)
        assert ROLLOVER_INTERVAL_S == 1500.0

        async def scenario() -> None:
            await session.connect()
            # 0.5 FPS clamp -> min 2.0s spacing
            await session.send_image(b"img-1")
            now[0] = 0.5
            await session.send_image(b"img-dropped")
            assert session.dropped_frames_fps == 1

            now[0] = 2.5
            await session.send_image(b"img-2")
            assert len(session.active_image_ids) == 2

            # 3rd image evicts 1st with explicit conversation.item.delete!
            now[0] = 5.0
            await session.send_image(b"img-3")
            assert len(session.active_image_ids) == 2
            deletes = [m for m in transport.sent if m.get("type") == "conversation.item.delete"]
            assert len(deletes) == 1
            assert deletes[0]["item_id"] == "img_000001"

            # 48k -> 24k PCM16 audio resampling (960 samples -> 480 samples = 960 bytes)
            pcm_48k = array.array("h", [1200] * 960).tobytes()
            await session.send_audio(pcm_48k, sample_rate=48000)
            audio_ev = transport.sent[-1]
            assert audio_ev["type"] == "input_audio_buffer.append"
            assert len(base64.b64decode(audio_ev["audio"])) == 960

            # Function call event -> send_tool_result -> response.cancel barge-in
            await session.handle_server_event(
                {
                    "type": "response.function_call_arguments.done",
                    "name": "click",
                    "call_id": "call_99",
                    "arguments": '{"x": 100, "y": 200}',
                }
            )
            assert any(e.kind == "tool_call" and e.tool_call_id == "call_99" for e in received)
            await session.send_tool_result("call_99", {"ok": True})
            assert any(
                m.get("type") == "conversation.item.create"
                and m.get("item", {}).get("type") == "function_call_output"
                for m in transport.sent
            )
            await session.cancel_response()
            assert transport.sent[-1] == {"type": "response.cancel"}

            # Proactive 25-minute session rollover
            now[0] = ROLLOVER_INTERVAL_S + 1.0
            assert session.needs_rollover() is True
            rolled = await session.check_rollover()
            assert rolled is True
            assert session.rollover_count == 1
            assert driver.modifier_release_count >= 1
            assert any(e.kind == "session_rollover" for e in received)

        asyncio.run(scenario())


class TestStreamingVLMLoop:
    def test_parse_all_clean_verbs(self) -> None:
        samples = [
            "click 500 300",
            "double_click 100 200",
            "right_click 150 250",
            "drag 10 20 300 400",
            "move 250 600",
            "scroll down 300",
            'type "hello world"',
            "press return",
            "hotkey cmd+shift+p",
            'paste "clip"',
            'launch "Safari"',
            'spotlight "Terminal"',
            "space_left",
            "space_right",
            "wait 250",
            "screenshot",
            'annotate 500 300 "Click here"',
            'confirm "Proceed?"',
            "stop",
            "inspect 100 100 300 300",
            "zoom 100 100 300 300",
            "circle 500 300 40",
            "ellipse 500 300 80 40",
            "point 500 300",
        ]
        parsed_verbs = set()
        for line in samples:
            act = parse_action_line(line)
            assert act is not None, f"Failed to parse: {line}"
            parsed_verbs.add(act.verb)
        assert SUPPORTED_VERBS <= parsed_verbs
        assert parse_action_line("# comment") is None
        assert parse_action_line("") is None

    def test_streaming_vlm_loop_chunks_and_divergence_cancel(self) -> None:
        loop = StreamingVLMLoop()

        async def gen_ok():
            yield "click 100 "
            yield "200\n"
            yield 'type "hi"\n'

        async def collect():
            return [chunk async for chunk in loop.stream_actions(gen_ok())]

        chunks = asyncio.run(collect())
        states = [c.state for c in chunks]
        assert "begin" in states
        assert "delta" in states
        ready = [c for c in chunks if c.state == "ready"]
        assert [c.verb for c in ready] == ["click", "type"]

        # Diverging retry yields cancelled chunk and raises StreamDivergedError
        async def gen_diverge():
            yield (0, "click 100 200\n")
            yield (1, "click 999 999\n")

        seen = []

        async def run_diverge():
            async for chunk in loop.stream_actions(gen_diverge()):
                seen.append(chunk)

        with pytest.raises(StreamDivergedError):
            asyncio.run(run_diverge())
        assert any(c.state == "cancelled" for c in seen)


class _AsyncQueueWSTransport:
    """Mock async WebSocket transport supporting ``send()``, ``recv()``, and ``close()``."""

    def __init__(self) -> None:
        self.sent: list[dict] = []
        self.closed = False
        self._incoming: asyncio.Queue[object] = asyncio.Queue()

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    def push(self, msg: object) -> None:
        self._incoming.put_nowait(msg)

    async def recv(self) -> object:
        item = await self._incoming.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self) -> None:
        self.closed = True


class _AsyncIterWSTransport:
    """Mock async WebSocket transport supporting ``__aiter__`` only."""

    def __init__(self, payloads: list[str]) -> None:
        self.sent: list[dict] = []
        self.closed = False
        self._payloads = list(payloads)

    async def send(self, payload: str) -> None:
        self.sent.append(json.loads(payload))

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        if not self._payloads:
            await asyncio.sleep(60)
        return self._payloads.pop(0)

    async def close(self) -> None:
        self.closed = True


class TestRealtimeReaderTasks:
    def test_openai_reader_task_receives_messages_handles_error_and_stops_cleanly(self) -> None:
        async def scenario() -> None:
            transport = _AsyncQueueWSTransport()
            session = OpenAIRealtimeSession(transport=transport)
            events = []
            got_text = asyncio.Event()

            def _on_ev(ev) -> None:
                events.append(ev)
                if ev.kind == "text":
                    got_text.set()

            session.on_event(_on_ev)
            await session.connect()
            assert session._reader_task is not None
            assert not session._reader_task.done()

            transport.push(json.dumps({"type": "response.text.delta", "delta": "hello live"}))
            await asyncio.wait_for(got_text.wait(), timeout=2.0)
            assert any(e.kind == "text" and e.text == "hello live" for e in events)

            # Rollover stops old reader task and starts a fresh one
            old_task = session._reader_task
            await session.rollover()
            assert old_task.done()
            assert session._reader_task is not None and session._reader_task is not old_task

            # Disconnect cancels and awaits reader task cleanly
            active_task = session._reader_task
            await session.disconnect()
            assert active_task.done()
            assert session._reader_task is None
            assert transport.closed is True

            # Unexpected transport error emits error event
            err_transport = _AsyncQueueWSTransport()
            err_session = OpenAIRealtimeSession(transport=err_transport)
            err_events = []
            got_err = asyncio.Event()

            def _on_err(ev) -> None:
                err_events.append(ev)
                if ev.kind == "error":
                    got_err.set()

            err_session.on_event(_on_err)
            await err_session.connect()
            err_transport.push(ConnectionResetError("peer reset"))
            await asyncio.wait_for(got_err.wait(), timeout=2.0)
            assert any(e.kind == "error" and "peer reset" in e.text for e in err_events)
            await err_session.disconnect()

        asyncio.run(scenario())

    def test_gemini_reader_task_receives_messages_goaway_and_stops_cleanly(self) -> None:
        async def scenario() -> None:
            transport = _AsyncQueueWSTransport()
            session = GeminiLiveSession(transport=transport)
            events = []
            got_tool = asyncio.Event()
            got_go_away = asyncio.Event()

            def _on_ev(ev) -> None:
                events.append(ev)
                if ev.kind == "tool_call":
                    got_tool.set()
                if ev.kind == "go_away":
                    got_go_away.set()

            session.on_event(_on_ev)
            await session.connect()
            assert session._reader_task is not None
            assert not session._reader_task.done()

            transport.push(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [{"id": "tc-1", "name": "observe", "args": {}}]
                        }
                    }
                )
            )
            await asyncio.wait_for(got_tool.wait(), timeout=2.0)
            assert any(e.kind == "tool_call" and e.tool_call_id == "tc-1" for e in events)
            assert session.pending_tool_calls == 1

            # GoAway arriving over the live reader task triggers reconnect without deadlocking!
            old_task = session._reader_task
            transport.push(json.dumps({"goAway": {"timeLeft": "3s"}}))
            await asyncio.wait_for(got_go_away.wait(), timeout=2.0)
            assert session.reconnect_count == 1
            assert session._reader_task is not None and session._reader_task is not old_task

            active_task = session._reader_task
            await session.disconnect()
            assert active_task.done()
            assert session._reader_task is None
            assert transport.closed is True

            # Also verify __aiter__-only transport works cleanly
            iter_transport = _AsyncIterWSTransport(
                [
                    json.dumps(
                        {
                            "serverContent": {
                                "modelTurn": {"parts": [{"text": "from-aiter"}]}
                            }
                        }
                    )
                ]
            )
            iter_session = GeminiLiveSession(transport=iter_transport)
            iter_events = []
            got_iter = asyncio.Event()

            def _on_iter(ev) -> None:
                iter_events.append(ev)
                if ev.kind == "text":
                    got_iter.set()

            iter_session.on_event(_on_iter)
            await iter_session.connect()
            await asyncio.wait_for(got_iter.wait(), timeout=2.0)
            assert any(e.kind == "text" and e.text == "from-aiter" for e in iter_events)
            await iter_session.disconnect()
            assert iter_session._reader_task is None

        asyncio.run(scenario())

    def test_openai_reader_clean_eof_disconnects_clears_transport_and_allows_reconnect(self) -> None:
        class ConnectionClosedOK(Exception):
            pass

        class _ExhaustingIterTransport:
            def __init__(self, payloads: list[str]) -> None:
                self.sent: list[dict] = []
                self._payloads = list(payloads)

            async def send(self, payload: str) -> None:
                self.sent.append(json.loads(payload))

            def __aiter__(self):
                return self

            async def __anext__(self) -> str:
                if not self._payloads:
                    raise StopAsyncIteration
                return self._payloads.pop(0)

            async def close(self) -> None:
                pass

        async def scenario() -> None:
            # 1. ConnectionClosedOK from recv()
            t1 = _AsyncQueueWSTransport()
            session = OpenAIRealtimeSession(transport=t1)
            events = []
            got_disc = asyncio.Event()

            def _on_ev(ev) -> None:
                events.append(ev)
                if ev.kind == "disconnected":
                    got_disc.set()

            session.on_event(_on_ev)
            await session.connect()
            t1.push(ConnectionClosedOK("normal closure"))
            await asyncio.wait_for(got_disc.wait(), timeout=2.0)

            assert session.state == "disconnected"
            assert session._transport is None
            assert session._reader_task is None
            disc_evs = [e for e in events if e.kind == "disconnected"]
            assert len(disc_evs) == 1
            assert disc_evs[0].raw == {"type": "disconnected", "reason": "eof"}

            # Subsequent connect() opens a fresh socket cleanly!
            fresh_t = _AsyncQueueWSTransport()

            async def _fake_open_ws():
                session._transport = fresh_t
                session._owns_transport = True
                return fresh_t

            session._open_websocket = _fake_open_ws  # type: ignore[method-assign]
            await session.connect()
            assert session.state == "connected"
            assert session._transport is fresh_t
            assert session._reader_task is not None and not session._reader_task.done()

            # Intentional disconnect does NOT emit a spurious EOF disconnected event
            await session.disconnect()
            assert len([e for e in events if e.kind == "disconnected"]) == 1

            # 2. Exhausted async iterator also transitions cleanly to disconnected
            iter_t = _ExhaustingIterTransport(
                [json.dumps({"type": "response.text.delta", "delta": "last-msg"})]
            )
            iter_session = OpenAIRealtimeSession(transport=iter_t)
            iter_events = []
            iter_disc = asyncio.Event()

            def _on_iter(ev) -> None:
                iter_events.append(ev)
                if ev.kind == "disconnected":
                    iter_disc.set()

            iter_session.on_event(_on_iter)
            await iter_session.connect()
            await asyncio.wait_for(iter_disc.wait(), timeout=2.0)
            assert iter_session.state == "disconnected"
            assert iter_session._transport is None
            assert any(e.kind == "text" and e.text == "last-msg" for e in iter_events)
            assert any(
                e.kind == "disconnected" and e.raw == {"type": "disconnected", "reason": "eof"}
                for e in iter_events
            )

        asyncio.run(scenario())

    def test_gemini_reader_clean_eof_disconnects_clears_transport_and_allows_reconnect(self) -> None:
        class ConnectionClosedOK(Exception):
            pass

        class _ExhaustingIterTransport:
            def __init__(self, payloads: list[str]) -> None:
                self.sent: list[dict] = []
                self._payloads = list(payloads)

            async def send(self, payload: str) -> None:
                self.sent.append(json.loads(payload))

            def __aiter__(self):
                return self

            async def __anext__(self) -> str:
                if not self._payloads:
                    raise StopAsyncIteration
                return self._payloads.pop(0)

            async def close(self) -> None:
                pass

        async def scenario() -> None:
            # 1. ConnectionClosedOK from recv()
            t1 = _AsyncQueueWSTransport()
            session = GeminiLiveSession(transport=t1)
            events = []
            got_disc = asyncio.Event()

            def _on_ev(ev) -> None:
                events.append(ev)
                if ev.kind == "disconnected":
                    got_disc.set()

            session.on_event(_on_ev)
            await session.connect()
            t1.push(ConnectionClosedOK("normal closure"))
            await asyncio.wait_for(got_disc.wait(), timeout=2.0)

            assert session.state == "disconnected"
            assert session._transport is None
            assert session._reader_task is None
            assert session.tool_queue_paused is True
            disc_evs = [e for e in events if e.kind == "disconnected"]
            assert len(disc_evs) == 1
            assert disc_evs[0].raw == {"type": "disconnected", "reason": "eof"}

            # Subsequent connect() opens a fresh socket cleanly!
            fresh_t = _AsyncQueueWSTransport()

            async def _fake_open_ws():
                session._transport = fresh_t
                session._owns_transport = True
                return fresh_t

            session._open_websocket = _fake_open_ws  # type: ignore[method-assign]
            await session.connect()
            assert session.state == "connected"
            assert session._transport is fresh_t
            assert session.tool_queue_paused is False
            assert session._reader_task is not None and not session._reader_task.done()

            # Intentional disconnect does NOT emit a spurious EOF disconnected event
            await session.disconnect()
            assert len([e for e in events if e.kind == "disconnected"]) == 1

            # 2. Exhausted async iterator also transitions cleanly to disconnected
            iter_t = _ExhaustingIterTransport(
                [
                    json.dumps(
                        {
                            "serverContent": {
                                "modelTurn": {"parts": [{"text": "final-gemini"}]}
                            }
                        }
                    )
                ]
            )
            iter_session = GeminiLiveSession(transport=iter_t)
            iter_events = []
            iter_disc = asyncio.Event()

            def _on_iter(ev) -> None:
                iter_events.append(ev)
                if ev.kind == "disconnected":
                    iter_disc.set()

            iter_session.on_event(_on_iter)
            await iter_session.connect()
            await asyncio.wait_for(iter_disc.wait(), timeout=2.0)
            assert iter_session.state == "disconnected"
            assert iter_session._transport is None
            assert any(e.kind == "text" and e.text == "final-gemini" for e in iter_events)
            assert any(
                e.kind == "disconnected" and e.raw == {"type": "disconnected", "reason": "eof"}
                for e in iter_events
            )

        asyncio.run(scenario())
