"""Unit tests for Track 3: Bridge audio/reconnect/RPC fixes, Overlay auto-open/center,
Zero-Extra STT/TTS/VLM providers, Duplex barge-in/async_dispatch, Realtime aiohttp fallback,
LatencyEngine GUIDE/DRY_RUN Stage-5 confirm skip, and ComputerTools visual/preempt/VLM wiring.
"""

from __future__ import annotations

import asyncio
import base64
import builtins
import io
import json
import socket
import struct
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents.computer.protocols import (
    A11yNode,
    A11yTree,
    ActionResult,
    ComputerAction,
    ConfirmPillRequest,
    DisplayGeometry,
    FrameEnvelope,
    NormPoint,
    NormRect,
    OverlayAnnotation,
)
from praisonai.computer.audio.echo_gate import EchoGate
from praisonai.computer.audio.providers import (
    build_default_stt_fn,
    build_default_tts_fn,
    build_vlm_action_planner,
    pcm16_to_wav_bytes,
)
from praisonai.computer.audio.vad import NoiseEscapeVAD
from praisonai.computer.drivers.base import MockComputerDriver
from praisonai.computer.drivers.bridge import (
    DesktopBridgeDriver,
    DesktopBridgeRPCError,
    MediaFrame,
    MediaFrameKind,
    WireChannel,
    bind_secure_unix_socket,
    decode_jsonrpc_line,
    encode_wire_frame,
    set_bridge_env_pair,
)
from praisonai.computer.drivers.bridge_overlay import DesktopBridgeOverlay
from praisonai.computer.engine.latency import ExecutionMode, LatencyEngine
from praisonai.computer.realtime.duplex import DuplexConfig, LocalDuplexSession
from praisonai.computer.realtime.gemini_live import GeminiLiveConfig, GeminiLiveSession
from praisonai.computer.realtime.openai_realtime import (
    OpenAIRealtimeConfig,
    OpenAIRealtimeSession,
)
from praisonai.computer.safety import SafetyFirewall
from praisonai.computer.tools import ComputerTools


# ---------------------------------------------------------------------------
# Helpers: Tiny Multiplexed UDS Bridge Server for Testing
# ---------------------------------------------------------------------------


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


class _MiniBridgeServer:
    def __init__(self, sock_path: Path, token: str = "tok", handler: Any = None) -> None:
        self.sock_path = sock_path
        self.token = token
        self.handler = handler
        self.srv = bind_secure_unix_socket(sock_path)
        self.srv.listen(4)
        self.srv.settimeout(0.2)
        self.stop_ev = threading.Event()
        self.received_rpcs: List[tuple[str, Dict[str, Any]]] = []
        self.received_media: List[MediaFrame] = []
        self._lock = threading.Lock()
        self._conn: Optional[socket.socket] = None
        self._conn_ready = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def send_media(self, frame: MediaFrame) -> None:
        assert self._conn_ready.wait(timeout=2.0)
        assert self._conn is not None
        wire = encode_wire_frame(WireChannel.MEDIA, frame.encode())
        with self._lock:
            self._conn.sendall(wire)

    def drop_current_client(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None

    def _serve(self) -> None:
        while not self.stop_ev.is_set():
            try:
                conn, _ = self.srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            conn.settimeout(0.5)
            with self._lock:
                self._conn = conn
            self._conn_ready.set()
            try:
                while not self.stop_ev.is_set():
                    try:
                        hdr = _recv_exact(conn, 5)
                    except TimeoutError:
                        continue
                    if not hdr:
                        break
                    ch, blen = struct.unpack(">BI", hdr)
                    body = _recv_exact(conn, blen) if blen > 0 else b""
                    if ch == int(WireChannel.MEDIA):
                        self.received_media.append(MediaFrame.decode(body))
                        continue
                    msg = decode_jsonrpc_line(body)
                    method = msg.get("method", "")
                    params = msg.get("params") or {}
                    req_id = msg.get("id")
                    if method == "auth":
                        ok = params.get("token") == self.token
                        resp = (
                            {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}
                            if ok
                            else {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": "bad token"}}
                        )
                    else:
                        self.received_rpcs.append((method, params))
                        if self.handler is not None:
                            resp = self.handler(method, params, req_id)
                        else:
                            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}
                    if resp is not None:
                        wire = encode_wire_frame(
                            WireChannel.RPC,
                            (json.dumps(resp) + "\n").encode("utf-8"),
                        )
                        with self._lock:
                            conn.sendall(wire)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def close(self) -> None:
        self.stop_ev.set()
        self.drop_current_client()
        try:
            self.srv.close()
        except OSError:
            pass
        self.thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. DesktopBridgeDriver audio queue, RPC helpers, reconnect, -32602/-32004
# ---------------------------------------------------------------------------


def test_bridge_audio_queue_isolated_from_video_and_audio_rpcs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-t3-") as tmpdir:
        sock_path = Path(tmpdir) / "b.sock"

        def _handler(method: str, params: Dict[str, Any], req_id: Any) -> Dict[str, Any]:
            if method == "get_permissions":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"screen": True, "accessibility": True, "microphone": False}}
            if method == "request_microphone_permission":
                return {"jsonrpc": "2.0", "id": req_id, "result": {"granted": True}}
            if method == "execute_action":
                if params.get("verb") == "invalid_verb":
                    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid verb"}}
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32004, "message": "Blocked by policy"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "method": method}}

        srv = _MiniBridgeServer(sock_path, token="t1", handler=_handler)
        driver = DesktopBridgeDriver(
            endpoint=str(sock_path),
            token="t1",
            media_queue_size=4,
            timeout_s=2.0,
            framed=True,
        )
        cb_frames: List[MediaFrame] = []
        driver.register_audio_callback(cb_frames.append)
        try:
            driver.connect()

            # Send 10 audio frames interleaved with 10 JPEG frames.
            # Video queue size is 4, but ALL 10 audio frames must survive in _audio_queue!
            for i in range(10):
                srv.send_media(MediaFrame(MediaFrameKind.PCM16K_IN, float(i), i, b"\x01\x02" * 160))
                srv.send_media(MediaFrame(MediaFrameKind.JPEG, float(i), i, b"\xff\xd8\xff\xd9"))

            received_audio = []
            for _ in range(10):
                f = driver.recv_audio_frame(timeout_s=1.0)
                assert f is not None
                received_audio.append(f)

            assert [f.seq for f in received_audio] == list(range(10))
            assert len(cb_frames) == 10
            assert driver.dropped_audio_frames == 0
            assert driver.recv_audio_frame(timeout_s=0.02) is None

            # Audio & permission RPC helpers
            assert driver.start_audio(aec_enabled=True)["ok"] is True
            assert driver.barge_in_audio()["ok"] is True
            assert driver.stop_audio()["ok"] is True
            perms = driver.get_permissions()
            assert perms == {"screen": True, "accessibility": True, "microphone": False}
            assert driver.request_microphone_permission() == {"granted": True}

            # send_tts_pcm24k chunks into 960-byte (20ms) PCM24K_OUT frames with generation seq
            pcm_24k = b"\x10\x20" * 1200  # 2400 bytes -> 3 frames (960, 960, 480)
            sent_count = driver.send_tts_pcm24k(pcm_24k, generation=7)
            assert sent_count == 3
            deadline = time.monotonic() + 2.0
            while len(srv.received_media) < 3 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert len(srv.received_media) == 3
            assert all(f.kind == MediaFrameKind.PCM24K_OUT for f in srv.received_media)
            assert all(f.seq == 7 for f in srv.received_media)
            assert [len(f.payload) for f in srv.received_media] == [960, 960, 480]

            # execute_action -32602 / -32004 returns ActionResult(success=False, blocked_reason=...) cleanly
            res_32602 = driver.execute_action(ComputerAction(verb="invalid_verb"))
            assert isinstance(res_32602, ActionResult)
            assert res_32602.success is False
            assert "-32602" in res_32602.blocked_reason

            res_32004 = driver.execute_action(ComputerAction(verb="click", point=NormPoint(100, 100)))
            assert res_32004.success is False
            assert "-32004" in res_32004.blocked_reason
        finally:
            driver.close()
            srv.close()


def test_bridge_framed_reconnect_and_env_rebind_resets_fence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-rebind-") as tmpdir:
        sock1 = Path(tmpdir) / "s1.sock"
        sock2 = Path(tmpdir) / "s2.sock"
        set_bridge_env_pair(str(sock1), "tok1")

        srv1 = _MiniBridgeServer(sock1, token="tok1")
        srv2 = _MiniBridgeServer(sock2, token="tok2")
        driver = DesktopBridgeDriver(timeout_s=2.0, framed=True)
        try:
            assert driver.call_rpc("ping1") == {"ok": True}
            # Advance fence 5 times as if server 1 emitted 5 frames (initial=1 -> 6)
            initial_gen = driver.fence.current_generation
            for _ in range(5):
                driver.fence.advance()
            assert driver.fence.current_generation == initial_gen + 5

            # Server 1 drops & env is rebound to server 2 with new token
            set_bridge_env_pair(str(sock2), "tok2")
            srv1.drop_current_client()
            deadline = time.monotonic() + 2.0
            while driver._connected and time.monotonic() < deadline:
                time.sleep(0.01)
            assert driver._connected is False
            assert driver._sock is None

            # Subsequent call_rpc transparently reconnects to sock2 with tok2 and resets fence!
            assert driver.call_rpc("ping2") == {"ok": True}
            assert driver.endpoint == str(sock2)
            assert driver.token == "tok2"
            assert driver.fence.current_generation == 0
            assert any(m == "ping2" for m, _ in srv2.received_rpcs)
        finally:
            driver.close()
            srv1.close()
            srv2.close()


# ---------------------------------------------------------------------------
# 2. DesktopBridgeOverlay auto-open and centered ConfirmPill fallback
# ---------------------------------------------------------------------------


def test_bridge_overlay_auto_opens_and_centers_keyboard_confirm_pill() -> None:
    calls: List[tuple[str, Dict[str, Any]]] = []

    class _StubDriver:
        def call_rpc(self, method: str, params: Optional[Dict[str, Any]] = None, **kw: Any) -> Any:
            calls.append((method, dict(params or {})))
            if method == "confirm_request":
                return {"request_id": params["request_id"], "approved": True, "physical_verified": True}
            return {"ok": True}

    overlay = DesktopBridgeOverlay(_StubDriver(), display_id="disp-1")  # type: ignore[arg-type]
    assert overlay.is_open is False

    # Calling show_annotations while closed must auto-call open() first
    overlay.show_annotations([OverlayAnnotation(annotation_id="a1", kind="box", label="Hi")])
    assert overlay.is_open is True
    assert [m for m, _ in calls[:2]] == ["overlay_open", "overlay_annotate"]

    # Close and call show_cursor -> auto-calls open() again
    overlay.close()
    assert overlay.is_open is False
    calls.clear()
    overlay.show_cursor(NormPoint(200, 300), label="Move")
    assert overlay.is_open is True
    assert [m for m, _ in calls[:2]] == ["overlay_open", "overlay_cursor"]

    # Keyboard ConfirmPill (no anchor / no point) centers instead of (0, 0)
    calls.clear()
    req = ConfirmPillRequest(
        request_id="req-kbd",
        action=ComputerAction(verb="type", text="hello"),
        reason="Type text",
        anchor=None,
    )
    res = overlay.request_confirmation(req)
    assert res.approved is True
    confirm_payload = next(p for m, p in calls if m == "confirm_request")
    assert confirm_payload["anchor_norm"] == {"x": 500.0, "y": 500.0}
    assert (confirm_payload["x"], confirm_payload["y"]) != (0.0, 0.0)


# ---------------------------------------------------------------------------
# 3. Zero-Extra STT, TTS, and VLM Providers
# ---------------------------------------------------------------------------


def test_pcm16_to_wav_bytes_valid_riff() -> None:
    pcm = struct.pack("<4h", 0, 1000, -1000, 500)
    wav_data = pcm16_to_wav_bytes(pcm, sample_rate=16000, channels=1)
    assert wav_data.startswith(b"RIFF")
    with wave.open(io.BytesIO(wav_data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.readframes(wf.getnframes()) == pcm


def test_build_default_stt_fn_openai_fallback_and_local_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    models_tried: List[str] = []

    class _FakeTranscriptions:
        def __init__(self, fail_primary: bool = False) -> None:
            self._fail_primary = fail_primary

        def create(self, *, model: str, file: Any) -> Any:
            models_tried.append(model)
            assert file.read(4) == b"RIFF"
            if self._fail_primary and model == "gpt-transcribe":
                raise RuntimeError("model unavailable")
            return SimpleNamespace(text="open safari")

    class _FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            self.base_url = kw.get("base_url") or "https://api.openai.com/v1/"
            # Fail gpt-transcribe on compatible server to verify whisper-1 fallback there only
            self.audio = SimpleNamespace(
                transcriptions=_FakeTranscriptions(fail_primary=bool(kw.get("base_url")))
            )

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAI)}):
        # OpenAI directly uses gpt-transcribe and never falls back to retiring whisper-1
        stt_fn, backend, hint = build_default_stt_fn(api_key="sk-test", local_only=False)
        assert backend == "openai"
        assert hint is None
        assert stt_fn is not None
        assert stt_fn(b"\x00\x00" * 160, 16000) == "open safari"
        assert models_tried == ["gpt-transcribe"]

        # When OpenAI gpt-transcribe fails, it falls back to local STT (or raises) — never whisper-1
        models_tried.clear()

        def _fail_create(*, model: str, file: Any) -> Any:
            models_tried.append(model)
            raise RuntimeError("no access")

        with patch.object(_FakeTranscriptions, "create", side_effect=_fail_create):
            with patch("importlib.util.find_spec", return_value=None), patch("shutil.which", return_value=None):
                with pytest.raises(RuntimeError, match="no access"):
                    stt_fn(b"\x00\x00" * 160, 16000)
            assert models_tried == ["gpt-transcribe"]

            # If a local STT backend exists, OpenAI failure uses it instead of whisper-1
            models_tried.clear()
            with (
                patch("importlib.util.find_spec", return_value=None),
                patch("shutil.which", side_effect=lambda name: "/usr/bin/whisper-cli" if name == "whisper-cli" else None),
                patch("subprocess.run", return_value=SimpleNamespace(stdout="local transcript")),
            ):
                assert stt_fn(b"\x00\x00" * 160, 16000) == "local transcript"
            assert models_tried == ["gpt-transcribe"]

        # A server that copies OpenAI's API keeps the gpt-transcribe -> whisper-1 fallback
        models_tried.clear()
        compat_stt_fn, backend, hint = build_default_stt_fn(
            api_key="sk-test", base_url="http://localhost:8880/v1", local_only=False
        )
        assert backend == "openai"
        assert hint is None
        assert compat_stt_fn is not None
        assert compat_stt_fn(b"\x00\x00" * 160, 16000) == "open safari"
        assert models_tried == ["gpt-transcribe", "whisper-1"]

    # Local-only with no local STT tools returns actionable hint
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-be-used")
    with patch("importlib.util.find_spec", return_value=None), patch("shutil.which", return_value=None):
        stt_fn, backend, hint = build_default_stt_fn(local_only=True)
        assert stt_fn is None
        assert backend == "unavailable"
        assert hint and "mlx-whisper" in hint


def test_build_default_tts_fn_openai_and_macos_say(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://openrouter.ai/api/v1")
    models_tried: List[str] = []

    class _FakeSpeech:
        def create(self, *, model: str, voice: str, input: str, response_format: str) -> Any:
            models_tried.append(model)
            assert response_format == "pcm"
            if model == "gpt-4o-mini-tts":
                raise RuntimeError("model not found")
            return SimpleNamespace(content=b"\x01\x02" * 480)

    class _FakeCompletions:
        def create(self, *, model: str, audio: Dict[str, str], **_: Any) -> Any:
            models_tried.append(model)
            assert audio["format"] == "pcm16"
            data = base64.b64encode(b"\x01\x02" * 480).decode()
            message = SimpleNamespace(audio=SimpleNamespace(data=data, transcript="hello"))
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

    class _FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            self.audio = SimpleNamespace(speech=_FakeSpeech())
            self.chat = SimpleNamespace(completions=_FakeCompletions())
            # Like the real client, which ignores OPENAI_API_BASE.
            self.base_url = kw.get("base_url") or "https://api.openai.com/v1/"

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAI)}):
        tts_fn, backend = build_default_tts_fn(api_key="sk-test", local_only=False)
        assert backend == "openai"
        assert tts_fn is not None
        assert len(tts_fn("hello")) == 960
        assert models_tried == ["gpt-audio-1.5"]

        # A key without access to the model gets a voice of this computer, if it has one.
        with patch.object(_FakeCompletions, "create", side_effect=RuntimeError("no access")):
            local = SimpleNamespace(stdout=pcm16_to_wav_bytes(b"\x03\x04" * 240, sample_rate=24000))
            with (
                patch.object(sys, "platform", "linux"),
                patch("shutil.which", side_effect=lambda name: name if name == "espeak" else None),
                patch("subprocess.run", return_value=local),
            ):
                assert tts_fn("hello") == b"\x03\x04" * 240
            with patch.object(sys, "platform", "linux"), patch("shutil.which", return_value=None):
                with pytest.raises(RuntimeError, match="no access"):
                    tts_fn("hello")

        # A server that copies OpenAI's API keeps the speech endpoint.
        models_tried.clear()
        tts_fn, _ = build_default_tts_fn(api_key="sk-test", base_url="http://localhost:8880/v1")
        assert tts_fn is not None
        assert len(tts_fn("hello")) == 960
        assert models_tried == ["gpt-4o-mini-tts", "tts-1"]

    # Even if an OpenAI client exposes base_url=None, TTS stays on gpt-audio-1.5 (never tts-1)
    models_tried.clear()

    class _FakeOpenAINoBaseUrl(_FakeOpenAI):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.base_url = None

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAINoBaseUrl)}):
        tts_fn, _ = build_default_tts_fn(api_key="sk-test", local_only=False)
        assert tts_fn is not None
        assert len(tts_fn("hello")) == 960
        assert models_tried == ["gpt-audio-1.5"]

    # Local macOS say produces exact 24 kHz PCM16 LE mono bytes (no RIFF header)
    if sys.platform == "darwin":
        tts_fn, backend = build_default_tts_fn(local_only=True)
        assert backend == "macos_say"
        assert tts_fn is not None
        pcm = tts_fn("ok")
        assert len(pcm) > 0
        assert not pcm.startswith(b"RIFF")
        assert len(pcm) % 2 == 0


def test_build_vlm_action_planner_local_only_and_openai_multimodal() -> None:
    # Local-Only blocks cloud models and non-loopback endpoints
    with pytest.raises(PermissionError, match="local_only_blocked"):
        build_vlm_action_planner("gpt-4o", local_only=True)
    with pytest.raises(PermissionError, match="local_only_blocked"):
        build_vlm_action_planner("anthropic/claude-sonnet-4", local_only=True)
    with pytest.raises(PermissionError, match="local_only_blocked"):
        build_vlm_action_planner(
            "ollama/qwen3-vl:8b", base_url="https://remote.example.com", local_only=True
        )

    # OpenAI VLM sends image_url + A11y + goal and parses strict JSON action
    sent_payloads: List[Dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            sent_payloads.append(kwargs)
            msg = SimpleNamespace(
                content=json.dumps(
                    {
                        "verb": "click",
                        "x": 500,
                        "y": 300,
                        "label": "Click Search",
                        "thought": "Search button is centered",
                        "done": False,
                    }
                )
            )
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    class _FakeOpenAI:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_FakeCompletions())

    geom = DisplayGeometry("d0", 0.0, 0.0, 100.0, 100.0, 100, 100, 1.0, True)
    frame = FrameEnvelope(
        image_bytes=b"\xff\xd8\xff\xe0fake-jpeg",
        mime_type="image/jpeg",
        width=100,
        height=100,
        generation_id=3,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="d0",
    )
    a11y = A11yTree(
        nodes=(A11yNode(ref_id="b1", role="AXButton", name="Search", bounds=NormRect(450, 280, 100, 40)),),
        app_name="Safari",
    )

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAI)}):
        planner = build_vlm_action_planner("gpt-4o", api_key="sk-test", local_only=False)
        action = planner("Click Search", frame, a11y, mode="guide", previous_steps=["Opened Safari"])
        assert action is not None
        assert action.verb == "click"
        assert action.point == NormPoint(500.0, 300.0)
        assert action.generation_id == 3
        assert action.metadata["label"] == "Click Search"
        user_content = sent_payloads[0]["messages"][1]["content"]
        assert any(p.get("type") == "image_url" and "data:image/jpeg;base64," in p["image_url"]["url"] for p in user_content)


# ---------------------------------------------------------------------------
# 4. Duplex barge-in + async_dispatch, Realtime aiohttp fallback, LatencyEngine, ComputerTools
# ---------------------------------------------------------------------------


def test_duplex_barge_in_calls_on_stop_and_nonblocking_dispatch() -> None:
    stop_reasons: List[str] = []
    requests: List[str] = []
    req_done = asyncio.Event()

    async def _run() -> None:
        now_box = [10.0]
        echo_gate = EchoGate(clock=lambda: now_box[0])
        # Seed playback so EchoGate treats loud mic input as barge-in
        loud = struct.pack("<320h", *([20000] * 320))
        quiet_playback = struct.pack("<480h", *([200] * 480))
        echo_gate.record_playback(quiet_playback, sample_rate=24000)
        now_box[0] = 10.05

        async def _on_req(text: str) -> None:
            requests.append(text)
            req_done.set()

        vad = NoiseEscapeVAD(sample_rate=16000)
        session = LocalDuplexSession(
            DuplexConfig(async_dispatch=True),
            vad=vad,
            echo_gate=echo_gate,
            stt_fn=lambda pcm, sr: "open notes",
            on_request=_on_req,
            on_stop=stop_reasons.append,
        )
        session._speaking = True
        await session.feed_audio(loud, now=10.05)
        assert "barge_in" in stop_reasons
        assert session.is_speaking is False

        # Trigger speech_end via nonblocking dispatch
        session.vad.process_chunk = lambda _pcm: SimpleNamespace(  # type: ignore[method-assign]
            state="speech_end", should_transmit=True, audio_bytes=loud, duration_ms=400
        )
        ev = await session.feed_audio_nonblocking(loud, now=12.0)
        assert ev is not None and ev.kind == "speech_dispatched"
        await asyncio.wait_for(req_done.wait(), timeout=2.0)
        assert requests == ["open notes"]

    asyncio.run(_run())


def test_realtime_default_model_and_aiohttp_fallback() -> None:
    assert OpenAIRealtimeConfig().model == "gpt-realtime-2.1-mini"

    # Simulate missing `websockets` package -> falls back cleanly to aiohttp.ClientSession.ws_connect
    real_import = builtins.__import__

    def _no_websockets(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "websockets":
            raise ImportError("No module named 'websockets'")
        return real_import(name, *args, **kwargs)

    fake_ws = MagicMock()
    fake_ws.send_str = AsyncMock()
    fake_ws.receive = AsyncMock(return_value=SimpleNamespace(type=8, data=None))  # CLOSE
    fake_ws.close = AsyncMock()

    fake_session = MagicMock()
    fake_session.ws_connect = AsyncMock(return_value=fake_ws)
    fake_session.close = AsyncMock()

    fake_aiohttp = SimpleNamespace(
        ClientSession=MagicMock(return_value=fake_session),
        WSMsgType=SimpleNamespace(TEXT=1, BINARY=2, CLOSE=8, CLOSING=9, CLOSED=10, ERROR=258),
    )

    async def _run() -> None:
        with patch("builtins.__import__", side_effect=_no_websockets), patch.dict(
            sys.modules, {"aiohttp": fake_aiohttp}
        ):
            oa = OpenAIRealtimeSession(OpenAIRealtimeConfig(api_key="sk-test"))
            transport_oa = await oa._open_websocket()
            await transport_oa.send('{"type":"ping"}')
            await transport_oa.close()

            gm = GeminiLiveSession(GeminiLiveConfig(api_key="gm-test"))
            transport_gm = await gm._open_websocket()
            await transport_gm.send('{"setup":{}}')
            await transport_gm.close()

        assert fake_session.ws_connect.await_count == 2
        assert fake_ws.send_str.await_count == 2
        assert fake_session.close.await_count == 2

    asyncio.run(_run())


def test_latency_engine_skips_stage5_confirm_in_guide_and_dry_run_but_keeps_deny() -> None:
    confirm_calls = 0

    class _SpyOverlay:
        def show_annotation(self, ann: Any) -> None:
            pass

        def show_cursor(self, pt: Any, label: str = "") -> None:
            pass

        def request_confirmation(self, req: Any) -> Any:
            nonlocal confirm_calls
            confirm_calls += 1
            raise AssertionError("ConfirmPill must NOT be invoked in GUIDE/DRY_RUN")

        def clear(self, annotation_id: Any = None) -> None:
            pass

        def close(self) -> None:
            pass

    class _Stage5Safety:
        def evaluate(self, action: ComputerAction, **kw: Any) -> Any:
            if action.verb == "deny_me":
                return SimpleNamespace(allowed=False, decision="deny", reason="stage1_hard_deny", risk_level="critical")
            return SimpleNamespace(allowed=True, decision="confirm", reason="stage5_risky", risk_level="high")

    driver = MockComputerDriver()
    for mode in (ExecutionMode.GUIDE, ExecutionMode.DRY_RUN):
        engine = LatencyEngine(
            mode=mode,
            driver=driver,
            overlay=_SpyOverlay(),
            safety=_Stage5Safety(),
        )
        # Stage-5 confirm is skipped in GUIDE / DRY_RUN (no ConfirmPill prompt, no HID input)
        ok_res = engine.execute_action(ComputerAction(verb="click", point=NormPoint(100, 100)))
        assert ok_res.success is True
        assert confirm_calls == 0
        assert driver.executed_actions == []

        # Stage-1/2 hard deny STILL blocks!
        deny_res = engine.execute_action(ComputerAction(verb="deny_me"))
        assert deny_res.success is False
        assert deny_res.blocked_reason == "stage1_hard_deny"


def test_computer_tools_cloud_vlm_preempt_handler_and_observe_screen_visual() -> None:
    registered: Dict[str, Any] = {}

    class _NotifMockDriver(MockComputerDriver):
        def register_notification_handler(self, method: str, cb: Any) -> None:
            registered[method] = cb

    driver = _NotifMockDriver()
    tools = ComputerTools(mode="guide", driver=driver, model="gpt-4o", api_key="sk-test")

    # 1. Cloud VLM planner wired cleanly when planner_fn is None
    assert tools.engine.planner_fn is not None

    # 2. Local-only rejects cloud VLM model
    with pytest.raises(PermissionError, match="local_only_blocked"):
        ComputerTools(mode="guide", driver=driver, model="gpt-4o", local_only=True)

    # 3. "preempt" notification registered alongside "stop"
    assert "preempt" in registered
    assert "stop" in registered
    registered["preempt"]({"reason": "user_moved_mouse"})
    assert tools.preemption.is_preempted is True

    # 4. observe_screen_visual returns multimodal ToolResult with image_part & is in get_tools()
    tool_names = [fn.__name__ for fn in tools.get_tools()]
    assert "observe_screen_visual" in tool_names
    vis = tools.observe_screen_visual()
    assert getattr(vis, "is_multimodal", False) is True
    assert any(isinstance(p, dict) and p.get("type") == "image" for p in vis.content)


# ---------------------------------------------------------------------------
# 5. Security Hardening, GPT-6/Reasoning VLM, and Bridge Wrapper Cleanup
# ---------------------------------------------------------------------------


def test_windows_sapi_tts_uses_stdin_and_env_no_command_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")

    captured: Dict[str, Any] = {}
    pcm_expected = struct.pack("<8h", 10, -10, 20, -20, 30, -30, 40, -40)
    wav_payload = pcm16_to_wav_bytes(pcm_expected, sample_rate=24000, channels=1)

    def _fake_run(cmd: List[str], **kwargs: Any) -> SimpleNamespace:
        captured["cmd"] = list(cmd)
        captured["input"] = kwargs.get("input")
        captured["env"] = dict(kwargs.get("env") or {})
        out_path = captured["env"]["PRAISONAI_TTS_OUT"]
        Path(out_path).write_bytes(wav_payload)
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with patch("shutil.which", side_effect=lambda name: "C:\\Windows\\powershell.exe" if name == "powershell" else None), patch(
        "subprocess.run", side_effect=_fake_run
    ):
        tts_fn, backend = build_default_tts_fn(local_only=True)
        assert backend == "windows_sapi"
        assert tts_fn is not None

        payload = '$(calc.exe); & "evil" `whoami`'
        pcm = tts_fn(payload)

    assert pcm == pcm_expected
    # Neither the user text nor the temp WAV path may ever appear in argv/-Command!
    assert all("$(calc.exe)" not in arg for arg in captured["cmd"])
    assert all("whoami" not in arg for arg in captured["cmd"])
    out_wav_path = captured["env"]["PRAISONAI_TTS_OUT"]
    assert all(out_wav_path not in arg for arg in captured["cmd"])
    assert "[Console]::In.ReadToEnd()" in captured["cmd"][-1]
    assert "$env:PRAISONAI_TTS_OUT" in captured["cmd"][-1]
    assert captured["input"] == payload.encode("utf-8")


def test_macos_say_and_linux_espeak_pass_text_via_stdin_blocking_flag_injection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pcm_expected = struct.pack("<4h", 100, -100, 200, -200)
    wav_payload = pcm16_to_wav_bytes(pcm_expected, sample_rate=24000, channels=1)
    malicious = "-f /etc/passwd --voice=Evil"

    # 1. macOS `say` passes text via stdin (`-f -`), never as a positional argv flag
    monkeypatch.setattr(sys, "platform", "darwin")
    mac_call: Dict[str, Any] = {}

    def _fake_say(cmd: List[str], **kwargs: Any) -> SimpleNamespace:
        mac_call["cmd"] = list(cmd)
        mac_call["input"] = kwargs.get("input")
        out_idx = cmd.index("-o") + 1
        Path(cmd[out_idx]).write_bytes(wav_payload)
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    with patch("shutil.which", side_effect=lambda name: "/usr/bin/say" if name == "say" else None), patch(
        "subprocess.run", side_effect=_fake_say
    ):
        tts_fn, backend = build_default_tts_fn(local_only=True)
        assert backend == "macos_say"
        assert tts_fn is not None
        assert tts_fn(malicious) == pcm_expected

    assert mac_call["cmd"][-2:] == ["-f", "-"]
    assert all("/etc/passwd" not in arg for arg in mac_call["cmd"])
    assert mac_call["input"] == malicious.encode("utf-8")

    # 2. Linux `espeak-ng` passes text via `--stdin`, never as an argv token
    monkeypatch.setattr(sys, "platform", "linux")
    linux_call: Dict[str, Any] = {}

    def _fake_espeak(cmd: List[str], **kwargs: Any) -> SimpleNamespace:
        linux_call["cmd"] = list(cmd)
        linux_call["input"] = kwargs.get("input")
        return SimpleNamespace(returncode=0, stdout=wav_payload, stderr=b"")

    with patch("shutil.which", side_effect=lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None), patch(
        "subprocess.run", side_effect=_fake_espeak
    ):
        tts_fn, backend = build_default_tts_fn(local_only=True)
        assert backend == "espeak-ng"
        assert tts_fn is not None
        assert tts_fn(malicious) == pcm_expected

    assert linux_call["cmd"] == ["/usr/bin/espeak-ng", "--stdout", "--stdin"]
    assert all("/etc/passwd" not in arg for arg in linux_call["cmd"])
    assert linux_call["input"] == malicious.encode("utf-8")


def test_local_only_blocks_colon_tagged_cloud_models_and_remote_ollama_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praisonai.computer.audio.providers import _is_ollama_or_local_model

    cloud_colon_models = [
        "claude-3-5-sonnet:latest",
        "gemini-2.5-flash:latest",
        "gpt-4o:latest",
        "gpt-6-luna:latest",
        "o1-mini:latest",
        "o3-mini:latest",
        "o4-mini:latest",
        "chatgpt-4o-latest:v1",
        "openai/gpt-4o:latest",
        "anthropic/claude-sonnet-4:latest",
        "gemini/gemini-2.5-pro:latest",
        "google/gemini-2.5-flash:latest",
        "openrouter/openai/gpt-4o:latest",
    ]
    for model_name in cloud_colon_models:
        assert _is_ollama_or_local_model(model_name) is False, model_name
        with pytest.raises(PermissionError, match="local_only_blocked"):
            build_vlm_action_planner(model_name, local_only=True)

    # Remote OLLAMA_HOST must be blocked in local_only mode
    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.5:11434")
    with pytest.raises(PermissionError, match="local_only_blocked"):
        build_vlm_action_planner("ollama/qwen3-vl:8b", local_only=True)
    with pytest.raises(PermissionError, match="local_only_blocked"):
        build_vlm_action_planner("qwen3-vl:8b", local_only=True)

    # Loopback OLLAMA_HOST succeeds in local_only mode
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    planner = build_vlm_action_planner("ollama/qwen3-vl:8b", local_only=True)
    assert callable(planner)


def test_local_only_whisper_offline_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pcm = b"\x00\x01" * 160

    # 1. faster_whisper passes local_files_only=True and surfaces offline-cache hint on error
    fw_init_kwargs: List[Dict[str, Any]] = []

    class _FakeWhisperModel:
        def __init__(self, model_size: str, **kwargs: Any) -> None:
            fw_init_kwargs.append({"model_size": model_size, **kwargs})
            raise OSError("cannot find model in local cache")

    def _find_spec_fw(name: str) -> Any:
        return object() if name == "faster_whisper" else None

    with patch("importlib.util.find_spec", side_effect=_find_spec_fw), patch.dict(
        sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=_FakeWhisperModel)}
    ):
        stt_fn, backend, _hint = build_default_stt_fn(local_only=True)
        assert backend == "faster_whisper"
        assert stt_fn is not None
        with pytest.raises(RuntimeError, match="offline cache"):
            stt_fn(pcm, 16000)

    assert fw_init_kwargs == [
        {"model_size": "base", "compute_type": "int8", "local_files_only": True}
    ]

    # 2. mlx_whisper enforces HF_HUB_OFFLINE=1 during transcribe and restores env after
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    seen_offline_env: List[Optional[str]] = []

    def _fake_mlx_transcribe(_path: str) -> Dict[str, str]:
        import os as _os

        seen_offline_env.append(_os.environ.get("HF_HUB_OFFLINE"))
        return {"text": "open terminal"}

    def _find_spec_mlx(name: str) -> Any:
        return object() if name == "mlx_whisper" else None

    with patch("importlib.util.find_spec", side_effect=_find_spec_mlx), patch.dict(
        sys.modules, {"mlx_whisper": SimpleNamespace(transcribe=_fake_mlx_transcribe)}
    ):
        stt_fn, backend, _hint = build_default_stt_fn(local_only=True)
        assert backend == "mlx_whisper"
        assert stt_fn is not None
        assert stt_fn(pcm, 16000) == "open terminal"

    assert seen_offline_env == ["1"]
    import os as _os

    assert _os.environ.get("HF_HUB_OFFLINE") is None


def test_openai_compat_reasoning_models_max_completion_tokens_and_400_only_retry() -> None:
    from praisonai.computer.audio.providers import (
        _default_reasoning_effort,
        _uses_max_completion_tokens,
    )

    for m in (
        "gpt-6-luna",
        "GPT-6-Luna",
        "openai/gpt-6-luna",
        "gpt-5.4",
        "gpt-5.2",
        "gpt-5.1",
        "gpt-5",
        "gpt-5-mini",
        "o1",
        "o1-mini",
        "o3",
        "o3-mini",
        "openai/o3-mini",
        "o4-mini",
    ):
        assert _uses_max_completion_tokens(m) is True, m
    for m in ("gpt-4o", "gpt-4o-mini", "gpt-4.1", "ollama/qwen3-vl:8b"):
        assert _uses_max_completion_tokens(m) is False, m
        assert _default_reasoning_effort(m) is None, m

    for m in ("gpt-6-luna", "openai/gpt-6-luna", "gpt-5.4", "gpt-5.2", "gpt-5.1"):
        assert _default_reasoning_effort(m) == "none", m
    for m in ("gpt-5", "gpt-5-mini", "o1", "o3", "o3-mini", "o4-mini"):
        assert _default_reasoning_effort(m) in ("low", "minimal"), m

    def _make_ok_resp() -> Any:
        msg = SimpleNamespace(content=json.dumps({"verb": "stop", "done": True, "final_answer": "ok"}))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    # 1. gpt-6-luna / gpt-5.4 / gpt-5.2 / gpt-5.1 pass max_completion_tokens=2048 + reasoning_effort="none"
    #    gpt-5 / o3-mini pass max_completion_tokens=2048 + reasoning_effort="low" (or "minimal"), omit temperature
    expected_efforts = {
        "gpt-6-luna": ("none",),
        "gpt-5.4": ("none",),
        "gpt-5.2": ("none",),
        "gpt-5.1": ("none",),
        "gpt-5": ("low", "minimal"),
        "o3-mini": ("low", "minimal"),
    }
    for reasoning_model, allowed_efforts in expected_efforts.items():
        calls: List[Dict[str, Any]] = []

        class _StrictReasoningCompletions:
            def create(self, **kwargs: Any) -> Any:
                calls.append(dict(kwargs))
                if "max_tokens" in kwargs or "temperature" in kwargs:
                    err = RuntimeError("400 unsupported param")
                    err.status_code = 400  # type: ignore[attr-defined]
                    raise err
                return _make_ok_resp()

        class _FakeOpenAI:
            def __init__(self, **kw: Any) -> None:
                self.chat = SimpleNamespace(completions=_StrictReasoningCompletions())

        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAI)}):
            planner = build_vlm_action_planner(reasoning_model, api_key="sk-test", local_only=False)
            action = planner("Finish task")
            assert action is not None and action.verb == "stop"

        assert len(calls) == 1
        assert calls[0]["max_completion_tokens"] == 2048
        assert calls[0]["reasoning_effort"] in allowed_efforts
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert "max_tokens" not in calls[0]
        assert "temperature" not in calls[0]

    # 2. Classic gpt-4o keeps max_tokens=512, temperature=0.0, response_format, no reasoning_effort
    classic_calls: List[Dict[str, Any]] = []

    class _ClassicCompletions:
        def create(self, **kwargs: Any) -> Any:
            classic_calls.append(dict(kwargs))
            return _make_ok_resp()

    class _FakeOpenAIClassic:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_ClassicCompletions())

    with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAIClassic)}):
        planner = build_vlm_action_planner("gpt-4o", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(classic_calls) == 1
    assert classic_calls[0]["max_tokens"] == 512
    assert classic_calls[0]["temperature"] == 0.0
    assert classic_calls[0]["response_format"] == {"type": "json_object"}
    assert "max_completion_tokens" not in classic_calls[0]
    assert "reasoning_effort" not in classic_calls[0]

    # 3. HTTP 400 / BadRequestError retries ONCE dropping response_format while preserving token limit
    class BadRequestError(Exception):
        status_code = 400

    retry_calls: List[Dict[str, Any]] = []

    class _BadReqCompletions:
        def create(self, **kwargs: Any) -> Any:
            retry_calls.append(dict(kwargs))
            if "response_format" in kwargs:
                raise BadRequestError("json_object unsupported")
            return _make_ok_resp()

    class _FakeOpenAIBadReq:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_BadReqCompletions())

    with patch.dict(
        sys.modules,
        {"openai": SimpleNamespace(OpenAI=_FakeOpenAIBadReq, BadRequestError=BadRequestError)},
    ):
        planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(retry_calls) == 2
    assert retry_calls[0]["max_completion_tokens"] == 2048
    assert retry_calls[0]["reasoning_effort"] == "none"
    assert retry_calls[0]["response_format"] == {"type": "json_object"}
    assert retry_calls[1]["max_completion_tokens"] == 2048
    assert "response_format" not in retry_calls[1]
    assert "max_tokens" not in retry_calls[1]

    # 3b. HTTP 400 rejecting reasoning_effort retries ONCE without reasoning_effort
    effort_retry_calls: List[Dict[str, Any]] = []

    class _RejectEffortCompletions:
        def create(self, **kwargs: Any) -> Any:
            effort_retry_calls.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                raise BadRequestError("Unknown parameter: 'reasoning_effort'")
            return _make_ok_resp()

    class _FakeOpenAIRejectEffort:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_RejectEffortCompletions())

    with patch.dict(
        sys.modules,
        {
            "openai": SimpleNamespace(
                OpenAI=_FakeOpenAIRejectEffort,
                BadRequestError=BadRequestError,
            )
        },
    ):
        planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(effort_retry_calls) == 2
    assert effort_retry_calls[0]["max_completion_tokens"] == 2048
    assert effort_retry_calls[0]["reasoning_effort"] == "none"
    assert effort_retry_calls[1]["max_completion_tokens"] == 2048
    assert "reasoning_effort" not in effort_retry_calls[1]
    assert effort_retry_calls[1]["response_format"] == {"type": "json_object"}

    # 3c. Sequential 400 rejections: reasoning_effort first, then response_format -> 3rd call succeeds
    seq_order_a_calls: List[Dict[str, Any]] = []

    class _RejectEffortThenFormatCompletions:
        def create(self, **kwargs: Any) -> Any:
            seq_order_a_calls.append(dict(kwargs))
            if "reasoning_effort" in kwargs:
                raise BadRequestError("Unknown parameter: 'reasoning_effort'")
            if "response_format" in kwargs:
                raise BadRequestError("Unsupported parameter: 'response_format'")
            return _make_ok_resp()

    class _FakeOpenAIOrderA:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_RejectEffortThenFormatCompletions())

    with patch.dict(
        sys.modules,
        {"openai": SimpleNamespace(OpenAI=_FakeOpenAIOrderA, BadRequestError=BadRequestError)},
    ):
        planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(seq_order_a_calls) == 3
    assert "reasoning_effort" in seq_order_a_calls[0] and "response_format" in seq_order_a_calls[0]
    assert "reasoning_effort" not in seq_order_a_calls[1] and "response_format" in seq_order_a_calls[1]
    assert "reasoning_effort" not in seq_order_a_calls[2] and "response_format" not in seq_order_a_calls[2]
    assert seq_order_a_calls[2]["max_completion_tokens"] == 2048

    # 3d. Sequential 400 rejections: response_format first, then "reasoning effort" -> 3rd call succeeds
    seq_order_b_calls: List[Dict[str, Any]] = []

    class _RejectFormatThenEffortCompletions:
        def create(self, **kwargs: Any) -> Any:
            seq_order_b_calls.append(dict(kwargs))
            if "response_format" in kwargs:
                raise BadRequestError("json_object unsupported")
            if "reasoning_effort" in kwargs:
                raise BadRequestError("Unsupported option: reasoning effort")
            return _make_ok_resp()

    class _FakeOpenAIOrderB:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_RejectFormatThenEffortCompletions())

    with patch.dict(
        sys.modules,
        {"openai": SimpleNamespace(OpenAI=_FakeOpenAIOrderB, BadRequestError=BadRequestError)},
    ):
        planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(seq_order_b_calls) == 3
    assert "response_format" in seq_order_b_calls[0] and "reasoning_effort" in seq_order_b_calls[0]
    assert "response_format" not in seq_order_b_calls[1] and "reasoning_effort" in seq_order_b_calls[1]
    assert "response_format" not in seq_order_b_calls[2] and "reasoning_effort" not in seq_order_b_calls[2]
    assert seq_order_b_calls[2]["max_completion_tokens"] == 2048

    # 3e. Tightened matcher: generic "reasoning" word without "reasoning_effort"/"reasoning effort"
    #     must NOT prematurely drop reasoning_effort before response_format
    broad_word_calls: List[Dict[str, Any]] = []

    class _BroadReasoningWordCompletions:
        def create(self, **kwargs: Any) -> Any:
            broad_word_calls.append(dict(kwargs))
            if "response_format" in kwargs:
                raise BadRequestError("Invalid reasoning schema for response_format")
            return _make_ok_resp()

    class _FakeOpenAIBroadWord:
        def __init__(self, **kw: Any) -> None:
            self.chat = SimpleNamespace(completions=_BroadReasoningWordCompletions())

    with patch.dict(
        sys.modules,
        {"openai": SimpleNamespace(OpenAI=_FakeOpenAIBroadWord, BadRequestError=BadRequestError)},
    ):
        planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
        action = planner("Finish task")
        assert action is not None and action.verb == "stop"

    assert len(broad_word_calls) == 2
    assert "response_format" not in broad_word_calls[1]
    assert broad_word_calls[1]["reasoning_effort"] == "none"

    # 4. Non-400 errors (401, 403, 429, TimeoutError) must NEVER trigger a retry!
    for err_status, err_cls in (
        (401, RuntimeError),
        (403, RuntimeError),
        (429, RuntimeError),
        (None, TimeoutError),
    ):
        non_retry_calls: List[Dict[str, Any]] = []

        class _FailingCompletions:
            def create(self, **kwargs: Any) -> Any:
                non_retry_calls.append(dict(kwargs))
                exc = err_cls(f"error {err_status}")
                if err_status is not None:
                    exc.status_code = err_status  # type: ignore[attr-defined]
                raise exc

        class _FakeOpenAIFail:
            def __init__(self, **kw: Any) -> None:
                self.chat = SimpleNamespace(completions=_FailingCompletions())

        with patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=_FakeOpenAIFail)}):
            planner = build_vlm_action_planner("gpt-6-luna", api_key="sk-test", local_only=False)
            with pytest.raises(err_cls):
                planner("Finish task")

        assert len(non_retry_calls) == 1, f"status={err_status} must not retry"


def test_bridge_named_pipe_cleanup_and_audio_voice_wrappers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praisonai.computer.drivers.bridge import _OverlappedNamedPipe

    # Misplaced audio callback methods were removed from _OverlappedNamedPipe
    assert not hasattr(_OverlappedNamedPipe, "register_audio_callback")
    assert not hasattr(_OverlappedNamedPipe, "unregister_audio_callback")
    # Real methods remain on DesktopBridgeDriver
    assert hasattr(DesktopBridgeDriver, "register_audio_callback")
    assert hasattr(DesktopBridgeDriver, "unregister_audio_callback")

    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-wrap-") as tmpdir:
        sock_path = Path(tmpdir) / "b.sock"

        def _handler(method: str, params: Dict[str, Any], req_id: Any) -> Dict[str, Any]:
            if method == "audio_devices":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": [{"id": "mic-0", "name": "Built-in Mic", "kind": "input"}],
                }
            if method == "audio_status":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"running": True, "aec_enabled": True},
                }
            if method == "voice_status":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "ok": True,
                        "active": params.get("active", False),
                        "voice_state": params.get("voice_state", "off"),
                        "caption": params.get("caption", ""),
                    },
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}

        srv = _MiniBridgeServer(sock_path, token="t-wrap", handler=_handler)
        driver = DesktopBridgeDriver(endpoint=str(sock_path), token="t-wrap", timeout_s=2.0, framed=True)
        try:
            devices = driver.audio_devices()
            assert devices == [{"id": "mic-0", "name": "Built-in Mic", "kind": "input"}]

            status = driver.audio_status()
            assert status == {"running": True, "aec_enabled": True}

            vs = driver.voice_status(active=True, voice_state="listening", caption="Speak now")
            assert vs == {
                "ok": True,
                "active": True,
                "voice_state": "listening",
                "caption": "Speak now",
            }
            voice_rpc_params = next(p for m, p in srv.received_rpcs if m == "voice_status")
            assert voice_rpc_params["active"] is True
            assert voice_rpc_params["voice_state"] == "listening"
            assert voice_rpc_params["caption"] == "Speak now"
        finally:
            driver.close()
            srv.close()


# ---------------------------------------------------------------------------
# 6. Validator 2 Polish Fixes: VLM launch, Pre-Masked JPEG, ConfirmPill Drift, Async TTS
# ---------------------------------------------------------------------------


def test_vlm_launch_parsing_and_bridge_execute_action_app_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from praisonai.computer.audio.providers import (
        DEFAULT_VLM_SYSTEM_PROMPT,
        _parse_vlm_response_to_action,
    )

    assert '"app_name"' in DEFAULT_VLM_SYSTEM_PROMPT

    # 1. VLM responds with {"verb": "launch", "text": "Calculator"} -> populates both app_name and text
    act_from_text = _parse_vlm_response_to_action(
        json.dumps({"verb": "launch", "text": "Calculator"})
    )
    assert act_from_text is not None
    assert act_from_text.verb == "launch"
    assert act_from_text.app_name == "Calculator"
    assert act_from_text.text == "Calculator"

    # 2. VLM responds with {"verb": "launch", "app_name": "Calculator"} -> populates both app_name and text
    act_from_app = _parse_vlm_response_to_action(
        json.dumps({"verb": "launch", "app_name": "Calculator"})
    )
    assert act_from_app is not None
    assert act_from_app.verb == "launch"
    assert act_from_app.app_name == "Calculator"
    assert act_from_app.text == "Calculator"

    # 3. VLM responds with {"verb": "launch", "target": "Safari"} -> populates both app_name and text
    act_from_target = _parse_vlm_response_to_action(
        json.dumps({"verb": "launch", "target": "Safari"})
    )
    assert act_from_target is not None
    assert act_from_target.verb == "launch"
    assert act_from_target.app_name == "Safari"
    assert act_from_target.text == "Safari"

    # 4. DesktopBridgeDriver.execute_action payload omits empty app_name and falls back to text for launch
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-launch-") as tmpdir:
        sock_path = Path(tmpdir) / "b.sock"

        def _handler(method: str, params: Dict[str, Any], req_id: Any) -> Dict[str, Any]:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"success": True, "action_id": "a1", "delivered_via": "desktop_bridge"},
            }

        srv = _MiniBridgeServer(sock_path, token="t-launch", handler=_handler)
        driver = DesktopBridgeDriver(endpoint=str(sock_path), token="t-launch", timeout_s=2.0, framed=True)
        try:
            # Non-launch action with empty app_name -> app_name omitted from JSON-RPC payload
            r_click = driver.execute_action(
                ComputerAction(verb="click", point=NormPoint(100.0, 200.0), app_name="")
            )
            assert r_click.success is True

            # Launch action with empty app_name but text="Calculator" -> serialized as app_name="Calculator"
            r_launch_text = driver.execute_action(
                ComputerAction(verb="launch", app_name="", text="Calculator")
            )
            assert r_launch_text.success is True

            # Launch action with explicit app_name="Notes" -> serialized as app_name="Notes"
            r_launch_app = driver.execute_action(
                ComputerAction(verb="launch", app_name="Notes")
            )
            assert r_launch_app.success is True

            exec_rpcs = [p for m, p in srv.received_rpcs if m == "execute_action"]
            assert len(exec_rpcs) == 3
            assert "app_name" not in exec_rpcs[0]
            assert exec_rpcs[1]["app_name"] == "Calculator"
            assert exec_rpcs[2]["app_name"] == "Notes"
        finally:
            driver.close()
            srv.close()


def test_observe_screen_visual_honors_premasked_jpeg_and_fails_closed_when_unmasked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64

    geom = DisplayGeometry("disp-0", 0.0, 0.0, 100.0, 100.0, 100, 100, 1.0, True)
    secure_tree = A11yTree(
        nodes=(
            A11yNode(
                ref_id="pw-1",
                role="AXSecureTextField",
                name="Password",
                bounds=NormRect(300.0, 300.0, 400.0, 60.0),
                secure=True,
            ),
        ),
        app_name="Safari",
        bundle_id="com.apple.Safari",
        pid=1001,
    )

    # 1. Pre-masked JPEG (frame.metadata["secure_rects_masked"] is True) succeeds in observe_screen_visual
    pre_masked_frame = FrameEnvelope(
        image_bytes=b"\xff\xd8\xff\xe0pre-masked-jpeg",
        mime_type="image/jpeg",
        width=100,
        height=100,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-0",
    )
    pre_masked_frame.metadata = {  # type: ignore[attr-defined]
        "secure_rects_masked": True,
        "secure_rects_count": 1,
    }
    driver_ok = MockComputerDriver(frontmost=(1001, "Safari"))
    driver_ok.set_a11y_tree(secure_tree)
    driver_ok.capture_frame = lambda display_id=None, app_scope=None: pre_masked_frame  # type: ignore[method-assign]
    tools_ok = ComputerTools(mode="guide", driver=driver_ok)

    visual_ok = tools_ok.observe_screen_visual(include_a11y=True)
    assert visual_ok.output["paused"] is False
    assert visual_ok.output["secure_rects_masked"] == 1
    img_parts = [p for p in visual_ok.content if isinstance(p, dict) and p.get("type") == "image"]
    assert len(img_parts) == 1
    assert img_parts[0]["mime"] == "image/jpeg"

    # 2. Unmasked JPEG (secure_rects_masked=False) MUST still fail closed!
    unmasked_false = FrameEnvelope(
        image_bytes=b"\xff\xd8\xff\xe0unmasked-jpeg",
        mime_type="image/jpeg",
        width=100,
        height=100,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-0",
    )
    unmasked_false.metadata = {"secure_rects_masked": False, "secure_rects_count": 0}  # type: ignore[attr-defined]
    driver_fail1 = MockComputerDriver(frontmost=(1001, "Safari"))
    driver_fail1.set_a11y_tree(secure_tree)
    driver_fail1.capture_frame = lambda display_id=None, app_scope=None: unmasked_false  # type: ignore[method-assign]
    tools_fail1 = ComputerTools(mode="guide", driver=driver_fail1)
    visual_fail1 = tools_fail1.observe_screen_visual(include_a11y=True)
    assert visual_fail1.output["paused"] is True
    assert visual_fail1.output["reason"] == "unmaskable_secure_frame"

    # 3. JPEG with NO metadata attribute at all MUST also still fail closed!
    unmasked_absent = FrameEnvelope(
        image_bytes=b"\xff\xd8\xff\xe0no-meta-jpeg",
        mime_type="image/jpeg",
        width=100,
        height=100,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-0",
    )
    driver_fail2 = MockComputerDriver(frontmost=(1001, "Safari"))
    driver_fail2.set_a11y_tree(secure_tree)
    driver_fail2.capture_frame = lambda display_id=None, app_scope=None: unmasked_absent  # type: ignore[method-assign]
    tools_fail2 = ComputerTools(mode="guide", driver=driver_fail2)
    visual_fail2 = tools_fail2.observe_screen_visual(include_a11y=True)
    assert visual_fail2.output["paused"] is True
    assert visual_fail2.output["reason"] == "unmaskable_secure_frame"

    # 4. DesktopBridgeDriver.capture_frame populates frame.metadata["secure_rects_masked"] & count
    monkeypatch.setenv("PRAISONAI_ALLOW_NETWORK", "1")
    with tempfile.TemporaryDirectory(prefix="prai-cap-") as tmpdir:
        sock_path = Path(tmpdir) / "b.sock"

        def _handler(method: str, params: Dict[str, Any], req_id: Any) -> Dict[str, Any]:
            if method == "capture_frame":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "geometry": {
                            "display_id": "disp-0",
                            "x": 0.0,
                            "y": 0.0,
                            "width_pt": 100.0,
                            "height_pt": 100.0,
                            "width_px": 100,
                            "height_px": 100,
                            "scale_factor": 1.0,
                            "is_primary": True,
                        },
                        "image_b64": base64.b64encode(b"\xff\xd8\xff\xe0bridge-jpeg").decode("ascii"),
                        "mime_type": "image/jpeg",
                        "width": 100,
                        "height": 100,
                        "generation_id": 2,
                        "capture_ntp_ms": 12345,
                        "display_id": "disp-0",
                        "secure_rects_masked": True,
                        "secure_rects_count": 2,
                    },
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        srv = _MiniBridgeServer(sock_path, token="t-cap", handler=_handler)
        bridge_drv = DesktopBridgeDriver(endpoint=str(sock_path), token="t-cap", timeout_s=2.0, framed=True)
        try:
            captured = bridge_drv.capture_frame()
            meta = getattr(captured, "metadata", {})
            assert meta["secure_rects_masked"] is True
            assert meta["secure_rects_count"] == 2
        finally:
            bridge_drv.close()
            srv.close()


def test_confirm_pill_drift_tolerates_peripheral_noise_but_catches_real_drift() -> None:
    from praisonai.computer.safety import recheck_confirmation_drift

    geom = DisplayGeometry("disp-0", 0.0, 0.0, 200.0, 200.0, 200, 200, 1.0, True)
    w, h = 200, 200
    base = bytearray([100] * (w * h * 3))
    before = FrameEnvelope(
        image_bytes=bytes(base),
        mime_type="image/x-raw-rgb",
        width=w,
        height=h,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-0",
    )

    # 1. Peripheral noise (e.g. top-right clock tick / #cp-live-feed row, ~2% of screen)
    #    must NOT trigger false-positive pixel_drift!
    noisy = bytearray(base)
    for row in range(0, 20):
        for col in range(160, 200):
            off = (row * w + col) * 3
            noisy[off : off + 3] = b"\xff\xff\xff"
    after_noise = FrameEnvelope(
        image_bytes=bytes(noisy),
        mime_type="image/x-raw-rgb",
        width=w,
        height=h,
        generation_id=1,
        capture_ntp_ms=1100,
        geometry=geom,
        display_id="disp-0",
    )
    assert recheck_confirmation_drift(before, after_noise, "Safari", "Safari") == (True, "")
    assert (
        recheck_confirmation_drift(
            before, after_noise, "Safari", "Safari", anchor_norm=NormPoint(200.0, 500.0)
        )
        == (True, "")
    )

    # 2. A local modal popping up right over the anchor_norm target MUST still abort!
    over_target = bytearray(base)
    for row in range(80, 120):
        for col in range(80, 120):
            off = (row * w + col) * 3
            over_target[off : off + 3] = b"\x00\x00\x00"
    after_modal = FrameEnvelope(
        image_bytes=bytes(over_target),
        mime_type="image/x-raw-rgb",
        width=w,
        height=h,
        generation_id=1,
        capture_ntp_ms=1200,
        geometry=geom,
        display_id="disp-0",
    )
    ok_modal, reason_modal = recheck_confirmation_drift(
        before, after_modal, "Safari", "Safari", anchor_norm=NormPoint(500.0, 500.0)
    )
    assert ok_modal is False and "pixel_drift" in reason_modal

    # 3. Full-screen switch (>50% changed) without anchor MUST still abort!
    switched = bytearray([20] * (w * h * 3))
    after_switch = FrameEnvelope(
        image_bytes=bytes(switched),
        mime_type="image/x-raw-rgb",
        width=w,
        height=h,
        generation_id=1,
        capture_ntp_ms=1300,
        geometry=geom,
        display_id="disp-0",
    )
    ok_sw, reason_sw = recheck_confirmation_drift(before, after_switch, "Safari", "Safari")
    assert ok_sw is False and "pixel_drift" in reason_sw

    # 4. Encoded JPEG fallback when Pillow is unavailable must FAIL CLOSED whenever
    #    the encoded bytes differ (even with identical or small size delta), while
    #    still passing when the encoded bytes are identical.
    real_import = builtins.__import__

    def _no_pil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    jpeg_a = b"\xff\xd8\xff\xe0" + (b"A" * 1000)
    jpeg_minor = b"\xff\xd8\xff\xe0" + (b"A" * 990) + (b"B" * 20)  # ~1% size delta
    jpeg_major = b"\xff\xd8\xff\xe0" + (b"C" * 300)  # ~70% size delta
    with patch("builtins.__import__", side_effect=_no_pil):
        assert recheck_confirmation_drift(jpeg_a, jpeg_a, "Safari", "Safari") == (True, "")
        assert recheck_confirmation_drift(jpeg_a, jpeg_minor, "Safari", "Safari") == (
            False,
            "frame_content_changed",
        )
        assert recheck_confirmation_drift(jpeg_a, jpeg_major, "Safari", "Safari") == (
            False,
            "frame_content_changed",
        )


def test_duplex_speak_offloads_sync_tts_and_play_when_async_dispatch_enabled() -> None:
    async def _run() -> None:
        tts_threads: List[int] = []
        play_threads: List[int] = []
        main_tid = threading.get_ident()

        tts_entered = threading.Event()
        tts_release = threading.Event()
        play_entered = threading.Event()
        play_release = threading.Event()
        loop_ran_during_tts = False
        loop_ran_during_play = False

        def _blocking_sync_tts(sentence: str) -> bytes:
            tts_threads.append(threading.get_ident())
            tts_entered.set()
            assert tts_release.wait(timeout=2.0), "Event loop was blocked during sync tts_fn"
            return b"\x01\x00" * 160

        def _blocking_sync_play(pcm: bytes, sr: int) -> None:
            play_threads.append(threading.get_ident())
            play_entered.set()
            assert play_release.wait(timeout=2.0), "Event loop was blocked during sync play_fn"

        async def _concurrent_loop_task() -> None:
            nonlocal loop_ran_during_tts, loop_ran_during_play
            while not tts_entered.is_set():
                await asyncio.sleep(0.001)
            loop_ran_during_tts = True
            tts_release.set()

            while not play_entered.is_set():
                await asyncio.sleep(0.001)
            loop_ran_during_play = True
            play_release.set()

        session = LocalDuplexSession(
            DuplexConfig(async_dispatch=True),
            tts_fn=_blocking_sync_tts,
            play_fn=_blocking_sync_play,
        )
        helper_task = asyncio.create_task(_concurrent_loop_task())
        try:
            delivered = await asyncio.wait_for(session.speak("Hello world."), timeout=3.0)
            assert delivered == ["Hello world."]
        finally:
            tts_release.set()
            play_release.set()
            await helper_task

        # Sync tts_fn & play_fn must have run off the event-loop thread so concurrent tasks ran freely
        assert tts_threads and tts_threads[0] != main_tid
        assert play_threads and play_threads[0] != main_tid
        assert loop_ran_during_tts is True
        assert loop_ran_during_play is True

    asyncio.run(_run())


def test_computer_tools_local_only_blocks_remote_ollama_host_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Greptile P1 #5: remote OLLAMA_HOST must be rejected when local_only=True and base_url=None."""
    from praisonai.computer.tools import ComputerTools

    monkeypatch.setenv("OLLAMA_HOST", "http://10.0.0.5:11434")
    with pytest.raises(PermissionError, match="local_only_blocked"):
        ComputerTools(
            mode="dry_run",
            model="qwen3-vl:8b",
            base_url=None,
            local_only=True,
        )

    # Loopback OLLAMA_HOST is allowed in local_only mode
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    tools = ComputerTools(
        mode="dry_run",
        model="qwen3-vl:8b",
        base_url=None,
        local_only=True,
    )
    try:
        assert tools.ollama_client is not None
        assert tools.ollama_client.base_url == "http://127.0.0.1:11434"
    finally:
        tools.stop_computer_session()


def test_send_tts_pcm24k_paces_long_audio_and_honors_cancel_event() -> None:
    """Greptile P1 #8: send_tts_pcm24k bursts initial 75-chunk pre-buffer, paces >1.5s audio,
    and aborts immediately when cancel_event is set.
    """
    driver = DesktopBridgeDriver.__new__(DesktopBridgeDriver)
    sent_frames: List[MediaFrame] = []
    events: List[str] = []

    def _capture_frame(frame: MediaFrame) -> None:
        sent_frames.append(frame)
        events.append("send")

    driver.send_media_frame = _capture_frame  # type: ignore[method-assign]

    long_pcm = b"\x11\x22" * (480 * 320)  # 320 chunks * 960 bytes = 6.4s @ 24kHz mono

    sleep_calls: List[float] = []

    def _fake_sleep(dt: float) -> None:
        sleep_calls.append(dt)
        events.append("sleep")

    with patch("praisonai.computer.drivers.bridge.time.sleep", side_effect=_fake_sleep):
        sent = driver.send_tts_pcm24k(long_pcm, generation=42, pace=True)

    assert sent == 320
    assert len(sent_frames) == 320
    assert all(f.kind == MediaFrameKind.PCM24K_OUT and f.seq == 42 for f in sent_frames)
    assert len(sleep_calls) == 320 - 75
    assert all(pytest.approx(0.018) == dt for dt in sleep_calls)
    # First 75 chunks (1.5s pre-buffer) must be transmitted before the first sleep
    assert events[:75] == ["send"] * 75
    assert events[75] == "sleep"
    assert events[76] == "send"

    # pace=False and short payloads (<= 75 chunks) must not sleep
    sleep_calls.clear()
    sent_frames.clear()
    with patch("praisonai.computer.drivers.bridge.time.sleep", side_effect=_fake_sleep):
        assert driver.send_tts_pcm24k(long_pcm, generation=1, pace=False) == 320
        assert driver.send_tts_pcm24k(b"\x01\x00" * (480 * 75), generation=2, pace=True) == 75
    assert sleep_calls == []

    # Real cancel_event must cut off long paced streaming immediately on barge-in
    cancel_ev = threading.Event()
    barge_frames: List[MediaFrame] = []
    prebuffer_reached = threading.Event()

    def _capture_with_signal(frame: MediaFrame) -> None:
        barge_frames.append(frame)
        if len(barge_frames) == 77:
            prebuffer_reached.set()

    driver.send_media_frame = _capture_with_signal  # type: ignore[method-assign]
    result_box: List[int] = []

    def _worker() -> None:
        result_box.append(
            driver.send_tts_pcm24k(long_pcm, generation=9, pace=True, cancel_event=cancel_ev)
        )

    t0 = time.monotonic()
    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    assert prebuffer_reached.wait(timeout=1.0), "Pre-buffer chunks were not sent promptly"
    cancel_start = time.monotonic()
    cancel_ev.set()
    th.join(timeout=1.0)
    cancel_elapsed = time.monotonic() - cancel_start
    total_elapsed = time.monotonic() - t0

    assert not th.is_alive()
    assert result_box and 77 <= result_box[0] < 100
    assert cancel_elapsed < 0.05
    assert total_elapsed < 1.0


def test_recheck_confirmation_drift_fails_closed_without_pillow_for_same_size_jpeg() -> None:
    """Greptile P1 #9: without Pillow, differing JPEG/PNG payloads of identical or similar
    size must fail closed with 'frame_content_changed'.
    """
    from praisonai.computer.safety import recheck_confirmation_drift

    geom = DisplayGeometry("disp-0", 0.0, 0.0, 200.0, 200.0, 200, 200, 1.0, True)
    jpeg_before_bytes = b"\xff\xd8\xff\xe0" + (b"X" * 1000)
    jpeg_after_same_size = b"\xff\xd8\xff\xe0" + (b"Y" * 1000)
    jpeg_after_similar_size = b"\xff\xd8\xff\xe0" + (b"Y" * 1005)
    png_before_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x01" * 500)
    png_after_same_size = b"\x89PNG\r\n\x1a\n" + (b"\x02" * 500)

    before_env = FrameEnvelope(
        image_bytes=jpeg_before_bytes,
        mime_type="image/jpeg",
        width=200,
        height=200,
        generation_id=1,
        capture_ntp_ms=1000,
        geometry=geom,
        display_id="disp-0",
    )
    after_env_same_size = FrameEnvelope(
        image_bytes=jpeg_after_same_size,
        mime_type="image/jpeg",
        width=200,
        height=200,
        generation_id=1,
        capture_ntp_ms=1100,
        geometry=geom,
        display_id="disp-0",
    )
    after_env_similar_size = FrameEnvelope(
        image_bytes=jpeg_after_similar_size,
        mime_type="image/jpeg",
        width=200,
        height=200,
        generation_id=1,
        capture_ntp_ms=1200,
        geometry=geom,
        display_id="disp-0",
    )

    real_import = builtins.__import__

    def _no_pil(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("No module named 'PIL'")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_no_pil):
        # Identical encoded bytes still pass without Pillow
        assert recheck_confirmation_drift(before_env, before_env, "Safari", "Safari") == (
            True,
            "",
        )
        # Different JPEG bytes of identical size MUST fail closed
        assert recheck_confirmation_drift(
            before_env, after_env_same_size, "Safari", "Safari"
        ) == (False, "frame_content_changed")
        # Different JPEG bytes of similar size (<25% delta) MUST also fail closed
        assert recheck_confirmation_drift(
            before_env, after_env_similar_size, "Safari", "Safari"
        ) == (False, "frame_content_changed")
        # Different PNG bytes of identical size MUST fail closed
        assert recheck_confirmation_drift(
            png_before_bytes, png_after_same_size, "Safari", "Safari"
        ) == (False, "frame_content_changed")


def test_partial_secure_scan_and_uncovered_rects_fail_closed() -> None:
    """Partial/truncated native scans or discovered secure rects exceeding/outside masked set must fail closed."""
    from praisonai.computer.drivers import MockComputerDriver
    from praisonai.computer.tools import ComputerTools
    from praisonaiagents.computer.protocols import (
        A11yNode,
        A11yTree,
        DisplayGeometry,
        FrameEnvelope,
        NormRect,
    )

    geom = DisplayGeometry(
        display_id="disp-0",
        x=0.0,
        y=0.0,
        width_pt=100.0,
        height_pt=100.0,
        width_px=100,
        height_px=100,
        scale_factor=1.0,
        is_primary=True,
    )

    def _jpeg(meta: Dict[str, Any]) -> FrameEnvelope:
        env = FrameEnvelope(
            image_bytes=b"\xff\xd8\xff\xe0jpeg-bytes",
            mime_type="image/jpeg",
            width=100,
            height=100,
            generation_id=1,
            capture_ntp_ms=1000,
            geometry=geom,
            display_id="disp-0",
        )
        env.metadata = meta  # type: ignore[attr-defined]
        return env

    rect_a = NormRect(x=100.0, y=100.0, width=200.0, height=40.0)
    rect_b = NormRect(x=100.0, y=500.0, width=200.0, height=40.0)

    two_secure_tree = A11yTree(
        nodes=(
            A11yNode(ref_id="pw1", role="AXSecureTextField", name="Password", bounds=rect_a, secure=True),
            A11yNode(ref_id="pw2", role="AXSecureTextField", name="PIN", bounds=rect_b, secure=True),
        ),
        app_name="Safari",
        bundle_id="com.apple.Safari",
        pid=1001,
    )
    one_secure_tree = A11yTree(
        nodes=(
            A11yNode(ref_id="pw1", role="AXSecureTextField", name="Password", bounds=rect_a, secure=True),
        ),
        app_name="Safari",
        bundle_id="com.apple.Safari",
        pid=1001,
    )
    empty_truncated_tree = A11yTree(
        nodes=(),
        app_name="Safari",
        bundle_id="com.apple.Safari",
        pid=1001,
        truncated=True,
    )

    # 1. Native scan masked 1 secure field, but Python's tree discovered 2 -> MUST fail closed
    drv1 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv1.set_a11y_tree(two_secure_tree)
    drv1.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {
            "secure_rects_masked": True,
            "secure_rects_count": 1,
            "secure_rects_truncated": False,
            "masked_secure_rects": [{"x": 100.0, "y": 100.0, "width": 200.0, "height": 40.0}],
        }
    )
    res1 = ComputerTools(mode="guide", driver=drv1).observe_screen_visual(include_a11y=True)
    assert res1.output["paused"] is True
    assert res1.output["reason"] == "unmaskable_secure_frame"

    # 2. Native scan masked 1 rect at rect_b, but Python discovered rect_a -> MUST fail closed
    drv2 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv2.set_a11y_tree(one_secure_tree)
    drv2.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {
            "secure_rects_masked": True,
            "secure_rects_count": 1,
            "secure_rects_truncated": False,
            "masked_secure_rects": [{"x": 100.0, "y": 500.0, "width": 200.0, "height": 40.0}],
        }
    )
    res2 = ComputerTools(mode="guide", driver=drv2).observe_screen_visual(include_a11y=True)
    assert res2.output["paused"] is True
    assert res2.output["reason"] == "unmaskable_secure_frame"

    # 3. Native scan truncated=True even when tree has 0 secure rects -> MUST fail closed
    drv3 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv3.set_a11y_tree(A11yTree(nodes=(), app_name="Safari", bundle_id="com.apple.Safari", pid=1001))
    drv3.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {
            "secure_rects_masked": False,
            "secure_rects_count": 0,
            "secure_rects_truncated": True,
        }
    )
    res3 = ComputerTools(mode="guide", driver=drv3).observe_screen_visual(include_a11y=True)
    assert res3.output["paused"] is True
    assert res3.output["reason"] == "unmaskable_secure_frame"

    # 4. Python tree truncated=True without complete native pre-masking -> MUST fail closed
    drv4 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv4.set_a11y_tree(empty_truncated_tree)
    drv4.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {"secure_rects_masked": False, "secure_rects_count": 0}
    )
    res4 = ComputerTools(mode="guide", driver=drv4).observe_screen_visual(include_a11y=True)
    assert res4.output["paused"] is True
    assert res4.output["reason"] == "unmaskable_secure_frame"

    # 5. Native complete scan covering every discovered rect -> allowed
    drv5 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv5.set_a11y_tree(one_secure_tree)
    drv5.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {
            "secure_rects_masked": True,
            "secure_rects_count": 1,
            "secure_rects_truncated": False,
            "masked_secure_rects": [{"x": 100.0, "y": 100.0, "width": 200.0, "height": 40.0}],
        }
    )
    res5 = ComputerTools(mode="guide", driver=drv5).observe_screen_visual(include_a11y=True)
    assert res5.output["paused"] is False
    assert res5.output["secure_rects_masked"] == 1

    # 6. Secondary-display capture forwards display_id into snapshot_a11y so rects share coordinates
    seen_display_ids: List[Optional[str]] = []
    drv6 = MockComputerDriver(frontmost=(1001, "Safari"))
    drv6.capture_frame = lambda display_id=None, app_scope=None: _jpeg(  # type: ignore[method-assign]
        {
            "secure_rects_masked": True,
            "secure_rects_count": 1,
            "secure_rects_truncated": False,
            "masked_secure_rects": [{"x": 100.0, "y": 100.0, "width": 200.0, "height": 40.0}],
        }
    )

    def _snap_with_display(pid=None, redact_secrets=True, display_id=None):
        seen_display_ids.append(display_id)
        return one_secure_tree

    drv6.snapshot_a11y = _snap_with_display  # type: ignore[method-assign]
    res6 = ComputerTools(mode="guide", driver=drv6).observe_screen_visual(
        display_id="display-2", include_a11y=True
    )
    assert res6.output["paused"] is False
    assert seen_display_ids == ["display-2"]



