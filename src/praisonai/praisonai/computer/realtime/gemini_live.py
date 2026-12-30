"""Gemini Live BidiGenerateContent realtime session implementing RealtimeSessionProtocol."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple

from praisonaiagents.computer.protocols import ComputerDriverProtocol, RealtimeEvent

from ..audio.resampler import PCM16Resampler

logger = logging.getLogger(__name__)

RESUMPTION_HANDLE_TTL_S: float = 7200.0
MALFORMED_CALL_LIMIT: int = 3


@dataclass
class GeminiLiveConfig:
    """Configuration for :class:`GeminiLiveSession`."""

    model: str = "models/gemini-2.5-flash-native-audio-preview-09-2025"
    api_key: Optional[str] = None
    endpoint: str = (
        "wss://generativelanguage.googleapis.com/ws/"
        "google.ai.generativelanguage.v1beta.BidiGenerateContent"
    )
    system_instruction: str = ""
    tools: Tuple[Dict[str, Any], ...] = ()
    max_fps: float = 1.0
    tool_queue_max_size: int = 64
    resumption_handle_ttl_s: float = RESUMPTION_HANDLE_TTL_S
    target_audio_rate: int = 16000
    output_audio_rate: int = 24000


class _AiohttpWSAdapter:
    """Thin adapter exposing ``send``/``recv``/``close`` over an ``aiohttp`` WebSocket."""

    def __init__(self, session: Any, ws: Any, ws_msg_type: Any) -> None:
        self._session = session
        self._ws = ws
        self._WSMsgType = ws_msg_type

    async def send(self, data: Any) -> None:
        if isinstance(data, (bytes, bytearray)):
            await self._ws.send_bytes(bytes(data))
        else:
            await self._ws.send_str(str(data))

    async def recv(self) -> Any:
        msg = await self._ws.receive()
        if msg.type in (self._WSMsgType.TEXT, self._WSMsgType.BINARY):
            return msg.data
        if msg.type in (self._WSMsgType.CLOSE, self._WSMsgType.CLOSING, self._WSMsgType.CLOSED):
            return None
        if msg.type == self._WSMsgType.ERROR:
            raise ConnectionError(f"aiohttp WebSocket error: {self._ws.exception()}")
        return None

    async def close(self) -> None:
        try:
            await self._ws.close()
        finally:
            await self._session.close()


class GeminiLiveSession:
    """Gemini Live multimodal realtime session implementing ``RealtimeSessionProtocol``.

    Key invariants:
    - ``BidiGenerateContent`` setup always includes mandatory
      ``contextWindowCompression: {"slidingWindow": {}}`` and
      ``sessionResumption``.
    - Resumption handles expire after ``RESUMPTION_HANDLE_TTL_S`` (7200 s) and
      reset immediately on invalid-handle errors.
    - Proactive reconnect on ``goAway`` server frames.
    - Video sends clamped to ``max_fps=1.0`` with at most 1 JPEG encode/send in
      flight (dropped immediately on ``interrupted``), plus optional ``FrameGate``.
    - Automatic PCM16 resampling (e.g. 48 kHz -> 16 kHz) via integer-tick resampler,
      plus optional ``EchoGate`` recording server playback and gating uplink audio.
    - Atomic ``functionCalls`` batch validation (rejects empty/duplicate IDs or
      non-mapping args before enqueueing any call; trips ``MALFORMED_CALL_LIMIT = 3``).
    - ``toolCallCancellation`` purges matching IDs from ``_tool_queue`` and emits
      ``RealtimeEvent(kind="tool_cancelled")``.
    - Stale ``turnComplete`` suppressed after ``_interrupted = True``.
    - Bounded serial tool-call queue (``max_size=64``) that pauses and calls
      ``driver.release_all_modifiers()`` on disconnect.
    """

    RESUMPTION_HANDLE_TTL_S = RESUMPTION_HANDLE_TTL_S
    MALFORMED_CALL_LIMIT = MALFORMED_CALL_LIMIT

    def __init__(
        self,
        config: Optional[GeminiLiveConfig] = None,
        *,
        transport: Optional[Any] = None,
        driver: Optional[ComputerDriverProtocol] = None,
        echo_gate: Optional[Any] = None,
        frame_gate: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or GeminiLiveConfig()
        self._transport = transport
        self._owns_transport: bool = False
        self._reader_task: Optional[asyncio.Task[Any]] = None
        self._driver = driver
        self._echo_gate = echo_gate
        self._frame_gate = frame_gate
        self._clock = clock
        self._callbacks: List[Callable[[Any], Any]] = []
        self._resamplers: Dict[int, PCM16Resampler] = {}

        self.state: str = "disconnected"
        self.resumption_handle: Optional[str] = None
        self.resumption_handle_ts: Optional[float] = None
        self.needs_reconnect: bool = False
        self.reconnect_count: int = 0

        self._last_image_sent_at: Optional[float] = None
        self._last_image_digest: Optional[str] = None
        self._video_in_flight: bool = False
        self._video_task: Optional[asyncio.Task[Any]] = None
        self.dropped_frames_fps: int = 0
        self.dropped_frames_in_flight: int = 0
        self.dropped_frames_interrupted: int = 0
        self.dropped_frames_static: int = 0
        self.dropped_audio_echo: int = 0

        self._interrupted: bool = False
        self._consecutive_malformed_calls: int = 0
        self.malformed_call_count: int = 0
        self.cancelled_tool_call_ids: List[str] = []

        self._tool_queue: Deque[Dict[str, Any]] = deque(maxlen=self.config.tool_queue_max_size)
        self.tool_queue_paused: bool = False
        self.sent_envelopes: List[Dict[str, Any]] = []

    def _valid_resumption_handle(self) -> Optional[str]:
        if not self.resumption_handle or self.resumption_handle_ts is None:
            return None
        age = self._clock() - self.resumption_handle_ts
        if age > self.config.resumption_handle_ttl_s:
            logger.info("Gemini Live resumption handle expired (age=%.1fs); resetting", age)
            self.resumption_handle = None
            self.resumption_handle_ts = None
            return None
        return self.resumption_handle

    def invalidate_resumption_handle(self) -> None:
        """Reset an invalid/rejected resumption handle so next connect starts fresh."""
        self.resumption_handle = None
        self.resumption_handle_ts = None

    def build_setup_envelope(self) -> Dict[str, Any]:
        """Build the mandatory ``BidiGenerateContent`` setup envelope."""
        handle = self._valid_resumption_handle()
        resumption: Dict[str, Any] = {"handle": handle} if handle else {}
        setup: Dict[str, Any] = {
            "model": self.config.model,
            "contextWindowCompression": {"slidingWindow": {}},
            "sessionResumption": resumption,
        }
        if self.config.system_instruction:
            setup["systemInstruction"] = {
                "parts": [{"text": self.config.system_instruction}]
            }
        if self.config.tools:
            setup["tools"] = list(self.config.tools)
        return {"setup": setup}

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        self.sent_envelopes.append(payload)
        if self._transport is None:
            return
        send_fn = getattr(self._transport, "send", None)
        if callable(send_fn):
            res = send_fn(json.dumps(payload))
            if asyncio.iscoroutine(res):
                await res

    def _emit_event(self, event: RealtimeEvent) -> None:
        for cb in list(self._callbacks):
            try:
                cb(event)
            except Exception as exc:
                logger.warning("GeminiLiveSession event callback failed: %s", exc)

    def _safe_release_modifiers(self) -> None:
        if self._driver is not None:
            try:
                self._driver.release_all_modifiers()
            except Exception as exc:
                logger.warning("Failed to release modifiers on disconnect: %s", exc)

    async def _open_websocket(self) -> Any:
        """Connect with the key in a header, as Google's own client does.

        An error of the libraries can hold the address and the request headers,
        so a failure is raised as a new one, without the original attached.
        """
        api_key = self.config.api_key or os.environ.get("GEMINI_API_KEY") or ""
        url, headers = self.config.endpoint, ({"x-goog-api-key": api_key} if api_key else {})
        problem, status = "", None
        try:
            websockets = self._websockets()
            if websockets is not None:
                # websockets 14 renamed the argument.
                major = int(str(getattr(websockets, "__version__", "14")).split(".")[0])
                name = "additional_headers" if major >= 14 else "extra_headers"
                # Its debug log prints the headers of the request.
                quiet = logging.getLogger(f"{__name__}.websockets")
                quiet.setLevel(logging.INFO)
                self._transport = await websockets.connect(url, logger=quiet, **{name: headers})
            else:
                import aiohttp

                session = aiohttp.ClientSession()
                try:
                    ws = await session.ws_connect(url, headers=headers)
                except BaseException:
                    await session.close()
                    raise
                self._transport = _AiohttpWSAdapter(session, ws, aiohttp.WSMsgType)
        except (ImportError, asyncio.CancelledError):
            self.state = "disconnected"
            raise
        except Exception as exc:
            self.state = "disconnected"
            status = getattr(getattr(exc, "response", None), "status_code", None)
            status = status or getattr(exc, "status_code", None) or getattr(exc, "status", None)
            problem = f"HTTP {status}" if status else type(exc).__name__
        if problem:
            # Google answers a wrong key with 400, 401 or 403.
            hint = " Check the api_key setting or GEMINI_API_KEY." if status in (400, 401, 403) else ""
            raise ConnectionError(f"Gemini Live did not accept the connection ({problem}).{hint}")
        self._owns_transport = True
        return self._transport

    @staticmethod
    def _websockets() -> Any:
        """The ``websockets`` package, or ``None`` when only ``aiohttp`` is installed."""
        try:
            import websockets  # type: ignore

            return websockets
        except ImportError:
            pass
        try:
            import aiohttp  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "websockets or aiohttp is required for live Gemini connections. "
                "Install with: pip install websockets"
            ) from exc
        return None

    async def _close_transport(self) -> None:
        if self._transport is not None:
            close_fn = getattr(self._transport, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    logger.debug("Ignoring GeminiLiveSession transport close error: %s", exc)
            if self._owns_transport:
                self._transport = None
                self._owns_transport = False

    def _transport_supports_receive(self) -> bool:
        if self._transport is None:
            return False
        return callable(getattr(self._transport, "recv", None)) or callable(
            getattr(self._transport, "__aiter__", None)
        )

    @staticmethod
    def _decode_incoming_message(raw: Any) -> Optional[Mapping[str, Any]]:
        if raw is None:
            return None
        if isinstance(raw, Mapping):
            return raw
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", errors="replace")
        if isinstance(raw, str):
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, Mapping) else None
        return None

    async def _reader_loop(self, transport: Any) -> None:
        my_task = asyncio.current_task()
        recv_fn = getattr(transport, "recv", None)
        use_recv = callable(recv_fn)
        clean_eof = False
        try:
            if use_recv:
                while (
                    self._reader_task is my_task
                    and self._transport is transport
                    and self.state == "connected"
                ):
                    raw = recv_fn()
                    if asyncio.iscoroutine(raw) or hasattr(raw, "__await__"):
                        raw = await raw
                    if raw is None:
                        clean_eof = True
                        break
                    if self._reader_task is not my_task or self.state != "connected":
                        break
                    try:
                        msg = self._decode_incoming_message(raw)
                    except json.JSONDecodeError as exc:
                        logger.warning("GeminiLiveSession received invalid JSON: %s", exc)
                        self._emit_event(
                            RealtimeEvent(
                                kind="error",
                                text=f"invalid_json:{exc}",
                                raw={"raw": str(raw)[:256]},
                            )
                        )
                        continue
                    if msg is not None:
                        await self.handle_server_message(msg)
            else:
                async for raw in transport:
                    if (
                        self._reader_task is not my_task
                        or self._transport is not transport
                        or self.state != "connected"
                    ):
                        break
                    if raw is None:
                        continue
                    try:
                        msg = self._decode_incoming_message(raw)
                    except json.JSONDecodeError as exc:
                        logger.warning("GeminiLiveSession received invalid JSON: %s", exc)
                        self._emit_event(
                            RealtimeEvent(
                                kind="error",
                                text=f"invalid_json:{exc}",
                                raw={"raw": str(raw)[:256]},
                            )
                        )
                        continue
                    if msg is not None:
                        await self.handle_server_message(msg)
                else:
                    clean_eof = True
        except asyncio.CancelledError:
            raise
        except (StopAsyncIteration, EOFError):
            clean_eof = True
        except Exception as exc:
            if type(exc).__name__ == "ConnectionClosedOK":
                clean_eof = True
            elif self._reader_task is my_task and self._transport is transport and self.state == "connected":
                logger.warning("GeminiLiveSession reader closed unexpectedly: %s", exc)
                self.state = "disconnected"
                self.tool_queue_paused = True
                self._cancel_in_flight_video()
                self._transport = None
                self._owns_transport = False
                self._reader_task = None
                self._safe_release_modifiers()
                self._emit_event(
                    RealtimeEvent(
                        kind="error",
                        text=f"transport_closed:{exc}",
                        raw={"error": str(exc), "exc_type": type(exc).__name__},
                    )
                )
        finally:
            is_active_owner = (
                self._reader_task is my_task
                and self._transport is transport
                and self.state == "connected"
            )
            if self._reader_task is my_task:
                self._reader_task = None
            if clean_eof and is_active_owner:
                self.state = "disconnected"
                self.tool_queue_paused = True
                self._cancel_in_flight_video()
                self._transport = None
                self._owns_transport = False
                self._safe_release_modifiers()
                self._emit_event(
                    RealtimeEvent(
                        kind="disconnected",
                        text="eof",
                        raw={"type": "disconnected", "reason": "eof"},
                    )
                )

    def _start_reader_task(self) -> Optional[asyncio.Task[Any]]:
        if not self._transport_supports_receive():
            return None
        if self._reader_task is not None and not self._reader_task.done():
            return self._reader_task
        transport = self._transport
        self._reader_task = asyncio.create_task(
            self._reader_loop(transport),
            name="gemini-live-reader",
        )
        return self._reader_task

    async def _stop_reader_task(self) -> None:
        task = self._reader_task
        self._reader_task = None
        if task is None or task.done():
            return
        if task is asyncio.current_task():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def connect(self) -> None:
        """Open the Gemini Live WebSocket connection and send the setup envelope."""
        self.state = "connecting"
        if self._transport is None:
            await self._open_websocket()

        await self._send_json(self.build_setup_envelope())
        self.state = "connected"
        self.needs_reconnect = False
        self.tool_queue_paused = False
        self._interrupted = False
        self._start_reader_task()

    async def disconnect(self) -> None:
        """Close the session, pause the tool queue, and release held OS modifiers."""
        self.state = "disconnecting"
        await self._stop_reader_task()
        self.tool_queue_paused = True
        self._cancel_in_flight_video()
        self._safe_release_modifiers()
        await self._close_transport()
        self.state = "disconnected"

    async def reconnect(self) -> None:
        """Gracefully reconnect using a valid resumption handle when available."""
        self.state = "reconnecting"
        await self._stop_reader_task()
        self.tool_queue_paused = True
        self._cancel_in_flight_video()
        self._safe_release_modifiers()
        if self._owns_transport:
            await self._close_transport()
        if self._transport is None:
            await self._open_websocket()
        self.reconnect_count += 1
        await self._send_json(self.build_setup_envelope())
        self.state = "connected"
        self.needs_reconnect = False
        self.tool_queue_paused = False
        self._interrupted = False
        self._start_reader_task()

    def _cancel_in_flight_video(self) -> None:
        if self._video_in_flight:
            self.dropped_frames_interrupted += 1
        self._video_in_flight = False
        if self._video_task is not None and not self._video_task.done():
            self._video_task.cancel()
        self._video_task = None

    def _frame_gate_allows(
        self,
        image_bytes: bytes,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pixel_format: str = "rgb",
        raw_frame: Any = None,
        now: float,
    ) -> bool:
        if self._frame_gate is None:
            return True
        if raw_frame is not None:
            dec = self._frame_gate.evaluate(
                raw_frame,
                width=width,
                height=height,
                pixel_format=pixel_format,
                timestamp=now,
            )
            return bool(dec.emit)
        if width is not None and height is not None:
            dec = self._frame_gate.evaluate(
                image_bytes,
                width=width,
                height=height,
                pixel_format=pixel_format,
                timestamp=now,
            )
            return bool(dec.emit)
        # Encoded bytes without raw dimensions: allow custom duck-typed gates or fall back to digest.
        try:
            dec = self._frame_gate.evaluate(image_bytes, timestamp=now)
            return bool(dec.emit)
        except (TypeError, ValueError):
            digest = hashlib.sha256(image_bytes).hexdigest()
            heartbeat_s = float(getattr(self._frame_gate, "heartbeat_s", 0.0) or 0.0)
            heartbeat_due = (
                heartbeat_s > 0.0
                and self._last_image_sent_at is not None
                and (now - self._last_image_sent_at) >= heartbeat_s
            )
            if self._last_image_digest is not None and digest == self._last_image_digest and not heartbeat_due:
                return False
            self._last_image_digest = digest
            return True

    async def send_text(self, text: str) -> None:
        """Send a user text turn into the active Gemini Live session."""
        self._interrupted = False
        await self._send_json(
            {
                "clientContent": {
                    "turns": [{"role": "user", "parts": [{"text": text}]}],
                    "turnComplete": True,
                }
            }
        )

    async def send_audio(self, pcm_bytes: bytes, sample_rate: int = 16000) -> None:
        """Gate via optional ``EchoGate``, resample PCM16 audio to 16 kHz, and stream."""
        if self._echo_gate is not None:
            decision = self._echo_gate.evaluate(pcm_bytes)
            if not decision.allow:
                self.dropped_audio_echo += 1
                return

        target = self.config.target_audio_rate
        if sample_rate != target:
            resampler = self._resamplers.get(sample_rate)
            if resampler is None:
                resampler = PCM16Resampler(sample_rate, target)
                self._resamplers[sample_rate] = resampler
            payload_bytes = resampler.process(pcm_bytes)
        else:
            payload_bytes = pcm_bytes

        if not payload_bytes:
            return
        await self._send_json(
            {
                "realtimeInput": {
                    "mediaChunks": [
                        {
                            "mimeType": f"audio/pcm;rate={target}",
                            "data": base64.b64encode(payload_bytes).decode("ascii"),
                        }
                    ]
                }
            }
        )

    async def send_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        pixel_format: str = "rgb",
        raw_frame: Any = None,
    ) -> None:
        """Send a JPEG frame clamped to ``max_fps`` with optional ``FrameGate`` & max 1 in flight."""
        now = self._clock()
        min_interval = 1.0 / max(self.config.max_fps, 1e-6)
        if self._last_image_sent_at is not None and (now - self._last_image_sent_at) < min_interval:
            self.dropped_frames_fps += 1
            return

        if not self._frame_gate_allows(
            image_bytes,
            width=width,
            height=height,
            pixel_format=pixel_format,
            raw_frame=raw_frame,
            now=now,
        ):
            self.dropped_frames_static += 1
            return

        if self._video_in_flight:
            self.dropped_frames_in_flight += 1
            return

        self._video_in_flight = True
        try:
            encoded = base64.b64encode(image_bytes).decode("ascii")
            # Re-check in case an interrupt cleared _video_in_flight before send.
            if not self._video_in_flight:
                return
            await self._send_json(
                {
                    "realtimeInput": {
                        "mediaChunks": [
                            {
                                "mimeType": mime_type,
                                "data": encoded,
                            }
                        ]
                    }
                }
            )
            self._last_image_sent_at = now
        finally:
            self._video_in_flight = False

    async def send_tool_result(self, tool_call_id: str, output: Any) -> None:
        """Send a tool response matching ``tool_call_id``."""
        response_obj = output if isinstance(output, Mapping) else {"result": output}
        await self._send_json(
            {
                "toolResponse": {
                    "functionResponses": [
                        {
                            "id": tool_call_id,
                            "response": dict(response_obj),
                        }
                    ]
                }
            }
        )

    async def cancel_response(self) -> None:
        """Interrupt any in-flight model turn / video encode immediately."""
        self._interrupted = True
        self._cancel_in_flight_video()
        if self._echo_gate is not None:
            self._echo_gate.interrupted()
        await self._send_json({"clientContent": {"turnComplete": False}})

    def on_event(self, callback: Callable[[Any], Any]) -> None:
        """Register a listener for incoming :class:`RealtimeEvent`s."""
        self._callbacks.append(callback)

    def enqueue_tool_call(self, call: Mapping[str, Any]) -> bool:
        """Append a tool call to the bounded serial queue (max_size=64)."""
        if len(self._tool_queue) >= self.config.tool_queue_max_size:
            logger.warning("Gemini Live tool queue full (%d); dropping tool call", self.config.tool_queue_max_size)
            return False
        self._tool_queue.append(dict(call))
        return True

    def pop_next_tool_call(self) -> Optional[Dict[str, Any]]:
        """Pop the next tool call when queue is not paused."""
        if self.tool_queue_paused or not self._tool_queue:
            return None
        return self._tool_queue.popleft()

    @property
    def pending_tool_calls(self) -> int:
        return len(self._tool_queue)

    @staticmethod
    def _validate_function_call_batch(
        function_calls: Any,
    ) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
        """Atomically validate an entire ``functionCalls`` batch before any call executes."""
        if not isinstance(function_calls, list) or not function_calls:
            return None, "empty_or_non_list_function_calls"
        validated: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, fn_call in enumerate(function_calls):
            if not isinstance(fn_call, Mapping):
                return None, f"call_{idx}_not_mapping"
            call_id = fn_call.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                return None, f"call_{idx}_empty_id"
            if call_id in seen_ids:
                return None, f"duplicate_id:{call_id}"
            seen_ids.add(call_id)
            name = fn_call.get("name")
            if not isinstance(name, str) or not name.strip():
                return None, f"call_{idx}_empty_name"
            raw_args = fn_call.get("args", {})
            if raw_args is None:
                parsed_args: Dict[str, Any] = {}
            elif isinstance(raw_args, Mapping):
                parsed_args = dict(raw_args)
            else:
                return None, f"call_{idx}_invalid_args_type:{type(raw_args).__name__}"
            validated.append(
                {
                    "id": call_id,
                    "name": name,
                    "args": parsed_args,
                    "raw": dict(fn_call),
                }
            )
        return validated, None

    async def handle_server_message(self, message: Mapping[str, Any]) -> List[RealtimeEvent]:
        """Process one decoded JSON server message and emit corresponding events."""
        events: List[RealtimeEvent] = []

        # Resumption handle update
        resumption_update = message.get("sessionResumptionUpdate")
        if isinstance(resumption_update, Mapping):
            new_handle = resumption_update.get("newHandle")
            if new_handle:
                self.resumption_handle = str(new_handle)
                self.resumption_handle_ts = self._clock()
                ev = RealtimeEvent(kind="resumption_update", text=self.resumption_handle, raw=dict(message))
                events.append(ev)

        # Invalid-handle error handling
        err = message.get("error")
        if isinstance(err, Mapping):
            err_msg = str(err.get("message", "")).lower()
            if "handle" in err_msg or "resumption" in err_msg:
                self.invalidate_resumption_handle()
            events.append(RealtimeEvent(kind="error", text=str(err.get("message", "")), raw=dict(message)))

        # Proactive reconnect on GoAway
        if "goAway" in message:
            self.needs_reconnect = True
            events.append(RealtimeEvent(kind="go_away", raw=dict(message)))
            if self.state == "connected":
                await self.reconnect()

        # Server content: interrupted, text, audio, turnComplete
        server_content = message.get("serverContent")
        if isinstance(server_content, Mapping):
            if server_content.get("interrupted"):
                self._interrupted = True
                self._cancel_in_flight_video()
                if self._echo_gate is not None:
                    self._echo_gate.interrupted()
                events.append(RealtimeEvent(kind="interrupted", raw=dict(message)))

            model_turn = server_content.get("modelTurn")
            if isinstance(model_turn, Mapping):
                parts = model_turn.get("parts") or ()
                if parts:
                    self._interrupted = False
                for part in parts:
                    if not isinstance(part, Mapping):
                        continue
                    if "text" in part:
                        events.append(RealtimeEvent(kind="text", text=str(part["text"]), raw=dict(part)))
                    inline = part.get("inlineData")
                    if isinstance(inline, Mapping) and "data" in inline:
                        raw_bytes = base64.b64decode(str(inline["data"]))
                        if self._echo_gate is not None:
                            self._echo_gate.record_playback(
                                raw_bytes,
                                sample_rate=self.config.output_audio_rate,
                            )
                        events.append(RealtimeEvent(kind="audio", audio_bytes=raw_bytes, raw=dict(part)))

            if server_content.get("turnComplete"):
                if self._interrupted:
                    logger.debug("Suppressing stale turnComplete after server interruption")
                    self._interrupted = False
                else:
                    events.append(RealtimeEvent(kind="turn_complete", raw=dict(message)))

        # Tool call cancellation: purge matching IDs from _tool_queue and emit tool_cancelled
        cancellation = message.get("toolCallCancellation")
        if isinstance(cancellation, Mapping):
            raw_ids = cancellation.get("ids") or ()
            cancel_ids = {str(cid) for cid in raw_ids if cid}
            if cancel_ids:
                kept = deque(
                    (item for item in self._tool_queue if str(item.get("id", "")) not in cancel_ids),
                    maxlen=self.config.tool_queue_max_size,
                )
                self._tool_queue = kept
                for cid in raw_ids:
                    if not cid:
                        continue
                    cid_str = str(cid)
                    self.cancelled_tool_call_ids.append(cid_str)
                    events.append(
                        RealtimeEvent(
                            kind="tool_cancelled",
                            tool_call_id=cid_str,
                            raw=dict(cancellation),
                        )
                    )

        # Tool calls -> atomic batch validation before enqueueing into bounded serial queue
        tool_call = message.get("toolCall")
        if isinstance(tool_call, Mapping):
            validated_calls, err_reason = self._validate_function_call_batch(
                tool_call.get("functionCalls")
            )
            if err_reason is not None or validated_calls is None:
                self._consecutive_malformed_calls += 1
                self.malformed_call_count += 1
                logger.warning(
                    "Rejected malformed Gemini toolCall batch (%d/%d): %s",
                    self._consecutive_malformed_calls,
                    self.MALFORMED_CALL_LIMIT,
                    err_reason,
                )
                events.append(
                    RealtimeEvent(
                        kind="error",
                        text=f"malformed_tool_call:{err_reason}",
                        raw=dict(tool_call),
                    )
                )
                if self._consecutive_malformed_calls >= self.MALFORMED_CALL_LIMIT:
                    self.needs_reconnect = True
                    events.append(
                        RealtimeEvent(
                            kind="error",
                            text=f"malformed_call_limit_exceeded:{self._consecutive_malformed_calls}",
                            raw={"limit": self.MALFORMED_CALL_LIMIT},
                        )
                    )
            else:
                self._consecutive_malformed_calls = 0
                for call in validated_calls:
                    self.enqueue_tool_call(call["raw"])
                    events.append(
                        RealtimeEvent(
                            kind="tool_call",
                            tool_name=call["name"],
                            tool_call_id=call["id"],
                            tool_args=call["args"],
                            raw=call["raw"],
                        )
                    )

        for ev in events:
            self._emit_event(ev)
        return events


__all__ = [
    "RESUMPTION_HANDLE_TTL_S",
    "MALFORMED_CALL_LIMIT",
    "GeminiLiveConfig",
    "GeminiLiveSession",
]
