"""What the Gemini Live and OpenAI Realtime sessions share: the line and the media gates."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from typing import Any, Callable, Dict, List, Mapping, Optional

from praisonaiagents.computer.protocols import ComputerDriverProtocol, RealtimeEvent

from ..audio.resampler import PCM16Resampler


def _headers_argument(websockets: Any) -> str:
    """Name of the request-header argument of ``websockets.connect``."""
    # websockets 14 renamed the argument.
    major = int(str(getattr(websockets, "__version__", "14")).split(".")[0])
    return "additional_headers" if major >= 14 else "extra_headers"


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


class _WebSocketSession:
    """Transport, reader task, event callbacks and media gates of a realtime session.

    A subclass sets the three class attributes and implements ``_dispatch`` and
    ``_on_line_lost``. It owns how its socket is opened, its messages, and the
    order of steps in ``connect``, ``disconnect`` and its reconnect method.
    """

    _NAME: str  # class name in log lines
    _READER_TASK_NAME: str
    _log: logging.Logger  # the logger of the subclass's module

    config: Any

    def __init__(
        self,
        config: Any,
        *,
        transport: Optional[Any],
        driver: Optional[ComputerDriverProtocol],
        echo_gate: Optional[Any],
        frame_gate: Optional[Any],
        clock: Callable[[], float],
    ) -> None:
        self.config = config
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
        self._last_image_sent_at: Optional[float] = None
        self._last_image_digest: Optional[str] = None
        self.dropped_frames_fps: int = 0
        self.dropped_frames_static: int = 0
        self.dropped_audio_echo: int = 0

    async def _dispatch(self, message: Mapping[str, Any]) -> None:
        """Handle one decoded server message."""
        raise NotImplementedError

    def _on_line_lost(self) -> None:
        """Reset vendor state when the server closed the line or it broke."""
        raise NotImplementedError

    async def _send_json(self, payload: Dict[str, Any]) -> None:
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
                self._log.warning("%s event callback failed: %s", self._NAME, exc)

    def _safe_release_modifiers(self) -> None:
        if self._driver is not None:
            try:
                self._driver.release_all_modifiers()
            except Exception as exc:
                self._log.warning("Failed to release modifiers on disconnect: %s", exc)

    def on_event(self, callback: Callable[[Any], Any]) -> None:
        """Register a listener for incoming :class:`RealtimeEvent`s."""
        self._callbacks.append(callback)

    async def _close_transport(self) -> None:
        if self._transport is not None:
            close_fn = getattr(self._transport, "close", None)
            if callable(close_fn):
                try:
                    res = close_fn()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    self._log.debug("Ignoring %s transport close error: %s", self._NAME, exc)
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
                        self._log.warning("%s received invalid JSON: %s", self._NAME, exc)
                        self._emit_event(
                            RealtimeEvent(
                                kind="error",
                                text=f"invalid_json:{exc}",
                                raw={"raw": str(raw)[:256]},
                            )
                        )
                        continue
                    if msg is not None:
                        await self._dispatch(msg)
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
                        self._log.warning("%s received invalid JSON: %s", self._NAME, exc)
                        self._emit_event(
                            RealtimeEvent(
                                kind="error",
                                text=f"invalid_json:{exc}",
                                raw={"raw": str(raw)[:256]},
                            )
                        )
                        continue
                    if msg is not None:
                        await self._dispatch(msg)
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
                self._log.warning("%s reader closed unexpectedly: %s", self._NAME, exc)
                self.state = "disconnected"
                self._on_line_lost()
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
                self._on_line_lost()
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
            name=self._READER_TASK_NAME,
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

    def _gate_audio(self, pcm_bytes: bytes, sample_rate: int, target: int) -> bytes:
        """Return PCM16 at ``target`` Hz, or ``b""`` when there is nothing to send."""
        if self._echo_gate is not None:
            decision = self._echo_gate.evaluate(pcm_bytes)
            if not decision.allow:
                self.dropped_audio_echo += 1
                return b""

        if sample_rate == target:
            return pcm_bytes
        resampler = self._resamplers.get(sample_rate)
        if resampler is None:
            resampler = PCM16Resampler(sample_rate, target)
            self._resamplers[sample_rate] = resampler
        return resampler.process(pcm_bytes)

    def _gate_image(
        self,
        image_bytes: bytes,
        *,
        width: Optional[int],
        height: Optional[int],
        pixel_format: str,
        raw_frame: Any,
        now: float,
    ) -> bool:
        """Apply ``max_fps``, then the frame gate, and count what is dropped."""
        min_interval = 1.0 / max(self.config.max_fps, 1e-6)
        if self._last_image_sent_at is not None and (now - self._last_image_sent_at) < min_interval:
            self.dropped_frames_fps += 1
            return False

        if not self._frame_gate_allows(
            image_bytes,
            width=width,
            height=height,
            pixel_format=pixel_format,
            raw_frame=raw_frame,
            now=now,
        ):
            self.dropped_frames_static += 1
            return False
        return True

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
