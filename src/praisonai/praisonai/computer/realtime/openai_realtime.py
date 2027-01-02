"""OpenAI Realtime session (gpt-realtime-2.1-mini) implementing RealtimeSessionProtocol."""

from __future__ import annotations

import base64
import json
import logging
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

from praisonaiagents.computer.protocols import ComputerDriverProtocol, RealtimeEvent

from ._ws_session import _AiohttpWSAdapter, _headers_argument, _WebSocketSession

logger = logging.getLogger(__name__)

ROLLOVER_INTERVAL_S: float = 25.0 * 60.0  # 25 minutes (before 30-min hard session cap)


@dataclass
class OpenAIRealtimeConfig:
    """Configuration for :class:`OpenAIRealtimeSession`."""

    model: str = "gpt-realtime-2.1-mini"
    api_key: Optional[str] = None
    endpoint: str = "wss://api.openai.com/v1/realtime"
    voice: str = "alloy"
    instructions: str = ""
    tools: Tuple[Dict[str, Any], ...] = ()
    audio_sample_rate: int = 24000
    max_fps: float = 0.5
    keep_images: int = 2
    rollover_s: float = ROLLOVER_INTERVAL_S


class OpenAIRealtimeSession(_WebSocketSession):
    """OpenAI Realtime WebSocket session implementing ``RealtimeSessionProtocol``.

    Key invariants:
    - 24 kHz PCM16 audio (with automatic resampling from e.g. 48 kHz) plus
      optional ``EchoGate`` recording server playback and gating mic uplink.
    - Tool calling via ``response.function_call_arguments.done`` and
      ``function_call_output``.
    - Barge-in cancellation via ``response.cancel``.
    - ``input_image`` clamped to ``max_fps=0.5`` with optional ``FrameGate``
      static-frame skipping and bounded eviction ring (``keep_images=2``) that
      explicitly emits ``conversation.item.delete`` for evicted image item IDs.
    - Proactive session rollover at 25 minutes (safely before the 30-min cap).
    """

    ROLLOVER_INTERVAL_S = ROLLOVER_INTERVAL_S
    _NAME = "OpenAIRealtimeSession"
    _READER_TASK_NAME = "openai-realtime-reader"
    _log = logger

    def __init__(
        self,
        config: Optional[OpenAIRealtimeConfig] = None,
        *,
        transport: Optional[Any] = None,
        driver: Optional[ComputerDriverProtocol] = None,
        echo_gate: Optional[Any] = None,
        frame_gate: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(
            config or OpenAIRealtimeConfig(),
            transport=transport,
            driver=driver,
            echo_gate=echo_gate,
            frame_gate=frame_gate,
            clock=clock,
        )
        self.connected_at: Optional[float] = None
        self.rollover_count: int = 0
        self._image_seq: int = 0
        self._image_ring: Deque[str] = deque()
        self.evicted_image_ids: List[str] = []
        self.sent_events: List[Dict[str, Any]] = []

    def _uses_beta_protocol(self) -> bool:
        """Return True for ``*-preview`` models and for custom servers.

        OpenAI turned the beta protocol off on May 12, 2026. A custom server
        keeps it unless its model is from the GA ``gpt-realtime`` family.
        """
        model = self.config.model.lower()
        if "preview" in model:
            return True
        host = urlsplit(self.config.endpoint).hostname or ""
        is_openai = host == "openai.com" or host.endswith(".openai.com")
        return not is_openai and "gpt-realtime" not in model

    def build_session_update(self) -> Dict[str, Any]:
        """Build the initial ``session.update`` envelope."""
        session: Dict[str, Any]
        if self._uses_beta_protocol():
            session = {
                "modalities": ["audio", "text"],
                "voice": self.config.voice,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
            }
        else:
            # GA has one output modality; audio always includes a transcript.
            pcm = {"type": "audio/pcm", "rate": 24000}
            session = {
                "type": "realtime",
                "output_modalities": ["audio"],
                "audio": {
                    "input": {"format": pcm},
                    "output": {"format": pcm, "voice": self.config.voice},
                },
            }
        if self.config.instructions:
            session["instructions"] = self.config.instructions
        if self.config.tools:
            session["tools"] = list(self.config.tools)
        return {"type": "session.update", "session": session}

    async def _send_json(self, payload: Dict[str, Any]) -> None:
        self.sent_events.append(payload)
        await super()._send_json(payload)

    async def _dispatch(self, message: Mapping[str, Any]) -> None:
        await self.handle_server_event(message)

    def _on_line_lost(self) -> None:
        self.connected_at = None

    async def _open_websocket(self) -> Any:
        api_key = self.config.api_key or os.environ.get("OPENAI_API_KEY") or ""
        url = f"{self.config.endpoint}?model={self.config.model}"
        headers = {"Authorization": f"Bearer {api_key}"}
        if self._uses_beta_protocol():
            headers["OpenAI-Beta"] = "realtime=v1"
        try:
            import websockets  # type: ignore

            ws = await websockets.connect(url, **{_headers_argument(websockets): headers})
            self._transport = ws
            self._owns_transport = True
            return ws
        except ImportError:
            pass

        try:
            import aiohttp
        except ImportError as exc:
            self.state = "disconnected"
            raise ImportError(
                "websockets or aiohttp is required for live OpenAI Realtime connections. "
                "Install with: pip install websockets"
            ) from exc

        session = aiohttp.ClientSession()
        try:
            ws = await session.ws_connect(url, headers=headers)
        except Exception:
            await session.close()
            self.state = "disconnected"
            raise
        adapter = _AiohttpWSAdapter(session, ws, aiohttp.WSMsgType)
        self._transport = adapter
        self._owns_transport = True
        return adapter

    async def connect(self) -> None:
        """Open the OpenAI Realtime connection and send ``session.update``."""
        self.state = "connecting"
        if self._transport is None:
            await self._open_websocket()

        self.connected_at = self._clock()
        self._image_ring.clear()
        await self._send_json(self.build_session_update())
        self.state = "connected"
        self._start_reader_task()

    async def disconnect(self) -> None:
        """Close the OpenAI Realtime session and release held modifiers."""
        self.state = "disconnecting"
        await self._stop_reader_task()
        self._safe_release_modifiers()
        await self._close_transport()
        self.state = "disconnected"
        self.connected_at = None

    def needs_rollover(self, *, now: Optional[float] = None) -> bool:
        """Return True if session age has reached the 25-minute rollover mark."""
        if self.connected_at is None:
            return False
        t = self._clock() if now is None else float(now)
        return (t - self.connected_at) >= self.config.rollover_s

    async def check_rollover(self, *, now: Optional[float] = None) -> bool:
        """Proactively roll over the session if it has reached ``rollover_s``."""
        if not self.needs_rollover(now=now):
            return False
        await self.rollover()
        return True

    async def rollover(self) -> None:
        """Perform a proactive session rollover before the 30-minute hard cap."""
        self.state = "reconnecting"
        await self._stop_reader_task()
        self._safe_release_modifiers()
        if self._owns_transport:
            await self._close_transport()
            await self._open_websocket()
        self.rollover_count += 1
        self._image_ring.clear()
        self.connected_at = self._clock()
        await self._send_json(self.build_session_update())
        self.state = "connected"
        self._start_reader_task()
        self._emit_event(
            RealtimeEvent(
                kind="session_rollover",
                text=f"rollover:{self.rollover_count}",
                raw={"rollover_count": self.rollover_count},
            )
        )

    async def send_text(self, text: str) -> None:
        """Send a user text message and request a response."""
        await self.check_rollover()
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        await self._send_json({"type": "response.create"})

    async def send_audio(self, pcm_bytes: bytes, sample_rate: int = 24000) -> None:
        """Gate via optional ``EchoGate``, resample PCM16 audio to 24 kHz, and append."""
        await self.check_rollover()
        target = self.config.audio_sample_rate
        payload_bytes = self._gate_audio(pcm_bytes, sample_rate, target)
        if not payload_bytes:
            return
        await self._send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(payload_bytes).decode("ascii"),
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
        """Inject an ``input_image`` clamped to 0.5 FPS with optional ``FrameGate`` & ring eviction."""
        await self.check_rollover()
        now = self._clock()
        if not self._gate_image(
            image_bytes,
            width=width,
            height=height,
            pixel_format=pixel_format,
            raw_frame=raw_frame,
            now=now,
        ):
            return

        self._last_image_sent_at = now
        self._image_seq += 1
        item_id = f"img_{self._image_seq:06d}"
        data_uri = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"

        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": data_uri}],
                },
            }
        )
        self._image_ring.append(item_id)

        keep = max(1, int(self.config.keep_images))
        while len(self._image_ring) > keep:
            evicted_id = self._image_ring.popleft()
            self.evicted_image_ids.append(evicted_id)
            await self._send_json(
                {
                    "type": "conversation.item.delete",
                    "item_id": evicted_id,
                }
            )

    async def send_tool_result(self, tool_call_id: str, output: Any) -> None:
        """Emit ``function_call_output`` item and resume model generation."""
        serialized = output if isinstance(output, str) else json.dumps(output)
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": tool_call_id,
                    "output": serialized,
                },
            }
        )
        await self._send_json({"type": "response.create"})

    async def cancel_response(self) -> None:
        """Cancel the active response on user barge-in via ``response.cancel``."""
        if self._echo_gate is not None:
            self._echo_gate.interrupted()
        await self._send_json({"type": "response.cancel"})

    @property
    def active_image_ids(self) -> Tuple[str, ...]:
        return tuple(self._image_ring)

    async def handle_server_event(self, event: Mapping[str, Any]) -> List[RealtimeEvent]:
        """Parse one OpenAI Realtime server event and notify listeners."""
        ev_type = str(event.get("type", ""))
        emitted: List[RealtimeEvent] = []

        if ev_type == "response.function_call_arguments.done":
            raw_args = event.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                parsed_args = {"raw": raw_args}
            emitted.append(
                RealtimeEvent(
                    kind="tool_call",
                    tool_name=str(event.get("name", "")),
                    tool_call_id=str(event.get("call_id", "")),
                    tool_args=parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
                    raw=dict(event),
                )
            )
        elif ev_type in {"response.output_audio.delta", "response.audio.delta"} and event.get("delta"):
            audio_bytes = base64.b64decode(str(event["delta"]))
            if self._echo_gate is not None:
                self._echo_gate.record_playback(
                    audio_bytes,
                    sample_rate=self.config.audio_sample_rate,
                )
            emitted.append(
                RealtimeEvent(
                    kind="audio",
                    audio_bytes=audio_bytes,
                    raw=dict(event),
                )
            )
        elif ev_type in {
            "response.output_text.delta",
            "response.output_audio_transcript.delta",
            "response.text.delta",
            "response.audio_transcript.delta",
        } and event.get("delta"):
            emitted.append(
                RealtimeEvent(
                    kind="text",
                    text=str(event["delta"]),
                    raw=dict(event),
                )
            )
        elif ev_type == "error":
            err_obj = event.get("error")
            err_text = (
                str(err_obj.get("message", ""))
                if isinstance(err_obj, Mapping)
                else (str(err_obj) if err_obj is not None else "")
            )
            emitted.append(
                RealtimeEvent(
                    kind="error",
                    text=err_text,
                    raw=dict(event),
                )
            )

        for item in emitted:
            self._emit_event(item)
        return emitted


__all__ = [
    "ROLLOVER_INTERVAL_S",
    "OpenAIRealtimeConfig",
    "OpenAIRealtimeSession",
]
