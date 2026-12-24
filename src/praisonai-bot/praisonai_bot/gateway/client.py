"""
Reconnecting Gateway Client for PraisonAI.

Provides automatic reconnection with exponential backoff,
protocol version negotiation, and gap detection.
"""

import asyncio
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Union
from urllib.parse import quote

try:
    import websockets
    from websockets.client import WebSocketClientProtocol
except ImportError:
    raise ImportError("websockets is required. Install with: pip install websockets")

from praisonaiagents.gateway import (
    GatewayEvent,
    EventType,
    ConnectErrorCode,
    DrainNotice,
    HelloResult,
    PROTOCOL_VERSION,
    MIN_PROTOCOL_VERSION,
    is_recoverable,
    assert_secure_gateway_transport,
)

logger = logging.getLogger(__name__)

# websockets>=14 renamed the handshake-header kwarg of ``websockets.connect``.
_HEADERS_KWARG = (
    "additional_headers"
    if int(websockets.__version__.split(".")[0]) >= 14
    else "extra_headers"
)

# Default capability tokens the bundled client advertises during the handshake.
DEFAULT_CAPABILITIES = ("streaming", "ack")


class PayloadTooLarge(Exception):
    """Raised when an outbound frame exceeds the server-advertised max_payload."""


class GatewayConnectError(Exception):
    """Terminal connect rejection: reconnecting will not help.

    Raised when the gateway rejects the handshake with a non-recoverable
    :class:`ConnectErrorCode` (revoked token, wrong secret, unpaired device,
    unsupported protocol, ...). The reconnect loop stops instead of hammering
    a gateway that will never accept the client, and surfaces the server's
    machine-readable recovery guidance (``code``/``next_step``) so operators
    see *why* the connection was abandoned.

    Attributes:
        code: The structured :class:`ConnectErrorCode` from the server.
        next_step: The server's recommended recovery step (``next_step`` wire
            field, e.g. ``"reauthenticate"``), if provided.
        message: Human-readable error message for display.
    """

    def __init__(
        self,
        code: ConnectErrorCode,
        next_step: Optional[str] = None,
        message: Optional[str] = None,
    ):
        self.code = code
        self.next_step = next_step
        self.message = message or ""
        super().__init__(
            f"Gateway rejected connection (code={code.value}"
            + (f", next_step={next_step}" if next_step else "")
            + (f"): {self.message}" if self.message else ")")
        )


@dataclass
class BackoffConfig:
    """Configuration for exponential backoff."""
    initial: float = 1.0  # Initial delay in seconds
    max: float = 30.0  # Maximum delay in seconds
    multiplier: float = 2.0  # Backoff multiplier
    jitter: float = 0.2  # Random jitter factor (0-1)


class ConnectionState:
    """Connection state enumeration."""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"


class GatewayClient:
    """Reconnecting WebSocket client for PraisonAI Gateway.
    
    Features:
    - Automatic reconnection with exponential backoff
    - Protocol version negotiation
    - Gap detection via sequence numbers with automatic resynchronization
    - Cursor-based event resumption
    
    Example:
        client = GatewayClient(
            url="ws://localhost:8765",
            agent_id="my-agent",
            reconnect=True,
            backoff=BackoffConfig(initial=1, max=30)
        )
        
        # Set up gap handler
        client.on_gap = lambda expected, received: print(f"Gap detected: {expected}->{received}")
        
        # Connect and handle events
        await client.connect()
        async for event in client.events():
            print(f"Event: {event}")
    """
    
    def __init__(
        self,
        url: str,
        agent_id: str,
        token: Optional[str] = None,
        reconnect: bool = True,
        backoff: Optional[BackoffConfig] = None,
        max_reconnect_attempts: Optional[int] = None,
        capabilities: Optional[List[str]] = None,
        auto_resync: bool = True,
        resync_gap_threshold: int = 1,
    ):
        """Initialize the gateway client.
        
        Args:
            url: WebSocket URL to connect to
            agent_id: Agent ID to join as
            token: Optional authentication token
            reconnect: Whether to auto-reconnect on disconnect
            backoff: Backoff configuration
            max_reconnect_attempts: Max reconnection attempts (None = infinite)
            capabilities: Capability tokens to advertise during the ``hello``
                handshake (e.g. ``["streaming", "ack"]``). Defaults to
                :data:`DEFAULT_CAPABILITIES`.
            auto_resync: Whether to automatically call :meth:`resync` when a
                forward sequence or live cursor gap of at least
                ``resync_gap_threshold`` is detected. Defaults to ``True`` so
                projected session state self-heals without requiring an
                ``on_gap`` handler. Requires ``reconnect=True``; skipped when
                ``reconnect=False`` so non-reconnecting clients are not
                disconnected.
            resync_gap_threshold: Minimum number of missed sequence numbers
                required to trigger automatic resynchronization (must be >= 1).

        Raises:
            InsecureGatewayTransportError: If ``url`` is plaintext ``ws://``
                to a public IP address (override with
                ``PRAISONAI_ALLOW_INSECURE_WS=1``). Plaintext to a DNS name
                only logs a warning.
            ValueError: If ``resync_gap_threshold < 1``.
        """
        if resync_gap_threshold < 1:
            raise ValueError("resync_gap_threshold must be >= 1")
        # Check before any token or session data can leave the process.
        assert_secure_gateway_transport(url)
        self.url = url
        self.agent_id = agent_id
        self.token = token
        self.reconnect = reconnect
        self.backoff = backoff or BackoffConfig()
        self.max_reconnect_attempts = max_reconnect_attempts
        self.capabilities: List[str] = (
            list(capabilities) if capabilities is not None
            else list(DEFAULT_CAPABILITIES)
        )
        self.auto_resync = auto_resync
        self.resync_gap_threshold = resync_gap_threshold
        
        self._ws: Optional[WebSocketClientProtocol] = None
        self._state = ConnectionState.DISCONNECTED
        self._session_id: Optional[str] = None
        self._cursor: int = 0
        self._sequence: int = 0
        self._expected_sequence: Optional[int] = 0
        # Tracks the cursor of an in-flight automatic gap resync (or an
        # unanchored resume) so an unrecoverable gap cannot loop forever.
        self._resync_attempted_cursor: Optional[int] = None
        self._protocol_version: int = PROTOCOL_VERSION
        self._reconnect_attempts: int = 0
        self._event_queue: asyncio.Queue = asyncio.Queue()
        self._running = False
        self._receive_task: Optional[asyncio.Task] = None
        # Issue #2798/#3911: connection-liveness heartbeat + silence watchdog.
        # ``_last_recv`` is refreshed on every inbound frame (any frame, plus the
        # server's own ``PING``/``PONG``) so the watchdog can force a reconnect
        # after ~2x the advertised heartbeat interval of silence — healing a
        # half-open socket before the server reaps it. ``None`` until a heartbeat
        # interval is advertised.
        self._last_recv: float = time.monotonic()
        self._heartbeat_task: Optional[asyncio.Task] = None
        # Server-supplied backoff floor (seconds) for the next reconnect delay,
        # honoured once then cleared so it does not shortcut the exponential
        # sequence on subsequent attempts.
        self._retry_after: Optional[float] = None
        
        # Negotiated handshake manifest (populated from the server's hello_ok).
        # Empty until a modern gateway is reached; a legacy gateway leaves these
        # as their permissive defaults.
        self._features: Dict[str, List[str]] = {}
        self._policy: Dict[str, int] = {}
        self._negotiated: bool = False

        # Issue #5193: requests queued while disconnected, flushed on reconnect.
        # Each entry is the fully-formed frame dict carrying a stable
        # ``request_id`` so the resend is deduped server-side (exactly-once)
        # instead of being lost (at-most-once) or double-run.
        self._pending_outbox: List[Dict[str, Any]] = []

        # Callbacks
        self.on_gap: Optional[Callable[[int, int], Optional[bool]]] = None
        self.on_state_change: Optional[Callable[[str], None]] = None
        # Invoked when the reconnect loop stops on a terminal (non-recoverable)
        # connect failure. Receives (code, next_step) so callers can surface an
        # actionable reason and drive re-auth / re-pair instead of the client
        # silently looping forever.
        self.on_reconnect_paused: Optional[
            Callable[[ConnectErrorCode, Optional[str]], None]
        ] = None
        # Issue #8066: invoked with a DrainNotice when the server announces a
        # planned restart. Session and cursor are kept; ``resume_after_ms``
        # becomes the floor of the next reconnect delay.
        self.on_going_away: Optional[Callable[[DrainNotice], None]] = None
        self._drain_notice: Optional[DrainNotice] = None

    @property
    def drain_notice(self) -> Optional[DrainNotice]:
        """Last planned-restart notice from the server, cleared on reconnect."""
        return self._drain_notice

    def _handle_drain_notice(self, payload: Any) -> None:
        """Record a ``gateway_draining`` notice and hold the next reconnect."""
        notice = DrainNotice.from_dict(payload)
        self._drain_notice = notice
        if notice.resume_after_ms is not None:
            self._retry_after = max(self._retry_after or 0.0, notice.resume_after_ms / 1000.0)
        logger.info(
            "Gateway announced planned restart (phase=%s, reason=%s, resume_after_ms=%s)",
            notice.phase, notice.reason, notice.resume_after_ms,
        )
        if self.on_going_away:
            try:
                self.on_going_away(notice)
            except Exception as e:
                logger.debug(f"on_going_away callback error: {e}")

    @property
    def state(self) -> str:
        """Current connection state."""
        return self._state
    
    @property
    def is_connected(self) -> bool:
        """Whether the client is currently connected."""
        return self._state == ConnectionState.CONNECTED
    
    @property
    def features(self) -> Dict[str, List[str]]:
        """Negotiated feature manifest (``{"methods": [...], "events": [...]}``).
        
        Empty when connected to a legacy gateway that only speaks the ``join``
        handshake. Callers should gate optional behaviour on the advertised
        event/method set rather than probing-by-failure.
        """
        return self._features
    
    @property
    def policy(self) -> Dict[str, int]:
        """Negotiated transport policy limits.
        
        Keys include ``max_payload``, ``max_buffered_bytes``,
        ``max_queued_frames`` and ``heartbeat_ms`` when advertised. Empty for a
        legacy gateway.
        """
        return self._policy
    
    @property
    def heartbeat_ms(self) -> Optional[int]:
        """Server-advertised heartbeat interval in milliseconds, if any."""
        return self._coerce_limit(self._policy.get("heartbeat_ms"))
    
    @staticmethod
    def _coerce_limit(value: Any) -> Optional[int]:
        """Coerce a negotiated numeric policy value to a non-negative int.

        Gateways (or intervening proxies) may serialise policy limits as
        strings or floats. Return ``None`` when the value is absent or cannot
        be interpreted as a number so callers treat the limit as unadvertised
        rather than crashing with a ``TypeError`` on comparison.
        """
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        try:
            coerced = int(value)
        except (TypeError, ValueError):
            return None
        return coerced if coerced >= 0 else None

    def supports_event(self, event: Union[str, EventType]) -> bool:
        """Whether the negotiated manifest advertises the given event.
        
        Returns ``True`` for legacy gateways (no manifest) so callers keep the
        previous permissive behaviour and do not silently disable everything.
        """
        events = self._features.get("events")
        if not events:
            return True
        value = event.value if isinstance(event, EventType) else event
        return value in events
    
    def _set_state(self, state: str) -> None:
        """Set connection state and notify callback."""
        if self._state != state:
            self._state = state
            if self.on_state_change:
                self.on_state_change(state)
    
    def _calculate_backoff(self) -> float:
        """Calculate next backoff delay with jitter.

        When the server supplied a ``retry_after`` hint on the last rejection,
        it is honoured as a lower bound on the delay while preserving the
        exponential sequence: the hint delays the next attempt without
        resetting or shortcutting backoff. The hint is consumed once.
        """
        delay = min(
            self.backoff.initial * (self.backoff.multiplier ** self._reconnect_attempts),
            self.backoff.max
        )
        # Add jitter
        jitter = delay * self.backoff.jitter * (2 * random.random() - 1)
        delay = max(0, delay + jitter)

        # Honour a server-requested backoff floor once, then clear it so it
        # does not pin every subsequent attempt.
        if self._retry_after is not None:
            delay = max(delay, self._retry_after)
            self._retry_after = None

        return delay
    
    async def connect(self) -> None:
        """Start the connection loop as a background task.
        
        This method starts the reconnection loop in the background and returns
        immediately. Use events() to receive events after calling connect().
        
        Example:
            await client.connect()  # Returns immediately
            async for event in client.events():
                print(event)
        """
        if self._running:
            return
        
        self._running = True
        self._reconnect_attempts = 0
        self._resync_attempted_cursor = None
        # Discard any backoff floor left over from a previous connection loop
        # so a stale server retry_after does not pin an unrelated reconnect.
        self._retry_after = None
        self._connect_task = asyncio.create_task(self._connection_loop())
    
    async def _connection_loop(self) -> None:
        """Connection loop with automatic reconnection."""
        while self._running:
            try:
                await self._connect_once()
                
                # Reset reconnect attempts on successful connection
                self._reconnect_attempts = 0
                self._drain_notice = None

                # Issue #5193: flush any requests queued while disconnected.
                # They carry the request_id they were queued with, so the server
                # dedups a request already delivered before the drop.
                await self._flush_outbox()

                # Issue #2798/#3911: a fresh connection is live now — reset the
                # silence watchdog and start the heartbeat/watchdog alongside the
                # receive loop (no-op when the server advertises no heartbeat).
                self._last_recv = time.monotonic()
                self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

                # Start receive loop
                self._receive_task = asyncio.create_task(self._receive_loop())

                try:
                    # Wait for disconnect or stop
                    await self._receive_task
                finally:
                    await self._stop_heartbeat()
                
            except GatewayConnectError as e:
                # Terminal connect rejection (auth/pairing/protocol/config):
                # the gateway will never accept this client until an operator
                # intervenes, so stop the loop instead of hammering it forever.
                logger.error(
                    f"Connection abandoned: {e} "
                    f"(reconnect paused; not retrying)"
                )
                self._running = False
                self._set_state(ConnectionState.DISCONNECTED)
                if self.on_reconnect_paused:
                    self.on_reconnect_paused(e.code, e.next_step)
                return
            except ValueError as e:
                # Protocol version mismatch is a permanent error
                logger.error(f"Connection failed permanently: {e}")
                self._running = False
                raise
            except Exception as e:
                logger.error(f"Connection error: {e}")
            
            if not self._running or not self.reconnect:
                break
            
            # Check max attempts
            if self.max_reconnect_attempts and self._reconnect_attempts >= self.max_reconnect_attempts:
                logger.error(f"Max reconnection attempts ({self.max_reconnect_attempts}) reached")
                break
            
            # Calculate backoff delay
            self._reconnect_attempts += 1
            delay = self._calculate_backoff()
            
            logger.info(f"Reconnecting in {delay:.1f}s (attempt {self._reconnect_attempts})")
            self._set_state(ConnectionState.RECONNECTING)
            
            await asyncio.sleep(delay)
    
    async def _connect_once(self) -> None:
        """Establish WebSocket connection and perform handshake."""
        self._set_state(ConnectionState.CONNECTING)
        
        # Send the token as ``Authorization: Bearer`` (Issue #6307). Gateways
        # released before Bearer support only read ``?token=``, so keep the
        # query param too until the minimum supported server accepts the header.
        connect_url = self.url
        connect_kwargs: Dict[str, Any] = {}
        if self.token:
            connect_kwargs[_HEADERS_KWARG] = {"Authorization": f"Bearer {self.token}"}
            separator = "&" if "?" in connect_url else "?"
            connect_url = f"{connect_url}{separator}token={quote(self.token, safe='')}"
        self._ws = await websockets.connect(connect_url, **connect_kwargs)
        
        # Resume fields shared by both handshake paths.
        resume_fields: Dict[str, Any] = {}
        if self._session_id:
            resume_fields["session_id"] = self._session_id
            resume_fields["since"] = self._cursor
        
        # Modern path: send the capability-aware hello frame and let the
        # gateway advertise its features/policy so we can self-configure.
        hello_msg = {
            "type": "hello",
            "agent_id": self.agent_id,
            "protocol_min": MIN_PROTOCOL_VERSION,
            "protocol_max": PROTOCOL_VERSION,
            "capabilities": list(self.capabilities),
            **resume_fields,
        }
        await self._ws.send(json.dumps(hello_msg))
        
        # Wait for handshake response with timeout
        try:
            response = await asyncio.wait_for(self._ws.recv(), timeout=10.0)
        except asyncio.TimeoutError:
            raise ConnectionError("Handshake timed out")
        data = json.loads(response)
        reply_type = data.get("type")
        
        if reply_type == "hello_ok":
            self._adopt_hello(data, resume_fields)
        
        elif reply_type == "hello_error":
            # Modern gateway rejected the hello: classify terminal vs transient
            # using the shared connect-error code so a revoked token / wrong
            # secret / unpaired device stops the loop with an actionable reason
            # instead of reconnecting forever.
            self._raise_for_connect_error(data, context="Handshake")
        
        elif reply_type == "error":
            error_code = data.get("code")
            error_msg = data.get("message", "Unknown error")
            if error_code == "version_unsupported":
                raise ValueError(f"Protocol version unsupported: {error_msg}")
            # A bare "error" reply to hello means an older gateway that does not
            # speak the hello frame; fall back to the legacy join handshake.
            await self._legacy_join(resume_fields)
        
        elif reply_type == "joined":
            # Older gateway answered the hello frame with a bare joined reply.
            self._adopt_legacy_join(data, resume_fields)
        
        else:
            raise ConnectionError(f"Unexpected handshake reply: {reply_type}")
    
    def _adopt_replay_cursor(
        self, session_id: Optional[str], server_cursor: int, resume_fields: Dict[str, Any],
        *, resync_required: bool,
    ) -> None:
        self._session_id = session_id
        self._cursor = server_cursor
        if session_id and session_id == resume_fields.get("session_id"):
            requested_cursor = resume_fields.get("since", server_cursor)
            # Keep the recovery request until its snapshot arrives. A lower
            # head without a promised snapshot is an older server's rollback.
            self._cursor = requested_cursor if resync_required else min(requested_cursor, server_cursor)

    def _adopt_hello(self, data: Dict[str, Any], resume_fields: Dict[str, Any]) -> None:
        """Adopt a negotiated ``hello_ok`` manifest (features + policy)."""
        hello = HelloResult(
            protocol=data.get("protocol", PROTOCOL_VERSION),
            features=data.get("features", {}) or {},
            policy=data.get("policy", {}) or {},
            session_id=data.get("session_id"),
            resumed=data.get("resumed", False),
            cursor=data.get("cursor", 0),
        )
        self._adopt_replay_cursor(
            hello.session_id, hello.cursor, resume_fields, resync_required=data.get("resync_required") is True,
        )
        raw_seq = data.get("sequence")
        self._sequence = raw_seq if type(raw_seq) is int else 0
        self._expected_sequence = self._sequence + 1
        # When resuming an existing session and the gateway omits ``sequence``,
        # the retained replay is already incomplete/unanchored for this cursor;
        # arm the loop guard so the incoming gap is reported once without
        # triggering a redundant reconnect cycle at the same cursor.
        if (
            hello.session_id
            and hello.session_id == resume_fields.get("session_id")
            and type(raw_seq) is not int
        ):
            self._resync_attempted_cursor = self._cursor
        self._protocol_version = hello.protocol
        self._features = hello.features
        self._policy = hello.policy
        self._negotiated = True
        
        self._set_state(ConnectionState.CONNECTED)
        logger.info(
            f"Connected to gateway (session={self._session_id}, "
            f"protocol=v{self._protocol_version}, resumed={hello.resumed}, "
            f"features={self._features}, policy={self._policy})"
        )
    
    async def _legacy_join(self, resume_fields: Dict[str, Any]) -> None:
        """Compatibility fallback: perform the legacy ``join`` handshake."""
        logger.info("Gateway did not accept hello; falling back to legacy join")
        join_msg = {
            "type": "join",
            "agent_id": self.agent_id,
            "min_version": MIN_PROTOCOL_VERSION,
            "max_version": PROTOCOL_VERSION,
            **resume_fields,
        }
        await self._ws.send(json.dumps(join_msg))
        
        try:
            response = await asyncio.wait_for(self._ws.recv(), timeout=10.0)
        except asyncio.TimeoutError:
            raise ConnectionError("Join handshake timed out")
        data = json.loads(response)
        
        if data.get("type") in ("error", "hello_error"):
            self._raise_for_connect_error(data, context="Join")
        elif data.get("type") == "joined":
            self._adopt_legacy_join(data, resume_fields)
        else:
            raise ConnectionError(f"Unexpected join reply: {data.get('type')}")
    
    def _raise_for_connect_error(self, data: Dict[str, Any], *, context: str) -> None:
        """Classify a handshake rejection and raise the right error.

        Terminal (non-recoverable) connect-error codes raise
        :class:`GatewayConnectError` so the reconnect loop stops with the
        server's structured ``code``/``next_step``. Transient codes (or an
        unknown/absent code) raise :class:`ConnectionError` so the loop backs
        off and retries, honouring any server-supplied ``retry_after`` floor.
        """
        error_code = data.get("code")
        error_msg = data.get("message", "Unknown error")
        next_step = data.get("next_step") or data.get("next")

        # Record a server-supplied backoff floor for the next reconnect,
        # regardless of terminal/transient (a terminal path ignores it).
        retry_after = data.get("retry_after_seconds")
        if retry_after is not None:
            try:
                self._retry_after = max(0.0, float(retry_after))
            except (TypeError, ValueError):
                self._retry_after = None

        # Legacy string codes kept for backward compatibility.
        if error_code in ("version_unsupported", "protocol_unsupported"):
            raise ValueError(f"Protocol version unsupported: {error_msg}")

        # Structured connect-error code: branch terminal vs transient using
        # the shared core classifier so a revoked token / wrong secret /
        # unpaired device stops the loop with an actionable reason instead
        # of reconnecting forever.
        if error_code is not None:
            try:
                code = ConnectErrorCode(error_code)
            except ValueError:
                # Unknown/future code: treat as transient (retry).
                raise ConnectionError(f"{context} failed: {error_msg}")

            if not is_recoverable(code):
                raise GatewayConnectError(code, next_step, error_msg)

            # Recoverable → let the loop back off and retry (honouring any
            # retry_after floor recorded above).
            raise ConnectionError(f"{context} failed: {error_msg}")

        # No structured code at all: transient by default.
        raise ConnectionError(f"{context} failed: {error_msg}")
    
    def _adopt_legacy_join(self, data: Dict[str, Any], resume_fields: Dict[str, Any]) -> None:
        """Adopt a bare legacy ``joined`` reply (no features/policy manifest)."""
        self._adopt_replay_cursor(
            data.get("session_id"), data.get("cursor", 0), resume_fields,
            resync_required=data.get("resync_required") is True,
        )
        self._sequence = data.get("sequence", 0)
        self._expected_sequence = self._sequence + 1
        self._protocol_version = data.get("protocol_version", PROTOCOL_VERSION)
        # Legacy gateway advertises no manifest; keep permissive defaults.
        self._features = {}
        self._policy = {}
        self._negotiated = False
        
        self._set_state(ConnectionState.CONNECTED)
        logger.info(
            f"Connected to gateway via legacy join (session={self._session_id}, "
            f"protocol=v{self._protocol_version}, resumed={data.get('resumed', False)})"
        )
    
    async def _receive_loop(self) -> None:
        """Receive messages from WebSocket."""
        try:
            while self._ws and not self._ws.closed:
                message = await self._ws.recv()
                data = json.loads(message)

                # Issue #2798/#3911: any inbound frame is proof the peer is
                # alive — refresh the silence watchdog. A server ``PING`` is
                # answered with a ``PONG``; a ``PONG`` (reply to our heartbeat)
                # is consumed. Neither is surfaced as an event.
                self._last_recv = time.monotonic()

                # Handle different message types
                msg_type = data.get("type")

                if msg_type == EventType.PING.value:
                    await self._safe_send_raw({"type": EventType.PONG.value})
                    continue
                if msg_type == EventType.PONG.value:
                    continue
                if msg_type == EventType.GATEWAY_DRAINING.value:
                    # Still queued below so consumers can show "restarting".
                    self._handle_drain_notice(data.get("data"))

                if msg_type == "replay":
                    # Handle replayed event
                    event_data = data.get("event", {})
                    event = GatewayEvent.from_dict(event_data)
                    await self._handle_event(event)
                
                elif msg_type == "event":
                    # Handle regular event
                    event = GatewayEvent.from_dict(data)
                    await self._handle_event(event)
                
                else:
                    if msg_type == "snapshot":
                        state = data.get("state")
                        if isinstance(state, dict):
                            self._adopt_snapshot(state)
                        self._resync_attempted_cursor = None
                    elif await self._handle_live_frame(data):
                        continue
                    # Queue other messages as events
                    event = GatewayEvent(
                        type=msg_type or "message",
                        data=data
                    )
                    await self._event_queue.put(event)
                
        except websockets.ConnectionClosed:
            logger.info("WebSocket connection closed")
        except Exception as e:
            logger.error(f"Receive loop error: {e}")
        finally:
            self._set_state(ConnectionState.DISCONNECTED)

    async def _maybe_auto_resync(
        self, expected: int, received: int, gap_size: int
    ) -> bool:
        """Invoke ``on_gap`` and trigger automatic resync when eligible.

        Returns ``True`` if automatic resync was triggered so the caller skips
        queuing and advancing past the gapped frame.
        """
        override = None
        if self.on_gap:
            override = self.on_gap(expected, received)

        if (
            self.auto_resync
            and override is not False
            and gap_size >= self.resync_gap_threshold
        ):
            if not self.reconnect:
                logger.warning(
                    "Skipping automatic resync for sequence gap because reconnect=False"
                )
            elif self._resync_attempted_cursor == self._cursor:
                logger.warning(
                    "Skipping repeated automatic resync from cursor %s; "
                    "gap could not be recovered by replay",
                    self._cursor,
                )
                self._resync_attempted_cursor = None
            else:
                self._resync_attempted_cursor = self._cursor
                await self.resync(since=self._cursor)
                return True
        return False

    async def _handle_live_frame(self, frame: Dict[str, Any]) -> bool:
        """Track recorded live frame cursors and auto-resync on forward gaps.

        Returns ``True`` when automatic resync was triggered and the frame
        should not be queued.
        """
        cursor = frame.get("cursor")
        # The gateway stamps recorded live frames with the cursor in both
        # fields. The live ``seq`` stamp is distinct from replay sequence.
        if not self._session_id or type(cursor) is not int or frame.get("seq") != cursor:
            return False
        payload = frame.get("data")
        session_id = frame.get("session_id") or (
            payload.get("session_id") if isinstance(payload, dict) else None
        )
        if session_id not in (None, self._session_id):
            return False

        expected = self._cursor + 1
        if cursor > expected:
            gap_size = cursor - expected
            logger.warning(
                f"Gap detected: expected cursor {expected}, "
                f"received {cursor} (missed {gap_size} events)"
            )
            if await self._maybe_auto_resync(expected, cursor, gap_size):
                return True
        elif cursor == expected:
            self._resync_attempted_cursor = None

        self._cursor = max(self._cursor, cursor)
        return False

    def _adopt_snapshot(self, state: Dict[str, Any]) -> None:
        """Re-anchor replay to the server's authoritative snapshot."""
        cursor = state.get("event_cursor", state.get("cursor"))
        sequence = state.get("sequence")
        if type(cursor) is int:
            self._cursor = cursor
        if type(sequence) is int:
            self._sequence = sequence
        # Older gateways omit the sequence, so the next live frame anchors it.
        self._expected_sequence = sequence + 1 if type(sequence) is int else None

    async def _safe_send_raw(self, message: Dict[str, Any]) -> None:
        """Best-effort raw send that never raises out of a background loop."""
        ws = self._ws
        if ws is None:
            return
        try:
            await ws.send(json.dumps(message))
        except Exception:
            pass

    async def _heartbeat_loop(self) -> None:
        """Send ``PING`` heartbeats and force-reconnect on prolonged silence.

        Issue #2798/#3911: mirrors the server reaper's arithmetic from one
        advertised ``heartbeat_ms`` — a ``PING`` is sent every interval and, if
        no inbound frame has arrived for ``~2x`` the interval (the server's
        default ``missed_beats_before_reap``), the socket is presumed half-open
        and closed so the existing reconnect/backoff/resume path re-establishes
        it (healing before the server reaps). No-op when no heartbeat interval
        is advertised (legacy gateway or heartbeat disabled).
        """
        interval_ms = self.heartbeat_ms
        if not interval_ms or interval_ms <= 0:
            return
        interval = interval_ms / 1000.0
        silence_deadline = interval * 2
        try:
            while self._running and self._ws is not None and not self._ws.closed:
                await asyncio.sleep(interval)
                if time.monotonic() - self._last_recv > silence_deadline:
                    logger.warning(
                        "Gateway silent for >%.1fs (2x heartbeat); "
                        "forcing reconnect",
                        silence_deadline,
                    )
                    ws = self._ws
                    if ws is not None:
                        try:
                            await ws.close()
                        except Exception:
                            pass
                    return
                await self._safe_send_raw({"type": EventType.PING.value})
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.debug(f"Heartbeat loop error: {e}")

    async def _stop_heartbeat(self) -> None:
        """Cancel the heartbeat/watchdog task (idempotent)."""
        task = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def _handle_event(self, event: GatewayEvent) -> None:
        """Handle an event with gap detection and optional auto-resync."""
        # Check for sequence gap
        if event.sequence is not None:
            if self._expected_sequence is not None and event.sequence != self._expected_sequence:
                # Gap detected
                expected = self._expected_sequence
                gap_size = event.sequence - expected
                logger.warning(
                    f"Gap detected: expected seq {expected}, "
                    f"received {event.sequence} (missed {gap_size} events)"
                )
                if await self._maybe_auto_resync(expected, event.sequence, gap_size):
                    return
            else:
                self._resync_attempted_cursor = None

            if (
                self._expected_sequence is None
                or event.sequence >= self._expected_sequence
            ):
                self._expected_sequence = event.sequence + 1
        
        # Update cursor monotonically if present (stale/duplicate frames must not
        # lower the replay cursor).
        cursor = event.data.get("cursor")
        if type(cursor) is int and cursor > self._cursor:
            self._cursor = cursor
        
        # Queue the event
        await self._event_queue.put(event)
    
    async def disconnect(self) -> None:
        """Disconnect from the gateway."""
        self._running = False
        
        # Cancel connect task if running
        if hasattr(self, '_connect_task') and self._connect_task:
            self._connect_task.cancel()
            try:
                await self._connect_task
            except asyncio.CancelledError:
                pass
        
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass

        # Issue #2798/#3911: stop the heartbeat/watchdog task.
        await self._stop_heartbeat()

        if self._ws:
            await self._ws.close()
            self._ws = None
        
        self._set_state(ConnectionState.DISCONNECTED)
    
    async def send(
        self,
        message: Union[str, Dict[str, Any]],
        *,
        request_id: Optional[str] = None,
        queue: bool = False,
    ) -> Optional[str]:
        """Send a message to the gateway.

        Args:
            message: Message content (string or dict)
            request_id: Optional idempotency key (Issue #5193). When provided (or
                auto-generated for a queued send) it is attached to the ``message``
                frame so the server dedups a resend — the turn runs exactly once
                across a reconnect instead of being lost or double-run.
            queue: When ``True``, a send issued while disconnected is queued and
                flushed on the next reconnect (with the same ``request_id``)
                instead of raising. Defaults to ``False`` for back-compat
                (raise-on-disconnect).

        Returns:
            The ``request_id`` used (generated when one was needed), or ``None``
            when no idempotency key was involved.
        """
        # Normalise to a frame dict so an idempotency key can be attached to the
        # ``message`` control frame regardless of the input shape.
        if isinstance(message, dict):
            frame: Dict[str, Any] = dict(message)
        else:
            frame = {"type": "message", "content": message}

        is_message_frame = frame.get("type") == "message"

        rid = request_id
        # A queued send must carry a stable id so the eventual flush is safe to
        # dedup; an inline id is honoured on any message frame too.
        if is_message_frame:
            if rid is None and (queue or "request_id" in frame):
                rid = frame.get("request_id") or uuid.uuid4().hex
            if rid is not None:
                frame["request_id"] = rid

        if not self.is_connected:
            if queue and is_message_frame:
                self._pending_outbox.append(frame)
                return rid
            raise ConnectionError("Not connected to gateway")

        await self._send_frame(frame)
        return rid

    async def _send_frame(self, frame: Dict[str, Any]) -> None:
        """Serialize, size-guard and transmit a single frame."""
        payload = json.dumps(frame)

        # Self-guard against the server-advertised max_payload so oversized
        # frames fail locally with a clear error instead of being rejected
        # (or silently dropped) by the gateway. A limit of 0 is honoured as a
        # real "reject everything" bound; ``None`` means unbounded/unadvertised.
        max_payload = self._coerce_limit(self._policy.get("max_payload"))
        if max_payload is not None:
            payload_size = len(payload.encode("utf-8"))
            if payload_size > max_payload:
                raise PayloadTooLarge(
                    f"Outbound frame exceeds server max_payload "
                    f"({payload_size} > {max_payload} bytes)"
                )

        await self._ws.send(payload)

    async def _flush_outbox(self) -> None:
        """Resend queued requests after a (re)connect (Issue #5193).

        Each queued frame carries the same ``request_id`` it was queued with, so
        the server dedups a request that was actually delivered before the drop —
        making the queue-and-flush exactly-once rather than duplicating the turn.
        A frame that fails to send is put back at the head so the next reconnect
        retries it (rather than dropping it).
        """
        if not self._pending_outbox:
            return
        pending = self._pending_outbox
        self._pending_outbox = []
        for idx, frame in enumerate(pending):
            try:
                await self._send_frame(frame)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to flush queued request, re-queuing: %s", e)
                self._pending_outbox = pending[idx:] + self._pending_outbox
                break
    
    async def events(self) -> AsyncIterator[GatewayEvent]:
        """Iterate over received events.
        
        Yields:
            Gateway events as they are received
        """
        while self._running:
            try:
                # Use timeout to periodically check if still running
                event = await asyncio.wait_for(
                    self._event_queue.get(),
                    timeout=1.0
                )
                yield event
            except asyncio.TimeoutError:
                continue
    
    async def project(
        self,
        snapshot: Optional[Dict[str, Any]] = None,
        *,
        max_tracked_runs: int = 200,
    ) -> "AsyncIterator[Any]":
        """Yield a de-duplicated, gap-aware, memory-bounded session view.

        Drives the pure core reducer
        (:class:`praisonaiagents.gateway.SessionProjection`) from
        :meth:`events`, turning the raw event stream into a correct, resumable
        state that consumers can render directly — no per-client snapshot+event
        reconciliation, final-message de-duplication, or bounded retention to
        re-implement (Issue #5324).

        Args:
            snapshot: Optional initial snapshot (``{"messages": [...],
                "cursor": N}``) to seed the projection before folding live
                events. When omitted, the view starts empty and builds up from
                the stream.
            max_tracked_runs: Cap on tracked finished runs (LRU) for
                long-lived sessions; active streams are never evicted.

        Yields:
            An immutable ``SessionProjectionState`` after the initial snapshot
            (if any) and after every subsequent event.
        """
        from praisonaiagents.gateway import SessionProjection

        proj = SessionProjection(max_tracked_runs=max_tracked_runs)
        if snapshot is not None:
            yield proj.apply_snapshot(snapshot)
        async for event in self.events():
            if event.type == "snapshot":
                state = event.data.get("state")
                if isinstance(state, dict):
                    yield proj.apply_snapshot(state)
                    continue
            yield proj.apply(event)

    async def resync(self, *, since: Optional[int] = None) -> None:
        """Force resynchronization from a cursor (defaults to full resync from 0).

        When ``since`` is provided, reconnects and requests replay starting
        after that cursor. When omitted (``None``), resets to cursor 0 so the
        next reconnect requests ``since=0`` for full replay or snapshot
        recovery.
        """
        target_cursor = 0 if since is None else max(0, since)
        logger.info("Forcing resynchronization (since=%d)", target_cursor)
        
        self._cursor = target_cursor
        self._sequence = target_cursor
        self._expected_sequence = target_cursor + 1 if target_cursor > 0 else 0
        
        # Disconnect and reconnect
        if self._ws:
            await self._ws.close()


async def example_usage():
    """Example usage of the GatewayClient."""
    client = GatewayClient(
        url="ws://localhost:8765",
        agent_id="example-agent",
        reconnect=True,
        backoff=BackoffConfig(initial=1, max=30, jitter=0.2)
    )
    
    # Set up event handlers
    def on_gap(expected: int, received: int):
        print(f"Gap detected: expected {expected}, got {received}")
        # Could trigger resync here if gap is too large
    
    def on_state_change(state: str):
        print(f"Connection state: {state}")
    
    client.on_gap = on_gap
    client.on_state_change = on_state_change
    
    try:
        # Start connection (returns immediately)
        await client.connect()
        
        # Process events
        async for event in client.events():
            print(f"Event: {event.type}, Data: {event.data}")
            
            # Send a response
            if event.type == EventType.MESSAGE:
                await client.send("Got your message!")
    
    finally:
        await client.disconnect()


if __name__ == "__main__":
    asyncio.run(example_usage())
