"""
WebSocket Gateway Server for PraisonAI.

Provides a WebSocket-based gateway for multi-agent coordination,
session management, and real-time communication.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import contextvars
import copy
import functools
import hashlib
import inspect
import logging
import math
import mimetypes
import os
import re
import secrets
import sqlite3
import sys
import time
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
from itertools import chain
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Set, Tuple, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from praisonaiagents import Agent
    from praisonaiagents.scheduler.models import DeliveryTarget
    from praisonaiagents.scheduler.protocols import SessionActivityProtocol

    from ._config_watch import ConfigWatch

from praisonaiagents.agent.launch_security import token_matches
from praisonaiagents.gateway import (
    GatewayConfig,
    MultiChannelGatewayConfig,
    SessionConfig,
    GatewayEvent,
    GatewayMessage,
    EventType,
    OperatorScope,
    PROTOCOL_VERSION,
    MIN_PROTOCOL_VERSION,
    MAX_PROTOCOL_VERSION,
)
from praisonaiagents.gateway.protocols import (
    ConnectErrorCode,
    ConnectRecoveryStep,
    GatewayCloseCode,
    LivenessDecision,
    HelloResult,
    HelloError,
    GATEWAY_PROTOCOL_VERSION,
    MIN_CLIENT_PROTOCOL_VERSION,
    ReloadStatus,
    compute_config_revision,
    HealthPressure,
    evaluate_pressure,
)

# The oldest supported core does not have this event yet.
GATEWAY_DRAINING = getattr(EventType, "GATEWAY_DRAINING", "gateway_draining")

# Upper bound for a single channel bot's stop() during reload or teardown so
# one stuck adapter cannot keep all other channels down.
_BOT_STOP_TIMEOUT: float = 5.0

# Live deltas a full /ws client buffer may shed instead of evicting the
# client (Issue #7727). Tool-call argument deltas stay reliable because
# clients assemble them.
_DROPPABLE_TYPES = frozenset({
    EventType.TOKEN_STREAM.value,
    EventType.REASONING_STREAM.value,
    EventType.TOOL_PROGRESS_STREAM.value,
})


def _is_droppable(frame: Dict[str, Any]) -> bool:
    """Return True when ``frame`` may be shed under buffer pressure.

    Only a live delta that carries a sequence number qualifies: the client
    sees the gap and resyncs. An unsequenced delta stays reliable.
    """
    event_type = frame.get("type")
    event_type = getattr(event_type, "value", event_type)
    if event_type not in _DROPPABLE_TYPES:
        return False
    return frame.get("seq") is not None or frame.get("sequence") is not None


try:  # Trusted-proxy ingress attribution (Issue #5312); optional at import time.
    from praisonaiagents.gateway.protocols import (
        resolve_ingress_attribution,
        parse_forwarded_for,
    )
except ImportError:  # pragma: no cover - core predates ingress attribution
    resolve_ingress_attribution = None  # type: ignore[assignment]
    parse_forwarded_for = None  # type: ignore[assignment]

try:  # Trusted-proxy operator authentication (Issue #8279); optional at import time.
    from praisonaiagents.gateway.protocols import (
        resolve_trusted_proxy_auth,
        OperatorPrincipal,
    )
except ImportError:  # pragma: no cover - core predates trusted-proxy auth
    resolve_trusted_proxy_auth = None  # type: ignore[assignment]
    OperatorPrincipal = None  # type: ignore[assignment]

try:  # Server→client interactive request/reply over the transport (Issue #5351).
    from praisonaiagents.gateway.protocols import (
        GatewayServerRequest,
        GatewayServerReply,
    )
except ImportError:  # pragma: no cover - core predates the request channel
    GatewayServerRequest = None  # type: ignore[assignment]
    GatewayServerReply = None  # type: ignore[assignment]

try:  # Central registry-driven authorization guard (Issue #5166).
    from praisonaiagents.gateway.protocols import (
        authorize_method,
        GatewayUnauthorized,
    )
except ImportError:  # pragma: no cover - core predates the central guard
    authorize_method = None  # type: ignore[assignment]

    class GatewayUnauthorized(PermissionError):  # type: ignore[no-redef]
        def __init__(self, method=None, required=None):
            self.method = method
            self.required = required
            super().__init__("insufficient scope")

try:  # Scoped-stop primitive (Issue #5129); optional at import time.
    from praisonaiagents.gateway.protocols import StopScope, StopResult
except Exception:  # pragma: no cover - only when core predates scoped stop
    # Core installs older than the scoped-stop vocabulary (the dependency floor
    # ``praisonaiagents>=1.6.152`` admits them) lack these symbols. Fall back to
    # a dependency-free local mirror so ``/stop all`` / ``/cancel`` still drain
    # the backlog instead of failing the gateway import outright.
    from enum import Enum as _Enum
    from dataclasses import dataclass as _dataclass

    class StopScope(str, _Enum):  # type: ignore[no-redef]
        TURN = "turn"
        SESSION = "session"

        @classmethod
        def coerce(cls, value, default=None):
            fallback = cls.TURN if default is None else default
            if isinstance(value, cls):
                return value
            if isinstance(value, bool):
                return cls.SESSION if value else cls.TURN
            if value is None:
                return fallback
            try:
                return cls(str(value).strip().lower())
            except ValueError:
                return fallback

    @_dataclass(frozen=True)
    class StopResult:  # type: ignore[no-redef]
        scope: "StopScope"
        turn_aborted: bool
        pending_cancelled: int = 0

        def to_dict(self):
            return {
                "scope": self.scope.value,
                "turn_aborted": self.turn_aborted,
                "pending_cancelled": self.pending_cancelled,
            }

from praisonaiagents.session.protocols import SessionStoreProtocol
from praisonaiagents.session.store import DefaultSessionStore

logger = logging.getLogger(__name__)
_active_stream_turn = contextvars.ContextVar("praisonai_gateway_stream_turn", default=None)


from .unicode_utils import safe_log_message
from .supervisor import ChannelState, ChannelSupervisor
from .vitals import RuntimeVitals


class _UnknownSessionAgent(ValueError):
    """A confined client cannot resume a record without agent identity."""


class _SessionNotOwned(_UnknownSessionAgent):
    """The session was created under another operator credential."""


class _HookRouteChanged(RuntimeError):
    pass


class _HookTurnInterrupted(RuntimeError):
    pass


class _HookSessionBindingError(ValueError):
    """The configured hook session could not be established."""


def _token_principal(token: Optional[str]) -> Optional[str]:
    """Stable, non-secret id of an operator credential (same form as the API's)."""
    return "token:" + hashlib.sha256(token.encode("utf-8")).hexdigest()[:16] if token else None


def _installed_gateway_version() -> str:
    """Return the installed ``praisonai-bot`` version, not a hardcoded literal.

    Automated version/upgrade checks read this off ``/info`` and the MCP
    ``serverInfo``; a hardcoded constant (#5363) actively misled them. Prefer
    the packaged ``_version.py`` and fall back to installed metadata.
    """
    try:
        from praisonai_bot._version import __version__ as _v
        if _v:
            return str(_v)
    except Exception:
        pass
    try:
        from importlib.metadata import version as _pkg_version
    except ImportError:  # pragma: no cover - py<3.8
        from importlib_metadata import version as _pkg_version  # type: ignore
    try:
        return _pkg_version("praisonai-bot")
    except Exception:
        return "0.0.0"


# Per-platform token env-var fallbacks used by the generic channel-launch path
# (Issue #3578). Channels whose credentials live in the environment rather than
# gateway.yaml (email/AgentMail/Linear) resolve their token from the first env
# var present here, preserving the behaviour of the previous hand-written
# ``_create_bot`` dispatch. Tried in order.
_TOKEN_FALLBACK_ENV: Dict[str, tuple] = {
    "linear": ("LINEAR_OAUTH_TOKEN", "LINEAR_API_KEY"),
    "email": ("EMAIL_APP_PASSWORD",),
    "agentmail": ("AGENTMAIL_API_KEY",),
}


# WebSocket close code for a slow-consumer eviction. 1013 ("Try Again Later")
# is the closest standard code for a server that is shedding a client it cannot
# keep up with; the structured GatewayCloseCode.SLOW_CONSUMER reason travels in
# the close ``reason`` so clients can branch deterministically.
SLOW_CONSUMER_CLOSE_CODE = 1013

# WebSocket close code used when a session is force-closed because the shared
# gateway secret it authenticated under was rotated/revoked. 4001 is in the
# private-use (4000–4999) range reserved for application-defined codes; the
# structured GatewayCloseCode.CREDENTIALS_ROTATED reason travels in the close
# ``reason`` so clients can branch deterministically and re-authenticate.
CREDENTIALS_ROTATED_CLOSE_CODE = 4001

# WebSocket close code used when a session is reaped for missing too many
# application-level heartbeats (Issue #2798/#3911). 4002 is in the private-use
# (4000-4999) range reserved for application-defined codes; the structured
# GatewayCloseCode.LIVENESS_TIMEOUT reason travels in the close ``reason`` so a
# client can branch deterministically and reconnect (its own watchdog usually
# force-reconnects first).
LIVENESS_TIMEOUT_CLOSE_CODE = 4002


class _ChannelBotOS:
    """Minimal ``BotOS``-shaped view over the gateway's channel bots.

    Issue #2624: the gateway owns a flat ``{channel_name: bot}`` registry
    rather than a :class:`~praisonai.bots.botos.BotOS`, but the resilient
    :class:`~praisonai.bots.delivery.DeliveryRouter` only needs ``get_bot`` /
    ``list_bots``. This thin adapter exposes exactly that surface — with the
    same case-insensitive lookup the gateway's own ``_deliver_*`` paths used —
    so the scheduled/hook delivery path can reuse the router unchanged.
    """

    def __init__(
        self, channel_bots: Dict[str, Any], hook_runner: Optional[Any] = None,
    ) -> None:
        self._channel_bots = channel_bots
        # #6140: zero-arg factory so the router can fire MESSAGE_UNDELIVERED
        # on the gateway's outbound hooks (None → no hook runner, as before).
        self._hook_runner = hook_runner

    def _get_hook_runner(self) -> Optional[Any]:
        return self._hook_runner() if self._hook_runner is not None else None

    def list_bots(self) -> List[str]:
        return list(self._channel_bots.keys())

    def get_bot(
        self, platform: str, *, account: Optional[str] = None
    ) -> Optional[Any]:
        if "/" in platform and account is None:
            plat, acct = platform.split("/", 1)
            return self.get_bot(plat.strip(), account=acct.strip() or None)

        if account:
            plat_low = platform.strip().lower()
            account = account.strip().lower()
            qualified = f"{plat_low}/{account}"
            matches = [
                name for name, bot in self._channel_bots.items()
                if name.lower() in (account, qualified)
                and str(getattr(bot, "platform", None) or plat_low).lower() == plat_low
            ]
            if len(matches) > 1:
                logger.warning(
                    "Ambiguous account target '%s': channels %s share that name; rename one",
                    qualified, ", ".join(matches),
                )
                return None
            # A channel may itself be called ``team/work``: its exact name still
            # reaches it although "team" is not its platform.
            return next(
                (bot for name, bot in self._channel_bots.items()
                 if name.lower() == (matches[0].lower() if matches else qualified)),
                None,
            )

        # The exact channel name wins: ``telegram:<chat>`` keeps reaching the
        # channel named "telegram" after a sibling such as "tg_work" is added.
        bot = self._channel_bots.get(platform)
        if bot is not None:
            return bot
        plat_low = platform.lower()
        # Case-insensitive channel-name lookup mirrors the gateway's prior lookup
        # so a configured "Telegram" resolves a "telegram" target and vice versa.
        for name, candidate in self._channel_bots.items():
            if name.lower() == plat_low:
                return candidate
        # No channel has that name: accept it as a platform only when a single
        # channel runs on it, never guessing between accounts (#7863).
        plat_matches = [
            (name, candidate)
            for name, candidate in self._channel_bots.items()
            if str(getattr(candidate, "platform", "") or "").lower() == plat_low
        ]
        if len(plat_matches) > 1:
            names = ", ".join(name for name, _ in plat_matches)
            logger.warning(
                "Ambiguous platform target '%s': multiple channels configured "
                "(%s); specify '<platform>/<channel_name>' or the channel name",
                platform,
                names,
            )
            return None
        if len(plat_matches) == 1:
            return plat_matches[0][1]
        return None


@dataclass(frozen=True)
class _DeliverySessionActivity:
    busy: bool
    gap: Optional[float]

    def is_session_busy(self, session_id: str) -> bool:
        return self.busy

    def seconds_since_activity(self, session_id: str) -> Optional[float]:
        return self.gap


def _routing_bot_account(bot: Any) -> Optional[str]:
    """Match route bindings against the platform identity, not the storage label."""
    user_id = getattr(getattr(bot, "bot_user", None), "user_id", None)
    return str(user_id) if user_id is not None else None


def _delivery_text_digest(text: str) -> str:
    """Short, stable digest of a delivery body for idempotency keys.

    Issue #2624: hook replies and scheduler notices carry only the target and
    text (no run key), so a crash-and-resume that re-fires the *same*
    result to the *same* target produces the same key and is deduplicated by
    the router's bounded LRU, preventing a double-post. A genuinely different
    result (different text) yields a different key and is delivered.
    """
    import hashlib

    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:16]


# Issue #5802: safe, user-facing text per wire error code (never raw ``str(e)``).
_TURN_ERROR_MESSAGES = {
    "rate_limit": "Rate limited by the model provider. Please retry shortly.",
    "overloaded": "The model provider is overloaded. Please retry shortly.",
    "transient": "A temporary error occurred. Please retry.",
    "idle_timeout": "The model provider stopped responding. Please retry.",
    "context_overflow": "The conversation is too long for the model. Start a new chat.",
    "billing": "The model provider account is out of credit.",
    "auth": "The model provider rejected the credentials.",
    "auth_permanent": "The model provider rejected the credentials.",
    "model_not_found": "The configured model is not available.",
    "timeout": "The turn reached its time limit before it finished.",
    "cancelled": "The turn was cancelled before it finished.",
}
_RETRYABLE_TURN_ERRORS = frozenset({"rate_limit", "overloaded", "transient", "idle_timeout"})

# Upper bound on a ``/hooks/<path>`` request body. A signed hook reads the body
# before any credential is proven, so it must be bounded (GitHub caps webhook
# payloads at 25 MB).
_HOOK_MAX_BODY_BYTES = 25 * 1024 * 1024
_MAX_HOOK_RECEIPTS = 1000
# Fields of a hook result that a repeated request may see: no message, reply or error text.
_HOOK_RECEIPT_FIELDS = ("action", "agent", "session", "delivered", "execution_session")
_MAX_HOOK_RECEIPT_TEXT = 1024  # A session key comes from the payload; a longer value is left out.


async def _reserve_sqlite_hook(store, key: str, current=None):
    """Check route or session ownership, telling the caller whether this claim is new."""
    claim = asyncio.create_task(asyncio.to_thread(store._reserve_with_stamp, key))
    keep = False
    try:
        stamp, receipt = await asyncio.shield(claim)
        keep = current is None or current(stamp is not None)
        return (stamp, receipt) if keep else None
    finally:
        if not keep:
            # Cancellation cannot stop a thread waiting for a SQLite writer.
            # Release only a new claim, never a duplicate or replacement lease.
            try:
                stamp, _ = await claim
                if stamp is not None:
                    await asyncio.to_thread(store.release, key, reserved_at=stamp)
            except (sqlite3.Error, OSError):
                logger.warning("Could not settle interrupted hook reservation")


async def _hook_store_call(store, operation: str, key: str, current=None):
    """SQLite can wait for another writer; memory reservations stay on the loop."""
    from ..bots._idempotency import SqliteIdempotencyStore

    method = getattr(store, operation)
    if isinstance(store, SqliteIdempotencyStore):
        if operation == "reserve":
            claim = await _reserve_sqlite_hook(store, key, current)
            return None if claim is None else claim[0] is not None
        return await asyncio.to_thread(method, key)
    return method(key)


def _turn_error_payload(exc: BaseException) -> Dict[str, Any]:
    """Project a failed turn's exception onto a stable wire error envelope.

    Issue #5802: reuses the core classifiers so clients get a machine-readable
    ``code``, ``retryable`` and provider ``retry_after_seconds`` instead of a
    bare ``"Error: <str>"``. Unknown failures map to ``"internal"``.
    """
    carried = getattr(exc, "_turn_error_payload", None)
    if carried is not None:  # made in the process where the turn ran (#8580)
        return carried

    from praisonaiagents.errors import BudgetExceededError, PraisonAIError
    from praisonaiagents.llm.error_classifier import (
        ErrorCategory, classify_error, extract_retry_after,
    )

    from ..bots._turn_outcome import may_repeat

    kind = getattr(exc, "error_category", None) if isinstance(exc, PraisonAIError) else None
    if isinstance(exc, InterruptedError):  # stopped or out of time: its tools may have run
        code, retryable = "timeout" if str(exc).endswith("timeout") else "cancelled", False
    elif kind and kind != "unknown":
        code = kind
        retryable = bool(exc.is_retryable)
    else:
        code = {
            ErrorCategory.RATE_LIMIT: "rate_limit",
            ErrorCategory.CONTEXT_LIMIT: "context_overflow",
            ErrorCategory.AUTH: "auth",
            ErrorCategory.INVALID_REQUEST: "invalid_request",
            ErrorCategory.TRANSIENT: "transient",
        }.get(classify_error(exc), "internal")
        retryable = code in _RETRYABLE_TURN_ERRORS
    message = _TURN_ERROR_MESSAGES.get(code)
    if isinstance(exc, BudgetExceededError):  # its own limit, not the provider's account
        message = "The agent has reached its budget."
    elif retryable and not may_repeat(exc):  # a second try would repeat what its tools did
        retryable, message = False, None
    # Export the provider's full wait: the default 300s backoff cap would make
    # clients retry before the provider allows it.
    retry_after = extract_retry_after(exc, cap_seconds=math.inf) if retryable else None
    return {
        "code": code,
        "retryable": retryable,
        "retry_after_seconds": math.ceil(retry_after) if retry_after else None,
        "message": message or "The agent failed to complete this turn.",
    }


def _gateway_memory_user_id(agent_id: str) -> str:
    """Stable memory identity for a gateway agent (Issue #6033).

    The core gives ``memory=`` without a ``user_id`` a random per-instance id,
    so a gateway that rebuilds agents on every boot, reload and channel clone
    would write to a fresh store each time. Derive the id from the configured
    agent id instead; characters FileMemory rejects in a directory name are
    replaced, plus a short hash of the original id when anything was replaced
    so ids like ``support.bot`` and ``support_bot`` stay distinct.
    """
    raw = str(agent_id)
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", raw)
    if safe != raw:
        safe += "-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return "gateway-" + safe


def _with_memory_user_id(memory: Any, user_id: str) -> Any:
    """Add ``user_id`` to a YAML ``memory:`` value that does not set one.

    ``True``, a preset name (``"sqlite"``, ``"history"``, ...) and a dict
    without ``user_id`` become the equivalent dict carrying ``user_id``. An
    explicit ``user_id``, a disabled memory and any other value (e.g. a URL)
    are returned unchanged.
    """
    if not memory:
        return memory
    if memory is True:
        return {"user_id": user_id}
    if isinstance(memory, dict):
        return memory if memory.get("user_id") else {**memory, "user_id": user_id}
    if isinstance(memory, str):
        from praisonaiagents.config.presets import MEMORY_PRESETS

        preset = MEMORY_PRESETS.get(memory.strip().lower())
        if preset is not None:
            return {**preset, "user_id": user_id}
    return memory


def _apply_bot_loop_config(config_kwargs: Dict[str, Any], ch_cfg: Mapping[str, Any]) -> None:
    """Fold a channel's ``allow_bots`` / ``bot_loop_protection`` into BotConfig.

    Issue #5062: mirrors how ``unknown_user_policy`` is wired from ``gateway.yaml``.
    ``allow_bots`` (bool, string, or 0/1) opts the channel into bot-authored
    inbound messages; ``bot_loop_protection`` is a dict passed through untouched
    so the adapter can build a ``BotLoopGuard`` from it. Both are only set when
    present, so a channel that declares neither is byte-for-byte unchanged.
    """
    _raw_allow_bots = ch_cfg.get("allow_bots")
    if _raw_allow_bots is not None:
        if isinstance(_raw_allow_bots, str):
            allow_bots = _raw_allow_bots.strip().lower() in ("1", "true", "yes", "on")
        else:
            allow_bots = bool(_raw_allow_bots)
        config_kwargs["allow_bots"] = allow_bots
    _raw_loop = ch_cfg.get("bot_loop_protection")
    if isinstance(_raw_loop, dict):
        config_kwargs["bot_loop_protection"] = dict(_raw_loop)


def _apply_session_settings(config_kwargs: Dict[str, Any], ch_cfg: Mapping[str, Any]) -> None:
    """Hand a channel's ``session:`` block to ``build_session_manager``.

    BotConfig has no field for it, so it travels in reserved metadata. An
    omitted or null block keeps the defaults. An empty mapping is explicit.
    """
    session = ch_cfg.get("session")
    if session is None:
        return

    from praisonai_bot.bots._session import _GATEWAY_CHANNEL_SESSION_METADATA_KEY

    if ch_cfg.get("max_history") is not None:  # the older place of this key, which wins
        session = {**session, "max_history": ch_cfg["max_history"]}
    config_kwargs["metadata"] = {
        **(config_kwargs.get("metadata") or {}),
        _GATEWAY_CHANNEL_SESSION_METADATA_KEY: session,
    }


def _should_bypass_loopback_auth(
    bind_host: Optional[str],
    client_host: Optional[str],
    request_headers,
    *,
    allow_env: Optional[str] = None,
) -> bool:
    """Decide whether a request qualifies for the loopback dev auth bypass.

    Permissive by default when the gateway is bound to a loopback interface
    (``127.0.0.1``/``localhost``/``::1``), matching the "loopback permissive,
    external strict" design intent (#1506): a fresh ``python app.py`` on
    localhost should serve the dashboard and APIs in the browser without
    copying a token. Externally bound gateways (``0.0.0.0``, LAN IPs) stay
    strict and always require auth.

    The bypass additionally requires the request to originate from localhost
    with no proxy headers present, so a proxied/forwarded request can never
    inherit loopback trust.

    ``ALLOW_LOOPBACK_BYPASS`` (passed via ``allow_env``) is an explicit
    override:
      - ``true``/``1``/``yes`` force-enables the bypass regardless of bind host
      - ``false``/``0``/``no`` force-disables it even on a loopback bind

    Args:
        bind_host: Interface the gateway is bound to.
        client_host: Remote address of the incoming request.
        request_headers: Mapping-like request headers (supports ``in``).
        allow_env: Value of ``ALLOW_LOOPBACK_BYPASS`` (defaults to the env var).
    """
    from .origin_check import is_loopback

    if allow_env is None:
        allow_env = os.environ.get("ALLOW_LOOPBACK_BYPASS", "")
    allow_env = (allow_env or "").strip().lower()

    if allow_env in ("false", "0", "no"):
        return False
    if allow_env not in ("true", "1", "yes"):
        # Not explicitly set: default to permissive only when the gateway
        # itself is bound to a loopback interface.
        if not is_loopback(bind_host or ""):
            return False

    # The client must itself be a loopback peer. Use ``is_loopback`` (not an
    # exact-string match) so semantically-loopback addresses such as
    # ``127.0.0.2``, ``127.255.255.255`` or the expanded IPv6 form
    # ``0:0:0:0:0:0:0:1`` are accepted too — otherwise a fresh local request
    # from one of those peers would wrongly get a 401 (Greptile #2945).
    if not is_loopback(client_host or ""):
        return False
    # Reject if proxy headers are present (indicates request went through proxy)
    if _has_forwarding_headers(request_headers):
        return False
    # A browser page on another site (foreign Origin) or a DNS-rebound name
    # (foreign Host) reaches 127.0.0.1 from a loopback peer too; only requests
    # that name this machine keep the no-token mode.
    from praisonaiagents.agent.origin_guard import is_loopback_request

    return is_loopback_request(request_headers, check_host="host" in request_headers)


# Headers a local reverse proxy adds when relaying a remote client. A
# loopback peer carrying any of them is not a direct local connection.
_FORWARDING_HEADERS = ("x-forwarded-for", "forwarded", "x-real-ip", "via", "x-forwarded-host")


def _has_forwarding_headers(headers: Any) -> bool:
    """Return True when ``headers`` show the request came through a proxy."""
    return any(h in headers for h in _FORWARDING_HEADERS)


class _ClientConn:
    """Per-connection outbound delivery with a bounded buffer.

    Each connected client gets its own bounded send queue drained by a
    dedicated task. This isolates the shared broadcast path so one slow,
    stalled, or half-open consumer cannot apply backpressure to (head-of-line
    block) delivery to healthy clients, and bounds how much can accumulate for
    any single client.

    ``offer`` is non-blocking: it admits a frame only if doing so keeps the
    client within both the queued-frame and buffered-byte ceilings. When a
    frame cannot be admitted the client is a genuine slow consumer and the
    caller evicts it with a typed ``SLOW_CONSUMER`` reason.

    Backwards compatibility: when ``max_buffered_bytes <= 0`` and
    ``max_queued_frames <= 0`` the bounds are disabled and ``offer`` always
    admits, preserving best-effort delivery.
    """

    __slots__ = (
        "ws",
        "client_id",
        "max_buffered_bytes",
        "max_queued_frames",
        "_queue",
        "buffered_bytes",
        "_task",
        "_closed",
        "shed_frames",
    )

    def __init__(
        self,
        ws: Any,
        client_id: str,
        max_buffered_bytes: int,
        max_queued_frames: int,
    ) -> None:
        self.ws = ws
        self.client_id = client_id
        self.max_buffered_bytes = max(0, int(max_buffered_bytes))
        self.max_queued_frames = max(0, int(max_queued_frames))
        # Unbounded asyncio.Queue; the ceilings are enforced in ``offer`` so we
        # never block the producer (the shared broadcast loop).
        self._queue: asyncio.Queue = asyncio.Queue()
        self.buffered_bytes = 0
        self._task: Optional[asyncio.Task] = None
        self._closed = False
        self.shed_frames = 0

    @staticmethod
    def _frame_size(data: Any) -> int:
        """Approximate the wire size of a frame for byte accounting."""
        try:
            import json

            return len(json.dumps(data, default=str).encode("utf-8"))
        except Exception:
            return 0

    def start(self) -> None:
        """Start the background drain task for this connection."""
        if self._task is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Sync client registration (e.g. unit tests) — no running loop yet.
            # The drain task is started lazily on the first ``offer`` once the
            # gateway event loop is running, so no frames are lost.
            return
        self._task = loop.create_task(self._drain())

    def offer(self, data: Any, *, droppable: bool = False) -> bool:
        """Try to enqueue a frame within the configured bounds.

        Returns ``True`` if the frame was admitted, ``False`` if admitting it
        would exceed a ceiling (the caller should evict this slow consumer).

        A ``droppable`` frame (a live delta) that would exceed a ceiling is
        shed instead: it is counted in ``shed_frames`` and ``True`` is
        returned so the client stays connected. Its sequence number is never
        delivered, so the client's gap detection triggers a resync. A frame
        too large for the byte ceiling on its own is never shed: it could
        never be delivered, so it is rejected like a reliable frame.
        """
        size = self._frame_size(data)
        oversized = self.max_buffered_bytes > 0 and size > self.max_buffered_bytes
        if droppable and not oversized and not self._closed and not self._admits(size):
            self.shed_frames += 1
            logger.debug(
                "Shed droppable frame for slow client %s (total shed=%d)",
                self.client_id,
                self.shed_frames,
            )
            return True
        return self._offer(data, size)

    def _admits(self, size: int) -> bool:
        """Return whether a frame of ``size`` bytes fits within the ceilings.

        Allows at least one in-flight frame so a single payload that fits the
        byte ceiling is never spuriously rejected, but rejects a single frame
        that already exceeds the ceiling on its own.
        """
        if self.max_queued_frames > 0 and self._queue.qsize() >= self.max_queued_frames:
            return False
        if self.max_buffered_bytes > 0 and (
            size > self.max_buffered_bytes
            or (
                self.buffered_bytes + size > self.max_buffered_bytes
                and self._queue.qsize() > 0
            )
        ):
            return False
        return True

    def _offer(self, data: Any, size: Optional[int] = None) -> bool:
        if self._closed:
            return False
        # Lazily start the drain task. When a client is registered from a
        # synchronous context (e.g. ``add_client`` before the event loop is
        # running) ``start()`` cannot schedule the drain and leaves ``_task``
        # as ``None``. ``offer`` always runs on the event loop in production,
        # so starting here guarantees queued frames are drained rather than
        # accumulating silently until the client is spuriously evicted.
        if self._task is None:
            self.start()
        if size is None:
            size = self._frame_size(data)
        if not self._admits(size):
            return False
        self._queue.put_nowait((data, size))
        self.buffered_bytes += size
        return True

    async def _drain(self) -> None:
        """Drain queued frames to the websocket one at a time."""
        try:
            while True:
                data, size = await self._queue.get()
                if data is None:  # sentinel: stop draining
                    self._queue.task_done()
                    break
                try:
                    await self.ws.send_json(data)
                except Exception as e:
                    logger.error(
                        f"Send error to client {self.client_id}: {e}"
                    )
                    # The transport is broken; mark closed so subsequent
                    # ``offer`` calls are rejected instead of silently
                    # enqueueing frames into a queue with no live consumer.
                    self._closed = True
                    self._queue.task_done()
                    break
                finally:
                    self.buffered_bytes = max(0, self.buffered_bytes - size)
                self._queue.task_done()
        except asyncio.CancelledError:  # pragma: no cover - shutdown path
            raise

    async def close(self) -> None:
        """Stop the drain task and release accounting state."""
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put_nowait((None, 0))
        except Exception:
            pass
        task = self._task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=1.0)
            except Exception:
                task.cancel()
        self.buffered_bytes = 0


class _QueuedTurn(str):
    """Inbox text with the client's ``request_id`` (Issue #7076) and files (#7100).

    Stays a plain ``str`` for every existing inbox consumer, so the final
    frame can be tagged and cached for replay on a deduped resend.
    """

    request_id: Optional[str] = None
    receipt: Optional["_RequestReceipt"] = None
    message_id: Optional[str] = None  # its entry in the session's messages (#8580)
    # Issue #7100: a snapshot saves only the text, so a restart drops these.
    attachments: Optional[List["_InlineFile"]] = None


@dataclass(frozen=True)
class _InlineFile:
    """A checked file from a ``message`` frame (Issue #7100)."""

    label: str  # the client's name, cleaned for the message text; never a path
    suffix: str
    data: bytes = field(repr=False)

    def digest(self) -> bytes:
        head = f"{self.label}\n{self.suffix}\n".encode("utf-8", "replace")
        return hashlib.sha256(head + self.data).digest()


class _AttachmentRefused(ValueError):
    """The files of a ``message`` frame cannot be accepted."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _async_turn_entry(agent: Any) -> Any:
    """Return the agent's native async entry point, or ``None`` if it has none."""
    for name in ("arun", "achat"):
        fn = getattr(agent, name, None)
        if fn is not None and asyncio.iscoroutinefunction(fn):
            return fn
    return None


def _takes_attachments(agent: Any) -> bool:
    """Whether the entry point that runs this agent's turns accepts files."""
    from ..bots._outbound_media import _accepts_kwarg

    fn = _async_turn_entry(agent) or getattr(agent, "chat", None)
    if fn is None or not _accepts_kwarg(fn, "attachments"):
        return False
    # Two kinds accept any keyword but would lose the files: an agent that runs
    # on a managed backend, and a team. A team's module is loaded if one exists.
    if getattr(agent, "backend", None) is not None:
        return False
    team = getattr(sys.modules.get("praisonaiagents.agents.agents"), "AgentTeam", None)
    return team is None or not isinstance(agent, team)


def _mime_allowed(mime: Optional[str], allowed: List[str]) -> bool:
    """Match an exact type (``application/pdf``) or a prefix (``image/``).

    ``audio/x-wav`` and ``audio/wav`` are the same type.
    """
    if not allowed:
        return True
    mime = (mime or "").lower().replace("/x-", "/")
    return any(
        mime == entry or (entry.endswith("/") and mime.startswith(entry))
        for entry in (item.strip().lower().replace("/x-", "/") for item in allowed)
    )


def _inline_suffix(filename: str, mime: str, allowed: List[str]) -> str:
    """Pick the extension, by which the agent decides how to read the file.

    The client's own is used if it is plain and does not get around the list of
    allowed types; otherwise the one of the declared type.
    """
    suffix = os.path.splitext(filename[-20:])[1].lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,16}", suffix):
        return mimetypes.guess_extension(mime, strict=False) or ".bin"
    guessed = mimetypes.guess_type(f"file{suffix}", strict=False)[0]
    if _mime_allowed(guessed, allowed):
        return suffix
    # Older Pythons know neither the type nor the extension of some formats.
    return mimetypes.guess_extension(mime, strict=False) or (".bin" if guessed else suffix)


def _read_inline_files(raw: Any, config: Any, max_bytes: int) -> List[_InlineFile]:
    """Check and decode the ``attachments`` of a ``message`` frame.

    ``max_bytes`` is 0 when the agent takes no files. Raises
    :class:`_AttachmentRefused`.
    """
    if not max_bytes:
        raise _AttachmentRefused(
            "attachments_unsupported",
            "This gateway does not accept attachments. Send the message again without them.",
        )
    from praisonaiagents.gateway.protocols import AttachmentRef, FrameDecodeError

    from ..bots._media import sticker_label_part

    if not isinstance(raw, list):
        raise _AttachmentRefused("attachment_invalid", "attachments must be a list")
    if len(raw) > config.max_attachments:
        raise _AttachmentRefused(
            "too_many_attachments", f"At most {config.max_attachments} attachments per message"
        )
    files = []
    for item in raw:
        try:
            ref = AttachmentRef.from_dict(item)
        except FrameDecodeError as exc:
            raise _AttachmentRefused("attachment_invalid", str(exc)[:200]) from None
        # Cut first: the cleaning goes through a name character by character.
        label = sticker_label_part(ref.filename[:1000], limit=100) or "file"
        if ref.ref_id is not None:
            raise _AttachmentRefused(
                "attachment_ref_unsupported",
                f"{label}: this gateway stores no files; send 'data' instead of 'ref_id'",
            )
        mime = ref.mime.split(";", 1)[0].strip().lower()
        if not _mime_allowed(mime, config.allowed_types):
            raise _AttachmentRefused(
                "attachment_type_not_allowed", f"{label}: this file type is not allowed"
            )
        try:
            # Not ``ref.data``, which turns a number into a string.
            data = base64.b64decode(item["data"], validate=True)
        except (TypeError, ValueError):
            raise _AttachmentRefused(
                "attachment_invalid", f"{label}: 'data' is not valid base64"
            ) from None
        if not data:
            raise _AttachmentRefused("attachment_invalid", f"{label}: the file is empty")
        if len(data) > max_bytes:
            raise _AttachmentRefused(
                "attachment_too_large", f"{label}: a file may have at most {max_bytes} bytes"
            )
        files.append(
            _InlineFile(label, _inline_suffix(ref.filename, mime, config.allowed_types), data)
        )
    return files


def _write_inline_files(files: List[_InlineFile], paths: List[str]) -> None:
    from ..bots._media import cache_inbound_media

    for file in files:
        # The size was checked on arrival, against the limit of that time.
        paths.append(cache_inbound_media(
            file.data, kind="document", max_bytes=len(file.data), filename=f"file{file.suffix}",
        ))


def _remove_inline_files(paths: List[str]) -> None:
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass  # the agent has moved or deleted it
        except OSError as exc:
            logger.warning("Could not delete the temporary file %s: %s", path, exc)


@dataclass
class _QueuedHookTurn:
    invoke: Callable[[Any], Awaitable[tuple[Any, bool]]]
    completion: asyncio.Future
    context: contextvars.Context
    controller: Any = None
    task: Optional[asyncio.Task] = None


_MAX_HOOK_SESSION_PENDING = 32
_MAX_REQUEST_ID_LENGTH = 256
_MAX_REQUEST_RECEIPTS = 128


@dataclass
class _RequestReceipt:
    fingerprint: str
    principal: Optional[str] = None
    cursor: Optional[int] = None
    recording: asyncio.Event | None = field(default=None, repr=False, compare=False)


@dataclass
class GatewaySession:
    """A gateway session tracking a conversation between client and agent."""
    
    _session_id: str
    _agent_id: str
    _client_id: Optional[str] = None
    _is_active: bool = True
    _created_at: float = field(default_factory=time.time)
    _last_activity: float = field(default_factory=time.time)
    _state: Dict[str, Any] = field(default_factory=dict)
    _messages: List[GatewayMessage] = field(default_factory=list)
    _max_messages: int = 1000
    _event_cursor: int = 0  # Monotonic cursor for event replay
    _events: List[GatewayEvent] = field(default_factory=list)  # Event history for replay
    _request_receipts: Dict[str, _RequestReceipt] = field(default_factory=dict, init=False, repr=False)
    _was_resumed: bool = False  # Track if session was resumed from persistence
    _sequence: int = 0  # Monotonic sequence number for gap detection
    _protocol_version: int = PROTOCOL_VERSION  # Negotiated protocol version
    _capabilities: List[str] = field(default_factory=list)  # Client-advertised capability tokens
    
    # Stepper & Concurrency logic
    _inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    _hook_placement_id: Optional[str] = None
    _is_executing: bool = False
    _queue_running: bool = False
    _close_when_idle: bool = False
    _resume_deadline: Optional[float] = None
    _pending_client_id: Optional[str] = None
    _pending_handoff: Optional[object] = None
    # Issue #5129: monotonic counter bumped by a SESSION-scoped stop. The queue
    # worker snapshots it right after dequeuing a message and re-checks it after
    # admission/executor placement; a mismatch means a session stop landed in the
    # dequeue-to-registration gap, so the already-dequeued message is dropped
    # rather than executed after the user cancelled it.
    _stop_epoch: int = 0
    # Issue #5129: ``True`` only while a message has been dequeued from ``_inbox``
    # but its turn is not yet registered/dispatched (the race window). A SESSION
    # stop counts this in-flight-but-unstarted message toward ``pending_cancelled``.
    _inflight_unstarted: bool = False
    # Issue #8580: ``message_id`` of the message whose turn runs, so an isolated
    # turn gets the history before it and not the messages queued after it.
    _turn_message_id: Optional[str] = None
    # Issue #3379: for channel-originated sessions (e.g. a Telegram user), the
    # ``"channel:target"`` address to proactively notify if an in-flight turn is
    # interrupted by a gateway restart. ``None`` for direct-client sessions,
    # which resume on reconnect and need no server-initiated channel notice.
    _channel_target: Optional[str] = None
    # Issue #5997: ``SessionVisibility`` value. ``private`` keeps today's 1:1
    # owner binding; ``shared``/``read_only`` let other clients attach.
    _visibility: str = "private"
    # Operator credential that created the session (``_token_principal``);
    # ``None`` when no operator scope policy is set (one operator).
    _owner: Optional[str] = None
    
    @property
    def session_id(self) -> str:
        return self._session_id
    
    @property
    def agent_id(self) -> Optional[str]:
        return self._agent_id
    
    @property
    def client_id(self) -> Optional[str]:
        return self._client_id

    @property
    def channel_target(self) -> Optional[str]:
        """``"channel:target"`` to notify on restart, or ``None`` (Issue #3379)."""
        return self._channel_target
    
    @property
    def is_active(self) -> bool:
        return self._is_active
    
    @property
    def created_at(self) -> float:
        return self._created_at
    
    @property
    def last_activity(self) -> float:
        return self._last_activity
    
    @property
    def protocol_version(self) -> int:
        """The protocol version negotiated during the handshake."""
        return self._protocol_version
    
    @property
    def capabilities(self) -> List[str]:
        """Capability tokens advertised by the client during the handshake."""
        return list(self._capabilities)
    
    def get_state(self) -> Dict[str, Any]:
        return dict(self._state)
    
    def set_state(self, key: str, value: Any) -> None:
        self._state[key] = value
        self._last_activity = time.time()
    
    def add_message(self, message: GatewayMessage) -> None:
        self._messages.append(message)
        self._last_activity = time.time()
        if self._max_messages > 0 and len(self._messages) > self._max_messages:
            self._messages = self._messages[-self._max_messages:]
    
    def get_messages(self, limit: Optional[int] = None) -> List[GatewayMessage]:
        if limit:
            return list(self._messages[-limit:])
        return list(self._messages)
    
    def close(self) -> None:
        self._is_active = False
    
    def add_event(self, event: GatewayEvent) -> int:
        """Add an event and return its cursor position."""
        self._event_cursor += 1
        self._sequence += 1
        event.data['cursor'] = self._event_cursor
        event.sequence = self._sequence  # Add sequence for gap detection
        self._events.append(event)
        self._last_activity = time.time()
        # Keep events bounded to prevent unbounded growth
        if len(self._events) > self._max_messages * 2:
            self._events = self._events[-self._max_messages:]
        return self._event_cursor
    
    def get_oldest_cursor(self) -> int:
        """Get the oldest event cursor still retained in the buffer.
        
        When the buffer is empty, returns the current cursor position,
        which correctly indicates that any cursor < _event_cursor would
        require resync (since no events are retained).
        """
        if self._events:
            return self._events[0].data.get('cursor', self._event_cursor)
        return self._event_cursor
    
    def get_events_since(self, cursor: int) -> List[GatewayEvent]:
        """Get events since the given cursor."""
        return [e for e in self._events if e.data.get('cursor', 0) > cursor]
    
    def check_resync_required(self, since_cursor: Optional[int]) -> bool:
        """Check if resync is required based on the requested cursor."""
        if since_cursor is None:
            return False
        oldest_cursor = self.get_oldest_cursor()
        return since_cursor < oldest_cursor
    
    def get_snapshot(self) -> Dict[str, Any]:
        """Get a snapshot of the current session state for resync."""
        return {
            "session_id": self._session_id,
            "agent_id": self._agent_id,
            "state": dict(self._state),
            "messages": [{
                "content": msg.content,
                "sender_id": msg.sender_id,
                "session_id": msg.session_id,
                "message_id": msg.message_id,
                "timestamp": msg.timestamp,
                "metadata": msg.metadata,
            } for msg in self._messages],
            "event_cursor": self._event_cursor,
            "sequence": self._sequence,
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize session to dictionary for persistence."""
        # Drain inbox queue to a list for serialization
        pending_inbox = []
        temp_items = []
        while not self._inbox.empty():
            try:
                item = self._inbox.get_nowait()
                temp_items.append(item)
                pending_inbox.append(item)
            except asyncio.QueueEmpty:
                break
        
        # Put items back into the queue to preserve order
        for item in temp_items:
            self._inbox.put_nowait(item)
        
        return {
            "session_id": self._session_id,
            "agent_id": self._agent_id,
            "client_id": self._client_id,
            "is_active": self._is_active,
            "created_at": self._created_at,
            "last_activity": self._last_activity,
            "state": self._state,
            "messages": [{
                "content": msg.content,
                "sender_id": msg.sender_id,
                "session_id": msg.session_id,
                "message_id": msg.message_id,
                "timestamp": msg.timestamp,
                "metadata": msg.metadata,
            } for msg in self._messages],
            "event_cursor": self._event_cursor,
            "sequence": self._sequence,
            "protocol_version": self._protocol_version,
            "capabilities": list(self._capabilities),
            "events": [e.to_dict() for e in self._events[-100:]],  # Keep last 100 events
            "request_receipts": {
                request_id: {
                    "fingerprint": receipt.fingerprint,
                    "principal": receipt.principal,
                    "cursor": receipt.cursor,
                }
                for request_id, receipt in self._request_receipts.items()
            },
            "pending_inbox": pending_inbox,
            "is_executing": self._is_executing,
            "channel_target": self._channel_target,
            "visibility": self._visibility,
            "owner": self._owner,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any], max_messages: int = 1000) -> 'GatewaySession':
        """Deserialize session from dictionary."""
        session = cls(
            _session_id=data["session_id"],
            _agent_id=data["agent_id"],
            _client_id=data.get("client_id"),
            _is_active=data.get("is_active", True),
            _created_at=data.get("created_at", time.time()),
            _last_activity=data.get("last_activity", time.time()),
            _state=data.get("state", {}),
            _max_messages=max_messages,
        )
        
        # Mark this session as resumed from persistence
        session._was_resumed = True
        
        # Restore messages
        for msg_data in data.get("messages", []):
            msg = GatewayMessage(
                content=msg_data["content"],
                sender_id=msg_data["sender_id"],
                session_id=msg_data["session_id"],
                message_id=msg_data.get("message_id"),
                timestamp=msg_data.get("timestamp", time.time()),
                metadata=msg_data.get("metadata", {}),
            )
            session._messages.append(msg)
        
        # Restore event cursor and events
        session._event_cursor = data.get("event_cursor", 0)
        session._sequence = data.get("sequence", session._event_cursor)
        session._protocol_version = data.get("protocol_version", PROTOCOL_VERSION)
        restored_caps = data.get("capabilities", [])
        session._capabilities = list(restored_caps) if isinstance(restored_caps, list) else []
        for event_data in data.get("events", []):
            event = GatewayEvent.from_dict(event_data)
            session._events.append(event)

        # Only receipt metadata is saved. The final frame stays in the existing
        # event buffer and may have aged out by the time a client reconnects.
        receipts = data.get("request_receipts", {})
        if isinstance(receipts, dict):
            for request_id, receipt in list(receipts.items())[-_MAX_REQUEST_RECEIPTS:]:
                if (
                    not isinstance(request_id, str)
                    or len(request_id) > _MAX_REQUEST_ID_LENGTH
                    or not isinstance(receipt, dict)
                ):
                    continue
                fingerprint = receipt.get("fingerprint")
                principal = receipt.get("principal")
                cursor = receipt.get("cursor")
                if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                    continue
                if principal is not None and (not isinstance(principal, str) or len(principal) > 300):
                    continue
                if cursor is not None and (type(cursor) is not int or not 0 < cursor <= session._event_cursor):
                    continue
                session._request_receipts[request_id] = _RequestReceipt(fingerprint, principal, cursor)
        
        # Restore pending inbox messages
        for message in data.get("pending_inbox", []):
            session._inbox.put_nowait(message)
        
        # Restore execution state
        session._is_executing = data.get("is_executing", False)
        # Issue #3379: restore the channel origin so a boot-time resume can
        # notify the originating channel about an interrupted turn.
        session._channel_target = data.get("channel_target")
        session._visibility = data.get("visibility", "private")
        session._owner = data.get("owner")
        
        return session

    async def queue_message(self, message: Union[str, _QueuedHookTurn]) -> None:
        """Queue a user message for execution after the current operation."""
        await self._inbox.put(message)
        
    def get_next_message(self) -> Optional[Union[str, _QueuedHookTurn]]:
        """Fetch the next queued message if available without blocking."""
        if self._inbox.empty():
            return None
        return self._inbox.get_nowait()
        
    def mark_executing(self, status: bool) -> None:
        """Mark the session as currently executing an agent workflow."""
        self._is_executing = status

    def set_channel_target(self, channel_target: Optional[str]) -> None:
        """Record the ``"channel:target"`` origin for restart notification.

        Issue #3379: channel-originated sessions call this so an interrupted
        in-flight turn can be re-driven and the channel proactively notified on
        the next boot, independent of any client reconnect.
        """
        self._channel_target = channel_target


class ReloadAction(Enum):
    """Actions that can be taken during config reload."""
    NONE = "none"  # No action needed
    HOT = "hot"  # Apply in-place without restart
    RESTART_AGENTS = "restart_agents"  # Recreate agents only
    RESTART_CHANNEL = "restart_channel"  # Restart specific channel
    FULL_RESTART = "full_restart"  # Full stop/start all channels


@dataclass
class ReloadPlan:
    """Plan for selective config reload actions."""
    restart_channels: Set[str] = field(default_factory=set)
    reload_agents: bool = False
    hot_reload_paths: Set[str] = field(default_factory=set)
    full_restart: bool = False
    
    def add_channel_restart(self, channel_name: str) -> None:
        """Mark a channel for restart."""
        if not self.full_restart:
            self.restart_channels.add(channel_name)
    
    def requires_full_restart(self) -> None:
        """Mark that a full restart is required."""
        self.full_restart = True
        self.restart_channels.clear()  # No need for selective restarts


class _TerminalTurn(str):
    """A terminal turn response that also carries its outcome classification.

    A driven turn normally returns the agent's reply string with an implicit
    ``ok`` outcome. Some terminal endings (e.g. a wedged worker torn down by the
    executor) *are* the reply text the client should see but must NOT be
    classified as a successful turn. Subclassing ``str`` keeps every existing
    consumer (``session.add_message``, the ``content`` frame, ``.lower()`` in
    tests) working unchanged, while ``outcome_status`` lets the session queue
    report the true terminal outcome instead of a default ``ok``. ``error`` is
    the optional typed wire error (#5802) for a failed terminal ending.
    """

    __slots__ = ("outcome_status", "error")

    def __new__(
        cls, value: str, *, outcome_status: str = "ok",
        error: Optional[Dict[str, Any]] = None,
    ) -> "_TerminalTurn":
        obj = super().__new__(cls, value)
        obj.outcome_status = outcome_status
        obj.error = error
        return obj


class _GatewayRequestChannel:
    """Concrete ``GatewayRequestChannelProtocol`` bound to a running gateway.

    Delivers a :class:`GatewayServerRequest` to the session's connected client
    as a ``server_request`` frame, awaits the correlated ``server_reply`` on a
    per-request Future with a bounded timeout, and keeps the request in the
    gateway's open-request set until it is answered/times out so the resume
    path can replay still-open requests to a reconnecting client (Issue #5351).
    """

    def __init__(self, gateway: "WebSocketGateway") -> None:
        self._gateway = gateway

    async def request(self, req: Any, *, timeout_s: float = 120.0) -> Any:
        gw = self._gateway
        session_id = getattr(req, "session_id", "") or ""
        request_id = getattr(req, "request_id", "")
        loop = asyncio.get_event_loop()
        future: "asyncio.Future" = loop.create_future()
        gw._open_requests.setdefault(session_id, {})[request_id] = req
        gw._request_waiters[request_id] = future
        try:
            client_id = gw._session_client_id(session_id)
            if client_id is not None:
                await gw._send_to_client(
                    client_id,
                    {"type": "server_request", "request": req.as_dict()},
                )
            try:
                return await asyncio.wait_for(future, timeout=timeout_s)
            except asyncio.TimeoutError:
                return None
        finally:
            gw._request_waiters.pop(request_id, None)
            open_for_session = gw._open_requests.get(session_id)
            if open_for_session is not None:
                open_for_session.pop(request_id, None)
                if not open_for_session:
                    gw._open_requests.pop(session_id, None)

    def open_requests(self, session_id: str) -> List[Any]:
        return list(gw_reqs.values()) if (
            gw_reqs := self._gateway._open_requests.get(session_id)
        ) else []


def _typed_config_to_mapping(cfg: MultiChannelGatewayConfig) -> Dict[str, Any]:
    """Return ``cfg`` as a new mapping in the shape of ``gateway.yaml``.

    Of ``cfg.gateway`` it holds only the limits that ``start_with_config``
    reads from the mapping; the gateway constructor owns the other settings.
    Do not use ``to_dict()`` here: it masks secrets.
    """
    from praisonai_bot.bots._channel_access import channel_platform
    from praisonai_bot.gateway.preflight import resolve_env_token

    agents = dict(cfg.agents or {})
    channels: Dict[str, Any] = {}
    for name, ch in (cfg.channels or {}).items():
        entry = dict(ch.metadata or {})
        entry["platform"] = channel_platform(resolve_env_token(ch.channel_type) or name, entry, resolve_env_token)
        # A webhook channel takes a list of event filters.
        routes = list(ch.routes) if isinstance(ch.routes, list) else dict(
            ch.routes or {"default": "default"})
        if routes == {"default": "default"} and "default" not in agents:
            # The dataclass default names an agent that does not exist.
            routes = {"default": next(iter(agents), "default")}
        entry.update(routes=routes, enabled=ch.enabled)
        for key, value in (("token", ch.token_env), ("app_token", ch.app_token_env)):
            # An upper-case name is an environment variable. The rest is kept as
            # written: ``from_dict`` stores literals and ``${VAR}`` here too.
            if isinstance(value, str) and re.fullmatch(r"[A-Z_][A-Z0-9_]*", value):
                value = f"${{{value}}}"
            if value:
                entry[key] = value
        channels[name] = entry

    mapping: Dict[str, Any] = {"agents": agents, "channels": channels}
    defaults, limits = GatewayConfig(), {}
    for key in ("max_concurrent_runs", "queue_depth", "overflow_policy",
                "max_concurrent_runs_per_scope"):
        if getattr(cfg.gateway, key) != getattr(defaults, key):
            limits[key] = getattr(cfg.gateway, key)
    if limits:
        mapping["gateway"] = limits
    if cfg.hooks:
        entries = [dict(h) if isinstance(h, Mapping) else asdict(h) for h in cfg.hooks]
        mapping["hooks"] = [
            {k: v for k, v in entry.items() if v is not None} for entry in entries
        ]
    return mapping


class WebSocketGateway:
    """WebSocket gateway server for multi-agent coordination.
    
    Implements the GatewayProtocol for WebSocket-based communication.
    
    Example:
        from praisonai_bot.gateway import WebSocketGateway
        from praisonaiagents import Agent
        
        # Create gateway
        gateway = WebSocketGateway(port=8765)
        
        # Register agents
        agent = Agent(name="assistant")
        gateway.register_agent(agent)
        
        # Start gateway
        await gateway.start()
    """
    
    @classmethod
    def from_config_file(
        cls,
        config_path: str = "config.yaml",
        section: str = "gateway",
    ) -> "WebSocketGateway":
        """Create a gateway from a YAML configuration file.
        
        Gap S5: Enables gateway config persistence via standard config files.
        
        Args:
            config_path: Path to the YAML config file
            section: Config section containing gateway settings (default: "gateway")
            
        Returns:
            Configured WebSocketGateway instance
            
        Example config.yaml:
            gateway:
              host: "0.0.0.0"
              port: 8765
              auth_token: "${GATEWAY_AUTH_TOKEN}"
              max_connections: 1000
              heartbeat_interval: 30
        """
        from praisonai_bot.bots._config_compose import load_composed_yaml

        if not os.path.exists(config_path):
            logger.warning(f"Config file not found: {config_path}, using defaults")
            return cls()

        raw = load_composed_yaml(config_path) or {}
        
        gateway_config = raw.get(section, {})
        if not gateway_config:
            logger.warning(f"No '{section}' section in {config_path}, using defaults")
            return cls()
        
        # Substitute environment variables
        def _substitute(value):
            if isinstance(value, str):
                return cls._substitute_env_vars(value)
            return value
        
        session_values = {}
        if "session" in gateway_config:
            session_data = gateway_config["session"]
            session_values = dict(
                timeout=int(session_data.get("timeout", 3600)),
                max_messages=int(session_data.get("max_messages", 1000)),
                persist=bool(session_data.get("persist", True)),
                persist_path=_substitute(session_data.get("persist_path")),
                store=str(session_data.get("store", "sqlite") or "sqlite"),
                resume_window=int(session_data.get("resume_window", 86400)),
            )
        
        config_values = dict(
            host=_substitute(gateway_config.get("host", "127.0.0.1")),
            port=int(gateway_config.get("port", 8765)),
            auth_token=_substitute(gateway_config.get("auth_token")),
            allowed_origins=gateway_config.get("allowed_origins", []),
            max_connections=int(gateway_config.get("max_connections", 1000)),
            heartbeat_interval=int(gateway_config.get("heartbeat_interval", 30)),
            reconnect_timeout=int(gateway_config.get("reconnect_timeout", 60)),
            per_turn_timeout=float(
                gateway_config.get("per_turn_timeout", 0.0) or 0.0
            ),
            ssl_cert=_substitute(gateway_config.get("ssl_cert")),
            ssl_key=_substitute(gateway_config.get("ssl_key")),
            max_buffered_bytes=int(
                gateway_config.get("max_buffered_bytes", 1024 * 1024)
            ),
            max_queued_frames=int(
                gateway_config.get("max_queued_frames", 1000)
            ),
            max_concurrent_runs=int(
                gateway_config.get("max_concurrent_runs", 0) or 0
            ),
            queue_depth=int(gateway_config.get("queue_depth", 0) or 0),
            overflow_policy=str(
                gateway_config.get("overflow_policy", "reject") or "reject"
            ),
            preauth_max_connections_per_ip=int(
                gateway_config.get("preauth_max_connections_per_ip", 32)
            ),
            max_unauthorized_frames=int(
                gateway_config.get("max_unauthorized_frames", 10)
            ),
        )
        # Forward only the fields supported by this entry point so upgrading Core
        # does not activate unrelated settings or leave ${VAR} tokens unresolved.
        if "trusted_proxies" in gateway_config:
            config_values["trusted_proxies"] = gateway_config["trusted_proxies"]
        from_dict = getattr(GatewayConfig, "from_dict", None)
        if from_dict is not None:
            from_dict_payload: Dict[str, Any] = {
                **config_values,
                "session_config": session_values,
            }
            auth_section = gateway_config.get("auth")
            if isinstance(auth_section, Mapping) and "trusted_proxy" in auth_section:
                from_dict_payload["auth"] = {
                    "trusted_proxy": auth_section["trusted_proxy"]
                }
            config = from_dict(from_dict_payload)
        else:
            # Standalone Bot also supports Core releases predating from_dict.
            origins = config_values["allowed_origins"]
            if origins is None:
                origins = []
            elif isinstance(origins, str):
                origins = [origins]
            if not isinstance(origins, (list, tuple)) or any(
                not isinstance(origin, str) or not origin.strip() for origin in origins
            ):
                raise ValueError("gateway.allowed_origins must contain non-empty origin strings")
            if config_values["auth_token"] == "***":
                raise ValueError("auth_token was redacted; supply its configured value")
            if (gateway_config.get("auth") or {}).get("trusted_proxy") is not None:
                raise ValueError("gateway.auth.trusted_proxy needs a newer praisonaiagents")
            config_values["allowed_origins"] = list(origins)
            config = GatewayConfig(
                **config_values, session_config=SessionConfig(**session_values)
            )

        # Close-the-loop opt-in (#3297): the core ``GatewayConfig`` dataclass
        # deliberately does not carry these knobs (kept lightweight), and the
        # server reads them via ``getattr``. Stamp them onto the built config
        # from the validated YAML so the documented ``gateway.notify_on_undelivered``
        # / ``gateway.undelivered_template`` opt-in actually reaches the router
        # instead of silently defaulting to OFF.
        notify_on_undelivered = gateway_config.get("notify_on_undelivered")
        if notify_on_undelivered is not None:
            config.notify_on_undelivered = bool(notify_on_undelivered)
        undelivered_template = _substitute(
            gateway_config.get("undelivered_template")
        )
        if undelivered_template is not None:
            config.undelivered_template = undelivered_template
        # Notification policy (#6138): stamped the same way; the router gates
        # categorised proactive sends with it.
        if gateway_config.get("notifications"):
            from ..bots._notifications import NotificationGate

            # Validate here too: this entry point bypasses the schema, and a bad
            # block should fail before serving, not on the first scheduled send.
            NotificationGate(gateway_config["notifications"])
            config.notifications = gateway_config["notifications"]

        logger.info(f"Gateway config loaded from {config_path}")
        return cls(config=config)

    @staticmethod
    def _build_session_store(
        session_config: SessionConfig,
    ) -> Optional[SessionStoreProtocol]:
        """Select the session store implied by ``session_config``.

        Shared by ``__init__`` and ``start_with_config`` so the multi-bot CLI
        path (which loads its ``session:`` block *after* construction) picks the
        same store an explicit config would (Issue #3593).

        Returns ``None`` (in-memory sessions) when persistence is disabled, or
        when a persistent store cannot be initialised — e.g. an absent/read-only
        home dir — so durable-by-default never crashes gateway startup.
        """
        if not session_config.persist:
            logger.info("Session persistence disabled, using in-memory sessions only")
            return None

        # Persistence enabled: default to the SQLite transcript store (WAL,
        # concurrent readers, indexed lookups) so gateway session history shares
        # the durability/concurrency model already used by the delivery journal,
        # DLQ and kanban (Issue #3407). ``store: file`` selects the legacy
        # per-session JSON store.
        persist_path = session_config.persist_path
        store_kind = getattr(session_config, "store", "sqlite")
        if store_kind == "file":
            try:
                store = DefaultSessionStore(session_dir=persist_path)
                logger.info(f"Session persistence enabled (file/JSON store), directory: {persist_path or '~/.praisonai/sessions/'}")
                return store
            except Exception as exc:
                # Now that persistence is durable-by-default (Issue #3593), an
                # environment with an absent/read-only home dir must not crash
                # the gateway at construction — degrade to in-memory sessions.
                logger.warning(
                    "File/JSON session store unavailable (%s); falling back to "
                    "in-memory sessions (history will not survive a restart).",
                    exc,
                )
                return None
        try:
            from praisonaiagents.session.sqlite_transcript_store import (
                SqliteTranscriptStore,
            )
            store = SqliteTranscriptStore(session_dir=persist_path)
            logger.info(f"Session persistence enabled (SQLite store), directory: {persist_path or '~/.praisonai/sessions/'}")
            return store
        except Exception as exc:
            logger.warning(
                "SQLite transcript store unavailable (%s); falling back to "
                "file/JSON store.", exc
            )
            try:
                store = DefaultSessionStore(session_dir=persist_path)
                return store
            except Exception as exc2:
                # Both durable stores failed to initialise (e.g. the default
                # ~/.praisonai/sessions dir cannot be created). Degrade to
                # in-memory rather than aborting startup.
                logger.warning(
                    "File/JSON session store also unavailable (%s); falling "
                    "back to in-memory sessions (history will not survive a "
                    "restart).", exc2
                )
                return None

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        config: Optional[GatewayConfig] = None,
        session_store: Optional[SessionStoreProtocol] = None,
        openai_api: Optional[bool] = None,
        mcp: Optional[bool] = None,
        identity_resolver: Optional[Any] = None,
        trace_hook: Optional[Any] = None,
    ):
        """Initialize the gateway.
        
        Args:
            host: Host to bind to
            port: Port to listen on
            config: Optional gateway configuration
            session_store: Optional session store for persistence
            openai_api: Serve OpenAI-compatible endpoints
                (``/v1/chat/completions``, ``/v1/responses``, ``/v1/models``)
                backed by this gateway's live agents/sessions. Overrides
                ``config.api.openai`` when set.
            mcp: Serve an MCP JSON-RPC endpoint (``/mcp``) exposing this
                gateway's agents as tools. Overrides ``config.api.mcp`` when set.
            identity_resolver: Optional cross-platform identity resolver
                (Issue #3020). When supplied it is stamped onto every channel
                bot's session manager so a paired/linked user keeps one
                continuous session + memory across channels. A constructor
                value wins over the declarative ``identity:`` block in
                ``gateway.yaml``. ``None`` preserves today's per-platform keys.
            trace_hook: Optional ``GatewayTraceHook`` (e.g. an OTel exporter
                plugin, or ``praisonaiagents.gateway.EventBusGatewayTraceHook``
                to publish structured stage events on an ``EventBus``) fired
                around each WebSocket and channel turn as an ``agent.run``
                stage. ``None`` resolves to the zero-cost no-op hook, unless
                ``gateway.tracing`` or ``--tracing`` asks for trace events.
        """
        self.config = config or GatewayConfig(host=host, port=port)
        self._configure_emergency_stop()

        # Issue #7127: fire the core gateway trace seam on the live turn path.
        from praisonaiagents.gateway.protocols import resolve_trace_hook

        self._trace = resolve_trace_hook(trace_hook)
        # Issue #8577: CLI ``--tracing/--no-tracing`` wins over ``gateway.tracing``.
        self._tracing_override: Optional[bool] = None

        # Issue #4766: resolve the per-session turn-execution seam. ``None`` (the
        # default) resolves to the zero-cost in-process executor, so every turn
        # runs on the current loop exactly as before — byte-for-byte backward
        # compatible. Supplying an isolated executor via ``GatewayConfig.executor``
        # is what contains a wedged/runaway turn to its own worker instead of the
        # process-wide ``os._exit`` remedy.
        from praisonaiagents.gateway.protocols import InProcessTurnExecutor

        self._executor = getattr(self.config, "executor", None) or InProcessTurnExecutor()

        # Issue #3020: shared cross-platform identity resolver. Mirrors BotOS —
        # stamped onto each channel bot's session manager in ``start_channels``
        # / ``_start_single_channel`` so continuity works in the flagship
        # gateway process, not only the in-process BotOS orchestrator.
        self._identity_resolver = identity_resolver
        # A constructor-supplied resolver is *explicit* and always wins: the
        # declarative ``identity:`` block (and its hot-reload reconciliation)
        # never clobbers it. CLI ``--identity-store`` sets this flag too.
        self._identity_resolver_explicit = identity_resolver is not None
        # Normalized (enabled, store) signature of the ``identity:`` block that
        # produced the current YAML-built resolver, so hot-reload can tell an
        # unchanged block from an enable/disable/re-point.
        self._identity_resolver_signature: Optional[Tuple[Any, ...]] = None
        # Issue #6362: live, in-memory ``channel -> (platform, owner_user_id)``
        # map. Never persisted, so a removed/replaced owner stops resolving to
        # the owner identity as soon as its channel is (re)stamped.
        self._owner_handles: Dict[str, Tuple[str, str]] = {}
        # Opt-in via ``identity: {unify_owner: true}`` so upgrading never
        # re-keys an existing owner's per-platform sessions (backward compat).
        self._unify_owner: bool = False

        # Explicit constructor toggles win over any config-provided defaults so
        # ``WebSocketGateway(openai_api=True, mcp=True)`` works without a config.
        if openai_api is not None:
            self.config.api.openai = bool(openai_api)
        if mcp is not None:
            self.config.api.mcp = bool(mcp)
        
        # Set bind_host for bind-aware authentication
        self.config.bind_host = self.config.host
        self._temporary_auth_generation = None
        self._auth_token_generated = False
        
        if (
            hasattr(self.config, 'auth_token')
            and not self.config.auth_token
            and not getattr(self.config, "is_trusted_proxy_auth", False)
        ):
            # Prefer a user-configured token (persisted by `praisonai onboard`
            # to ~/.praisonai/.env as GATEWAY_AUTH_TOKEN) so the dashboard
            # URL stays stable across daemon restarts. Only fall back to
            # generating a random ephemeral token if nothing is set.
            env_tok = os.environ.get("GATEWAY_AUTH_TOKEN", "").strip()
            if env_tok:
                self.config.auth_token = env_tok
                logger.info("Gateway using GATEWAY_AUTH_TOKEN from environment")
            else:
                import secrets
                from praisonaiagents.gateway.protocols import is_loopback
                from .auth import get_auth_token_fingerprint, save_auth_token_to_env

                if is_loopback(self.config.bind_host):
                    self.config.auth_token = secrets.token_hex(16)
                    self._temporary_auth_generation = self._auth_generation()
                    self._auth_token_generated = True
                    fingerprint = get_auth_token_fingerprint(self.config.auth_token)
                    logger.warning(
                        f"No auth_token provided for Gateway server. Generated temporary token: {fingerprint}. "
                        "For production, set GATEWAY_AUTH_TOKEN."
                    )

                    # Save to ~/.praisonai/.env for future use
                    try:
                        save_auth_token_to_env(self.config.auth_token)
                    except Exception as e:
                        logger.debug(f"Could not save auth token to .env: {e}")
        
        # Ensure single source of truth: export resolved token so all auth paths use the same secret
        if self.config.auth_token:
            os.environ["GATEWAY_AUTH_TOKEN"] = self.config.auth_token
        
        # Load allowed origins from environment if not set
        if hasattr(self.config, 'allowed_origins') and not self.config.allowed_origins:
            env_origins = os.environ.get("GATEWAY_ALLOWED_ORIGINS", "").strip()
            if env_origins:
                # Split by comma and clean up whitespace
                self.config.allowed_origins = [origin.strip() for origin in env_origins.split(",") if origin.strip()]
                logger.info(f"Gateway using GATEWAY_ALLOWED_ORIGINS from environment: {self.config.allowed_origins}")
        
        self._host = self.config.host
        self._port = self.config.port
        
        self._is_running = False
        self._draining = False
        self._shutdown_draining = False  # a shutdown drain owns _draining
        self._http_turns = 0  # HTTP requests now running a turn
        self._managed_shutdown = False
        self._started_at: Optional[float] = None
        self._server = None
        # Issue #3410: opt-in event-loop liveness watchdog. Armed around the
        # serving loop only when a ``gateway.watchdog`` block (or the CLI
        # ``--watchdog`` flag) enables it; ``None`` means zero cost.
        self._watchdog = None
        # Issue #6123: systemd READY=1/WATCHDOG=1 notifier; only started when
        # running under a ``Type=notify`` unit (``$NOTIFY_SOCKET`` set).
        self._sd_notify_task: Optional[asyncio.Task] = None
        # Issue #8519: opt-in tunnel program that gives a public address. The
        # CLI ``--tunnel`` (override) wins over ``gateway.tunnel`` in YAML.
        self._tunnel = None
        self._tunnel_provider: Optional[str] = None
        self._tunnel_override: Optional[str] = None
        self._tunnel_origin: Optional[str] = None  # what it added to allowed_origins
        # Issue #2798/#3911: application-level connection-liveness heartbeat +
        # half-open reaper. The background task emits ``PING`` at the configured
        # interval and closes any session whose ``last_activity`` exceeds the
        # merged ``LivenessPolicy`` window with ``LIVENESS_TIMEOUT``. ``None``
        # until ``start()`` launches it (see ``_liveness_loop``).
        self._liveness_task: Optional[asyncio.Task] = None
        self._reaped_connections = 0
        
        self._agents: Dict[str, "Agent"] = {}
        # Issue #6004: downstream MCP servers from YAML ``mcp_servers:``, one
        # shared ``MCP`` client per (name, spec) reused across agents/reloads.
        self._mcp_pool: Dict[str, Any] = {}
        self._sessions: Dict[str, GatewaySession] = {}
        self._clients: Dict[str, Any] = {}  # WebSocket connections
        self._client_conns: Dict[str, _ClientConn] = {}  # client_id -> bounded outbound conn
        # Issue #2798/#3911: per-connection last-seen wall-clock, used as the
        # liveness fallback for a client that has connected but not yet bound a
        # session (pre-``hello``/``join``). Without it a half-open handshake
        # would never be reaped because a missing session defaulted its
        # activity to ``now`` on every reaper pass. Stamped at registration,
        # refreshed on every inbound frame, dropped on teardown.
        self._client_last_seen: Dict[str, float] = {}  # client_id -> last activity ts
        self._client_sessions: Dict[str, str] = {}  # client_id -> session_id
        # Issue #5997: non-owner observers per shared session (session_id ->
        # {client_id: SessionSharingRole}). The owner stays ``session.client_id``.
        self._session_observers: Dict[str, Dict[str, Any]] = {}
        self._client_scopes: Dict[str, List[str]] = {}  # client_id -> operator scopes
        # Issue #6253: client_id -> agent ids the operator is confined to
        # (absent/None = every agent).
        self._client_agents: Dict[str, Optional[List[str]]] = {}
        # client_id -> operator credential principal; set only under a scope
        # policy, where tokens are distinct operators (sessions bind to it).
        self._client_principals: Dict[str, Optional[str]] = {}
        # Issue #8279: client_id -> verified proxy operator identity (raw) for
        # hot-reload revocation when a trusted-proxy grant changes or is removed.
        self._client_proxy_identities: Dict[str, str] = {}
        self._client_proxy_peers: Dict[str, str] = {}
        # Issue #3467: in-flight turn registry so a running turn can be aborted
        # (by a WS ``abort`` frame or a portable ``/stop`` chat command) and so
        # a per-turn timeout can cancel a runaway turn. Maps session_id ->
        # (driving asyncio.Task, InterruptController).
        self._active_turns: Dict[str, Tuple[Any, Any]] = {}
        self._hook_turn_sessions: Dict[str, GatewaySession] = {}
        # Issue #5351: server→client interactive request channel. Tracks the
        # still-open (unanswered) requests per session and the asyncio.Futures
        # awaiting each correlated reply, so a blocked HITL turn can reach a
        # gateway client and — critically — be replayed on reconnect. Bound
        # lazily via ``request_channel``.
        self._open_requests: Dict[str, Dict[str, Any]] = {}  # session_id -> {request_id: GatewayServerRequest}
        self._request_waiters: Dict[str, "asyncio.Future"] = {}  # request_id -> Future[GatewayServerReply]
        self._request_channel: Optional["_GatewayRequestChannel"] = None
        # Issue #2661: fingerprint of the shared secret each authenticated
        # client connected under, so rotating ``auth_token`` can force-close
        # every session stamped with a stale secret (instant credential
        # revocation) instead of leaving it trusted for its whole lifetime.
        self._client_auth_generation: Dict[str, str] = {}  # client_id -> auth generation
        
        # Initialize session store based on configuration. Track whether an
        # explicit store was supplied so the YAML ``session:`` block loaded
        # later in ``start_with_config`` never clobbers a caller-provided store.
        self._session_store_explicit = session_store is not None
        if session_store:
            self._session_store: Optional[SessionStoreProtocol] = session_store
        else:
            self._session_store = self._build_session_store(self.config.session_config)
        
        # Track session TTLs for cleanup
        self._session_ttls: Dict[str, float] = {}  # session_id -> expiry timestamp
        
        self._event_handlers: Dict[str, List[Callable]] = {}
        self._message_queue: asyncio.Queue = asyncio.Queue()
        
        # Multi-bot lifecycle
        self._channel_bots: Dict[str, Any] = {}  # channel_name -> bot instance
        # Issue #5146: shared webhook ingress. Adapters that report
        # ``accepts_webhooks`` and are configured with no explicit
        # ``webhook_port`` are mounted here (``channel_name -> adapter``) and
        # served through the gateway's single Starlette listener at
        # ``/webhooks/<channel>`` — one port, one public URL, routed by path —
        # instead of each binding its own private ``TCPSite``.
        self._webhook_channels: Dict[str, Any] = {}
        # Issue #3159: channels configured but skipped at startup because their
        # credential was unavailable (empty token) are tracked here so they stay
        # visible in ``health()`` as ``degraded`` instead of vanishing — a
        # skipped channel must be distinguishable from one never configured.
        self._degraded_channels: Dict[str, str] = {}  # channel_name -> reason
        # Issue #3518: shared, cross-owner degraded-capability registry so
        # provider/model auth, SecretRef resolution, and MCP capability owners
        # can record degradation that ``health()`` aggregates into a single
        # ``degraded_owners`` surface alongside channels. Kept optional/lazy so
        # gateways that never touch it are unaffected.
        try:
            from praisonaiagents.gateway import DegradedCapabilityRegistry
            self._degraded_registry = DegradedCapabilityRegistry()
        except Exception:
            self._degraded_registry = None
        # Issue #2624: resilient outbound delivery for the gateway's own
        # scheduled/hook path. Lazily built (see ``delivery_router``) so the
        # scheduled-job and hook replies share the same token-bucket rate
        # limiting, LRU idempotency dedup, and dead-target suppression the
        # interactive BotOS path already uses, instead of a bare send.
        self._delivery_router: Optional[Any] = None
        self._dead_targets: Optional[Any] = None
        # Issue #3231: durable dedup for the scheduled/proactive path. The
        # router's LRU is per-process and empty after a restart, so a
        # crash-and-refire re-posts a scheduled result. Route that path through
        # the same durable ``OutboundQueue`` the reply path uses so its UNIQUE
        # idempotency key — which survives restart — is the source of truth for
        # "already sent". Lazily built (see ``scheduled_outbox``) so the SQLite
        # cost is only paid when a scheduled/proactive delivery occurs.
        self._scheduled_outbox: Optional[Any] = None
        # A row has one sender at a time: the delivery that added it, or the
        # background drain of its channel.
        self._outbox_own_keys: Set[str] = set()
        self._outbox_busy_channels: Set[str] = set()
        self._routing_rules: Dict[str, Dict[str, str]] = {}  # channel_name -> {context -> agent_id}
        self._routing_bindings: Dict[str, List[Any]] = {}  # channel_name -> [RouteBinding] (Issue #2225)
        # channel_name -> (config, ch_cfg) for channels that opt into shell
        # execution, so routed agents also receive the shell tool/approval setup.
        self._channel_shell_cfg: Dict[str, Any] = {}
        # (channel_name, agent_id) -> shell-enabled clone of a routed agent, so
        # shell enablement never leaks onto the shared agent used by other,
        # non-shell channels and is only computed once per routed agent.
        self._shell_routed_agents: Dict[Any, "Agent"] = {}
        self._channel_tasks: Dict[str, asyncio.Task] = {}  # channel_name -> asyncio task
        
        # Pairing store for channel authorization
        from .pairing import PairingStore
        self.pairing_store = PairingStore()
        
        # Scheduler tick background task
        self._scheduler_task: Optional[asyncio.Task] = None
        # Lazily created kanban task dispatcher (when opted in)
        self._kanban_dispatcher: Optional[Any] = None
        
        # Store last loaded config for diff-driven reload
        self._loaded_config: Optional[Dict[str, Any]] = None
        self._liveness_interval_in_file = False
        self._heartbeat_in_file = False

        # Issue #2533: bounded drain window applied when a hot-reload restarts
        # a channel, so in-flight turns on that channel finish before it is
        # bounced. Populated from gateway.yaml / CLI in ``start_with_config``.
        # ``None``/0 preserves the prior immediate-restart behaviour.
        self._reload_drain_timeout: Optional[float] = None
        # Issue #2533: serialize reloads. The file watcher, SIGHUP handler, and
        # concurrent SIGHUPs all funnel through ``reload_config``; without a
        # lock two reloads can interleave across drain/stop/start awaits and
        # clobber ``_loaded_config`` / channel state. This lock guarantees one
        # reload finishes before the next begins. Created lazily on the running
        # loop so it binds to the correct loop (Issue #2533).
        self._reload_lock: Optional[asyncio.Lock] = None
        # Background config-watch task handle (event-driven or polling).
        self._config_watch_task: Optional[asyncio.Task] = None

        # Issue #3049: config hot-reload observability. Record the outcome of
        # the last reload attempt and the revision of the config actually
        # running, so ``health()`` can surface "did my edit take effect / is
        # the watcher still alive?" instead of swallowing it into a log line.
        # ``_reload_watcher_active`` flips to False only when the watcher
        # genuinely gives up, so silent degradation is detectable.
        self._reload_status: Optional["ReloadStatus"] = None
        self._applied_config_revision: Optional[str] = None
        self._config_path: Optional[str] = None
        self._reload_watcher_active: bool = False
        
        # Session cleanup background task
        self._cleanup_task: Optional[asyncio.Task] = None
        
        # PID lock for single-instance enforcement
        self._pid_lock: Optional[Any] = None
        self._state_lock: Optional[Any] = None
        
        # Channel supervisor for resilient bot management. Share the gateway's
        # degraded-capability registry so the fleet crash-loop breaker (Issue
        # #3840) records ONE ``gateway`` degraded owner when it trips.
        self._channel_supervisor = ChannelSupervisor(
            degraded_registry=self._degraded_registry,
        )
        self._health_config = None  # Will be set from config if provided

        # Message-flow metrics surface (served at GET /metrics). Lazily built so
        # the gateway carries no metrics overhead when the module is unused.
        try:
            from ..bots._metrics import GatewayMetrics
            self._metrics = GatewayMetrics()
        except Exception:  # pragma: no cover — defensive, keep gateway usable
            self._metrics = None

        # Issue #8522: event-loop delay and CPU use, sampled while serving. The
        # registry leaves out a gauge whose provider has no number yet.
        self._vitals = RuntimeVitals()
        if self._metrics is not None:
            self._metrics.register_gauge_provider(
                "gateway_event_loop_delay_seconds", self._vitals.loop_delay
            )
            self._metrics.register_gauge_provider(
                "gateway_cpu_ratio", self._vitals.cpu_ratio
            )

        # Inbound trigger hooks (Issue #2281): declarative POST /hooks/<path>
        # surfaces that start an agent run from an external event. Routes are
        # mounted dynamically when the server starts.
        self._hooks: Dict[str, Any] = {}  # path -> HookConfig
        # Inbound webhook/trigger dedup store (#4208). Built lazily via
        # ``_hook_idem`` from the ``hooks.idempotency.store_backend`` config
        # knob: ``"memory"`` (per-process) or ``"sqlite"`` (default, durable,
        # survives a restart within a provider's retry window). The store
        # implements the core ``IdempotencyStoreProtocol`` reserve/record/release
        # contract; the durable backend makes the atomic "already seen or in
        # flight" claim a crash-safe ``UNIQUE`` insert.
        self._hook_idem: Any = None
        # State of recent uncoalesced requests by idempotency key, for repeats (#8512).
        self._hook_receipts: "OrderedDict[str, dict]" = OrderedDict()
        self._hook_idem_generation = object()
        self._hook_fallback = None
        # Burst coalescer for hooks with ``coalesce`` (#5867).
        self._hook_coalescer: Any = None
        self._hook_idempotency_max = 10_000
        self._hook_idempotency_ttl = 86_400.0  # 24h
        # Backend selected by ``hooks.idempotency.store_backend`` in the parsed
        # YAML (``"sqlite"`` by default for restart durability). It is
        # captured in ``_apply_hooks_from_config`` — the only path that sees the
        # raw ``hooks`` dict — because ``GatewayConfig`` carries no idempotency
        # field. ``None`` until a config with a ``hooks:`` block is applied.
        self._hook_idempotency_backend: Optional[str] = None
        # Ids of ``gateway.hooks_outbound`` command hooks on the default
        # registry (#6140), so a config reload replaces rather than stacks them.
        self._outbound_hook_ids: List[str] = []

        # Issue #3021: opt-in gateway lifecycle — idle/scale-to-zero, epoch-aware
        # external drain marker, and a crash-loop restart guard. These reuse the
        # pure core policies (``ScaleToZeroPolicy``/``DrainMarkerPolicy``/
        # ``RestartLoopGuard``) so the primary gateway runtime gets the same
        # guarantees ``BotOS`` already has. All default to off/None so an
        # always-on gateway pays zero cost and behaviour stays backward-compatible.
        self._idle_policy: Optional[Any] = None
        self._drain_marker_policy: Optional[Any] = None
        self._drain_marker_path: Optional[str] = None
        self._restart_loop_guard: Optional[Any] = None
        self._instantiation_epoch: Optional[str] = None
        self._last_handled_drain_epoch: Optional[str] = None
        self._is_dormant: bool = False
        self._last_inbound_ts: float = time.time()
        self._on_quiesce: Optional[Callable[[], Any]] = None
        self._lifecycle_task: Optional[asyncio.Task] = None
        self._drain_marker_task: Optional[asyncio.Task] = None
        # The drain window of a SIGTERM/SIGINT shutdown, and what is used of it (#8952).
        self._shutdown_drain_timeout: Optional[float] = None
        self._drain_spent = 0.0
        self._lifecycle_drain_timeout: Optional[float] = None

        # Issue #5170: opt-in out-of-band idle-session compaction. A background
        # sweep compacts sessions that have been idle beyond a threshold off the
        # turn critical path, so a returning user resumes an already-compacted
        # session with no first-message latency spike and idle transcripts stay
        # bounded. All off unless ``lifecycle.idle_compaction.enabled`` is set,
        # so always-on gateways are unchanged. ``_idle_compaction_cooldown`` is a
        # per-session backoff (session_id -> retry-not-before ts) so a session we
        # cannot shrink is not re-compacted every sweep.
        self._idle_compaction_cfg: Optional[Dict[str, Any]] = None
        self._idle_compaction_task: Optional[asyncio.Task] = None
        self._idle_compaction_cooldown: Dict[str, float] = {}

        # Issue #4603: durable, boot-scoped process-lifecycle ledger. Detects an
        # unclean/OOM death of the *previous* process (which runs no signal
        # handler, so forensics never fire), surfaces memory/disk pressure on
        # ``/health``, and backs a restart-loop breaker that survives the very
        # restart it guards. Off unless a ``lifecycle.ledger``/``health`` block
        # enables it, so always-on gateways are unchanged.
        self._lifecycle_ledger: Optional[Any] = None
        self._ledger_heartbeat_task: Optional[asyncio.Task] = None
        self._ledger_heartbeat_interval: float = 15.0

        # Issue #5153: shed the coldest *already-persisted* live sessions before
        # the cgroup memory ceiling OOM-kills the process. Reuses the core
        # planner (``plan_pressure_evictions``) + the concrete stdlib cgroup
        # reader that the bot warm-agent cache already uses; folded into the
        # existing liveness-heartbeat tick, so there is no new task and it is a
        # no-op on hosts without a cgroup limit or without a session store.
        self._memory_pressure: Optional[Any] = None
        self._pressure_headroom: float = 0.9

    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @property
    def port(self) -> int:
        return self._port
    
    @property
    def host(self) -> str:
        return self._host
    
    async def start(self) -> None:
        """Start the gateway server."""
        if self._is_running:
            logger.warning("Gateway already running")
            return
        
        # Preflight port collision check
        from .port_utils import (
            GatewayPIDLock, check_port_available, format_collision_error, tls_files,
        )
        
        pid_lock = GatewayPIDLock(host=self._host, port=self._port)
        pid_lock.ssl_cert = tls_files(getattr(self, "config", None))[0] or ""
        
        # Check if port is available
        port_available, pid_using_port = check_port_available(self._host, self._port)
        if not port_available:
            # Check if we have a PID lock
            lock_info = pid_lock.get_lock_info()
            error_msg = format_collision_error(self._host, self._port, lock_info)
            logger.error("Gateway startup failed due to port collision")
            raise RuntimeError(error_msg)
        
        # Try to acquire PID lock
        if not pid_lock.acquire_lock(self._host, self._port):
            lock_info = pid_lock.get_lock_info()
            error_msg = format_collision_error(self._host, self._port, lock_info)
            logger.error("Gateway startup failed - another instance is running")
            raise RuntimeError(error_msg)
        
        self._pid_lock = pid_lock
        # When ``start_with_config`` already claimed the state root, its channel
        # bots are still polling if we fail here; only it may release that lock
        # (after channels stop), or a second gateway could claim the state.
        owns_state_lock = self._state_lock is None
        try:
            self._acquire_state_lock()
            await self._start_locked()
        except BaseException:
            # Any failure after claiming (bad config, bind error, cancel) must
            # not leave a live process holding the locks and blocking restarts.
            self._release_locks(state=owns_state_lock)
            raise

    def _acquire_state_lock(self) -> None:
        """Claim the shared state root (idempotent).

        The port lock alone admits a second gateway on another port sharing the
        same state + bot tokens (split-brain), so the state root is locked too.
        """
        if self._state_lock is not None:
            return
        from .port_utils import (
            format_state_collision_error, resolve_state_dir, state_lock, tls_files,
        )
        state_dir = resolve_state_dir()
        st_lock = state_lock(state_dir, host=self._host, port=self._port)
        st_lock.ssl_cert = tls_files(getattr(self, "config", None))[0] or ""
        if not st_lock.acquire_lock(self._host, self._port):
            logger.error("Gateway startup failed - another instance owns the shared state")
            raise RuntimeError(format_state_collision_error(state_dir, st_lock.get_lock_info()))
        self._state_lock = st_lock

    def _release_locks(self, state: bool = True) -> None:
        """Release the port lock and (if ``state``) the state lock (idempotent)."""
        for attr in ("_pid_lock", "_state_lock") if state else ("_pid_lock",):
            lock = getattr(self, attr, None)
            if lock:
                lock.release_lock()
                setattr(self, attr, None)

    async def _start_locked(self) -> None:
        """Body of :meth:`start` once the single-instance locks are held."""
        # Validate bind-aware auth configuration before starting
        from .auth import assert_external_bind_safe
        self.config.host = self._host
        self.config.port = self._port
        self.config.bind_host = self._host
        assert_external_bind_safe(self.config)
        self._tunnel_provider = self._tunnel_override or self._tunnel_provider
        if self._tunnel_provider:
            from .tunnel import assert_tunnel_safe
            assert_tunnel_safe(self._tunnel_provider, self.config)
        self._log_operator_tokens()

        # Import origin checking functionality
        from .origin_check import check_origin, is_loopback, GatewayStartupError

        # Validate allowed_origins configuration for external binds
        if not is_loopback(self._host) and not self.config.allowed_origins:
            logger.error("Gateway startup failed due to configuration error")
            raise GatewayStartupError(
                f"Gateway is binding to external interface '{self._host}' but no allowed_origins configured. "
                "Set GATEWAY_ALLOWED_ORIGINS environment variable or configure allowed_origins in gateway config. "
                "Example: GATEWAY_ALLOWED_ORIGINS=\"https://your-ui.example.com,https://localhost:3000\""
            )
        
        try:
            from starlette.applications import Starlette
            from starlette.routing import Route, WebSocketRoute
            from starlette.responses import JSONResponse
            from starlette.websockets import WebSocket, WebSocketDisconnect
            import uvicorn
        except ImportError:
            raise ImportError(
                "Gateway requires starlette and uvicorn. "
                "Install with: pip install praisonai[api]"
            )
        
        async def health(request):
            data = self.health()
            # A probe needs only the status; channel names, supervision state
            # and counters are for an authenticated operator.
            if await _check_auth(request) is not None:
                data = {"status": data.get("status")}
            return JSONResponse(data)
        
        def _loopback_bypass_active(request) -> bool:
            """Whether the development loopback auth bypass applies to ``request``.

            Permissive by default when the gateway is bound to a loopback
            interface (``127.0.0.1``/``localhost``/``::1``), matching the
            "loopback permissive, external strict" design intent (#1506): a
            fresh ``python app.py`` on localhost should serve the dashboard and
            APIs in the browser without copying a token. Externally bound
            gateways (``0.0.0.0``, LAN IPs) stay strict and always require auth.

            The bypass additionally requires the request to originate from
            localhost with no proxy headers present, so a proxied/forwarded
            request can never inherit loopback trust.

            ``ALLOW_LOOPBACK_BYPASS`` still acts as an explicit override:
              - ``true``/``1``/``yes`` force-enables the bypass (legacy behaviour)
              - ``false``/``0``/``no`` force-disables it even on a loopback bind
                (opt-in strict auth for local development)

            Used by both ``_check_auth`` (auth bypass) and scope resolution so
            the two stay consistent — a loopback request that bypasses auth is
            also granted all operator scopes.

            Never with a tunnel: its program connects from ``127.0.0.1`` too.
            """
            if self._tunnel_provider:
                return False
            if getattr(self.config, "trusted_proxy_auth", None) is not None:
                return False
            bind_host = getattr(self.config, "bind_host", None) or self.config.host
            client_host = getattr(request.client, 'host', None) if request.client else None
            return _should_bypass_loopback_auth(bind_host, client_host, request.headers)

        async def ready(request):
            """GET /ready — readiness probe for load balancers / orchestrators.

            Returns HTTP 200 only when the gateway is fully started and not
            draining. Returns 503 during startup and graceful shutdown so a
            load balancer stops routing new connections before drain begins,
            and for the other reasons listed at ``_readiness_failures``.

            ``degraded`` lists channels that are down but do not block
            readiness, and ``event-loop-busy`` while the loop lags; they never
            change the status code. ``retry_after`` (seconds) comes with the
            latter.
            """
            failing = await self._readiness_failures()
            degraded = self._channel_readiness()[1]
            busy = not failing and self._loop_busy()
            if busy:
                degraded.append("event-loop-busy")
            # As on /health, channel names are for an authenticated operator.
            if await _check_auth(request) is not None:
                failing, degraded = (
                    list(dict.fromkeys(entry.partition(":")[0] for entry in entries))
                    for entries in (failing, degraded)
                )
            uptime = time.time() - self._started_at if self._started_at else 0
            payload = {
                "ready": not failing,
                "failing": failing,
                "degraded": degraded,
                "uptime": uptime,
            }
            if busy:
                payload["retry_after"] = 2
            return JSONResponse(payload, status_code=200 if not failing else 503)
        
        async def live(request):
            """GET /live — liveness probe.

            Returns HTTP 200 as long as the process and its event loop are
            responsive, independent of transient channel health, so
            orchestrators don't needlessly restart on a recoverable blip.
            """
            ok = await self._event_loop_responsive()
            return JSONResponse(
                {"alive": ok}, status_code=200 if ok else 503,
            )

        async def metrics(request):
            """GET /metrics — message-flow metrics in Prometheus text format.

            Exposes inbound/dispatched/duplicate/outbound counters plus live
            gauges (outbox depth, approval pending, active sessions) so a live
            bot fleet can be monitored without grepping logs. Returns 404 when
            the metrics surface is unavailable.

            Protected by the same token check as other operational endpoints
            (e.g. ``/info``) so channel names and message-flow volumes are not
            exposed to unauthenticated clients on externally bound gateways.
            """
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            self._refresh_metric_gauges()
            if self._metrics is None:
                return JSONResponse({"error": "metrics unavailable"}, status_code=404)
            from starlette.responses import PlainTextResponse
            return PlainTextResponse(
                self._metrics.render_prometheus(),
                media_type="text/plain; version=0.0.4; charset=utf-8",
            )

        from .rate_limiter import RedisAuthRateLimiter, build_auth_rate_limiter
        # Issue #5914: when ``push.redis`` is configured the auth limiters share
        # buckets across replicas so limits are cluster-wide, not per-replica.
        _auth_redis = getattr(getattr(self.config, "push", None), "redis", None)
        # Failed operator-token attempts per source, same semantics as the
        # pairing/approval/magic-link limiters (Issue #7574).
        _operator_auth_rate = build_auth_rate_limiter(
            _auth_redis, max_attempts=10, window_seconds=60
        )

        if isinstance(_operator_auth_rate, RedisAuthRateLimiter):
            from anyio import CapacityLimiter, to_thread

            # Preserve one in-flight check per gateway without occupying the event loop.
            _operator_auth_workers = CapacityLimiter(1)
        else:
            _operator_auth_workers = None

        async def _operator_token_check(token: str, peer_ip, headers) -> Tuple[bool, float]:
            """Constant-time operator-token check behind the attempt lockout.

            The single gate for the HTTP and WebSocket token paths. Returns
            ``(ok, retry_after)``; ``retry_after > 0`` means the source is locked
            out and the token was not compared. Only failures are counted. A
            direct loopback peer (no forwarding headers) is never gated.
            """
            direct_local = (
                is_loopback(peer_ip or "")
                and not _has_forwarding_headers(headers)
                and not self._tunnel_provider  # its program connects from loopback too
            )
            if direct_local:
                return self._operator_token_known(token), 0.0
            key = _client_subject(peer_ip, headers)
            if _operator_auth_workers is not None:
                return await to_thread.run_sync(
                    _check_and_record_operator_token, token, key, limiter=_operator_auth_workers,
                )
            return _check_and_record_operator_token(token, key)

        def _check_and_record_operator_token(token: str, key: str) -> Tuple[bool, float]:
            retry = _operator_auth_rate.time_until_allowed("operator_token", key)
            if retry > 0:
                return False, retry
            if self._operator_token_known(token):
                return True, 0.0
            _operator_auth_rate.allow("operator_token", key)  # record failure
            return False, 0.0

        def _active_trusted_proxy_auth():
            """Return live :class:`TrustedProxyAuthConfig` when trusted-proxy auth is active."""
            return getattr(self.config, "trusted_proxy_auth", None)

        def _is_trusted_proxy_mode() -> bool:
            return _active_trusted_proxy_auth() is not None

        def _authenticate_trusted_proxy(peer_ip: str, headers):
            """Authenticate a request/WebSocket via a declared trusted proxy's identity header."""
            tp_cfg = _active_trusted_proxy_auth()
            if tp_cfg is None or resolve_trusted_proxy_auth is None:
                return None
            if self._tunnel_provider and is_loopback(peer_ip or ""):
                return None  # the tunnel's own program connects from loopback too
            return resolve_trusted_proxy_auth(
                peer_ip=peer_ip or "",
                headers=headers,
                trusted_proxies=_trusted_proxy_list(),
                identity_header=tp_cfg.identity_header,
                authenticate=tp_cfg.authenticate,
            )

        def _has_trusted_proxy_identity_header(peer_ip: str, headers) -> bool:
            """Return True when a declared trusted proxy supplied an identity header."""
            tp_cfg = _active_trusted_proxy_auth()
            if tp_cfg is None or not peer_ip:
                return False
            try:
                from praisonaiagents.gateway.protocols import _is_trusted_hop
            except ImportError:
                return False
            if not _is_trusted_hop(peer_ip, _trusted_proxy_list()):
                return False
            getlist = getattr(headers, "getlist", None)
            if callable(getlist):
                vals = list(getlist(tp_cfg.identity_header))
                return any(str(v).strip() for v in vals)
            target = tp_cfg.identity_header.lower()
            return any(
                str(k).lower() == target and bool(str(v).strip())
                for k, v in headers.items()
            )

        def _resolve_verified_proxy_identity(request) -> Optional[str]:
            """Return full ``operator:<identity>`` when authenticated via trusted proxy."""
            if not _is_trusted_proxy_mode():
                return None
            peer_ip = request.client.host if request.client else ""
            principal = _authenticate_trusted_proxy(peer_ip, request.headers)
            if principal is None:
                return None
            return f"operator:{principal.identity}"

        async def _check_auth(request) -> Optional[JSONResponse]:
            """Validate auth token or trusted-proxy identity. Returns error response or None.

            Accepts either:
              - Trusted-proxy identity header (when ``trusted-proxy`` mode is
                active and the socket peer is a declared trusted proxy)
              - ``Authorization: Bearer <token>`` header (preferred for APIs)
              - ``?token=<token>`` query parameter (so the dashboard URL from
                ``praisonai onboard`` is clickable in a browser)
              - Cookie-based authentication (praisonai_session cookie)

            A browser ``Origin`` outside the gateway's origin policy is refused
            first, with or without a token, so a page on another site cannot
            drive the gateway through the operator's browser.
            """
            origin = request.headers.get("origin")
            if origin:
                try:
                    origin_ok = check_origin(origin, self.config.allowed_origins, self._host)
                except ValueError:
                    origin_ok = False
                if not origin_ok:
                    return JSONResponse({"error": "Origin not allowed"}, status_code=403)

            if _is_trusted_proxy_mode():
                peer_ip = request.client.host if request.client else ""
                principal = _authenticate_trusted_proxy(peer_ip, request.headers)
                if principal is not None:
                    return None
                if not self.config.auth_token:
                    if _has_trusted_proxy_identity_header(peer_ip, request.headers):
                        return JSONResponse(
                            {"error": "Operator identity is not authorized"},
                            status_code=403,
                        )
                    return JSONResponse(
                        {"error": "Trusted-proxy authentication required"},
                        status_code=401,
                    )

            if not self.config.auth_token:
                return None
            
            # Check for cookie authentication first
            try:
                from .cookie_auth import create_auth_manager_from_env
                auth_manager = create_auth_manager_from_env()
                if auth_manager:
                    cookie_header = request.headers.get("cookie", "")
                    token_from_cookie = auth_manager.extract_token_from_cookies(cookie_header)
                    if token_from_cookie and auth_manager.is_token_valid(token_from_cookie):
                        return None  # Authenticated via cookie
            except ImportError:
                pass
            
            # Check loopback bypass for local requests (only if explicitly enabled)
            if _loopback_bypass_active(request):
                # Allow local requests without auth for development
                return None
            
            # Fall back to token-based auth
            auth_header = request.headers.get("authorization", "")
            token: str = ""
            if auth_header.startswith("Bearer "):
                token = auth_header[7:]
            else:
                token = request.query_params.get("token", "")
                if token:
                    import warnings
                    warnings.warn(
                        "DeprecationWarning: Use Sec-WebSocket-Protocol or magic link cookie",
                        DeprecationWarning,
                        stacklevel=2
                    )
            
            if not token:
                if _is_trusted_proxy_mode():
                    peer_ip = request.client.host if request.client else ""
                    if _has_trusted_proxy_identity_header(peer_ip, request.headers):
                        return JSONResponse(
                            {"error": "Operator identity is not authorized"},
                            status_code=403,
                        )
                return JSONResponse(
                    {"error": "Authentication required. Please use your magic link."},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            peer_ip = request.client.host if request.client else "unknown"
            ok, retry = await _operator_token_check(token, peer_ip, request.headers)
            if retry > 0:
                return JSONResponse(
                    {"error": "Too many attempts", "retry_after_seconds": round(retry)},
                    status_code=429,
                    headers={"Retry-After": str(max(1, int(retry)))},
                )
            if not ok:
                return JSONResponse(
                    {"error": "Invalid authentication token"},
                    status_code=403,
                )
            return None

        def _extract_request_token(request) -> Optional[str]:
            """Best-effort extraction of the operator token from a request.

            Used only to resolve operator *scopes* when a scope policy is
            configured — authentication itself is handled by ``_check_auth``.
            Prefers the cookie session token, then bearer header, then the
            legacy ``?token=`` query parameter.
            """
            try:
                from .cookie_auth import create_auth_manager_from_env
                auth_manager = create_auth_manager_from_env()
                if auth_manager:
                    cookie_header = request.headers.get("cookie", "")
                    tok = auth_manager.extract_token_from_cookies(cookie_header)
                    if tok and auth_manager.is_token_valid(tok):
                        return tok
            except ImportError:
                pass

            auth_header = request.headers.get("authorization", "")
            if auth_header.startswith("Bearer "):
                return auth_header[7:]
            return request.query_params.get("token") or None

        def _resolve_operator_scopes(request) -> List[str]:
            """Resolve the operator scopes for an HTTP request.

            Backward compatible: when no scope policy is configured the client
            is granted all scopes (identical to today's binary auth). When
            ``trusted-proxy`` mode authenticates the request, the principal's
            per-operator scope ceiling applies. When the development loopback
            bypass applies the client is likewise granted all scopes, matching
            the auth-bypass intent.
            """
            if _is_trusted_proxy_mode():
                peer_ip = request.client.host if request.client else ""
                principal = _authenticate_trusted_proxy(peer_ip, request.headers)
                if principal is not None:
                    return list(principal.scopes)
                if not self.config.auth_token:
                    return []
            if not self.config.has_scope_policy:
                return [s.value for s in OperatorScope.all()]
            if _loopback_bypass_active(request):
                return [s.value for s in OperatorScope.all()]
            return self.config.resolve_scopes(_extract_request_token(request))

        def _resolve_operator_agents(request) -> Optional[List[str]]:
            """Agent ids the request's token or proxy principal is limited to; ``None`` is every agent.

            The HTTP twin of ``_client_agents`` on ``/ws``, and like the scopes
            above not applied to a local request that needs no token.
            """
            if _is_trusted_proxy_mode():
                peer_ip = request.client.host if request.client else ""
                principal = _authenticate_trusted_proxy(peer_ip, request.headers)
                if principal is not None:
                    return list(principal.agents) if principal.agents is not None else None
                if not self.config.auth_token:
                    return []
            resolve = getattr(self.config, "resolve_agents", None)  # older core: unconfined
            if resolve is None or not self.config.has_scope_policy or _loopback_bypass_active(request):
                return None
            return resolve(_extract_request_token(request))

        def _require_scope(request, scope: OperatorScope) -> Optional[JSONResponse]:
            """Return a 403 response if the request lacks ``scope``, else None."""
            scopes = _resolve_operator_scopes(request)
            if OperatorScope.ADMIN.value in scopes or scope.value in scopes:
                return None
            return JSONResponse(
                {"error": "insufficient scope", "required_scope": scope.value},
                status_code=403,
            )

        def _guard(handler, scope: Optional[OperatorScope] = None):
            """Wrap a route in the gateway's one guard: Origin, credential, scope.

            Every non-public route in the table below goes through this, so a
            handler cannot forget a check (``test_route_auth_guard.py``).
            """
            async def _guarded(request):
                err = await _check_auth(request) or (scope and _require_scope(request, scope))
                return err or await handler(request)
            return _guarded

        def _client_subject(peer_ip, headers) -> str:
            """Resolve the per-IP policy subject for an inbound request.

            Consults the pure core ``resolve_ingress_attribution`` contract
            (Issue #5312) so rate-limiting, the pre-auth budget, and the
            operator id all key on the *real* client behind a declared trusted
            proxy — and fail closed (one bucket keyed on the socket peer, never
            a spoofable header) for anything proxy-shaped but unattributable.

            When core predates the contract, or no ``trusted_proxies`` are
            configured, this returns the raw socket peer — today's behaviour.
            """
            peer = peer_ip or "unknown"
            trusted = _trusted_proxy_list()
            if self._tunnel_provider and is_loopback(peer):
                # The tunnel program appends the real client. Count each client by
                # itself, or one of them could use up the limits of all others. For
                # attribution only: its identity headers stay untrusted (#8519).
                trusted = [*trusted, peer]
            return _attribute(peer, headers, trusted)

        def _trusted_proxy_list() -> list:
            """Return the live declared trusted-proxy set (IPs / CIDRs)."""
            # Precedence (highest first) so a live config reload is honoured
            # and a removed proxy stops being trusted without a restart (#5312):
            #   1. CLI ``--trusted-proxy`` override — operator-pinned, wins always.
            #   2. Live YAML ``gateway.trusted_proxies`` from ``_loaded_config`` —
            #      re-read every request so reload adds/removals take effect.
            #   3. ``self.config.trusted_proxies`` — the Python/no-config value.
            override = getattr(self, "_trusted_proxies_override", None)
            trusted: list = []
            if override:
                trusted = [str(p).strip() for p in override if str(p).strip()]
            else:
                loaded = getattr(self, "_loaded_config", None) or {}
                gw = loaded.get("gateway", {}) if isinstance(loaded, dict) else {}
                if isinstance(gw, dict) and "trusted_proxies" in gw:
                    raw = gw.get("trusted_proxies")
                    if isinstance(raw, (list, tuple)):
                        trusted = [str(p).strip() for p in raw if str(p).strip()]
                else:
                    trusted = [
                        str(p).strip()
                        for p in (getattr(self.config, "trusted_proxies", None) or [])
                        if str(p).strip()
                    ]
            return trusted

        def _attribute(peer, headers, trusted) -> str:
            if resolve_ingress_attribution is None or not trusted:
                return peer
            # A proxy may append its client as a header of its own; ``get`` would
            # return the first one, which the client can choose.
            get_all = getattr(headers, "getlist", None)
            forwarded = (
                ", ".join(get_all("x-forwarded-for")) if get_all
                else headers.get("x-forwarded-for")
            )
            attr = resolve_ingress_attribution(
                peer_ip=peer,
                forwarded_for=parse_forwarded_for(forwarded),
                real_ip=headers.get("x-real-ip"),
                trusted_proxies=trusted,
            )
            if attr.fail_closed:
                return f"proxy:{peer}"
            return attr.client_ip

        def _trust_operator_header(request) -> bool:
            """Whether ``X-Operator-Id`` may be trusted for this request.

            Opt-in only (``gateway.trust_operator_header: true``, default off),
            and only when the socket peer is a declared trusted proxy — the
            proxy is then responsible for stamping (and overwriting) the header.
            """
            loaded = getattr(self, "_loaded_config", None) or {}
            gw = loaded.get("gateway", {}) if isinstance(loaded, dict) else {}
            if isinstance(gw, dict) and "trust_operator_header" in gw:
                enabled = gw.get("trust_operator_header") is True
            else:
                enabled = getattr(self.config, "trust_operator_header", False) is True
            if not enabled:
                return False
            peer = request.client.host if request.client else ""
            try:
                from praisonaiagents.gateway.protocols import _is_trusted_hop
            except ImportError:
                return False
            return bool(peer) and _is_trusted_hop(peer, _trusted_proxy_list())

        def _resolve_operator_identity(request) -> str:
            """Derive a stable, non-secret operator identity for the audit trail.

            Resolution order (most to least specific), so multi-operator
            deployments can attribute decisions to an *individual* rather than
            to a shared credential:

            This identity is used for *authorization* (approval custody), so it
            never comes from a header the caller controls by default:

            1. ``X-Operator-Id`` — only when ``gateway.trust_operator_header``
               is enabled *and* the request arrives from a declared trusted
               proxy that stamps it per user (SSO layer). Otherwise ignored.
            2. A short digest of the operator token. The token is a secret and
               must never be logged, so we hash it; distinct tokens yield
               distinct identities. Holders of the *same* token collapse to one
               identity by design (that is the identity that token represents).
            3. The client IP, then ``"gateway"`` when nothing else is available
               (e.g. loopback bypass).
            """
            if _is_trusted_proxy_mode():
                peer_ip = request.client.host if request.client else ""
                principal = _authenticate_trusted_proxy(peer_ip, request.headers)
                if principal is not None:
                    return f"operator:{principal.identity}"
            explicit = request.headers.get("x-operator-id", "").strip()
            if explicit and _trust_operator_header(request):
                # Bound + sanitised so a header value can't bloat or corrupt the
                # audit row; it is a handle, not a secret.
                return f"operator:{explicit[:64]}"
            token = _extract_request_token(request)
            if token:
                digest = hashlib.sha256(token.encode("utf-8")).hexdigest()[:12]
                return f"operator:{digest}"
            client_ip = request.client.host if request.client else None
            if not client_ip:
                return "gateway"
            subject = _client_subject(client_ip, request.headers)
            return f"operator:{subject}"

        async def info(request):
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            api_cfg = getattr(self.config, "api", None)
            agent_limit = _resolve_operator_agents(request)
            return JSONResponse({
                "name": "PraisonAI Gateway",
                "version": _installed_gateway_version(),
                "protocol_version": GATEWAY_PROTOCOL_VERSION,
                "agents": [a for a in self._agents if agent_limit is None or a in agent_limit],
                "sessions": len(self._sessions),
                "clients": len(self._clients),
                "api": api_cfg.to_dict() if api_cfg is not None else {},
                # The caller's effective operator scopes, so `gateway status`
                # can tell "reachable but under-authorised" apart (#5776).
                "scopes": _resolve_operator_scopes(request),
            })
        
        async def _reject_connection(
            websocket: WebSocket,
            *,
            close_code: int,
            error: HelloError,
        ) -> None:
            """Reject a connection with a structured ``hello_error`` envelope.

            Accepts the socket so an application-level frame carrying the
            machine-readable ``(code, next_step, retry_after_seconds)`` recovery
            envelope can be delivered, then closes with the transport code.
            Best-effort: if the frame cannot be sent we still close the socket.
            """
            try:
                await websocket.accept()
                await websocket.send_json(error.to_dict())
            except Exception as exc:
                logger.debug(
                    f"Could not deliver hello_error envelope ({error.code.value}): {exc}"
                )
            try:
                await websocket.close(code=close_code, reason=error.message)
            except Exception as exc:
                logger.debug(
                    f"Could not close rejected websocket ({error.code.value}): {exc}"
                )

        async def websocket_endpoint(websocket: WebSocket):
            # Raw socket peer: used for the loopback exemption decision (a
            # trusted proxy hop is not loopback) and as the fail-closed bucket.
            peer_ip = websocket.client.host if websocket.client else "unknown"
            # Resolve the real client behind a declared trusted proxy so per-IP
            # rate-limit/budget buckets are not collapsed onto the proxy peer
            # (Issue #5312). Falls back to the peer when no proxy is trusted.
            client_ip = _client_subject(peer_ip, websocket.headers)

            # Rate limiting for WebSocket upgrades (exempt loopback per acceptance criteria)
            # Only a *direct* local connection is exempt: a loopback peer that
            # carries forwarding headers is a local proxy relaying remote
            # clients (uvicorn proxy_headers is off, #6428).
            _direct_local = (
                is_loopback(peer_ip)
                and not _has_forwarding_headers(websocket.headers)
                and not self._tunnel_provider
            )
            # With a tunnel, a loopback bind serves remote clients as well.
            _local_bind = is_loopback(self._host) and not self._tunnel_provider
            if not _direct_local and not _local_bind:
                if not _ws_upgrade_rate.allow("ws_upgrade", client_ip):
                    retry = _ws_upgrade_rate.time_until_allowed("ws_upgrade", client_ip)
                    await _reject_connection(
                        websocket,
                        close_code=4008,
                        error=HelloError(
                            code=ConnectErrorCode.RATE_LIMITED,
                            message="Too many connection attempts",
                            next_step=ConnectRecoveryStep.WAIT_THEN_RETRY,
                            retry_after_seconds=max(1, int(retry)) if retry else None,
                        ),
                    )
                    logger.warning(f"WebSocket upgrade rate limited for {client_ip} (retry in {retry:.0f}s)")
                    return

            # Pre-auth concurrent-connection budget (Issue #2620). Bound the
            # number of *unauthenticated* sockets one source IP may hold open at
            # once so a hostile client cannot park many half-open connections up
            # to max_connections. Loopback is exempt so local CLIs are never
            # locked out. The slot is released on auth-success or on close.
            _ip_is_loopback = _direct_local or _local_bind
            _released = {"done": False}

            def _release_budget():
                # Release the pre-auth slot exactly once (on auth-success or
                # close), so an authenticated connection no longer counts
                # against the unauthenticated budget.
                if not _released["done"] and not _ip_is_loopback:
                    _released["done"] = True
                    _preauth_budget.release(client_ip)

            if not _ip_is_loopback:
                if not _preauth_budget.acquire(client_ip):
                    await _reject_connection(
                        websocket,
                        close_code=4029,
                        error=HelloError(
                            code=ConnectErrorCode.RATE_LIMITED,
                            message="Too many unauthenticated connections",
                            next_step=ConnectRecoveryStep.WAIT_THEN_RETRY,
                        ),
                    )
                    logger.warning(
                        f"WebSocket pre-auth connection budget exhausted for {client_ip}"
                    )
                    return

            try:
                await _connect_ws(websocket, client_ip, _release_budget)
            finally:
                _release_budget()
            return

        async def _connect_ws(websocket, client_ip, _release_budget):
            # Origin validation (CSWSH defense)
            origin = websocket.headers.get("origin")
            try:
                if not check_origin(origin, self.config.allowed_origins, self._host):
                    await _reject_connection(
                        websocket,
                        close_code=4003,
                        error=HelloError(
                            code=ConnectErrorCode.ORIGIN_NOT_ALLOWED,
                            message="Origin not allowed",
                            next_step=ConnectRecoveryStep.DO_NOT_RETRY,
                        ),
                    )
                    logger.warning(f"WebSocket connection rejected: origin '{origin}' not in allowed list")
                    return
            except (GatewayStartupError, ValueError) as e:
                # check_origin() raises ValueError when an external bind has no
                # allowed_origins configured; route both through the structured
                # configuration_error envelope rather than the generic error path.
                await _reject_connection(
                    websocket,
                    close_code=4003,
                    error=HelloError(
                        code=ConnectErrorCode.CONFIGURATION_ERROR,
                        message="Configuration error",
                        next_step=ConnectRecoveryStep.DO_NOT_RETRY,
                    ),
                )
                logger.error(f"WebSocket connection failed due to configuration error: {e}")
                return

            # Authenticate WebSocket via trusted-proxy identity, session cookie, bearer, or query param
            operator_token: Optional[str] = None
            ws_proxy_principal = None
            ws_trusted_proxy_mode = _is_trusted_proxy_mode()
            if ws_trusted_proxy_mode or self.config.auth_token:
                authenticated = False

                if ws_trusted_proxy_mode:
                    ws_peer = websocket.client.host if websocket.client else ""
                    ws_proxy_principal = _authenticate_trusted_proxy(
                        ws_peer, websocket.headers
                    )
                    if ws_proxy_principal is not None:
                        authenticated = True

                # Try cookie-based authentication when bearer token auth is also configured
                if not authenticated and self.config.auth_token:
                    try:
                        from .cookie_auth import CookieAuthManager
                        auth_manager = CookieAuthManager(secret_key=self.config.auth_token)
                        cookie_header = websocket.headers.get("cookie", "")
                        token_from_cookie = auth_manager.extract_token_from_cookies(cookie_header)
                        if token_from_cookie and auth_manager.is_token_valid(token_from_cookie):
                            authenticated = True
                            operator_token = token_from_cookie
                    except ImportError:
                        pass
                
                # Then ``Authorization: Bearer`` (bundled client, Issue #6307),
                # falling back to the legacy ``?token=`` query param.
                if not authenticated and self.config.auth_token:
                    auth_header = websocket.headers.get("authorization", "")
                    ws_token = (
                        auth_header[7:] if auth_header.startswith("Bearer ") else ""
                    ) or websocket.query_params.get("token", "")
                    if ws_token:
                        ok, retry = await _operator_token_check(
                            ws_token,
                            websocket.client.host if websocket.client else "unknown",
                            websocket.headers,
                        )
                        if retry > 0:
                            await _reject_connection(
                                websocket,
                                close_code=4008,
                                error=HelloError(
                                    code=ConnectErrorCode.RATE_LIMITED,
                                    message="Too many authentication attempts",
                                    next_step=ConnectRecoveryStep.WAIT_THEN_RETRY,
                                    retry_after_seconds=max(1, int(retry)),
                                ),
                            )
                            return
                        if ok:
                            authenticated = True
                            operator_token = ws_token

                if not authenticated:
                    await _reject_connection(
                        websocket,
                        close_code=4003,
                        error=HelloError(
                            code=ConnectErrorCode.AUTH_REQUIRED,
                            message="Authentication required",
                            next_step=ConnectRecoveryStep.REAUTHENTICATE,
                        ),
                    )
                    return
            
            await websocket.accept()
            # Auth succeeded: release the pre-auth budget slot so this now
            # authenticated connection no longer counts against the
            # unauthenticated per-IP budget.
            _release_budget()
            # A reload during ``accept`` does not know this client yet.
            if ws_proxy_principal is not None and ws_proxy_principal != _authenticate_trusted_proxy(
                ws_peer, websocket.headers
            ):
                await websocket.close(code=4003, reason="Authentication required")
                return
            client_id = str(uuid.uuid4())
            self._clients[client_id] = websocket
            self._register_client_conn(client_id, websocket)
            # Resolve operator scopes for this connection (per-principal under
            # trusted-proxy mode, or token policy / all scopes otherwise).
            if ws_proxy_principal is not None:
                self._client_scopes[client_id] = list(ws_proxy_principal.scopes)
                self._client_agents[client_id] = (
                    list(ws_proxy_principal.agents)
                    if ws_proxy_principal.agents is not None
                    else None
                )
                self._client_principals[client_id] = (
                    f"operator:{ws_proxy_principal.identity}"
                )
                self._client_proxy_identities[client_id] = ws_proxy_principal.identity
                self._client_proxy_peers[client_id] = ws_peer
            else:
                self._client_scopes[client_id] = self.config.resolve_scopes(operator_token)
                _resolve_agents = getattr(self.config, "resolve_agents", None)  # older core: unconfined
                self._client_agents[client_id] = (
                    _resolve_agents(operator_token) if _resolve_agents else None
                )
                if self.config.has_scope_policy:
                    self._client_principals[client_id] = _token_principal(operator_token)
            # Issue #2661: stamp the session with the active secret's generation
            # so a later rotation can force-close it (instant revocation).
            self._client_auth_generation[client_id] = self._auth_generation()
            # Per-connection unauthorized-frame flood guard (Issue #2620).
            from .rate_limiter import UnauthorizedFloodGuard
            _flood_guard = UnauthorizedFloodGuard(
                max_unauthorized=getattr(
                    self.config, "max_unauthorized_frames", 10
                ),
            )
            
            logger.info(f"Client connected: {client_id}")
            
            await self.emit(GatewayEvent(
                type=EventType.CONNECT,
                data={"client_id": client_id},
                source=client_id,
            ))
            
            try:
                while True:
                    data = await websocket.receive_json()
                    unauthorized = await self._handle_client_message(client_id, data)
                    if unauthorized:
                        _should_close = _flood_guard.note_unauthorized()
                        if _flood_guard.should_log():
                            logger.warning(
                                "Unauthorized frame from client %s (%d total, "
                                "%d suppressed)",
                                client_id,
                                _flood_guard.count,
                                _flood_guard.suppressed,
                            )
                        if _should_close:
                            logger.warning(
                                "Closing client %s: unauthorized-frame flood "
                                "(%d frames)",
                                client_id,
                                _flood_guard.count,
                            )
                            await websocket.close(code=4028)
                            break
            except WebSocketDisconnect:
                logger.info(f"Client disconnected: {client_id}")
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
            finally:
                self._clients.pop(client_id, None)
                await self._teardown_client_conn(client_id)
                self._client_scopes.pop(client_id, None)
                self._client_agents.pop(client_id, None)
                self._client_auth_generation.pop(client_id, None)
                self._release_client_session(client_id)
                
                await self.emit(GatewayEvent(
                    type=EventType.DISCONNECT,
                    data={"client_id": client_id},
                    source=client_id,
                ))
        
        # ── Approval endpoints ─────────────────────────────────────────
        # Lazy-import approval machinery so it doesn't slow down startup
        # or fail if optional deps are missing.
        from .exec_approval import Resolution, get_exec_approval_manager
        from .pairing_routes import create_pairing_routes

        _approval_mgr = get_exec_approval_manager()
        # Rehydrate any pending approvals persisted by a previous process so a
        # restart doesn't silently drop in-flight human approvals. No-op when
        # the manager has no durable store configured.
        try:
            await _approval_mgr.rehydrate()
        except Exception:
            logger.exception("Failed to rehydrate pending gateway approvals")
        _approval_rate = build_auth_rate_limiter(
            _auth_redis, max_attempts=10, window_seconds=60
        )
        _ws_upgrade_rate = build_auth_rate_limiter(
            _auth_redis, max_attempts=10, window_seconds=60
        )
        # Issue #2620: pre-auth concurrent-connection budget per source IP.
        from .rate_limiter import PreauthConnectionBudget
        _preauth_budget = PreauthConnectionBudget(
            max_per_ip=getattr(
                self.config, "preauth_max_connections_per_ip", 32
            ),
        )

        # Create pairing routes
        _pairing_routes = create_pairing_routes(
            self.pairing_store,
            _check_auth,
            _approval_rate,
            scope_checker=lambda request: _require_scope(request, OperatorScope.PAIRING),
        )

        async def approval_pending(request):
            """GET /api/approval/pending — list pending approval requests."""
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            scope_err = _require_scope(request, OperatorScope.APPROVALS)
            if scope_err:
                return scope_err

            peer_ip = request.client.host if request.client else "unknown"
            client_ip = _client_subject(peer_ip, request.headers)
            if not _approval_rate.allow("approval_pending", client_ip):
                retry = _approval_rate.time_until_allowed("approval_pending", client_ip)
                return JSONResponse(
                    {"error": "Rate limited", "retry_after_seconds": round(retry)},
                    status_code=429,
                )

            return JSONResponse({
                "pending": _approval_mgr.list_pending(
                    visible_to=_resolve_operator_identity(request),
                ),
                "allow_list": _approval_mgr.allowlist.list(),
            })

        async def approval_resolve(request):
            """POST /api/approval/resolve — approve or deny a tool request.

            Body: {"request_id": "...", "approved": true/false,
                   "reason": "...", "allow_always": false}
            """
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            scope_err = _require_scope(request, OperatorScope.APPROVALS)
            if scope_err:
                return scope_err

            peer_ip = request.client.host if request.client else "unknown"
            client_ip = _client_subject(peer_ip, request.headers)
            if not _approval_rate.allow("approval_resolve", client_ip):
                retry = _approval_rate.time_until_allowed("approval_resolve", client_ip)
                return JSONResponse(
                    {"error": "Rate limited", "retry_after_seconds": round(retry)},
                    status_code=429,
                )

            try:
                body = await request.json()
            except Exception:
                return JSONResponse({"error": "Invalid JSON"}, status_code=400)

            request_id = body.get("request_id", "")
            if not request_id:
                return JSONResponse(
                    {"error": "request_id is required"}, status_code=400,
                )

            from ..bots._approval_base import explicit_approval

            approved = explicit_approval(body.get("approved", False))
            resolution = Resolution(
                approved=approved,
                reason=str(body.get("reason", "")),
                allow_always=explicit_approval(body.get("allow_always", False)),
                scope_to_agent=body.get("scope_to_agent", True),
                scope_to_args=body.get("scope_to_args", False),
                resolver=_resolve_operator_identity(request),
            )

            found = _approval_mgr.resolve(request_id, resolution)
            if not found:
                return JSONResponse(
                    {"error": "Request not found, already resolved, or "
                     "resolver not authorised"},
                    status_code=404,
                )

            return JSONResponse({
                "resolved": True,
                "request_id": request_id,
                "approved": resolution.approved,
            })

        async def approval_allowlist(request):
            """GET/POST/DELETE /api/approval/allow-list

            GET    → list allow-listed tools (and scoped grants)
            POST   → add a tool: {"tool_name": "...", "agent_id": "..."}
            DELETE → remove a tool: {"tool_name": "...", "agent_id": "..."}

            ``agent_id`` is optional. When omitted the grant applies to any
            agent (legacy behaviour); when provided the grant is scoped to that
            agent only. Grants are durable and survive gateway restarts.
            """
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err

            if request.method == "GET":
                resp = {"allow_list": _approval_mgr.allowlist.list()}
                list_scoped = getattr(
                    _approval_mgr.allowlist, "list_scoped", None
                )
                if callable(list_scoped):
                    try:
                        resp["grants"] = list_scoped()
                    except Exception:
                        logger.exception("Failed to list scoped approval grants")
                return JSONResponse(resp)

            # Mutating the approval allow-list is security-sensitive. Check the
            # scope *before* consuming the rate-limit budget so a read-only
            # client cannot drain a source IP's budget (which would otherwise
            # cause 429s on legitimate GETs from the same IP).
            scope_err = _require_scope(request, OperatorScope.APPROVALS)
            if scope_err:
                return scope_err

            peer_ip = request.client.host if request.client else "unknown"
            client_ip = _client_subject(peer_ip, request.headers)
            if not _approval_rate.allow("approval_allowlist", client_ip):
                retry = _approval_rate.time_until_allowed("approval_allowlist", client_ip)
                return JSONResponse(
                    {"error": "Rate limited", "retry_after_seconds": round(retry)},
                    status_code=429,
                )

            try:
                body = await request.json()
            except Exception:
                return JSONResponse({"error": "Invalid JSON"}, status_code=400)

            tool_name = body.get("tool_name", "")
            if not tool_name:
                return JSONResponse(
                    {"error": "tool_name is required"}, status_code=400,
                )

            agent_id = body.get("agent_id")
            if agent_id is not None:
                if not isinstance(agent_id, str) or not agent_id.strip():
                    return JSONResponse(
                        {"error": "agent_id must be a non-empty string"},
                        status_code=400,
                    )
                agent_id = agent_id.strip()

            if request.method == "POST":
                if agent_id and hasattr(_approval_mgr.allowlist, "add_scoped"):
                    _approval_mgr.allowlist.add_scoped(
                        agent_id=agent_id, tool_name=tool_name,
                        approver="gateway:operator",
                    )
                    return JSONResponse({"added": tool_name, "agent_id": agent_id})
                _approval_mgr.allowlist.add(tool_name)
                return JSONResponse({"added": tool_name})
            elif request.method == "DELETE":
                if agent_id and hasattr(_approval_mgr.allowlist, "revoke_scoped"):
                    removed = _approval_mgr.allowlist.revoke_scoped(
                        agent_id=agent_id, tool_name=tool_name,
                    )
                    if not removed:
                        return JSONResponse(
                            {"error": f"'{tool_name}' not granted for agent "
                                      f"'{agent_id}'"},
                            status_code=404,
                        )
                    return JSONResponse({"removed": tool_name, "agent_id": agent_id})
                removed = _approval_mgr.allowlist.remove(tool_name)
                if not removed:
                    return JSONResponse(
                        {"error": f"'{tool_name}' not in allow-list"},
                        status_code=404,
                    )
                return JSONResponse({"removed": tool_name})

            return JSONResponse({"error": "Method not allowed"}, status_code=405)

        # ── Magic Link Authentication ────────────────────────────────────
        from .magic_link import MagicLinkStore
        from .cookie_auth import create_auth_manager_from_env
        
        # Initialize magic link store and rate limiter
        _magic_store = MagicLinkStore()
        _magic_rate = build_auth_rate_limiter(
            _auth_redis, max_attempts=5, window_seconds=60
        )
        
        async def magic_link_handler(request):
            """Handle GET /?link=<nonce> magic link authentication."""
            nonce = request.query_params.get("link", "")
            if not nonce:
                # No magic link, redirect to auth required page or return 401
                return JSONResponse(
                    {"error": "Authentication required. Get a fresh link: praisonai gateway mint-link"},
                    status_code=401
                )
            
            client_ip = _client_subject(
                request.client.host if request.client else None, request.headers
            )
            if not _magic_rate.allow("magic_link", client_ip):
                retry = _magic_rate.time_until_allowed("magic_link", client_ip)
                return JSONResponse(
                    {"error": "Rate limited", "retry_after_seconds": round(retry)},
                    status_code=429,
                )
            
            # Try to consume the nonce
            if not _magic_store.consume(nonce):
                return JSONResponse(
                    {"error": "This link was already used or has expired. Get a fresh one: praisonai gateway mint-link"},
                    status_code=401
                )
            
            # Create session cookie
            try:
                auth_manager = create_auth_manager_from_env()
                if not auth_manager:
                    return JSONResponse(
                        {"error": "Cookie authentication not available"},
                        status_code=500
                    )
                
                session_token = auth_manager.create_session(
                    user_id="gateway_user",
                    auth_method="magic_link"
                )
                
                # Determine if HTTPS
                is_https = (
                    request.headers.get("x-forwarded-proto") == "https" or
                    request.url.scheme == "https"
                )
                
                cookie_header = auth_manager.create_cookie_header(
                    session_token,
                    secure=is_https,
                    http_only=True,
                    same_site="Strict"
                )
                
                # Redirect to remove the nonce from URL
                from starlette.responses import RedirectResponse
                # Relative redirect keeps the public scheme/host behind an
                # HTTPS proxy (uvicorn proxy_headers is off, #6428).
                response = RedirectResponse(
                    url=request.url.path or "/",
                    status_code=302
                )
                response.headers["Set-Cookie"] = cookie_header
                return response
                
            except ImportError:
                return JSONResponse(
                    {"error": "Cookie authentication dependencies not available"},
                    status_code=500
                )
        
        # Channel control endpoints
        async def pause_channel_handler(request) -> JSONResponse:
            """POST /api/channels/{name}/pause — pause a channel."""
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            scope_err = _require_scope(request, OperatorScope.ADMIN)
            if scope_err:
                return scope_err
            channel_name = request.path_params["name"]
            success = self.pause_channel(channel_name)
            return JSONResponse({
                "success": success,
                "message": f"Channel '{channel_name}' {'paused' if success else 'could not be paused'}"
            })
        
        async def resume_channel_handler(request) -> JSONResponse:
            """POST /api/channels/{name}/resume — resume a paused channel."""
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            scope_err = _require_scope(request, OperatorScope.ADMIN)
            if scope_err:
                return scope_err
            channel_name = request.path_params["name"]
            success = self.resume_channel(channel_name)
            return JSONResponse({
                "success": success,
                "message": f"Channel '{channel_name}' {'resumed' if success else 'could not be resumed'}"
            })
        
        async def reconnect_channel_handler(request) -> JSONResponse:
            """POST /api/channels/{name}/reconnect — reconnect a channel."""
            auth_err = await _check_auth(request)
            if auth_err:
                return auth_err
            scope_err = _require_scope(request, OperatorScope.ADMIN)
            if scope_err:
                return scope_err
            channel_name = request.path_params["name"]
            success = self.reconnect_channel(channel_name)
            return JSONResponse({
                "success": success,
                "message": f"Channel '{channel_name}' {'reconnected' if success else 'could not be reconnected'}"
            })
        
        async def wake_handler(request) -> JSONResponse:
            """POST /_wake — resume from scale-to-zero dormancy (Issue #6720).

            The target for ``scale_to_zero.wake_url``: a host autostart proxy or
            cron pinger calls it after a suspend. Idempotent.
            """
            was_dormant = self._is_dormant
            await self.wake()
            return JSONResponse({"status": "awake", "was_dormant": was_dormant})

        async def _check_hook_auth(request, hook) -> Optional[JSONResponse]:
            """Authenticate an inbound hook request.

            Prefers a hook-specific ``auth`` secret when configured; otherwise
            falls back to the gateway's standard auth (``_check_auth``). The
            secret is accepted only via ``Authorization: Bearer <token>`` and
            compared in constant time. A query-parameter token is deliberately
            not accepted: it would be written verbatim into the server's (and
            any reverse-proxy's) access logs, leaking the shared secret.
            """
            secret = getattr(hook, "auth", None)
            if not secret:
                err = await _check_auth(request)
                token = "" if err else _extract_request_token(request) or ""
                if self._listed_operator_token(token) and not token_matches(token, self.config.auth_token):
                    # A hook runs an agent: an operator's own token needs "write".
                    return _require_scope(request, OperatorScope.WRITE)
                return err
            auth_header = request.headers.get("authorization", "")
            token = auth_header[7:] if auth_header.startswith("Bearer ") else ""
            if not token:
                return JSONResponse(
                    {"error": "Authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if not secrets.compare_digest(token, str(secret)):
                return JSONResponse(
                    {"error": "Invalid authentication token"}, status_code=403,
                )
            return None

        async def hook_handler(request) -> JSONResponse:
            """POST /hooks/{path} — generic inbound event trigger (Issue #2281).

            Authenticates, deduplicates, resolves a session, runs the agent (or
            wakes a session) and delivers the reply through a channel bot.
            """
            path = request.path_params.get("path", "")
            hook = self.get_hook(path)
            if hook is None or not getattr(hook, "enabled", True):
                return JSONResponse({"error": "hook not found"}, status_code=404)

            from .hook_coalescer import _policy

            policy = _policy(self, hook)
            # Token auth (gateway ``auth_token`` or hook ``auth``) is required
            # unless the hook explicitly opted into ``signature_only`` (#6034);
            # ``HookConfig`` only allows that with a secret and a replay-bounded
            # scheme. It runs before the body is read so unauthenticated
            # requests fail early.
            verify = getattr(hook, "verify_signature", None)
            signed = callable(verify) and bool(getattr(hook, "secret", None))
            signature_only = signed and getattr(hook, "signature_only", False) is True
            generation = None
            if hook.coalesce and not hook.auth and not signature_only:
                generation = self._auth_generation()
            limit = None
            if not signature_only or getattr(hook, "auth", None):
                auth_err = await _check_hook_auth(request, hook)
                if auth_err:
                    return auth_err
                # With the gateway's own token, the agents of its grant count.
                limit = None if getattr(hook, "auth", None) else _resolve_operator_agents(request)
                if (
                    limit is not None and hook.action == "agent" and not getattr(hook, "deliver_only", False)
                    and (hook.agent or next(iter(self._agents), None)) not in limit
                ):
                    return JSONResponse(
                        {"error": "This token cannot use the agent of this hook"}, status_code=403,
                    )
            elif not request.headers.get(getattr(hook, "signature_header", None) or ""):
                # Signature is the only credential: with no signature header the
                # request cannot authenticate, so reject it before buffering.
                return JSONResponse({"error": "invalid signature"}, status_code=401)

            import json

            # Read the raw body once so an HMAC signature can be verified over
            # the exact bytes the provider signed, then parse it as JSON. The
            # read is capped so an unauthenticated sender cannot exhaust memory.
            too_large = JSONResponse({"error": "payload too large"}, status_code=413)
            try:
                if int(request.headers.get("content-length") or 0) > _HOOK_MAX_BODY_BYTES:
                    return too_large
            except ValueError:
                return JSONResponse({"error": "invalid content-length"}, status_code=400)
            chunks, size = [], 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > _HOOK_MAX_BODY_BYTES:
                    return too_large
                chunks.append(chunk)
            raw_body = b"".join(chunks)

            # Provider signature verification (#3165). Fail-closed: when a
            # ``secret`` is configured, a missing/invalid signature is rejected
            # with 401 before any agent runs.
            if signed and not verify(raw_body, dict(request.headers)):
                return JSONResponse(
                    {"error": "invalid signature"}, status_code=401,
                )

            try:
                payload = json.loads(raw_body) if raw_body else {}
            except ValueError:
                # Malformed JSON: reject rather than silently running on {} so a
                # bad request never triggers an agent with an unintended message.
                return JSONResponse(
                    {"error": "Invalid JSON. Send a JSON object payload."},
                    status_code=400,
                )
            if not isinstance(payload, dict):
                payload = {"value": payload}

            # Event-type filter (#3165): a delivery whose event is not in the
            # configured allow-list is acknowledged (200) without spending a
            # turn, so an unrelated webhook event is a cheap no-op.
            event_allowed = getattr(hook, "event_allowed", None)
            if callable(event_allowed) and not event_allowed(
                payload, dict(request.headers)
            ):
                return JSONResponse({"ok": True, "skipped": "event"})

            from ..bots._idempotency import SqliteIdempotencyStore

            def unavailable(error="coalesced hook storage unavailable or full"):
                return JSONResponse(
                    {"ok": False, "error": error}, status_code=503, headers={"Retry-After": "30"},
                )

            duplicate = {"ok": True, "deduplicated": True}

            def repeated():
                """Answer a repeat with the state of the first request, if still known."""
                known = self._hook_receipts.get(idem)
                if known is None:
                    return JSONResponse(duplicate)
                brief = {**duplicate, "state": known["state"]}
                if limit is not None and known.get("agent") not in limit:
                    return JSONResponse(brief)  # The hook may have run another agent then.
                try:
                    return JSONResponse({**duplicate, **known})
                except UnicodeEncodeError:  # a session key with a lone surrogate
                    return JSONResponse(brief)

            try:
                idem = hook.resolve_idempotency_key(payload)
                group = hook.resolve_coalesce_key(payload)
                durable = self._sqlite_hooks()
                if (group is not None and durable and generation is not None
                        and self._temporary_auth_generation == generation):
                    return unavailable("Set GATEWAY_AUTH_TOKEN or hook auth for durable coalescing")

                store = await self._sqlite_hook_store() if durable else self._get_hook_idem_store()

                def route_current():
                    return (
                        self._hook_idem is store and self.get_hook(path) is hook and hook.enabled
                        and _policy(self, hook) == policy
                    )

                if not route_current():
                    return unavailable("Hook configuration changed; retry")
                if self._hook_fallback_hit(idem):
                    return repeated()

                receipt = None
                if durable and group is not None:
                    # SQLite admits both the event and the pending group or neither.
                    if not isinstance(store, SqliteIdempotencyStore):
                        return unavailable()
                    receipt = await self._get_hook_coalescer().submit_durable(
                        self, store, idem, group, hook, payload, policy,
                    )
                    if receipt is None:
                        return unavailable()
                    if receipt[0] == "immediate":
                        return JSONResponse(duplicate)
                    if receipt[0] == "inflight":
                        return JSONResponse({**duplicate, "state": "executing"}, status_code=202)
                elif not durable and self._hook_coalescer is not None:
                    receipt = await self._hook_coalescer.retained_receipt(idem)
                    if not route_current():
                        return unavailable("Hook configuration changed; retry")

                if receipt is None:
                    if isinstance(store, SqliteIdempotencyStore):
                        # A retry can omit the grouping field. Read its receipt
                        # atomically with the reservation decision.
                        claim = await _reserve_sqlite_hook(store, idem, lambda _: route_current())
                        if claim is None:
                            return unavailable("Hook configuration changed; retry")
                        stamp, receipt = claim
                        if stamp is None and receipt is None:
                            return repeated()
                    elif durable and await asyncio.to_thread(self._has_hook_history):
                        # The route may no longer coalesce; its prior receipts still count.
                        return unavailable()
                    elif not route_current():
                        return unavailable("Hook configuration changed; retry")
                    elif not store.reserve(idem):
                        return repeated()
            except UnicodeEncodeError:
                return JSONResponse({"error": "hook text must be valid UTF-8"}, status_code=400)
            except (sqlite3.Error, OSError):
                logger.error("Could not persist hook admission")
                return unavailable()

            if receipt is not None:
                state, count, duplicate = receipt
                status = {"accepted": 202, "executing": 202, "completed": 200}.get(state, 409)
                body = {"ok": status < 400, "state": state, "coalesced": True}
                if duplicate:
                    body["deduplicated"] = True
                if count is not None:
                    body["pending"] = count
                return JSONResponse(body, status_code=status)

            # A new claim makes any receipt of an expired one obsolete.
            receipts, own = self._hook_receipts, {"state": "executing"}
            receipts.pop(idem, None)

            async def release():
                if receipts.get(idem) is own:  # A newer claim may own the key after the lease expired.
                    del receipts[idem]
                if isinstance(store, SqliteIdempotencyStore):
                    await asyncio.to_thread(store.release, idem, reserved_at=stamp)
                else:
                    store.release(idem)

            # Memory and Redis retain the process-local burst buffer (#5867).
            if group is not None:
                pending = self._get_hook_coalescer().submit(group, hook, payload)
                if pending is None:
                    await release()
                    return JSONResponse(
                        {"ok": False, "error": "too many pending coalesced groups"},
                        status_code=503, headers={"Retry-After": "30"},
                    )
                await _hook_store_call(store, "record", idem)
                return JSONResponse(
                    {"ok": True, "coalesced": True, "pending": pending},
                    status_code=202,
                )

            receipts[idem] = own
            if len(receipts) > _MAX_HOOK_RECEIPTS:
                receipts.popitem(last=False)
            try:
                result = await self._run_hook(hook, payload, route_current=route_current)
            except asyncio.CancelledError:
                own["state"] = "uncertain"  # The key stays reserved; tools may have run.
                raise
            except Exception as e:  # noqa: BLE001
                await release()
                logger.error("Hook '%s' execution error: %s", path, e)
                return JSONResponse(
                    {"ok": False, "error": str(e)}, status_code=500,
                )

            if limit is not None and result.get("found"):
                # The answer does not reveal sessions of other agents to a limited token.
                woken = self._sessions.get(result["session"])
                result["found"] = woken is not None and woken.agent_id in limit

            ok = result.get("ok", False)
            # An interrupted in-flight turn may already have changed external state.
            uncertain = result.get("state") == "uncertain"
            retain = ok or uncertain
            if retain:
                own["state"] = "uncertain" if uncertain else "completed"
                own.update({
                    k: result[k] for k in _HOOK_RECEIPT_FIELDS
                    if k in result and len(str(result[k])) <= _MAX_HOOK_RECEIPT_TEXT
                })
            if isinstance(store, SqliteIdempotencyStore) and retain:
                await asyncio.to_thread(store.record, idem, immediate=True)
            elif retain:
                store.record(idem)
            else:
                await release()
                if result.get("configuration_changed"):
                    return unavailable("Hook configuration changed; retry")
            status = 200 if ok else 500
            return JSONResponse(result, status_code=status)

        async def webhooks_handler(request) -> "JSONResponse":
            """{GET,POST} /webhooks/{channel} — shared platform-webhook ingress.

            Issue #5146: serve every ``mode: webhook`` channel that runs in
            shared-listener mode (no explicit ``webhook_port``) through this one
            listener, routed by path, instead of each adapter binding its own
            private port. Verification is delegated to the adapter's own
            ``handle_shared_request`` (which enforces the
            ``WebhookVerifierProtocol`` fail-closed); an unknown path returns
            404 so it can never fall through to another channel's handler.
            """
            from starlette.responses import PlainTextResponse

            channel = request.path_params.get("channel", "")
            adapter = self._webhook_channels.get(channel)
            if adapter is None:
                return JSONResponse({"error": "webhook not found"}, status_code=404)

            raw_body = await request.body()
            handler = getattr(adapter, "handle_shared_request", None)
            if not callable(handler):
                return JSONResponse(
                    {"error": "webhook not available"}, status_code=404
                )
            try:
                status, text = await handler(
                    raw_body=raw_body,
                    headers=dict(request.headers),
                    query=dict(request.query_params),
                )
            except Exception:  # noqa: BLE001
                logger.error(
                    "Shared webhook dispatch failed for channel %r",
                    channel,
                    exc_info=True,
                )
                return PlainTextResponse("Dispatch failed", status_code=500)
            return PlainTextResponse(text, status_code=status)

        routes = [
            Route("/", magic_link_handler, methods=["GET"]),
            Route("/hooks/{path:path}", hook_handler, methods=["POST"]),
            Route(
                "/webhooks/{channel}",
                webhooks_handler,
                methods=["GET", "POST"],
            ),
            Route("/health", health, methods=["GET"]),
            Route("/ready", ready, methods=["GET"]),
            Route("/live", live, methods=["GET"]),
            Route("/metrics", _guard(metrics, OperatorScope.READ), methods=["GET"]),
            Route("/info", _guard(info, OperatorScope.READ), methods=["GET"]),
            Route("/api/approval/pending", _guard(approval_pending, OperatorScope.APPROVALS), methods=["GET"]),
            Route("/api/approval/resolve", _guard(approval_resolve, OperatorScope.APPROVALS), methods=["POST"]),
            Route("/api/approval/allow-list", _guard(approval_allowlist, OperatorScope.READ), methods=["GET", "POST", "DELETE"]),
            Route("/api/pairing/pending", _guard(_pairing_routes["pending"], OperatorScope.PAIRING), methods=["GET"]),
            Route("/api/pairing/approve", _guard(_pairing_routes["approve"], OperatorScope.PAIRING), methods=["POST"]),
            Route("/api/pairing/revoke", _guard(_pairing_routes["revoke"], OperatorScope.PAIRING), methods=["POST"]),
            Route("/api/channels/{name}/pause", _guard(pause_channel_handler, OperatorScope.ADMIN), methods=["POST"]),
            Route("/api/channels/{name}/resume", _guard(resume_channel_handler, OperatorScope.ADMIN), methods=["POST"]),
            Route("/api/channels/{name}/reconnect", _guard(reconnect_channel_handler, OperatorScope.ADMIN), methods=["POST"]),
            Route("/_wake", _guard(wake_handler, OperatorScope.ADMIN), methods=["POST"]),
            WebSocketRoute("/ws", websocket_endpoint),
        ]
        from .portals import portal_routes
        routes += portal_routes(self, _guard, _client_subject)

        # Issue #2715: additive, config-gated OpenAI-compatible / MCP protocol
        # surfaces on the SAME app and auth. Each request dispatches into the
        # gateway's own registered agents and shares its session store and
        # admission gate, so OpenAI-SDK/MCP clients reach the same stateful
        # agent as chat users. Disabled by default (config.api.*).
        api_cfg = getattr(self.config, "api", None)
        if api_cfg is not None and getattr(api_cfg, "enabled", False):
            from .api_endpoints import GatewayApiEndpoints
            self._api_endpoints = GatewayApiEndpoints(self)

            def _api_guarded(handler, scope=OperatorScope.WRITE):
                async def _wrapped(request):
                    # Issue #6215 / #8279: bind per-user budget & verified proxy identity post-auth.
                    self._api_endpoints._bind_rate_key(
                        request,
                        operator_identity=_resolve_verified_proxy_identity(request),
                    )
                    self._api_endpoints._agent_limit_var.set(_resolve_operator_agents(request))
                    return await handler(request)
                return _guard(_wrapped, scope)

            if api_cfg.openai:
                routes += [
                    Route(
                        "/v1/chat/completions",
                        _api_guarded(self._api_endpoints.openai_chat),
                        methods=["POST"],
                    ),
                    Route(
                        "/v1/responses",
                        _api_guarded(self._api_endpoints.openai_responses),
                        methods=["POST"],
                    ),
                    # Issue #5335: background/async runs — retrieve a stored
                    # Response by id and cancel an in-flight background run.
                    Route(
                        "/v1/responses/{id}",
                        _api_guarded(self._api_endpoints.openai_responses_get, OperatorScope.READ),
                        methods=["GET"],
                    ),
                    Route(
                        "/v1/responses/{id}/cancel",
                        _api_guarded(self._api_endpoints.openai_responses_cancel),
                        methods=["POST"],
                    ),
                    Route(
                        "/v1/models",
                        _api_guarded(self._api_endpoints.openai_models, OperatorScope.READ),
                        methods=["GET"],
                    ),
                ]
                logger.info("Gateway OpenAI-compatible API enabled (/v1/*)")
            if api_cfg.mcp:
                routes += [
                    Route(
                        "/mcp",
                        _api_guarded(self._api_endpoints.mcp_jsonrpc),
                        methods=["POST"],
                    ),
                ]
                logger.info("Gateway MCP endpoint enabled (/mcp)")

        # Cap every request body (shared helper, agent/request_limits.py)
        # before any handler buffers it: the SDK default, or the 25 MB hooks
        # already allowed if that is larger.
        from praisonaiagents.agent.request_limits import DEFAULT_MAX_BODY_BYTES, limit_request_body
        from starlette.middleware import Middleware

        body_cap = max(DEFAULT_MAX_BODY_BYTES, 25 * 1024 * 1024)
        def refuse_turns_while_draining(app):
            async def call(scope, receive, send):
                path = scope.get("path", "")
                # Only requests that start a turn: answers and cancels pass.
                if not (scope["type"] == "http" and scope["method"] == "POST" and (
                    path.startswith("/hooks/") or path in (
                        "/v1/chat/completions", "/v1/responses", "/mcp", "/_wake",
                    )
                )):
                    await app(scope, receive, send)
                    return
                if self._draining or self._shutdown_draining:
                    await JSONResponse(
                        {"error": {"code": "draining", "message": "The gateway is restarting."}},
                        status_code=503,
                        headers={"Retry-After": "5"},
                    )(scope, receive, send)
                    return
                self._http_turns += 1
                try:
                    await app(scope, receive, send)
                finally:
                    self._http_turns -= 1

            return call

        app = Starlette(
            routes=routes,
            middleware=[
                Middleware(refuse_turns_while_draining),
                Middleware(limit_request_body, max_bytes=body_cap),
            ],
        )
        
        from .port_utils import tls_files

        ssl_cert, ssl_key = tls_files(self.config)
        config = uvicorn.Config(
            app,
            host=self._host,
            port=self._port,
            log_level="warning",
            # Keep ``request.client`` the raw socket peer. Forwarded headers are
            # handled by the gateway's own ``trusted_proxies`` attribution;
            # uvicorn's rewrite would let a caller forge the peer (#6428).
            proxy_headers=False,
            ssl_certfile=ssl_cert,
            ssl_keyfile=ssl_key,
        )
        self._server = server = uvicorn.Server(config)

        async def announce_and_shutdown(sockets: Any = None) -> None:
            # SIGTERM and SIGINT end here without ``stop()`` (Issue #8066).
            # Before the first await: a turn must not slip in during the notice.
            self._close_admission_for_approvals()
            await self._announce_drain()
            # Approval answers arrive on these sockets, so wait before they close.
            await self._drain_pending_approvals()
            # Not only in the ``finally`` of ``serve()``: uvicorn then raises the
            # signal again, and an unhandled SIGTERM ends the process at once.
            await self._close_tunnel()
            await uvicorn.Server.shutdown(server, sockets)
            # A request admitted before the signal may have started its run only now.
            if self._shutdown_drain_timeout and self._background_runs():
                started = time.monotonic()
                left = max(0.0, self._shutdown_drain_timeout - self._drain_spent)
                await self._drain_active_sessions(reason="shutdown", timeout=left)
                self._drain_spent += time.monotonic() - started

        server.shutdown = announce_and_shutdown

        async def startup_then_tunnel(sockets: Any = None) -> None:
            # Here the port is ours, so no other program's service gets public,
            # and uvicorn handles SIGTERM, which else ends us without the tunnel.
            await uvicorn.Server.startup(server, sockets)
            await self._open_tunnel()
            if server.should_exit and server.started:
                # Stopped during the wait. Uvicorn before 0.45 then returns without
                # ``shutdown()``, which leaves the port open. Newer ones call it if
                # ``started`` is set, so clear that: once is enough.
                await server.shutdown(sockets)
                server.started = False

        if self._tunnel_provider:
            server.startup = startup_then_tunnel
        
        # Clear shutdown state so a stopped-then-restarted instance reports
        # ready again instead of being stuck reporting "draining".
        self._draining = False
        self._shutdown_draining = False
        if not self._managed_shutdown:  # plain ``start()``: the window is the config's
            self._shutdown_drain_timeout = self._shutdown_drain_timeout or getattr(
                self.config, "drain_timeout", None
            )
        # Stop and reload must share the same close state even before the first hook.
        self._get_hook_coalescer().reopen()
        self._is_running = True
        self._started_at = time.time()
        
        # Start session cleanup task if persistence is enabled
        if self._session_store:
            await self._start_session_cleanup()

        # Issue #6123: tell systemd when we are actually serving and keep its
        # watchdog fed from this loop (a wedged loop stops the pings). Started
        # before the boot-time recovery below so a long resume stays covered.
        if os.environ.get("NOTIFY_SOCKET") and self._sd_notify_task is None:
            self._sd_notify_task = asyncio.create_task(
                self._sd_notify_loop(), name="gateway-sd-notify"
            )

        # Issue #4603: record this boot in the durable lifecycle ledger before
        # anything else. This reads the prior sentinel, classifies whether the
        # previous process exited cleanly (an unclean/OOM death runs no signal
        # handler, so this is the only place it becomes visible), and restamps
        # ``phase="running"``. No-op when the ledger is unconfigured.
        if self._lifecycle_ledger is not None:
            try:
                self._lifecycle_ledger.record_boot()
            except Exception:
                logger.exception("Failed to record boot in lifecycle ledger")

        # Issue #4603: if the persistent restart-loop breaker has already
        # tripped across prior boots, skip the boot-time auto-resume re-drive
        # (which is what keeps crashing the process) while still serving fresh
        # inbound — instead of the supervisor respawning into the same crash.
        if self._auto_resume_suspended():
            logger.error(
                "Persistent restart-loop breaker tripped; suspending boot-time "
                "auto-resume of interrupted turns (still serving fresh inbound)"
            )
        else:
            # Issue #3379: re-drive any turn that was in-flight when a previous
            # process restarted, and proactively notify the originating channel.
            # Mirrors the durable approval rehydrate above; a no-op without a store.
            try:
                await self._resume_interrupted_turns()
            except Exception:
                logger.exception("Failed to resume interrupted turns on boot")

        # Issue #3881: drive recovery from the durable run ledger too. The
        # session-blob scan above is heuristic; the ledger is the source of
        # truth for runs that a crashed process left in flight. Reconcile them
        # to LOST and wake their origin channels. No-op without a core ledger.
        try:
            await self._recover_orphaned_runs()
        except Exception:
            logger.exception("Failed to recover orphaned runs on boot")

        logger.info(f"Gateway started on {'wss' if ssl_cert else 'ws'}://{self._host}:{self._port}")

        # Issue #3410: arm the opt-in event-loop liveness watchdog around the
        # serving loop. It runs on a dedicated OS thread, so it keeps probing
        # precisely when the loop wedges; on repeated missed probes it dumps
        # all-thread stacks and hard-exits with GATEWAY_RESTART_EXIT_CODE so
        # systemd/launchd/Docker relaunch the process. No-op when unconfigured.
        self._arm_watchdog()
        self._vitals.start(asyncio.get_running_loop())

        # Issue #2798/#3911: launch the connection-liveness heartbeat/reaper so
        # half-open peers are pinged and, on missing too many beats, reaped with
        # LIVENESS_TIMEOUT — releasing their session/presence/queue state. No-op
        # when the policy is disabled (``interval_ms == 0``).
        if self._liveness_task is None:
            self._liveness_task = asyncio.create_task(
                self._liveness_loop(), name="gateway-liveness"
            )

        # Issue #4603: fold a cheap ``/proc``+cgroup memory sample into the
        # durable lifecycle sentinel on a slow cadence, so a later signal-less
        # OOM/SIGKILL leaves the last memory reading behind for the next boot to
        # flag ``suspected_oom``. No-op when the ledger is unconfigured.
        if self._lifecycle_ledger is not None and self._ledger_heartbeat_task is None:
            self._ledger_heartbeat_task = asyncio.create_task(
                self._ledger_heartbeat_loop(), name="gateway-lifecycle-ledger"
            )
        try:
            # Lock cleanup on failure is handled by ``start()``.
            if self._sqlite_hooks() and await asyncio.to_thread(self._has_hook_history):
                self._get_hook_coalescer().start_recovery(self, self._hook_db_path())
            if self._tunnel_provider:
                from .tunnel import stop_on_hangup
                with stop_on_hangup(server):
                    await self._server.serve()
            else:
                await self._server.serve()
        finally:
            # Uvicorn leaves the port open when ``serve()`` is cancelled.
            for listener in getattr(server, "servers", ()):
                listener.close()
            if self._portals is not None:  # SIGTERM ends here without ``stop()``
                self._portals.close_all()
            await self._close_tunnel()
            self._disarm_watchdog()
            self._vitals.stop()
            if self._hook_coalescer is not None:
                # SIGTERM can unwind serve() without ever calling stop().
                own_deadline = self._watchdog is not None and not self._watchdog.deadline_armed
                if own_deadline:
                    self._arm_shutdown_deadline(
                        (self._lifecycle_drain_timeout or 0) + self._resolve_shutdown_grace(None)
                    )
                try:
                    await self._hook_coalescer.aclose()
                finally:
                    if own_deadline and not self._managed_shutdown:
                        self._cancel_shutdown_deadline()
            await self._cancel_liveness_task()
            await self._cancel_sd_notify_task()
            # #6140: SIGINT/SIGTERM unwinds here without ``stop()``; idempotent.
            await self._stop_outbound_hooks()
            # Issue #4603: ``serve()`` returns through here on every graceful
            # termination — the SIGINT/SIGTERM handler only flips
            # ``should_exit`` and uvicorn unwinds, so ``stop()`` is not
            # guaranteed to run. Stamp the clean-exit marker here (after
            # cancelling the sampler so it cannot re-stamp ``running``) so a
            # normal shutdown is not misreported as an unclean/OOM death on the
            # next boot. ``mark_exited`` is pid-owned and idempotent, so a later
            # explicit ``stop()`` is harmless.
            await self._cancel_ledger_heartbeat()
            if self._lifecycle_ledger is not None:
                try:
                    self._lifecycle_ledger.mark_exited()
                except Exception:
                    logger.debug(
                        "Failed to mark clean exit in lifecycle ledger (serve)"
                    )

    async def _open_tunnel(self) -> None:
        """Open the tunnel and print its address; without one, serve locally."""
        from .tunnel import GatewayTunnel

        loaded = self._loaded_config
        if loaded and not self._tunnel_override and not (loaded.get("gateway") or {}).get("tunnel"):
            return  # a reload removed it during the start
        tunnel = self._tunnel = GatewayTunnel(self._tunnel_provider, self._port, self._host)
        starting = asyncio.create_task(tunnel.start())
        try:
            # A stop request only sets ``should_exit``, and a reload that removes the
            # tunnel only takes it from ``self``, so look at both meanwhile.
            while not starting.done() and not self._server.should_exit and self._tunnel is tunnel:
                await asyncio.wait({starting}, timeout=0.2)
        finally:
            if not starting.done():
                starting.cancel()
                await asyncio.wait({starting})
                await tunnel.close()
        if starting.cancelled():
            return
        try:
            address = starting.result()
        except Exception as exc:
            logger.error(
                "No public address, serving locally only: %s", str(exc) or type(exc).__name__
            )
            return
        if self._tunnel is not tunnel:
            await tunnel.close()
            return
        # A browser page served from the public address sends it as its Origin.
        origins = self.config.allowed_origins or []
        if address not in origins:
            self.config.allowed_origins = [*origins, address]
            self._tunnel_origin = address
        print(f"Public URL: {address}", flush=True)

    async def _close_tunnel(self) -> None:
        """End the tunnel program, if one runs (idempotent)."""
        tunnel, self._tunnel = self._tunnel, None
        origin, self._tunnel_origin = self._tunnel_origin, None
        if origin:
            # The provider may give the address to somebody else next.
            self.config.allowed_origins = [
                o for o in self.config.allowed_origins or [] if o != origin
            ]
        if tunnel is not None:
            try:
                await tunnel.close()
            except Exception as exc:
                logger.warning("Could not close the tunnel: %s", exc)

    async def _cancel_liveness_task(self) -> None:
        """Stop the connection-liveness heartbeat/reaper task (idempotent)."""
        task = self._liveness_task
        self._liveness_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Liveness task exited with error on cancel")

    async def _sd_notify_loop(self) -> None:
        """Send systemd READY=1 once serving, then WATCHDOG=1 pings (#6123).

        Until READY=1, also sends EXTEND_TIMEOUT_USEC so a long boot-time
        recovery is not killed by ``TimeoutStartSec`` while the loop is alive.
        """
        from ..daemon.sd_notify import sd_notify, watchdog_interval

        interval = watchdog_interval()
        period = interval or 10.0
        tick = min(period, 0.5)
        ready = False
        last_ping = 0.0
        while True:
            if not ready and self._server is not None and getattr(
                self._server, "started", False
            ):
                sd_notify("READY=1")
                ready = True
                if interval is None:
                    return
            now = time.monotonic()
            if now - last_ping >= period:
                if interval:
                    sd_notify("WATCHDOG=1")
                if not ready:
                    sd_notify(f"EXTEND_TIMEOUT_USEC={int(period * 3_000_000)}")
                last_ping = now
            await asyncio.sleep(tick)

    async def _cancel_sd_notify_task(self) -> None:
        """Stop the systemd notifier and report STOPPING=1 (idempotent)."""
        task = self._sd_notify_task
        self._sd_notify_task = None
        if task is None:
            return
        from ..daemon.sd_notify import sd_notify

        sd_notify("STOPPING=1")
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass

    async def _cancel_ledger_heartbeat(self) -> None:
        """Stop the lifecycle-ledger memory-sample heartbeat (idempotent)."""
        task = self._ledger_heartbeat_task
        self._ledger_heartbeat_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Lifecycle-ledger heartbeat exited with error")

    async def _ledger_heartbeat_loop(self) -> None:
        """Periodically fold a memory sample into the durable lifecycle sentinel.

        Best-effort and cheap (<1ms of ``/proc``+cgroup I/O per tick). Runs only
        while the ledger is configured; any error is swallowed so it never
        crashes the gateway it is meant to make observable.
        """
        ledger = self._lifecycle_ledger
        if ledger is None:
            return
        interval = self._ledger_heartbeat_interval
        while self._is_running:
            try:
                await asyncio.sleep(interval)
                ledger.sample_memory()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.debug("Lifecycle-ledger sample failed", exc_info=True)

    def _auto_resume_suspended(self) -> bool:
        """Whether the persistent restart-loop breaker has tripped this boot.

        Only meaningful for a :class:`PersistentRestartLoopGuard` whose events
        survive process boots. When there are interrupted turns to re-drive, a
        boot is restart-worthy: record it and, once ``max_restarts`` such boots
        fall within the window, report tripped so the caller skips the poison
        re-drive that keeps crashing the process. Returns ``False`` for the
        in-memory guard (which cannot see prior boots) and when unconfigured.
        """
        guard = self._restart_loop_guard
        if guard is None:
            return False
        # Only the persistent guard carries cross-boot state; the in-memory one
        # is rebuilt fresh each boot and must not gate the resume path.
        if not hasattr(guard, "_store"):
            return False
        # Nothing to re-drive ⇒ this boot is not restart-interrupted; don't
        # count it against the breaker and let it re-arm on a clean boot.
        if not self._has_interrupted_turns():
            try:
                guard.reset()
            except Exception:
                pass
            return False
        try:
            return guard.record(now=time.time())
        except Exception:
            return False

    def _has_interrupted_turns(self) -> bool:
        """Best-effort check for a persisted in-flight turn left by a restart."""
        store = self._session_store
        if not store:
            return False
        lister = getattr(store, "list_sessions", None)
        if not callable(lister):
            return False
        try:
            try:
                summaries = lister(limit=1_000_000)
            except TypeError:
                summaries = lister()
        except Exception:
            return False
        for summary in summaries or []:
            sid = summary.get("session_id") if isinstance(summary, dict) else summary
            if not sid:
                continue
            data = self._load_persisted_session_data(sid)
            if not data:
                continue
            if bool(data.get("is_executing")) or bool(data.get("pending_inbox")):
                return True
        return False

    # ── Event-loop liveness watchdog (Issue #3410) ──

    def _configure_watchdog(self, watchdog_cfg: Optional[Dict[str, Any]]) -> None:
        """Build the opt-in event-loop liveness watchdog from config.

        Reuses the pure core primitive ``LoopWatchdog`` / ``LoopWatchdogPolicy``
        (Issue #3385) rather than duplicating any machinery here. The watchdog
        is only *built* here; it is armed around the serving loop in ``start()``
        and torn down in ``stop()``. Off unless ``enabled`` is truthy, so
        always-on gateways keep their exact current behaviour.

        Config shape (``gateway.yaml`` under ``gateway:``)::

            watchdog:
              enabled: true
              liveness_interval: 5      # seconds between loop probes
              liveness_strikes: 3       # hard-exit after N consecutive misses
              dump_file: /var/log/…     # optional: also write stacks here
        """
        self._watchdog = None
        if not isinstance(watchdog_cfg, dict):
            return

        def _as_bool(v: Any, default: bool = False) -> bool:
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on")
            return bool(v) if v is not None else default

        if not _as_bool(watchdog_cfg.get("enabled")):
            return

        try:
            from praisonaiagents.gateway import LoopWatchdog, LoopWatchdogPolicy
        except Exception as exc:  # pragma: no cover - old/absent core
            logger.warning(
                "Event-loop watchdog requested but unavailable in core: %s", exc
            )
            return

        try:
            interval = float(watchdog_cfg.get("liveness_interval", 5.0))
            strikes = int(watchdog_cfg.get("liveness_strikes", 3))
            policy_kwargs: Dict[str, Any] = dict(
                probe_interval_s=interval,
                missed_probes_before_wedged=strikes,
                dump_file=watchdog_cfg.get("dump_file") or None,
            )
            # Issue #5079: optional shutdown-phase deadline grace budget. Only
            # forwarded when the core policy supports it, so an older core
            # (liveness only) still loads.
            if "shutdown_grace" in watchdog_cfg and hasattr(
                LoopWatchdogPolicy, "shutdown_grace_s"
            ):
                policy_kwargs["shutdown_grace_s"] = float(
                    watchdog_cfg.get("shutdown_grace")
                )
            policy = LoopWatchdogPolicy(**policy_kwargs)
        except (TypeError, ValueError) as exc:
            logger.warning("Invalid gateway.watchdog config (%s); disabling", exc)
            return

        self._watchdog = LoopWatchdog(policy)
        logger.info(
            "Event-loop liveness watchdog enabled "
            "(interval=%.1fs, strikes=%d, wedge_after≈%.0fs)",
            policy.probe_interval_s,
            policy.missed_probes_before_wedged,
            policy.wedge_after_s,
        )

    def _arm_watchdog(self) -> None:
        """Arm the liveness watchdog on the running loop (no-op when unset)."""
        watchdog = self._watchdog
        if watchdog is None:
            return
        try:
            watchdog.arm(asyncio.get_running_loop())
        except Exception:  # pragma: no cover - fail open, never block serving
            logger.debug("Could not arm event-loop watchdog", exc_info=True)

    def _disarm_watchdog(self) -> None:
        """Disarm the liveness watchdog (safe to call when unset/already off)."""
        watchdog = self._watchdog
        if watchdog is None:
            return
        try:
            watchdog.disarm()
        except Exception:  # pragma: no cover - fail open
            pass

    def _arm_shutdown_deadline(self, deadline_s: float) -> None:
        """Arm a bounded self-exit around the stop path (Issue #5079).

        The liveness watchdog only fires on a *wedged loop* and is disarmed on
        a deliberate stop (#3410) — so a teardown step that blocks while the
        loop is still alive would otherwise hang until an external ``SIGKILL``.
        Arming the core watchdog's deadline mode gives that path an all-thread
        stack dump + bounded ``os._exit`` before the supervisor kills us. Opt-in
        and no-op when the watchdog is unconfigured; fail-open on any error.
        """
        watchdog = self._watchdog
        if watchdog is None or watchdog.deadline_armed:
            return
        try:
            deadline_at = time.monotonic() + deadline_s
            watchdog.arm_deadline(deadline_s)
            if watchdog.deadline_armed:
                self._shutdown_deadline_at = deadline_at
        except Exception:  # pragma: no cover - fail open, never block stop
            logger.debug("Could not arm shutdown deadline", exc_info=True)

    def _cancel_shutdown_deadline(self) -> None:
        """Cancel the shutdown deadline so a clean stop never self-exits."""
        self._shutdown_deadline_at = None
        watchdog = self._watchdog
        if watchdog is None:
            return
        try:
            watchdog.cancel()
        except Exception:  # pragma: no cover - fail open
            pass

    def _resolve_shutdown_grace(self, grace: Optional[float]) -> float:
        """Resolve the shutdown grace budget (CLI/Python override or policy)."""
        if grace is not None:
            try:
                grace = float(grace)
            except (TypeError, ValueError):
                grace = None
            # Issue #5079: a NaN/inf override would flow into ``deadline_s`` and
            # make ``arm_deadline`` silently no-op (it rejects non-finite),
            # quietly disabling the backstop it was asked to size. Treat a
            # non-finite override as "unset" and fall back to the policy default.
            if grace is not None and not math.isfinite(grace):
                grace = None
        if grace is None:
            watchdog = self._watchdog
            if watchdog is not None:
                grace = getattr(watchdog.policy, "shutdown_grace_s", 5.0)
            else:
                grace = 5.0
        if grace < 0:
            grace = 0.0
        return grace

    # ── Gateway lifecycle: idle/scale-to-zero + drain marker (Issue #3021) ──

    def _configure_lifecycle(self, lifecycle_cfg: Optional[Dict[str, Any]]) -> None:
        """Build opt-in lifecycle policies from a ``lifecycle:`` config block.

        Reuses the pure core policies rather than duplicating machinery:
        ``ScaleToZeroPolicy`` (idle-quiesce), ``DrainMarkerPolicy`` +
        ``current_epoch`` (epoch-aware external drain), and
        ``RestartLoopGuard`` (crash-loop breaker). Every sub-feature is off
        unless explicitly enabled, so always-on gateways are unchanged.

        Config shape (``gateway.yaml``)::

            lifecycle:
              scale_to_zero: { enabled: true, idle_minutes: 10, wake_url: "…" }
              drain:         { marker_path: "/data/gateway.drain" }
              restart_loop_guard: { max_restarts: 3, window_seconds: 60 }
        """
        if not isinstance(lifecycle_cfg, dict):
            return

        def _as_bool(v: Any, default: bool = False) -> bool:
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on")
            return bool(v) if v is not None else default

        # Scale-to-zero / idle dormancy.
        stz = lifecycle_cfg.get("scale_to_zero")
        if isinstance(stz, dict) and _as_bool(stz.get("enabled")):
            try:
                from praisonaiagents.gateway import ScaleToZeroPolicy

                idle_minutes = float(stz.get("idle_minutes", 10.0))
                self._idle_policy = ScaleToZeroPolicy(
                    idle_timeout_minutes=idle_minutes,
                    wake_url=stz.get("wake_url"),
                    enabled=True,
                )
                logger.info(
                    "Gateway scale-to-zero enabled (idle_minutes=%s)",
                    idle_minutes,
                )
            except (ImportError, ValueError) as e:
                logger.warning("Invalid scale_to_zero config; disabling: %s", e)
                self._idle_policy = None

        # Issue #5170: opt-in out-of-band idle-session compaction. Parse the
        # config into a plain dict of validated numbers; the sweep itself lives
        # in ``_run_idle_compaction_loop`` beside the other lifecycle loops. Off
        # unless ``enabled`` is truthy and a durable session store is bound
        # (nothing to enumerate/persist otherwise).
        ic = lifecycle_cfg.get("idle_compaction")
        if isinstance(ic, dict) and _as_bool(ic.get("enabled")):
            if self._session_store is None:
                logger.warning(
                    "Gateway idle_compaction requires a persistent session "
                    "store; disabling"
                )
                self._idle_compaction_cfg = None
            else:
                try:
                    parsed = {
                        "idle_after_seconds": float(
                            ic.get("idle_after_seconds", 1800.0)
                        ),
                        "min_tokens": int(ic.get("min_tokens", 8000)),
                        "sweep_interval_seconds": float(
                            ic.get("sweep_interval_seconds", 300.0)
                        ),
                        "cooldown_seconds": float(
                            ic.get("cooldown_seconds", 3600.0)
                        ),
                        "max_per_sweep": int(ic.get("max_per_sweep", 20)),
                        # How many sessions to enumerate per sweep. Stores return
                        # newest-first, so a small cap would starve older idle
                        # sessions on a busy gateway (Issue #5170 review).
                        "scan_limit": int(ic.get("scan_limit", 5000)),
                    }
                    # Reject non-positive numbers instead of starting a broken
                    # loop: a zero/negative sweep interval would busy-spin or
                    # make ``asyncio.sleep`` raise and kill the task, and
                    # non-positive token/cooldown/limit values disable the
                    # safeguards the sweep depends on (Issue #5170 review).
                    invalid = [k for k, v in parsed.items() if v <= 0]
                    if invalid:
                        raise ValueError(
                            "non-positive values not allowed: "
                            + ", ".join(sorted(invalid))
                        )
                    self._idle_compaction_cfg = parsed
                    logger.info(
                        "Gateway idle_compaction enabled "
                        "(idle_after=%ss, min_tokens=%s, sweep=%ss)",
                        self._idle_compaction_cfg["idle_after_seconds"],
                        self._idle_compaction_cfg["min_tokens"],
                        self._idle_compaction_cfg["sweep_interval_seconds"],
                    )
                except (TypeError, ValueError) as e:
                    logger.warning(
                        "Invalid idle_compaction config; disabling: %s", e
                    )
                    self._idle_compaction_cfg = None

        # Epoch-aware external drain marker.
        drain = lifecycle_cfg.get("drain")
        if isinstance(drain, dict) and drain.get("marker_path"):
            try:
                from praisonaiagents.gateway import (
                    DrainMarkerPolicy,
                    current_epoch,
                )

                self._drain_marker_policy = DrainMarkerPolicy()
                self._drain_marker_path = str(drain["marker_path"])
                self._instantiation_epoch = current_epoch()
                logger.info(
                    "Gateway drain-marker watch enabled (path=%s)",
                    self._drain_marker_path,
                )
            except ImportError as e:
                logger.warning("Drain-marker watch unavailable: %s", e)
                self._drain_marker_policy = None

        # Crash-loop restart guard.
        rlg = lifecycle_cfg.get("restart_loop_guard")
        if isinstance(rlg, dict) and _as_bool(rlg.get("enabled"), True):
            try:
                from praisonaiagents.gateway import RestartLoopGuard

                self._restart_loop_guard = RestartLoopGuard(
                    max_restarts=int(rlg.get("max_restarts", 3)),
                    window_seconds=float(rlg.get("window_seconds", 60.0)),
                )
            except (ImportError, ValueError) as e:
                logger.warning("Invalid restart_loop_guard config; disabling: %s", e)
                self._restart_loop_guard = None

        # Issue #4603: durable process-lifecycle ledger. Enabled via
        # ``lifecycle.ledger.enabled`` (or implicitly when
        # ``restart_loop_guard.persist`` is set) so an unclean/OOM prior death
        # is detected at boot, pressure is surfaced on ``/health``, and — when
        # ``restart_loop_guard.persist`` is truthy — the crash-loop breaker
        # persists across boots and covers the auto-resume path. Off by default.
        ledger_cfg = lifecycle_cfg.get("ledger")
        if not isinstance(ledger_cfg, dict):
            ledger_cfg = {}
        persist_guard = isinstance(rlg, dict) and _as_bool(rlg.get("persist"))
        ledger_enabled = _as_bool(ledger_cfg.get("enabled")) or persist_guard
        if ledger_enabled:
            try:
                from .lifecycle_ledger import (
                    LifecycleLedger,
                    build_persistent_restart_guard,
                    default_sentinel_path,
                )

                health_cfg = lifecycle_cfg.get("health")
                if not isinstance(health_cfg, dict):
                    health_cfg = {}
                path = ledger_cfg.get("path") or default_sentinel_path()
                self._lifecycle_ledger = LifecycleLedger(
                    str(path),
                    memory_budget_fraction=float(
                        health_cfg.get("memory_budget_fraction", 0.9)
                    ),
                    disk_min_free_mb=float(
                        health_cfg.get("disk_min_free_mb", 512.0)
                    ),
                )
                # When persistence is requested, upgrade the in-memory guard to
                # one whose events survive the restart it guards and share the
                # ledger's sentinel file.
                if persist_guard:
                    rlg = rlg if isinstance(rlg, dict) else {}
                    self._restart_loop_guard = build_persistent_restart_guard(
                        self._lifecycle_ledger,
                        max_restarts=int(rlg.get("max_restarts", 3)),
                        window_seconds=float(
                            rlg.get("window_seconds", 3600.0)
                        ),
                    )
                logger.info(
                    "Gateway lifecycle ledger enabled (path=%s, persist_guard=%s)",
                    path, persist_guard,
                )
            except (ImportError, ValueError, OSError) as e:
                logger.warning("Invalid lifecycle ledger config; disabling: %s", e)
                self._lifecycle_ledger = None

    def _merge_lifecycle_overrides(
        self,
        lifecycle_cfg: Optional[Dict[str, Any]],
        drain_timeout_cfg: Optional[float],
    ) -> Optional[Dict[str, Any]]:
        """Fold CLI lifecycle overrides into the YAML ``lifecycle`` block.

        CLI flags stamped on the instance by the ``praisonai gateway`` command
        (``--scale-to-zero``, ``--idle-minutes``, ``--drain-marker``) win over
        the YAML so operators can toggle scale-to-zero without editing the
        file. Returns the (possibly newly created) merged block, or the
        original when there are no overrides.
        """
        stz_on = getattr(self, "_scale_to_zero_override", None)
        idle_min = getattr(self, "_idle_minutes_override", None)
        marker = getattr(self, "_drain_marker_override", None)
        if stz_on is None and idle_min is None and marker is None:
            return lifecycle_cfg

        merged: Dict[str, Any] = dict(lifecycle_cfg) if isinstance(lifecycle_cfg, dict) else {}
        if stz_on or idle_min is not None:
            stz = dict(merged.get("scale_to_zero") or {})
            if stz_on is not None:
                stz["enabled"] = bool(stz_on)
            if idle_min is not None:
                stz["idle_minutes"] = idle_min
            merged["scale_to_zero"] = stz
        if marker is not None:
            drain = dict(merged.get("drain") or {})
            drain["marker_path"] = marker
            merged["drain"] = drain
        return merged

    def _merge_watchdog_overrides(
        self,
        watchdog_cfg: Optional[Dict[str, Any]],
        *,
        yaml_present: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Fold CLI watchdog overrides into the YAML ``watchdog`` block (#3410).

        ``praisonai gateway start --watchdog [--watchdog-timeout N]`` stamps
        ``_watchdog_override`` / ``_watchdog_timeout_override`` on the instance;
        these win over the YAML so an operator can enable the liveness backstop
        without editing the file. ``--watchdog-timeout`` sets the wedge budget
        by fixing 3 strikes and deriving the probe interval. Returns the merged
        block, or the original when there are no overrides.
        """
        enable = getattr(self, "_watchdog_override", None)
        timeout = getattr(self, "_watchdog_timeout_override", None)
        # Issue #5362: fall back to the public ``GatewayConfig`` fields so a
        # Python embedder building ``GatewayConfig(watchdog=True, …)`` enables
        # the backstop without a YAML block or CLI flag. Precedence: CLI flag >
        # explicit YAML (block *or* scalar, incl. ``watchdog: false``) > Python
        # config field. ``yaml_present`` distinguishes an explicit scalar/block
        # from an absent key so an explicit ``watchdog: false`` is honoured and
        # not silently re-enabled by ``GatewayConfig(watchdog=True)``.
        if enable is None and not yaml_present:
            cfg_enable = getattr(self.config, "watchdog", None)
            if cfg_enable:
                enable = True
        if timeout is None:
            cfg_timeout = getattr(self.config, "watchdog_timeout", None)
            if cfg_timeout is not None:
                timeout = cfg_timeout
        if enable is None and timeout is None:
            return watchdog_cfg

        merged: Dict[str, Any] = (
            dict(watchdog_cfg) if isinstance(watchdog_cfg, dict) else {}
        )
        if enable is not None:
            merged["enabled"] = bool(enable)
        if timeout is not None:
            try:
                budget = float(timeout)
                if budget > 0:
                    strikes = int(merged.get("liveness_strikes", 3)) or 3
                    merged["liveness_strikes"] = strikes
                    merged["liveness_interval"] = budget / strikes
            except (TypeError, ValueError):
                pass
        return merged

    def notify_inbound(self) -> None:
        """Refresh idle tracking and resume the gateway when traffic arrives."""
        self._last_inbound_ts = time.time()
        if self._is_dormant:
            logger.info("Gateway waking from dormancy")
            self._is_dormant = False

    def _record_channel_inbound(self, channel_name: str) -> None:
        """Record inbound channel activity for metrics and idle tracking."""
        self.notify_inbound()
        self.record_metric(
            "messages_inbound_total",
            labels={"channel": channel_name},
        )

    def _probe_idle_facts(self) -> Tuple[int, float, bool]:
        """Read live liveness facts from gateway sessions for the idle policy.

        Returns ``(running_turns, last_inbound_ts, has_background_work)`` from
        the session state every code path already maintains (``_is_executing``,
        ``_last_activity``, pending inbox) and from the running turns of the
        channel bots, merged with any explicitly recorded ``notify_inbound``
        timestamp so all sources are honoured.
        """
        running = 0
        for bot in self._channel_bots.values():
            count = getattr(self._channel_session(bot), "running_turns", None)
            running += int(count()) if callable(count) else 0
        last_ts = self._last_inbound_ts
        has_pending = False
        for session in chain(self._sessions.values(), getattr(self, "_hook_turn_sessions", {}).values()):
            if getattr(session, "_is_executing", False):
                running += 1
            inbox = getattr(session, "_inbox", None)
            if inbox is not None and not inbox.empty():
                has_pending = True
            la = getattr(session, "_last_activity", None)
            if isinstance(la, (int, float)) and la > last_ts:
                last_ts = la
        return running, last_ts, has_pending

    async def wake(self) -> None:
        """Resume the gateway from dormancy. Idempotent (no-op when awake)."""
        if self._is_dormant:
            self.notify_inbound()

    async def _quiesce(self, reason: str) -> None:
        """Mark the gateway dormant and drive an optional host-suspend hook.

        The gateway keeps its listening socket (so an inbound request wakes it
        via ``notify_inbound``); the ``on_quiesce`` driver — when supplied —
        owns any deeper compute-host suspend (Fly/Modal/Daytona).
        """
        if self._is_dormant:
            return
        logger.info("Gateway quiescing (scale-to-zero): %s", reason)
        self._is_dormant = True
        if self._on_quiesce is not None:
            try:
                result = self._on_quiesce()
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.warning("Gateway on_quiesce driver error: %s", e)

    async def _run_idle_loop(self) -> None:
        """Evaluate the idle policy and quiesce when the gateway is fully idle.

        Only scheduled when an ``idle_policy`` is configured. The decision is
        the pure core predicate; this loop supplies live facts and owns the
        side effects, mirroring ``BotOS._run_idle_loop``.
        """
        policy = self._idle_policy
        if policy is None:
            return
        # Issue #3021: the gateway keeps its listening socket open when dormant
        # and self-wakes on the next inbound client frame (``_handle_client_message``
        # calls ``wake()``), so a resume path always exists — an external
        # ``wake_url`` is only needed to also resume a suspended compute host.
        # Treat the process as inherently wake-registered so CLI-only
        # ``--scale-to-zero`` (no wake_url) still arms and quiesces.
        wake_url = getattr(policy, "wake_url", None)
        wake_registered = wake_url is not None or self._on_quiesce is None
        if hasattr(policy, "should_arm"):
            if not policy.should_arm(
                transports_quiescable=True,
                wake_registered=wake_registered,
            ):
                logger.info(
                    "Gateway idle policy not armed (no wake path); staying always-on"
                )
                return
        # Issue #3021: start the idle clock from when serving begins, not from
        # object construction. An embedding process may build the gateway well
        # before it starts; without this reset the first poll could quiesce a
        # freshly-serving gateway instead of waiting a full idle interval.
        self._last_inbound_ts = time.time()
        logger.info("Gateway idle-dormancy armed (scale-to-zero)")
        try:
            while self._is_running:
                await asyncio.sleep(30)
                if self._is_dormant:
                    continue
                try:
                    running, last_ts, has_bg = self._probe_idle_facts()
                    decision = policy.is_idle(
                        running_turns=running,
                        last_inbound_ts=last_ts,
                        has_background_work=has_bg,
                        now=time.time(),
                    )
                except Exception as e:
                    logger.debug("Gateway idle evaluation error: %s", e)
                    continue
                if getattr(decision, "idle", False):
                    await self._quiesce(getattr(decision, "reason", ""))
        except asyncio.CancelledError:
            raise

    def _idle_compaction_candidates(
        self, cfg: Dict[str, Any], now: float, listing: Any = None
    ) -> List[Tuple[str, Optional[int]]]:
        """Select persisted sessions eligible for off-path compaction.

        Pure selection over the durable store's session listing: a session is a
        candidate when it has been idle at least ``idle_after_seconds``, its
        transcript is at least ``min_tokens``, it is not currently held live and
        executing in this gateway, and it is not inside its per-session cooldown.
        Kept separate from the loop so the decision stays testable.

        Returns ``(session_id, message_count)`` pairs. The message count is the
        transcript length observed at selection time; the loop rechecks it before
        committing a checkpoint so a turn that arrives during summarisation is
        never silently dropped (Issue #5170 review). ``listing`` may be supplied
        by the caller (e.g. fetched off-thread); otherwise it is read here.
        """
        store = self._session_store
        if store is None or not hasattr(store, "list_sessions"):
            return []
        idle_after = cfg["idle_after_seconds"]
        min_tokens = cfg["min_tokens"]
        if listing is None:
            try:
                listing = store.list_sessions(limit=cfg.get("scan_limit", 5000))
            except Exception as e:
                logger.debug("idle_compaction list_sessions failed: %s", e)
                return []
        candidates: List[Tuple[str, Optional[int]]] = []
        for row in listing:
            sid = row.get("session_id") or row.get("id")
            if not sid:
                continue
            not_before = self._idle_compaction_cooldown.get(sid)
            if not_before is not None and now < not_before:
                continue
            live = self._sessions.get(sid)
            if live is not None and getattr(live, "_is_executing", False):
                continue
            updated_at = row.get("updated_at")
            idle_seconds = self._seconds_since_iso(updated_at, now)
            if idle_seconds is None or idle_seconds < idle_after:
                continue
            total_tokens = row.get("total_tokens")
            if isinstance(total_tokens, (int, float)) and total_tokens < min_tokens:
                continue
            mc = row.get("message_count")
            candidates.append((sid, mc if isinstance(mc, int) else None))
        return candidates

    @staticmethod
    def _seconds_since_iso(value: Any, now: float) -> Optional[float]:
        """Seconds elapsed since an ISO-8601 timestamp, or ``None`` if unparsable."""
        if not isinstance(value, str) or not value:
            return None
        try:
            from datetime import datetime

            ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return now - ts.timestamp()
        except (ValueError, OverflowError):
            return None

    async def _run_idle_compaction_loop(self) -> None:
        """Compact idle sessions out-of-band so returning users pay no penalty.

        Only scheduled when ``lifecycle.idle_compaction.enabled`` is set and a
        durable session store is bound (Issue #5170). Each sweep selects idle,
        over-budget sessions, rebuilds their cheap working history (summary +
        tail), runs the reusable ``ContextCompactor`` off the turn critical
        path, and persists a compaction checkpoint so the next user message
        resumes an already-compacted session. A per-session cooldown prevents
        re-compacting a session that could not be shrunk every sweep.
        """
        cfg = self._idle_compaction_cfg
        store = self._session_store
        if cfg is None or store is None:
            return
        if not hasattr(store, "get_working_history") or not hasattr(
            store, "append_compaction_checkpoint"
        ):
            logger.info(
                "Gateway idle_compaction: session store lacks working-history/"
                "checkpoint support; disabling"
            )
            return
        try:
            from praisonaiagents.compaction.compactor import ContextCompactor
            from praisonaiagents.compaction.strategy import CompactionStrategy
        except ImportError as e:
            logger.warning("Gateway idle_compaction unavailable: %s", e)
            return

        min_tokens = cfg["min_tokens"]
        cooldown_seconds = cfg["cooldown_seconds"]
        max_per_sweep = cfg["max_per_sweep"]
        # Target a comfortable fraction of the budget so a compacted session
        # stays under threshold for a while rather than re-tripping next sweep.
        compactor = ContextCompactor(
            max_tokens=min_tokens,
            target_tokens=int(min_tokens * 0.75),
            strategy=CompactionStrategy.SUMMARIZE,
        )
        scan_limit = cfg.get("scan_limit", 5000)
        logger.info("Gateway idle-compaction sweep armed")
        try:
            while self._is_running:
                await asyncio.sleep(cfg["sweep_interval_seconds"])
                if self._is_dormant:
                    continue
                now = time.time()
                # Store I/O is synchronous; run it off the gateway event loop so
                # websocket and turn handling are never paused by a sweep
                # (Issue #5170 review).
                try:
                    listing = await asyncio.to_thread(
                        store.list_sessions, limit=scan_limit
                    )
                except Exception as e:
                    logger.debug("idle_compaction list_sessions failed: %s", e)
                    continue
                candidates = self._idle_compaction_candidates(cfg, now, listing)
                processed = 0
                for sid, seen_count in candidates:
                    if processed >= max_per_sweep:
                        break
                    try:
                        messages = await asyncio.to_thread(
                            store.get_working_history, sid
                        )
                    except Exception as e:
                        logger.debug(
                            "idle_compaction get_working_history(%s) failed: %s",
                            sid, e,
                        )
                        continue
                    if not compactor.needs_compaction(messages):
                        continue
                    processed += 1
                    try:
                        _, result = await compactor.compact_async(messages)
                    except Exception as e:
                        logger.debug(
                            "idle_compaction compact(%s) failed: %s", sid, e
                        )
                        self._idle_compaction_cooldown[sid] = now + cooldown_seconds
                        continue
                    shrank = (
                        result.compacted_tokens < result.original_tokens
                        and not result.was_skipped_due_to_low_savings
                        and bool((result.summary or "").strip())
                    )
                    if shrank:
                        # Guard against the stale-checkpoint race: if a turn was
                        # persisted while we were summarising, the transcript
                        # grew and the summary no longer covers the whole log.
                        # ``append_compaction_checkpoint`` anchors to the *current*
                        # length, so committing now would drop the new turn from
                        # resume context. Re-read the length and skip if it moved
                        # (Issue #5170 review); the session is cooled down and
                        # retried on a later sweep.
                        grew = False
                        if seen_count is not None:
                            grew = await asyncio.to_thread(
                                self._session_grew, store, sid, seen_count,
                                scan_limit,
                            )
                        if grew:
                            logger.debug(
                                "idle_compaction skip(%s): transcript grew "
                                "during compaction; will retry",
                                sid,
                            )
                        else:
                            try:
                                await asyncio.to_thread(
                                    store.append_compaction_checkpoint,
                                    sid,
                                    result.summary,
                                    tokens_before=result.original_tokens,
                                    tokens_after=result.compacted_tokens,
                                    metadata={"source": "idle_compaction"},
                                )
                                logger.info(
                                    "[idle-compaction] %s: %s->%s tokens",
                                    sid,
                                    result.original_tokens,
                                    result.compacted_tokens,
                                )
                            except Exception as e:
                                logger.debug(
                                    "idle_compaction checkpoint(%s) failed: %s",
                                    sid, e,
                                )
                    # Cool the session down either way: if it shrank we do not
                    # need to revisit it soon; if it could not shrink we must
                    # not retry it every sweep.
                    self._idle_compaction_cooldown[sid] = now + cooldown_seconds
        except asyncio.CancelledError:
            raise

    @staticmethod
    def _session_grew(
        store: Any, session_id: str, seen_count: int, scan_limit: int = 5000
    ) -> bool:
        """Return True if the persisted transcript grew past ``seen_count``.

        Used to detect a turn appended while we were summarising off-path, so a
        stale checkpoint is not committed over it. Unknown length (store cannot
        report a fresh count) is treated as "not grown" to avoid starving
        compaction on stores lacking a cheap length probe.
        """
        try:
            listing = store.list_sessions(limit=scan_limit)
        except Exception:
            return False
        for row in listing:
            sid = row.get("session_id") or row.get("id")
            if sid == session_id:
                mc = row.get("message_count")
                return isinstance(mc, int) and mc > seen_count
        return False

    def _read_drain_marker(self) -> Optional[Dict[str, Any]]:
        """Read + parse the external drain marker file, or ``None`` if absent."""
        path = self._drain_marker_path
        if not path:
            return None
        try:
            import json

            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data if isinstance(data, dict) else None
        except (OSError, ValueError):
            return None

    async def _run_drain_marker_watch(self, drain_timeout: Optional[float]) -> None:
        """Poll for an epoch-matching external drain marker and act on it.

        A marker written by ``praisonai gateway drain`` triggers a bounded
        graceful drain. ``DrainMarkerPolicy`` ignores markers whose epoch does
        not match this instantiation, so a stale marker left on a durable
        volume by a machine restart never wedges a fresh process in "draining".
        """
        policy = self._drain_marker_policy
        if policy is None:
            return
        try:
            while self._is_running:
                await asyncio.sleep(5)
                if self._draining:
                    continue
                marker = self._read_drain_marker()
                try:
                    should = policy.drain_requested(
                        marker,
                        self._instantiation_epoch or "",
                        time.monotonic(),
                        last_handled_epoch=self._last_handled_drain_epoch,
                    )
                except Exception as e:
                    logger.debug("Gateway drain-marker evaluation error: %s", e)
                    continue
                if not should:
                    continue
                if isinstance(marker, dict):
                    self._last_handled_drain_epoch = marker.get("epoch")
                logger.info("Gateway honouring external drain marker")
                self._draining = True
                try:
                    await self._drain_active_sessions(
                        reason="drain-marker",
                        timeout=float(drain_timeout) if drain_timeout else 10.0,
                    )
                finally:
                    # A shutdown that began meanwhile keeps admission closed.
                    self._draining = self._shutdown_draining
        except asyncio.CancelledError:
            raise

    def _reconcile_lifecycle(self, cfg: Dict[str, Any]) -> None:
        """Rebuild lifecycle policies + loops from a reloaded config.

        Called on hot-reload so toggling scale-to-zero, changing the idle
        window, or repointing the drain marker takes effect without a full
        process restart. Rebuilds the pure policies via ``_configure_lifecycle``
        then cancels and (re)launches only the loops whose enablement changed,
        so an unchanged ``lifecycle`` block leaves the running tasks untouched.
        No-op when no event loop is running (e.g. unit-time reconfigure).
        """
        gw_cfg = cfg.get("gateway", {}) if isinstance(cfg, dict) else {}
        lifecycle_cfg = cfg.get("lifecycle", gw_cfg.get("lifecycle"))
        lifecycle_cfg = self._merge_lifecycle_overrides(
            lifecycle_cfg, self._lifecycle_drain_timeout
        )

        # Reset the policies before rebuilding so a removed block disables the
        # corresponding feature rather than leaving stale state.
        prev_idle = self._idle_policy is not None
        prev_drain = self._drain_marker_policy is not None
        prev_idle_compaction = self._idle_compaction_cfg is not None
        self._idle_policy = None
        self._drain_marker_policy = None
        self._drain_marker_path = None
        self._idle_compaction_cfg = None
        self._configure_lifecycle(lifecycle_cfg)

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        now_idle = self._idle_policy is not None
        now_drain = self._drain_marker_policy is not None
        now_idle_compaction = self._idle_compaction_cfg is not None

        if now_idle != prev_idle:
            if self._lifecycle_task is not None:
                self._lifecycle_task.cancel()
                self._lifecycle_task = None
            if now_idle:
                self._is_dormant = False
                self._lifecycle_task = loop.create_task(
                    self._run_idle_loop(), name="gateway-idle"
                )

        if now_drain != prev_drain:
            if self._drain_marker_task is not None:
                self._drain_marker_task.cancel()
                self._drain_marker_task = None
            if now_drain:
                self._drain_marker_task = loop.create_task(
                    self._run_drain_marker_watch(self._lifecycle_drain_timeout),
                    name="gateway-drain-marker",
                )

        if now_idle_compaction != prev_idle_compaction:
            if self._idle_compaction_task is not None:
                self._idle_compaction_task.cancel()
                self._idle_compaction_task = None
            if now_idle_compaction:
                self._idle_compaction_task = loop.create_task(
                    self._run_idle_compaction_loop(),
                    name="gateway-idle-compaction",
                )

    async def _drain_active_sessions(self, reason: str = "shutdown", timeout: float = 10.0) -> None:
        """Drain active sessions by waiting for in-flight executions to complete.
        
        Args:
            reason: Reason for draining (e.g., "shutdown", "restart")
            timeout: Maximum time to wait for sessions to complete
        """
        active_sessions = [
            session
            for sessions in (self._sessions, getattr(self, "_hook_turn_sessions", {}))
            for session in sessions.values()
            if session._is_executing or not session._inbox.empty()
        ]
        
        if not active_sessions and not self._background_runs():
            return
        
        logger.info(
            "Draining %d active sessions and %d background responses (reason: %s)",
            len(active_sessions), len(self._background_runs()), reason,
        )
        
        # Give sessions time to complete
        start_time = time.monotonic()
        while (active_sessions or self._background_runs()) and (time.monotonic() - start_time) < timeout:
            # Check which sessions are still active
            still_active = []
            for session in active_sessions:
                if session._is_executing or not session._inbox.empty():
                    still_active.append(session)
                else:
                    # Webhook recovery is independent of WebSocket snapshots.
                    if getattr(session, "_hook_placement_id", None) is None and self._session_store:
                        try:
                            self._session_store.add_message(
                                session_id=session.session_id,
                                role="system",
                                content=f"Session drained: {reason}",
                                metadata={"session_data": session.to_dict()},
                            )
                        except Exception as e:
                            logger.error(f"Failed to persist drained session {session.session_id}: {e}")
            
            active_sessions = still_active
            if active_sessions or self._background_runs():
                await asyncio.sleep(0.5)  # Brief wait before checking again
        
        # For any remaining active sessions, persist them as-is with pending work
        for session in active_sessions:
            if getattr(session, "_hook_placement_id", None) is not None:
                # Retire queued work even if the active turn outlives a restart.
                while (item := session.get_next_message()) is not None:
                    if not item.completion.done():
                        item.completion.set_exception(_HookRouteChanged())
                continue
            logger.warning(f"Session {session.session_id} still active after drain timeout, persisting with pending work")
            if self._session_store:
                try:
                    # Add a session_end event before persisting
                    session.add_event(GatewayEvent(
                        type=EventType.SESSION_END,
                        data={
                            "session_id": session.session_id,
                            "reason": f"Force-closed during {reason} after timeout",
                            "had_pending_work": not session._inbox.empty(),
                            "was_executing": session._is_executing,
                        }
                    ))
                    
                    self._session_store.add_message(
                        session_id=session.session_id,
                        role="system",
                        content=f"Session force-closed during {reason} with pending work",
                        metadata={"session_data": session.to_dict()},
                    )
                except Exception as e:
                    logger.error(f"Failed to persist timed-out session {session.session_id}: {e}")
        if late := len(self._background_runs()):
            logger.warning("%d background response(s) still running after the %s drain", late, reason)

    def _background_runs(self) -> list:
        """``/v1/responses`` runs that no session or connection tracks (#8952)."""
        api = getattr(self, "_api_endpoints", None)
        return api.background_tasks() if api is not None else []

    def _has_pending_approvals(self) -> bool:
        """Whether a turn waits for an answer from a person."""
        if self._open_requests:
            return True
        try:
            from .exec_approval import get_exec_approval_manager

            if get_exec_approval_manager().has_waiters():
                return True
        except Exception as e:  # never block a shutdown on the queue
            logger.debug("Could not read pending approvals: %s", e)
        return any(
            getattr(getattr(bot, "_approval_backend", None), "has_pending", lambda: False)() is True
            for bot in self._channel_bots.values()
        )

    def _close_admission_for_approvals(self) -> None:
        """Take no new turn if the shutdown is going to wait before it closes (#8952).

        It waits on an approval or on a background response.
        """
        timeout = self._shutdown_drain_timeout
        if timeout and timeout > 0 and (self._has_pending_approvals() or self._background_runs()):
            self._draining = True  # new messages are turned away from here on
            self._shutdown_draining = True  # and new HTTP turns, while we listen

    async def _drain_pending_approvals(self) -> None:
        """Drain with the listeners still open while a turn waits on a person (#8952).

        A signal closes the sockets before the ordinary drain runs, so the answer
        could not arrive. A background response is waited on here too: its client
        polls for it. Only with a drain timeout, whose window this shares.
        """
        self._drain_spent = 0.0
        timeout = self._shutdown_drain_timeout
        if not timeout or timeout <= 0 or not (
            self._has_pending_approvals() or self._background_runs()
        ):
            return
        started = time.monotonic()
        self._close_admission_for_approvals()  # a turn may have asked meanwhile
        logger.info("Waiting up to %.0fs for unfinished turns before closing", timeout)
        try:
            await asyncio.wait_for(
                asyncio.gather(
                    *[
                        self._drain_channel_bot(name, bot, timeout)
                        for name, bot in list(self._channel_bots.items())
                    ],
                    self._drain_active_sessions(reason="shutdown", timeout=timeout),
                ),
                timeout + 1.0,
            )
            # No session tracks an HTTP turn, which may also ask again.
            while (
                getattr(self, "_http_turns", 0) or self._has_pending_approvals()
                or self._background_runs()
            ) and time.monotonic() - started < timeout:
                await asyncio.sleep(0.1)
        except asyncio.TimeoutError:
            logger.warning("Turns still unfinished after the drain timeout")
        except Exception as e:
            logger.warning("Error draining before close: %s", e)
        finally:
            self._drain_spent = time.monotonic() - started

    async def _announce_drain(self) -> None:
        """Tell connected clients the shutdown is planned, not a crash (Issue #8066)."""
        async def announce() -> None:
            await self.broadcast(GatewayEvent(type=GATEWAY_DRAINING, data={"reason": "shutdown"}))
            # The sockets may close next, so let the queued frames go out first.
            await asyncio.gather(
                *[conn._queue.join() for conn in self._client_conns.values() if not conn._closed]
            )

        try:
            await asyncio.wait_for(announce(), timeout=1.0)
        except Exception as e:
            logger.debug("Drain notice not delivered to every client: %s", e)

    async def _shutdown_kanban_dispatcher(self, timeout: Optional[float] = None) -> None:
        """Shut down the gateway's lazy kanban dispatcher and global dispatcher if running."""
        dispatcher = getattr(self, "_kanban_dispatcher", None)
        self._kanban_dispatcher = None
        if dispatcher is not None:
            try:
                shutdown_fn = dispatcher._shutdown
                if timeout is not None and "timeout" in inspect.signature(shutdown_fn).parameters:
                    await shutdown_fn(timeout=max(0.0, float(timeout)))
                else:
                    await shutdown_fn()
            except Exception as e:
                logger.warning("Error shutting down kanban dispatcher: %s", e)
        try:
            from .kanban_dispatcher import is_dispatcher_running, stop_kanban_dispatcher

            if is_dispatcher_running():
                await stop_kanban_dispatcher()
        except Exception as e:
            logger.warning("Error stopping global kanban dispatcher: %s", e)

    async def stop(self, drain_timeout: float = 10.0, grace: Optional[float] = None) -> None:
        """Stop the gateway server with graceful drain.
        
        Args:
            drain_timeout: Maximum time to wait for active sessions to complete (default: 10.0)
            grace: Extra budget (seconds) beyond ``drain_timeout`` before the
                shutdown-phase deadline watchdog fires a bounded, diagnosable
                self-exit (Issue #5079). ``None`` uses ``gateway.watchdog.
                shutdown_grace`` (default 5s). Only active when a watchdog is
                configured; otherwise this is a plain no-op.
        """
        if not self._is_running:
            if getattr(self, "_kanban_dispatcher", None) is not None:
                await self._shutdown_kanban_dispatcher(timeout=drain_timeout)
            return

        # Issue #5079: arm a wall-clock shutdown deadline so a teardown step
        # that blocks while the loop is still alive gets an all-thread stack
        # dump + bounded os._exit instead of an external SIGKILL. Armed at the
        # start of the drain; cancelled in the finally on a clean stop so a
        # healthy shutdown never self-exits. No-op unless a watchdog is set.
        shutdown_grace = self._resolve_shutdown_grace(grace)
        self._arm_shutdown_deadline(drain_timeout + shutdown_grace)
        try:
            await self._stop_inner(drain_timeout)
        finally:
            self._cancel_shutdown_deadline()

    async def _stop_inner(self, drain_timeout: float) -> None:
        """The ordered teardown, bounded by the shutdown deadline (#5079)."""
        stop_start = time.monotonic()
        # Flip readiness to draining BEFORE draining so load balancers stop
        # routing new traffic while in-flight sessions finish. Keep _is_running
        # True so liveness (/live) still reports the process as alive during drain.
        self._draining = True
        if self._hook_coalescer is not None:
            self._hook_coalescer.begin_close()
        # Issue #6123: tell systemd this is a clean drain, not a hang/crash.
        # The notifier keeps feeding WATCHDOG=1 until serve() unwinds.
        if self._sd_notify_task is not None:
            from ..daemon.sd_notify import sd_notify

            sd_notify("STOPPING=1")

        await self._announce_drain()

        # Gracefully drain active sessions before closing
        await self._drain_active_sessions(reason="shutdown", timeout=drain_timeout)

        if self._hook_coalescer is not None:
            await self._hook_coalescer.aclose()

        await self._stop_outbound_hooks()

        if self._scheduler_task is not None and hasattr(self._scheduler_task, "cancel"):
            self._scheduler_task.cancel()
        remaining_kanban = max(0.0, float(drain_timeout) - (time.monotonic() - stop_start))
        await self._shutdown_kanban_dispatcher(timeout=remaining_kanban)
        
        self._is_running = False
        
        for client_id, ws in list(self._clients.items()):
            await self._teardown_client_conn(client_id)
            try:
                await ws.close(code=1012)  # Service Restart, as uvicorn sends on SIGTERM
            except Exception:
                pass
        
        self._clients.clear()
        self._client_conns.clear()
        self._client_sessions.clear()
        self._client_scopes.clear()
        self._client_agents.clear()
        self._client_principals.clear()
        self._client_proxy_identities.clear()
        self._client_proxy_peers.clear()
        self._client_auth_generation.clear()
        
        for session_id in list(self._sessions.keys()):
            self.close_session(session_id)
        if self._portals is not None:
            self._portals.close_all()

        if self._server:
            self._server.should_exit = True

        # Issue #3410: a deliberate stop is not a wedge — disarm the liveness
        # watchdog so it never hard-exits the process during graceful shutdown.
        self._disarm_watchdog()

        # Issue #2798/#3911: stop the connection-liveness heartbeat/reaper.
        await self._cancel_liveness_task()

        # Issue #4603: this is the graceful-stop path, so stamp a clean exit in
        # the durable lifecycle sentinel before we go. Only the process that
        # wrote the boot marker can do so (ownership-checked in the ledger), so
        # a later unclean death of *another* boot is never masked. Cancel the
        # sampler first so it cannot re-stamp ``phase="running"`` after this.
        await self._cancel_ledger_heartbeat()
        if self._lifecycle_ledger is not None:
            try:
                self._lifecycle_ledger.mark_exited()
            except Exception:
                logger.debug("Failed to mark clean exit in lifecycle ledger")

        # Issue #6004: close pooled downstream MCP clients.
        for mcp_client in self._mcp_pool.values():
            try:
                mcp_client.shutdown()
            except Exception:
                logger.debug("Failed to shut down pooled MCP client")
        self._mcp_pool.clear()

        self._release_locks()
        
        logger.info("Gateway stopped")
    
    async def _handle_client_message(self, client_id: str, data: Dict[str, Any]) -> bool:
        """Handle a message from a client.

        Returns ``True`` when the frame was rejected as unauthorized (e.g.
        insufficient scope) so the caller's per-connection flood guard can
        count it; ``False``/``None`` otherwise. Existing callers that ignore
        the return value are unaffected.
        """
        msg_type = data.get("type", "message")

        # A client frame refreshes the idle clock and wakes a dormant gateway,
        # including while the peer is still handshaking (Issue #3021).
        self.notify_inbound()

        # Issue #2798/#3911: any inbound frame is proof of life — refresh the
        # session's ``last_activity`` so the liveness reaper keeps a healthy
        # connection. An inbound ``PONG`` (reply to our ``PING``) or the peer's
        # own ``PING`` count as activity too; a ``PING`` is answered with a
        # ``PONG`` and neither is routed further.
        now_ts = time.time()
        # Refresh the per-connection fallback clock even before a session is
        # bound, so a pre-``hello`` peer that is actively handshaking is not
        # reaped while a truly silent one still ages out.
        if client_id in self._client_last_seen:
            self._client_last_seen[client_id] = now_ts
        session_id = self._client_sessions.get(client_id)
        if session_id:
            session = self._sessions.get(session_id)
            if session is not None:
                session._last_activity = now_ts
        if msg_type == EventType.PING.value:
            await self._send_to_client(client_id, {"type": EventType.PONG.value})
            return
        if msg_type == EventType.PONG.value:
            return

        # Issue #5166: central, default-deny authorization gate. Resolve the
        # scope this method requires from the declarative registry (the single
        # source of truth) and deny before dispatch when the client lacks it.
        # A method nobody classified is ADMIN-only by omission rather than
        # reachable ungated, and plugin-registered methods are gated too. The
        # per-endpoint ``_client_has_scope`` checks below become a redundant
        # (harmless) second line rather than the sole gate. ``PING``/``PONG``
        # are transport frames handled above and never reach here. If the core
        # is too old to expose the guard, fall through to the legacy checks.
        if authorize_method is not None:
            try:
                params = data if isinstance(data, dict) else None
                authorize_method(
                    msg_type, self._client_scope_set(client_id), params
                )
            except GatewayUnauthorized as exc:
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "insufficient_scope",
                    "message": "insufficient scope",
                    "required_scope": (
                        exc.required.value
                        if getattr(exc, "required", None) is not None
                        else None
                    ),
                })
                return True

        # Handle versioned handshake
        if msg_type == "hello":
            agent_id = data.get("agent_id")
            
            # Check if agent exists. An agent outside the operator's grant
            # (Issue #6253) is reported identically so its existence is not
            # disclosed to a confined operator.
            if (
                not agent_id
                or agent_id not in self._agents
                or not self._client_may_reach_agent(client_id, agent_id)
            ):
                error = HelloError(
                    code=ConnectErrorCode.AGENT_NOT_FOUND,
                    message=f"Agent not found: {agent_id}",
                    next_step=ConnectRecoveryStep.DO_NOT_RETRY,
                    next_action="check_agent_id",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            
            # Parse protocol version from client
            # Support both HelloParams format (protocol_min/max as direct fields)
            # and legacy format (nested under protocol dict)
            if "protocol_min" in data or "protocol_max" in data:
                # HelloParams format
                client_min = data.get("protocol_min", 1)
                client_max = data.get("protocol_max", 1)
            else:
                # Legacy format or missing
                protocol_info = data.get("protocol", {})
                if isinstance(protocol_info, dict):
                    client_min = protocol_info.get("min", 1)
                    client_max = protocol_info.get("max", 1)
                else:
                    # Backwards compatibility: treat missing protocol as v1
                    client_min = client_max = 1
            
            # Negotiate protocol version
            if client_max < MIN_CLIENT_PROTOCOL_VERSION:
                error = HelloError(
                    code=ConnectErrorCode.PROTOCOL_UNSUPPORTED,
                    message=f"Protocol version {client_max} is too old, minimum required is {MIN_CLIENT_PROTOCOL_VERSION}",
                    next_step=ConnectRecoveryStep.UPGRADE_CLIENT,
                    next_action="upgrade_client",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            
            if client_min > GATEWAY_PROTOCOL_VERSION:
                error = HelloError(
                    code=ConnectErrorCode.PROTOCOL_UNSUPPORTED,
                    message=f"Protocol version {client_min} is too new, server supports up to {GATEWAY_PROTOCOL_VERSION}",
                    next_step=ConnectRecoveryStep.DOWNGRADE_CLIENT,
                    next_action="use_older_client",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            
            # Select the highest mutually supported version
            negotiated_version = min(client_max, GATEWAY_PROTOCOL_VERSION)
            
            # Get client capabilities
            # Support both HelloParams format (capabilities) and legacy format (caps)
            client_caps = data.get("capabilities", data.get("caps", []))
            # Guard against null/None values
            if client_caps is None or not isinstance(client_caps, list):
                client_caps = []
            
            # Resume or create session
            session_id = data.get("session_id")
            since_cursor = data.get("since")
            if isinstance(session_id, str) and client_id in self._session_observers.get(
                session_id, {}
            ):
                # Issue #5997: an attached observer keeps its sharing role; it
                # must not rebind as the session's owner.
                error = HelloError(
                    code=ConnectErrorCode.AUTH_UNAUTHORIZED,
                    message="Attached observers cannot take over the session",
                    next_step=ConnectRecoveryStep.DO_NOT_RETRY,
                    next_action="start_new_session",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            try:
                session, replay_events = self.resume_or_create_session(
                    session_id=session_id,
                    agent_id=agent_id,
                    client_id=client_id,
                    since_cursor=since_cursor,
                )
            except _UnknownSessionAgent:
                error = HelloError(
                    code=ConnectErrorCode.AUTH_UNAUTHORIZED,
                    message="Session does not belong to the requested agent",
                    next_step=ConnectRecoveryStep.REAUTHENTICATE,
                    next_action="start_new_session",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            
            # Validate session belongs to requested agent
            if hasattr(session, 'agent_id') and session.agent_id != agent_id:
                error = HelloError(
                    code=ConnectErrorCode.AUTH_UNAUTHORIZED,
                    message="Session does not belong to the requested agent",
                    next_step=ConnectRecoveryStep.REAUTHENTICATE,
                    next_action="start_new_session",
                )
                await self._send_to_client(client_id, error.to_dict())
                return
            
            handoff = self._begin_session_handoff(session, client_id)

            # Record the negotiated protocol version and the client's advertised
            # capabilities on the session so they survive resume/persistence and
            # can be inspected by the server when tailoring delivery.
            session._protocol_version = negotiated_version
            session._capabilities = list(client_caps)
            
            # Build features list - only advertise implemented features
            features = {
                # Issue #3467: an in-flight turn can now be aborted via the
                # ``abort`` method (or the ``message_abort`` event alias).
                "methods": ["message", "leave", "abort"],
                "events": [
                    EventType.MESSAGE.value,
                    EventType.ERROR.value,
                    EventType.MESSAGE_ABORT.value,
                    GATEWAY_DRAINING,
                ],
            }
            
            # Add streaming events if client supports streaming
            if "streaming" in client_caps:
                features["events"].extend([
                    EventType.TOKEN_STREAM.value,
                    EventType.TOOL_CALL_STREAM.value,
                    EventType.REASONING_STREAM.value,
                    EventType.TOOL_PROGRESS_STREAM.value,
                    EventType.STREAM_ERROR.value,
                    EventType.STREAM_END.value,
                    EventType.MODEL_FALLBACK_STREAM.value,
                    EventType.RETRY_STREAM.value,
                    EventType.TODO_STREAM.value,
                    EventType.TOOL_RESULT_STREAM.value,
                ])
            
            # Add optional features based on client capabilities
            if "presence" in client_caps and hasattr(self, '_presence_tracker') and self._presence_tracker:
                features["events"].extend([
                    EventType.PRESENCE_JOIN.value,
                    EventType.PRESENCE_LEAVE.value,
                    EventType.PRESENCE_UPDATE.value,
                ])
            
            if "ack" in client_caps and hasattr(self, '_delivery_tracker') and self._delivery_tracker:
                features["events"].extend([
                    EventType.MESSAGE_ACK.value,
                    EventType.MESSAGE_NACK.value,
                    EventType.DELIVERY_RETRY.value,
                ])
            
            # Build policy limits - use configured values where available.
            # Issue #2798/#3911: advertise the *liveness* heartbeat interval so
            # the client's heartbeat/watchdog derives its cadence and 2x silence
            # window from the same number the server reaper uses. Falls back to
            # the legacy advisory ``heartbeat_interval`` when liveness is off.
            heartbeat_interval = getattr(self.config, 'heartbeat_interval', 30)
            heartbeat_ms = int(heartbeat_interval * 1000)
            liveness_policy = self._liveness_policy()
            if liveness_policy.enabled:
                heartbeat_ms = liveness_policy.interval_ms
            policy = {
                "max_payload": getattr(self.config, 'max_payload', 1048576),  # 1MB default
                "max_buffered_bytes": getattr(self.config, 'max_buffered_bytes', 8388608),  # 8MB default
                "max_queued_frames": getattr(self.config, 'max_queued_frames', 1000),
                "heartbeat_ms": heartbeat_ms,
            }
            # Issue #7100: attachment ceilings (Issue #5207) are advertised only
            # when this session's agent takes files, and only for files inline in
            # a ``message`` frame. ``chunk_bytes`` stays out: this gateway has no
            # attachment store and no reserve/put_chunk/close handlers.
            inline_limit = self._inline_file_limit(self._agents.get(agent_id))
            if inline_limit:
                policy.update(self.config.attachments.to_policy())
                policy["max_attachment_bytes"] = inline_limit
                policy.pop("chunk_bytes", None)

            # Send successful handshake response
            result = HelloResult(
                protocol=negotiated_version,
                features=features,
                policy=policy,
                session_id=session.session_id,
                resumed=session._was_resumed,
                cursor=session._event_cursor,
            )
            
            hello_reply = {
                "type": "hello_ok",
                "protocol": result.protocol,
                "features": result.features,
                "policy": result.policy,
                "session_id": result.session_id,
                "resumed": result.resumed,
                "cursor": result.cursor,
            }
            replay_gap = self._has_replay_gap(since_cursor, replay_events, result.cursor)
            resync_required = replay_gap and handoff[1]
            if resync_required:
                hello_reply.update(
                    resync_required=True,
                    oldest_cursor=session.get_oldest_cursor(),
                    sequence=session._sequence,
                )
            elif type(since_cursor) is int and since_cursor == result.cursor:
                hello_reply["sequence"] = session._sequence
            elif not replay_gap and replay_events and replay_events[0].sequence is not None:
                hello_reply["sequence"] = replay_events[0].sequence - 1

            committed = await self._complete_session_handoff(
                client_id,
                session,
                handoff,
                ack_frame=hello_reply,
                replay_events=replay_events,
                since_cursor=since_cursor,
                resync_required=resync_required,
                include_seq=False,
            )
            if not committed:
                return

            # Issue #5351: re-issue every still-open interactive request for
            # this session so a reconnecting client can re-render and answer a
            # prompt that was in flight when it dropped — a turn is never wedged
            # awaiting an answer the reconnected client never saw.
            await self._replay_open_requests(client_id, session.session_id)
        
        # Keep backward compatibility with old join message
        elif msg_type == "join":
            agent_id = data.get("agent_id")
            if (
                agent_id
                and agent_id in self._agents
                and self._client_may_reach_agent(client_id, agent_id)
            ):
                # Protocol version negotiation with validation
                try:
                    client_min_version = int(data.get("min_version", MIN_PROTOCOL_VERSION))
                    client_max_version = int(data.get("max_version", PROTOCOL_VERSION))
                except (TypeError, ValueError):
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "code": "invalid_protocol_hello",
                        "message": "Invalid protocol version fields. Expected integer min_version/max_version.",
                    })
                    return
                
                if client_min_version > client_max_version:
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "code": "invalid_protocol_hello",
                        "message": f"Invalid version range: min_version ({client_min_version}) > max_version ({client_max_version})",
                    })
                    return
                
                # Check if we can negotiate a common version
                if client_max_version < MIN_PROTOCOL_VERSION or client_min_version > MAX_PROTOCOL_VERSION:
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "code": "version_unsupported",
                        "message": f"Protocol version mismatch. Server supports {MIN_PROTOCOL_VERSION}-{MAX_PROTOCOL_VERSION}, client supports {client_min_version}-{client_max_version}",
                        "server_min_version": MIN_PROTOCOL_VERSION,
                        "server_max_version": MAX_PROTOCOL_VERSION,
                    })
                    return
                
                # Negotiate the highest common version
                negotiated_version = min(client_max_version, MAX_PROTOCOL_VERSION)
                
                # Support reconnection with existing session
                session_id = data.get("session_id")  # Optional: existing session to resume
                # Parse and validate the since parameter
                since_raw = data.get("since")  # Optional: cursor for event replay
                since_cursor = None
                if since_raw is not None:
                    try:
                        since_cursor = int(since_raw)
                    except (TypeError, ValueError):
                        await self._send_to_client(client_id, {
                            "type": "error",
                            "message": "Invalid 'since' cursor. Must be an integer.",
                        })
                        return

                if isinstance(session_id, str) and client_id in self._session_observers.get(
                    session_id, {}
                ):
                    # Issue #5997: an attached observer keeps its sharing
                    # role; it must not rebind as the session's owner.
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "code": "unauthorized",
                        "message": "Attached observers cannot take over the session",
                    })
                    return

                # Issue #6253: deny resuming another agent's live session
                # *before* the resume call touches it.
                existing = self.get_session(session_id) if isinstance(session_id, str) else None
                if existing is not None and (
                    existing.agent_id != agent_id
                    or not self._client_may_reach_agent(client_id, existing.agent_id)
                ):
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "message": "Session does not belong to the requested agent",
                    })
                    return

                # Resume or create session
                try:
                    session, replay_events = self.resume_or_create_session(
                        session_id=session_id,
                        agent_id=agent_id,
                        client_id=client_id,
                        since_cursor=since_cursor,
                    )
                except _UnknownSessionAgent:
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "message": "Session does not belong to the requested agent",
                    })
                    return

                # Issue #6253: a resumed session_id must not smuggle a confined
                # operator onto another agent's session (covers sessions
                # rehydrated from the persistent store).
                if session.agent_id != agent_id or not self._client_may_reach_agent(
                    client_id, session.agent_id
                ):
                    await self._send_to_client(client_id, {
                        "type": "error",
                        "message": "Session does not belong to the requested agent",
                    })
                    return

                # Set negotiated protocol version for the session
                session._protocol_version = negotiated_version

                handoff = self._begin_session_handoff(session, client_id)
                
                # Check if resync is required
                resync_required = session.check_resync_required(
                    since_cursor
                ) or self._has_replay_gap(since_cursor, replay_events, handoff[2])
                oldest_cursor = session.get_oldest_cursor()
                
                # Build presence snapshot
                presence_snapshot = []
                if hasattr(self, '_presence_manager'):
                    from .push_presence import PresenceManager
                    if isinstance(self._presence_manager, PresenceManager):
                        presence_info = self._presence_manager.get_all_presence()
                        presence_snapshot = [p.to_dict() for p in presence_info]
                
                # Calculate correct sequence for replay
                joined_sequence = session._sequence
                if (
                    not resync_required
                    and replay_events
                    and replay_events[0].sequence is not None
                ):
                    joined_sequence = replay_events[0].sequence - 1
                
                committed = await self._complete_session_handoff(
                    client_id,
                    session,
                    handoff,
                    ack_frame={
                        "type": "joined",
                        "session_id": session.session_id,
                        "agent_id": agent_id,
                        "resumed": session._was_resumed,
                        "cursor": session._event_cursor,
                        "oldest_cursor": oldest_cursor,
                        "resync_required": resync_required,
                        "sequence": joined_sequence,  # Sequence aligned with replay events
                        "protocol_version": negotiated_version,
                        "server_min_version": MIN_PROTOCOL_VERSION,
                        "server_max_version": MAX_PROTOCOL_VERSION,
                        "presence": presence_snapshot,  # Presence snapshot
                        "health": self._health_for_client(client_id),
                    },
                    replay_events=replay_events,
                    since_cursor=since_cursor,
                    resync_required=resync_required,
                    include_seq=True,
                )
                if not committed:
                    return

                # Issue #5351: re-issue every still-open interactive request for
                # this session (independent of the resync/replay path) so a
                # reconnecting client recovers a prompt that was in flight when
                # it dropped and the turn is never wedged awaiting a lost answer.
                await self._replay_open_requests(client_id, session.session_id)
                
                # If session was resumed with pending messages or was executing, restart processing
                if (
                    session._was_resumed
                    and not getattr(session, "_queue_running", False)
                    and (not session._inbox.empty() or session._is_executing)
                ):
                    agent = self._agents.get(agent_id)
                    if agent:
                        # Reserve the runner slot synchronously before any await
                        # so concurrent ``join`` frames cannot spawn duplicate
                        # queue runners for the same session.
                        session._queue_running = True
                        if not session._is_executing:
                            session.mark_executing(True)
                        try:
                            logger.info(f"Resuming processing for session {session.session_id} with {session._inbox.qsize()} pending messages")
                            # Notify client that we're resuming processing
                            await self._send_to_client(client_id, {
                                "type": "status",
                                "source": session.agent_id,
                                "message": f"Resuming processing ({session._inbox.qsize()} pending messages)...",
                            })
                            # Restart the queue processor
                            asyncio.create_task(self._run_session_queue(session, agent, client_id))
                        except BaseException:
                            session._queue_running = False
                            session.mark_executing(False)
                            raise
            else:
                await self._send_to_client(client_id, {
                    "type": "error",
                    "message": f"Agent not found: {agent_id}",
                })
        
        elif msg_type == "message":
            # Sending a message as the agent requires the WRITE scope.
            if not self._client_has_scope(client_id, OperatorScope.WRITE):
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "insufficient_scope",
                    "message": "insufficient scope",
                    "required_scope": OperatorScope.WRITE.value,
                })
                return True
            session_id = self._client_sessions.get(client_id)
            if session_id:
                session = self._sessions.get(session_id)
                if session:
                    content = data.get("content", "")
                    # Issue #8952: a draining gateway takes no new turn, which it
                    # could not finish. Answers, aborts and "/stop" still work.
                    if self._draining and str(content).strip().lower() not in (
                        "/stop", "stop", "/stop all", "/cancel",
                    ):
                        request_id = data.get("request_id")
                        await self._send_to_client(client_id, {
                            "type": "error", "code": "draining", "retryable": True,
                            "message": "The gateway is restarting. Send the message again after it reconnects.",
                            "session_id": session_id,
                            **({"request_id": request_id} if isinstance(request_id, str) else {}),
                        })
                        # Authorised: it must not count towards the flood limit.
                        return False
                    files: List[_InlineFile] = []
                    if data.get("attachments"):
                        # Issue #7100: running the turn without the files would
                        # lose them silently, so one bad file refuses the message.
                        try:
                            files = _read_inline_files(
                                data["attachments"],
                                getattr(self.config, "attachments", None),
                                self._inline_file_limit(self._agents.get(session.agent_id)),
                            )
                        except _AttachmentRefused as refused:
                            request_id = data.get("request_id")
                            await self._send_to_client(client_id, {
                                "type": "error", "code": refused.code,
                                "message": str(refused),
                                "session_id": session_id,
                                **({"request_id": request_id} if isinstance(request_id, str) else {}),
                            })
                            return False  # not an unauthorized frame
                    # Issue #5193: optional client-supplied request idempotency
                    # key. A client that queues a request while reconnecting and
                    # flushes it on reconnect resends the SAME ``request_id``; the
                    # server dedups by it (reusing the durable inbound store) so
                    # the turn runs exactly once instead of double-running. A
                    # duplicate is acked (not re-enqueued). Missing id keeps the
                    # legacy fire-and-forget behaviour untouched.
                    request_id = data.get("request_id")
                    if request_id is not None:
                        if not isinstance(request_id, str) or len(request_id) > _MAX_REQUEST_ID_LENGTH:
                            await self._send_to_client(client_id, {
                                "type": "error", "code": "invalid_request_id",
                                "message": f"request_id must be a string of up to {_MAX_REQUEST_ID_LENGTH} characters",
                            })
                            return True
                        rid_key = f"op:{session_id}:{request_id}"
                        digest = hashlib.sha256(str(content).encode("utf-8", "replace"))
                        for file in files:
                            digest.update(file.digest())
                        fingerprint = digest.hexdigest()
                        # Enqueue can suspend while HTTP intake recovers SQLite.
                        # Resolve this claim on the store that granted it.
                        principal = self._client_principals.get(client_id)
                        request_store = await self._websocket_request_store()

                        def session_current():
                            return (
                                self._sessions.get(session_id) is session and session.is_active
                                and self._client_sessions.get(client_id) == session_id
                                and self._client_principals.get(client_id) == principal
                                and self._client_has_scope(client_id, OperatorScope.WRITE)
                            )

                        if not session_current():
                            return True
                        try:
                            fresh = not self._hook_fallback_hit(rid_key) and await _hook_store_call(
                                request_store, "reserve", rid_key,
                                # A duplicate still belongs to the same session, but
                                # a fresh claim cannot cross a backend change.
                                lambda new: session_current() and (not new or self._hook_idem is request_store),
                            )
                        except Exception:  # pragma: no cover - defensive
                            fresh = True if self._hook_idem is request_store and session_current() else None
                        if fresh is None:
                            if not session_current():
                                return True
                            error = {
                                "code": "transient", "retryable": True,
                                "retry_after_seconds": None, "message": _TURN_ERROR_MESSAGES["transient"],
                            }
                            await self._send_to_client(client_id, {
                                "type": "response", "status": "final", "content": error["message"],
                                "session_id": session_id, "request_id": request_id,
                                "outcome": {"status": "error", "error": error},
                            })
                            return True
                        if not fresh:
                            await self._send_to_client(
                                client_id,
                                self._duplicate_request_reply(
                                    session, client_id, request_id, fingerprint
                                ),
                            )
                            return True
                        receipts = session._request_receipts
                        receipts.pop(request_id, None)
                        request_receipt = _RequestReceipt(fingerprint, principal=principal)
                        receipts[request_id] = request_receipt
                        if len(receipts) > _MAX_REQUEST_RECEIPTS:
                            receipts.pop(next(iter(receipts)))
                    # Issue #3467: portable stop command. A chat/operator client
                    # can abort the in-flight turn by sending "/stop" (or "stop")
                    # instead of a dedicated abort frame.
                    if isinstance(content, str) and content.strip().lower() in (
                        "/stop", "stop", "/stop all", "/cancel",
                    ):
                        # Issue #5129: "/stop"/"stop" stay turn-scoped (back-compat);
                        # "/stop all" or "/cancel" also drain the queued backlog so
                        # no message the user just cancelled is answered afterwards.
                        normalised = content.strip().lower()
                        scope = (
                            StopScope.SESSION
                            if normalised in ("/stop all", "/cancel")
                            else StopScope.TURN
                        )
                        result = self._abort_session(session_id, scope=scope, reason="user")
                        payload = {
                            "type": "aborted" if (
                                result.turn_aborted or result.pending_cancelled
                            ) else "no_active_turn",
                            "session_id": session_id,
                        }
                        payload.update(result.to_dict())
                        # A stop/cancel is not a turn: drop any reservation so
                        # the key is not permanently held.
                        if request_id is not None:
                            try:
                                session._request_receipts.pop(request_id, None)
                                await _hook_store_call(request_store, "release", rid_key)
                            except Exception:  # pragma: no cover - defensive
                                pass
                        await self._send_to_client(client_id, payload)
                        return True
                    if files:
                        # The files last for one turn; the history keeps their names.
                        content = "\n".join([
                            *([str(content)] if content else []),
                            *(f"[Attached file: {file.label}]" for file in files),
                        ])
                    message = GatewayMessage(
                        content=content,
                        sender_id=client_id,
                        session_id=session_id,
                        metadata=(
                            {"request_id": request_id}
                            if request_id is not None else {}
                        ),
                    )
                    session.add_message(message)

                    # A missing agent never enqueues a turn, so it must resolve
                    # terminally here — otherwise an "accepted" ack would leave
                    # the client waiting forever for a "final" that never comes.
                    if self._agents.get(session.agent_id) is None:
                        # The turn never ran: release the reservation so a later
                        # retry (once the agent is available) is not deduped away.
                        if request_id is not None:
                            try:
                                session._request_receipts.pop(request_id, None)
                                await _hook_store_call(request_store, "release", rid_key)
                            except Exception:  # pragma: no cover - defensive
                                pass
                        await self._send_to_client(client_id, {
                            "type": "response",
                            "status": "final",
                            "content": "Agent not available",
                            "outcome": {"status": "error"},
                            "session_id": session_id,
                            **({"request_id": request_id} if request_id is not None else {}),
                        })
                        return True

                    try:
                        response = await self._process_agent_message(
                            session, message, **({"attachments": files} if files else {})
                        )
                    except BaseException:
                        # The turn failed to be accepted/enqueued: release the
                        # reservation so a legitimate retry of the same
                        # request_id is not deduped away as a phantom duplicate.
                        if request_id is not None:
                            try:
                                session._request_receipts.pop(request_id, None)
                                await _hook_store_call(request_store, "release", rid_key)
                            except Exception:  # pragma: no cover - defensive
                                pass
                        raise

                    # The turn was accepted/enqueued: commit the reservation so a
                    # resend of the same request_id dedups instead of re-running.
                    if request_id is not None:
                        request_receipt.recording = asyncio.Event()
                        try:
                            await _hook_store_call(request_store, "record", rid_key)
                        except Exception:  # pragma: no cover - defensive
                            pass
                        finally:
                            request_receipt.recording.set()
                            request_receipt.recording = None
                        if not session_current():
                            return True  # never send this ack to a replacement session

                    # Provisional acknowledgement: the turn was accepted/enqueued
                    # but is not yet resolved. A distinct status lets clients tell
                    # "accepted" from the "final" answer (sent later by
                    # _run_session_queue) instead of string-sniffing the content.
                    accepted_ack = {
                        "type": "response",
                        "status": "accepted",
                        "content": response,
                        "session_id": session_id,
                    }
                    if request_id is not None:
                        accepted_ack["request_id"] = request_id
                    await self._send_to_client(client_id, accepted_ack)
            else:
                await self._send_to_client(client_id, {
                    "type": "error",
                    "message": "Not joined to any session",
                })
        
        elif msg_type in ("abort", EventType.MESSAGE_ABORT.value):
            # Issue #3467: cancel the in-flight turn for this client's session.
            # Requires the WRITE scope (same as sending a message as the agent).
            if not self._client_has_scope(client_id, OperatorScope.WRITE):
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "insufficient_scope",
                    "message": "insufficient scope",
                    "required_scope": OperatorScope.WRITE.value,
                })
                return True
            session_id = self._client_sessions.get(client_id)
            if not session_id:
                await self._send_to_client(client_id, {
                    "type": "error",
                    "message": "Not joined to any session",
                })
                return True
            reason = data.get("reason") or "user"
            # Issue #5129: an abort frame may carry {"scope": "session"} to drain
            # the queued backlog too; absent/unknown scope stays turn-scoped.
            scope = StopScope.coerce(data.get("scope"))
            result = self._abort_session(session_id, scope=scope, reason=str(reason))
            payload = {
                "type": "aborted" if (
                    result.turn_aborted or result.pending_cancelled
                ) else "no_active_turn",
                "session_id": session_id,
            }
            payload.update(result.to_dict())
            await self._send_to_client(client_id, payload)

        elif msg_type == "server_reply":
            # Issue #5351: a client's correlated answer to a server→client
            # interactive request (approval / choice / input / secret).
            request_id = data.get("request_id")
            value = data.get("value")
            if not request_id or not isinstance(value, str):
                await self._send_to_client(client_id, {
                    "type": "error",
                    "message": "server_reply requires 'request_id' and string 'value'",
                })
                return
            # Locate the still-open request so ownership, scope and value can be
            # validated against its actual session and kind. An unknown/answered
            # request_id resolves nothing and never leaks another session's kind.
            open_req = self._find_open_request(request_id)
            if open_req is None:
                await self._send_to_client(client_id, {
                    "type": "server_reply_ack",
                    "request_id": request_id,
                    "status": "unknown_request",
                })
                return
            req_session_id = getattr(open_req, "session_id", "") or ""
            req_kind = getattr(open_req, "kind", "input")
            # Session ownership: only a client bound to the request's own session
            # may answer it — a WRITE client in another session must not resolve
            # a foreign turn's prompt by guessing its request_id.
            if self._client_sessions.get(client_id) != req_session_id:
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "session_mismatch",
                    "message": "server_reply for a request not owned by this session",
                })
                return True
            # Answering an approval on behalf of the turn is an approval decision
            # and requires the APPROVALS scope (parity with approvals.resolve);
            # choice/input/secret answers require WRITE like sending a message.
            required_scope = (
                OperatorScope.APPROVALS if req_kind == "approval" else OperatorScope.WRITE
            )
            if not self._client_has_scope(client_id, required_scope):
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "insufficient_scope",
                    "message": "insufficient scope",
                    "required_scope": required_scope.value,
                })
                return True
            # Validate the answer against the request contract so hosts receive
            # only well-formed values (allow/deny, an offered option, or text).
            if not self._server_reply_value_ok(open_req, value):
                await self._send_to_client(client_id, {
                    "type": "error",
                    "code": "invalid_value",
                    "message": "server_reply value not permitted for this request",
                })
                return True
            resolved = self._resolve_server_reply(request_id, value)
            await self._send_to_client(client_id, {
                "type": "server_reply_ack",
                "request_id": request_id,
                "status": "resolved" if resolved else "unknown_request",
            })

        elif msg_type == "leave":
            # Close an owned session immediately (explicit leave, not a
            # transport drop); an attached observer only detaches.
            session_id = self._release_client_session(
                client_id, defer_if_executing=False
            )
            if session_id:
                await self._send_to_client(client_id, {
                    "type": "left",
                    "session_id": session_id,
                })
    
    def _inline_file_limit(self, agent: Any) -> int:
        """Largest file ``agent`` gets inline, in bytes; 0 when it takes none.

        Base64 grows a file by a third, so a larger one cannot fit in a frame.
        """
        attachments = getattr(self.config, "attachments", None)
        if attachments is None or not attachments.enabled or not _takes_attachments(agent):
            return 0
        max_payload = getattr(self.config, "max_payload", None) or 1048576
        return min(attachments.max_attachment_bytes, max_payload * 3 // 4)

    async def _process_agent_message(
        self,
        session: GatewaySession,
        message: GatewayMessage,
        *,
        attachments: Optional[List[_InlineFile]] = None,
    ) -> str:
        """Process a message through the agent.
        
        If the agent has a stream_emitter, registers a callback that relays
        live progress to the connected WebSocket client in real-time via
        TOKEN_STREAM / TOOL_CALL_STREAM / REASONING_STREAM /
        TOOL_PROGRESS_STREAM / STREAM_ERROR / STREAM_END events.
        """
        agent = self._agents.get(session.agent_id)
        if not agent:
            return "Agent not available"
        
        client_id = session.client_id
        content = message.content if isinstance(message.content, str) else str(message.content)
        request_id = (getattr(message, "metadata", None) or {}).get("request_id")
        content = _QueuedTurn(content)
        content.message_id = getattr(message, "message_id", None)
        content.attachments = attachments
        if request_id is not None:
            content.request_id = request_id
            content.receipt = session._request_receipts.get(request_id)

        # Inbox & Stepper logic
        if session._is_executing:
            # Send an ephemeral status event
            await self._send_to_client(
                client_id,
                {
                    "type": "status",
                    "source": session.agent_id,
                    "message": "Thinking... (I've added your new message to the queue to process next)."
                }
            )
            await session.queue_message(content)
            return "Message queued."
            
        session.mark_executing(True)
        session._queue_running = True
        try:
            await session.queue_message(content)
            # Start background task to process the queue
            asyncio.create_task(self._run_session_queue(session, agent, client_id))
        except BaseException:
            session._queue_running = False
            session.mark_executing(False)
            raise
        return "Started processing."

    @staticmethod
    async def _dispatch_agent_turn(
        agent: Any,
        content: str,
        interrupt: Any = None,
        on_complete: Any = None,
        *,
        session_id: Optional[str] = None,
        settle_sync: bool = False,
        attachments: Optional[List[str]] = None,
    ) -> Any:
        """Execute a single agent turn.

        Prefers the agent's native async entry point (``arun``/``achat``) so
        turns run directly on the event loop, giving native asyncio concurrency,
        cleaner cancellation/timeout and true async streaming. Falls back to
        offloading the synchronous ``chat`` onto the default thread pool only
        when no async entry point is available (sync-only agents).

        Issue #3467: when ``interrupt`` is supplied it is passed *per turn* as
        the entry point's ``cancel_token`` (which the agent's run loop already
        checks at each checkpoint) so the agent stops cooperatively. This keeps
        the controller local to a single turn instead of mutating the shared
        ``agent.interrupt_controller`` — critical because one ``Agent`` instance
        can serve overlapping turns for several sessions, where a shared
        controller would let one session's abort/timeout interrupt another. A
        legacy fallback stamps ``agent.interrupt_controller`` only for agents
        whose entry point does not accept ``cancel_token``.

        Issue #4656: ``on_complete(agent)`` — when supplied — is invoked
        **synchronously in the same execution context that produced the turn's
        result, before that context is handed back to the loop**. For a
        sync-only agent this runs *inside the worker thread* right after
        ``agent.chat`` returns, so per-turn state the agent stores on shared,
        mutable attributes (e.g. ``llm.last_token_metrics``) is snapshotted for
        *this* turn before any concurrent turn — on another worker thread or a
        later event-loop tick — can overwrite it. This closes the cross-request
        usage-misattribution race for the sync ``chat`` fallback (Greptile/Qodo
        P1). The callback must be non-blocking and must not raise; its return
        value is ignored.

        Issue #7100: ``attachments`` (local file paths) reach the entry point as
        given. The caller checks :func:`_takes_attachments` first, so an agent
        that cannot take them fails loudly instead of losing the files.

        A turn that a limit or a cancel cut raises ``InterruptedError`` on every
        model route; LiteLLM alone would return a notice. A failed model call raises
        its error; the agent alone would return ``None``.
        """
        from ..bots._defaults import mark_served_to_others
        from ..bots._turn_outcome import answer_or_raise, recorded_turn

        mark_served_to_others()
        _kw = {"cancel_token": interrupt} if interrupt is not None else {}
        if attachments:
            _kw["attachments"] = attachments

        def _snapshot() -> None:
            if on_complete is not None:
                try:
                    on_complete(agent)
                except Exception:
                    pass

        def _kwargs_for(fn: Any) -> Dict[str, Any]:
            # Issue #5884: decide the calling convention *before* invoking, so
            # an application ``TypeError`` raised inside the entry point is
            # never mistaken for a missing ``cancel_token`` and replayed.
            if not _kw and session_id is None:
                return _kw
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                return _kw
            kwargs = dict(_kw)
            if interrupt is not None and not any(
                p.name == "cancel_token" or p.kind is inspect.Parameter.VAR_KEYWORD
                for p in params.values()
            ):
                # Legacy interruption support uses the shared attribute.
                if not settle_sync and hasattr(agent, "interrupt_controller"):
                    agent.interrupt_controller = interrupt
                kwargs.pop("cancel_token")
            session_param = params.get("session_id")
            if session_id is not None and session_param is not None and session_param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                kwargs["session_id"] = session_id
            return kwargs

        async def _call_async(fn: Any) -> Any:
            with recorded_turn() as turns:
                result = await fn(content, **_kwargs_for(fn))
                # No ``await`` between the turn completing and the snapshot: the
                # single-threaded loop cannot run another turn in between.
                _snapshot()
                return answer_or_raise(turns, agent, result)

        _fn = _async_turn_entry(agent)
        if _fn is not None:
            return await _call_async(_fn)

        loop = asyncio.get_running_loop()

        def _call_sync() -> Any:
            with recorded_turn() as turns:
                result = agent.chat(content, **_kwargs_for(agent.chat))
                # Snapshot in *this* worker thread, immediately after the turn
                # produced its result, before the thread returns to the pool and a
                # concurrent turn can overwrite the agent's shared metrics.
                _snapshot()
                return answer_or_raise(turns, agent, result)

        # Carry the turn's context into the worker so the admission gate's
        # human-wait hook (#5912) reaches a sync agent's approval wait.
        worker = loop.run_in_executor(None, contextvars.copy_context().run, _call_sync)
        if not settle_sync:
            return await worker
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            # The hook owns a session lock and an admission slot. A running
            # thread cannot be cancelled, so keep both until it finishes.
            while not worker.done():
                try:
                    await asyncio.wait({worker})
                except asyncio.CancelledError:
                    continue
            if not worker.cancelled():
                worker.exception()
            raise

    def _abort_active_turn(self, session_id: str, reason: str = "user") -> bool:
        """Signal (and, if needed, cancel) the in-flight turn for ``session_id``.

        Cooperative-first: requests interruption via the turn's
        ``InterruptController`` (checked at each agent checkpoint / as the
        turn's ``cancel_token``) so the agent stops at a safe point and
        preserves partial output. A hard ``task.cancel()`` is scheduled only as
        a fallback for a turn that does not yield within ``_ABORT_GRACE_SECONDS``,
        so a genuinely stuck turn is still torn down. Returns ``True`` when a
        turn was active and an abort was signalled.
        """
        entry = self._active_turns.get(session_id)
        if entry is None:
            return False
        task, controller = entry
        try:
            if controller is not None:
                controller.request(reason)
        except Exception:
            pass

        async def _cancel_if_stuck() -> None:
            try:
                await asyncio.sleep(self._ABORT_GRACE_SECONDS)
                if task is not None and not task.done():
                    task.cancel()
            except (asyncio.CancelledError, Exception):
                pass

        try:
            if task is not None and not task.done():
                asyncio.ensure_future(_cancel_if_stuck())
        except Exception:
            # No running loop / scheduling failure: fall back to immediate hard
            # cancel so an abort is never a silent no-op.
            try:
                if task is not None and not task.done():
                    task.cancel()
            except Exception:
                pass
        return True

    def _abort_session(
        self,
        session_id: str,
        *,
        scope: StopScope = StopScope.TURN,
        reason: str = "user",
    ) -> StopResult:
        """Scoped stop for ``session_id`` (Issue #5129).

        ``scope=TURN`` (default) cancels only the in-flight turn — today's
        behaviour. ``scope=SESSION`` additionally drains the session inbox so no
        queued-but-unstarted message is executed after the stop. The drained
        count is returned as a visible, intentional non-outcome rather than
        silently dropped, so a session stop always accounts for both running and
        queued work even when there is no active turn.

        The queue worker dequeues a message *before* registering it as an active
        turn, so a naive inbox drain would miss a message caught in that
        dequeue-to-registration gap. Bumping ``_stop_epoch`` closes that race:
        the worker re-checks the epoch after admission/placement and drops any
        message whose epoch is stale, and that in-flight message is counted here
        so the reported ``pending_cancelled`` reflects it.
        """
        turn_aborted = self._abort_active_turn(session_id, reason=reason)
        cancelled = 0
        if scope is StopScope.SESSION:
            session = self._sessions.get(session_id)
            if session is not None:
                # Invalidate any message already dequeued but not yet running
                # (the race window). The worker will observe the bumped epoch and
                # drop it; count it here so it is not silently lost.
                if getattr(session, "_inflight_unstarted", False):
                    cancelled += 1
                session._stop_epoch = getattr(session, "_stop_epoch", 0) + 1
                inbox = session._inbox
                while not inbox.empty():
                    try:
                        inbox.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    cancelled += 1
        return StopResult(scope=scope, turn_aborted=turn_aborted, pending_cancelled=cancelled)

    async def _drive_turn(
        self,
        session: GatewaySession,
        agent: Any,
        content: str,
        controller: Any,
        timeout: float,
        *,
        hook_turn: Optional[_QueuedHookTurn] = None,
        attachments: Optional[List[str]] = None,
    ) -> Any:  # noqa: D401 - see _TerminalTurn for the outcome-carrying return
        """Run one agent turn cancellably and under an optional per-turn timeout.

        Registers the driving task in ``_active_turns`` so ``_abort_active_turn``
        can interrupt it, then awaits it with ``asyncio.wait_for`` when a
        positive ``timeout`` is configured. A cancelled or timed-out turn is
        normalised to a terminal string rather than left hanging or surfaced as
        a raw traceback.

        Cancellation is *cooperative first*: the turn's ``cancel_token``
        (checked at each agent checkpoint) is requested before the driving
        task is cancelled, so async and sync-only agents alike unwind at a safe
        point. Because a synchronous ``agent.chat`` runs in a worker thread that
        cannot be force-killed, we then give the turn a bounded grace window to
        actually finish before advancing the serial session queue — otherwise a
        timed-out sync turn could keep mutating shared agent state concurrently
        with the next turn.

        Issue #4766: the turn is dispatched *through the configured turn
        executor* — ``place(session_id)`` obtains the placement that owns the
        session's turns, then ``execute_turn`` runs it on that placement. The
        default in-process executor awaits the turn on this loop exactly as
        before (byte-for-byte). If an isolated executor raises
        ``WorkerWedgedError``, only that session's worker is torn down and the
        session recovered — the wedge no longer forces a whole-process exit.
        """
        from praisonaiagents.gateway.protocols import (
            InProcessTurnExecutor, NULL_GATEWAY_TRACE_HOOK, WorkerWedgedError,
        )

        executor = self._executor
        if hook_turn is not None and type(executor) is not InProcessTurnExecutor:
            # Existing webhook callbacks execute on this loop. Isolated turn
            # executors may replace the closure and cannot own durable claims.
            executor = InProcessTurnExecutor()
        limits = getattr(self.config, "executor_limits", None)

        sid = session.session_id
        trace = getattr(self, "_trace", NULL_GATEWAY_TRACE_HOOK)
        trace_enabled = trace is not NULL_GATEWAY_TRACE_HOOK
        if trace_enabled:
            from ..bots._correlation import current_correlation_id, use_correlation_id

            correlation_id = current_correlation_id()

        async def _invoke() -> Any:
            if hook_turn is not None:
                return await hook_turn.invoke(controller)
            # Issue #8580: an executor with ``run_request`` builds the turn elsewhere.
            run_request = getattr(executor, "run_request", None)
            can_run = getattr(executor, "can_run", None)
            if run_request is not None and (can_run is None or can_run(session.agent_id)):
                from .subprocess_executor import session_history

                return await run_request(
                    {
                        "session_id": sid,
                        "agent_id": session.agent_id,
                        "content": content,
                        "history": session_history(session, content),
                        "attachments": attachments,
                        "durable_runs": self._durable_runs_from_config(self._loaded_config),
                    },
                    cancel_token=controller,
                    limits=limits,
                )
            return await self._dispatch_agent_turn(
                agent, content, interrupt=controller,
                **({"attachments": attachments} if attachments else {}),
            )

        from ..bots._turn_outcome import in_session

        async def _turn() -> Any:
            if not trace_enabled:
                with in_session(sid):
                    return await _invoke()

            # Async placement can run in a fresh context. Bind the ID where the
            # agent runs so the span and nested calls see the same turn.
            with in_session(sid), use_correlation_id(correlation_id) as turn_id, trace.stage(
                "agent.run",
                correlation_id=turn_id,
                session=sid,
                agent=getattr(session, "agent_id", None),
            ):
                return await _invoke()

        placement = await executor.place(sid if hook_turn is None else session._hook_placement_id)
        task = asyncio.ensure_future(
            executor.execute_turn(
                placement, _turn, cancel_token=controller, limits=limits
            )
        )
        if hook_turn is None:
            self._active_turns[sid] = (task, controller)
        try:
            if timeout and timeout > 0:
                if hook_turn is not None:
                    done, _ = await asyncio.wait({task}, timeout=timeout)
                    if done:
                        return task.result()
                    # Signal the worker before cancellation. Keep the lane and
                    # admission until a running synchronous backend settles.
                    controller.request("timeout")
                    task.cancel()
                    await self._wait_for_hook_settlement(task)
                    return self._finalise_aborted_turn(controller, "timeout")
                try:
                    return await asyncio.wait_for(task, timeout=timeout)
                except asyncio.TimeoutError:
                    if task.done() and not task.cancelled():
                        raise  # the error of the turn itself, not this limit
                    await self._settle_cancelled_turn(task, controller, "timeout")
                    return self._finalise_aborted_turn(controller, "timeout")
            return await task
        except asyncio.CancelledError:
            reason = controller.reason or "user"
            if hook_turn is not None:
                controller.request(reason)
                task.cancel()
                await self._wait_for_hook_settlement(task)
            else:
                await self._settle_cancelled_turn(task, controller, reason)
            return self._finalise_aborted_turn(controller, reason)
        except WorkerWedgedError as exc:
            # Scope the blast radius to this session only: reclaim the wedged
            # worker and let the session be re-placed on its next turn, instead
            # of the process-wide ``os._exit`` a shared loop would force.
            try:
                await executor.teardown(placement, reason="wedged")
            except Exception:
                logger.warning(
                    "Executor teardown failed for wedged session %s", sid,
                    exc_info=True,
                )
            from ..bots._turn_outcome import may_repeat

            repeat = may_repeat(exc)
            return _TerminalTurn(
                "Turn cancelled: worker wedged; session will be re-placed.",
                outcome_status="error",
                error={
                    "code": "transient",
                    "retryable": repeat,
                    "retry_after_seconds": None,
                    "message": _TURN_ERROR_MESSAGES["transient"] if repeat
                    else "The agent failed to complete this turn.",
                },
            )
        finally:
            if hook_turn is None:
                existing = self._active_turns.get(sid)
                if existing is not None and existing[0] is task:
                    self._active_turns.pop(sid, None)

    # Bounded window to let a cooperatively-interrupted turn actually unwind
    # (esp. a sync turn in a worker thread that cannot be force-killed) before
    # the serial session queue advances to the next turn.
    _ABORT_GRACE_SECONDS: float = 5.0

    async def _settle_cancelled_turn(
        self, task: "asyncio.Future", controller: Any, reason: str
    ) -> None:
        """Cooperatively stop ``task`` and wait (bounded) for it to unwind.

        Requests interruption via the turn's controller first so the agent
        stops at its next checkpoint, then—up to ``_ABORT_GRACE_SECONDS``—waits
        for the task to settle. Only if it does not settle in time do we hard
        ``cancel()`` the asyncio task (which cannot reclaim a blocked worker
        thread, but at least frees the event-loop waiter).
        """
        try:
            if controller is not None:
                controller.request(reason)
        except Exception:
            pass
        try:
            await asyncio.wait_for(
                asyncio.shield(task), timeout=self._ABORT_GRACE_SECONDS
            )
            return
        except asyncio.TimeoutError:
            pass
        except (asyncio.CancelledError, Exception):
            return
        try:
            if not task.done():
                task.cancel()
            await task
        except (asyncio.CancelledError, Exception):
            pass

    def _finalise_aborted_turn(self, controller: Any, reason: str) -> str:
        """Return a typed terminal message for an interrupted/timed-out turn."""
        if reason == "timeout":
            return "Turn cancelled: exceeded per-turn timeout."
        return f"Turn cancelled: {reason}."

    @staticmethod
    async def _wait_for_hook_settlement(task: asyncio.Future) -> None:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled():
            task.exception()

    async def _run_queued_hook_turn(self, session: GatewaySession, item: _QueuedHookTurn) -> None:
        if item.completion.cancelled():
            return
        from praisonaiagents.agent.interrupt import InterruptController

        controller = InterruptController()
        timeout = getattr(self.config, "per_turn_timeout", 0.0) or 0.0
        item.controller = controller
        item.task = item.context.run(
            asyncio.create_task,
            self._drive_turn(session, None, "", controller, timeout, hook_turn=item),
        )
        try:
            result = await item.task
            if not isinstance(result, tuple):
                raise _HookTurnInterrupted(str(result))
        except asyncio.CancelledError:
            if not item.completion.cancelled():
                item.completion.cancel()
                raise
        except Exception as exc:
            if not item.completion.done():
                item.completion.set_exception(exc)
        else:
            if not item.completion.done():
                item.completion.set_result(result)

    def _get_hook_transcript_store(self):
        store = getattr(self, "_hook_transcript_store", None)
        if store is None:
            from pathlib import Path
            from praisonaiagents.session.store import DefaultSessionStore, get_default_session_store

            default = get_default_session_store()
            if type(default) is not DefaultSessionStore:
                raise _HookSessionBindingError("configured transcript store cannot isolate hook sessions")
            store = DefaultSessionStore(
                session_dir=str(Path(default.session_dir) / "hook-transcripts"),
                max_messages=default.max_messages,
                lock_timeout=default.lock_timeout,
                retention=default.retention,
                active_window=default.active_window,
            )
            self._hook_transcript_store = store
        return store

    async def _queue_hook_turn(self, session_id: str, agent_id: str, invoke, *, durable: bool):
        from ..bots._admission import AdmissionRejected

        if getattr(self, "_draining", False):
            raise _HookRouteChanged()
        session = self._create_session(agent_id, None, session_id, hook_owned=True)
        # The coalescer already bounds the number of claimed durable batches.
        if not durable and session._inbox.qsize() >= _MAX_HOOK_SESSION_PENDING:
            raise AdmissionRejected()
        completion = asyncio.get_running_loop().create_future()
        item = _QueuedHookTurn(invoke, completion, contextvars.copy_context())
        await session.queue_message(item)
        if not session._queue_running:
            session.mark_executing(True)
            session._queue_running = True
            asyncio.create_task(self._run_session_queue(session, None, None))
        try:
            return await asyncio.shield(completion)
        except asyncio.CancelledError:
            completion.cancel()
            if item.task is not None:
                item.controller.request("user")
                item.task.cancel()
                # Retain request admission until even a sync worker settles.
                await self._wait_for_hook_settlement(item.task)
            raise

    async def _store_inline_files(self, files: List[_InlineFile], paths: List[str]) -> None:
        """Write ``files`` off the loop, adding each path to ``paths``.

        A cancel cannot stop the writing thread, so wait for it: the caller then
        knows every path it has to delete.
        """
        writer = asyncio.get_running_loop().run_in_executor(
            None, _write_inline_files, files, paths
        )
        try:
            await asyncio.shield(writer)
        except asyncio.CancelledError:
            await self._wait_for_hook_settlement(writer)
            raise

    async def _run_session_queue(self, session: GatewaySession, agent: Any, client_id: Optional[str]) -> None:
        """Background task loop that constantly pulls from `_inbox` and executes the agent task."""
        session._queue_running = True
        try:
            while True:
                content = session.get_next_message()
                if isinstance(content, _QueuedHookTurn):
                    await self._run_queued_hook_turn(session, content)
                    continue
                if not content:
                    break  # Queue is empty, exit loop
                # Issue #7076: carry the client's request_id to the final frame.
                turn_request_id = getattr(content, "request_id", None)
                receipt = getattr(content, "receipt", None)
                # Issue #7100: files of this turn, on disk only while it runs.
                files = getattr(content, "attachments", None)
                file_paths: List[str] = []
                session._turn_message_id = getattr(content, "message_id", None)
                content = str(content)

                # Issue #5129: snapshot the session stop epoch the instant this
                # message leaves the inbox. A SESSION-scoped stop that lands in
                # the gap before the turn is registered bumps this epoch; we
                # re-check it just before dispatch and drop the message so a
                # cancelled backlog item is never executed after the stop.
                dequeued_stop_epoch = getattr(session, "_stop_epoch", 0)
                # Mark this message as in-flight-but-unstarted so a SESSION stop
                # in the gap below counts it toward ``pending_cancelled``.
                session._inflight_unstarted = True
                # The off-loop record must not let a fast turn overtake its
                # accepted frame. Keep this wait inside the stop-epoch checks.
                if receipt is not None:
                    if receipt.recording is not None:
                        await receipt.recording.wait()
                    if not session.is_active or self._sessions.get(session.session_id) is not session:
                        return

                # Wire streaming relay if agent has a stream_emitter.
                # ``relay_futures`` collects the cross-thread sends the relay
                # schedules so we can drain them before the final frame,
                # guaranteeing "final" never overtakes trailing stream events.
                relay_callback = None
                relay_futures: List[Any] = []
                stream_turn = object()
                emitter = getattr(agent, 'stream_emitter', None)
                if emitter is not None and (
                    client_id or self._session_observers.get(session.session_id)
                ):
                    relay_callback = self._make_stream_relay(
                        client_id, session, relay_futures, stream_turn=stream_turn,
                    )
                    emitter.add_callback(relay_callback)
                
                # Issue #3467: run the turn under a cancel scope so it can be
                # aborted (WS ``abort`` / ``/stop``) and time-bounded. The
                # controller is checked by the agent's run loop; cancelling the
                # task tears down a turn that does not yield promptly.
                from praisonaiagents.agent.interrupt import InterruptController
                controller = InterruptController()
                timeout = getattr(self.config, "per_turn_timeout", 0.0) or 0.0
                outcome_status = "ok"
                turn_error: Optional[Dict[str, Any]] = None
                # Issue #5129: a SESSION stop during admission/placement drops
                # this already-dequeued message instead of running it. Skipped
                # here is accounted for by ``_abort_session`` (pending_cancelled).
                _stop_sentinel = object()
                stream_token = _active_stream_turn.set(stream_turn)
                try:
                    gate = getattr(self, "_admission_gate", None)
                    if gate is not None and getattr(gate, "enabled", False):
                        # Gateway-wide inbound admission ceiling (#2454). The
                        # direct WebSocket path bypasses the bot-session gate,
                        # so enforce the shared gate here too.
                        from ..bots._admission import AdmissionRejected
                        try:
                            # Issue #6215: stable per-user budget key (only
                            # when a budget is set; duck-typed gates unchanged).
                            _rk = (
                                {"rate_key": self._client_rate_key(client_id)}
                                if getattr(gate, "_rate_limit_enabled", False)
                                else {}
                            )
                            async with gate.admit(session_id=session.session_id, **_rk):
                                if files:
                                    await self._store_inline_files(files, file_paths)
                                if getattr(session, "_stop_epoch", 0) != dequeued_stop_epoch:
                                    response = _stop_sentinel
                                else:
                                    session._inflight_unstarted = False
                                    response = await self._drive_turn(
                                        session, agent, content, controller, timeout,
                                        **({"attachments": list(file_paths)} if files else {}),
                                    )
                        except AdmissionRejected as rej:
                            response = rej.message
                            outcome_status = "rejected"
                    else:
                        if files:
                            await self._store_inline_files(files, file_paths)
                        if getattr(session, "_stop_epoch", 0) != dequeued_stop_epoch:
                            response = _stop_sentinel
                        else:
                            session._inflight_unstarted = False
                            response = await self._drive_turn(
                                session, agent, content, controller, timeout,
                                **({"attachments": list(file_paths)} if files else {}),
                            )
                except InterruptedError as e:
                    logger.info("Agent turn interrupted in queue processor: %s", e)
                    outcome_status = "error"
                    try:
                        turn_error = _turn_error_payload(e)
                    except Exception:  # pragma: no cover - never mask the turn failure
                        turn_error = None
                    reason = (
                        controller.reason
                        or (
                            "timeout"
                            if turn_error is not None and turn_error.get("code") == "timeout"
                            else "user"
                        )
                    )
                    response = self._finalise_aborted_turn(controller, reason)
                except Exception as e:
                    logger.error(f"Agent error in queue processor: {e}")
                    response = f"Error: {str(e)}"
                    outcome_status = "error"
                    try:
                        turn_error = _turn_error_payload(e)
                        response = f"Error: {turn_error['message']}"
                    except Exception:  # pragma: no cover - never mask the turn failure
                        turn_error = None
                else:
                    # A terminal turn (e.g. a wedged worker torn down by the
                    # executor) carries its own outcome so a non-ok ending is
                    # not misreported as a successful turn. Regular replies
                    # keep the default ``ok``.
                    carried = getattr(response, "outcome_status", None)
                    if carried is not None:
                        outcome_status = carried
                        turn_error = getattr(response, "error", None)
                finally:
                    _active_stream_turn.reset(stream_token)
                    _remove_inline_files(file_paths)
                    # Always clean up the relay callback
                    if relay_callback and emitter is not None:
                        try:
                            emitter.remove_callback(relay_callback)
                        except (ValueError, AttributeError):
                            pass
                
                # Drain any stream sends the relay scheduled cross-thread so the
                # final frame is enqueued strictly after every trailing stream
                # event (token/reasoning/tool-progress/STREAM_END).
                if relay_futures:
                    await asyncio.gather(
                        *[asyncio.wrap_future(f) for f in relay_futures],
                        return_exceptions=True,
                    )

                # Issue #5129: a SESSION stop cancelled this dequeued message in
                # the registration gap — emit nothing and pull the next one.
                if response is _stop_sentinel:
                    session._inflight_unstarted = False
                    continue

                # Issue #8677: carry the stored row's identity and request_id
                # so live delivery, replay and snapshots reconcile as one row.
                response_message = GatewayMessage(
                    content=response,
                    sender_id=session.agent_id,
                    session_id=session.session_id,
                    reply_to=session._turn_message_id,
                    metadata=(
                        {"request_id": turn_request_id}
                        if turn_request_id is not None
                        else {}
                    ),
                )
                session.add_message(response_message)
                
                # Final frame: distinct "final" status resolves the pending turn
                # that the "accepted" ack opened, and carries a structured
                # terminal outcome alongside the text (not just a bare string).
                # A failed turn additionally carries a typed ``error`` (#5802).
                outcome: Dict[str, Any] = {"status": outcome_status}
                if turn_error is not None:
                    outcome["error"] = turn_error
                final_frame = {
                    "type": "response",
                    "status": "final",
                    "content": response,
                    "message_id": response_message.message_id,
                    "sender_id": response_message.sender_id,
                    "timestamp": response_message.timestamp,
                    "outcome": outcome,
                    "session_id": session.session_id,
                }
                if turn_request_id is not None:
                    final_frame["request_id"] = turn_request_id
                await self._deliver_session_frame(
                    session, client_id, final_frame, OperatorScope.READ
                )
                if receipt is not None:
                    receipt.cursor = final_frame.get("cursor")
        finally:
            session._queue_running = False
            session.mark_executing(False)
            session._inflight_unstarted = False
            if getattr(session, "_hook_placement_id", None) is not None:
                self._hook_turn_sessions.pop(session.session_id, None)
                while (item := session.get_next_message()) is not None:
                    item.completion.cancel()
            if (
                getattr(session, "_close_when_idle", False)
                and session._client_id is None
                and getattr(session, "_pending_client_id", None) is None
                and self._sessions.get(session.session_id) is session
            ):
                expired = self._is_live_resume_expired(session)
                session._close_when_idle = False
                session._resume_deadline = None
                if expired:
                    self._evict_expired_live_session(session)
                else:
                    self.close_session(session.session_id)

    async def _deliver_session_frame(
        self,
        session: "GatewaySession",
        fallback_client_id: Optional[str],
        payload: Dict[str, Any],
        observer_scope: OperatorScope,
    ) -> None:
        """Record a tracked owner frame and fan it out to owner and observers.

        Enqueues synchronously onto every healthy bounded outbound queue before
        awaiting any slow-consumer eviction or direct send so an owner eviction
        cannot stall observer delivery or allow a later chunk to overtake this
        one.
        """
        if self._sessions.get(session.session_id) is not session:
            return
        observers = self._session_observers.get(session.session_id, {})
        owner_client = session.client_id
        if (
            owner_client is None
            and fallback_client_id
            and fallback_client_id not in observers
            and getattr(session, "_pending_client_id", None) != fallback_client_id
            and self._client_sessions.get(fallback_client_id) == session.session_id
        ):
            owner_client = fallback_client_id
        observer_ids = self._observer_targets(
            session.session_id,
            observer_scope,
            exclude=owner_client,
        )

        try:
            self._record_session_event(owner_client or "", payload)
        except Exception as e:
            logger.error(f"Error recording session event for {owner_client}: {e}")

        pending_coros = []
        if owner_client:
            coro = self._offer_or_coro(owner_client, payload)
            if not isinstance(coro, bool):
                pending_coros.append(coro)
        for observer_id in observer_ids:
            coro = self._offer_or_coro(observer_id, dict(payload))
            if not isinstance(coro, bool):
                pending_coros.append(coro)
        if len(pending_coros) == 1:
            try:
                await pending_coros[0]
            except Exception as e:
                logger.error(f"Error delivering session frame: {e}")
        elif pending_coros:
            await asyncio.gather(*pending_coros, return_exceptions=True)

    async def _deliver_stream_event(
        self,
        session: "GatewaySession",
        fallback_client_id: Optional[str],
        gw_event: GatewayEvent,
    ) -> None:
        """Deliver a relayed stream event to the current session owner and observers."""
        await self._deliver_session_frame(
            session,
            fallback_client_id,
            gw_event.to_dict(),
            self._event_required_scope(gw_event),
        )

    def _make_stream_relay(
        self,
        client_id: str,
        session: "GatewaySession",
        pending: Optional[List[Any]] = None,
        *,
        stream_turn: Optional[object] = None,
    ) -> Callable:
        """Create a StreamCallback that relays events to a WS client.

        When ``pending`` is provided, every cross-thread send future is
        appended to it so the caller can await them before emitting a
        terminal frame (ordering guarantee: final never precedes stream).
        """
        gateway = self
        # Capture the running loop while we are still on it.
        loop = asyncio.get_running_loop()

        def _relay(event) -> None:
            if stream_turn is not None and _active_stream_turn.get() is not stream_turn:
                return
            try:
                from praisonaiagents.streaming.events import StreamEventType

                event_type = getattr(event, 'type', None)
                if event_type is None:
                    return

                sid = session.session_id
                # Map a *closed* set of StreamEventTypes -> gateway EventType so a
                # WS UI can render live progress (thinking, tool progress) and
                # streamed failures without sniffing message text. Unmapped
                # events are dropped.
                if event_type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT):
                    # The first piece of an answer comes as FIRST_TOKEN. Some
                    # senders use it without content, as a mere time mark.
                    if event_type == StreamEventType.FIRST_TOKEN and not event.content:
                        return
                    # A reasoning/thinking delta is surfaced under its own event
                    # so clients can show "thinking…" separately from the answer.
                    if getattr(event, 'is_reasoning', False):
                        gw_type = EventType.REASONING_STREAM
                    else:
                        gw_type = EventType.TOKEN_STREAM
                    data = {
                        "content": getattr(event, 'content', ''),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.DELTA_TOOL_CALL:
                    gw_type = EventType.TOOL_CALL_STREAM
                    data = {
                        "tool_call": getattr(event, 'tool_call', {}),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.TOOL_PROGRESS:
                    gw_type = EventType.TOOL_PROGRESS_STREAM
                    data = {
                        "content": getattr(event, 'content', ''),
                        "metadata": getattr(event, 'metadata', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.ERROR:
                    gw_type = EventType.STREAM_ERROR
                    data = {
                        "error": getattr(event, 'error', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.MODEL_FALLBACK:
                    gw_type = EventType.MODEL_FALLBACK_STREAM
                    data = {
                        "metadata": getattr(event, 'metadata', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.RETRY:
                    gw_type = EventType.RETRY_STREAM
                    data = {
                        "metadata": getattr(event, 'metadata', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.TODO_UPDATED:
                    gw_type = EventType.TODO_STREAM
                    data = {
                        "metadata": getattr(event, 'metadata', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.TOOL_CALL_RESULT:
                    gw_type = EventType.TOOL_RESULT_STREAM
                    data = {
                        "tool_call": getattr(event, 'tool_call', {}),
                        "metadata": getattr(event, 'metadata', None),
                        "session_id": sid,
                    }
                elif event_type == StreamEventType.STREAM_END:
                    gw_type = EventType.STREAM_END
                    data = {"session_id": sid}
                else:
                    return  # Skip genuinely internal markers

                gw_event = GatewayEvent(
                    type=gw_type,
                    data=data,
                    source=session.agent_id,
                    target=client_id,
                )
                
                # Issue #5997: fan out on the event loop so the current session
                # owner (after any reconnect rebind) and attached observers are
                # resolved dynamically at send time.
                fut = asyncio.run_coroutine_threadsafe(
                    gateway._deliver_stream_event(session, client_id, gw_event),
                    loop,
                )
                if pending is not None:
                    pending.append(fut)
            except Exception:
                logger.warning("Stream relay error (non-fatal)", exc_info=True)

        return _relay
    
    def _register_client_conn(self, client_id: str, websocket: Any) -> "_ClientConn":
        """Create and start a bounded outbound connection for a client."""
        conn = _ClientConn(
            websocket,
            client_id,
            max_buffered_bytes=getattr(self.config, "max_buffered_bytes", 1024 * 1024),
            max_queued_frames=getattr(self.config, "max_queued_frames", 1000),
        )
        conn.start()
        self._client_conns[client_id] = conn
        # Seed the liveness fallback clock so a connection that never binds a
        # session (stalled pre-``hello``/``join`` handshake) still ages out.
        self._client_last_seen[client_id] = time.time()
        return conn

    async def _teardown_client_conn(self, client_id: str) -> None:
        """Stop and remove a client's bounded outbound connection."""
        self._client_last_seen.pop(client_id, None)
        conn = self._client_conns.pop(client_id, None)
        if conn is not None:
            await conn.close()

    async def _evict_slow_consumer(self, client_id: str) -> None:
        """Evict a slow/stalled consumer with a typed SLOW_CONSUMER close.

        Closing isolates a genuinely slow client so its unbounded backlog can
        neither grow without limit nor delay delivery to healthy clients.
        """
        logger.warning(
            "Evicting slow consumer %s (outbound buffer exceeded "
            "max_buffered_bytes=%s / max_queued_frames=%s)",
            client_id,
            getattr(self.config, "max_buffered_bytes", None),
            getattr(self.config, "max_queued_frames", None),
        )
        ws = self._clients.pop(client_id, None)
        await self._teardown_client_conn(client_id)
        # Mirror the normal disconnect cleanup so evicted clients do not leave
        # stale scope/session entries that accumulate until shutdown.
        self._client_scopes.pop(client_id, None)
        self._client_agents.pop(client_id, None)
        self._client_auth_generation.pop(client_id, None)
        self._release_client_session(client_id)
        if ws is not None:
            try:
                await ws.close(
                    code=SLOW_CONSUMER_CLOSE_CODE,
                    reason=GatewayCloseCode.SLOW_CONSUMER.value,
                )
            except Exception as exc:
                logger.debug(
                    "Could not close slow consumer %s: %s", client_id, exc
                )

    def _auth_generation(self) -> str:
        """Return a stable fingerprint of the *active* shared secret.

        Issue #2661: each authenticated client is stamped with this value at
        connect time; when ``auth_token`` is rotated the fingerprint changes
        and :meth:`_revoke_rotated_sessions` can force-close every session that
        still carries the old stamp. The raw secret is never logged or stored —
        only a truncated SHA-256 digest — so the stamp is safe to keep in
        memory and compare. An empty/absent secret (local loopback mode) maps
        to a stable sentinel so those sessions are handled consistently.
        """
        token = getattr(self.config, "auth_token", None) or ""
        if not token:
            return "no-auth"
        return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16]

    async def _revoke_rotated_sessions(self) -> int:
        """Force-close every session that authenticated under a stale secret.

        Issue #2661: after the shared ``auth_token`` is rotated (via config
        hot-reload or an explicit operator action) this evicts every live
        WebSocket session whose stamped auth generation no longer matches the
        active one, using the existing force-close path. Evicted clients are
        told to re-authenticate (structured ``CREDENTIALS_ROTATED`` close code +
        ``REAUTHENTICATE`` recovery step) rather than back off, and sessions
        already on the current secret are left untouched.

        Returns:
            The number of sessions revoked.
        """
        current = self._auth_generation()
        stale = [
            client_id
            for client_id, generation in list(self._client_auth_generation.items())
            if generation != current
        ]
        if not stale:
            return 0
        logger.warning(
            "Revoking %d gateway session(s) after auth secret rotation",
            len(stale),
        )
        for client_id in stale:
            await self._force_close_credentials_rotated(client_id)
        return len(stale)

    async def _force_close_credentials_rotated(self, client_id: str) -> None:
        """Force-close one session whose credential was rotated/revoked.

        Reuses the same server-initiated close mechanism as slow-consumer
        eviction, swapping in the structured ``CREDENTIALS_ROTATED`` reason so
        clients branch deterministically on ``(code, next_step)`` and
        re-authenticate.
        """
        ws = self._clients.pop(client_id, None)
        await self._teardown_client_conn(client_id)
        self._client_scopes.pop(client_id, None)
        self._client_agents.pop(client_id, None)
        self._client_auth_generation.pop(client_id, None)
        self._release_client_session(client_id)
        if ws is not None:
            try:
                await ws.close(
                    code=CREDENTIALS_ROTATED_CLOSE_CODE,
                    reason=GatewayCloseCode.CREDENTIALS_ROTATED.value,
                )
            except Exception as exc:
                logger.debug(
                    "Could not close rotated-credential session %s: %s",
                    client_id,
                    exc,
                )

    # ── Application-level connection liveness (Issue #2798/#3911) ──
    def _liveness_policy(self):
        """Build the core ``LivenessPolicy`` this gateway enforces.

        Consumes the already-merged ``gateway.liveness`` config (#2799). When
        the config leaves liveness disabled we still protect the default path:
        an ``enabled`` policy is synthesised from the config's ``interval_ms`` /
        ``missed_beats_before_reap`` so the out-of-box gateway reaps half-open
        peers — defaults are the product. Setting ``interval_ms=0`` (or a future
        explicit opt-out) yields a disabled policy and the loop stays inert.
        An interval that nobody set follows ``heartbeat_interval``.
        """
        cfg = getattr(self.config, "liveness", None)
        if cfg is None:
            from praisonaiagents.gateway.protocols import LivenessPolicy

            return LivenessPolicy()
        # Config default is off; enable out-of-box using its window unless the
        # interval was explicitly zeroed to disable liveness.
        interval_ms = cfg.interval_ms
        written = self._liveness_interval_in_file or interval_ms != type(cfg)().interval_ms
        # Liveness that was switched on in code keeps its interval, the default one too.
        kept = written or (cfg.enabled and not self._heartbeat_in_file)
        if not kept and self.config.heartbeat_interval:
            interval_ms = int(self.config.heartbeat_interval * 1000)
        from praisonaiagents.gateway.protocols import LivenessPolicy

        return LivenessPolicy(
            interval_ms=interval_ms,
            missed_beats_before_reap=cfg.missed_beats_before_reap,
        )

    async def _reap_session(self, client_id: str) -> None:
        """Close one dead/half-open connection with ``LIVENESS_TIMEOUT``.

        Reuses the same server-initiated close + deterministic state cleanup as
        slow-consumer / credential-rotation eviction so a reaped peer leaves no
        stale session/presence/queue entries.
        """
        ws = self._clients.pop(client_id, None)
        await self._teardown_client_conn(client_id)
        self._client_scopes.pop(client_id, None)
        self._client_agents.pop(client_id, None)
        self._client_auth_generation.pop(client_id, None)
        self._release_client_session(client_id)
        self._reaped_connections += 1
        if ws is not None:
            try:
                await ws.close(
                    code=LIVENESS_TIMEOUT_CLOSE_CODE,
                    reason=GatewayCloseCode.LIVENESS_TIMEOUT.value,
                )
            except Exception as exc:
                logger.debug(
                    "Could not close liveness-timed-out session %s: %s",
                    client_id,
                    exc,
                )

    async def _liveness_loop(self) -> None:
        """Emit ``PING`` heartbeats and reap half-open connections.

        Applies the core :class:`LivenessPolicy` to each session's stamped
        ``last_activity``: a ``KEEP`` connection is pinged (any inbound frame or
        ``PONG`` refreshes its activity), a ``REAP`` connection is closed with
        ``LIVENESS_TIMEOUT`` and its state released. A connection with no bound
        session yet (stalled pre-``hello``/``join`` handshake) is evaluated
        against its per-connection ``_client_last_seen`` clock so it too ages
        out. Heartbeat/reap is a no-op when the policy is disabled
        (``interval_ms == 0``), but the loop still runs so the memory-pressure
        sweep (issue #5153) keeps shedding cold sessions — that OOM guard must
        not depend on liveness being enabled.
        """
        policy = self._liveness_policy()
        # When liveness is disabled we still need a housekeeping cadence for the
        # pressure sweep; fall back to the config's interval (or the policy
        # default) rather than exiting, so shedding is never silently disabled.
        interval = policy.interval_seconds
        if not policy.enabled:
            from praisonaiagents.gateway.protocols import LivenessPolicy

            interval = LivenessPolicy().interval_seconds
        while self._is_running:
            try:
                await asyncio.sleep(interval)
                if self._draining:
                    continue
                now = time.time()
                if policy.enabled:
                    for client_id in list(self._clients.keys()):
                        session_id = self._client_sessions.get(client_id)
                        session = (
                            self._sessions.get(session_id) if session_id else None
                        )
                        if session is not None:
                            last_activity = session.last_activity
                        else:
                            # No bound session yet (pre-``hello``/``join``): fall
                            # back to the per-connection last-seen clock so a
                            # stalled handshake ages out instead of living forever.
                            last_activity = self._client_last_seen.get(client_id, now)
                        if policy.evaluate(last_activity, now) is LivenessDecision.REAP:
                            await self._reap_session(client_id)
                        else:
                            await self._send_to_client(
                                client_id, {"type": EventType.PING.value}
                            )
                # Issue #5153: on the same housekeeping tick, shed the coldest
                # already-persisted sessions if the resident set is approaching
                # the cgroup budget — before the kernel OOM-kills the process.
                # Runs regardless of whether liveness ping/reap is enabled.
                self._sweep_sessions_under_pressure()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Liveness heartbeat/reaper iteration failed")

    def _sweep_sessions_under_pressure(self) -> int:
        """Soft-evict the coldest already-persisted live sessions under RSS pressure.

        Issue #5153: the gateway's own runtime enactor for the core planner,
        mirroring ``BotSessionManager.sweep_under_pressure`` (the warm-agent
        cache). It reads the real container budget/anonymous RSS from a
        :class:`praisonaiagents.gateway.MemoryPressureProtocol` (the stdlib
        ``CgroupMemoryPressure`` reader), asks
        :func:`praisonaiagents.gateway.plan_pressure_evictions` which sessions to
        shed, and evicts them LRU-first via ``close_session(persist=True)`` — the
        transcript is left durable so the next ``join`` transparently rehydrates
        it. It re-samples RSS as it goes and stops as soon as RSS is back within
        ``headroom`` of the budget, so it sheds the minimum.

        Persistence-gated: a session is only evictable when a session store is
        configured (its transcript is durable and rebuildable), it is not
        currently executing a turn (never abort live work), and **no live
        WebSocket is bound to it** — a connected client's next ordinary
        ``message`` looks the session up in ``_sessions`` directly and would be
        silently dropped (only ``hello``/``join`` rehydrate), so evicting a
        bound session would strand that client. A no-op (returns ``0``) when no
        store is configured or the platform reports no cgroup budget, preserving
        today's behaviour exactly.
        """
        # No durable store ⇒ nothing is rebuildable ⇒ evicting would lose data.
        if self._session_store is None or not self._sessions:
            return 0
        try:
            from praisonaiagents.gateway import (
                WarmSession,
                plan_pressure_evictions,
            )
        except Exception:  # pragma: no cover — old/absent core
            return 0
        if self._memory_pressure is None:
            try:
                from .memory_pressure import CgroupMemoryPressure

                self._memory_pressure = CgroupMemoryPressure()
            except Exception:  # pragma: no cover — defensive
                return 0
        mp = self._memory_pressure
        try:
            budget = mp.cgroup_limit_mb()
            rss = mp.anon_rss_mb()
        except Exception:  # pragma: no cover — defensive
            return 0
        headroom = self._pressure_headroom
        # Sessions with a live WebSocket bound to them are excluded from the
        # eviction candidate set: evicting them would strand the connection
        # (Finding: ordinary ``message`` frames do not rehydrate). Only cold,
        # disconnected-but-resumable sessions are candidates.
        bound_session_ids = set(self._client_sessions.values())
        warm = [
            WarmSession(
                session_id=sid,
                last_activity=session.last_activity,
                in_flight=bool(getattr(session, "_is_executing", False)),
                flushed=True,
            )
            for sid, session in self._sessions.items()
            if sid not in bound_session_ids
        ]
        if not warm:
            return 0
        plan = plan_pressure_evictions(budget, rss, warm, headroom_ratio=headroom)
        if not plan:
            return 0
        try:
            target = float(budget) * float(headroom)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            target = 0.0
        evicted = 0
        for sid in plan:
            session = self._sessions.get(sid)
            # Re-check at enact time: a turn may have started, the session may
            # already be gone, or a client may have (re)bound to it since the
            # plan was computed. Never abort live work (an executing turn) and
            # never strand a now-bound connection.
            if session is None or getattr(session, "_is_executing", False):
                continue
            if sid in set(self._client_sessions.values()):
                continue
            if self._evict_persisted_session(sid):
                evicted += 1
                try:
                    if mp.anon_rss_mb() <= target:
                        break
                except Exception:  # pragma: no cover — defensive
                    break
        if evicted:
            logger.info(
                "WebSocketGateway: soft-evicted %d cold session(s) under "
                "memory pressure (durable, rehydrate on next join)",
                evicted,
            )
        return evicted

    def _evict_persisted_session(self, session_id: str) -> bool:
        """Remove ``session_id`` from memory **only after** its transcript is durable.

        This enactor refuses to evict a session whose final snapshot could not be
        persisted. Under memory pressure the live session may hold the only copy
        of recent messages/events, so a failed persist must leave it in memory
        (no data loss) rather than count it as safely shed. ``add_message``
        signals failure two ways — a raised exception *or* a falsy return
        (``SessionStoreProtocol.add_message`` returns ``bool`` and both built-in
        stores return ``False`` on a failed write); both must retain the session.
        """
        session = self._sessions.get(session_id)
        if session is None:
            return False
        store = self._session_store
        if store is None:  # pragma: no cover — guarded by caller
            return False
        try:
            persisted = store.add_message(
                session_id=session_id,
                role="system",
                content="Session closed",
                metadata={"session_data": session.to_dict()},
            )
        except Exception as exc:  # persist raised ⇒ keep session in memory
            logger.warning(
                "WebSocketGateway: skipped pressure eviction of %s — "
                "persistence failed (%s); session retained in memory",
                session_id,
                exc,
            )
            return False
        # A store may report a failed write via a falsy return instead of
        # raising; treat that identically so we never drop the only live copy.
        # ``None`` (legacy stores with no return) is treated as success to
        # preserve today's behaviour for stores that persist without reporting.
        if persisted is False:
            logger.warning(
                "WebSocketGateway: skipped pressure eviction of %s — "
                "store reported a failed write; session retained in memory",
                session_id,
            )
            return False
        # Durable now: mark resumable, close, and drop from the live set.
        try:
            session.close()
        except Exception:  # pragma: no cover — defensive
            pass
        resume_window = self.config.session_config.resume_window
        self._session_ttls[session_id] = time.time() + resume_window
        self._sessions.pop(session_id, None)
        logger.info(
            "Session %s persisted, resumable for %ss", session_id, resume_window
        )
        return True

    _TRACKED_SESSION_EVENT_TYPES = frozenset({
        "response",
        "message",
        "stream_end",
        "error",
        "token_stream",
        "tool_call_stream",
        "reasoning_stream",
        "tool_progress_stream",
        "stream_error",
        "model_fallback_stream",
        "retry_stream",
        "todo_stream",
        "tool_result_stream",
    })

    def _record_session_event(self, client_id: str, data: Dict[str, Any]) -> None:
        """Record a tracked owner event in its session buffer before delivery.

        Also records owner-addressed frames when the owner socket is momentarily
        disconnected mid-reconnect (``session._client_id is None``) so reconnecting
        clients recover them via ``since`` replay. Observer fan-out copies are
        never recorded.
        """
        if data.get("replayed") or data.get("type") not in self._TRACKED_SESSION_EVENT_TYPES:
            return
        inner = data.get("data")
        frame_sid = data.get("session_id") or (
            inner.get("session_id") if isinstance(inner, dict) else None
        )
        session_id = self._client_sessions.get(client_id)
        if session_id:
            if (
                frame_sid not in (None, session_id)
                or client_id in self._session_observers.get(session_id, {})
            ):
                return
            session = self._sessions.get(session_id)
        elif frame_sid and client_id not in self._session_observers.get(frame_sid, {}):
            candidate = self._sessions.get(frame_sid)
            session = (
                candidate
                if candidate is not None and candidate._client_id in (None, client_id)
                else None
            )
        else:
            session = None

        if session:
            event = GatewayEvent(
                type=data.get("type", "message"),
                data=data,
                source="gateway",
                target=client_id,
            )
            cursor = session.add_event(event)
            # Add cursor to the data BEFORE sending
            data["cursor"] = cursor
            # Add top-level sequence number for integrity checking
            data["seq"] = cursor

    def _offer_or_coro(
        self, client_id: str, data: Dict[str, Any]
    ) -> Union[bool, Awaitable[Optional[bool]]]:
        """Try to enqueue ``data`` synchronously on ``client_id``'s bounded queue.

        Returns whether the frame was accepted, or a coroutine to await for
        slow-consumer eviction or direct ``ws.send_json`` fallback.
        """
        ws = self._clients.get(client_id)
        if not ws:
            return False
        conn = self._client_conns.get(client_id)
        if conn is not None:
            if conn.offer(dict(data), droppable=_is_droppable(data)):
                return True
            return self._evict_slow_consumer(client_id)
        return self._direct_send_to_client(client_id, ws, data)

    async def _direct_send_to_client(
        self, client_id: str, ws: Any, data: Dict[str, Any]
    ) -> bool:
        try:
            await ws.send_json(data)
        except Exception as e:
            logger.error(f"Error sending to client {client_id}: {e}")
            return False
        return True

    @staticmethod
    def _has_replay_gap(
        since_cursor: Optional[int],
        replay_events: List[GatewayEvent],
        head_cursor: int,
    ) -> bool:
        """Whether ``replay_events`` leaves a gap after ``since_cursor``."""
        if type(since_cursor) is not int or type(head_cursor) is not int:
            return False
        return len(replay_events) != max(0, head_cursor - since_cursor) or any(
            event.data.get("cursor") != cursor
            for cursor, event in enumerate(replay_events, start=since_cursor + 1)
        )

    def _begin_session_handoff(
        self, session: "GatewaySession", client_id: str
    ) -> Tuple[bool, bool, int, object]:
        """Reserve session ownership for a ``hello`` or ``join`` handshake.

        Every handoff uses one ownership path: ``_client_id`` is detached while
        ``_pending_client_id`` and a per-handoff token claim the session until
        ack/replay finishes, so live frames never overtake replay and an
        earlier paused resume can never overwrite a newer binding.
        """
        client_was_connected = client_id in self._clients
        was_executing = bool(getattr(session, "_is_executing", False))
        pre_handshake_cursor = session._event_cursor
        token = object()
        if hasattr(session, "_close_when_idle"):
            session._close_when_idle = False
        if hasattr(session, "_client_id"):
            session._client_id = None
            if hasattr(session, "_pending_client_id"):
                session._pending_client_id = client_id
            if hasattr(session, "_pending_handoff"):
                session._pending_handoff = token
        self._client_sessions[client_id] = session.session_id
        return client_was_connected, was_executing, pre_handshake_cursor, token

    async def _complete_session_handoff(
        self,
        client_id: str,
        session: "GatewaySession",
        handoff: Tuple[bool, bool, int, object],
        *,
        ack_frame: Dict[str, Any],
        replay_events: List[GatewayEvent],
        since_cursor: Optional[int],
        resync_required: bool = False,
        include_seq: bool = False,
    ) -> bool:
        """Send handshake ack/snapshot/replay/tail frames and commit ownership.

        Returns ``True`` if this handshake committed ownership to ``client_id``,
        or ``False`` if it was superseded, disconnected, or the session closed.
        """
        client_was_connected, was_executing, pre_handshake_cursor, token = handoff
        needs_snapshot = resync_required
        initial_snapshot = session.get_snapshot() if needs_snapshot else None
        replay_ok = True
        try:
            await self._send_to_client(client_id, ack_frame)
            if client_was_connected and client_id not in self._clients:
                replay_ok = False
            elif needs_snapshot:
                snapshot = (
                    initial_snapshot
                    if initial_snapshot is not None
                    else session.get_snapshot()
                )
                last_replayed_cursor = snapshot.get(
                    "event_cursor", pre_handshake_cursor
                )
                await self._send_to_client(client_id, {
                    "type": "snapshot",
                    "state": snapshot,
                })
                if client_was_connected and client_id not in self._clients:
                    replay_ok = False
            else:
                last_replayed_cursor = (
                    since_cursor if since_cursor is not None else pre_handshake_cursor
                )
                for event in replay_events:
                    frame: Dict[str, Any] = {
                        "type": "replay",
                        "event": event.to_dict(),
                    }
                    if include_seq:
                        frame["seq"] = event.data.get("cursor", 0)
                    await self._send_to_client(client_id, frame)
                    if client_was_connected and client_id not in self._clients:
                        replay_ok = False
                        break
                    replay_cursor = event.data.get("cursor")
                    if isinstance(replay_cursor, int):
                        last_replayed_cursor = replay_cursor

            if replay_ok and (
                was_executing
                or getattr(session, "_is_executing", False)
                or getattr(session, "_event_cursor", pre_handshake_cursor)
                > pre_handshake_cursor
            ):
                replay_ok = await self._flush_active_turn_tail(
                    client_id,
                    session,
                    last_replayed_cursor,
                    client_was_connected=client_was_connected,
                    include_seq=include_seq,
                )
        except BaseException:
            if getattr(session, "_pending_handoff", None) is token:
                session._pending_handoff = None
                if hasattr(session, "_pending_client_id"):
                    session._pending_client_id = None
            elif (
                not hasattr(session, "_pending_handoff")
                and getattr(session, "_pending_client_id", None) == client_id
            ):
                session._pending_client_id = None
            raise

        if not hasattr(session, "_client_id"):
            return True

        if hasattr(session, "_pending_handoff"):
            still_current = session._pending_handoff is token
            if still_current:
                session._pending_handoff = None
                if hasattr(session, "_pending_client_id"):
                    session._pending_client_id = None
        elif hasattr(session, "_pending_client_id"):
            still_current = session._pending_client_id == client_id
            if still_current:
                session._pending_client_id = None
        else:
            still_current = True

        if not still_current or self._sessions.get(session.session_id) is not session:
            return False

        if replay_ok and (not client_was_connected or client_id in self._clients):
            session._client_id = client_id
            if hasattr(session, "_close_when_idle"):
                session._close_when_idle = False
            if hasattr(session, "_resume_deadline"):
                session._resume_deadline = None
            return True
        if (
            session._client_id is None
            and getattr(session, "_pending_client_id", None) is None
        ):
            self._detach_or_close_session(session, defer_if_executing=True)
        return False

    async def _flush_active_turn_tail(
        self,
        client_id: str,
        session: "GatewaySession",
        last_replayed_cursor: Optional[int],
        *,
        client_was_connected: bool = False,
        include_seq: bool = False,
    ) -> bool:
        """Flush events recorded during a reconnect handshake before commit.

        Validates cursor continuity before sending each batch; if the session's
        bounded event buffer rolled over while the handshake was suspended
        (creating a gap after ``last_replayed_cursor``), sends an authoritative
        ``snapshot`` frame and re-anchors to ``snapshot["event_cursor"]``
        instead of silently skipping missing cursors.
        """
        cursor = last_replayed_cursor
        while True:
            tail_events = session.get_events_since(cursor)
            head_cursor = getattr(session, "_event_cursor", cursor)
            if self._has_replay_gap(cursor, tail_events, head_cursor):
                snapshot = session.get_snapshot()
                snap_cursor = snapshot.get("event_cursor", head_cursor)
                cursor = (
                    max(snap_cursor, head_cursor)
                    if isinstance(snap_cursor, int) and isinstance(head_cursor, int)
                    else head_cursor
                )
                await self._send_to_client(client_id, {
                    "type": "snapshot",
                    "state": snapshot,
                })
                if client_was_connected and client_id not in self._clients:
                    return False
                continue
            if not tail_events:
                return True
            for event in tail_events:
                frame: Dict[str, Any] = {
                    "type": "replay",
                    "event": event.to_dict(),
                }
                if include_seq:
                    frame["seq"] = event.data.get("cursor", 0)
                await self._send_to_client(client_id, frame)
                if client_was_connected and client_id not in self._clients:
                    return False
                replay_cursor = event.data.get("cursor")
                if isinstance(replay_cursor, int):
                    cursor = replay_cursor

    async def _send_to_client(self, client_id: str, data: Dict[str, Any]) -> bool:
        """Send or enqueue a frame, returning whether the transport accepted it."""
        try:
            self._record_session_event(client_id, data)
        except Exception as e:
            logger.error(f"Error recording session event for {client_id}: {e}")
        outcome = self._offer_or_coro(client_id, data)
        if isinstance(outcome, bool):
            return outcome
        try:
            return bool(await outcome)
        except Exception as e:
            logger.error(f"Error sending to client {client_id}: {e}")
            return False

    @property
    def request_channel(self) -> "_GatewayRequestChannel":
        """Return the server→client interactive request channel (Issue #5351).

        Lazily bound. A blocked HITL turn uses it to deliver an approval /
        choice / input request to the connected gateway client and await the
        correlated reply; still-open requests are replayed on reconnect.
        """
        if self._request_channel is None:
            self._request_channel = _GatewayRequestChannel(self)
        return self._request_channel

    # A class default, so a gateway built without ``__init__`` can close sessions.
    _portals: Optional[Any] = None

    @property
    def portals(self) -> Any:
        """Private links to local web services (``PortalRegistry``), made on first use."""
        if self._portals is None:
            from .portals import PortalRegistry

            self._portals = PortalRegistry(self._bound_port)
        return self._portals

    def _bound_port(self) -> int:
        """The port served now. With port 0 the system chose it at bind time."""
        if not self._port:
            for server in getattr(self._server, "servers", None) or ():
                for sock in server.sockets:
                    return sock.getsockname()[1]
        return self._port

    def _session_client_id(self, session_id: str) -> Optional[str]:
        """Return the client_id currently bound to ``session_id`` (if any)."""
        session = self._sessions.get(session_id)
        client_id = getattr(session, "_client_id", None) or getattr(
            session, "client_id", None
        )
        if client_id and client_id in self._clients:
            return client_id
        for cid, sid in self._client_sessions.items():
            if sid == session_id and cid in self._clients:
                return cid
        return None

    async def _replay_open_requests(self, client_id: str, session_id: str) -> None:
        """Re-issue every still-open interactive request for ``session_id``.

        Called from the ``hello``/``join`` resume paths so a reconnecting client
        recovers any in-flight approval / choice / input prompt. Answered
        requests are already removed from the open set, so only unanswered ones
        are replayed (Issue #5351).
        """
        open_for_session = self._open_requests.get(session_id)
        if not open_for_session:
            return
        for req in list(open_for_session.values()):
            await self._send_to_client(client_id, {
                "type": "server_request",
                "request": req.as_dict(),
            })

    def _find_open_request(self, request_id: str) -> Optional[Any]:
        """Return the still-open request for ``request_id`` across sessions.

        Used by the ``server_reply`` handler to validate session ownership,
        scope, and value against the request's own session/kind before it
        resolves the waiting turn (Issue #5351).
        """
        for open_for_session in self._open_requests.values():
            req = open_for_session.get(request_id)
            if req is not None:
                return req
        return None

    @staticmethod
    def _server_reply_value_ok(req: Any, value: str) -> bool:
        """Validate a ``server_reply`` value against the request contract.

        * ``approval`` → ``"allow"`` or ``"deny"``.
        * ``choice`` → one of the offered ``options`` (any value if none given).
        * ``input`` / ``secret`` → any string. A ``secret`` value is handed
          only to the waiting caller — never logged, echoed, or journalled
          (Issue #6223).
        """
        kind = getattr(req, "kind", "input")
        if kind == "approval":
            return value in ("allow", "deny")
        if kind == "choice":
            options = getattr(req, "options", None)
            if options:
                return value in options
            return True
        return True

    def _resolve_server_reply(self, request_id: str, value: str) -> bool:
        """Correlate a client ``server_reply`` back to its waiting request.

        Returns ``True`` when a pending waiter was resolved. Building the typed
        :class:`GatewayServerReply` is best-effort — a core too old to expose it
        still resolves the Future with a minimal object carrying the same
        fields.
        """
        future = self._request_waiters.get(request_id)
        if future is None or future.done():
            return False
        if GatewayServerReply is not None:
            reply: Any = GatewayServerReply(request_id=request_id, value=value)
        else:  # pragma: no cover - core predates the reply shape
            reply = type("_Reply", (), {"request_id": request_id, "value": value})()
        future.set_result(reply)
        return True

    def register_agent(
        self,
        agent: "Agent",
        agent_id: Optional[str] = None,
        *,
        overwrite: bool = True,
    ) -> str:
        """Register an agent with the gateway.
        
        Args:
            agent: The agent instance to register
            agent_id: Optional custom ID (auto-generated if not provided)
            overwrite: If False, raises ValueError on duplicate ID (default: True for backward compat)
            
        Returns:
            The agent ID used for registration
            
        Raises:
            ValueError: If overwrite=False and agent_id already exists
        """
        aid = agent_id or getattr(agent, "agent_id", None) or str(uuid.uuid4())
        
        # B10: Handle duplicate registration
        if aid in self._agents:
            if not overwrite:
                raise ValueError(
                    f"Agent '{aid}' already registered. Use overwrite=True to replace."
                )
            logger.warning(f"Overwriting existing agent: {aid}")
        
        self._agents[aid] = agent
        logger.info(f"Agent registered: {aid}")
        return aid
    
    def unregister_agent(self, agent_id: str) -> bool:
        """Unregister an agent from the gateway."""
        if agent_id in self._agents:
            del self._agents[agent_id]
            logger.info(f"Agent unregistered: {agent_id}")
            return True
        return False
    
    def get_agent(self, agent_id: str) -> Optional["Agent"]:
        """Get a registered agent by ID."""
        return self._agents.get(agent_id)
    
    def list_agents(self) -> List[str]:
        """List all registered agent IDs."""
        return list(self._agents.keys())
    
    # ── Client Management (Public API) ────────────────────────────────
    
    def _client_rate_key(self, client_id: Optional[str]) -> str:
        """Stable per-user budget key for a WebSocket turn (#6215).

        Session ids are client-chosen, so charge the peer address instead.
        With no known peer, callers share one ``ip:unknown`` budget rather
        than falling back to the client-chosen session id.
        """
        ws = self._clients.get(client_id) if client_id else None
        peer = getattr(ws, "client", None)
        host = getattr(peer, "host", None)
        return f"ip:{host}" if host else "ip:unknown"

    def add_client(self, client_id: str, websocket: Any) -> None:
        """Register a client WebSocket connection.
        
        Args:
            client_id: Unique client identifier
            websocket: WebSocket connection object
        """
        self._clients[client_id] = websocket
        self._register_client_conn(client_id, websocket)
        logger.debug(f"Client added: {client_id}")
    
    def remove_client(self, client_id: str) -> bool:
        """Unregister a client connection.
        
        Args:
            client_id: The client ID to remove
            
        Returns:
            True if client was found and removed, False otherwise
        """
        removed = self._clients.pop(client_id, None) is not None
        self._client_last_seen.pop(client_id, None)
        conn = self._client_conns.pop(client_id, None)
        if conn is not None:
            # Best-effort async teardown of the drain task; schedule it on the
            # running loop when one is available, otherwise drop the reference.
            try:
                asyncio.ensure_future(conn.close())
            except RuntimeError:
                pass
        if removed:
            logger.debug(f"Client removed: {client_id}")
        return removed
    
    def get_client(self, client_id: str) -> Optional[Any]:
        """Get a client WebSocket by ID.
        
        Args:
            client_id: The client ID to look up
            
        Returns:
            The WebSocket connection or None if not found
        """
        return self._clients.get(client_id)
    
    def list_clients(self) -> List[str]:
        """List all connected client IDs.
        
        Returns:
            List of client IDs
        """
        return list(self._clients.keys())
    
    # ── Channel Bot Management (Public API - B7) ─────────────────────────
    
    def list_channel_bots(self) -> List[str]:
        """List all registered channel bot names.
        
        Returns:
            List of channel bot names (e.g., ['discord', 'telegram'])
        """
        return list(self._channel_bots.keys())
    
    def get_channel_bot(self, name: str) -> Optional[Any]:
        """Get a channel bot by name.
        
        Args:
            name: The channel bot name (e.g., 'discord', 'telegram')
            
        Returns:
            The bot instance or None if not found
        """
        return self._channel_bots.get(name)

    def _resolve_channel_bot(self, name: str) -> Optional[Any]:
        """Resolve a channel bot (supporting ``platform/account``, channel name,
        and single-account platform fallback via :class:`_ChannelBotOS`, #7863).
        """
        return _ChannelBotOS(self._channel_bots).get_bot(name)

    def has_channel_bot(self, name: str) -> bool:
        """Check if a channel bot is registered.
        
        Args:
            name: The channel bot name
            
        Returns:
            True if the bot exists, False otherwise
        """
        return name in self._channel_bots

    # ── Inbound trigger hooks (Public API - Issue #2281) ─────────────────

    def register_hook(
        self,
        hook: "Any" = None,
        *,
        path: Optional[str] = None,
        agent: Optional[str] = None,
        action: str = "agent",
        auth: Optional[str] = None,
        session_key: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        deliver_to: Optional[str] = None,
        message_template: Optional[str] = None,
        message: Optional[str] = None,
        enabled: bool = True,
    ) -> str:
        """Register an inbound trigger that exposes ``POST /hooks/<path>``.

        On a request, the gateway authenticates, deduplicates by an idempotency
        key derived from the payload, resolves a session from a templated
        ``session_key``, runs the configured agent on a templated ``message``
        (or, with ``action="wake"``, nudges an existing session), then delivers
        the reply through the delivery router to ``deliver_to``.

        ``action="wake"`` only records activity on the session. It never runs
        the model, and the response reports in ``found`` whether the gateway
        has an active session with that id.

        Args:
            hook: An existing ``HookConfig`` or a dict; mutually exclusive with
                the keyword form.
            path: URL segment, e.g. ``"gmail"`` -> ``POST /hooks/gmail``.
            agent: Agent id to run (defaults to the first registered agent).
            action: ``"agent"`` runs a turn, ``"wake"`` nudges a session.
            auth: Bearer token required on the request (defaults to the
                gateway ``auth_token``).
            session_key: Template for the session id.
            idempotency_key: Template for the dedup key.
            deliver_to: ``channel:target`` to deliver the reply to.
            message_template / message: Template for the agent message.
            enabled: Whether the hook is active.

        Returns:
            The registered hook path.
        """
        from praisonaiagents.gateway import HookConfig

        if hook is not None:
            if isinstance(hook, dict):
                cfg = HookConfig.from_dict(hook)
            else:
                cfg = hook  # assume HookConfig-like
        else:
            cfg = HookConfig(
                path=path or "",
                agent=agent,
                action=action,
                auth=auth,
                session_key=session_key,
                idempotency_key=idempotency_key,
                deliver_to=deliver_to,
                message=message_template if message_template is not None else message,
                enabled=enabled,
            )

        self._hooks[cfg.path] = cfg
        logger.info("Inbound hook registered: POST /hooks/%s", cfg.path)
        return cfg.path

    def unregister_hook(self, path: str) -> bool:
        """Remove a registered hook by path."""
        key = (path or "").strip().strip("/")
        if key in self._hooks:
            del self._hooks[key]
            logger.info("Inbound hook unregistered: %s", key)
            return True
        return False

    def list_hooks(self) -> List[str]:
        """List registered hook paths."""
        return list(self._hooks.keys())

    def get_hook(self, path: str) -> Optional[Any]:
        """Get a registered hook config by path."""
        return self._hooks.get((path or "").strip().strip("/"))

    def _register_hooks_from_config(self, hooks_cfg: Any) -> None:
        """Register inbound trigger hooks from a parsed YAML ``hooks:`` list.

        Accepts either a list of dicts or a list of ``HookConfig`` objects.
        Invalid entries are skipped with a warning rather than aborting startup.
        """
        for entry in hooks_cfg or []:
            try:
                self.register_hook(entry)
            except (ValueError, TypeError) as e:
                logger.warning("Skipping invalid hook config %s: %s", entry, e)

    def _apply_hooks_from_config(self, cfg: Dict[str, Any]) -> None:
        """Rebuild the hook registry from a parsed gateway config.

        Clears any previously registered hooks before re-registering so that a
        config reload picks up removed hooks and rotated secrets without a full
        process restart. Hooks may live at the top level (``hooks:``) or nested
        under ``gateway:`` for grouping.
        """
        hooks_cfg = cfg.get("hooks")
        if hooks_cfg is None:
            hooks_cfg = cfg.get("gateway", {}).get("hooks")

        # Capture the inbound dedup backend (#4208). ``hooks`` is normally a list
        # of hook entries, so the ``idempotency`` knob lives as a sibling
        # (``hooks_idempotency``/``idempotency``); a mapping-shaped ``hooks:``
        # block may instead nest it under ``hooks.idempotency``. Support both,
        # then invalidate any store already built under the old backend so a
        # hot-reload that flips ``memory``↔``sqlite`` takes effect.
        idem_cfg: Any = None
        if isinstance(hooks_cfg, dict):
            idem_cfg = hooks_cfg.get("idempotency")
            entries = hooks_cfg.get("hooks", [])
        else:
            entries = hooks_cfg
        if idem_cfg is None:
            idem_cfg = cfg.get("hooks_idempotency") or cfg.get("idempotency")
            if idem_cfg is None:
                idem_cfg = cfg.get("gateway", {}).get("hooks_idempotency")
        backend: Optional[str] = None
        if isinstance(idem_cfg, dict):
            backend = idem_cfg.get("store_backend")
        elif isinstance(idem_cfg, str):
            backend = idem_cfg
        if backend is not None:
            backend = str(backend)
        if backend != self._hook_idempotency_backend:
            self._hook_idempotency_backend = backend
            self._hook_idem = None  # rebuild lazily under the new backend
            self._hook_receipts = OrderedDict()  # A running request still updates the old one.
            self._hook_idem_generation = object()
            self._hook_fallback = None
            if getattr(self, "_is_running", False) and self._sqlite_hooks():
                self._get_hook_coalescer().start_recovery(self)

        self._hooks.clear()
        self._apply_outbound_hooks_from_config(cfg)
        if entries and os.environ.get(
            "PRAISONAI_NO_PLUGINS", ""
        ).strip().lower() in ("true", "1", "yes"):
            # Safe mode (--pure / --no-plugins / --safe-mode; #5747): serve the
            # core agent + channels only so a fault can be attributed to the
            # gateway core vs. an extension in one restart.
            logger.warning(
                "SAFE MODE: %d inbound hook(s) disabled; external plugins "
                "skipped (PRAISONAI_NO_PLUGINS)",
                len(entries),
            )
            return
        if entries:
            self._register_hooks_from_config(entries)

    def _apply_outbound_hooks_from_config(self, cfg: Dict[str, Any]) -> None:
        """(Re)register ``gateway.hooks_outbound`` lifecycle sinks (#6140).

        Each entry ``{command, events, timeout}`` becomes a core ``CommandHook``
        on the default hook registry — the one agents fire lifecycle events
        (``session_end``, ``message_undelivered``, ``job_completed``,
        ``gateway_stop``, ...) on — so the command receives the event JSON on
        stdin with ``PRAISON_EVENT`` set. Invalid entries are skipped with a
        warning; safe mode registers none.
        """
        from praisonaiagents.hooks import get_default_registry
        from praisonaiagents.hooks.types import HookEvent

        registry = get_default_registry()
        for hook_id in getattr(self, "_outbound_hook_ids", []):
            registry.unregister(hook_id)
        self._outbound_hook_ids = []

        entries = (cfg.get("gateway") or {}).get("hooks_outbound") or []
        if entries and os.environ.get(
            "PRAISONAI_NO_PLUGINS", ""
        ).strip().lower() in ("true", "1", "yes"):
            logger.warning(
                "SAFE MODE: %d outbound hook(s) disabled (PRAISONAI_NO_PLUGINS)",
                len(entries),
            )
            return
        for entry in entries:
            try:
                command = str(entry["command"]).strip()
                events = [HookEvent(e) for e in entry["events"]]
                if not command or not events:
                    raise ValueError("'command' and 'events' are required")
                timeout = float(entry.get("timeout", 30.0))
            except (KeyError, ValueError, TypeError) as e:
                logger.warning("Skipping invalid outbound hook %s: %s", entry, e)
                continue
            for event in events:
                self._outbound_hook_ids.append(registry.register_command(
                    event, command, name=f"outbound:{event.value}", timeout=timeout,
                ))

    def _outbound_hook_runner(self) -> Optional[Any]:
        """HookRunner over the default registry when outbound hooks exist (#6140)."""
        if not getattr(self, "_outbound_hook_ids", None):
            return None
        from praisonaiagents.hooks import HookRunner, get_default_registry

        return HookRunner(registry=get_default_registry())

    async def _stop_outbound_hooks(self) -> None:
        """Fire ``gateway_stop`` on outbound hooks, then unregister them (#6140)."""
        runner = self._outbound_hook_runner()
        if runner is None:
            return
        try:
            from praisonaiagents.hooks.events import GatewayStopInput
            from praisonaiagents.hooks.types import HookEvent

            platforms = list(getattr(self, "_channel_bots", {}) or {})
            fire = runner.execute(HookEvent.GATEWAY_STOP, GatewayStopInput(
                session_id="", cwd=os.getcwd(), event_name=HookEvent.GATEWAY_STOP,
                timestamp=str(time.time()), agent_name="gateway",
                platforms=platforms, bot_count=len(platforms), reason="stop",
            ))
            # Bound by the remaining shutdown deadline (leaving 1s for the rest
            # of teardown) so a slow hook never trips the watchdog self-exit.
            deadline_at = getattr(self, "_shutdown_deadline_at", None)
            if deadline_at is None:
                await fire
            else:
                await asyncio.wait_for(
                    fire, max(0.0, deadline_at - time.monotonic() - 1.0),
                )
        except asyncio.TimeoutError:
            logger.warning("GATEWAY_STOP outbound hook cut short by shutdown deadline")
        except Exception:
            logger.debug("GATEWAY_STOP outbound hook failed", exc_info=True)
        finally:
            from praisonaiagents.hooks import get_default_registry

            registry = get_default_registry()
            for hook_id in self._outbound_hook_ids:
                registry.unregister(hook_id)
            self._outbound_hook_ids = []

    def _sqlite_hooks(self) -> bool:
        backend = self._hook_idempotency_backend
        return backend is None or backend.lower() == "sqlite"

    @staticmethod
    def _hook_db_path():
        from ..bots._idempotency import hook_db_path

        return hook_db_path()

    def _has_hook_history(self) -> bool:
        try:
            return self._hook_db_path().stat().st_size > 0
        except FileNotFoundError:
            return False
        except OSError:
            # Unknown is not empty. Let recovery retry without preventing serve().
            return True

    def _hook_fallback_hit(self, key: str) -> bool:
        """Honor HTTP and WebSocket IDs from an outage until their normal expiry."""
        fallback = self._hook_fallback
        if fallback is None:
            return False
        if not fallback.reserve(key):
            return True
        fallback.release(key)
        return False

    async def _websocket_request_store(self) -> Any:
        """A reload before reservation can safely restart store selection."""
        while self._hook_idem is None and self._sqlite_hooks():
            generation = self._hook_idem_generation
            try:
                return await self._sqlite_hook_store()
            except sqlite3.OperationalError:
                if generation is self._hook_idem_generation:
                    raise
        return self._get_hook_idem_store()

    async def _sqlite_hook_store(self) -> Any:
        """Build off-loop; publish only while the same backend is selected."""
        from ..bots._idempotency import (
            SqliteIdempotencyStore,
            _publish_sqlite_health,
            _sqlite_candidate,
        )

        if isinstance(self._hook_idem, SqliteIdempotencyStore):
            return self._hook_idem
        generation = self._hook_idem_generation
        candidate = await asyncio.to_thread(
            _sqlite_candidate, self._hook_db_path(), self._hook_idempotency_max, self._hook_idempotency_ttl,
        )
        if generation is not self._hook_idem_generation:
            raise sqlite3.OperationalError("hook backend changed")
        if self._hook_idem is not None:
            if (isinstance(self._hook_idem, SqliteIdempotencyStore)
                    or not isinstance(candidate, SqliteIdempotencyStore)):
                return self._hook_idem
            self._hook_fallback = self._hook_idem
        self._hook_idem = candidate
        _publish_sqlite_health(candidate)
        return self._hook_idem

    def _get_hook_idem_store(self) -> Any:
        """Build (once) and return the inbound idempotency store (#4208).

        Backend is selected by ``hooks.idempotency.store_backend`` on the gateway
        config (``"sqlite"`` default, ``"memory"`` for ephemeral runs). The
        durable SQLite store reuses the gateway's state dir, exactly as the
        ingress journal and outbound queue do. Falls back to the in-memory
        default on any build failure so inbound delivery keeps working.
        """
        if self._hook_idem is None:
            self._hook_idem = self._build_hook_idem_store(self._hook_idempotency_backend)
        return self._hook_idem

    def _build_hook_idem_store(self, backend: str | None) -> Any:
        # Backend is captured from the parsed ``hooks.idempotency`` config in
        # ``_apply_hooks_from_config`` (``GatewayConfig`` carries no field for
        # it). Durable by default (Issue #4339): when no config selected a
        # backend, ``None`` lets ``build_idempotency_store`` pick the durable
        # SQLite store so an out-of-box gateway survives a restart rather than
        # silently re-processing a redelivered webhook. ``"memory"`` stays an
        # explicit opt-in for ephemeral runs.
        try:
            from praisonai_bot.bots import build_idempotency_store

            # Reuse the gateway's push ``RedisConfig`` (as ``build_turn_lock``
            # does) so ``store_backend='redis'`` gets cluster-wide exactly-once
            # admission (#5154). Non-redis backends ignore it.
            push = getattr(getattr(self, "config", None), "push", None)
            redis_config = getattr(push, "redis", None)
            return build_idempotency_store(
                backend,
                path=self._hook_db_path(),
                max_size=self._hook_idempotency_max,
                ttl_seconds=self._hook_idempotency_ttl,
                redis_config=redis_config,
            )
        except Exception as e:  # pragma: no cover - defensive
            from praisonaiagents.gateway import InMemoryIdempotencyStore

            logger.debug(
                "build_idempotency_store unavailable, using in-memory dedup: %s", e
            )
            return InMemoryIdempotencyStore(
                max_entries=self._hook_idempotency_max,
                ttl_seconds=self._hook_idempotency_ttl,
            )

    def _duplicate_request_reply(
        self, session: GatewaySession, client_id: str, request_id: str, fingerprint: str,
    ) -> Dict[str, Any]:
        """Resolve a duplicate from the existing session replay buffer."""
        reply = {
            "type": "response",
            "status": "duplicate",
            "session_id": session.session_id,
            "request_id": request_id,
        }
        receipt = session._request_receipts.get(request_id)
        if receipt is None:
            return reply
        can_read = self._client_has_scope(client_id, OperatorScope.READ)
        principal = self._client_principals.get(client_id)
        owns_request = principal is not None and principal == receipt.principal
        if not (can_read or owns_request):
            return reply
        if receipt.fingerprint != fingerprint:
            reply.update(status="error", reason="request-conflict")
            return reply
        if not can_read or receipt.cursor is None:
            return reply
        for event in session.get_events_since(receipt.cursor - 1):
            if (
                event.type == "response"
                and event.data.get("status") == "final"
                and event.data.get("request_id") == request_id
                and event.data.get("cursor") == receipt.cursor
            ):
                frame = {**event.data, "replayed": True}
                frame.pop("cursor", None)
                frame.pop("seq", None)
                return frame
        return reply

    def _get_hook_coalescer(self) -> Any:
        if self._hook_coalescer is None:
            from .hook_coalescer import HookCoalescer

            async def _dispatch(hook: Any, payload: Dict[str, Any], count: int) -> None:
                result = await self._run_hook(hook, payload, coalesced=count)
                if not result.get("ok", False):
                    logger.error(
                        "Coalesced hook '%s' run failed: %s",
                        hook.path, result.get("error"),
                    )

            self._hook_coalescer = HookCoalescer(_dispatch)
        return self._hook_coalescer

    @staticmethod
    def _prepare_hook(hook: Any, payload: dict) -> tuple[str, str]:
        message = ""
        if getattr(hook, "deliver_only", False):
            message = hook.resolve_message(payload, fence=False)
        elif hook.action != "wake":
            message = hook.resolve_message(payload)
        return hook.resolve_session_key(payload), message or ""

    async def _run_hook(
        self, hook: Any, payload: Dict[str, Any], *, coalesced: int = 1, route_current=None,
    ) -> Dict[str, Any]:
        """Execute a hook: resolve session, run agent (or wake), deliver.

        ``coalesced`` is the number of deliveries a coalesced run absorbed
        (#5867); when > 1 the agent message notes that only the latest is shown.

        Returns a JSON-serializable result dict describing what happened.
        """
        session, message = self._prepare_hook(hook, payload)
        return await self._run_prepared_hook(hook, session, message, coalesced, route_current=route_current)

    async def _run_prepared_hook(
        self, hook: Any, session_key: str, message: str, coalesced: int, *,
        policy: str | None = None, route_current=None, before_effect=None,
    ) -> dict[str, Any]:
        # deliver_only (#3165): the rendered message *is* the delivered content
        # — route it straight through ``deliver_to`` with no LLM turn, for
        # zero-cost, sub-second notification forwarding. Independent of
        # ``action`` so it composes with either.
        if getattr(hook, "deliver_only", False):
            # No agent consumes this turn — the rendered message is delivered
            # verbatim to the channel. Skip the untrusted-request fence so the
            # recipient never sees literal ``<external_request_payload>`` markup.
            if not hook.deliver_to:
                return {
                    "ok": False,
                    "error": "deliver_only hook requires 'deliver_to'",
                    "session": session_key,
                }
            # An empty rendered message is a no-op: never hand ""  to the
            # delivery backend (channels that reject it would 500 → retry loop;
            # channels that accept it would record a contentless delivery).
            if not message.strip():
                return {
                    "ok": True,
                    "action": "deliver",
                    "session": session_key,
                    "delivered": False,
                    "skipped": "empty message",
                }
            delivered = await self._deliver_hook_reply(hook.deliver_to, message)
            if not delivered:
                return {
                    "ok": False,
                    "error": "hook delivery failed",
                    "action": "deliver",
                    "session": session_key,
                    "delivered": False,
                }
            return {
                "ok": True,
                "action": "deliver",
                "session": session_key,
                "delivered": True,
            }

        # action == "wake": just nudge an existing session, no new turn.
        if hook.action == "wake":
            session = self._sessions.get(session_key)
            if session is not None:
                session._last_activity = time.time()
            found = session is not None and session.is_active
            return {"ok": True, "action": "wake", "session": session_key, "found": found}

        # action == "agent": resolve agent, run a turn on the templated message.
        agent_id = hook.agent
        if agent_id:
            # An explicitly configured agent that is not registered is an error,
            # not a reason to silently run an unrelated agent.
            agent = self._agents.get(agent_id)
            if agent is None:
                return {
                    "ok": False,
                    "error": f"agent '{agent_id}' not available",
                    "session": session_key,
                }
        else:
            # No agent configured: fall back to the first registered agent.
            agent = next(iter(self._agents.values()), None)
            agent_id = next(iter(self._agents.keys()), None) if self._agents else None

        if agent is None:
            return {"ok": False, "error": "no agent available", "session": session_key}

        if coalesced > 1:
            message = (
                f"[{coalesced} events coalesced; only the latest is shown]\n\n"
                f"{message}"
            )

        import json
        from copy import deepcopy

        cache_key = (hook.path, agent_id, session_key)
        # A receipt keeps the configured label. The actual history key also
        # identifies its hook route and registered agent.
        execution_session = "hook:" + json.dumps(cache_key, separators=(",", ":"))

        def _entry_accepts_session_id(target: Any) -> bool:
            for name in ("arun", "achat", "chat"):
                fn = getattr(target, name, None)
                if fn is None or (name != "chat" and not asyncio.iscoroutinefunction(fn)):
                    continue
                try:
                    param = inspect.signature(fn).parameters.get("session_id")
                except (TypeError, ValueError):
                    return False
                return param is not None and param.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
            return False

        def _resolve_hook_agent() -> tuple[Any, Optional[str]]:
            if _entry_accepts_session_id(agent):
                return agent, execution_session
            clone_fn = getattr(agent, "clone_for_channel", None)
            if not callable(clone_fn):
                if hook.session_key:
                    raise _HookSessionBindingError("agent does not support explicit hook session binding")
                return agent, None

            cache = getattr(self, "_hook_session_agents", None)
            if cache is None:
                cache = OrderedDict()
                self._hook_session_agents = cache
            cached = cache.get(cache_key)
            if cached is not None and cached[0] is agent:
                cache.move_to_end(cache_key)
                return cached[1], None

            try:
                clone_bound = getattr(agent, "_clone_for_bound_channel", None)
                if callable(clone_bound):
                    cloned = clone_bound(execution_session, session_store_factory=self._get_hook_transcript_store)
                else:
                    cloned = clone_fn()
                if cloned is agent or not hasattr(cloned, "_session_id"):
                    raise TypeError("agent cannot be cloned for a hook session")
                if not callable(clone_bound):
                    if getattr(cloned, "_history_enabled", False) or getattr(cloned, "auto_save", None):
                        raise TypeError("agent history cannot be bound to the hook session")
                    cloned._session_id = execution_session
                backend = getattr(agent, "llm_instance", None)
                if backend is not None:
                    # Keep endpoint and provider settings while preventing a
                    # session clone from replacing the original history callback.
                    configured = deepcopy(backend, {id(agent): cloned})
                    if configured is backend:
                        raise TypeError("agent backend cannot be cloned")
                    cloned.llm_instance = configured
            except Exception as exc:
                if hook.session_key:
                    raise _HookSessionBindingError(
                        "configured agent could not be bound to the hook session"
                    ) from exc
                logger.debug("Could not bind default hook session to a clone (%s)", type(exc).__name__)
                return agent, None

            cache[cache_key] = (agent, cloned)
            cache.move_to_end(cache_key)
            maximum = getattr(self, "_hook_session_agents_max", 256)
            while len(cache) > maximum:
                cache.popitem(last=False)
            return cloned, None

        async def _invoke_hook_turn(controller=None) -> tuple[Any, bool]:
            if getattr(self, "_draining", False) or _route_changed():
                raise _HookRouteChanged()
            target, bound_id = _resolve_hook_agent()
            dispatch = self._dispatch_agent_turn
            try:
                params = inspect.signature(dispatch).parameters
            except (TypeError, ValueError):
                params = {}
            variadic = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            kwargs = {}
            if bound_id is not None and ("session_id" in params or variadic):
                kwargs["session_id"] = bound_id
            bound = "session_id" in kwargs or target is not agent
            if bound_id is not None and not bound and hook.session_key:
                raise _HookSessionBindingError("dispatcher does not support explicit hook session binding")
            if controller is not None and ("settle_sync" in params or variadic):
                kwargs["settle_sync"] = True
            if controller is not None and ("interrupt" in params or variadic):
                kwargs["interrupt"] = controller
            if before_effect is not None and not await before_effect():
                raise _HookRouteChanged()
            if getattr(self, "_draining", False) or _route_changed():
                raise _HookRouteChanged()
            return await dispatch(target, message, **kwargs), bound

        def _route_changed() -> bool:
            if self._agents.get(agent_id) is not agent:
                return True
            if route_current is not None:
                return not route_current()
            if policy is not None:
                from .hook_coalescer import _policy

                current = self.get_hook(hook.path)
                return (
                    current is None or not current.enabled or _policy(self, current) != policy
                )
            return False

        supports_session = (
            _entry_accepts_session_id(agent) or callable(getattr(agent, "clone_for_channel", None))
        )

        async def execute():
            if getattr(self, "_draining", False):
                raise _HookRouteChanged()
            if supports_session:
                return await self._queue_hook_turn(
                    execution_session, agent_id, _invoke_hook_turn, durable=policy is not None
                )
            return await _invoke_hook_turn()

        from ..bots._admission import AdmissionRejected

        try:
            gate = getattr(self, "_admission_gate", None)
            if policy is None and gate is not None and getattr(gate, "enabled", False):
                # Admission policy is shared with the durable coalescer.
                # The private execution session remains separately scoped.
                async with gate.admit(session_id=session_key):
                    reply, bound = await execute()
            else:
                reply, bound = await execute()
        except _HookRouteChanged:
            return {"ok": False, "configuration_changed": True}
        except AdmissionRejected as rej:
            if policy is not None:
                raise  # Durable work already passed admission before invocation.
            return {
                "ok": False,
                "error": rej.message,
                "action": "agent",
                "agent": agent_id,
                "session": session_key,
                "rejected": True,
            }
        except (_HookTurnInterrupted, InterruptedError) as exc:
            # A limit or a cancel ended the turn and its tools may have run: a sender's retry must not repeat them.
            return {"ok": False, "error": str(exc), "session": session_key, "state": "uncertain"}
        except _HookSessionBindingError as exc:
            return {"ok": False, "error": str(exc), "session": session_key}
        except Exception as e:
            if policy is not None:
                raise  # Don't log a possible payload or infer that no effect occurred.
            from ..bots._turn_outcome import may_repeat

            logger.error("Hook '%s' agent run failed: %s", hook.path, e, exc_info=True)
            return {
                "ok": False, "error": _turn_error_payload(e)["message"], "session": session_key,
                **({} if may_repeat(e) else {"state": "uncertain"}),
            }

        reply_text = "" if reply is None else str(reply)

        delivered = None
        if hook.deliver_to and reply_text:
            if policy is not None:
                from .hook_coalescer import _policy

                current = self.get_hook(hook.path)
                if not current or not current.enabled or _policy(self, current) != policy:
                    return {"ok": False, "delivered": False}
            delivered = await self._deliver_hook_reply(hook.deliver_to, reply_text)
            if not delivered:
                # Configured delivery failed: surface as a failure so the key is
                # not recorded and the sender can retry.
                return {
                    "ok": False,
                    "error": "hook reply delivery failed",
                    "action": "agent",
                    "agent": agent_id,
                    "session": session_key,
                    "delivered": False,
                }

        return {
            "ok": True,
            "action": "agent",
            "agent": agent_id,
            "session": session_key,
            "delivered": delivered,
            **({"execution_session": execution_session} if bound else {}),
        }

    @property
    def delivery_router(self) -> Optional[Any]:
        """Resilient outbound router for the gateway's scheduled/hook path.

        Issue #2624: previously ``_deliver_scheduled_result`` and
        ``_deliver_hook_reply`` called ``bot.send_message()`` directly, so the
        gateway's unattended-automation path had weaker guarantees than the
        interactive BotOS path — a re-fired job could double-post, a burst
        could trip 429s unthrottled, and a permanently-gone chat was retried
        forever. Routing both paths through the existing
        :class:`~praisonai.bots.delivery.DeliveryRouter` gives them the same
        token-bucket rate limiting, LRU idempotency dedup, and self-healing
        dead-target suppression.

        Built on first use: by the first channel with a session, whose turns send
        through it (#8562), or by a scheduled/hook delivery. It always reflects
        the current ``_channel_bots``.
        Returns ``None`` (callers fall back to a bare send) only if the router
        cannot be imported, preserving delivery even without the bots package.
        """
        if self._delivery_router is not None:
            return self._delivery_router
        try:
            from praisonai_bot.bots.delivery import DeliveryRouter
            from praisonai_bot.bots import DeadTargetRegistry
        except Exception as e:  # pragma: no cover - defensive import guard
            logger.debug(
                "DeliveryRouter unavailable for gateway delivery: %s", e,
            )
            return None
        try:
            # Issue #3139: back the dead-target registry with the canonical
            # SQLite ``dead_targets`` table (shared ``DeliveryControlStore``)
            # instead of the node-local ``dead_targets.json`` sidecar, so the
            # single source of truth is the same crash-safe, cross-worker store
            # the outbox/DLQ/rate-limiter already use. Falls back to the JSON
            # default only if the SQLite store cannot be constructed.
            dead_store = None
            try:
                from praisonai_bot._paths import resolve_home_path
                from praisonai_bot.bots._delivery_control_store import (
                    DeliveryControlStore,
                )

                dead_store = DeliveryControlStore(
                    resolve_home_path(
                        "state", "delivery_control.sqlite", migrate_legacy=True
                    )
                )
            except Exception as e:  # pragma: no cover - defensive
                logger.debug(
                    "DeliveryControlStore unavailable, using JSON dead-target "
                    "sidecar: %s",
                    e,
                )
            self._dead_targets = DeadTargetRegistry(store=dead_store)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("DeadTargetRegistry unavailable: %s", e)
            self._dead_targets = None
        botos = _ChannelBotOS(self._channel_bots, self._outbound_hook_runner)
        # Close-the-loop on permanent delivery failure (issue #3297): opt-in via
        # ``gateway.notify_on_undelivered``. Default OFF so behaviour is
        # unchanged; when enabled, a permanent failure fires MESSAGE_UNDELIVERED
        # and best-effort sends a short plain-text notice on the same channel.
        notify_on_undelivered = bool(
            getattr(self.config, "notify_on_undelivered", False)
        )
        undelivered_template = getattr(self.config, "undelivered_template", None)
        self._delivery_router = DeliveryRouter(
            botos,
            dead_targets=self._dead_targets,
            notify_on_undelivered=notify_on_undelivered,
            undelivered_template=undelivered_template,
            notifications=getattr(self.config, "notifications", None),
        )
        # The turns of ``gateway.yaml`` channels act only on chats it knows.
        self._delivery_router.attest_actions = True
        return self._delivery_router

    @property
    def scheduled_outbox(self) -> Optional[Any]:
        """Durable outbound ledger for the scheduled/proactive delivery path.

        Issue #3231: dedup on the scheduled path was previously provided only by
        the router's bounded, per-process, in-memory LRU, which is empty after a
        restart — so the one crash window a scheduler must survive (fire,
        deliver, crash before the terminal state is recorded, restart, re-fire)
        re-posts the same message. This wires the *same* durable
        :class:`~praisonai_bot.bots.OutboundQueue` the reply path uses into the
        scheduled path, so its ``UNIQUE`` idempotency key — which survives a
        restart — becomes the source of truth for "already sent".

        Built lazily so the SQLite cost is only paid when a scheduled/proactive
        delivery actually occurs. Returns ``None`` (callers fall back to the
        LRU-only router path) only if the queue cannot be constructed,
        preserving delivery even without the durable store.
        """
        if self._scheduled_outbox is not None:
            return self._scheduled_outbox
        try:
            from praisonai_bot.bots import OutboundQueue
            from praisonai_bot.bots._resilience import BackoffPolicy
            from praisonai_bot.scheduler._handoff import outbox_path

            # Every tick drains this queue for hours. A send that times out may
            # still have arrived, so a failing row is tried ever less often.
            self._scheduled_outbox = OutboundQueue(
                outbox_path(), backoff=BackoffPolicy(max_ms=15 * 60_000),
            )
        except Exception as e:  # pragma: no cover - defensive import/build guard
            logger.debug(
                "OutboundQueue unavailable for scheduled delivery, falling back "
                "to router LRU dedup: %s",
                e,
            )
            return None
        return self._scheduled_outbox

    async def _post_room_voice(self, channel: str, chat_id: str, thread_id: str, text: str):
        """Post one room member's turn through its own channel bot (``rooms.<name>.voices``).

        Same outbound path as a reply plus the scheduled/hook path: the bot's
        message hook (silence tokens, secret scrubbing), the platform's
        message-length split, then the delivery router (rate limits, retries,
        dead-target suppression). Returns a ``VoicePost``: its ``rest`` is the
        text the room's primary reply must still carry, so chunks already
        accepted are never sent twice.
        """
        from praisonai_bot.bots._resilience import _outbox_managed_send
        from praisonai_bot.bots._room import _VOICE_POST_TIMEOUT, VoicePost

        bot = self._resolve_channel_bot(channel)
        if bot is None or getattr(bot, "platform", None) != "telegram":
            logger.warning(
                "Room voice channel '%s' is not a running Telegram bot; using the primary reply",
                channel,
            )
            return VoicePost(rest=text)
        gate = getattr(bot, "afire_message_sending", None) or getattr(bot, "fire_message_sending", None)
        if callable(gate):
            result = gate(chat_id, text)
            result = (await result if inspect.isawaitable(result) else result) or {}
            if result.get("cancel"):
                return VoicePost()
            text = result.get("content", text)
        max_len = getattr(getattr(bot, "config", None), "max_message_length", None)
        chunks = [text]
        if isinstance(max_len, int) and max_len > 0:
            from praisonai_bot.bots._chunk import chunk_message, enforce_hard_cap

            unit = getattr(getattr(bot, "platform_capabilities", None), "length_unit", "codepoints")
            chunks = enforce_hard_cap(chunk_message(text, max_len, length_unit=unit), max_len, length_unit=unit)
        router = self.delivery_router
        target = f"{channel}:{chat_id}" + (f":{thread_id}" if thread_id else "")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _VOICE_POST_TIMEOUT

        async def post(chunk: str) -> bool:
            # The primary reply carries what fails here, so the bot must not
            # store it for a resend too. Set in this task only.
            _outbox_managed_send.set(True)
            if router is not None:
                return await router.deliver(target, chunk)
            await bot.send_message(chat_id, chunk, **({"thread_id": thread_id} if thread_id else {}))
            return True

        for i, chunk in enumerate(chunks):
            remaining = deadline - loop.time()
            if remaining <= 0:
                return VoicePost(shown=i > 0, rest="\n".join(chunks[i:]))
            try:
                ok = await asyncio.wait_for(asyncio.create_task(post(chunk)), remaining)
            except Exception:
                logger.warning("Room voice post via '%s' failed", channel, exc_info=True)
                ok = False
            if not ok:
                return VoicePost(shown=i > 0, rest="\n".join(chunks[i:]))
        return VoicePost(shown=True)

    async def _deliver_hook_reply(self, deliver_to: str, text: str) -> bool:
        """Deliver a hook reply to a ``channel:target`` via the router.

        Issue #2624: routes through :attr:`delivery_router` so hook replies gain
        rate-limiting, idempotency dedup, and dead-target suppression identical
        to the scheduled path. Falls back to the prior bare send only if the
        router cannot be constructed.
        """
        if ":" not in deliver_to:
            logger.warning(
                "Hook deliver_to '%s' must be 'channel:target'; skipping",
                deliver_to,
            )
            return False
        channel, target = [p.strip() for p in deliver_to.split(":", 1)]

        router = self.delivery_router
        if router is not None:
            delivered = await router.deliver(
                f"{channel}:{target}",
                text,
                idempotency_key=f"hook:{channel}:{target}:{_delivery_text_digest(text)}",
            )
            if delivered:
                logger.info("Hook delivered reply to %s:%s", channel, target)
            else:
                logger.error("Hook delivery to %s:%s failed", channel, target)
            return delivered

        # Fallback: router unavailable — preserve the prior bare-send behaviour.
        bot = self.get_channel_bot(channel)
        if bot is None:
            for name, b in self._channel_bots.items():
                if name.lower() == channel.lower():
                    bot = b
                    break
        if bot is None:
            logger.warning("No channel bot '%s' for hook delivery", channel)
            return False
        try:
            await bot.send_message(target, text)
            logger.info("Hook delivered reply to %s:%s", channel, target)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Hook delivery to %s:%s failed: %s", channel, target, e)
            return False

    def create_session(
        self,
        agent_id: str,
        client_id: Optional[str] = None,
        session_id: Optional[str] = None,
        visibility: Optional[str] = None,
    ) -> GatewaySession:
        """Create a new session or resume an existing one.

        ``visibility`` (a ``SessionVisibility`` value) opts the session into
        sharing; ``None`` keeps the existing/default ``private`` setting.
        """
        if visibility is not None:
            # Validate before anything is created or persisted.
            from praisonaiagents.gateway.protocols import SessionVisibility
            visibility = SessionVisibility(visibility).value
        session = self._create_session(agent_id, client_id, session_id, visibility)
        if visibility is not None and session._visibility != visibility:
            # Resumed/active session: restricting visibility must also revoke
            # access the new setting no longer allows.
            session._visibility = visibility
            self._enforce_session_visibility(session)
        return session

    def _create_session(
        self,
        agent_id: str,
        client_id: Optional[str],
        session_id: Optional[str],
        visibility: Optional[str] = None,
        *,
        hook_owned: bool = False,
    ) -> GatewaySession:
        sid = session_id or str(uuid.uuid4())
        sessions = self._hook_turn_sessions if hook_owned else self._sessions

        # Check if session exists in memory first
        if sid in sessions:
            session = sessions[sid]
            if session.is_active:
                if not hook_owned:
                    logger.info(f"Session already active in memory: {sid}")
                return session

        # Webhook recovery belongs to its coalescer and Agent transcript store.
        if not hook_owned and session_id and self._session_store and self._session_store.session_exists(session_id):
            try:
                # Rehydrate session from store - get full session data with metadata
                session_data_obj = self._session_store.get_session(session_id)
                
                # Load session metadata if stored
                session_data = None
                
                # Use the latest session_data snapshot (close writes after init).
                for msg in session_data_obj.messages:
                    if msg.role == 'system' and msg.metadata and 'session_data' in msg.metadata:
                        session_data = msg.metadata['session_data']
                
                # Restore session from persisted data
                if session_data:
                    session = GatewaySession.from_dict(session_data, self.config.session_config.max_messages)
                else:
                    # Fallback: create new session but restore messages
                    stored_agent_id = getattr(session_data_obj, "agent_id", None)
                    if not stored_agent_id and self._client_agents.get(client_id) is not None:
                        # Do not cache or attach an identity-less legacy record for
                        # a confined client: its requested ID proves nothing.
                        raise _UnknownSessionAgent("Legacy session has no agent identity")
                    stored_agent_id = stored_agent_id or agent_id
                    session = GatewaySession(
                        _session_id=sid,
                        _agent_id=stored_agent_id,
                        _client_id=client_id if stored_agent_id == agent_id else None,
                        _max_messages=self.config.session_config.max_messages,
                    )
                    # Mark as resumed since we're restoring from persistence
                    session._was_resumed = True
                    # Restore messages from history
                    for msg in session_data_obj.messages:
                        if msg.role in ['user', 'assistant']:
                            gateway_msg = GatewayMessage(
                                content=msg.content,
                                sender_id=msg.role,
                                session_id=sid,
                                timestamp=msg.timestamp,
                                metadata=msg.metadata or {},
                            )
                            session.add_message(gateway_msg)
                
                session._is_active = True  # Reactivate the session
                self._sessions[sid] = session
                logger.info(f"Session resumed from persistent store: {sid} for agent {agent_id}")
                return session
            except _UnknownSessionAgent:
                raise
            except Exception as e:
                logger.warning(f"Failed to rehydrate session {sid}: {e}. Creating new session.")
        
        # Create new session
        session = GatewaySession(
            _session_id=sid,
            _agent_id=agent_id,
            _client_id=client_id,
            _max_messages=self.config.session_config.max_messages,
            _visibility=visibility or "private",
            _hook_placement_id=uuid.uuid4().hex if hook_owned else None,
        )
        sessions[sid] = session
        if hook_owned:
            return session

        # Persist initial session state if store is configured
        if self._session_store:
            try:
                # Store session metadata as first system message
                self._session_store.add_message(
                    session_id=sid,
                    role="system",
                    content="Session initialized",
                    metadata={"session_data": session.to_dict()},
                )
            except Exception as e:
                logger.warning(f"Failed to persist initial session state: {e}")
        
        logger.info(f"Session created: {sid} for agent {agent_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[GatewaySession]:
        """Get a session by ID."""
        return self._sessions.get(session_id)
    
    def close_session(self, session_id: str, persist: bool = True) -> bool:
        """Close a session, optionally persisting it for later resumption.
        
        Args:
            session_id: The session ID to close
            persist: Whether to persist the session for later resumption (default: True)
        
        Returns:
            True if session was closed, False if not found or persistence failed
        """
        session = self._sessions.get(session_id)
        if not session:
            return False
        
        # Persist session state before removing from memory if configured
        if persist and self._session_store:
            try:
                # Save final session state
                snapshot = session.to_dict()
                snapshot["is_active"] = False
                saved = self._session_store.add_message(
                    session_id=session_id,
                    role="system",
                    content="Session closed",
                    metadata={"session_data": snapshot},
                )
                if saved is False:
                    logger.warning("Failed to persist session state on close; session retained")
                    return False
                # Set TTL for session cleanup
                resume_window = self.config.session_config.resume_window
                self._session_ttls[session_id] = time.time() + resume_window
                logger.info(f"Session {session_id} persisted, resumable for {resume_window}s")
            except Exception as e:
                logger.warning(f"Failed to persist session state on close: {e}")
                return False
        
        # Remove from active sessions
        if hasattr(session, "_close_when_idle"):
            session._close_when_idle = False
        if hasattr(session, "_resume_deadline"):
            session._resume_deadline = None
        if hasattr(session, "_pending_client_id"):
            session._pending_client_id = None
        if hasattr(session, "_pending_handoff"):
            session._pending_handoff = None
        session.close()
        self._sessions.pop(session_id, None)
        self._drop_session_observers(session_id)
        if self._portals is not None:
            self._portals.close_session(session_id)

        logger.info(f"Session closed: {session_id}")
        return True
    
    # ── Shared-session observers (SessionObserverProtocol, issue #5997) ──

    def attach(self, session_id: str, client_id: str, role: Any = "viewer") -> None:
        """Attach ``client_id`` to a shared session as ``member`` or ``viewer``.

        Honours the session's ``SessionVisibility``: ``private`` sessions
        refuse observers, ``read_only`` admits viewers only. A member is bound
        to the session so its ``message`` frames co-drive it (still gated by
        the ``write`` scope) and stay sender-attributed.
        """
        from praisonaiagents.gateway.protocols import (
            SessionSharingRole,
            SessionVisibility,
        )

        session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(f"Unknown session: {session_id}")
        role = SessionSharingRole(role)
        if role is SessionSharingRole.OWNER or client_id == session.client_id:
            raise ValueError("The owner is bound at session creation, not attached")
        # Issue #6253: a confined operator must not join another agent's session.
        if not self._client_may_reach_agent(client_id, session.agent_id):
            raise PermissionError(f"Client {client_id} may not reach this session's agent")
        visibility = SessionVisibility(session._visibility)
        if visibility is SessionVisibility.PRIVATE:
            raise PermissionError(f"Session {session_id} is private")
        if visibility is SessionVisibility.READ_ONLY and role is not SessionSharingRole.VIEWER:
            raise PermissionError(f"Session {session_id} is read-only; attach as viewer")
        bound = self._client_sessions.get(client_id)
        if bound is not None and bound != session_id:
            raise ValueError(f"Client {client_id} is already bound to session {bound}")

        self._session_observers.setdefault(session_id, {})[client_id] = role
        if role is SessionSharingRole.MEMBER:
            self._client_sessions[client_id] = session_id
        elif bound == session_id:
            # Demoted member -> viewer: it may no longer send.
            self._client_sessions.pop(client_id, None)

    def detach(self, session_id: str, client_id: str) -> None:
        """Stop ``client_id`` observing ``session_id`` (no-op if not attached)."""
        roster = self._session_observers.get(session_id)
        if not roster or roster.pop(client_id, None) is None:
            return
        if not roster:
            self._session_observers.pop(session_id, None)
        if self._client_sessions.get(client_id) == session_id:
            self._client_sessions.pop(client_id, None)

    def observers(self, session_id: str) -> List[Tuple[str, Any]]:
        """Return ``(client_id, role)`` pairs for the owner and attached observers."""
        from praisonaiagents.gateway.protocols import SessionSharingRole

        session = self._sessions.get(session_id)
        roster: List[Tuple[str, Any]] = []
        if session is not None and session.client_id:
            roster.append((session.client_id, SessionSharingRole.OWNER))
        roster.extend(self._session_observers.get(session_id, {}).items())
        return roster

    def _observer_targets(
        self,
        session_id: str,
        scope: OperatorScope,
        exclude: Optional[str] = None,
    ) -> List[str]:
        """Connected fan-out targets of ``session_id`` other than ``exclude``.

        The owner is always included (as for its own turns), so a turn a
        member drives still reaches the owner and its replay buffer;
        observers additionally need ``scope``.
        """
        session = self._sessions.get(session_id)
        owner = session.client_id if session is not None else None
        targets = [owner] if owner and owner != exclude and owner in self._clients else []
        targets += [
            cid
            for cid in list(self._session_observers.get(session_id, {}))
            if cid != exclude and cid in self._clients and self._client_has_scope(cid, scope)
        ]
        return targets

    def _enforce_session_visibility(self, session: GatewaySession) -> None:
        """Revoke observer access the session's visibility no longer allows.

        ``private`` drops every observer; ``read_only`` demotes members to
        viewers (unbinding them so they can no longer send).
        """
        from praisonaiagents.gateway.protocols import (
            SessionSharingRole,
            SessionVisibility,
        )

        sid = session.session_id
        visibility = SessionVisibility(session._visibility)
        if visibility is SessionVisibility.PRIVATE:
            self._drop_session_observers(sid)
        elif visibility is SessionVisibility.READ_ONLY:
            roster = self._session_observers.get(sid, {})
            for cid, role in list(roster.items()):
                if role is not SessionSharingRole.VIEWER:
                    roster[cid] = SessionSharingRole.VIEWER
                    if self._client_sessions.get(cid) == sid:
                        self._client_sessions.pop(cid, None)

    def _drop_session_observers(self, session_id: str) -> None:
        """Forget every observer of a closed session (unbinding members)."""
        for cid in self._session_observers.pop(session_id, {}):
            if self._client_sessions.get(cid) == session_id:
                self._client_sessions.pop(cid, None)

    def _resume_window(self) -> float:
        """Configured session resume window in seconds (<= 0 disables resume)."""
        return float(
            getattr(getattr(self.config, "session_config", None), "resume_window", 0)
            or 0
        )

    @staticmethod
    def _is_live_resume_expired(
        session: "GatewaySession", now: Optional[float] = None
    ) -> bool:
        """Whether a detached executing session has passed its resume deadline."""
        deadline = getattr(session, "_resume_deadline", None)
        if not getattr(session, "_close_when_idle", False) or deadline is None:
            return False
        current = time.time() if now is None else now
        return current > deadline

    def _evict_expired_live_session(self, session: "GatewaySession") -> None:
        """Close an expired live session and remove any stored snapshot for it."""
        sid = session.session_id
        self.close_session(sid, persist=False)
        self._session_ttls.pop(sid, None)
        if self._session_store:
            try:
                self._session_store.delete_session(sid)
            except Exception as e:
                logger.warning(f"Failed to delete expired session {sid} from store: {e}")

    def _detach_or_close_session(
        self, session: "GatewaySession", *, defer_if_executing: bool = True
    ) -> None:
        """Evict an expired detached session, defer close while executing, or close."""
        existing_deadline = getattr(session, "_resume_deadline", None)
        if (
            defer_if_executing
            and existing_deadline is not None
            and time.time() > existing_deadline
        ):
            self._evict_expired_live_session(session)
            return
        resume_window = self._resume_window()
        if (
            defer_if_executing
            and getattr(session, "_is_executing", False)
            and resume_window > 0
            and not getattr(self, "_draining", False)
        ):
            # Keep a live executing session registered across a transport
            # disconnect within ``resume_window`` so reconnect rebinds the same
            # instance (and its inbox / execution state) instead of rehydrating
            # a stale snapshot. Preserve any existing deadline when a pending
            # replay fails so stalled reconnect attempts cannot extend the
            # window indefinitely.
            session._client_id = None
            session._close_when_idle = True
            if existing_deadline is None:
                session._resume_deadline = time.time() + resume_window
            logger.info(
                f"Session {session.session_id} has an active turn; deferring close until idle "
                f"(resume_window={resume_window}s)"
            )
            return
        self.close_session(session.session_id)

    def _release_client_session(
        self, client_id: str, *, defer_if_executing: bool = True
    ) -> Optional[str]:
        """Unbind a departing client; close its session only if it owns it.

        Detaches the client from every shared session it observes, so a
        member or viewer leaving never tears down someone else's session.
        When ``defer_if_executing`` is ``True`` (transport disconnect), an
        actively executing session stays live within ``resume_window`` so
        reconnect can rebind it; explicit ``leave`` passes ``False`` to close
        immediately. Returns the session the client was bound to (if any).
        """
        bound = self._client_sessions.get(client_id)
        if client_id not in self._client_scopes:  # ``leave`` keeps the socket signed in
            self._client_principals.pop(client_id, None)
            self._client_proxy_identities.pop(client_id, None)
            self._client_proxy_peers.pop(client_id, None)
        for sid in [s for s, r in self._session_observers.items() if client_id in r]:
            self.detach(sid, client_id)
        session_id = self._client_sessions.pop(client_id, None)
        if session_id:
            active = self._sessions.get(session_id)
            owner_or_pending = (
                None
                if active is None
                else (active._client_id or getattr(active, "_pending_client_id", None))
            )
            if active is None or owner_or_pending in (None, client_id):
                if (
                    active is not None
                    and getattr(active, "_pending_client_id", None) == client_id
                ):
                    active._pending_client_id = None
                    if hasattr(active, "_pending_handoff"):
                        active._pending_handoff = None
                if active is None:
                    self.close_session(session_id)
                else:
                    self._detach_or_close_session(
                        active, defer_if_executing=defer_if_executing
                    )
        return bound

    def list_sessions(self, agent_id: Optional[str] = None) -> List[str]:
        """List session IDs, optionally filtered by agent."""
        if agent_id:
            return [
                sid for sid, session in self._sessions.items()
                if session.agent_id == agent_id
            ]
        return list(self._sessions.keys())
    
    def resume_or_create_session(
        self,
        session_id: Optional[str],
        agent_id: str,
        client_id: Optional[str] = None,
        since_cursor: Optional[int] = None,
    ) -> tuple[GatewaySession, List[GatewayEvent]]:
        """Resume an existing session or create a new one, with event replay.
        
        Args:
            session_id: Existing session ID to resume (None to create new)
            agent_id: Agent ID for the session
            client_id: Client ID
            since_cursor: Cursor position to replay events from
        
        Returns:
            Tuple of (session, replay_events) where replay_events are events
            that occurred after since_cursor. Note: Callers must check
            session.check_resync_required(since_cursor) before using replay_events,
            as the events may not include the full gap if buffer was trimmed.
        """
        replay_events = []
        principal = self._client_principals.get(client_id) if client_id else None

        # A proxy operator's API session is found by its name, so only that
        # operator may open it here, and nobody may create it in advance.
        if session_id and session_id.startswith("api:operator:"):
            known = self.get_session(session_id)
            if known is None or principal is None or known._owner != principal:
                raise _SessionNotOwned("Session belongs to another operator")

        # Try to resume existing session
        if session_id:
            session = self.get_session(session_id)
            if session is not None and self._is_live_resume_expired(session):
                # Enforce operator and agent isolation BEFORE evicting an
                # expired live session so an unauthorized caller cannot delete
                # or replace another owner's/agent's session.
                if principal is not None and session._owner not in (None, principal):
                    raise _SessionNotOwned("Session belongs to another operator")
                if hasattr(session, "agent_id") and session.agent_id != agent_id:
                    return session, []
                self._evict_expired_live_session(session)
                session = None
            elif not session and self._session_store and self._session_store.session_exists(session_id):
                # Rehydrate from persistent store
                session = self.create_session(agent_id, client_id, session_id)
            
            if session:
                # A session resumes only for the credential that created it;
                # an unowned (legacy) session is claimed by its first resumer.
                if principal is not None:
                    if session._owner not in (None, principal):
                        raise _SessionNotOwned("Session belongs to another operator")
                    session._owner = principal
                # Get events to replay if cursor provided
                if since_cursor is not None:
                    replay_events = session.get_events_since(since_cursor)
                    logger.info(f"Replaying {len(replay_events)} events since cursor {since_cursor}")
                return session, replay_events
        
        # Create new session if not found
        session = self.create_session(agent_id, client_id, session_id)
        if principal is not None:
            session._owner = principal
        return session, []
    
    def on_event(self, event_type: str) -> Callable:
        """Decorator to register an event handler."""
        def decorator(func: Callable) -> Callable:
            if event_type not in self._event_handlers:
                self._event_handlers[event_type] = []
            self._event_handlers[event_type].append(func)
            return func
        return decorator
    
    def _client_may_reach_agent(self, client_id: str, agent_id: Any) -> bool:
        """Whether a connected client's operator grant covers ``agent_id``.

        Issue #6253: unconfined clients (no ``agents`` in their grant) reach
        every agent, preserving prior behaviour.
        """
        allowed = self._client_agents.get(client_id)
        return allowed is None or agent_id in allowed

    def _health_for_client(self, client_id: str) -> Dict[str, Any]:
        """``health()`` without the CPU and loop readings for a client that
        may not read ``/metrics``, where they need the READ scope (#8522)."""
        data = self.health()
        if not self._client_has_scope(client_id, OperatorScope.READ):
            data.pop("event_loop", None)
            data.pop("cpu", None)
        return data

    def _client_has_scope(self, client_id: str, scope: OperatorScope) -> bool:
        """Whether a connected client holds ``scope`` (ADMIN implies all).

        Clients connected before scopes were tracked, or when no scope policy
        is configured, hold all scopes — preserving prior behaviour.
        """
        scopes = self._client_scopes.get(client_id)
        if scopes is None:
            return True
        return OperatorScope.ADMIN.value in scopes or scope.value in scopes

    def _client_scope_set(self, client_id: str) -> "Set[OperatorScope]":
        """Return the ``OperatorScope`` set a connected client holds.

        Clients connected before scopes were tracked, or when no scope policy
        is configured, hold every scope — preserving prior binary-auth
        behaviour so the central guard changes nothing for those callers.
        Unknown scope strings are ignored rather than crashing the gate.
        """
        raw = self._client_scopes.get(client_id)
        if raw is None:
            return set(OperatorScope.all())
        resolved: "Set[OperatorScope]" = set()
        for value in raw:
            try:
                resolved.add(OperatorScope(value))
            except ValueError:
                continue
        return resolved

    @staticmethod
    def _event_required_scope(event: GatewayEvent) -> OperatorScope:
        """Map an outbound event class to the scope required to receive it.

        Approval-class events are only delivered to clients holding the
        ``approvals`` scope; everything else is visible with ``read``.
        """
        event_type = event.type.value if hasattr(event.type, "value") else str(event.type)
        if "approval" in event_type:
            return OperatorScope.APPROVALS
        return OperatorScope.READ

    def _event_visible_to(self, event: GatewayEvent, client_id: str) -> bool:
        """Whether ``event`` should be delivered to ``client_id`` given its scopes."""
        # Issue #6253: an event sourced from an agent outside the client's
        # operator grant is withheld; non-agent (system) events are unaffected.
        source = getattr(event, "source", None)
        if source in self._agents and not self._client_may_reach_agent(client_id, source):
            return False
        return self._client_has_scope(client_id, self._event_required_scope(event))

    async def emit(self, event: GatewayEvent) -> None:
        """Emit an event to registered handlers."""
        event_type = event.type.value if hasattr(event.type, "value") else str(event.type)
        handlers = self._event_handlers.get(event_type, [])
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(event)
                else:
                    handler(event)
            except Exception as e:
                logger.error(f"Event handler error: {e}")
    
    async def broadcast(
        self,
        event: GatewayEvent,
        exclude: Optional[List[str]] = None,
    ) -> None:
        """Broadcast an event to all connected clients.

        Outbound events are filtered by each subscriber's operator scopes so a
        low-privilege (``read``-only) client never receives, for example,
        approval-request events it cannot act on. When no scope policy is
        configured every client holds all scopes, so behaviour is unchanged.
        """
        exclude_set = set(exclude or [])
        data = event.to_dict()
        droppable = _is_droppable(data)

        # Per-connection send isolation: offer to each client's bounded queue
        # so one slow/stalled consumer cannot head-of-line block delivery to
        # healthy clients. Clients whose buffer is exhausted by a reliable
        # event are collected and evicted with a typed SLOW_CONSUMER reason
        # after the fan-out; droppable live deltas are shed instead.
        slow: List[str] = []
        for client_id, ws in list(self._clients.items()):
            if client_id in exclude_set or not self._event_visible_to(event, client_id):
                continue
            conn = self._client_conns.get(client_id)
            if conn is not None:
                # Queue a per-client snapshot so a later mutation of ``data``
                # cannot alter frames already buffered for other clients.
                if not conn.offer(dict(data), droppable=droppable):
                    slow.append(client_id)
            else:
                # Compatibility fallback for directly-registered clients.
                try:
                    await ws.send_json(data)
                except Exception as e:
                    logger.error(f"Broadcast error to {client_id}: {e}")

        for client_id in slow:
            await self._evict_slow_consumer(client_id)
    
    # ── Message-flow metrics ──────────────────────────────────────────
    def record_metric(
        self,
        name: str,
        amount: float = 1.0,
        labels: Optional[Dict[str, str]] = None,
    ) -> None:
        """Increment a message-flow counter (no-op when metrics unavailable).

        Public hook so bot adapters / supervision can emit flow counters such
        as ``messages_inbound_total`` or ``outbound_failed_total`` that surface
        on ``GET /metrics``. Safe to call from any thread.
        """
        if self._metrics is None:
            return
        try:
            self._metrics.inc(name, amount, labels=labels)
        except Exception as e:  # pragma: no cover — metrics must never break flow
            logger.debug("record_metric failed for %s: %s", name, e)

    def _refresh_metric_gauges(self) -> None:
        """Sample live gauges (sessions, supervision error/restart counts).

        Called lazily on each ``/metrics`` scrape so derived gauges/counters
        reflect current state without a polling loop. Best-effort: any failure
        is swallowed so a scrape never errors the gateway.
        """
        if self._metrics is None:
            return
        try:
            self._metrics.set_gauge("active_sessions", float(len(self._sessions)))
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("metric gauge refresh failed: %s", e)
        # Mirror supervision counters so per-channel error/restart rates are
        # visible even though supervision tracks them on its own status objects.
        try:
            for name, status in self._channel_supervisor.get_all_status().items():
                recoveries = getattr(status, "total_recoveries", 0) or 0
                self._metrics.set_gauge(
                    "channel_recoveries", float(recoveries),
                    labels={"channel": name},
                )
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("supervision metric mirror failed: %s", e)
        # Issue #4265: mirror the saturation/back-pressure facts the enforcement
        # layer already tracks (admission counters, outbound backlog, event-loop
        # lag) so ``/metrics`` gains the forward overload signal it was missing.
        try:
            pressure = self._compute_pressure()
            if pressure is not None:
                self._metrics.set_gauge(
                    "admission_in_flight", float(pressure.admission_in_flight)
                )
                self._metrics.set_gauge(
                    "admission_queued", float(pressure.admission_queued)
                )
                self._metrics.set_gauge(
                    "inbox_pending", float(pressure.inbox_pending)
                )
                self._metrics.set_gauge(
                    "outbox_pending", float(pressure.outbox_pending)
                )
                self._metrics.set_gauge(
                    "outbox_dead_letter", float(pressure.outbox_dead_letter)
                )
                self._metrics.set_gauge(
                    "event_loop_lag_ms", float(pressure.event_loop_lag_p99_ms)
                )
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("pressure metric mirror failed: %s", e)

    def _inbox_pending_total(self) -> int:
        """Aggregate pending inbound queue depth across all sessions.

        Issue #4265: each :class:`GatewaySession` owns an ``_inbox`` queue; the
        fleet-wide backlog is the sum of their sizes — a forward saturation
        signal that inbound work is arriving faster than it drains.
        """
        total = 0
        for session in self._sessions.values():
            inbox = getattr(session, "_inbox", None)
            if inbox is None:
                continue
            try:
                total += int(inbox.qsize())
            except Exception:  # pragma: no cover — defensive
                continue
        return total

    def _compute_pressure(self) -> Optional[HealthPressure]:
        """Read back the gateway's saturation state as a :class:`HealthPressure`.

        Issue #4265: the back-pressure enforcement layer (admission gate,
        durable outbox, loop watchdog) already computes exactly how loaded the
        gateway is; this reads those facts and folds them through the pure core
        classifier. Returns ``None`` only when no back-pressure machinery is
        wired. Best-effort: any per-source failure degrades to a zero for that
        source rather than raising into the health/metrics path.
        """
        gate = getattr(self, "_admission_gate", None)
        watchdog = self._watchdog
        outbox = self._scheduled_outbox
        if gate is None and watchdog is None and outbox is None:
            return None

        admission_stats: Dict[str, Any] = {}
        if gate is not None:
            try:
                admission_stats = gate.stats()
            except Exception:  # pragma: no cover — defensive
                admission_stats = {}

        try:
            inbox_pending = self._inbox_pending_total()
        except Exception:  # pragma: no cover — defensive
            inbox_pending = 0

        # Read the outbound backlog *without ever blocking the event loop*.
        # health()/metrics run on the loop, while outbox counts take the
        # outbox writer lock and hit SQLite; a blocking read issued while a
        # drain/enqueue holds that lock would wedge all gateway scheduling.
        # ``try_depth_snapshot`` returns None if the writer lock is contended,
        # in which case we reuse the last-known depths rather than waiting.
        outbox_pending, outbox_dead_letter = getattr(
            self, "_last_outbox_depths", (0, 0)
        )
        if outbox is not None:
            snapshot = None
            try:
                snapshot = outbox.try_depth_snapshot()
            except Exception:  # pragma: no cover — defensive
                snapshot = None
            if snapshot is not None:
                outbox_pending, outbox_dead_letter = snapshot
                self._last_outbox_depths = snapshot

        loop_lag_ms = 0.0
        if watchdog is not None:
            try:
                loop_lag_ms = float(getattr(watchdog, "last_lag_ms", 0.0) or 0.0)
            except Exception:  # pragma: no cover — defensive
                loop_lag_ms = 0.0
        else:
            # The latest sample, as with the watchdog: one past stall must not
            # keep the class at "saturated" for the whole window (#8522).
            loop_lag_ms = (self._vitals.last_delay() or 0.0) * 1000.0

        return evaluate_pressure(
            admission=admission_stats,
            inbox_pending=inbox_pending,
            outbox_pending=outbox_pending,
            outbox_dead_letter=outbox_dead_letter,
            loop_lag_p99_ms=loop_lag_ms,
        )

    def metrics_snapshot(self) -> Dict[str, Any]:
        """Return a plain-dict snapshot of current metrics (for JSON/tests)."""
        if self._metrics is None:
            return {}
        self._refresh_metric_gauges()
        return self._metrics.snapshot()

    def _mark_degraded_owner(
        self,
        owner_kind: str,
        owner_id: str,
        reason: str,
        *,
        state: str = "cold",
        retry_hint: str = "praisonai gateway doctor --fix",
    ) -> None:
        """Record a degraded owner into the shared cross-owner registry.

        Issue #3518: the single write path any gateway owner (channel /
        provider / capability / route) uses to declare degradation, so
        ``health()`` can surface *every* degraded owner — not just channels —
        with a consistent, redacted, actionable shape. Defensive: never raises
        into the caller's hot path if the optional registry is unavailable.
        """
        registry = getattr(self, "_degraded_registry", None)
        if registry is None:
            return
        try:
            from praisonaiagents.gateway import DegradedOwner

            registry.mark(
                DegradedOwner(
                    owner_kind=owner_kind,
                    owner_id=owner_id,
                    state=state,
                    reason=reason,
                    retry_hint=retry_hint,
                )
            )
        except Exception:
            pass

    def _clear_degraded_owner(self, owner_kind: str, owner_id: str) -> None:
        """Clear a degraded owner from the shared registry on recovery.

        Issue #3518: idempotent counterpart to :meth:`_mark_degraded_owner`.
        """
        registry = getattr(self, "_degraded_registry", None)
        if registry is None:
            return
        try:
            registry.clear(owner_kind, owner_id)
        except Exception:
            pass

    def health(self) -> Dict[str, Any]:
        """Get gateway health status including per-channel bot status and supervision state."""
        from praisonaiagents.bots.protocols import HealthReason, HealthResult, evaluate_channel_health

        uptime = time.time() - self._started_at if self._started_at else 0
        channel_status = {}
        supervision_status = self._channel_supervisor.get_all_status()
        stale_after = (
            getattr(self._health_config, "stale_after", 120.0)
            if self._health_config is not None
            else 120.0
        )
        startup_grace = (
            getattr(self._health_config, "startup_grace", 60.0)
            if self._health_config is not None
            else 60.0
        )
        
        for name, bot in self._channel_bots.items():
            running = getattr(bot, "is_running", False)
            platform = getattr(bot, "platform", "unknown")
            last_activity = getattr(bot, "_last_inbound_activity", None)
            if last_activity is None:
                last_activity = getattr(bot, "_started_at", None)
            active_runs = 0
            counter = getattr(bot, "_active_run_count", None)
            if callable(counter):
                try:
                    active_runs = int(counter() or 0)
                except Exception:
                    active_runs = 0

            health_result = HealthResult(
                ok=running,
                platform=platform,
                is_running=running,
                last_activity=last_activity,
                active_runs=int(active_runs or 0),
            )
            reason = evaluate_channel_health(
                health_result,
                startup_grace_seconds=startup_grace,
                stale_after_seconds=stale_after,
            )
            cached_probe = getattr(bot, "_last_probe_result", None)
            probe_ok = getattr(cached_probe, "ok", None) if cached_probe is not None else None

            # Get supervision state
            sup_status = supervision_status.get(name)
            entry: Dict[str, Any] = {
                "platform": platform,
                "running": running,
                "last_activity": last_activity,
                "ok": reason == HealthReason.HEALTHY,
                "reason": reason.value,
            }
            if probe_ok is not None:
                entry["probe"] = {"ok": probe_ok}
            if sup_status:
                entry["supervision"] = {
                    "state": sup_status.state.value,
                    "last_error": sup_status.last_error,
                    "last_error_time": sup_status.last_error_time,
                    "next_retry_at": sup_status.next_retry_at,
                    "total_recoveries": sup_status.total_recoveries,
                    "manual_pause": sup_status.manual_pause,
                }
                # Issue #3348: a channel whose credential was rejected at
                # runtime (revoked/rotated/expired token) is surfaced as the
                # same degraded, redacted "credential unavailable" state the
                # gateway already reports at boot (#3159) — so an operator sees
                # *why* the channel is down and that it auto-recovers on repair,
                # instead of a bare FAILED/reconnect with no explanation.
                if sup_status.state == ChannelState.CREDENTIAL_UNAVAILABLE:
                    entry["status"] = "degraded"
                    entry["reason"] = "credential unavailable"
            channel_status[name] = entry

        # Issue #3159: surface channels that were configured but skipped at
        # startup because their credential was unavailable. Without this a
        # degraded channel silently disappears from health() and can't be told
        # apart from one that was never configured.
        for name, reason in self._degraded_channels.items():
            if name in channel_status:
                continue
            channel_status[name] = {
                "platform": name,
                "running": False,
                "status": "degraded",
                "reason": reason,
            }

        result = {
            "status": "healthy" if self._is_running else "stopped",
            "uptime": uptime,
            "agents": len(self._agents),
            "sessions": len(self._sessions),
            "clients": len(self._clients),
            "channels": channel_status,
            "last_inbound_at": self._last_inbound_ts,
            # Other processes may add to ``scheduled_outbox``: the tick drains it.
            "accepts_scheduled_results": self._scheduler_ticks() and not self._draining,
        }
        estop = getattr(self, "_estop", None)
        if estop is not None:
            result["emergency_stop"] = estop.state().to_dict()

        # Issue #3518: expose a single, unified degraded-owner surface so an
        # operator (or the agent) can see *every* degraded owner — not just
        # channels — with a consistent, redacted shape and a next action. The
        # channel-only ``channels`` map above stays for backward compatibility;
        # this aggregates the same channel facts (plus any provider/capability/
        # route degradation other owners record) into the core registry so a
        # provider auth failure or unresolved secret-backed capability is no
        # longer classified-but-invisible. Computed defensively so health()
        # never raises.
        try:
            from praisonaiagents.gateway import (
                DegradedCapabilityRegistry,
                DegradedOwner,
            )

            registry = DegradedCapabilityRegistry()
            for name, reason in self._degraded_channels.items():
                registry.mark(
                    DegradedOwner(
                        owner_kind="channel",
                        owner_id=name,
                        state="cold",
                        reason=reason,
                        retry_hint="praisonai gateway doctor --fix",
                    )
                )
            for name, entry in channel_status.items():
                if entry.get("status") == "degraded" and name not in self._degraded_channels:
                    registry.mark(
                        DegradedOwner(
                            owner_kind="channel",
                            owner_id=name,
                            state="stale",
                            reason=str(entry.get("reason", "degraded")),
                            retry_hint="praisonai gateway doctor --fix",
                        )
                    )
            # Let any other owner (provider/model auth, SecretRef resolution,
            # MCP capability load) that recorded into a shared registry surface
            # here too, if one was attached to this gateway instance.
            shared = getattr(self, "_degraded_registry", None)
            if shared is not None:
                for owner in shared.list_degraded():
                    registry.mark(owner)
            # Issue #4339: surface durability degradation (a durable session or
            # idempotency store that could not initialise and fell back to
            # in-memory) the same way as channel degradation, so an operator is
            # told their bot is running non-durably instead of it being a silent
            # log line. Recorded by the boundaries that own that state in
            # ``bots/_session.py`` / ``bots/_idempotency.py``.
            try:
                from praisonai_bot.bots._session import (
                    durability_degraded_owners,
                )

                for owner in durability_degraded_owners():
                    registry.mark(owner)
            except Exception:
                pass
            degraded_owners = registry.to_list()
            if degraded_owners:
                result["degraded_owners"] = degraded_owners
        except Exception:
            pass

        # Issue #3021: surface opt-in lifecycle state so an operator can see
        # whether scale-to-zero is armed / the gateway is dormant / an external
        # drain watcher is active — without scraping logs. Only included when a
        # lifecycle feature is configured, so always-on gateways are unchanged.
        lifecycle_block: Dict[str, Any] = {}
        if self._idle_policy is not None or self._drain_marker_policy is not None:
            lifecycle_block.update({
                "scale_to_zero": self._idle_policy is not None,
                "dormant": self._is_dormant,
                "drain_marker_watch": self._drain_marker_policy is not None,
            })

        # Issue #4603: surface the durable process-lifecycle record — whether the
        # *previous* process exited uncleanly (OOM/SIGKILL, which runs no signal
        # handler), any suspected OOM, the cross-boot restart count, and whether
        # boot-time auto-resume is suspended by the persistent breaker — plus a
        # coarse, redaction-safe memory/disk pressure block. Only included when
        # the ledger is configured, computed defensively so health() never raises.
        ledger = self._lifecycle_ledger
        if ledger is not None:
            try:
                lifecycle_block.update(ledger.last_exit())
            except Exception:
                pass
            guard = self._restart_loop_guard
            if guard is not None and hasattr(guard, "_store"):
                try:
                    lifecycle_block["restarts_last_hour"] = len(
                        [t for t in getattr(guard, "_events", [])
                         if t >= time.time() - 3600.0]
                    )
                    lifecycle_block["auto_resume_suspended"] = bool(
                        guard.tripped(time.time())
                    )
                except Exception:
                    pass
            try:
                pressure = ledger.pressure()
                result["pressure"] = pressure
                # Mark the surface degraded on *critical* memory/disk so a
                # gateway being OOM-killed between kills does not report plain
                # healthy. ``unknown`` is surfaced verbatim in the pressure
                # block (never asserted healthy) but does not flip status, so a
                # host with no cgroup limit to measure keeps today's behaviour.
                if self._is_running and any(
                    pressure.get(k) == "critical" for k in ("memory", "disk")
                ):
                    result["status"] = "degraded"
            except Exception:
                pass
            # An unclean prior exit also degrades the status surface.
            if lifecycle_block.get("last_exit") == "unclean" and self._is_running:
                result["status"] = "degraded"

        if lifecycle_block:
            result["lifecycle"] = lifecycle_block

        # Issue #3410: surface opt-in event-loop watchdog state so an operator
        # can confirm the liveness backstop is armed. Only included when
        # configured, so always-on gateways are unchanged.
        watchdog = self._watchdog
        if watchdog is not None:
            result["watchdog"] = {
                "enabled": True,
                "armed": bool(getattr(watchdog, "armed", False)),
                "wedge_after_s": watchdog.policy.wedge_after_s,
            }

        # Issue #2798/#3911: surface connection-liveness state so an operator can
        # confirm the heartbeat/reaper is running and see how many half-open
        # peers have been reaped. Only included when the reaper task is active.
        if self._liveness_task is not None:
            try:
                policy = self._liveness_policy()
                result["liveness"] = {
                    "enabled": policy.enabled,
                    "interval_ms": policy.interval_ms,
                    "missed_beats_before_reap": policy.missed_beats_before_reap,
                    "reaped_connections": self._reaped_connections,
                }
            except Exception:
                pass

        # Issue #3049: surface config hot-reload observability so an operator
        # can see the last reload outcome, whether the watcher is alive, and
        # whether the config on disk actually took effect (drift detection) —
        # without restarting or scraping logs. Only included when running from
        # a config file, and computed defensively so health() never raises.
        reload_status = self._reload_status
        if reload_status is None and self._config_path is not None:
            # Watcher armed but no reload attempted yet this run.
            reload_status = ReloadStatus(
                watcher="active" if self._reload_watcher_active else "disabled",
            )
        if reload_status is not None:
            reload_data = reload_status.to_dict()
            # The ``watcher`` field on ``_reload_status`` is a snapshot taken at
            # record time; overlay the *live* liveness flag so a watcher that
            # exited after the last reload is reported as ``disabled`` rather
            # than stale ``active`` — the failure this surface exists to expose.
            reload_data["watcher"] = (
                "active" if self._reload_watcher_active else "disabled"
            )
            result["reload"] = reload_data
        if self._applied_config_revision is not None:
            result["applied_config_revision"] = self._applied_config_revision
        if self._config_path is not None:
            try:
                on_disk = compute_config_revision(
                    self.load_gateway_config(self._config_path)
                )
            except Exception:
                on_disk = None
            if on_disk is not None:
                result["on_disk_config_revision"] = on_disk
                if self._applied_config_revision is not None:
                    result["config_drift"] = (
                        on_disk != self._applied_config_revision
                    )
        
        # Issue #4265: surface saturation/back-pressure telemetry so overload is
        # a first-class, forward signal — admission utilisation, inbound/outbound
        # backlog, event-loop lag and a single derived ``pressure`` class — read
        # back from the enforcement layer that already tracks it. Only included
        # when back-pressure machinery is wired, and computed defensively so
        # health() never raises.
        try:
            pressure = self._compute_pressure()
            if pressure is not None:
                # Issue #4603: the lifecycle ledger may already have populated
                # ``result["pressure"]`` with a coarse ``{"memory", "disk"}``
                # block. Merge the saturation/back-pressure fields in rather
                # than replacing it, so enabling both features surfaces the OS
                # resource pressure *and* the admission/backlog signals on one
                # ``pressure`` object instead of one silently clobbering the
                # other. Saturation keys ("admission_*", "outbox_*", …) are
                # disjoint from the ledger's, so the merge is non-destructive.
                existing = result.get("pressure")
                merged = pressure.to_dict()
                if isinstance(existing, dict):
                    for key, value in existing.items():
                        merged.setdefault(key, value)
                result["pressure"] = merged
        except Exception:
            pass

        # Issue #8522: runtime vitals of the last minute, once measured.
        loop_delay, cpu_ratio = self._vitals.loop_delay(), self._vitals.cpu_ratio()
        if loop_delay is not None and cpu_ratio is not None:
            result["event_loop"] = {"delay_ms": round(loop_delay * 1000.0, 1)}
            result["cpu"] = {"ratio": round(cpu_ratio, 3)}

        # Add push status if enabled (push infra lives in wrapper; guard defensively)
        if getattr(self, "_push_enabled", False):
            push_status: Dict[str, Any] = {"enabled": True}
            channel_mgr = getattr(self, "_channel_mgr", None)
            if channel_mgr is not None:
                push_status["push_channels"] = len(channel_mgr.list_channels())
            presence_mgr = getattr(self, "_presence_mgr", None)
            if presence_mgr is not None:
                push_status["online_clients"] = presence_mgr.get_online_count()
            redis_pubsub = getattr(self, "_redis_pubsub", None)
            if redis_pubsub is not None:
                push_status["redis_connected"] = (
                    getattr(redis_pubsub, "_client", None) is not None
                    and not getattr(redis_pubsub, "is_degraded", False)
                )
                push_status["redis_degraded"] = getattr(redis_pubsub, "is_degraded", False)
                push_status["redis_dropped_writes"] = getattr(redis_pubsub, "dropped_writes", 0)
            result["push"] = push_status
        
        return result

    # ── Readiness / liveness probes ───────────────────────────────────

    def _unhealthy_channels(self) -> List[Tuple[str, Any]]:
        """Return [(name, status)] for channels in a FAILED supervision state.

        Only FAILED channels (unrecoverable) are reported. ``_channel_readiness``
        decides whether they block readiness.
        """
        unhealthy: List[Tuple[str, Any]] = []
        try:
            from .supervisor import ChannelState
            for name, status in self._channel_supervisor.get_all_status().items():
                if status.state == ChannelState.FAILED:
                    unhealthy.append((name, status))
        except Exception as e:
            # Fail closed: if we cannot inspect supervision, surface it as a
            # readiness failure rather than silently reporting healthy.
            logger.warning("Readiness probe failed to inspect channel supervision: %s", e)
            unhealthy.append(("supervisor-error", None))
        return unhealthy

    async def _event_loop_responsive(self, threshold: float = 1.0) -> bool:
        """Measure event-loop responsiveness by timing a zero-delay sleep.

        If the loop is saturated/blocked, ``asyncio.sleep(0)`` takes much
        longer to be scheduled than wall-clock zero. A lag above ``threshold``
        seconds indicates the loop is not responsive.

        Args:
            threshold: Maximum acceptable scheduling lag in seconds.

        Returns:
            True if the loop scheduled the callback within ``threshold``.
        """
        try:
            loop = asyncio.get_running_loop()
            start = loop.time()
            await asyncio.sleep(0)
            lag = loop.time() - start
            return lag <= threshold
        except Exception as e:
            # Fail closed: an error sampling the loop means we cannot confirm
            # responsiveness, so report not-responsive.
            logger.warning("Liveness probe failed to sample event loop lag: %s", e)
            return False

    async def _readiness_failures(self) -> List[str]:
        """Return a list of reasons the gateway is not ready ([] when ready).

        - ``startup-pending`` while the gateway has not finished starting.
        - ``draining`` during graceful shutdown so LBs stop routing first.
        - ``event-loop`` when the asyncio loop is saturated/blocked.
        - ``channel:<name>`` for each FAILED channel, but only when no other
          channel is serving (see ``_channel_readiness``).
        """
        failing: List[str] = []
        if self._draining:
            failing.append("draining")
        elif not self._is_running:
            failing.append("startup-pending")
        if not await self._event_loop_responsive():
            failing.append("event-loop")
        failing += self._channel_readiness()[0]
        return failing

    def _loop_busy(self) -> bool:
        """Whether the last three timers all fired at least 500 ms late (#8522).

        One slow timer is a spike and must not make ``/ready`` flap.
        """
        delays = self._vitals.recent_delays()
        return len(delays) == 3 and min(delays) >= 0.5

    def _prune_degraded_channels(self, configured: Any) -> None:
        """Forget the degraded channels that the configuration no longer has."""
        for name in [n for n in self._degraded_channels if n not in configured]:
            del self._degraded_channels[name]
            self._clear_degraded_owner("channel", name)

    def _channel_readiness(self) -> Tuple[List[str], List[str]]:
        """Split channels that are down into ``(failing, degraded)``.

        FAILED channels block readiness only while no other channel serves;
        otherwise they are degraded, so one bad channel does not take the whole
        gateway out of a load balancer. A channel that waits to reconnect, or
        for a credential, is degraded and never blocks readiness by itself: it
        can recover without a restart.
        """
        failed = self._unhealthy_channels()
        failing = [f"channel:{name}" for name, _ in failed]
        if any(status is None for _, status in failed):
            return failing, []  # supervision could not be inspected: fail closed

        now = time.time()
        serving = False
        degraded = {f"channel:{name}" for name in self._degraded_channels}
        for name, status in self._channel_supervisor.get_all_status().items():
            if status.state in (ChannelState.FAILED, ChannelState.PAUSED):
                continue
            # The supervisor keeps RUNNING while it backs off before a retry.
            if status.state == ChannelState.CREDENTIAL_UNAVAILABLE or (
                status.state == ChannelState.RUNNING
                and (status.next_retry_at or 0) > now
            ):
                degraded.add(f"channel:{name}")
            # Webhook channels are STOPPED but serving once start() returns. After
            # an error STOPPED proves nothing: some adapters keep ``is_running``
            # set when they fail, and then their next start() returns at once.
            elif getattr(self._channel_bots.get(name), "is_running", False) and (
                status.state == ChannelState.RUNNING or not status.last_error
            ):
                serving = True
            # Still connecting, or the adapter retries inside its own start().
            elif getattr(self._channel_bots.get(name), "is_running", None) is False and (
                status.state == ChannelState.RUNNING or status.last_error
            ):
                degraded.add(f"channel:{name}")
        if serving:
            degraded.update(failing)
            failing = []
        return failing, sorted(degraded)

    # ── Scheduled delivery ────────────────────────────────────────────

    @staticmethod
    def _delivery_channel(delivery: Any) -> str:
        """Head of a delivery's route: ``platform/account`` when it names an account."""
        from praisonai_bot.bots.delivery import _format_route_key

        channel = getattr(delivery, "channel", "") or ""
        if not channel or "/" in channel:
            return channel
        return _format_route_key(channel, getattr(delivery, "account", None))

    def _home_target(self, delivery: Any, name: str) -> Optional[Any]:
        """``delivery`` with the home chat of channel ``name``, or the chat of an alias.

        The home chat is the channel's ``home_channel`` in the config, else the one
        that a send without a gateway uses, else the one in the router's directory.
        """
        from praisonai_bot.scheduler._standalone_sender import _with_home

        if not name:
            return None
        channels = (self._loaded_config or {}).get("channels") or {}
        directory = getattr(self.delivery_router, "directory", None)
        found = replace(delivery, channel=name)
        route = self._delivery_channel(found)
        bot = self._resolve_channel_bot(route)
        if bot is None:
            for channel, settings in channels.items():
                chat = ((settings or {}).get("aliases") or {}).get(name)
                if chat:
                    return replace(delivery, channel=channel, channel_id=str(chat))
            alias = directory.resolve_alias(name) if directory is not None else None
            return replace(delivery, channel=alias[0], channel_id=str(alias[1])) if alias else None

        own = next(channel for channel, candidate in self._channel_bots.items() if candidate is bot)
        found.channel_id = str((channels.get(own) or {}).get("home_channel") or "")
        names = [route]
        platform = str(getattr(bot, "platform", "") or "").lower()
        # The platform's home chat is this channel's only if the platform means this channel.
        if platform and self._resolve_channel_bot(platform) is bot:
            names.append(platform)
        for candidate in names:
            if not found.channel_id and "/" not in candidate:
                found = _with_home(found, candidate.lower(), f"{candidate.upper()}_HOME_CHANNEL")
        for candidate in names:
            if not found.channel_id and directory is not None:
                found.channel_id = directory.get_home_channel(candidate) or ""
        found.thread_id = found.thread_id or None
        return found if found.channel_id else None

    async def _deliver_scheduled_result(
        self, delivery: Any, text: str, authored_by: str = "agent",
        run_key: Optional[str] = None,
    ) -> bool:
        """Route a scheduled job result to the correct channel bot.

        Returns whether the payload actually reached the target. Returning
        ``None`` on every path (issue #4193) made "the handler did not raise"
        the success signal, so a routing failure was recorded as a successful
        delivery. ``True`` means delivered, ``False`` means it did not.

        Args:
            delivery: A ``DeliveryTarget`` with ``channel`` and ``channel_id``.
            text: The agent response to deliver.
            authored_by: ``"agent"`` or ``"external"`` (non-agent text such as
                command stdout); decides the seeded mirror role (#5928).
            run_key: Names the job run that produced ``text``. Each run is sent
                once, whatever its text. Without it, equal text counts as a repeat.
        """
        from praisonai_bot.bots._provenance import delivery_sender
        from praisonai_bot.bots.delivery import _read_channel_id
        from praisonai_bot.scheduler._handoff import conversation, run_key_for

        if not getattr(delivery, "channel_id", ""):
            token = str(getattr(delivery, "deliver", "") or "").strip().lower()
            if token == "all" and not getattr(delivery, "channel", ""):
                homes = [home for name in self._channel_bots
                         if (home := self._home_target(delivery, name)) is not None]
                if not homes:
                    logger.warning("deliver='all' found no channel with a home chat, skipping")
                sent = [
                    await self._deliver_scheduled_result(
                        home, text, authored_by, run_key_for(run_key, home),
                    )
                    for home in homes
                ]
                return any(sent)
            delivery = self._home_target(delivery, delivery.channel) or delivery

        channel = self._delivery_channel(delivery)
        channel_id = getattr(delivery, "channel_id", "") or ""
        thread_id = getattr(delivery, "thread_id", None)
        session_id = getattr(delivery, "session_id", None)

        if not channel or not channel_id:
            logger.warning(
                "No chat found for scheduled delivery target %r, skipping",
                getattr(delivery, "deliver", "") or channel or "(empty)",
            )
            return False

        # The reply session below is looked up under today's form of the id.
        read_id = _read_channel_id(self._resolve_channel_bot(channel), channel_id)
        if read_id != channel_id:
            delivery = copy.copy(delivery)
            delivery.channel_id = channel_id = read_id

        router = self.delivery_router
        if router is not None:
            # Route through the resilient router (issue #2624): token-bucket
            # throttle + LRU idempotency dedup + dead-target skip/self-heal.
            # ``session_id`` (``cron_<job.id>`` for scheduled runs) is folded
            # into the idempotency key so a crash-and-resume that re-fires the
            # same job run to the same target is deduplicated in-process.
            idem = f"sched:{run_key}" if run_key else (
                f"sched:{channel}:{channel_id}:{session_id or ''}:"
                f"{_delivery_text_digest(text)}"
            )
            # The router now preserves the thread segment end-to-end, so a
            # threaded delivery routes through the SHARED router directly (its
            # bounded LRU owns dedup, its token bucket throttles, its dead-target
            # registry suppresses/self-heals) — no thread-binding workaround.
            if thread_id is None:
                route = f"{channel}:{channel_id}"
            else:
                route = f"{channel}:{channel_id}:{thread_id}"

            # Issue #3231: durable dedup. The router's LRU is per-process and
            # empty after a restart, so a crash-and-refire re-posts the result.
            # Enqueue into the durable outbox first: its UNIQUE idempotency key
            # survives restart, so a re-fired job is a no-op INSERT that resolves
            # to the already-``sent`` row and is skipped on drain — no
            # double-post. The router remains the sender (throttle + dead-target
            # + LRU), so those guarantees are preserved on top of durability.
            # A scheduled result is an ``agent_finished`` notification (#6138):
            # the configured ``gateway.notifications`` policy decides whether and
            # how much of it reaches this recipient.
            notify = {"category": "agent_finished", "identity": session_id}
            outbox = self.scheduled_outbox
            if outbox is not None:
                delivered = await self._deliver_via_outbox(
                    outbox, router, route, text, idem, source="scheduled",
                    conversation=conversation(delivery, authored_by), **notify,
                )
            else:
                delivered = await router.deliver(
                    route, text, idempotency_key=idem, _delivery_source="scheduled", **notify,
                )
                if delivered:
                    self._seed_continuable_session(delivery, text, authored_by)
            if delivered:
                logger.info(
                    "Delivered scheduled result to %s:%s", channel, channel_id,
                )
            else:
                logger.error(
                    "Failed to deliver scheduled result to %s:%s", channel, channel_id,
                )
            return bool(delivered)

        # Fallback: router unavailable — preserve account-aware lookup (#7863).
        bot = self._resolve_channel_bot(channel)

        if bot is None:
            logger.warning(
                "No channel bot '%s' found for scheduled delivery", channel,
            )
            return False

        try:
            message = await delivery_sender(bot, "scheduled")(
                channel_id, text, thread_id=thread_id,
            )
            if message is False or getattr(message, "status", None) == "failed":
                return False
            logger.info(
                "Delivered scheduled result to %s:%s", channel, channel_id,
            )
            # Seed a resumable session so the user's reply resumes context (#3444).
            self._seed_continuable_session(delivery, text, authored_by)
        except Exception as e:
            logger.error(
                "Failed to deliver to %s:%s: %s", channel, channel_id, e,
            )
            return False
        return True

    def _seed_continuable_session(
        self, delivery: Any, text: str, authored_by: str = "agent",
    ) -> None:
        """Seed a resumable session so a reply to a delivered brief has context.

        Issue #3444: a scheduled/automated delivery is one-way by default — the
        gateway sends the text and stops, so when the user replies in the same
        chat ("dig into item 3") the reply lands as a brand-new, contextless
        turn. Here we mirror the just-delivered text into the destination
        channel bot's session — keyed by the same chat id an inbound reply
        reproduces — so the reply resumes the conversation with the brief in
        context. Reuses the existing ``mirror_to_session`` outbound-mirror path
        (the same mechanism ``send_message`` already uses), so this adds no new
        session machinery. Opt-out via ``DeliveryTarget.continuable=False``.

        Best-effort and side-effect-free on failure: seeding must never break
        the delivery that already succeeded.
        """
        if not getattr(delivery, "continuable", True):
            return
        channel = self._delivery_channel(delivery)
        channel_id = getattr(delivery, "channel_id", "") or ""
        if not channel or not channel_id:
            return
        bot = self._resolve_channel_bot(channel)
        if bot is None:
            return
        # Locate the bot's BotSessionManager across the adapter variants
        # (adapters expose it as ``_session``/``_session_mgr``, sometimes behind
        # an inner ``_adapter``) — same discovery the outbound-messenger wiring
        # uses so seeding reaches every shipped transport.
        session = None
        for holder in (bot, getattr(bot, "_adapter", None)):
            if holder is None:
                continue
            for attr in ("_session", "_session_mgr"):
                candidate = getattr(holder, attr, None)
                if candidate is not None:
                    session = candidate
                    break
            if session is not None:
                break
        if session is None:
            return
        try:
            from praisonai_bot.bots._mirror import mirror_to_session
            # An inbound reply from this chat resolves its session by the chat
            # id, so mirror under ``channel_id`` — byte-identical to the key the
            # reply will mint. Authorship decides the role (#5928): an agent
            # brief is an assistant turn, command/notice text a user turn.
            mirror_to_session(
                session,
                user_id=channel_id,
                message_text=text,
                source_label="cron",
                authored_by=authored_by,
            )
            logger.info(
                "Seeded continuable session for %s:%s", channel, channel_id,
            )
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("continuable seed failed for %s:%s: %s", channel, channel_id, e)

    async def _deliver_via_outbox(
        self, outbox: Any, router: Any, route: str, text: str, idem: str,
        category: Optional[str] = None, identity: Optional[str] = None,
        *, source: Optional[str] = None, conversation: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Deliver a scheduled result durably via the shared ``OutboundQueue``.

        Issue #3231: enqueue under the stable idempotency key ``idem`` first. The
        queue's ``UNIQUE`` constraint means a re-fired job (after a crash) is a
        no-op INSERT that resolves to the existing row; if that row already
        reached the terminal ``sent`` state the entry is skipped on drain, so the
        user never receives a duplicate. When the prior attempt was in-flight at
        crash time it is reconciled/re-sent per the outbox's at-least-once
        contract. The router stays the sender so the token-bucket throttle,
        dead-target suppression, and LRU still apply on top of durability.
        ``conversation`` lets the user reply to ``text`` once it is sent, now or
        from the queue (see :meth:`_seed_from_row`).

        Only this row is sent here. The scheduler tick sends the others, so a
        backlog for a slow channel does not hold up this delivery.
        """
        self._outbox_own_keys.add(idem)
        try:
            return await self._send_own_row(
                outbox, router, route, text, idem, category, identity, source, conversation,
            )
        finally:
            self._outbox_own_keys.discard(idem)

    async def _send_own_row(
        self, outbox: Any, router: Any, route: str, text: str, idem: str,
        category: Optional[str], identity: Optional[str], source: Optional[str],
        conversation: Optional[Dict[str, Any]] = None,
    ) -> bool:
        payload = {
            "text": text, "idempotency_key": idem, "category": category,
            "identity": identity, "source": source, "conversation": conversation,
        }
        try:
            await outbox.enqueue(idempotency_key=idem, target=route, payload=payload)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(
                "Outbox enqueue failed for %s, falling back to router: %s",
                route, e,
            )
            delivered = await router.deliver(
                route, text, idempotency_key=idem,
                category=category, identity=identity, _delivery_source=source,
            )
            if delivered:
                self._seed_from_row(payload)
            return delivered

        try:
            if not self._scheduler_ticks():  # nobody else sends the backlog
                await self._drain_scheduled_outbox()
            await self._drain_outbox(outbox, router, lambda row: row.idempotency_key == idem)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(
                "Outbox drain failed for %s, falling back to router: %s",
                route, e,
            )
            # The drain may have failed before reaching our row. Only report
            # success if the durable ledger confirms our own key already reached
            # the terminal ``sent`` state; otherwise the row stays non-terminal
            # and is re-delivered at-least-once on the next drain — do not
            # blind-re-send here, which would duplicate that pending row.
            return outbox.status_for(idem) == "sent"
        # Report the result of *this* delivery from the durable ledger, scoped to
        # our own key — never the aggregate drain count, which conflates
        # unrelated rows in the shared queue. ``"sent"`` covers both a fresh send
        # and a re-fired job whose original already landed (suppressed duplicate,
        # issue #3231); any other status is a genuine miss for this key.
        return outbox.status_for(idem) == "sent"

    def _seed_from_row(self, payload: Dict[str, Any]) -> None:
        """Let the user reply to a result that was just sent from the outbox.

        Rows of notices, and rows written by an older version, name no
        conversation. An error here must not reach the queue: the text is out,
        and a failed row would be sent again.
        """
        from praisonai_bot.bots.delivery import _read_channel_id

        try:
            target = payload.get("conversation")
            if not target:
                return
            bot = self._resolve_channel_bot(target["channel"])
            self._seed_continuable_session(
                SimpleNamespace(
                    channel=target["channel"],
                    channel_id=_read_channel_id(bot, target["channel_id"]),
                ),
                payload.get("text", ""), target.get("authored_by", "agent"),
            )
        except Exception as e:
            logger.warning("Could not add a sent result to its conversation: %s", e)

    def _scheduler_ticks(self) -> bool:
        return self._scheduler_task is not None and not self._scheduler_task.done()

    async def _drain_outbox(
        self, outbox: Any, router: Any, accept: Callable[[Any], bool],
    ) -> None:
        """Send every accepted row that is due, each under its own key."""
        # The sender must use each *row's own* idempotency key (carried in its
        # payload): a row sent under another key would poison the router's LRU,
        # so the row that owns the key is later suppressed as a duplicate and
        # lost. Fall back to the row's ``target`` for any legacy payload written
        # before this field existed.
        async def _send(target: str, payload: Dict[str, Any], checkpoint) -> bool:
            origin = kept_origin(router, target, payload)
            delivered = await router.deliver(
                "origin" if origin else target,
                payload.get("text", ""),
                origin,
                idempotency_key=payload.get("idempotency_key") or target,
                category=payload.get("category"),
                identity=payload.get("identity"),
                _outbox_progress=(payload, checkpoint),
                _delivery_source=payload.get("source"),
            )
            if delivered:
                self._seed_from_row(payload)
            return delivered

        from praisonai_bot.bots._delivery import _annotate_recovered_payload
        from praisonai_bot.scheduler._handoff import kept_origin

        # A send that a crash cut off may have arrived, so its repeat says so.
        await outbox.drain(
            _send, recovery_annotator=_annotate_recovered_payload,
            _checkpoint=True, _accept=accept,
        )

    async def _drain_scheduled_outbox(self) -> None:
        """Send results left by other processes and retry earlier failures.

        Channels are drained side by side, so a slow one holds up only itself.
        One that an earlier call still drains is skipped. The router logs failed
        sends. A result that another process keeps for a channel this gateway
        does not have, or has not started, is left alone, with all its attempts.
        """
        from praisonai_bot.scheduler._handoff import kept_target, outbox_path

        def channel_of(row: Any) -> str:
            return row.target.split(":", 1)[0].lower()

        async def drain(channel: str) -> None:
            if channel in self._outbox_busy_channels:
                return
            self._outbox_busy_channels.add(channel)
            try:
                await self._drain_outbox(
                    outbox, router,
                    lambda row: channel_of(row) == channel
                    and row.idempotency_key not in self._outbox_own_keys
                    and (kept_target(row.payload) is None
                         or getattr(self._resolve_channel_bot(channel), "is_running", False)),
                )
            except Exception:
                logger.exception("Could not send queued scheduled results to %s", channel)
            finally:
                self._outbox_busy_channels.discard(channel)

        try:
            if self._scheduled_outbox is None and not outbox_path().exists():
                return
            router, outbox = self.delivery_router, self.scheduled_outbox
            if router is None or outbox is None:
                return
            channels = {channel_of(row) for row in outbox._get_pending_entries()}
            await asyncio.gather(*map(drain, channels))
        except Exception:
            logger.exception("Could not send queued scheduled results")

    def _build_run_policy(self) -> Optional[Any]:
        """Construct the unattended-run safety policy for scheduled jobs.

        Returns a ``RunPolicy`` with fail-closed defaults (deliver-on-failure,
        prompt scan, denied toolsets) so scheduled runs are protected out of the
        box. Optional ``gateway.yaml`` overrides live under a ``scheduler:``
        block (``deliver_on_failure``, ``denied_toolsets``, ``audit_dir``).
        Returns ``None`` only when the wrapper policy module is not co-installed,
        preserving today's no-policy behaviour in that minimal deployment.
        """
        try:
            from praisonai.scheduler.run_policy import (
                DEFAULT_DENIED_TOOLSETS,
                RunPolicy,
            )
        except ImportError as e:  # pragma: no cover - wrapper not co-installed
            logger.debug("RunPolicy unavailable, scheduler runs unguarded: %s", e)
            return None

        cfg = (self._loaded_config or {}).get("scheduler", {}) or {}
        if not isinstance(cfg, dict):
            # A malformed (e.g. hot-reloaded) ``scheduler:`` block must not
            # kill the tick loop — fall back to the fail-closed defaults.
            logger.warning(
                "Ignoring non-mapping 'scheduler:' config (%s); using defaults",
                type(cfg).__name__,
            )
            cfg = {}
        denied = cfg.get("denied_toolsets")
        denied_toolsets = (
            set(denied) if isinstance(denied, (list, tuple, set))
            else set(DEFAULT_DENIED_TOOLSETS)
        )
        return RunPolicy(
            deliver_on_failure=bool(cfg.get("deliver_on_failure", True)),
            scan_assembled_prompt=bool(cfg.get("scan_prompt", True)),
            denied_toolsets=denied_toolsets,
            audit_dir=cfg.get("audit_dir"),
        )

    def _load_declarative_schedules(self, config: dict) -> None:
        """Load a config's ``schedules:`` block into the shared store (#4913).

        Coerces each declared recurring agent→channel delivery into a core
        ``ScheduleJob`` and upserts it (idempotent on a stable id) so it fires
        through the existing scheduler tick + delivery loop. Best-effort — a
        missing scheduler package or a malformed entry never aborts startup.
        """
        try:
            from praisonaiagents.scheduler import get_default_store
            from praisonai_bot.scheduler import load_schedules_into_store
        except ImportError as e:
            logger.debug("Declarative schedules unavailable, skipping: %s", e)
            return
        try:
            load_schedules_into_store(config, get_default_store())
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to load declarative schedules: %s", e)

    def is_session_busy(self, session_id: str) -> bool:
        """Report queued, admitted or running work for a scheduled delivery."""
        session = self._sessions.get(session_id)
        return session_id in self._active_turns or bool(session and (
            session._is_executing or session._inflight_unstarted or not session._inbox.empty()
        ))

    def seconds_since_activity(self, session_id: str) -> Optional[float]:
        """Return seconds since the target's last conversation message."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        # The connection clock also advances on PING/PONG and metadata updates.
        # Use message timestamps so a healthy connection can still be idle.
        messages = session.get_messages(limit=1)
        last_message = messages[0].timestamp if messages else session.created_at
        return max(0.0, time.time() - last_message)

    def _scheduled_delivery_activity(self, delivery: "DeliveryTarget") -> "SessionActivityProtocol":
        """Scope a legacy idle check to the same channel route used for delivery."""
        from praisonai_bot.bots.botos import BotOS

        channel = self._delivery_channel(delivery)
        chat_id = str(delivery.channel_id) if delivery.channel_id is not None else ""
        if not channel or not chat_id:
            return self
        bot = self._resolve_channel_bot(channel)
        if bot is None:
            return self
        manager = BotOS._find_session_manager(bot)
        activity = getattr(manager, "_delivery_activity", None)
        if not callable(activity):
            return self
        channel_name = next(name for name, candidate in self._channel_bots.items() if candidate is bot)
        adapter = getattr(bot, "_adapter", None) or bot
        storage_account = getattr(getattr(adapter, "config", None), "account", None) or "default"
        route_account = _routing_bot_account(bot)
        thread_id = str(delivery.thread_id) if delivery.thread_id is not None else ""
        native_chat_id, native_thread_id = chat_id, thread_id
        if thread_id and type(adapter).__name__ == "DiscordBot":
            # Discord ingress uses the thread's own channel ID for storage.
            native_chat_id, native_thread_id = thread_id, ""
        # Outbound routes have no peer, role or guild facts. Include possible
        # profiles only when the known channel, account and thread match.
        profiles = {
            binding.profile.strip()
            for binding in self._routing_bindings.get(channel_name, ())
            if binding.profile
            and binding.channel_id in (None, native_chat_id)
            and binding.thread_id in (None, thread_id)
            and binding.account in (None, route_account)
        }
        session_id = delivery.session_id
        native_busy, native_gap = activity(
            session_id, native_chat_id, native_thread_id, storage_account, profiles,
        )
        gaps = [native_gap, self.seconds_since_activity(session_id)]
        if thread_id and self._is_telegram_bot(bot):
            # Gateway polling stores Telegram topic turns under the chat key.
            # Keep observing those existing keys alongside thread-aware activity.
            chat_busy, chat_gap = activity(session_id, chat_id, "", storage_account, profiles)
            native_busy = native_busy or chat_busy
            gaps.append(chat_gap)
        return _DeliverySessionActivity(
            native_busy or self.is_session_busy(session_id),
            min((gap for gap in gaps if gap is not None), default=None),
        )

    def _start_scheduler_tick(self, interval: float = 15.0) -> None:
        """Start a background task that polls the scheduler for due jobs.

        Creates a ``ScheduledAgentExecutor`` wired to:
        - a ``ScheduleRunner`` with the canonical default store
        - this gateway's agent registry for resolution
        - ``_deliver_scheduled_result`` for outbound delivery
        - a default ``RunPolicy`` so unattended runs are guarded
        """
        async def _run():
            try:
                from praisonaiagents.scheduler import (
                    ScheduleRunner,
                    get_default_store,
                )
                from praisonai_bot.scheduler.executor import ScheduledAgentExecutor
            except ImportError as e:
                logger.warning(
                    "Scheduler dependencies not available, skipping tick: %s", e,
                )
                return

            store = get_default_store()
            runner = ScheduleRunner(store)

            from ..bots._defaults import mark_served_to_others

            mark_served_to_others()  # a job may come from someone who writes to the bot

            def _resolve_agent(agent_id):
                # Without an id: the first registered agent
                return self._agents.get(agent_id) if agent_id else next(iter(self._agents.values()), None)

            executor = ScheduledAgentExecutor(
                runner=runner,
                agent_resolver=_resolve_agent,
                delivery_handler=self._deliver_scheduled_result,
                session_activity=self,
                _delivery_activity=self._scheduled_delivery_activity,
                run_policy=self._build_run_policy(),
            )
            # Refresh the policy each tick from the (possibly hot-reloaded)
            # config so a live change to the ``scheduler:`` block — delivery,
            # prompt scan, denied toolsets, audit dir — applies on the next tick
            # without a process restart. ``_build_run_policy`` reads the current
            # ``_loaded_config``; rebuilding is cheap (a small dataclass) and
            # keeps a long-lived gateway from pinning stale unattended-run
            # settings. Falls back to ``run_loop`` when the executor predates
            # per-tick policy refresh.
            # A tick that raises (store I/O such as EMFILE on the lock file, a
            # bad config) is logged and retried with capped backoff instead of
            # ending the task — otherwise scheduling would silently stop for
            # good while chat channels keep the gateway looking healthy.
            failures = 0
            # The outbox is drained beside the jobs, never before them: a send
            # that waits for a timeout must not delay a job, nor a long job a send.
            drains: Set[asyncio.Task] = set()

            async def _send_kanban_outcomes() -> None:
                try:
                    from .kanban_delivery import deliver_outcomes

                    await deliver_outcomes(self)
                except Exception:
                    logger.exception("Could not send kanban outcomes")

            async def _keep_draining() -> None:
                kanban: Optional[asyncio.Task] = None
                while True:
                    task = asyncio.create_task(self._drain_scheduled_outbox())
                    drains.add(task)
                    task.add_done_callback(drains.discard)
                    if kanban is None or kanban.done():  # never two at the same time
                        kanban = asyncio.create_task(_send_kanban_outcomes())
                        drains.add(kanban)
                        kanban.add_done_callback(drains.discard)
                    await asyncio.sleep(interval)

            drainer = asyncio.create_task(_keep_draining())
            try:
                while True:
                    try:
                        executor._run_policy = self._build_run_policy()
                        estop = getattr(self, "_estop", None)
                        # Else the jobs stay due: a job claimed while the shutdown
                        # waits on an approval would be cut and its run lost.
                        if (estop is None or not estop.is_engaged()) and not getattr(
                            self, "_shutdown_draining", False
                        ):
                            await executor.tick_all()
                        failures = 0
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        failures += 1
                        logger.exception(
                            "Scheduler tick failed (%d in a row)", failures,
                        )
                    await asyncio.sleep(
                        min(interval * 2 ** min(failures, 10), 300.0) if failures
                        else interval
                    )
            except asyncio.CancelledError:
                pass
            finally:
                for task in (drainer, *drains):
                    task.cancel()

        self._scheduler_task = asyncio.create_task(_run())
        logger.info("Scheduler tick started (interval=%ss)", interval)
    
    async def _start_session_cleanup(self) -> None:
        """Start periodic cleanup of expired sessions."""
        if not self._session_store:
            return  # No cleanup needed without persistence
        
        async def _cleanup():
            while self._is_running:
                try:
                    await asyncio.sleep(3600)  # Check hourly
                    
                    # Clean up expired session TTLs
                    current_time = time.time()
                    expired_sessions = [
                        sid for sid, expiry in self._session_ttls.items()
                        if expiry < current_time
                    ]
                    
                    for sid in expired_sessions:
                        try:
                            # Remove from TTL tracking
                            self._session_ttls.pop(sid, None)
                            
                            if self._portals is not None:  # also an evicted one
                                self._portals.close_session(sid)

                            # Delete from persistent store
                            if self._session_store:
                                self._session_store.delete_session(sid)
                                logger.info(f"Expired session removed from store: {sid}")
                        except Exception as e:
                            logger.warning(f"Failed to cleanup expired session {sid}: {e}")
                            
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.error(f"Session cleanup error: {e}")
        
        self._cleanup_task = asyncio.create_task(_cleanup())
        logger.info("Session cleanup task started (interval=1h)")

    # ── Restart continuation (Issue #3379) ───────────────────────────

    def _load_persisted_session_data(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest persisted ``session_data`` snapshot for a session.

        Mirrors the snapshot lookup in :meth:`create_session`: the newest
        ``system`` message carrying a ``session_data`` metadata blob wins.
        Returns ``None`` when unavailable.
        """
        if not self._session_store:
            return None
        try:
            session_obj = self._session_store.get_session(session_id)
        except Exception:
            return None
        session_data = None
        for msg in getattr(session_obj, "messages", []) or []:
            meta = getattr(msg, "metadata", None) or {}
            if getattr(msg, "role", None) == "system" and "session_data" in meta:
                session_data = meta["session_data"]
        return session_data

    @staticmethod
    def _channel_target_for(data: Dict[str, Any]) -> Optional[str]:
        """Resolve the ``"channel:target"`` origin for a persisted session.

        Issue #3379: prefer the explicit ``channel_target`` set via
        :meth:`GatewaySession.set_channel_target`. When it is absent (e.g. a
        session persisted before the origin was recorded, or one whose ingress
        never called the setter), fall back to the already-persisted
        ``client_id`` when it *itself* encodes a ``"channel:target"`` origin —
        the same convention the hook/scheduled delivery path (``deliver_to``)
        uses. This keeps the field a live consumer of existing state rather than
        dead code, without adding a new ingress parameter. Returns ``None`` for
        direct-client sessions (no channel origin to notify).
        """
        explicit = data.get("channel_target")
        if explicit:
            return explicit
        client_id = data.get("client_id")
        if isinstance(client_id, str) and ":" in client_id:
            channel, target = (p.strip() for p in client_id.split(":", 1))
            if channel and target:
                return f"{channel}:{target}"
        return None

    async def _resume_interrupted_turns(self) -> int:
        """Re-drive turns interrupted by a restart and notify their channels.

        Issue #3379: on boot — before serving new traffic — scan persisted
        sessions for an in-flight turn (``is_executing`` or a non-empty
        ``pending_inbox``) that a previous process lost. For each such session
        that carries a ``channel_target`` origin, deliver an exactly-once,
        idempotent "interrupted — resuming" notice through the existing durable
        outbox path (:meth:`_deliver_hook_reply`, whose idempotency key survives
        restart) and re-drive the turn when the agent is available.

        Idempotency is keyed on ``(session_id, event_cursor)`` — the ``run_epoch``
        of the interrupted turn — so a boot that repeats (crash loop) notifies at
        most once per interruption. A no-op without a durable session store.
        """
        store = self._session_store
        if not store:
            return 0
        lister = getattr(store, "list_sessions", None)
        if not callable(lister):
            return 0
        # The store's ``list_sessions`` defaults to the 50 most-recent sessions
        # (see DefaultSessionStore). A boot-time continuation scan must not
        # silently drop interrupted turns beyond that window, so request a large
        # explicit cap. Fall back to the no-arg form for stores whose signature
        # does not accept ``limit``.
        try:
            summaries = lister(limit=1_000_000)
        except TypeError:
            try:
                summaries = lister()
            except Exception:
                logger.exception(
                    "Failed to list sessions for restart continuation"
                )
                return 0
        except Exception:
            logger.exception("Failed to list sessions for restart continuation")
            return 0

        resumed = 0
        for summary in summaries or []:
            sid = summary.get("session_id") if isinstance(summary, dict) else summary
            if not sid:
                continue
            data = self._load_persisted_session_data(sid)
            if not data:
                continue
            interrupted = bool(data.get("is_executing")) or bool(
                data.get("pending_inbox")
            )
            if not interrupted:
                continue
            channel_target = self._channel_target_for(data)
            if not channel_target:
                # Direct-client session: it resumes on reconnect (existing
                # inbox replay). No server-initiated channel notice to emit.
                continue

            # Exactly-once notice keyed on the interrupted turn's run epoch
            # (event_cursor). ``_deliver_hook_reply`` already folds this key into
            # the durable outbox so a repeated boot does not re-notify.
            run_epoch = data.get("event_cursor", 0)
            notice = (
                "I was interrupted by a restart - resuming your request. "
                "If you don't get a reply shortly, please resend."
            )
            try:
                await self._deliver_restart_notice(
                    channel_target, notice, sid, run_epoch,
                )
            except Exception:
                logger.exception(
                    "Failed to deliver restart notice for session %s", sid,
                )

            # Best-effort re-drive: rehydrate the session and restart its queue
            # if the agent is still registered. Where re-drive is unsafe (no
            # agent), the notice above already asked the user to resend.
            try:
                agent_id = data.get("agent_id")
                agent = self._agents.get(agent_id) if agent_id else None
                if agent is not None:
                    session = GatewaySession.from_dict(
                        data, self.config.session_config.max_messages,
                    )
                    session._is_active = True
                    self._sessions[sid] = session
                    if not session._inbox.empty():
                        if not session._is_executing:
                            session.mark_executing(True)
                        asyncio.create_task(
                            self._run_session_queue(session, agent, session.client_id)
                        )
            except Exception:
                logger.exception("Failed to re-drive interrupted session %s", sid)

            resumed += 1

        if resumed:
            logger.info("Resumed %d interrupted turn(s) on boot", resumed)
        return resumed

    async def _deliver_restart_notice(
        self, channel_target: str, text: str, session_id: str, run_epoch: int,
    ) -> bool:
        """Deliver a restart-continuation notice exactly-once to a channel.

        Reuses the durable delivery router with an idempotency key scoped to
        ``(session_id, run_epoch)`` so a repeated boot (crash loop) notifies the
        originating channel at most once per interruption.
        """
        if ":" not in channel_target:
            logger.warning(
                "channel_target '%s' must be 'channel:target'; skipping notice",
                channel_target,
            )
            return False
        channel, target = [p.strip() for p in channel_target.split(":", 1)]
        idem = f"restart:{session_id}:{run_epoch}"
        router = self.delivery_router
        if router is not None:
            return await router.deliver(
                f"{channel}:{target}", text, idempotency_key=idem,
            )
        # Fallback: router unavailable — best-effort bare send (no dedup).
        bot = self.get_channel_bot(channel)
        if bot is None:
            for name, b in self._channel_bots.items():
                if name.lower() == channel.lower():
                    bot = b
                    break
        if bot is None:
            logger.warning("No channel bot '%s' for restart notice", channel)
            return False
        try:
            await bot.send_message(target, text)
            return True
        except Exception as e:  # noqa: BLE001
            logger.error("Restart notice to %s:%s failed: %s", channel, target, e)
            return False

    async def _recover_orphaned_runs(self) -> int:
        """Reconcile durable-ledger runs left in flight by a crashed process.

        Issue #3881: the core :class:`~praisonaiagents.runs.SQLiteRunLedger`
        ships ``recover_orphans`` but nothing wired it into the gateway, so a
        run left ``running`` when the process died was lost silently. On boot we
        now open the ledger, mark every still-active run ``LOST`` with a terminal
        outcome, and wake its origin channel/thread through the same durable,
        exactly-once delivery path the restart notice uses — so an interrupted
        run ends in a *recorded* outcome and a *visible* user-facing message,
        not silence.

        Best-effort and default-safe: a no-op when core lacks the ledger or the
        ledger DB does not exist yet, so gateways that never used the ledger are
        unaffected. Idempotency is keyed on the ``run_id`` so a crash loop
        notifies at most once per interrupted run.
        """
        ledger = self._open_run_ledger()
        if ledger is None:
            return 0
        try:
            try:
                lost = ledger.recover_orphans()
            except Exception:
                logger.exception("run ledger recover_orphans failed on boot")
                return 0
            recovered = 0
            mark_delivered = getattr(ledger, "mark_delivered", None)
            for record in lost or []:
                channel_target = self._channel_target_for_run(record)
                if not channel_target:
                    # No route to wake: mark delivered so the ledger does not
                    # re-surface an undeliverable run on every subsequent boot.
                    if callable(mark_delivered):
                        try:
                            mark_delivered(record.run_id)
                        except Exception:  # pragma: no cover - defensive
                            logger.exception(
                                "mark_delivered failed for run %s",
                                record.run_id,
                            )
                    continue
                outcome = record.terminal_outcome or "run interrupted by restart"
                notice = (
                    "A background run was interrupted by a restart and could "
                    f"not be recovered ({outcome}). Please resend your request."
                )
                ok = False
                try:
                    ok = await self._deliver_lost_run_notice(
                        channel_target, notice, record.run_id,
                    )
                except Exception:
                    logger.exception(
                        "Failed to notify origin for lost run %s", record.run_id,
                    )
                # Exactly-once: only mark delivered once the notice actually
                # landed (or was durably enqueued). A failed/raising delivery
                # leaves ``delivered = 0`` so recover_orphans retries it on the
                # next boot instead of dropping the user's wake-back forever.
                if ok:
                    if callable(mark_delivered):
                        try:
                            mark_delivered(record.run_id)
                        except Exception:  # pragma: no cover - defensive
                            logger.exception(
                                "mark_delivered failed for run %s",
                                record.run_id,
                            )
                    recovered += 1
            if recovered:
                logger.info(
                    "Recovered %d orphaned ledger run(s) on boot", recovered,
                )
            return recovered
        finally:
            close = getattr(ledger, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - defensive
                    pass

    async def _deliver_lost_run_notice(
        self, channel_target: str, text: str, run_id: str,
    ) -> bool:
        """Notify a lost run's origin *durably*, surviving a not-ready transport.

        Issue #3881 (review): a run reconciled by ``recover_orphans`` is already
        terminal ``LOST`` and is never returned by a later boot's scan, so the
        one notice we owe the user must not depend on the origin transport being
        ready *this* boot. ``_deliver_restart_notice`` routes through the
        ``DeliveryRouter`` whose dedup is a per-process LRU — a boot-time send to
        a not-yet-connected channel returns ``False`` and the notice is lost for
        good.

        So we enqueue into the same durable SQLite ``scheduled_outbox`` the
        scheduled-result path uses (:meth:`_deliver_via_outbox`) under a stable
        ``run-recovery:{run_id}`` key *before* attempting delivery. A boot-time
        miss leaves a pending row that drains on the next boot; the ``UNIQUE``
        key makes a crash-loop notify at most once. When no durable outbox or
        router is available we fall back to the best-effort restart-notice path
        so older/embedded gateways still emit *something*.
        """
        router = self.delivery_router
        outbox = self.scheduled_outbox
        if router is not None and outbox is not None:
            if ":" not in channel_target:
                logger.warning(
                    "channel_target '%s' must be 'channel:target'; skipping "
                    "lost-run notice", channel_target,
                )
                return False
            idem = f"run-recovery:{run_id}"
            return await self._deliver_via_outbox(
                outbox, router, channel_target, text, idem,
            )
        # No durable outbox (older/embedded gateway): best-effort exactly-once
        # in-process notice keyed on the run id.
        return await self._deliver_restart_notice(
            channel_target, text, f"run:{run_id}", 0,
        )

    def _open_run_ledger(self) -> Optional[Any]:
        """Open the durable run ledger, or ``None`` when it is unavailable.

        Lazy-imported so the SQLite/core cost is only paid on boot recovery and
        so an older core without the ledger degrades to a no-op. When no ledger
        DB exists yet (no run was ever recorded) there is nothing to recover, so
        this returns ``None`` rather than creating an empty database.
        """
        try:
            from praisonaiagents.runs import SQLiteRunLedger
            from praisonaiagents.paths import get_runs_dir
        except Exception as exc:  # pragma: no cover - old/absent core
            logger.debug("run ledger unavailable for boot recovery: %s", exc)
            return None
        try:
            db_path = get_runs_dir() / "ledger.db"
            if not db_path.exists():
                return None
            return SQLiteRunLedger(str(db_path))
        except Exception:
            logger.exception("Failed to open run ledger for boot recovery")
            return None

    @staticmethod
    def _channel_target_for_run(record: Any) -> Optional[str]:
        """Resolve the ``"channel:target"`` origin for a ledger ``RunRecord``.

        Mirrors :meth:`_channel_target_for` for persisted sessions: prefer the
        recorded ``channel`` (routing to ``thread_id`` when present), else fall
        back to a ``channel`` that itself already encodes ``"channel:target"``.
        Returns ``None`` for runs with no channel origin to notify.
        """
        channel = getattr(record, "channel", "") or ""
        thread_id = getattr(record, "thread_id", None)
        if channel and thread_id:
            return f"{channel}:{thread_id}"
        if channel and ":" in channel:
            head, tail = (p.strip() for p in channel.split(":", 1))
            if head and tail:
                return f"{head}:{tail}"
        return None

    # ── Multi-bot lifecycle ───────────────────────────────────────────

    @staticmethod
    def _substitute_env_vars(value: str) -> str:
        """Replace ``${VAR_NAME}`` patterns with environment variable values.

        Previously, missing env vars returned the literal ``${VAR_NAME}`` which
        caused downstream APIs (e.g. Telegram) to receive a broken token
        string and fail with opaque 404s. We now substitute missing vars with
        an **empty string** so the schema validator's required-field checks
        (e.g. ``token`` must be truthy) trip cleanly instead.
        """
        if not isinstance(value, str):
            return value
        def _replacer(match):
            var_name = match.group(1)
            env_val = os.environ.get(var_name)
            if env_val is None:
                logger.warning(
                    f"Environment variable {var_name} not set "
                    f"— substituting empty string. "
                    f"Run `praisonai onboard` or set it in ~/.praisonai/.env."
                )
                return ""
            return env_val
        return re.sub(r'\$\{([^}]+)\}', _replacer, value)

    @classmethod
    def load_gateway_config(
        cls, config_path: Union[str, Mapping[str, Any], MultiChannelGatewayConfig]
    ) -> Dict[str, Any]:
        """Load and parse a gateway configuration.

        Performs environment variable substitution on all string values.

        Args:
            config_path: Path to a gateway.yaml file, an in-memory mapping
                with the same shape, or a ``MultiChannelGatewayConfig``. The
                in-memory forms run the same migration and validation as a
                file and are not modified. Of a typed config's ``gateway``,
                the result holds only the run limits that are not defaults.

        Returns:
            Parsed configuration dictionary with env vars resolved.
        """
        if isinstance(config_path, MultiChannelGatewayConfig):
            config_path = _typed_config_to_mapping(config_path)
        if isinstance(config_path, Mapping):
            import copy

            raw = copy.deepcopy(dict(config_path))
            config_path = "<in-memory config>"
        else:
            from praisonai_bot.bots._config_compose import load_config_to_run

            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Gateway config not found: {config_path}")

            raw = load_config_to_run(config_path)

        if not raw or not isinstance(raw, dict):
            raise ValueError(f"Invalid gateway config: {config_path}")

        # ── Canonical schema validation (issue #3018) ──────────────
        # Route through the single, registry-aware validator that the ``bot``
        # CLI already uses instead of a second hand-rolled allowlist. This
        # migrates legacy config shapes (single-bot / BotOS / string
        # allowed_users) and *fails closed* on an unknown/typo'd platform
        # rather than emitting a warning and starting a channel that will
        # silently never run. Validation reads the platform registry
        # (built-ins + entry-point-discovered + ``register_platform()``), so
        # plugin channels validate on the runtime path too. Unknown-platform
        # and missing-token failures raise ``ValueError`` here, which the CLI
        # maps to the fatal-config exit code (78) so supervisors don't
        # crash-loop.
        from praisonai_bot.bots._channel_access import channel_platform, whatsapp_mode
        from praisonai_bot.bots._config_schema import (
            migrate_legacy_config,
            validate_gateway_config,
        )

        def _resolve(obj):
            if isinstance(obj, str):
                return cls._substitute_env_vars(obj)
            if isinstance(obj, dict):
                return {k: _resolve(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_resolve(v) for v in obj]
            return obj

        migrated = migrate_legacy_config(raw)

        # ── Gateway-runtime required-section contract ──────────────
        # The canonical schema treats ``agent``/``agents`` and per-channel
        # ``token`` as optional (it serves the ``bot`` CLI's looser shapes).
        # The gateway *runtime*, however, needs an ``agents`` map to build
        # agents from, a ``channels`` map to start adapters, and a token per
        # channel (except tokenless platforms). Enforce those here — on the
        # *pre-substitution* config so a channel with **no** ``token`` key
        # fails closed, while a ``${VAR}`` that resolves to empty is left for
        # ``start_channels()`` to skip (regression guard, PR #3019 review).
        # Platform/typo fail-closed is still delegated to the canonical
        # validator below (single source of truth for the registry).
        errors: list[str] = []
        agents_cfg = migrated.get("agents")
        if not agents_cfg:
            errors.append("Missing required 'agents' section")
        elif not isinstance(agents_cfg, dict):
            errors.append("'agents' must be a non-empty dictionary")

        channels_cfg = migrated.get("channels")
        if not channels_cfg:
            errors.append(
                "Missing required 'channels' section (to run without a "
                "messaging app, add 'channels: {local: {}}' for the terminal)"
            )
        elif not isinstance(channels_cfg, dict):
            errors.append("'channels' must be a non-empty dictionary")
        else:
            _tokenless = {"email", "agentmail", "signal", "local", "webhook"}
            for cname, cdef in channels_cfg.items():
                if not isinstance(cdef, dict):
                    continue
                platform = channel_platform(cname, cdef, _resolve)
                is_wa_web = platform == "whatsapp" and whatsapp_mode({
                    "mode": _resolve(cdef.get("mode")),
                    "whatsapp_mode": _resolve(cdef.get("whatsapp_mode")),
                }) == "web"
                if (
                    "token" not in cdef
                    and platform not in _tokenless
                    and not is_wa_web
                ):
                    errors.append(
                        f"Channel '{cname}' missing 'token' "
                        "(use ${ENV_VAR} syntax for env vars)"
                    )

        if errors:
            raise ValueError(
                f"Gateway config validation failed ({config_path}):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

        # Resolve ``${VAR}`` *before* validation so the schema sees literal
        # values, not placeholders. This loader owns env resolution and maps an
        # unset var to an empty string (``_substitute_env_vars``); doing it up
        # front means an unset token for a currently-unused channel stays an
        # empty string that ``start_channels()`` skips, instead of tripping the
        # schema's ``${VAR}``-token validator and aborting the whole gateway
        # (regression guard, PR #3019 review). Platform-typo fail-closed still
        # applies — that check keys off the platform *name*, not the token.
        raw = _resolve(migrated)
        # Expand ``group:<name>`` references against top-level
        # ``access_groups`` (Issue #5775) so every channel admits from one
        # authoritative definition. Unknown groups / cycles fail closed here.
        access_groups = raw.get("access_groups") or {}
        if access_groups and not isinstance(access_groups, dict):
            raise ValueError(
                f"Gateway config validation failed ({config_path}):\n"
                "  - 'access_groups' must be a mapping of name -> list of ids"
            )
        for cname, cdef in (raw.get("channels") or {}).items():
            if not isinstance(cdef, dict):
                continue
            for key in ("allowed_users", "allowlist", "blocklist"):
                # Only touch core when groups are in play, so configs without
                # them keep loading on older praisonaiagents releases.
                if cdef.get(key) and (access_groups or "group:" in str(cdef[key])):
                    from praisonaiagents.bots.admission import expand_access_groups

                    try:
                        # [""]: the list was written but names nobody. In a
                        # blocklist, a group without members blocks nobody.
                        empty = key == "blocklist" and "group:" in str(cdef[key])
                        cdef[key] = expand_access_groups(cdef[key], access_groups) or (
                            [] if empty else [""])
                    except ValueError as exc:
                        raise ValueError(
                            f"Gateway config validation failed ({config_path}):\n"
                            f"  - channels.{cname}.{key}: {exc}"
                        ) from exc
        # Validate (raises ValueError on unknown platform / no channels). Env
        # substitution already happened above, so skip the schema's own.
        validated = validate_gateway_config(raw, apply_env_substitution=False)
        # The schema normalises legacy single-bot (top-level platform/token)
        # and BotOS (``platforms:``) shapes into a ``channels`` dict, resolves
        # the effective ``platform`` name, and wires plugin descriptor env
        # fallbacks / required fields (Issue #2801). Merge those validated
        # channel fields back so the runtime — which reads ``channels`` from
        # this dict — starts adapters with the same fully-resolved settings the
        # ``bot`` command sees. User-supplied raw values win; validator-derived
        # fields only fill gaps (PR #3019 review: existing ``channels:`` configs
        # previously lost descriptor-populated fields).
        if validated.channels:
            raw_channels = raw.get("channels")
            if not isinstance(raw_channels, dict):
                raw_channels = {}
            # Credential fields the schema resolves from a secret-reference form
            # (Issue #3102). When the raw value is a ``{source, id}`` reference,
            # the validator has already resolved it to a plaintext string; that
            # resolved value must win so the adapter never receives the raw,
            # unresolved dict (which would e.g. break WhatsApp verify_token).
            _secret_fields = ("token", "app_token", "verify_token")
            file_default = (raw.get("routing") or {}).get("default")
            merged: Dict[str, Any] = {}
            for name, channel in validated.channels.items():
                validated_fields = channel.model_dump(exclude_none=True)
                existing = raw_channels.get(name)
                if isinstance(existing, dict):
                    merged[name] = {**validated_fields, **existing}
                    for key, val in validated_fields.items():
                        if existing.get(key) in (None, "") or key in (
                            "unknown_user_policy", "mode", "platform"
                        ):
                            merged[name][key] = val
                        # A resolved secret string always wins over a raw
                        # secret-reference dict so adapters get the value.
                        elif (
                            key in _secret_fields
                            and isinstance(existing.get(key), dict)
                        ):
                            merged[name][key] = val
                        # The switches are used as the schema read them: ``streaming:
                        # true`` became a block, and ``stt: 0`` became ``False``.
                        elif key in ("streaming", "stt", "voice") and isinstance(
                                existing.get(key), (bool, str, int)):
                            merged[name][key] = val
                else:
                    merged[name] = validated_fields
                if merged[name].get("bindings") or cls._named_routes(merged[name]):
                    continue  # bindings can limit tools: the rest needs a written default
                # Who may answer a channel without routes, best first. The gateway
                # chooses: only it knows the agents that Python code registered.
                merged[name]["_default_agents"] = order = []
                for agent_id in (file_default, "default", next(iter(agents_cfg))):
                    order.append(agent_id)
                    if agent_id in agents_cfg:
                        break
            display = raw.get("display")
            if isinstance(display, dict) and display:
                from praisonai_bot.bots._registry import resolve_adapter
                from praisonai_bot.bots._streaming import channel_streaming_defaults

                # Materialize defaults on each affected channel so a display
                # edit is picked up by the normal per-channel reload diff.
                for name, channel in merged.items():
                    platform = channel.get("platform") or name
                    defaults = channel_streaming_defaults(
                        platform, channel.get("streaming"), display={"display": display},
                    )
                    if defaults is None:
                        continue
                    try:
                        adapter = resolve_adapter(platform)
                    except ValueError:
                        logger.debug("Display policy skipped for unresolved channel %r", platform)
                        continue
                    if callable(getattr(adapter, "configure_streaming", None)):
                        channel["streaming"] = defaults
            raw["channels"] = merged

        return raw

    @staticmethod
    def _config_bool(value: Any, default: bool = False) -> bool:
        """Coerce a YAML/env config value to a bool, honouring string forms.

        Environment substitution (e.g. ``durable_runs: ${DURABLE}``) yields
        strings, so ``"false"``/``"0"``/``"no"``/``"off"`` must disable the flag
        rather than being truthy under ``bool("false")``. Unknown/empty values
        fall back to ``default``.
        """
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            token = value.strip().lower()
            if token in ("1", "true", "yes", "on"):
                return True
            if token in ("0", "false", "no", "off", ""):
                return False
            return default
        return bool(value)

    def _durable_store_present(self, gw_cfg: Dict[str, Any]) -> bool:
        """Whether the *effective* session store is durable (persisted).

        Sessions persist by default (``persist: true``, ``store: sqlite`` —
        :class:`SessionConfig`), so the durable store the journal-backed resume
        needs is normally present out of the box. But :meth:`_build_session_store`
        degrades to in-memory sessions (``self._session_store is None``) when a
        persistent store cannot be initialised — e.g. an absent/read-only home
        dir. In that case there is no journal to resume against, so durable runs
        must *not* auto-enable. We therefore consult the instantiated store, not
        just the ``session.persist`` intent, so a silent fallback doesn't leave
        ``ExecutionConfig(durable=True)`` recording against in-memory sessions.
        """
        return self._session_store is not None

    def _durable_runs_from_config(self, cfg: Optional[Dict[str, Any]]) -> bool:
        """Return whether gateway turns should run crash-safe (journal-backed).

        Issue #4216: a gateway restart mid-turn must resume *crash-safely* by
        default. Sessions are already durable by default, and the gateway
        already attempts resume on boot — so the safe, journal-backed path is
        auto-enabled when a durable session store is present, replacing the old
        unsafe re-drive that re-executed side-effecting tools and re-billed the
        model. Two explicit, zero-overhead escape hatches opt back out:

          * ``gateway.durable_runs: false`` — the operator turns it off; or
          * ``gateway.reliability: "off"`` — the immediate-teardown posture that
            already opts out of the gateway's safety defaults.

        An explicit ``gateway.durable_runs`` (Issue #4028) always wins over the
        auto-default. Individual agents may still override via a per-agent
        ``durable`` key. Absent an explicit choice, the auto-default follows the
        *effective* session store (see :meth:`_durable_store_present`): if the
        persistent store degraded to in-memory, there is no journal to resume
        against and durable runs stay off.
        """
        if not isinstance(cfg, dict):
            return self._durable_store_present({})
        gw_cfg = cfg.get("gateway", {})
        if not isinstance(gw_cfg, dict):
            gw_cfg = {}

        # An explicit operator choice always wins (both directions).
        explicit = gw_cfg.get("durable_runs")
        if explicit is not None:
            return WebSocketGateway._config_bool(explicit, True)

        # ``reliability: "off"`` is the documented immediate-teardown posture;
        # keep durable runs off there for the zero-overhead path.
        reliability = gw_cfg.get("reliability")
        if isinstance(reliability, str) and reliability.strip().lower() == "off":
            return False

        # Auto-enable when the effective session store is durable (the default).
        return self._durable_store_present(gw_cfg)

    def _register_rooms_from_config(self, rooms_cfg: Optional[Dict[str, Any]]) -> None:
        """Register each ``rooms.<name>`` roster as a ``room:<name>`` route target.

        Issue #5768: a room is agent-shaped (see ``bots._room.GatewayRoom``), so
        binding ``routes: {group: room:standup}`` resolves it through the same
        agent registry and session/delivery path as a single agent.
        """
        if not rooms_cfg:
            return
        from praisonai_bot.bots._room import build_rooms

        for route_id, room in build_rooms(rooms_cfg, self._agents, self._post_room_voice).items():
            self._agents[route_id] = room
            logger.info(f"Room registered: {route_id} roster={room.config.roster}")

    @staticmethod
    def _mcp_pool_key(name: str, spec: Any) -> Tuple[Optional[str], Any]:
        """Normalise a ``mcp_servers`` entry; return ``(pool_key, spec)``."""
        import json

        if isinstance(spec, str):
            spec = {"command": spec}
        if not isinstance(spec, dict):
            return None, spec
        return f"{name}:{json.dumps(spec, sort_keys=True, default=str)}", spec

    def _get_pooled_mcp(self, name: str, spec: Any) -> Any:
        """Return the shared ``MCP`` client for a ``mcp_servers`` entry.

        One client per (name, spec) is opened and reused by every agent that
        lists it — and across hot reloads while the spec is unchanged — so N
        agents do not open N connections. The core ``MCP`` client already
        restarts a dead stdio server on the next call. Tool names are prefixed
        with the server name (``<name>_<tool>``) so two servers exposing the
        same tool cannot shadow each other. Returns ``None`` (with a warning)
        when the server cannot be started (Issue #6004).
        """
        key, spec = self._mcp_pool_key(name, spec)
        if key is None:
            logger.warning("mcp_servers.%s must be a mapping or string; skipping", name)
            return None
        client = self._mcp_pool.get(key)
        if client is not None:
            return client
        try:
            from praisonaiagents import MCP
            from praisonaiagents.mcp.loader import build_mcp

            # Shared builder: aliases, disabled check, URL/SSE rules.
            # Keep expand_env=False (default): load_gateway_config already resolved ${VAR}.
            client = build_mcp(spec, name=name, cls=MCP).with_tool_prefix(name)
        except Exception as exc:
            logger.warning("Failed to start MCP server '%s': %s", name, exc)
            return None
        self._mcp_pool[key] = client
        return client

    def _warm_mcp_pool(self, mcp_servers_cfg: Optional[Dict[str, Any]]) -> None:
        """Open every configured MCP client. Blocking; reloads run it off-loop."""
        for name, spec in (mcp_servers_cfg or {}).items():
            self._get_pooled_mcp(name, spec)

    def _prune_mcp_pool(self, mcp_servers_cfg: Optional[Dict[str, Any]]) -> None:
        """Shut down pooled clients the live config no longer references."""
        live = {
            self._mcp_pool_key(name, spec)[0]
            for name, spec in (mcp_servers_cfg or {}).items()
        }
        for key in [k for k in self._mcp_pool if k not in live]:
            try:
                self._mcp_pool.pop(key).shutdown()
            except Exception:
                logger.debug("Failed to shut down retired MCP client")

    def _create_agents_from_config(
        self,
        agents_cfg: Dict[str, Dict[str, Any]],
        *,
        default_model: Optional[str] = None,
        guardrails_cfg: Optional[Dict[str, Any]] = None,
        durable_runs: bool = False,
        mcp_servers_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Create and register Agent instances from the agents section of config.

        Supports all agent configuration options including:
        - tools: List of tool names to resolve via ToolResolver
        - tool_choice: Tool selection mode ('auto', 'required', 'none')
        - reflection: Enable reflection/interactive mode (default: False)
        - allow_delegation: Allow task delegation
        - role: Agent role (CrewAI-style)
        - goal: Agent goal (CrewAI-style)
        - backstory: Agent backstory (CrewAI-style)
        - temperature: LLM temperature (optional, uses SDK default)
        - base_url: Custom LLM endpoint URL (optional)
        - api_key: API key for LLM provider (optional)
        - max_budget / max_execution_time / max_steps: the SDK's per-agent
          spend (USD), per-turn time (seconds) and per-turn step limits (optional)

        Args:
            agents_cfg: The ``agents`` section of the config.
            default_model: Fallback model when an agent has no ``model`` key
                           (e.g. from the ``provider.model`` section of UI config).
            guardrails_cfg: Optional ``guardrails.registry`` dict to wire per-agent.
            durable_runs: When ``True`` (crash-safe by default when a durable
                          session store is present — see
                          :meth:`_durable_runs_from_config`, Issue #4216),
                          construct each agent with ``ExecutionConfig(durable=True)`` so
                          every gateway turn is journalled to the core ``RunJournal``.
                          The gateway does not auto-resume on boot: an interrupted turn
                          can be resumed by run id via
                          ``ExecutionConfig(durable=True, resume_run_id=...)`` (same
                          ``journal_path``) with the same prompt,
                          replaying recorded tool results. When ``False`` (explicit
                          ``durable_runs: false`` / ``reliability: "off"`` / no durable
                          store) the execution hot path is unchanged (zero-overhead).
                          Per-agent ``durable`` in YAML overrides this gateway-wide
                          default.
            mcp_servers_cfg: Optional top-level ``mcp_servers`` dict. An agent
                          ``tools:`` entry naming a server gets that server's
                          shared, pooled ``MCP`` client (Issue #6004).
        """
        from praisonaiagents import Agent

        # Resolve tool names to callables (same pattern as agents_generator)
        tool_resolver = None
        try:
            from praisonai_bot._code_bridge import import_code_module

            ToolResolver = import_code_module("praisonai_code.tool_resolver").ToolResolver
            tool_resolver = ToolResolver()
        except ImportError:
            logger.debug("ToolResolver not available, agents will have no tools")

        for agent_id, agent_def in agents_cfg.items():
            instructions = agent_def.get("instructions", "")
            # G7: Apply provider.model as fallback when agent has no model.
            # An unset or ``"auto"`` model resolves to the detected provider's
            # default (Issue #5609) so a non-OpenAI operator is not silently
            # handed gpt-4o-mini; an explicit model/default_model still wins.
            model = agent_def.get("model", None)
            if not model or str(model).strip().lower() == "auto":
                if default_model:
                    model = default_model
                else:
                    from praisonai_bot.bots._config_schema import (
                        resolve_model_by_provider,
                    )

                    model = resolve_model_by_provider()
            # Issue #6033: a stable memory id per configured agent, so memory
            # survives restarts/reloads and is shared with channel clones. An
            # explicit ``memory: {user_id: ...}`` still wins.
            memory_user_id = _gateway_memory_user_id(agent_id)
            memory = _with_memory_user_id(agent_def.get("memory", False), memory_user_id)

            # G2: Pass temperature through (optional, SDK uses its own default)
            temperature = agent_def.get("temperature", None)
            # G3/G4: Pass base_url and api_key for multi-provider support
            base_url = agent_def.get("base_url", None)
            api_key = agent_def.get("api_key", None)

            # Support role/goal/backstory for CrewAI-style agents
            role = agent_def.get("role", None)
            goal = agent_def.get("goal", None)
            backstory = agent_def.get("backstory", None)

            # G6: Fall back to system_prompt if instructions is empty
            if not instructions:
                instructions = agent_def.get("system_prompt", "") or ""

            # Resolve tools from YAML config
            agent_tools = []
            yaml_tool_names = agent_def.get("tools", [])
            if yaml_tool_names and (tool_resolver or mcp_servers_cfg):
                for tool_name in yaml_tool_names:
                    if not tool_name or not isinstance(tool_name, str):
                        continue
                    tool_name = tool_name.strip()
                    if mcp_servers_cfg and tool_name in mcp_servers_cfg:
                        mcp_client = self._get_pooled_mcp(tool_name, mcp_servers_cfg[tool_name])
                        if mcp_client is not None:
                            agent_tools.append(mcp_client)
                        continue
                    resolved = tool_resolver.resolve(tool_name) if tool_resolver else None
                    if resolved:
                        agent_tools.append(resolved)
                        logger.debug(f"Resolved tool '{tool_name}' for agent '{agent_id}'")
                    else:
                        logger.warning(f"Tool '{tool_name}' not found for agent '{agent_id}'")

            # Additional agent options from YAML.
            tool_choice = agent_def.get("tool_choice", None)
            
            # reflection defaults to False for gateway agents: chat channels
            # (Telegram/Discord/Slack/WhatsApp) expect sub-second replies, and
            # self-reflection adds 1-N extra LLM round-trips per message
            # (~8x latency for short prompts on gpt-4o-mini). Users who want
            # higher answer quality can opt in with `reflection: true` in YAML.
            reflection = agent_def.get("reflection", False)
            allow_delegation = agent_def.get("allow_delegation", False)
            # Files or texts that the agent may search
            knowledge = agent_def.get("knowledge") or None

            # G5: Wire guardrails if config has a matching agent_name or global rule
            guardrail_prompt = None
            if guardrails_cfg:
                for _gr_id, gr_def in guardrails_cfg.items():
                    gr_agent = gr_def.get("agent_name", "")
                    if not gr_agent or gr_agent == agent_id:
                        guardrail_prompt = gr_def.get("description", None)
                        break  # first match wins

            # Compose model as dict when temperature is specified
            # (Agent accepts temperature via dict model config)
            model_cfg = model
            if temperature is not None and model and isinstance(model, str):
                model_cfg = {"model": model, "temperature": temperature}

            # Durable runs (Issue #4028): when the operator opts in via
            # ``gateway.durable_runs`` (or per-agent ``durable: true``), build the
            # agent with ``ExecutionConfig(durable=True)`` so every turn is
            # journalled to the core ``RunJournal``. A turn interrupted by a crash
            # stays ``running`` in the journal; resuming it by run id
            # (``ExecutionConfig(durable=True, resume_run_id=...)``, same journal)
            # replays recorded tool results
            # instead of re-executing them. Nothing here resumes runs on boot.
            # Default-off/zero-overhead when neither flag is set; a lazy
            # import keeps the SDK cost off the hot path for non-durable gateways.
            agent_durable = self._config_bool(
                agent_def.get("durable"), durable_runs
            )
            # Spend and time limits: validated by the same schema as YAML, so a
            # Python-built config gets the same errors.
            from praisonai_bot.bots._config_schema import AgentConfigSchema

            limit_keys = ("max_budget", "max_execution_time", "max_steps")
            limits = {k: agent_def[k] for k in limit_keys if agent_def.get(k) is not None}
            if limits:
                try:
                    AgentConfigSchema.model_validate(limits)
                except Exception as exc:
                    raise ValueError(f"agents.{agent_id}: {exc}") from exc
            execution_cfg = None
            if limits:
                # A limit that cannot be applied must not be dropped quietly.
                from praisonaiagents import ExecutionConfig

                execution_cfg = ExecutionConfig(durable=agent_durable, **limits)
            elif agent_durable:
                try:
                    from praisonaiagents import ExecutionConfig
                    execution_cfg = ExecutionConfig(durable=True)
                except Exception:  # pragma: no cover - old/absent core
                    logger.warning(
                        "durable_runs requested but ExecutionConfig is unavailable; "
                        "agent '%s' will run non-durably", agent_id,
                    )

            tool_config = None
            retry = agent_def.get("tool_retry_policy")
            if retry is not None:
                from praisonaiagents.tools.retry import retry_policy_from_yaml

                try:
                    tool_config = {
                        "retry_policy": retry_policy_from_yaml(
                            retry, self._agent_max_retry_limit(agent_def)
                        )
                    }
                except ValueError as exc:
                    raise ValueError(f"agents.{agent_id}: {exc}") from exc

            # Use model= (preferred) instead of deprecated llm=
            agent = Agent(
                name=agent_id,
                instructions=instructions,
                model=model_cfg,
                memory=memory,
                knowledge=knowledge,
                # A tools key means what it lists, defaults are for an omitted one
                tools=agent_tools if agent_tools or "tools" in agent_def else None,
                reflection=reflection,
                allow_delegation=allow_delegation,
                role=role,
                goal=goal,
                backstory=backstory,
                base_url=base_url,
                api_key=api_key,
                guardrails=guardrail_prompt,
                execution=execution_cfg,
                tool_config=tool_config,
            )

            # No memory configured: bot defaults may inject memory keyed on
            # agent.user_id, which otherwise falls back to the host-wide
            # "praison" constant shared by every agent.
            if not memory:
                agent.user_id = memory_user_id

            # Store tool_choice for later use in chat()
            if tool_choice:
                agent._yaml_tool_choice = tool_choice
            
            # Store explicit empty tools flag to prevent smart defaults injection
            if "tools" in agent_def and not agent_tools:
                agent._explicit_empty_tools = True

            self.register_agent(agent, agent_id=agent_id)
            logger.info(
                f"Created agent '{agent_id}' "
                f"(model={model}, tools={len(agent_tools)}, "
                f"reflection={reflection})"
            )

    def _determine_routing_context(
        self, channel_type: str, message_metadata: Dict[str, Any]
    ) -> str:
        """Determine the routing context key for a message.

        Args:
            channel_type: Platform name (telegram, discord, slack).
            message_metadata: Dict with at least 'chat_type' or 'is_dm' keys.

        Returns:
            Context string: 'dm', 'group', 'channel', or 'default'.
        """
        chat_type = message_metadata.get("chat_type", "")
        is_dm = message_metadata.get("is_dm", False)

        if is_dm or chat_type in ("private", "dm"):
            return "dm"
        if chat_type in ("group", "supergroup", "guild"):
            return "group"
        if chat_type == "channel":
            return "channel"
        return "default"

    def _resolve_agent_for_message(
        self,
        channel_name: str,
        context: str,
        facts: Optional[Any] = None,
    ) -> Optional["Agent"]:
        """Look up the correct agent for a channel + context.

        Resolution order (Issue #2225):
          1. Priority-ordered ``bindings`` (peer / role / channel_id / account /
             chat_type) evaluated most-specific-first, when ``facts`` is given.
          2. Flat ``routes`` map keyed by chat-type context (legacy behaviour).
          3. The ``default`` agent.

        Args:
            channel_name: The channel/platform name.
            context: Chat-type context token ('dm' | 'group' | 'channel' | 'default').
            facts: Optional :class:`RouteFacts` carrying richer inbound facts
                (sender id, roles, channel id, account). When omitted, only the
                flat chat-type routes are consulted.

        Returns:
            The resolved Agent, or None if it cannot be found.
        """
        rules = self._routing_rules.get(channel_name, {})
        default_agent_id = rules.get("default", "default")

        agent_id = None
        bindings = self._routing_bindings.get(channel_name) or []
        if bindings and facts is not None:
            try:
                from praisonaiagents.gateway import resolve_route

                match = resolve_route(bindings, facts, default_agent=default_agent_id)
                if match.binding is not None:
                    agent_id = match.agent
                    logger.debug(
                        f"Routing channel={channel_name} -> agent='{agent_id}' "
                        f"({match.reason})"
                    )
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(f"Binding resolution failed for {channel_name}: {exc}")

        if agent_id is None:
            agent_id = rules.get(context) or default_agent_id

        agent = self._agents.get(agent_id)
        if not agent:
            logger.warning(
                f"No agent '{agent_id}' for channel={channel_name} context={context}"
            )
        return agent

    def _resolve_tool_policy_for_message(
        self,
        channel_name: str,
        facts: Optional[Any] = None,
    ) -> Optional[Any]:
        """Resolve the per-route toolset scope for an inbound message (Issue #2298).

        Returns the :class:`ToolPolicy` declared by the matching route binding
        (via ``trust`` / ``allow_tools`` / ``deny_tools``), or ``None`` when no
        binding matched or the matched binding does not constrain the toolset.
        Down-scoping untrusted routes here means dangerous tools are never even
        advertised to the model, shrinking the prompt-injection attack surface.
        """
        if facts is None:
            return None
        bindings = self._routing_bindings.get(channel_name) or []
        if not bindings:
            return None
        try:
            from praisonaiagents.gateway import resolve_route

            match = resolve_route(bindings, facts)
            binding = getattr(match, "binding", None)
            if binding is None:
                return None
            tool_policy = getattr(binding, "tool_policy", None)
            return tool_policy() if callable(tool_policy) else None
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                f"Tool-policy resolution failed for {channel_name}: {exc}"
            )
            return None

    def _resolve_profile_for_message(
        self,
        channel_name: str,
        facts: Optional[Any] = None,
    ) -> Optional[str]:
        """Resolve the per-route tenant profile for an inbound message (#4341).

        Returns the ``profile`` name declared by the matching route binding, or
        ``None`` when no binding matched or the matched route names no profile.
        The gateway stages this on the session so memory/session state is keyed
        per tenant for the turn — without it, ``RouteMatch.profile`` resolves but
        has no runtime effect and every route silently shares one memory store.
        A ``None`` return fails closed: an unscoped route never borrows another
        tenant's namespace.
        """
        if facts is None:
            return None
        bindings = self._routing_bindings.get(channel_name) or []
        if not bindings:
            return None
        try:
            from praisonaiagents.gateway import resolve_route

            match = resolve_route(bindings, facts)
            if getattr(match, "binding", None) is None:
                return None
            return getattr(match, "profile", None)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                f"Profile resolution failed for {channel_name}: {exc}"
            )
            return None

    @staticmethod
    def _build_route_facts(
        chat_type: str,
        *,
        peer: Optional[str] = None,
        roles: Optional[List[str]] = None,
        channel_id: Optional[str] = None,
        account: Optional[str] = None,
        thread_id: Optional[str] = None,
        guild_id: Optional[str] = None,
        parent_channel_id: Optional[str] = None,
    ) -> Any:
        """Build a RouteFacts object from inbound message facts.

        Returns None if the core RouteFacts type is unavailable so callers can
        gracefully fall back to chat-type-only routing. ``thread_id`` /
        ``guild_id`` / ``parent_channel_id`` are optional so per-thread,
        whole-server, and parent-chain routing work when the adapter surfaces
        them, while older adapters keep resolving exactly as before (Issue
        #4839).
        """
        try:
            from praisonaiagents.gateway import RouteFacts

            return RouteFacts(
                chat_type=chat_type or "default",
                peer=str(peer) if peer is not None else None,
                roles=list(roles or []),
                channel_id=str(channel_id) if channel_id is not None else None,
                account=str(account) if account is not None else None,
                thread_id=str(thread_id) if thread_id is not None else None,
                guild_id=str(guild_id) if guild_id is not None else None,
                parent_channel_id=(
                    str(parent_channel_id)
                    if parent_channel_id is not None
                    else None
                ),
            )
        except Exception:  # pragma: no cover - defensive
            return None

    @staticmethod
    def _parse_bindings(raw: Any) -> List[Any]:
        """Parse a list of route-binding dicts into RouteBinding objects.

        Returns an empty list for missing/invalid input so routing falls back
        to the flat ``routes`` map.
        """
        if not raw or not isinstance(raw, list):
            return []
        try:
            from praisonaiagents.gateway import RouteBinding
        except Exception:  # pragma: no cover - defensive
            return []
        bindings: List[Any] = []
        for item in raw:
            if not isinstance(item, dict):
                logger.warning("Ignoring non-mapping route binding: %r", item)
                continue
            if not item.get("agent"):
                logger.warning(
                    "Ignoring route binding without an 'agent' key: %r", item
                )
                continue
            try:
                bindings.append(RouteBinding.from_dict(item))
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Ignoring invalid route binding %r: %s. "
                    "Fix the binding shape or priority value and retry.",
                    item,
                    exc,
                )
        return bindings

    @staticmethod
    def _named_routes(ch_cfg: Dict[str, Any]) -> Optional[Dict[str, str]]:
        """The routes that a channel block writes, as a map of context to agent.

        A webhook channel has a list of event filters instead. It runs one
        agent: the one that its routes name, if any.
        """
        routes = ch_cfg.get("routing") or ch_cfg.get("routes")
        if isinstance(routes, list):
            named = [r["agent"] for r in routes if isinstance(r, dict) and r.get("agent")]
            return {"default": named[0]} if named else None
        if isinstance(routes, dict) and routes and "default" not in routes:
            from praisonai_bot.bots._channel_access import channel_platform

            if channel_platform("", ch_cfg) == "webhook":
                return {**routes, "default": next(iter(routes.values()))}
        return routes

    def _channel_routes(self, ch_cfg: Dict[str, Any]) -> Dict[str, str]:
        """The routes of a channel, or its default agent when it names none."""
        routes = self._named_routes(ch_cfg)
        if routes:
            return routes
        order = ch_cfg.get("_default_agents", ())
        return {"default": next((a for a in order if a in self._agents), "default")}

    async def start_channels(self, channels_cfg: Dict[str, Dict[str, Any]]) -> None:
        """Start bot instances for each configured channel.

        Each bot runs as a concurrent asyncio task.  If a single bot fails
        to start the others continue running.

        Args:
            channels_cfg: The ``channels`` section of gateway.yaml.
        """
        from praisonaiagents.bots import BotConfig
        from praisonai_bot.bots._channel_access import (
            access_note, channel_access_kwargs, with_settings,
        )

        self._prune_degraded_channels(channels_cfg)
        for channel_name, ch_cfg in channels_cfg.items():
            channel_type = ch_cfg.get("platform", channel_name).lower()
            token = ch_cfg.get("token", "")
            # WhatsApp web mode doesn't require a token
            wa_web_mode = (channel_type == "whatsapp" and
                           ch_cfg.get("mode", "cloud").lower().strip() == "web")
            # Email/AgentMail use env vars for tokens; Signal links a device via
            # a local bridge; ``local`` is the token-free terminal channel; a
            # webhook checks a signature. None require a token in YAML.
            is_email_platform = channel_type in ("email", "agentmail", "signal", "local", "webhook")
            if not token and not wa_web_mode and not is_email_platform:
                logger.warning(f"No token for channel '{channel_name}', skipping")
                # Issue #3159: keep the skipped channel queryable as degraded so
                # a monitor can tell "configured-but-unavailable" apart from
                # "never configured". Healthy channels keep serving unaffected.
                self._degraded_channels[channel_name] = "credential unavailable"
                # Issue #3518: also record into the shared cross-owner registry
                # so this channel is a genuine live producer of the unified
                # ``degraded_owners`` surface, not just the channel-only map.
                self._mark_degraded_owner(
                    "channel", channel_name, "credential unavailable"
                )
                continue
            # Recovered on (re)start: a channel that previously degraded but now
            # has a token must not linger in the degraded set.
            self._degraded_channels.pop(channel_name, None)
            self._clear_degraded_owner("channel", channel_name)

            routes = self._channel_routes(ch_cfg)
            self._routing_rules[channel_name] = routes
            self._routing_bindings[channel_name] = self._parse_bindings(
                ch_cfg.get("bindings")
            )

            # Resolve default agent for this channel (used as the bot's primary agent)
            default_agent_id = routes.get("default", next(iter(self._agents.keys())) if self._agents else "default")
            default_agent = self._agents.get(default_agent_id)
            if not default_agent:
                logger.warning(f"Default agent '{default_agent_id}' not found for channel '{channel_name}', skipping")
                continue

            # Extract group policy setting
            group_policy = ch_cfg.get("group_policy", "mention_only")
            mention_required = (group_policy == "mention_only")

            # Extract auto_approve_tools setting (default True for chat bots)
            _raw_auto_approve = ch_cfg.get("auto_approve_tools")
            if _raw_auto_approve is None:
                auto_approve_tools = True   # SAFE-DEFAULT: safe tools auto-approved in chat
            elif isinstance(_raw_auto_approve, str):
                auto_approve_tools = _raw_auto_approve.strip().lower() in ("1", "true", "yes", "on")
            else:
                auto_approve_tools = bool(_raw_auto_approve)

            config_kwargs = dict(
                token=token,
                mention_required=mention_required,
                group_policy=group_policy,
                auto_approve_tools=auto_approve_tools,
            )
            config_kwargs.update(channel_access_kwargs(ch_cfg))

            # Issue #5062: bot-to-bot inbound opt-in + loop guard. When a channel
            # accepts bot-authored messages, the core BotLoopGuard auto-breaks a
            # runaway A<->B reply loop using the per-pair sliding-window budget.
            _apply_bot_loop_config(config_kwargs, ch_cfg)
            _apply_session_settings(config_kwargs, ch_cfg)

            # Everything else the channel sets, in one place for start, reload, ``bot start``
            # and BotOS, so none of them drops a setting that the others apply.
            config = with_settings(BotConfig(**config_kwargs), ch_cfg)

            # Warn if no allowlist is configured. Issue #2855: the message must
            # reflect the effective ``unknown_user_policy`` — an empty allowlist
            # with the default ``deny`` policy SILENTLY DROPS unknown DMs, so the
            # old "accepts messages from everyone" text was misleading.
            if not config.allowed_users and not access_note(config, channel_type):
                self._warn_empty_allowlist(
                    channel_name, config.unknown_user_policy, bool(config.allowed_channels),
                    channel_type)

            try:
                bot = self._create_bot(channel_type, token, default_agent, config, ch_cfg)
                if bot is None:
                    continue
                # Record shell opt-in so routed agents (resolved per-message in
                # _inject_routing_handler) also receive the shell tool/approval
                # setup applied to the default channel clone in _create_bot.
                self._register_channel_shell_cfg(channel_name, config, ch_cfg)
                # Issue #2721: enable inbound speech-to-text so voice notes are
                # transcribed and fed to the agent. On by default; the resolved
                # policy (config.metadata["stt"]) drives the opt-out.
                self._enable_stt(bot, config)
                # Issue #2454: share the gateway-wide admission gate with this
                # channel bot so inbound runs are admitted through the global
                # concurrency ceiling / fair queue. No-op when not configured.
                self._stamp_admission_gate(bot)
                self._stamp_delivery_router(bot)
                # Issue #3020: stamp the shared cross-platform identity resolver
                # so this channel keys sessions by canonical identity (unified
                # user) instead of a per-platform key. No-op when unconfigured.
                self._stamp_identity_resolver(bot, channel_name)
                # Issue #3232: share one per-turn LockMap so channels that unify
                # to the same session serialise turns on the resolved id. No-op
                # without an identity resolver (single-channel behaviour).
                self._stamp_turn_lock_map(bot)
                # Issue #3352: share the gateway's metrics registry so per-turn
                # prompt-prefix drift increments ``prompt_cache_invalidations_total``.
                self._stamp_metrics(bot)
                self._stamp_trace(bot)
                # Issue #3621: re-drive any inbound journaled message left mid-turn
                # by a previous crash/restart. The durable path is on by default
                # but its crash-recovery (``InboundJournal.replay()``) had no caller,
                # so polling/socket transports silently lost in-flight messages.
                self._replay_inbound_journal(bot)
                self._channel_bots[channel_name] = bot
                self._stamp_channel_account(bot, channel_name)
                # Issue #5146: mount webhook-bearing channels that run in
                # shared-listener mode (no explicit ``webhook_port``) onto the
                # gateway's single Starlette listener at ``/webhooks/<channel>``
                # so several webhook bots share one port/public URL. A channel
                # that set ``webhook_port`` keeps its standalone server (below).
                self._maybe_mount_shared_webhook(channel_name, bot)
                logger.info(f"Channel '{channel_name}' ({channel_type}) initialized")
            except Exception as e:
                logger.error(f"Failed to create bot for '{channel_name}': {e}")
                continue

        # Start all bots concurrently
        if self._channel_bots:
            # Start health monitoring if configured
            if self._health_config and self._health_config.enabled:
                await self._channel_supervisor.start_health_monitoring()
                logger.info("Channel health monitoring enabled")
            
            for name, bot in self._channel_bots.items():
                task = asyncio.create_task(self._run_bot_safe(name, bot))
                self._channel_tasks[name] = task
                # Issue #3862: once the channel's transport is up, redeliver any
                # finalised reply parked by a crash mid-send on a previous run —
                # the symmetric outbound counterpart to _replay_inbound_journal.
                # Deferred (not awaited) so a client that isn't connected yet is
                # given a grace period, and a failed redelivery is simply kept
                # for the next boot rather than blocking startup.
                self._schedule_outbound_recovery(bot)
            logger.info(f"Started {len(self._channel_bots)} channel bot(s)")

    def _maybe_mount_shared_webhook(self, channel_name: str, bot: Any) -> None:
        """Register a webhook adapter on the gateway's shared listener.

        Issue #5146: a ``mode: webhook`` channel whose adapter reports
        ``accepts_webhooks`` and is in shared-listener mode (it exposes
        ``uses_shared_listener`` truthy — i.e. no explicit ``webhook_port``) is
        added to ``_webhook_channels`` so the ``/webhooks/{channel}`` route
        dispatches to its ``handle_shared_request``. Any channel that opted out
        by setting ``webhook_port`` is left to bind its own server as before.
        No-op for adapters that don't expose the seam, so non-webhook channels
        are unaffected.
        """
        if not getattr(bot, "uses_shared_listener", False):
            return
        if not callable(getattr(bot, "handle_shared_request", None)):
            return
        # Confirm the adapter genuinely accepts webhooks via the core capability
        # contract (``PlatformCapabilities.accepts_webhooks``) before mounting an
        # ingress for it — fail-closed on ambiguity. ``default_capabilities`` is
        # the classmethod all adapters expose (Issue #5146).
        try:
            caps = bot.default_capabilities()
            if not getattr(caps, "accepts_webhooks", False):
                return
        except Exception:  # noqa: BLE001 — missing/odd capabilities: don't mount
            return
        self._webhook_channels[channel_name] = bot
        # Tell the adapter a gateway owns its ingress so its own ``start`` is a
        # socket-free no-op (a standalone bot would still bind a default port).
        mark = getattr(bot, "mark_shared_mounted", None)
        if callable(mark):
            mark()
        logger.info(
            "Channel '%s' mounted on shared webhook listener at /webhooks/%s",
            channel_name,
            channel_name,
        )

    def _schedule_outbound_recovery(self, bot: Any) -> None:
        """Fire-and-forget the boot-time outbound reply redelivery (Issue #3862).

        Waits a short grace period for the channel's transport to connect, then
        runs :meth:`_replay_outbound_dlq` once. Best-effort: a redelivery that
        fails (transport still down, target gone) is kept in the DLQ for the
        next boot, exactly as before this recovery existed.
        """

        async def _run() -> None:
            await asyncio.sleep(5)
            try:
                await self._replay_outbound_dlq(bot)
            except Exception as exc:  # pragma: no cover — recovery is best-effort
                logger.debug("Outbound crash-recovery task failed: %s", exc)
            # Once more after the claim timeout: only then is a claim from
            # another host (an earlier container) known to be lost.
            session = getattr(bot, "_session", None) or getattr(bot, "_session_mgr", None)
            journal = getattr(session, "_ingress_journal", None)
            for wait in (0, max(0, getattr(journal, "claim_timeout", 300)) + 5):
                await asyncio.sleep(wait)
                running = getattr(self, "_channel_bots", None)
                if running is not None and bot not in running.values():
                    return  # the channel was removed or replaced
                try:
                    await self._report_lost_messages(bot)
                except Exception as exc:  # pragma: no cover — recovery is best-effort
                    logger.warning("Could not report lost messages: %s", exc)

        try:
            asyncio.create_task(_run())
        except RuntimeError:  # pragma: no cover — no running loop
            pass

    @staticmethod
    def _warn_empty_allowlist(
        channel_name: str, unknown_user_policy: str, listed_chats_only: bool = False,
        channel_type: str = "",
    ) -> None:
        """Emit an accurate startup warning for an empty ``allowed_users``.

        Issue #2855: the previous "accepts messages from everyone" text was
        misleading because the default ``unknown_user_policy=deny`` SILENTLY
        DROPS inbound DMs from unpaired/unknown users. The warning now reflects
        the effective policy so operators aren't left debugging a "broken" bot.
        """
        from praisonai_bot.bots._channel_access import lacks_pairing

        policy = (unknown_user_policy or "deny").lower()
        if policy == "pair" and lacks_pairing(channel_type):
            return  # the adapter reports who is answered (``pairing_note``)
        if policy == "allow":
            logger.warning(
                "Channel %r has no allowed_users and unknown_user_policy=allow "
                "— bot accepts messages from everyone%s.",
                channel_name,
                " in the chats in allowed_channels" if listed_chats_only else "",
            )
        elif policy == "pair":
            logger.warning(
                "Channel %r has no allowed_users and unknown_user_policy=pair "
                "— unknown users will be routed through the pairing flow.",
                channel_name,
            )
        else:  # deny (default)
            logger.warning(
                "Channel %r has no allowed_users and unknown_user_policy=deny "
                "— inbound messages from unpaired users will be SILENTLY DROPPED. "
                "Set allowed_users, %sor open DMs (unknown_user_policy: allow). "
                "Re-run `praisonai onboard` to configure.",
                channel_name,
                "" if lacks_pairing(channel_type)
                else "configure pairing (unknown_user_policy: pair), ",
            )

    def _enable_stt(self, bot: Any, config: Any) -> None:
        """Enable inbound speech-to-text on a channel bot (Issue #2721).

        Voice notes are transcribed and fed to the agent by default. The
        resolved policy is read from ``config.metadata["stt"]`` so an operator
        can opt out with ``stt.enabled: false``. No-op for adapters that don't
        expose ``enable_stt`` (e.g. email), preserving today's behaviour.
        """
        enable = getattr(bot, "enable_stt", None)
        if not callable(enable):
            return
        try:
            from praisonai_bot.bots._stt import resolve_stt_config
            stt = resolve_stt_config(config)
            enable(stt.enabled)
        except Exception as e:  # pragma: no cover — defensive
            logger.debug("Failed to configure STT for bot: %s", e, exc_info=True)

    def _configure_emergency_stop(self) -> None:
        """Build the operator's pause from ``config.control``.

        The admission gate asks it before each WebSocket, HTTP, MCP, hook and
        channel turn; the schedule loop and the kanban dispatcher ask it too.
        """
        from ..bots._admission import build_admission_gate
        from .kanban_dispatcher import add_emergency_stop, remove_emergency_stop

        if getattr(self, "_estop", None) is not None:
            remove_emergency_stop(self._estop)
        control = getattr(self.config, "control", None)
        if not getattr(control, "enabled", False):
            self._estop = None
            return

        self._estop = control.to_estop()
        self._admission_gate = build_admission_gate(estop=self._estop)
        add_emergency_stop(self._estop)

    def _stamp_admission_gate(self, bot: Any) -> None:
        """Share the gateway-wide admission gate with a channel bot (Issue #2454).

        The concrete adapters (TelegramBot, DiscordBot, …) expose their session
        under ``_session`` / ``_session_mgr``. No-op when admission control is
        not configured, preserving today's immediate-dispatch path. Called from
        both ``start_channels`` and ``_start_single_channel`` (hot-reload) so a
        restarted channel can't silently bypass the global concurrency ceiling.
        """
        gate = getattr(self, "_admission_gate", None)
        if gate is None:
            return
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        if sess is not None and hasattr(sess, "_admission_gate"):
            sess._admission_gate = gate
        elif hasattr(bot, "_admission_gate"):
            bot._admission_gate = gate

    def _stamp_delivery_router(self, bot: Any) -> None:
        """Give a channel bot the gateway's delivery router (Issue #8562).

        Its turns then have an outbound messenger, as with ``BotOS``: without one
        ``send_message`` answers "No active gateway" and a background job cannot
        reach the chat. Called wherever ``_stamp_admission_gate`` is.
        """
        sess = self._channel_session(bot)
        if sess is None or not hasattr(sess, "_delivery_router"):
            return
        try:
            router = self.delivery_router
        except Exception as e:  # the channel still answers without it
            logger.warning("Channel turns cannot send messages of their own: %s", e)
            return
        if router is not None:
            sess._delivery_router = router

    @staticmethod
    def _replay_inbound_journal(bot: Any) -> None:
        """Recover a channel's durable inbound journal on start (Issue #3621).

        The durable inbound path is on by default and journals every message
        (``pending`` → ``claimed`` → ``complete``), but its crash-recovery
        method — ``InboundJournal.replay()`` — had no caller. A gateway killed
        mid-turn (deploy/OOM/crash) therefore left the row stuck ``claimed``
        forever. Because the journal keys dedup on ``message_id``, that stale
        ``claimed`` row also *poisons* the dedup ledger: if the transport ever
        redelivers the same message, it is dropped as a duplicate — so the
        inbound could never be reprocessed.

        Calling ``replay()`` here resets stale claims back to ``pending`` (so a
        redelivery, or the gateway's session-level resume — Issue #3379 —
        ``_resume_interrupted_turns()``, can reprocess them exactly once) and
        quarantines genuine poison entries to the inbound DLQ. This is the
        ledger's own crash-recovery contract; it deliberately does *not*
        synthesise per-adapter native message objects to self-dispatch, which
        would duplicate the session-resume path and reach into every transport.

        Best-effort and bounded: any failure degrades to today's behaviour
        rather than aborting channel start. Reset counts are logged so the
        recovery is operator-visible.
        """
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        journal = getattr(sess, "_ingress_journal", None) if sess is not None else None
        if journal is None:
            return
        try:
            # The lost ones are kept for ``_report_lost_messages``, if this bot can report.
            can_report = (callable(getattr(sess, "lost_messages", None))
                          and callable(getattr(bot, "send_message", None)))
            recovered = journal.replay(keep_lost=can_report)
        except Exception as exc:  # pragma: no cover — defensive, recovery is best-effort
            logger.debug("Inbound crash-replay skipped: %s", exc)
            return
        if recovered:
            logger.info(
                "Inbound crash-recovery: reset %d stranded journaled message(s) "
                "to pending on start (unblocked for redelivery/resume)",
                recovered,
            )

    @staticmethod
    async def _report_lost_messages(bot: Any) -> int:
        """Tell each chat whose message was lost when an earlier process ended.

        One notice for each person and chat. An entry is settled only once its
        notice was sent or parked for a later send, so a channel that is not
        connected yet is tried again.
        """
        session = getattr(bot, "_session", None) or getattr(bot, "_session_mgr", None)
        send_message = getattr(bot, "send_message", None)
        if not callable(getattr(session, "lost_messages", None)) or not callable(send_message):
            return 0
        from praisonai_bot.bots._dlq import LOST_MESSAGE_NOTICE

        has_parked = getattr(getattr(bot, "_outbound_dlq", None), "_has_parked", None)
        notice = LOST_MESSAGE_NOTICE
        journal = getattr(session, "_ingress_journal", None)
        still_lost = getattr(journal, "still_lost", None)
        lost_by_chat = session.lost_messages()
        told = 0
        for key, entries in lost_by_chat.items():
            chat_id, thread_id, _user = key
            # A redelivery may have taken one entry without clearing the group.
            if callable(still_lost):
                entries = still_lost(entries)
            if not entries:
                continue
            last = entries[-1]
            already_parked = False
            if callable(has_parked):
                for last in reversed(entries):
                    try:
                        already_parked = bool(await asyncio.to_thread(
                            has_parked, last.platform, chat_id, notice, thread_id, last.message_id,
                        ))
                    except Exception as probe_error:  # noqa: BLE001 — fall back to sending
                        logger.warning("Could not check for a parked notice to %s: %s", chat_id, probe_error)
                        already_parked = False
                    if not callable(still_lost):
                        break
                    # Try the next target if a redelivery took this one during the probe.
                    # Check it alone first to avoid scanning the whole group repeatedly.
                    if still_lost([last]):
                        entries = still_lost(entries)
                        if entries and entries[-1].id == last.id:
                            break
                else:
                    continue
            if not already_parked:
                try:
                    sent = await send_message(chat_id, notice, reply_to=last.message_id, thread_id=thread_id or None)
                    metadata = getattr(sent, "metadata", None)
                    if isinstance(metadata, dict) and "error" in metadata:
                        raise RuntimeError(metadata["error"] or "the adapter could not send it")
                    if getattr(sent, "ok", True) is False:  # a SendResult that reports a failure
                        raise RuntimeError(getattr(sent, "error", None) or "the adapter could not send it")
                except Exception as exc:  # noqa: BLE001 — one chat must not stop the others
                    logger.warning("Lost-message notice to %s failed: %s", chat_id, exc)
                    try:
                        if not callable(has_parked) or not await asyncio.to_thread(
                            has_parked, last.platform, chat_id, notice, thread_id, last.message_id,
                        ):
                            continue
                    except Exception as probe_error:  # noqa: BLE001 — retry when the queue is available
                        logger.warning("Could not verify the parked notice to %s: %s", chat_id, probe_error)
                        continue
            settled = sum(session._ingress_journal.complete_lost(entry) for entry in entries)
            if settled:
                told += 1
        if told:
            logger.info("Told %d chat(s) that a message was lost in a restart", told)
        return told

    @staticmethod
    async def _replay_outbound_dlq(bot: Any) -> None:
        """Redeliver a channel's parked replies on start (Issue #3862).

        The symmetric outbound counterpart to :meth:`_replay_inbound_journal`.
        The reply path is already durable-by-default — every permanently-failed
        / retry-exhausted reply is parked in the adapter's ``OutboundDLQ`` at a
        canonical per-platform path instead of being dropped — but its
        crash-recovery method (``OutboundDLQ.replay`` / ``redeliver``) had **no
        caller** on boot. A reply the user was waiting for therefore sat parked
        until an operator manually replayed it, unlike the inbound journal which
        is swept automatically on start.

        The store also holds every reply from before its first send until the
        platform took it, so the sweep finds the replies of a killed process.
        Replies that are being sent right now are skipped.

        This sweep redelivers those parked replies through the adapter's own
        ``send_message`` (which keeps the platform's normal retry/backoff), with
        a visible "recovered — this reply may be a duplicate" marker so an
        ambiguous redelivery is never silent. A redelivery that fails again is
        kept for the next boot, bounded by the DLQ's existing TTL / max-size /
        attempts invariants.

        Best-effort and bounded: any failure degrades to today's behaviour
        (parked-until-manual-replay) rather than aborting channel start.
        """
        # The shared mixin builds its DLQ lazily on first send; open the
        # canonical default store now so a reply parked before the last crash
        # is visible to the sweep even if this process hasn't sent yet.
        ensure = getattr(bot, "_ensure_outbound_resilience", None)
        if callable(ensure):
            try:
                ensure()
            except Exception:  # pragma: no cover — defensive
                pass

        dlq = getattr(bot, "_outbound_dlq", None)
        send_message = getattr(bot, "send_message", None)
        if dlq is None or not callable(send_message):
            return
        try:
            if dlq.size() == 0:
                return
        except Exception as exc:  # pragma: no cover — defensive
            logger.debug("Outbound crash-replay skipped (size probe failed): %s", exc)
            return

        from praisonai_bot.bots._chunk import _calculate_length
        from praisonai_bot.bots._dlq import RECOVERED_NOTE

        capabilities = getattr(bot, "platform_capabilities", None)
        limit = getattr(capabilities, "max_message_length", 0)
        unit = getattr(capabilities, "length_unit", "codepoints")

        def _label(text: str) -> str:
            labelled = text if text.startswith(RECOVERED_NOTE) else RECOVERED_NOTE + text
            if (
                not isinstance(limit, int)
                or limit <= 0
                or _calculate_length(labelled, unit) <= limit
            ):
                return labelled
            return text

        async def _send(entry: Any) -> Any:
            sent = await send_message(
                entry.channel_id,
                entry.reply_text,
                reply_to=entry.reply_to or None,
                thread_id=entry.thread_id or None,
            )
            # Linear reports a failed send in the message instead of raising.
            metadata = getattr(sent, "metadata", None)
            if isinstance(metadata, dict) and "error" in metadata:
                raise RuntimeError(metadata["error"] or "the adapter could not send it")
            return sent

        try:
            redelivered = await dlq.redeliver(_send, prepare=_label)
        except Exception as exc:  # pragma: no cover — recovery is best-effort
            logger.debug("Outbound crash-replay skipped: %s", exc)
            return
        if redelivered:
            logger.info(
                "Outbound crash-recovery: redelivered %d parked repl(y/ies) "
                "on start (marked as possible duplicates)",
                redelivered,
            )

    @staticmethod
    def _build_identity_resolver(identity_cfg: Any) -> Optional[Any]:
        """Build a cross-platform identity resolver from the ``identity:`` block.

        Issue #3020: turns the declarative ``gateway.yaml`` block into a live
        ``StoreBackedIdentityResolver`` so a paired/linked user shares one
        session + memory across channels out of the box::

            identity:
              enabled: true
              store: ~/.praisonai/identity.json   # optional link-map path

        Returns ``None`` (per-platform keys, today's behaviour) when the block
        is missing, not a mapping, or ``enabled`` is falsy. Any failure to
        build the resolver degrades gracefully to ``None`` rather than aborting
        gateway startup.
        """
        if not identity_cfg or not isinstance(identity_cfg, dict):
            return None
        enabled = identity_cfg.get("enabled", True)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in ("1", "true", "yes", "on")
        if not enabled:
            return None
        store = identity_cfg.get("store") or identity_cfg.get("path")
        store = os.path.expanduser(str(store)) if store else None
        try:
            from ..bots import StoreBackedIdentityResolver

            resolver = StoreBackedIdentityResolver.from_env(path=store)
            logger.info(
                "Gateway cross-platform identity resolution enabled "
                "(store=%s)",
                store or "default",
            )
            return resolver
        except Exception as e:  # pragma: no cover - optional/degraded path
            logger.warning(
                "Gateway identity resolver unavailable, falling back to "
                "per-platform sessions: %s",
                e,
            )
            return None

    def _reconcile_identity_resolver(self, identity_cfg: Any) -> None:
        """Reconcile ``self._identity_resolver`` with the declarative block.

        Issue #3020: startup *and* hot-reload both route through here so a
        changed top-level ``identity:`` block actually takes effect. A changed
        block triggers a full channel restart (unknown reload section), and
        this must run *before* channels are recreated so freshly stamped bots
        pick up the new resolver instead of a stale one.

        Precedence: an explicit constructor/CLI resolver
        (``_identity_resolver_explicit``) always wins and is never rebuilt or
        cleared from YAML. Otherwise the resolver is rebuilt from the block —
        enabling it installs a resolver, disabling/removing it clears back to
        per-platform keys (today's default). Idempotent: an unchanged enabled
        block reuses the existing resolver so its in-memory link cache and
        store handle survive reloads that don't touch ``identity:``.
        """
        # Issue #6362: owner unification is opt-in (``unify_owner: true``) and
        # honoured for explicit resolvers too; absent/false keeps today's keys.
        unify = identity_cfg.get("unify_owner", False) if isinstance(identity_cfg, dict) else False
        if isinstance(unify, str):
            unify = unify.strip().lower() in ("1", "true", "yes", "on")
        self._unify_owner = bool(unify)
        if getattr(self, "_identity_resolver_explicit", False):
            return
        built = self._build_identity_resolver(identity_cfg)
        # Preserve the live resolver across reloads that leave ``identity:``
        # semantically unchanged, so its link cache / store handle isn't churned.
        if (
            built is not None
            and self._identity_resolver is not None
            and self._identity_resolver_signature
            == self._signature_for_identity(identity_cfg)
        ):
            return
        self._identity_resolver = built
        self._identity_resolver_signature = (
            self._signature_for_identity(identity_cfg) if built is not None else None
        )

    @staticmethod
    def _signature_for_identity(identity_cfg: Any) -> Optional[Tuple[Any, ...]]:
        """Normalized (enabled, store) key used to detect ``identity:`` changes."""
        if not identity_cfg or not isinstance(identity_cfg, dict):
            return None
        enabled = identity_cfg.get("enabled", True)
        if isinstance(enabled, str):
            enabled = enabled.strip().lower() in ("1", "true", "yes", "on")
        if not enabled:
            return None
        store = identity_cfg.get("store") or identity_cfg.get("path")
        store = os.path.expanduser(str(store)) if store else None
        return (True, store)

    @staticmethod
    def _stamp_channel_account(bot: Any, channel_name: str) -> None:
        """Record the receiving channel on ``bot`` and its session manager, so an
        inbound ``SessionSource`` keeps the account it came from (#7863).

        A channel named after its platform is that platform's default account and
        keeps the plain ``telegram:<chat>`` address.
        """
        try:
            bot._channel_name = channel_name
        except Exception:  # pragma: no cover - defensive
            pass
        session = getattr(bot, "_session", None) or getattr(bot, "_session_mgr", None)
        if session is None:
            return
        platform = str(getattr(bot, "platform", "") or "").lower()
        if channel_name.lower().startswith(f"{platform}/"):
            channel_name = channel_name[len(platform) + 1:]
        session._account = None if channel_name.lower() == platform else channel_name

    def _stamp_identity_resolver(self, bot: Any, channel_name: Optional[str] = None) -> None:
        """Share the gateway's identity resolver with a channel bot (Issue #3020).

        Mirrors ``_stamp_admission_gate`` and the post-construction splice that
        ``Bot``/``BotOS`` already perform: the concrete adapters (TelegramBot,
        DiscordBot, …) build their own ``BotSessionManager`` during ``__init__``
        and expose it as ``_session`` / ``_session_mgr``. Stamping the resolver
        there makes ``BotSessionManager._storage_key`` key by the resolved
        canonical identity, so a paired/linked user shares one session + memory
        across every channel served by this gateway process.

        No-op when no resolver is configured, preserving today's per-platform
        session keys. Called from both ``start_channels`` and
        ``_start_single_channel`` (hot-reload) so a restarted channel keeps
        continuity too.
        """
        resolver = getattr(self, "_identity_resolver", None)
        if resolver is None:
            return
        from praisonai_bot.bots._session import warn_unlinked_memories

        warn_unlinked_memories(*self._agents.values())
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        # Issue #6362: the channel's declared ``owner_user_id`` is the same
        # human on every surface, so resolve it to one canonical owner id —
        # their conversation and memory then span every owner-declaring
        # channel with no manual ``link()``/pairing. Each view only honours
        # *its own* channel's declared owner, so a channel that declares no
        # owner (or a different tenant/workspace on the same platform type)
        # never maps a sender to the owner's session. The mapping lives only
        # in memory (re-derived from config on every stamp, so a removed or
        # replaced owner loses access) and an explicit link or pairing label
        # always wins, except that the owner id itself is reserved.
        platform = getattr(sess, "_platform", None)
        key = channel_name or platform
        if not getattr(self, "_unify_owner", False):
            # Default: share the raw resolver, exactly as before #6362.
            view = resolver
            key = None
            if channel_name:
                self._owner_handles.pop(channel_name, None)
        else:
            view = _OwnerAwareResolver(resolver, self._owner_handles, key)
        if sess is not None and hasattr(sess, "_identity_resolver"):
            sess._identity_resolver = view
        elif hasattr(bot, "_identity_resolver"):
            bot._identity_resolver = view
        if not key:
            return
        owner = getattr(getattr(bot, "config", None), "owner_user_id", None)
        if owner and platform:
            from praisonai_bot.bots._channel_access import bare_id

            self._owner_handles[key] = (platform, bare_id(owner, platform))
        else:
            self._owner_handles.pop(key, None)

    def _build_turn_lock_map(self) -> Any:
        """Build the gateway's per-turn lock backend from config (Issue #4655).

        Honours ``gateway.turn_lock.backend``: the default ``"local"`` returns a
        plain in-process ``LockMap`` (today's behaviour, byte-for-byte), while
        ``"redis"`` returns a ``RedisTurnLock`` reusing the push ``RedisConfig``
        so turns serialise cluster-wide across replicas. Construction fails open
        (local fallback + a degraded record) so an outage never wedges startup.
        """
        cfg = getattr(self, "config", None)
        turn_lock = getattr(cfg, "turn_lock", None)
        push = getattr(cfg, "push", None)
        redis_config = getattr(push, "redis", None)
        try:
            from ..bots._redis_turn_lock import build_turn_lock

            return build_turn_lock(
                turn_lock,
                redis_config,
                degraded_registry=getattr(self, "_degraded_registry", None),
            )
        except Exception as e:  # pragma: no cover - defensive: never block startup
            logger.warning("Failed to build turn lock backend: %s", e)
            from .._lockmap import LockMap

            return LockMap()

    def _stamp_turn_lock_map(self, bot: Any) -> None:
        """Share one per-turn ``LockMap`` with a channel bot (Issue #3232).

        The identity resolver unifies distinct platform users onto one persisted
        session, but each channel bot's ``BotSessionManager`` owns its own
        ``LockMap`` keyed on the resolved id. Two channels resolving to the same
        unified id therefore hold two distinct locks, so near-simultaneous turns
        run concurrently against one transcript — interleaving read-modify-write
        and breaking strict user/assistant alternation.

        Stamping a single shared map onto every channel session makes those turns
        serialise on the resolved id regardless of which channel a message
        arrives on. Mirrors :meth:`_stamp_identity_resolver` /
        :meth:`_stamp_admission_gate` and ``BotOS._wire_turn_locks``: wired only
        when an identity resolver is configured (the sole case where distinct
        channels unify to one session), so single-channel gateways keep their own
        map and today's behaviour is preserved exactly. Called from both
        ``start_channels`` and ``_start_single_channel`` (hot-reload) so a
        restarted channel keeps sharing the same lock map.
        """
        # A local backend only unifies distinct channels onto one session when an
        # identity resolver is configured (Issue #3232), so without a resolver it
        # stays a no-op and each channel keeps its own map (today's behaviour). A
        # distributed (``redis``) backend, however, must serialise across replicas
        # of even a *single* channel, so it is wired unconditionally (Issue #4655).
        cfg = getattr(self, "config", None)
        turn_lock_cfg = getattr(cfg, "turn_lock", None)
        distributed = bool(getattr(turn_lock_cfg, "enabled", False))
        if getattr(self, "_identity_resolver", None) is None and not distributed:
            return
        lock_map = getattr(self, "_turn_lock_map", None)
        if lock_map is None:
            lock_map = self._build_turn_lock_map()
            self._turn_lock_map = lock_map
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        if sess is not None and hasattr(sess, "_locks"):
            sess._locks = lock_map
        elif hasattr(bot, "_turn_lock_map"):
            bot._turn_lock_map = lock_map

    def _stamp_metrics(self, bot: Any) -> None:
        """Share the gateway's ``GatewayMetrics`` registry with a channel bot.

        Issue #3352: the concrete adapters build their own ``BotSessionManager``
        (exposed as ``_session`` / ``_session_mgr``), which increments
        ``prompt_cache_invalidations_total`` on per-turn prompt-prefix drift only
        when ``session._metrics`` is set. Without this splice that reference stays
        ``None`` for gateway-managed sessions and the counter never moves despite
        genuine invalidations. Mirrors ``_stamp_admission_gate`` /
        ``_stamp_identity_resolver`` and is a no-op when no registry exists
        (``--no-metrics``), preserving today's behaviour. Called from both
        ``start_channels`` and ``_start_single_channel`` (hot-reload).
        """
        metrics = getattr(self, "_metrics", None)
        if metrics is None:
            return
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        if sess is not None and hasattr(sess, "_metrics"):
            sess._metrics = metrics

    def _stamp_trace(self, bot: Any) -> None:
        """Share the gateway's trace hook with a channel bot (Issue #8577).

        Channel turns run in the bot's ``BotSessionManager``, not in
        ``_drive_turn``. A no-op for the null hook.
        """
        from praisonaiagents.gateway.protocols import NULL_GATEWAY_TRACE_HOOK

        trace = getattr(self, "_trace", NULL_GATEWAY_TRACE_HOOK)
        if trace is NULL_GATEWAY_TRACE_HOOK:
            return
        sess = (
            getattr(bot, "_session", None)
            or getattr(bot, "_session_mgr", None)
        )
        if sess is not None and hasattr(sess, "_trace"):
            sess._trace = trace

    def _register_channel_shell_cfg(
        self, channel_name: str, config: Any, ch_cfg: Dict[str, Any]
    ) -> None:
        """Remember a channel's shell, workspace and default tools for per-message routed agents.

        ``_create_bot`` applies ``enable_shell_tools`` to the default channel
        clone, but ``_inject_routing_handler`` swaps in a routed agent per
        message. Recording the channel's shell config here lets that handler
        re-apply the same (idempotent) setup so routed agents are not silently
        stripped of ``execute_command`` despite ``allow_shell: true``. The same
        goes for the folder, the access mode and the default tools of the channel.
        """
        from praisonai_bot.bots._defaults import _workspace_is_set

        for key in [k for k in self._shell_routed_agents if k[0] == channel_name]:
            del self._shell_routed_agents[key]  # built from the settings before these
        if ch_cfg and ch_cfg.get("allow_shell"):
            self._channel_shell_cfg[channel_name] = (config, dict(ch_cfg))
        elif _workspace_is_set(config) or (ch_cfg and ch_cfg.get("default_tools") is not None):
            # A routed agent learns and approves by itself only when the channel says so.
            config = copy.copy(config)
            if ch_cfg.get("auto_approve_tools") is None:
                config.auto_approve_tools = False
            config.metadata = {"learn": False, **(config.metadata or {})}
            self._channel_shell_cfg[channel_name] = (config, dict(ch_cfg))
        else:
            self._channel_shell_cfg.pop(channel_name, None)

    def _resolve_gateway_bind_host(self) -> Optional[str]:
        """Return the interface the gateway actually bound to, for shell wiring.

        The per-channel ``BotConfig`` handed to ``enable_shell_tools`` does not
        carry the gateway's bind host; it lives on the gateway's own server
        config (``self.config.bind_host`` / ``self._host``). Passing it through
        lets the exposure-aware auto-approve downgrade see an externally-bound
        (``0.0.0.0``) gateway that would otherwise be invisible. A tunnel makes
        a loopback bind public as well. Channels start before the server, so
        the CLI override has not been merged yet.
        """
        if getattr(self, "_tunnel_override", None) or getattr(self, "_tunnel_provider", None):
            return "0.0.0.0"
        host = getattr(self.config, "bind_host", None) or getattr(self, "_host", None)
        return str(host) if host else None

    def _apply_channel_shell(
        self, channel_name: str, agent: "Agent"
    ) -> "Agent":
        """Return a variant of a routed agent with this channel's shell, workspace and tools.

        No-op (returns the same instance) when the channel sets none of them.
        When it does, the routed agent is cloned once per
        ``(channel, agent)`` and shell-enabled, so the shared agent used by
        other non-shell channels never gains ``execute_command`` and the setup
        is computed once rather than on every inbound message.
        """
        entry = self._channel_shell_cfg.get(channel_name)
        if not entry or agent is None:
            return agent
        config, ch_cfg = entry
        cache_key = (channel_name, id(agent))
        cached = self._shell_routed_agents.get(cache_key)
        if cached is not None:
            return cached
        # Resolve the *platform* (slack/telegram/...) — not the per-message chat
        # type — so SlackApproval wiring in enable_shell_tools keys correctly.
        platform = str(ch_cfg.get("platform") or channel_name).lower()
        try:
            from praisonai_bot.bots._defaults import (
                _sync_approval_registry,
                _workspace_is_set,
                apply_bot_smart_defaults,
                enable_shell_tools,
            )

            clone = agent.clone_for_channel() if hasattr(agent, "clone_for_channel") else agent
            # clone_for_channel() does not carry user_id (Issue #6033).
            if getattr(agent, "user_id", None):
                clone.user_id = agent.user_id
            clone = apply_bot_smart_defaults(clone, config)
            enabled = enable_shell_tools(
                clone,
                config,
                ch_cfg,
                channel_type=platform,
                gateway_bind_host=self._resolve_gateway_bind_host(),
            )
            # Reuse the durable approval backend the channel adapter already
            # renders and resolves (#6032); a fresh per-clone one has no sender.
            # Only when it gates the same chat with the same or a narrower
            # approver set, so a routed shell agent is never gated more loosely.
            from praisonai_bot.bots._presentation_approval_backend import (
                PresentationApprovalBackend,
            )

            shared = getattr(
                self._channel_bots.get(channel_name), "_approval_backend", None
            )
            own = getattr(enabled, "_approval_backend", None)
            if (
                isinstance(shared, PresentationApprovalBackend)
                and isinstance(own, PresentationApprovalBackend)
                and shared._target == own._target
                and (
                    own._allowed_actors is None
                    or (
                        shared._allowed_actors is not None
                        and shared._allowed_actors <= own._allowed_actors
                    )
                )
            ):
                enabled._approval_backend = shared
                _sync_approval_registry(enabled)
            self._shell_routed_agents[cache_key] = enabled
            return enabled
        except Exception as exc:
            logger.warning(
                "Failed to apply shell config to routed agent on channel %r: %s",
                channel_name,
                exc,
            )
            if _workspace_is_set(config):  # no tools without the folder or the limit asked for
                agent = agent.clone_for_channel()
                agent.tools = []
            return agent

    @staticmethod
    def _inject_channel_prompt_hint(
        agent: "Agent", channel_type: str, override: Optional[str] = None
    ) -> None:
        """Append a channel's ``system_prompt_hint`` to the agent prompt.

        Issue #3621: the ``ChannelDescriptor`` contract promises a channel's
        ``system_prompt_hint`` reaches the agent prompt, and
        ``get_channel_system_prompt_hint()`` already resolves it, but nothing
        called it — so a plugin channel's declared constraints never reached the
        model. This is the missing consumer.

        The model prompt is built from ``backstory``/``system_prompt`` (see
        ``Agent`` — ``instructions`` is only read once at construction and is
        *not* re-consumed at inference), so the hint must be appended to the
        effective prompt fields to actually reach the model. We update
        ``backstory`` and rebuild ``system_prompt`` (the runtime prefers the
        latter) so the hint lands on the durable path used by the standard
        prompt builder.

        ``override`` is the per-channel ``system_prompt_hint`` from gateway.yaml
        (Issue #7014): a string replaces the channel default and ``""`` opts out;
        ``None`` keeps the default.

        No-op when the resolved hint is empty or already present (idempotent
        across hot-reload / re-clone). Deterministic ordering (single trailing
        append) keeps the prompt prefix cache-stable.
        """
        if override is None:
            try:
                from praisonai_bot.bots._registry import get_channel_system_prompt_hint

                override = get_channel_system_prompt_hint(channel_type)
            except Exception as exc:  # pragma: no cover — defensive, optional seam
                logger.debug(
                    "Channel prompt-hint lookup skipped for %r: %s", channel_type, exc
                )
                return
        hint = override.strip() if isinstance(override, str) else ""
        if not hint:
            return
        backstory = getattr(agent, "backstory", "") or ""
        if hint in backstory:
            return
        agent.backstory = f"{backstory}\n\n{hint}".strip()
        # Rebuild the cached system prompt so the hint reaches the model on the
        # standard prompt path (runtime prefers ``system_prompt`` when set).
        try:
            agent.system_prompt = (
                f"{agent.backstory}\n\nYour Role: {getattr(agent, 'role', '')}\n\n"
                f"Your Goal: {getattr(agent, 'goal', '')}"
            ).strip()
        except Exception as exc:  # pragma: no cover — defensive
            logger.debug("Channel prompt-hint system_prompt rebuild skipped: %s", exc)
        # Keep ``instructions`` consistent for any introspection/telemetry that
        # reads it, without relying on it for the model prompt.
        instructions = getattr(agent, "instructions", None)
        if isinstance(instructions, str) and hint not in instructions:
            agent.instructions = f"{instructions}\n\n{hint}".strip()
        logger.debug("Injected channel system_prompt_hint for %r", channel_type)

    def _create_bot(
        self,
        channel_type: str,
        token: str,
        agent: "Agent",
        config: Any,
        ch_cfg: Dict[str, Any],
    ) -> Any:
        """Create a bot instance for the given channel type."""
        # Clone agent to prevent channel-specific settings from leaking between channels
        # Use clone_for_channel() instead of copy.deepcopy() to avoid RLock issues (fixes #1746)
        source_user_id = getattr(agent, "user_id", None)
        agent = agent.clone_for_channel()
        # clone_for_channel() does not carry user_id; bot-injected memory keys
        # on it, so keep the registered agent's stable id (Issue #6033).
        if source_user_id:
            agent.user_id = source_user_id
        
        # Apply smart defaults to agent (same logic as Bot() wrapper)
        from praisonai_bot.bots._defaults import apply_bot_smart_defaults, enable_shell_tools
        agent = apply_bot_smart_defaults(agent, config)

        # Issue #3621: inject the channel's declared ``system_prompt_hint`` into
        # the per-channel agent so a channel plugin can teach the agent its
        # constraints/affordances (e.g. "plain text only, one short line").
        # The core contract (ChannelDescriptor) names the agent prompt as a
        # consumer, and the helper already exists — this is the missing caller.
        # Appended once at construction on the cloned agent, so it is bounded and
        # prompt-cache-stable. Built-ins ship defaults (Issue #7014); a
        # per-channel ``system_prompt_hint`` in gateway.yaml overrides ("" opts out).
        self._inject_channel_prompt_hint(
            agent, channel_type, ch_cfg.get("system_prompt_hint")
        )

        if ch_cfg.get("allow_shell"):
            agent = enable_shell_tools(
                agent,
                config,
                ch_cfg,
                channel_type=channel_type,
                gateway_bind_host=self._resolve_gateway_bind_host(),
            )

        # Check if agent ended up with zero tools after defaults and warn
        current_tools = getattr(agent, 'tools', None) or []
        if not current_tools:
            logger.warning(
                "Bot for channel %r started with zero tools — chat will be text-only. "
                "Check that `praisonaiagents.tools` is installed and that "
                "`tools: []` is not set explicitly in bot.yaml.",
                ch_cfg.get('platform', channel_type),
            )

        # Route every channel — built-in, register_platform(), or a
        # ``praisonai.channels`` entry point — through the same registry seam
        # that Bot()/probe_channels already use (Issue #3578). Constructing by
        # hand here re-implemented platform dispatch and silently skipped any
        # channel that wasn't one of the seven built-ins; the registry resolves
        # them all, so a plugin channel configured in gateway.yaml now starts
        # with zero edits to this method.
        return self._build_channel_adapter(channel_type, token, agent, config, ch_cfg)

    def _build_channel_adapter(
        self,
        channel_type: str,
        token: str,
        agent: "Agent",
        config: Any,
        ch_cfg: Dict[str, Any],
    ) -> Any:
        """Construct a platform adapter via the shared registry seam.

        Resolves the adapter class through ``resolve_adapter()`` (built-in,
        ``register_platform()``, or ``praisonai.channels`` entry point) and wires
        its constructor kwargs from ``ch_cfg`` plus the per-platform env-var
        fallbacks, mirroring ``Bot._build_adapter``. An unresolvable or
        unconstructable platform is recorded as a degraded channel (visible in
        health/doctor) instead of a silent skip.
        """
        from praisonai_bot.bots._registry import resolve_adapter
        from praisonai_bot.bots.bot import _EXTRA_ENV_MAP

        try:
            adapter_cls = resolve_adapter(channel_type)
        except ValueError:
            logger.warning(
                "Unknown channel type %r — no built-in, registered, or "
                "entry-point adapter resolves it; channel not started.",
                channel_type,
            )
            self._mark_degraded_owner(
                "channel", channel_type, reason="unresolved_platform"
            )
            return None

        # Preserve the prior per-platform token env-var fallbacks so email/
        # AgentMail/Linear channels — whose tokens live in the environment, not
        # gateway.yaml — keep resolving exactly as before this refactor.
        if not token:
            for env_key in _TOKEN_FALLBACK_ENV.get(channel_type, ()):  # noqa: SIM110
                env_val = os.environ.get(env_key, "")
                if env_val:
                    token = env_val
                    break

        # Build adapter kwargs: token + agent + config, then pass through every
        # channel-specific config key (minus platform/token) as the adapter's
        # own constructor kwarg — the same generic pass-through probe_channels
        # uses — and backfill per-platform env vars (e.g. SLACK_APP_TOKEN).
        init_kwargs: Dict[str, Any] = {"token": token, "agent": agent, "config": config}
        extras = _EXTRA_ENV_MAP.get(channel_type, {})
        for param, env_key in extras.items():
            env_val = os.environ.get(env_key, "")
            if env_val:
                init_kwargs[param] = env_val
        for key, value in ch_cfg.items():
            # ``platform``/``token`` are wired explicitly above; ``adapter`` is a
            # loader-only YAML import ref (Issue #4104) that self-registers the
            # class — it must never reach the adapter constructor, whose
            # signature does not accept it. ``system_prompt_hint`` is consumed
            # by the gateway prompt injection (Issue #7014), not the adapter.
            # ``_default_agents`` is for ``_channel_routes``.
            if key in ("platform", "token", "adapter", "system_prompt_hint", "_default_agents"):
                continue
            init_kwargs[key] = value

        supports_streaming = callable(getattr(adapter_cls, "configure_streaming", None))
        streaming = init_kwargs.pop("streaming", None) if supports_streaming else None
        try:
            adapter = adapter_cls(**init_kwargs)
            if supports_streaming:
                from praisonai_bot.bots._streaming import configure_channel_streaming

                configure_channel_streaming(adapter, channel_type, streaming, config)
            # Enforce the capability contract on the gateway construction path
            # too (parity with ``Bot._build_adapter``): a declared-but-unbacked
            # ``supports_*`` flag must fail here — recorded as a degraded
            # channel — rather than surfacing later inside a live turn.
            from praisonai_bot.bots.bot import Bot

            Bot._verify_capability_contract(adapter)
            return adapter
        except Exception as exc:
            logger.warning(
                "Failed to construct channel %r adapter: %s", channel_type, exc
            )
            self._mark_degraded_owner(
                "channel", channel_type, reason="adapter_construction_failed"
            )
            return None

    async def _run_bot_safe(self, name: str, bot: Any) -> None:
        """Run a single bot with supervision and resilient error handling.

        Uses the channel supervisor for unlimited retries with error classification,
        exponential backoff, and operator controls.
        """
        async def start_bot(name: str, bot: Any) -> None:
            """Start function for the supervisor."""
            # TelegramBot special handling: run_polling() tries to manage
            # its own event loop which conflicts with our gateway loop.
            # Use the lower-level API instead.
            if self._is_telegram_bot(bot):
                self._inject_routing_handler(name, bot)
                await self._start_telegram_bot_polling(name, bot)
            elif type(bot).__name__ in ("WhatsAppBot", "LinearBot", "WebhookBot"):
                # WhatsApp/Linear/Webhook run their own aiohttp webhook servers
                self._inject_routing_handler(name, bot)
                await bot.start()
            else:
                # Inject routing-aware handler for Discord/Slack
                self._inject_routing_handler(name, bot)
                await bot.start()
        
        # Issue #3021: crash-loop breaker. When a restart-loop guard is
        # configured, record each supervised boot that ends by crashing and,
        # once the guard trips (>= max_restarts within window_seconds), stop
        # auto-resurrecting this channel instead of hammering a tight restart
        # loop. No-op when the guard is unconfigured, so existing unlimited-retry
        # behaviour is unchanged by default.
        guard = self._restart_loop_guard
        if guard is None:
            await self._channel_supervisor.run(name, bot, start_bot)
            return
        while self._is_running:
            try:
                await self._channel_supervisor.run(name, bot, start_bot)
                guard.reset()
                return
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if guard.record(now=time.monotonic()):
                    logger.error(
                        "Channel '%s' crash-loop breaker tripped "
                        "(>= %d restarts in %ss); halting auto-resume: %s",
                        name, guard.max_restarts, guard.window_seconds, e,
                    )
                    return
                logger.warning(
                    "Channel '%s' supervisor exited with error; retrying: %s",
                    name, e,
                )

    @staticmethod
    def _is_telegram_bot(bot: Any) -> bool:
        """Check if a bot instance is a TelegramBot."""
        return type(bot).__name__ == "TelegramBot"

    def _inject_routing_handler(self, channel_name: str, bot: Any) -> None:
        """Inject a routing-aware on_message handler into a Discord/Slack bot.

        This overrides the bot's default agent with a dynamically-resolved
        agent based on the gateway's routing rules for each incoming message.
        """
        gateway = self

        if not hasattr(bot, "on_message"):
            from praisonai_bot.bots.webhook import WebhookBot

            if isinstance(bot, WebhookBot):
                bot._on_inbound = lambda: self._record_channel_inbound(channel_name)
            return

        def _facts_of(message):
            """The routing context of a message, and the facts its route is chosen by."""
            # Determine routing context from channel type
            ch_type = message.channel.channel_type if message.channel else ""
            is_dm = ch_type in ("dm", "private")
            routing_ctx = gateway._determine_routing_context(
                channel_name, {"chat_type": ch_type, "is_dm": is_dm}
            )
            # Build richer facts for binding-based routing (Issue #2225)
            sender = message.sender
            peer = getattr(sender, "user_id", None) if sender else None
            roles = []
            sender_meta = getattr(sender, "metadata", None) if sender else None
            if isinstance(sender_meta, dict):
                raw_roles = sender_meta.get("roles")
                if isinstance(raw_roles, list):
                    roles = [str(r) for r in raw_roles]
            channel_id = getattr(message.channel, "channel_id", None) if message.channel else None
            account = _routing_bot_account(bot)
            # Thread / guild / parent facts for finer routing (Issue #4839).
            # ``thread_id`` is on the envelope already; guild id and thread
            # parent, where a platform surfaces them (e.g. Discord), ride in
            # the channel metadata so no new envelope field is required.
            thread_id = getattr(message, "thread_id", None)
            channel_meta = getattr(message.channel, "metadata", None) if message.channel else None
            guild_id = None
            parent_channel_id = None
            if isinstance(channel_meta, dict):
                guild_id = (
                    channel_meta.get("guild_id")
                    or channel_meta.get("server_id")
                    or channel_meta.get("workspace_id")
                )
                parent_channel_id = (
                    channel_meta.get("parent_channel_id")
                    or channel_meta.get("parent_id")
                )
            if thread_id is not None and gateway._is_telegram_bot(bot):
                parent_channel_id = channel_id  # a forum topic lives in its chat
            return routing_ctx, gateway._build_route_facts(
                routing_ctx,
                peer=peer,
                roles=roles,
                channel_id=channel_id,
                account=account,
                thread_id=thread_id,
                guild_id=guild_id,
                parent_channel_id=parent_channel_id,
            )

        # Commands run before the handler below, and need the profile too.
        (getattr(bot, "_adapter", None) or bot)._profile_of = lambda message: gateway._resolve_profile_for_message(
            channel_name, facts=_facts_of(message)[1]
        )

        @bot.on_message
        async def _routed_message_handler(message):
            if not message.sender:
                return
            gateway._record_channel_inbound(channel_name)
            routing_ctx, facts = _facts_of(message)
            agent = gateway._resolve_agent_for_message(
                channel_name, routing_ctx, facts=facts
            )
            if agent:
                # Routed agents come straight from self._agents and lack the
                # shell setup applied to the default channel clone; re-apply it
                # here so ``allow_shell: true`` also covers routed turns.
                agent = gateway._apply_channel_shell(channel_name, agent)
                bot.set_agent(agent)
            # Bind the route to this message's own task: the adapter may wait
            # (reaction, debounce, typing) before its ``chat()``, and another
            # message can be routed meanwhile. A route without a tool policy
            # (Issue #2298) or profile (Issue #4341) binds ``None``.
            for owner in (bot, getattr(bot, "_adapter", None)):
                session = getattr(owner, "_session", None) or getattr(
                    owner, "_session_mgr", None
                )
                if hasattr(session, "bind_turn"):
                    session.bind_turn(
                        agent,
                        gateway._resolve_tool_policy_for_message(
                            channel_name, facts=facts
                        ),
                        gateway._resolve_profile_for_message(channel_name, facts=facts),
                    )
                    break

        # Lets ``/retry`` resolve its route without calling other handlers.
        _routed_message_handler.resolves_route = True

        logger.info(f"Injected routing handler for channel '{channel_name}'")

    async def _start_telegram_bot_polling(self, name: str, bot: Any) -> None:
        """Start a TelegramBot using low-level PTB API for shared event loop.

        Uses ``initialize() -> start() -> updater.start_polling()`` instead
        of the high-level ``run_polling()`` which owns the event loop.
        """
        try:
            from telegram import Update
            from telegram.ext import Application
        except ImportError:
            logger.error("python-telegram-bot not installed, cannot start Telegram channel")
            return

        app = Application.builder().token(bot._token).build()

        # Copy handlers from the bot's application if it was already built
        # Otherwise, re-build handlers here using the bot's setup logic
        bot._application = app
        bot._started_at = time.time()

        # Get bot info
        bot_info = await app.bot.get_me()
        from praisonaiagents.bots import BotUser
        bot._bot_user = BotUser(
            user_id=str(bot_info.id),
            username=bot_info.username,
            display_name=bot_info.first_name,
            is_bot=True,
        )

        # Set up message handler with routing support
        channel_name = name
        gateway = self
        # Turn handlers run with ``block=False`` so an approval tap can be
        # dispatched while a turn waits on it (#6032). This lock keeps turns and
        # /new strictly one at a time, as PTB's sequential dispatch did before,
        # so staged profiles, debounce batches and resets never interleave.
        turn_lock = asyncio.Lock()
        # Photos and files are downloaded before a message queues for the lock.
        # This keeps a question from overtaking the photo it is about. One order
        # for each chat, so a slow download does not hold up the other chats.
        from praisonai_bot.bots._debounce import ArrivalOrder

        orders: dict[Any, ArrivalOrder] = defaultdict(ArrivalOrder)
        # Messages that ``bot.drain()`` has to answer if it cuts their turn.
        unanswered = getattr(bot, "_unanswered", {})
        # Bumped when ``/new`` arrives; ``resets_done`` records it once it has
        # run under ``turn_lock``. A message that was buffered in the debounce
        # window before the reset must not run its turn afterwards: it would
        # replay pre-reset text into the fresh conversation (and the user
        # already saw "Session reset"). One sent after ``/new``, while the reset
        # still waits for a running turn, belongs to the fresh conversation.
        # Keyed by the *session* the turn uses, not by the bot or by the
        # debounce window: with ``session_scope='per_chat'`` a whole group
        # shares one session across senders, and with ``per_user`` one sender
        # shares one session across chats. Reusing the debounce key (which must
        # stay per conversation) would let one member's ``/new`` drop another
        # member's buffered text, or miss a reset issued from a sibling chat.
        reset_generations: dict[str, int] = {}
        resets_done: dict[str, int] = {}

        def _topic_id(update: Update, message: Any) -> str:
            """The forum topic, which has its own transcript with ``per_chat``.

            A reply outside a forum also has a thread id, but is not a topic.
            """
            in_topic = getattr(update.message, "is_topic_message", False)
            return (getattr(message, "thread_id", None) or "") if in_topic else ""

        def _session_key(message: Any, chat_id: str, topic: str) -> str:
            """The key ``chat()``/``reset()`` will use for this turn."""
            user_id = message.sender.user_id if message.sender else "unknown"
            session = getattr(bot, "_session", None)
            storage_key = getattr(session, "_storage_key", None)
            if storage_key is None:  # defensive: no session yet
                return f"{user_id}|{chat_id}"
            try:
                return storage_key(
                    user_id,
                    account=getattr(bot.config, "account", "default"),
                    chat_id=chat_id,
                    thread_id=topic,
                )
            except Exception:  # pragma: no cover — defensive
                return f"{user_id}|{chat_id}"

        async def handle_message(update: Update, context: Any):
            # ``turn_lock`` is taken inside ``_handle_message`` once the
            # debounce window has resolved: a burst's callers must all reach
            # ``debounce()`` before any of them runs a turn, otherwise the
            # lock serialises the wait itself and every buffered message
            # dispatches its own turn (Issue #6717).
            with orders[getattr(update.message, "chat_id", None)].join() as place:
                try:
                    if message := await _accept_inbound(update):
                        await _run_turn(update, message, place=place)
                finally:
                    unanswered.pop(id(update), None)

        def in_turn_order(handler):
            @functools.wraps(handler)
            async def run(update: Update, context: Any):
                track = getattr(bot, "_track_unanswered", None)
                if callable(track):
                    track(update)
                try:
                    with orders[getattr(update.message, "chat_id", None)].join() as place:
                        await place.reached()
                    async with turn_lock:
                        await handler(update, context)
                finally:
                    unanswered.pop(id(update), None)
            return run

        async def _accept_inbound(update: Update, command: str = ""):
            from praisonai_bot.bots._group_policy import record_passive_group_message
            from praisonai_bot.bots.telegram import process_inbound_telegram_message

            message = await process_inbound_telegram_message(
                update, bot,
                on_passive=lambda seen: record_passive_group_message(
                    bot, seen, thread_id=_topic_id(update, seen)
                ),
            )
            if message:
                self._record_channel_inbound(name)
                user_id = message.sender.user_id if message.sender else "unknown"
                if command and not bot._command_policy.can_run(user_id, command):
                    await update.message.reply_text(f"⛔ You are not permitted to run /{command}")
                    return None
            return message

        def _route(update: Update, message: Any):
            """The agent for this message, and the facts it was chosen by."""
            user_id = message.sender.user_id if message.sender else "unknown"
            # Determine routing context
            chat_type = update.message.chat.type if update.message.chat else "private"
            routing_ctx = gateway._determine_routing_context(
                "telegram", {"chat_type": chat_type}
            )
            # Build richer facts for binding-based routing (Issue #2225)
            chat_id = (
                str(update.message.chat.id)
                if update.message.chat is not None
                else None
            )
            account = _routing_bot_account(bot)
            # Forum-topic id doubles as the thread fact for per-thread routing
            # (Issue #4839); the parent is the chat the topic lives under.
            thread_id = getattr(message, "thread_id", None)
            facts = gateway._build_route_facts(
                routing_ctx,
                peer=user_id,
                channel_id=chat_id,
                account=account,
                thread_id=thread_id,
                parent_channel_id=chat_id if thread_id is not None else None,
            )
            agent = gateway._resolve_agent_for_message(
                channel_name, routing_ctx, facts=facts
            )
            if not agent:
                agent = bot._agent  # fallback to default (already shell-enabled)
            else:
                # Routed agents come from self._agents without the shell setup
                # applied to the default channel clone; re-apply so allow_shell
                # also covers routed turns.
                agent = gateway._apply_channel_shell(channel_name, agent)
            return agent, facts

        async def _run_turn(
            update: Update, message: Any, prompt: Optional[str] = None,
            *, place: Any = None, replay: bool = False,
        ):
            """Run one turn. With *prompt*, for a command that holds ``turn_lock``."""
            unanswered[id(update)] = update.message
            user_id = message.sender.user_id if message.sender else "unknown"
            chat_id = (
                str(update.message.chat.id)
                if update.message.chat is not None
                else None
            )
            thread_id = getattr(message, "thread_id", None)
            topic = _topic_id(update, message)
            agent, facts = _route(update, message)
            # Per-route toolset scope for this inbound message (Issue #2298).
            tool_policy = gateway._resolve_tool_policy_for_message(
                channel_name, facts=facts
            )
            # Ack reaction — show processing indicator.
            # Scope-gated like the standalone Telegram adapter so ambient group
            # chatter the bot won't answer is not acked (Greptile #4293): a
            # private chat is direct; a reply to the bot counts as a mention.
            ack_ctx = None
            if bot._ack.enabled and bot._ack.should_ack_message(message):
                async def _tg_react(emoji, **kw):
                    try:
                        from telegram import ReactionTypeEmoji
                        await app.bot.set_message_reaction(
                            chat_id=update.message.chat_id,
                            message_id=update.message.message_id,
                            reaction=[ReactionTypeEmoji(emoji=emoji)],
                        )
                    except Exception:
                        pass
                async def _tg_unreact(emoji, **kw):
                    try:
                        await app.bot.set_message_reaction(
                            chat_id=update.message.chat_id,
                            message_id=update.message.message_id,
                            reaction=[],
                        )
                    except Exception:
                        pass
                ack_ctx = await bot._ack.ack(react_fn=_tg_react)

            # Same identifiers the standalone adapter passes, so ingress dedup
            # and ``session_scope: per_chat`` work in gateway mode (#6032).
            _session_ids = {
                "chat_id": chat_id or "",
                "message_id": str(update.message.message_id),
                "account": getattr(bot.config, "account", "default"),
            }
            if getattr(getattr(bot, "_session", None), "_session_scope", "") == "per_chat":
                # A shared transcript needs the topic and the name of the speaker.
                _session_ids["thread_id"] = topic
                _session_ids["user_name"] = (
                    getattr(message.sender, "username", None)
                    or getattr(message.sender, "display_name", None) or ""
                )

            if replay:
                _session_ids["replay"] = True

            streamer = None
            attachments: List[str] = []
            try:
                # The eligibility gate lives in the bot's debounce module, which
                # binds the core predicate when the installed core has it and a
                # dependency-free mirror otherwise, so this handler cannot fail
                # to import on an older core.
                from praisonai_bot.bots._debounce import join_burst, should_debounce_inbound

                # Media eligibility comes from the native update: this
                # handler also serves voice/audio delegations whose
                # transcripts cache nothing (Issue #6717 debounce contract).
                _native_media = bool(
                    getattr(update.message, "photo", None)
                    or getattr(update.message, "video", None)
                    or getattr(update.message, "document", None)
                    or getattr(update.message, "voice", None)
                    or getattr(update.message, "audio", None)
                    or getattr(update.message, "sticker", None)
                )
                generation = reset_generations.get(
                    _session_key(message, chat_id or "", topic), 0
                )
                if prompt is None:
                    # The generation above is read first, so that ``/new`` also
                    # drops a photo that is still being downloaded.
                    attachments = await bot._cache_inbound_telegram_media(update)
                    album = getattr(update.message, "media_group_id", None)
                    if album:
                        merged = await bot._album.collect(
                            str(album), attachments, message.content
                        )
                        attachments = []  # the merged turn removes the files
                        if merged is None:
                            if ack_ctx:
                                await bot._ack.clear(ack_ctx, unreact_fn=_tg_unreact)
                            return
                        attachments = merged.attachments
                        message.content = merged.caption or message.content
                if attachments:
                    _session_ids["attachments"] = attachments
                # Render any resolved reply/quote context (Issue #5223) so gateway
                # agents honour the referent too, matching the standalone adapter.
                # ``prompt_text`` folds the (post-hook, possibly redacted) quoted
                # block above the content; with no quote it is just the content.
                message_text = prompt or (
                    message.prompt_text
                    if hasattr(message, "prompt_text")
                    else message.content
                )
                if prompt is None and chat_id and should_debounce_inbound(
                    # Eligibility is judged on the raw inbound text, exactly as
                    # the standalone adapter does: the prompt above has the
                    # rendered quote block prepended, which would hide a plain
                    # ``stop``/``cancel``/``status`` reply behind the block.
                    # ``message_text`` stays the dispatched payload.
                    message.content, has_media=_native_media
                ):
                    # A reset starts a fresh window, even while the previous
                    # window for this topic is still waiting to flush.
                    key = (user_id, chat_id, thread_id, generation)
                    batch = await join_burst(
                        bot._debouncer, getattr(bot, "_session", None),
                        key, message_text, user_id=user_id,
                        **{k: _session_ids[k] for k in ("chat_id", "message_id", "account")},
                    )
                    if batch is None:
                        # Superseded by a later message in the same burst:
                        # that caller's single turn already carries this
                        # text. Clear this message's processing indicator
                        # (it never gets its own completion).
                        if ack_ctx:
                            await bot._ack.clear(
                                ack_ctx, unreact_fn=_tg_unreact
                            )
                        return
                    message_text = batch.final
                # Control/empty/media-bearing message: dispatch as its own
                # turn, unchanged.
                if not getattr(message, "is_command", False):
                    # ``chat()`` is only reached once the running turn has ended.
                    bot._session.supersede_run(
                        user_id, chat_id or "", _session_ids["message_id"], message.content,
                    )
                if place is not None:
                    await place.reached()
                    place.leave()  # in the queue for the lock from here on
                async with turn_lock if prompt is None else contextlib.nullcontext():
                    if resets_done.get(
                        _session_key(message, chat_id or "", topic), 0
                    ) > generation:
                        # ``/new`` ran while this message waited in the window:
                        # the session it was written for is gone, so drop the
                        # batch instead of replaying it into the fresh one.
                        if ack_ctx:
                            await bot._ack.clear(
                                ack_ctx, unreact_fn=_tg_unreact
                            )
                        return
                    # Per-tenant profile scope (Issue #4341): enter the resolved
                    # route's profile namespace on the session so this turn's
                    # memory/session state is keyed per tenant. ``None`` clears
                    # any prior scope so an unscoped route never inherits another
                    # tenant's namespace. Staged here, not before the debounce
                    # window: a superseded caller must not stage a scope it never
                    # uses, and the scope must be set immediately before the
                    # ``chat()`` that consumes it.
                    _tg_session = getattr(bot, "_session", None)
                    if _tg_session is not None and hasattr(
                        _tg_session, "set_profile_namespace"
                    ):
                        _tg_session.set_profile_namespace(
                            gateway._resolve_profile_for_message(channel_name, facts=facts),
                            agent,
                        )

                    from functools import partial
                    from praisonai_bot.bots._streaming import DraftStreamer, StreamingMode

                    stream_config = bot._streaming_config
                    if stream_config and stream_config.mode != StreamingMode.OFF:
                        send_message = partial(bot.send_message, reply_to=str(update.message.message_id))
                        if message.thread_id and getattr(update.message, "is_topic_message", False):
                            send_message = partial(send_message, thread_id=message.thread_id)
                        streamer = DraftStreamer(
                            bot, str(chat_id), stream_config,
                            rate_limiter=bot._rate_limiter, platform="telegram", send_message=send_message,
                            reply_to=update.message.message_id,
                            thread_id=send_message.keywords.get("thread_id", ""),
                        )
                        try:
                            await streamer.start()
                        except Exception as exc:
                            logger.debug("Telegram draft unavailable for %s: %s", name, safe_log_message(exc))
                            streamer = None
                        else:
                            _session_ids["stream_callback"] = streamer.on_event

                    # In a group or supergroup, a room with ``voices`` posts
                    # each member's turn through that member's own bot into
                    # this chat (and forum topic).
                    from praisonai_bot.bots._room import reply_target

                    _chat_type = getattr(getattr(update.message, "chat", None), "type", "") or ""
                    with reply_target(agent, chat_id, topic, _chat_type) as voiced:
                        # Show typing indicator with renewal during long operation
                        if bot.config.typing_indicator:
                            from praisonai_bot.bots._typing_indicator import with_typing_renewal

                            async def _typing_action():
                                await update.message.chat.send_action("typing")

                            response = await with_typing_renewal(
                                typing_func=_typing_action,
                                operation_coro=bot._session.chat(
                                    agent, user_id, message_text, tool_policy=tool_policy,
                                    **_session_ids,
                                )
                            )
                        else:
                            response = await bot._session.chat(
                                agent, user_id, message_text, tool_policy=tool_policy,
                                **_session_ids,
                            )
                if voiced is not None and voiced.delivered:
                    # Every turn was already posted by its own bot.
                    if streamer is not None:
                        await streamer.abort()
                    if ack_ctx:
                        await bot._ack.done(ack_ctx, react_fn=_tg_react, unreact_fn=_tg_unreact)
                    return
                draft_failed = False
                send_text = True
                send_result = await bot.afire_message_sending(
                    str(chat_id), str(response), reply_to=str(update.message.message_id)
                )
                if send_result["cancel"]:
                    unanswered.pop(id(update), None)
                    if streamer is not None:
                        await streamer.abort()
                    if ack_ctx:
                        await bot._ack.clear(ack_ctx, unreact_fn=_tg_unreact)
                    return
                response = send_result["content"]
                if streamer is not None:
                    from praisonai_bot.bots.media import split_media_from_output

                    text = split_media_from_output(response)["text"]
                    if text:
                        draft_failed = not await streamer.finalize(text)
                        # The adapter already retries and parks failed chunks.
                        # A second full send could duplicate surviving chunks.
                        send_text = False
                    else:
                        await streamer.abort()
                if hasattr(bot, '_send_response_with_media'):
                    # Issue #3623: this handler serves VOICE|AUDIO as well as
                    # TEXT (handle_voice delegates here), so thread whether the
                    # inbound message was a voice/audio memo. Without this the
                    # ``voice.mode: match_inbound`` policy could never fire for
                    # gateway-owned Telegram channels.
                    _reply_thread_id = (
                        int(message.thread_id)
                        if message.thread_id and getattr(update.message, "is_topic_message", False)
                        else None
                    )
                    await bot._send_response_with_media(
                        update.message.chat_id,
                        response,
                        reply_to=update.message.message_id,
                        inbound_was_voice=bool(
                            update.message.voice or update.message.audio
                        ),
                        **({"send_text": send_text} if streamer is not None else {}),
                        **({"message_thread_id": _reply_thread_id} if _reply_thread_id is not None else {}),
                    )
                else:
                    await update.message.reply_text(str(response))
                if draft_failed:
                    if ack_ctx:
                        await bot._ack.clear(ack_ctx, unreact_fn=_tg_unreact)
                    return
                unanswered.pop(id(update), None)
                await bot.afire_message_sent(str(chat_id), response)
                # Done reaction
                if ack_ctx:
                    await bot._ack.done(ack_ctx, react_fn=_tg_react, unreact_fn=_tg_unreact)
            except Exception as e:
                from praisonai_bot.bots._failure import failure_reply_text

                logger.error(f"Agent error in {name}: {safe_log_message(e)}")
                if ack_ctx:
                    await bot._ack.clear(ack_ctx, unreact_fn=_tg_unreact)
                await update.message.reply_text(failure_reply_text(e))
            finally:
                if streamer is not None and streamer.is_streaming:
                    await streamer.abort()
                bot._remove_inbound_media(attachments)

        async def handle_new(update: Update, context: Any):
            if not update.message:
                return
            message = await _accept_inbound(update, "new")
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            chat_id = str(update.message.chat_id) if update.message.chat_id else ""
            # Bump the generation of the session being cleared, so a message
            # buffered for that same session is dropped while a different
            # session's window keeps running.
            topic = _topic_id(update, message)
            session_key = _session_key(message, chat_id, topic)
            generation = reset_generations.get(session_key, 0) + 1
            reset_generations[session_key] = generation
            unanswered[id(update)] = update.message
            try:
                async with turn_lock:
                    # Same route chat() receives, so ``per_chat`` group sessions reset.
                    bot._session.reset(
                        user_id,
                        account=getattr(bot.config, "account", "default"),
                        chat_id=chat_id,
                        thread_id=topic,
                    )
                    resets_done[session_key] = generation
                await update.message.reply_text("Session reset. Starting fresh conversation.")
            finally:
                unanswered.pop(id(update), None)

        # The adapter registers its own handlers, so a channel has the same
        # commands, media and buttons here as in ``bot start``. Turns do not
        # block, so a button tap or /stop is seen while a turn runs (#6032).
        bot._add_handlers(
            handle_message, in_turn_order,
            accept=_accept_inbound,
            agent_for=lambda update, message: _route(update, message)[0],
            run_prompt=_run_turn,
            handle_new=handle_new,
        )
        bot._autowire_agent_approval_backend()

        # Initialize and start using low-level API
        await app.initialize()
        await app.start()
        await app.updater.start_polling(poll_interval=bot.config.polling_interval)

        bot._is_running = True
        logger.info(f"Telegram bot started: @{bot._bot_user.username}")
        try:
            await bot.publish_command_menu(bot.build_command_menu_entries())
        except Exception as exc:  # the menu is a convenience
            logger.debug("Telegram command menu not published for %s: %s", name, safe_log_message(exc))

        # Keep alive until cancelled
        try:
            while True:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            # ``bot.stop()`` may have done some of this already.
            logger.info(f"Stopping Telegram bot '{name}'...")
            if app.updater.running:
                await app.updater.stop()
            if app.running:
                await app.stop()
            await app.shutdown()
            bot._is_running = False

    @staticmethod
    def _channel_session(bot: Any) -> Any:
        """The session manager of a channel bot, or None."""
        return getattr(bot, "_session", None) or getattr(bot, "_session_mgr", None)

    async def _drain_channel_bot(self, name: str, bot: Any, timeout: float) -> None:
        """Let a channel's running turns finish. Bounded, and never raises."""
        try:
            drain = getattr(bot, "drain", None)
            if not callable(drain):
                drain = getattr(self._channel_session(bot), "drain", None)
            if not callable(drain):
                return
            abandoned = await asyncio.wait_for(
                drain(timeout), timeout=timeout + _BOT_STOP_TIMEOUT
            )
            if abandoned:
                logger.warning(
                    "Drain timeout for channel '%s': %d turn(s) abandoned", name, abandoned,
                )
        except asyncio.TimeoutError:
            logger.warning(
                "Drain for channel '%s' exceeded bound (%.1fs); continuing teardown",
                name,
                timeout,
            )
        except Exception as e:
            logger.warning("Error draining channel '%s': %s", name, e)

    async def _stop_channel_bot(self, name: str, bot: Any) -> None:
        """Stop one channel bot with a bounded timeout so a stuck adapter
        cannot keep other channels down during reload or shutdown.
        """
        stop = getattr(bot, "stop", None)
        if not callable(stop):
            return
        try:
            await asyncio.wait_for(stop(), timeout=_BOT_STOP_TIMEOUT)
            logger.info("Stopped bot '%s'", name)
        except asyncio.TimeoutError:
            logger.warning(
                "Timed out stopping bot '%s' after %.1fs; continuing teardown",
                name,
                _BOT_STOP_TIMEOUT,
            )
        except Exception as e:
            logger.error("Error stopping bot '%s': %s", name, e)

    async def stop_channels(self, drain_timeout: Optional[float] = None) -> None:
        """Gracefully stop all running channel bots.

        Args:
            drain_timeout: Optional graceful-drain window (#2375). When set
                and > 0, channel bots first turn new messages away and let
                in-flight agent turns finish and reply before their tasks
                are cancelled. ``0``/``None`` cancels at once.
        """
        # Issue #2375: opt-in graceful drain of in-flight agent turns before
        # we cancel channel tasks. Best-effort and bounded; failures here
        # never block teardown.
        if drain_timeout and drain_timeout > 0:
            # Side by side, so N channels share one window instead of adding up.
            await asyncio.gather(*[
                self._drain_channel_bot(name, bot, drain_timeout)
                for name, bot in list(self._channel_bots.items())
            ])

        # Stop health monitoring first
        await self._channel_supervisor.stop_health_monitoring()
        
        for task in self._channel_tasks.values():
            task.cancel()

        if self._channel_tasks:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*self._channel_tasks.values(), return_exceptions=True),
                    timeout=_BOT_STOP_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "Timed out waiting for channel tasks to cancel after %.1fs",
                    _BOT_STOP_TIMEOUT,
                )
            self._channel_tasks.clear()

        if self._channel_bots:
            await asyncio.gather(*[
                self._stop_channel_bot(name, bot)
                for name, bot in list(self._channel_bots.items())
            ])
            for bot in list(self._channel_bots.values()):
                # As in ``_restart_channel``: no job starts a turn in this session now.
                old_session = self._channel_session(bot)
                if hasattr(old_session, "_delivery_router"):
                    old_session._delivery_router = None

        # Clean up supervisor state for all channels
        for name in list(self._channel_bots.keys()):
            self._channel_supervisor.cleanup(name)

        self._channel_bots.clear()
        # Issue #5146: the shared webhook registry lives alongside
        # ``_channel_bots`` but is populated separately, so clear it on full
        # teardown too — otherwise a removed webhook channel would stay
        # reachable at ``/webhooks/<channel>`` and keep handling requests after
        # it has been stopped.
        self._webhook_channels.clear()
        # Issue #6362: owners are re-registered from config as channels start.
        owner_handles = getattr(self, "_owner_handles", None)
        if owner_handles is not None:
            owner_handles.clear()
        self._routing_rules.clear()
        self._routing_bindings.clear()

    def _diff_config_paths(self, old: Dict[str, Any], new: Dict[str, Any], prefix: str = "") -> Set[str]:
        """Find all paths that differ between old and new configs.
        
        Args:
            old: Old configuration dictionary
            new: New configuration dictionary
            prefix: Current path prefix for recursion
            
        Returns:
            Set of dotted paths where configs differ
        """
        changed = set()
        
        # Check for added/removed keys
        old_keys = set(old.keys()) if old else set()
        new_keys = set(new.keys()) if new else set()
        
        # Keys removed
        for key in old_keys - new_keys:
            path = f"{prefix}.{key}" if prefix else key
            changed.add(path)
        
        # Keys added
        for key in new_keys - old_keys:
            path = f"{prefix}.{key}" if prefix else key
            changed.add(path)
        
        # Keys present in both - check for changes
        for key in old_keys & new_keys:
            path = f"{prefix}.{key}" if prefix else key
            old_val = old[key]
            new_val = new[key]
            
            if isinstance(old_val, dict) and isinstance(new_val, dict):
                # Recurse into nested dicts
                sub_changes = self._diff_config_paths(old_val, new_val, path)
                changed.update(sub_changes)
            elif old_val != new_val:
                changed.add(path)
        
        return changed
    
    def _build_reload_plan(self, changed_paths: Set[str]) -> ReloadPlan:
        """Build a selective reload plan based on changed config paths.
        
        Args:
            changed_paths: Set of dotted paths that changed
            
        Returns:
            ReloadPlan with actions to take
        """
        try:
            from praisonaiagents.gateway.config import ReloadScope, classify_reload
        except ImportError:
            # Issue #3440: the canonical classifier was added in a later core
            # release than the bot's minimum ``praisonaiagents`` pin. On an
            # older-but-supported core it is simply unavailable, so degrade to
            # the fail-safe full restart rather than crashing the live reload.
            logger.warning(
                "praisonaiagents is too old to expose classify_reload; "
                "falling back to full restart for this config change"
            )
            plan = ReloadPlan()
            plan.requires_full_restart()
            return plan

        plan = ReloadPlan()

        for path in changed_paths:
            parts = path.split(".")

            if not parts or not parts[0]:
                continue

            # Issue #3440: the *rules* for hot vs channel-scoped vs full live
            # canonically in core (``classify_reload``) so every runtime builds
            # an identical plan. The wrapper only implements the effects here;
            # anything core cannot classify falls through to ``FULL`` (the
            # fail-safe default for unknown/structural changes).
            scope = classify_reload(path)

            if scope == ReloadScope.HOT:
                # Issue #3378: apply in place without restarting anything.
                plan.hot_reload_paths.add(path)

            elif scope == ReloadScope.CHANNEL:
                # Restart only the affected channel; others keep their
                # connections and in-flight turns.
                plan.add_channel_restart(parts[1])

            elif scope == ReloadScope.AGENTS:
                # Recreate agents only, without bouncing channels.
                plan.reload_agents = True

            else:  # ReloadScope.FULL
                if parts[0] not in ("channels", "scheduler", "routes", "routing"):
                    logger.warning(
                        "Unknown config section changed: %s - triggering full restart",
                        parts[0],
                    )
                plan.requires_full_restart()

        return plan

    def _channel_gate(
        self, name: str, ch_cfg: Dict[str, Any]
    ) -> Callable[[str, str], Tuple[bool, bool]]:
        """The access check of a channel configured with ``ch_cfg`` (#7957).

        Maps a run's ``(sender, chat_id)`` to ``(blocked, admitted)`` by asking
        the functions that the platform's message handler asks. Platforms whose
        handler has no such check admit everyone who is not on ``blocklist``.
        """
        from praisonaiagents.bots import BotConfig
        from praisonai_bot.bots import _unknown_user as access
        from praisonai_bot.bots._channel_access import (
            channel_access_kwargs, is_sender_blocked, split_ids, user_key, whatsapp_filter,
            with_numbers,
        )

        bot = self._channel_bots.get(name)
        store = getattr(bot, "_pairing_store", None) or self.pairing_store
        # A reload can change the platform, so each config has its own rule.
        platform = str(ch_cfg.get("platform") or name).lower()

        def is_paired(user_id: str, channel_type: str) -> bool:
            try:
                return store.is_paired(user_id, channel_type)
            except Exception as e:
                logger.warning("Pairing lookup failed on channel '%s': %s", name, e)
                return False

        settings = channel_access_kwargs(ch_cfg)
        if platform in ("telegram", "discord", "slack"):
            # Their message handlers do not exempt the owner.
            settings.pop("owner_user_id", None)
        channel = SimpleNamespace(
            config=BotConfig(**settings),
            platform=platform,
            _pairing_store=SimpleNamespace(is_paired=is_paired),
        )
        web = platform == "whatsapp" and str(ch_cfg.get("mode")).lower().strip() == "web"
        only = whatsapp_filter(ch_cfg)
        if web:
            channel._respond_to_all = only["respond_to_all"]
            channel._allowed_groups = set(only["allowed_groups"] or ())
            channel._allowed_numbers = [
                *split_ids(only["allowed_numbers"]), *channel.config.allowed_users
            ]
        elif platform == "whatsapp":
            channel.config = with_numbers(channel.config, only)

        def admits(ids: List[str], sender: str, chat_id: str) -> bool:
            if platform == "signal":
                group = "" if chat_id == sender else chat_id
                return access.is_signal_sender_allowed(channel, ids, group)
            if web:
                chat = chat_id if "@g.us" in chat_id else ids[0]
                sent_to = getattr(bot, "_own_messages", {}).get((sender, chat_id))
                if sent_to == "":  # the account's chat with itself
                    return True
                if sent_to and not channel._respond_to_all:
                    return False
                # For its own message, the chat decides, as when it comes in.
                return access.is_web_sender_allowed(channel, "" if sent_to else ids[0], sent_to or chat)
            if platform == "whatsapp":
                return access.is_open_channel_sender_allowed(channel, ids[0], ids[0])
            if platform in ("telegram", "discord", "slack", "email", "agentmail"):
                return access.is_sender_allowed(channel, sender, chat_id)
            return True

        def gate(sender: str, chat_id: str) -> Tuple[bool, bool]:
            ids = [sender]
            if platform == "signal":  # one account has a number and a UUID
                ids = getattr(bot, "_sender_ids", {}).get(sender) or ids
            elif platform == "whatsapp":  # Web runs carry the JID, the check takes its number
                ids = [user_key(sender, platform) or sender]
            username = getattr(bot, "_usernames", {}).get(sender)
            if any(is_sender_blocked(channel.config, i, platform, username) for i in ids):
                return True, False
            return False, admits(ids, sender, chat_id)

        return gate

    def _access_revoked(
        self, name: str, old_ch: Dict[str, Any], new_ch: Dict[str, Any]
    ) -> Callable[[str, str], bool]:
        """Whether a reload takes away the access of a run's ``(sender, chat_id)`` (#7957).

        True when the sender is newly on ``blocklist``, or was admitted under
        the old config and is not under the new one.
        """
        old_gate, new_gate = self._channel_gate(name, old_ch), self._channel_gate(name, new_ch)

        def revoked(sender: str, chat_id: str) -> bool:
            was_blocked, was_admitted = old_gate(sender, chat_id)
            blocked, admitted = new_gate(sender, chat_id)
            return (blocked and not was_blocked) or (was_admitted and not admitted)

        return revoked

    def _stop_revoked_runs(
        self, old_cfg: Dict[str, Any], new_cfg: Dict[str, Any]
    ) -> int:
        """Cancel in-flight runs of users a reload just revoked (#7957).

        Runs before a reload drains channels, so a drain window cannot let a
        now-unauthorised requester's turn keep calling tools or reply. A channel
        that is removed or disabled serves nobody, so all its runs stop. Uses
        the same controllers as ``/stop``. Returns runs cancelled.
        """
        old_channels = (old_cfg or {}).get("channels") or {}
        new_channels = (new_cfg or {}).get("channels") or {}
        cancelled = 0
        for name, old_ch in old_channels.items():
            bot = self._channel_bots.get(name)
            session = getattr(bot, "_session", None) or getattr(
                bot, "_session_mgr", None
            )
            new_ch = new_channels.get(name)
            if session is None or not isinstance(old_ch, dict) or new_ch == old_ch:
                continue
            try:
                if not isinstance(new_ch, dict) or new_ch.get("enabled") is False:
                    def revoked(sender: str, chat_id: str) -> bool:
                        return True
                else:
                    revoked = self._access_revoked(name, old_ch, new_ch)
                stopped = session.cancel_runs_where(revoked, reason="access_revoked")
            except Exception as e:
                logger.warning(
                    "Failed to stop revoked runs on channel '%s': %s", name, e
                )
                continue
            if stopped:
                cancelled += stopped
                logger.info(
                    "Stopped %d in-flight run(s) on channel '%s': access revoked",
                    stopped, name,
                )
        return cancelled

    def apply_hot_reload(
        self, paths: Set[str], new_config: Dict[str, Any]
    ) -> None:
        """Apply hot-reloadable config paths in place (Issue #3378).

        Implements the core ``SupportsHotReload`` protocol: mutate the running
        gateway for the closed set of paths classified as hot-appliable (see
        ``praisonaiagents.gateway.config.HOT_APPLIABLE_KEYS``) without
        restarting channels or agents. Unknown paths never reach here — they
        fall through to the restart plans in :meth:`_build_reload_plan`.

        Best-effort per key: a failure applying one key is logged and does not
        abort the others or the surrounding reload.
        """
        gw_cfg = new_config.get("gateway", {}) or {}

        # Sentinel distinguishing "malformed value -> keep live state" from an
        # explicit disable (None/absent). Assigning None on a malformed value
        # would silently drop a previously-configured live drain window, so a
        # bad hot-reload edit must be a no-op for that key (fail-safe).
        _KEEP = object()

        def _coerce_timeout(value: Any) -> Any:
            """Coerce a YAML/env timeout to a finite non-negative float.

            Returns ``None`` for an explicit disable (value is ``None``) and the
            ``_KEEP`` sentinel for a malformed value so the caller preserves the
            current live timeout instead of clearing it.
            """
            if value is None:
                return None
            try:
                import math as _math
                coerced = float(value)
                if not _math.isfinite(coerced) or coerced < 0:
                    raise ValueError
                return coerced
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid hot-reload timeout %r; keeping current value %s",
                    value,
                    self._reload_drain_timeout,
                )
                return _KEEP

        for path in sorted(paths):
            try:
                if path == "gateway.logging.level" or path.startswith(
                    "gateway.logging.level."
                ):
                    level = (gw_cfg.get("logging") or {}).get("level")
                    if level is not None:
                        level = level.upper() if isinstance(level, str) else level
                        logging.getLogger("praisonai_bot").setLevel(level)
                        logger.info("Hot-applied logging level: %s", level)

                elif path == "gateway.drain_timeout":
                    coerced = _coerce_timeout(gw_cfg.get("drain_timeout"))
                    if coerced is not _KEEP:
                        self._reload_drain_timeout = coerced
                        logger.info(
                            "Hot-applied drain_timeout: %s",
                            self._reload_drain_timeout,
                        )

                elif path == "gateway.reload_drain_timeout":
                    coerced = _coerce_timeout(gw_cfg.get("reload_drain_timeout"))
                    if coerced is not _KEEP:
                        self._reload_drain_timeout = coerced
                        logger.info(
                            "Hot-applied reload_drain_timeout: %s",
                            self._reload_drain_timeout,
                        )
            except Exception as e:  # pragma: no cover - defensive
                logger.warning("Failed to hot-apply %s: %s", path, e)

    async def _restart_channel(
        self,
        channel_name: str,
        channels_cfg: Dict[str, Any],
        drain_timeout: Optional[float] = None,
    ) -> None:
        """Restart a single channel with new configuration.
        
        Args:
            channel_name: Name of the channel to restart
            channels_cfg: Full channels configuration
            drain_timeout: Issue #2533 — optional bounded drain window. When
                set and > 0, the channel's bot is first asked to quiesce
                ingress and let in-flight agent turns finish (reusing the
                bot's ``drain`` coroutine) before its task is cancelled.
                ``None``/0 preserves the prior immediate-restart behaviour.
        """
        logger.info(f"Restarting channel '{channel_name}'...")

        # Issue #2533: drain in-flight turns on this channel before tearing it
        # down, so a reload-driven restart doesn't cut active work. Best-effort
        # and bounded; failures here never block the restart.
        if drain_timeout and drain_timeout > 0:
            await self._drain_channel_bot(
                channel_name, self._channel_bots.get(channel_name), drain_timeout
            )

        # Cancel the existing task first
        if channel_name in self._channel_tasks:
            task = self._channel_tasks[channel_name]
            task.cancel()
            try:
                await asyncio.wait_for(task, timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            del self._channel_tasks[channel_name]
        
        # Stop and clean up the existing bot
        if channel_name in self._channel_bots:
            # Stop the bot
            bot = self._channel_bots[channel_name]
            await self._stop_channel_bot(channel_name, bot)
            
            # A job launched before the restart must not start a turn in the old
            # session (#8562): its history, agent and access rules are outdated.
            old_session = self._channel_session(bot)
            if hasattr(old_session, "_delivery_router"):
                old_session._delivery_router = None

            # Remove from tracking
            del self._channel_bots[channel_name]
            # Issue #5146: drop any shared-listener webhook mount so a reloaded
            # or removed channel doesn't leave a stale handler on /webhooks/.
            self._webhook_channels.pop(channel_name, None)
            # Issue #6362: a removed channel (or one that fails to restart)
            # must not keep its declared owner resolving to the owner id.
            owner_handles = getattr(self, "_owner_handles", None)
            if owner_handles is not None:
                owner_handles.pop(channel_name, None)

            # Clean up supervisor state
            self._channel_supervisor.cleanup(channel_name)
        
        # Remove old routing rules
        if channel_name in self._routing_rules:
            del self._routing_rules[channel_name]
        if channel_name in self._routing_bindings:
            del self._routing_bindings[channel_name]
        # Drop stale shell config + cached routed clones so the reloaded channel
        # rebuilds them from the new config (and a removed allow_shell is honoured).
        self._channel_shell_cfg.pop(channel_name, None)
        for key in [k for k in self._shell_routed_agents if k[0] == channel_name]:
            self._shell_routed_agents.pop(key, None)
        
        # Start the channel again with new config
        self._prune_degraded_channels(channels_cfg)
        if channel_name in channels_cfg:
            ch_cfg = channels_cfg[channel_name]
            await self._start_single_channel(channel_name, ch_cfg)
    
    async def _start_single_channel(self, channel_name: str, ch_cfg: Dict[str, Any]) -> None:
        """Start a single channel with given configuration.
        
        Args:
            channel_name: Name of the channel
            ch_cfg: Channel configuration
        """
        from praisonaiagents.bots import BotConfig
        from praisonai_bot.bots._channel_access import (
            access_note, channel_access_kwargs, with_settings,
        )
        
        channel_type = ch_cfg.get("platform", channel_name).lower()
        token = ch_cfg.get("token", "")
        
        # WhatsApp web mode doesn't require a token
        wa_web_mode = (channel_type == "whatsapp" and
                       ch_cfg.get("mode", "cloud").lower().strip() == "web")
        # Email/AgentMail use env vars for tokens; Signal links a device via a
        # local bridge; ``local`` is the token-free terminal channel; a webhook
        # checks a signature. None require a token in YAML.
        is_email_platform = channel_type in ("email", "agentmail", "signal", "local", "webhook")
        
        if not token and not wa_web_mode and not is_email_platform:
            logger.warning(f"No token for channel '{channel_name}', skipping")
            # Issue #3159: a channel that degrades on hot-reload stays queryable.
            self._degraded_channels[channel_name] = "credential unavailable"
            # Issue #3518: mirror into the shared registry (live producer).
            self._mark_degraded_owner(
                "channel", channel_name, "credential unavailable"
            )
            return
        # Recovered on hot-reload: clear any prior degraded marker.
        self._degraded_channels.pop(channel_name, None)
        self._clear_degraded_owner("channel", channel_name)

        routes = self._channel_routes(ch_cfg)
        self._routing_rules[channel_name] = routes
        self._routing_bindings[channel_name] = self._parse_bindings(
            ch_cfg.get("bindings")
        )
        
        # Resolve default agent for this channel
        default_agent_id = routes.get("default", next(iter(self._agents.keys())) if self._agents else "default")
        default_agent = self._agents.get(default_agent_id)
        if not default_agent:
            logger.warning(f"Default agent '{default_agent_id}' not found for channel '{channel_name}', skipping")
            return
        
        group_policy = ch_cfg.get("group_policy", "mention_only")
        mention_required = (group_policy == "mention_only")
        
        # Extract auto_approve_tools setting (align with start_channels parsing)
        _raw_auto_approve = ch_cfg.get("auto_approve_tools")
        if _raw_auto_approve is None:
            auto_approve_tools = True
        elif isinstance(_raw_auto_approve, str):
            auto_approve_tools = _raw_auto_approve.strip().lower() in ("1", "true", "yes", "on")
        else:
            auto_approve_tools = bool(_raw_auto_approve)
        
        config_kwargs = dict(
            token=token,
            mention_required=mention_required,
            group_policy=group_policy,
            auto_approve_tools=auto_approve_tools,
        )
        config_kwargs.update(channel_access_kwargs(ch_cfg))

        # Issue #5062: honour bot-to-bot opt-in + loop guard on hot-reload too.
        _apply_bot_loop_config(config_kwargs, ch_cfg)
        _apply_session_settings(config_kwargs, ch_cfg)

        config = with_settings(BotConfig(**config_kwargs), ch_cfg)

        # Warn if no allowlist is configured (Issue #2855: deny-aware message).
        if not config.allowed_users and not access_note(config, channel_type):
            self._warn_empty_allowlist(
                channel_name, config.unknown_user_policy, bool(config.allowed_channels),
                channel_type)
        
        # Create the bot using the same pattern as start_channels
        try:
            bot = self._create_bot(channel_type, token, default_agent, config, ch_cfg)
            if bot is None:
                return
            # Record shell opt-in so routed agents also get shell setup (parity
            # with start_channels; see _inject_routing_handler).
            self._register_channel_shell_cfg(channel_name, config, ch_cfg)
            # Issue #2721: enable inbound STT on the hot-reloaded channel too.
            self._enable_stt(bot, config)
            # Issue #2454: stamp the shared admission gate so a channel restarted
            # during hot-reload still enforces the global concurrency ceiling.
            self._stamp_admission_gate(bot)
            self._stamp_delivery_router(bot)
            # Issue #3020: stamp the identity resolver on the hot-reloaded
            # channel too, so a restarted channel keeps cross-platform continuity.
            self._stamp_identity_resolver(bot, channel_name)
            # Issue #3232: re-share the same per-turn LockMap on the hot-reloaded
            # channel so a restarted channel keeps serialising turns on the
            # resolved id alongside its still-running siblings.
            self._stamp_turn_lock_map(bot)
            # Issue #3352: re-share the metrics registry on the hot-reloaded
            # channel so prompt-cache invalidation metering keeps working.
            self._stamp_metrics(bot)
            self._stamp_trace(bot)
            # Issue #3621: re-drive any journaled inbound stranded by a crash on
            # the hot-reloaded channel too, so recovery isn't limited to full
            # gateway boot.
            self._replay_inbound_journal(bot)
            self._channel_bots[channel_name] = bot
            self._stamp_channel_account(bot, channel_name)
            # Issue #5146: a hot-reloaded/restarted webhook channel must be
            # re-mounted on the gateway's shared listener too, otherwise the
            # replacement falls back to its standalone port and
            # ``/webhooks/<channel>`` 404s until a full restart. Same
            # registration path used by ``start_channels``.
            self._maybe_mount_shared_webhook(channel_name, bot)
            logger.info(f"Channel '{channel_name}' ({channel_type}) initialized")
        except Exception as e:
            logger.error(f"Failed to create bot for '{channel_name}': {e}")
            return
        
        # Start the bot using the same pattern as start_channels
        task = asyncio.create_task(self._run_bot_safe(channel_name, bot))
        self._channel_tasks[channel_name] = task
        # Issue #3862: redeliver replies parked by a crash on the hot-reloaded
        # channel too, so recovery isn't limited to full gateway boot.
        self._schedule_outbound_recovery(bot)
        logger.info(f"Started channel '{channel_name}' ({channel_type})")

    async def reload_config(self, config_path: str) -> None:
        """Hot-reload gateway.yaml with diff-driven selective restart.

        Only restarts affected subsystems based on what changed:
        - Agent changes: recreate agents only
        - Single channel changes: restart that channel only
        - Structural changes: full restart (fallback)

        The WebSocket server itself is never restarted.

        Issue #2533: serialized behind ``_reload_lock`` so overlapping triggers
        (file watcher, SIGHUP, back-to-back SIGHUPs) apply one at a time and
        cannot interleave channel/agent mutations across await points.
        """
        # Bind the lock to the running loop lazily; ``__init__`` may run before
        # a loop exists.
        if self._reload_lock is None:
            self._reload_lock = asyncio.Lock()
        async with self._reload_lock:
            try:
                await self._reload_config_locked(config_path)
            finally:
                # Issue #6004: retire MCP clients that neither the committed
                # config nor a restored previous one references (removed or
                # re-specced servers, or ones opened for a rejected candidate).
                self._prune_mcp_pool((self._loaded_config or {}).get("mcp_servers"))

    def _record_reload_status(
        self,
        last_result: str,
        *,
        changed_paths: Tuple[str, ...] = (),
        error: Optional[str] = None,
    ) -> None:
        """Record the outcome of a reload attempt for ``health()`` (Issue #3049).

        Preserves the watcher-liveness flag so a bad edit is visibly *rejected*
        rather than silently ineffective, and operators can see it without
        scraping logs.
        """
        self._reload_status = ReloadStatus(
            watcher="active" if self._reload_watcher_active else "disabled",
            last_result=last_result,
            last_at=time.time(),
            changed_paths=changed_paths,
            error=error,
        )

    async def validate_candidate(
        self, new_config: "Mapping[str, Any]"
    ) -> "CandidateReport":
        """Public :class:`ReloadValidationProtocol` entry point (Issue #5144).

        Build/pre-flight the candidate from ``new_config`` *without* stopping or
        mutating the live runtime, so ``isinstance(gateway,
        ReloadValidationProtocol)`` holds and every reload entry point (SIGHUP,
        ``gateway reload``/``restart``) honours the same "never cut over to an
        unvalidated candidate" contract. Delegates to the synchronous
        :meth:`_validate_candidate`, which does no blocking I/O (it only
        constructs Agent objects), so it is safe to await directly.
        """
        return self._validate_candidate(dict(new_config))

    def _validate_candidate(self, new_cfg: Dict[str, Any]) -> "CandidateReport":
        """Build candidate agents from ``new_cfg`` *without* activating them live.

        Issue #5144: a structural (full-restart) reload tears the live channels
        down before the new config is proven to work, and on a build/start
        failure there is no rollback — a schema-valid but runtime-invalid edit
        (bad tool/model/guardrails wiring) takes a healthy always-on gateway
        offline. This performs the agent-build pre-flight *first*, so the
        highest-risk step is proven before any live channel is drained.

        Crucially, the candidate agents are built into an *isolated* registry
        and returned via :attr:`CandidateReport.candidate` — the live
        ``self._agents`` map is snapshotted and restored, so traffic in-flight
        during the drain window can never observe the not-yet-committed
        candidate. The caller activates the candidate with
        :meth:`_activate_candidate` only after ingress is quiesced
        (``stop_channels``). ``_create_agents_from_config`` writes into
        ``self._agents``, so this temporarily borrows it, captures the built
        maps, then restores the live snapshot exactly.

        Returns a :class:`CandidateReport`; ``ok=False`` means the caller must
        keep the previous config serving and never drain the live channels.
        """
        from praisonaiagents.gateway.config import CandidateReport

        agents_cfg = new_cfg.get("agents", {})
        if not agents_cfg:
            # Nothing to build/prove for agents; channel start remains
            # per-channel fault-tolerant, so the candidate is trivially ok.
            return CandidateReport(ok=True, candidate={"agents": {}, "shell": {}})

        provider_cfg = new_cfg.get("provider", {})
        default_model = provider_cfg.get("model") if provider_cfg else None
        guardrails_cfg = (new_cfg.get("guardrails") or {}).get("registry")
        durable_runs = self._durable_runs_from_config(new_cfg)

        # Borrow the live registries to reuse the existing builder, but always
        # restore them so the live runtime is byte-for-byte untouched until the
        # caller explicitly activates the candidate after ingress is quiesced.
        prev_agents = dict(self._agents)
        prev_shell = dict(self._shell_routed_agents)
        try:
            self._agents.clear()
            self._shell_routed_agents.clear()
            self._create_agents_from_config(
                agents_cfg,
                default_model=default_model,
                guardrails_cfg=guardrails_cfg,
                durable_runs=durable_runs,
                mcp_servers_cfg=new_cfg.get("mcp_servers"),
            )
            self._register_rooms_from_config(new_cfg.get("rooms"))
            candidate = {
                "agents": dict(self._agents),
                "shell": dict(self._shell_routed_agents),
            }
        except Exception as e:
            logger.error(f"Candidate reload rejected — agent build failed: {e}")
            return CandidateReport(
                ok=False, failures=[f"agent build failed: {e}"]
            )
        finally:
            # Restore live agents so no cutover has happened yet — the candidate
            # only goes live via _activate_candidate() after stop_channels().
            self._agents.clear()
            self._agents.update(prev_agents)
            self._shell_routed_agents.clear()
            self._shell_routed_agents.update(prev_shell)
        return CandidateReport(ok=True, candidate=candidate)

    def _activate_candidate(self, candidate: Optional[Dict[str, Any]]) -> None:
        """Install a validated candidate agent registry as the live one.

        Called only after ``stop_channels`` has quiesced ingress, so the swap
        from the previous agents to the proven candidate is atomic from the
        perspective of any new turn. ``None``/empty candidate is a no-op (the
        no-agents-config case), leaving the existing agents in place.
        """
        if not candidate:
            return
        agents = candidate.get("agents")
        if not agents:
            return
        self._agents.clear()
        self._agents.update(agents)
        self._shell_routed_agents.clear()
        self._shell_routed_agents.update(candidate.get("shell", {}))

    @staticmethod
    def _rate_policy_from_config(cfg: Any) -> Any:
        """Build the ``gateway.per_user_per_minute`` policy (#6215); may raise."""
        from ..bots._admission import build_admission_store, build_rate_limit_policy

        gw_cfg = (cfg or {}).get("gateway") or {}
        return build_rate_limit_policy(
            gw_cfg.get("per_user_per_minute", 0),
            store=build_admission_store(gw_cfg.get("admission")),
        )

    def _apply_rate_policy(self, policy: Any) -> None:
        """Install a reloaded per-user budget on the live admission gate (#6215).

        An existing gate is updated in place (bots/API/WS already share it); a
        budget added to a gateway that had no gate builds a rate-only gate,
        which channels started afterwards pick up via ``_stamp_admission_gate``.
        """
        gate = getattr(self, "_admission_gate", None)
        if gate is not None:
            gate.set_rate_limit_policy(policy)
        elif policy is not None:
            from ..bots._admission import AdmissionGate

            self._admission_gate = AdmissionGate(None, rate_limit_policy=policy)

    async def _restore_previous_config(
        self, error: str, changed_paths: Set[str]
    ) -> None:
        """Last-resort restore of the last-known-good config after a failed swap.

        Issue #5144: if a full-restart cutover has already drained the live
        channels and the new channels fail to start, bring the previous working
        config back up so the gateway is never left down. The previous config +
        agents are still stored in ``self._loaded_config``, so this rebuilds
        agents and restarts channels from it, and records a ``rolled_back``-style
        ``failed`` outcome (with the original error) via ``health()``.
        """
        prev_cfg = self._loaded_config
        if not prev_cfg:
            self._record_reload_status(
                "failed",
                changed_paths=tuple(sorted(changed_paths)),
                error=error,
            )
            return
        try:
            try:
                self._apply_rate_policy(self._rate_policy_from_config(prev_cfg))
            except ValueError:
                pass  # previous config was validated when it went live
            prev_agents_cfg = prev_cfg.get("agents", {})
            if prev_agents_cfg:
                provider_cfg = prev_cfg.get("provider", {})
                default_model = provider_cfg.get("model") if provider_cfg else None
                guardrails_cfg = (prev_cfg.get("guardrails") or {}).get("registry")
                durable_runs = self._durable_runs_from_config(prev_cfg)
                self._agents.clear()
                self._shell_routed_agents.clear()
                self._create_agents_from_config(
                    prev_agents_cfg,
                    default_model=default_model,
                    guardrails_cfg=guardrails_cfg,
                    durable_runs=durable_runs,
                    mcp_servers_cfg=prev_cfg.get("mcp_servers"),
                )
                self._register_rooms_from_config(prev_cfg.get("rooms"))
            prev_channels_cfg = prev_cfg.get("channels", {})
            if prev_channels_cfg:
                await self.start_channels(prev_channels_cfg)
            logger.info("Restored previous config after failed reload")
        except Exception as restore_err:  # pragma: no cover - defensive
            logger.error(
                f"Failed to restore previous config after reload failure: "
                f"{restore_err}"
            )
        self._record_reload_status(
            "failed",
            changed_paths=tuple(sorted(changed_paths)),
            error=error,
        )

    @staticmethod
    def _agent_max_retry_limit(agent_def: Mapping[str, Any]) -> Any:
        """Extract ``max_retry_limit`` from an agent YAML block (flat or ``execution``)."""
        limit = agent_def.get("max_retry_limit")
        if limit is None:
            execution = agent_def.get("execution")
            if isinstance(execution, Mapping):
                limit = execution.get("max_retry_limit")
            elif execution is not None:
                from praisonaiagents.config.feature_configs import ExecutionConfig
                from praisonaiagents.config.param_resolver import resolve_execution

                limit = getattr(resolve_execution(execution, ExecutionConfig), "max_retry_limit", None)
        if isinstance(limit, bool):
            raise ValueError(f"Invalid max_retry_limit {limit!r}: expected an integer")
        return limit

    async def _reload_config_locked(self, config_path: str) -> None:
        """Perform the actual hot-reload. Callers must hold ``_reload_lock``."""
        logger.info(f"Hot-reloading gateway config from {config_path}...")
        self._config_path = config_path
        try:
            new_cfg = self.load_gateway_config(config_path)
            operator_policy = self._yaml_operator_policy(new_cfg.get("gateway"))
            self._check_reloaded_auth_token(new_cfg.get("gateway"), operator_policy)
            trusted_proxy_policy = self._yaml_trusted_proxy_auth(new_cfg.get("gateway"))
            if trusted_proxy_policy is None and self._yaml_declares_trusted_proxy():
                # On loopback too: the proxy would go on passing requests to an open gateway.
                _new_gw = new_cfg.get("gateway") if isinstance(new_cfg.get("gateway"), dict) else {}
                if not (self._yaml_auth_token(_new_gw) or self.config.auth_token):
                    raise ValueError(
                        "Cannot remove gateway.auth.trusted_proxy without gateway.auth_token; "
                        "set one, or restart the gateway"
                    )
            # Checked here: a selective reload drops the live agents before it
            # builds the new ones.
            for agent_id, agent_def in (new_cfg.get("agents") or {}).items():
                if isinstance(agent_def, dict) and agent_def.get("tool_retry_policy") is not None:
                    from praisonaiagents.tools.retry import retry_policy_from_yaml

                    try:
                        retry_policy_from_yaml(
                            agent_def["tool_retry_policy"], self._agent_max_retry_limit(agent_def)
                        )
                    except ValueError as e:
                        raise ValueError(f"agents.{agent_id}: {e}") from e
        except (FileNotFoundError, ValueError) as e:
            logger.error(f"Reload failed — config invalid: {e}")
            # Issue #3049: record the failure so the operator sees the edit was
            # rejected in health() instead of just a log line.
            self._record_reload_status("failed", error=str(e))
            return

        # Issue #6004: opening downstream MCP servers waits for their startup
        # handshake, so do it off the serving loop; the agent builders below
        # then reuse the pooled clients without blocking.
        if new_cfg.get("mcp_servers"):
            await asyncio.to_thread(self._warm_mcp_pool, new_cfg.get("mcp_servers"))

        # Issue #3020: reconcile the cross-platform identity resolver from the
        # (possibly changed) top-level ``identity:`` block *before* any channel
        # is (re)started below, so freshly created bots are stamped with the
        # new resolver instead of a stale one. An explicit constructor/CLI
        # resolver is preserved; an unchanged block keeps its live link cache.
        self._reconcile_identity_resolver(new_cfg.get("identity"))

        # First time loading - do full setup
        if self._loaded_config is None:
            # Sign-in rules first, before anything of this file goes live.
            await self._apply_operator_policy(operator_policy)
            await self._apply_trusted_proxy_policy(trusted_proxy_policy, new_cfg.get("gateway"))
            # Issue #3049: don't publish the applied revision until the runtime
            # (channels + agents) has actually been brought up. If any awaited
            # step below raises, we record a ``failed`` outcome and leave the
            # applied revision unset instead of falsely reporting the new config
            # as live.
            try:
                await self.stop_channels()

                # Create agents
                agents_cfg = new_cfg.get("agents", {})
                provider_cfg = new_cfg.get("provider", {})
                default_model = provider_cfg.get("model") if provider_cfg else None
                guardrails_cfg = (new_cfg.get("guardrails") or {}).get("registry")
                durable_runs = self._durable_runs_from_config(new_cfg)
                if agents_cfg:
                    self._agents.clear()
                    # Recreating agents invalidates id()-keyed shell clones.
                    self._shell_routed_agents.clear()
                    self._create_agents_from_config(
                        agents_cfg,
                        default_model=default_model,
                        guardrails_cfg=guardrails_cfg,
                        durable_runs=durable_runs,
                        mcp_servers_cfg=new_cfg.get("mcp_servers"),
                    )
                    self._register_rooms_from_config(new_cfg.get("rooms"))

                # Register inbound trigger hooks (Issue #2281).
                self._apply_hooks_from_config(new_cfg)

                # Start channels
                channels_cfg = new_cfg.get("channels", {})
                if channels_cfg:
                    await self.start_channels(channels_cfg)
            except Exception as e:
                logger.error(f"Initial config load failed during setup: {e}")
                self._record_reload_status("failed", error=str(e))
                raise

            # Setup succeeded — now the runtime genuinely reflects this config.
            self._loaded_config = new_cfg
            self._applied_config_revision = compute_config_revision(new_cfg)
            logger.info("Initial config load complete")
            self._record_reload_status("ok")
            return
        
        # Diff the configs to find what changed
        changed_paths = self._diff_config_paths(self._loaded_config, new_cfg)
        
        if not changed_paths:
            logger.info("No changes detected in config")
            self._record_reload_status("no_changes")
            return
        
        logger.info(f"Config changes detected: {changed_paths}")
        
        # Build reload plan
        plan = self._build_reload_plan(changed_paths)
        
        # Execute reload plan
        if plan.full_restart:
            logger.info("Performing full restart due to structural changes")
            # Issue #5144: validate the candidate (build the new agents) BEFORE
            # draining the live channels. If the build fails, the previous
            # config keeps serving — a schema-valid but runtime-invalid edit is
            # a *rejected* reload, not an outage. The candidate is built into an
            # isolated registry and is NOT yet live: in-flight turns during the
            # drain window keep resolving the previous agents until the cutover
            # commits.
            report = self._validate_candidate(new_cfg)
            # Issue #6215: validate the per-user budget with the candidate so a
            # bad value rejects the reload instead of failing mid-cutover.
            try:
                rate_policy = self._rate_policy_from_config(new_cfg)
            except ValueError as e:
                report.ok = False
                report.failures.append(f"gateway.per_user_per_minute: {e}")
            if not report.ok:
                error = "; ".join(report.failures) or "candidate validation failed"
                logger.error(f"Reload rejected — {error}; keeping previous config")
                self._record_reload_status(
                    "failed",
                    changed_paths=tuple(sorted(changed_paths)),
                    error=error,
                )
                return

            # Candidate proved; drain live channels first so ingress is quiesced,
            # then atomically activate the candidate agents and bring the new
            # channels up. If channel start raises OR every configured channel
            # fails to start, restore the previous working config so the gateway
            # is never left down.
            # Issue #7957: stop revoked users' runs so the drain can't finish them.
            self._stop_revoked_runs(self._loaded_config, new_cfg)
            # Issue #2533: drain in-flight turns before bouncing all channels.
            await self.stop_channels(drain_timeout=self._reload_drain_timeout)

            # Cutover point: candidate agents become live only now that no
            # channel is accepting turns (greptile #1 — never expose the
            # candidate before the cutover commits).
            self._activate_candidate(report.candidate)
            self._apply_rate_policy(rate_policy)

            channels_cfg = new_cfg.get("channels", {})
            try:
                if channels_cfg:
                    await self.start_channels(channels_cfg)
            except Exception as e:
                logger.error(
                    f"Channel start failed during full restart: {e}; "
                    "restoring previous config"
                )
                await self._restore_previous_config(str(e), changed_paths)
                return

            # Issue #5144 (greptile #3): start_channels() is per-channel
            # fault-tolerant — missing credentials / adapter-construction
            # failures are marked *degraded* and skipped rather than raised. So
            # a wholly-broken replacement set returns normally, leaving the old
            # channels stopped while the reload would otherwise commit as ``ok``.
            # If channels were configured but none came up live, treat the
            # cutover as failed and restore the previous config.
            if channels_cfg and not self._channel_bots:
                degraded = "; ".join(
                    f"{name}: {reason}"
                    for name, reason in self._degraded_channels.items()
                ) or "no channels started"
                logger.error(
                    f"All configured channels failed to start ({degraded}); "
                    "restoring previous config"
                )
                await self._restore_previous_config(
                    f"all channels failed to start ({degraded})", changed_paths
                )
                return
        else:
            # Selective reload
            if plan.reload_agents:
                logger.info("Reloading agents...")
                agents_cfg = new_cfg.get("agents", {})
                provider_cfg = new_cfg.get("provider", {})
                default_model = provider_cfg.get("model") if provider_cfg else None
                guardrails_cfg = (new_cfg.get("guardrails") or {}).get("registry")
                durable_runs = self._durable_runs_from_config(new_cfg)
                if agents_cfg:
                    self._agents.clear()
                    # Recreating agents invalidates id()-keyed shell clones.
                    self._shell_routed_agents.clear()
                    self._create_agents_from_config(
                        agents_cfg,
                        default_model=default_model,
                        guardrails_cfg=guardrails_cfg,
                        durable_runs=durable_runs,
                        mcp_servers_cfg=new_cfg.get("mcp_servers"),
                    )
                    self._register_rooms_from_config(new_cfg.get("rooms"))
                    # Other channels look their agent up for each message. A
                    # webhook channel keeps the one it was started with.
                    for name, bot in self._channel_bots.items():
                        if type(bot).__name__ == "WebhookBot":
                            plan.add_channel_restart(name)
                logger.info("Agents reloaded")
            
            # Issue #7957: stop revoked users' runs before any channel drains.
            self._stop_revoked_runs(self._loaded_config, new_cfg)

            # Restart specific channels
            channels_cfg = new_cfg.get("channels", {})
            for channel_name in plan.restart_channels:
                # Issue #2533: drain in-flight turns on this channel first.
                await self._restart_channel(
                    channel_name,
                    channels_cfg,
                    drain_timeout=self._reload_drain_timeout,
                )
            
            # Issue #3378: apply hot-reloadable paths in place — no restart.
            if plan.hot_reload_paths:
                self.apply_hot_reload(plan.hot_reload_paths, new_cfg)

        # Surface a concise summary of what the reload did (Issue #2533).
        if plan.full_restart:
            logger.info("reload applied: full restart")
        else:
            summary_parts = []
            if plan.reload_agents:
                summary_parts.append("agents")
            if plan.restart_channels:
                summary_parts.append(
                    "restart[" + ",".join(sorted(plan.restart_channels)) + "]"
                )
            if plan.hot_reload_paths:
                summary_parts.append(
                    "hot[" + ",".join(sorted(plan.hot_reload_paths)) + "]"
                )
            if summary_parts:
                logger.info("reload applied: " + "; ".join(summary_parts))
        
        # Refresh inbound trigger hooks (Issue #2281) so removed hooks and
        # rotated hook secrets take effect without a full process restart.
        self._apply_hooks_from_config(new_cfg)

        # Issue #4913: reconcile declarative ``schedules:`` on hot-reload so an
        # added, edited or removed schedule takes effect without a full process
        # restart — mirroring the boot-time load. The loader upserts on a stable
        # id and prunes config-owned jobs no longer present, so it is idempotent
        # and safe to run on every reload. No-op when the block is absent.
        self._load_declarative_schedules(new_cfg)

        # Issue #3021: reconcile opt-in lifecycle policies on reload so enabling
        # / disabling scale-to-zero or changing the drain-marker path takes
        # effect without a full process restart. No-op when the ``lifecycle``
        # block is absent and unchanged.
        self._reconcile_lifecycle(new_cfg)

        # Issue #6138: apply changed (or removed) ``gateway.notifications`` to
        # the cached delivery router, which otherwise keeps the boot policy.
        notifications = (new_cfg.get("gateway") or {}).get("notifications") or None
        self.config.notifications = notifications
        if self._delivery_router is not None:
            self._delivery_router.set_notifications(notifications)

        # Issue #8519: a removed tunnel closes now. Its access rules stay until the
        # restart, and any other change of the key needs one too.
        tunnels = [(cfg.get("gateway") or {}).get("tunnel") for cfg in (self._loaded_config, new_cfg)]
        if tunnels[0] != tunnels[1] and not self._tunnel_override:
            if not tunnels[1]:
                await self._close_tunnel()
            logger.warning("gateway.tunnel changed; restart the gateway to apply it fully")

        at_start = [name for name in ("max_rss_mb", "push", "heartbeat_interval")
                    if any(p == f"gateway.{name}" or p.startswith(f"gateway.{name}.") for p in changed_paths)]
        if at_start:
            logger.warning("gateway.%s changed; restart the gateway to apply it", " and gateway.".join(at_start))

        # The listening socket keeps its address and certificate.
        old_gw, new_gw = ((cfg or {}).get("gateway") or {} for cfg in (self._loaded_config, new_cfg))
        kept = [f"gateway.{key}" for key in ("host", "port", "ssl_cert", "ssl_key")
                if old_gw.get(key) != new_gw.get(key)]
        if kept:
            logger.warning("%s changed; restart the gateway to apply it", ", ".join(kept))

        # Issue #2661: pick up a rotated shared gateway secret and force-close
        # every live session that authenticated under the previous secret, so a
        # leaked/revoked credential stops working within one reload cycle
        # without a full process restart.
        await self._apply_auth_secret_rotation(new_cfg)
        await self._apply_operator_policy(operator_policy)
        await self._apply_trusted_proxy_policy(
            trusted_proxy_policy, new_cfg.get("gateway")
        )

        # Update stored config
        self._loaded_config = new_cfg
        # Issue #3049: the config the gateway is *actually running* now has a
        # new revision; record it so health() can be compared against the
        # on-disk revision for drift detection, and record the successful
        # reload outcome with the paths that changed.
        self._applied_config_revision = compute_config_revision(new_cfg)
        self._record_reload_status(
            "ok", changed_paths=tuple(sorted(changed_paths))
        )
        logger.info("Hot-reload complete")

    def _listed_operator_token(self, token: str) -> bool:
        """Whether ``token`` is an operator's own token with at least one scope.

        Compares with every listed token, in constant time each.
        """
        listed = [token_matches(token, str(t)) for t in self.config.auth_scopes or {}]
        return any(listed) and bool(self.config.resolve_scopes(token))

    def _operator_token_known(self, token: str) -> bool:
        """Whether ``token`` may sign in: the shared ``auth_token`` or a listed one."""
        shared = token_matches(token, self.config.auth_token)
        return self._listed_operator_token(token) or shared

    def _log_operator_tokens(self) -> None:
        """Say how many listed tokens can sign in and with what, never the tokens."""
        policy = self.config.auth_scopes
        if not policy:
            return
        grants = [", ".join(self.config.resolve_scopes(t)) for t in policy]
        logger.info(
            "Operator tokens: %d listed (%s)", len(grants),
            "; ".join(grant or "no scopes, cannot sign in" for grant in grants),
        )

    def _yaml_operator_policy(self, gw_cfg: Any) -> Optional[Dict[str, Any]]:
        """Return the operator policy the YAML ``gateway:`` block declares, or None.

        Raises ``ValueError`` when a declared policy cannot be enforced.
        """
        if not isinstance(gw_cfg, dict):
            return None
        _auth = gw_cfg.get("auth")
        try:
            from praisonaiagents.gateway.config import _parse_auth_scopes
        except ImportError:  # older core without per-agent grants
            if gw_cfg.get("auth_scopes") or (isinstance(_auth, dict) and _auth.get("tokens")):
                # A declared policy that cannot be enforced must not start
                # with every operator unconfined (fail closed).
                raise ValueError(
                    "gateway operator policy is declared but the installed "
                    "praisonaiagents cannot enforce it; upgrade praisonaiagents"
                )
            return None
        _yaml_scopes = _parse_auth_scopes(gw_cfg)
        if _yaml_scopes is None:
            return None
        _tokens_form = isinstance(_auth, dict) and isinstance(_auth.get("tokens"), list)
        # ``load_gateway_config`` resolves ``${VAR}`` in values only, so
        # ``auth_scopes`` *keys* still hold placeholders here. An unset
        # var resolves to "" and that entry is dropped (it matches no one).
        _policy = {}
        for _tok, _grant in _yaml_scopes.items():
            _tok = _tok if _tokens_form else self._substitute_env_vars(_tok)
            if _tok:
                _policy[_tok] = _grant
        _declared = _auth.get("tokens") if _tokens_form else gw_cfg.get("auth_scopes")
        if _declared and not _policy:
            # An empty policy means "no policy" (every scope, every agent),
            # so refuse to start rather than fail open.
            raise ValueError(
                "gateway operator policy: every token resolved to empty "
                "(unset ${VAR}?); refusing to start without it"
            )
        return _policy

    async def _apply_operator_policy(self, policy: Optional[Dict[str, Any]]) -> int:
        """Adopt a reloaded operator policy and close the sessions it changes.

        HTTP requests read the live policy. A ``/ws`` client keeps the rights it
        connected with, so one whose grant was removed or changed must sign in
        again. Returns the number of sessions closed.
        """
        running = (self._loaded_config or {}).get("gateway") or {}
        auth = running.get("auth")
        if policy is None and not running.get("auth_scopes") and not (isinstance(auth, dict) and auth.get("tokens")):
            return 0  # the YAML never declared one; keep a policy set in Python
        old, new = self.config.auth_scopes or {}, policy or {}
        if old == new:
            return 0
        self.config.auth_scopes = policy
        self._log_operator_tokens()
        before = {_token_principal(str(t)): grant for t, grant in old.items()}
        after = {_token_principal(str(t)): grant for t, grant in new.items()}
        stale = []
        for client_id in list(self._client_scopes):
            principal = self._client_principals.get(client_id)
            if not old or not new or before.get(principal) != after.get(principal):
                stale.append(client_id)
        for client_id in stale:
            await self._force_close_credentials_rotated(client_id)
        logger.info("Gateway operator policy reloaded; closed %d session(s)", len(stale))
        return len(stale)

    def _yaml_declares_trusted_proxy(self) -> bool:
        """Whether the running YAML, not only Python, set ``gateway.auth.trusted_proxy``."""
        running = (self._loaded_config or {}).get("gateway")
        auth = running.get("auth") if isinstance(running, dict) else None
        return isinstance(auth, dict) and auth.get("trusted_proxy") is not None

    def _drop_generated_auth_token(self) -> bool:
        """Forget a token this process made up; operators sign in at the proxy instead."""
        if not self._auth_token_generated:
            return False
        if os.environ.get("GATEWAY_AUTH_TOKEN") == self.config.auth_token:
            os.environ.pop("GATEWAY_AUTH_TOKEN", None)
        self.config.auth_token = None
        self._auth_token_generated = False
        self._temporary_auth_generation = None
        return True

    def _yaml_trusted_proxy_auth(self, gw_cfg: Any):
        """Parse and validate ``gateway.auth.trusted_proxy`` from YAML, or None.

        Raises ``ValueError`` when the policy is malformed, cannot be enforced
        by the installed core, or lacks non-empty ``trusted_proxies``.
        """
        if not isinstance(gw_cfg, dict):
            return None
        _auth = gw_cfg.get("auth")
        if not isinstance(_auth, dict) or "trusted_proxy" not in _auth:
            return None
        try:
            from praisonaiagents.gateway.config import parse_trusted_proxy_auth
        except ImportError:
            if _auth.get("trusted_proxy") is not None:
                raise ValueError(
                    "gateway.auth.trusted_proxy is declared but the installed "
                    "praisonaiagents cannot enforce it; upgrade praisonaiagents"
                )
            return None
        tp_cfg = parse_trusted_proxy_auth(gw_cfg)
        if tp_cfg is not None:
            tp_override = getattr(self, "_trusted_proxies_override", None)
            if tp_override:
                proxies = [str(p).strip() for p in tp_override if str(p).strip()]
            elif "trusted_proxies" in gw_cfg:
                raw_tp = gw_cfg.get("trusted_proxies")
                proxies = (
                    [str(p).strip() for p in raw_tp if str(p).strip()]
                    if isinstance(raw_tp, (list, tuple))
                    else []
                )
            elif "trusted_proxies" in ((self._loaded_config or {}).get("gateway") or {}):
                proxies = []  # a reload took the list out of the file
            else:
                proxies = [
                    str(p).strip()
                    for p in (getattr(self.config, "trusted_proxies", None) or [])
                    if str(p).strip()
                ]
            if not proxies:
                raise ValueError(
                    "gateway.auth.trusted_proxy requires non-empty gateway.trusted_proxies"
                )
        return tp_cfg

    def _peer_still_trusted(self, peer_ip: str, trusted_proxies: List[str]) -> bool:
        """Return whether ``peer_ip`` still matches ``trusted_proxies``."""
        if not peer_ip or not trusted_proxies:
            return False
        if self._tunnel_provider:
            from .auth import is_loopback

            if is_loopback(peer_ip):
                return False
        try:
            from praisonaiagents.gateway.protocols import is_trusted_hop
        except ImportError:
            try:
                from praisonaiagents.gateway.protocols import (
                    _is_trusted_hop as is_trusted_hop,
                )
            except ImportError:
                return False
        return is_trusted_hop(peer_ip, trusted_proxies)

    async def _apply_trusted_proxy_policy(
        self, policy: Any, new_gw_cfg: Any
    ) -> int:
        """Adopt a reloaded ``gateway.auth.trusted_proxy`` policy and close affected WS sessions."""
        keep_python_policy = policy is None and not self._yaml_declares_trusted_proxy()
        old_policy = getattr(self.config, "trusted_proxy_auth", None)
        old_proxies = [
            str(p).strip()
            for p in (getattr(self.config, "trusted_proxies", None) or [])
            if str(p).strip()
        ]
        new_gw = new_gw_cfg if isinstance(new_gw_cfg, dict) else {}
        old_gw = (self._loaded_config or {}).get("gateway")
        if not getattr(self, "_trusted_proxies_override", None):
            if "trusted_proxies" in new_gw:
                raw_tp = new_gw.get("trusted_proxies")
                self.config.trusted_proxies = (
                    [str(p).strip() for p in raw_tp if str(p).strip()]
                    if isinstance(raw_tp, (list, tuple))
                    else []
                )
            elif isinstance(old_gw, dict) and "trusted_proxies" in old_gw:
                self.config.trusted_proxies = []
        new_proxies = [
            str(p).strip()
            for p in (getattr(self.config, "trusted_proxies", None) or [])
            if str(p).strip()
        ]
        proxies_changed = set(old_proxies) != set(new_proxies)

        if keep_python_policy and not proxies_changed:
            return 0  # YAML never declared one; keep any policy set in Python

        if not keep_python_policy:
            self.config.trusted_proxy_auth = policy
        effective_policy = old_policy if keep_python_policy else policy

        stale = []
        if not keep_python_policy and policy is not None and self._drop_generated_auth_token():
            stale = [c for c in self._client_scopes if c not in self._client_proxy_identities]
        for client_id, identity in list(self._client_proxy_identities.items()):
            if effective_policy is None:
                stale.append(client_id)
                continue
            if proxies_changed:
                peer_ip = self._client_proxy_peers.get(client_id)
                if not peer_ip:
                    ws = self._clients.get(client_id)
                    ws_client = getattr(ws, "client", None) if ws is not None else None
                    peer_ip = getattr(ws_client, "host", None) or ""
                if not self._peer_still_trusted(peer_ip, new_proxies):
                    stale.append(client_id)
                    continue
            if keep_python_policy:
                continue
            old_principal = old_policy.authenticate(identity) if old_policy is not None else None
            new_principal = effective_policy.authenticate(identity)
            header_changed = (
                old_policy is not None
                and old_policy.identity_header != effective_policy.identity_header
            )
            if new_principal is None or new_principal != old_principal or header_changed:
                stale.append(client_id)
        for client_id in stale:
            await self._force_close_credentials_rotated(client_id)
        if stale:
            logger.info(
                "Gateway trusted-proxy policy reloaded; closed %d session(s)",
                len(stale),
            )
        return len(stale)

    def _yaml_auth_token(self, gw_cfg: Dict[str, Any]) -> Optional[str]:
        """The ``auth_token`` of a YAML ``gateway:`` block, with ``${VAR}`` resolved."""
        raw_token = gw_cfg.get("auth_token")
        # YAML without quotes (e.g. ``auth_token: 12345``) parses as int/other;
        # coerce to str so env substitution and the ``os.environ`` assignment
        # never raise ``TypeError`` and leave the reload partially applied.
        if isinstance(raw_token, str):
            return self._substitute_env_vars(raw_token)
        return None if raw_token is None else str(raw_token)

    def _check_reloaded_auth_token(self, gw_cfg: Any, policy: Optional[Dict[str, Any]] = None) -> None:
        """The token rules of :func:`assert_external_bind_safe`, for a reload.

        Raises ``ValueError`` when a gateway on an external interface, or with a
        tunnel, would adopt a placeholder token or an operator token in ``policy``
        that is easy to guess. An empty ``auth_token`` keeps the running token.
        """
        from .auth import GatewayStartupError, check_operator_tokens, is_loopback, is_weak_secret

        if not self._tunnel_provider and is_loopback(getattr(self.config, "bind_host", None) or self._host):
            return
        token = self._yaml_auth_token(gw_cfg) if isinstance(gw_cfg, dict) else None
        try:
            check_operator_tokens(policy, token or self.config.auth_token)
        except GatewayStartupError as exc:
            raise ValueError(str(exc)) from exc
        if token and token != self.config.auth_token and is_weak_secret(token.strip()):
            raise ValueError(
                "gateway.auth_token is a known placeholder value; the gateway listens on an "
                "external interface or has a tunnel, and needs a strong one (openssl rand -hex 16)"
            )

    async def _apply_auth_secret_rotation(self, new_cfg: Dict[str, Any]) -> int:
        """Adopt a rotated shared secret and revoke stale live sessions.

        Issue #2661: the reload loop refreshes hook secrets but historically
        left the *gateway* shared secret and every already-authenticated
        WebSocket session untouched. This reads the new ``gateway.auth_token``
        (with env substitution, matching :meth:`load_gateway_config`), and when
        it differs from the running secret updates ``self.config.auth_token``,
        keeps ``GATEWAY_AUTH_TOKEN`` in sync, and force-closes every session
        stamped with the old secret via :meth:`_revoke_rotated_sessions`.

        The behaviour defaults on; set ``gateway.revoke_on_secret_rotation:
        false`` in the config to opt out (the secret is still adopted for new
        connections, but live sessions are left connected).

        Returns:
            The number of sessions revoked (0 when nothing changed or the
            feature is disabled).
        """
        gateway_cfg = new_cfg.get("gateway", {}) if isinstance(new_cfg, dict) else {}
        if not isinstance(gateway_cfg, dict):
            return 0
        if "auth_token" not in gateway_cfg:
            # No secret declared in the new config: leave the running secret
            # (and every live session) untouched.
            return 0

        new_token = self._yaml_auth_token(gateway_cfg)
        current_token = getattr(self.config, "auth_token", None)
        if not new_token:
            # ``auth_token`` was declared but resolves to empty (e.g. unquoted
            # empty string, or an unset ``${VAR}``). Surface it so an operator
            # clearing the secret isn't left guessing why nothing changed.
            if current_token:
                logger.warning(
                    "Gateway auth_token present in reloaded config but resolved "
                    "to empty; keeping the previous secret and live sessions"
                )
            return 0
        if new_token == current_token:
            return 0

        # Adopt the new secret so subsequent handshakes authenticate against it.
        self.config.auth_token = new_token
        os.environ["GATEWAY_AUTH_TOKEN"] = new_token
        logger.info("Gateway auth secret taken from the config file")

        # Normalise the toggle: env-substituted YAML arrives as a string, so a
        # raw truthiness check would treat "false"/"0" as enabled. Default on.
        revoke_raw = gateway_cfg.get("revoke_on_secret_rotation", True)
        if isinstance(revoke_raw, str):
            revoke_enabled = revoke_raw.strip().lower() in ("1", "true", "yes", "on")
        else:
            revoke_enabled = bool(revoke_raw)
        if not revoke_enabled:
            logger.info(
                "revoke_on_secret_rotation disabled; leaving live sessions "
                "connected under the previous secret"
            )
            return 0
        return await self._revoke_rotated_sessions()

    async def _watch_config(self, config_path: str, poll_interval: float = 5.0, debounce: float = 1.0) -> None:
        """Watch the config file for changes and trigger hot-reload.

        Issue #2533: prefer event-driven watching via ``watchdog`` (inotify /
        FSEvents / ReadDirectoryChangesW) so config changes apply promptly.
        ``watchdog`` is an optional, lazily-imported dependency; when it is
        unavailable — or inotify watches are exhausted — this degrades
        gracefully to the previous mtime-polling loop.

        Args:
            config_path: Path to the config file
            poll_interval: How often to check for changes when polling (seconds)
            debounce: Wait time after detecting change before reloading (seconds)
        """
        self._config_path = config_path
        # Issue #3049: mark hot-reload liveness "active" for the health surface
        # while a watcher (event-driven or polling) is running, and flip it to
        # "disabled" only when the watcher genuinely gives up — so silent
        # degradation is observable rather than assumed-working.
        self._reload_watcher_active = True
        from ._config_watch import ConfigWatch

        try:
            watch = ConfigWatch(config_path)
            if await self._watch_config_event_driven(
                config_path, debounce=debounce, poll_interval=poll_interval, watch=watch,
            ):
                return
            logger.info(
                "Config watcher: event-driven watching unavailable, "
                "falling back to %.1fs polling", poll_interval,
            )
            await self._watch_config_polling(
                config_path, poll_interval=poll_interval, debounce=debounce, watch=watch,
            )
        except asyncio.CancelledError:
            raise
        finally:
            # The watcher has stopped (fell through, errored, or was cancelled);
            # hot-reload is no longer active.
            self._reload_watcher_active = False

    async def _reload_watched_config(self, watch: "ConfigWatch", debounce: float) -> None:
        stamps = watch.snapshot()
        if stamps == watch.files:
            return

        # Keep sampling until the changed files have had a quiet window.
        while True:
            await asyncio.sleep(debounce)
            current = watch.snapshot()
            if stamps == current:
                break
            stamps = current

        watch.refresh()
        try:
            await self.reload_config(watch.path)
        except Exception as exc:
            logger.error("Config reload failed, keeping last-known-good: %s", exc)
            self._record_reload_status(
                "failed", error="Config reload failed. See the gateway logs for details."
            )

    async def _watch_config_event_driven(
        self, config_path: str, debounce: float = 1.0, *, poll_interval: float = 5.0,
        watch: Optional["ConfigWatch"] = None,
    ) -> bool:
        """Watch the current YAML graph with watchdog, or return False to poll."""
        try:
            from watchdog.events import FileSystemEventHandler  # type: ignore
            from watchdog.observers import Observer  # type: ignore
        except Exception:
            return False

        from ._config_watch import ConfigWatch

        watch = watch or ConfigWatch(config_path)
        loop = asyncio.get_running_loop()
        change_event = asyncio.Event()

        class ConfigChangeHandler(FileSystemEventHandler):
            def on_any_event(self, event):
                if event.event_type not in {"modified", "created", "deleted", "moved"}:
                    return
                files = watch.files
                for path in (event.src_path, getattr(event, "dest_path", "")):
                    if path and os.path.normcase(os.path.abspath(os.fsdecode(path))) in files:
                        loop.call_soon_threadsafe(change_event.set)
                        break

        observer = Observer()
        handler = ConfigChangeHandler()
        subscriptions = {}

        def sync_directories():
            directories = {}
            for directory in {os.path.dirname(path) for path in watch.files}:
                if os.path.normcase(os.path.realpath(directory)) != directory:
                    raise OSError(f"Config watch directory changed: {directory}")
                info = os.stat(directory)
                directories[directory] = (info.st_dev, info.st_ino)
            for path, (identity, subscription) in tuple(subscriptions.items()):
                if directories.get(path) != identity:
                    observer.unschedule(subscription)
                    del subscriptions[path]
            for directory in directories.keys() - subscriptions.keys():
                subscription = observer.schedule(handler, directory, recursive=False)
                subscriptions[directory] = (directories[directory], subscription)

        try:
            sync_directories()
            observer.start()
            logger.info("Config watcher active (event-driven) for %s", config_path)
            while True:
                # Detect replacements of watched directories or dropped events
                # without scanning any files outside the current graph.
                if watch.snapshot() == watch.files:
                    try:
                        await asyncio.wait_for(change_event.wait(), timeout=poll_interval)
                    except asyncio.TimeoutError:
                        pass
                change_event.clear()
                await self._reload_watched_config(watch, debounce)
                sync_directories()
        except Exception as exc:
            logger.debug("Could not watch config with watchdog: %s", exc)
            return False
        finally:
            observer.stop()
            if observer.is_alive():
                observer.join(timeout=2.0)

    async def _watch_config_polling(
        self, config_path: str, poll_interval: float = 5.0, debounce: float = 1.0,
        *, watch: Optional["ConfigWatch"] = None,
    ) -> None:
        """Poll the root and its current YAML dependencies for changes."""
        from ._config_watch import ConfigWatch

        watch = watch or ConfigWatch(config_path)
        while True:
            await asyncio.sleep(poll_interval)
            await self._reload_watched_config(watch, debounce)

    # Channel supervision control methods
    
    def pause_channel(self, name: str) -> bool:
        """Pause a channel.
        
        Args:
            name: Channel name
            
        Returns:
            True if channel was paused, False if not found or not running
        """
        return self._channel_supervisor.pause(name)
    
    def resume_channel(self, name: str) -> bool:
        """Resume a paused channel.
        
        Args:
            name: Channel name
            
        Returns:
            True if channel was resumed, False if not found or not paused
        """
        return self._channel_supervisor.resume(name)
    
    def reconnect_channel(self, name: str) -> bool:
        """Force reconnect a channel.
        
        Args:
            name: Channel name
            
        Returns:
            True if channel exists, False otherwise
        """
        return self._channel_supervisor.reconnect(name)
    
    def get_channel_supervision_status(self) -> Dict[str, Any]:
        """Get supervision status for all channels.
        
        Returns:
            Dictionary mapping channel names to their supervision status
        """
        status_dict = {}
        for name, status in self._channel_supervisor.get_all_status().items():
            status_dict[name] = {
                "state": status.state.value,
                "last_error": status.last_error,
                "last_error_time": status.last_error_time,
                "next_retry_at": status.next_retry_at,
                "total_recoveries": status.total_recoveries,
                "manual_pause": status.manual_pause,
            }
        return status_dict
    
    def get_health_monitor_status(self) -> Dict[str, Any]:
        """Get health monitor status.
        
        Returns:
            Dictionary with health monitor status and channel health information
        """
        return self._channel_supervisor.get_health_status()

    # Accepted in the file, but no code of the gateway uses the value yet.
    _WITHOUT_EFFECT = (
        "bind_host", "max_connections", "max_sessions_per_agent", "reconnect_timeout", "cors_origins",
    )

    def _apply_gateway_section(self, gw_cfg: Dict[str, Any]) -> None:
        """Stamp settings that the server reads off ``self.config`` (#6810).

        ``self.config`` is built before the YAML loads, so a setting that is
        validated but not copied here silently keeps its default. An invalid
        value raises ``ValueError``, which stops the start with a config error.
        """
        from praisonaiagents.gateway import config as core_config

        if gw_cfg.get("turn_lock") is not None:
            self.config.turn_lock = core_config.TurnLockConfig.from_dict(gw_cfg["turn_lock"])
        if gw_cfg.get("liveness") is not None:
            self.config.liveness = core_config.LivenessConfig.from_dict(gw_cfg["liveness"])
        # Issue #8580: an executor given in Python wins.
        if gw_cfg.get("executor") is not None and getattr(self.config, "executor", None) is None:
            from praisonaiagents.gateway.protocols import InProcessTurnExecutor
            from ..bots._config_schema import GatewayExecutorSchema
            from .subprocess_executor import SubprocessTurnExecutor

            settings = GatewayExecutorSchema.model_validate(gw_cfg["executor"])
            self._executor = (
                SubprocessTurnExecutor(lambda: self._loaded_config)
                if settings.kind == "subprocess" else InProcessTurnExecutor()
            )
            self.config.executor_limits = (
                settings.limits.model_dump(exclude_none=True) if settings.limits else None
            )
        for key in (
            "heartbeat_interval",
            "preauth_max_connections_per_ip",
            "max_unauthorized_frames",
            "max_connections",
            "max_sessions_per_agent",
            "reconnect_timeout",
        ):
            if gw_cfg.get(key) is not None:
                setattr(self.config, key, int(gw_cfg[key]))
        # Empty means unset, so GATEWAY_ALLOWED_ORIGINS still applies.
        if gw_cfg.get("allowed_origins"):
            self.config.allowed_origins = list(gw_cfg["allowed_origins"])
        tracing = self._tracing_override
        if tracing is None:
            tracing = gw_cfg.get("tracing")
        if self._config_bool(tracing):
            from praisonaiagents.gateway.protocols import NULL_GATEWAY_TRACE_HOOK

            # A hook given in Python always wins.
            if self._trace is NULL_GATEWAY_TRACE_HOOK:
                from praisonaiagents.gateway.trace_events import EventBusGatewayTraceHook

                self._trace = EventBusGatewayTraceHook()
        self._liveness_interval_in_file = "interval_ms" in (gw_cfg.get("liveness") or {})
        self._heartbeat_in_file = gw_cfg.get("heartbeat_interval") is not None
        redis = {k: v for k, v in ((gw_cfg.get("push") or {}).get("redis") or {}).items() if v not in (None, "")}
        if redis:
            self.config.push.redis = core_config.RedisConfig(
                **{k: int(v) if k in ("port", "db") else v for k, v in redis.items()}
            )
        unused = [f"gateway.{name}" for name in self._WITHOUT_EFFECT if gw_cfg.get(name)]
        if unused:
            logger.warning("These settings have no effect yet: %s", ", ".join(unused))
        self.apply_hot_reload({"gateway.logging.level"}, {"gateway": gw_cfg})

    async def start_with_config(
        self, config_path: Union[str, Mapping[str, Any], MultiChannelGatewayConfig]
    ) -> None:
        """Start the gateway with a gateway.yaml configuration.

        This loads agents from the config, starts channel bots, then
        starts the WebSocket server.  All run concurrently.

        Args:
            config_path: Path to gateway.yaml, or an in-memory mapping with
                the same shape. A mapping gets the same validation, migration
                and ``identity:`` handling; file watching and SIGHUP reload
                apply only to a path. Also takes a ``MultiChannelGatewayConfig``
                ``cfg``, on a ``WebSocketGateway(config=cfg.gateway)``. Any
                other gateway raises ``ValueError`` if ``cfg.gateway`` is set.
        """
        if isinstance(config_path, MultiChannelGatewayConfig):
            typed = config_path.gateway
            # The constructor owns the token, session store and executor, so
            # copying some of the settings here would be wrong.
            if typed is not self.config and typed != GatewayConfig():
                raise ValueError(
                    "This gateway was not built with the 'gateway' settings of the typed "
                    "config. Build it as WebSocketGateway(config=cfg.gateway)."
                )
            if any("${" in str(t) for t in (typed.auth_token, *(typed.auth_scopes or ()))):
                raise ValueError(
                    "Typed gateway settings take real tokens, not ${VAR}. Resolve auth_token "
                    "and auth_scopes first, or leave auth_token unset for GATEWAY_AUTH_TOKEN."
                )
            config_path = _typed_config_to_mapping(config_path)
        cfg = self.load_gateway_config(config_path)
        # In-memory config has no file to watch or reload from.
        if isinstance(config_path, Mapping):
            config_path = None

        # Store initial config for diff-driven reload
        self._loaded_config = cfg
        # Issue #3049: record the config source + the applied revision at
        # startup so health() can report which revision is running and detect
        # drift against the on-disk file even before any hot-reload occurs.
        self._config_path = config_path
        self._applied_config_revision = compute_config_revision(cfg)

        # Issue #3020: build the cross-platform identity resolver from the
        # declarative top-level ``identity:`` block so a paired/linked user
        # keeps one continuous session + memory across channels. A resolver
        # passed to the constructor always wins over the YAML block.
        self._reconcile_identity_resolver(cfg.get("identity"))

        # Apply gateway section overrides
        gw_cfg = cfg.get("gateway", {})
        if gw_cfg.get("host"):
            self._host = gw_cfg["host"]
        if gw_cfg.get("port"):
            self._port = int(gw_cfg["port"])
        for key in ("ssl_cert", "ssl_key"):
            if gw_cfg.get(key) is not None:
                setattr(self.config, key, gw_cfg[key])
        if gw_cfg.get("ssl_cert") == "" == gw_cfg.get("ssl_key"):
            logger.warning("gateway: ssl_cert and ssl_key are set but empty (is an "
                           "environment variable unset?), so HTTPS is off")
        self._tunnel_provider = gw_cfg.get("tunnel")
        # The same step as on a reload, so a token in the file wins over one from
        # the environment or code. No client is connected yet.
        await self._apply_auth_secret_rotation(cfg)
        # Issue #5312: resolve the operator-declared trusted-proxy set. CLI
        # ``--trusted-proxy`` (``_trusted_proxies_override``) wins over the YAML
        # ``gateway.trusted_proxies``. Stamp the resolved set onto ``self.config``
        # so the ingress-attribution seam reads it uniformly. Only overwrite when
        # a source actually supplies one — YAML that *omits* ``trusted_proxies``
        # must not wipe a value a Python caller set on ``GatewayConfig`` before
        # ``start_with_config`` (Greptile P1).
        _tp_override = getattr(self, "_trusted_proxies_override", None)
        _trusted = None
        if _tp_override:
            _trusted = [str(p).strip() for p in _tp_override if str(p).strip()]
        elif "trusted_proxies" in gw_cfg:
            _raw_tp = gw_cfg.get("trusted_proxies")
            _trusted = (
                [str(p).strip() for p in _raw_tp if str(p).strip()]
                if isinstance(_raw_tp, (list, tuple))
                else []
            )
        if _trusted is not None:
            try:
                self.config.trusted_proxies = _trusted
            except Exception:  # pragma: no cover - config is always a GatewayConfig
                pass
        # Issue #6253: apply the YAML operator policy (scopes and agent
        # confinement). Only overwrite when the YAML declares one, so a policy
        # a Python caller set on ``GatewayConfig`` survives.
        _policy = self._yaml_operator_policy(gw_cfg)
        if _policy is not None:
            self.config.auth_scopes = _policy
        # Issue #8279: apply YAML trusted-proxy auth policy when declared.
        _yaml_tok = self._yaml_auth_token(gw_cfg)
        if _yaml_tok and (self._auth_token_generated or not self.config.auth_token):
            self.config.auth_token = _yaml_tok
            self._auth_token_generated = False
            self._temporary_auth_generation = None
            os.environ["GATEWAY_AUTH_TOKEN"] = _yaml_tok
        _tp_policy = self._yaml_trusted_proxy_auth(gw_cfg)
        if _tp_policy is not None:
            self.config.trusted_proxy_auth = _tp_policy
            self._drop_generated_auth_token()
        # Issue #3593: the multi-bot CLI builds this gateway with a *default*
        # session config, so ``__init__`` already picked a store before this
        # YAML loaded. Re-read the ``session:`` block here and re-select the
        # store so a documented ``session.persist: false`` opt-out (or a custom
        # store/path) actually takes effect. A store passed to the constructor
        # is explicit and always wins.
        session_yaml = gw_cfg.get("session", gw_cfg.get("session_config"))
        if isinstance(session_yaml, dict) and not self._session_store_explicit:
            try:
                new_session_config = SessionConfig(
                    timeout=int(session_yaml.get("timeout", 3600)),
                    max_messages=int(session_yaml.get("max_messages", 1000)),
                    persist=bool(session_yaml.get("persist", True)),
                    persist_path=session_yaml.get("persist_path"),
                    store=str(session_yaml.get("store", "sqlite") or "sqlite"),
                    resume_window=int(session_yaml.get("resume_window", 86400)),
                )
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "Invalid gateway.session block (%s); keeping current "
                    "session configuration.", exc
                )
            else:
                self.config.session_config = new_session_config
                self._session_store = self._build_session_store(new_session_config)
        # Propagate slow-consumer flow-control limits so YAML/CLI users get the
        # configured ceilings instead of the in-memory defaults when clients
        # register via ``_register_client_conn``.
        if "max_buffered_bytes" in gw_cfg:
            self.config.max_buffered_bytes = int(gw_cfg["max_buffered_bytes"])
        if "max_queued_frames" in gw_cfg:
            self.config.max_queued_frames = int(gw_cfg["max_queued_frames"])
        self._apply_gateway_section(gw_cfg)
        # Issue #3467: per-turn wall-clock ceiling. ``self.config`` is built in
        # ``__init__`` with defaults, so stamp the validated ``gateway:`` value
        # here (as the other per-key overrides above do) or the documented
        # timeout silently stays disabled. Invalid values fall back to OFF.
        if "per_turn_timeout" in gw_cfg:
            try:
                _ptt = float(gw_cfg["per_turn_timeout"] or 0.0)
                if _ptt < 0:
                    raise ValueError
                self.config.per_turn_timeout = _ptt
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid gateway.per_turn_timeout %r; disabling per-turn "
                    "timeout",
                    gw_cfg.get("per_turn_timeout"),
                )
        # Issue #3297: close-the-loop opt-in. Core ``GatewayConfig`` deliberately
        # does not carry these knobs (kept lightweight); the delivery router
        # reads them off ``self.config`` via ``getattr``. Stamp them from the
        # validated ``gateway:`` block so the documented opt-in actually reaches
        # the router instead of silently defaulting to OFF.
        if "notify_on_undelivered" in gw_cfg:
            self.config.notify_on_undelivered = bool(
                gw_cfg["notify_on_undelivered"]
            )
        if gw_cfg.get("undelivered_template") is not None:
            self.config.undelivered_template = str(
                gw_cfg["undelivered_template"]
            )
        if gw_cfg.get("notifications"):
            self.config.notifications = gw_cfg["notifications"]
        # Issue #2715: additive OpenAI-compatible / MCP protocol surfaces.
        # YAML ``gateway.api: { openai: true, mcp: true }`` enables them; a
        # CLI ``--openai-api`` / ``--mcp`` override (stamped on the instance)
        # wins so operators can toggle without editing the file.
        api_yaml = gw_cfg.get("api")
        if isinstance(api_yaml, dict):
            if "openai" in api_yaml:
                self.config.api.openai = bool(api_yaml["openai"])
            if "mcp" in api_yaml:
                self.config.api.mcp = bool(api_yaml["mcp"])
            # Opt-in token-level SSE streaming on ``/v1/chat/completions``.
            if "stream" in api_yaml:
                self.config.api.stream = bool(api_yaml["stream"])
        _openai_ovr = getattr(self, "_openai_api_override", None)
        if _openai_ovr is not None:
            self.config.api.openai = bool(_openai_ovr)
        _mcp_ovr = getattr(self, "_mcp_override", None)
        if _mcp_ovr is not None:
            self.config.api.mcp = bool(_mcp_ovr)
        # Issue #2375: graceful-drain timeout on shutdown. When set, the
        # shutdown path waits (bounded) for in-flight turns/sessions to
        # finish before tearing down. 0/unset preserves prior behaviour.
        # A CLI ``--drain-timeout`` override (set on the instance) wins
        # over the YAML value.
        drain_timeout_cfg = getattr(self, "_drain_timeout_override", None)
        if drain_timeout_cfg is None:
            drain_timeout_cfg = gw_cfg.get("drain_timeout")
        # Issue #5362: a Python embedder building ``GatewayConfig(drain_timeout=…)``
        # directly (no YAML key, no CLI flag) must still take effect, closing the
        # CLI/YAML/Python parity gap for the drain window. Only fall back when
        # the YAML key is *absent* — an explicit ``drain_timeout: null`` is an
        # operator choice to disable the drain and must win over the field.
        if drain_timeout_cfg is None and "drain_timeout" not in gw_cfg:
            drain_timeout_cfg = getattr(self.config, "drain_timeout", None)
        # YAML/env-substituted values may arrive as strings (e.g. "30");
        # coerce once so later ``> 0`` comparisons never raise TypeError.
        if drain_timeout_cfg is not None:
            try:
                import math as _math
                drain_timeout_cfg = float(drain_timeout_cfg)
                if not _math.isfinite(drain_timeout_cfg) or drain_timeout_cfg < 0:
                    raise ValueError
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid gateway.drain_timeout %r; disabling drain",
                    drain_timeout_cfg,
                )
                drain_timeout_cfg = None

        # Issue #2533: bounded drain window for reload-driven channel restarts.
        # A dedicated ``gateway.reload_drain_timeout`` (or CLI override) wins;
        # otherwise fall back to the shutdown ``drain_timeout`` so reloads are
        # drain-coordinated by default when a shutdown drain is configured.
        reload_drain_cfg = getattr(self, "_reload_drain_timeout_override", None)
        if reload_drain_cfg is None:
            reload_drain_cfg = gw_cfg.get("reload_drain_timeout")
        if reload_drain_cfg is None:
            reload_drain_cfg = drain_timeout_cfg
        if reload_drain_cfg is not None:
            try:
                import math as _math
                reload_drain_cfg = float(reload_drain_cfg)
                if not _math.isfinite(reload_drain_cfg) or reload_drain_cfg < 0:
                    raise ValueError
            except (TypeError, ValueError):
                logger.warning(
                    "Invalid gateway.reload_drain_timeout %r; disabling "
                    "reload drain",
                    reload_drain_cfg,
                )
                reload_drain_cfg = None
        self._reload_drain_timeout = reload_drain_cfg

        # Issue #2454: gateway-wide inbound admission control. Build a single
        # shared admission gate from the gateway config (CLI overrides win over
        # YAML) and stamp it onto each channel bot in ``start_channels`` so the
        # concurrency ceiling / fair queue / overflow policy is enforced on the
        # inbound run-dispatch path. Disabled (no gate) when no positive
        # ceiling is configured — preserving today's immediate-dispatch path.
        def _ovr(attr: str, key: str, default: Any) -> Any:
            val = getattr(self, attr, None)
            if val is None:
                val = gw_cfg.get(key, default)
            return val

        # Coerce + validate admission config. Invalid config is fail-fast: a
        # typo in the overload-control knobs must NOT silently start the
        # gateway with unbounded inbound runs (which would remove the very
        # protection the operator asked for). ``build_admission_gate`` raises
        # ``ValueError`` on bad values; we let that propagate to abort startup.
        try:
            _max_runs = int(_ovr("_max_concurrent_runs_override", "max_concurrent_runs", 0) or 0)
            _queue_depth = int(_ovr("_queue_depth_override", "queue_depth", 0) or 0)
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid gateway admission config "
                f"(max_concurrent_runs/queue_depth must be integers): {e}"
            ) from e
        _overflow = str(_ovr("_overflow_policy_override", "overflow_policy", "reject") or "reject")
        # Issue #5168: optional per-tenant/per-scope concurrency sub-limit within
        # the global ceiling (0 = disabled, global-only behaviour).
        try:
            _max_runs_per_scope = int(
                gw_cfg.get("max_concurrent_runs_per_scope", 0) or 0
            )
        except (TypeError, ValueError) as e:
            raise ValueError(
                f"Invalid gateway admission config "
                f"(max_concurrent_runs_per_scope must be an integer): {e}"
            ) from e

        # Issue #2531: single reliability posture. A ``reliability`` preset
        # (CLI ``--reliability`` override wins over ``gateway.reliability``)
        # composes the drain window + admission ceiling in one switch, filling
        # only the fields left unset above so explicit ``drain_timeout`` /
        # ``max_concurrent_runs`` / ``overflow_policy`` always override it.
        _reliability = getattr(self, "_reliability_override", None)
        if _reliability is None:
            _reliability = gw_cfg.get("reliability")
        try:
            from ..bots._reliability import resolve_reliability

            _resolved = resolve_reliability(
                _reliability,
                drain_timeout=drain_timeout_cfg,
                max_concurrent_runs=_max_runs,
                queue_depth=_queue_depth,
                overflow_policy=_overflow,
            )
            drain_timeout_cfg = _resolved.drain_timeout
            _max_runs = _resolved.max_concurrent_runs
            _queue_depth = _resolved.queue_depth
            _overflow = _resolved.overflow_policy
        except ValueError as e:
            # A typo in the reliability profile must fail fast rather than
            # silently degrade robustness.
            raise ValueError(f"Invalid gateway reliability config: {e}") from e

        from ..bots._admission import (
            build_admission_gate, build_admission_store, build_memory_pressure_policy,
        )
        try:
            # Issue #7061: optional shared store so the per-user budget holds
            # across replicas; omitted -> in-process (unchanged).
            _admission_store = build_admission_store(gw_cfg.get("admission"))
        except ValueError as e:
            raise ValueError(f"Invalid gateway admission config: {e}") from e
        if gw_cfg.get("control") is not None:
            from praisonaiagents.gateway import EmergencyStopConfig

            control = gw_cfg["control"]
            try:
                if not isinstance(control, dict):
                    raise ValueError("expected 'backend' and 'path', such as {backend: file, path: ...}")
                # A misspelt key would leave the operator without the pause.
                if unknown := [k for k in control if k not in ("backend", "path")]:
                    raise ValueError(f"unknown key {unknown[0]!r}; expected 'backend' and 'path'")
                if control.get("path") and "backend" not in control:
                    raise ValueError("'path' needs 'backend: file'")
                self.config.control = EmergencyStopConfig.from_dict(control)
            except ValueError as e:
                raise ValueError(f"Invalid gateway.control config: {e}") from e
            self._configure_emergency_stop()
        self._admission_gate = build_admission_gate(
            max_concurrent_runs=_max_runs,
            queue_depth=_queue_depth,
            overflow_policy=_overflow,
            max_concurrent_runs_per_scope=_max_runs_per_scope,
            resource_policy=build_memory_pressure_policy(gw_cfg.get("max_rss_mb")),
            # Issue #6215: per-user inbound request budget (0 = unlimited).
            per_user_per_minute=gw_cfg.get("per_user_per_minute", 0),
            admission_store=_admission_store,
            estop=getattr(self, "_estop", None),
        )
        if self._admission_gate is not None:
            logger.info(
                "Gateway admission control enabled "
                "(max_concurrent_runs=%d queue_depth=%d overflow=%s "
                "per_scope=%d max_rss_mb=%s)",
                _max_runs, _queue_depth, _overflow, _max_runs_per_scope,
                gw_cfg.get("max_rss_mb") or 0,
            )

        # Parse health monitoring configuration
        health_cfg = gw_cfg.get("health")
        if health_cfg and isinstance(health_cfg, dict):
            from .health_monitor import HealthMonitorConfig
            self._health_config = HealthMonitorConfig.from_dict(health_cfg)
            # Recreate supervisor with health config, preserving the shared
            # degraded registry so the fleet breaker still surfaces (Issue #3840).
            self._channel_supervisor = ChannelSupervisor(
                health_config=self._health_config,
                degraded_registry=self._degraded_registry,
            )

        # Create agents
        agents_cfg = cfg.get("agents", {})
        provider_cfg = cfg.get("provider", {})
        default_model = provider_cfg.get("model") if provider_cfg else None
        guardrails_cfg = (cfg.get("guardrails") or {}).get("registry")
        durable_runs = self._durable_runs_from_config(cfg)
        if agents_cfg:
            self._create_agents_from_config(
                agents_cfg,
                default_model=default_model,
                guardrails_cfg=guardrails_cfg,
                durable_runs=durable_runs,
                mcp_servers_cfg=cfg.get("mcp_servers"),
            )
        self._register_rooms_from_config(cfg.get("rooms"))

        # Register inbound trigger hooks (Issue #2281). Hooks may live at the
        # top level (``hooks:``) or nested under ``gateway:`` for grouping.
        self._apply_hooks_from_config(cfg)

        # Issue #3021: opt-in gateway lifecycle (idle/scale-to-zero, epoch-aware
        # external drain marker, crash-loop guard). Accept the block at the top
        # level (``lifecycle:``) or nested under ``gateway:``. No-op when unset.
        lifecycle_cfg = cfg.get("lifecycle", gw_cfg.get("lifecycle"))
        # CLI overrides (stamped on the instance) win over / synthesise the YAML.
        lifecycle_cfg = self._merge_lifecycle_overrides(lifecycle_cfg, drain_timeout_cfg)
        self._configure_lifecycle(lifecycle_cfg)
        # Remember the drain-timeout so a later reload can rebuild the drain
        # watcher task with the same bound (Issue #3021 lifecycle reconcile).
        self._lifecycle_drain_timeout = drain_timeout_cfg

        # Issue #3410: opt-in event-loop liveness watchdog. Accepts a
        # ``watchdog:`` block nested under ``gateway:``; a CLI ``--watchdog``
        # override (stamped on the instance) wins over / synthesises the YAML.
        # No-op unless enabled, so always-on gateways are unchanged.
        # Issue #5362: distinguish an explicit YAML key (block *or* scalar,
        # including ``watchdog: false``) from an absent one so an explicit
        # scalar disable is honoured over the Python ``GatewayConfig`` field.
        watchdog_yaml_present = "watchdog" in gw_cfg
        watchdog_cfg = gw_cfg.get("watchdog")
        # Normalise a scalar (``watchdog: true`` / ``false``) into the block
        # form ``_configure_watchdog`` expects, so an explicit scalar carries
        # its enabled decision rather than being ignored as a non-dict.
        if watchdog_yaml_present and not isinstance(watchdog_cfg, dict):
            _wd_scalar = watchdog_cfg
            if isinstance(_wd_scalar, str):
                _wd_enabled = _wd_scalar.strip().lower() in (
                    "1", "true", "yes", "on"
                )
            else:
                _wd_enabled = bool(_wd_scalar)
            watchdog_cfg = {"enabled": _wd_enabled}
        watchdog_cfg = self._merge_watchdog_overrides(
            watchdog_cfg, yaml_present=watchdog_yaml_present
        )
        self._configure_watchdog(watchdog_cfg)

        # Start channels + WebSocket server concurrently
        channels_cfg = cfg.get("channels", {})

        # Start config file watcher for hot-reload
        self._config_watch_task = None

        async def _run_all():
            if channels_cfg:
                await self.start_channels(channels_cfg)
            # Launch config watcher in background
            if config_path is not None:
                self._config_watch_task = asyncio.create_task(
                    self._watch_config(config_path)
                )
            # Issue #4913: load declarative ``schedules:`` from the config into
            # the shared store before the tick starts, so a recurring
            # agent→channel delivery declared in gateway.yaml fires alongside
            # channels/agents (config-as-code parity). No-op when absent.
            self._load_declarative_schedules(cfg)
            # Launch scheduler tick to poll for due jobs
            self._start_scheduler_tick()
            # Issue #3021: launch opt-in lifecycle loops. Both are no-op when
            # their policy is unconfigured; they poll on ``_is_running`` (set by
            # ``start()`` below) after an initial sleep, so starting them here is
            # safe. Idle-quiesce arms scale-to-zero; the drain watcher honours a
            # current-epoch external drain marker.
            if self._idle_policy is not None:
                self._lifecycle_task = asyncio.create_task(
                    self._run_idle_loop(), name="gateway-idle"
                )
            if self._drain_marker_policy is not None:
                self._drain_marker_task = asyncio.create_task(
                    self._run_drain_marker_watch(drain_timeout_cfg),
                    name="gateway-drain-marker",
                )
            # Issue #5170: launch the opt-in idle-session compaction sweep.
            # No-op when unconfigured; polls on ``_is_running`` after an initial
            # sleep, so starting it here is safe.
            if self._idle_compaction_cfg is not None:
                self._idle_compaction_task = asyncio.create_task(
                    self._run_idle_compaction_loop(),
                    name="gateway-idle-compaction",
                )
            await self.start()

        # Issue #2436: crash/shutdown forensics. Capture a fast, non-blocking
        # snapshot on a termination signal so the next boot (and the operator)
        # can see *why* the previous instance died (OOM vs supervisor stop vs
        # parent death). The snapshot/diagnostic never raise and never block
        # the asyncio teardown. A startup sanity check warns when the
        # supervisor's stop-timeout has less headroom than ``drain_timeout``.
        forensics_cfg = gw_cfg.get("forensics")
        if not isinstance(forensics_cfg, dict):
            forensics_cfg = {}
        # Normalise the toggle: env-substituted YAML (e.g. ``enabled:
        # ${FORENSICS_ENABLED}``) arrives as a string, so a raw truthiness
        # check would treat "false"/"0" as enabled. Default to enabled.
        forensics_enabled_raw = forensics_cfg.get("enabled", True)
        if isinstance(forensics_enabled_raw, str):
            forensics_enabled = (
                forensics_enabled_raw.strip().lower()
                in ("1", "true", "yes", "on")
            )
        else:
            forensics_enabled = bool(forensics_enabled_raw)
        from .._paths import resolve_home_path

        diagnostic_dir = forensics_cfg.get("diagnostic_dir") or str(
            resolve_home_path("gateway", "forensics")
        )
        forensics = None
        if forensics_enabled:
            try:
                from .forensics import ShutdownForensics

                forensics = ShutdownForensics(
                    log_dir=diagnostic_dir, enabled=True
                )
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("Could not initialise shutdown forensics: %s", exc)
                forensics = None

        # Startup sanity check: warn (don't fail) when the supervisor would
        # likely kill us mid-drain with no explanation.
        if forensics is not None and drain_timeout_cfg and drain_timeout_cfg > 0:
            try:
                from praisonaiagents.gateway import drain_timeout_has_headroom

                stop_timeout_env = (
                    forensics_cfg.get("stop_timeout")
                    or os.environ.get("PRAISONAI_STOP_TIMEOUT")
                )
                stop_timeout = (
                    float(stop_timeout_env) if stop_timeout_env else None
                )
                if not drain_timeout_has_headroom(stop_timeout, drain_timeout_cfg):
                    logger.warning(
                        "Supervisor stop-timeout (%ss) < drain_timeout (%ss) "
                        "+ headroom; gateway may be killed mid-drain with no "
                        "explanation.",
                        stop_timeout,
                        drain_timeout_cfg,
                    )
            except (TypeError, ValueError, ImportError):
                pass

        # Register signal handlers for graceful shutdown using
        # loop.add_signal_handler (async-safe) with signal.signal fallback.
        import signal

        def _request_shutdown(
            signal_name: Optional[str] = None, forensic: bool = True
        ):
            # ``forensic`` is False on the raw ``signal.signal`` fallback path:
            # that callback runs in a C-signal context where re-entering
            # logging / subprocess could deadlock if a lock was held when the
            # signal arrived. There we only flip ``should_exit`` and let the
            # async path (when available) capture forensics. Keep *all* logging
            # behind this guard so the fallback never touches a logging lock.
            # Request drain FIRST so uvicorn always begins shutting down even
            # if the (best-effort) forensic logging / ``subprocess.Popen`` below
            # momentarily blocks under memory pressure or on a stuck host. This
            # guarantees we never miss the supervisor's drain window because of
            # diagnostics work.
            if self._server:
                self._server.should_exit = True
            if forensic:
                logger.info("Received shutdown signal, stopping gateway...")
            if forensic and forensics is not None:
                try:
                    from praisonaiagents.gateway import format_forensics_for_log

                    ctx = forensics.snapshot(signal_name=signal_name)
                    logger.warning(format_forensics_for_log(ctx))
                    forensics.spawn_diagnostic(ctx, diagnostic_dir)
                except Exception:  # pragma: no cover - never block teardown
                    pass

        loop = asyncio.get_event_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            sig_name = sig.name
            try:
                loop.add_signal_handler(
                    sig, lambda n=sig_name: _request_shutdown(n, forensic=True)
                )
            except (NotImplementedError, OSError, ValueError):
                # Fallback for platforms where add_signal_handler is
                # unavailable. This runs in a C-signal context, so we must not
                # re-enter logging/subprocess: skip forensics here and only
                # request exit (forensic=False).
                try:
                    signal.signal(
                        sig,
                        lambda s, f, n=sig_name: _request_shutdown(
                            n, forensic=False
                        ),
                    )
                except (OSError, ValueError):
                    pass

        # Issue #2533: operator-triggered reload. SIGHUP triggers the same
        # diff-driven reload path as the file watcher, giving operators and
        # service managers (``systemctl reload``) a deterministic "reload now"
        # that never shuts the process down. SIGHUP does not exist on Windows,
        # so this is best-effort and skipped when unavailable.
        # ``reload_config`` serializes itself behind ``_reload_lock``, so a
        # SIGHUP that arrives mid-reload (from the watcher or a prior SIGHUP)
        # is queued and applied after the in-flight reload finishes rather
        # than interleaving channel mutations (Issue #2533).
        def _request_reload():
            logger.info("Received SIGHUP, reloading gateway config...")
            asyncio.ensure_future(self.reload_config(config_path))

        sighup = getattr(signal, "SIGHUP", None)
        if sighup is not None and config_path is not None:
            try:
                loop.add_signal_handler(sighup, _request_reload)
            except (NotImplementedError, OSError, ValueError):
                pass

        # Claim the state root BEFORE channels start: channel setup replays the
        # inbound journal, which a rejected second gateway must never touch.
        self._acquire_state_lock()
        self._shutdown_drain_timeout = drain_timeout_cfg
        self._drain_spent = 0.0
        self._managed_shutdown = True
        try:
            await _run_all()
        finally:
            # Keep the deadline armed by serve() through the entire channel
            # drain. LoopWatchdog.arm_deadline is idempotent while armed.
            self._managed_shutdown = False
            # Issue #5079: this ``finally`` is the *real* supervisor-driven
            # teardown (SIGINT/SIGTERM flips ``should_exit``; ``serve()``
            # returns; ``start()`` disarms the liveness watchdog). It never
            # calls ``stop()``, so without arming the deadline here a wedged
            # ``stop_channels`` / session drain (adapter ``disconnect()``, WS
            # drain, ledger/DB close) would hang until the supervisor's
            # ``SIGKILL`` — the exact gap this feature closes. Arm the same
            # bounded self-exit around the drain and cancel it on clean
            # completion. No-op unless a watchdog is configured; fail-open.
            drain_deadline = self._resolve_shutdown_grace(None)
            if drain_timeout_cfg and drain_timeout_cfg > 0:
                drain_deadline += float(drain_timeout_cfg)
            self._arm_shutdown_deadline(drain_deadline)
            # The part of the window used while the listeners were open counts too.
            drain_overall_start = time.monotonic() - self._drain_spent
            channel_drain = drain_timeout_cfg
            if channel_drain and self._drain_spent:
                channel_drain = max(0.0, float(channel_drain) - self._drain_spent)
            try:
                if self._config_watch_task:
                    self._config_watch_task.cancel()
                if self._scheduler_task:
                    self._scheduler_task.cancel()
                if self._cleanup_task:
                    self._cleanup_task.cancel()
                # Issue #3021: stop lifecycle loops on shutdown.
                if self._lifecycle_task:
                    self._lifecycle_task.cancel()
                if self._drain_marker_task:
                    self._drain_marker_task.cancel()
                # Issue #5170: stop the idle-compaction sweep on shutdown.
                if self._idle_compaction_task:
                    self._idle_compaction_task.cancel()
                # Issue #2375: drain in-flight agent turns (channel bots) and
                # websocket sessions before final teardown when a drain timeout
                # is configured. The configured timeout bounds the *total*
                # shutdown drain: track elapsed across both phases so channel
                # bots + websocket sessions don't sum to 2 * drain_timeout.
                # No-op when unset (today's behaviour).
                await self.stop_channels(drain_timeout=channel_drain)
                if drain_timeout_cfg and drain_timeout_cfg > 0:
                    remaining = drain_timeout_cfg - (time.monotonic() - drain_overall_start)
                    if remaining > 0:
                        try:
                            await self._drain_active_sessions(
                                reason="shutdown", timeout=float(remaining)
                            )
                        except Exception as e:
                            logger.warning("Error draining websocket sessions: %s", e)
            finally:
                try:
                    kanban_timeout = (
                        max(0.0, float(drain_timeout_cfg) - (time.monotonic() - drain_overall_start))
                        if drain_timeout_cfg and drain_timeout_cfg > 0
                        else 0.0
                    )
                    await self._shutdown_kanban_dispatcher(timeout=kanban_timeout)
                finally:
                    self._cancel_shutdown_deadline()
                    self._release_locks()


class _OwnerAwareResolver:
    """Resolve a channel's declared owner to one owner id (Issue #6362).

    Thin, non-persisting view over the gateway's identity resolver, bound to a
    single channel: an explicit link or pairing label wins; otherwise the
    handle currently declared as *this* channel's ``owner_user_id`` resolves to
    the owner id; everyone else keeps the safe ``platform:user_id`` default.
    The owner id is reserved: a link or label equal to it only resolves for
    the declared owner. It is scoped to the identity store so gateways with
    separate stores never share history.
    """

    def __init__(
        self,
        inner: Any,
        handles: Dict[str, Tuple[str, str]],
        channel_key: Optional[str] = None,
    ) -> None:
        self._inner = inner
        self._handles = handles
        self._channel_key = channel_key
        path = getattr(inner, "_path", None)
        self.owner_id = (
            "owner:" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
            if path else "owner"
        )

    def resolve(self, platform: str, platform_user_id: str) -> str:
        default = f"{platform}:{platform_user_id}"
        resolved = self._inner.resolve(platform, platform_user_id)
        is_owner = (
            self._channel_key is not None
            and self._handles.get(self._channel_key)
            == (platform, str(platform_user_id))
        )
        if resolved == self.owner_id and not is_owner:
            return default  # reserved: no link/label may claim the owner id
        if resolved == default and is_owner:
            return self.owner_id
        return resolved

    def __getattr__(self, name: str) -> Any:
        if name == "_inner":  # avoid recursion before __init__ (copy/pickle)
            raise AttributeError(name)
        return getattr(self._inner, name)
