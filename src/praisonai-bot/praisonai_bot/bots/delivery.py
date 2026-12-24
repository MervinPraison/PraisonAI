"""
Delivery routing and channel directory for proactive outbound messaging.

Provides:
- DeliveryRouter: Resolves symbolic targets to concrete (platform, channel_id)
- ChannelDirectory: Manages reachable channels with friendly aliases
- Helper functions for chat type detection
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from .botos import BotOS

logger = logging.getLogger(__name__)


def _redact_outbound_text(text: str, bot: Any = None) -> str:
    """Scrub registered secrets + credential-shaped tokens before dispatch.

    Shared safe-by-default helper for the proactive/scheduled delivery path
    (Issue #5055). When ``bot`` is supplied the same controls as the mixin seam
    apply: an injected ``_outbound_redactor`` (e.g. a PII policy) takes
    precedence and ``_redact_secrets_outbound = False`` opts out, so one
    consistent redaction policy governs every outbound seam. Best-effort — a
    scrubber error (or core predating the primitive) leaves the text unchanged
    rather than blocking delivery.
    """
    if not text or not isinstance(text, str):
        return text
    if bot is not None and not getattr(bot, "_redact_secrets_outbound", True):
        return text
    redactor = getattr(bot, "_outbound_redactor", None) if bot is not None else None
    try:
        if redactor is not None:
            masked = redactor.redact(text)
            # Only honour a well-behaved injected redactor (returns a str) so a
            # stray/mock attribute cannot yield a coroutine or drop the scrub.
            if isinstance(masked, str):
                return masked
        from praisonaiagents.secrets import redact_outbound

        return redact_outbound(text)
    except Exception:  # pragma: no cover — never block delivery on a scrubber bug
        return text


def _accepts_thread_id(bot: Any) -> bool:
    """Whether ``bot.send_message`` accepts a ``thread_id`` argument.

    Adapters that support threads (Telegram/Slack/Discord) expose a
    ``thread_id`` parameter or ``**kwargs``; lightweight adapters that do not
    are left untouched so passing a thread cannot raise ``TypeError`` for them
    — a target naming a thread is simply delivered to the parent chat.
    """
    send = getattr(bot, "send_message", None)
    if send is None:
        return False
    try:
        import inspect

        params = inspect.signature(send).parameters
    except (TypeError, ValueError):
        return False
    return "thread_id" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


@dataclass
class ChannelRef:
    """Lightweight descriptor of a reachable channel enumerated by an adapter.

    Returned from an adapter's optional ``list_channels()`` method and consumed
    by :meth:`ChannelDirectory.refresh_from_adapters`, which only requires an
    ``id``. ``name`` and ``type`` are carried for richer directory listings.
    """

    id: str
    name: Optional[str] = None
    type: str = "channel"


class DeliveryNotAccepted(Exception):
    """Raised internally when an adapter reports a send failure without raising.

    Some adapters signal a failed delivery by returning an explicit ``False``
    from ``send_message`` instead of raising. :meth:`DeliveryRouter.deliver`
    normalises that into this exception so the failure flows through the same
    path as a raised error: the idempotency key is not recorded (the send stays
    retryable) and a dead target is not cleared. It is a transient failure
    marker — never classified as a permanent target failure — so existing
    retry/DLQ behaviour is unchanged.

    Note: only an explicit ``False`` is treated as failure. The dominant adapter
    convention is to return a truthy message object (or ``None``/void for
    lightweight adapters) on success and to *raise* on failure, so ``None`` is
    deliberately left as a success signal to avoid regressing those paths.
    """


def detect_chat_type(platform: str, chat_id: str) -> str:
    """Detect chat type based on platform and chat ID patterns.
    
    Args:
        platform: Platform name (telegram, discord, slack, etc.)
        chat_id: The chat/channel ID
        
    Returns:
        Chat type: 'group', 'channel', 'direct', or 'unknown'
    """
    platform_lower = platform.lower()
    
    # Telegram patterns
    if platform_lower == "telegram":
        if chat_id.startswith("-100"):
            # -100 prefix is used for both supergroups and channels
            # Without additional metadata, we can't disambiguate
            return "unknown"
        elif chat_id.startswith("-"):
            return "group"  # Regular group
        else:
            return "direct"  # Direct message
    
    # Discord patterns
    elif platform_lower == "discord":
        # Discord IDs are snowflakes; without API we can't distinguish well
        # But we can use conventions if the bot tracks this
        return "channel"  # Most discord comms are in channels
    
    # Slack patterns
    elif platform_lower == "slack":
        if chat_id.startswith("C"):
            return "channel"  # Public channel
        elif chat_id.startswith("G"):
            return "group"  # Private channel/group
        elif chat_id.startswith("D"):
            return "direct"  # Direct message
        elif chat_id.startswith("U"):
            return "direct"  # User ID (for DMs)
    
    # WhatsApp patterns
    elif platform_lower == "whatsapp":
        if "@g.us" in chat_id:
            return "group"
        elif "@c.us" in chat_id:
            return "direct"
    
    # Default fallback
    return "unknown"


def _split_platform_account(spec: str) -> Tuple[str, Optional[str]]:
    """Split ``'telegram/work-bot'`` into ``('telegram', 'work-bot')``."""
    if "/" in spec:
        plat, acct = spec.split("/", 1)
        return plat.strip().lower(), (acct.strip() or None)
    return spec.strip().lower(), None


def _format_route_key(platform: str, account: Optional[str]) -> str:
    """Canonical ``platform`` or ``platform/account`` key for scoping.

    Preserves an account that already carries the ``<platform>/`` prefix (e.g.
    nested gateway channel ``telegram/team/work``) without doubling the prefix,
    while keeping an explicit account equal to the platform name
    (``account="telegram"`` -> ``"telegram/telegram"``) distinct from bare
    ``"telegram"``.
    """
    if not account:
        return platform
    acct_str = str(account).strip()
    if not acct_str:
        return platform
    if acct_str.lower().startswith(f"{platform.lower()}/"):
        return acct_str
    return f"{platform}/{acct_str}"


def _bot_scope_key(platform: str, account: Optional[str], bot: Any) -> str:
    """Canonical scope key for dead-target and notification tracking based on
    routing registration metadata (#7863).

    Uses routing metadata (``_routing_account``, explicit ``account``, or
    gateway ``_channel_name``) rather than native transport fields such as
    ``SignalBot._account`` (which stores a phone number). Ensures bare
    ``telegram`` and qualified ``telegram/work`` resolving to the same sole bot
    share one scope, while an explicitly named account equal to its platform
    stays isolated from an unnamed default bot's legacy bare key.
    """
    routing_acct = getattr(bot, "_routing_account", None)
    if routing_acct:
        return _format_route_key(platform, str(routing_acct).strip())
    if account:
        acct_str = str(account).strip()
        if acct_str.lower() != platform.lower():
            return _format_route_key(platform, acct_str)
    channel_name = getattr(bot, "_channel_name", None)
    if channel_name:
        chan_str = str(channel_name).strip()
        if chan_str.lower() != platform.lower():
            return _format_route_key(platform, chan_str)
    return _format_route_key(platform, None)


@dataclass
class SessionSource:
    """Source information for a message/session."""
    platform: str
    channel_id: str
    user_id: Optional[str] = None
    thread_id: Optional[str] = None
    # The inbound message being handled, so ``react("origin", ...)`` can target
    # it without the agent having to know a platform message id (Issue #3917).
    message_id: Optional[str] = None
    # Receiving channel/account name (Issue #7863), so ``origin`` replies and
    # proactive deliveries route through the exact account when multiple
    # accounts share one platform.
    account: Optional[str] = None


@dataclass(kw_only=True)
class _HandoffSource(SessionSource):
    """Route through the configured account but honor the requested recipient."""

    notification_platform: str
    send_started: bool = False


class ChannelDirectory:
    """
    Directory of reachable channels with friendly aliases.
    
    Maintains a mapping of:
    - Platform home channels
    - Named aliases to specific channels
    - Observed channels from active sessions
    
    Durability:
    - Home channels + observed channels are persisted to ``persist_path`` so
      reachable targets survive restarts.
    - Friendly aliases are kept in a separate, hand-editable overlay file
      (``aliases_path``) re-applied on every load/refresh, so a channel can be
      pre-named before it produces any traffic.
    
    Both paths default under ``~/.praisonai/state/`` alongside the existing
    ``HomeChannelRegistry``. Persistence is best-effort: failures are logged
    and never raised, keeping the in-memory directory fully usable.
    """
    
    def __init__(
        self,
        persist_path: Optional[Path] = None,
        aliases_path: Optional[Path] = None,
    ):
        """Initialize the channel directory.
        
        Args:
            persist_path: Path to persist home + observed channels. Defaults to
                          ~/.praisonai/state/channel_directory.json
            aliases_path: Path to the durable friendly-alias overlay. Defaults to
                          ~/.praisonai/state/channel_aliases.json
        """
        state_dir = Path.home() / ".praisonai" / "state"
        self._persist_path = persist_path or (state_dir / "channel_directory.json")
        self._aliases_path = aliases_path or (state_dir / "channel_aliases.json")
        
        # Home channel per platform (default delivery target)
        self._home_channels: Dict[str, str] = {}
        
        # Friendly aliases to (platform, channel_id)
        self._aliases: Dict[str, Tuple[str, str]] = {}
        
        # Alias names sourced from the durable overlay file, tracked so stale
        # entries can be pruned when the file is edited between refreshes.
        self._overlay_aliases: set = set()
        
        # Recently observed channels per platform
        self._observed: Dict[str, set] = {}
        
        # Restore observed + home across restarts, then apply durable aliases.
        self._load()
        self._apply_alias_overlay()
    
    def _load(self) -> None:
        """Restore home + observed channels from persistent storage."""
        if not self._persist_path.exists():
            return
        try:
            with open(self._persist_path, "r") as f:
                data = json.load(f)
            home = data.get("home_channels", {})
            if isinstance(home, dict):
                self._home_channels.update(
                    {str(k).lower(): str(v) for k, v in home.items()}
                )
            observed = data.get("observed", {})
            if isinstance(observed, dict):
                for platform, channels in observed.items():
                    if isinstance(channels, (list, set, tuple)):
                        self._observed.setdefault(str(platform).lower(), set()).update(
                            str(c) for c in channels
                        )
            logger.info(
                "ChannelDirectory: loaded %d home + %d observed platforms from %s",
                len(self._home_channels),
                len(self._observed),
                self._persist_path,
            )
        except Exception as e:
            logger.warning("ChannelDirectory: failed to load directory: %s", e)
    
    def _save(self) -> None:
        """Persist home + observed channels to disk (best-effort, atomic).

        Writes to a sibling temp file then atomically replaces the target via
        ``os.replace`` so an interrupted write (disk full, crash, power loss)
        can never leave a truncated/corrupt file that ``_load`` would silently
        discard.
        """
        try:
            data = {
                "home_channels": dict(self._home_channels),
                "observed": {
                    platform: sorted(channels)
                    for platform, channels in self._observed.items()
                },
            }
            self._persist_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._persist_path.with_suffix(
                self._persist_path.suffix + ".tmp"
            )
            with open(tmp_path, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(tmp_path, self._persist_path)
            logger.debug("ChannelDirectory: saved directory to %s", self._persist_path)
        except Exception as e:
            logger.error("ChannelDirectory: failed to save directory: %s", e)
    
    def _apply_alias_overlay(self) -> None:
        """Re-apply the durable, hand-editable friendly-alias overlay.
        
        The overlay maps ``alias -> {"platform": ..., "channel_id": ...}`` (or
        the shorthand ``alias -> "platform:channel_id"``). It is read on every
        load/refresh so aliases survive restarts and can pre-name channels
        before they produce traffic. Conflicting/invalid entries are skipped
        with a warning rather than raising.
        """
        if not self._aliases_path.exists():
            return
        try:
            with open(self._aliases_path, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning("ChannelDirectory: failed to load alias overlay: %s", e)
            return
        
        if not isinstance(data, dict):
            return
        
        # The overlay file is the source of truth for the aliases it defines:
        # drop any previously-applied alias whose name is no longer present so
        # a deletion in the file is honoured on the next load/refresh instead
        # of lingering in memory until the process restarts.
        overlay_names = set(data.keys())
        for name in list(self._aliases.keys()):
            if name in self._overlay_aliases and name not in overlay_names:
                self._aliases.pop(name, None)
        self._overlay_aliases = set()
        
        for name, value in data.items():
            platform: Optional[str] = None
            channel_id: Optional[str] = None
            if isinstance(value, dict):
                platform = value.get("platform")
                channel_id = value.get("channel_id")
            elif isinstance(value, str) and ":" in value:
                platform, channel_id = value.split(":", 1)
            
            if not platform or not channel_id:
                logger.warning(
                    "ChannelDirectory: skipping invalid alias overlay entry '%s'", name
                )
                continue
            
            platform_key = str(platform).lower()
            self._aliases[name] = (platform_key, str(channel_id))
            self._overlay_aliases.add(name)
            # An aliased channel is reachable, so record it as observed too.
            self._observed.setdefault(platform_key, set()).add(str(channel_id))
    
    def refresh_from_adapters(self, adapters: Dict[str, Any]) -> None:
        """Refresh the directory by enumerating connected adapters.
        
        Adapters exposing a ``list_channels()`` method (e.g. Discord/Slack) are
        enumerated and merged into the observed set, so channels the user has
        but has not messaged the bot from become addressable. The durable alias
        overlay is re-applied and the directory persisted afterwards.
        
        Args:
            adapters: Mapping of platform name -> adapter object. Adapters
                      without ``list_channels`` are skipped.
        """
        for platform, adapter in (adapters or {}).items():
            list_channels = getattr(adapter, "list_channels", None)
            if not callable(list_channels):
                continue
            try:
                channels = list_channels()
            except Exception as e:
                logger.warning(
                    "ChannelDirectory: list_channels failed for '%s': %s", platform, e
                )
                continue
            for ch in channels or []:
                channel_id = getattr(ch, "id", ch)
                if channel_id is None:
                    continue
                self.observe_channel(platform, str(channel_id))
        
        self._apply_alias_overlay()
        self._save()
    
    def set_home_channel(self, platform: str, channel_id: str) -> None:
        """Set the default/home channel for a platform."""
        platform_key = platform.lower()
        self._home_channels[platform_key] = channel_id
        logger.debug(f"ChannelDirectory: set home channel for {platform_key}: {channel_id}")
        self._save()
    
    def add_alias(self, name: str, platform: str, channel_id: str) -> None:
        """Add a friendly alias for a channel."""
        platform_key = platform.lower()
        existing = self._aliases.get(name)
        if existing and existing != (platform_key, channel_id):
            raise ValueError(
                f"Alias '{name}' already points to {existing[0]}:{existing[1]}"
            )
        self._aliases[name] = (platform_key, channel_id)
        logger.debug(f"ChannelDirectory: added alias '{name}' -> {platform_key}:{channel_id}")
    
    def observe_channel(self, platform: str, channel_id: str) -> None:
        """Record an observed channel from an active session.

        New observations are persisted immediately (best-effort) so channels
        seen from live traffic survive a restart even before the next refresh
        cycle runs, consistent with ``set_home_channel``.
        """
        platform_key = platform.lower()
        if platform_key not in self._observed:
            self._observed[platform_key] = set()
        if channel_id in self._observed[platform_key]:
            return
        self._observed[platform_key].add(channel_id)
        self._save()
    
    def get_home_channel(self, platform: str) -> Optional[str]:
        """Get the home channel for a platform."""
        return self._home_channels.get(platform.lower())
    
    def resolve_alias(self, alias: str) -> Optional[Tuple[str, str]]:
        """Resolve an alias to (platform, channel_id)."""
        return self._aliases.get(alias)
    
    def has_channel(self, platform: str, channel_id: str) -> bool:
        """Check if a channel is known (home, alias, or observed)."""
        platform_key = platform.lower()
        
        # Check if it's the home channel
        if self._home_channels.get(platform_key) == channel_id:
            return True
        
        # Check if it's in aliases
        for p, c in self._aliases.values():
            if p.lower() == platform_key and c == channel_id:
                return True
        
        # Check if it's observed
        if platform_key in self._observed and channel_id in self._observed[platform_key]:
            return True
        
        return False
    
    def describe_targets(self) -> list:
        """Describe all reachable targets for session context.
        
        Returns:
            List of dicts with 'name', 'platform', 'channel_id', 'kind' keys
        """
        targets = []
        
        # Add home channels
        for platform, channel_id in self._home_channels.items():
            targets.append({
                'name': f"{platform}:home",
                'platform': platform,
                'channel_id': channel_id,
                'kind': 'home'
            })
        
        # Add aliases
        for alias_name, (platform, channel_id) in self._aliases.items():
            targets.append({
                'name': alias_name,
                'platform': platform,
                'channel_id': channel_id,
                'kind': 'alias'
            })
        
        # Add observed channels (from passive traffic + adapter refresh) that
        # are not already represented by a home channel or an alias, so the
        # agent-facing `list` action can surface reachable-but-unnamed targets.
        named = {
            (t['platform'], t['channel_id']) for t in targets
        }
        for platform, channels in self._observed.items():
            for channel_id in sorted(channels):
                if (platform, channel_id) in named:
                    continue
                targets.append({
                    'name': f"{platform}:{channel_id}",
                    'platform': platform,
                    'channel_id': channel_id,
                    'kind': 'observed'
                })
        
        return targets


class DeliveryRouter:
    """
    Routes messages to target channels using symbolic targets.
    
    Target grammar:
    - "origin" - the channel the request came from
    - "<platform>" - that platform's home/default channel
    - "<platform>:<channel_id>" - explicit channel on a platform
    - "<alias>" - friendly name from the channel directory
    """
    
    #: Default plain-text notice used when a permanent failure is surfaced to
    #: the user. Kept short so it can slip through where the original (possibly
    #: large/rich) reply could not.
    DEFAULT_UNDELIVERED_TEMPLATE = (
        "\u26a0\ufe0f Your request was processed but the reply couldn't be delivered."
    )

    def __init__(
        self,
        botos: BotOS,
        dead_targets: Optional[Any] = None,
        *,
        notify_on_undelivered: bool = False,
        undelivered_template: Optional[str] = None,
        idempotency_store: Optional[Any] = None,
        notifications: Optional[Dict[str, Any]] = None,
    ):
        self._botos = botos
        self.directory = ChannelDirectory()
        # Close-the-loop on permanent delivery failure (issue #3297). Default
        # OFF so behaviour is unchanged unless an operator opts in: when a send
        # fails permanently, fire a MESSAGE_UNDELIVERED hook (operator routing)
        # and best-effort deliver a short plain-text notice on the same channel.
        self._notify_on_undelivered = notify_on_undelivered
        self._undelivered_template = (
            undelivered_template or self.DEFAULT_UNDELIVERED_TEMPLATE
        )
        # Optional self-healing dead-target registry (issue #2486). Default OFF:
        # when None, delivery behaves exactly as before (no suppression).
        self._dead_targets = dead_targets
        # Per-platform token-bucket rate limiters for the proactive path
        # (issue #2578). Agent-initiated sends previously bypassed the limiter
        # entirely, so a burst of scheduled/background sends could trip platform
        # 429s with no throttle. Built lazily per platform; if the live adapter
        # already owns a ``_rate_limiter`` we reuse it so proactive and reply
        # traffic share one bucket instead of double-counting.
        self._rate_limiters: Dict[str, Any] = {}
        # Bounded in-memory idempotency guard so a retried proactive send (e.g. a
        # scheduled job re-fired after a crash) with a caller-stable key does not
        # double-post. Best-effort and per-process; the outbox UNIQUE key remains
        # the durable dedup on the reply path.
        self._seen_keys: "OrderedDict[str, float]" = OrderedDict()
        self._seen_keys_max: int = 4096
        # Optional durable idempotency store (issue #4541). When injected (any
        # ``IdempotencyStoreProtocol``: ``reserve``/``record``/``release``), the
        # proactive dedup becomes restart-safe on EVERY delivery path — the
        # lightweight ``SchedulerDelivery`` and standalone tick now share the same
        # crash-safe guarantee the gateway outbox already provides, instead of a
        # per-process LRU that is empty after a restart. Unset ⇒ the bounded LRU
        # above, so existing callers are entirely unaffected.
        self._idempotency_store = idempotency_store
        # Notification policy (issue #6138): the ``gateway.notifications`` block
        # gates *categorised* proactive sends by recipient category opt-in,
        # quiet hours and detail level. Unset ⇒ no gating, behaviour unchanged.
        self._notification_gate = None
        self.set_notifications(notifications)

    def set_notifications(self, notifications: Optional[Dict[str, Any]]) -> None:
        """(Re)build the notification gate; falsy ⇒ no gating (issue #6138)."""
        gate = None
        if notifications:
            from ._notifications import NotificationGate

            gate = NotificationGate(notifications)
        self._notification_gate = gate

    def _lookup_bot(
        self, platform: str, account: Optional[str] = None, *, receiving: bool = False,
    ) -> Optional[Any]:
        """Resolve the live bot for ``(platform, account)`` (Issue #7863).

        When ``account`` is specified, resolves that exact account and fails
        closed (returns ``None``) rather than falling back to a sibling account
        on the same platform. An unnamed or bare-conflicting receiving account
        can use its exact registration without making ambiguous targets resolve.
        """
        if receiving:
            get_origin = getattr(self._botos, "_get_origin_bot", None)
            if callable(get_origin):
                return get_origin(platform, account)
        if account:
            # Prefer registries whose get_bot accepts ``account=`` (BotOS, _ChannelBotOS).
            try:
                return self._botos.get_bot(platform, account=account)
            except TypeError:
                pass
            bot = self._botos.get_bot(f"{platform}/{account}")
            if bot is not None:
                return bot
            bot = self._botos.get_bot(account)
            if bot is not None:
                bot_plat = getattr(bot, "platform", None)
                if not bot_plat or str(bot_plat).lower() == platform.lower():
                    return bot
            return None
        return self._botos.get_bot(platform)

    def _reusable_route_key(
        self,
        platform: str,
        account: Optional[str],
        bot: Optional[Any] = None,
    ) -> str:
        """Return a route head that resolves back to ``bot`` via ``_lookup_bot``.

        Normally ``_format_route_key(platform, account)`` is already reusable
        (e.g. ``telegram/team/work``). When conflicting bare (``work``) and
        qualified (``telegram/work``) gateway channels exist on one platform,
        or an unnamed default bot shares a platform with a named sibling,
        this returns an exact, unambiguous head (``work``,
        ``telegram/telegram/work``, or ``telegram/telegram``) that resolves
        directly back to ``bot``.
        """
        default_key = _format_route_key(platform, account)
        if bot is None:
            return default_key
        def_plat, def_acct = _split_platform_account(default_key)
        if self._lookup_bot(def_plat, def_acct) is bot:
            return default_key

        candidates: list[str] = []
        for raw in (
            account,
            getattr(bot, "_routing_account", None),
            getattr(bot, "_channel_name", None),
        ):
            if not raw:
                continue
            val = str(raw).strip()
            if not val:
                continue
            candidates.append(val)
            candidates.append(f"{platform}/{val}")
        if account is None:
            candidates.append(f"{platform}/{platform}")

        seen: set[str] = set()
        for cand in candidates:
            low = cand.lower()
            if low in seen:
                continue
            seen.add(low)
            c_plat, c_acct = _split_platform_account(cand)
            if c_plat and self._lookup_bot(c_plat, c_acct) is bot:
                return cand
        return default_key

    def adapter_for(self, source: SessionSource) -> Optional[Any]:
        """Return the exact bot/adapter that received ``source`` (Issue #7863)."""
        platform, parsed_account = _split_platform_account(source.platform)
        account = getattr(source, "account", None) or parsed_account
        return self._lookup_bot(platform, account, receiving=True)

    def _rate_limiter_for(
        self, platform: str, account: Optional[str] = None, *, bot: Any = None,
    ) -> Optional[Any]:
        """Return a rate limiter for ``platform`` (scoped by ``account`` when set).

        Prefers the live adapter's ``_rate_limiter`` (so proactive and reply
        sends share one bucket) and otherwise lazily builds a platform-default
        limiter. Returns None only if the rate-limit helper cannot be imported,
        in which case delivery proceeds unthrottled exactly as before.
        """
        if bot is None:
            bot = self._lookup_bot(platform, account)
        adapter = getattr(bot, "adapter", None) or bot
        existing = getattr(adapter, "_rate_limiter", None)
        if existing is not None:
            return existing
        route_key = _format_route_key(platform, account)
        cache_key: Any = id(bot) if bot is not None else route_key
        limiter = self._rate_limiters.get(cache_key)
        if limiter is None:
            limiter = self._rate_limiters.get(route_key)
        if limiter is None and account is None:
            limiter = self._rate_limiters.get(platform)
        if limiter is not None:
            return limiter
        try:
            from ._rate_limit import RateLimiter

            limiter = RateLimiter.for_platform(platform)
        except Exception:  # pragma: no cover - defensive
            logger.debug(
                "DeliveryRouter: rate limiter unavailable for %s",
                _format_route_key(platform, account),
                exc_info=True,
            )
            return None
        self._rate_limiters[cache_key] = limiter
        return limiter

    def _is_duplicate(self, idempotency_key: Optional[str]) -> bool:
        """Report whether ``idempotency_key`` was already delivered.

        When a durable store is injected (issue #4541) the check becomes a
        crash-safe ``reserve``: a fresh key is claimed with a durable ``inflight``
        row (survives restart), and a key that was already recorded or is in
        flight fails the claim → reported as a duplicate, so a job re-fired after
        a restart on the lightweight/standalone path is deduplicated exactly as
        on the gateway outbox path. A failed send releases the reservation (see
        :meth:`_release_key`) so it stays retryable. If the durable store raises,
        we fall back to the in-process LRU below rather than block delivery.

        Without a durable store this is the best-effort, bounded LRU dedup:
        returns True when the key maps to a prior *successful* send (suppress the
        re-send), recorded only on success by :meth:`_remember_key`.
        """
        if not idempotency_key:
            return False
        if self._idempotency_store is not None:
            try:
                # ``reserve`` returns False when the key is already recorded or in
                # flight → a duplicate. True means we just claimed it durably.
                return not self._idempotency_store.reserve(idempotency_key)
            except Exception:  # pragma: no cover - defensive: never block delivery
                logger.debug(
                    "DeliveryRouter: durable idempotency reserve failed; "
                    "falling back to in-process dedup",
                    exc_info=True,
                )
        if idempotency_key in self._seen_keys:
            self._seen_keys.move_to_end(idempotency_key)
            return True
        return False

    def _remember_key(self, idempotency_key: Optional[str]) -> None:
        """Record a successfully delivered ``idempotency_key`` for future dedup."""
        if not idempotency_key:
            return
        if self._idempotency_store is not None:
            try:
                self._idempotency_store.record(idempotency_key)
                return
            except Exception:  # pragma: no cover - defensive
                logger.debug(
                    "DeliveryRouter: durable idempotency record failed",
                    exc_info=True,
                )
        self._seen_keys[idempotency_key] = time.monotonic()
        self._seen_keys.move_to_end(idempotency_key)
        while len(self._seen_keys) > self._seen_keys_max:
            self._seen_keys.popitem(last=False)

    def _release_key(self, idempotency_key: Optional[str]) -> None:
        """Release a durable reservation after a failed send so it retries.

        A no-op without a durable store: the LRU only records on success, so a
        failed send never left a key to release. With a durable store the key
        was claimed as ``inflight`` in :meth:`_is_duplicate`; releasing it on a
        failed send lets the next tick re-attempt rather than being deduplicated
        against its own crashed attempt.
        """
        if not idempotency_key or self._idempotency_store is None:
            return
        try:
            self._idempotency_store.release(idempotency_key)
        except Exception:  # pragma: no cover - defensive
            logger.debug(
                "DeliveryRouter: durable idempotency release failed",
                exc_info=True,
            )

    def is_duplicate_key(self, idempotency_key: Optional[str]) -> bool:
        """Public dedup check for callers owning a multi-step send envelope.

        The messenger (:class:`BotOutboundMessenger`) wraps a *text + media*
        send and must suppress a duplicate before doing any work — otherwise a
        re-fired job with attachments would double-upload media even though the
        text was deduplicated. It calls this up-front and records the key via
        :meth:`remember_key` only after the whole envelope succeeds. Shares the
        same bounded LRU as :meth:`deliver`'s in-line guard.
        """
        return self._is_duplicate(idempotency_key)

    def remember_key(self, idempotency_key: Optional[str]) -> None:
        """Public counterpart to :meth:`is_duplicate_key` for envelope callers."""
        self._remember_key(idempotency_key)

    def release_key(self, idempotency_key: Optional[str]) -> None:
        """Release a durable reservation for a *failed* envelope send (#4541).

        Envelope callers (:class:`BotOutboundMessenger`) that reserved a key via
        :meth:`is_duplicate_key` must release it on failure — otherwise, with a
        durable store, a crashed multi-step send would leave an ``inflight`` row
        that deduplicates its own retry. A no-op without a durable store.
        """
        self._release_key(idempotency_key)

    def refresh_directory(self) -> None:
        """Refresh the channel directory from the registered bots.
        
        Enumerates each registered bot/adapter that can list its channels and
        merges them into the durable directory. Intended to be called
        periodically by the gateway's background loop so reachable targets stay
        fresh without requiring inbound traffic.
        """
        adapters: Dict[str, Any] = {}
        for platform in self._botos.list_bots():
            bot = self._botos.get_bot(platform)
            if bot is not None:
                adapters[platform] = bot
        self.directory.refresh_from_adapters(adapters)
    
    def _resolve_target(
        self, target: str, origin: Optional[SessionSource] = None
    ) -> Tuple[str, Optional[str], str, Optional[str]]:
        """Resolve ``target`` to ``(platform, account, channel_id, thread_id)``."""
        # Handle "origin" target (preserving receiving account provenance, #7863)
        if target == "origin":
            if not origin:
                raise ValueError("Cannot resolve 'origin' without source context")
            platform_key, parsed_acct = _split_platform_account(origin.platform)
            account = getattr(origin, "account", None) or parsed_acct
            return (
                platform_key,
                account,
                origin.channel_id,
                getattr(origin, "thread_id", None),
            )

        # Handle "platform[/account]:channel_id[:thread_id]" format.
        if ":" in target:
            parts = [p.strip() for p in target.split(":")]
            raw_head, channel_id = parts[0], parts[1] if len(parts) > 1 else ""
            thread_id = parts[2] if len(parts) > 2 and parts[2] else None
            if not raw_head or not channel_id:
                raise ValueError(
                    "Invalid target format. Expected '<platform>:<channel_id>'"
                )

            platform_key, account = _split_platform_account(raw_head)
            if not platform_key:
                raise ValueError(
                    "Invalid target format. Expected '<platform>:<channel_id>'"
                )
            if not self._lookup_bot(platform_key, account):
                if account:
                    raise ValueError(
                        f"Account '{account}' on platform '{platform_key}' not configured"
                    )
                raise ValueError(f"Platform '{raw_head}' not configured")

            return (platform_key, account, channel_id, thread_id)

        # Check if it's a platform[/account] name (use home channel) - BEFORE aliases
        platform_key, account = _split_platform_account(target)
        if platform_key and self._lookup_bot(platform_key, account):
            if account:
                # Named account must NOT fall back to the bare-platform home,
                # which may belong to a sibling account on the same platform.
                home_channel = (
                    self.directory.get_home_channel(f"{platform_key}/{account}")
                    or self.directory.get_home_channel(account)
                )
            else:
                home_channel = self.directory.get_home_channel(platform_key)
            if home_channel:
                return (platform_key, account, home_channel, None)
            raise ValueError(f"Platform '{target}' has no home channel configured")

        # Check if it's an alias
        alias_result = self.directory.resolve_alias(target)
        if alias_result:
            raw_plat, channel_id = alias_result
            platform_key, account = _split_platform_account(raw_plat)
            return (platform_key, account, channel_id, None)

        raise ValueError(
            f"Cannot resolve target '{target}': not a platform, alias, or platform:channel format"
        )

    def resolve(
        self, target: str, origin: Optional[SessionSource] = None
    ) -> Tuple[str, str, Optional[str]]:
        """
        Resolve a target string to (platform, channel_id, thread_id).

        When an account is named (``platform/account:channel``) or carried on
        ``origin.account``, the first element is ``platform/account`` (or an
        exact unambiguous registry head when bare and qualified siblings share
        one name); single-account targets continue to return bare ``platform``.
        """
        platform, account, channel_id, thread_id = self._resolve_target(target, origin)
        bot = self._lookup_bot(platform, account, receiving=target == "origin")
        return (self._reusable_route_key(platform, account, bot), channel_id, thread_id)
    
    async def _outbox_chunks(self, bot, text, payload, checkpoint):
        from ._chunk import _calculate_length, chunk_message, enforce_hard_cap

        text_hash = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
        if "chunks" in payload:
            if payload["chunk_text_hash"] != text_hash:
                raise ValueError("Outbound text policy changed after planning")
            return payload["chunks"]

        caps = getattr(bot, "platform_capabilities", None)
        limit = getattr(caps, "max_message_length", None)
        if not isinstance(limit, int) or limit <= 0:
            return [text]
        configured = getattr(getattr(bot, "config", None), "max_message_length", None)
        if isinstance(configured, int) and configured > 0:
            limit = min(limit, configured)
        unit = getattr(caps, "length_unit", "codepoints")
        if _calculate_length(text, unit) <= limit:
            return [text]

        chunks = chunk_message(text, max_length=limit, preserve_fences=True, length_unit=unit)
        payload["chunks"] = enforce_hard_cap(chunks, limit, length_unit=unit)
        payload["chunk_text_hash"] = text_hash
        await checkpoint(payload)
        return payload["chunks"]

    async def _send_outbox(self, bot, send, limiter, progress, channel_id, text, **kwargs):
        from ._resilience import _outbox_managed_send

        payload, checkpoint = progress
        chunks = await self._outbox_chunks(bot, text, payload, checkpoint)
        token = _outbox_managed_send.set(True)
        try:
            if len(chunks) <= 1:
                return await send(channel_id, text, **kwargs)
            sent = payload.get("chunks_sent", 0)
            for index in range(sent, len(chunks)):
                if index > sent and limiter is not None:
                    await limiter.acquire(channel_id)
                result = await send(channel_id, chunks[index], **kwargs)
                if result is False or getattr(result, "status", None) == "failed":
                    return result
                payload["chunks_sent"] = index + 1
                await checkpoint(payload)
        finally:
            _outbox_managed_send.reset(token)

    async def deliver(
        self,
        target: str,
        text: str,
        origin: Optional[SessionSource] = None,
        *,
        idempotency_key: Optional[str] = None,
        category: Optional[str] = None,
        identity: Optional[str] = None,
        _on_delivered: Optional[Callable[[Any, SessionSource, str], None]] = None,
        _outbox_progress=None,
        _delivery_source: Optional[str] = None,
    ) -> bool:
        """
        Deliver a message to a target.
        
        Args:
            target: Target specification (origin|platform|platform:channel|alias)
            text: Message content to deliver
            origin: Optional source of the original request
            idempotency_key: Optional caller-stable key (issue #2578). When
                supplied, a repeat proactive send with the same key is suppressed
                in-process so a retried scheduled/background job does not
                double-post. The adapter's own outbox remains the durable dedup.
            category: Optional ``NotificationCategory`` value (e.g.
                ``"agent_finished"``). When set and ``notifications`` is
                configured, the recipient's preference decides whether and how
                much of ``text`` is sent (issue #6138). Uncategorised sends
                (direct replies, hook replies) are never gated.
            identity: Agent/session label shown at the ``identified`` detail level.
            
        Returns:
            True if delivered successfully (or intentionally suppressed by the
            recipient's notification policy), False otherwise
        """
        try:
            platform, account, channel_id, thread_id = self._resolve_target(target, origin)
            route_key = _format_route_key(platform, account)
            bot = self._lookup_bot(platform, account, receiving=target == "origin")
            
            if not bot:
                logger.warning(f"DeliveryRouter: platform '{route_key}' not available")
                return False
            dead_key = _bot_scope_key(platform, account, bot)
            dead_plat, dead_acct = _split_platform_account(dead_key)
            if self._lookup_bot(dead_plat, dead_acct) is not bot:
                reusable_key = self._reusable_route_key(platform, account, bot)
                r_plat, r_acct = _split_platform_account(reusable_key)
                if self._lookup_bot(r_plat, r_acct) is bot:
                    dead_key = reusable_key

            # Outbound secret redaction (Issue #5055): the proactive/scheduled
            # path (agent ``send_message``, continuable deliveries) does NOT pass
            # through an adapter's ``fire_message_sending`` reply seam, so scrub
            # registered secrets + credential-shaped tokens here before dispatch.
            # Safe-by-default and best-effort — a scrubber error leaves the text
            # unchanged rather than blocking delivery. The resolved bot carries
            # any injected redactor / opt-out so one policy governs every seam.
            text = _redact_outbound_text(text, bot)

            # Notification policy (issue #6138): an un-opted category or quiet
            # hours suppress the send (reported as handled so schedulers and the
            # outbox do not retry it); otherwise the text is redacted to the
            # recipient's detail level. Checked before the idempotency reserve
            # so a suppressed send never claims a durable key.
            if category is not None and self._notification_gate is not None:
                recipient_key = f"{dead_key}:{channel_id}"
                if target == "origin" and isinstance(origin, _HandoffSource):
                    recipient_key = f"{origin.notification_platform}:{channel_id}"
                recipients = getattr(self._notification_gate, "_recipients", None)
                # An account-specific entry wins; otherwise the chat's plain
                # ``platform:chat`` entry applies whichever account sends.
                if isinstance(recipients, dict) and recipient_key not in recipients:
                    channel_name = getattr(bot, "_channel_name", None)
                    for fallback_scope in (route_key, channel_name, platform):
                        fallback_key = f"{fallback_scope}:{channel_id}"
                        if fallback_key != recipient_key and fallback_key in recipients:
                            recipient_key = fallback_key
                            break
                decision = self._notification_gate.admit(
                    recipient_key, category, text, identity=identity
                )
                if not decision.send:
                    logger.info(
                        "DeliveryRouter: notification suppressed for %s:%s "
                        "(category=%s, reason=%s)",
                        route_key,
                        channel_id,
                        category,
                        decision.reason,
                    )
                    return True
                text = decision.redacted_content

            # Idempotency short-circuit (issue #2578): suppress a duplicate
            # proactive send whose caller-stable key we have already delivered,
            # so a re-fired scheduled job cannot double-post.
            if self._is_duplicate(idempotency_key):
                logger.info(
                    "DeliveryRouter: suppressing duplicate proactive send "
                    "(idempotency_key=%s) to %s:%s",
                    idempotency_key,
                    route_key,
                    channel_id,
                )
                return True
            
            # Short-circuit known-dead targets (issue #2486): the bot was
            # kicked/blocked or the chat no longer exists, so skip the doomed
            # API call instead of burning rate-limit budget and flooding logs.
            # Self-healing: once the re-probe interval elapses we let a single
            # send through so a recovered target (bot re-added, group restored)
            # can clear itself far sooner than the long TTL would allow.
            if self._dead_targets is not None and self._dead_targets.is_dead(
                dead_key, channel_id
            ):
                if self._dead_targets.should_reprobe(dead_key, channel_id):
                    logger.info(
                        "DeliveryRouter: re-probing dead target %s:%s "
                        "(target_reprobe_attempt)",
                        route_key,
                        channel_id,
                    )
                else:
                    logger.info(
                        "DeliveryRouter: suppressing send to dead target %s:%s "
                        "(target_unreachable_suppressed)",
                        route_key,
                        channel_id,
                    )
                    # Release the durable reservation (#4541): the key was
                    # claimed ``inflight`` by ``_is_duplicate`` above, but no
                    # send was attempted, so a later cycle (after the target
                    # self-heals) must be able to re-claim it rather than being
                    # suppressed for the full inflight lease. No-op without a
                    # durable store.
                    self._release_key(idempotency_key)
                    return False
            
            # Rate-limit the proactive path (issue #2578): a burst of
            # agent-initiated/scheduled sends must pass through the same
            # token-bucket the reply/streaming path uses so it cannot trip
            # platform 429s. Best-effort — if no limiter is available delivery
            # proceeds unthrottled exactly as before.
            if target == "origin":
                limiter = self._rate_limiter_for(platform, account, bot=bot)
            elif account is not None:
                limiter = self._rate_limiter_for(platform, account)
            else:
                limiter = self._rate_limiter_for(platform)
            if limiter is not None:
                try:
                    await limiter.acquire(channel_id)
                except asyncio.CancelledError:
                    # Cancellation while waiting on the limiter left no send
                    # attempted (#4541): release the durable reservation so the
                    # cancelled send stays retryable rather than dedup'd against
                    # its own aborted attempt, then propagate the cancellation.
                    self._release_key(idempotency_key)
                    raise
                except Exception:
                    logger.debug(
                        "DeliveryRouter: rate-limit acquire failed for %s:%s",
                        platform,
                        channel_id,
                        exc_info=True,
                    )

            try:
                from ._provenance import delivery_sender

                send = delivery_sender(bot, _delivery_source)
                if isinstance(origin, _HandoffSource):
                    origin.send_started = True
                if _outbox_progress is not None:
                    send = partial(self._send_outbox, bot, send, limiter, _outbox_progress)
                # Thread the resolved thread_id through so a target that names a
                # thread (Slack thread_ts, Telegram forum topic, Discord thread)
                # is delivered into that thread. Passed only when present and
                # only if the adapter accepts it, so adapters without a
                # ``thread_id`` parameter are completely unaffected.
                if thread_id is not None and _accepts_thread_id(bot):
                    result = await send(channel_id, text, thread_id=thread_id)
                else:
                    thread_id = None
                    result = await send(channel_id, text)
                # An adapter that explicitly returns ``False`` is signalling a
                # failed send without raising. Treat that as a failure so we do
                # not cache the idempotency key or clear a dead target for a
                # message that never left the process. The check is deliberately
                # ``is False`` only: the dominant convention across adapters is
                # to return a truthy message object on success, ``None``/void on
                # success for lightweight adapters, and to *raise* on failure —
                # so ``None`` must NOT be treated as a failure or those succeed
                # paths would regress. A ``SendResult`` whose ``status`` is
                # ``"failed"`` (e.g. retries exhausted in ``deliver()``) is the
                # structured form of the same signal.
                if result is False or getattr(result, "status", None) == "failed":
                    raise DeliveryNotAccepted(
                        f"{platform} adapter reported no delivery "
                        f"(send_message returned {result!r})"
                    )
            except asyncio.CancelledError:
                # Cancellation during the send left it in an unknown state
                # (#4541): release the durable reservation so the send stays
                # retryable rather than being deduplicated against its own
                # aborted attempt, then propagate. ``CancelledError`` is a
                # ``BaseException`` in 3.8+, so it bypasses ``except Exception``
                # below and must be handled explicitly.
                self._release_key(idempotency_key)
                raise
            except Exception as send_err:
                # A server-mandated Retry-After widens the limiter's lane so the
                # next proactive sends hold off instead of re-tripping the 429.
                if limiter is not None:
                    try:
                        from ._resilience import server_retry_after

                        mandated = server_retry_after(send_err)
                        if mandated is not None and mandated > 0:
                            await limiter.penalise(channel_id, mandated)
                    except Exception:
                        logger.debug(
                            "DeliveryRouter: rate-limit penalise failed",
                            exc_info=True,
                        )
                # Classify once: a *confirmed permanent* failure marks the whole
                # target dead so future cycles short-circuit, and (when opted in)
                # surfaces an undelivered notice. Transient errors and
                # message-scoped 404s stay on the existing retry path.
                permanent = False
                error_kind: Optional[str] = None
                try:
                    from ._resilience import (
                        classify_send_failure,
                        is_permanent_target_failure,
                    )

                    permanent = is_permanent_target_failure(send_err, platform)
                    # Structured kind from the shared core taxonomy so the dead
                    # target is recorded by *kind* (e.g. "forbidden") rather than
                    # an opaque, English-only str(exc). Best-effort: None when
                    # core predates the taxonomy, leaving the legacy reason.
                    error_kind = classify_send_failure(send_err, platform)
                except Exception:
                    logger.debug(
                        "DeliveryRouter: permanent-failure classification failed",
                        exc_info=True,
                    )
                if permanent and self._dead_targets is not None:
                    reason = (
                        f"{error_kind}: {send_err}" if error_kind else str(send_err)
                    )
                    try:
                        self._dead_targets.mark_dead(
                            dead_key, channel_id, reason=reason
                        )
                    except Exception:
                        logger.debug(
                            "DeliveryRouter: dead-target mark failed",
                            exc_info=True,
                        )
                # Close the loop (issue #3297): on a *confirmed permanent*
                # failure the reply is otherwise lost silently. Best-effort a
                # short plain-text notice on the same channel and fire the
                # MESSAGE_UNDELIVERED hook so operators can route the failure.
                if permanent and self._notify_on_undelivered:
                    await self._notify_undelivered(
                        platform, channel_id, text, send_err, account=account, bot=bot
                    )
                # Release the durable reservation (#4541) so a failed send stays
                # retryable: with a durable store the key was claimed ``inflight``
                # in ``_is_duplicate``; without one this is a no-op (the LRU only
                # records on success), so the transient/permanent retry semantics
                # are unchanged.
                self._release_key(idempotency_key)
                raise

            # Success self-heals: any earlier dead flag is cleared so a recovered
            # target (user re-added the bot, group restored) resumes delivery.
            if self._dead_targets is not None:
                try:
                    self._dead_targets.clear(dead_key, channel_id)
                except Exception:
                    logger.debug(
                        "DeliveryRouter: dead-target clear failed", exc_info=True
                    )

            # Record the idempotency key only after a confirmed success so a
            # failed send stays retryable while a re-fired job is deduplicated.
            self._remember_key(idempotency_key)

            if _on_delivered is not None and origin is not None and target == "origin":
                try:
                    _on_delivered(
                        bot, replace(origin, platform=platform, channel_id=channel_id, thread_id=thread_id, account=account), text,
                    )
                except Exception:
                    logger.warning("Delivery follow-up failed", exc_info=True)

            logger.info(f"DeliveryRouter: delivered to {route_key}:{channel_id}")
            return True
            
        except ValueError as e:
            logger.error(f"DeliveryRouter: failed to resolve target '{target}': {e}")
            return False
        except Exception as e:
            logger.error(f"DeliveryRouter: delivery failed for '{target}': {e}")
            return False

    async def _notify_undelivered(
        self,
        platform: str,
        channel_id: str,
        original_text: str,
        error: BaseException,
        *,
        account: Optional[str] = None,
        bot: Optional[Any] = None,
    ) -> None:
        """Close the loop on a permanently-undeliverable reply (issue #3297).

        Best-effort and fully guarded so it can never mask the original send
        failure: attempt a short plain-text notice on the same channel (a large
        or rich reply may fail while a one-line note still lands) and fire the
        ``MESSAGE_UNDELIVERED`` hook so operators can route the failure without
        patching adapters. Any error here is swallowed — the caller re-raises the
        original exception regardless.
        """
        notice_delivered = False
        template = self._undelivered_template
        if template:
            try:
                resolved_bot = (
                    bot if bot is not None else self._lookup_bot(platform, account)
                )
                if resolved_bot is not None:
                    result = await resolved_bot.send_message(channel_id, template)
                    notice_delivered = result is not False
            except Exception:
                logger.debug(
                    "DeliveryRouter: undelivered notice failed for %s:%s",
                    platform,
                    channel_id,
                    exc_info=True,
                )

        try:
            runner = None
            get_runner = getattr(self._botos, "_get_hook_runner", None)
            if callable(get_runner):
                runner = get_runner()
            if runner is not None:
                import os
                import time

                from praisonaiagents.hooks.types import HookEvent
                from praisonaiagents.hooks.events import MessageUndeliveredInput

                event_input = MessageUndeliveredInput(
                    session_id="",
                    cwd=os.getcwd(),
                    event_name=HookEvent.MESSAGE_UNDELIVERED,
                    timestamp=str(time.time()),
                    agent_name="bot",
                    platform=platform,
                    content=original_text,
                    channel_id=channel_id,
                    error=f"{type(error).__name__}: {error}",
                    notice_delivered=notice_delivered,
                )
                # We are inside the router's running event loop, so await the
                # async runner directly (execute_sync raises inside a live loop).
                await runner.execute(HookEvent.MESSAGE_UNDELIVERED, event_input)
        except Exception:
            logger.debug(
                "DeliveryRouter: MESSAGE_UNDELIVERED hook failed", exc_info=True
            )

    async def send_media(
        self,
        target: str,
        path: str,
        *,
        caption: Optional[str] = None,
        origin: Optional[SessionSource] = None,
    ) -> bool:
        """Upload a local file ``path`` to a resolved ``target``.

        Resolves the symbolic target to a concrete (platform, channel_id,
        thread_id) and dispatches the upload through the live adapter's native
        file primitive (see
        :func:`praisonai.bots._outbound_media.deliver_media_to_adapter`). When
        the target names a thread the attachment is delivered into that thread,
        matching the text path. The path is expected to have already passed the
        outbound-path guard.

        Returns:
            True if the adapter attached the file, False otherwise.
        """
        try:
            platform, account, channel_id, thread_id = self._resolve_target(target, origin)
            route_key = _format_route_key(platform, account)
            bot = self._lookup_bot(platform, account, receiving=target == "origin")
            if not bot:
                logger.warning(
                    "DeliveryRouter: platform '%s' not available for media", route_key
                )
                return False

            from ._outbound_media import (
                deliver_media_to_adapter,
                validate_media_delivery_path,
            )

            # Final trusted boundary: re-run the baseline path guard here so a
            # direct caller of this public router method cannot bypass the
            # denylist (strict-mode policy is applied by the caller).
            safe_path = validate_media_delivery_path(path)

            # ``get_bot`` returns the user-facing ``Bot`` wrapper; the native
            # upload primitives (``_application``/``_client``) live on the
            # underlying adapter, so unwrap it before dispatch.
            media_target = getattr(bot, "adapter", None) or bot

            # Give media the same transient-failure resilience text already
            # enjoys (issue #3184): the text path wraps every ``send_message``
            # in ``deliver_with_retry`` (bounded exponential backoff honouring a
            # server ``Retry-After``) inside the adapters, but a raw media
            # upload was attempted exactly once — a network blip silently
            # dropped the file. Wrap the upload in the same retry helper so a
            # transient upload error (HTTP 5xx, rate limit, reset) is retried
            # with backoff instead of dropped. A non-retryable ``False`` return
            # (adapter exposes no upload primitive) is left untouched, and a
            # permanent error still raises through to the caller's False path.
            from ._resilience import BackoffPolicy, deliver_with_retry

            backoff = getattr(media_target, "_outbound_backoff", None)
            if not isinstance(backoff, BackoffPolicy):
                backoff = BackoffPolicy(
                    initial_ms=1000, max_ms=10000, factor=1.5, max_attempts=3
                )

            async def _upload() -> bool:
                return await deliver_media_to_adapter(
                    media_target,
                    channel_id,
                    safe_path,
                    caption=caption,
                    thread_id=thread_id,
                )

            ok = await deliver_with_retry(
                _upload, policy=backoff, platform=platform
            )
            if ok:
                logger.info(
                    "DeliveryRouter: delivered media to %s:%s", platform, channel_id
                )
            return ok
        except ValueError as e:
            logger.error(
                "DeliveryRouter: failed to resolve media target '%s': %s", target, e
            )
            return False
        except Exception as e:
            logger.error(
                "DeliveryRouter: media delivery failed for '%s': %s", target, e
            )
            return False

    async def react(
        self,
        target: str,
        emoji: str,
        message_id: str,
        origin: Optional[SessionSource] = None,
        *,
        remove: bool = False,
    ) -> Tuple[str, str]:
        """Add/remove a reaction ``emoji`` on ``message_id`` at ``target``.

        Resolves the symbolic target and dispatches through the live adapter's
        native ``add_reaction``/``remove_reaction`` primitive, gated on the
        adapter's ``capabilities["reactions"]`` flag. Returns a ``(status,
        resolved_target)`` tuple where ``status`` is one of ``"ok"``,
        ``"unsupported"``, ``"failed"`` or ``"no_route"`` — never raising — so a
        channel that cannot react degrades gracefully (Issue #3917).
        """
        try:
            platform, account, channel_id, _thread_id = self._resolve_target(target, origin)
        except ValueError as e:
            logger.debug("DeliveryRouter.react: cannot resolve '%s': %s", target, e)
            return ("no_route", target)

        bot = self._lookup_bot(platform, account, receiving=target == "origin")
        resolved = f"{self._reusable_route_key(platform, account, bot)}:{channel_id}"
        if not bot:
            return ("no_route", resolved)

        # Native reaction primitives live on the underlying adapter, not the
        # user-facing ``Bot`` wrapper — unwrap it before dispatch (as send_media
        # does for upload primitives).
        adapter = getattr(bot, "adapter", None) or bot

        caps = getattr(adapter, "capabilities", None) or {}
        if not caps.get("reactions", False):
            return ("unsupported", resolved)

        fn = getattr(
            adapter, "remove_reaction" if remove else "add_reaction", None
        )
        if not callable(fn):
            return ("unsupported", resolved)

        try:
            ok = await fn(channel_id, message_id, emoji)
        except Exception as e:  # pragma: no cover — defensive
            logger.error(
                "DeliveryRouter.react failed for %s (%s): %s",
                resolved,
                message_id,
                e,
            )
            return ("failed", resolved)

        return ("ok" if ok else "failed", resolved)

    async def create_thread(
        self,
        target: str,
        name: str,
        origin: Optional[SessionSource] = None,
    ) -> Tuple[str, str, str]:
        """Open a new thread/topic named ``name`` under ``target``.

        Resolves the symbolic target and dispatches through the live adapter's
        native ``create_thread`` primitive, gated on the adapter's
        ``capabilities["threads"]`` flag. Returns a ``(status, resolved_target,
        thread_id)`` tuple where ``status`` is one of ``"ok"``,
        ``"unsupported"``, ``"failed"`` or ``"no_route"`` — never raising — so a
        channel that cannot thread degrades gracefully (Issue #3987).
        """
        try:
            platform, account, channel_id, _thread_id = self._resolve_target(target, origin)
        except ValueError as e:
            logger.debug(
                "DeliveryRouter.create_thread: cannot resolve '%s': %s", target, e
            )
            return ("no_route", target, "")

        bot = self._lookup_bot(platform, account, receiving=target == "origin")
        resolved = f"{self._reusable_route_key(platform, account, bot)}:{channel_id}"
        if not bot:
            return ("no_route", resolved, "")

        # Native thread primitives live on the underlying adapter, not the
        # user-facing ``Bot`` wrapper — unwrap it before dispatch (as react and
        # send_media do for their platform primitives).
        adapter = getattr(bot, "adapter", None) or bot

        caps = getattr(adapter, "capabilities", None) or {}
        if not caps.get("threads", False):
            return ("unsupported", resolved, "")

        fn = getattr(adapter, "create_thread", None)
        if not callable(fn):
            return ("unsupported", resolved, "")

        try:
            thread_id = await fn(channel_id, name)
        except Exception as e:  # pragma: no cover — defensive
            logger.error(
                "DeliveryRouter.create_thread failed for %s (%s): %s",
                resolved,
                name,
                e,
            )
            return ("failed", resolved, "")

        if not thread_id:
            return ("failed", resolved, "")

        return ("ok", resolved, str(thread_id))

    async def edit(
        self,
        target: str,
        message_id: str,
        text: str,
        origin: Optional[SessionSource] = None,
    ) -> Tuple[str, str]:
        """Edit ``message_id`` at ``target`` to ``text``.

        Resolves the symbolic target and dispatches through the live adapter's
        native ``edit_message`` primitive, gated on the adapter's
        ``supports_edit`` capability. Returns a ``(status, resolved_target)``
        tuple where ``status`` is one of ``"ok"``, ``"unsupported"``,
        ``"failed"`` or ``"no_route"`` — never raising — so a channel that
        cannot edit degrades gracefully (Issue #5054).
        """
        adapter, channel_id, resolved, status = self._resolve_adapter(
            target, origin
        )
        if status is not None:
            return (status, resolved)

        if not adapter.supports_edit:
            return ("unsupported", resolved)

        fn = getattr(adapter, "edit_message", None)
        if not callable(fn):
            return ("unsupported", resolved)

        try:
            result = await fn(channel_id, message_id, text)
        except Exception as e:  # pragma: no cover — defensive
            logger.error(
                "DeliveryRouter.edit failed for %s (%s): %s",
                resolved,
                message_id,
                e,
            )
            return ("failed", resolved)

        ok = getattr(result, "ok", bool(result))
        return ("ok" if ok else "failed", resolved)

    async def delete(
        self,
        target: str,
        message_id: str,
        origin: Optional[SessionSource] = None,
    ) -> Tuple[str, str]:
        """Delete ``message_id`` at ``target``.

        Resolves the symbolic target and dispatches through the live adapter's
        native ``delete_message`` primitive, gated on the adapter's
        ``supports_delete`` capability. Returns a ``(status, resolved_target)``
        tuple where ``status`` is one of ``"ok"``, ``"unsupported"``,
        ``"failed"`` or ``"no_route"`` — never raising — so a channel that
        cannot delete degrades gracefully (Issue #5054).
        """
        adapter, channel_id, resolved, status = self._resolve_adapter(
            target, origin
        )
        if status is not None:
            return (status, resolved)

        if not adapter.supports_delete:
            return ("unsupported", resolved)

        fn = getattr(adapter, "delete_message", None)
        if not callable(fn):
            return ("unsupported", resolved)

        try:
            ok = await fn(channel_id, message_id)
        except Exception as e:  # pragma: no cover — defensive
            logger.error(
                "DeliveryRouter.delete failed for %s (%s): %s",
                resolved,
                message_id,
                e,
            )
            return ("failed", resolved)

        return ("ok" if ok else "failed", resolved)

    def _resolve_adapter(
        self,
        target: str,
        origin: Optional[SessionSource] = None,
    ) -> Tuple[Any, str, str, Optional[str]]:
        """Resolve ``target`` to ``(adapter, channel_id, resolved, status)``.

        Shared resolution for the message-mutation verbs (edit/delete): returns
        the unwrapped live adapter plus the resolved ``platform:channel`` label.
        ``status`` is ``None`` on success, or a terminal ``"no_route"`` when the
        target cannot be resolved to a live adapter — mirroring the guard
        preamble ``react``/``create_thread`` already use.
        """
        try:
            platform, account, channel_id, _thread_id = self._resolve_target(target, origin)
        except ValueError as e:
            logger.debug(
                "DeliveryRouter._resolve_adapter: cannot resolve '%s': %s",
                target,
                e,
            )
            return (None, "", target, "no_route")

        bot = self._lookup_bot(platform, account, receiving=target == "origin")
        resolved = f"{self._reusable_route_key(platform, account, bot)}:{channel_id}"
        if not bot:
            return (None, channel_id, resolved, "no_route")

        # Native mutation primitives live on the underlying adapter, not the
        # user-facing ``Bot`` wrapper — unwrap it before dispatch (as react and
        # create_thread do for their platform primitives).
        adapter = getattr(bot, "adapter", None) or bot
        return (adapter, channel_id, resolved, None)

    def configure_from_dict(self, config: Dict) -> None:
        """
        Configure the directory from a configuration dictionary.
        
        Expected format:
        {
            "platform_name": {
                "home_channel": "123456",
                "aliases": {
                    "ops-alerts": "123456",
                    "dev-chat": "789012"
                }
            }
        }
        """
        for platform, platform_config in config.items():
            # Set home channel
            if "home_channel" in platform_config:
                self.directory.set_home_channel(platform, platform_config["home_channel"])
            
            # Set aliases
            if "aliases" in platform_config:
                for alias_name, channel_id in platform_config["aliases"].items():
                    self.directory.add_alias(alias_name, platform, channel_id)
