"""
Silence protocol for bot gateways.

Provides a canonical contract for agents to signal intentional silence
(no reply) in group/ambient channels. Zero dependencies.

Also provides :class:`BotLoopGuard`, a pure sliding-window pair-budget guard
that breaks runaway bot-to-bot reply loops (two bots answering each other
forever). Like :func:`praisonaiagents.bots.protocols.evaluate_channel_health`,
it is a dependency-free decision primitive: the wrapper/bot layer feeds it the
pair identities and drops the turn on a ``False`` verdict.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

SILENT_REPLY_TOKEN = "NO_REPLY"

_MARKERS = frozenset({"NO_REPLY", "[SILENT]", "SILENT"})


def is_intentional_silence_response(text: str | None) -> bool:
    """Check if a response is an intentional silence signal.
    
    True only when the reply is *exactly* a silence marker (not prose mentioning it).
    Blank/empty responses are NOT treated as deliberate silence.
    
    Args:
        text: The response text to check
        
    Returns:
        True if the response is exactly a silence token, False otherwise
        
    Examples:
        >>> is_intentional_silence_response("NO_REPLY")
        True
        >>> is_intentional_silence_response("[SILENT]")
        True
        >>> is_intentional_silence_response("I think NO_REPLY is good")
        False
        >>> is_intentional_silence_response("")
        False
        >>> is_intentional_silence_response(None)
        False
    """
    if not text:
        return False  # blank != deliberate silence
    
    normalized = text.strip().upper()
    
    # Check for exact match
    if normalized in _MARKERS:
        return True
    
    # Check for bracket-wrapped version (only for tokens that aren't already bracketed)
    if normalized.startswith("[") and normalized.endswith("]"):
        inner = normalized[1:-1]
        if inner == "SILENT":  # Only [SILENT] is a valid bracketed marker
            return True
    
    return False


# Wrapped narration of silence, e.g. ``*(silent)*``, ``(no response needed)``,
# ``[no reply]``. A wrapper is required so bare prose such as "No comment"
# stays a real answer.
_SILENCE_NARRATION_RE = re.compile(
    r"^[(\[*_]+\s*(?:silent|silence|staying\s+silent|"
    r"no\s+(?:reply|response|comment)(?:\s+(?:needed|required))?)"
    r"\s*\.?\s*[)\]*_]+\.?$",
    re.IGNORECASE,
)
_SILENCE_GLYPHS = frozenset({"🔇", "🤐", ".", "…"})


def is_hallucinated_silence(text: str | None) -> bool:
    """Check if a reply is a model's narration of silence rather than content.

    Matches only obvious placeholder shapes: a wrapped "silent"/"no response"
    phrase, a bare silence emoji, or a lone ``.``/``…``. Terse real answers
    ("done", "yes", "No comment") are not matched.

    Examples:
        >>> is_hallucinated_silence("*(silent)*")
        True
        >>> is_hallucinated_silence("(no response needed)")
        True
        >>> is_hallucinated_silence("🔇")
        True
        >>> is_hallucinated_silence(".")
        True
        >>> is_hallucinated_silence("done")
        False
        >>> is_hallucinated_silence("No comment")
        False
    """
    if not text:
        return False
    stripped = text.strip()
    return stripped in _SILENCE_GLYPHS or bool(_SILENCE_NARRATION_RE.match(stripped))


def classify_final(text: str | None) -> str:
    """Classify an agent's final reply for the visible-outcome guarantee.

    Every inbound turn must end in a visible outcome or a recorded, intentional
    non-outcome. This is the single decision point the bot/gateway layer uses to
    tell those apart, so no adapter re-decides "blank" differently:

      - ``"silence"``: a deliberate no-reply (an exact ``NO_REPLY``/``[SILENT]``
        marker) or a model's narration of silence (``*(silent)*``, ``🔇``, a
        lone ``.``; see :func:`is_hallucinated_silence`). The gateway
        suppresses the send on purpose.
      - ``"empty"``: blank, whitespace-only, or the machine ``[tool_calls: …]``
        placeholder — NOT deliberate silence. The gateway must substitute a
        recorded, user-facing fallback rather than drop it or leak the token.
      - ``"text"``: real user-facing content to deliver as-is.

    Examples:
        >>> classify_final("NO_REPLY")
        'silence'
        >>> classify_final("")
        'empty'
        >>> classify_final("   ")
        'empty'
        >>> classify_final("[tool_calls: search_web]")
        'empty'
        >>> classify_final("*(silent)*")
        'silence'
        >>> classify_final("Here is your answer.")
        'text'
    """
    if is_intentional_silence_response(text) or is_hallucinated_silence(text):
        return "silence"
    if not text or not text.strip() or text.strip().startswith("[tool_calls:"):
        return "empty"
    return "text"


@dataclass
class BotLoopPolicy:
    """Sliding-window pair budget for bot-to-bot loop protection.

    A gateway configured to accept bot-authored inbound messages (multi-bot
    rooms, cross-posted assistants, an @-mentioning bot) can ping-pong with
    another bot indefinitely: each reply is a valid admitted turn, so per-user
    serialisation, the admission ceiling and outbound rate limiting never break
    a strictly sequential A->B->A loop. This policy declares a per-pair budget
    that :class:`BotLoopGuard` enforces.

    Attributes:
        enabled: Whether the guard suppresses loops. When ``False`` the guard
            always allows the reply (legacy behaviour).
        max_events_per_window: Maximum number of bot-authored exchanges allowed
            for a single pair within ``window_seconds`` before the pair is put
            on cooldown. Must be >= 1.
        window_seconds: Length of the sliding window in seconds.
        cooldown_seconds: How long a pair stays suppressed once the budget is
            exceeded. During cooldown every reply to that pair is dropped.
    """

    enabled: bool = True
    max_events_per_window: int = 20
    window_seconds: float = 60.0
    cooldown_seconds: float = 60.0
    # Consecutive bot-authored turns allowed in one conversation before the
    # chain is put on cooldown. A human message resets the chain. 0 keeps the
    # pair-only behaviour (a rotating A->B->C->A loop never trips a single pair).
    max_hops: int = 0

    def __post_init__(self) -> None:
        # A budget below 1 would suppress the very first exchange for every
        # pair, permanently blocking all bot traffic. Clamp to a safe minimum
        # so a config typo cannot silently deadlock the gateway.
        if self.max_events_per_window < 1:
            self.max_events_per_window = 1

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "BotLoopPolicy":
        """Build a policy from a config mapping (YAML/kwargs), tolerating None.

        Unknown keys are ignored so a forward-compatible config never breaks
        construction. ``None`` yields the enabled default policy. Malformed
        numeric values (e.g. ``max_events_per_window: "abc"``) fall back to the
        field default rather than raising, so a config typo cannot crash the
        inbound path on the first bot message — the guard stays fail-safe.
        """
        if not data:
            return cls()

        def _as_int(value: object, default: int) -> int:
            try:
                return int(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default

        def _as_float(value: object, default: float) -> float:
            try:
                return float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default

        return cls(
            enabled=bool(data.get("enabled", True)),
            max_events_per_window=_as_int(data.get("max_events_per_window", 20), 20),
            window_seconds=_as_float(data.get("window_seconds", 60.0), 60.0),
            cooldown_seconds=_as_float(data.get("cooldown_seconds", 60.0), 60.0),
            max_hops=_as_int(data.get("max_hops", 0), 0),
        )


def _pair_key(self_bot_id: str, sender_bot_id: str) -> Tuple[str, str]:
    """Canonical, direction-independent key for a participant pair.

    A<->B and B<->A collapse to one key so the budget counts the *exchange*,
    not each one-way hop, matching how a loop actually accrues.
    """
    a, b = str(self_bot_id), str(sender_bot_id)
    return (a, b) if a <= b else (b, a)


class BotLoopGuard:
    """Pure sliding-window pair-budget guard against bot-to-bot reply loops.

    Tracks each participant pair (our bot identity <-> the other sender's bot
    identity) in both directions. Once a pair exceeds
    ``policy.max_events_per_window`` bot-authored events inside
    ``policy.window_seconds`` it is suppressed for ``policy.cooldown_seconds``.

    Only bot-authored inbound turns should be observed: human-authored
    messages, single-bot deployments and normal below-budget bot replies are
    unaffected, so the guard is zero-cost on the common path (the caller simply
    skips :meth:`observe` when the sender is human).

    Zero dependencies; deterministic under an injected ``now`` for testing —
    exactly like :func:`evaluate_channel_health`.

    Example::

        guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=20))
        if sender_is_bot and not guard.observe(
            self_bot_id="mybot", sender_bot_id="otherbot", now=time.time()
        ):
            return  # drop the turn: record history like an admission drop
    """

    def __init__(self, policy: Optional[BotLoopPolicy] = None) -> None:
        self._policy = policy or BotLoopPolicy()
        # Per-pair event timestamps within the sliding window.
        self._events: Dict[Tuple[str, str], Deque[float]] = {}
        # Per-pair cooldown expiry timestamps.
        self._cooldowns: Dict[Tuple[str, str], float] = {}
        # Consecutive bot-authored turns and idle expiry per conversation.
        self._chains: Dict[str, Tuple[int, float]] = {}
        # Per-conversation chain cooldown expiry timestamps.
        self._chain_cooldowns: Dict[str, float] = {}
        self._chain_sweep_at = 0.0
        # Guards shared state against concurrent inbound turns (async/threaded
        # gateways can observe the same pair from multiple workers).
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """Whether the guard actively suppresses loops."""
        return self._policy.enabled

    def observe(
        self,
        *,
        self_bot_id: str,
        sender_bot_id: str,
        now: Optional[float] = None,
        conversation_id: Optional[str] = None,
    ) -> bool:
        """Record a bot-authored exchange and decide whether to allow the reply.

        Args:
            self_bot_id: Our bot's identity on the platform.
            sender_bot_id: The other (bot) sender's identity.
            now: Current timestamp (injectable for testing). Defaults to
                ``time.time()``.

        Returns:
            ``True`` to allow the reply, ``False`` to suppress it (the pair is
            in cooldown or just exceeded its budget). Always ``True`` when the
            policy is disabled.
        """
        if not self._policy.enabled:
            return True
        if now is None:
            now = time.time()

        key = _pair_key(self_bot_id, sender_bot_id)

        with self._lock:
            if conversation_id and now < self._chain_cooldowns.get(conversation_id, now):
                return False

            # Still cooling down? Suppress without recording, so a persistent
            # flood cannot keep resetting/extending the window mid-cooldown.
            cooldown_until = self._cooldowns.get(key)
            if cooldown_until is not None:
                if now < cooldown_until:
                    return False
                # Cooldown elapsed: clear it and start a fresh window below.
                del self._cooldowns[key]
                self._events.pop(key, None)

            window = self._events.setdefault(key, deque())

            # Evict events older than the sliding window.
            cutoff = now - self._policy.window_seconds
            while window and window[0] <= cutoff:
                window.popleft()

            if len(window) >= self._policy.max_events_per_window:
                # Budget exceeded: open a cooldown and suppress this reply.
                self._cooldowns[key] = now + self._policy.cooldown_seconds
                self._events.pop(key, None)
                return False

            if not self._chain_allows(conversation_id, now):
                if not window:
                    self._events.pop(key, None)
                return False

            window.append(now)
            return True

    def _chain_allows(self, conversation_id: Optional[str], now: float) -> bool:
        """Count this hop in its conversation and enforce the chain budget.

        The pair budget above only sees one pair at a time, so a rotating
        A->B->C->A loop never trips it. The chain budget counts consecutive
        bot-authored turns in the conversation and puts the whole conversation
        on cooldown once ``max_hops`` is exceeded; :meth:`note_human` clears it
        again when a person speaks.
        """
        if not conversation_id or self._policy.max_hops <= 0:
            return True

        # Reclaim old conversations once per window without a background task.
        if now >= self._chain_sweep_at:
            self._chains = {key: value for key, value in self._chains.items() if now < value[1]}
            self._chain_cooldowns = {key: end for key, end in self._chain_cooldowns.items() if now < end}
            self._chain_sweep_at = now + self._policy.window_seconds

        self._chain_cooldowns.pop(conversation_id, None)
        previous_hops, expiry = self._chains.get(conversation_id, (0, now))
        hops = previous_hops + 1 if now < expiry else 1
        if hops > self._policy.max_hops:
            self._chain_cooldowns[conversation_id] = now + self._policy.cooldown_seconds
            self._chains.pop(conversation_id, None)
            return False

        self._chains[conversation_id] = hops, now + self._policy.window_seconds
        return True

    def note_human(self, conversation_id: str) -> None:
        """A human-authored turn resets that conversation's bot chain."""
        if not self._policy.enabled or not conversation_id:
            return
        with self._lock:
            self._chains.pop(conversation_id, None)
            self._chain_cooldowns.pop(conversation_id, None)

    def reset(self) -> None:
        """Clear all tracked pairs, chains and cooldowns (e.g. on restart)."""
        with self._lock:
            self._events.clear()
            self._cooldowns.clear()
            self._chains.clear()
            self._chain_cooldowns.clear()
            self._chain_sweep_at = 0.0
