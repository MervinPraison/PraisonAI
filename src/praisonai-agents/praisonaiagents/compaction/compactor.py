"""
Context Compactor for PraisonAI Agents.

Manages context window by compacting messages when needed.
"""

import contextlib
import contextvars
import copy
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass
from praisonaiagents._logging import get_logger
from typing import List, Dict, Any, Optional, Callable, Awaitable, Tuple
import asyncio

from .config import CompactionConfig, COMPACTION_PREFIX, SUMMARY_TEMPLATE
from .strategy import CompactionStrategy
from .result import CompactionResult
from .protocols import ToolResultPrunerProtocol, MessageFormatterProtocol, SummaryBuilderProtocol

logger = get_logger(__name__)


def _token_is_cancelled(cancel_token: Any) -> bool:
    """Return True if an optional InterruptController / Event cancel token is set."""
    return cancel_token is not None and bool(getattr(cancel_token, "is_set", lambda: False)())


@dataclass
class _PrecomputedSummary:
    """Background-built summary keyed to the older transcript prefix it covers."""
    prefix_key: str
    cut: int
    strategy: str
    focus_topic: str
    prev_summary_idx: int
    prev_summary_hash: str
    summary_msg: Optional[Dict[str, Any]]
    raw_summary: Optional[str]
    used_previous_summary: bool
    summary_written: bool
    created_at: float


# Cache for the one-time offline-safe tiktoken probe (see estimate_tokens).
# None = not yet probed; True/False = probe result. Guarded by a lock so a
# single worker thread performs the probe even under concurrent compaction.
_ACCURATE_TOKENISER_STATE: Optional[bool] = None
_ACCURATE_TOKENISER_LOCK = threading.Lock()
# Seconds to wait for tiktoken's first init. A local (cached) vocab loads well
# under this; a network download does not, so we fall back without blocking.
_ACCURATE_TOKENISER_PROBE_TIMEOUT = 2.0


def _accurate_tokeniser_available() -> bool:
    """Return True if tiktoken can tokenise offline without a blocking download.

    tiktoken fetches its BPE vocab from the network on first use, which can hang
    on network-isolated hosts (e.g. CI). We probe exactly once in a short-lived
    daemon thread: if the accurate tokeniser initialises within the timeout it is
    used thereafter; otherwise we cache a permanent fallback to the heuristic.
    """
    global _ACCURATE_TOKENISER_STATE
    if _ACCURATE_TOKENISER_STATE is not None:
        return _ACCURATE_TOKENISER_STATE

    with _ACCURATE_TOKENISER_LOCK:
        if _ACCURATE_TOKENISER_STATE is not None:
            return _ACCURATE_TOKENISER_STATE

        result: List[bool] = []

        def _probe() -> None:
            try:
                from ..context.tokens import _get_tiktoken_encoder
                # Force real tokeniser init; a network download would block
                # here (bounded by the thread timeout below rather than
                # hanging the caller). None means the load failed.
                result.append(_get_tiktoken_encoder("gpt-4") is not None)
            except Exception:
                result.append(False)

        probe_thread = threading.Thread(target=_probe, daemon=True)
        probe_thread.start()
        probe_thread.join(_ACCURATE_TOKENISER_PROBE_TIMEOUT)

        # Timed out (likely a network download) or probe reported unavailable.
        _ACCURATE_TOKENISER_STATE = bool(result and result[0])
        return _ACCURATE_TOKENISER_STATE


class ContextCompactor:
    """
    Compacts conversation context to fit within token limits.
    
    Example:
        compactor = ContextCompactor(max_tokens=8000)
        
        # Check if compaction needed
        if compactor.needs_compaction(messages):
            result = compactor.compact(messages)
            messages = result.messages
    """
    
    def __init__(
        self,
        max_tokens: int = 8000,
        target_tokens: Optional[int] = None,
        strategy: CompactionStrategy = CompactionStrategy.TRUNCATE,
        preserve_system: bool = True,
        preserve_recent: int = 5,
        config: Optional[CompactionConfig] = None,
        llm_summarize_fn: Optional[Callable[[str], Awaitable[str]]] = None,
        tool_pruner: Optional[ToolResultPrunerProtocol] = None,
        message_formatter: Optional[MessageFormatterProtocol] = None,
        summary_builder: Optional[SummaryBuilderProtocol] = None
    ):
        """
        Initialize the compactor.
        
        Args:
            max_tokens: Maximum tokens before compaction
            target_tokens: Target tokens after compaction
            strategy: Compaction strategy to use
            preserve_system: Keep system messages
            preserve_recent: Number of recent messages to preserve
            config: Optional CompactionConfig for advanced settings
            llm_summarize_fn: Async function to call LLM for summarization
            tool_pruner: Protocol implementation for tool result pruning
            message_formatter: Protocol implementation for message formatting
            summary_builder: Protocol implementation for summary building
        """
        # Use provided config or create default
        self.config = config or CompactionConfig(
            max_tokens=max_tokens,
            target_tokens=target_tokens or int(max_tokens * 0.75),
            preserve_system=preserve_system,
            preserve_recent=preserve_recent
        )
        
        # Set instance attributes from config to ensure consistency
        self.max_tokens = self.config.max_tokens
        self.target_tokens = self.config.target_tokens
        self.strategy = strategy
        self.preserve_system = self.config.preserve_system
        self.preserve_recent = self.config.preserve_recent
        self.llm_summarize_fn = llm_summarize_fn
        
        # Default the tool-result pruner when pruning is enabled and no custom
        # pruner was injected, so `tool_prune_before_summarise=True` actually
        # trims oversized tool outputs deterministically before summarization.
        self._default_tool_pruner = None
        if tool_pruner is None and (
            self.config.tool_prune_before_summarise
            or self.config.max_inline_images is not None
        ):
            from .pruner import DefaultToolResultPruner

            tool_pruner = self._default_tool_pruner = DefaultToolResultPruner(
                max_inline_images=self.config.max_inline_images,
            )
        self.tool_pruner = tool_pruner
        self.message_formatter = message_formatter
        # Default the structured summary builder when the config asks for the
        # phase-aware template but no builder was injected, so
        # `_build_structured_summary` renders SUMMARY_TEMPLATE instead of the
        # "Summary of N messages" stub. The builder is deterministic and
        # dependency-free, so this stays offline-safe and zero-overhead.
        if summary_builder is None and getattr(self.config, "structured_template", False):
            from .summary_builder import DefaultSummaryBuilder

            summary_builder = DefaultSummaryBuilder(
                llm_summarize_fn=self.llm_summarize_fn
            )
        self.summary_builder = summary_builder
        
        # Anti-thrashing state tracking
        self._last_savings_pct: float = 100.0  # Start high to allow first compaction
        self._low_savings_streak: int = 0
        # Token count at the moment the streak reached its cap. The guard is
        # released once the conversation grows materially past this, so a
        # compactor that once could not shrink the context is never disabled
        # for the rest of the session.
        self._low_savings_tokens: int = 0

        # Iterative summary state
        self._previous_summary: Optional[str] = None
        self._previous_summary_global_idx: int = 0
        
        # Reset state tracking for each compact() call
        self._used_previous_summary: bool = False

        # Proactive precompute & prompt-cache awareness state
        self._precompute_lock = threading.Lock()
        self._precomputed: Optional[_PrecomputedSummary] = None
        self._in_flight_key: Optional[str] = None
        self._in_flight_task: Optional[asyncio.Task] = None
        self._in_flight_loop: Optional[asyncio.AbstractEventLoop] = None
        self._in_flight_thread: Optional[threading.Thread] = None
        self._in_flight_cancel: Optional[threading.Event] = None
        self._settling_tasks: List[asyncio.Task] = []
        self._settling_threads: List[threading.Thread] = []
        self._precompute_failures: int = 0
        self._cache_established_at: Optional[float] = None

    def __deepcopy__(self, memo: Dict[int, Any]) -> "ContextCompactor":
        """Copy configuration and summary state with fresh locks and no inherited background work."""
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        clone.config = copy.deepcopy(self.config, memo)
        clone.max_tokens = self.max_tokens
        clone.target_tokens = self.target_tokens
        clone.strategy = self.strategy
        clone.preserve_system = self.preserve_system
        clone.preserve_recent = self.preserve_recent
        clone.llm_summarize_fn = self.llm_summarize_fn
        clone._default_tool_pruner = copy.deepcopy(self._default_tool_pruner, memo)
        if self.tool_pruner is self._default_tool_pruner:
            clone.tool_pruner = clone._default_tool_pruner
        else:
            clone.tool_pruner = copy.deepcopy(self.tool_pruner, memo)
        clone.message_formatter = copy.deepcopy(self.message_formatter, memo)
        clone.summary_builder = copy.deepcopy(self.summary_builder, memo)
        clone._last_savings_pct = self._last_savings_pct
        clone._low_savings_streak = self._low_savings_streak
        clone._low_savings_tokens = self._low_savings_tokens
        clone._previous_summary = self._previous_summary
        clone._previous_summary_global_idx = self._previous_summary_global_idx
        clone._used_previous_summary = False
        clone._precompute_lock = threading.Lock()
        clone._precomputed = None
        clone._in_flight_key = None
        clone._in_flight_task = None
        clone._in_flight_loop = None
        clone._in_flight_thread = None
        clone._in_flight_cancel = None
        clone._settling_tasks = []
        clone._settling_threads = []
        clone._precompute_failures = 0
        clone._cache_established_at = None
        return clone
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.

        Uses an accurate tokeniser (tiktoken) when it is available **offline**;
        otherwise falls back to a fast character heuristic.

        tiktoken downloads its BPE vocabulary from the network on first use, and
        that download can block indefinitely on network-isolated hosts (e.g. CI).
        To keep token counting fast and offline-safe, the accurate path is probed
        exactly once in a short-lived worker thread: if the tokeniser is already
        available locally it is used, otherwise we permanently fall back to the
        heuristic without ever blocking the hot path.
        """
        if not text:
            return 0
        if _accurate_tokeniser_available():
            try:
                from ..context.tokens import estimate_tokens_accurate
                return estimate_tokens_accurate(
                    text, getattr(self.config, "model", None) or "gpt-4"
                )
            except Exception:
                logger.debug(
                    "Accurate token count failed for %d chars; using heuristic",
                    len(text), exc_info=True,
                )
        from ..context.tokens import estimate_tokens_heuristic
        return estimate_tokens_heuristic(text)

    def count_message_tokens(self, message: Dict[str, Any]) -> int:
        """Count tokens in a message, including tool_calls payloads."""
        total = 0
        content = message.get("content", "")
        if isinstance(content, str):
            total += self.estimate_tokens(content)
        elif isinstance(content, list):
            from ..context.tokens import _INLINE_IMAGE_TOKEN_ESTIMATE, _INLINE_IMAGE_TYPES

            for part in content:
                if isinstance(part, dict) and part.get("type") in _INLINE_IMAGE_TYPES:
                    total += _INLINE_IMAGE_TOKEN_ESTIMATE
                elif isinstance(part, dict):
                    total += self.estimate_tokens(str(part.get("text", "")))
                else:
                    total += self.estimate_tokens(str(part))

        # Count tool_calls (function name + arguments) which are otherwise ignored
        for tool_call in (message.get("tool_calls") or []):
            if isinstance(tool_call, dict):
                func = tool_call.get("function", {})
                total += self.estimate_tokens(str(func))

        return total
    
    def count_total_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count total tokens in messages."""
        return sum(self.count_message_tokens(m) for m in messages)
    
    def note_cache_activity(self, *, now: Optional[float] = None) -> None:
        """Record that the provider prompt cache for the current prefix is active."""
        self._cache_established_at = time.monotonic() if now is None else float(now)

    def clear_cache_activity(self) -> None:
        """Clear prompt-cache tracking after a prefix-rewriting pass."""
        self._cache_established_at = None

    def remaining_cache_lifetime(
        self,
        *,
        cache_remaining_seconds: Optional[float] = None,
        now: Optional[float] = None,
    ) -> Optional[float]:
        """Return estimated remaining prompt-cache lifetime in seconds, or None if unknown."""
        if cache_remaining_seconds is not None:
            return max(0.0, float(cache_remaining_seconds))
        if self._cache_established_at is None or self.config.prompt_cache_ttl_seconds <= 0.0:
            return None
        current = time.monotonic() if now is None else float(now)
        elapsed = max(0.0, current - self._cache_established_at)
        return max(0.0, self.config.prompt_cache_ttl_seconds - elapsed)

    def is_prompt_cache_fresh(
        self,
        *,
        cache_remaining_seconds: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Return True when a tracked prompt cache still has > cache_margin_seconds left."""
        remaining = self.remaining_cache_lifetime(
            cache_remaining_seconds=cache_remaining_seconds, now=now
        )
        return remaining is not None and remaining > self.config.cache_margin_seconds

    def lead_threshold_tokens(self) -> int:
        """Token threshold below max_tokens where background precomputation begins."""
        return int(self.max_tokens * (1.0 - self.config.precompute_lead_pct))

    @staticmethod
    def _hash_text(text: Optional[str]) -> str:
        if not text:
            return ""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _compute_prefix_key(other_prefix: List[Dict[str, Any]]) -> str:
        """Stable content hash covering all fields of the older non-system prefix."""
        payload = json.dumps(other_prefix, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _strategy_value(self) -> str:
        return self.strategy.value if isinstance(self.strategy, CompactionStrategy) else str(self.strategy)

    def _is_summarizing_strategy(self) -> bool:
        return self._strategy_value() in (
            CompactionStrategy.SUMMARIZE.value,
            CompactionStrategy.LLM_SUMMARIZE.value,
        )

    def _split_for_summary(
        self,
        messages: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, List[Dict[str, Any]], bool]:
        """Partition messages into system, other, snapped cut, slice to summarize, and iterative flag."""
        system_msgs, other_msgs = self._split_preserved_system(messages)
        keep = max(self.preserve_recent, 1)
        if len(other_msgs) > keep:
            cut = self._snap_to_pair_boundary(other_msgs, len(other_msgs) - keep)
        else:
            cut = 0

        if self._strategy_value() == CompactionStrategy.LLM_SUMMARIZE.value:
            total_original_messages = len(messages)
            if (
                self.config.enable_iterative_summary
                and self._previous_summary
                and total_original_messages > self._previous_summary_global_idx
            ):
                messages_since_summary = total_original_messages - self._previous_summary_global_idx
                new_older_messages = max(0, messages_since_summary - keep)
                to_summarize = (
                    other_msgs[-messages_since_summary:cut] if new_older_messages > 0 else []
                )
                return system_msgs, other_msgs, cut, to_summarize, True

        return system_msgs, other_msgs, cut, other_msgs[:cut], False

    def _build_naive_summary_message(
        self, older: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """Build the deterministic summary message for SUMMARIZE."""
        if not older:
            return None
        summary_parts = []
        for msg in older:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                summary_parts.append(f"{role}: {content[:100]}...")
        if not summary_parts:
            return None
        summary = "[Previous conversation summary]\n" + "\n".join(summary_parts[:5])
        return {"role": "system", "content": summary}

    def _build_llm_sync_summary_unit(
        self,
        to_summarize: List[Dict[str, Any]],
        focus_topic: str,
        used_previous_summary: bool,
        previous_summary: Optional[str],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        """Build the summary message for sync LLM_SUMMARIZE (no async LLM callable)."""
        if not (to_summarize or previous_summary):
            return None, None, False
        summary_parts = []
        if used_previous_summary and previous_summary:
            summary_parts.append(f"[Previous Summary]: {previous_summary}")
            summary_parts.append("[New Activity]:")
        for msg in to_summarize:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                if focus_topic and focus_topic.lower() in content.lower():
                    summary_parts.append(f"[{role}] *FOCUS*: {content[:200]}...")
                else:
                    summary_parts.append(f"[{role}]: {content[:150]}...")
        if not summary_parts:
            return None, None, False
        focus_hint = f"\nFocus on: {focus_topic}" if focus_topic else ""
        if used_previous_summary:
            summary = (
                f"[Iterative conversation summary - update with new activity{focus_hint}]\n"
                + "\n".join(summary_parts[:15])
            )
        else:
            summary = (
                f"[Compacted conversation history - summarize key points{focus_hint}]\n"
                + "\n".join(summary_parts[:10])
            )
        if hasattr(self.config, "compaction_prefix") and self.config.compaction_prefix:
            summary = f"{self.config.compaction_prefix}\n\n{summary}"
        summary_msg = {
            "role": "system",
            "content": summary,
            "_compacted": True,
            "_original_count": len(to_summarize),
            "_iterative": used_previous_summary,
            "_focus_topic": focus_topic,
        }
        return summary_msg, summary, True

    async def _build_llm_async_summary_unit(
        self,
        older: List[Dict[str, Any]],
        focus_topic: str,
        used_previous_summary: bool,
        previous_summary: Optional[str],
        *,
        raise_on_error: bool = False,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        """Build the summary message via async LLM call (reused by compact_async and precompute)."""
        if not older:
            return None, None, False
        if self.llm_summarize_fn:
            try:
                if self.message_formatter:
                    history_text = self.message_formatter.format_for_summary(older)
                else:
                    from ..context.tokens import _INLINE_IMAGE_TYPES

                    summary_messages = []
                    for message in older:
                        content = message.get("content")
                        if isinstance(content, list):
                            content = [
                                {"type": "text", "text": "[inline image]"}
                                if isinstance(part, dict) and part.get("type") in _INLINE_IMAGE_TYPES
                                else part
                                for part in content
                            ]
                            message = {**message, "content": content}
                        summary_messages.append(message)
                    history_text = str(summary_messages)

                focus_hint = f" Focus especially on: {focus_topic}." if focus_topic else ""
                iterative_hint = ""
                if used_previous_summary and previous_summary:
                    iterative_hint = (
                        f"\n\n[Previous Summary]: {previous_summary}\n[New Activity to Add]:"
                    )

                prompt = (
                    "Summarise the following conversation history. Preserve verbatim: "
                    "all file paths, IDs, hashes, URLs, task references, error messages, "
                    "tool outputs, and the user's requests. Be concise but complete. "
                    f"Focus on facts and actions taken, not general conversation.{focus_hint}"
                    f"{iterative_hint}\n\n{history_text}"
                )

                summary = await self.llm_summarize_fn(prompt)
                summary_content = (
                    f"[Iterative conversation summary]\n{summary}"
                    if used_previous_summary
                    else f"[Previous conversation summary]\n{summary}"
                )
                summary_msg = {
                    "role": "system",
                    "content": summary_content,
                    "_compacted": True,
                    "_original_count": len(older),
                    "_llm_generated": True,
                    "_iterative": used_previous_summary,
                    "_focus_topic": focus_topic,
                }
                return summary_msg, summary, True
            except Exception as e:
                if raise_on_error:
                    raise
                logger.warning(f"LLM summarization failed, falling back to naive: {e}")
                summary_parts = []
                for msg in older:
                    role = msg.get("role", "unknown")
                    content = str(msg.get("content", ""))
                    if content:
                        summary_parts.append(f"[{role}]: {content[:150]}...")
                if summary_parts:
                    summary = (
                        "[Compacted conversation history - LLM summarization failed]\n"
                        + "\n".join(summary_parts[:10])
                    )
                    return {
                        "role": "system",
                        "content": summary,
                        "_compacted": True,
                        "_original_count": len(older),
                        "_fallback": True,
                    }, None, False
                return None, None, False

        summary_parts = []
        for msg in older:
            role = msg.get("role", "unknown")
            content = str(msg.get("content", ""))
            if content:
                summary_parts.append(f"[{role}]: {content[:150]}...")
        if summary_parts:
            summary = (
                "[Compacted conversation history - no LLM function]\n"
                + "\n".join(summary_parts[:10])
            )
            return {
                "role": "system",
                "content": summary,
                "_compacted": True,
                "_original_count": len(older),
                "_fallback": True,
            }, None, False
        return None, None, False

    def has_ready_precomputed(
        self,
        messages: List[Dict[str, Any]],
        *,
        focus_topic: str = "",
        proactive: bool = False,
    ) -> bool:
        """Return True when a completed precomputed summary matches ``messages``."""
        with self._precompute_lock:
            entry = self._precomputed
        if entry is None:
            return False
        processed_messages, _ = self._prepare_tool_results(messages)
        return (
            self._match_precomputed_entry(
                entry, processed_messages, focus_topic, proactive=proactive
            )
            is not None
        )

    def _match_precomputed_entry(
        self,
        entry: _PrecomputedSummary,
        messages: List[Dict[str, Any]],
        focus_topic: str,
        *,
        proactive: bool = False,
    ) -> Optional[Tuple[List[Dict[str, Any]], int]]:
        """Validate ``entry`` against ``messages`` and return ``(compacted, kept_recent)`` or None."""
        if (
            entry.strategy != self._strategy_value()
            or entry.focus_topic != focus_topic
            or entry.prev_summary_idx != self._previous_summary_global_idx
            or entry.prev_summary_hash != self._hash_text(self._previous_summary)
        ):
            return None

        system_msgs, other_msgs = self._split_preserved_system(messages)
        if entry.cut <= 0 or entry.cut >= len(other_msgs):
            return None
        if self._compute_prefix_key(other_msgs[:entry.cut]) != entry.prefix_key:
            return None
        if self._snap_to_pair_boundary(other_msgs, entry.cut) != entry.cut:
            return None

        recent = other_msgs[entry.cut:]
        compacted = list(system_msgs)
        if entry.summary_msg is not None:
            compacted.append(dict(entry.summary_msg))
        compacted.extend(recent)

        # For proactive swaps (when messages already fit) and prefix matches
        # (new turns arrived after precompute), require that swapping the
        # precomputed prefix strictly reduces tokens and fits within max_tokens.
        keep = max(self.preserve_recent, 1)
        current_cut = (
            self._snap_to_pair_boundary(other_msgs, len(other_msgs) - keep)
            if len(other_msgs) > keep
            else 0
        )
        if proactive or entry.cut != current_cut:
            original_tokens = self.count_total_tokens(messages)
            compacted_tokens = self.count_total_tokens(compacted)
            if compacted_tokens > self.max_tokens or compacted_tokens >= original_tokens:
                return None

        return compacted, len(recent)

    def _try_consume_precomputed(
        self,
        messages: List[Dict[str, Any]],
        focus_topic: str,
        *,
        proactive: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        """Swap in a ready precomputed summary if valid; never blocks."""
        with self._precompute_lock:
            entry = self._precomputed
        if entry is None:
            return None
        matched = self._match_precomputed_entry(
            entry, messages, focus_topic, proactive=proactive
        )
        if matched is None:
            with self._precompute_lock:
                if self._precomputed is entry:
                    self._precomputed = None
            return None

        compacted, kept_recent = matched
        with self._precompute_lock:
            if self._precomputed is entry:
                self._precomputed = None
            self._precompute_failures = 0

        self._used_previous_summary = entry.used_previous_summary
        if entry.summary_written:
            self._previous_summary = entry.raw_summary
            self._previous_summary_global_idx = len(compacted) - kept_recent
        return compacted

    def should_precompute(
        self,
        messages: List[Dict[str, Any]],
        *,
        focus_topic: str = "",
        cache_remaining_seconds: Optional[float] = None,
        now: Optional[float] = None,
    ) -> bool:
        """Return True if a background precompute should be started for ``messages``."""
        if not self.config.proactive_precompute or self.config.precompute_lead_pct <= 0.0:
            return False
        if not self._is_summarizing_strategy():
            return False
        if self.config.max_precompute_failures == 0:
            return False
        with self._precompute_lock:
            if self._precompute_failures >= self.config.max_precompute_failures:
                return False
            if self._in_flight_key is not None:
                return False

        total_tokens = self.count_total_tokens(messages)
        if total_tokens < self.lead_threshold_tokens():
            return False
        if self._should_skip_low_savings(total_tokens):
            return False
        if self.has_ready_precomputed(messages, focus_topic=focus_topic):
            return False

        _, _, cut, to_summarize, _ = self._split_for_summary(messages)
        if cut <= 0 or (not to_summarize and not self._previous_summary):
            return False
        # Cache lifetime is intentionally not used to block background precompute
        # inside the lead zone: precomputing reads a snapshot without rewriting
        # the prompt prefix, so the live prompt cache stays warm while the
        # summary builds off the critical path.
        _ = (cache_remaining_seconds, now)
        return True

    def precompute(
        self,
        messages: List[Dict[str, Any]],
        *,
        focus_topic: str = "",
        cancel_token: Any = None,
        cache_remaining_seconds: Optional[float] = None,
        now: Optional[float] = None,
        force: bool = False,
    ) -> bool:
        """Schedule a background summary build off the critical path.

        Returns True when a new background precompute was launched, False when
        skipped (not in lead zone, already ready/in-flight, failure cap reached,
        unsupported strategy, or cancelled). Never blocks the caller.
        """
        if _token_is_cancelled(cancel_token):
            return False
        if not force and not self.should_precompute(
            messages,
            focus_topic=focus_topic,
            cache_remaining_seconds=cache_remaining_seconds,
            now=now,
        ):
            return False
        if not self._is_summarizing_strategy() or self.config.max_precompute_failures == 0:
            return False

        processed_messages, _ = self._prepare_tool_results(messages)
        _, other_msgs, cut, to_summarize, used_previous = self._split_for_summary(
            processed_messages
        )
        if cut <= 0 or (not to_summarize and not self._previous_summary):
            return False

        prefix_key = self._compute_prefix_key(other_msgs[:cut])
        strategy_val = self._strategy_value()
        prev_idx = self._previous_summary_global_idx
        prev_summary = self._previous_summary
        prev_hash = self._hash_text(prev_summary)
        # Snapshot the older messages so caller mutations never race with the worker.
        older_snapshot = [dict(m) for m in to_summarize]
        cancel_event = threading.Event()

        with self._precompute_lock:
            if self._precompute_failures >= self.config.max_precompute_failures:
                return False
            if self._in_flight_key is not None:
                return False
            if (
                self._precomputed is not None
                and self._precomputed.prefix_key == prefix_key
                and self._precomputed.cut == cut
                and self._precomputed.strategy == strategy_val
                and self._precomputed.focus_topic == focus_topic
                and self._precomputed.prev_summary_idx == prev_idx
                and self._precomputed.prev_summary_hash == prev_hash
            ):
                return False
            self._in_flight_key = prefix_key
            self._in_flight_cancel = cancel_event

        def _is_cancelled() -> bool:
            return cancel_event.is_set() or _token_is_cancelled(cancel_token)

        def _store_or_drop(
            summary_msg: Optional[Dict[str, Any]],
            raw_summary: Optional[str],
            summary_written: bool,
        ) -> None:
            if _is_cancelled():
                return
            entry = _PrecomputedSummary(
                prefix_key=prefix_key,
                cut=cut,
                strategy=strategy_val,
                focus_topic=focus_topic,
                prev_summary_idx=prev_idx,
                prev_summary_hash=prev_hash,
                summary_msg=summary_msg,
                raw_summary=raw_summary,
                used_previous_summary=used_previous,
                summary_written=summary_written,
                created_at=time.monotonic(),
            )
            with self._precompute_lock:
                if self._in_flight_cancel is cancel_event and not _is_cancelled():
                    self._precomputed = entry
                    self._precompute_failures = 0

        def _record_failure(exc: Exception) -> None:
            logger.debug("Background compaction precompute failed: %s", exc, exc_info=True)
            with self._precompute_lock:
                if self._in_flight_cancel is cancel_event:
                    self._precompute_failures += 1

        def _cleanup() -> None:
            with self._precompute_lock:
                if self._in_flight_cancel is cancel_event:
                    self._in_flight_key = None
                    self._in_flight_task = None
                    self._in_flight_loop = None
                    self._in_flight_thread = None
                    self._in_flight_cancel = None
                self._settling_tasks = [t for t in self._settling_tasks if not t.done()]
                self._settling_threads = [
                    th for th in self._settling_threads
                    if th.is_alive() and th is not threading.current_thread()
                ]

        def _run_sync_unit() -> Tuple[Optional[Dict[str, Any]], Optional[str], bool]:
            if strategy_val == CompactionStrategy.SUMMARIZE.value:
                return self._build_naive_summary_message(older_snapshot), None, False
            return self._build_llm_sync_summary_unit(
                older_snapshot, focus_topic, used_previous, prev_summary
            )

        async def _await_cancellable(coro: Awaitable[Any]) -> Any:
            inner = asyncio.create_task(coro)
            watcher = None
            if cancel_token is not None:
                async def _watch() -> None:
                    while not inner.done():
                        if _is_cancelled():
                            inner.cancel()
                            return
                        await asyncio.sleep(0.02)

                watcher = asyncio.create_task(_watch())
            try:
                return await inner
            finally:
                if watcher is not None and not watcher.done():
                    watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watcher

        async def _async_worker() -> None:
            try:
                if _is_cancelled():
                    return
                with self._precompute_lock:
                    if self._in_flight_cancel is cancel_event:
                        self._in_flight_loop = asyncio.get_running_loop()
                        self._in_flight_task = asyncio.current_task()
                if (
                    strategy_val == CompactionStrategy.LLM_SUMMARIZE.value
                    and self.llm_summarize_fn is not None
                ):
                    summary_msg, raw_summary, summary_written = await _await_cancellable(
                        self._build_llm_async_summary_unit(
                            older_snapshot,
                            focus_topic,
                            used_previous,
                            prev_summary,
                            raise_on_error=True,
                        )
                    )
                else:
                    summary_msg, raw_summary, summary_written = await asyncio.to_thread(
                        _run_sync_unit
                    )
                _store_or_drop(summary_msg, raw_summary, summary_written)
            except asyncio.CancelledError:
                logger.debug("Background compaction precompute cancelled")
            except Exception as exc:
                if not _is_cancelled():
                    _record_failure(exc)
            finally:
                _cleanup()

        def _thread_worker() -> None:
            try:
                if _is_cancelled():
                    return
                if (
                    strategy_val == CompactionStrategy.LLM_SUMMARIZE.value
                    and self.llm_summarize_fn is not None
                ):
                    asyncio.run(_async_worker())
                    return
                summary_msg, raw_summary, summary_written = _run_sync_unit()
                _store_or_drop(summary_msg, raw_summary, summary_written)
            except Exception as exc:
                if not _is_cancelled():
                    _record_failure(exc)
            finally:
                _cleanup()

        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None:
            task = running_loop.create_task(_async_worker())
            with self._precompute_lock:
                if self._in_flight_cancel is cancel_event:
                    self._in_flight_loop = running_loop
                    self._in_flight_task = task
            return True

        ctx = contextvars.copy_context()
        thread = threading.Thread(
            target=ctx.run,
            args=(_thread_worker,),
            name="praisonai-compaction-precompute",
            daemon=True,
        )
        with self._precompute_lock:
            if self._in_flight_cancel is cancel_event:
                self._in_flight_thread = thread
        thread.start()
        return True

    def cancel_precompute(self) -> bool:
        """Cancel any in-flight background precompute cleanly."""
        with self._precompute_lock:
            had_work = self._in_flight_key is not None or self._in_flight_cancel is not None
            cancel_event = self._in_flight_cancel
            task = self._in_flight_task
            loop = self._in_flight_loop
            thread = self._in_flight_thread
            if cancel_event is not None:
                cancel_event.set()
            if task is not None and not task.done():
                self._settling_tasks.append(task)
            if thread is not None and thread.is_alive():
                self._settling_threads.append(thread)
            self._in_flight_key = None
            self._in_flight_task = None
            self._in_flight_loop = None
            self._in_flight_thread = None
            self._in_flight_cancel = None
        if task is not None and not task.done():
            try:
                if loop is not None and not loop.is_closed():
                    loop.call_soon_threadsafe(task.cancel)
                else:
                    task.cancel()
            except RuntimeError:
                logger.debug("Precompute loop already closed during cancel", exc_info=True)
        return had_work

    def wait_for_precompute(self, timeout: Optional[float] = None) -> bool:
        """Wait for any in-flight or cancelling thread precompute to settle."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._precompute_lock:
            threads = list(self._settling_threads)
            if self._in_flight_thread is not None and self._in_flight_thread not in threads:
                threads.append(self._in_flight_thread)
        for thread in threads:
            if thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                thread.join(remaining)
                if thread.is_alive():
                    return False
        with self._precompute_lock:
            self._settling_threads = [th for th in self._settling_threads if th.is_alive()]
            return self._in_flight_key is None and not self._settling_threads

    async def wait_for_precompute_async(self, timeout: Optional[float] = None) -> bool:
        """Await any in-flight or cancelling precompute task or thread to settle."""
        deadline = None if timeout is None else time.monotonic() + timeout
        current_loop = asyncio.get_running_loop()
        with self._precompute_lock:
            tasks = list(self._settling_tasks)
            if self._in_flight_task is not None and self._in_flight_task not in tasks:
                tasks.append(self._in_flight_task)
            threads = list(self._settling_threads)
            if self._in_flight_thread is not None and self._in_flight_thread not in threads:
                threads.append(self._in_flight_thread)

        # Wait on thread-backed workers via thread.join so we never try to await
        # an asyncio.Task owned by a worker thread's private event loop.
        for thread in threads:
            if thread.is_alive():
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                await asyncio.to_thread(thread.join, remaining)
                if thread.is_alive():
                    return False

        for task in tasks:
            if task.done():
                continue
            try:
                if task.get_loop() is not current_loop:
                    continue
            except Exception:
                logger.debug("Could not inspect precompute task loop", exc_info=True)
                continue
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=remaining)
            except asyncio.TimeoutError:
                return False
            except asyncio.CancelledError:
                # A cancelled background task has settled once shield returns CancelledError
                if not task.done():
                    return False

        with self._precompute_lock:
            self._settling_tasks = [t for t in self._settling_tasks if not t.done()]
            self._settling_threads = [th for th in self._settling_threads if th.is_alive()]
        return True

    def needs_compaction(
        self,
        messages: List[Dict[str, Any]],
        *,
        cache_remaining_seconds: Optional[float] = None,
        hard_ceiling: Optional[int] = None,
        now: Optional[float] = None,
    ) -> bool:
        """
        Check if messages need compaction with anti-thrashing and cache-aware protection.
        
        Returns False if:
        - Token count is below threshold and no older inline images exceed max_inline_images
        - We've had too many consecutive low-savings attempts (except deterministic image cleanup)
        - A fresh prompt cache is active and tokens are still below ``hard_ceiling``
        """
        if self._has_offloadable_images(messages):
            return True

        total_tokens = self.count_total_tokens(messages)
        if self._should_skip_low_savings(total_tokens):
            return False

        cache_fresh = self.is_prompt_cache_fresh(
            cache_remaining_seconds=cache_remaining_seconds, now=now
        )
        if hard_ceiling is not None and total_tokens >= hard_ceiling:
            return True

        if total_tokens > self.max_tokens:
            if cache_fresh and hard_ceiling is not None and total_tokens < hard_ceiling:
                return False
            return True

        # Cache-aware proactive trigger: inside the lead zone, if a tracked
        # prompt cache is expiring and a precomputed summary is ready, swap it
        # in now at the cache boundary rather than invalidating a fresh cache.
        if (
            self.config.proactive_precompute
            and self.config.precompute_lead_pct > 0.0
            and total_tokens >= self.lead_threshold_tokens()
        ):
            remaining = self.remaining_cache_lifetime(
                cache_remaining_seconds=cache_remaining_seconds, now=now
            )
            if (
                remaining is not None
                and not cache_fresh
                and self.has_ready_precomputed(messages, proactive=True)
            ):
                return True

        return False

    #: Growth factor that releases the anti-thrashing guard. A conversation
    #: 25% larger than the one we gave up on is materially different input,
    #: so the earlier "not worth compacting" verdict is re-tested.
    _LOW_SAVINGS_RETRY_GROWTH = 1.25

    def _should_skip_low_savings(self, original_tokens: int) -> bool:
        """Whether the anti-thrashing guard should skip this pass.

        The guard stops a compactor that cannot shrink a conversation from
        burning a summarisation call every turn. It must not be permanent:
        ``_low_savings_streak`` is only cleared *after* a compaction actually
        runs, so a compactor that trips the cap would otherwise skip forever
        and let the context grow without bound -- the precise opposite of what
        the guard is for.

        Growth past the size we gave up on is new evidence, so the verdict is
        retried and the streak reset.
        """
        if self._low_savings_streak < self.config.max_consecutive_low_savings:
            return False
        if self._low_savings_tokens and original_tokens >= (
            self._low_savings_tokens * self._LOW_SAVINGS_RETRY_GROWTH
        ):
            self._low_savings_streak = 0
            self._low_savings_tokens = 0
            return False
        return True

    def _record_savings_outcome(
        self, savings_pct: float, original_tokens: int, *, reached_budget: bool = False
    ) -> None:
        """Update anti-thrashing state after a completed compaction pass."""
        self._last_savings_pct = savings_pct
        if reached_budget or savings_pct >= self.config.min_savings_pct:
            self._low_savings_streak = 0
            self._low_savings_tokens = 0
            return
        self._low_savings_streak += 1
        if self._low_savings_streak >= self.config.max_consecutive_low_savings:
            # Remember the size we gave up at, so growth can release the guard.
            self._low_savings_tokens = original_tokens
    
    def _apply_strategy(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run the configured strategy, for every strategy but LLM_SUMMARIZE."""
        if self.strategy == CompactionStrategy.SLIDING:
            return self._sliding_window(messages)
        if self.strategy == CompactionStrategy.SUMMARIZE:
            return self._summarize(messages)
        if self.strategy == CompactionStrategy.SMART:
            return self._smart_compact(messages)
        if self.strategy == CompactionStrategy.PRUNE:
            return self._prune(messages)
        return self._truncate(messages)

    def _finish(
        self,
        messages: List[Dict[str, Any]],
        compacted: List[Dict[str, Any]],
        original_tokens: int,
        tool_results_pruned: int,
        *,
        used_precomputed: bool = False,
    ) -> tuple[List[Dict[str, Any]], CompactionResult]:
        """Build the result of a compaction and record what it saved."""
        compacted_tokens = self.count_total_tokens(compacted)
        
        result = CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(messages) - len(compacted),
            messages_kept=len(compacted),
            strategy_used=self.strategy,
            tool_results_pruned=tool_results_pruned,
            previous_summary_reused=getattr(self, '_used_previous_summary', False),
            used_precomputed=used_precomputed,
            summary=self._extract_summary_text(compacted),
        )
        result.calculate_savings_pct()
        
        # Update anti-thrashing tracking based on actual results
        self._record_savings_outcome(result.savings_pct, original_tokens)
        if result.was_compacted:
            self.clear_cache_activity()
            # Release the background precompute failure cap once a non-degraded
            # foreground summary succeeds so recovery is not permanent backoff.
            is_degraded_fallback = any(
                isinstance(m, dict) and m.get("_fallback") for m in compacted
            )
            if not is_degraded_fallback and (
                used_precomputed or result.summary
            ):
                with self._precompute_lock:
                    self._precompute_failures = 0
        
        return compacted, result

    def compact(
        self,
        messages: List[Dict[str, Any]],
        focus_topic: str = "",
        *,
        proactive: bool = False,
    ) -> tuple[List[Dict[str, Any]], CompactionResult]:
        """
        Compact messages to fit within token limit (synchronous version).
        
        For LLM_SUMMARIZE strategy, falls back to naive summarization if no LLM function provided.
        Use compact_async for proper LLM integration.
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
            proactive: Allow swapping a ready precomputed summary inside the lead zone
            
        Returns:
            Tuple of (compacted messages, result)
        """
        # Reset state for this compaction call
        self._used_previous_summary = False
        
        original_tokens = self.count_total_tokens(messages)

        early_msgs, early_result, processed_messages, tool_results_pruned = (
            self._preflight_compact(
                messages, original_tokens, focus_topic, proactive=proactive
            )
        )
        if early_result is not None:
            return early_msgs, early_result
        used_precomputed = False
        precomputed_msgs = self._try_consume_precomputed(
            processed_messages, focus_topic, proactive=proactive
        )
        if precomputed_msgs is not None:
            compacted = precomputed_msgs
            used_precomputed = True
        else:
            self.cancel_precompute()
            if self.strategy == CompactionStrategy.LLM_SUMMARIZE:
                if self.llm_summarize_fn:
                    # Route through the canonical sync-to-async bridge so the
                    # user-configured LLM summariser runs identically whether or not
                    # a loop is already running (e.g. an agent hosted in FastAPI,
                    # aiohttp, Jupyter or a bot handler). The naive fallback is kept
                    # only for genuine failures, and is now logged so a silent
                    # degradation in context quality is visible.
                    #
                    # Keep the bridge's bounded default timeout rather than
                    # ``timeout=None`` so a summariser that never completes (a hung
                    # network call that ignores cancellation) falls back to the
                    # naive summary below instead of pinning the caller's thread
                    # indefinitely. ``TimeoutError`` is caught by the ``except`` here.
                    from ..utils.async_bridge import run_coroutine_from_any_context
                    try:
                        compacted = run_coroutine_from_any_context(
                            self._llm_summarize_async(processed_messages, focus_topic),
                        )
                    except Exception:
                        logger.warning(
                            "LLM summarisation failed; using naive summary",
                            exc_info=True,
                        )
                        compacted = self._summarize(processed_messages)
                else:
                    compacted = self._llm_summarize(processed_messages, focus_topic)
            else:
                compacted = self._apply_strategy(processed_messages)

        return self._finish(
            messages,
            compacted,
            original_tokens,
            tool_results_pruned,
            used_precomputed=used_precomputed,
        )

    async def compact_async(
        self,
        messages: List[Dict[str, Any]],
        focus_topic: str = "",
        *,
        proactive: bool = False,
    ) -> tuple[List[Dict[str, Any]], CompactionResult]:
        """
        Compact messages to fit within token limit (asynchronous version).
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
            proactive: Allow swapping a ready precomputed summary inside the lead zone
            
        Returns:
            Tuple of (compacted messages, result)
        """
        # Reset state for this compaction call
        self._used_previous_summary = False
        
        original_tokens = self.count_total_tokens(messages)

        early_msgs, early_result, processed_messages, tool_results_pruned = (
            self._preflight_compact(
                messages, original_tokens, focus_topic, proactive=proactive
            )
        )
        if early_result is not None:
            return early_msgs, early_result
        used_precomputed = False
        precomputed_msgs = self._try_consume_precomputed(
            processed_messages, focus_topic, proactive=proactive
        )
        if precomputed_msgs is not None:
            compacted = precomputed_msgs
            used_precomputed = True
        else:
            self.cancel_precompute()
            if self.strategy == CompactionStrategy.LLM_SUMMARIZE:
                compacted = await self._llm_summarize_async(processed_messages, focus_topic)
            else:
                compacted = self._apply_strategy(processed_messages)

        return self._finish(
            messages,
            compacted,
            original_tokens,
            tool_results_pruned,
            used_precomputed=used_precomputed,
        )

    def _extract_summary_text(self, compacted: List[Dict[str, Any]]) -> str:
        """Surface the summary text produced by summarizing strategies.

        ``CompactionResult.summary`` was historically left at ``""``, so the
        distilled summary was only reachable as an in-list system message and
        never propagated to hooks or the durable session checkpoint. This
        returns the summary the strategy just injected (LLM or naive), so
        callers/persisters (e.g. ``_persist_compaction_checkpoint``) can make
        it durable. Returns ``""`` for non-summarizing strategies.

        Only summaries produced by the *current* pass are surfaced: we read the
        message the strategy just injected into ``compacted``. We deliberately
        do NOT fall back to the instance-level ``_previous_summary``, because a
        reused compactor would then leak a stale LLM summary into a later
        TRUNCATE/SLIDING/PRUNE pass and persist an outdated checkpoint that
        drops intervening turns on resume (Issue #3062 review).
        """
        # Summarizing strategies tag their injected message with ``_compacted``.
        for msg in reversed(compacted):
            if msg.get("_compacted") and isinstance(msg.get("content"), str):
                return msg["content"]
        # Naive ``_summarize`` injects an untagged system summary line.
        for msg in reversed(compacted):
            content = msg.get("content")
            if (
                msg.get("role") == "system"
                and isinstance(content, str)
                and content.startswith("[Previous conversation summary]")
            ):
                return content
        return ""

    def _default_prune_result(
        self,
        messages: List[Dict[str, Any]],
        tool_results_pruned: int,
        original_tokens: int,
        focus_topic: str,
    ) -> Optional[CompactionResult]:
        """Short-circuit when built-in LLM summarization preprocessing fits the budget."""
        if (
            tool_results_pruned == 0
            or self.tool_pruner is not self._default_tool_pruner
            or focus_topic
            or self.message_formatter is not None
        ):
            return None

        compacted_tokens = self.count_total_tokens(messages)
        if compacted_tokens > min(self.max_tokens, self.target_tokens):
            return None

        result = CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=0,
            messages_kept=len(messages),
            strategy_used=CompactionStrategy.PRUNE,
            tool_results_pruned=tool_results_pruned,
        )
        result.calculate_savings_pct()
        self._record_savings_outcome(result.savings_pct, original_tokens, reached_budget=True)
        return result

    def _count_inline_images(self, messages: List[Dict[str, Any]]) -> int:
        from ..context.tokens import _INLINE_IMAGE_TYPES

        return sum(
            1
            for msg in messages
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
            if isinstance(part, dict) and part.get("type") in _INLINE_IMAGE_TYPES
        )

    def _older_segment(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[List[int], List[Dict[str, Any]], int]:
        indices = [index for index, message in enumerate(messages) if message.get("role") != "system"]
        other = [messages[index] for index in indices]
        cut = self._snap_to_pair_boundary(other, max(0, len(other) - self.preserve_recent))
        return indices, other, cut

    def _has_offloadable_images(self, messages: List[Dict[str, Any]]) -> bool:
        cap = self.config.max_inline_images
        if cap is None or self.tool_pruner is not self._default_tool_pruner:
            return False
        _, other, cut = self._older_segment(messages)
        older_images = self._count_inline_images(other[:cut])
        if older_images == 0:
            return False
        recent_images = self._count_inline_images(other[cut:])
        return (older_images + recent_images) > cap

    def _preflight_compact(
        self,
        messages: List[Dict[str, Any]],
        original_tokens: int,
        focus_topic: str,
        *,
        proactive: bool = False,
    ) -> Tuple[
        Optional[List[Dict[str, Any]]],
        Optional[CompactionResult],
        List[Dict[str, Any]],
        int,
    ]:
        has_image_overflow = self._has_offloadable_images(messages)
        tokens_fit = original_tokens <= self.max_tokens
        allow_proactive_swap = (
            proactive
            and tokens_fit
            and not has_image_overflow
            and original_tokens >= self.lead_threshold_tokens()
            and self.has_ready_precomputed(messages, focus_topic=focus_topic, proactive=True)
        )

        if tokens_fit and not has_image_overflow and not allow_proactive_swap:
            result = CompactionResult(
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                messages_removed=0,
                messages_kept=len(messages),
                strategy_used=self.strategy,
            )
            result.calculate_savings_pct()
            return messages, result, messages, 0

        skip_low_savings = not tokens_fit and self._should_skip_low_savings(original_tokens)
        if not has_image_overflow and skip_low_savings:
            result = CompactionResult(
                original_tokens=original_tokens,
                compacted_tokens=original_tokens,
                messages_removed=0,
                messages_kept=len(messages),
                strategy_used=self.strategy,
                was_skipped_due_to_low_savings=True,
            )
            result.calculate_savings_pct()
            return messages, result, messages, 0

        image_cleanup_only = (tokens_fit and not allow_proactive_swap) or skip_low_savings
        processed_messages, tool_results_pruned = self._prepare_tool_results(
            messages, prune_tool_text=not image_cleanup_only,
        )

        # If we entered solely to enforce max_inline_images (tokens already fit),
        # or if the low-savings guard is active for expensive strategies, return
        # the deterministically cleaned messages without dropping dialogue or
        # burning the anti-thrashing allowance.
        if image_cleanup_only:
            compacted_tokens = self.count_total_tokens(processed_messages)
            result = CompactionResult(
                original_tokens=original_tokens,
                compacted_tokens=compacted_tokens,
                messages_removed=0,
                messages_kept=len(processed_messages),
                strategy_used=CompactionStrategy.PRUNE if tool_results_pruned else self.strategy,
                tool_results_pruned=tool_results_pruned,
                was_skipped_due_to_low_savings=skip_low_savings,
            )
            result.calculate_savings_pct()
            if tool_results_pruned > 0 or result.was_compacted:
                self.clear_cache_activity()
            return processed_messages, result, processed_messages, tool_results_pruned

        prune_result = self._default_prune_result(
            processed_messages, tool_results_pruned, original_tokens, focus_topic
        )
        if prune_result is not None:
            if tool_results_pruned > 0 or prune_result.was_compacted:
                self.clear_cache_activity()
            return processed_messages, prune_result, processed_messages, tool_results_pruned

        return None, None, processed_messages, tool_results_pruned

    def _prepare_tool_results(self, messages, *, prune_tool_text=True):
        image_cap = self.config.max_inline_images
        prune_text = prune_tool_text and self.config.tool_prune_before_summarise
        if self.tool_pruner is None:
            return messages, 0
        if self.tool_pruner is not self._default_tool_pruner:
            return self._prune_tool_results(messages) if prune_text else (messages, 0)

        prune_text = prune_text and self.strategy == CompactionStrategy.LLM_SUMMARIZE
        if not prune_text and image_cap is None:
            return messages, 0

        # Only shorten older messages before preserve_recent; the recent
        # transcript and adjacent assistant tool-call messages remain intact.
        indices, other, cut = self._older_segment(messages)
        older = other[:cut]
        if image_cap is not None:
            from .pruner import DefaultToolResultPruner

            recent_images = self._count_inline_images(other[cut:])
            older_image_cap = max(0, image_cap - recent_images)
            pruner = DefaultToolResultPruner(
                head_ratio=self._default_tool_pruner.head_ratio,
                max_inline_images=older_image_cap,
            )
            text_budget = self.config.max_tool_result_size if prune_text else 0
            pruned, count = pruner.prune(older, text_budget)
        else:
            pruned, count = self._prune_tool_results(older)
        if count == 0:
            return messages, 0
        result = list(messages)
        for index, message in zip(indices, pruned):
            result[index] = message
        return result, count

    def _prune_tool_results(self, messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
        """
        Delegate tool result pruning to injected protocol implementation.
        
        If no tool pruner is provided, returns messages unchanged.
        This maintains backward compatibility while enforcing protocol-driven design.
        
        Returns:
            Tuple of (processed messages, number of tool results pruned)
        """
        if self.tool_pruner:
            return self.tool_pruner.prune(messages, self.config.max_tool_result_size)
        return messages, 0
    
    def _snap_to_pair_boundary(
        self,
        messages: List[Dict[str, Any]],
        cut_index: int,
    ) -> int:
        """Move ``cut_index`` so it never splits an assistant ``tool_calls``
        message from its matching ``tool`` result.

        ``messages[:cut_index]`` is the older segment that gets dropped or
        summarised; ``messages[cut_index:]`` is the recent segment that is
        kept verbatim. If the boundary would leave a ``tool`` result at the
        head of the kept segment whose originating assistant ``tool_calls``
        message sits in the older segment (or vice versa), strict providers
        reject the transcript with a 400. This snaps the boundary *outward*
        (to a lower index) so the whole pair is kept together on the recent
        side, which is the safe direction for the provider contract.

        Returns a boundary index in ``[0, len(messages)]``.
        """
        if cut_index <= 0 or cut_index >= len(messages):
            return max(0, min(cut_index, len(messages)))

        # Collect the tool_call ids produced by assistant messages that fall
        # in the older (dropped/summarised) segment. Any tool result in the
        # kept segment referencing one of these would be orphaned.
        def _call_ids(msg: Dict[str, Any]) -> set:
            ids = set()
            for tc in (msg.get("tool_calls") or []):
                if isinstance(tc, dict) and tc.get("id"):
                    ids.add(tc["id"])
            return ids

        # Walk the boundary outward while the first kept message is an orphaned
        # tool result, i.e. its tool_call_id was emitted before the cut.
        older_call_ids = set()
        for msg in messages[:cut_index]:
            older_call_ids |= _call_ids(msg)

        while cut_index > 0:
            head = messages[cut_index]
            head_response_id = head.get("tool_call_id")
            if head.get("role") == "tool" and head_response_id in older_call_ids:
                # Pull the boundary back to include the preceding message; keep
                # going until the emitting assistant tool_calls message is on
                # the kept side too.
                cut_index -= 1
                older_call_ids -= _call_ids(messages[cut_index])
            else:
                break

        return cut_index

    def shrink_to_fit(
        self, messages: List[Dict[str, Any]], target_tokens: int
    ) -> List[Dict[str, Any]]:
        """Shrink ``messages`` toward ``target_tokens`` after a provider overflow.

        Reactive counterpart to ``compact``: used once a provider has rejected
        a request as too long. It never drops the user message that opened
        the in-flight turn or anything after it (its tool calls and results). It first
        drops the oldest turns before that message, snapped so tool-call pairs
        stay together, then trims oversized tool results to head + tail.
        Returns a new list; the input is not mutated.
        """
        system = [m for m in messages if m.get("role") == "system"]
        rest = [m for m in messages if m.get("role") != "system"]
        anchor = max(len(rest) - 1, 0)
        # Tool loops add their own user messages (media follow-ups, steering,
        # repair prompts) after tool results or other user messages. The turn
        # opens at the latest user message that follows a plain assistant
        # reply (or nothing), so walk back past the synthesized ones.
        for i in reversed(range(len(rest))):
            if rest[i].get("role") != "user":
                continue
            anchor = i
            prev = rest[i - 1] if i else None
            if prev is None or (prev.get("role") == "assistant" and not prev.get("tool_calls")):
                break

        total = self.count_total_tokens(system + rest)
        cut = 0
        while cut < anchor and total > target_tokens:
            total -= self.count_message_tokens(rest[cut])
            cut += 1
        kept = rest[self._snap_to_pair_boundary(rest, cut):]

        if self.count_total_tokens(system + kept) > target_tokens:
            n_tools = sum(1 for m in kept if m.get("role") == "tool")
            # ~4 chars/token: tool results share roughly half the target budget
            cap = max(500, target_tokens * 2 // max(n_tools, 1))
            trimmed = []
            for m in kept:
                content = m.get("content")
                if m.get("role") == "tool" and isinstance(content, str) and len(content) > cap:
                    marker = (
                        f"\n...[truncated {len(content):,} chars to fit the "
                        f"context window]...\n"
                    )
                    # Keep the marker inside the cap so the result never grows.
                    keep = max(cap - len(marker), 0)
                    head, tail = content[: keep * 2 // 3], content[len(content) - keep // 3:]
                    shortened = f"{head}{marker}{tail}"
                    if len(shortened) < len(content):
                        m = {**m, "content": shortened}
                trimmed.append(m)
            kept = trimmed

        return system + kept

    def preview_older_slice(
        self, messages: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Return the non-system prefix that compaction may discard.

        The recent-count boundary (``preserve_recent``) is the *minimum* region
        every strategy drops. Budget-driven strategies (SLIDING, and TRUNCATE's
        second pass) can drop **more** older messages to reach ``target_tokens``.
        To ensure a pre-compaction consumer is offered every message that could
        be discarded — so durable facts are never silently lost — this returns a
        safe *superset*: whichever boundary (count- or token-budget-based) covers
        the larger older region, with tool-call pairs kept intact. It never
        mutates the transcript.
        """
        preserved, other_messages = self._split_preserved_system(messages)
        if self.strategy == CompactionStrategy.TRUNCATE and not self.preserve_system:
            # _truncate may drop any message, earlier summaries included.
            preserved, other_messages = [], list(messages)
        count_cut = max(0, len(other_messages) - self.preserve_recent)

        # TRUNCATE and sliding strategies can discard additional messages to
        # satisfy the token budget. Simulate their pure list transforms so the
        # preview uses the same second-pass tool-pair behavior as compaction.
        if self.strategy == CompactionStrategy.TRUNCATE:
            compacted = self._truncate(messages)
        elif self.strategy in {CompactionStrategy.SLIDING, CompactionStrategy.SMART}:
            compacted = self._sliding_window(messages)
        else:
            compacted = None
        if compacted is not None:
            kept_ids = {id(message) for message in compacted}
            strategy_cut = next(
                (
                    index
                    for index, message in enumerate(other_messages)
                    if id(message) in kept_ids
                ),
                len(other_messages),
            )
            return list(other_messages[:strategy_cut])

        # Token-budget boundary: mirror the sliding window's kept-from-the-end
        # accounting (system messages count toward the budget) so we also cover
        # older messages that budget-constrained truncation would drop.
        budget_kept = 0
        running = self.count_total_tokens(preserved)
        for message in reversed(other_messages):
            running += self.count_message_tokens(message)
            if running <= self.target_tokens:
                budget_kept += 1
            else:
                break
        budget_cut = len(other_messages) - budget_kept

        # For summarization/pruning, the count boundary is the destructive
        # region. Keep the budget boundary as a conservative fallback for
        # custom strategies using this compactor.
        cut = self._snap_to_pair_boundary(
            other_messages, max(count_cut, budget_cut)
        )
        return list(other_messages[:cut])

    def _split_preserved_system(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split into (preserved system messages, remaining messages).

        When ``preserve_system`` is False, system messages are ordinary
        messages: they compete for the recent/budget window like any other
        turn instead of being always kept verbatim or always dropped,
        matching ``_truncate`` and ``preview_older_slice``. Summaries written
        by an earlier pass stay preserved: summarizing them again would cut
        them to an excerpt and lose the facts they carry.
        """
        preserved, other = [], []
        for msg in messages:
            keep = msg.get("role") == "system" and (
                self.preserve_system or self._is_generated_summary(msg)
            )
            (preserved if keep else other).append(msg)
        return preserved, other

    def _is_generated_summary(self, message: Dict[str, Any]) -> bool:
        """Whether a system message is a summary written by an earlier pass.

        A summary restored from a session has lost its ``_compacted`` tag, so
        the text it starts with is checked too.
        """
        content = message.get("content")
        return bool(message.get("_compacted")) or (
            isinstance(content, str)
            and content.startswith((
                "[Previous conversation summary]",
                "[Iterative conversation summary",
                "[Compacted conversation history",
                # An empty prefix would match every message.
                self.config.compaction_prefix or "[Previous conversation summary]",
            ))
        )

    def _truncate(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Truncate oldest messages."""
        result = []
        
        # Separate system and non-system messages
        system_msgs = []
        other_msgs = []
        
        for msg in messages:
            if self.preserve_system and msg.get("role") == "system":
                system_msgs.append(msg)
            else:
                other_msgs.append(msg)
        
        # Always keep system messages
        result.extend(system_msgs)
        
        # Keep recent messages. Snap the boundary outward so a tool result at
        # the head of the kept window is never orphaned from its assistant
        # tool_calls message (strict providers 400 on an orphaned tool result).
        if other_msgs and len(other_msgs) > self.preserve_recent:
            # Keep at least the newest message even when preserve_recent=0.
            cut = self._snap_to_pair_boundary(
                other_msgs, len(other_msgs) - max(self.preserve_recent, 1)
            )
        else:
            cut = 0
        recent = other_msgs[cut:]
        
        # Add recent messages
        result.extend(recent)
        
        # If still over limit, truncate more. Drop the whole leading tool pair
        # together (an assistant tool_calls message plus its tool results) so we
        # never leave an orphaned tool result at the head of the kept window.
        while self.count_total_tokens(result) > self.target_tokens and len(result) > 1:
            # Find the oldest droppable (non-system when preserved) message.
            start = None
            for i, msg in enumerate(result):
                if not (self.preserve_system and msg.get("role") == "system"):
                    start = i
                    break
            if start is None:
                # Only system messages remain but still over budget — stop to avoid infinite loop
                break

            # If the oldest droppable message emits tool_calls, drop it together
            # with all of its immediately-following tool results.
            drop_ids = set()
            for tc in (result[start].get("tool_calls") or []):
                if isinstance(tc, dict) and tc.get("id"):
                    drop_ids.add(tc["id"])
            end = start + 1
            while (
                drop_ids
                and end < len(result)
                and result[end].get("role") == "tool"
                and result[end].get("tool_call_id") in drop_ids
            ):
                end += 1
            if end >= len(result):
                # Never evict the newest message (the current user turn).
                break
            del result[start:end]
        
        return result
    
    def _sliding_window(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep a sliding window of recent messages."""
        # Preserved system messages (if any) sit outside the window; the
        # rest compete for the budget from the end. Track the boundary index
        # into non_system so we can snap it to keep tool pairs together.
        result, non_system = self._split_preserved_system(messages)
        
        kept = 0
        window: List[Dict[str, Any]] = []
        for msg in reversed(non_system):
            if self.count_total_tokens(result + [msg] + window) <= self.target_tokens:
                window.insert(0, msg)
                kept += 1
            else:
                break
        if non_system and kept == 0:
            kept = 1  # Always keep the newest message, even if over budget.
        
        # Snap the boundary outward so a tool result kept at the window head is
        # not orphaned from its assistant tool_calls left outside the window.
        cut = self._snap_to_pair_boundary(non_system, len(non_system) - kept)
        window = non_system[cut:]
        
        return result + window
    
    def _summarize(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Summarize old messages (simplified version)."""
        system_msgs, other_msgs, cut, older, _ = self._split_for_summary(messages)
        result = list(system_msgs)
        summary_msg = self._build_naive_summary_message(older)
        if summary_msg is not None:
            result.append(summary_msg)
        result.extend(other_msgs[cut:])
        return result
    
    def _smart_compact(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """SMART is an alias of SLIDING: it returns the sliding window unchanged.

        No importance scoring exists yet. The name is kept so existing configs
        keep working; ``context.optimizer.SmartOptimizer`` is a separate system.
        """
        return self._sliding_window(messages)
    
    def _prune(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Prune old tool outputs while keeping tool calls.
        
        This reduces token usage by removing verbose tool outputs
        from older messages while preserving the context of what
        tools were called.
        """
        result = []
        
        # Separate system and other messages
        system_msgs, other_msgs = self._split_preserved_system(messages)
        
        result.extend(system_msgs)
        
        # Keep recent messages intact. Snap the boundary so a tool_calls
        # message and its result are pruned/kept together (prune only rewrites
        # tool-result *content*, but a snapped boundary keeps intent consistent).
        if len(other_msgs) > self.preserve_recent:
            cut = self._snap_to_pair_boundary(
                other_msgs, len(other_msgs) - self.preserve_recent
            )
        else:
            cut = 0
        recent = other_msgs[cut:]
        older = other_msgs[:cut]
        
        # Prune older messages
        for msg in older:
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            # If this is a tool result, truncate it (use smart format)
            if role == "tool" or msg.get("tool_call_id"):
                if isinstance(content, str) and len(content) > 500:
                    pruned_msg = msg.copy()
                    tail_size = min(100, len(content) // 5)
                    head = content[:200]
                    tail = content[-tail_size:] if tail_size > 0 else ""
                    pruned_msg["content"] = f"{head}\n...[{len(content):,} chars, showing first/last portions]...\n{tail}"
                    result.append(pruned_msg)
                else:
                    result.append(msg)
            else:
                result.append(msg)
        
        result.extend(recent)
        return result
    
    def clear_tool_results(
        self,
        messages: List[Dict[str, Any]],
        *,
        keep_recent: int = 6,
        placeholder: str = "[tool result cleared to save context; re-fetch if needed]"
    ) -> List[Dict[str, Any]]:
        """
        Clear old, re-fetchable tool result contents while keeping tool_calls intact.

        Replaces the content of older ``tool`` messages with a short placeholder
        so the model still knows the call happened (and with what args, via the
        assistant ``tool_calls``), but the verbose output no longer consumes the
        window. The most recent ``keep_recent`` tool results are preserved.

        Args:
            messages: Conversation messages
            keep_recent: Number of most recent tool results to keep verbatim
            placeholder: Replacement content for cleared tool results

        Returns:
            New message list with old tool results cleared
        """
        tool_idxs = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        clear_count = max(0, len(tool_idxs) - keep_recent)
        to_clear = set(tool_idxs[:clear_count])

        out = []
        for i, m in enumerate(messages):
            if (
                i in to_clear
                and isinstance(m.get("content"), str)
                and m["content"] != placeholder
            ):
                m = {**m, "content": placeholder}
            out.append(m)
        return out

    def _llm_summarize(self, messages: List[Dict[str, Any]], focus_topic: str = "") -> List[Dict[str, Any]]:
        """
        Use LLM to summarize older messages with iterative support.
        
        Supports iterative summarization - if we have a previous summary,
        we only summarize the new messages since that summary.
        Also includes anti-injection framing when configured.
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
        """
        system_msgs, other_msgs, recent_cut, to_summarize, used_previous = (
            self._split_for_summary(messages)
        )
        self._used_previous_summary = used_previous
        recent = other_msgs[recent_cut:]

        result = list(system_msgs)
        summary_msg, raw_summary, summary_written = self._build_llm_sync_summary_unit(
            to_summarize, focus_topic, used_previous, self._previous_summary
        )
        if summary_msg is not None:
            result.append(summary_msg)
        if summary_written:
            self._previous_summary = raw_summary
        result.extend(recent)
        if summary_written:
            # Baseline for the NEXT iterative pass is the length of the
            # compacted list we return (system + summary + recent) minus the
            # kept recent tail, NOT len(messages) of the pre-compaction input.
            self._previous_summary_global_idx = len(result) - len(recent)
        return result

    async def _llm_summarize_async(self, messages: List[Dict[str, Any]], focus_topic: str = "") -> List[Dict[str, Any]]:
        """
        Use LLM to intelligently summarize older messages.
        
        This method invokes the agent's LLM to create a meaningful summary
        that preserves key facts, identifiers, and the user's intent.
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
        """
        system_msgs, other_msgs, recent_cut, older, used_previous = (
            self._split_for_summary(messages)
        )
        self._used_previous_summary = used_previous
        recent = other_msgs[recent_cut:]

        result = list(system_msgs)
        summary_msg, raw_summary, summary_written = await self._build_llm_async_summary_unit(
            older, focus_topic, used_previous, self._previous_summary
        )
        if summary_msg is not None:
            result.append(summary_msg)
        if summary_written:
            self._previous_summary = raw_summary
        result.extend(recent)
        if summary_written:
            # Baseline for the NEXT iterative pass is the length of the
            # compacted list we return minus the kept recent tail.
            self._previous_summary_global_idx = len(result) - len(recent)
        return result

    def _format_messages_for_summary(self, messages: List[Dict[str, Any]]) -> str:
        """
        Delegate message formatting to protocol implementation.
        
        If no formatter is provided, returns basic string representation.
        """
        if self.message_formatter:
            return self.message_formatter.format_for_summary(messages)
        return str(messages)
    
    def _build_structured_summary(self, messages: List[Dict[str, Any]]) -> str:
        """
        Delegate structured summary building to protocol implementation.
        
        If no summary builder is provided, returns basic summary.
        """
        if self.summary_builder:
            return self.summary_builder.build_structured_summary(messages)
        return f"Summary of {len(messages)} messages"
    
    def _merge_summaries(self, previous: str, current: str) -> str:
        """
        Delegate summary merging to protocol implementation.
        
        If no summary builder is provided, returns current summary only.
        """
        if self.summary_builder:
            return self.summary_builder.merge_summaries(previous, current)
        return current
    
    def get_stats(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about messages."""
        total_tokens = self.count_total_tokens(messages)
        
        return {
            "message_count": len(messages),
            "total_tokens": total_tokens,
            "max_tokens": self.max_tokens,
            "target_tokens": self.target_tokens,
            "needs_compaction": total_tokens > self.max_tokens,
            "utilization": total_tokens / self.max_tokens if self.max_tokens > 0 else 0,
            "compaction_config": {
                "anti_injection_enabled": bool(self.config.compaction_prefix),
                "structured_template": self.config.structured_template,
                "iterative_update": self.config.iterative_update,
                "has_previous_summary": self._previous_summary is not None,
                "has_precomputed_summary": self._precomputed is not None,
            }
        }
