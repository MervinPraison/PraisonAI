"""
Context Compactor for PraisonAI Agents.

Manages context window by compacting messages when needed.
"""

import re
import threading
import logging
from typing import List, Dict, Any, Optional, Callable, Awaitable, Tuple
import asyncio

from .config import CompactionConfig, COMPACTION_PREFIX, SUMMARY_TEMPLATE
from .strategy import CompactionStrategy
from .result import CompactionResult
from .protocols import ToolResultPrunerProtocol, MessageFormatterProtocol, SummaryBuilderProtocol

logger = logging.getLogger(__name__)

#: Sentinel for "use the instance cache" vs an explicit ``None`` snapshot.
_UNSET = object()

#: Internal bookkeeping keys summary writers stamp on recap messages.
_INTERNAL_TAG_KEYS = (
    "_compacted", "_verified_recap", "_unverified_recap",
    "_original_count", "_iterative", "_focus_topic",
    "_fallback", "_llm_generated",
)


def strip_internal_recap_tags(messages: List[Dict[str, Any]]) -> None:
    """Remove internal recap tags in place before provider use.

    Provenance tags are compactor-internal, not provider payload: a
    recap adopted into the live request history must not carry them
    to the model API (the resumed history renders the same recap
    without them, so live and resumed requests would otherwise
    disagree). Identity is preserved (callers compare retained rows
    by ``is``), and provenance is not lost where it matters: the
    writing instance keeps it in its iterative cache, while a later
    instance sees an untagged recap and treats it as unverified —
    the same state a resumed session is in.
    """
    for msg in messages:
        if isinstance(msg, dict):
            for key in _INTERNAL_TAG_KEYS:
                msg.pop(key, None)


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
        self._previous_summary_unverified: bool = False
        
        # Reset state tracking for each compact() call
        self._used_previous_summary: bool = False
    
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
    
    def needs_compaction(self, messages: List[Dict[str, Any]]) -> bool:
        """
        Check if messages need compaction with anti-thrashing protection.
        
        Returns False if:
        - Token count is below threshold and no older inline images exceed max_inline_images
        - We've had too many consecutive low-savings attempts (except deterministic image cleanup)
        """
        if self._has_offloadable_images(messages):
            return True

        total_tokens = self.count_total_tokens(messages)
        if total_tokens <= self.max_tokens:
            return False

        # Anti-thrashing: skip if we've had too many low-savings attempts,
        # unless the conversation has grown enough to be worth re-testing.
        if self._should_skip_low_savings(total_tokens):
            return False

        return True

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
    
    def compact(
        self,
        messages: List[Dict[str, Any]],
        focus_topic: str = ""
    ) -> tuple[List[Dict[str, Any]], CompactionResult]:
        """
        Compact messages to fit within token limit (synchronous version).
        
        For LLM_SUMMARIZE strategy, falls back to naive summarization if no LLM function provided.
        Use compact_async for proper LLM integration.
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
            
        Returns:
            Tuple of (compacted messages, result)
        """
        # Reset state for this compaction call
        self._used_previous_summary = False
        
        original_tokens = self.count_total_tokens(messages)

        early_msgs, early_result, processed_messages, tool_results_pruned = (
            self._preflight_compact(messages, original_tokens, focus_topic)
        )
        if early_result is not None:
            return early_msgs, early_result
        
        if self.strategy == CompactionStrategy.TRUNCATE:
            compacted = self._truncate(processed_messages)
        elif self.strategy == CompactionStrategy.SLIDING:
            compacted = self._sliding_window(processed_messages)
        elif self.strategy == CompactionStrategy.SUMMARIZE:
            compacted = self._summarize(processed_messages)
        elif self.strategy == CompactionStrategy.SMART:
            compacted = self._smart_compact(processed_messages)
        elif self.strategy == CompactionStrategy.PRUNE:
            compacted = self._prune(processed_messages)
        elif self.strategy == CompactionStrategy.LLM_SUMMARIZE:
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
            compacted = self._truncate(processed_messages)
        
        compacted_tokens = self.count_total_tokens(compacted)
        
        result = CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(messages) - len(compacted),
            messages_kept=len(compacted),
            strategy_used=self.strategy,
            tool_results_pruned=tool_results_pruned,
            previous_summary_reused=getattr(self, '_used_previous_summary', False),
            summary=self._extract_summary_text(compacted, messages),
        )
        result.calculate_savings_pct()
        
        # Update anti-thrashing tracking based on actual results
        self._record_savings_outcome(result.savings_pct, original_tokens)
        
        return compacted, result

    async def compact_async(
        self,
        messages: List[Dict[str, Any]],
        focus_topic: str = ""
    ) -> tuple[List[Dict[str, Any]], CompactionResult]:
        """
        Compact messages to fit within token limit (asynchronous version).
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
            
        Returns:
            Tuple of (compacted messages, result)
        """
        # Reset state for this compaction call
        self._used_previous_summary = False
        
        original_tokens = self.count_total_tokens(messages)

        early_msgs, early_result, processed_messages, tool_results_pruned = (
            self._preflight_compact(messages, original_tokens, focus_topic)
        )
        if early_result is not None:
            return early_msgs, early_result
        
        if self.strategy == CompactionStrategy.TRUNCATE:
            compacted = self._truncate(processed_messages)
        elif self.strategy == CompactionStrategy.SLIDING:
            compacted = self._sliding_window(processed_messages)
        elif self.strategy == CompactionStrategy.SUMMARIZE:
            compacted = self._summarize(processed_messages)
        elif self.strategy == CompactionStrategy.SMART:
            compacted = self._smart_compact(processed_messages)
        elif self.strategy == CompactionStrategy.PRUNE:
            compacted = self._prune(processed_messages)
        elif self.strategy == CompactionStrategy.LLM_SUMMARIZE:
            compacted = await self._llm_summarize_async(processed_messages, focus_topic)
        else:
            compacted = self._truncate(processed_messages)
        
        compacted_tokens = self.count_total_tokens(compacted)
        
        result = CompactionResult(
            original_tokens=original_tokens,
            compacted_tokens=compacted_tokens,
            messages_removed=len(messages) - len(compacted),
            messages_kept=len(compacted),
            strategy_used=self.strategy,
            tool_results_pruned=tool_results_pruned,
            previous_summary_reused=getattr(self, '_used_previous_summary', False),
            summary=self._extract_summary_text(compacted, messages),
        )
        result.calculate_savings_pct()
        
        # Update anti-thrashing tracking based on actual results
        self._record_savings_outcome(result.savings_pct, original_tokens)
        
        return compacted, result

    def _extract_summary_text(
        self, compacted: List[Dict[str, Any]],
        source: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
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
        # Prefer the summary this pass injected. An older tagged recap
        # retained in the recent suffix (preserve_system=False) sits
        # *after* the new summary, so a backward scan reports the stale
        # recap and a caller persisting only ``result.summary`` loses
        # the newly compacted work. Identity plus text distinguish the
        # injected message from retained (or copied) input recaps.
        source = source or []
        source_ids = {id(m) for m in source}
        source_texts = {self._message_text(m) for m in source
                        if m.get("_compacted")}
        for msg in compacted:
            if msg.get("_compacted") and id(msg) not in source_ids:
                text = self._message_text(msg)
                if text and text not in source_texts:
                    return text
        # A summarizing pass may inject a recap whose text happens to
        # equal a retained one; identity still marks it as new work.
        # Retained input recaps (same objects) are never reported: a
        # sliding/truncate pass that produced no recap must not
        # advertise an old one as this pass's summary to hooks or a
        # checkpoint writer.
        for msg in compacted:
            if msg.get("_compacted") and id(msg) not in source_ids:
                text = self._message_text(msg)
                if text:
                    return text
        # Naive ``_summarize`` injects an untagged system summary line.
        for msg in reversed(compacted):
            content = msg.get("content")
            if (
                id(msg) not in source_ids
                and msg.get("role") == "system"
                and isinstance(content, str)
                and content.startswith("[Previous conversation summary]")
                and content not in source_texts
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
        indices = [index for index, message in enumerate(messages) if not self._is_internal(message)]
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
    ) -> Tuple[
        Optional[List[Dict[str, Any]]],
        Optional[CompactionResult],
        List[Dict[str, Any]],
        int,
    ]:
        has_image_overflow = self._has_offloadable_images(messages)
        tokens_fit = original_tokens <= self.max_tokens

        if tokens_fit and not has_image_overflow:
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

        image_cleanup_only = tokens_fit or skip_low_savings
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
            return processed_messages, result, processed_messages, tool_results_pruned

        prune_result = self._default_prune_result(
            processed_messages, tool_results_pruned, original_tokens, focus_topic
        )
        if prune_result is not None:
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
        system = [m for m in messages if self._is_internal(m)]
        rest = [m for m in messages if not self._is_internal(m)]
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
        other_messages = [
            message
            for message in messages
            if not (self.preserve_system and self._is_internal(message))
        ]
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
        system_tokens = (
            self.count_total_tokens(
                [m for m in messages if self._is_internal(m)]
            )
            if self.preserve_system
            else 0
        )
        budget_kept = 0
        running = system_tokens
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

    #: Roles that carry internal instructions rather than conversation.
    #: ``developer`` is the provider-level twin of ``system`` (the LLM
    #: clients fold both into the system prompt), so it gets the same
    #: preservation and disclosure treatment everywhere.
    _INTERNAL_ROLES = ("system", "developer")

    #: Header lines this compactor (and the agent summarizer) put on
    #: generated summaries. Recognition is by prefix because some
    #: variants append detail inside the brackets (focus topic, counts).
    _SUMMARY_HEADERS = (
        "[Previous conversation summary",
        "[Iterative conversation summary",
        "[Compacted conversation history",
    )

    @classmethod
    def _is_internal(cls, message: Dict[str, Any]) -> bool:
        return message.get("role") in cls._INTERNAL_ROLES

    @classmethod
    def _message_text(cls, message: Dict[str, Any]) -> str:
        """Plain text of a message, whatever shape its content has.

        Multipart content contributes its text parts (captions, multipart
        requests); non-text parts become placeholders so image/audio/file
        payloads are never copied into a summary or a summarizer prompt.
        """
        return cls._part_text(message.get("content", ""))

    @classmethod
    def _part_text(cls, part: Any) -> str:
        if isinstance(part, str):
            return part
        if part is None:
            return ""
        if isinstance(part, list):
            return "\n".join(
                text for text in (cls._part_text(p) for p in part) if text)
        if isinstance(part, dict):
            text = part.get("text") or part.get("refusal") \
                or part.get("content")
            if isinstance(text, (list, dict)):
                return cls._part_text(text)
            if text is not None and str(text):
                return str(text)
            if part.get("type") in ("image_url", "image"):
                return "[inline image]"
            if part.get("type"):
                return f"[{part['type']}]"
            return ""
        return str(part)

    def _split_preserved_system(
        self, messages: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split into (preserved internal messages, remaining messages).

        When ``preserve_system`` is False, internal messages are ordinary
        messages: they compete for the recent/budget window like any other
        turn instead of being always kept verbatim or always dropped,
        matching ``_truncate`` and ``preview_older_slice``.
        """
        if not self.preserve_system:
            return [], list(messages)
        system = [m for m in messages if self._is_internal(m)]
        other = [m for m in messages if not self._is_internal(m)]
        return system, other

    def _summary_body(self, text: str) -> Optional[str]:
        """Summary text with framing stripped, or ``None`` if not a summary.

        Synchronous summaries put the anti-injection ``compaction_prefix``
        before the header, so recognition must strip the configured (or
        default) prefix first — otherwise a summary restored from a store
        that stripped the ``_compacted`` tag is mistaken for internal
        system text and its facts are dropped on the next pass.
        """
        body = text
        # Longest first: a configured prefix that extends the default
        # must be stripped whole, not leave its tail in front of the
        # header (set iteration order is not deterministic).
        prefixes = sorted(
            {getattr(self.config, "compaction_prefix", None),
             COMPACTION_PREFIX} - {None},
            key=len, reverse=True)
        for prefix in prefixes:
            if prefix and body.startswith(prefix):
                body = body[len(prefix):].lstrip("\n")
                break
        else:
            # Framing from the same family under another configuration.
            if body.startswith("[CONTEXT COMPACTION"):
                _, sep, rest = body.partition("\n\n")
                if sep:
                    body = rest
        for header in self._SUMMARY_HEADERS:
            if body.startswith(header):
                _, sep, rest = body.partition("]\n")
                return rest if sep else ""
        return None

    def _is_generated_summary(self, message: Dict[str, Any]) -> bool:
        """True for a summary this compactor injected, not user system text.

        Generated summaries carry the system role, so role alone cannot
        tell conversation history apart from internal instructions. The
        ``_compacted`` tag is authoritative; the content headers cover
        history that round-tripped through a store that stripped the tag.
        """
        if message.get("_compacted"):
            return True
        # Untagged recognition is by content header, so it must also
        # require the system role summaries are written with: an
        # ordinary user/tool message that merely starts with a summary
        # header is conversation input and stays excerpt-capped, it
        # must not be carried verbatim into a system-role recap.
        if message.get("role") != "system":
            return False
        return self._summary_body(self._message_text(message)) is not None

    def _is_unverified_recap(self, message: Dict[str, Any]) -> bool:
        """Generated summary whose provenance this code cannot vouch for.

        A recap written before developer text was excluded from naive
        summaries can embed developer instructions. The legacy
        ``_compacted`` tag alone does not prove otherwise — the old
        provider-free writer tagged recaps that excerpted developer
        text, and its callback path kept them out of the prompt. Only
        recaps this code wrote clean carry ``_verified_recap``; every
        other generated summary (legacy tagged, restored untagged, or
        carrying an unverified recap) is carried verbatim in the live
        history instead of entering a prompt, so forwarding it cannot
        disclose embedded instructions to a provider.
        """
        return self._is_generated_summary(message) and (
            not message.get("_verified_recap")
            or bool(message.get("_unverified_recap")))

    @staticmethod
    def _recap_tags(unverified: bool) -> Dict[str, bool]:
        """Provenance tags for a summary this pass writes."""
        if unverified:
            return {"_unverified_recap": True}
        return {"_verified_recap": True}

    @classmethod
    def strip_internal_tags(cls, messages: List[Dict[str, Any]]) -> None:
        """Remove internal recap tags in place before provider use."""
        strip_internal_recap_tags(messages)

    def _summary_matches_cache(
        self, message: Dict[str, Any], cache: Any = _UNSET
    ) -> bool:
        """True if ``message`` is exactly the cached summary, framing aside.

        Exactness matters: a substring test lets a short cached summary
        (``"ok"``) match another conversation's summary, which then
        drives the iterative slice against the wrong history and drops
        that conversation's older facts.
        """
        if cache is _UNSET:
            cache = self._previous_summary
        if not cache or not self._is_generated_summary(message):
            return False
        text = self._message_text(message)
        if text == cache:
            return True
        body = self._summary_body(text)
        if body is None:
            return False
        return body == cache or body == self._summary_body(cache)

    def _carried_summary_part(self, message: Dict[str, Any]) -> Optional[str]:
        """Full text to carry for a generated summary, else ``None``.

        Naive summary builders excerpt every message to ~150 chars; applied
        to a prior summary that silently amputates earlier facts. Carry it
        whole instead.
        """
        if not self._is_generated_summary(message):
            return None
        return self._message_text(message)

    def _previous_summary_in(
        self, messages: List[Dict[str, Any]], cache: Any = _UNSET
    ) -> bool:
        """True if ``messages`` holds the cached summary itself.

        This binds the iterative cache to its own history: a compactor
        reused on a different conversation must not prepend, re-emit, or
        slice against the other conversation's summary.
        """
        return any(self._summary_matches_cache(m, cache) for m in messages)

    def _cache_already_present(
        self,
        result: List[Dict[str, Any]],
        recent: List[Dict[str, Any]],
        carried_parts: List[str],
        cache: Any = _UNSET,
    ) -> bool:
        """True if prepending the cache would duplicate returned facts.

        Substring is right here (unlike cache binding): a preserved
        summary holding the cache plus extra facts, a copy in the recent
        window, or a carried summary already holds the facts. An exact
        copy in ``result`` does not count — the naive paths drop that
        copy when they write the new summary, so the cache must be
        prepended to survive.
        """
        if cache is _UNSET:
            cache = self._previous_summary
        if not cache:
            return False
        if any(cache in part for part in carried_parts):
            return True
        if any(self._is_generated_summary(m)
               and cache in self._message_text(m)
               for m in recent):
            return True
        return any(
            self._is_generated_summary(m)
            and cache in self._message_text(m)
            and not self._summary_matches_cache(m, cache)
            for m in result
        )

    def _drop_superseded_summaries(
        self, result: List[Dict[str, Any]], cache: Any = _UNSET,
        replacement: Optional[str] = None,
        replacement_covers: bool = False,
    ) -> List[Dict[str, Any]]:
        """Remove preserved exact copies of the cached summary.

        Called when a new summary that already carries the cached text
        is written: keeping the old copy verbatim alongside it
        duplicates (and, over repeated passes, nests) the same facts.
        Only exact copies go — a preserved summary holding the cache
        plus extra facts must survive, because the new summary was
        written from the cache alone (the prepend/hint is skipped when
        such a copy is present).
        """
        if cache is _UNSET:
            cache = self._previous_summary
        if not cache:
            return result
        # A surviving recap that merely contains the cache as a
        # substring suppresses the hint/prepend, so the replacement
        # may not carry the cached facts at all (the substring can
        # sit in a recap reporting the opposite, carried verbatim
        # into a naive replacement). A text match in the replacement
        # is therefore not proof of coverage: remove the exact copy
        # only when the caller tracked that the cache itself was
        # carried into the replacement by construction, or reached
        # the summarizer prompt and the callback's paraphrase
        # replaces it.
        if replacement is not None and not replacement_covers:
            return result
        return [m for m in result
                if not self._summary_matches_cache(m, cache)]

    def _naive_summary_parts(
        self,
        messages: List[Dict[str, Any]],
        excerpt_len: int,
        focus_topic: str = "",
        bracket_role: bool = True,
    ) -> Tuple[List[str], List[str]]:
        """Split naive-summary input into (carried summaries, excerpts).

        Generated summaries are carried whole and kept separate so the
        caller's excerpt cap can never slice them out. Internal
        (system/developer) text is skipped entirely: ``preserve_system``
        False stops verbatim retention, it does not grant permission to
        excerpt internal instructions into a generated summary that a
        later pass would hand to the summarizer callback.
        """
        carried_parts: List[str] = []
        excerpt_parts: List[str] = []
        for msg in messages:
            carried = self._carried_summary_part(msg)
            if carried is not None:
                if carried:
                    carried_parts.append(carried)
                continue
            if self._is_internal(msg):
                continue
            role = msg.get("role", "unknown")
            content = self._message_text(msg)
            if not content and msg.get("tool_calls"):
                # A tool-calls-only turn has no content; its arguments
                # are the facts the fallback would otherwise lose.
                calls = []
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict):
                        func = tc.get("function") or {}
                        calls.append(
                            f"{func.get('name', 'tool')}({func.get('arguments', '')})")
                content = "; ".join(calls)
            if content:
                if focus_topic and focus_topic.lower() in content.lower():
                    excerpt_parts.append(
                        f"[{role}] *FOCUS*: {content[:200]}...")
                else:
                    label = f"[{role}]:" if bracket_role else f"{role}:"
                    excerpt_parts.append(
                        f"{label} {content[:excerpt_len]}...")
        # A summary carried inside a later, larger summary (or an exact
        # duplicate copy) must not be carried twice.
        carried_parts = [
            part for i, part in enumerate(carried_parts)
            if not any(part in other for j, other in enumerate(carried_parts)
                       if j != i and (len(other) > len(part) or j < i))
        ]
        return carried_parts, excerpt_parts

    def _truncate(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Truncate oldest messages."""
        result = []
        
        # Separate system and non-system messages
        system_msgs = []
        other_msgs = []
        
        for msg in messages:
            if self.preserve_system and self._is_internal(msg):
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
                if not (self.preserve_system and self._is_internal(msg)):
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
        # This path never prepends the cached summary, so a stale
        # ``_used_previous_summary`` left by a timed-out LLM pass must not
        # make ``_carried_summary_part`` skip the embedded summary.
        self._used_previous_summary = False
        result = []
        
        # Keep system messages
        system_msgs, other_msgs = self._split_preserved_system(messages)
        
        result.extend(system_msgs)
        
        # Choose the recent/older boundary by count, then snap it so a
        # tool_calls message and its result are never split across it.
        # Keep at least the newest message even when preserve_recent=0,
        # as _truncate does, so the current user turn is never summarised away.
        keep = max(self.preserve_recent, 1)
        if len(other_msgs) > keep:
            cut = self._snap_to_pair_boundary(other_msgs, len(other_msgs) - keep)
        else:
            cut = 0
        recent = other_msgs[cut:]
        older = other_msgs[:cut]
        
        summary_written = False
        if older:
            carried_parts, excerpt_parts = self._naive_summary_parts(
                older, 100, bracket_role=False)
            # Carried summaries sit outside the excerpt cap so they
            # cannot be sliced away when many messages precede them.
            summary_parts = carried_parts + excerpt_parts[:5]

            if summary_parts:
                summary = "[Previous conversation summary]\n" + "\n".join(summary_parts)
                unverified = any(self._is_unverified_recap(m) for m in older)
                result.append({
                    "role": "system",
                    "content": summary,
                    "_compacted": True,
                    **self._recap_tags(unverified),
                })
                self._previous_summary_unverified = unverified
                self._used_previous_summary = bool(carried_parts)
                # Bind iterative state to the history actually returned
                # (this is also the bridge-timeout fallback for
                # LLM_SUMMARIZE, whose stale cache would otherwise slice
                # the next pass against the wrong baseline).
                self._previous_summary = summary
                summary_written = True

        result.extend(recent)
        if summary_written:
            self._previous_summary_global_idx = len(result) - len(recent)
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
        self._used_previous_summary = False
        result = []
        summary_written = False
        
        # Keep system messages
        system_msgs, other_msgs = self._split_preserved_system(messages)
        
        result.extend(system_msgs)
        
        # Keep recent messages, snapping the boundary so tool_calls/result
        # pairs are never split across the recent/older divide.
        # Keep at least the newest message even when preserve_recent=0.
        keep = max(self.preserve_recent, 1)
        if len(other_msgs) > keep:
            recent_cut = self._snap_to_pair_boundary(
                other_msgs, len(other_msgs) - keep
            )
        else:
            recent_cut = 0
        recent = other_msgs[recent_cut:]
        
        # Determine what to summarize
        total_original_messages = len(messages)
        # The cached summary must belong to this history: a compactor
        # reused on a different conversation would otherwise prepend the
        # other conversation's facts based on message count alone.
        if (self.config.enable_iterative_summary and
            self._previous_summary and
            self._previous_summary_in(messages) and
            total_original_messages > self._previous_summary_global_idx):
            # Iterative: summarize only new messages since previous summary
            # Calculate how many old messages to summarize based on global position
            messages_since_summary = total_original_messages - self._previous_summary_global_idx
            new_older_messages = max(0, messages_since_summary - keep)
            if new_older_messages > 0:
                to_summarize = other_msgs[-messages_since_summary:recent_cut]
            else:
                to_summarize = []
            self._used_previous_summary = True
        else:
            # Fresh summary: summarize all older messages (kept in sync with the
            # snapped recent boundary so a tool pair is never split)
            to_summarize = other_msgs[:recent_cut]
            self._used_previous_summary = False
        
        # No new activity and the cached summary is already retained
        # verbatim: writing another copy would duplicate it every pass.
        retain_only = (
            not to_summarize
            and self._used_previous_summary
            and self._previous_summary_in(result + recent)
        )
        if (to_summarize or self._previous_summary) and not retain_only:
            carried_parts, excerpt_parts = self._naive_summary_parts(
                to_summarize, 150, focus_topic)
            summary_parts = []
            cache_carried = any(
                part == self._previous_summary for part in carried_parts)
            # Include previous summary if doing iterative summarization,
            # unless the recent window already retains it verbatim.
            if (self._used_previous_summary and self._previous_summary
                    and not self._cache_already_present(
                        result, recent, carried_parts)):
                summary_parts.append(f"[Previous Summary]: {self._previous_summary}")
                summary_parts.append("[New Activity]:")
                cache_carried = True
            # Carried summaries sit outside the excerpt cap.
            summary_parts.extend(carried_parts)
            cap = 15 if self._used_previous_summary else 10
            summary_parts.extend(excerpt_parts[:cap])

            if summary_parts:
                focus_hint = f"\nFocus on: {focus_topic}" if focus_topic else ""

                if self._used_previous_summary:
                    summary = (
                        f"[Iterative conversation summary - update with new activity{focus_hint}]\n"
                        + "\n".join(summary_parts)
                    )
                else:
                    summary = (
                        f"[Compacted conversation history - summarize key points{focus_hint}]\n"
                        + "\n".join(summary_parts)
                    )

                # Apply anti-injection prefix if configured
                if hasattr(self.config, 'compaction_prefix') and self.config.compaction_prefix:
                    summary = f"{self.config.compaction_prefix}\n\n{summary}"

                unverified = any(
                    self._is_unverified_recap(m) for m in to_summarize) or (
                    self._used_previous_summary
                    and self._previous_summary_unverified
                    and self._previous_summary in summary)
                summary_msg = {
                    "role": "system",
                    "content": summary,
                    "_compacted": True,
                    **self._recap_tags(unverified),
                    "_original_count": len(to_summarize),
                    "_iterative": self._used_previous_summary,
                    "_focus_topic": focus_topic
                }
                if self._used_previous_summary:
                    result = self._drop_superseded_summaries(
                        result, replacement=summary,
                        replacement_covers=cache_carried)
                result.append(summary_msg)
                self._previous_summary_unverified = unverified
                
                # Remember the summary text for the next iterative pass. The
                # global baseline is set below against the *returned* list length
                # (see the note there) — not len(messages) — so the next call's
                # `messages_since_summary` counts only genuinely new turns.
                self._previous_summary = summary
                summary_written = True
        
        result.extend(recent)
        if summary_written:
            # Baseline for the NEXT iterative pass must be the length of the
            # compacted list we actually return (system + summary + recent),
            # NOT len(messages) of the pre-compaction input. Using the input
            # length made the iterative branch compare two differently-based
            # lengths, so later passes sliced the wrong window and silently
            # dropped intervening conversation turns. The kept recent tail
            # is not in the summary, so the baseline stops before it; the
            # next pass then summarizes those messages once they leave the
            # tail instead of dropping them.
            self._previous_summary_global_idx = len(result) - len(recent)
        return result

    def _append_naive_fallback(
        self,
        result: List[Dict[str, Any]],
        recent: List[Dict[str, Any]],
        older: List[Dict[str, Any]],
        header: str,
        cache: Any = _UNSET,
        used_previous: bool = False,
        cache_unverified: bool = False,
    ) -> Tuple[List[Dict[str, Any]], bool, Optional[str]]:
        """Append a naive summary of ``older``; return (result, written).

        The cached summary is prepended unless the recent window already
        retains it verbatim, carried summaries sit outside the excerpt
        cap, and preserved copies of the cached summary are dropped so
        repeated fallbacks hold the earlier facts exactly once.
        """
        if cache is _UNSET:
            cache = self._previous_summary
            used_previous = self._used_previous_summary
            cache_unverified = self._previous_summary_unverified
        carried_parts, excerpt_parts = self._naive_summary_parts(older, 150)
        summary_parts = []
        cache_carried = any(part == cache for part in carried_parts)
        if (used_previous and cache
                and not self._cache_already_present(
                    result, recent, carried_parts, cache)):
            summary_parts.append(f"[Previous Summary]: {cache}")
            cache_carried = True
        summary_parts.extend(carried_parts)
        summary_parts.extend(excerpt_parts[:10])
        if not summary_parts:
            return result, False, None
        summary = header + "\n" + "\n".join(summary_parts)
        if used_previous:
            result = self._drop_superseded_summaries(
                result, cache, replacement=summary,
                replacement_covers=cache_carried)
        unverified = any(self._is_unverified_recap(m) for m in older) or (
            used_previous and cache_unverified and cache in summary)
        result.append({
            "role": "system",
            "content": summary,
            "_compacted": True,
            "_original_count": len(older),
            "_fallback": True,
            **self._recap_tags(unverified),
        })
        return result, True, summary

    async def _llm_summarize_async(self, messages: List[Dict[str, Any]], focus_topic: str = "") -> List[Dict[str, Any]]:
        """
        Use LLM to intelligently summarize older messages.
        
        This method invokes the agent's LLM to create a meaningful summary
        that preserves key facts, identifiers, and the user's intent.
        
        Args:
            messages: List of messages to compact
            focus_topic: Optional topic to focus on during summarization
        """
        # Snapshot the iterative state this call validates against.
        # Overlapping calls for different histories on one instance
        # replace the live cache while this call awaits the callback;
        # recovery (and superseded-copy removal) must bind to the
        # snapshot, never to whichever recap the instance holds when
        # this call resumes.
        cache = self._previous_summary
        cache_idx = self._previous_summary_global_idx
        cache_unverified = self._previous_summary_unverified
        used_previous = False
        new_summary = None
        new_unverified = False
        result = []
        summary_written = False
        
        # Keep system messages
        system_msgs, other_msgs = self._split_preserved_system(messages)
        
        result.extend(system_msgs)
        
        # Keep recent messages, snapping the boundary so tool_calls/result
        # pairs are never split across the recent/older divide.
        # Keep at least the newest message even when preserve_recent=0.
        keep = max(self.preserve_recent, 1)
        if len(other_msgs) > keep:
            recent_cut = self._snap_to_pair_boundary(
                other_msgs, len(other_msgs) - keep
            )
        else:
            recent_cut = 0
        recent = other_msgs[recent_cut:]
        
        # Determine what to summarize based on iterative settings
        total_original_messages = len(messages)
        # The cached summary must belong to this history: a compactor
        # reused on a different conversation would otherwise prepend the
        # other conversation's facts based on message count alone.
        if (self.config.enable_iterative_summary and
            cache and
            self._previous_summary_in(messages, cache) and
            total_original_messages > cache_idx):
            # Iterative: summarize only new messages since previous summary
            messages_since_summary = total_original_messages - cache_idx
            new_older_messages = max(0, messages_since_summary - keep)
            if new_older_messages > 0:
                older = other_msgs[-messages_since_summary:recent_cut]
            else:
                older = []
            used_previous = True
        else:
            # Fresh summary: summarize all older messages (kept in sync with the
            # snapped recent boundary so a tool pair is never split)
            older = other_msgs[:recent_cut]
            used_previous = False
        
        if older and self.llm_summarize_fn:
            try:
                # Internal system text never goes to the summarizer
                # callback: preserve_system=False stops verbatim retention,
                # it does not grant permission to disclose instructions to
                # a separate provider. Generated summaries are the
                # exception — they are conversation history, and dropping
                # them here would erase earlier facts on the next pass
                # (iterative off, or a fresh compactor). When the
                # iterative hint below already carries the cached summary,
                # skip its message copy so the prompt holds it once.
                # Unverified recaps (restored without provenance, or
                # carrying one) may embed developer instructions from
                # before those were excluded; they never enter the
                # prompt and are carried verbatim into the result.
                carried_unverified = []
                for m in older:
                    if self._is_unverified_recap(m):
                        text = self._message_text(m)
                        if text and text not in carried_unverified:
                            carried_unverified.append(text)
                prompt_older = [
                    m for m in older
                    if not self._is_internal(m) or (
                        self._is_generated_summary(m)
                        and not self._is_unverified_recap(m)
                        and not (used_previous
                                 and self._summary_matches_cache(m, cache)))
                ]
                # Format messages for summarization using protocol
                if self.message_formatter:
                    history_text = self.message_formatter.format_for_summary(prompt_older)
                else:
                    from ..context.tokens import _INLINE_IMAGE_TYPES

                    # Non-text parts (images, audio, files) become
                    # placeholders: their payloads must not be copied
                    # into the summarizer prompt.
                    def _sanitize_part(part):
                        if isinstance(part, list):
                            return [_sanitize_part(p) for p in part]
                        if isinstance(part, dict):
                            text = part.get("text") or part.get("refusal") \
                                or part.get("content")
                            if isinstance(text, str) and text:
                                return {"type": "text", "text": text}
                            if part.get("type") in _INLINE_IMAGE_TYPES:
                                return {"type": "text", "text": "[inline image]"}
                            if part.get("type"):
                                return {"type": "text",
                                        "text": f"[{part['type']}]"}
                            return {"type": "text", "text": "[attachment]"}
                        return part

                    summary_messages = []
                    for message in prompt_older:
                        content = message.get("content")
                        if isinstance(content, list):
                            message = {**message, "content": [
                                _sanitize_part(part) for part in content]}
                        elif isinstance(content, dict):
                            message = {**message,
                                       "content": [_sanitize_part(content)]}
                        summary_messages.append(message)
                    history_text = str(summary_messages)
                
                # Create summarization prompt that preserves important information
                focus_hint = f" Focus especially on: {focus_topic}." if focus_topic else ""
                iterative_hint = ""
                if (used_previous and cache and not cache_unverified
                        and not self._cache_already_present(
                            result, recent, [], cache)):
                    iterative_hint = f"\n\n[Previous Summary]: {cache}\n[New Activity to Add]:"
                
                prompt = (
                    "Summarise the following conversation history. Preserve verbatim: "
                    "all file paths, IDs, hashes, URLs, task references, error messages, "
                    "tool outputs, and the user's requests. Be concise but complete. "
                    f"Focus on facts and actions taken, not general conversation.{focus_hint}"
                    f"{iterative_hint}\n\n{history_text}"
                )
                
                # Call the LLM for summarization
                summary = await self.llm_summarize_fn(prompt)
                if not isinstance(summary, str) or not summary.strip():
                    # An empty summary would drop the older slice and
                    # lose its facts; degrade to the naive fallback.
                    raise ValueError("LLM summarizer returned no summary")
                
                # Add the LLM-generated summary as a system message
                summary_content = summary
                if used_previous:
                    summary_content = f"[Iterative conversation summary]\n{summary}"
                else:
                    summary_content = f"[Previous conversation summary]\n{summary}"
                if carried_unverified:
                    summary_content = (
                        "\n\n".join(carried_unverified)
                        + "\n\n" + summary_content)
                # An unverified cache is excluded from the prompt, and
                # the iterative slice may not contain its message at
                # all: carry it verbatim into the returned history
                # (provenance intact) instead of dropping its facts.
                cache_carried = bool(
                    used_previous and cache and cache_unverified
                    and cache not in summary_content
                    and not self._previous_summary_in(result + recent, cache))
                if cache_carried:
                    summary_content = cache + "\n\n" + summary_content
                summary_unverified = bool(carried_unverified) or cache_carried

                if used_previous:
                    # The replacement covers the cache when the trusted
                    # cache reached the prompt (hint, or its message in
                    # the older slice) even if the callback paraphrased
                    # it; when a substring recap suppressed the hint,
                    # coverage is unproven and the exact copy stays.
                    cache_in_prompt = bool(iterative_hint) or any(
                        self._summary_matches_cache(m, cache)
                        for m in prompt_older)
                    result = self._drop_superseded_summaries(
                        result, cache, replacement=summary_content,
                        replacement_covers=cache_in_prompt or cache_carried)
                result.append({
                    "role": "system",
                    "content": summary_content,
                    "_compacted": True,
                    **self._recap_tags(summary_unverified),
                    "_original_count": len(older),
                    "_llm_generated": True,
                    "_iterative": used_previous,
                    "_focus_topic": focus_topic
                })
                
                # Remember the summary text for the next iterative pass. The
                # global baseline is set against the *returned* list length
                # below (not len(messages)) so later passes count only new turns
                # and never drop intervening conversation from the result.
                # Bind the cache to the message actually returned when
                # unverified text was carried into it, so the next
                # iterative pass recognises its own history.
                new_summary = summary_content if summary_unverified else summary
                new_unverified = summary_unverified
                summary_written = True
            except Exception as e:
                # Fallback to naive summarization if LLM call fails
                logger.warning(f"LLM summarization failed, falling back to naive: {e}")
                new_unverified = any(
                    self._is_unverified_recap(m) for m in older) or (
                    used_previous and cache_unverified)
                result, summary_written, new_summary = \
                    self._append_naive_fallback(
                        result, recent, older,
                        "[Compacted conversation history - LLM summarization failed]",
                        cache, used_previous, cache_unverified)
        elif older:
            new_unverified = any(
                self._is_unverified_recap(m) for m in older) or (
                used_previous and cache_unverified)
            # Fallback to naive summarization if no LLM function
            result, summary_written, new_summary = \
                self._append_naive_fallback(
                    result, recent, older,
                    "[Compacted conversation history - no LLM function]",
                    cache, used_previous, cache_unverified)
        elif (used_previous and cache
                and self._previous_summary_in(messages, cache)
                and not self._previous_summary_in(result + recent, cache)):
            # No older activity: retain the previous summary instead of
            # dropping it with the older slice.
            result.append({
                "role": "system",
                "content": f"[Previous conversation summary]\n{cache}",
                "_compacted": True,
                "_iterative": True,
                **self._recap_tags(cache_unverified),
            })
            summary_written = True

        result.extend(recent)
        self._used_previous_summary = used_previous
        # Publish this call's summary only if no overlapping call
        # replaced the cache meanwhile; clobbering it would bind the
        # next pass of the other history to this summary. This call's
        # returned history is complete either way (the summary is
        # embedded in it), so a later pass can re-derive state.
        if self._previous_summary == cache:
            if new_summary is not None:
                self._previous_summary = new_summary
                self._previous_summary_unverified = new_unverified
            if summary_written:
                # Baseline for the NEXT iterative pass is the length of the
                # compacted list we return, not len(messages) of the input, so
                # subsequent passes summarize (not silently drop) new turns. The
                # baseline stops before the kept recent tail, which the summary
                # does not cover, so the next pass summarizes it once it leaves
                # the tail.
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
                "has_previous_summary": self._previous_summary is not None
            }
        }
