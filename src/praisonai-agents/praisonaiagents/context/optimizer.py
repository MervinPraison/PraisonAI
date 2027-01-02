"""
Context Optimizer for PraisonAI Agents.

Provides strategies for reducing context size when approaching limits.
"""

from praisonaiagents._logging import get_logger
from typing import Dict, List, Any, Optional, Tuple
from abc import ABC, abstractmethod
import inspect
from .models import ContextLedger, OptimizerStrategy, OptimizationResult
from .tokens import (
    _INLINE_IMAGE_TYPES,
    estimate_image_tokens,
    estimate_messages_tokens,
    estimate_tokens_heuristic,
    get_estimator,
)
from .compressor import ContextCompressor
from ..llm.model_providers import DEFAULT_MODEL, default_auxiliary_model

logger = get_logger(__name__)


def _skip_leading_tool_messages(
    messages: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Drop any leading orphaned ``role="tool"`` messages.

    A window cut can otherwise begin on a tool result whose originating
    assistant ``tool_calls`` message was trimmed off, which strict providers
    reject as an invalid transcript (Issue #3089).
    """
    start = 0
    while start < len(messages) and messages[start].get("role") == "tool":
        start += 1
    return messages[start:]


def evict_old_images(
    messages: List[Dict[str, Any]],
    max_retained_images: int = 3,
    anchor_prefix_count: int = 1,
    high_water_ratio: float = 0.90,
    low_water_ratio: float = 0.65,
    token_budget: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Evict old multimodal image parts while preserving the immutable prefix.

    Protects all leading ``role="system"`` messages plus ``anchor_prefix_count``
    non-system messages immediately following them so the KV-cache prefix stays
    intact. Any ``role="system"`` message anywhere in the transcript is also
    never modified.

    When ``token_budget`` is ``None``, enforces a rolling window retaining at
    most ``max_retained_images`` newest evictable images.

    When ``token_budget`` is provided, applies hysteresis compaction:
    - If current tokens ``<= token_budget * high_water_ratio``, performs zero
      evictions to avoid KV-cache churn.
    - Once ``> token_budget * high_water_ratio``, evicts oldest evictable
      images in chronological order until tokens drop to
      ``<= token_budget * low_water_ratio`` and retained evictable images are
      ``<= max_retained_images`` (or no evictable images remain).

    Each evicted image part is replaced with
    ``{"type": "text", "text": "[screenshot evicted — seq=<n>]"}``.

    Returns:
        Tuple of ``(updated_messages, evicted_count)``. Input messages are never
        mutated in place; untouched messages keep object identity.
    """
    if not messages:
        return [], 0

    # Compute immutable prefix boundary: leading system messages + anchor_prefix_count
    prefix_end = 0
    while prefix_end < len(messages) and messages[prefix_end].get("role") == "system":
        prefix_end += 1
    prefix_end = min(len(messages), prefix_end + max(0, int(anchor_prefix_count)))

    # Collect all image parts in chronological order; only indices >= prefix_end
    # in non-system messages are eligible for eviction.
    evictable: List[Tuple[int, int, int, Dict[str, Any]]] = []
    seq = 0
    for msg_idx, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        is_protected = msg_idx < prefix_end or msg.get("role") == "system"
        for part_idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in _INLINE_IMAGE_TYPES:
                seq += 1
                if not is_protected:
                    evictable.append((msg_idx, part_idx, seq, part))

    if not evictable:
        return list(messages), 0

    retain_cap = max(0, int(max_retained_images))
    to_evict: Dict[Tuple[int, int], int] = {}

    if token_budget is None:
        excess = len(evictable) - retain_cap
        if excess <= 0:
            return list(messages), 0
        for msg_idx, part_idx, img_seq, _part in evictable[:excess]:
            to_evict[(msg_idx, part_idx)] = img_seq
    else:
        current_tokens = estimate_messages_tokens(messages)
        high_water = int(token_budget * high_water_ratio)
        low_water = int(token_budget * low_water_ratio)
        if current_tokens <= high_water:
            return list(messages), 0
        remaining = len(evictable)
        for msg_idx, part_idx, img_seq, part in evictable:
            if current_tokens <= low_water and remaining <= retain_cap:
                break
            placeholder_text = f"[screenshot evicted — seq={img_seq}]"
            img_tokens = estimate_image_tokens(part)
            placeholder_tokens = estimate_tokens_heuristic(placeholder_text)
            to_evict[(msg_idx, part_idx)] = img_seq
            current_tokens -= max(0, img_tokens - placeholder_tokens)
            remaining -= 1

    if not to_evict:
        return list(messages), 0

    affected_msg_indices = {m_idx for m_idx, _p_idx in to_evict}
    updated: List[Dict[str, Any]] = []
    for msg_idx, msg in enumerate(messages):
        if msg_idx not in affected_msg_indices:
            updated.append(msg)
            continue
        new_msg = dict(msg)
        old_content = msg.get("content", [])
        new_content = []
        for part_idx, part in enumerate(old_content):
            evicted_seq = to_evict.get((msg_idx, part_idx))
            if evicted_seq is not None:
                new_content.append({
                    "type": "text",
                    "text": f"[screenshot evicted — seq={evicted_seq}]",
                })
            else:
                new_content.append(part)
        new_msg["content"] = new_content
        updated.append(new_msg)

    return updated, len(to_evict)


class BaseOptimizer(ABC):
    """Base class for optimization strategies."""
    
    @abstractmethod
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        """
        Optimize messages to fit within target tokens.
        
        Args:
            messages: Messages to optimize
            target_tokens: Target token count
            ledger: Current token ledger
            
        Returns:
            Tuple of (optimized_messages, OptimizationResult)
        """
        pass


class TruncateOptimizer(BaseOptimizer):
    """Truncate oldest messages strategy."""
    
    def __init__(self, preserve_system: bool = True, preserve_recent: int = 5):
        self.preserve_system = preserve_system
        self.preserve_recent = preserve_recent
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.TRUNCATE,
            )
        
        # Separate system and other messages
        system_msgs = []
        other_msgs = []
        
        for msg in messages:
            if self.preserve_system and msg.get("role") == "system":
                system_msgs.append(msg)
            else:
                other_msgs.append(msg)
        
        # Keep recent messages (skip a leading orphaned tool result).
        recent = other_msgs[-self.preserve_recent:] if other_msgs else []
        recent = _skip_leading_tool_messages(recent)
        
        result = system_msgs + recent
        
        # Continue removing until under target
        while estimate_messages_tokens(result) > target_tokens and len(result) > 1:
            for i, msg in enumerate(result):
                if msg.get("role") != "system":
                    result.pop(i)
                    break
            else:
                # Only system messages remain. Another pass cannot free space.
                break

        # The budget loop above pops the first non-system message, which can be
        # an assistant ``tool_calls`` message whose ``role="tool"`` result stays
        # behind — re-orphaning it. Re-skip leading tool results so the trimmed
        # transcript never starts on an orphaned tool message (Issue #3089).
        system_msgs = [m for m in result if m.get("role") == "system"]
        other_msgs = _skip_leading_tool_messages(
            [m for m in result if m.get("role") != "system"]
        )
        result = system_msgs + other_msgs

        optimized_tokens = estimate_messages_tokens(result)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.TRUNCATE,
            messages_removed=len(messages) - len(result),
        )


class SlidingWindowOptimizer(BaseOptimizer):
    """Keep a sliding window of recent messages."""
    
    def __init__(self, preserve_system: bool = True):
        self.preserve_system = preserve_system
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.SLIDING_WINDOW,
            )
        
        result = []
        
        # Keep system messages
        for msg in messages:
            if self.preserve_system and msg.get("role") == "system":
                result.append(msg)
        
        # Add messages from end until target reached
        non_system = [m for m in messages if m.get("role") != "system"]
        
        kept_any = False
        for msg in reversed(non_system):
            test_result = result + [msg]
            if estimate_messages_tokens(test_result) <= target_tokens:
                result.insert(len([m for m in result if m.get("role") == "system"]), msg)
                kept_any = True
            else:
                break

        # Never return an empty tail: an oversized newest message (e.g. the
        # user's current prompt) is kept rather than silently dropped.
        if not kept_any and non_system:
            result.append(non_system[-1])

        # Ensure order (skip a leading orphaned tool result in the tail).
        system_msgs = [m for m in result if m.get("role") == "system"]
        other_msgs = _skip_leading_tool_messages(
            [m for m in result if m.get("role") != "system"]
        )
        result = system_msgs + other_msgs
        
        optimized_tokens = estimate_messages_tokens(result)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.SLIDING_WINDOW,
            messages_removed=len(messages) - len(result),
        )


class PruneToolsOptimizer(BaseOptimizer):
    """Prune old tool outputs while keeping tool calls."""
    
    def __init__(
        self,
        preserve_recent: int = 5,
        max_output_chars: int = 4000,  # Increased from 500 to allow full page content
        protected_tools: Optional[List[str]] = None,
        tool_limits: Optional[Dict[str, int]] = None,  # Per-tool limits
    ):
        self.preserve_recent = preserve_recent
        self.max_output_chars = max_output_chars
        self.protected_tools = protected_tools or []
        self.tool_limits = tool_limits or {}  # {tool_name: max_chars}
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        result = []
        pruned_count = 0
        
        # Separate system and other messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]
        
        result.extend(system_msgs)
        
        # Keep recent messages intact
        boundary = max(0, len(other_msgs) - self.preserve_recent)
        older, recent = other_msgs[:boundary], other_msgs[boundary:]
        
        # Prune older tool outputs
        for msg in older:
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            # Check if this is a tool result
            if role == "tool" or msg.get("tool_call_id"):
                # Check if protected
                tool_name = msg.get("name", "")
                if tool_name in self.protected_tools:
                    result.append(msg)
                    continue
                
                # Get per-tool limit or use default
                # Normalize before comparing so an already empty result stays untouched.
                limit = max(0, self.tool_limits.get(tool_name, self.max_output_chars))
                
                # Truncate if too long (use smart format)
                if isinstance(content, str) and len(content) > limit:
                    pruned_msg = msg.copy()
                    marker = f"\n...[{len(content):,} chars, showing first/last portions]...\n"
                    remaining = limit - len(marker)
                    if remaining < 5:
                        pruned_msg["content"] = content[:limit]
                    else:
                        tail_size = min(remaining // 5, 500)
                        head = content[:remaining - tail_size]
                        pruned_msg["content"] = head + marker + content[-tail_size:]
                    pruned_msg["_pruned"] = True
                    pruned_msg["_original_length"] = len(content)
                    result.append(pruned_msg)
                    pruned_count += 1
                else:
                    result.append(msg)
            else:
                result.append(msg)
        
        result.extend(recent)
        
        optimized_tokens = estimate_messages_tokens(result)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.PRUNE_TOOLS,
            tool_outputs_pruned=pruned_count,
        )


class NonDestructiveOptimizer(BaseOptimizer):
    """
    Tag messages for exclusion without deleting them.
    
    Messages are tagged with _condense_parent and excluded from
    effective history, but can be restored on rewind.
    """
    
    def __init__(self, preserve_recent: int = 3):
        self.preserve_recent = preserve_recent
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        import uuid
        
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.NON_DESTRUCTIVE,
            )
        
        condense_id = str(uuid.uuid4())
        
        # Separate system and other messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]
        
        # Keep recent, tag older. Don't start the kept window on a tool result
        # whose assistant ``tool_calls`` message would be tagged: the effective
        # history would then begin on an orphaned tool message (Issue #3089).
        keep_start = max(0, len(other_msgs) - self.preserve_recent)
        while 0 < keep_start < len(other_msgs) and other_msgs[keep_start].get("role") == "tool":
            keep_start -= 1
        
        result = []
        tagged_count = 0
        
        # Add system messages
        result.extend(system_msgs)
        
        # Tag older messages
        for i, msg in enumerate(other_msgs):
            if i < keep_start:
                tagged_msg = msg.copy()
                if "_condense_parent" not in tagged_msg:
                    tagged_msg["_condense_parent"] = condense_id
                    tagged_count += 1
                result.append(tagged_msg)
            else:
                result.append(msg)
        
        # Calculate effective tokens (excluding tagged)
        effective_msgs = [m for m in result if "_condense_parent" not in m]
        optimized_tokens = estimate_messages_tokens(effective_msgs)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.NON_DESTRUCTIVE,
            messages_tagged=tagged_count,
        )


class SummarizeOptimizer(BaseOptimizer):
    """
    Summarize older messages using LLM or fallback to truncation.
    
    When an LLM summarize function is provided, uses it to create
    intelligent summaries. Otherwise falls back to truncation.
    """
    
    def __init__(
        self,
        preserve_recent: int = 5,
        max_summary_items: int = 10,
        llm_summarize_fn: Optional[callable] = None,
        max_summary_tokens: int = 500,
    ):
        """
        Initialize summarize optimizer.
        
        Args:
            preserve_recent: Number of recent messages to keep intact
            max_summary_items: Max items to include in fallback summary
            llm_summarize_fn: Optional function(messages) -> str for LLM summarization
            max_summary_tokens: Target token count for LLM summary
        """
        self.preserve_recent = preserve_recent
        self.max_summary_items = max_summary_items
        self.llm_summarize_fn = llm_summarize_fn
        self.max_summary_tokens = max_summary_tokens
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.SUMMARIZE,
            )
        
        # Separate system and other messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]
        
        result = list(system_msgs)
        
        # Keep a parallel group of tool results with the assistant call that
        # requested them, even when the recent window cuts through the group.
        split = max(0, len(other_msgs) - self.preserve_recent) if self.preserve_recent else 0
        while 0 < split < len(other_msgs) and other_msgs[split].get("role") == "tool":
            split -= 1
        older, recent = other_msgs[:split], other_msgs[split:]

        if older:
            # Try LLM summarization first
            summary = self._create_summary(older)
            
            if summary:
                result.append({
                    "role": "system",
                    "content": summary,
                    "_summary": True,
                    "_original_count": len(older),
                    "_llm_summarized": self.llm_summarize_fn is not None,
                })
        
        result.extend(recent)
        
        optimized_tokens = estimate_messages_tokens(result)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.SUMMARIZE,
            messages_removed=len(older),
            summary_added=bool(older),
        )
    
    def _create_summary(self, messages: List[Dict[str, Any]]) -> str:
        """Create summary using LLM or fallback to truncation."""
        if self.llm_summarize_fn:
            try:
                # Use LLM to create intelligent summary
                return "[Previous conversation summary]\n" + self.llm_summarize_fn(messages, self.max_summary_tokens)
            except Exception:
                # Fallback to truncation on error
                logger.debug("LLM summary of %d messages failed; using truncation",
                             len(messages), exc_info=True)
        
        # Fallback: Create truncated summary
        summary_parts = []
        for msg in messages[:self.max_summary_items]:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                summary_parts.append(f"[{role}]: {content[:150]}...")
        
        if summary_parts:
            return "[Previous conversation summary]\n" + "\n".join(summary_parts)
        return ""


class SummarizeToolOutputsOptimizer(BaseOptimizer):
    """
    Summarize large tool outputs using LLM before truncation.
    
    This optimizer specifically targets tool role messages with large content,
    using an LLM to create intelligent summaries that preserve key information.
    Falls back to keeping original content if LLM is unavailable or fails.
    """
    
    def __init__(
        self,
        llm_summarize_fn: Optional[callable] = None,
        max_output_tokens: int = 1000,
        min_chars_to_summarize: int = 2000,
        preserve_recent: int = 2,
        tool_summarize_limits: Optional[Dict[str, int]] = None,
    ):
        """
        Initialize tool output summarizer.
        
        Args:
            llm_summarize_fn: Function(content, max_tokens) -> summary string
            max_output_tokens: Target token count for summarized output
            min_chars_to_summarize: Default minimum chars before summarization triggers
            preserve_recent: Number of recent tool outputs to preserve intact
            tool_summarize_limits: Per-tool min_chars_to_summarize limits {tool_name: min_chars}
        """
        self.llm_summarize_fn = llm_summarize_fn
        self.max_output_tokens = max_output_tokens
        self.min_chars_to_summarize = min_chars_to_summarize
        self.preserve_recent = preserve_recent
        self.tool_summarize_limits = tool_summarize_limits or {}
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        # If already under budget or no LLM function, return as-is
        if original_tokens <= target_tokens or not self.llm_summarize_fn:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.SMART,
            )
        
        result = []
        summarized_count = 0
        
        # Find tool messages and their indices
        tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        
        # Preserve recent tool outputs (only if there are more than preserve_recent tools)
        if tool_indices and self.preserve_recent > 0 and len(tool_indices) > self.preserve_recent:
            recent_tool_indices = set(tool_indices[-self.preserve_recent:])
        else:
            recent_tool_indices = set()  # Summarize all if few tools or preserve_recent=0
        
        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            # Only process tool messages with large content
            if role == "tool" and i not in recent_tool_indices:
                # Get per-tool limit or use default
                tool_name = msg.get("name", "")
                min_chars = self.tool_summarize_limits.get(tool_name, self.min_chars_to_summarize)
                if isinstance(content, str) and len(content) >= min_chars:
                    # Try to summarize
                    try:
                        summary = self.llm_summarize_fn(content, self.max_output_tokens)
                        if summary and len(summary) < len(content):
                            summarized_msg = msg.copy()
                            summarized_msg["content"] = summary
                            summarized_msg["_summarized"] = True
                            summarized_msg["_original_length"] = len(content)
                            result.append(summarized_msg)
                            summarized_count += 1
                            continue
                    except Exception:
                        # Fallback to original on error
                        logger.debug("LLM summary of %s output (%d chars) failed; keeping original",
                                     tool_name, len(content), exc_info=True)
            
            result.append(msg)
        
        optimized_tokens = estimate_messages_tokens(result)
        
        tokens_saved = original_tokens - optimized_tokens
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=tokens_saved,
            strategy_used=OptimizerStrategy.SMART,
            tool_outputs_summarized=summarized_count,
            tokens_saved_by_summarization=tokens_saved,  # All savings from summarization
        )


class LLMSummarizeOptimizer(SummarizeOptimizer):
    """
    LLM-powered summarization optimizer.
    
    Uses the agent's LLM to create intelligent summaries of older messages,
    preserving key information while reducing token count.
    """
    
    def __init__(
        self,
        preserve_recent: int = 5,
        llm_client: Optional[Any] = None,
        model: str = DEFAULT_MODEL,
        max_summary_tokens: int = 500,
    ):
        """
        Initialize LLM summarize optimizer.
        
        Args:
            preserve_recent: Number of recent messages to keep intact
            llm_client: OpenAI-compatible client for summarization
            model: Model to use for summarization
            max_summary_tokens: Target token count for summary
        """
        self.llm_client = llm_client
        self.model = model
        
        # Create LLM summarize function if client provided
        llm_fn = self._llm_summarize if llm_client else None
        
        super().__init__(
            preserve_recent=preserve_recent,
            llm_summarize_fn=llm_fn,
            max_summary_tokens=max_summary_tokens,
        )
    
    def _llm_summarize(self, messages: List[Dict[str, Any]], max_tokens: int) -> str:
        """Use LLM to create intelligent summary."""
        if not self.llm_client:
            return ""
        
        # Build content to summarize
        content_parts = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                # Truncate very long content for summarization input
                truncated = content[:2000] if len(content) > 2000 else content
                content_parts.append(f"[{role}]: {truncated}")
        
        if not content_parts:
            return ""
        
        # Create summarization prompt
        summarize_prompt = f"""Summarize the following conversation history concisely, preserving key facts, decisions, and context. Keep the summary under {max_tokens} tokens.

Conversation:
{chr(10).join(content_parts)}

Summary:"""
        
        try:
            from ..llm.openai_client import _normalize_chat_params

            response = self.llm_client.chat.completions.create(
                **_normalize_chat_params({
                    "model": self.model,
                    "messages": [{"role": "user", "content": summarize_prompt}],
                    "max_tokens": max_tokens,
                    "temperature": 0.3,
                })
            )
            summary = response.choices[0].message.content
            return f"[AI Summary of {len(messages)} previous messages]\n{summary}"
        except Exception:
            return ""


def _is_async_client(llm: Any) -> bool:
    """True if ``llm.chat.completions`` makes async requests, as AsyncOpenAI does."""
    completions = getattr(getattr(llm, "chat", None), "completions", None)
    create = getattr(completions, "acreate", None) or getattr(completions, "create", None)
    # unwrap: the OpenAI SDK hides its ``async def`` behind a sync decorator.
    return inspect.iscoroutinefunction(inspect.unwrap(create))


class LLMContextCompressorOptimizer(BaseOptimizer):
    """
    Advanced LLM-driven context compression optimizer.
    
    Uses the dedicated ContextCompressor class to provide intelligent
    summarization with session lineage tracking. Implements the design
    from issue #1806.
    """
    
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        auxiliary_model: Optional[str] = None,
        protect_last_n_tokens: int = 20_000,
        summary_target_tokens: int = 750,
        enable_session_tracking: bool = True,
        use_accurate_tokenizer: bool = True,
    ):
        """
        Initialize LLM context compressor.
        
        Args:
            llm_client: LLM client for summarization
            auxiliary_model: Specific model for compression (e.g. "gpt-4o-mini")
            protect_last_n_tokens: Tokens to preserve at end
            summary_target_tokens: Target tokens for summary
            enable_session_tracking: Track compression lineage
            use_accurate_tokenizer: Use model-specific tokenizer if available
        """
        self.llm_client = llm_client
        self.auxiliary_model = default_auxiliary_model(auxiliary_model)
        self.protect_last_n_tokens = protect_last_n_tokens
        self.summary_target_tokens = summary_target_tokens
        
        # Initialize tokenizer
        tokenizer = get_estimator(use_accurate=use_accurate_tokenizer)
        
        # Initialize compressor
        self.compressor = ContextCompressor(
            llm=llm_client,
            tokenizer=tokenizer,
            auxiliary_model=auxiliary_model,
            enable_session_tracking=enable_session_tracking,
        )
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        """Optimize using LLM-driven context compression."""
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.SUMMARIZE,
            )
        
        try:
            # Use configured compressor with LLM (if available)
            from ..utils.async_bridge import run_coroutine_from_any_context
            if _is_async_client(self.compressor.llm):
                # An async client's connections belong to the caller's event
                # loop; using them on a temporary loop here breaks the client.
                logger.warning(
                    "optimize() cannot use an async LLM client, using a non-LLM "
                    "summary. Use `await compressor.compress()` for an LLM summary."
                )
                result = self._sync_compress(messages, target_tokens)
            else:
                try:
                    # Works both with and without a running event loop
                    result = run_coroutine_from_any_context(self.compressor.compress(
                        messages,
                        summary_target_tokens=self.summary_target_tokens,
                        protect_last_n_tokens=self.protect_last_n_tokens,
                    ))
                except Exception as e:
                    # Fallback to deterministic compression if LLM compression fails
                    logger.warning("LLM compression failed, using deterministic fallback: %s", e)
                    result = self._sync_compress(messages, target_tokens)
            
            optimized_tokens = estimate_messages_tokens(result.messages)
            
            return result.messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=optimized_tokens,
                tokens_saved=result.tokens_saved,
                strategy_used=OptimizerStrategy.SUMMARIZE,
                messages_removed=result.middle_compressed_count,
                summary_added=True,
            )
            
        except Exception:
            # Fallback to basic summarization on error
            return self._fallback_summarize(messages, target_tokens)
    
    def _sync_compress(self, messages: List[Dict[str, Any]], target_tokens: int):
        """Synchronous compression using deterministic summarization."""
        from .compressor import CompressResult
        
        # Create a sync-compatible compressor
        compressor = ContextCompressor(
            llm=None,  # No LLM for sync fallback
            enable_session_tracking=False,
        )
        
        head, middle, tail = compressor._partition_messages(
            messages, self.protect_last_n_tokens
        )
        
        if middle:
            # Create enhanced deterministic summary
            summary_text = self._create_enhanced_summary(middle)
            summary_msg = {
                "role": "system",
                "content": f"[Context Summary]\n{summary_text}",
            }
            compressed_messages = head + [summary_msg] + tail
        else:
            compressed_messages = head + tail
        
        original_tokens = estimate_messages_tokens(messages)
        final_tokens = estimate_messages_tokens(compressed_messages)
        
        return CompressResult(
            messages=compressed_messages,
            tokens_saved=max(0, original_tokens - final_tokens),
            original_tokens=original_tokens,
            final_tokens=final_tokens,
            compression_ratio=final_tokens / original_tokens if original_tokens > 0 else 1.0,
            middle_compressed_count=len(middle),
            head_preserved_count=len(head),
            tail_preserved_count=len(tail),
        )
    
    def _create_enhanced_summary(self, messages: List[Dict[str, Any]]) -> str:
        """Create enhanced deterministic summary with structure preservation."""
        summary_parts = []
        
        # Extract structured information
        tasks_completed = []
        tasks_in_progress = []
        tool_usage = {}
        file_operations = {}
        key_decisions = []
        
        for msg in messages:
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            
            if role == "tool":
                tool_name = msg.get("name", "unknown")
                tool_usage[tool_name] = tool_usage.get(tool_name, 0) + 1
                
                # Track file operations
                if isinstance(content, str):
                    import re
                    # Look for file operations
                    if "created" in content.lower() or "written" in content.lower():
                        file_matches = re.findall(r'[^\s]+\.[a-zA-Z]{1,4}', content)
                        for file_match in file_matches:
                            file_operations[file_match] = "created/modified"
                    elif "read" in content.lower() or "found" in content.lower():
                        file_matches = re.findall(r'[^\s]+\.[a-zA-Z]{1,4}', content)
                        for file_match in file_matches:
                            if file_match not in file_operations:
                                file_operations[file_match] = "read"
            
            elif role == "assistant" and isinstance(content, str):
                # Extract task completions and decisions
                content_lower = content.lower()
                if any(completion in content_lower for completion in 
                       ["completed", "finished", "done", "successfully"]):
                    tasks_completed.append(content[:150] + "..." if len(content) > 150 else content)
                elif any(in_progress in content_lower for in_progress in 
                         ["working on", "starting", "will now", "let me", "i'll"]):
                    tasks_in_progress.append(content[:150] + "..." if len(content) > 150 else content)
                
                if any(decision in content_lower for decision in 
                       ["decided", "chosen", "will use", "approach"]):
                    key_decisions.append(content[:100] + "..." if len(content) > 100 else content)
        
        # Build structured summary
        summary_parts.append(f"**Conversation Summary** ({len(messages)} messages compressed)")
        
        if tasks_completed:
            summary_parts.append("**Completed Tasks:**")
            for i, task in enumerate(tasks_completed[:3], 1):  # Limit to 3
                summary_parts.append(f"  {i}. {task}")
        
        if tasks_in_progress:
            summary_parts.append("**In Progress:**")
            for task in tasks_in_progress[:2]:  # Limit to 2
                summary_parts.append(f"  • {task}")
        
        if tool_usage:
            tool_list = [f"{tool}({count})" for tool, count in tool_usage.items()]
            summary_parts.append(f"**Tools Used:** {', '.join(tool_list)}")
        
        if file_operations:
            files_summary = []
            for file, op in list(file_operations.items())[:5]:  # Limit to 5 files
                files_summary.append(f"{file} ({op})")
            summary_parts.append(f"**Files:** {', '.join(files_summary)}")
        
        if key_decisions:
            summary_parts.append("**Key Decisions:**")
            for decision in key_decisions[:2]:  # Limit to 2
                summary_parts.append(f"  • {decision}")
        
        return "\n".join(summary_parts)
    
    def _fallback_summarize(self, messages: List[Dict[str, Any]], target_tokens: int) -> tuple:
        """Ultimate fallback using existing summarization."""
        fallback = SummarizeOptimizer(
            preserve_recent=5,
            llm_summarize_fn=None,  # Use deterministic summary
        )
        return fallback.optimize(messages, target_tokens)


class SmartOptimizer(BaseOptimizer):
    """
    Smart optimization combining multiple strategies.
    
    Applies strategies in order:
    1. Summarize tool outputs (if LLM available and smart_tool_summarize=True)
    2. Prune tool outputs (fallback truncation)
    3. Sliding window
    4. Summarize conversation if still over
    """
    
    def __init__(
        self,
        preserve_recent: int = 5,
        protected_tools: Optional[List[str]] = None,
        tool_limits: Optional[Dict[str, int]] = None,
        llm_summarize_fn: Optional[callable] = None,
        smart_tool_summarize: bool = True,
        tool_summarize_limits: Optional[Dict[str, int]] = None,
        max_retained_images: Optional[int] = None,
    ):
        self.preserve_recent = preserve_recent
        self.protected_tools = protected_tools or []
        self.tool_limits = tool_limits or {}
        self.smart_tool_summarize = smart_tool_summarize
        self.tool_summarize_limits = tool_summarize_limits or {}
        self.max_retained_images = max_retained_images
        
        # Tool output summarization (LLM-powered, applied first when available)
        self._summarize_tools = SummarizeToolOutputsOptimizer(
            llm_summarize_fn=llm_summarize_fn if smart_tool_summarize else None,
            preserve_recent=preserve_recent,
            tool_summarize_limits=tool_summarize_limits,
        )
        self._prune = PruneToolsOptimizer(
            preserve_recent=preserve_recent,
            protected_tools=protected_tools,
            tool_limits=tool_limits,
        )
        self._window = SlidingWindowOptimizer()
        self._summarize = SummarizeOptimizer(
            preserve_recent=preserve_recent,
            llm_summarize_fn=llm_summarize_fn,
        )
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> tuple:
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.SMART,
            )

        # Step 0 (opt-in): Evict old multimodal images before pruning/summarizing text
        working_messages = messages
        if self.max_retained_images is not None:
            working_messages, evicted_images = evict_old_images(
                working_messages,
                max_retained_images=self.max_retained_images,
            )
            if evicted_images > 0:
                after_evict_tokens = estimate_messages_tokens(working_messages)
                if after_evict_tokens <= target_tokens:
                    return working_messages, OptimizationResult(
                        original_tokens=original_tokens,
                        optimized_tokens=after_evict_tokens,
                        tokens_saved=original_tokens - after_evict_tokens,
                        strategy_used=OptimizerStrategy.SMART,
                    )

        # Step 1: Summarize tool outputs (LLM-powered, if available)
        tool_summarized_count = 0
        tokens_saved_by_summarization = 0
        if self._summarize_tools.llm_summarize_fn:
            result, tool_summary_result = self._summarize_tools.optimize(working_messages, target_tokens, ledger)
            tool_summarized_count = tool_summary_result.tool_outputs_summarized
            tokens_saved_by_summarization = tool_summary_result.tokens_saved_by_summarization
            
            if estimate_messages_tokens(result) <= target_tokens:
                return result, OptimizationResult(
                    original_tokens=original_tokens,
                    optimized_tokens=tool_summary_result.optimized_tokens,
                    tokens_saved=original_tokens - tool_summary_result.optimized_tokens,
                    strategy_used=OptimizerStrategy.SMART,
                    tool_outputs_summarized=tool_summarized_count,
                    tokens_saved_by_summarization=tokens_saved_by_summarization,
                )
        else:
            result = working_messages
        
        # Step 2: Prune tool outputs (fallback truncation)
        result, prune_result = self._prune.optimize(result, target_tokens, ledger)
        tokens_saved_by_truncation = prune_result.tokens_saved
        
        if estimate_messages_tokens(result) <= target_tokens:
            return result, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=prune_result.optimized_tokens,
                tokens_saved=original_tokens - prune_result.optimized_tokens,
                strategy_used=OptimizerStrategy.SMART,
                tool_outputs_summarized=tool_summarized_count,
                tool_outputs_pruned=prune_result.tool_outputs_pruned,
                tokens_saved_by_summarization=tokens_saved_by_summarization,
                tokens_saved_by_truncation=tokens_saved_by_truncation,
            )
        
        # Step 3: Sliding window
        result, window_result = self._window.optimize(result, target_tokens, ledger)
        
        if estimate_messages_tokens(result) <= target_tokens:
            return result, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=window_result.optimized_tokens,
                tokens_saved=original_tokens - window_result.optimized_tokens,
                strategy_used=OptimizerStrategy.SMART,
                tool_outputs_pruned=prune_result.tool_outputs_pruned,
                messages_removed=window_result.messages_removed,
            )
        
        # Step 4: Summarize conversation
        result, summary_result = self._summarize.optimize(result, target_tokens, ledger)
        
        optimized_tokens = estimate_messages_tokens(result)
        
        return result, OptimizationResult(
            original_tokens=original_tokens,
            optimized_tokens=optimized_tokens,
            tokens_saved=original_tokens - optimized_tokens,
            strategy_used=OptimizerStrategy.SMART,
            tool_outputs_summarized=tool_summarized_count,
            tool_outputs_pruned=prune_result.tool_outputs_pruned,
            tokens_saved_by_summarization=tokens_saved_by_summarization,
            tokens_saved_by_truncation=tokens_saved_by_truncation,
            messages_removed=window_result.messages_removed + summary_result.messages_removed,
            summary_added=summary_result.summary_added,
        )


class ConversationOptimizer(BaseOptimizer):
    """
    Conversation-aware compaction optimizer using intelligent analysis.
    
    Uses conversation analysis to understand context and create
    structured summaries that preserve conversation continuity.
    Implements the conversation compaction strategy from AGENTS.md.
    """
    
    def __init__(
        self,
        llm_analyze_fn: Optional[callable] = None,
        min_compaction_ratio: float = 0.3,
        analyzer_strategy: str = "hybrid",
        preserve_recent: int = 5,
        llm_summarize_fn: Optional[callable] = None,
    ):
        """
        Initialize conversation optimizer.
        
        Args:
            llm_analyze_fn: Optional LLM function for conversation analysis
            min_compaction_ratio: Minimum compression ratio to attempt compaction
            analyzer_strategy: Strategy for conversation analysis ("hybrid", "rule_based", "keyword")
            preserve_recent: Number of recent messages to keep intact
            llm_summarize_fn: Optional LLM function for summarization
        """
        self.llm_analyze_fn = llm_analyze_fn
        self.min_compaction_ratio = min_compaction_ratio
        self.analyzer_strategy = analyzer_strategy
        self.preserve_recent = preserve_recent
        self.llm_summarize_fn = llm_summarize_fn
        
        # Lazy load conversation implementations
        self._analyzer = None
        self._compactor = None
    
    def optimize(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        ledger: Optional[ContextLedger] = None,
    ) -> Tuple[List[Dict[str, Any]], OptimizationResult]:
        """
        Optimize using conversation-aware compaction.
        
        Args:
            messages: Messages to optimize
            target_tokens: Target token count
            ledger: Optional context ledger (unused)
            
        Returns:
            Tuple of (optimized_messages, OptimizationResult)
        """
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=original_tokens,
                tokens_saved=0,
                strategy_used=OptimizerStrategy.CONVERSATION,
            )
        
        # Check if compaction ratio would be meaningful
        target_ratio = target_tokens / original_tokens
        if target_ratio > (1 - self.min_compaction_ratio):
            # Not enough reduction needed, fall back to smart optimizer
            fallback = SmartOptimizer(preserve_recent=self.preserve_recent)
            return fallback.optimize(messages, target_tokens, ledger)
        
        try:
            # Lazy load conversation components
            if self._analyzer is None:
                self._load_conversation_components()
            
            # Perform conversation compaction
            compacted_messages, _ = self._compactor.compact_conversation(
                messages=messages,
                target_tokens=target_tokens,
                preserve_recent=self.preserve_recent
            )
            
            optimized_tokens = estimate_messages_tokens(compacted_messages)
            
            return compacted_messages, OptimizationResult(
                original_tokens=original_tokens,
                optimized_tokens=optimized_tokens,
                tokens_saved=original_tokens - optimized_tokens,
                strategy_used=OptimizerStrategy.CONVERSATION,
                summary_added=len(compacted_messages) != len(messages),
            )
            
        except Exception as e:
            # Fall back to smart optimizer on any error
            logger.warning(
                "ConversationOptimizer compaction failed, falling back to SmartOptimizer: %s", 
                str(e)
            )
            fallback = SmartOptimizer(preserve_recent=self.preserve_recent)
            return fallback.optimize(messages, target_tokens, ledger)
    
    def _load_conversation_components(self):
        """Lazy load conversation analysis and compaction components."""
        # Import conversation implementations (lazy to avoid circular imports)
        from .conversation import HybridConversationAnalyzer, IntelligentConversationCompactor
        
        # Initialize analyzer
        self._analyzer = HybridConversationAnalyzer(
            llm_analyze_fn=self.llm_analyze_fn,
            fallback_strategy=self.analyzer_strategy if self.analyzer_strategy != "hybrid" else "rule_based"
        )
        
        # Initialize compactor
        self._compactor = IntelligentConversationCompactor(
            analyzer=self._analyzer,
            llm_summarize_fn=self.llm_summarize_fn,
            min_compaction_ratio=self.min_compaction_ratio,
        )


# Strategy registry
OPTIMIZER_REGISTRY: Dict[OptimizerStrategy, type] = {
    OptimizerStrategy.TRUNCATE: TruncateOptimizer,
    OptimizerStrategy.SLIDING_WINDOW: SlidingWindowOptimizer,
    OptimizerStrategy.PRUNE_TOOLS: PruneToolsOptimizer,
    OptimizerStrategy.NON_DESTRUCTIVE: NonDestructiveOptimizer,
    OptimizerStrategy.SUMMARIZE: SummarizeOptimizer,
    OptimizerStrategy.CONVERSATION: ConversationOptimizer,
    OptimizerStrategy.SMART: SmartOptimizer,
}

# LLM summarizers available separately (not in registry as they need client)
LLM_SUMMARIZE_OPTIMIZER = LLMSummarizeOptimizer
LLM_CONTEXT_COMPRESSOR_OPTIMIZER = LLMContextCompressorOptimizer


def get_optimizer(
    strategy: OptimizerStrategy,
    **kwargs
) -> BaseOptimizer:
    """
    Get an optimizer instance for a strategy.
    
    Args:
        strategy: Optimization strategy
        **kwargs: Strategy-specific arguments
        
    Returns:
        Optimizer instance
    """
    optimizer_class = OPTIMIZER_REGISTRY.get(strategy, SmartOptimizer)

    # Optimizers do not share a constructor signature. Callers (e.g. the
    # ContextManager) pass the union of every optimizer's kwargs, so filter to
    # the ones this class actually accepts; otherwise all but SmartOptimizer
    # raise TypeError and context management is silently disabled upstream.
    import inspect
    params = inspect.signature(optimizer_class.__init__).parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if not accepts_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return optimizer_class(**kwargs)


def get_effective_history(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Get effective history excluding tagged messages.
    
    Filters out messages with _condense_parent tags.
    
    Args:
        messages: Full message history
        
    Returns:
        Effective messages for API calls
    """
    return [m for m in messages if "_condense_parent" not in m]
