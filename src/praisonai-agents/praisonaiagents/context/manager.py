"""
Context Manager Facade for PraisonAI Agents.

Provides a unified interface for context management:
- Budgeting and allocation
- Token estimation with validation
- Composition within limits
- Optimization with benefit checking
- Monitoring with snapshot hooks
- Multi-agent orchestration support
- Optimization history tracking

This is the main entry point for context management in both SDK and CLI.
"""

import hashlib
import json
from praisonaiagents._logging import get_logger

logger = get_logger(__name__)
import threading
import atexit
from typing import Dict, List, Any, Optional, Literal, Callable, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum
from ..llm.model_providers import DEFAULT_MODEL

from .models import (
    ContextLedger, BudgetAllocation, OptimizerStrategy, OptimizationResult,
    ContextConfig as ManagerConfig  # Deprecated alias for backward compatibility
)
from .tokens import (
    ASCII_TOKENS_PER_CHAR, MESSAGE_ARRAY_OVERHEAD,
    estimate_tokens_heuristic, estimate_messages_tokens, estimate_message_tokens,
)
from .budgeter import ContextBudgeter
from .ledger import ContextLedgerManager, MultiAgentLedger
from .optimizer import get_optimizer, _skip_leading_tool_messages
from .monitor import ContextMonitor, MultiAgentMonitor


def _fit_tool_output(content: str, budget: int) -> str:
    """Keep head, truncation marker, and tail within ``budget`` heuristic tokens."""
    marker = f"\n...[{len(content):,} chars, showing first/last portions]...\n"
    if estimate_tokens_heuristic(marker) <= budget:
        # Both head and tail grow monotonically with ``keep``, and
        # ``keep <= len(content) - 1`` prevents head/tail overlap.
        low, high = 0, len(content) - 1
        best = None
        while low <= high:
            keep = (low + high) // 2
            tail_size = min(keep // 5, 1000)
            head = content[: keep - tail_size]
            tail = content[-tail_size:] if tail_size > 0 else ""
            candidate = f"{head}{marker}{tail}"
            if estimate_tokens_heuristic(candidate) <= budget:
                best = (keep, candidate)
                low = keep + 1
            else:
                high = keep - 1
        if best is not None and best[0] > 0:
            return best[1]

    # Marker alone exhausts budget or leaves no room for any content.
    low, high = 0, len(content)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tokens_heuristic(content[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return content[:low]


def _fit_user_message(msg: Dict[str, Any], budget: int) -> Optional[Dict[str, Any]]:
    """Keep both ends of each long text, including the marker and metadata in the estimate."""
    content = msg["content"]

    def cut(text: str, keep: int) -> str:
        marker = f"\n...[{len(text):,} chars, showing first/last portions]...\n"
        if len(text) <= keep + len(marker):
            return text
        tail = max(1, min(keep // 10, 100))
        return text[:keep - tail] + marker + text[-tail:]

    # Grow the head and tail without overlap. Each extra character can only
    # increase the heuristic cost, even when the prompt mixes scripts.
    low, high = 2, int(budget / ASCII_TOKENS_PER_CHAR)
    best = None
    while low <= high:
        keep = (low + high) // 2
        candidate = {**msg, "content": cut(content, keep) if isinstance(content, str) else [
            {**part, "text": cut(part["text"], keep)}
            if isinstance(part, dict) and isinstance(part.get("text"), str) else part
            for part in content
        ]}
        if estimate_message_tokens(candidate) <= budget:
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    return best


class SessionDeduplicationCache:
    """
    Thread-safe session-level content deduplication cache.
    
    Tracks content hashes across all agents in a workflow session
    to prevent duplicate content from being sent to LLM.
    """
    
    def __init__(self, max_size: int = 1000):
        """
        Initialize session deduplication cache.
        
        Args:
            max_size: Maximum number of hashes to cache (LRU eviction)
        """
        self._cache: Dict[str, object] = {}  # hash -> owner
        self._lock = threading.Lock()
        self._max_size = max_size
        self._stats = {"duplicates_prevented": 0, "tokens_saved": 0}
    
    def check_and_add(self, content_hash: str, agent_name: object, tokens: int = 0) -> bool:
        """
        Check whether this hash was registered by another owner.
        
        Args:
            content_hash: Hash of the content
            agent_name: Identity of the owner adding this content
            tokens: Estimated tokens in this content
            
        Returns:
            True if another owner registered the hash, False otherwise
        """
        return self._check_and_add(content_hash, agent_name, tokens, count_hit=True)

    def _record_savings(self, count: int, tokens: int) -> None:
        with self._lock:
            self._stats["duplicates_prevented"] += count
            self._stats["tokens_saved"] += tokens

    def _check_and_add(self, content_hash, agent_name, tokens, *, count_hit):
        with self._lock:
            owner = self._cache.get(content_hash)
            if owner is not None and owner != agent_name:
                if count_hit:
                    self._stats["duplicates_prevented"] += 1
                    self._stats["tokens_saved"] += tokens
                return True  # Duplicate from another agent

            if owner is None:
                # LRU eviction if at capacity
                if not self._max_size:
                    return False
                if len(self._cache) >= self._max_size:
                    # Remove oldest entry
                    oldest_key = next(iter(self._cache))
                    del self._cache[oldest_key]
            else:
                # Refresh recency when the same agent re-sees its own history
                del self._cache[content_hash]

            self._cache[content_hash] = agent_name
            return False  # New content (or already owned by this agent)
    
    def get_stats(self) -> Dict[str, int]:
        """Get deduplication statistics."""
        with self._lock:
            return self._stats.copy()
    
    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
            self._stats = {"duplicates_prevented": 0, "tokens_saved": 0}


class EstimationMode(str, Enum):
    """Token estimation modes."""
    HEURISTIC = "heuristic"
    ACCURATE = "accurate"
    VALIDATED = "validated"

class ContextShareMode(str, Enum):
    """How context is shared between agents."""
    NONE = "none"
    SUMMARY = "summary"
    FULL = "full"

class ToolShareMode(str, Enum):
    """How tools are shared between agents."""
    NONE = "none"
    SAFE = "safe"
    FULL = "full"

class OptimizationEventType(str, Enum):
    """Types of optimization events."""
    NORMALIZE = "normalize"
    CAP_OUTPUTS = "cap_outputs"
    PRUNE_TOOLS = "prune_tools"
    SLIDING_WINDOW = "sliding_window"
    SUMMARIZE = "summarize"
    BENEFIT_CHECK = "benefit_check"
    REVERT = "revert"
    SNAPSHOT = "snapshot"
    OVERFLOW_DETECTED = "overflow_detected"
    AUTO_COMPACT = "auto_compact"

@dataclass
class ContextPolicy:
    """
    Policy for context sharing during agent handoffs.
    
    Controls how context is passed between agents in multi-agent scenarios.
    """
    share: bool = False
    share_mode: ContextShareMode = ContextShareMode.NONE
    max_tokens: int = 0  # 0 = no limit
    tools_share: ToolShareMode = ToolShareMode.NONE
    preserve_system: bool = True
    preserve_recent_turns: int = 3
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "share": self.share,
            "share_mode": self.share_mode.value,
            "max_tokens": self.max_tokens,
            "tools_share": self.tools_share.value,
            "preserve_system": self.preserve_system,
            "preserve_recent_turns": self.preserve_recent_turns,
        }

@dataclass
class OptimizationEvent:
    """Record of an optimization event."""
    timestamp: str
    event_type: OptimizationEventType
    strategy: Optional[str] = None
    tokens_before: int = 0
    tokens_after: int = 0
    tokens_saved: int = 0
    messages_affected: int = 0
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event_type": self.event_type.value,
            "strategy": self.strategy,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_saved": self.tokens_saved,
            "messages_affected": self.messages_affected,
            "details": self.details,
        }

@dataclass
class EstimationMetrics:
    """Metrics for token estimation accuracy."""
    heuristic_estimate: int = 0
    accurate_estimate: int = 0
    error_pct: float = 0.0
    estimator_used: EstimationMode = EstimationMode.HEURISTIC
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "heuristic_estimate": self.heuristic_estimate,
            "accurate_estimate": self.accurate_estimate,
            "error_pct": self.error_pct,
            "estimator_used": self.estimator_used.value,
        }

@dataclass
class PerToolBudget:
    """Per-tool token budget configuration."""
    tool_name: str
    max_output_tokens: int = 10000
    protected: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class SnapshotHookData:
    """Data captured at LLM call boundary for exact snapshot."""
    timestamp: str
    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]
    message_hash: str
    tools_hash: str
    ledger: Optional[ContextLedger] = None
    budget: Optional[BudgetAllocation] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "message_count": len(self.messages),
            "tools_count": len(self.tools),
            "message_hash": self.message_hash,
            "tools_hash": self.tools_hash,
            "ledger": self.ledger.to_dict() if self.ledger else None,
            "budget": self.budget.to_dict() if self.budget else None,
        }

class ContextManager:
    """
    Unified facade for context management.
    
    Orchestrates budgeting, composition, optimization, and monitoring.
    Provides hooks for exact LLM boundary snapshots.
    Tracks optimization history for debugging.
    
    Example:
        manager = ContextManager(model="gpt-4o")
        
        # Process messages before LLM call
        result = manager.process(
            messages=messages,
            system_prompt=system_prompt,
            tools=tools,
        )
        
        # Get optimized messages
        optimized_messages = result["messages"]
        
        # Check if optimization occurred
        if result["optimized"]:
            print(f"Saved {result['tokens_saved']} tokens")
    """
    
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        config: Optional[ManagerConfig] = None,
        session_id: str = "",
        agent_name: str = "",
        session_cache: Optional[SessionDeduplicationCache] = None,
        llm_summarize_fn: Optional[Callable] = None,
    ):
        """
        Initialize context manager.
        
        Args:
            model: Model name for budget calculation
            config: Manager configuration
            session_id: Session identifier
            agent_name: Agent name for monitoring
            session_cache: Shared session cache for cross-agent deduplication
            llm_summarize_fn: Optional LLM function for intelligent summarization
        """
        self.model = model
        self.config = config or ManagerConfig.from_env()
        self.session_id = session_id
        self.agent_name = agent_name
        
        # LLM summarization function (auto-wired from agent when llm_summarize=True)
        self._llm_summarize_fn = llm_summarize_fn
        
        # Session-level deduplication cache (shared across agents in workflow)
        self._session_cache = session_cache
        self._session_cache_owner = object()
        
        # Core components
        self._budgeter = ContextBudgeter(
            model=model,
            output_reserve=self.config.output_reserve,
        )
        self._ledger = ContextLedgerManager(agent_id=agent_name)
        self._monitor = ContextMonitor(
            enabled=self.config.monitor_enabled,
            path=self.config.monitor_path,
            format=self.config.monitor_format,
            frequency=self.config.monitor_frequency,
            redact_sensitive=self.config.redact_sensitive,
        )
        
        # Budget allocation
        self._budget = self._budgeter.allocate()
        # The fixed segment budgets total ~27k tokens, so the dynamic history
        # remainder is 0 for small-window models. Floor it at history_ratio.
        history_floor = int(self._budget.usable * self.config.history_ratio)
        if self._budget.history_budget < history_floor:
            self._budget.history = history_floor
        self._ledger.set_budget(self._budget)
        
        # Optimization history
        self._history: List[OptimizationEvent] = []
        self._max_history = 100
        
        # Estimation metrics
        self._estimation_metrics: Optional[EstimationMetrics] = None
        
        # Snapshot hook data
        self._last_snapshot_hook: Optional[SnapshotHookData] = None
        self._snapshot_callbacks: List[Callable[[SnapshotHookData], None]] = []
        
        # Async write buffer
        self._async_buffer: List[Tuple[Path, str]] = []
        self._async_lock = threading.Lock()
        self._async_thread: Optional[threading.Thread] = None
        
        # Register exit handler for async flush
        if self.config.monitor_write_mode == "async":
            atexit.register(self._flush_async_writes)
        
        # Message hash cache for estimation
        self._estimation_cache: Dict[str, int] = {}
        self._cache_max_size = 1000
    
    def process(
        self,
        messages: List[Dict[str, Any]],
        system_prompt: str = "",
        tools: Optional[List[Dict[str, Any]]] = None,
        trigger: Literal["turn", "tool_call", "manual", "overflow"] = "turn",
    ) -> Dict[str, Any]:
        """
        Process messages through the context pipeline.
        
        Applies budgeting, optimization, and monitoring.
        
        Args:
            messages: Conversation messages
            system_prompt: System prompt content
            tools: Tool schemas
            trigger: What triggered this processing
            
        Returns:
            Dict with processed messages and metadata
        """
        tools = tools or []
        
        # Track segments
        self._ledger.reset()
        if system_prompt:
            self._ledger.track_system_prompt(system_prompt)
        if tools:
            self._ledger.track_tools(tools)
        self._ledger.track_history(messages)
        
        # Check for overflow
        utilization = self._ledger.get_utilization()
        needs_optimization = utilization >= self.config.compact_threshold
        
        result = {
            "messages": messages,
            "optimized": False,
            "tokens_before": self._ledger.get_total(),
            "tokens_after": self._ledger.get_total(),
            "tokens_saved": 0,
            "utilization": utilization,
            "warnings": self._ledger.get_warnings(),
            "optimization_result": None,
        }
        
        # Log overflow detection
        if needs_optimization:
            self._add_history_event(
                OptimizationEventType.OVERFLOW_DETECTED,
                tokens_before=result["tokens_before"],
                details={"utilization": utilization, "threshold": self.config.compact_threshold},
            )
        
        # Record shared history even for fitting requests. Count savings only
        # when the deduplicated candidate is actually sent to the model.
        session_savings: List[int] = []
        candidate = self._deduplicate_messages(messages, session_savings=session_savings)
        if self.config.auto_compact and needs_optimization:
            before_dedup = estimate_messages_tokens(messages)
            after_dedup = estimate_messages_tokens(candidate)
            target = self._budget.history_budget
            opt_result = None
            dedup_fits = after_dedup < before_dedup and after_dedup <= target
            if dedup_fits:
                optimized_messages = candidate
            else:
                optimized_messages, opt_result = self._optimize_with_benefit_check(candidate, target)

            if dedup_fits or (opt_result and opt_result.tokens_saved > 0):
                if after_dedup < before_dedup:
                    self._add_history_event(
                        OptimizationEventType.CAP_OUTPUTS,
                        tokens_before=before_dedup,
                        tokens_after=after_dedup,
                        tokens_saved=before_dedup - after_dedup,
                        details={"reason": "deduplication", "messages_removed": len(messages) - len(candidate)},
                    )
                    if self._session_cache and session_savings:
                        self._session_cache._record_savings(len(session_savings), sum(session_savings))
                result["messages"] = optimized_messages
                result["optimized"] = True
                result["optimization_result"] = opt_result

                self._ledger.track_history(optimized_messages)
                result["tokens_after"] = self._ledger.get_total()
                result["tokens_saved"] = result["tokens_before"] - result["tokens_after"]
                result["utilization"] = self._ledger.get_utilization()
                result["warnings"] = self._ledger.get_warnings()

        # Pre-optimization snapshot
        if self.config.snapshot_timing in ("pre_optimization", "both"):
            self._take_snapshot(messages, tools, trigger, "pre_optimization")
        
        # Post-optimization snapshot
        if self.config.snapshot_timing in ("post_optimization", "both"):
            self._take_snapshot(result["messages"], tools, trigger, "post_optimization")
        
        return result
    
    def _optimize_with_benefit_check(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
    ) -> Tuple[List[Dict[str, Any]], Optional[OptimizationResult]]:
        """
        Optimize with benefit checking to prevent token inflation.
        
        Args:
            messages: Messages to optimize
            target_tokens: Target token count
            
        Returns:
            Tuple of (optimized_messages, result)
        """
        original_tokens = estimate_messages_tokens(messages)
        
        if original_tokens <= target_tokens:
            return messages, None
        
        # Get optimizer with LLM summarization if configured
        optimizer_kwargs = {
            "preserve_recent": self.config.keep_recent_turns,
            "protected_tools": self.config.protected_tools,
            "llm_summarize_fn": self._llm_summarize_fn if self.config.llm_summarize else None,
            "smart_tool_summarize": self.config.smart_tool_summarize,
            "tool_summarize_limits": self.config.tool_summarize_limits,
        }
        
        # Add conversation compaction parameters for CONVERSATION strategy
        if self.config.strategy.value == "conversation":
            optimizer_kwargs.update({
                "llm_analyze_fn": self._llm_summarize_fn if self.config.conversation_compaction else None,
                "min_compaction_ratio": self.config.conversation_min_compaction_ratio,
                "analyzer_strategy": self.config.conversation_analyzer_strategy,
            })
        
        optimizer = get_optimizer(self.config.strategy, **optimizer_kwargs)
        
        # Try optimization
        optimized, result = optimizer.optimize(messages, target_tokens, self._ledger.get_ledger())

        # Invariant: never send a request without the current user prompt.
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), None)
        if last_user is not None and not any(
            m.get("role") == "user" and m.get("content") == last_user.get("content")
            for m in optimized
        ):
            self._add_history_event(
                OptimizationEventType.REVERT,
                tokens_before=result.optimized_tokens,
                tokens_after=original_tokens,
                details={"reason": "dropped_latest_user_message"},
            )
            return messages, None

        # Benefit check
        min_gain = self.config.compression_min_gain_pct / 100.0
        actual_gain = (original_tokens - result.optimized_tokens) / original_tokens if original_tokens > 0 else 0
        
        self._add_history_event(
            OptimizationEventType.BENEFIT_CHECK,
            strategy=self.config.strategy.value,
            tokens_before=original_tokens,
            tokens_after=result.optimized_tokens,
            tokens_saved=result.tokens_saved,
            details={
                "min_gain_required": min_gain,
                "actual_gain": actual_gain,
                "beneficial": actual_gain >= min_gain,
            },
        )
        
        if actual_gain < min_gain:
            # Not beneficial - revert
            self._add_history_event(
                OptimizationEventType.REVERT,
                tokens_before=result.optimized_tokens,
                tokens_after=original_tokens,
                details={"reason": "compression_not_beneficial"},
            )
            return messages, None
        
        # Log successful optimization
        self._add_history_event(
            OptimizationEventType.AUTO_COMPACT,
            strategy=self.config.strategy.value,
            tokens_before=original_tokens,
            tokens_after=result.optimized_tokens,
            tokens_saved=result.tokens_saved,
            messages_affected=result.messages_removed,
        )
        
        return optimized, result
    
    def _deduplicate_messages(
        self,
        messages: List[Dict[str, Any]],
        *,
        session_savings: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Remove duplicate content from messages.
        
        Detects and removes messages with identical content hashes,
        keeping only the most recent occurrence. Preserves message order.
        The latest user message is never removed.
        Uses session-level cache for cross-agent deduplication if available.

        Args:
            messages: List of messages to deduplicate

        Returns:
            Deduplicated list of messages
        """
        if not messages:
            return messages

        seen_hashes: set = set()
        result: List[Dict[str, Any]] = []
        last_user_idx = next(
            (i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "user"),
            -1,
        )

        # Walk newest-to-oldest so the latest occurrence is the one kept.
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            role = msg.get("role", "")
            content = msg.get("content", "")
            
            # Tool results must remain paired with their calls, even if identical.
            if role in ("system", "tool"):
                result.append(msg)
                continue
            
            # Always keep assistant messages with tool_calls (they're actions)
            if role == "assistant" and msg.get("tool_calls"):
                result.append(msg)
                continue
            
            # For user/assistant content, check for duplicates
            if isinstance(content, str) and len(content) > 100:
                # Hash the whole content: a shared prefix is not a duplicate.
                content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]

                # The current prompt is always kept.
                if idx == last_user_idx:
                    if self._session_cache:
                        # Register for cross-agent dedup, but never skip it here.
                        self._session_cache._check_and_add(
                            content_hash, self._session_cache_owner, 0, count_hit=False
                        )
                    seen_hashes.add(content_hash)
                    result.append(msg)
                    continue

                # Check local seen hashes first
                if content_hash in seen_hashes:
                    logger.debug(f"[Context] Dedup: skipping local duplicate (hash={content_hash[:8]}, agent={self.agent_name})")
                    continue
                
                # Check session-level cache for cross-agent deduplication
                if self._session_cache:
                    tokens = estimate_message_tokens(msg)
                    if self._session_cache._check_and_add(
                        content_hash, self._session_cache_owner, tokens, count_hit=session_savings is None
                    ):
                        if session_savings is not None:
                            session_savings.append(tokens)
                        # Duplicate found in session cache - skip
                        logger.debug(f"[Context] Dedup: skipping session duplicate (hash={content_hash[:8]}, agent={self.agent_name}, tokens={tokens})")
                        continue
                
                seen_hashes.add(content_hash)

            result.append(msg)

        result.reverse()
        return result
    
    def _take_snapshot(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        trigger: str,
        timing: str,
    ) -> None:
        """Take a context snapshot."""
        if not self._monitor.enabled:
            return
        
        self._monitor.snapshot(
            ledger=self._ledger.get_ledger(),
            budget=self._budget,
            messages=messages,
            session_id=self.session_id,
            agent_name=self.agent_name,
            model_name=self.model,
            trigger=trigger,
        )
        
        self._add_history_event(
            OptimizationEventType.SNAPSHOT,
            details={"timing": timing, "trigger": trigger},
        )
    
    def capture_llm_boundary(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> SnapshotHookData:
        """
        Capture exact state at LLM call boundary.
        
        Call this immediately before sending to LLM to get exact snapshot.
        
        Args:
            messages: Exact messages being sent
            tools: Exact tool schemas being sent
            
        Returns:
            SnapshotHookData with hashes for verification
        """
        # Compute hashes
        messages_json = json.dumps(messages, sort_keys=True, default=str)
        tools_json = json.dumps(tools, sort_keys=True, default=str)
        
        message_hash = hashlib.sha256(messages_json.encode()).hexdigest()[:16]
        tools_hash = hashlib.sha256(tools_json.encode()).hexdigest()[:16]
        
        from datetime import timezone
        hook_data = SnapshotHookData(
            timestamp=datetime.now(tz=timezone.utc).isoformat().replace('+00:00', 'Z'),
            messages=messages,
            tools=tools,
            message_hash=message_hash,
            tools_hash=tools_hash,
            ledger=self._ledger.get_ledger(),
            budget=self._budget,
        )
        
        self._last_snapshot_hook = hook_data
        
        # Call registered callbacks
        for callback in self._snapshot_callbacks:
            try:
                callback(hook_data)
            except Exception:  # Don't let callbacks break the flow
                logger.debug("Snapshot callback %r failed", callback, exc_info=True)
        
        return hook_data
    
    def register_snapshot_callback(
        self,
        callback: Callable[[SnapshotHookData], None]
    ) -> None:
        """Register a callback for LLM boundary snapshots."""
        self._snapshot_callbacks.append(callback)
    
    def get_last_snapshot_hook(self) -> Optional[SnapshotHookData]:
        """Get the last LLM boundary snapshot."""
        return self._last_snapshot_hook
    
    def estimate_tokens(
        self,
        text: str,
        validate: bool = False,
    ) -> Tuple[int, Optional[EstimationMetrics]]:
        """
        Estimate tokens with optional validation.
        
        Args:
            text: Text to estimate
            validate: Whether to validate against accurate count
            
        Returns:
            Tuple of (token_count, metrics)
        """
        # Heuristic is O(len(text)); hashing the whole text to cache it costs
        # far more than recomputing it, so only cache the tiktoken path.
        if not (validate or self.config.estimation_mode == EstimationMode.VALIDATED):
            return estimate_tokens_heuristic(text), None

        # Check cache
        cache_key = hashlib.sha256(text.encode()).hexdigest()
        if cache_key in self._estimation_cache:
            return self._estimation_cache[cache_key], None

        heuristic = estimate_tokens_heuristic(text)
        metrics = None

        try:
            from .tokens import estimate_tokens_accurate
            accurate = estimate_tokens_accurate(text, self.model)
            
            error_pct = abs(heuristic - accurate) / accurate * 100 if accurate > 0 else 0
            
            metrics = EstimationMetrics(
                heuristic_estimate=heuristic,
                accurate_estimate=accurate,
                error_pct=error_pct,
                estimator_used=EstimationMode.VALIDATED,
            )
            
            self._estimation_metrics = metrics
            
            # Log if mismatch exceeds threshold
            if self.config.log_estimation_mismatch and error_pct > self.config.mismatch_threshold_pct:
                import logging
                get_logger(__name__).warning(
                    f"Token estimation mismatch: heuristic={heuristic}, accurate={accurate}, error={error_pct:.1f}%"
                )
            
            # Use accurate if validated mode
            if self.config.estimation_mode == EstimationMode.ACCURATE:
                result = accurate
            else:
                result = heuristic
        except ImportError:
            result = heuristic
            metrics = EstimationMetrics(
                heuristic_estimate=heuristic,
                estimator_used=EstimationMode.HEURISTIC,
            )
        
        # Cache result
        if len(self._estimation_cache) < self._cache_max_size:
            self._estimation_cache[cache_key] = result
        
        return result, metrics
    
    def get_tool_budget(self, tool_name: str) -> int:
        """Get token budget for a specific tool."""
        if tool_name in self.config.tool_budgets:
            return self.config.tool_budgets[tool_name].max_output_tokens
        return self.config.default_tool_output_max
    
    def set_tool_budget(self, tool_name: str, max_tokens: int, protected: bool = False) -> None:
        """Set token budget for a specific tool."""
        self.config.tool_budgets[tool_name] = PerToolBudget(
            tool_name=tool_name,
            max_output_tokens=max_tokens,
            protected=protected,
        )
        if protected and tool_name not in self.config.protected_tools:
            self.config.protected_tools.append(tool_name)
    
    def truncate_tool_output(self, tool_name: str, output: str, tool_call_id: str = None, run_id: str = None) -> str:
        """Truncate tool output according to its budget."""
        max_tokens = self.get_tool_budget(tool_name)

        # Estimate current tokens
        current_tokens, _ = self.estimate_tokens(output)

        if current_tokens <= max_tokens:
            return output

        if max_tokens <= 0:
            self._add_history_event(
                OptimizationEventType.CAP_OUTPUTS,
                tokens_before=current_tokens,
                tokens_after=0,
                details={"tool_name": tool_name, "original_length": len(output)},
            )
            return ""

        truncated = _fit_tool_output(output, max_tokens)

        # Store full output for later retrieval
        try:
            from ..runtime.tool_output_store import get_tool_output_store
            store = get_tool_output_store(run_id)
            metadata = store.store(tool_name, output, call_id=tool_call_id)
            if metadata:
                truncated = store.format_reference(metadata, truncated)
                logger.debug(f"Stored full {tool_name} output ({len(output)} bytes) at {metadata.get('path')}")
        except Exception as e:
            logger.debug(f"Failed to store tool output: {e}")

        self._add_history_event(
            OptimizationEventType.CAP_OUTPUTS,
            tokens_before=current_tokens,
            tokens_after=estimate_tokens_heuristic(truncated),
            details={"tool_name": tool_name, "original_length": len(output)},
        )

        return truncated
    
    def _add_history_event(
        self,
        event_type: OptimizationEventType,
        strategy: Optional[str] = None,
        tokens_before: int = 0,
        tokens_after: int = 0,
        tokens_saved: int = 0,
        messages_affected: int = 0,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add an event to optimization history."""
        from datetime import timezone
        event = OptimizationEvent(
            timestamp=datetime.now(tz=timezone.utc).isoformat().replace('+00:00', 'Z'),
            event_type=event_type,
            strategy=strategy,
            tokens_before=tokens_before,
            tokens_after=tokens_after,
            tokens_saved=tokens_saved,
            messages_affected=messages_affected,
            details=details or {},
        )
        
        self._history.append(event)
        
        # Trim history if too long
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history:]
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Get optimization history."""
        return [e.to_dict() for e in self._history]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current context statistics."""
        return {
            "model": self.model,
            "session_id": self.session_id,
            "agent_name": self.agent_name,
            "budget": self._budget.to_dict(),
            "ledger": self._ledger.to_dict(),
            "utilization": self._ledger.get_utilization(),
            "warnings": self._ledger.get_warnings(),
            "history_events": len(self._history),
            "estimation_metrics": self._estimation_metrics.to_dict() if self._estimation_metrics else None,
            "monitor_stats": self._monitor.get_stats(),
        }
    
    def emergency_truncate(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
    ) -> List[Dict[str, Any]]:
        """
        Emergency truncation when optimization isn't enough.
        
        Aggressively removes messages to fit within target tokens.
        Preserves system messages and most recent turns.
        
        Args:
            messages: Messages to truncate
            target_tokens: Target token count
            
        Returns:
            Truncated messages list
        """
        if not messages:
            return messages
        
        # Estimate current tokens
        current_tokens = estimate_messages_tokens(messages)
        if current_tokens <= target_tokens:
            return messages
        
        # Separate system and non-system messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]
        latest_user = next((m for m in reversed(other_msgs) if m.get("role") == "user"), None)
        
        # Keep system messages (they're usually small)
        result = list(system_msgs)
        # A nonempty list pays the array overhead even without a system prompt.
        system_tokens = estimate_messages_tokens(system_msgs) if system_msgs else MESSAGE_ARRAY_OVERHEAD
        remaining_budget = target_tokens - system_tokens
        
        if remaining_budget <= 0:
            # Even system messages exceed budget - truncate system content
            for index, msg in enumerate(result):
                if isinstance(msg.get("content"), str) and len(msg["content"]) > 500:
                    content = msg["content"]
                    tail_size = min(50, len(content) // 10)
                    shortened = (
                        f"{content[:450]}\n...[{len(content):,} chars, showing first/last portions]...\n"
                        f"{content[-tail_size:]}"
                    )
                    result[index] = {**msg, "content": shortened}
            remaining_budget = target_tokens - estimate_messages_tokens(result)
        
        # Keep most recent messages that fit
        kept_msgs = []
        tokens_used = 0
        kept_latest_user = latest_user is None
        
        for msg in reversed(other_msgs):
            msg_tokens = estimate_message_tokens(msg)
            if tokens_used + msg_tokens <= remaining_budget:
                kept_msgs.insert(0, msg)
                tokens_used += msg_tokens
                kept_latest_user |= msg is latest_user
            else:
                # Try to fit a truncated version
                if msg.get("role") == "user" and isinstance(msg.get("content"), (str, list)):
                    # Keep user messages but truncate content
                    available = remaining_budget - tokens_used
                    if available > 50:
                        truncated_msg = _fit_user_message(msg, available)
                        if truncated_msg is not None:
                            kept_msgs.insert(0, truncated_msg)
                            kept_latest_user |= msg is latest_user
                break
        
        # Keep the current request if the system prompt or a recent tool turn
        # consumed the history budget.
        if not kept_latest_user:
            kept_msgs = [latest_user]

        # The budget cut can leave a tool result without its tool_calls message.
        result.extend(_skip_leading_tool_messages(kept_msgs))
        
        # Log the emergency truncation
        self._add_history_event(
            OptimizationEventType.CAP_OUTPUTS,
            tokens_before=current_tokens,
            tokens_after=estimate_messages_tokens(result),
            tokens_saved=current_tokens - estimate_messages_tokens(result),
            messages_affected=len(messages) - len(result),
            details={"reason": "emergency_truncation", "target_tokens": target_tokens},
        )
        
        return result
    
    def get_resolved_config(self) -> Dict[str, Any]:
        """Get the fully resolved configuration with source info."""
        return {
            "config": self.config.to_dict(),
            "precedence": "CLI > ENV > config.yaml > defaults",
            "effective_budget": self._budget.to_dict(),
        }
    
    def _flush_async_writes(self) -> None:
        """Flush any pending async writes."""
        with self._async_lock:
            for path, content in self._async_buffer:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(content, encoding="utf-8")
                except Exception:
                    pass
            self._async_buffer.clear()
    
    def reset(self) -> None:
        """Reset manager state."""
        self._ledger.reset()
        self._history.clear()
        self._estimation_cache.clear()
        self._last_snapshot_hook = None

class MultiAgentContextManager:
    """
    Context manager for multi-agent orchestration.
    
    Provides per-agent isolation with controlled sharing policies.
    """
    
    def __init__(
        self,
        config: Optional[ManagerConfig] = None,
        default_policy: Optional[ContextPolicy] = None,
        session_cache: Optional[SessionDeduplicationCache] = None,
    ):
        """
        Initialize multi-agent context manager.
        
        Args:
            config: Base configuration
            default_policy: Default context sharing policy
            session_cache: Shared session deduplication cache
        """
        self.config = config or ManagerConfig.from_env()
        self.default_policy = default_policy or ContextPolicy()
        
        # Session-level deduplication cache (shared across all agents)
        self._session_cache = session_cache or SessionDeduplicationCache()
        
        self._agents: Dict[str, ContextManager] = {}
        self._multi_ledger = MultiAgentLedger()
        self._multi_monitor = MultiAgentMonitor(
            enabled=self.config.monitor_enabled,
            format=self.config.monitor_format,
            redact_sensitive=self.config.redact_sensitive,
        )
        
        # Agent policies
        self._policies: Dict[str, ContextPolicy] = {}
        
        # Shared context
        self._shared_context: List[Dict[str, Any]] = []
        self._shared_tokens: int = 0
    
    def get_agent_manager(
        self,
        agent_id: str,
        model: str = DEFAULT_MODEL,
    ) -> ContextManager:
        """Get or create context manager for an agent."""
        if agent_id not in self._agents:
            self._agents[agent_id] = ContextManager(
                model=model,
                config=self.config,
                agent_name=agent_id,
                session_cache=self._session_cache,  # Share session cache
            )
        return self._agents[agent_id]
    
    def get_session_cache(self) -> SessionDeduplicationCache:
        """Get the session deduplication cache."""
        return self._session_cache
    
    def set_agent_policy(self, agent_id: str, policy: ContextPolicy) -> None:
        """Set context policy for an agent."""
        self._policies[agent_id] = policy
    
    def get_agent_policy(self, agent_id: str) -> ContextPolicy:
        """Get context policy for an agent."""
        return self._policies.get(agent_id, self.default_policy)
    
    def prepare_handoff(
        self,
        from_agent: str,
        to_agent: str,
        messages: List[Dict[str, Any]],
        policy: Optional[ContextPolicy] = None,
    ) -> List[Dict[str, Any]]:
        """
        Prepare context for handoff between agents.
        
        Args:
            from_agent: Source agent ID
            to_agent: Target agent ID
            messages: Current messages
            policy: Override policy for this handoff
            
        Returns:
            Messages to pass to target agent
        """
        policy = policy or self.get_agent_policy(to_agent)
        
        if not policy.share:
            return []
        
        result = []
        
        if policy.share_mode == ContextShareMode.NONE:
            return []
        
        elif policy.share_mode == ContextShareMode.SUMMARY:
            # Create summary of conversation
            summary_parts = []
            for msg in messages[-10:]:  # Last 10 messages
                role = msg.get("role", "")
                content = msg.get("content", "")
                if isinstance(content, str) and content:
                    summary_parts.append(f"[{role}]: {content[:100]}...")
            
            if summary_parts:
                result.append({
                    "role": "system",
                    "content": f"[Context from {from_agent}]\n" + "\n".join(summary_parts),
                    "_handoff_summary": True,
                })
        
        elif policy.share_mode == ContextShareMode.FULL:
            # Share full context with limits
            if policy.preserve_system:
                result.extend([m for m in messages if m.get("role") == "system"])
            
            non_system = [m for m in messages if m.get("role") != "system"]
            
            if policy.preserve_recent_turns > 0:
                non_system = non_system[-policy.preserve_recent_turns * 2:]

            # Both the turn window and budget eviction can split a parallel
            # tool exchange. Keep the protected system prefix out of the cut.
            non_system = _skip_leading_tool_messages(non_system)
            if policy.max_tokens > 0:
                while non_system and len(result) + len(non_system) > 1:
                    if estimate_messages_tokens(result + non_system) <= policy.max_tokens:
                        break
                    non_system = _skip_leading_tool_messages(non_system[1:])
            result.extend(non_system)

        return result
    
    def get_combined_stats(self) -> Dict[str, Any]:
        """Get combined statistics across all agents."""
        return {
            "agents": {
                agent_id: manager.get_stats()
                for agent_id, manager in self._agents.items()
            },
            "combined_total": self._multi_ledger.get_combined_total(),
            "shared_tokens": self._shared_tokens,
            "policies": {
                agent_id: policy.to_dict()
                for agent_id, policy in self._policies.items()
            },
            "session_dedup": self._session_cache.get_stats() if self._session_cache else {},
        }

# Convenience function for creating manager with config precedence
def create_context_manager(
    model: str = DEFAULT_MODEL,
    session_id: str = "",
    agent_name: str = "",
    config_file: Optional[str] = None,
    cli_overrides: Optional[Dict[str, Any]] = None,
) -> ContextManager:
    """
    Create a context manager with proper config precedence.
    
    Precedence: CLI > ENV > config_file > defaults
    
    Args:
        model: Model name
        session_id: Session ID
        agent_name: Agent name
        config_file: Path to config.yaml
        cli_overrides: CLI argument overrides
        
    Returns:
        Configured ContextManager
    """
    # Start with defaults
    config = ManagerConfig()
    
    # Load from config file if provided
    if config_file:
        config = _load_config_from_file(config_file, config)
    
    # Apply environment variables
    env_config = ManagerConfig.from_env()
    config = config.merge(**{k: v for k, v in env_config.to_dict().items() if v is not None})
    
    # Apply CLI overrides
    if cli_overrides:
        config = config.merge(**cli_overrides)
        config.source = "cli"
    
    return ContextManager(
        model=model,
        config=config,
        session_id=session_id,
        agent_name=agent_name,
    )

def _load_config_from_file(path: str, base_config: ManagerConfig) -> ManagerConfig:
    """Load config from YAML file."""
    try:
        import yaml
        
        config_path = Path(path)
        if not config_path.exists():
            return base_config
        
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
        
        context_config = data.get("context", {})
        if not context_config:
            return base_config
        
        return base_config.merge(**context_config, source="config_file")
    except Exception:
        return base_config
