"""
Context compaction policy adapters for PraisonAI Agents.

As per AGENTS.md: Heavy implementations belong in adapters, not core protocols.
This module contains the concrete implementation of ContextCompactionPolicyProtocol.
"""

from dataclasses import dataclass
import sys
from typing import Dict, List, Any, Optional, Tuple, Union
from copy import deepcopy

from .._logging import get_logger
from . import budgeter as _budgeter_mod
from . import tokens as _tokens_mod
from .protocols import (
    ContextCompactionPolicyProtocol,
    CompactionRoute,
    CompactionStrategy, 
    ContextBudgetResult
)
from ..llm.model_providers import DEFAULT_MODEL

logger = get_logger(__name__)

_DEFAULT_GET_MODEL_LIMIT = _budgeter_mod.get_model_limit
_DEFAULT_CONTEXT_BUDGETER = _budgeter_mod.ContextBudgeter
_DEFAULT_RESOLVED_MODEL_LIMIT = _budgeter_mod.resolved_model_limit
_DEFAULT_LITELLM_MODEL_INFO = _budgeter_mod._litellm_model_info
_DEFAULT_BUNDLED_MODEL_COST = _budgeter_mod._bundled_model_cost
_DEFAULT_RAW_OUTPUT_RESERVE = _budgeter_mod._raw_output_reserve
_DEFAULT_FIT_RESERVE_TO_WINDOW = _budgeter_mod._fit_reserve_to_window
_DEFAULT_EMBED_CONTEXT_LENGTH_FOR = None
_SCALAR_LIMIT_TYPES = (int, float, str, type(None))
_MODEL_BUDGET_CACHE: Dict[Tuple[Any, ...], Tuple[int, int]] = {}
_MAX_MODEL_BUDGET_CACHE = 256


def _get_model_budget(model: str) -> Tuple[int, int]:
    """Return ``(model_limit, usable_tokens)`` for ``model`` with bounded caching.

    Bypasses the cache if ``model`` is not a string or any ``budgeter`` /
    ``local.embed`` lookup helper has been patched (e.g. in tests), and keys
    on the resolved ``litellm.model_cost`` entry values and probed local
    context length so in-place updates are always observed.
    """
    global _DEFAULT_EMBED_CONTEXT_LENGTH_FOR
    if (
        not isinstance(model, str)
        or _budgeter_mod.get_model_limit is not _DEFAULT_GET_MODEL_LIMIT
        or _budgeter_mod.ContextBudgeter is not _DEFAULT_CONTEXT_BUDGETER
        or _budgeter_mod.resolved_model_limit is not _DEFAULT_RESOLVED_MODEL_LIMIT
        or _budgeter_mod._litellm_model_info is not _DEFAULT_LITELLM_MODEL_INFO
        or _budgeter_mod._bundled_model_cost is not _DEFAULT_BUNDLED_MODEL_COST
        or _budgeter_mod._raw_output_reserve is not _DEFAULT_RAW_OUTPUT_RESERVE
        or _budgeter_mod._fit_reserve_to_window is not _DEFAULT_FIT_RESERVE_TO_WINDOW
    ):
        model_limit = _budgeter_mod.get_model_limit(model)
        budgeter_model = (
            model
            if isinstance(model, str) or _budgeter_mod.ContextBudgeter is not _DEFAULT_CONTEXT_BUDGETER
            else "default"
        )
        return model_limit, _budgeter_mod.ContextBudgeter(
            model=budgeter_model, model_limit=model_limit
        ).usable

    litellm_mod = sys.modules.get("litellm")
    mc = getattr(litellm_mod, "model_cost", None) if litellm_mod is not None else None
    if isinstance(mc, dict):
        model_lower = model.lower()
        entry = mc.get(model_lower)
        if entry is None and "/" in model_lower:
            entry = mc.get(model_lower.rsplit("/", 1)[-1])
        if isinstance(entry, dict):
            limits = (
                entry.get("max_input_tokens"),
                entry.get("max_tokens"),
                entry.get("max_output_tokens"),
            )
            if not all(isinstance(v, _SCALAR_LIMIT_TYPES) for v in limits):
                model_limit = _DEFAULT_GET_MODEL_LIMIT(model)
                return model_limit, _DEFAULT_CONTEXT_BUDGETER(
                    model=model, model_limit=model_limit
                ).usable
            litellm_sig: Any = (True, limits)
        else:
            litellm_sig = (True, None)
    elif mc is not None:
        # Non-dict custom mapping: bypass cache so dynamic lookups stay exact.
        model_limit = _DEFAULT_GET_MODEL_LIMIT(model)
        return model_limit, _DEFAULT_CONTEXT_BUDGETER(
            model=model, model_limit=model_limit
        ).usable
    else:
        litellm_sig = (False, None)

    embed_mod = sys.modules.get("praisonaiagents.local.embed")
    probed = None
    if embed_mod is not None:
        embed_fn = getattr(embed_mod, "context_length_for", None)
        default_embed_fn = _DEFAULT_EMBED_CONTEXT_LENGTH_FOR
        if embed_fn is not default_embed_fn:
            if (
                default_embed_fn is None
                and getattr(embed_fn, "__module__", None) == "praisonaiagents.local.embed"
                and getattr(embed_fn, "__qualname__", None) == "context_length_for"
                and not hasattr(embed_fn, "__wrapped__")
            ):
                _DEFAULT_EMBED_CONTEXT_LENGTH_FOR = embed_fn
            else:
                model_limit = _DEFAULT_GET_MODEL_LIMIT(model)
                return model_limit, _DEFAULT_CONTEXT_BUDGETER(
                    model=model, model_limit=model_limit
                ).usable
        if getattr(embed_mod, "_MODEL_FACTS", None):
            try:
                probed = embed_fn(model)
            except Exception:  # noqa: BLE001 -- budgeting must never fail on a lookup
                logger.debug("Local context-window lookup failed for %s", model, exc_info=True)
            if not isinstance(probed, _SCALAR_LIMIT_TYPES):
                model_limit = _DEFAULT_GET_MODEL_LIMIT(model)
                return model_limit, _DEFAULT_CONTEXT_BUDGETER(
                    model=model, model_limit=model_limit
                ).usable

    cache_key = (model, litellm_sig, probed)
    cached = _MODEL_BUDGET_CACHE.get(cache_key)
    if cached is not None:
        return cached

    model_limit = _DEFAULT_GET_MODEL_LIMIT(model)
    output_reserve = _DEFAULT_FIT_RESERVE_TO_WINDOW(
        model_limit, _DEFAULT_RAW_OUTPUT_RESERVE(model)
    )
    result = (model_limit, model_limit - output_reserve)
    if len(_MODEL_BUDGET_CACHE) >= _MAX_MODEL_BUDGET_CACHE:
        try:
            del _MODEL_BUDGET_CACHE[next(iter(_MODEL_BUDGET_CACHE))]
        except (KeyError, StopIteration, RuntimeError):
            _MODEL_BUDGET_CACHE.clear()
    _MODEL_BUDGET_CACHE[cache_key] = result
    return result


@dataclass
class ContextCompactionPolicyAdapter:
    """
    Adapter implementing ContextCompactionPolicyProtocol.
    
    Provides intelligent policy decisions for proactive context management,
    replacing reactive string-matching with proactive token budget analysis.
    """
    # When to trigger compaction (0.0-1.0 fraction of context window)
    trigger_at: float = 0.90
    
    # Compaction strategy
    strategy: Union[str, CompactionStrategy] = CompactionStrategy.DROP_OLDEST_TOOLS
    
    # Always preserve the most recent N conversation turns
    preserve_last_n_turns: int = 5
    
    # Maximum compaction attempts before giving up
    max_compaction_attempts: int = 2
    
    # Target utilization after compaction (0.0-1.0)
    target_utilization: float = 0.70
    
    # Whether to be aggressive about tool output truncation
    aggressive_tool_truncation: bool = True
    
    # Model-specific overrides
    model_overrides: Optional[Dict[str, Dict[str, Any]]] = None
    
    def __post_init__(self):
        """Validate configuration."""
        if not 0.1 <= self.trigger_at <= 0.99:
            raise ValueError("trigger_at must be between 0.1 and 0.99")
        if not 0.1 <= self.target_utilization <= 0.95:
            raise ValueError("target_utilization must be between 0.1 and 0.95")
        if self.trigger_at <= self.target_utilization:
            raise ValueError("trigger_at must be greater than target_utilization")
            
        # Convert string strategy to enum
        if isinstance(self.strategy, str):
            self.strategy = CompactionStrategy(self.strategy.lower())
    
    def compute_context_budget(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        tools: Optional[List[Dict[str, Any]]] = None,
        system_prompt: Optional[str] = None
    ) -> ContextBudgetResult:
        """
        Compute context budget and determine route before LLM call.
        
        Replaces reactive error handling with proactive analysis.
        
        Args:
            messages: Current conversation history
            model: Model name for context window lookup
            tools: Tool schemas (if any)
            system_prompt: System prompt content
            
        Returns:
            ContextBudgetResult with routing decision
        """
        # Get model context window and usable budget (cached per model)
        model_limit, available_tokens = _get_model_budget(model)
        
        # Estimate current token usage
        current_tokens = _tokens_mod.estimate_messages_tokens(messages, use_accurate=False)
        
        # Add system prompt tokens if provided
        if system_prompt:
            current_tokens += _tokens_mod.estimate_tokens_heuristic(system_prompt)
        
        # Add tool schema tokens if provided
        if tools:
            current_tokens += _tokens_mod.estimate_tool_schema_tokens(tools, use_accurate=False)
        
        # Calculate utilization
        utilization = current_tokens / available_tokens if available_tokens > 0 else 1.0
        
        # Apply model-specific overrides
        effective_trigger = self.trigger_at
        effective_strategy = self.strategy
        
        if self.model_overrides and model in self.model_overrides:
            overrides = self.model_overrides[model]
            effective_trigger = overrides.get("trigger_at", self.trigger_at)
            effective_strategy = CompactionStrategy(
                overrides.get("strategy", self.strategy)
            )
        
        # Determine route
        needs_action = utilization >= effective_trigger
        
        if not needs_action:
            route = CompactionRoute.FITS
            recommended_strategy = effective_strategy
        else:
            # Decide on compaction strategy
            if utilization >= 0.95:
                # Critical - need aggressive action
                route = CompactionRoute.COMPACT_THEN_TRUNCATE
            elif self._has_large_tool_outputs(messages) and self.aggressive_tool_truncation:
                # Try truncating tool outputs first
                route = CompactionRoute.TRUNCATE_TOOLS
            else:
                # Standard compaction
                route = CompactionRoute.COMPACT_NEEDED
                
            recommended_strategy = effective_strategy
        
        return ContextBudgetResult(
            route=route,
            current_tokens=current_tokens,
            available_tokens=available_tokens,
            utilization=utilization,
            needs_action=needs_action,
            recommended_strategy=recommended_strategy,
            details={
                "model": model,
                "model_limit": model_limit,
                "effective_trigger": effective_trigger,
                "preserve_turns": self.preserve_last_n_turns,
                "max_attempts": self.max_compaction_attempts,
                "target_utilization": self.target_utilization,
            }
        )
    
    def _has_large_tool_outputs(self, messages: List[Dict[str, Any]]) -> bool:
        """Check if messages contain large tool outputs that could be truncated."""
        for msg in messages:
            if msg.get("role") == "tool" or msg.get("tool_call_id"):
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > 1000:
                    return True
        return False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert policy to dictionary for serialization."""
        return {
            "trigger_at": self.trigger_at,
            "strategy": self.strategy.value if isinstance(self.strategy, CompactionStrategy) else self.strategy,
            "preserve_last_n_turns": self.preserve_last_n_turns,
            "max_compaction_attempts": self.max_compaction_attempts,
            "target_utilization": self.target_utilization,
            "aggressive_tool_truncation": self.aggressive_tool_truncation,
            "model_overrides": self.model_overrides,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ContextCompactionPolicyAdapter":
        """Create policy from dictionary."""
        return cls(**data)


# Pre-defined policy presets
CONSERVATIVE_POLICY = ContextCompactionPolicyAdapter(
    trigger_at=0.80,
    strategy=CompactionStrategy.DROP_OLDEST_TOOLS,
    preserve_last_n_turns=8,
    target_utilization=0.60,
)

BALANCED_POLICY = ContextCompactionPolicyAdapter(
    trigger_at=0.90,
    strategy=CompactionStrategy.DROP_OLDEST_TOOLS,
    preserve_last_n_turns=5,
    target_utilization=0.70,
)

AGGRESSIVE_POLICY = ContextCompactionPolicyAdapter(
    trigger_at=0.95,
    strategy=CompactionStrategy.SUMMARISE,
    preserve_last_n_turns=3,
    target_utilization=0.75,
    aggressive_tool_truncation=True,
)


def get_default_policy_impl() -> ContextCompactionPolicyAdapter:
    """Get the default context compaction policy implementation."""
    src = BALANCED_POLICY
    overrides = src.model_overrides
    obj = object.__new__(ContextCompactionPolicyAdapter)
    obj.trigger_at = src.trigger_at
    obj.strategy = src.strategy
    obj.preserve_last_n_turns = src.preserve_last_n_turns
    obj.max_compaction_attempts = src.max_compaction_attempts
    obj.target_utilization = src.target_utilization
    obj.aggressive_tool_truncation = src.aggressive_tool_truncation
    obj.model_overrides = deepcopy(overrides) if overrides is not None else None
    return obj