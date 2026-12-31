"""
Token Budget Infrastructure for PraisonAI Agents.

Provides dynamic token budget calculation for context building.
Ensures retrieved context never exceeds available token budget.

No heavy imports - only stdlib and typing.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from ..context.budgeter import MODEL_LIMITS as _CANONICAL_LIMITS
from ..context.budgeter import closest_entry as _closest_entry
from ..context.budgeter import litellm_model_info as _litellm_model_info
from ..context.tokens import estimate_tokens_heuristic


# RAG-specific context windows not present in the canonical budgeter table
# (extra Anthropic/Google aliases, Mistral, Llama, DeepSeek, Cohere, etc.).
# Exact values for models shared with the canonical table are sourced from
# context/budgeter.MODEL_LIMITS below, so a single source of truth is kept.
_RAG_EXTRA_CONTEXT_WINDOWS: Dict[str, int] = {
    # OpenAI models
    "gpt-4-32k": 32768,
    "gpt-4-turbo-preview": 128000,
    "o1": 200000,
    "o1-mini": 128000,
    "o1-preview": 128000,

    # Anthropic models
    "claude-3.5-sonnet": 200000,
    "claude-3.5-haiku": 200000,
    "claude-3.7-sonnet": 200000,
    "claude-4-sonnet": 200000,

    # Google models
    "gemini-pro": 32760,
    "gemini-1.0-pro": 32760,
    "gemini-2.5-pro": 1048576,
    "gemini-2.5-flash": 1048576,

    # Mistral models
    "mistral-large": 128000,
    "mistral-medium": 32768,
    "mistral-small": 32768,
    "mixtral-8x7b": 32768,

    # Llama models
    "llama-3.1-405b": 128000,
    "llama-3.1-70b": 128000,
    "llama-3.1-8b": 128000,
    "llama-3.2-90b": 128000,
    "llama-3.2-11b": 128000,
    "llama-3.3-70b": 128000,
    "llama-4-maverick": 1000000,
    "llama-4-scout": 10000000,

    # DeepSeek models
    "deepseek-chat": 131072,
    "deepseek-coder": 64000,
    "deepseek-r1": 64000,

    # Cohere models
    "command-r": 128000,
    "command-r-plus": 128000,
}

# Guard the invariant that RAG-only extras never silently shadow canonical
# entries. If a key is later added to the canonical budgeter table, it should be
# removed from _RAG_EXTRA_CONTEXT_WINDOWS so the single source of truth stays
# authoritative (this is exactly the drift that #3567 fixed). Mirrors the same
# assertion in eval/tokens.py.
_overlapping_keys = set(_RAG_EXTRA_CONTEXT_WINDOWS) & {
    k for k in _CANONICAL_LIMITS if k != "default"
}
assert not _overlapping_keys, (
    "_RAG_EXTRA_CONTEXT_WINDOWS keys overlap with canonical MODEL_LIMITS; remove "
    f"the duplicate(s) from the RAG table: {sorted(_overlapping_keys)}"
)

# Single source of truth for exact context-window values: canonical budgeter
# table takes precedence, with RAG-specific extras layered underneath. This
# mirrors how eval/tokens.py merges eval-specific extras onto the canonical
# table and removes the previously drifted duplicate copy.
MODEL_CONTEXT_WINDOWS: Dict[str, int] = {
    **_RAG_EXTRA_CONTEXT_WINDOWS,
    **{k: v for k, v in _CANONICAL_LIMITS.items() if k != "default"},
}

# Default fallback for unknown models
DEFAULT_CONTEXT_WINDOW = 8192


def get_model_context_window(model_name: Optional[str]) -> int:
    """
    Get the context window size for a model.
    
    Args:
        model_name: Name of the model (e.g., "gpt-4-turbo", "claude-3-opus")
        
    Returns:
        Context window size in tokens
    """
    if not model_name:
        return DEFAULT_CONTEXT_WINDOW

    # litellm's model data first (no litellm import), as the budgeter does;
    # the static table below is only the fallback (X-03).
    info = _litellm_model_info(model_name.strip())
    if info:
        limit = info.get("max_input_tokens") or info.get("max_tokens")
        if limit:
            return int(limit)

    # Normalize model name
    model_lower = model_name.lower().strip()
    
    # Direct lookup
    if model_lower in MODEL_CONTEXT_WINDOWS:
        return MODEL_CONTEXT_WINDOWS[model_lower]
    
    # The longest entry, for versioned names and behind a provider prefix
    # (e.g. "anthropic/claude-opus-5-6", "claude-opus-4.6")
    limit = _closest_entry(MODEL_CONTEXT_WINDOWS, model_lower)
    if limit:
        return limit

    # Pattern matching for common patterns
    if "gpt-4o" in model_lower or "gpt-4-turbo" in model_lower:
        return 128000
    if "gpt-4" in model_lower:
        return 8192
    if "gpt-3.5" in model_lower:
        return 16385
    if "claude-3" in model_lower or "claude-4" in model_lower:
        return 200000
    if "gemini-1.5" in model_lower or "gemini-2" in model_lower:
        return 1000000
    if "gemini" in model_lower:
        return 32768
    if "llama-4" in model_lower:
        return 1000000
    if "llama-3" in model_lower:
        return 128000
    if "mistral" in model_lower or "mixtral" in model_lower:
        return 32768
    if "deepseek" in model_lower:
        return 64000
    if "command" in model_lower:
        return 128000
    
    return DEFAULT_CONTEXT_WINDOW


@dataclass
class TokenBudget:
    """
    Dynamic token budget calculation for context building.
    
    Calculates available tokens for retrieved context based on:
    - Model's maximum context window
    - Reserved tokens for response generation
    - Reserved tokens for system prompt
    - Reserved tokens for conversation history
    
    Attributes:
        model_max_tokens: Model's maximum context window
        reserved_response_tokens: Tokens reserved for response generation
        reserved_system_tokens: Tokens reserved for system prompt
        reserved_history_tokens: Tokens reserved for conversation history
    """
    model_max_tokens: int = 128000
    reserved_response_tokens: int = 4096
    reserved_system_tokens: int = 1000
    reserved_history_tokens: int = 2000
    
    @property
    def max_context_tokens(self) -> int:
        """
        Calculate maximum tokens available for retrieved context.
        
        This is the static budget based on reserved allocations.
        """
        available = (
            self.model_max_tokens
            - self.reserved_response_tokens
            - self.reserved_system_tokens
            - self.reserved_history_tokens
        )
        return max(0, available)
    
    def dynamic_budget(
        self,
        prompt_tokens: int = 0,
        history_tokens: int = 0,
        system_tokens: int = 0,
    ) -> int:
        """
        Calculate remaining tokens for context after accounting for actual usage.
        
        Args:
            prompt_tokens: Actual tokens used by current prompt
            history_tokens: Actual tokens used by conversation history
            system_tokens: Actual tokens used by system prompt
            
        Returns:
            Remaining tokens available for retrieved context
        """
        used = (
            prompt_tokens
            + history_tokens
            + system_tokens
            + self.reserved_response_tokens
        )
        remaining = self.model_max_tokens - used
        return max(0, remaining)
    
    @classmethod
    def from_model(cls, model_name: Optional[str], **kwargs) -> "TokenBudget":
        """
        Create TokenBudget from model name.
        
        Args:
            model_name: Name of the model
            **kwargs: Override default reserved token values
            
        Returns:
            TokenBudget configured for the model
        """
        context_window = get_model_context_window(model_name)
        return cls(model_max_tokens=context_window, **kwargs)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_max_tokens": self.model_max_tokens,
            "reserved_response_tokens": self.reserved_response_tokens,
            "reserved_system_tokens": self.reserved_system_tokens,
            "reserved_history_tokens": self.reserved_history_tokens,
            "max_context_tokens": self.max_context_tokens,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenBudget":
        """Create from dictionary."""
        return cls(
            model_max_tokens=data.get("model_max_tokens", 128000),
            reserved_response_tokens=data.get("reserved_response_tokens", 4096),
            reserved_system_tokens=data.get("reserved_system_tokens", 1000),
            reserved_history_tokens=data.get("reserved_history_tokens", 2000),
        )


@runtime_checkable
class BudgetEnforcerProtocol(Protocol):
    """
    Protocol for enforcing token budgets on retrieved chunks.
    
    Implementations must provide an enforce method that truncates
    chunks to fit within the available token budget.
    """
    
    def enforce(
        self,
        chunks: List[Dict[str, Any]],
        budget: TokenBudget,
        prompt_tokens: int = 0,
        history_tokens: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Enforce token budget on chunks.
        
        Args:
            chunks: List of chunks with 'text' and 'metadata' keys
            budget: TokenBudget instance
            prompt_tokens: Tokens used by current prompt
            history_tokens: Tokens used by conversation history
            
        Returns:
            Truncated list of chunks that fit within budget
        """
        ...


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text.
    
    Uses a simple heuristic: ~4 characters per token for English text.
    This is a fast approximation; for exact counts, use tiktoken.
    
    Args:
        text: Text to estimate tokens for
        
    Returns:
        Estimated token count
    """
    # Delegate to the canonical estimator so dense (CJK/non-ASCII) text is not
    # under-counted ~5x and over-filled past the budget.
    return estimate_tokens_heuristic(text)


def _truncate_to_tokens(text: str, max_tokens: int, estimator=None) -> str:
    """Return the longest prefix of ``text`` whose estimate fits ``max_tokens``.

    Binary-searches on the (monotonic) estimator instead of assuming
    ~4 chars/token, which overshoots the budget for dense (CJK) text.
    """
    estimator = estimator or estimate_tokens
    if max_tokens <= 0 or not text:
        return ""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimator(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


class DefaultBudgetEnforcer:
    """
    Default implementation of BudgetEnforcerProtocol.
    
    Truncates chunks to fit within available token budget.
    Uses simple token estimation for speed.
    """
    
    def __init__(self, token_estimator=None):
        """
        Initialize enforcer.
        
        Args:
            token_estimator: Optional custom token estimation function
        """
        self._token_estimator = token_estimator or estimate_tokens
    
    def enforce(
        self,
        chunks: List[Dict[str, Any]],
        budget: TokenBudget,
        prompt_tokens: int = 0,
        history_tokens: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Enforce token budget on chunks.
        
        Iteratively adds chunks until budget is exhausted.
        """
        available = budget.dynamic_budget(
            prompt_tokens=prompt_tokens,
            history_tokens=history_tokens,
        )
        
        result = []
        used_tokens = 0
        
        for chunk in chunks:
            text = chunk.get("text", "")
            chunk_tokens = self._token_estimator(text)
            
            if used_tokens + chunk_tokens <= available:
                result.append(chunk)
                used_tokens += chunk_tokens
            else:
                # Try to fit partial chunk if there's remaining space
                remaining = available - used_tokens
                if remaining > 100:  # Only if meaningful space remains
                    # Truncate text to fit, leaving room for the "..." suffix
                    truncated_text = _truncate_to_tokens(
                        text,
                        remaining - self._token_estimator("..."),
                        self._token_estimator,
                    )
                    if truncated_text:
                        truncated_chunk = {
                            **chunk,
                            "text": truncated_text + "...",
                            "metadata": {
                                **chunk.get("metadata", {}),
                                "_truncated": True,
                            },
                        }
                        result.append(truncated_chunk)
                        break
                # Too big for what is left; a later chunk may still fit whole.
                continue
        
        return result
