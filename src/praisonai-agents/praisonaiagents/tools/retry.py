"""Retry policy and fallback configuration for tools."""
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, TYPE_CHECKING

if TYPE_CHECKING:
    from .circuit_breaker import CircuitBreakerConfig


@dataclass
class RetryPolicy:
    """Configuration for tool retry behavior with exponential backoff and jitter.
    
    Example:
        policy = RetryPolicy(
            max_attempts=3,
            backoff_factor=2.0,
            retry_on={"timeout", "rate_limit"}
        )
        
        # With jitter for production use
        policy = RetryPolicy(jitter=True, jitter_factor=0.25)
    """
    max_attempts: int = 3
    backoff_factor: float = 2.0
    initial_delay_ms: int = 1000
    max_delay_ms: int = 30000
    retry_on: Set[str] = field(default_factory=lambda: {"timeout", "rate_limit", "connection_error"})
    jitter: bool = False
    jitter_factor: float = 0.25  # ±25% randomization
    
    def __post_init__(self):
        """Validate configuration values."""
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.backoff_factor < 1.0:
            raise ValueError("backoff_factor must be >= 1.0")
        if self.initial_delay_ms < 0:
            raise ValueError("initial_delay_ms must be >= 0")
        if self.max_delay_ms < self.initial_delay_ms:
            raise ValueError("max_delay_ms must be >= initial_delay_ms")
        if not 0.0 <= self.jitter_factor <= 1.0:
            raise ValueError("jitter_factor must be between 0.0 and 1.0")
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RetryPolicy":
        """Create RetryPolicy from dictionary; an unknown key raises TypeError."""
        valid = list(cls.__dataclass_fields__)
        unknown = [key for key in data if key not in valid]
        if unknown:
            raise TypeError(f"Unknown keys for retry_policy: {unknown}. Valid keys: {valid}.")
        policy = dict(data)
        if "retry_on" in policy:  # a list or a single name also works
            errors = policy["retry_on"]
            policy["retry_on"] = {errors} if isinstance(errors, str) else set(errors)
        return cls(**policy)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize this policy using plain configuration data."""
        result = asdict(self)
        result["retry_on"] = sorted(self.retry_on)
        return result

    def should_retry(self, error_type: str, attempt: int) -> bool:
        """Check if should retry given error type and attempt number."""
        if attempt >= self.max_attempts:
            return False
        return error_type in self.retry_on
    
    def get_delay_ms(self, attempt: int) -> int:
        """Calculate delay for given attempt (exponential backoff with optional jitter)."""
        delay = self.initial_delay_ms * (self.backoff_factor ** attempt)
        delay = min(delay, self.max_delay_ms)
        
        if self.jitter:
            # Add random jitter: delay * (1 ± jitter_factor)
            jitter_range = delay * self.jitter_factor
            delay = delay + random.uniform(-jitter_range, jitter_range)
            # Re-clamp after jitter so max_delay_ms is a hard ceiling (not just floor at 0)
            delay = max(0, min(delay, self.max_delay_ms))
        
        return int(delay)


@dataclass
class FallbackChain:
    """Chain of fallback tools to try if primary fails.
    
    Example:
        chain = FallbackChain(
            tools=["web_search", "cached_search", "default_response"]
        )
    """
    tools: List[str] = field(default_factory=list)
    stop_on_success: bool = True
    
    def __iter__(self):
        return iter(self.tools)
    
    def __len__(self) -> int:
        return len(self.tools)


@dataclass
class ToolExecutionConfig:
    """Combined execution configuration for a tool."""
    retry_policy: Optional[RetryPolicy] = None
    fallback_chain: Optional[FallbackChain] = None
    timeout_ms: Optional[int] = None
    circuit_breaker_config: Optional["CircuitBreakerConfig"] = None
    
    @classmethod
    def default(cls) -> "ToolExecutionConfig":
        return cls(retry_policy=RetryPolicy())
