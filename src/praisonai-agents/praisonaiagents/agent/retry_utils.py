"""
Retry utilities with jittered exponential backoff for the PraisonAI SDK.

Provides interrupt-aware retry mechanisms for LLM API calls and tool execution
with configurable backoff strategies, jitter, and buffered status reporting.
"""

import asyncio
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class RetryBackoffConfig:
    """Configuration for jittered exponential backoff retry behavior.

    ``recovery_cycles`` enables the bounded final recovery tier used after the
    ordinary retry budget and ``fallback_models`` chain are exhausted.  The
    default ``0`` keeps that tier off, so existing agents behave exactly as
    before.
    """
    base_delay: float = 5.0      # Base delay in seconds
    max_delay: float = 120.0     # Maximum delay in seconds  
    jitter_ratio: float = 0.5    # Jitter as fraction of delay added on top of base (0.0-1.0)
    max_retries: int = 3         # Maximum retry attempts
    recovery_cycles: int = 0     # Bounded post-exhaustion park-and-retry cycles (0 = off)
    # Per-cycle wait; the last value repeats when cycles outnumber entries.
    recovery_backoff: tuple = (15.0, 30.0, 60.0)
    # Per-cycle wait ceiling. A longer provider Retry-After stops recovery.
    recovery_max_wait: float = 120.0
    
    def __post_init__(self):
        """Validate configuration parameters."""
        if self.base_delay <= 0:
            raise ValueError("base_delay must be > 0")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be >= base_delay")
        if not (0 <= self.jitter_ratio <= 1):
            raise ValueError("jitter_ratio must be between 0 and 1")
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if not isinstance(self.recovery_cycles, int) or self.recovery_cycles < 0:
            raise ValueError("recovery_cycles must be an integer >= 0")
        if isinstance(self.recovery_backoff, list):
            self.recovery_backoff = tuple(self.recovery_backoff)
        if not self.recovery_backoff or any(
            not math.isfinite(delay) or delay <= 0 for delay in self.recovery_backoff
        ):
            raise ValueError("recovery_backoff must contain finite positive delays")
        if not math.isfinite(self.recovery_max_wait) or self.recovery_max_wait <= 0:
            raise ValueError("recovery_max_wait must be finite and > 0")


def jittered_backoff(
    attempt: int,
    *,
    base_delay: float = 5.0,
    max_delay: float = 120.0,
    jitter_ratio: float = 0.5,
) -> float:
    """
    Calculate delay for jittered exponential backoff.
    
    Args:
        attempt: Current attempt number (0-based)
        base_delay: Base delay in seconds
        max_delay: Maximum delay cap in seconds
        jitter_ratio: Jitter ratio (0.0-1.0), fraction of delay added as positive jitter
    
    Returns:
        Delay in seconds with jitter applied
    
    Example:
        >>> # Attempt 0: ~5s, Attempt 1: ~10s, Attempt 2: ~20s
        >>> delay = jittered_backoff(1, base_delay=5.0, max_delay=120.0, jitter_ratio=0.5)

    Not the same as ``praisonaiagents.llm.retry_utils.jittered_backoff``
    (1-based attempt, +/-50% jitter, used by llm/error_classifier.py). They are
    kept separate on purpose: merging them would change one side's delays,
    and the TypeScript SDK mirrors this one (G-12).
    """
    # Exponential backoff: base * 2^attempt
    delay = min(base_delay * (2 ** max(0, attempt)), max_delay)
    
    # Apply jitter: delay + uniform(0, jitter_ratio * delay) for additive positive jitter
    if jitter_ratio > 0:
        jitter_range = delay * jitter_ratio
        jitter = random.uniform(0, jitter_range)  # Positive additive jitter only
        delay = max(0.1, min(delay + jitter, max_delay))  # Clamp again after jitter
    
    return delay


async def interruptible_sleep(
    seconds: float,
    check_interval: float = 0.2,
    interrupt_fn: Optional[Callable[[], bool]] = None,
) -> bool:
    """
    Sleep with periodic interruption checks.
    
    Args:
        seconds: Total sleep duration in seconds
        check_interval: How often to check for interruption (seconds)
        interrupt_fn: Function that returns True if sleep should be interrupted
    
    Returns:
        True if completed full sleep, False if interrupted
    
    Example:
        >>> interrupted = await interruptible_sleep(30.0, interrupt_fn=lambda: agent.is_stopped())
    """
    if interrupt_fn is None:
        interrupt_fn = lambda: False
    
    elapsed = 0.0
    while elapsed < seconds:
        if interrupt_fn():
            return False  # Interrupted
        
        sleep_time = min(check_interval, seconds - elapsed)
        await asyncio.sleep(sleep_time)
        elapsed += sleep_time
    
    return True  # Completed full sleep