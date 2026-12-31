"""
Rate Limiter for PraisonAI Agents.

Provides token bucket rate limiting for LLM API calls.

Zero Performance Impact:
- When rate_limiter is None, no overhead
- Uses monotonic clock for accuracy
- Injectable clock/sleep for deterministic testing

Usage:
    from praisonaiagents.llm import RateLimiter
    from praisonaiagents import Agent

    # Request-based limiting
    limiter = RateLimiter(requests_per_minute=60)
    agent = Agent(name="Test", rate_limiter=limiter)

    # Token-based limiting (for API token quotas)
    limiter = RateLimiter(tokens_per_minute=1000000)
    agent = Agent(name="Test", rate_limiter=limiter)
"""

import time
import asyncio
import threading
from praisonaiagents._logging import get_logger
from praisonaiagents.utils.turn_limit import left_behind, step_sleep
from dataclasses import dataclass, field
from typing import Optional, Callable

logger = get_logger(__name__)

@dataclass
class RateLimiter:
    """Token bucket rate limiter for API calls.

    Uses the token bucket algorithm:
    - Tokens are added at a fixed rate (requests_per_minute / 60 per second)
    - Each request consumes one token
    - If no tokens available, wait until one is available
    - Burst allows multiple requests in quick succession

    Args:
        requests_per_minute: Maximum requests per minute (default: None)
        tokens_per_minute: Maximum API tokens per minute for token-based limiting
        burst: Maximum burst size (default: 1 for requests, auto-calculated for tokens)
        max_retry_delay: Maximum delay in seconds for rate limit retries (default: 120)

    Example:
        # Request-based limiting
        limiter = RateLimiter(requests_per_minute=60)  # 1 req/sec
        limiter.acquire()  # Blocks if rate exceeded

        # Token-based limiting (for API quotas like Gemini)
        limiter = RateLimiter(tokens_per_minute=1000000)  # 1M tokens/min
        limiter.acquire_tokens(5000)  # Request 5000 tokens

        # Async usage
        await limiter.acquire_async()
    """
    requests_per_minute: Optional[int] = None
    tokens_per_minute: Optional[int] = None
    burst: int = 1
    max_retry_delay: int = 120

    # Internal state for request limiting
    _tokens: float = field(default=None, init=False, repr=False)
    _last_update: float = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default=None, init=False, repr=False)
    _lock_init: "threading.Lock" = field(default=None, init=False, repr=False)
    _sync_lock: "threading.Lock" = field(default=None, init=False, repr=False)

    # Internal state for token-based limiting
    _api_tokens: float = field(default=None, init=False, repr=False)
    _api_tokens_last_update: float = field(default=None, init=False, repr=False)
    _api_tokens_lock: asyncio.Lock = field(default=None, init=False, repr=False)
    _api_tokens_lock_init: "threading.Lock" = field(default=None, init=False, repr=False)
    _sync_api_tokens_lock: "threading.Lock" = field(default=None, init=False, repr=False)

    # Injectable functions for testing
    _get_time: Callable[[], float] = field(default=None, init=False, repr=False)
    _sleep: Callable[[float], None] = field(default=None, init=False, repr=False)
    _async_sleep: Callable[[float], None] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        """Initialize internal state."""
        self.max_retry_delay = max(0, self.max_retry_delay)
        # Request-based limiting
        if self.requests_per_minute is not None:
            self._tokens = float(self.burst)
        else:
            self._tokens = float('inf')
        self._last_update = time.monotonic()
        # Lazily create asyncio.Lock() to avoid Python 3.9 event loop issues
        self._lock = None
        if self._lock_init is None:
            self._lock_init = threading.Lock()  # Threading lock for async lock initialization
        self._sync_lock = threading.Lock()

        # Token-based limiting
        if self.tokens_per_minute is not None:
            token_burst = self._token_capacity
            self._api_tokens = float(token_burst)
        else:
            self._api_tokens = float('inf')
        self._api_tokens_last_update = time.monotonic()
        # Lazily create asyncio.Lock() to avoid Python 3.9 event loop issues
        self._api_tokens_lock = None
        if self._api_tokens_lock_init is None:
            self._api_tokens_lock_init = threading.Lock()  # Threading lock for async lock initialization
        self._sync_api_tokens_lock = threading.Lock()

        # Default implementations (can be overridden for testing)
        if self._get_time is None:
            self._get_time = time.monotonic
        if self._sleep is None:
            self._sleep = step_sleep
        if self._async_sleep is None:
            self._async_sleep = asyncio.sleep

    def _get_lock(self) -> asyncio.Lock:
        """Get or create the request lock lazily (Python 3.9 compatible)."""
        if self._lock is None:
            with self._lock_init:  # Thread-safe initialization
                if self._lock is None:  # Double-check after acquiring lock
                    self._lock = asyncio.Lock()
        return self._lock

    def _get_api_tokens_lock(self) -> asyncio.Lock:
        """Get or create the API tokens lock lazily (Python 3.9 compatible)."""
        if self._api_tokens_lock is None:
            with self._api_tokens_lock_init:  # Thread-safe initialization
                if self._api_tokens_lock is None:  # Double-check after acquiring lock
                    self._api_tokens_lock = asyncio.Lock()
        return self._api_tokens_lock

    @property
    def _rate(self) -> float:
        """Requests per second."""
        if self.requests_per_minute is None:
            return float('inf')
        return self.requests_per_minute / 60.0

    @property
    def _token_rate(self) -> float:
        """API tokens per second."""
        if self.tokens_per_minute is None:
            return float('inf')
        return self.tokens_per_minute / 60.0

    def _refill(self) -> None:
        """Refill request tokens based on elapsed time."""
        if self.requests_per_minute is None:
            return
        now = self._get_time()
        elapsed = now - self._last_update
        self._tokens = min(self.burst, self._tokens + elapsed * self._rate)
        self._last_update = now

    @property
    def _token_capacity(self) -> int:
        """Maximum number of API tokens the bucket can hold."""
        return max(self.burst, (self.tokens_per_minute or 0) // 60, 1)

    def _refill_api_tokens(self) -> None:
        """Refill API tokens based on elapsed time."""
        if self.tokens_per_minute is None:
            return
        now = self._get_time()
        elapsed = now - self._api_tokens_last_update
        token_burst = self._token_capacity
        self._api_tokens = min(token_burst, self._api_tokens + elapsed * self._token_rate)
        self._api_tokens_last_update = now

    def _wait_time(self) -> float:
        """Calculate time to wait for next request token."""
        if self.requests_per_minute is None or self._tokens >= 1.0:
            return 0.0
        return (1.0 - self._tokens) / self._rate

    def _wait_time_for_tokens(self, num_tokens: int) -> float:
        """Calculate time to wait for API tokens."""
        if self.tokens_per_minute is None or self._api_tokens >= num_tokens:
            return 0.0
        tokens_needed = num_tokens - self._api_tokens
        return tokens_needed / self._token_rate

    def _take_or_wait(self) -> float:
        """Take a request slot and return 0, or return the seconds to wait first.

        Uses thread locks only, so sync and async callers share one critical
        section and the limiter is not bound to any event loop.
        """
        with self._sync_api_tokens_lock:
            self._refill_api_tokens()
            if self._api_tokens < 0:  # usage recorded past the quota
                return -self._api_tokens / self._token_rate
        if self.requests_per_minute is None:
            return 0.0
        with self._sync_lock:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return 0.0
            return self._wait_time()

    def record_tokens(self, num_tokens: int) -> None:
        """Debit actual usage so subsequent requests wait for the bucket to refill.

        Usage is measured after the request, so concurrent in-flight requests may
        exceed the allowance together. The resulting debt delays later requests.
        """
        if self.tokens_per_minute is None or not num_tokens:
            return
        with self._sync_api_tokens_lock:
            self._refill_api_tokens()
            self._api_tokens -= num_tokens

    def acquire(self) -> None:
        """Acquire a request token, blocking if necessary.

        Also waits while recorded token usage exceeds ``tokens_per_minute``.
        This is the synchronous version. Use acquire_async() for async code.

        Raises:
            InterruptedError: The turn ended during the wait; no slot is taken.
        """
        if self.requests_per_minute is None and self.tokens_per_minute is None:
            return

        while True:
            if left_behind():
                raise InterruptedError("Rate limit wait abandoned: the turn is over")
            wait = self._take_or_wait()
            if wait <= 0:
                return
            logger.debug(f"Rate limit: waiting {wait:.2f}s before next request")
            self._sleep(wait)

    def _take_token_chunk(self, remaining: int) -> tuple[int, float]:
        """Consume at most one burst, or return how long it needs to refill."""
        with self._sync_api_tokens_lock:
            self._refill_api_tokens()
            chunk = min(remaining, self._token_capacity)
            wait = self._wait_time_for_tokens(chunk)
            if wait > 0:
                return 0, wait
            self._api_tokens -= chunk
            return chunk, 0.0

    def acquire_tokens(self, num_tokens: int) -> None:
        """Acquire API tokens, blocking if necessary.

        Args:
            num_tokens: Number of API tokens to acquire

        Requests larger than the bucket consume successive bursts and wait
        for the remaining tokens to refill.
        """
        if self.tokens_per_minute is None:
            return

        while num_tokens > 0:
            taken, wait = self._take_token_chunk(num_tokens)
            num_tokens -= taken
            if wait > 0:
                logger.debug(f"Token limit: waiting {wait:.2f}s for {num_tokens} tokens")
                self._sleep(wait)

    async def acquire_async(self) -> None:
        """Acquire a request token asynchronously, waiting if necessary.

        This is the async version. Use acquire() for sync code.
        """
        if self.requests_per_minute is None and self.tokens_per_minute is None:
            return

        while True:
            wait = self._take_or_wait()
            if wait <= 0:
                return
            logger.debug(f"Rate limit: waiting {wait:.2f}s before next request")
            await self._async_sleep(wait)

    async def acquire_tokens_async(self, num_tokens: int) -> None:
        """Acquire API tokens asynchronously.

        Args:
            num_tokens: Number of API tokens to acquire

        Requests larger than the bucket consume successive bursts and wait
        for the remaining tokens to refill.
        """
        if self.tokens_per_minute is None:
            return

        while num_tokens > 0:
            taken, wait = self._take_token_chunk(num_tokens)
            num_tokens -= taken
            if wait > 0:
                logger.debug(f"Token limit: waiting {wait:.2f}s for {num_tokens} tokens")
                await self._async_sleep(wait)

    def try_acquire(self) -> bool:
        """Try to acquire a token without blocking.

        Returns:
            True if token acquired, False if rate limit exceeded
        """
        # Match acquire() without sleeping or spending a request slot
        # while recorded API usage is still over budget.
        if self.tokens_per_minute is not None:
            with self._sync_api_tokens_lock:
                self._refill_api_tokens()
                if self._api_tokens < 0:
                    return False

        if self.requests_per_minute is None:
            return True

        with self._sync_lock:
            self._refill()
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return True
        return False

    def reset(self) -> None:
        """Reset the rate limiter to initial state."""
        with self._sync_lock:
            if self.requests_per_minute is not None:
                self._tokens = float(self.burst)
            self._last_update = self._get_time()
        with self._sync_api_tokens_lock:
            if self.tokens_per_minute is not None:
                token_burst = self._token_capacity
                self._api_tokens = float(token_burst)
            self._api_tokens_last_update = self._get_time()

    def wait_for_retry(self, retry_delay: float) -> None:
        """Wait for a specified retry delay (for handling 429 errors).

        Args:
            retry_delay: Delay in seconds to wait
        """
        delay = min(retry_delay, self.max_retry_delay)
        logger.info(f"Rate limit exceeded, waiting {delay:.1f}s before retry")
        self._sleep(delay)

    async def wait_for_retry_async(self, retry_delay: float) -> None:
        """Asynchronously wait for a specified retry delay.

        Args:
            retry_delay: Delay in seconds to wait
        """
        delay = min(retry_delay, self.max_retry_delay)
        logger.info(f"Rate limit exceeded, waiting {delay:.1f}s before retry")
        await self._async_sleep(delay)

    @property
    def available_tokens(self) -> float:
        """Get current available request tokens (for monitoring)."""
        with self._sync_lock:
            self._refill()
            return self._tokens

    @property
    def available_api_tokens(self) -> float:
        """Get current available API tokens (for monitoring)."""
        with self._sync_api_tokens_lock:
            self._refill_api_tokens()
            return self._api_tokens

    def __repr__(self) -> str:
        parts = []
        if self.requests_per_minute is not None:
            parts.append(f"rpm={self.requests_per_minute}")
        if self.tokens_per_minute is not None:
            parts.append(f"tpm={self.tokens_per_minute}")
        parts.append(f"burst={self.burst}")
        return f"RateLimiter({', '.join(parts)})"
