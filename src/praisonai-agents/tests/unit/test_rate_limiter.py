"""
TDD Tests for Rate Limiter.

These tests are written FIRST before implementation.
"""

import pytest
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch


class _FakeClock:
    """A frozen clock that only moves when the limiter sleeps.

    ``install`` swaps the limiter's clock and both sleeps, then calls
    ``reset()`` so the bucket's last-refill time is read from THIS clock.
    Swapping ``_get_time`` alone leaves ``_last_update`` on the host's
    ``time.monotonic()``: the first refill then sees a huge negative elapsed
    time, and for some host clock values float rounding leaves the bucket at
    0.9999999999998 tokens with a wait too small to move the fake clock, so
    ``acquire()`` loops forever (the 120 s pytest-timeout seen in CI).
    """

    def __init__(self, max_sleeps=1000):
        self.now = 0.0
        self.sleeps = []
        self._max_sleeps = max_sleeps

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        if len(self.sleeps) > self._max_sleeps:
            raise AssertionError(f"limiter slept {len(self.sleeps)} times; it is spinning")
        self.now += seconds

    async def async_sleep(self, seconds):
        self.sleep(seconds)

    def install(self, limiter):
        limiter._get_time = self.time
        limiter._sleep = self.sleep
        limiter._async_sleep = self.async_sleep
        limiter.reset()
        return self


class TestRateLimiterBasic:
    """Test basic rate limiter functionality."""
    
    def test_rate_limiter_exists(self):
        """RateLimiter class should exist in praisonaiagents.llm."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60)
        assert limiter is not None
    
    def test_rate_limiter_rpm_parameter(self):
        """RateLimiter should accept requests_per_minute."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60)
        assert limiter.requests_per_minute == 60
    
    def test_rate_limiter_acquire_sync(self):
        """RateLimiter.acquire() should block if rate exceeded."""
        from praisonaiagents.llm import RateLimiter
        
        # 1 request per second = 60 per minute
        limiter = RateLimiter(requests_per_minute=60)
        
        # First acquire should be instant
        start = time.monotonic()
        limiter.acquire()
        elapsed = time.monotonic() - start
        assert elapsed < 0.1  # Should be nearly instant
    
    def test_rate_limiter_blocks_when_exceeded(self):
        """RateLimiter should block when rate is exceeded."""
        from praisonaiagents.llm import RateLimiter
        
        # Very low rate: 6 per minute = 1 per 10 seconds
        # But we'll use a mock clock to test without waiting
        limiter = RateLimiter(requests_per_minute=6)
        clock = _FakeClock().install(limiter)

        # First request should pass
        limiter.acquire()
        assert clock.sleeps == []

        # Second request should need to wait ~10 seconds
        # (but our mock sleep just advances time)
        limiter.acquire()

        # Time should have advanced
        assert clock.now == pytest.approx(10.0)

    @pytest.mark.parametrize(
        "host_monotonic",
        # Host clock values at construction that made the old test spin forever
        # (found by scanning 20,000 values; the CI runner hit one like them).
        [509.6111436902584, 16378.070019835244, 65528.75702329455],
    )
    def test_blocks_when_exceeded_whatever_the_host_clock(self, host_monotonic):
        """The fake-clock test must not depend on time.monotonic() at construction."""
        from praisonaiagents.llm import RateLimiter
        from praisonaiagents.llm import rate_limiter as rate_limiter_module

        with patch.object(rate_limiter_module.time, "monotonic", return_value=host_monotonic):
            limiter = RateLimiter(requests_per_minute=6)
        clock = _FakeClock().install(limiter)

        limiter.acquire()
        limiter.acquire()

        assert clock.now == pytest.approx(10.0)
        assert len(clock.sleeps) <= 2
    
    def test_rate_limiter_token_bucket(self):
        """RateLimiter should use token bucket algorithm."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60, burst=5)
        
        # Reset internal state with mock time
        mock_time = [0.0]
        limiter._get_time = lambda: mock_time[0]
        limiter._sleep = lambda s: mock_time.__setitem__(0, mock_time[0] + s)
        limiter._tokens = 5.0  # Reset tokens to burst size
        limiter._last_update = 0.0  # Reset last update
        
        for _ in range(5):
            limiter.acquire()
        
        # Should not have waited much (burst allows 5 instant requests)
        assert mock_time[0] < 1.0


class TestRateLimiterAsync:
    """Test async rate limiter functionality."""
    
    @pytest.mark.asyncio
    async def test_rate_limiter_acquire_async(self):
        """RateLimiter.acquire_async() should work with async."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60)
        
        # Should have async acquire method
        await limiter.acquire_async()
    
    @pytest.mark.asyncio
    async def test_rate_limiter_async_blocks(self):
        """Async acquire should also respect rate limits."""
        from praisonaiagents.llm import RateLimiter

        limiter = RateLimiter(requests_per_minute=6)
        # The limiter binds asyncio.sleep when it is built, so patching
        # asyncio.sleep afterwards never reached it: this test used to really
        # sleep 10 s. Inject the sleep (and clock) instead.
        clock = _FakeClock().install(limiter)

        await limiter.acquire_async()
        await limiter.acquire_async()

        # Should have requested a ~10 s wait (6 per minute) via the fake sleep;
        # no wall-clock assertion, so a slow CI runner cannot fail it.
        assert clock.sleeps == [pytest.approx(10.0)]
        assert clock.now == pytest.approx(10.0)


class TestRateLimiterAgentIntegration:
    """Test rate limiter integration with Agent."""
    
    def test_agent_accepts_rate_limiter(self):
        """Agent should accept rate_limiter parameter."""
        from praisonaiagents import Agent
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60)
        
        agent = Agent(
            name="Test",
            instructions="Test agent",
            rate_limiter=limiter
        )
        assert agent is not None
        assert getattr(agent, '_rate_limiter', None) is limiter or \
               getattr(agent, 'rate_limiter', None) is limiter
    
    def test_agent_rate_limiter_reaches_the_model_call_path(self, monkeypatch):
        """The agent hands its limiter to the request path, not to the turn.

        A turn may make several billed requests (one per tool round), so the
        token is taken per request inside the loop rather than once at the top
        of the turn (issue #6931).
        """
        from praisonaiagents import Agent
        from praisonaiagents.llm import RateLimiter

        # No request is made (the model call is patched); the key only lets the
        # agent build its client. Isolate model resolution from the developer's
        # environment: a provider-prefixed OPENAI_MODEL_NAME (or any provider
        # credential in the default-model scan) would send the agent down the
        # custom-LLM path, where _loop_usage_kwargs() carries no limiter and the
        # assertion below fails for a reason unrelated to this behaviour.
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
        for _credential in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
                            "GROQ_API_KEY", "COHERE_API_KEY", "OLLAMA_HOST"):
            monkeypatch.delenv(_credential, raising=False)
        # The resolved default model is cached on the class across tests.
        monkeypatch.setattr(Agent, "_default_model", None)
        monkeypatch.setattr(Agent, "_default_model_checked", False)

        limiter = RateLimiter(requests_per_minute=60)
        acquire_count = [0]
        original_acquire = limiter.acquire

        def counting_acquire():
            acquire_count[0] += 1
            return original_acquire()

        limiter.acquire = counting_acquire

        agent = Agent(
            name="Test",
            instructions="Test agent",
            rate_limiter=limiter
        )

        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="mocked"))])
        with patch.object(agent, '_chat_completion', return_value=response):
            assert agent.chat("Hello") == "mocked"

        # The mocked turn makes no model request, so it takes no token...
        assert acquire_count[0] == 0
        # ...and the limiter is carried to the loop that does.
        assert agent._loop_usage_kwargs()["rate_limiter"] is limiter


class TestRateLimiterZeroOverhead:
    """Test that rate limiter has zero overhead when not used."""
    
    def test_no_rate_limiter_no_overhead(self):
        """When no rate limiter, should not add any overhead."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="Test",
            instructions="Test agent"
            # No rate_limiter
        )
        
        # Should not have rate limiter
        assert getattr(agent, '_rate_limiter', None) is None
    
    def test_rate_limiter_none_check_fast(self):
        """Checking for None rate limiter should be O(1)."""
        from praisonaiagents.llm import RateLimiter
        
        # This is more of a design requirement than a test
        # The implementation should do: if self._rate_limiter: self._rate_limiter.acquire()


class TestRateLimiterConfiguration:
    """Test rate limiter configuration options."""
    
    def test_rate_limiter_default_burst(self):
        """RateLimiter should have sensible default burst."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60)
        # Default burst should be 1 or based on rpm
        assert hasattr(limiter, 'burst') or hasattr(limiter, '_burst')
    
    def test_rate_limiter_custom_burst(self):
        """RateLimiter should accept custom burst parameter."""
        from praisonaiagents.llm import RateLimiter
        
        limiter = RateLimiter(requests_per_minute=60, burst=10)
        burst = getattr(limiter, 'burst', None) or getattr(limiter, '_burst', None)
        assert burst == 10
    
    def test_rate_limiter_tpm_optional(self):
        """RateLimiter should optionally accept tokens_per_minute."""
        from praisonaiagents.llm import RateLimiter
        
        # Should not raise
        limiter = RateLimiter(
            requests_per_minute=60,
            tokens_per_minute=100000
        )
        assert limiter is not None


class TestRateLimiterDeterministic:
    """Test that rate limiter is deterministic for testing."""
    
    def test_injectable_clock(self):
        """RateLimiter should allow injecting clock for testing."""
        from praisonaiagents.llm import RateLimiter
        
        mock_time = [0.0]
        
        limiter = RateLimiter(requests_per_minute=60)
        limiter._get_time = lambda: mock_time[0]
        
        # Should use our mock time
        t1 = limiter._get_time()
        mock_time[0] = 100.0
        t2 = limiter._get_time()
        
        assert t1 == 0.0
        assert t2 == 100.0
    
    def test_injectable_sleep(self):
        """RateLimiter should allow injecting sleep for testing."""
        from praisonaiagents.llm import RateLimiter
        
        sleep_calls = []
        current_time = [0.0]  # Use list to allow modification from lambda
        
        def mock_sleep(duration):
            sleep_calls.append(duration)
            current_time[0] += duration  # Advance time when sleep is called
        
        limiter = RateLimiter(requests_per_minute=60)
        limiter._sleep = mock_sleep
        limiter._get_time = lambda: current_time[0]
        
        # Force a wait scenario
        limiter._tokens = 0  # No tokens available
        limiter._last_update = 0.0
        
        limiter.acquire()
        
        # Should have called our mock sleep at least once
        assert len(sleep_calls) > 0


@pytest.mark.parametrize("rpm", [None, 60])
def test_try_acquire_respects_recorded_token_debt(rpm):
    from praisonaiagents.llm.rate_limiter import RateLimiter

    limiter = RateLimiter(requests_per_minute=rpm, tokens_per_minute=60, burst=1)
    clock = _FakeClock().install(limiter)
    limiter.record_tokens(2)
    assert not limiter.try_acquire()
    assert clock.sleeps == []
    if rpm is not None:
        assert limiter.available_tokens == 1

    clock.now += 1
    assert limiter.try_acquire()
    if rpm is not None:
        assert not limiter.try_acquire()
    assert clock.sleeps == []
