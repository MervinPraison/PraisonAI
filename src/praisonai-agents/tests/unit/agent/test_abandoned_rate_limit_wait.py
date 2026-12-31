"""A wait for a rate-limit slot that its turn has left behind takes no slot later."""
import asyncio
import threading

import pytest

pytest.importorskip("litellm")

from praisonaiagents.llm import RateLimiter  # noqa: E402
from praisonaiagents.utils import turn_limit  # noqa: E402
from tests.unit.agent.test_turn_time_limit import IGNORED, LIMIT, ROUTES, _own_home, make, run, server  # noqa: E402,F401  (fixtures)


class Limiter(RateLimiter):
    """One slot, taken. The next one is there after any wait."""

    def __init__(self):
        super().__init__(requests_per_minute=1)
        self.waiting, self.ended, self.now = threading.Event(), threading.Event(), 0.0
        self._get_time, self._real_sleep, self._sleep = lambda: self.now, self._sleep, self._wait
        self.reset()
        assert self.try_acquire()

    def _wait(self, seconds):
        self.waiting.set()
        self._real_sleep(IGNORED)
        self.now += seconds

    def acquire(self):
        try:
            super().acquire()
        finally:
            self.ended.set()


@pytest.mark.parametrize("route", ROUTES)
def test_a_turn_that_ends_during_the_wait_uses_no_slot(server, route):
    agent, limiter = make(server, route), Limiter()
    agent._rate_limiter = limiter
    agent.max_execution_time = LIMIT
    out, elapsed = run(agent, "chat")
    assert "timeout" in str(out) and limiter.waiting.is_set()
    assert limiter.ended.wait(IGNORED / 4)  # the wait does not go on by itself
    assert elapsed < IGNORED / 2
    assert limiter.available_tokens == 1
    agent.max_execution_time = None
    assert agent.chat("again") == "late"  # the next turn gets that slot
    assert limiter.available_tokens == 0
    assert server.requests == 1


@pytest.mark.parametrize("how", ["call", "acall"])
def test_only_the_step_that_was_left_counts(how):
    """Its own context says so; the turn's, and a later step's, do not."""
    seen, left, go_on, ended = [], [False], threading.Event(), threading.Event()

    def check():
        if left[0]:
            raise InterruptedError("timeout")

    def step():
        seen.append(turn_limit.left_behind())
        left[0] = True
        go_on.wait(5)
        seen.append(turn_limit.left_behind())
        ended.set()

    async def alimited(fn):
        return await turn_limit.acall(check, asyncio.to_thread(fn))

    async def main():
        with pytest.raises(InterruptedError):
            if how == "call":
                turn_limit.call(check, step)
            else:
                await alimited(step)
        assert not turn_limit.left_behind()
        go_on.set()
        assert await asyncio.to_thread(ended.wait, 5)
        left[0] = False
        later = turn_limit.call(check, turn_limit.left_behind) if how == "call" else (
            await alimited(turn_limit.left_behind))
        assert not later

    asyncio.run(main())
    assert seen == [False, True]
