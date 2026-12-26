"""The sync and the async scheduler decide in the same way whether and when to try again (#8458)."""

import asyncio
from concurrent.futures import TimeoutError as FuturesTimeout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from praisonai.scheduler.agent_scheduler import AgentScheduler
from praisonai.scheduler.async_agent_scheduler import AsyncAgentScheduler
from praisonai.scheduler.shared import backoff_delay

both_schedulers = pytest.mark.parametrize("scheduler_class", [AgentScheduler, AsyncAgentScheduler])
both_failures = pytest.mark.parametrize("times_out", [False, True], ids=["raises", "times out"])


def _run(scheduler_class, times_out=False, tools=(), stop=False, max_retries=3):
    """Run a task that always fails. Waits are recorded, not slept; ``stop`` ends the first one."""
    attempts, waits, failures = [], [], []
    scheduler = scheduler_class(SimpleNamespace(name="a", tools=list(tools)), "task",
                                timeout=0.01 if times_out else None, on_failure=failures.append)
    scheduler._update_state_if_daemon = lambda: None  # it reads the home folder

    def wait(seconds):
        waits.append(seconds)
        return stop

    if scheduler_class is AsyncAgentScheduler:
        async def execute(task):
            attempts.append(task)
            if times_out:
                await asyncio.Event().wait()  # until wait_for() cancels it
            raise RuntimeError("boom")

        async def sleep_or_stop(seconds):
            return wait(seconds)

        scheduler._executor = SimpleNamespace(execute=execute)
        scheduler._sleep_or_stop = sleep_or_stop
        asyncio.run(scheduler._execute_with_retry(max_retries))
    else:
        def execute(task):
            attempts.append(task)
            raise RuntimeError("boom")

        def submit(run, execute, task):  # a pool whose work never ends in time
            attempts.append(task)
            return Mock(**{"result.side_effect": FuturesTimeout, "cancel.return_value": True})

        scheduler._executor = SimpleNamespace(execute=execute)
        scheduler._get_timeout_executor = lambda: SimpleNamespace(submit=submit)
        scheduler._stop_event = SimpleNamespace(wait=wait)
        scheduler._execute_with_retry(max_retries)
    return SimpleNamespace(scheduler=scheduler, attempts=len(attempts), waits=waits, failures=failures)


@both_failures
@both_schedulers
def test_a_run_that_always_fails_waits_longer_each_time(scheduler_class, times_out):
    with patch("praisonai.scheduler._base_scheduler.logger") as logger:
        ran = _run(scheduler_class, times_out)
    assert ran.attempts == 3
    assert ran.waits == [pytest.approx(30, rel=0.11), pytest.approx(60, rel=0.11)]  # jitter is 10%
    assert (ran.scheduler._execution_count, ran.scheduler._failure_count) == (1, 1)
    logger.error.assert_not_called()  # the last attempt is no refusal to retry

    [failure] = ran.failures
    if scheduler_class is AgentScheduler:
        reason = "Execution exceeded 0.01s timeout" if times_out else "boom"
        assert failure == f"Failed after 3 attempts: {reason}"
    else:
        assert isinstance(failure, asyncio.TimeoutError if times_out else RuntimeError)


@both_failures
@both_schedulers
def test_a_tool_that_is_not_restart_safe_gives_one_attempt(scheduler_class, times_out):
    def pay():
        """Pay the bill."""

    pay.restart_safe = False
    with patch("praisonai.scheduler._base_scheduler.logger") as logger:
        ran = _run(scheduler_class, times_out, tools=[pay])
    assert (ran.attempts, ran.waits) == (1, [])
    assert (ran.scheduler._failure_count, len(ran.failures)) == (1, 1)
    logger.error.assert_called_once()
    assert logger.error.call_args[0][0].startswith("Not retrying: ")


@both_failures
@both_schedulers
def test_a_stop_during_the_wait_is_not_a_failure(scheduler_class, times_out):
    ran = _run(scheduler_class, times_out, stop=True)
    assert (ran.attempts, len(ran.waits)) == (1, 1)
    assert (ran.scheduler._failure_count, ran.failures) == (0, [])


@both_schedulers
def test_a_single_attempt_does_not_wait(scheduler_class):
    ran = _run(scheduler_class, max_retries=1)
    assert (ran.attempts, ran.waits, ran.scheduler._failure_count) == (1, [], 1)


@pytest.mark.parametrize("times_out, text", [(True, "timeout"), (False, "boom")])
def test_the_async_log_tells_a_timeout_from_other_errors(times_out, text):
    """The error of ``wait_for`` has no text."""
    with patch("praisonai.scheduler.async_agent_scheduler.logger") as logger:
        _run(AsyncAgentScheduler, times_out, max_retries=1)
    line = logger.error.call_args_list[0][0][0]
    assert text in line
    assert ("timeout" in line) is times_out


def test_the_delay_doubles_up_to_the_cap():
    delays = [backoff_delay(attempt, jitter=0) for attempt in range(6)]
    assert delays == [30, 60, 120, 240, 300, 300]


def test_the_delay_follows_its_parameters():
    delays = [backoff_delay(attempt, base=3, initial=2, cap=20, jitter=0) for attempt in range(4)]
    assert delays == [2, 6, 18, 20]
