"""Why a turn stopped, and that its limits also hold while it waits for a rate-limit slot.

Uses the local server of ``test_turn_time_limit``; nothing leaves the machine.
"""
import asyncio
import time

import pytest

pytest.importorskip("litellm")

from praisonaiagents.agent.interrupt import InterruptController  # noqa: E402
from praisonaiagents.errors import BudgetExceededError  # noqa: E402
from praisonaiagents.agent.retry_utils import RetryBackoffConfig  # noqa: E402
from praisonaiagents.llm.llm import LLM  # noqa: E402
from praisonaiagents.llm.rate_limiter import RateLimiter  # noqa: E402

from .test_turn_time_limit import IGNORED, LIMIT, MODES, ROUTES, Token, _own_home, make, run, server  # noqa: E402,F401
from .test_turn_stop_outcomes import answer_with  # noqa: E402


@pytest.mark.parametrize("run_async", [False, True], ids=["run_autonomous", "run_autonomous_async"])
@pytest.mark.parametrize("route", ROUTES)
def test_an_autonomous_run_cut_by_the_agents_own_limit_timed_out(server, route, run_async):
    agent = make(server, route, autonomy=True)
    agent.max_execution_time = LIMIT
    server.mode = "silent"
    result = asyncio.run(agent.run_autonomous_async("go")) if run_async else agent.run_autonomous("go")
    assert (result.completion_reason, result.success) == ("timeout", False)


@pytest.mark.parametrize("options", [{"autonomy": True}, {"autonomy": {"mode": "iterative"}}, {}],
                         ids=["caller", "iterative", "outcome"])
@pytest.mark.parametrize("route", ["native", "litellm"])
def test_the_timeout_of_astart_is_the_stop_reason(server, route, options):
    agent = make(server, route, **options)
    server.mode = "silent"

    async def go():
        result = await agent.astart("go", timeout=LIMIT, return_outcome=not options)
        others = asyncio.all_tasks() - {asyncio.current_task()}
        if others:  # return_outcome does not wait for the clean-up of the turn
            await asyncio.wait(others, timeout=2)
        return result

    result = asyncio.run(go())
    assert getattr(result, "completion_reason", None) == "timeout" or result.reason == "hard_timeout"
    assert agent.last_stop_reason == "timeout"
    server.mode = "ok"
    asyncio.run(agent.achat("again"))
    assert agent.last_stop_reason == "completed"


def test_an_autonomous_run_that_fails_is_still_an_error(server, monkeypatch):
    agent = make(server, "native", autonomy=True)

    async def broken(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(agent, "achat", broken)
    agent._last_stop_reason = "timeout"  # left by an earlier turn
    assert agent.run_autonomous("go").completion_reason == "error"


class CustomLLM(LLM):
    """Sends its requests itself, so the agent waits for the slot before calling it."""

    def get_response(self, **kwargs):
        return "late"

    async def get_response_async(self, **kwargs):
        return "late"


def spent_limiter():
    limiter = RateLimiter(requests_per_minute=60 / IGNORED)  # one slot each IGNORED seconds
    limiter.acquire()
    return limiter


@pytest.mark.parametrize("how", ["limit", "cancel"])
@pytest.mark.parametrize("route,mode", [
    *((r, m) for r in ROUTES for m in MODES), *((r, m) for r in ("custom", "cli", "backend") for m in ("chat", "achat"))])
def test_a_wait_for_a_slot_ends_with_the_turn(server, route, mode, how):
    agent = make(server, route if route in ROUTES else "litellm")
    if route == "cli":
        agent._cli_backend = object()  # never reached
    if route == "backend":
        agent.backend = object()  # never reached
    if route == "custom":
        agent.llm_instance = CustomLLM(model="openai/local-model", base_url=server.url)
    agent._rate_limiter = spent_limiter()
    kwargs = {}
    if how == "limit":
        agent.max_execution_time = LIMIT
    else:
        kwargs["cancel_token"] = Token().later()
    out, elapsed = run(agent, mode, **kwargs)
    assert elapsed < IGNORED / 2
    # chat() and achat() return None for an error a custom LLM raises, and keep the error.
    assert ("timeout" if how == "limit" else "user") in str(agent._last_error if route == "custom" else out)
    assert agent.last_stop_reason == ("timeout" if how == "limit" else "cancelled")
    assert server.requests == 0
    assert [m["role"] for m in agent.chat_history] in ([], ["user", "assistant"])


@pytest.mark.parametrize("on_thread", [False, True])
def test_a_custom_llms_own_request_does_not_outwait_the_turn(server, on_thread):
    """Such as the summary that compacts a long history."""
    agent = make(server, "litellm")
    agent.llm_instance = CustomLLM(model="openai/local-model", base_url=server.url)
    agent._rate_limiter = spent_limiter()
    started = time.monotonic()
    with pytest.raises(InterruptedError, match="user"):
        asyncio.run(agent._execute_unified_achat_completion(
            messages=[{"role": "user", "content": "x"}], cancel_token=Token().later(), _sync_rate_limit=on_thread))
    assert time.monotonic() - started < IGNORED / 2


def test_a_stop_during_a_managed_backends_wait_ends_that_turn_only(server):
    class Backend:
        async def execute(self, prompt, **kwargs):
            return "from the backend"

    controller = InterruptController()
    agent = make(server, "native", interrupt_controller=controller)
    agent.backend, agent._rate_limiter = Backend(), spent_limiter()
    controller.request("user")
    assert "user" in str(run(agent, "chat")[0]) and agent.last_stop_reason == "cancelled"
    agent._rate_limiter = None
    assert run(agent, "chat")[0] == run(agent, "achat")[0] == "from the backend"
    assert agent.last_stop_reason == "completed"


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_a_stop_while_a_managed_backend_runs_belongs_to_that_turn(server, mode):
    class Backend:
        async def execute(self, prompt, **kwargs):
            controller.request("user")
            return "from the backend"

    controller = InterruptController()
    agent = make(server, "native", interrupt_controller=controller)
    agent.backend = Backend()
    for _ in range(2):  # the backend goes on to its end; the next turn is not stopped before it starts
        assert run(agent, mode)[0] == "from the backend"
        assert agent.last_stop_reason == "completed"


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_a_stop_asked_for_after_a_stream_ends_the_next_turn_only(server, route):
    controller = InterruptController()
    agent = make(server, route, interrupt_controller=controller)
    assert run(agent, "stream")[0] == "late"
    controller.request("user")
    assert "user" in str(run(agent, "chat")[0])
    assert run(agent, "chat")[0] == "late" and not controller.is_set()


def test_a_streams_retry_waits_for_a_slot_within_the_turn(server, monkeypatch):
    def first():
        """First."""

    agent = make(server, "native", tools=[first, first], retry=RetryBackoffConfig(max_retries=1))
    answer_with(server, ["tools", "error"])
    agent._rate_limiter = RateLimiter(requests_per_minute=60 / IGNORED, burst=2)
    monkeypatch.setattr(agent, "_followup_delay", lambda error, attempt: 0)
    out, elapsed = run(agent, "stream", cancel_token=Token().later())
    assert isinstance(out, InterruptedError) and elapsed < IGNORED / 2
    assert server.requests == 2  # the retry itself waits
    assert agent.last_stop_reason == "cancelled"


def test_a_limit_reached_in_a_streams_before_agent_hook_is_a_timeout(server):
    from praisonaiagents.config.feature_configs import HooksConfig
    from praisonaiagents.hooks import HookEvent, HookResult
    from praisonaiagents.hooks.registry import HookRegistry

    def slow(event):
        time.sleep(LIMIT * 2)
        return HookResult.allow()

    registry = HookRegistry()  # its own: the default one is shared
    agent = make(server, "native", hooks=HooksConfig(registry=registry))
    registry.register_function(event=HookEvent.BEFORE_AGENT, func=slow)
    agent.max_execution_time = LIMIT
    out, _ = run(agent, "stream")
    assert isinstance(out, InterruptedError) and server.requests == 0
    assert agent.last_stop_reason == "timeout"


@pytest.mark.parametrize("run_async", [False, True], ids=["chat", "achat"])
@pytest.mark.parametrize("route", ["native", "litellm"])
def test_a_refused_answer_stops_with_an_error(server, route, run_async):
    agent = make(server, route, guardrails=lambda output: (False, "no"))
    agent.max_guardrail_retries = 0
    server.mode = "ok"
    asyncio.run(agent.achat("go")) if run_async else agent.chat("go")
    assert agent.last_stop_reason == "error"


@pytest.mark.parametrize("run_async", [False, True], ids=["chat", "achat"])
def test_a_budget_that_is_used_up_stops_with_an_error(server, run_async):
    agent = make(server, "native")
    agent._last_stop_reason = "timeout"  # that of an earlier turn
    agent._max_budget = 1e-05  # after the warm-up turn of make()
    server.mode = "ok"
    with pytest.raises(BudgetExceededError):
        asyncio.run(agent.achat("go")) if run_async else agent.chat("go")
    assert agent.last_stop_reason == "error"


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_a_stream_that_ends_by_raising_stops_with_an_error(server, route):
    agent = make(server, route)
    agent._last_stop_reason = "timeout"  # that of an earlier turn
    agent._max_budget = 1e-05
    server.mode = "ok"
    with pytest.raises(BudgetExceededError):
        run(agent, "stream")
    assert agent.last_stop_reason == "error"


@pytest.mark.parametrize("run_async", [False, True], ids=["chat", "achat"])
def test_a_turn_that_fails_in_setup_stops_with_an_error(server, monkeypatch, run_async):
    agent = make(server, "native")
    agent._last_stop_reason = "timeout"  # that of an earlier turn

    def broken(*args, **kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(agent, "_enter_turn_tool_scope", broken)
    with pytest.raises(ValueError):
        asyncio.run(agent.achat("go")) if run_async else agent.chat("go")
    assert agent.last_stop_reason == "error"



def test_a_turn_that_is_cancelled_in_setup_stops_as_cancelled(server, monkeypatch):
    agent = make(server, "native")

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr(agent, "_db", object())
    monkeypatch.setattr(agent, "_ainit_db_session", cancelled)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(agent.achat("go"))
    assert agent.last_stop_reason == "cancelled"
