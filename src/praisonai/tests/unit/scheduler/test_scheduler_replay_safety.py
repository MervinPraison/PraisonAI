"""Scheduler retries must not re-run a task that carries an effectful tool (Issue #6639)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from praisonai.scheduler.agent_scheduler import AgentScheduler
from praisonai.scheduler.async_agent_scheduler import AsyncAgentScheduler


def _tool(name, restart_safe=None):
    def fn():
        return name
    fn.__name__ = name
    if restart_safe is not None:
        fn.restart_safe = restart_safe
    return fn


def _agent(*tools):
    agent = Mock()
    agent.tools = list(tools)
    agent.agents, agent._turns_in_flight = None, 0
    agent.start = Mock(side_effect=RuntimeError("boom"))
    return agent


def _litellm_cut(agent, reason="timeout"):
    """End a turn of the fake ``agent`` as the LiteLLM route does: reply with a notice and record it."""
    from praisonaiagents.agent import chat_mixin
    from praisonaiagents.agent.tool_execution import _active_turn_cancel

    turn = chat_mixin._enter_turn(agent, SimpleNamespace(timed_out=reason == "timeout"))
    notice = _active_turn_cancel.get()[2]["notice"] = f"Task interrupted: {reason}"
    chat_mixin._exit_turn(agent, turn)
    agent.last_stop_reason = "completed"  # another run on the shared agent has begun
    return notice


def _run_sync(agent, max_retries=3):
    scheduler = AgentScheduler(agent, "task")
    with patch.object(scheduler._stop_event, "wait", return_value=False):
        scheduler._execute_with_retry(max_retries)
    return scheduler


def test_effectful_tool_blocks_rerun():
    agent = _agent(_tool("send_email", restart_safe=False))
    on_failure = Mock()
    scheduler = AgentScheduler(agent, "task", on_failure=on_failure)
    with patch.object(scheduler._stop_event, "wait", return_value=False):
        scheduler._execute_with_retry(3)
    assert agent.start.call_count == 1
    assert scheduler._failure_count == 1
    on_failure.assert_called_once()


def test_idempotent_and_undeclared_tools_still_retry():
    agent = _agent(_tool("search", restart_safe=True), _tool("lookup"))
    _run_sync(agent)
    assert agent.start.call_count == 3


def test_effectful_tool_on_team_member_blocks_rerun():
    member = Mock()
    member.tools = [_tool("charge_card", restart_safe=False)]
    team = _agent()
    team.agents = [member]
    _run_sync(team)
    assert team.start.call_count == 1


def test_async_effectful_tool_blocks_rerun():
    agent = _agent(_tool("send_email", restart_safe=False))
    del agent.astart
    scheduler = AsyncAgentScheduler(agent, "task")

    async def run():
        with patch.object(scheduler, "_sleep_or_stop", side_effect=lambda _: asyncio.sleep(0, result=False)):
            await scheduler._execute_with_retry(3)

    asyncio.run(run())
    assert agent.start.call_count == 1
    assert scheduler._failure_count == 1


def test_async_undeclared_tools_still_retry():
    agent = _agent(_tool("lookup"))
    del agent.astart
    scheduler = AsyncAgentScheduler(agent, "task")

    async def fake_sleep(_):
        return False

    async def run():
        with patch.object(scheduler, "_sleep_or_stop", side_effect=fake_sleep):
            await scheduler._execute_with_retry(3)

    asyncio.run(run())
    assert agent.start.call_count == 3


def test_effectful_task_tool_blocks_rerun():
    task = Mock()
    task.tools = [_tool("place_order", restart_safe=False)]
    team = _agent()
    team.agents = [Mock(tools=[])]
    team.tasks = {0: task}
    _run_sync(team)
    assert team.start.call_count == 1


def test_effectful_global_registry_tool_blocks_rerun():
    agent = _agent()
    agent._allow_global_tools = True
    registry = Mock()
    registry.get_all.return_value = {"wire": _tool("wire", restart_safe=False)}
    with patch("praisonaiagents.tools.registry.get_registry", return_value=registry):
        _run_sync(agent)
    assert agent.start.call_count == 1


def test_global_registry_ignored_when_not_enabled():
    agent = _agent()
    agent._allow_global_tools = False
    registry = Mock()
    registry.get_all.return_value = {"wire": _tool("wire", restart_safe=False)}
    with patch("praisonaiagents.tools.registry.get_registry", return_value=registry):
        _run_sync(agent)
    assert agent.start.call_count == 3


def test_failure_message_reports_actual_attempts():
    agent = _agent(_tool("send_email", restart_safe=False))
    on_failure = Mock()
    scheduler = AgentScheduler(agent, "task", on_failure=on_failure)
    with patch.object(scheduler._stop_event, "wait", return_value=False):
        scheduler._execute_with_retry(3)
    on_failure.assert_called_once_with("Failed after 1 attempts: boom")


@pytest.mark.parametrize("reason", ["timeout", "cancelled"])
@pytest.mark.parametrize("route", ["native", "litellm", "litellm, caller-mode autonomy"])
def test_a_stopped_agent_is_not_run_again(route, reason):
    """Out of its own time limit, or cancelled: its undeclared tools may have run too."""
    agent = _agent(_tool("lookup"))
    if route == "native":
        agent.start.side_effect = InterruptedError(f"OpenAI request cancelled: {reason}")
    elif route == "litellm":
        agent.start.side_effect = lambda task: _litellm_cut(agent, reason)
    else:
        agent.start.side_effect = lambda task: SimpleNamespace(
            success=True, completion_reason="caller_mode", output=_litellm_cut(agent, reason))
    assert _run_sync(agent)._failure_count == 1
    assert agent.start.call_count == 1

    del agent.astart
    scheduler = AsyncAgentScheduler(agent, "task")

    async def run():
        with patch.object(scheduler, "_sleep_or_stop", side_effect=lambda _: asyncio.sleep(0, result=False)):
            await scheduler._execute_with_retry(3)

    asyncio.run(run())
    assert (agent.start.call_count, scheduler._failure_count) == (2, 1)


@pytest.mark.parametrize("last_stop_reason", ["completed", "timeout"])
def test_an_answer_that_begins_like_the_stop_notice_is_kept(last_stop_reason):
    """The turn's own record decides, not the text, nor what another run left on a shared agent."""
    agent = _agent()
    agent.start.side_effect = None
    agent.start.return_value = "Task interrupted: timeout is what the log says."
    agent.last_stop_reason = last_stop_reason
    assert _run_sync(agent)._failure_count == 0
    assert agent.start.call_count == 1


@pytest.mark.parametrize("reason", ["timeout", "cancelled", "max_iterations", "doom_loop", "needs_help"])
def test_an_autonomous_run_without_an_answer_is_one_failed_run(reason):
    """Such a run returns a result with success=False instead of raising."""
    async def astart(task):
        ran.append(task)
        return SimpleNamespace(success=False, completion_reason=reason, output="partial")

    ran, delivered = [], []
    agent = _agent(_tool("lookup"))
    agent.astart = astart
    assert _run_sync(agent)._failure_count == 1
    assert len(ran) == 1

    scheduler = AsyncAgentScheduler(agent, "task", on_success=delivered.append)

    async def run():
        with patch.object(scheduler, "_sleep_or_stop", side_effect=lambda _: asyncio.sleep(0, result=False)):
            await scheduler._execute_with_retry(3)

    asyncio.run(run())
    assert (len(ran), scheduler._failure_count, scheduler._success_count, delivered) == (2, 1, 0, [])
