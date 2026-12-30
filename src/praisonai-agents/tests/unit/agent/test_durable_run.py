"""Tests for opt-in RunJournal integration and explicit resume."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Barrier

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from praisonaiagents import ExecutionConfig
from praisonaiagents.agent.interrupt import InterruptController
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.agent.durable import (
    DurableRunContext,
    _accepts_idempotency_key,
    begin_durable_run,
)
from praisonaiagents.runtime import JournalEvent, RunJournal
from praisonaiagents.runtime.journal import (
    KIND_ITERATION,
    KIND_MODEL_DECISION,
    KIND_TOOL_CALL,
    KIND_TOOL_RESULT,
)


def test_execution_config_durable_defaults_and_round_trip(tmp_path):
    assert ExecutionConfig().durable is False

    config = ExecutionConfig(
        durable=True,
        journal_path=str(tmp_path / "journal.db"),
        resume_run_id="run-1",
    )
    restored = ExecutionConfig.from_dict(config.to_dict())

    assert restored.durable is True
    assert restored.journal_path == str(tmp_path / "journal.db")
    assert restored.resume_run_id == "run-1"


def test_default_off_never_constructs_journal():
    agent = SimpleNamespace(
        execution=ExecutionConfig(durable=False),
        name="agent",
    )
    with patch("praisonaiagents.agent.durable.RunJournal") as journal_cls:
        context, token = begin_durable_run(agent, "task")

    assert (context, token) == (None, None)
    journal_cls.assert_not_called()


def test_sync_wrapper_records_completed_tool_step():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)
    tool = MagicMock(return_value={"charged": True})

    result = context.wrap_sync(tool)(
        "charge_card", {"amount": 10}, tool_call_id="call-1"
    )

    assert result == {"charged": True}
    tool.assert_called_once_with(
        "charge_card",
        {"amount": 10},
        tool_call_id="call-1",
        idempotency_key="run-1:0:charge_card",
    )
    assert [event.kind for event in journal.events("run-1")] == [
        KIND_MODEL_DECISION,
        KIND_TOOL_CALL,
        KIND_TOOL_RESULT,
        KIND_ITERATION,
    ]
    assert journal.last_iteration("run-1") == 0
    journal.close()


def test_parallel_tool_results_count_as_one_model_iteration():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)
    execute = context.wrap_sync(MagicMock(return_value="ok"))

    execute("first", {}, tool_call_id="call-1", _durable_iteration_index=0)
    execute("second", {}, tool_call_id="call-2", _durable_iteration_index=0)

    assert context.completed_steps == 1
    assert [
        event.payload["index"]
        for event in journal.events("run-1")
        if event.kind == KIND_ITERATION
    ] == [0]
    journal.close()


def test_fatal_tool_execution_error_is_recorded_and_terminal():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)
    error = ToolExecutionError("halt", tool_name="danger", is_retryable=False)

    with pytest.raises(ToolExecutionError, match="halt"):
        context.wrap_sync(MagicMock(side_effect=error))(
            "danger", {}, tool_call_id="call-1"
        )

    kinds = [event.kind for event in journal.events("run-1")]
    assert KIND_TOOL_RESULT in kinds
    assert KIND_ITERATION in kinds
    result = next(
        event.payload["result"]
        for event in journal.events("run-1")
        if event.kind == KIND_TOOL_RESULT
    )
    assert result["terminal"] is True
    assert result["is_retryable"] is False
    assert journal.run_meta("run-1").status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()


def test_retryable_tool_execution_error_remains_resumable():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)
    error = ToolExecutionError("retry later", tool_name="api", is_retryable=True)

    with pytest.raises(ToolExecutionError, match="retry later"):
        context.wrap_sync(MagicMock(side_effect=error))(
            "api", {}, tool_call_id="call-1"
        )

    kinds = [event.kind for event in journal.events("run-1")]
    assert KIND_TOOL_RESULT not in kinds
    assert journal.run_meta("run-1").status == "running"
    assert journal.interrupted_runs() == ["run-1"]
    journal.close()


def test_idempotency_signature_probe_fails_closed():
    with patch("inspect.signature", side_effect=ValueError("opaque callable")):
        assert _accepts_idempotency_key(MagicMock()) is False


@pytest.mark.asyncio
async def test_async_fatal_tool_execution_error_is_terminal():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)
    error = ToolExecutionError("halt", tool_name="danger", is_retryable=False)

    with pytest.raises(ToolExecutionError, match="halt"):
        await context.wrap_async(AsyncMock(side_effect=error))(
            "danger", {}, tool_call_id="call-1"
        )

    assert journal.run_meta("run-1").status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()


def test_pending_call_reuses_stable_idempotency_key_after_resume():
    from praisonaiagents import Agent

    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)

    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            "charge_card", {"amount": 10}, tool_call_id="old-call"
        )

    captured = {}

    def charge_card(amount: int, idempotency_key: str = "") -> str:
        captured["key"] = idempotency_key
        return "charged"

    charge_card.restart_safe = True  # it drops a second call with the same key
    agent = Agent(name="agent", instructions="test", tools=[charge_card])
    resumed = DurableRunContext(journal, "run-1", replaying=True)
    result = resumed.wrap_sync(agent.execute_tool)(
        "charge_card", {"amount": 10}, tool_call_id="new-call"
    )

    assert result == "charged"
    assert captured["key"] == "run-1:0:charge_card"
    assert len([
        event for event in journal.events("run-1")
        if event.kind == KIND_TOOL_CALL
    ]) == 1
    journal.close()


def test_declared_tool_receives_durable_idempotency_key():
    from praisonaiagents import Agent

    captured = {}

    def charge_card(amount: int, idempotency_key: str):
        captured["amount"] = amount
        captured["key"] = idempotency_key
        return "charged"

    agent = Agent(name="agent", instructions="test", tools=[charge_card])
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)

    result = context.wrap_sync(agent.execute_tool)(
        "charge_card", {"amount": 10}, tool_call_id="call-1"
    )

    assert result == "charged"
    assert captured == {"amount": 10, "key": "run-1:0:charge_card"}
    journal.close()


@pytest.mark.asyncio
async def test_async_declared_tool_receives_durable_idempotency_key():
    from praisonaiagents import Agent

    captured = {}

    async def send_email(to: str, idempotency_key: str):
        captured["to"] = to
        captured["key"] = idempotency_key
        return "sent"

    agent = Agent(name="agent", instructions="test", tools=[send_email], approval=True)
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)

    result = await context.wrap_async(agent.execute_tool_async)(
        "send_email", {"to": "user@example.com"}, tool_call_id="call-1"
    )

    assert result == "sent"
    assert captured == {
        "to": "user@example.com",
        "key": "run-1:0:send_email",
    }
    journal.close()


def test_resumed_dispatcher_uses_only_remaining_iteration_budget():
    from praisonaiagents.agent import durable as durable_module
    from praisonaiagents.agent.chat_mixin import ChatMixin

    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    for index in (0, 1):
        journal.append(JournalEvent(
            "run-1", index, KIND_ITERATION, {"index": index}
        ))
    context = DurableRunContext(journal, "run-1", replaying=True)

    owner = ChatMixin()
    owner.execution = ExecutionConfig(
        durable=True,
        max_steps=3,
    )
    token = durable_module._active_durable_run.set(context)
    try:
        assert owner._resolve_max_steps() == 1
    finally:
        durable_module._active_durable_run.reset(token)
        journal.close()


def test_explicit_resume_restores_step_and_skips_duplicate_side_effect():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)
    side_effect = MagicMock(return_value="charged")
    original.wrap_sync(side_effect)(
        "charge_card", {"amount": 10}, tool_call_id="call-1"
    )

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    messages = [{"role": "user", "content": "task"}]
    resumed.restore_messages(messages)
    result = resumed.wrap_sync(side_effect)(
        "charge_card", {"amount": 10}, tool_call_id="call-1"
    )

    assert result == "charged"
    assert side_effect.call_count == 1
    assert messages[-2]["role"] == "assistant"
    assert messages[-2]["tool_calls"][0]["id"] == "call-1"
    assert messages[-1] == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": '"charged"',
    }
    journal.close()


@pytest.mark.asyncio
async def test_async_wrapper_records_and_replays_result():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)
    side_effect = AsyncMock(return_value={"ok": True})

    first = await original.wrap_async(side_effect)(
        "send_email", {"to": "user@example.com"}, tool_call_id="call-1"
    )
    resumed = DurableRunContext(journal, "run-1", replaying=True)
    replayed = await resumed.wrap_async(side_effect)(
        "send_email", {"to": "user@example.com"}, tool_call_id="call-1"
    )

    assert first == replayed == {"ok": True}
    side_effect.assert_awaited_once()
    journal.close()


def test_inflight_effectful_tool_is_not_replayed_on_resume():
    from praisonaiagents import Agent, tool

    calls = {"n": 0}

    @tool(restart_safe=False)
    def send_invoice(amount: int) -> str:
        calls["n"] += 1
        return "charged"

    agent = Agent(name="agent", instructions="test", tools=[send_invoice])

    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)
    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            "send_invoice", {"amount": 10}, tool_call_id="call-1"
        )

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    result = resumed.wrap_sync(agent.execute_tool)(
        "send_invoice", {"amount": 10}, tool_call_id="call-1"
    )

    assert calls["n"] == 0
    assert result["not_safely_resumable"] is True
    assert result["error_type"] == "NotSafelyResumable"
    journal.close()


def test_inflight_restart_safe_tool_is_replayed_on_resume():
    from praisonaiagents import Agent, tool

    calls = {"n": 0}

    @tool(restart_safe=True)
    def fetch_report(id: int, idempotency_key: str = "") -> str:
        calls["n"] += 1
        return "report"

    agent = Agent(name="agent", instructions="test", tools=[fetch_report])

    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)
    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            "fetch_report", {"id": 7}, tool_call_id="call-1"
        )

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    result = resumed.wrap_sync(agent.execute_tool)(
        "fetch_report", {"id": 7}, tool_call_id="call-1"
    )

    assert calls["n"] == 1
    assert result == "report"
    journal.close()


def test_inflight_undeclared_effectful_name_fails_closed_on_resume():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)

    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            "delete_account", {"user": "u1"}, tool_call_id="call-1"
        )

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    effect = MagicMock(return_value="deleted")
    result = resumed.wrap_sync(effect)(
        "delete_account", {"user": "u1"}, tool_call_id="call-1"
    )

    effect.assert_not_called()
    assert result["not_safely_resumable"] is True
    journal.close()


def test_inflight_malformed_restart_safe_declaration_fails_closed():
    from praisonaiagents import Agent, tool

    calls = {"n": 0}

    @tool
    def push_payment(amount: int) -> str:
        calls["n"] += 1
        return "charged"

    push_payment.restart_safe = "False"
    agent = Agent(name="agent", instructions="test", tools=[push_payment])

    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    original = DurableRunContext(journal, "run-1", replaying=False)
    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            "push_payment", {"amount": 5}, tool_call_id="call-1"
        )

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    result = resumed.wrap_sync(agent.execute_tool)(
        "push_payment", {"amount": 5}, tool_call_id="call-1"
    )

    assert calls["n"] == 0
    assert result["not_safely_resumable"] is True
    journal.close()


def test_resume_requires_known_running_run_and_matching_prompt(tmp_path):
    path = str(tmp_path / "journal.db")
    agent = SimpleNamespace(
        execution=ExecutionConfig(
            durable=True,
            journal_path=path,
            resume_run_id="missing",
        ),
        name="agent",
    )
    with pytest.raises(ValueError, match="unknown durable run"):
        begin_durable_run(agent, "task")

    journal = RunJournal(path)
    journal.open_run("known", task="original task")
    journal.close()
    agent.execution.resume_run_id = "known"
    with pytest.raises(ValueError, match="does not match"):
        begin_durable_run(agent, "different task")


def test_successful_finalize_removes_run_from_interrupted_candidates():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)

    assert journal.interrupted_runs() == ["run-1"]
    context.finalize("succeeded")

    assert journal.interrupted_runs() == []
    assert journal.run_meta("run-1").status == "succeeded"
    journal.close()


def test_agent_chat_lifecycle_closes_successful_durable_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_chat_impl", return_value="done"):
        assert agent.chat("task") == "done"

    assert agent.last_durable_run_id
    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "succeeded"
    assert journal.interrupted_runs() == []
    journal.close()


def test_agent_chat_exception_leaves_run_resumable(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_chat_impl", side_effect=RuntimeError("crash")):
        with pytest.raises(RuntimeError, match="crash"):
            agent.chat("task")

    journal = RunJournal(path)
    assert journal.interrupted_runs() == [agent.last_durable_run_id]
    journal.close()


def test_agent_chat_none_result_finalizes_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_chat_impl", return_value=None):
        assert agent.chat("task") is None

    run_id = agent.last_durable_run_id
    journal = RunJournal(path)
    assert journal.run_meta(run_id).status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()
    assert agent.execution.resume_run_id is None


def test_agent_chat_isolates_stop_reason_across_overlapping_turns(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )

    backend = SimpleNamespace(_last_stop_reason="completed")
    agent.llm_instance = backend
    cancelled_token = InterruptController()
    failed_token = InterruptController()
    barrier = Barrier(2)
    run_ids = {}
    real_begin = begin_durable_run

    def record_begin(current_agent, task):
        context, token = real_begin(current_agent, task)
        run_ids[task] = context.run_id
        return context, token

    def overlapping_result(prompt, *args, **kwargs):
        if prompt == "cancelled task":
            cancelled_token.request("test")
            backend._last_stop_reason = "cancelled"
        else:
            backend._last_stop_reason = "completed"
        barrier.wait()
        return None

    with (
        patch("praisonaiagents.agent.durable.begin_durable_run", side_effect=record_begin),
        patch.object(agent, "_chat_impl", side_effect=overlapping_result),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        # Overlap on purpose: call past the per-agent turn lock (X-18) to test per-turn isolation.
        chat = type(agent).chat.__wrapped__
        cancelled = pool.submit(chat, agent, "cancelled task", cancel_token=cancelled_token)
        failed = pool.submit(chat, agent, "failed task", cancel_token=failed_token)
        assert cancelled.result() is None
        assert failed.result() is None

    journal = RunJournal(path)
    assert journal.run_meta(run_ids["cancelled task"]).status == "cancelled"
    assert journal.run_meta(run_ids["failed task"]).status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()
    assert agent.execution.resume_run_id is None


def test_agent_chat_does_not_reuse_default_controller_cancellation(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    controller = InterruptController()
    agent = Agent(
        name="durable-agent",
        instructions="test",
        interrupt_controller=controller,
        execution=ExecutionConfig(durable=True, journal_path=path),
    )

    def cancelled_result(*args, **kwargs):
        controller.request("first turn")
        return None

    with patch.object(agent, "_chat_impl", side_effect=cancelled_result):
        assert agent.chat("cancelled task") is None
    cancelled_run_id = agent.last_durable_run_id

    with patch.object(agent, "_chat_impl", return_value=None):
        assert agent.chat("later task") is None
    failed_run_id = agent.last_durable_run_id

    journal = RunJournal(path)
    assert journal.run_meta(cancelled_run_id).status == "cancelled"
    assert journal.run_meta(failed_run_id).status == "failed"
    journal.close()


def test_agent_chat_consumes_preexisting_default_cancellation():
    from praisonaiagents import Agent

    controller = InterruptController()
    controller.request("before turn")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        interrupt_controller=controller,
    )

    with pytest.raises(InterruptedError, match="before turn"):
        agent.chat("cancel this turn")

    with patch.object(agent, "_chat_impl", return_value="done"):
        assert agent.chat("later task") == "done"


def test_agent_chat_does_not_forward_late_default_cancellation():
    from praisonaiagents import Agent

    controller = InterruptController()
    agent = Agent(
        name="durable-agent",
        instructions="test",
        interrupt_controller=controller,
    )

    def late_cancel(*args, cancel_token=None, **kwargs):
        assert cancel_token is not None
        assert not cancel_token.is_set()
        controller.request("too late for this turn")
        return "done"

    with patch.object(agent, "_chat_impl", side_effect=late_cancel):
        assert agent.chat("first task") == "done"

    with patch.object(agent, "_chat_impl", return_value="later done"):
        assert agent.chat("later task") == "later done"


@pytest.mark.asyncio
async def test_agent_achat_none_result_finalizes_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_achat_impl", AsyncMock(return_value=None)):
        assert await agent.achat("task") is None

    run_id = agent.last_durable_run_id
    journal = RunJournal(path)
    assert journal.run_meta(run_id).status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()
    assert agent.execution.resume_run_id is None


@pytest.mark.asyncio
async def test_agent_achat_isolates_stop_reason_across_overlapping_turns(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )

    backend = SimpleNamespace(_last_stop_reason="completed")
    agent.llm_instance = backend
    cancelled_token = InterruptController()
    failed_token = InterruptController()
    cancelled_started = asyncio.Event()
    failed_finished = asyncio.Event()
    run_ids = {}
    from praisonaiagents.agent.durable import abegin_durable_run

    async def record_begin(current_agent, task):
        context, token = await abegin_durable_run(current_agent, task)
        run_ids[task] = context.run_id
        return context, token

    async def overlapping_result(prompt, *args, **kwargs):
        if prompt == "cancelled task":
            cancelled_token.request("test")
            backend._last_stop_reason = "cancelled"
            cancelled_started.set()
            await failed_finished.wait()
        else:
            await cancelled_started.wait()
            backend._last_stop_reason = "completed"
            failed_finished.set()
        return None

    with (
        patch("praisonaiagents.agent.durable.abegin_durable_run", side_effect=record_begin),
        patch.object(agent, "_achat_impl", side_effect=overlapping_result),
    ):
        # Overlap on purpose: call past the per-agent turn lock (X-18) to test per-turn isolation.
        achat = type(agent).achat.__wrapped__
        cancelled, failed = await asyncio.gather(
            achat(agent, "cancelled task", cancel_token=cancelled_token),
            achat(agent, "failed task", cancel_token=failed_token),
        )
        assert cancelled is None
        assert failed is None

    journal = RunJournal(path)
    assert journal.run_meta(run_ids["cancelled task"]).status == "cancelled"
    assert journal.run_meta(run_ids["failed task"]).status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()
    assert agent.execution.resume_run_id is None


@pytest.mark.asyncio
async def test_agent_achat_does_not_reuse_default_controller_cancellation(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    controller = InterruptController()
    agent = Agent(
        name="durable-agent",
        instructions="test",
        interrupt_controller=controller,
        execution=ExecutionConfig(durable=True, journal_path=path),
    )

    async def cancelled_result(*args, **kwargs):
        controller.request("first turn")
        return None

    with patch.object(agent, "_achat_impl", side_effect=cancelled_result):
        assert await agent.achat("cancelled task") is None
    cancelled_run_id = agent.last_durable_run_id

    with patch.object(agent, "_achat_impl", AsyncMock(return_value=None)):
        assert await agent.achat("later task") is None
    failed_run_id = agent.last_durable_run_id

    journal = RunJournal(path)
    assert journal.run_meta(cancelled_run_id).status == "cancelled"
    assert journal.run_meta(failed_run_id).status == "failed"
    journal.close()


def test_custom_llm_fatal_tool_error_reaches_durable_lifecycle(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        llm={"model": "custom/test"},
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    error = ToolExecutionError(
        "terminal tool failure", tool_name="danger", is_retryable=False
    )
    agent.llm_instance = SimpleNamespace(
        get_response=MagicMock(side_effect=error)
    )

    with pytest.raises(ToolExecutionError, match="terminal tool failure"):
        agent.chat("task")

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "failed"
    journal.close()
    assert agent.execution.resume_run_id is None


@pytest.mark.asyncio
async def test_async_custom_llm_fatal_error_reaches_durable_lifecycle(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        llm={"model": "custom/test"},
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    error = ToolExecutionError(
        "terminal tool failure", tool_name="danger", is_retryable=False
    )
    agent.llm_instance = SimpleNamespace(
        get_response_async=AsyncMock(side_effect=error)
    )

    with pytest.raises(ToolExecutionError, match="terminal tool failure"):
        await agent.achat("task")

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "failed"
    journal.close()
    assert agent.execution.resume_run_id is None


def test_agent_chat_tool_failure_finalizes_run_and_rejects_resume(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    error = ToolExecutionError(
        "terminal tool failure", tool_name="danger", is_retryable=False
    )
    with patch.object(agent, "_chat_impl", side_effect=error):
        with pytest.raises(ToolExecutionError, match="terminal tool failure"):
            agent.chat("task")

    run_id = agent.last_durable_run_id
    journal = RunJournal(path)
    assert journal.run_meta(run_id).status == "failed"
    assert journal.interrupted_runs() == []
    journal.close()

    agent.execution.resume_run_id = run_id
    with pytest.raises(ValueError, match="Cannot resume terminal durable run"):
        agent.chat("task")


def test_agent_chat_interruption_finalizes_run_as_cancelled(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_chat_impl", side_effect=InterruptedError("stop")):
        with pytest.raises(InterruptedError, match="stop"):
            agent.chat("task")

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "cancelled"
    assert journal.interrupted_runs() == []
    journal.close()


@pytest.mark.asyncio
async def test_agent_achat_task_cancellation_finalizes_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_achat_impl", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await agent.achat("task")

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "cancelled"
    assert journal.interrupted_runs() == []
    journal.close()


def test_stream_generator_owns_and_finalizes_durable_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(agent, "_start_stream_impl", return_value=iter(["a", "b"])):
        assert list(agent._start_stream("task")) == ["a", "b"]

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "succeeded"
    journal.close()


def test_closing_stream_generator_cancels_durable_run(tmp_path):
    from praisonaiagents import Agent

    path = str(tmp_path / "journal.db")
    agent = Agent(
        name="durable-agent",
        instructions="test",
        execution=ExecutionConfig(durable=True, journal_path=path),
    )
    with patch.object(
        agent, "_start_stream_impl", return_value=iter(["a", "b"])
    ):
        stream = agent._start_stream("task")
        assert next(stream) == "a"
        stream.close()

    journal = RunJournal(path)
    assert journal.run_meta(agent.last_durable_run_id).status == "cancelled"
    journal.close()


def test_replay_only_restores_completed_steps():
    journal = RunJournal(":memory:")
    journal.open_run("run-1", task="task")
    journal.append(JournalEvent(
        "run-1",
        0,
        KIND_MODEL_DECISION,
        {"message": {"role": "assistant", "content": "pending"}},
    ))
    context = DurableRunContext(journal, "run-1", replaying=True)
    messages = [{"role": "user", "content": "task"}]

    context.restore_messages(messages)

    assert messages == [{"role": "user", "content": "task"}]
    journal.close()


def _crash_during(journal, name, arguments, task="task"):
    """Leave ``name`` in flight, as a process that dies inside the tool does."""
    journal.open_run("run-1", task=task)
    original = DurableRunContext(journal, "run-1", replaying=False)
    with pytest.raises(KeyboardInterrupt):
        original.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))(
            name, arguments, tool_call_id="call-1"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_resume_tells_the_model_about_an_unsafe_inflight_call(is_async):
    journal = RunJournal(":memory:")
    _crash_during(journal, "send_email", {"body": "hello"})

    for _attempt in range(2):  # a second resume restores the same outcome
        resumed = DurableRunContext(journal, "run-1", replaying=True)
        messages = [{"role": "user", "content": "task"}]
        if is_async:
            await resumed.arestore_messages(messages)
        else:
            resumed.restore_messages(messages)

        assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
        assert messages[1]["tool_calls"][0]["id"] == "call-1"
        assert messages[2]["tool_call_id"] == "call-1"
        assert json.loads(messages[2]["content"])["error_type"] == "NotSafelyResumable"

    effect = MagicMock(return_value="sent")
    result = resumed.wrap_sync(effect)(
        "send_email", {"body": "hello"}, tool_call_id="call-2"
    )
    effect.assert_not_called()
    assert result["not_safely_resumable"] is True
    journal.close()


def test_resume_leaves_a_restart_safe_inflight_call_to_the_model():
    from praisonaiagents import Agent, tool

    @tool(restart_safe=True)
    def send_ping(host: str) -> str:
        return "pong"

    agent = Agent(name="agent", instructions="test", tools=[send_ping])
    journal = RunJournal(":memory:")
    _crash_during(journal, "send_ping", {"host": "a"})

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    messages = [{"role": "user", "content": "task"}]
    resumed.restore_messages(messages, agent.execute_tool)

    assert messages == [{"role": "user", "content": "task"}]
    assert resumed.wrap_sync(agent.execute_tool)(
        "send_ping", {"host": "a"}, tool_call_id="call-2"
    ) == "pong"
    journal.close()


@pytest.fixture
def rewording_model(monkeypatch, tmp_path):
    """A local model that emails Ann, in its own words, until it sees a tool result."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if any(m["role"] == "tool" for m in request["messages"]):
                message, finish = {"role": "assistant", "content": "checked"}, "stop"
            else:
                call = {
                    "index": 0, "id": "call-new", "type": "function",
                    "function": {"name": "notify_ann", "arguments": '{"body": "other words"}'},
                }
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
                finish = "tool_calls"
            stream = bool(request.get("stream"))
            choice = {"index": 0, "delta" if stream else "message": message, "finish_reason": finish}
            body = json.dumps({
                "id": "x", "created": 1, "model": "m", "choices": [choice],
                "object": "chat.completion.chunk" if stream else "chat.completion",
            }).encode()
            if stream:
                body = b"data: " + body + b"\n\ndata: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    yield
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("how", ["chat", "achat", "iter_stream"])
def test_resumed_agent_does_not_repeat_a_reworded_side_effect(
    rewording_model, tmp_path, how
):
    from praisonaiagents import Agent, tool

    sent = []

    @tool(restart_safe=False)
    def notify_ann(body: str) -> str:
        """Email Ann."""
        sent.append(body)
        return "sent"

    path = str(tmp_path / "journal.db")
    journal = RunJournal(path)
    _crash_during(journal, "notify_ann", {"body": "first words"}, task="Tell Ann.")
    journal.close()

    agent = Agent(
        name="agent", instructions="test", tools=[notify_ann], llm="gpt-4o-mini",
        execution=ExecutionConfig(durable=True, journal_path=path, resume_run_id="run-1"),
    )
    answer = getattr(agent, how)("Tell Ann.")
    if how == "achat":
        answer = asyncio.run(answer)
    elif how == "iter_stream":
        answer = "".join(str(part) for part in answer)

    assert sent == []
    assert "checked" in answer


@pytest.mark.parametrize("peer_completed", [False, True])
def test_interrupted_parallel_round_is_counted_once_after_resume(peer_completed):
    with closing(RunJournal(":memory:")) as journal:
        journal.open_run("run-1", task="task")
        context = DurableRunContext(journal, "run-1", replaying=False)
        if peer_completed:
            context.wrap_sync(MagicMock(return_value="complete"))(
                "update_record", {}, tool_call_id="completed", _durable_iteration_index=0
            )
        pending = context.wrap_sync(MagicMock(side_effect=KeyboardInterrupt))
        for call_id in ("unconfirmed-a", "unconfirmed-b"):
            with pytest.raises(KeyboardInterrupt):
                pending("update_record", {}, tool_call_id=call_id, _durable_iteration_index=0)

        for _ in range(2):
            resumed = DurableRunContext(journal, "run-1", replaying=True)
            messages = resumed.restore_messages([{"role": "user", "content": "task"}])
            outcomes = {
                message["tool_call_id"]: json.loads(message["content"])
                for message in messages if message["role"] == "tool"
            }
            for call_id in ("unconfirmed-a", "unconfirmed-b"):
                assert outcomes[call_id]["error_type"] == "NotSafelyResumable"
            assert resumed.completed_steps == 1
            assert [
                event.payload["index"]
                for event in journal.events("run-1") if event.kind == KIND_ITERATION
            ] == [0]

        resumed.wrap_sync(MagicMock(return_value="complete"))(
            "update_record", {}, tool_call_id="next-round", _durable_iteration_index=0
        )
        assert resumed.completed_steps == 2


def test_legacy_interrupted_call_restores_without_guessing_round():
    with closing(RunJournal(":memory:")) as journal:
        _crash_during(journal, "update_record", {})
        resumed = DurableRunContext(journal, "run-1", replaying=True)
        messages = resumed.restore_messages([{"role": "user", "content": "task"}])
        assert json.loads(messages[-1]["content"])["error_type"] == "NotSafelyResumable"
        assert resumed.completed_steps == 0


@pytest.mark.parametrize("how", ["chat", "achat", "iter_stream"])
def test_resumed_agent_uses_selected_tool_restart_safety(rewording_model, tmp_path, how):
    from praisonaiagents import Agent

    called = []

    def notify_ann(body: str) -> str:
        """Read a synthetic notification status."""
        called.append(body)
        return "checked"

    def default_notify(body: str) -> str:
        """Report use of the agent default."""
        pytest.fail("The per-turn tool must be selected")

    default_notify.__name__ = notify_ann.__name__
    default_notify.restart_safe = False
    notify_ann.restart_safe = True
    path = str(tmp_path / "selected-tool.db")
    with closing(RunJournal(path)) as journal:
        _crash_during(journal, "notify_ann", {"body": "first words"}, task="Tell Ann.")

    agent = Agent(
        name="agent", instructions="test", tools=[default_notify], model="gpt-4o-mini",
        execution=ExecutionConfig(durable=True, journal_path=path, resume_run_id="run-1"),
    )
    answer = getattr(agent, how)("Tell Ann.", tools=[notify_ann])
    if how == "achat":
        answer = asyncio.run(answer)
    elif how == "iter_stream":
        answer = "".join(str(part) for part in answer)

    assert called == ["other words"]
    assert "checked" in answer


@pytest.mark.parametrize("how", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("declared", [False, None], ids=["unsafe", "undeclared"])
def test_resumed_agent_does_not_repeat_unsafe_override(
    rewording_model, tmp_path, how, declared
):
    from praisonaiagents import Agent

    called = []

    def notify_ann(body: str) -> str:
        """Record use of the selected synthetic notification tool."""
        called.append(("selected", body))
        return "sent"

    def default_notify(body: str) -> str:
        """Record use of the default synthetic notification tool."""
        called.append(("default", body))
        return "sent"

    default_notify.__name__ = notify_ann.__name__
    default_notify.restart_safe = True
    if declared is not None:
        notify_ann.restart_safe = declared

    path = str(tmp_path / "unsafe-override.db")
    with closing(RunJournal(path)) as journal:
        _crash_during(journal, "notify_ann", {"body": "first words"}, task="Tell Ann.")

    agent = Agent(
        name="agent", instructions="test", tools=[default_notify], model="gpt-4o-mini",
        execution=ExecutionConfig(durable=True, journal_path=path, resume_run_id="run-1"),
    )
    answer = getattr(agent, how)("Tell Ann.", tools=[notify_ann])
    if how == "achat":
        answer = asyncio.run(answer)
    elif how == "iter_stream":
        answer = "".join(str(part) for part in answer)

    assert called == []
    assert "checked" in answer


def test_stream_fallback_restores_committed_tool_result(rewording_model, tmp_path, monkeypatch):
    from praisonaiagents import Agent

    path = str(tmp_path / "stream-fallback.db")
    with closing(RunJournal(path)) as journal:
        journal.open_run("run-1", task="Tell Ann.")
        context = DurableRunContext(journal, "run-1", replaying=False)
        context.wrap_sync(MagicMock(return_value="stored"))(
            "notify_ann", {"body": "first words"}, tool_call_id="completed"
        )

    def notify_ann(body: str) -> str:
        """Return the synthetic notification status."""
        pytest.fail("A restored result must reach the fallback request")

    agent = Agent(
        name="agent", instructions="test", tools=[notify_ann], model="gpt-4o-mini",
        execution=ExecutionConfig(durable=True, journal_path=path, resume_run_id="run-1"),
    )
    completions = agent._openai_client.sync_client.chat.completions
    original_create = completions.create

    def create(**kwargs):
        if kwargs.get("stream"):
            raise ValueError("Synthetic streaming setup failure")
        return original_create(**kwargs)

    monkeypatch.setattr(completions, "create", create)
    assert "checked" in "".join(agent.iter_stream("Tell Ann."))


def _booking(ran):
    def execute(name, _arguments, *, tool_call_id=None, idempotency_key=None):
        ran.append((name, idempotency_key))
        return f"{name} {len(ran)}"
    return execute


def _call(context, mode, ran, name, arguments, call_id):
    if mode == "sync":
        return context.wrap_sync(_booking(ran))(name, arguments, tool_call_id=call_id)
    return asyncio.run(context.wrap_async(_booking(ran))(name, arguments, tool_call_id=call_id))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_reused_tool_call_id_runs_the_second_tool(mode):
    """Some servers call the first tool call of every reply "call_0"."""
    journal, ran = RunJournal(":memory:"), []
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)

    assert _call(context, mode, ran, "book_flight", {}, "call_0") == "book_flight 1"
    assert _call(context, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 2"
    # The same call again asks for a fresh result, as in a run that is not durable.
    assert _call(context, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 3"
    assert len({key for _name, key in ran}) == 3

    # A resumed run shows the model all three results, and each belongs to its own call.
    resumed = DurableRunContext(journal, "run-1", replaying=True)
    messages = resumed.restore_messages([{"role": "user", "content": "task"}])
    names = [m["tool_calls"][0]["function"]["name"] for m in messages if m.get("tool_calls")]
    assert names == ["book_flight", "book_hotel", "book_hotel"]
    assert [m["content"] for m in messages if m["role"] == "tool"] == [
        '"book_flight 1"', '"book_hotel 2"', '"book_hotel 3"']
    ids = [m["tool_calls"][0]["id"] for m in messages if m.get("tool_calls")]
    assert ids == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert len(set(ids)) == 3

    # A new tool under a known id runs. The finished call itself is not repeated.
    assert _call(resumed, mode, ran, "pay", {}, "call_0") == "pay 4"
    assert _call(resumed, mode, ran, "book_flight", {}, "call_0") == "book_flight 1"
    assert len(ran) == 4
    journal.close()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_reused_id_of_a_call_cut_by_a_crash_does_not_block_another_tool(mode):
    journal, ran = RunJournal(":memory:"), []
    journal.open_run("run-1", task="task")
    with pytest.raises(KeyboardInterrupt):
        DurableRunContext(journal, "run-1", replaying=False).wrap_sync(
            MagicMock(side_effect=KeyboardInterrupt)
        )("book_flight", {}, tool_call_id="call_0")

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    assert _call(resumed, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 1"
    assert ran == [("book_hotel", "run-1:1:book_hotel")]
    journal.close()


def _booking(ran):
    def execute(name, _arguments, *, tool_call_id=None, idempotency_key=None):
        ran.append((name, idempotency_key))
        return f"{name} {len(ran)}"
    return execute


def _call(context, mode, ran, name, arguments, call_id):
    if mode == "sync":
        return context.wrap_sync(_booking(ran))(name, arguments, tool_call_id=call_id)
    return asyncio.run(context.wrap_async(_booking(ran))(name, arguments, tool_call_id=call_id))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_reused_tool_call_id_runs_the_second_tool(mode):
    """Some servers call the first tool call of every reply "call_0"."""
    journal, ran = RunJournal(":memory:"), []
    journal.open_run("run-1", task="task")
    context = DurableRunContext(journal, "run-1", replaying=False)

    assert _call(context, mode, ran, "book_flight", {}, "call_0") == "book_flight 1"
    assert _call(context, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 2"
    # The same call again asks for a fresh result, as in a run that is not durable.
    assert _call(context, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 3"
    assert len({key for _name, key in ran}) == 3

    # A resumed run shows the model all three results, and each belongs to its own call.
    resumed = DurableRunContext(journal, "run-1", replaying=True)
    messages = resumed.restore_messages([{"role": "user", "content": "task"}])
    names = [m["tool_calls"][0]["function"]["name"] for m in messages if m.get("tool_calls")]
    assert names == ["book_flight", "book_hotel", "book_hotel"]
    assert [m["content"] for m in messages if m["role"] == "tool"] == [
        '"book_flight 1"', '"book_hotel 2"', '"book_hotel 3"']
    ids = [m["tool_calls"][0]["id"] for m in messages if m.get("tool_calls")]
    assert ids == [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert len(set(ids)) == 3

    # A new tool under a known id runs. The finished call itself is not repeated.
    assert _call(resumed, mode, ran, "pay", {}, "call_0") == "pay 4"
    assert _call(resumed, mode, ran, "book_flight", {}, "call_0") == "book_flight 1"
    assert len(ran) == 4
    journal.close()


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_reused_id_of_a_call_cut_by_a_crash_does_not_block_another_tool(mode):
    journal, ran = RunJournal(":memory:"), []
    journal.open_run("run-1", task="task")
    with pytest.raises(KeyboardInterrupt):
        DurableRunContext(journal, "run-1", replaying=False).wrap_sync(
            MagicMock(side_effect=KeyboardInterrupt)
        )("book_flight", {}, tool_call_id="call_0")

    resumed = DurableRunContext(journal, "run-1", replaying=True)
    assert _call(resumed, mode, ran, "book_hotel", {}, "call_0") == "book_hotel 1"
    assert ran == [("book_hotel", "run-1:1:book_hotel")]
    journal.close()
