"""Per-command mid-run behaviour (``CommandBusyPolicy``) for bot commands."""

import asyncio

from praisonaiagents.bots import CommandBusyPolicy

from praisonai_bot.bots._commands import CommandRegistry
from praisonai_bot.bots._run_control import RunDecision, SessionRunControl


def _run(coro):
    return asyncio.run(coro)


async def _busy(ctrl: SessionRunControl, user: str = "u1") -> None:
    assert await ctrl.submit(user, "long task") == RunDecision.RUN_NOW


def test_registry_carries_busy_policy():
    reg = CommandRegistry()
    reg.register("cancel", {"description": "c"},
                 busy_policy=CommandBusyPolicy.INTERRUPT_THEN_DISPATCH)
    reg.register("expensive", {"description": "e", "busy_policy": "reject"})
    reg.register("plain", {"description": "p"})

    assert reg.busy_policy_for("cancel") is CommandBusyPolicy.INTERRUPT_THEN_DISPATCH
    assert reg.busy_policy_for("expensive") is CommandBusyPolicy.REJECT
    assert reg.busy_policy_for("plain") is None
    assert reg.busy_policy_for("missing") is None
    assert reg.busy_policy_for("status") is CommandBusyPolicy.DISPATCH
    assert reg.busy_policy_for("help") is CommandBusyPolicy.DISPATCH
    # /stop keeps its own handling via SessionRunControl.stop().
    assert reg.busy_policy_for("stop") is None


def test_session_default_and_invalid_policy_fall_back():
    reg = CommandRegistry()
    reg.register("x", busy_policy="session_default")
    reg.register("y", busy_policy="bogus")
    assert reg.busy_policy_for("x") is None
    assert reg.busy_policy_for("y") is None


def test_dispatch_runs_now_mid_turn_without_touching_run():
    async def scenario():
        ctrl = SessionRunControl(busy_mode="queue")
        await _busy(ctrl)
        gen = ctrl.get_run_status("u1")["run_generation"]
        decision = await ctrl.submit("u1", "/status", command_busy_policy="dispatch")
        status = ctrl.get_run_status("u1")
        return decision, gen, status

    decision, gen, status = _run(scenario())
    assert decision == RunDecision.DISPATCH
    assert status["is_running"] is True
    assert status["run_generation"] == gen
    assert status["has_pending"] is False


def test_reject_when_busy_and_dispatch_when_idle():
    async def scenario():
        ctrl = SessionRunControl()
        idle = await ctrl.submit("u1", "/x", command_busy_policy=CommandBusyPolicy.REJECT)
        assert ctrl.get_run_status("u1")["is_running"] is False
        await _busy(ctrl)
        busy = await ctrl.submit("u1", "/x", command_busy_policy=CommandBusyPolicy.REJECT)
        ack = await ctrl.get_busy_ack_message("u1", busy)
        return idle, busy, ack, ctrl.get_run_status("u1")

    idle, busy, ack, status = _run(scenario())
    assert idle == RunDecision.DISPATCH
    assert busy == RunDecision.REJECTED
    assert ack
    assert status["is_running"] is True


def test_interrupt_then_dispatch_stops_current_turn():
    superseded = []

    async def scenario():
        ctrl = SessionRunControl(on_supersede=lambda u, g: superseded.append((u, g)))
        await _busy(ctrl)
        await ctrl.submit("u1", "queued follow-up")
        controller = ctrl.get_interrupt_controller("u1")
        decision = await ctrl.submit(
            "u1", "/cancel", command_busy_policy="interrupt_then_dispatch"
        )
        return decision, controller, ctrl.get_run_status("u1")

    decision, controller, status = _run(scenario())
    assert decision == RunDecision.DISPATCH
    assert status["is_running"] is False
    assert status["has_pending"] is False
    assert superseded == [("u1", 1)]
    if controller is not None:
        assert controller.is_set()


def test_no_policy_keeps_session_busy_mode():
    async def scenario():
        ctrl = SessionRunControl(busy_mode="queue")
        await _busy(ctrl)
        return await ctrl.submit("u1", "/plain"), await ctrl.submit(
            "u1", "/plain2", command_busy_policy=CommandBusyPolicy.SESSION_DEFAULT
        )

    first, second = _run(scenario())
    assert first == RunDecision.QUEUED
    assert second == RunDecision.MERGED
