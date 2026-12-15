"""Activity-only ``wake`` vs explicit ``resume`` hook actions (Issue #7690).

``wake`` must stay activity-only (no model call, success even when absent).
``resume`` runs exactly one turn on an existing idle session through its own
agent, never falls back to a default agent, and never runs over active work.
"""

import asyncio

import pytest

from praisonaiagents.gateway.hooks import HookAction, HookConfig
from praisonai_bot.gateway.server import GatewaySession, WebSocketGateway


class _Agent:
    pass


def _gateway():
    gw = WebSocketGateway()
    calls = []

    async def _turn(agent, message):
        calls.append((agent, message))
        return "done"

    gw._agents = {"sandbox": _Agent(), "other": _Agent()}
    gw._dispatch_agent_turn = _turn
    return gw, calls


def _session(gw, sid, agent_id="sandbox"):
    session = GatewaySession(_session_id=sid, _agent_id=agent_id)
    session._last_activity = 1.0
    gw._sessions[sid] = session
    return session


def _hook(action, agent="sandbox"):
    return HookConfig(
        path="localcase", agent=agent, action=action,
        session_key="case:{item}", message="Fixed task",
    )


def test_resume_is_a_valid_action():
    assert HookAction.RESUME in HookAction.all()
    assert _hook("resume").action == "resume"


def test_wake_stays_activity_only():
    async def scenario():
        gw, calls = _gateway()
        session = _session(gw, "case:a")
        present = await gw._run_hook(_hook("wake"), {"item": "a"})
        absent = await gw._run_hook(_hook("wake"), {"item": "missing"})
        assert present == {"ok": True, "action": "wake", "session": "case:a"}
        assert absent["ok"] is True
        assert session.last_activity > 1.0
        assert calls == []

    asyncio.run(scenario())


def test_resume_idle_session_runs_one_turn_on_owner_agent():
    async def scenario():
        gw, calls = _gateway()
        session = _session(gw, "case:a")
        result = await gw._run_hook(_hook("resume"), {"item": "a"})
        assert result["ok"] is True
        assert result["status"] == "completed"
        assert result["agent"] == "sandbox"
        assert result["delivered"] is None
        assert len(calls) == 1
        assert calls[0][0] is gw._agents["sandbox"]
        assert "Fixed task" in calls[0][1]
        assert session._is_executing is False

    asyncio.run(scenario())


@pytest.mark.parametrize("setup", ["missing", "closed", "foreign"])
def test_resume_declines_without_running_default_agent(setup):
    async def scenario():
        gw, calls = _gateway()
        if setup == "closed":
            _session(gw, "case:a").close()
        elif setup == "foreign":
            _session(gw, "case:a", agent_id="other")
        result = await gw._run_hook(_hook("resume"), {"item": "a"})
        assert result["ok"] is False
        assert result["status"] == "declined"
        # One indistinguishable error for every declined case.
        assert result["error"] == "session not available for resume"
        assert calls == []

    asyncio.run(scenario())


def test_resume_busy_session_is_retryable_and_not_injected():
    async def scenario():
        gw, calls = _gateway()
        session = _session(gw, "case:a")
        session.mark_executing(True)
        result = await gw._run_hook(_hook("resume"), {"item": "a"})
        assert result["ok"] is False
        assert result["status"] == "busy"
        assert result["retryable"] is True
        assert session._inbox.empty()
        assert calls == []
        assert session._is_executing is True

    asyncio.run(scenario())


def test_concurrent_resume_runs_only_one_turn():
    async def scenario():
        gw, calls = _gateway()
        _session(gw, "case:a")
        release = asyncio.Event()

        async def _slow(agent, message):
            calls.append(message)
            await release.wait()
            return "done"

        gw._dispatch_agent_turn = _slow
        first = asyncio.create_task(gw._run_hook(_hook("resume"), {"item": "a"}))
        await asyncio.sleep(0)
        second = await gw._run_hook(_hook("resume"), {"item": "a"})
        release.set()
        assert (await first)["status"] == "completed"
        assert second["status"] == "busy"
        assert len(calls) == 1

    asyncio.run(scenario())


def test_resume_failure_releases_session():
    async def scenario():
        gw, _ = _gateway()
        session = _session(gw, "case:a")

        async def _boom(agent, message):
            raise RuntimeError("provider down")

        gw._dispatch_agent_turn = _boom
        result = await gw._run_hook(_hook("resume"), {"item": "a"})
        assert result["ok"] is False
        assert result["status"] == "failed"
        assert session._is_executing is False

    asyncio.run(scenario())
