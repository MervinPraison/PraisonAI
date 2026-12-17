"""Absolute goal deadline survives resume (persistent goal runtime, #7791 P0.4).

``timeout_seconds`` on ``run_goal`` is pinned once as ``GoalState.deadline_utc``
and persisted, so pausing or restarting the process never resets the clock and
no new work starts after the deadline.
"""

import asyncio
from datetime import datetime, timedelta, timezone

import pytest

import praisonaiagents.goal.judge as goal_judge
from praisonaiagents import Agent
from praisonaiagents.goal.models import GoalState
from praisonaiagents.model_harness import ScriptedModel

SESSION_ID = "goal-deadline-7791"
GOAL = "all tests pass"


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        goal_judge, "judge_goal", lambda state, *a, **k: ("continue", "not yet")
    )


def _make_agent():
    return Agent(
        name="worker",
        instructions="Fix the tests.",
        llm=ScriptedModel([f"Working, step {i}." for i in range(20)]),
        memory={"session_id": SESSION_ID, "history": True},
        output="silent",
    )


def _persisted(agent):
    return agent._session_store.get_session(SESSION_ID).metadata.get("goal_state")


def _iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def _seed(deadline, turns_used=1):
    seed = _make_agent()
    seed._init_session_store()
    seed._goal_state = GoalState(
        goal=GOAL, max_turns=5, turns_used=turns_used, status="paused",
        deadline_utc=deadline,
    )
    seed._persist_goal_state()


def test_round_trip_and_legacy_state_without_deadline():
    state = GoalState(goal=GOAL, deadline_utc="2027-01-01T12:00:00Z")
    assert GoalState.from_dict(state.to_dict()).deadline_utc == state.deadline_utc
    assert GoalState.from_dict({"goal": GOAL}).deadline_utc is None


def test_no_timeout_leaves_deadline_unset():
    agent = _make_agent()
    r = agent.run_goal("Fix the failing tests", goal=GOAL, max_turns=1)
    assert r.completion_reason == "budget_paused"
    assert _persisted(agent)["deadline_utc"] is None


def test_timeout_is_pinned_and_not_reset_on_resume():
    first = _make_agent()
    before = datetime.now(timezone.utc)
    r = first.run_goal(
        "Fix the failing tests", goal=GOAL, max_turns=1, timeout_seconds=3600
    )
    assert r.completion_reason == "budget_paused"
    pinned = _persisted(first)["deadline_utc"]
    deadline = datetime.fromisoformat(pinned.replace("Z", "+00:00"))
    assert timedelta(seconds=3590) < deadline - before <= timedelta(seconds=3601)

    # A fresh Agent resuming the same goal with a larger timeout keeps the
    # original deadline and runs with only the remaining time.
    fresh = _make_agent()
    seen = {}

    def _capture(task, **kwargs):
        seen.update(kwargs)
        return "ok"

    fresh.run_autonomous = _capture
    fresh.run_goal(
        "Fix the failing tests", goal=GOAL, max_turns=3, timeout_seconds=99999
    )
    assert _persisted(fresh)["deadline_utc"] == pinned
    assert 0 < seen["timeout_seconds"] <= 3600


def test_saved_deadline_applies_even_without_new_timeout():
    _seed(_iso(datetime.now(timezone.utc) + timedelta(seconds=600)))
    fresh = _make_agent()
    seen = {}
    fresh.run_autonomous = lambda task, **kw: seen.update(kw) or "ok"
    fresh.run_goal("Fix the failing tests", goal=GOAL, max_turns=5)
    assert 0 < seen["timeout_seconds"] <= 600


def test_expired_deadline_dispatches_no_work():
    past = _iso(datetime.now(timezone.utc) - timedelta(seconds=5))
    _seed(past, turns_used=2)
    fresh = _make_agent()
    fresh.run_autonomous = lambda *a, **k: pytest.fail("work after deadline")
    r = fresh.run_goal("Fix the failing tests", goal=GOAL, max_turns=5)
    assert r.success is False
    assert r.completion_reason == "timeout"
    assert r.iterations == 0
    assert r.metadata == {"deadline_utc": past}
    saved = _persisted(fresh)
    assert saved["turns_used"] == 2
    assert saved["deadline_utc"] == past
    assert saved["status"] == "paused"


def test_expired_deadline_async():
    past = _iso(datetime.now(timezone.utc) - timedelta(seconds=5))
    _seed(past)
    fresh = _make_agent()

    async def _fail(*a, **k):
        pytest.fail("work after deadline")

    fresh.run_autonomous_async = _fail
    r = asyncio.run(
        fresh.run_goal_async("Fix the failing tests", goal=GOAL, max_turns=5)
    )
    assert r.completion_reason == "timeout"


def test_resume_false_sets_a_new_deadline():
    past = _iso(datetime.now(timezone.utc) - timedelta(seconds=5))
    _seed(past)
    fresh = _make_agent()
    def dispatch(task, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 60
        assert _persisted(fresh)["deadline_utc"] != past
        return "ok"

    fresh.run_autonomous = dispatch
    fresh.run_goal(
        "Fix the failing tests", goal=GOAL, max_turns=5,
        timeout_seconds=60, resume=False,
    )
    assert _persisted(fresh)["deadline_utc"] != past



@pytest.mark.parametrize("saved", ["2027-01-01T12:00:00", "invalid", 123])
def test_invalid_saved_deadline_keeps_the_requested_timeout(saved):
    _seed(saved)
    agent = _make_agent()

    def dispatch(task, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 30
        return "ok"

    agent.run_autonomous = dispatch
    assert agent.run_goal("Fix tests", goal=GOAL, timeout_seconds=30) == "ok"


def test_a_shorter_resume_timeout_is_respected():
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    agent = _make_agent()

    def dispatch(task, **kwargs):
        assert kwargs["timeout_seconds"] == 5
        return "ok"

    agent.run_autonomous = dispatch
    assert agent.run_goal("Fix tests", goal=GOAL, timeout_seconds=5) == "ok"
    assert _persisted(agent)["deadline_utc"] == deadline
