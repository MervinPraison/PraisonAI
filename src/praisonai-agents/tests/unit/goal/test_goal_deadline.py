"""An opt-in session goal deadline survives a fresh Agent using the same session."""

import asyncio
import builtins
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

import praisonaiagents.goal.judge as goal_judge
import praisonaiagents.goal.loop as goal_loop
from praisonaiagents import Agent
from praisonaiagents.agent.autonomy import AutonomyResult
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


def _make_agent(*, session=True):
    return Agent(
        name="worker",
        instructions="Fix the tests.",
        model=ScriptedModel([f"Working, step {i}." for i in range(20)]),
        memory={"session_id": SESSION_ID, "history": True} if session else None,
        output="silent",
    )


def _persisted(agent):
    return agent._session_store.get_session(SESSION_ID).metadata["goal_state"]


def _iso(dt):
    return dt.isoformat().replace("+00:00", "Z")


def _seed(deadline, turns_used=1, status="paused"):
    seed = _make_agent()
    seed._init_session_store()
    seed._goal_state = GoalState(
        goal=GOAL, max_turns=5, turns_used=turns_used, status=status, deadline_utc=deadline
    )
    seed._persist_goal_state()


def test_round_trip_and_legacy_state_without_deadline():
    state = GoalState(goal=GOAL, deadline_utc="2030-01-01T12:00:00Z")
    assert GoalState.from_dict(state.to_dict()).deadline_utc == state.deadline_utc
    assert GoalState.from_dict({"goal": GOAL}).deadline_utc is None
    assert "deadline_utc" not in GoalState(goal=GOAL).to_dict()


def test_per_call_timeout_does_not_become_a_goal_deadline():
    first = _make_agent()
    result = first.run_goal("Fix tests", goal=GOAL, max_turns=1, timeout_seconds=3600)
    assert result.completion_reason == "budget_paused"
    assert "deadline_utc" not in _persisted(first)
    fresh = _make_agent()

    def dispatch(task, **kwargs):
        assert kwargs["timeout_seconds"] == 99999
        assert fresh._goal_state.turns_used == 1
        return "ok"

    fresh.run_autonomous = dispatch
    assert fresh.run_goal("Fix tests", goal=GOAL, timeout_seconds=99999) == "ok"
    assert "deadline_utc" not in _persisted(fresh)


def test_async_per_call_timeout_does_not_become_a_goal_deadline():
    agent = _make_agent()

    async def dispatch(task, **kwargs):
        assert kwargs["timeout_seconds"] == 0
        return "ok"

    agent.run_autonomous_async = dispatch
    assert asyncio.run(agent.run_goal_async("Fix tests", goal=GOAL, timeout_seconds=0)) == "ok"
    assert "deadline_utc" not in _persisted(agent)


def test_explicit_deadline_is_saved_before_dispatch_and_retained_on_resume():
    first = _make_agent()
    deadline = datetime.now(timezone.utc) + timedelta(seconds=3600)
    with_offset = deadline.astimezone(timezone(timedelta(hours=5, minutes=30)))

    def first_dispatch(task, **kwargs):
        assert _persisted(first)["deadline_utc"] == _iso(deadline)
        assert 0 < kwargs["timeout_seconds"] <= 3600
        return "ok"

    first.run_autonomous = first_dispatch
    assert first.run_goal("Fix tests", goal=GOAL, deadline_utc=with_offset.isoformat()) == "ok"
    fresh = _make_agent()

    def dispatch(task, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 3600
        return "ok"

    fresh.run_autonomous = dispatch
    assert fresh.run_goal("Fix tests", goal=GOAL, timeout_seconds=99999) == "ok"
    assert _persisted(fresh)["deadline_utc"] == _iso(deadline)


def test_saved_deadline_applies_even_without_new_timeout():
    _seed(_iso(datetime.now(timezone.utc) + timedelta(seconds=600)))
    fresh = _make_agent()

    async def dispatch(task, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 600
        return "ok"

    fresh.run_autonomous_async = dispatch
    assert asyncio.run(fresh.run_goal_async("Fix tests", goal=GOAL)) == "ok"


def test_expired_deadline_dispatches_no_work():
    past = _iso(datetime.now(timezone.utc) - timedelta(seconds=5))
    _seed(past, turns_used=2)
    fresh = _make_agent()
    fresh.run_autonomous = lambda *a, **k: pytest.fail("work after deadline")
    result = fresh.run_goal("Fix tests", goal=GOAL)
    assert result.success is False
    assert result.completion_reason == "timeout"
    assert result.iterations == 0
    assert result.metadata == {"deadline_utc": past}
    saved = _persisted(fresh)
    assert saved["turns_used"] == 2
    assert saved["deadline_utc"] == past
    assert saved["status"] == "expired"


def test_observed_expiry_remains_terminal_on_repeated_fresh_resumes(monkeypatch):
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(goal_loop, "datetime", Clock)
    _seed(_iso(now + timedelta(seconds=5)))
    now += timedelta(seconds=10)
    expired = _make_agent()
    expired.run_autonomous = lambda *a, **k: pytest.fail("work after deadline")
    assert expired.run_goal("Fix tests", goal=GOAL).completion_reason == "timeout"
    assert _persisted(expired)["status"] == "expired"

    # An already observed expiry survives the wall clock moving backwards.
    now -= timedelta(seconds=10)

    async def dispatch(*args, **kwargs):
        pytest.fail("work after terminal expiry")

    for _ in range(2):
        fresh = _make_agent()
        fresh.run_autonomous_async = dispatch
        result = asyncio.run(fresh.run_goal_async("Fix tests", goal=GOAL))
        assert result.completion_reason == "timeout"
        assert _persisted(fresh)["status"] == "expired"


def test_resume_false_starts_a_new_goal_with_a_new_deadline():
    past = _iso(datetime.now(timezone.utc) - timedelta(seconds=5))
    _seed(past, turns_used=2, status="expired")
    fresh = _make_agent()
    future = _iso(datetime.now(timezone.utc) + timedelta(seconds=60))

    def dispatch(task, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 60
        saved = _persisted(fresh)
        assert saved["deadline_utc"] == future
        assert saved["turns_used"] == 0
        return "ok"

    fresh.run_autonomous = dispatch
    assert fresh.run_goal("Fix tests", goal=GOAL, deadline_utc=future, resume=False) == "ok"


def test_resume_rejects_a_different_deadline():
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    fresh = _make_agent()
    later = _iso(datetime.now(timezone.utc) + timedelta(seconds=3600))
    fresh.run_autonomous = lambda *a, **k: pytest.fail("work after an invalid resume")
    with pytest.raises(ValueError, match="resumed goal keeps its deadline"):
        fresh.run_goal("Fix tests", goal=GOAL, deadline_utc=later)
    assert _persisted(fresh)["deadline_utc"] == deadline
    assert _persisted(fresh)["status"] == "paused"


@pytest.mark.parametrize("invalid", ["2030-01-01T12:00:00", "invalid", 123])
def test_invalid_explicit_or_saved_deadline_does_not_dispatch(invalid):
    fresh = _make_agent()
    fresh.run_autonomous = lambda *a, **k: pytest.fail("work without a valid deadline")
    with pytest.raises(ValueError, match="ISO 8601 timestamp with a time zone"):
        fresh.run_goal("Fix tests", goal=GOAL, deadline_utc=invalid)

    _seed(invalid)
    fresh = _make_agent()
    fresh.run_autonomous = lambda *a, **k: pytest.fail("work without a valid deadline")
    with pytest.raises(ValueError, match="ISO 8601 timestamp with a time zone"):
        fresh.run_goal("Fix tests", goal=GOAL)
    assert _persisted(fresh)["deadline_utc"] == invalid


def test_a_shorter_per_call_timeout_is_respected_on_resume():
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    agent = _make_agent()

    def dispatch(task, **kwargs):
        assert kwargs["timeout_seconds"] == 5
        return "ok"

    agent.run_autonomous = dispatch
    assert agent.run_goal("Fix tests", goal=GOAL, timeout_seconds=5) == "ok"
    assert _persisted(agent)["deadline_utc"] == deadline


@pytest.mark.parametrize("explicit_deadline", [False, True])
@pytest.mark.parametrize("warm_cache", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
def test_unreadable_previous_goal_blocks_dispatch(
    monkeypatch, explicit_deadline, warm_cache, async_mode
):
    from praisonaiagents.session import store as session_store

    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline, turns_used=2)
    store = session_store.DefaultSessionStore(
        session_dir=session_store.get_default_session_store().session_dir
    )
    monkeypatch.setattr(session_store, "_default_store", store)
    agent = _make_agent()
    if warm_cache:
        agent._init_session_store()
    session_path = store._session_file_path(SESSION_ID)
    real_open = builtins.open
    failed = False

    def transient_read(path, *args, **kwargs):
        nonlocal failed
        if not failed and os.fspath(path) == session_path:
            failed = True
            raise PermissionError("temporary session read failure")
        return real_open(path, *args, **kwargs)

    agent.run_autonomous = lambda *a, **k: pytest.fail("work without a confirmed deadline")
    agent.run_autonomous_async = agent.run_autonomous
    options = {"deadline_utc": deadline} if explicit_deadline else {}
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", transient_read)
        with pytest.raises(RuntimeError, match="Could not read goal state"):
            if async_mode:
                asyncio.run(agent.run_goal_async("Fix tests", goal=GOAL, **options))
            else:
                agent.run_goal("Fix tests", goal=GOAL, **options)
    assert agent._goal_state is None
    assert store.get_session(SESSION_ID).metadata["goal_state"]["turns_used"] == 2


@pytest.mark.parametrize("explicit_deadline", [False, True])
def test_invalid_session_file_blocks_resume_without_replacing_it(explicit_deadline):
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    from praisonaiagents.session import get_default_session_store

    session_path = Path(get_default_session_store()._session_file_path(SESSION_ID))
    session_path.write_text("{incomplete", encoding="utf-8")
    agent = _make_agent()
    agent.run_autonomous = lambda *a, **k: pytest.fail("work without a valid checkpoint")
    options = {"deadline_utc": deadline} if explicit_deadline else {}
    with pytest.raises(RuntimeError, match="Could not read goal state"):
        agent.run_goal("Fix tests", goal=GOAL, **options)
    assert session_path.read_text(encoding="utf-8") == "{incomplete"


@pytest.mark.parametrize("explicit_deadline", [False, True])
@pytest.mark.parametrize("invalid_row", ["{incomplete", "null"])
def test_invalid_sqlite_checkpoint_blocks_resume(
    monkeypatch, tmp_path, invalid_row, explicit_deadline
):
    from praisonaiagents.session import SqliteTranscriptStore, store as session_store

    store = SqliteTranscriptStore(session_dir=str(tmp_path / "sqlite"))
    monkeypatch.setattr(session_store, "_default_store", store)
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    conn = store._connect()
    conn.execute("UPDATE sessions SET data = ? WHERE session_id = ?", (invalid_row, SESSION_ID))

    agent = _make_agent()
    agent.run_autonomous = lambda *a, **k: pytest.fail("work without a valid checkpoint")
    options = {"deadline_utc": deadline} if explicit_deadline else {}
    with pytest.raises(RuntimeError, match="Could not read goal state"):
        agent.run_goal("Fix tests", goal=GOAL, **options)
    row = conn.execute("SELECT data FROM sessions WHERE session_id = ?", (SESSION_ID,)).fetchone()
    assert row[0] == invalid_row


def test_unconfirmed_deadline_write_blocks_dispatch(monkeypatch):
    agent = _make_agent()
    agent._init_session_store()
    monkeypatch.setattr(agent._session_store, "update_session_metadata", lambda *a, **k: False)
    agent.run_autonomous = lambda *a, **k: pytest.fail("work without a persisted deadline")
    with pytest.raises(RuntimeError, match="Could not persist goal deadline"):
        agent.run_goal("Fix tests", goal=GOAL, deadline_utc=_iso(datetime.now(timezone.utc)))
    assert agent._goal_state is None


def test_deadline_requires_session_persistence():
    agent = _make_agent(session=False)
    agent.run_autonomous = lambda *a, **k: pytest.fail("work without session persistence")
    with pytest.raises(RuntimeError, match="requires session persistence"):
        agent.run_goal("Fix tests", goal=GOAL, deadline_utc=_iso(datetime.now(timezone.utc)))


def test_late_completion_keeps_partial_output_and_records_expiry(monkeypatch):
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(goal_loop, "datetime", Clock)
    agent = _make_agent()
    deadline = _iso(now + timedelta(seconds=1))

    def dispatch(task, **kwargs):
        nonlocal now
        now += timedelta(seconds=2)
        return AutonomyResult(success=True, output="partial output", metadata={"token_count": 3})

    agent.run_autonomous = dispatch
    result = agent.run_goal("Fix tests", goal=GOAL, deadline_utc=deadline)
    assert result.completion_reason == "timeout"
    assert result.success is False
    assert result.output == "partial output"
    assert result.metadata == {"token_count": 3, "deadline_utc": deadline}
    assert _persisted(agent)["status"] == "expired"


def test_judge_overrun_never_saves_done(monkeypatch):
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(goal_loop, "datetime", Clock)
    agent = _make_agent()
    agent._init_session_store()
    store = agent._session_store
    original_update = store.update_session_metadata
    saved_statuses = []

    def record_status(session_id, **fields):
        if "goal_state" in fields:
            saved_statuses.append(fields["goal_state"]["status"])
        return original_update(session_id, **fields)

    def judge(state, *args, **kwargs):
        nonlocal now
        now += timedelta(seconds=601)
        return "done", "completed outside deadline"

    monkeypatch.setattr(store, "update_session_metadata", record_status)
    monkeypatch.setattr(goal_judge, "judge_goal", judge)

    result = agent.run_goal("Fix tests", goal=GOAL, deadline_utc=_iso(now + timedelta(seconds=600)))
    assert result.completion_reason == "timeout"
    assert not result.success
    assert result.output == "Working, step 0."
    assert "done" not in saved_statuses
    assert _persisted(agent)["status"] == "expired"


def test_accepted_goal_during_deadline_survives_late_result(monkeypatch):
    now = datetime(2030, 1, 1, tzinfo=timezone.utc)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(goal_loop, "datetime", Clock)
    agent = _make_agent()
    deadline = _iso(now + timedelta(seconds=600))

    def dispatch(*args, **kwargs):
        nonlocal now
        agent._goal_state.status = "done"
        now += timedelta(seconds=601)
        return AutonomyResult(success=True, completion_reason="goal_met")

    agent.run_autonomous = dispatch
    result = agent.run_goal("Fix tests", goal=GOAL, deadline_utc=deadline)
    assert result.success
    assert result.completion_reason == "goal_met"
    assert _persisted(agent)["status"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_async_goal_store_read_does_not_block_loop_and_joins_on_cancellation(
    monkeypatch, cancel
):
    from praisonaiagents.session import get_default_session_store

    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline)
    store = get_default_session_store()
    original_read = store.get_session_strict
    entered = threading.Event()
    release = threading.Event()

    def blocking_read(session_id):
        entered.set()
        assert release.wait(4), "Goal storage blocked the event loop"
        return original_read(session_id)

    monkeypatch.setattr(store, "get_session_strict", blocking_read)
    agent = _make_agent()

    async def dispatch(*args, **kwargs):
        assert not cancel, "Work dispatched after cancellation"
        return "ok"

    agent.run_autonomous_async = dispatch
    task = asyncio.create_task(
        agent.run_goal_async("Fix tests", goal=GOAL, deadline_utc=deadline)
    )
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
    finally:
        release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task == "ok"
    assert agent._goal_state is None


def test_legacy_store_retains_untimed_goal_resume():
    from praisonaiagents.session import get_default_session_store

    _seed(None, turns_used=2)
    inner = get_default_session_store()

    class LegacyStore:
        get_session = staticmethod(inner.get_session)
        update_session_metadata = staticmethod(inner.update_session_metadata)

    agent = _make_agent()
    agent._session_store = LegacyStore()
    agent._session_store_initialized = True

    def dispatch(task, **kwargs):
        assert agent._goal_state.turns_used == 2
        return "ok"

    agent.run_autonomous = dispatch
    assert agent.run_goal("Fix tests", goal=GOAL) == "ok"


@pytest.mark.parametrize("explicit_deadline", [False, True])
def test_hierarchical_goal_resume_retains_checkpoint(monkeypatch, tmp_path, explicit_deadline):
    from praisonaiagents.session import store as session_store
    from praisonaiagents.session.hierarchy import ExtendedSessionData, HierarchicalSessionStore

    store = HierarchicalSessionStore(session_dir=str(tmp_path / "hierarchy"))
    monkeypatch.setattr(session_store, "_default_store", store)
    assert store.get_session_strict(SESSION_ID).metadata == {}
    deadline = _iso(datetime.now(timezone.utc) + timedelta(seconds=600))
    _seed(deadline, turns_used=2)
    agent = _make_agent()

    def dispatch(task, **kwargs):
        assert agent._goal_state.turns_used == 2
        assert agent._goal_state.deadline_utc == deadline
        return "ok"

    agent.run_autonomous = dispatch
    options = {"deadline_utc": deadline} if explicit_deadline else {}
    assert agent.run_goal("Fix tests", goal=GOAL, **options) == "ok"
    assert isinstance(store.get_session_strict(SESSION_ID), ExtendedSessionData)


def test_hierarchical_strict_resume_preserves_corrupt_checkpoint(monkeypatch, tmp_path):
    from praisonaiagents.session import store as session_store
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore

    store = HierarchicalSessionStore(session_dir=str(tmp_path / "hierarchy"))
    monkeypatch.setattr(session_store, "_default_store", store)
    _seed(None)
    path = Path(store._session_file_path(SESSION_ID))
    path.write_text("{incomplete", encoding="utf-8")
    agent = _make_agent()
    agent.run_autonomous = lambda *a, **k: pytest.fail("work without a valid checkpoint")

    with pytest.raises(RuntimeError, match="Could not read goal state") as failure:
        agent.run_goal("Fix tests", goal=GOAL)
    assert isinstance(failure.value.__cause__, ValueError)
    assert path.read_text(encoding="utf-8") == "{incomplete"


def test_legacy_subclass_override_retains_untimed_resume(monkeypatch, tmp_path):
    from praisonaiagents.session import store as session_store

    class LegacyStore(session_store.DefaultSessionStore):
        def _load_session_from_disk(self, session_id, filepath):
            return super()._load_session_from_disk(session_id, filepath)

    store = LegacyStore(session_dir=str(tmp_path / "legacy"))
    monkeypatch.setattr(session_store, "_default_store", store)
    _seed(None, turns_used=2)
    agent = _make_agent()

    def dispatch(task, **kwargs):
        assert agent._goal_state.turns_used == 2
        return "ok"

    agent.run_autonomous = dispatch
    assert agent.run_goal("Fix tests", goal=GOAL) == "ok"
    with pytest.raises(RuntimeError, match="strict session reads"):
        agent.run_goal("Fix tests", goal=GOAL, deadline_utc="2050-01-01T00:00:00Z")
