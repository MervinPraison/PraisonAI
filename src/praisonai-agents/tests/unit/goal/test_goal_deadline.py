"""A goal's deadline is saved with the goal and kept on resume — issue #8457.

``timeout_seconds`` starts a new clock on every call, so a goal resumed after a
pause or crash used to get its full time limit again.
"""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

import praisonaiagents.goal.judge as goal_judge
import praisonaiagents.goal.loop as goal_loop
from praisonaiagents import Agent
from praisonaiagents.agent.autonomy import AutonomyResult
from praisonaiagents.goal.models import GoalState
from praisonaiagents.model_harness import ScriptedModel

SESSION_ID = "goal-deadline-8457"
GOAL = "all tests pass"

both_modes = pytest.mark.parametrize("mode", ["sync", "async"])


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        goal_judge, "judge_goal", lambda state, *a, **k: ("continue", "not yet")
    )


def _make_agent(script=None, *, session_id=SESSION_ID):
    """Return a fresh Agent (a simulated new process) and its scripted model."""
    model = ScriptedModel(script or [f"Working, step {i}." for i in range(20)])
    agent = Agent(
        name="worker",
        instructions="Fix the tests.",
        llm=model,
        memory={"session_id": session_id, "history": True},
        output="silent",
    )
    return agent, model


def _run(agent, mode, **kwargs):
    if mode == "sync":
        return agent.run_goal("Fix the failing tests", goal=GOAL, **kwargs)
    return asyncio.run(
        agent.run_goal_async("Fix the failing tests", goal=GOAL, **kwargs)
    )


def _persisted(agent):
    return agent._session_store.get_session(SESSION_ID).metadata.get("goal_state")


def _seed(**state):
    """Save a goal state as an earlier process would have left it."""
    agent, _ = _make_agent()
    agent._init_session_store()
    agent._goal_state = GoalState(goal=GOAL, **state)
    agent._persist_goal_state()


def _from_now(**delta):
    return (datetime.now(timezone.utc) + timedelta(**delta)).isoformat()


def _record_timeout(agent, monkeypatch):
    """Replace the loop and return the ``timeout_seconds`` values it receives."""
    seen = []

    async def fake_loop(
        prompt,
        max_iterations=None,
        timeout_seconds=None,
        completion_promise=None,
        clear_context=False,
    ):
        seen.append(timeout_seconds)
        return AutonomyResult(success=True)

    # The sync entry point runs the async one, so this covers both.
    monkeypatch.setattr(agent, "run_autonomous_async", fake_loop)
    return seen


@both_modes
def test_fresh_agent_keeps_saved_deadline(mode):
    deadline = _from_now(hours=1)
    first, _ = _make_agent()
    result = _run(first, mode, max_turns=2, deadline=deadline)
    assert result.completion_reason == "budget_paused"

    fresh, _ = _make_agent()
    result = _run(fresh, mode, max_turns=3)
    assert result.iterations == 1  # resumed at turn 2
    assert _persisted(fresh)["deadline"] == deadline


@both_modes
def test_expired_deadline_calls_no_model_and_later_one_continues(mode):
    _seed(turns_used=2, deadline=_from_now(hours=-1))

    expired, model = _make_agent()
    result = _run(expired, mode, max_turns=3)
    assert result.success is False
    assert result.output == "Goal deadline reached"
    assert result.completion_reason == "timeout"
    assert result.iterations == 0
    assert model.request_count == 0
    assert expired._goal_state is None
    saved = _persisted(expired)
    assert saved["status"] == "paused"
    assert saved["last_reason"] == "deadline reached"
    assert saved["turns_used"] == 2

    later = _from_now(hours=1)
    fresh, model = _make_agent()
    result = _run(fresh, mode, max_turns=3, deadline=later)
    assert result.completion_reason == "budget_paused"
    assert result.iterations == 1
    assert model.request_count == 1
    assert _persisted(fresh)["turns_used"] == 3
    assert _persisted(fresh)["deadline"] == later


@both_modes
def test_running_goal_stops_at_deadline_and_stays_stopped(mode, monkeypatch):
    first, _ = _make_agent()
    end = datetime.now(timezone.utc) + timedelta(seconds=0.5)

    def slow_judge(state, *args, **kwargs):
        while datetime.now(timezone.utc) <= end:
            time.sleep(0.01)
        return "continue", "not yet"

    monkeypatch.setattr(goal_judge, "judge_goal", slow_judge)
    assert _run(first, mode, deadline=end).completion_reason == "timeout"

    fresh, model = _make_agent()
    assert _run(fresh, mode).completion_reason == "timeout"
    assert model.request_count == 0


@both_modes
@pytest.mark.parametrize("timeout", [None, 0, 3600])
def test_remaining_time_is_passed_when_it_is_the_smaller_limit(
    mode, timeout, monkeypatch
):
    agent, _ = _make_agent()
    seen = _record_timeout(agent, monkeypatch)
    _run(agent, mode, deadline=_from_now(seconds=600), timeout_seconds=timeout)
    assert len(seen) == 1
    assert 0 < seen[0] <= 600


@both_modes
def test_smaller_timeout_seconds_is_passed(mode, monkeypatch):
    agent, _ = _make_agent()
    seen = _record_timeout(agent, monkeypatch)
    _run(agent, mode, deadline=_from_now(hours=1), timeout_seconds=5)
    assert seen == [5]


@both_modes
@pytest.mark.parametrize("kwargs", [{}, {"timeout_seconds": 0}, {"timeout_seconds": 5}])
def test_timeout_seconds_is_unchanged_without_deadline(mode, kwargs, monkeypatch):
    agent, _ = _make_agent()
    seen = _record_timeout(agent, monkeypatch)
    _run(agent, mode, **kwargs)
    _run(agent, mode, **kwargs)  # a resume gets the full time again
    assert seen == [kwargs.get("timeout_seconds")] * 2


@both_modes
@pytest.mark.parametrize("resume, turns_used", [(True, 1), (False, 0)])
def test_deadline_is_saved_before_first_model_call(mode, resume, turns_used):
    _seed(turns_used=1, deadline=_from_now(hours=-1))
    deadline = _from_now(hours=1)
    seen = []

    def first_reply(request):
        seen.append(dict(_persisted(agent)))
        return "Working."

    agent, _ = _make_agent([first_reply])
    assert agent._session_store is None  # store not created yet
    _run(agent, mode, max_turns=turns_used + 1, resume=resume, deadline=deadline)
    assert [(s["deadline"], s["turns_used"]) for s in seen] == [(deadline, turns_used)]


@both_modes
@pytest.mark.parametrize(
    "deadline",
    [
        datetime(2030, 1, 1),
        "2030-01-01T00:00:00",
        "2030-01-01Z",
        "soon",
        "",
        1893456000,
        datetime.max.replace(tzinfo=timezone(timedelta(hours=-1))),
    ],
)
def test_naive_or_invalid_deadline_raises(mode, deadline):
    agent, model = _make_agent()
    with pytest.raises(ValueError, match="Invalid goal deadline"):
        _run(agent, mode, deadline=deadline)
    assert model.request_count == 0
    assert agent._goal_state is None
    assert not agent.autonomy_enabled  # the rejected call changed nothing


@pytest.mark.parametrize(
    "deadline",
    [
        "2030-01-01T00:00:00Z",
        "2030-01-01T02:00:00+02:00",
        datetime(2030, 1, 1, 2, tzinfo=timezone(timedelta(hours=2))),
    ],
)
def test_deadline_is_stored_in_utc(deadline):
    agent, _ = _make_agent()
    state = agent._resume_or_new_goal_state(GOAL, None, 5, True, deadline)
    assert state.deadline == "2030-01-01T00:00:00+00:00"


@both_modes
def test_old_state_without_deadline_loads(mode):
    data = GoalState(goal=GOAL, turns_used=2).to_dict()
    del data["deadline"]
    assert GoalState.from_dict(data).deadline is None

    seed, _ = _make_agent()
    seed._init_session_store()
    seed._session_store.update_session_metadata(SESSION_ID, goal_state=data)
    fresh, _ = _make_agent()
    result = _run(fresh, mode, max_turns=3)
    assert result.iterations == 1  # resumed at turn 2
    assert _persisted(fresh)["deadline"] is None


@both_modes
@pytest.mark.parametrize("saved", ["soon", "2030-01-01T00:00:00", 5])
def test_unreadable_saved_deadline_is_ignored_with_a_warning(mode, saved):
    _seed(turns_used=2, deadline=saved)
    agent, _ = _make_agent()
    with patch.object(goal_loop.logger, "warning") as warning:
        result = _run(agent, mode, max_turns=3)
    assert warning.call_count == 1
    assert result.iterations == 1
    assert _persisted(agent)["turns_used"] == 3


@both_modes
@pytest.mark.parametrize("warm_cache", [False, True])
@pytest.mark.parametrize("persistent_error", [False, True])
@pytest.mark.parametrize("store_kind", ["json", "hierarchy", "legacy"])
def test_failed_goal_checkpoint_read_never_restarts_saved_deadline(
    mode, warm_cache, persistent_error, store_kind, tmp_path, monkeypatch
):
    from pathlib import Path
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore

    class LegacySessionStore(DefaultSessionStore):
        def _read_session_fresh(self, session_id):
            return super()._read_session_fresh(session_id)

    store_type = {
        "json": DefaultSessionStore,
        "hierarchy": HierarchicalSessionStore,
        "legacy": LegacySessionStore,
    }[store_kind]
    session_dir = tmp_path / "goal-sessions"
    store = store_type(session_dir=str(session_dir))
    saved = GoalState(goal=GOAL, max_turns=20, turns_used=3, status="paused")
    assert store.update_session_metadata(SESSION_ID, goal_state=saved.to_dict())
    agent, model = _make_agent()
    agent._session_id = SESSION_ID
    agent._session_store = store
    agent._ensure_goal_autonomy()
    agent._init_session_store()
    if warm_cache:
        assert store.get_session(SESSION_ID).metadata["goal_state"]["turns_used"] == 3
    else:
        agent._session_store = store_type(session_dir=str(session_dir))

    writer = store_type(session_dir=str(session_dir))
    deadline = _from_now(hours=-1)
    saved = GoalState(goal=GOAL, max_turns=20, turns_used=7, status="paused", deadline=deadline)
    assert writer.update_session_metadata(SESSION_ID, goal_state=saved.to_dict())
    path = Path(writer._get_session_path(SESSION_ID))
    original = path.read_bytes()

    import builtins
    real_open = builtins.open
    failures = []

    def flaky_open(file, mode="r", *args, **kwargs):
        if str(file) == str(path) and mode.startswith("r") and (persistent_error or not failures):
            failures.append(mode)
            raise OSError("temporary checkpoint read failure")
        return real_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as isolated:
        isolated.setattr(builtins, "open", flaky_open)
        result = _run(agent, mode, max_turns=1)
        if persistent_error:
            # Ordinary read-only callers still keep their cached or empty fallback.
            fallback = agent._session_store.get_session(SESSION_ID).metadata.get("goal_state")
            assert (fallback or {}).get("turns_used") == (3 if warm_cache else None)

    assert failures
    assert result.iterations == 0
    assert model.request_count == 0
    if persistent_error:
        assert result.completion_reason == "error"
        assert path.read_bytes() == original
    else:
        assert result.completion_reason == "timeout"
    actual = writer.get_session(SESSION_ID).metadata["goal_state"]
    assert actual["turns_used"] == 7
    assert actual["deadline"] == deadline


@both_modes
@pytest.mark.parametrize("persistent_error", [False, True])
def test_sqlite_checkpoint_read_retries_without_resetting_saved_goal(mode, persistent_error, tmp_path, monkeypatch):
    import sqlite3
    from praisonaiagents.session import SqliteTranscriptStore

    store = SqliteTranscriptStore(session_dir=str(tmp_path / "sqlite"))
    deadline = _from_now(hours=-1)
    saved = GoalState(goal=GOAL, max_turns=20, turns_used=7, status="paused", deadline=deadline)
    assert store.update_session_metadata(SESSION_ID, goal_state=saved.to_dict())
    agent, model = _make_agent()
    agent._session_store = store
    agent._init_session_store()
    original_read = store._read_row
    failures = []

    def flaky_read(session_id, *args, **kwargs):
        if session_id == SESSION_ID and (persistent_error or not failures):
            failures.append(session_id)
            raise sqlite3.OperationalError("database is locked")
        return original_read(session_id, *args, **kwargs)

    with monkeypatch.context() as isolated:
        isolated.setattr(store, "_read_row", flaky_read)
        result = _run(agent, mode, max_turns=1)
    assert len(failures) == (2 if persistent_error else 1)
    assert result.completion_reason == ("error" if persistent_error else "timeout")
    assert result.iterations == 0 and model.request_count == 0
    actual = store.get_session(SESSION_ID).metadata["goal_state"]
    assert actual["turns_used"] == 7 and actual["deadline"] == deadline
    if persistent_error:
        assert actual == saved.to_dict()


def test_async_checkpoint_retry_does_not_block_or_mutate_after_cancellation(monkeypatch):
    import threading

    _seed(max_turns=20, turns_used=7, status="paused", deadline=_from_now(hours=-1))
    agent, model = _make_agent()
    agent._init_session_store()
    store = agent._session_store
    original_read = store.get_session_strict
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    calls = []

    def flaky_read(session_id):
        calls.append(threading.get_ident())
        if len(calls) == 1:
            raise OSError("temporary checkpoint read failure")
        started.set()
        try:
            assert release.wait(2), "checkpoint read blocked the event loop"
            return original_read(session_id)
        finally:
            finished.set()

    monkeypatch.setattr(store, "get_session_strict", flaky_read)

    async def run():
        loop_thread = threading.get_ident()
        task = asyncio.create_task(agent.run_goal_async("Fix the failing tests", goal=GOAL, max_turns=1))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            assert calls[-1] != loop_thread
            assert not task.done()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
        finally:
            release.set()
            assert await asyncio.to_thread(finished.wait, 3)
        assert agent._goal_state is None
        assert model.request_count == 0
        assert store.get_session(SESSION_ID).metadata["goal_state"]["turns_used"] == 7

    asyncio.run(run())


@both_modes
def test_failed_session_store_initialization_never_starts_a_new_goal(mode, monkeypatch):
    import praisonaiagents.session as session_module

    agent, model = _make_agent()

    def unavailable():
        raise OSError("session directory unavailable")

    monkeypatch.setattr(session_module, "get_default_session_store", unavailable)
    result = _run(agent, mode, max_turns=1)
    assert result.completion_reason == "error"
    assert result.iterations == 0 and model.request_count == 0


@both_modes
@pytest.mark.parametrize("has_checkpoint", [False, True])
def test_json_goal_resume_does_not_require_sqlite(mode, has_checkpoint, monkeypatch):
    import builtins

    if has_checkpoint:
        _seed(max_turns=20, turns_used=7, status="paused", deadline=_from_now(hours=-1))
    agent, model = _make_agent()
    agent._init_session_store()
    real_import = builtins.__import__

    def without_sqlite(name, *args, **kwargs):
        if name in ("sqlite3", "_sqlite3"):
            raise ImportError("SQLite unavailable")
        return real_import(name, *args, **kwargs)

    with monkeypatch.context() as isolated:
        isolated.setattr(builtins, "__import__", without_sqlite)
        result = _run(agent, mode, max_turns=1)
    if has_checkpoint:
        assert result.completion_reason == "timeout"
        assert result.iterations == 0 and model.request_count == 0
        assert _persisted(agent)["turns_used"] == 7
    else:
        assert result.completion_reason == "budget_paused"
        assert result.iterations == 1 and model.request_count > 0


@both_modes
@pytest.mark.parametrize("hierarchical", [False, True])
@pytest.mark.parametrize("persistent_error", [False, True])
@pytest.mark.parametrize("failure_point", ["open", "stat"])
def test_legacy_checkpoint_io_failure_preserves_goal_on_first_resume(mode, hierarchical, persistent_error, failure_point, tmp_path, monkeypatch):
    import builtins
    import json
    import os
    from pathlib import Path
    from praisonaiagents.session.store import DefaultSessionStore, SessionData, _legacy_session_filename
    from praisonaiagents.session.hierarchy import HierarchicalSessionStore

    session_id = "goal.resume@example.com"
    deadline = _from_now(hours=-1)
    saved = GoalState(goal=GOAL, max_turns=20, turns_used=7, status="paused", deadline=deadline)
    store_type = HierarchicalSessionStore if hierarchical else DefaultSessionStore
    store = store_type(session_dir=str(tmp_path / "legacy"))
    legacy = Path(store.session_dir) / f"{_legacy_session_filename(session_id)}.json"
    current = Path(store._session_file_path(session_id))
    legacy.write_text(json.dumps(SessionData(session_id=session_id, metadata={"goal_state": saved.to_dict()}).to_dict()))
    original = legacy.read_bytes()
    assert current != legacy and not current.exists()
    agent, model = _make_agent(session_id=session_id)
    agent._session_store = store
    real_open = builtins.open
    real_stat = os.stat
    failures = []

    def flaky_open(file, mode="r", *args, **kwargs):
        if str(file) == str(legacy) and mode.startswith("r") and (persistent_error or not failures):
            failures.append(mode)
            raise OSError("legacy checkpoint temporarily unavailable")
        return real_open(file, mode, *args, **kwargs)

    def flaky_stat(file, *args, **kwargs):
        if str(file) == str(legacy) and (persistent_error or not failures):
            failures.append("stat")
            raise OSError("legacy checkpoint temporarily unavailable")
        return real_stat(file, *args, **kwargs)

    with monkeypatch.context() as isolated:
        if failure_point == "open":
            isolated.setattr(builtins, "open", flaky_open)
        else:
            isolated.setattr(os, "stat", flaky_stat)
        result = _run(agent, mode, max_turns=1)
        if persistent_error:
            assert store.get_session(session_id).metadata.get("goal_state") is None
            assert not current.exists()
            with pytest.raises(OSError, match="legacy checkpoint temporarily unavailable"):
                store.get_session_strict(session_id)
    assert failures
    assert result.iterations == 0 and model.request_count == 0
    if persistent_error:
        assert result.completion_reason == "error"
        assert legacy.read_bytes() == original and not current.exists()
    else:
        assert result.completion_reason == "timeout"
        assert current.exists() and not legacy.exists()
    restored = store.get_session(session_id).metadata["goal_state"]
    assert restored["turns_used"] == 7 and restored["deadline"] == deadline


@pytest.mark.parametrize("resume", [True, False])
def test_cold_goal_session_initialization_finishes_before_cancel_returns(resume, monkeypatch):
    import threading

    previous, _ = _make_agent()
    previous._init_session_store()
    assert previous._session_store.add_user_message(SESSION_ID, "saved history")
    previous._goal_state = GoalState(goal=GOAL, max_turns=20, turns_used=7, status="paused")
    previous._persist_goal_state()

    agent, model = _make_agent()
    assert not agent._session_store_initialized
    original_init = agent._init_session_store
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def delayed_init():
        started.set()
        try:
            assert release.wait(4), "session initialization blocked the event loop"
            original_init()
        finally:
            finished.set()

    monkeypatch.setattr(agent, "_init_session_store", delayed_init)

    async def run():
        kwargs = {} if resume else {"deadline": _from_now(hours=1)}
        task = asyncio.create_task(agent.run_goal_async(
            "Fix the failing tests", goal=GOAL, resume=resume, **kwargs,
        ))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=0.05)
            # Record whether cancellation returned before the mutating worker
            # completed, then clear history exactly as a caller may do.
            returned_early = bool(done)
            if returned_early:
                agent.clear_history()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(finished.wait, 3)
        assert [msg["content"] for msg in agent.chat_history] == ["saved history"]
        if not returned_early:
            agent.clear_history()
        assert not returned_early
        assert agent.chat_history == []
        assert agent._goal_state is None and model.request_count == 0
        assert previous._session_store.get_session(SESSION_ID).metadata["goal_state"]["turns_used"] == 7

    asyncio.run(run())
