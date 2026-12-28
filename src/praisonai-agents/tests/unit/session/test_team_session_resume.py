"""
Tests for durable, memory-independent AgentTeam session resume (Issue #3635).

Verifies that AgentTeam.save_session_state / restore_session_state persist and
rehydrate the shared team _state through the durable SessionStore, matching the
single-Agent --continue guarantee — without requiring the memory subsystem.
"""

import asyncio

import pytest

from praisonaiagents.agents.agents import AgentTeam
from praisonaiagents.session import store as store_module


@pytest.fixture
def store_dir(tmp_path):
    """A pytest-managed directory for isolated, auto-cleaned session stores."""
    return str(tmp_path)


@pytest.fixture
def temp_store(monkeypatch, store_dir):
    """Point the global session store at an isolated temp directory."""
    fresh = store_module.DefaultSessionStore(session_dir=store_dir)
    monkeypatch.setattr(store_module, "_default_store", fresh, raising=False)
    return fresh


def _bare_team():
    """An AgentTeam instance with just the fields the methods touch (no LLM)."""
    team = object.__new__(AgentTeam)
    import threading

    team._state = {}
    team._state_lock = threading.Lock()
    team.user_id = "user-1"
    team.run_id = "run-1"
    team.agents = []
    team.process = "sequential"
    team.shared_memory = None
    # Mirrors AgentTeam.__init__ (`self.tasks: Dict[int, Task] = {}`). Building
    # the team with object.__new__ skips __init__, so every attribute the code
    # under test can reach has to be mirrored here -- and the save/restore path
    # reaches this one on Linux, where it failed with "'AgentTeam' object has no
    # attribute 'tasks'" while passing on macOS.
    team.tasks = {}
    return team


def test_save_and_restore_without_memory(temp_store):
    """Durable path persists and restores team state with memory disabled."""
    team = _bare_team()
    team._state = {"progress": "step-2", "count": 3}

    # save_session_state reports a successful durable write.
    assert team.save_session_state("team-session-1") is True

    # A fresh team (no memory) must deterministically rehydrate the state.
    resumed = _bare_team()
    assert resumed.restore_session_state("team-session-1") is True
    assert resumed._state == {"progress": "step-2", "count": 3}


def test_restore_unknown_session_returns_false(temp_store):
    team = _bare_team()
    assert team.restore_session_state("nope") is False


def test_durable_persist_survives_new_store_instance(temp_store, store_dir):
    """State is on disk, so a *separate* SessionStore over the same dir reads it."""
    team = _bare_team()
    team._state = {"k": "v"}
    team.save_session_state("team-session-2")

    # A brand-new store instance (cold cache) must read the persisted state.
    other_store = store_module.DefaultSessionStore(session_dir=store_dir)
    data = other_store.get_session("team-session-2")
    assert data.metadata.get("team_session_state", {}).get("state") == {"k": "v"}


def test_restore_merges_not_replaces(temp_store):
    """Restore merges saved state into existing state (no clobber of new keys)."""
    team = _bare_team()
    team._state = {"saved": 1}
    team.save_session_state("team-session-3")

    resumed = _bare_team()
    resumed._state = {"fresh": 2}
    assert resumed.restore_session_state("team-session-3") is True
    assert resumed._state == {"fresh": 2, "saved": 1}


@pytest.mark.parametrize("method", ["start", "astart"])
def test_a_resumed_team_runs_the_failed_task_again(temp_store, method):
    """The failed task and the one behind it run; the finished one does not."""
    from praisonaiagents import Agent, Task

    ran = []

    def run(answers):
        """Run draft, review, publish; ``review`` accepts only the answer "good"."""
        def chat(prompt, *args, **kwargs):
            name = next(n for n in ("draft", "review", "publish") if f"[{n}]" in prompt)
            ran.append(name)
            return answers.pop(0) if name == "review" else name

        async def achat(prompt, *args, **kwargs):
            return chat(prompt)

        agent = Agent(name="A", instructions="x", llm="gpt-4o-mini", output="silent")
        agent.chat, agent.achat = chat, achat
        review = {"guardrail": lambda out: (out.raw == "good", out.raw), "max_retries": 1, "retry_delay": 0}
        team = AgentTeam(agents=[agent], output="silent", tasks=[
            Task(name=n, description=f"[{n}]", agent=agent, **(review if n == "review" else {}))
            for n in ("draft", "review", "publish")])
        team.restore_session_state("s")
        try:
            result = team.start() if method == "start" else asyncio.run(team.astart())
        except Exception as error:
            result = error
        assert team.save_session_state("s")
        return result, list(team.get_all_tasks_status().values())

    _, status = run(["bad", "bad"])
    assert (status[:2], ran.count("review")) == (["completed", "failed"], 1)
    ran.clear()
    result, status = run(["good"])
    assert ran == ["review", "publish"]
    assert (result, status) == ("publish", ["completed"] * 3)


@pytest.mark.parametrize("process", ["sequential", "hierarchical", "workflow"])
@pytest.mark.parametrize("status", ["failed", "in progress"])
@pytest.mark.parametrize("reuse_team", [False, True])
def test_an_unfinished_task_is_restored_as_not_started(temp_store, process, status, reuse_team):
    from praisonaiagents import Agent, Task

    def team():
        agent = Agent(name="A", instructions="x", llm="gpt-4o-mini")
        return AgentTeam(agents=[agent], process=process, manager_llm="gpt-4o-mini",
                         tasks=[Task(name="t", description="d", agent=agent)])

    saved = team()
    saved.tasks[0].status, saved.tasks[0].result, saved.tasks[0].retry_count = status, "bad", 3
    assert saved.save_session_state("s")
    resumed = team()
    if reuse_team:
        resumed.tasks[0].status = "completed"
        resumed.tasks[0].result = "old answer"
    assert resumed.restore_session_state("s")
    task = resumed.tasks[0]
    assert (task.status, task.result, task.retry_count) == ("not started", None, 0)
