"""Retained completed events are available to both wait entry points."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonaiagents import AgentTeam


def _wait(team, is_async, **kwargs):
    if is_async:
        return asyncio.run(team.await_for_completions(**kwargs))
    return team.wait_for_completions(**kwargs)


@pytest.fixture
def busy_team():
    """A team with one finished sub-agent and one that runs until ``release`` is set."""
    release = threading.Event()

    def start(_task):
        release.wait(30)
        return "result-b"

    with AgentTeam(agents=[]) as team:
        team.announce_completion("finished-a", "task-a", "result-a")
        running = team.spawn_sub_agent(SimpleNamespace(name="slow", start=start), "task-b")
        yield team, running.agent_id, release
        release.set()
        team.wait_for_completions(timeout=5)


@pytest.mark.parametrize("is_async", [False, True])
def test_default_wait_returns_earlier_and_newly_finished(busy_team, is_async):
    team, running_id, release = busy_team
    timer = threading.Timer(0.1, release.set)
    timer.start()
    events = _wait(team, is_async, timeout=10)
    timer.join()
    assert [(event.agent_id, event.result) for event in events] == [
        ("finished-a", "result-a"), (running_id, "result-b")]


@pytest.mark.parametrize("is_async", [False, True])
def test_default_wait_returns_earlier_finished_after_timeout(busy_team, is_async):
    team, _, _ = busy_team
    events = _wait(team, is_async, timeout=0.1)
    assert [event.agent_id for event in events] == ["finished-a"]


@pytest.mark.parametrize("is_async", [False, True])
def test_explicit_ids_stay_filtered_while_another_runs(busy_team, is_async):
    team, running_id, _ = busy_team
    assert _wait(team, is_async, timeout=0.1, agent_ids=[running_id]) == []
    events = _wait(team, is_async, timeout=5, agent_ids=["finished-a"])
    assert [event.agent_id for event in events] == ["finished-a"]


def test_sync_default_returns_already_completed_events():
    with AgentTeam(agents=[]) as team:
        team.announce_completion("finished-a", "task-a", "result-a")
        team.announce_completion("finished-b", "task-b", "result-b")
        events = team.wait_for_completions(timeout=0.2)
    assert [event.agent_id for event in events] == ["finished-a", "finished-b"]


def test_explicit_empty_ids_do_not_return_retained_events():
    """An explicit empty target set retains its previous empty result."""
    with AgentTeam(agents=[]) as team:
        team.announce_completion("finished-a", "task-a", "result-a")
        assert team.wait_for_completions(timeout=0.2, agent_ids=[]) == []


def test_explicit_ids_filter_retained_events():
    with AgentTeam(agents=[]) as team:
        team.announce_completion("finished-a", "task-a", "result-a")
        team.announce_completion("finished-b", "task-b", "result-b")
        events = team.wait_for_completions(timeout=0.2, agent_ids=["finished-b"])
    assert [event.agent_id for event in events] == ["finished-b"]


def test_async_default_returns_already_completed_events():
    with AgentTeam(agents=[]) as team:
        team.announce_completion("finished-a", "task-a", "result-a")
        team.announce_completion("finished-b", "task-b", "result-b")
        events = asyncio.run(team.await_for_completions(timeout=0.2))
    assert [event.agent_id for event in events] == ["finished-a", "finished-b"]
