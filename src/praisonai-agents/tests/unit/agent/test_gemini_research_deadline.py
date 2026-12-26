"""A disconnected Gemini research stream shares one deadline with its recovery."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents.agent import deep_research_agent


@pytest.fixture
def dropped_stream(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    clock = SimpleNamespace(now=0)

    def sleep(seconds):
        clock.now += seconds
        if clock.now > 30:
            pytest.fail("Gemini recovery kept waiting beyond the test budget")

    clock.sleep = sleep
    clock.time = clock.monotonic = lambda: clock.now
    monkeypatch.setattr(deep_research_agent, "time", clock)

    def create(**kwargs):
        yield SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i1"))
        yield SimpleNamespace(event_type="content.delta", event_id="e1",
                              delta=SimpleNamespace(type="text", text="first "))
        raise ConnectionError("stream dropped")

    agent = deep_research_agent.DeepResearchAgent(
        model="deep-research-pro", api_key="test-key", verbose=False,
        max_wait_time=8, poll_interval=10,
    )
    interactions = SimpleNamespace(create=create, get=Mock())
    agent._gemini_client = SimpleNamespace(interactions=interactions)
    return agent, interactions, clock


def test_time_before_disconnect_counts_toward_the_retry_delay(dropped_stream):
    agent, interactions, clock = dropped_stream
    agent.max_wait_time = 3
    create = interactions.create

    def slow_create(**kwargs):
        clock.sleep(2)
        yield from create(**kwargs)

    interactions.create = slow_create
    with pytest.raises(TimeoutError, match="3s"):
        agent.research("question")
    assert clock.now == 3
    interactions.get.assert_not_called()


@pytest.mark.parametrize("raises", [False, True])
def test_retries_and_fallback_polling_share_the_deadline(dropped_stream, raises):
    agent, interactions, clock = dropped_stream

    def get(id, *, stream=False, **kwargs):
        if stream:
            if raises:
                raise ConnectionError("dropped again")
            return []
        return SimpleNamespace(status="in_progress")

    interactions.get.side_effect = get
    with pytest.raises(TimeoutError, match="8s"):
        agent.research("question")
    assert clock.now == 8
    calls = interactions.get.call_args_list
    assert [call.kwargs.get("stream", False) for call in calls] == [True, True, True, False]
    assert [call.kwargs["timeout"] for call in calls] == [6, 4, 2, 2]


def test_resumed_stream_cannot_keep_the_request_alive_past_the_deadline(dropped_stream):
    agent, interactions, clock = dropped_stream

    closed = False

    def events():
        nonlocal closed
        try:
            clock.sleep(6)
            yield SimpleNamespace(event_type="interaction.complete")
        finally:
            closed = True

    interactions.get.return_value = events()
    with pytest.raises(TimeoutError):
        agent.research("question")
    assert clock.now == 8
    assert interactions.get.call_count == 1
    assert closed


def test_recovery_uses_the_latest_cursor_and_keeps_the_report(dropped_stream):
    agent, interactions, _ = dropped_stream
    delta = SimpleNamespace(event_type="content.delta", event_id="e2",
                            delta=SimpleNamespace(type="text", text="second"))
    interactions.get.side_effect = [
        [delta], [], [SimpleNamespace(event_type="interaction.complete")],
        SimpleNamespace(id="i1", status="completed"),
    ]

    result = agent.research("question")

    assert result.report == "first second"
    assert result.interaction_id == "i1"
    calls = interactions.get.call_args_list
    assert [call.kwargs["last_event_id"] for call in calls[:3]] == ["e1", "e2", "e2"]
