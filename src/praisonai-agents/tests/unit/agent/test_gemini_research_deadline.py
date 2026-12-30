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


def test_initial_request_does_not_retry_a_stalled_post(dropped_stream):
    genai = pytest.importorskip("google.genai")
    pytest.importorskip("google.genai._interactions")
    import httpx

    agent, _, clock = dropped_stream
    requests = []

    def stalled(request):
        requests.append(request)
        clock.sleep(8)
        raise httpx.ReadTimeout("no response headers", request=request)

    options = {"client_args": {"transport": httpx.MockTransport(stalled)}}
    with genai.Client(api_key="test-key", http_options=options) as client:
        agent._gemini_client = client
        with pytest.raises(TimeoutError, match="8s"):
            agent.research("question")

    assert len(requests) == 1
    assert 0 < requests[0].extensions["timeout"]["read"] <= 8


@pytest.mark.parametrize("retry_after", ["3", "30"])
def test_rate_limited_create_uses_the_remaining_budget(dropped_stream, retry_after):
    genai = pytest.importorskip("google.genai")
    pytest.importorskip("google.genai._interactions")
    import httpx

    agent, _, clock = dropped_stream
    timeouts = []

    def reply(request):
        timeouts.append(request.extensions["timeout"]["read"])
        if len(timeouts) == 1:
            clock.sleep(1)
            return httpx.Response(
                429, headers={"Retry-After": retry_after}, json={"error": {"message": "slow down"}},
            )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n")

    options = {"client_args": {"transport": httpx.MockTransport(reply)}}
    with genai.Client(api_key="test-key", http_options=options) as client:
        agent._gemini_client = client
        if retry_after == "30":
            with pytest.raises(TimeoutError, match="8s"):
                agent.research("question")
            assert clock.now == 8
            assert len(timeouts) == 1
        else:
            with pytest.raises(RuntimeError, match="ended before completion"):
                agent.research("question")
            assert clock.now == 4
            assert len(timeouts) == 2
            assert 0 < timeouts[1] <= 4


def test_silent_initial_stream_uses_remaining_time_and_closes(dropped_stream):
    agent, interactions, clock = dropped_stream

    class SilentStream:
        def __iter__(self):
            yield SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i1"))
            clock.sleep(interactions.create.call_args.kwargs["timeout"])
            raise ConnectionError("read timed out")

        close = Mock()

    stream = SilentStream()
    interactions.create = Mock(return_value=stream)
    with pytest.raises(TimeoutError, match="8s"):
        agent.research("question")
    interactions.get.assert_not_called()
    assert clock.now == 8
    stream.close.assert_called_once()


def test_initial_stream_stops_at_the_deadline_without_reconnecting(dropped_stream):
    agent, interactions, clock = dropped_stream
    closed = False

    def events(**kwargs):
        nonlocal closed
        try:
            yield SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i1"))
            clock.sleep(8)
            yield SimpleNamespace(event_type="content.delta", delta=SimpleNamespace(type="text", text="late"))
            pytest.fail("read another event after the deadline")
        finally:
            closed = True

    interactions.create = events
    with pytest.raises(TimeoutError, match="8s.*i1"):
        agent.research("question")
    interactions.get.assert_not_called()
    assert closed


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
    with pytest.raises(TimeoutError, match="8s.*i1"):
        agent.research("question")
    assert clock.now == 8
    calls = interactions.get.call_args_list
    assert [call.kwargs.get("stream", False) for call in calls] == [True, True, True, False]
    assert [call.kwargs["timeout"] for call in calls] == [6, 4, 2, 2]


@pytest.mark.parametrize("close_fails", [False, True])
def test_resumed_stream_cannot_keep_the_request_alive_past_the_deadline(dropped_stream, close_fails):
    agent, interactions, clock = dropped_stream

    closed = False

    def events():
        nonlocal closed
        try:
            clock.sleep(6)
            yield SimpleNamespace(event_type="interaction.complete")
        finally:
            closed = True
            if close_fails:
                raise OSError("close failed")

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


def test_resumed_completion_retries_the_result_without_reopening_the_stream(dropped_stream):
    agent, interactions, clock = dropped_stream
    interactions.get.side_effect = [
        [SimpleNamespace(event_type="interaction.complete")],
        ConnectionError("temporary"),
        SimpleNamespace(id="i1", status="completed", outputs=[SimpleNamespace(text="full report")]),
    ]

    assert agent.research("question").report == "full report"
    calls = interactions.get.call_args_list
    assert [call.kwargs.get("stream", False) for call in calls] == [True, False, False]
    assert [call.kwargs["timeout"] for call in calls] == [6, 6, 4]
    assert clock.now == 4


def test_completion_get_errors_share_the_remaining_retries(dropped_stream):
    agent, interactions, clock = dropped_stream
    interactions.get.side_effect = [
        ConnectionError("first reconnect failed"),
        [SimpleNamespace(event_type="interaction.complete")],
        ConnectionError("temporary"),
        ConnectionError("still unavailable"),
    ]

    with pytest.raises(ConnectionError, match="still unavailable"):
        agent.research("question")
    assert clock.now == 6


def test_reconnect_stops_on_a_permanent_request_error(dropped_stream):
    agent, interactions, clock = dropped_stream
    denied = PermissionError("forbidden")
    denied.status_code = 403
    interactions.get.side_effect = denied

    with pytest.raises(PermissionError, match="forbidden"):
        agent.research("question")
    assert interactions.get.call_count == 1
    assert clock.now == 2


@pytest.mark.parametrize("status", [408, 409, 429])
def test_reconnect_can_retry_a_transient_client_error(dropped_stream, status):
    agent, interactions, _ = dropped_stream
    transient = ConnectionError("retry")
    transient.status_code = status
    interactions.get.side_effect = [
        transient, [SimpleNamespace(event_type="interaction.complete")],
        SimpleNamespace(id="i1", status="completed"),
    ]

    assert agent.research("question").report.strip() == "first"
    assert interactions.get.call_count == 3


def test_completion_does_not_retry_a_permanent_request_error(dropped_stream):
    agent, interactions, _ = dropped_stream
    denied = PermissionError("forbidden")
    denied.status_code = 403
    interactions.get.side_effect = [[SimpleNamespace(event_type="interaction.complete")], denied]

    with pytest.raises(PermissionError, match="forbidden"):
        agent.research("question")
    assert interactions.get.call_count == 2


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_resumed_completion_propagates_terminal_status(dropped_stream, status):
    agent, interactions, _ = dropped_stream
    interactions.get.side_effect = [
        [SimpleNamespace(event_type="interaction.complete")],
        SimpleNamespace(id="i1", status=status),
    ]

    with pytest.raises(RuntimeError, match=status):
        agent.research("question")
    assert interactions.get.call_count == 2


def test_resumed_completion_polls_stale_status_even_if_close_fails(dropped_stream):
    agent, interactions, clock = dropped_stream
    agent.poll_interval = 1

    class Stream:
        def __iter__(self):
            yield SimpleNamespace(event_type="interaction.complete")

        def close(self):
            raise OSError("close failed")

    interactions.get.side_effect = [
        Stream(),
        SimpleNamespace(id="i1", status="in_progress"),
        SimpleNamespace(id="i1", status="completed", outputs=[SimpleNamespace(text="full report")]),
    ]

    result = agent.research("question")

    assert result.report == "full report"
    assert clock.now == 3


@pytest.mark.parametrize("delay", [0, 2])
def test_poll_errors_only_become_timeouts_at_the_deadline(dropped_stream, delay):
    agent, interactions, clock = dropped_stream

    def get(id, *, stream=False, **kwargs):
        if stream:
            return []
        clock.sleep(delay)
        raise ConnectionError("failed GET")

    interactions.get.side_effect = get
    expected, message = (TimeoutError, "8s") if delay else (ConnectionError, "failed GET")
    with pytest.raises(expected, match=message):
        agent.research("question")


@pytest.mark.parametrize("vertex", [False, True])
def test_gemini_does_not_retry_a_stalled_recovery_get(dropped_stream, monkeypatch, vertex):
    genai = pytest.importorskip("google.genai")
    pytest.importorskip("google.genai._interactions")
    import httpx

    agent, interactions, clock = dropped_stream
    requests = []

    def stalled(request):
        requests.append(request)
        clock.sleep(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("no response headers", request=request)

    options = {"client_args": {"transport": httpx.MockTransport(stalled)}}
    if vertex:
        from google.oauth2.credentials import Credentials
        config = dict(vertexai=True, project="test-project", location="us-central1",
                      credentials=Credentials(token="test-token"))
    else:
        config = dict(api_key="test-key")
    with genai.Client(**config, http_options=options) as client:
        monkeypatch.setattr(type(client.interactions), "create", staticmethod(interactions.create))
        agent._gemini_client = client
        with pytest.raises(TimeoutError, match="8s"):
            agent.research("question")

    assert len(requests) == 1
    if vertex:
        assert requests[0].url.path.endswith("/projects/test-project/locations/us-central1/interactions/i1")
    assert clock.now == 8


@pytest.mark.parametrize("retry_after, delay, failures", [
    (None, 1, 5),
    (None, 1, 1), ("invalid", 1, 1), ("Wed, 21 Oct 9999999999 07:28:00 GMT", 1, 1),
    ("5", 5, 1), ("30", None, 1),
])
def test_gemini_retries_a_temporary_poll_error_with_the_remaining_time(
    dropped_stream, monkeypatch, retry_after, delay, failures
):
    genai = pytest.importorskip("google.genai")
    pytest.importorskip("google.genai._interactions")
    import httpx
    from google.oauth2.credentials import Credentials

    agent, interactions, clock = dropped_stream
    agent.max_wait_time = 20
    agent.poll_interval = 1
    timeouts = []

    def reply(request):
        if request.url.params.get("stream") == "true":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="data: [DONE]\n\n")
        timeouts.append(request.extensions["timeout"]["read"])
        if len(timeouts) % 2:
            headers = {"Retry-After": retry_after} if retry_after else {}
            return httpx.Response(503, headers=headers, json={"error": {"message": "temporary"}})
        status = "completed" if len(timeouts) == failures * 2 else "in_progress"
        return httpx.Response(200, json={"id": "i1", "status": status})

    options = {"client_args": {"transport": httpx.MockTransport(reply)}}
    with genai.Client(vertexai=True, project="test-project", location="us-central1",
                      credentials=Credentials(token="test-token"), http_options=options) as client:
        monkeypatch.setattr(type(client.interactions), "create", staticmethod(interactions.create))
        agent._gemini_client = client
        if delay is None:
            with pytest.raises(TimeoutError):
                agent.research("question")
            assert timeouts == [14]
            assert clock.now == 20
        elif failures == 5:
            assert agent.research("question").interaction_id == "i1"
            assert timeouts == list(range(14, 4, -1))
        else:
            assert agent.research("question").interaction_id == "i1"
            assert timeouts == [14, 14 - delay]
            assert clock.now == 6 + delay


@pytest.mark.parametrize("module", ["google.genai._interactions.resources", "google.genai._gaos.google_genai"])
def test_unknown_sdk_layout_uses_the_original_resource(dropped_stream, module):
    agent, _, _ = dropped_stream

    class Interactions:
        __module__ = module

        def create(self, **kwargs):
            return iter([SimpleNamespace(event_type="interaction.complete")])

    agent._gemini_client.interactions = Interactions()
    assert agent.research("question").report == ""


def test_initial_eof_resumes_instead_of_returning_partial_text(dropped_stream):
    agent, interactions, _ = dropped_stream

    def initial(**kwargs):
        try:
            yield from original(**kwargs)
        except ConnectionError:
            return

    original = interactions.create
    interactions.create = initial
    interactions.get.side_effect = [
        [SimpleNamespace(event_type="interaction.complete")],
        SimpleNamespace(id="i1", status="completed", outputs=[SimpleNamespace(text="full report")]),
    ]

    assert agent.research("question").report == "full report"
    assert interactions.get.call_args_list[0].kwargs["last_event_id"] == "e1"


def test_initial_completion_polling_stays_within_the_deadline(dropped_stream):
    agent, interactions, clock = dropped_stream
    agent.max_wait_time = 2
    interactions.create = Mock(return_value=iter([
        SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i1")),
        SimpleNamespace(event_type="interaction.complete"),
    ]))
    interactions.get.return_value = SimpleNamespace(status="in_progress")

    with pytest.raises(TimeoutError, match="2s.*i1"):
        agent.research("question")

    assert clock.now == 2
    assert [call.kwargs["timeout"] for call in interactions.get.call_args_list] == [2, 1]


def test_initial_create_does_not_retry_an_ambiguous_service_failure(dropped_stream, monkeypatch):
    agent, interactions, _ = dropped_stream
    error = RuntimeError("service unavailable")
    error.status_code = 503
    interactions.create = Mock(side_effect=error)
    monkeypatch.setattr(agent, "_gemini_stream_interactions", lambda: (interactions, 2, None))

    with pytest.raises(RuntimeError, match="service unavailable"):
        agent.research("question")

    interactions.create.assert_called_once()


def test_initial_completion_rechecks_a_stale_status_before_deadline(dropped_stream):
    agent, interactions, clock = dropped_stream
    agent.max_wait_time = 5
    interactions.create = Mock(return_value=iter([
        SimpleNamespace(event_type="interaction.start", interaction=SimpleNamespace(id="i1")),
        SimpleNamespace(event_type="interaction.complete"),
    ]))
    interactions.get.side_effect = [
        SimpleNamespace(id="i1", status="in_progress"),
        SimpleNamespace(id="i1", status="completed", outputs=[SimpleNamespace(text="full report")]),
    ]

    assert agent.research("question").report == "full report"
    assert clock.now == 1
    assert [call.kwargs["timeout"] for call in interactions.get.call_args_list] == [5, 4]
