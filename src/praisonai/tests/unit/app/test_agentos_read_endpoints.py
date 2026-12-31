"""AgentOS can be inspected over HTTP.

It could list agents and take a chat turn, and nothing else: a session could not
be replayed, a run inspected, or a pending approval seen -- even though the
protocols to expose all three already existed.
"""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from praisonai.app.agentos import AgentOS  # noqa: E402


def _client(**attrs):
    os_ = AgentOS(agents=[], name="demo")
    for key, value in attrs.items():
        setattr(os_, key, value)
    return TestClient(os_.get_app())


class FakeRun:
    def __init__(self, run_id, status="done"):
        self.run_id = run_id
        self.status = status
        self.agent = "researcher"


class FakeLedger:
    def __init__(self, runs):
        self._runs = runs

    def list_all(self, limit=200):
        return self._runs[:limit]

    def get(self, run_id):
        return next((r for r in self._runs if r.run_id == run_id), None)


class FakeSessionStore:
    def __init__(self, history):
        self._history = history

    def recent(self, limit=10):
        return [{"session_id": "s1", "messages": len(self._history)}][:limit]

    def session_exists(self, session_id):
        return session_id == "s1"

    def get_chat_history(self, session_id, max_messages=None):
        return self._history


class TestMissingStoresFailLoudly:
    """503 rather than [] -- an empty list is indistinguishable from 'none yet'."""

    @pytest.mark.parametrize("path", ["/api/runs", "/api/sessions"])
    def test_absent_store_returns_503_naming_what_to_configure(self, path):
        response = _client().get(path)
        assert response.status_code == 503
        assert "configured" in response.json()["detail"]

    def test_control_pre_existing_routes_are_unchanged(self):
        client = _client()
        assert client.get("/health").status_code == 200
        assert client.get("/api/agents").status_code == 200


class TestRuns:
    def test_runs_are_listed_when_a_ledger_is_attached(self):
        client = _client(run_ledger=FakeLedger([FakeRun("r1"), FakeRun("r2")]))
        body = client.get("/api/runs").json()
        assert body["count"] == 2
        assert {r["run_id"] for r in body["runs"]} == {"r1", "r2"}

    def test_a_single_run_can_be_fetched(self):
        client = _client(run_ledger=FakeLedger([FakeRun("r1")]))
        assert client.get("/api/runs/r1").json()["run_id"] == "r1"

    def test_an_unknown_run_is_404_not_an_empty_object(self):
        client = _client(run_ledger=FakeLedger([FakeRun("r1")]))
        assert client.get("/api/runs/nope").status_code == 404

    def test_limit_is_honoured(self):
        client = _client(run_ledger=FakeLedger([FakeRun(f"r{i}") for i in range(5)]))
        assert client.get("/api/runs?limit=2").json()["count"] == 2


class TestSessions:
    def test_a_session_can_be_replayed(self):
        history = [{"role": "user", "content": "hi"}]
        client = _client(session_store=FakeSessionStore(history))
        body = client.get("/api/sessions/s1").json()
        assert body["session_id"] == "s1"
        assert body["messages"] == history

    def test_an_unknown_session_is_404(self):
        client = _client(session_store=FakeSessionStore([]))
        assert client.get("/api/sessions/nope").status_code == 404

    def test_sessions_are_listed(self):
        client = _client(session_store=FakeSessionStore([{"role": "user", "content": "hi"}]))
        assert client.get("/api/sessions").json()["count"] == 1

    def test_store_without_session_exists_treats_empty_history_as_404(self):
        # A store that cannot answer session_exists must not report an unknown
        # id as a healthy 200 with an empty transcript.
        client = _client(session_store=HistoryOnlyStore({"s1": [{"role": "user", "content": "hi"}]}))
        assert client.get("/api/sessions/s1").status_code == 200
        assert client.get("/api/sessions/nope").status_code == 404


class TestBoundedLimits:
    """Client-controlled limits are bounded -- a negative value must not remove
    the SQL LIMIT (SQLite treats LIMIT -1 as unlimited)."""

    @pytest.mark.parametrize(
        "path", ["/api/runs?limit=-1", "/api/runs?limit=0", "/api/runs?limit=99999"]
    )
    def test_out_of_range_run_limit_is_rejected(self, path):
        client = _client(run_ledger=FakeLedger([FakeRun("r1")]))
        assert client.get(path).status_code == 422

    def test_out_of_range_session_limit_is_rejected(self):
        client = _client(session_store=FakeSessionStore([]))
        assert client.get("/api/sessions?limit=-1").status_code == 422


class TestApprovals:
    def test_configured_requirements_are_listed(self):
        from praisonaiagents.approval import get_approval_registry

        registry = get_approval_registry()
        registry.add_requirement("delete_file", risk_level="high")
        try:
            body = _client().get("/api/approvals").json()
            tools = {r["tool"]: r["risk_level"] for r in body["requirements"]}
            assert tools.get("delete_file") == "high"
        finally:
            registry.remove_requirement("delete_file")


class HistoryOnlyStore:
    """A session store that exposes only get_chat_history (no session_exists)."""

    def __init__(self, histories):
        self._histories = histories

    def get_chat_history(self, session_id, max_messages=None):
        return self._histories.get(session_id, [])


class FakeAgent:
    """Lightweight chat agent (no session-isolation surface) for WS/chat tests."""

    def __init__(self, name="assistant"):
        self.name = name

    def chat(self, message):
        return f"echo:{message}"


class FakeTeam:
    def __init__(self, name="team1"):
        self.name = name

    def run(self, message):
        return f"team:{message}"


class FakeFlow:
    def __init__(self, name="flow1"):
        self.name = name

    async def astart(self, message):
        return f"flow:{message}"


class TestTeamsAndFlows:
    """The constructor accepts teams/flows and `/` reports their counts, so a
    POST to invoke them must exist (and 404 on an unknown name)."""

    def test_team_run_returns_result(self):
        client = _client(teams=[FakeTeam("team1")])
        body = client.post("/api/teams/team1/run", json={"message": "hi"}).json()
        assert body["result"] == "team:hi"

    def test_unknown_team_is_404(self):
        client = _client(teams=[FakeTeam("team1")])
        assert client.post("/api/teams/nope/run", json={"message": "hi"}).status_code == 404

    def test_flow_run_uses_async_entry_point(self):
        client = _client(flows=[FakeFlow("flow1")])
        body = client.post("/api/flows/flow1/run", json={"message": "go"}).json()
        assert body["result"] == "flow:go"

    def test_unknown_flow_is_404(self):
        client = _client(flows=[FakeFlow("flow1")])
        assert client.post("/api/flows/nope/run", json={"message": "x"}).status_code == 404


class TestWebSocketChat:
    def test_stream_echoes_response_then_done(self):
        client = _client(agents=[FakeAgent("assistant")])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"response": "echo:hi"}
            assert ws.receive_json() == {"done": True}

    def test_unknown_agent_is_reported(self):
        client = _client(agents=[FakeAgent("assistant")])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi", "agent_name": "ghost"})
            assert "not found" in ws.receive_json()["error"]

    def test_configured_key_rejects_unauthenticated_socket(self):
        # When a launch token is configured, the HTTP middleware never runs on
        # the WS handshake -- the socket must reject a tokenless client itself.
        from praisonaiagents import AgentOSConfig
        from starlette.websockets import WebSocketDisconnect

        os_ = AgentOS(agents=[FakeAgent("assistant")], config=AgentOSConfig(api_key="secret"))
        client = TestClient(os_.get_app())
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/api/chat/stream") as ws:
                ws.receive_json()

    def test_configured_key_accepts_authenticated_socket(self):
        from praisonaiagents import AgentOSConfig

        os_ = AgentOS(agents=[FakeAgent("assistant")], config=AgentOSConfig(api_key="secret"))
        client = TestClient(os_.get_app())
        with client.websocket_connect("/api/chat/stream?api_key=secret") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"response": "echo:hi"}


class StreamingAgent(FakeAgent):
    guardrail = None

    def iter_stream(self, message):
        yield "he"
        yield "llo"


class TestWebSocketStreaming:
    def test_iter_stream_agent_sends_deltas_then_done(self):
        client = _client(agents=[StreamingAgent("assistant")])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"delta": "he"}
            assert ws.receive_json() == {"delta": "llo"}
            assert ws.receive_json() == {"done": True}

    def test_guardrailed_agent_is_not_streamed(self):
        # Streaming yields chunks before an output guardrail can validate them,
        # so a guardrailed agent must keep the validated single-frame path.
        agent = StreamingAgent("assistant")
        agent.guardrail = lambda output: (True, output)
        client = _client(agents=[agent])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"response": "echo:hi"}
            assert ws.receive_json() == {"done": True}

    def test_stream_error_is_reported(self):
        class Broken(StreamingAgent):
            def iter_stream(self, message):
                yield "partial"
                raise RuntimeError("boom")

        client = _client(agents=[Broken("assistant")])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"delta": "partial"}
            assert ws.receive_json()["error"].startswith("The chat turn failed (error id ")

    def test_client_disconnect_closes_the_stream(self):
        # The worker must stop pulling from the agent once the client is gone,
        # rather than running the whole model/tool turn for nobody.
        import threading
        closed = threading.Event()

        class Endless(StreamingAgent):
            def iter_stream(self, message):
                try:
                    while True:
                        yield "x"
                finally:
                    closed.set()

        client = _client(agents=[Endless("assistant")])
        with client.websocket_connect("/api/chat/stream") as ws:
            ws.send_json({"message": "hi"})
            assert ws.receive_json() == {"delta": "x"}
        assert closed.wait(5)


def _sse_frames(response):
    import json

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    return [
        json.loads(line[len("data: "):])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


class TestHttpSseStreaming:
    """POST /chat/stream is the SSE twin of the WebSocket route: same frames."""

    def test_iter_stream_agent_sends_deltas_then_done(self):
        client = _client(agents=[StreamingAgent("assistant")])
        resp = client.post("/api/chat/stream", json={"message": "hi"})
        assert resp.status_code == 200
        assert _sse_frames(resp) == [{"delta": "he"}, {"delta": "llo"}, {"done": True}]

    def test_openapi_declares_event_stream(self):
        schema = _client().app.openapi()
        response = schema["paths"]["/api/chat/stream"]["post"]["responses"]["200"]
        assert set(response["content"]) == {"text/event-stream"}

    @pytest.mark.asyncio
    async def test_first_frame_is_sent_before_completion_and_disconnect_closes_worker(self):
        import asyncio
        import threading

        resume_worker = threading.Event()
        worker_closed = threading.Event()
        worker_continued = threading.Event()
        first_frame = asyncio.Event()
        frames = []

        class Paused(StreamingAgent):
            def iter_stream(self, message):
                try:
                    yield "first"
                    if resume_worker.wait(5):
                        yield "later"
                        worker_continued.set()
                finally:
                    worker_closed.set()

        app = AgentOS(agents=[Paused("assistant")]).get_app()
        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "method": "POST", "path": "/api/chat/stream", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
        }
        requests = asyncio.Queue()
        requests.put_nowait({"type": "http.request", "body": b'{"message":"hi"}'})

        async def receive():
            return await requests.get()

        async def send(message):
            if message["type"] == "http.response.body":
                frames.append(message["body"])
                first_frame.set()
                await asyncio.Future()  # the disconnected transport cannot drain

        try:
            request = asyncio.create_task(app(scope, receive, send))
            try:
                await asyncio.wait_for(first_frame.wait(), 2)
                assert frames == [b'data: {"delta": "first"}\n\n']
                assert not worker_closed.is_set()
                requests.put_nowait({"type": "http.disconnect"})
                await asyncio.wait_for(request, 2)
            finally:
                if not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
        finally:
            resume_worker.set()
        assert await asyncio.to_thread(worker_closed.wait, 2)
        assert not worker_continued.is_set()

    def test_guardrailed_agent_is_not_streamed(self):
        agent = StreamingAgent("assistant")
        agent.guardrail = lambda output: (True, output)
        client = _client(agents=[agent])
        resp = client.post("/api/chat/stream", json={"message": "hi"})
        assert _sse_frames(resp) == [{"response": "echo:hi"}, {"done": True}]

    def test_stream_error_is_reported(self):
        class Broken(StreamingAgent):
            def iter_stream(self, message):
                yield "partial"
                raise RuntimeError("boom")

        client = _client(agents=[Broken("assistant")])
        resp = client.post("/api/chat/stream", json={"message": "hi"})
        partial, failure = _sse_frames(resp)
        assert partial == {"delta": "partial"}
        assert failure["error"].startswith("The chat turn failed (error id ")

    def test_unknown_agent_is_404(self):
        client = _client(agents=[StreamingAgent("assistant")])
        resp = client.post("/api/chat/stream", json={"message": "hi", "agent_name": "ghost"})
        assert resp.status_code == 404

    def test_configured_key_is_enforced(self):
        from praisonaiagents import AgentOSConfig

        os_ = AgentOS(agents=[StreamingAgent("assistant")], config=AgentOSConfig(api_key="secret"))
        client = TestClient(os_.get_app())
        assert client.post("/api/chat/stream", json={"message": "hi"}).status_code == 401
        resp = client.post(
            "/api/chat/stream",
            json={"message": "hi"},
            headers={"Authorization": "Bearer secret"},
        )
        assert _sse_frames(resp)[-1] == {"done": True}
