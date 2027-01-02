#!/usr/bin/env python3
"""Request-idempotency for the operator control-frame path (Issue #5193).

The client->Gateway ``message`` control frame used to carry no request id and
the server did no request dedup, forcing at-most-once (lose an in-flight
request on a drop) or duplicate-the-turn (resend double-runs). These tests pin
the exactly-once contract:

- Server: a ``message`` frame with a ``request_id`` runs the turn once; a
  resend of the same id is deduped (acked ``duplicate``, not re-run).
- Server: an id-less frame keeps the legacy fire-and-forget behaviour (no
  dedup) — back-compat.
- Server: a request whose turn never ran (agent unavailable) releases the
  reservation so a later retry is not deduped away.
- Client: ``send`` attaches a stable ``request_id`` and, when ``queue=True``,
  queues while disconnected and flushes on reconnect with the SAME id.
- Protocol: ``MessageParams`` decodes the optional ``request_id`` field.
"""

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

from praisonaiagents.gateway.protocols import InMemoryIdempotencyStore, MessageParams, OperatorScope
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture(autouse=True)
def _isolated_gateway_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)


# ---------------------------------------------------------------------------
# Protocol: optional request_id on the message frame
# ---------------------------------------------------------------------------

def test_message_params_decodes_request_id():
    m = MessageParams.from_frame(
        {"type": "message", "content": "hi", "request_id": "r-1"}
    )
    assert m.request_id == "r-1"


def test_message_params_request_id_optional():
    m = MessageParams.from_frame({"type": "message", "content": "hi"})
    assert m.request_id is None


# ---------------------------------------------------------------------------
# Server: exactly-once dedup on the message dispatch
# ---------------------------------------------------------------------------

def _make_gateway_with_session():
    gw = WebSocketGateway()
    calls = []

    async def _fake_process(session, message):
        calls.append(message.content)
        return "Started processing."

    gw._process_agent_message = _fake_process  # type: ignore[assignment]

    sent = []

    async def _fake_send(client_id, payload):
        sent.append(payload)

    gw._send_to_client = _fake_send  # type: ignore[assignment]

    session = gw.create_session("agent-1", client_id="client-1")
    gw._client_sessions["client-1"] = session.session_id
    # Register an agent so the turn is not short-circuited as unavailable.
    gw._agents[session.agent_id] = object()
    return gw, session, calls, sent


def test_duplicate_request_id_is_deduped():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        frame = {"type": "message", "content": "run once", "request_id": "rid-1"}

        await gw._handle_client_message("client-1", dict(frame))
        await gw._handle_client_message("client-1", dict(frame))

        # The turn ran exactly once despite two identical frames.
        assert calls == ["run once"]
        # The second frame was acked as a duplicate.
        statuses = [p.get("status") for p in sent if p.get("type") == "response"]
        assert "accepted" in statuses
        assert "duplicate" in statuses

    asyncio.run(go())


def test_missing_request_id_keeps_legacy_no_dedup():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        frame = {"type": "message", "content": "run"}

        await gw._handle_client_message("client-1", dict(frame))
        await gw._handle_client_message("client-1", dict(frame))

        # No id -> no dedup -> the turn runs each time (back-compat).
        assert calls == ["run", "run"]

    asyncio.run(go())


def test_distinct_request_ids_both_run():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "a", "request_id": "r-a"}
        )
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "b", "request_id": "r-b"}
        )
        assert calls == ["a", "b"]

    asyncio.run(go())


def test_unavailable_agent_releases_reservation_for_retry():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        # Drop the agent so the turn cannot run.
        gw._agents.pop(session.agent_id, None)

        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "x", "request_id": "rid-2"}
        )
        # Turn never ran; the reservation was released, so a retry (once the
        # agent is back) is NOT deduped away.
        gw._agents[session.agent_id] = object()
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "x", "request_id": "rid-2"}
        )
        assert calls == ["x"]

    asyncio.run(go())


def test_failed_turn_releases_reservation_for_retry():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()

        # First delivery: _process_agent_message raises before the turn is
        # committed (e.g. a socket failure during a preliminary status send).
        async def _boom(session, message):
            calls.append(message.content)
            raise RuntimeError("preliminary send failed")

        gw._process_agent_message = _boom  # type: ignore[assignment]

        raised = False
        try:
            await gw._handle_client_message(
                "client-1", {"type": "message", "content": "x", "request_id": "rid-3"}
            )
        except RuntimeError:
            raised = True
        assert raised

        # The reservation was released, so a legitimate retry of the SAME id is
        # not deduped away as a phantom duplicate — the turn gets a real chance.
        async def _ok(session, message):
            calls.append(message.content)
            return "Started processing."

        gw._process_agent_message = _ok  # type: ignore[assignment]
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "x", "request_id": "rid-3"}
        )
        assert calls == ["x", "x"]

    asyncio.run(go())


# ---------------------------------------------------------------------------
# Server: resend replay and same-id/different-content conflict (Issue #7076)
# ---------------------------------------------------------------------------

def test_same_request_id_different_content_is_conflict():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "a", "request_id": "r-c"}
        )
        await gw._handle_client_message(
            "client-1", {"type": "message", "content": "b", "request_id": "r-c"}
        )
        assert calls == ["a"]
        conflict = sent[-1]
        assert conflict["status"] == "error"
        assert conflict["reason"] == "request-conflict"
        assert conflict["request_id"] == "r-c"

    asyncio.run(go())


def test_in_flight_resend_does_not_return_a_final():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        frame = {"type": "message", "content": "x", "request_id": "r-i"}
        await gw._handle_client_message("client-1", dict(frame))
        await gw._handle_client_message("client-1", dict(frame))
        assert sent[-1]["status"] == "duplicate"
        assert len(calls) == 1
        assert "replayed" not in sent[-1]

    asyncio.run(go())


def test_resend_after_final_replays_only_retained_results_to_readers():
    async def go():
        gw = WebSocketGateway()
        sent = []
        final_ready = asyncio.Event()

        def _capture_offer(client_id, payload):
            sent.append((client_id, payload))
            if payload.get("status") == "final":
                final_ready.set()
            return True

        async def _fake_drive(session, agent, content, controller, timeout):
            return f"answer to {content}"

        gw._offer_or_coro = _capture_offer
        gw._drive_turn = _fake_drive
        session = gw.create_session("agent-1", client_id="client-1")
        gw._client_sessions["client-1"] = session.session_id
        gw._agents[session.agent_id] = object()

        frame = {"type": "message", "content": "q", "request_id": "r-f"}
        await gw._handle_client_message("client-1", dict(frame))
        await asyncio.wait_for(final_ready.wait(), timeout=1)
        original = sent[-1][1]
        assert original["status"] == "final"
        assert original["request_id"] == "r-f"
        assert original["content"] == "answer to q"

        cursor = session._event_cursor
        await gw._handle_client_message("client-1", dict(frame))
        replay = sent[-1][1]
        assert replay["status"] == "final"
        assert replay["replayed"] is True
        assert replay["content"] == "answer to q"
        assert replay["request_id"] == "r-f"
        assert session._event_cursor == cursor

        gw._client_sessions["write-only"] = session.session_id
        gw._client_scopes["write-only"] = {OperatorScope.WRITE.value}
        await gw._handle_client_message("write-only", dict(frame))
        assert sent[-1][0] == "write-only"
        assert sent[-1][1]["status"] == "duplicate"
        assert "content" not in sent[-1][1]

        session._events.clear()
        await gw._handle_client_message("client-1", dict(frame))
        assert sent[-1][1]["status"] == "duplicate"
        assert "content" not in sent[-1][1]

    asyncio.run(go())


def test_write_only_sender_detects_conflict_without_reading_replayed_response():
    async def go():
        gw, session, calls, sent = _make_gateway_with_session()
        gw.create_session(session.agent_id, session_id=session.session_id, visibility="shared")
        for name in ("write-only", "another-writer"):
            gw.attach(session.session_id, name, "member")
            gw._client_scopes[name] = {OperatorScope.WRITE.value}
            gw._client_principals[name] = f"token:{name}"

        frame = {"type": "message", "content": "original", "request_id": "write-rid"}
        await gw._handle_client_message("write-only", dict(frame))
        await gw._handle_client_message("write-only", dict(frame))
        assert sent[-1]["status"] == "duplicate"
        assert "content" not in sent[-1]

        changed = {**frame, "content": "replacement"}
        await gw._handle_client_message("write-only", changed)
        assert sent[-1]["reason"] == "request-conflict"
        assert "content" not in sent[-1]

        await gw._handle_client_message("another-writer", changed)
        assert sent[-1]["status"] == "duplicate"
        assert "content" not in sent[-1]
        assert calls == ["original"]

    asyncio.run(go())


def test_evicted_reservation_cannot_assign_its_final_to_a_new_receipt():
    async def go():
        gw = WebSocketGateway()
        gw._hook_idem = InMemoryIdempotencyStore(max_entries=1)
        first_started = asyncio.Event()
        release_first = asyncio.Event()
        new_started = asyncio.Event()
        release_new = asyncio.Event()
        sent = []

        def capture_offer(client_id, payload):
            sent.append(payload)
            return True

        async def drive(session, agent, content, controller, timeout):
            if content == "first":
                first_started.set()
                await release_first.wait()
            elif content == "new":
                new_started.set()
                await release_new.wait()
            return content

        gw._offer_or_coro = capture_offer
        gw._drive_turn = drive
        session = gw.create_session("agent-1", client_id="client-1")
        gw._client_sessions["client-1"] = session.session_id
        gw._agents[session.agent_id] = object()

        async def send(content, request_id):
            await gw._handle_client_message(
                "client-1", {"type": "message", "content": content, "request_id": request_id}
            )

        await send("first", "reused")
        await asyncio.wait_for(first_started.wait(), timeout=1)
        try:
            await send("intermediate", "other")
            await send("new", "reused")
            release_first.set()
            await asyncio.wait_for(new_started.wait(), timeout=1)

            await send("new", "reused")
            assert sent[-1]["status"] == "duplicate"
            assert "content" not in sent[-1]
        finally:
            release_first.set()
            release_new.set()

    asyncio.run(go())


# ---------------------------------------------------------------------------
# Client: safe queue-and-flush with a stable request_id
# ---------------------------------------------------------------------------

def _make_client():
    from praisonai_bot.gateway.client import GatewayClient

    client = GatewayClient(url="ws://x", agent_id="a")
    return client


def test_send_queues_while_disconnected():
    async def go():
        client = _make_client()
        # Not connected: a queued send is stored, not raised.
        rid = await client.send("hello", queue=True)
        assert rid is not None
        assert len(client._pending_outbox) == 1
        frame = client._pending_outbox[0]
        assert frame["type"] == "message"
        assert frame["content"] == "hello"
        assert frame["request_id"] == rid

    asyncio.run(go())


def test_send_raises_when_not_queued():
    async def go():
        client = _make_client()
        raised = False
        try:
            await client.send("hello")
        except ConnectionError:
            raised = True
        assert raised
        assert client._pending_outbox == []

    asyncio.run(go())


def test_flush_outbox_resends_same_request_id():
    async def go():
        client = _make_client()
        sent = []

        async def _fake_send_frame(frame):
            sent.append(frame)

        client._send_frame = _fake_send_frame  # type: ignore[assignment]

        rid = await client.send("queued", queue=True)
        await client._flush_outbox()

        assert len(sent) == 1
        assert sent[0]["request_id"] == rid
        assert sent[0]["content"] == "queued"
        # Outbox is drained after a successful flush.
        assert client._pending_outbox == []

    asyncio.run(go())


def test_flush_requeues_on_failure():
    async def go():
        client = _make_client()

        async def _boom(frame):
            raise RuntimeError("socket died")

        client._send_frame = _boom  # type: ignore[assignment]

        await client.send("q1", queue=True)
        await client._flush_outbox()
        # The frame that failed to send is retained for the next reconnect.
        assert len(client._pending_outbox) == 1

    asyncio.run(go())


def test_stable_request_id_is_preserved_across_queue():
    async def go():
        client = _make_client()
        rid = await client.send("m", request_id="fixed-id", queue=True)
        assert rid == "fixed-id"
        assert client._pending_outbox[0]["request_id"] == "fixed-id"

    asyncio.run(go())


@pytest.mark.parametrize("bad_id", [7, "x" * 10_000], ids=["not-a-string", "too-long"])
def test_bad_request_id_is_refused_without_counting_as_unauthorized(bad_id):
    """The client may send; a bad id must not add up to the flood close."""
    async def go():
        gw, _session, calls, sent = _make_gateway_with_session()
        frame = {"type": "message", "content": "hi", "request_id": bad_id}
        assert await gw._handle_client_message("client-1", frame) is False
        assert sent[-1]["code"] == "invalid_request_id"
        assert calls == []

    asyncio.run(go())
