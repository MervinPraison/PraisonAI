"""Regression coverage for the session-projection reducer (Issue #5324).

The reducer is the missing SDK primitive that turns a raw gateway event stream
into a correct, resumable view. These tests pin the behaviours that every
client would otherwise re-implement: snapshot+event folding, identity
de-duplication of a final message that arrives both as a stream and as a
persisted row, optimistic echo reconciliation, transport-gap detection, and
bounded run retention.
"""

from praisonaiagents.gateway import (
    EventType,
    GatewayEvent,
    GatewayMessage,
    RunView,
    SessionProjection,
    SessionProjectionState,
)
from praisonaiagents.gateway.session_projection import (
    SessionProjection as ModuleProjection,
)


def _msg(message_id, content="hi", request_id=None, sender="agent"):
    metadata = {"request_id": request_id} if request_id else {}
    return GatewayMessage(
        content=content,
        sender_id=sender,
        session_id="s1",
        message_id=message_id,
        metadata=metadata,
    )


def _message_event(message, request_id=None):
    data = {"message": message.to_dict()}
    if request_id:
        data["request_id"] = request_id
    return GatewayEvent(type=EventType.MESSAGE, data=data)


def test_lazy_exports_resolve_to_module():
    """Gateway lazy exports resolve to the concrete reducer classes."""
    assert SessionProjection is ModuleProjection


def test_empty_state_defaults():
    proj = SessionProjection()
    state = proj.state
    assert isinstance(state, SessionProjectionState)
    assert state.entries == ()
    assert state.runs == {}
    assert state.has_transport_gap is False


def test_apply_snapshot_seeds_entries():
    proj = SessionProjection()
    state = proj.apply_snapshot(
        {"messages": [_msg("m1").to_dict(), _msg("m2").to_dict()], "cursor": 5}
    )
    ids = [m.message_id for m in state.entries]
    assert ids == ["m1", "m2"]


def test_message_event_appends_once():
    proj = SessionProjection()
    proj.apply(_message_event(_msg("m1")))
    state = proj.apply(_message_event(_msg("m2")))
    assert [m.message_id for m in state.entries] == ["m1", "m2"]


def test_identity_dedup_final_message_renders_once():
    """A final message seen twice (stream_end + persisted row) renders once."""
    proj = SessionProjection()
    # Stream the final answer.
    proj.apply(
        GatewayEvent(type="delta_text", data={"run_id": "r1", "delta": "Hello"})
    )
    proj.apply(
        GatewayEvent(
            type=EventType.STREAM_END,
            data={"run_id": "r1", "message_id": "final-1"},
        )
    )
    # The same answer arrives as a durable transcript row, twice.
    final = _msg("final-1", content="Hello")
    proj.apply(_message_event(final))
    state = proj.apply(_message_event(final))
    assert [m.message_id for m in state.entries] == ["final-1"]
    assert state.runs["r1"].done is True
    assert state.runs["r1"].final_message_id == "final-1"


def test_optimistic_echo_reconciled_by_request_id():
    """A local echo is replaced (not duplicated) by its durable counterpart."""
    proj = SessionProjection()
    echo = _msg("local-echo", content="draft", request_id="req-42", sender="user")
    proj.apply(_message_event(echo, request_id="req-42"))
    durable = _msg("server-id", content="draft", request_id="req-42", sender="user")
    state = proj.apply(_message_event(durable, request_id="req-42"))
    assert len(state.entries) == 1
    assert state.entries[0].message_id == "server-id"


def test_transport_gap_flag_on_sequence_hole():
    proj = SessionProjection()
    proj.apply(GatewayEvent(type=EventType.MESSAGE, data={}, sequence=1))
    assert proj.state.has_transport_gap is False
    proj.apply(GatewayEvent(type=EventType.MESSAGE, data={}, sequence=5))
    assert proj.state.has_transport_gap is True


def test_snapshot_clears_gap_and_converges():
    proj = SessionProjection()
    proj.apply(GatewayEvent(type=EventType.MESSAGE, data={}, sequence=1))
    proj.apply(GatewayEvent(type=EventType.MESSAGE, data={}, sequence=9))
    assert proj.state.has_transport_gap is True
    # A resync delivers a fresh snapshot; the view converges without dupes.
    state = proj.apply_snapshot({"messages": [_msg("m1").to_dict()], "cursor": 9})
    assert state.has_transport_gap is False
    assert [m.message_id for m in state.entries] == ["m1"]


def test_delta_accumulates_per_run():
    proj = SessionProjection()
    proj.apply(GatewayEvent(type="delta_text", data={"run_id": "r1", "delta": "Hel"}))
    proj.apply(GatewayEvent(type="delta_text", data={"run_id": "r1", "delta": "lo"}))
    run = proj.state.runs["r1"]
    assert isinstance(run, RunView)
    assert run.text == "Hello"
    assert run.done is False


def test_bounded_retention_evicts_finished_runs():
    proj = SessionProjection(max_tracked_runs=2)
    for i in range(5):
        rid = f"r{i}"
        proj.apply(GatewayEvent(type="delta_text", data={"run_id": rid, "delta": "x"}))
        proj.apply(GatewayEvent(type=EventType.STREAM_END, data={"run_id": rid}))
    assert len(proj.state.runs) <= 2


def test_active_stream_never_evicted():
    proj = SessionProjection(max_tracked_runs=1)
    # Active (unfinished) run.
    proj.apply(GatewayEvent(type="delta_text", data={"run_id": "active", "delta": "x"}))
    # Many finished runs pushing past the cap.
    for i in range(4):
        rid = f"done{i}"
        proj.apply(GatewayEvent(type="delta_text", data={"run_id": rid, "delta": "y"}))
        proj.apply(GatewayEvent(type=EventType.STREAM_END, data={"run_id": rid}))
    assert "active" in proj.state.runs
    assert proj.state.runs["active"].done is False


def test_apply_returns_immutable_state():
    proj = SessionProjection()
    s1 = proj.apply(_message_event(_msg("m1")))
    entries_before = s1.entries
    proj.apply(_message_event(_msg("m2")))
    # The previously-returned snapshot is not mutated in place.
    assert entries_before == s1.entries
    assert len(entries_before) == 1


def test_invalid_max_tracked_runs_rejected():
    import pytest

    with pytest.raises(ValueError):
        SessionProjection(max_tracked_runs=0)


def test_live_to_replay_compares_cursors_not_replay_sequence():
    projection = SessionProjection()
    projection.apply(GatewayEvent(type=EventType.MESSAGE, data={"seq": 7, "cursor": 7}))
    replay = GatewayEvent(type=EventType.MESSAGE, sequence=101, data={"cursor": 8})
    assert not projection.apply(replay).has_transport_gap

    projection.apply(GatewayEvent(type=EventType.MESSAGE, data={"seq": 9, "cursor": 9}))
    projection.apply_snapshot({"messages": []})
    later = GatewayEvent(type=EventType.MESSAGE, sequence=102, data={"cursor": 20})
    assert not projection.apply(later).has_transport_gap


def test_projection_accepts_an_event_without_data():
    projection = SessionProjection()
    assert not projection.apply(GatewayEvent(type="health", data=None)).has_transport_gap


def test_live_message_bridges_two_replay_sequences():
    projection = SessionProjection()
    projection.apply(GatewayEvent(type="message", sequence=11, data={"cursor": 1}))
    projection.apply(GatewayEvent(type="message", data={"seq": 2, "cursor": 2}))
    next_event = GatewayEvent(type="message", sequence=13, data={"cursor": 3})
    assert not projection.apply(next_event).has_transport_gap


def test_stale_replay_cannot_hide_a_missing_live_message():
    projection = SessionProjection()
    first = GatewayEvent(type="message", sequence=11, data={"cursor": 1})
    projection.apply(first)
    projection.apply(GatewayEvent(type="message", data={"seq": 2, "cursor": 2}))
    projection.apply(first)
    next_event = GatewayEvent(type="message", sequence=12, data={"cursor": 4})
    assert projection.apply(next_event).has_transport_gap


def test_snapshot_cursor_reports_a_missing_first_live_frame():
    projection = SessionProjection()
    projection.apply_snapshot({"messages": [], "cursor": 4})

    live = GatewayEvent(type=EventType.MESSAGE, data={"seq": 7, "cursor": 7})
    assert projection.apply(live).has_transport_gap
    replay = GatewayEvent(type=EventType.MESSAGE, sequence=8, data={"cursor": 8})
    assert projection.apply(replay).has_transport_gap


def test_snapshot_cursor_ignores_a_stale_first_live_frame():
    projection = SessionProjection()
    projection.apply_snapshot({"messages": [], "cursor": 10})

    live = GatewayEvent(type=EventType.MESSAGE, data={"seq": 8, "cursor": 8})
    assert not projection.apply(live).has_transport_gap
    replay = GatewayEvent(type=EventType.MESSAGE, sequence=11, data={"cursor": 11})
    assert not projection.apply(replay).has_transport_gap


def test_snapshot_cursor_is_independent_of_explicit_replay_sequence():
    projection = SessionProjection()
    projection.apply_snapshot({"messages": [], "sequence": 99, "cursor": 4})

    live = GatewayEvent(type=EventType.MESSAGE, data={"seq": 5, "cursor": 5})
    assert not projection.apply(live).has_transport_gap
    replay = GatewayEvent(type=EventType.MESSAGE, sequence=101, data={"cursor": 6})
    assert not projection.apply(replay).has_transport_gap


def test_snapshot_prefers_the_native_cursor_when_both_are_present():
    projection = SessionProjection()
    projection.apply_snapshot({"messages": [], "sequence": 99, "event_cursor": 4, "cursor": 20})

    live = GatewayEvent(type=EventType.MESSAGE, data={"seq": 7, "cursor": 7})
    assert projection.apply(live).has_transport_gap


# --- Native final response frames (Issue #8677) ---------------------------


def test_native_final_reaches_projected_entries():
    """Issue #8677 repro: a native final response with contiguous cursors."""
    projection = SessionProjection()
    frame = {
        "type": "response",
        "status": "final",
        "content": "answer",
        "session_id": "s",
        "request_id": "q",
        "cursor": 1,
        "seq": 1,
        "outcome": {"status": "ok"},
    }
    state = projection.apply(GatewayEvent(type="response", data=frame))
    assert not state.has_transport_gap
    assert [m.content for m in state.entries] == ["answer"]


def test_native_final_ignores_intermediate_acknowledgements():
    projection = SessionProjection()
    projection.apply(
        GatewayEvent(
            type="response",
            data={"type": "response", "status": "accepted", "cursor": 1, "seq": 1},
        )
    )
    projection.apply(
        GatewayEvent(
            type="response",
            data={"type": "response", "status": "duplicate", "cursor": 2, "seq": 2},
        )
    )
    state = projection.apply(
        GatewayEvent(
            type="response",
            data={
                "type": "response",
                "status": "final",
                "content": "answer",
                "session_id": "s",
                "cursor": 3,
                "seq": 3,
            },
        )
    )
    assert not state.has_transport_gap
    assert [m.content for m in state.entries] == ["answer"]


def test_native_final_replay_and_snapshot_stay_single_entry():
    """A live final response, its replay and the stored row render once."""
    projection = SessionProjection()
    frame = {
        "type": "response",
        "status": "final",
        "content": "answer",
        "sender_id": "a1",
        "session_id": "s",
        "request_id": "q",
        "message_id": "final-1",
        "cursor": 1,
        "seq": 11,
        "outcome": {"status": "ok"},
    }
    projection.apply(GatewayEvent(type="response", data=frame))
    replay = projection.apply(GatewayEvent(type="response", data=frame, sequence=12))
    assert not replay.has_transport_gap
    assert [m.message_id for m in replay.entries] == ["final-1"]

    snapshot = projection.apply_snapshot(
        {
            "messages": [
                {
                    "content": "answer",
                    "sender_id": "a1",
                    "session_id": "s",
                    "message_id": "final-1",
                    "metadata": {"request_id": "q"},
                }
            ],
            "event_cursor": 1,
            "sequence": 12,
        }
    )
    assert not snapshot.has_transport_gap
    assert [m.content for m in snapshot.entries] == ["answer"]
    assert [m.message_id for m in snapshot.entries] == ["final-1"]


def test_native_final_without_message_id_converges_on_snapshot():
    """Legacy final frames without message_id converge on the stored row."""
    projection = SessionProjection()
    projection.apply(
        GatewayEvent(
            type="response",
            data={
                "type": "response",
                "status": "final",
                "content": "answer",
                "session_id": "s",
                "request_id": "q",
                "cursor": 1,
                "seq": 1,
            },
        )
    )
    state = projection.apply_snapshot(
        {
            "messages": [
                {
                    "content": "answer",
                    "sender_id": "a1",
                    "session_id": "s",
                    "message_id": "stored-1",
                    "metadata": {"request_id": "q"},
                }
            ],
            "event_cursor": 1,
            "seq": 1,
        }
    )
    assert [m.content for m in state.entries] == ["answer"]
    assert [m.message_id for m in state.entries] == ["stored-1"]


def test_native_final_dedups_with_message_event_carrying_same_id():
    projection = SessionProjection()
    projection.apply(
        GatewayEvent(
            type="response",
            data={
                "type": "response",
                "status": "final",
                "content": "answer",
                "session_id": "s",
                "message_id": "final-1",
                "cursor": 1,
                "seq": 1,
            },
        )
    )
    state = projection.apply(_message_event(_msg("final-1", content="answer")))
    assert [m.content for m in state.entries] == ["answer"]


def test_native_final_does_not_replace_user_message_sharing_request_id():
    """A user prompt and an assistant final share one request_id (#8677)."""
    user = _msg("user-1", content="question", request_id="q", sender="client")
    final = GatewayEvent(
        type="response",
        data={
            "type": "response",
            "status": "final",
            "content": "answer",
            "session_id": "s1",
            "sender_id": "a1",
            "request_id": "q",
            "message_id": "final-1",
            "cursor": 2,
            "seq": 2,
        },
    )

    projection = SessionProjection()
    projection.apply(_message_event(user, request_id="q"))
    state = projection.apply(final)
    assert [(m.message_id, m.content) for m in state.entries] == [
        ("user-1", "question"),
        ("final-1", "answer"),
    ]

    # Reverse arrival order: a later user event must not erase the answer.
    projection = SessionProjection()
    projection.apply(final)
    state = projection.apply(_message_event(user, request_id="q"))
    assert [(m.message_id, m.content) for m in state.entries] == [
        ("final-1", "answer"),
        ("user-1", "question"),
    ]

    # Legacy final frames (no message_id) must also leave the prompt intact,
    # whether they arrive before or after the user message.
    legacy_final = GatewayEvent(
        type="response",
        data={
            "status": "final",
            "content": "answer",
            "session_id": "s1",
            "sender_id": "a1",
            "request_id": "q",
            "cursor": 2,
            "seq": 2,
        },
    )
    projection = SessionProjection()
    projection.apply(_message_event(user, request_id="q"))
    state = projection.apply(legacy_final)
    assert [m.content for m in state.entries] == ["question", "answer"]

    projection = SessionProjection()
    projection.apply(legacy_final)
    state = projection.apply(_message_event(user, request_id="q"))
    assert [m.content for m in state.entries] == ["answer", "question"]


def test_native_final_skips_ephemeral_errors_and_keeps_stored_failures():
    projection = SessionProjection()
    # No stored transcript row for a reservation failure or missing agent.
    projection.apply(
        GatewayEvent(
            type="response",
            data={
                "status": "final",
                "content": "Agent not available",
                "outcome": {"status": "error"},
                "session_id": "s",
                "request_id": "q",
                "cursor": 1,
                "seq": 1,
            },
        )
    )
    assert projection.state.entries == ()
    # A failed turn that did store a row carries its message_id.
    state = projection.apply(
        GatewayEvent(
            type="response",
            data={
                "status": "final",
                "content": "Error: boom",
                "outcome": {"status": "error"},
                "session_id": "s",
                "request_id": "q",
                "message_id": "final-error",
                "cursor": 2,
                "seq": 2,
            },
        )
    )
    assert [m.content for m in state.entries] == ["Error: boom"]
    assert [m.message_id for m in state.entries] == ["final-error"]


def test_replayed_native_final_preserves_stored_fields():
    projection = SessionProjection()
    projection.apply_snapshot({
        "messages": [{
            "message_id": "reply-1",
            "content": "answer",
            "sender_id": "assistant-1",
            "session_id": "s",
            "timestamp": 100.0,
            "reply_to": "prompt-1",
            "metadata": {"stored": True},
        }],
    })
    state = projection.apply(GatewayEvent(type="response", data={
        "status": "final",
        "content": "answer",
        "message_id": "reply-1",
        "request_id": "request-1",
    }))
    message, = state.entries
    assert message.timestamp == 100.0
    assert message.reply_to == "prompt-1"
    assert message.sender_id == "assistant-1"
    assert message.session_id == "s"
    assert message.metadata == {"stored": True, "request_id": "request-1"}


def test_native_final_replay_uses_event_identity_when_unkeyed():
    projection = SessionProjection()
    event = GatewayEvent(type="response", data={"status": "final", "content": "answer"})
    projection.apply(event)
    state = projection.apply(GatewayEvent.from_dict(event.to_dict()))
    assert [message.content for message in state.entries] == ["answer"]
