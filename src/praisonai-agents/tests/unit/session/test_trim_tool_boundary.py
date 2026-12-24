"""In-place transcript trimming must keep a replayable suffix."""

from praisonaiagents.session.store import CompactionCheckpoint, SessionData, SessionMessage


def test_trim_skips_parallel_results_and_shifts_checkpoint_by_actual_drop():
    session = SessionData(session_id="s")
    session.messages = [
        SessionMessage("assistant", "", tool_calls=[{"id": "a"}, {"id": "b"}]),
        SessionMessage("tool", "first", tool_call_id="a"),
        SessionMessage("tool", "second", tool_call_id="b"),
        SessionMessage("assistant", "covered"),
        SessionMessage("user", "latest"),
    ]
    session.last_compaction = CompactionCheckpoint(summary="summary", message_index=4)
    expected = session.get_chat_history(max_messages=4)
    session.trim_messages(4)

    assert session.get_chat_history() == expected
    assert session.last_compaction.message_index == 1
    assert [m["content"] for m in session.get_working_history()] == ["summary", "latest"]


def test_trim_keeps_a_complete_tool_exchange():
    session = SessionData(session_id="s")
    session.messages = [
        SessionMessage("user", "old"),
        SessionMessage("assistant", "", tool_calls=[{"id": "a"}]),
        SessionMessage("tool", "answer", tool_call_id="a"),
    ]
    session.trim_messages(2)
    assert [m.role for m in session.messages] == ["assistant", "tool"]
