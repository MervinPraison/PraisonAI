"""Tests for SessionContextTracker.update_from_messages."""

from praisonaiagents.context import SessionContextTracker


def _messages():
    return [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Plan a trip to Lisbon."},
        {"role": "assistant", "content": "Sure, when?"},
        {"role": "user", "content": "Next week."},
    ]


def test_turn_count_matches_user_turns():
    tracker = SessionContextTracker(session_id="s1")
    tracker.update_from_messages(_messages())
    assert tracker.state.turn_count == 2


def test_turn_count_is_stable_across_repeated_updates():
    tracker = SessionContextTracker(session_id="s1")
    tracker.update_from_messages(_messages())
    tracker.update_from_messages(_messages())
    assert tracker.state.turn_count == 2


def test_goal_not_extracted_when_goal_tracking_disabled():
    tracker = SessionContextTracker(session_id="s1", track_goal=False)
    tracker.update_from_messages(_messages())
    assert tracker.goal == ""
    assert "Goal" not in tracker.to_context_string()


def test_goal_extracted_from_first_user_message():
    tracker = SessionContextTracker(session_id="s1")
    tracker.update_from_messages(_messages())
    assert tracker.goal == "Plan a trip to Lisbon."
