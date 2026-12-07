"""Tests for the bot-to-bot pair loop protection guard (Issue #2683)."""

from praisonaiagents.bots import BotLoopGuard, BotLoopPolicy
from praisonaiagents.bots.silence import _pair_key


def test_below_budget_always_allows():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=5, window_seconds=60))
    now = 1000.0
    for i in range(5):
        assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + i) is True


def test_budget_exceeded_suppresses():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=3, window_seconds=60))
    now = 1000.0
    # First 3 allowed, 4th within the same window is suppressed.
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 2) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 3) is False


def test_pair_is_direction_independent():
    """A<->B and B<->A count as the same pair (a real loop alternates direction)."""
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=3, window_seconds=60))
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="B", sender_bot_id="A", now=now + 1) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 2) is True
    # Fourth exchange (either direction) trips the budget.
    assert guard.observe(self_bot_id="B", sender_bot_id="A", now=now + 3) is False


def test_pair_key_canonical():
    assert _pair_key("A", "B") == _pair_key("B", "A")
    assert _pair_key("A", "B") == ("A", "B")


def test_sliding_window_evicts_old_events():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=2, window_seconds=10))
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is True
    # After the window slides past the first two events, budget is fresh again.
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 20) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 21) is True


def test_cooldown_suppresses_then_recovers():
    guard = BotLoopGuard(
        BotLoopPolicy(max_events_per_window=2, window_seconds=60, cooldown_seconds=30)
    )
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is True
    # Third trips budget -> cooldown opens, suppressed.
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 2) is False
    # Still within cooldown -> suppressed (no window reset).
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 20) is False
    # After cooldown expires -> allowed again.
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 40) is True


def test_disabled_policy_always_allows():
    guard = BotLoopGuard(BotLoopPolicy(enabled=False, max_events_per_window=1))
    now = 1000.0
    for i in range(10):
        assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + i) is True
    assert guard.enabled is False


def test_distinct_pairs_are_independent():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=2, window_seconds=60))
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is True
    # A<->B is now at budget, but A<->C is unaffected.
    assert guard.observe(self_bot_id="A", sender_bot_id="C", now=now + 2) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="C", now=now + 3) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 4) is False


def test_reset_clears_state():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=1, window_seconds=60))
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is False
    guard.reset()
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 2) is True


def test_from_dict_builds_policy():
    policy = BotLoopPolicy.from_dict(
        {"max_events_per_window": 5, "window_seconds": 30, "cooldown_seconds": 15}
    )
    assert policy.enabled is True
    assert policy.max_events_per_window == 5
    assert policy.window_seconds == 30.0
    assert policy.cooldown_seconds == 15.0


def test_from_dict_none_returns_default():
    policy = BotLoopPolicy.from_dict(None)
    assert policy.enabled is True
    assert policy.max_events_per_window == 20


def test_from_dict_ignores_unknown_keys():
    policy = BotLoopPolicy.from_dict({"max_events_per_window": 3, "future_key": "x"})
    assert policy.max_events_per_window == 3


def test_default_now_uses_wall_clock():
    """observe() works without an injected now (uses time.time())."""
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=1, window_seconds=60))
    assert guard.observe(self_bot_id="A", sender_bot_id="B") is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B") is False


def test_zero_budget_is_clamped_to_one():
    """max_events_per_window < 1 is clamped so the first exchange is not blocked."""
    policy = BotLoopPolicy(max_events_per_window=0)
    assert policy.max_events_per_window == 1
    guard = BotLoopGuard(policy)
    now = 1000.0
    # First exchange must still be allowed (not permanently blocked).
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now) is True
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1) is False


def test_from_dict_clamps_zero_budget():
    policy = BotLoopPolicy.from_dict({"max_events_per_window": 0})
    assert policy.max_events_per_window == 1


def test_chain_budget_catches_a_rotating_loop():
    """A->B->C->A never re-triggers one pair, so the chain budget must catch it."""
    guard = BotLoopGuard(
        BotLoopPolicy(max_events_per_window=100, max_hops=3, cooldown_seconds=30)
    )
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now, conversation_id="room")
    assert guard.observe(self_bot_id="B", sender_bot_id="C", now=now + 1, conversation_id="room")
    assert guard.observe(self_bot_id="C", sender_bot_id="A", now=now + 2, conversation_id="room")
    assert not guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 3, conversation_id="room")


def test_human_turn_resets_the_chain():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=100, max_hops=2))
    now = 1000.0
    guard.observe(self_bot_id="A", sender_bot_id="B", now=now, conversation_id="room")
    guard.observe(self_bot_id="B", sender_bot_id="C", now=now + 1, conversation_id="room")
    assert not guard.observe(self_bot_id="C", sender_bot_id="A", now=now + 2, conversation_id="room")

    guard.note_human("room")

    assert guard.observe(self_bot_id="C", sender_bot_id="A", now=now + 3, conversation_id="room")


def test_chain_cooldown_recovers():
    guard = BotLoopGuard(
        BotLoopPolicy(max_events_per_window=100, max_hops=1, cooldown_seconds=30)
    )
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now, conversation_id="room")
    assert not guard.observe(self_bot_id="B", sender_bot_id="C", now=now + 1, conversation_id="room")
    assert not guard.observe(self_bot_id="B", sender_bot_id="C", now=now + 10, conversation_id="room")
    assert guard.observe(self_bot_id="B", sender_bot_id="C", now=now + 40, conversation_id="room")


def test_chain_budget_is_per_conversation():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=100, max_hops=1))
    now = 1000.0
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now, conversation_id="one")
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + 1, conversation_id="two")


def test_chain_budget_is_off_by_default():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=100))
    now = 1000.0
    for i in range(50):
        assert guard.observe(self_bot_id="A", sender_bot_id="B", now=now + i, conversation_id="room")


def test_chain_cooldown_does_not_spend_pair_budget_in_other_conversations():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=2, max_hops=1))
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=1000, conversation_id="one")
    assert not guard.observe(self_bot_id="A", sender_bot_id="C", now=1001, conversation_id="one")
    assert not guard.observe(self_bot_id="A", sender_bot_id="B", now=1002, conversation_id="one")
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=1003, conversation_id="two")


def test_idle_conversations_expire_and_start_a_new_chain():
    guard = BotLoopGuard(BotLoopPolicy(max_events_per_window=20, window_seconds=5, max_hops=1))
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=1000, conversation_id="finished")
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=1001, conversation_id="reused")
    assert guard.observe(self_bot_id="A", sender_bot_id="B", now=1006, conversation_id="reused")
    assert "finished" not in guard._chains


def test_policy_from_dict_reads_max_hops():
    assert BotLoopPolicy.from_dict({"max_hops": 7}).max_hops == 7
    assert BotLoopPolicy.from_dict({"max_hops": "bad"}).max_hops == 0


def test_first_chain_rejection_does_not_charge_a_different_conversation():
    policy = BotLoopPolicy(enabled=True, max_events_per_window=1, max_hops=1)
    guard = BotLoopGuard(policy)

    assert guard.observe(self_bot_id="self", sender_bot_id="first", now=1, conversation_id="one")
    assert not guard.observe(self_bot_id="self", sender_bot_id="second", now=2, conversation_id="one")
    assert guard.observe(self_bot_id="self", sender_bot_id="second", now=3, conversation_id="two")
