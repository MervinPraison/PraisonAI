"""Tests for the read-only session recap (build_recap).

Recap reuses the existing summariser purely to *inform* the user; it must never
mutate the transcript or trigger a compaction event.
"""

import copy

from praisonaiagents.compaction import build_recap


def _transcript(n=8):
    msgs = [{"role": "system", "content": "You are a helpful agent."}]
    for i in range(n):
        msgs.append({"role": "user", "content": f"user message {i}"})
        msgs.append({"role": "assistant", "content": f"assistant reply {i}"})
    return msgs


def test_recap_empty_history():
    assert "Nothing to recap" in build_recap([])


def test_recap_nondestructive():
    """The transcript must be unchanged and no compaction event emitted."""
    history = _transcript()
    before = copy.deepcopy(history)
    out = build_recap(history)
    assert isinstance(out, str) and out
    # Transcript is untouched (same length and content, no injected summary).
    assert history == before


def test_recap_includes_recent_tail():
    history = _transcript(2)
    out = build_recap(history)
    assert "Recent:" in out
    assert "assistant reply 1" in out


def test_recap_uses_persisted_summary_when_available():
    """A persisted compaction summary is reused verbatim, not recomputed."""
    history = [
        {"role": "system", "content": "sys"},
        {
            "role": "system",
            "content": "[Previous conversation summary]\nUser wants X; did Y.",
            "_compacted": True,
        },
        {"role": "user", "content": "and now Z"},
        {"role": "assistant", "content": "doing Z"},
    ]
    out = build_recap(history)
    assert "User wants X; did Y." in out


def test_recap_naive_summary_when_no_persisted():
    """Without a persisted summary, the naive summariser distils older turns."""
    history = _transcript(8)
    out = build_recap(history)
    # The naive summariser tags its output; recap surfaces that distilled line.
    assert "📌" in out


def test_recap_bounds_large_persisted_summary():
    """A huge persisted summary must not produce an unbounded recap.

    Guards channel delivery (e.g. Telegram's 4096-char limit): the rendered
    recap stays within the cap while the recent tail is always preserved.
    """
    big_summary = "[Previous conversation summary]\n" + ("x" * 20000)
    history = [
        {"role": "system", "content": big_summary, "_compacted": True},
        {"role": "user", "content": "latest question"},
        {"role": "assistant", "content": "latest answer"},
    ]
    out = build_recap(history)
    assert len(out) <= 3500
    # Recent activity survives the trim (the summary is what gets truncated).
    assert "latest answer" in out


def test_recap_max_chars_disabled_keeps_full_summary():
    """max_chars<=0 disables the cap for callers that want the full block."""
    big_summary = "[Previous conversation summary]\n" + ("x" * 8000)
    history = [
        {"role": "system", "content": big_summary, "_compacted": True},
        {"role": "user", "content": "q"},
    ]
    out = build_recap(history, max_chars=0)
    assert len(out) > 3500


def test_recap_bounds_recent_activity_without_losing_newest_turn():
    history = _transcript(100)
    before = copy.deepcopy(history)
    for limit in (100, 3500):
        out = build_recap(history, tail=len(history), max_chars=limit)
        assert len(out) <= limit
        assert "assistant reply 99" in out
        assert history == before


def test_recap_tiny_budget_and_disabled_limit():
    history = [{"role": "user", "content": "a long message" * 10}]
    for limit in (1, 12, 50):
        assert len(build_recap(history, max_chars=limit)) <= limit
        assert len(build_recap([], max_chars=limit)) <= limit
    assert build_recap(history, max_chars=-1) == build_recap(history, max_chars=0)
