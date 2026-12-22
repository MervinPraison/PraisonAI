"""Recognize model narration without changing the generic final outcome (#7962)."""

import pytest

from praisonaiagents.bots.silence import classify_final, is_hallucinated_silence


@pytest.mark.parametrize(
    "text",
    [
        "*(silent)*",
        "(silent)",
        "*silent*",
        "_(silence)_",
        "[no reply]",
        "(no response needed)",
        "*(No comment)*",
        "(staying silent).",
        "  *(no reply required)*  ",
        "🔇",
        "🤐",
        ".",
        "…",
    ],
)
def test_narrated_silence_is_silence(text):
    assert is_hallucinated_silence(text)
    assert classify_final(text) == "text"


@pytest.mark.parametrize(
    "text",
    [
        "done",
        "yes",
        "No comment",
        "no response from the server",
        "(silent auction starts at 5pm)",
        "The room was silent.",
        "...",
        "🔇 muted the channel for you",
    ],
)
def test_real_terse_answers_are_text(text):
    assert not is_hallucinated_silence(text)
    assert classify_final(text) == "text"


def test_existing_contract_unchanged():
    assert classify_final("NO_REPLY") == "silence"
    assert classify_final("[SILENT]") == "silence"
    assert not is_hallucinated_silence("[SILENT]")
    assert classify_final("") == "empty"
    assert classify_final(None) == "empty"
    assert classify_final("[tool_calls: search]") == "empty"
    assert not is_hallucinated_silence(None)
