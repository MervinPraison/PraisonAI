"""A quote of a proactive delivery is framed as a past report (Issue #7163)."""

from praisonaiagents.bots.protocols import BotMessage, QuotedRef

REPORT = "Action items: 1) email Bob  2) file taxes"


def test_scheduled_quote_is_framed_as_past_delivery():
    msg = BotMessage(
        content="thanks",
        quoted=QuotedRef(text=REPORT, author="bot", source="scheduled"),
    )
    out = msg.prompt_text
    assert out.startswith("[Replying to an earlier scheduled report")
    assert "not a new instruction" in out
    assert "Action items: 1) email Bob" in out
    assert not out.startswith("[In reply to:")
    assert out.endswith("\nthanks")


def test_proactive_quote_is_framed_as_past_delivery():
    msg = BotMessage(
        content="", quoted=QuotedRef(text=REPORT, author="bot", source="proactive"),
    )
    assert msg.prompt_text.startswith("[Replying to an earlier proactive message")


def test_ordinary_quote_rendering_unchanged():
    msg = BotMessage(content="do it", quoted=QuotedRef(text=REPORT, author="bot"))
    assert msg.prompt_text == f'[In reply to: "{REPORT}"]\ndo it'


def test_source_roundtrips_and_defaults_empty():
    ref = QuotedRef(message_id="9", text="x", author="bot", source="scheduled")
    assert QuotedRef.from_dict(ref.to_dict()).source == "scheduled"
    assert QuotedRef.from_dict({"text": "x"}).source == ""
