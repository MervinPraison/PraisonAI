"""A bot-authored Slack event is recognised through a message edit too."""

from praisonai_bot.bots.slack import _slack_author_bot_id


def test_top_level_bot_id():
    assert _slack_author_bot_id({"bot_id": "B1"}) == "B1"


def test_message_changed_reads_the_nested_author():
    event = {"subtype": "message_changed", "message": {"bot_id": "B2", "text": "hi"}}
    assert _slack_author_bot_id(event) == "B2"


def test_human_event_has_no_author_bot_id():
    assert _slack_author_bot_id({"user": "U1", "text": "hello"}) == ""
