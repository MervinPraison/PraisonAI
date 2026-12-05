"""A bot-authored Slack event is recognised through a message edit too."""

from praisonai_bot.bots.slack import _slack_author_bot_id


def test_top_level_bot_id():
    assert _slack_author_bot_id({"bot_id": "B1"}) == "B1"


def test_message_changed_reads_the_nested_author():
    event = {"subtype": "message_changed", "message": {"bot_id": "B2", "text": "hi"}}
    assert _slack_author_bot_id(event) == "B2"


def test_human_event_has_no_author_bot_id():
    assert _slack_author_bot_id({"user": "U1", "text": "hello"}) == ""


def test_one_bot_post_counts_once_across_listeners():
    """Slack can deliver one bot post to both the message and app_mention listeners."""
    from praisonai_bot.bots.slack import SlackBot

    bot = object.__new__(SlackBot)
    calls = []
    bot._bot_sender_allowed = lambda event: calls.append(event) or True

    event = {"channel": "C1", "event_ts": "123.4", "bot_id": "B1"}

    assert bot._slack_bot_turn_allowed(event)
    assert bot._slack_bot_turn_allowed(dict(event))
    assert len(calls) == 1
