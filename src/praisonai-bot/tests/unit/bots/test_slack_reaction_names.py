"""Slack names reactions by word, so mapped emojis are translated both ways."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from praisonai_bot.bots.slack import SlackBot, _slack_emoji_name


@pytest.mark.parametrize("method, call", [
    ("add_reaction", "reactions_add"),
    ("remove_reaction", "reactions_remove"),
])
@pytest.mark.parametrize("emoji, name", [
    ("🤔", "thinking_face"), ("⏳", "hourglass"), ("🔧", "wrench"),
    ("✅", "white_check_mark"), ("❌", "x"), (":eyes:", "eyes"), ("👀", "eyes"),
    ("👍", "+1"), ("⚠️", "warning"), ("⚠", "warning"), ("party-parrot", "party-parrot"),
])
def test_reaction_name(method, call, emoji, name):
    bot = SlackBot(token="t")
    bot._client = AsyncMock()
    assert asyncio.run(getattr(bot, method)("C1", "1.2", emoji)) is True
    getattr(bot._client, call).assert_awaited_once_with(
        channel="C1", timestamp="1.2", name=name
    )


def test_an_emoji_without_a_known_name_is_reported_once(caplog):
    _slack_emoji_name.cache_clear()
    for emoji in ("🦖", "🦖", "👀", ":eyes:", "+1::skin-tone-2", "ありがとう"):
        _slack_emoji_name(emoji)
    assert [record.args for record in caplog.records] == [("🦖",)]
