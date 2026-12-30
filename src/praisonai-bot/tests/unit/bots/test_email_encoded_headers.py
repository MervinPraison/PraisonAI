"""Non-ASCII Subject and From headers on mail the email bot reads.

Mail clients send a non-ASCII subject or sender name as RFC 2047 encoded
words (``=?utf-8?b?...?=``). The bot must hand the agent the decoded text.
"""

from email.header import Header
from email.mime.text import MIMEText
from email.utils import formataddr
from unittest.mock import AsyncMock, patch

import pytest


class OneMessageInbox:
    def __init__(self, raw):
        self.raw = raw

    def login(self, user, password):
        return "OK", [b""]

    def select(self, mailbox):
        return "OK", [b"1"]

    def response(self, code):
        return code, [b"1" if code == "UIDVALIDITY" else None]

    def uid(self, command, *args):
        if command == "SEARCH":
            return "OK", [b"1"]
        return "OK", [(b"1 (RFC822 {%d}" % len(self.raw), self.raw), b")"]

    def logout(self):
        return "BYE", [b""]


@pytest.fixture
def received():
    """Deliver one email to the bot and return the BotMessage it handled."""
    from praisonai_bot.bots import EmailBot

    async def _receive(subject, sender_name):
        msg = MIMEText("Hi", "plain", "utf-8")
        msg["From"] = formataddr((str(Header(sender_name, "utf-8")), "user@example.com"))
        msg["Subject"] = Header(subject, "utf-8")
        msg["Message-ID"] = "<m1@example.com>"

        bot = EmailBot(token="test", email_address="test@example.com")
        bot._is_running = True
        bot._handle_message = AsyncMock()
        inbox = OneMessageInbox(msg.as_bytes())
        with patch("praisonai_bot.bots.email.imaplib.IMAP4_SSL", return_value=inbox):
            await bot._check_new_emails()
        bot._handle_message.assert_awaited_once()
        return bot._handle_message.await_args.args[0]

    return _receive


async def test_non_ascii_subject_is_decoded(received):
    message = await received("Réunion demain", "Zoë")

    assert message.metadata["subject"] == "Réunion demain"
    assert message.content.startswith("Subject: Réunion demain\n\n")


async def test_non_ascii_sender_name_is_decoded(received):
    message = await received("Hello", "Zoë Müller")

    assert message.sender.display_name == "Zoë Müller"
    assert message.sender.user_id == "user@example.com"
