"""Non-ASCII Subject and From headers on mail the email bot reads.

Mail clients send a non-ASCII subject or sender name as RFC 2047 encoded
words (``=?utf-8?b?...?=``). The bot must hand the agent the decoded text.
"""

import email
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


@pytest.mark.parametrize('error', [UnicodeError('decode failed'), ValueError('invalid codec')])
def test_decoder_keeps_original_header_when_codec_rejects_it(monkeypatch, error):
    from praisonai_bot.bots import _email_utils

    def fail_to_decode(_):
        raise error

    monkeypatch.setattr(_email_utils, 'make_header', fail_to_decode)
    assert _email_utils.decode_header_value('Original header') == 'Original header'


@pytest.mark.parametrize(('subject', 'is_command'), [('/', False), ('/ \t', False), ('/help\tme', True)])
async def test_subject_dispatch_requires_a_command_token(subject, is_command):
    from praisonai_bot.bots import EmailBot
    from praisonaiagents.bots import BotConfig, BotMessage, BotUser

    address = 'user@example.com'
    bot = EmailBot(
        token='test',
        email_address='test@example.com',
        config=BotConfig(token='test', allowed_users=[address]),
    )
    ordinary_handler = AsyncMock()
    command_handler = AsyncMock()
    bot.on_message(ordinary_handler)
    bot.on_command('help')(command_handler)
    message = BotMessage(sender=BotUser(user_id=address), metadata={'subject': subject})

    await bot._handle_message(message)

    if is_command:
        command_handler.assert_awaited_once_with(message)
        ordinary_handler.assert_not_awaited()
    else:
        ordinary_handler.assert_awaited_once_with(message)
        command_handler.assert_not_awaited()


def test_a_line_break_in_an_encoded_header_becomes_a_space():
    from praisonai_bot.bots._email_utils import decode_header_value

    assert decode_header_value("=?utf-8?b?SGkNCkhlbGxv?=") == "Hi Hello"
    assert decode_header_value("a long\r\n subject") == "a long subject"


def test_an_undeclared_header_is_still_text():
    from praisonai_bot.bots._email_utils import decode_header_value

    message = email.message_from_bytes("Subject: Réunion\r\n\r\nHi".encode())
    assert isinstance(decode_header_value(message.get("Subject")), str)
