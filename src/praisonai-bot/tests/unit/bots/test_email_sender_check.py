"""The email channel drops mail whose sender the user's mail server did not confirm."""

import logging
from email.mime.text import MIMEText
from unittest.mock import AsyncMock, patch

import pytest

from praisonai_bot.bots import EmailBot
from praisonai_bot.bots._sender_check import sender_problem
from praisonaiagents.bots import BotConfig

SERVER = "mx.google.com"


def _mail(*results, sender="Ann <ann@corp.example>"):
    message = MIMEText("hello")
    message["From"] = sender
    message["Subject"] = "hi"
    for result in results:
        message["Authentication-Results"] = result
    return message


@pytest.mark.parametrize(
    "result",
    [
        f"{SERVER}; dmarc=pass (p=REJECT sp=REJECT dis=NONE) header.from=corp.example",
        f"{SERVER}; dkim=fail header.d=x.example; spf=softfail smtp.mailfrom=a@x.example;\r\n"
        "       dmarc=pass header.from=corp.example",
        f"{SERVER} 1; dkim=pass header.i=@corp.example header.s=s1 header.b=\"a=b;c\"",
        f"{SERVER}; spf=pass (domain of ann@corp.example (ok) sends) smtp.mailfrom=ann@corp.example",
        f"{SERVER}; dmarc=none header.from=corp.example; dkim=pass header.d=corp.example",
    ],
)
def test_a_confirmed_sender_passes(result):
    assert sender_problem(_mail(result), SERVER) == ""
    assert sender_problem(_mail(result), "MX.Google.com.") == ""


def test_a_parent_domain_speaks_for_its_subdomain_only():
    signed_by = f"{SERVER}; dkim=pass header.d={{}}"
    team = "ann@team.corp.example"
    assert not sender_problem(_mail(signed_by.format("corp.example"), sender=team), SERVER)
    assert sender_problem(_mail(signed_by.format("team.corp.example")), SERVER)
    assert sender_problem(_mail(signed_by.format("notcorp.example"), sender=team), SERVER)


@pytest.mark.parametrize(
    "result",
    [
        f"{SERVER}; dmarc=fail header.from=corp.example; dkim=pass header.d=corp.example",
        f"{SERVER}; dmarc=temperror header.from=corp.example; spf=pass smtp.mailfrom=corp.example",
        f"{SERVER}; dmarc=pass header.from=other.example",
        f"{SERVER}; spf=pass smtp.mailfrom=a@other.example; dkim=pass header.d=other.example",
        f'{SERVER}; spf=pass smtp.mailfrom="corp.example"@other.example',
        f'{SERVER}; spf=pass smtp.mailfrom="a; dmarc=pass header.from=corp.example"@other.example',
        f"{SERVER}; none (dmarc=pass header.from=corp.example)",
        f"{SERVER}",
        "",
        "mail.other.example; dmarc=pass header.from=corp.example",
    ],
)
def test_an_unconfirmed_sender_does_not(result):
    assert sender_problem(_mail(result), SERVER)


def test_only_the_first_header_of_the_named_server_counts():
    passed = f"{SERVER}; dmarc=pass header.from=corp.example"
    failed = f"{SERVER}; dmarc=fail header.from=corp.example"
    assert sender_problem(_mail(failed, passed), SERVER)
    assert not sender_problem(_mail("relay.example; dkim=none", passed), SERVER)
    assert sender_problem(_mail(), SERVER)


@pytest.mark.parametrize(
    "sender",
    [
        '"ann@corp.example" <eve@other.example>',
        "ann@corp.example, eve@other.example",
        "ann",
    ],
)
def test_the_address_decides_and_not_the_name(sender):
    result = f"{SERVER}; dmarc=pass header.from=corp.example"
    assert sender_problem(_mail(result, sender=sender), SERVER)


def test_two_from_lines_are_not_one_sender():
    message = _mail(f"{SERVER}; dmarc=pass header.from=corp.example")
    message._headers.append(("From", "eve@other.example"))
    assert sender_problem(message, SERVER)


class _Inbox:
    def __init__(self, *mails):
        self.mails = [mail.as_bytes() for mail in mails]

    def login(self, *_):
        pass

    logout = login

    def select(self, _):
        return "OK", [str(len(self.mails)).encode()]

    def response(self, _):
        return "UIDVALIDITY", [b"1"]

    def uid(self, command, number, _):
        if command == "SEARCH":
            return "OK", [b" ".join(str(i).encode() for i in range(len(self.mails)))]
        return "OK", [(b"", self.mails[int(number)])]


async def _handled(bot, *mails):
    bot._is_running = True
    bot._handle_message = AsyncMock()
    with patch("praisonai_bot.bots.email.imaplib.IMAP4_SSL", return_value=_Inbox(*mails)):
        await bot._check_new_emails()
    return [call.args[0].sender.user_id for call in bot._handle_message.await_args_list]


MAILS = (
    _mail(f"{SERVER}; dmarc=fail header.from=corp.example"),
    _mail(f"{SERVER}; dmarc=pass header.from=corp.example", sender="bob@corp.example"),
)


async def test_the_channel_drops_what_the_server_did_not_confirm(monkeypatch):
    monkeypatch.delenv("EMAIL_SENDER_AUTH_SERVER", raising=False)
    checked = EmailBot(token="t", email_address="b@corp.example", sender_auth_server=SERVER)
    assert await _handled(checked, *MAILS) == ["bob@corp.example"]

    unchecked = EmailBot(token="t", email_address="b@corp.example")
    assert await _handled(unchecked, *MAILS) == ["ann@corp.example", "bob@corp.example"]

    monkeypatch.setenv("EMAIL_SENDER_AUTH_SERVER", SERVER)
    from_env = EmailBot(token="t", email_address="b@corp.example")
    assert await _handled(from_env, *MAILS) == ["bob@corp.example"]


def test_an_empty_setting_stops():
    with pytest.raises(ValueError, match="sender_auth_server"):
        EmailBot(token="t", email_address="b@corp.example", sender_auth_server=" ")


@pytest.mark.parametrize(
    "allowed, server, warned",
    [(["ann@corp.example"], None, True), (["ann@corp.example"], SERVER, False), ([], None, False)],
)
async def test_a_user_list_without_the_check_is_named_at_start(
    monkeypatch, caplog, allowed, server, warned
):
    monkeypatch.delenv("EMAIL_SENDER_AUTH_SERVER", raising=False)
    bot = EmailBot(
        token="t",
        email_address="b@corp.example",
        config=BotConfig(token="t", allowed_users=allowed),
        sender_auth_server=server,
    )
    bot._poll_loop = AsyncMock()
    bot.probe = AsyncMock()
    with caplog.at_level(logging.WARNING):
        await bot.start()
    await bot.stop()
    assert ("sender_auth_server" in caplog.text) is warned


def test_the_setting_travels_from_the_config_file(tmp_path, monkeypatch):
    from praisonai_bot.bots._config_schema import ChannelConfigSchema
    from praisonai_bot.gateway.server import WebSocketGateway

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    channel = {"platform": "email", "email_address": "b@corp.example", "sender_auth_server": SERVER}
    assert ChannelConfigSchema(**channel).sender_auth_server == SERVER
    bot = WebSocketGateway()._build_channel_adapter("email", "t", None, BotConfig(token="t"), channel)
    assert bot._sender_auth_server == SERVER


def test_a_single_bot_file_keeps_the_sender_server():
    from praisonai_bot.bots._config_schema import validate_bot_config

    config = validate_bot_config({"platform": "email", "token": "t", "sender_auth_server": "mx.example.com"})

    assert config.channels["email"].sender_auth_server == "mx.example.com"
