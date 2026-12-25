"""Every WhatsApp Cloud API request uses one Graph API version, which can be set."""

import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("aiohttp")

from praisonaiagents.bots.presentation import (
    ActionType,
    MessagePresentation,
    PresentationAction,
    PresentationBlock,
    PresentationButton,
)
from praisonai_bot.bots.bot import Bot
from praisonai_bot.bots.whatsapp import GRAPH_API_VERSION, WhatsAppBot
from praisonai_bot.scheduler import _standalone_sender as standalone

ENV = "WHATSAPP_GRAPH_API_VERSION"


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv(ENV, raising=False)


class _Response:
    status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return {"messages": [{"id": "m1"}]}


class _Session:
    def __init__(self):
        self.urls = []

    def _request(self, url, **kwargs):
        self.urls.append(url)
        return _Response()

    get = post = _request


def _urls(bot):
    """The URL of one request of each kind."""
    bot._http_session = session = _Session()
    ok = PresentationButton(label="OK", action=PresentationAction(type=ActionType.CALLBACK, value="ok"))
    question = MessagePresentation(blocks=[
        PresentationBlock.make_text("Go on?"), PresentationBlock.make_buttons([ok])])

    async def run():
        await bot.send_message("1555", "hello")
        await bot.render_presentation("1555", question)
        await bot.send_template("1555", "greeting")
        await bot.send_reaction("1555", "m0", "ok")
        await bot.mark_as_read("m0")
        await bot._download_media("media1")
        await bot.probe()

    asyncio.run(run())
    assert len(session.urls) == 7
    return session.urls


def _bot(**kwargs):
    return WhatsAppBot(token="t", phone_number_id="PN", **kwargs)


def test_default_version_is_not_one_that_meta_switches_off():
    # v22.0 ends on 20 May 2027 and v23.0 on 8 October 2027 (Meta's version table).
    assert int(GRAPH_API_VERSION.removeprefix("v").split(".")[0]) >= 26
    assert {u.split("/")[3] for u in _urls(_bot())} == {GRAPH_API_VERSION}


@pytest.mark.parametrize("value", ["v31.0", "31.0", 31.0])
def test_argument_sets_the_version_of_every_request(monkeypatch, value):
    monkeypatch.setenv(ENV, "v30.0")
    assert {u.split("/")[3] for u in _urls(_bot(graph_api_version=value))} == {"v31.0"}


def test_environment_sets_the_version_of_bot_and_standalone_sender(monkeypatch):
    monkeypatch.setenv(ENV, "v30.0")
    assert {u.split("/")[3] for u in _urls(_bot())} == {"v30.0"}

    sent = []
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", "t")
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "PN")
    monkeypatch.setattr(standalone, "_post_json", lambda url, *a, **k: sent.append(url))
    target = SimpleNamespace(channel_id="1555", thread_id=None)
    monkeypatch.setattr(standalone, "_with_home", lambda t, *a: t)
    asyncio.run(standalone._whatsapp_send(target, "hello"))
    assert sent == ["https://graph.facebook.com/v30.0/PN/messages"]


def test_channel_setting_reaches_the_adapter():
    adapter = Bot("whatsapp", token="t", phone_number_id="PN", graph_api_version="v31.0")._build_adapter()
    assert adapter._graph_api_base == "https://graph.facebook.com/v31.0"


def test_channel_setting_reaches_the_bot_start_command(monkeypatch, tmp_path):
    from praisonai_bot.cli.features import bots_cli

    config = tmp_path / "bot.yaml"
    config.write_text(
        "agent:\n  name: A\n  instructions: Be helpful.\nchannels:\n  whatsapp:\n    token: t\n"
        "    phone_number_id: PN\n    verify_token: v\n    graph_api_version: v31.0\n"
    )
    started = []
    monkeypatch.setattr(bots_cli, "_run_bot", started.append)
    monkeypatch.setattr(bots_cli.BotHandler, "_load_agent", lambda *a, **k: None)
    bots_cli.BotHandler().start_from_config(str(config))
    assert [bot._graph_api_base for bot in started] == ["https://graph.facebook.com/v31.0"]


@pytest.mark.parametrize("value", ["latest", "v26", "v26.0/../me", "v26.0\n/x"])
def test_a_malformed_version_fails_at_start(value):
    with pytest.raises(ValueError, match="Graph API version"):
        _bot(graph_api_version=value)


def test_web_mode_does_not_check_the_version(monkeypatch):
    monkeypatch.setenv("WHATSAPP_GRAPH_API_VERSION", "latest")
    assert WhatsAppBot(mode="web").mode == "web"
