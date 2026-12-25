"""Shared outbound voice delivery across adapters (Issue #7785).

``deliver_voice_reply`` owns the ``voice`` policy, sentence streaming, whole-file
fallback and clip cleanup; each adapter supplies only its native send. These
tests pin that contract and that Slack and Discord now reply in voice too.
"""

import asyncio
import sys
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonai_bot.bots import _tts
from praisonai_bot.bots._tts import deliver_voice_reply


def _cfg(voice=None):
    return SimpleNamespace(metadata={"voice": voice} if voice is not None else {})


@pytest.fixture
def fake_synth(tmp_path, monkeypatch):
    """Synthesise each call to a real temp file and record the input text."""
    calls = []

    def _synth(text, cfg):
        calls.append(text)
        path = tmp_path / f"clip{len(calls)}.ogg"
        path.write_bytes(b"ogg")
        return str(path)

    monkeypatch.setattr(_tts, "synthesize_voice_reply", _synth)
    return calls


def _run(coro):
    return asyncio.run(coro)


class TestDeliverVoiceReply:
    def test_off_by_default_never_synthesises(self, fake_synth):
        deliver = AsyncMock()
        assert _run(deliver_voice_reply("Hi.", _cfg(), deliver)) is False
        deliver.assert_not_awaited()
        assert fake_synth == []

    def test_match_inbound_speaks_only_for_voice(self, fake_synth):
        deliver = AsyncMock()
        cfg = _cfg({"mode": "match_inbound"})
        assert _run(deliver_voice_reply("Hi.", cfg, deliver)) is False
        assert _run(
            deliver_voice_reply("Hi.", cfg, deliver, inbound_was_voice=True)
        ) is True
        deliver.assert_awaited_once()

    def test_whole_file_is_delivered_then_removed(self, fake_synth):
        delivered = []

        async def deliver(path):
            import os
            assert os.path.exists(path)
            delivered.append(path)

        assert _run(deliver_voice_reply("One. Two.", _cfg(True), deliver)) is True
        assert fake_synth == ["One. Two."]
        import os
        assert not os.path.exists(delivered[0])

    def test_stream_delivers_per_sentence(self, fake_synth):
        deliver = AsyncMock()
        cfg = _cfg({"mode": "always", "stream": True})
        assert _run(deliver_voice_reply("One. Two.", cfg, deliver)) is True
        assert fake_synth == ["One.", "Two."]
        assert deliver.await_count == 2

    def test_stream_first_failure_falls_back_to_whole_file(self, tmp_path, monkeypatch):
        calls = []

        def _synth(text, cfg):
            calls.append(text)
            if text == "One.":
                return None
            path = tmp_path / "whole.ogg"
            path.write_bytes(b"ogg")
            return str(path)

        monkeypatch.setattr(_tts, "synthesize_voice_reply", _synth)
        deliver = AsyncMock()
        cfg = _cfg({"mode": "always", "stream": True})
        assert _run(deliver_voice_reply("One. Two.", cfg, deliver)) is True
        assert calls == ["One.", "One. Two."]
        deliver.assert_awaited_once()

    def test_delivery_error_never_escapes(self, fake_synth):
        deliver = AsyncMock(side_effect=RuntimeError("upload failed"))
        assert _run(deliver_voice_reply("Hi.", _cfg(True), deliver)) is False


class TestSlackVoiceReply:
    def _bot(self, voice):
        from praisonai_bot.bots.slack import SlackBot

        bot = object.__new__(SlackBot)
        bot.config = _cfg(voice)
        bot._client = SimpleNamespace(files_upload_v2=AsyncMock())
        bot._send_long_message = AsyncMock()
        return bot

    def test_voice_note_gets_audio_upload_in_thread(self, fake_synth):
        bot = self._bot({"mode": "match_inbound"})
        _run(bot._send_response_with_media(
            "C1", AsyncMock(), "Hello.", thread_ts="123.4", inbound_was_voice=True,
        ))
        bot._send_long_message.assert_awaited_once()
        bot._client.files_upload_v2.assert_awaited_once()
        kwargs = bot._client.files_upload_v2.await_args.kwargs
        assert kwargs["channel"] == "C1"
        assert kwargs["thread_ts"] == "123.4"

    def test_text_message_stays_text_only(self, fake_synth):
        bot = self._bot({"mode": "match_inbound"})
        _run(bot._send_response_with_media("C1", AsyncMock(), "Hello."))
        bot._client.files_upload_v2.assert_not_awaited()


class TestDiscordVoiceReply:
    def test_sends_audio_attachment(self, fake_synth, monkeypatch):
        from praisonai_bot.bots.discord import DiscordBot

        fake_discord = types.ModuleType("discord")
        fake_discord.File = lambda path: ("file", path)
        monkeypatch.setitem(sys.modules, "discord", fake_discord)

        bot = object.__new__(DiscordBot)
        bot.config = _cfg({"mode": "match_inbound"})
        channel = SimpleNamespace(send=AsyncMock())
        _run(bot._maybe_send_voice_reply(
            channel, "Hello.\nMEDIA:/tmp/attachment.ogg", inbound_was_voice=True,
        ))
        assert fake_synth == ["Hello."]
        channel.send.assert_awaited_once()
        assert channel.send.await_args.kwargs["file"][0] == "file"

    def test_off_sends_nothing(self, fake_synth):
        from praisonai_bot.bots.discord import DiscordBot

        bot = object.__new__(DiscordBot)
        bot.config = _cfg()
        channel = SimpleNamespace(send=AsyncMock())
        _run(bot._maybe_send_voice_reply(channel, "Hello.", inbound_was_voice=True))
        channel.send.assert_not_awaited()



def test_invalid_voice_configuration_skips_optional_synthesis(fake_synth):
    deliver = AsyncMock()
    voice = _cfg({"mode": "always", "max_chars": float("inf")})
    assert _run(deliver_voice_reply("Hello.", voice, deliver)) is False
    assert fake_synth == []
    deliver.assert_not_awaited()


def test_discord_audio_attachment_detection_is_independent_of_caption():
    from praisonai_bot.bots.discord import DiscordBot

    image = SimpleNamespace(content_type="image/png")
    audio = SimpleNamespace(content_type="audio/ogg")
    message = SimpleNamespace(content="An audio caption", attachments=[image, audio])
    assert DiscordBot._first_audio_attachment(message) is audio



@pytest.mark.parametrize("reply_in_thread,voice,narrates", [
    (True, {"mode": "match_inbound"}, True),
    (False, {"mode": "match_inbound"}, True),
    (False, None, False),
])
def test_captioned_slack_audio_follows_text_reply_policy(
    monkeypatch, fake_synth, reply_in_thread, voice, narrates,
):
    slack_app = pytest.importorskip("slack_bolt.async_app")
    slack_client = pytest.importorskip("slack_sdk.web.async_client")
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.slack import SlackBot

    handlers = {}

    def register(name):
        def decorate(fn):
            handlers[name] = fn
            return fn
        return decorate

    app = SimpleNamespace(event=register, command=register, action=register)
    client = SimpleNamespace(
        auth_test=AsyncMock(return_value={"user_id": "U1", "user": "bot", "bot_id": "B1"}),
        files_upload_v2=AsyncMock(),
    )
    monkeypatch.setattr(slack_app, "AsyncApp", lambda **_: app)
    monkeypatch.setattr(slack_client, "AsyncWebClient", lambda **_: client)
    config = BotConfig(
        token="fixture", allowed_users=["U42"], reply_in_thread=reply_in_thread,
        thread_threshold=0, metadata={"voice": voice} if voice else {},
    )
    bot = SlackBot(token="fixture", config=config, agent=object())
    bot._session = SimpleNamespace(chat=AsyncMock(return_value="Spoken reply."))
    bot._ack = SimpleNamespace(enabled=False)
    bot._streaming_config = SimpleNamespace(mode="draft")
    bot._transcribe_audio = AsyncMock()
    say = AsyncMock()

    async def run_message():
        await bot.start()
        await handlers["message"]({
            "channel": "C1", "channel_type": "im", "user": "U42",
            "text": "Audio caption", "files": [{"mimetype": "audio/ogg"}],
            "ts": "123.5", "thread_ts": "123.4",
        }, say)

    _run(run_message())
    bot._transcribe_audio.assert_not_awaited()
    expected_thread = "123.4" if reply_in_thread else None
    say.assert_awaited_once_with(text="Spoken reply.", thread_ts=expected_thread)
    if narrates:
        assert fake_synth == ["Spoken reply."]
        client.files_upload_v2.assert_awaited_once()
        assert client.files_upload_v2.await_args.kwargs.get("thread_ts") == expected_thread
    else:
        assert fake_synth == []
        client.files_upload_v2.assert_not_awaited()


@pytest.fixture
def http_calls(monkeypatch):
    """Run ``use(base_url, session)`` against a local server; return the requests it got."""
    from aiohttp import ClientSession, web

    def run(use, fail=None):
        calls = []

        async def handler(request):
            if request.content_type == "multipart/form-data":
                fields = await request.post()
                clip = fields["file"]
                body = {**fields, "file": (clip.content_type, clip.file.read())}
            else:
                body = await request.json()
            calls.append((request.path.rsplit("/", 1)[-1], body))
            if fail == calls[-1][0]:
                return web.json_response({"error": {"message": "unsupported"}}, status=400)
            return web.json_response({"id": "media-1", "messages": [{"id": f"wamid.{len(calls)}"}]})

        async def main():
            app = web.Application()
            app.router.add_post("/{tail:.*}", handler)
            runner = web.AppRunner(app)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            try:
                async with ClientSession() as session:
                    port = site._server.sockets[0].getsockname()[1]
                    await use(f"http://127.0.0.1:{port}", session)
            finally:
                await runner.cleanup()

        _run(main())
        return calls

    return run


@pytest.mark.parametrize("kind, voice, fail, sent", [
    ("audio", {"mode": "match_inbound"}, None, ["messages", "media", "messages"]),
    ("text", {"mode": "match_inbound"}, None, ["messages"]),
    ("audio", None, None, ["messages"]),
    ("text", {"mode": "always"}, "media", ["messages", "media"]),  # the text reply stands
])
def test_whatsapp_cloud_voice_reply(http_calls, fake_synth, monkeypatch, tmp_path, kind, voice, fail, sent):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots import whatsapp

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    metadata = {"stt": False, **({"voice": voice} if voice else {})}
    bot = whatsapp.WhatsAppBot(
        token="t", phone_number_id="1", agent=object(), config=BotConfig(metadata=metadata))
    bot._session_mgr = SimpleNamespace(chat=AsyncMock(return_value="Spoken reply."))
    bot._cache_inbound_media = AsyncMock(return_value=None)

    async def use(url, session):
        monkeypatch.setattr(whatsapp, "GRAPH_API_BASE", url)
        bot._http_session = session
        await bot._handle_incoming_message(
            {"type": kind, "from": "1555", "id": "m", kind: {"body": "hi", "id": "a"}}, {}, {})

    calls = http_calls(use, fail)
    assert [name for name, _ in calls] == sent
    assert calls[0][1]["text"] == {"body": "Spoken reply."}
    if len(sent) == 3:
        assert calls[1][1] == {"messaging_product": "whatsapp", "file": ("audio/ogg", b"ogg")}
        assert calls[2][1] == {
            "messaging_product": "whatsapp", "to": "1555", "type": "audio", "audio": {"id": "media-1"}}


@pytest.mark.parametrize("spoken", [True, False])
def test_signal_voice_reply(http_calls, fake_synth, monkeypatch, tmp_path, spoken):
    from praisonaiagents.bots import BotConfig
    from praisonai_bot.bots.signal import SignalBot

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    config = BotConfig(metadata={"stt": False, "voice": {"mode": "match_inbound"}})
    bot = SignalBot(account="+1999", agent=object(), config=config)
    bot._session = SimpleNamespace(chat=AsyncMock(return_value="Spoken reply."))
    data = ({"attachments": [{"id": "a", "contentType": "audio/aac"}]} if spoken else {"message": "hi"})

    async def use(url, session):
        bot._bridge_url, bot._http_session = url, session
        await bot._handle_envelope({"source": "+1555", "dataMessage": data})

    calls = [body for _, body in http_calls(use)]
    assert calls[0]["message"] == "Spoken reply."
    assert calls[1:] == ([{
        "number": "+1999", "recipients": ["+1555"], "message": "",
        "base64_attachments": ["data:audio/ogg;filename=clip1.ogg;base64,b2dn"],
    }] if spoken else [])


@pytest.mark.parametrize("name, mime", [
    ("a.ogg", "audio/ogg"), ("a.opus", "audio/ogg"), ("a.mp3", "audio/mpeg"), ("a.aac", "audio/aac"),
])
def test_audio_mime_type(name, mime):
    assert _tts.audio_mime_type(name) == mime
