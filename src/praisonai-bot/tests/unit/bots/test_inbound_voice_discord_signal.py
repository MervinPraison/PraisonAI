"""Inbound voice notes reach the agent on Discord and Signal (Issue #5929)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from praisonaiagents.bots import BotConfig

from praisonai_bot.bots import _stt
from praisonai_bot.bots._stt import DEFAULT_VOICE_PLACEHOLDER, transcribe_audio_bytes

OGG = b"OggS" + b"\x00" * 64


def _run(coro):
    return asyncio.run(coro)


def test_transcribe_audio_bytes_returns_transcript():
    with patch.object(_stt, "transcribe_media_path", return_value="hello there"):
        assert _run(transcribe_audio_bytes(OGG, BotConfig(token="x"))) == "hello there"


def test_transcribe_audio_bytes_degrades_to_placeholder():
    cfg = BotConfig(token="x")
    with patch.object(_stt, "transcribe_media_path", return_value=None):
        assert _run(transcribe_audio_bytes(OGG, cfg)) == DEFAULT_VOICE_PLACEHOLDER
    # Invalid audio bytes fail magic-byte validation -> placeholder, no raise.
    assert _run(transcribe_audio_bytes(b"not audio", cfg)) == DEFAULT_VOICE_PLACEHOLDER
    # STT disabled -> placeholder without transcribing.
    off = BotConfig(token="x", metadata={"stt": False})
    with patch.object(_stt, "transcribe_media_path") as tm:
        assert _run(transcribe_audio_bytes(OGG, off)) == DEFAULT_VOICE_PLACEHOLDER
        tm.assert_not_called()


def test_discord_transcribes_audio_attachment():
    from praisonai_bot.bots.discord import DiscordBot

    bot = DiscordBot(token="x")

    async def _read():
        return OGG

    att = SimpleNamespace(content_type="audio/ogg", size=len(OGG), filename="voice.ogg", read=_read)
    with patch.object(_stt, "transcribe_media_path", return_value="reschedule the 3pm"):
        assert _run(bot._transcribe_audio(SimpleNamespace(attachments=[att]))) == "reschedule the 3pm"
    img = SimpleNamespace(content_type="image/png", size=10, filename="a.png", read=_read)
    assert _run(bot._transcribe_audio(SimpleNamespace(attachments=[img]))) is None


class _Resp:
    status = 200

    def __init__(self, data, chunk=16):
        self.content = SimpleNamespace(read=self._read)
        self._data = data
        self._chunk = chunk

    async def _read(self, n):
        # Deliver in small chunks, like a streamed body, to guard partial reads.
        out, self._data = self._data[: min(n, self._chunk)], self._data[min(n, self._chunk):]
        return out

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


def test_signal_transcribes_audio_attachment():
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(account="+15550000000", bridge_url="http://bridge:8080")
    urls = []

    def _get(url):
        urls.append(url)
        return _Resp(OGG)

    bot._http_session = SimpleNamespace(get=_get)
    data_msg = {"attachments": [{"id": "abc", "contentType": "audio/aac", "filename": "v.m4a"}]}
    seen = []

    async def _capture(data, config, filename=None):
        seen.append(data)
        return "call me back"

    with patch.object(_stt, "transcribe_audio_bytes", _capture):
        assert _run(bot._transcribe_audio(data_msg)) == "call me back"
    # The whole multi-chunk body reached transcription, not just the first chunk.
    assert seen == [OGG]
    assert urls == ["http://bridge:8080/v1/attachments/abc"]
    assert _run(bot._transcribe_audio({"attachments": []})) is None


def test_signal_rejected_sender_triggers_no_download():
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(
        account="+15550000000", bridge_url="http://bridge:8080", allowed_users=["+15551111111"]
    )

    def _get(url):
        raise AssertionError("rejected sender must not trigger a download")

    bot._http_session = SimpleNamespace(get=_get)
    envelope = {
        "envelope": {
            "source": "+15559999999",
            "dataMessage": {"attachments": [{"id": "abc", "contentType": "audio/aac"}]},
        }
    }
    _run(bot._handle_envelope(envelope))


def test_stt_disabled_skips_download():
    from praisonai_bot.bots.signal import SignalBot

    bot = SignalBot(account="+15550000000", bridge_url="http://bridge:8080")
    bot.config.metadata = {"stt": False}

    def _get(url):
        raise AssertionError("STT off must not download audio")

    bot._http_session = SimpleNamespace(get=_get)
    data_msg = {"attachments": [{"id": "abc", "contentType": "audio/aac"}]}
    assert _run(bot._transcribe_audio(data_msg)) == DEFAULT_VOICE_PLACEHOLDER


def test_whatsapp_media_that_arrives_in_chunks_is_read_whole():
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="t", phone_number_id="1")

    class _Meta(_Resp):
        async def json(self):
            return {"url": "https://cdn.example/media"}

    bot._http_session = SimpleNamespace(
        get=lambda url, **kwargs: _Resp(OGG) if url.endswith("/media") else _Meta(b""))
    assert _run(bot._download_media("9", max_bytes=1000)) == OGG
    assert _run(bot._download_media("9", max_bytes=len(OGG))) == OGG
    # One byte over the cap is refused, however small the chunks are.
    assert _run(bot._download_media("9", max_bytes=len(OGG) - 1)) is None


def test_slack_audio_that_arrives_in_chunks_is_read_whole(monkeypatch):
    import aiohttp

    from praisonai_bot.bots import _media
    from praisonai_bot.bots.slack import SlackBot

    class _Client:
        def __init__(self, **kwargs):
            pass

        def get(self, url, **kwargs):
            return _Resp(OGG)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    monkeypatch.setattr(aiohttp, "ClientSession", _Client)
    monkeypatch.setattr(_media, "is_safe_url", lambda url: True)
    seen = []

    def _transcribe(path, **kwargs):
        with open(path, "rb") as audio:
            seen.append(audio.read())
        return "spoken"

    event = {"files": [{"mimetype": "audio/ogg", "url_private": "https://files.example/a", "name": "a.ogg"}]}
    with patch.object(_stt, "transcribe_media_path", _transcribe):
        bot = SlackBot(token="x", app_token="y")
        bot.enable_stt()
        assert _run(bot._transcribe_audio(event)) == "spoken"
    assert seen == [OGG]
