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


def test_signal_group_streams_todos_before_final_reply():
    from unittest.mock import AsyncMock
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    bot = SignalBot(account="+15550000000")
    bot.set_agent(object())
    bot.send_message = AsyncMock()
    bot.configure_streaming(StreamingConfig(mode=StreamingMode.PROGRESS, min_interval=0))

    async def chat(agent, user_id, content, **kwargs):
        await kwargs["stream_callback"](StreamEvent(
            type=StreamEventType.TODO_UPDATED,
            metadata={"todos": [{"task": "Gather", "status": "pending"}]},
        ))
        return "final reply"

    bot._session.chat = chat
    _run(bot._handle_envelope({"envelope": {
        "source": "+15559999999",
        "dataMessage": {"message": "hello", "groupInfo": {"groupId": "group"}},
    }}))
    calls = bot.send_message.await_args_list
    assert len(calls) == 2
    assert "Gather" in calls[0].args[1]
    assert calls[1].args[1] == "final reply"
    assert all(call.kwargs["group"] is True for call in calls)


def test_cancelled_signal_turn_discards_pending_progress():
    from unittest.mock import AsyncMock
    import pytest
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
    from praisonaiagents.streaming.events import StreamEvent, StreamEventType

    bot = SignalBot(account="+15550000000")
    bot.set_agent(object())
    bot.send_message = AsyncMock()
    bot.configure_streaming(StreamingConfig(mode=StreamingMode.PROGRESS, min_interval=60))

    async def chat(agent, user_id, content, **kwargs):
        callback = kwargs["stream_callback"]
        await callback(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "first", "status": "pending"}],
        }))
        await asyncio.sleep(0)
        await callback(StreamEvent(type=StreamEventType.TODO_UPDATED, metadata={
            "todos": [{"task": "late", "status": "pending"}],
        }))
        raise asyncio.CancelledError()

    bot._session.chat = chat
    with pytest.raises(asyncio.CancelledError):
        _run(bot._handle_envelope({"envelope": {
            "source": "+15559999999",
            "dataMessage": {"message": "hello", "groupInfo": {"groupId": "group"}},
        }}))
    bot.send_message.assert_awaited_once()
    assert "first" in bot.send_message.await_args.args[1]


def test_signal_progress_failure_does_not_park_but_final_reply_does():
    from unittest.mock import AsyncMock
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots._resilience import BackoffPolicy

    class FailingRequest:
        async def __aenter__(self):
            raise ValueError("send failed")

        async def __aexit__(self, *args):
            return False

    async def run():
        bot = SignalBot(account="+15550000000")
        bot._http_session = SimpleNamespace(post=lambda *args, **kwargs: FailingRequest())
        bot._rate_limiter = SimpleNamespace(acquire=AsyncMock())
        bot._outbound_resilience_ready = True
        bot._outbound_backoff = BackoffPolicy(max_attempts=1)
        bot._outbound_dlq = SimpleNamespace(enqueue_outbound=AsyncMock())
        results = await asyncio.gather(
            bot.send_message("group", "progress", group=True, _progress=True),
            bot.send_message("group", "final", group=True),
            return_exceptions=True,
        )
        assert all(isinstance(result, ValueError) for result in results)
        bot._outbound_dlq.enqueue_outbound.assert_awaited_once()
        assert bot._outbound_dlq.enqueue_outbound.await_args.kwargs["reply_text"] == "final"

    asyncio.run(run())


def test_signal_progress_does_not_inherit_unlimited_retries():
    from unittest.mock import AsyncMock, MagicMock
    import pytest
    from praisonai_bot.bots.signal import SignalBot
    from praisonai_bot.bots._resilience import BackoffPolicy

    class FailingRequest:
        async def __aenter__(self):
            raise RuntimeError("HTTP 503")

        async def __aexit__(self, *args):
            return False

    async def run():
        bot = SignalBot(account="+15550000000")
        post = MagicMock(return_value=FailingRequest())
        bot._http_session = SimpleNamespace(post=post)
        bot._rate_limiter = SimpleNamespace(acquire=AsyncMock())
        bot._outbound_resilience_ready = True
        bot._outbound_backoff = BackoffPolicy(max_attempts=0)
        bot._outbound_dlq = SimpleNamespace(enqueue_outbound=AsyncMock())
        with pytest.raises(RuntimeError, match="503"):
            await asyncio.wait_for(bot.send_message("group", "progress", _progress=True), timeout=1)
        assert post.call_count == 1
        assert bot._outbound_backoff.max_attempts == 0
        bot._outbound_dlq.enqueue_outbound.assert_not_awaited()

    asyncio.run(run())
