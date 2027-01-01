"""Unit tests for long-reply file-upload fallback across bot adapters, streaming,
and outbox delivery (Issue #9117)."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.bots import BotConfig, PlatformCapabilities
from praisonai_bot.bots._chunk import should_upload_as_file
from praisonai_bot.bots._outbound_media import deliver_long_reply_as_file
from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


# ---------------------------------------------------------------------------
# 1. Pure decision helper: should_upload_as_file
# ---------------------------------------------------------------------------


class TestShouldUploadAsFile:
    def test_disabled_when_max_split_messages_is_zero(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=0)
        assert should_upload_as_file(["a"] * 20, caps) is False

    def test_disabled_when_supports_media_is_false(self):
        caps = PlatformCapabilities(supports_media=False, max_split_messages=3)
        assert should_upload_as_file(["a"] * 10, caps) is False

    def test_false_when_chunks_at_or_below_cap(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=4)
        assert should_upload_as_file(["a"] * 3, caps) is False
        assert should_upload_as_file(["a"] * 4, caps) is False

    def test_true_when_chunks_exceed_cap(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=4)
        assert should_upload_as_file(["a"] * 5, caps) is True

    def test_false_when_enabled_flag_is_false(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=2)
        assert should_upload_as_file(["a"] * 10, caps, enabled=False) is False

    def test_explicit_override_takes_precedence(self):
        caps = PlatformCapabilities(supports_media=True, max_split_messages=8)
        assert should_upload_as_file(["a"] * 4, caps, max_split_messages=3) is True
        assert should_upload_as_file(["a"] * 20, caps, max_split_messages=0) is False

    def test_none_caps_returns_false(self):
        assert should_upload_as_file(["a"] * 10, None) is False


# ---------------------------------------------------------------------------
# 2. DRY upload helper: deliver_long_reply_as_file
# ---------------------------------------------------------------------------


class TestDeliverLongReplyAsFile:
    @pytest.mark.asyncio
    async def test_uploads_utf8_markdown_and_cleans_up_tempdir(self):
        recorded = {}

        class _Adapter:
            async def send_media(self, channel_id, path, *, caption=None, thread_id=None):
                with open(path, "r", encoding="utf-8") as fh:
                    recorded["body"] = fh.read()
                recorded["channel_id"] = channel_id
                recorded["path"] = path
                recorded["basename"] = os.path.basename(path)
                recorded["caption"] = caption
                recorded["thread_id"] = thread_id

        caps = PlatformCapabilities(
            supports_media=True, max_file_size_mb=10, max_split_messages=4
        )
        ok = await deliver_long_reply_as_file(
            _Adapter(),
            "chan-1",
            "# Heading\n\nHello 🌍",
            chunks_count=12,
            caps=caps,
            thread_id="t-42",
        )

        assert ok is True
        assert recorded["channel_id"] == "chan-1"
        assert recorded["basename"] == "reply.md"
        assert recorded["body"] == "# Heading\n\nHello 🌍"
        assert recorded["caption"] == "Full reply attached (12 parts)."
        assert recorded["thread_id"] == "t-42"
        assert not os.path.exists(recorded["path"])
        assert not os.path.exists(os.path.dirname(recorded["path"]))

    @pytest.mark.asyncio
    async def test_oversize_reply_returns_false_without_uploading(self):
        send_media = AsyncMock()
        adapter = SimpleNamespace(send_media=send_media)
        caps = PlatformCapabilities(supports_media=True, max_file_size_mb=1)
        huge_text = "x" * (1024 * 1024 + 10)

        ok = await deliver_long_reply_as_file(
            adapter, "chan-1", huge_text, chunks_count=300, caps=caps
        )

        assert ok is False
        send_media.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_upload_exception_logs_warning_and_returns_false(self, caplog):
        seen_paths = []

        class _FailingAdapter:
            async def send_media(self, channel_id, path, *, caption=None):
                seen_paths.append(path)
                raise RuntimeError("upload boom")

        with caplog.at_level(logging.WARNING):
            ok = await deliver_long_reply_as_file(
                _FailingAdapter(), "chan-1", "long text", chunks_count=10
            )

        assert ok is False
        assert len(seen_paths) == 1
        assert not os.path.exists(seen_paths[0])
        assert any("falling back" in rec.message for rec in caplog.records)

    @pytest.mark.asyncio
    async def test_adapter_without_media_primitive_returns_false(self):
        adapter = SimpleNamespace(platform="plain")
        ok = await deliver_long_reply_as_file(
            adapter, "chan-1", "long text", chunks_count=10
        )
        assert ok is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure_return",
        [
            False,
            SimpleNamespace(ok=False, error="rejected"),
            SimpleNamespace(status="failed", error="rejected"),
        ],
    )
    async def test_send_media_failure_return_values_return_false_and_fallback(
        self, failure_return
    ):
        from praisonaiagents.bots import SendResult
        from praisonai_bot.bots._outbound_media import deliver_media_to_adapter

        class _RejectingAdapter:
            async def send_media(self, channel_id, path, *, caption=None):
                return failure_return

        ok_long = await deliver_long_reply_as_file(
            _RejectingAdapter(), "chan-1", "long text", chunks_count=10
        )
        assert ok_long is False

        # Real core SendResult(ok=False) must also be treated as failure.
        class _SendResultFailedAdapter:
            async def send_media(self, channel_id, path, *, caption=None):
                return SendResult(ok=False, error="quota exceeded")

        assert (
            await deliver_long_reply_as_file(
                _SendResultFailedAdapter(), "chan-1", "long text", chunks_count=10
            )
            is False
        )

        # Direct deliver_media_to_adapter must also report False (not True).
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".md") as fh:
            fh.write("hello")
            fh.flush()
            ok_direct = await deliver_media_to_adapter(
                _RejectingAdapter(), "chan-1", fh.name
            )
        assert ok_direct is False

    @pytest.mark.asyncio
    async def test_post_upload_tempdir_cleanup_error_returns_true_without_fallback(
        self, monkeypatch, tmp_path, caplog
    ):
        import tempfile

        class _CleanupFailingTempDir:
            def __init__(self, *args, **kwargs):
                self._dir = tmp_path / "locked_bot_reply"
                self._dir.mkdir(exist_ok=True)

            def __enter__(self):
                return str(self._dir)

            def __exit__(self, exc_type, exc, tb):
                raise PermissionError("file handle locked")

        monkeypatch.setattr(tempfile, "TemporaryDirectory", _CleanupFailingTempDir)
        uploads = []

        class _Adapter:
            async def send_media(self, channel_id, path, *, caption=None):
                uploads.append((channel_id, caption))
                return True

        with caplog.at_level(logging.WARNING):
            ok = await deliver_long_reply_as_file(
                _Adapter(), "chan-1", "long reply body", chunks_count=12
            )

        assert ok is True
        assert len(uploads) == 1
        assert any("cleanup failed" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# 3. DraftStreamer.finalize()
# ---------------------------------------------------------------------------


class TestDraftStreamerLongReplyFileFallback:
    @pytest.mark.asyncio
    async def test_uploads_as_file_and_deletes_placeholder_after_confirm(self):
        events = []

        async def send_media(channel_id, path, *, caption=None, thread_id=None):
            with open(path, "r", encoding="utf-8") as fh:
                events.append(("upload", channel_id, fh.read(), caption, thread_id))

        async def delete_message(channel_id, message_id):
            events.append(("delete", channel_id, message_id))
            return True

        adapter = SimpleNamespace(
            capabilities={"live_edit": True, "text_limit": 20},
            platform_capabilities=PlatformCapabilities(
                max_message_length=20,
                supports_edit=True,
                supports_delete=True,
                supports_media=True,
                max_split_messages=3,
            ),
            send_message=AsyncMock(return_value={"message_id": "draft-1"}),
            edit_message=AsyncMock(),
            delete_message=delete_message,
            send_media=send_media,
        )

        streamer = DraftStreamer(
            adapter=adapter,
            channel_id="C1",
            config=StreamingConfig(mode=StreamingMode.DRAFT),
            platform="telegram",
            thread_id="T7",
        )
        await streamer.start()
        long_reply = "\n\n".join(f"Paragraph {i} content" for i in range(6))

        delivered = await streamer.finalize(long_reply)

        assert delivered is True
        # Upload must happen BEFORE placeholder deletion.
        assert [e[0] for e in events] == ["upload", "delete"]
        assert events[0][2] == long_reply
        assert events[0][4] == "T7"
        assert events[1] == ("delete", "C1", "draft-1")
        # Placeholder was the only text send_message call; no follow-on chunk spam.
        assert adapter.send_message.await_count == 1
        adapter.edit_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_edits_placeholder_to_note_when_delete_unsupported(self):
        uploaded = []

        async def send_media(channel_id, path, *, caption=None):
            uploaded.append(caption)

        adapter = SimpleNamespace(
            capabilities={"live_edit": True, "text_limit": 20},
            platform_capabilities=PlatformCapabilities(
                max_message_length=20,
                supports_edit=True,
                supports_delete=False,
                supports_media=True,
                max_split_messages=3,
            ),
            send_message=AsyncMock(return_value={"message_id": "draft-2"}),
            edit_message=AsyncMock(),
            delete_message=AsyncMock(),
            send_media=send_media,
        )

        streamer = DraftStreamer(
            adapter=adapter,
            channel_id="C2",
            config=StreamingConfig(mode=StreamingMode.DRAFT),
            platform="slack",
        )
        await streamer.start()
        long_reply = "\n\n".join(f"Paragraph {i} content" for i in range(6))

        delivered = await streamer.finalize(long_reply)

        assert delivered is True
        assert len(uploaded) == 1
        adapter.delete_message.assert_not_awaited()
        adapter.edit_message.assert_awaited_once_with("C2", "draft-2", uploaded[0])
        assert adapter.send_message.await_count == 1

    @pytest.mark.asyncio
    async def test_failed_upload_falls_back_to_chunks_without_deleting_placeholder(self):
        adapter = SimpleNamespace(
            capabilities={"live_edit": True, "text_limit": 20},
            platform_capabilities=PlatformCapabilities(
                max_message_length=20,
                supports_edit=True,
                supports_delete=True,
                supports_media=True,
                max_split_messages=3,
            ),
            send_message=AsyncMock(return_value={"message_id": "draft-3"}),
            edit_message=AsyncMock(),
            delete_message=AsyncMock(return_value=True),
            send_media=AsyncMock(side_effect=RuntimeError("upload failed")),
        )

        streamer = DraftStreamer(
            adapter=adapter,
            channel_id="C3",
            config=StreamingConfig(mode=StreamingMode.DRAFT),
            platform="telegram",
        )
        await streamer.start()
        long_reply = "\n\n".join(f"Paragraph {i} content" for i in range(6))

        delivered = await streamer.finalize(long_reply)

        assert delivered is True
        adapter.delete_message.assert_not_awaited()
        edited = adapter.edit_message.await_args.args[2]
        follow_ons = [c.args[1] for c in adapter.send_message.await_args_list[1:]]
        assert len(follow_ons) >= 4
        assert "".join([edited, *follow_ons]).replace("\n", "") == long_reply.replace("\n", "")


# ---------------------------------------------------------------------------
# 4. Built-in adapters: Telegram, Discord, Slack & DeliveryRouter._send_outbox
# ---------------------------------------------------------------------------


class TestBuiltInAdaptersLongReplyFileFallback:
    def test_builtin_adapters_declare_supports_media_and_ceiling(self):
        from praisonai_bot.bots.discord import DiscordBot
        from praisonai_bot.bots.slack import SlackBot
        from praisonai_bot.bots.telegram import TelegramBot

        for cls in (TelegramBot, DiscordBot, SlackBot):
            caps = cls.default_capabilities()
            assert caps.supports_media is True, f"{cls.__name__} missing supports_media=True"
            assert caps.max_split_messages == 8, f"{cls.__name__} unexpected max_split_messages"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reply_to", [None, 7])
    async def test_telegram_preserves_reply_reference_above_ceiling(self, reply_to):
        from praisonai_bot.bots.telegram import TelegramBot

        bot = TelegramBot.__new__(TelegramBot)
        bot.config = BotConfig(token="123:synthetic", max_message_length=20)
        send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
        uploaded = []

        async def send_document(**kwargs):
            uploaded.append(
                {
                    "chat_id": kwargs["chat_id"],
                    "body": kwargs["document"].read().decode("utf-8"),
                    "caption": kwargs.get("caption"),
                    "thread_id": kwargs.get("message_thread_id"),
                }
            )
            return SimpleNamespace(message_id=99)

        bot._application = SimpleNamespace(
            bot=SimpleNamespace(send_message=send_message, send_document=send_document)
        )
        bot._outbound_backoff = None
        bot._outbound_dlq = None

        text = "\n\n".join(f"Section {i:02d} text here" for i in range(12))
        await bot._send_long_message(
            chat_id=42, text=text, reply_to=reply_to, message_thread_id=88,
        )

        if reply_to is not None:
            assert uploaded == []
            assert send_message.await_count > 8
            assert send_message.await_args_list[0].kwargs["reply_to_message_id"] == reply_to
            assert all(
                "reply_to_message_id" not in call.kwargs
                for call in send_message.await_args_list[1:]
            )
            assert all(
                call.kwargs["message_thread_id"] == 88
                for call in send_message.await_args_list
            )
            return

        assert len(uploaded) == 1
        assert uploaded[0]["chat_id"] == 42
        assert uploaded[0]["body"] == text
        assert uploaded[0]["thread_id"] == 88
        assert "Full reply attached" in uploaded[0]["caption"]
        send_message.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_telegram_send_long_message_falls_back_to_chunks_on_upload_error(self):
        from praisonai_bot.bots.telegram import TelegramBot

        bot = TelegramBot.__new__(TelegramBot)
        bot.config = BotConfig(token="123:synthetic", max_message_length=20)
        send_message = AsyncMock(return_value=SimpleNamespace(message_id=1))
        send_document = AsyncMock(side_effect=RuntimeError("telegram upload 500"))
        bot._application = SimpleNamespace(
            bot=SimpleNamespace(send_message=send_message, send_document=send_document)
        )
        bot._outbound_backoff = None
        bot._outbound_dlq = None

        text = "\n\n".join(f"Section {i:02d} text here" for i in range(10))
        await bot._send_long_message(chat_id=42, text=text)

        send_document.assert_awaited_once()
        assert send_message.await_count >= 9
        reconstructed = "".join(c.kwargs["text"] for c in send_message.await_args_list)
        assert reconstructed.replace("\n", "") == text.replace("\n", "")

    @pytest.mark.asyncio
    async def test_discord_send_long_message_uploads_file_and_falls_back(self):
        from praisonai_bot.bots.discord import DiscordBot

        bot = DiscordBot.__new__(DiscordBot)
        bot.config = BotConfig(token="x", max_message_length=20)
        bot._outbound_backoff = None
        bot._outbound_dlq = None
        uploaded = []

        async def send_media(channel_id, path, *, caption=None, thread_id=None):
            with open(path, "r", encoding="utf-8") as fh:
                uploaded.append((channel_id, fh.read(), caption))

        bot.send_media = send_media
        channel = SimpleNamespace(id=555, send=AsyncMock(return_value=SimpleNamespace(id=1)))
        text = "\n\n".join(f"Paragraph {i:02d} text" for i in range(12))

        await bot._send_long_message(channel, text)

        assert len(uploaded) == 1
        assert uploaded[0][0] == "555"
        assert uploaded[0][1] == text
        channel.send.assert_not_awaited()

        # Now fail upload and confirm fallback to text chunks with zero text loss.
        bot.send_media = AsyncMock(side_effect=RuntimeError("discord upload failed"))
        await bot._send_long_message(channel, text)
        assert channel.send.await_count >= 9
        reconstructed = "".join(c.args[0] for c in channel.send.await_args_list)
        assert reconstructed.replace("\n", "") == text.replace("\n", "")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("route", ["direct", "handler", "stream"])
    async def test_discord_preserves_reply_reference_above_ceiling(self, route):
        from praisonai_bot.bots.discord import DiscordBot

        class ShortDiscordBot(DiscordBot):
            @property
            def capabilities(self):
                return {**super().capabilities, "text_limit": 20}

        bot = ShortDiscordBot.__new__(ShortDiscordBot)
        bot.config = BotConfig(token="test", max_message_length=20)
        bot._outbound_resilience_ready = True
        bot._outbound_backoff = None
        bot._outbound_dlq = None
        native = SimpleNamespace(id=99, edit=AsyncMock(), delete=AsyncMock())
        channel = SimpleNamespace(
            id=555,
            send=AsyncMock(return_value=native),
            fetch_message=AsyncMock(return_value=native),
        )
        bot._client = SimpleNamespace(get_channel=lambda _id: channel)
        bot.send_media = AsyncMock()
        reference = object()
        text = "\n\n".join(f"Paragraph {i:02d} text" for i in range(12))

        if route == "direct":
            result = await bot.send_message("555", text, reference=reference)
            assert result.message_id == "99"
        elif route == "handler":
            await bot._send_long_message(channel, text, reference=reference)
        else:
            question = SimpleNamespace(id=7, to_reference=lambda **kwargs: reference)
            streamer = DraftStreamer(
                adapter=bot,
                channel_id="555",
                config=StreamingConfig(mode=StreamingMode.DRAFT),
                platform="discord",
                **bot._reply_senders(question),
            )
            await streamer.start()
            assert await streamer.finalize(text)
            native.edit.assert_awaited_once()
            native.delete.assert_not_awaited()

        bot.send_media.assert_not_awaited()
        assert channel.send.await_count > 8
        assert channel.send.await_args_list[0].kwargs["reference"] is reference
        assert all("reference" not in call.kwargs for call in channel.send.await_args_list[1:])

    @pytest.mark.asyncio
    async def test_slack_send_long_message_uploads_file_and_falls_back(self):
        from praisonai_bot.bots.slack import SlackBot

        bot = SlackBot.__new__(SlackBot)
        bot.config = BotConfig(token="xoxb-test", max_message_length=20)
        bot._outbound_backoff = None
        bot._outbound_dlq = None
        uploads = []

        async def files_upload_v2(**kwargs):
            with open(kwargs["file"], "r", encoding="utf-8") as fh:
                uploads.append(
                    {
                        "channel": kwargs["channel"],
                        "body": fh.read(),
                        "title": kwargs["title"],
                        "comment": kwargs.get("initial_comment"),
                        "thread_ts": kwargs.get("thread_ts"),
                    }
                )

        bot._client = SimpleNamespace(files_upload_v2=files_upload_v2)
        say = AsyncMock()
        text = "\n\n".join(f"Section {i:02d} text here" for i in range(12))

        await bot._send_long_message(say, text, thread_ts="1700.001", channel_id="C123")

        assert len(uploads) == 1
        assert uploads[0]["channel"] == "C123"
        assert uploads[0]["body"] == text
        assert uploads[0]["title"] == "reply.md"
        assert uploads[0]["thread_ts"] == "1700.001"
        say.assert_not_awaited()

        # Upload failure falls back cleanly to chunked say() calls.
        bot._client = SimpleNamespace(
            files_upload_v2=AsyncMock(side_effect=RuntimeError("slack upload failed"))
        )
        await bot._send_long_message(say, text, thread_ts="1700.001", channel_id="C123")
        assert say.await_count >= 9
        reconstructed = "".join(c.kwargs["text"] for c in say.await_args_list)
        assert reconstructed.replace("\n", "") == text.replace("\n", "")

    @pytest.mark.asyncio
    async def test_delivery_router_send_outbox_uploads_file_above_ceiling(self):
        from praisonai_bot.bots.delivery import DeliveryRouter

        uploaded = []

        class _OutboxBot:
            platform_capabilities = PlatformCapabilities(
                max_message_length=20,
                supports_media=True,
                max_split_messages=3,
            )

            async def send_media(self, channel_id, path, *, caption=None, thread_id=None):
                with open(path, "r", encoding="utf-8") as fh:
                    uploaded.append((channel_id, fh.read(), caption, thread_id))

        bot = _OutboxBot()
        router = DeliveryRouter(SimpleNamespace(get_bot=lambda *a, **k: bot, list_bots=lambda: []))
        payload = {}
        checkpoints = []

        async def checkpoint(p):
            checkpoints.append(dict(p))

        send = AsyncMock()
        text = "\n\n".join(f"Part {i:02d} content here" for i in range(6))

        ok = await router._send_outbox(
            bot, send, None, (payload, checkpoint), "C99", text, thread_id="TH1"
        )

        assert ok is True
        assert len(uploaded) == 1
        assert uploaded[0][0] == "C99"
        assert uploaded[0][1] == text
        assert uploaded[0][3] == "TH1"
        assert payload["chunks_sent"] == len(payload["chunks"])
        send.assert_not_awaited()
