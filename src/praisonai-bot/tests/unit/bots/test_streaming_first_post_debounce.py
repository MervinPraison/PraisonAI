"""DraftStreamer first-post debounce and preview dwell (issue #7483).

``stream_min_initial_chars`` holds back the first draft post so fast turns
send one final message and never an empty "thinking" placeholder.
``stream_min_preview_dwell_ms`` keeps a posted preview visible before the
final edit replaces it. Both default to 0 (unchanged behaviour).
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonai_bot.bots import _streaming
from praisonai_bot.bots._config_schema import StreamingConfigSchema
from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


def _adapter():
    adapter = AsyncMock()
    adapter.capabilities = {}
    adapter._outbound_redactor = None
    adapter.send_message = AsyncMock(return_value={"message_id": "m1"})
    adapter.edit_message = AsyncMock(return_value=None)
    adapter.delete_message = AsyncMock(return_value=True)
    return adapter


def _delta(text):
    return StreamEvent(type=StreamEventType.DELTA_TEXT, content=text)


@pytest.mark.asyncio
async def test_default_posts_placeholder_immediately():
    adapter = _adapter()
    streamer = DraftStreamer(adapter, "c", StreamingConfig(mode=StreamingMode.DRAFT))
    assert await streamer.start() == "m1"
    adapter.send_message.assert_awaited_once_with("c", "🤔 Thinking...")


@pytest.mark.asyncio
async def test_fast_turn_sends_single_final_message():
    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_initial_chars=30)
    streamer = DraftStreamer(adapter, "c", cfg)

    assert await streamer.start() == ""
    await streamer.on_event(_delta("Hi"))
    assert adapter.send_message.await_count == 0

    assert await streamer.finalize("Hi there") is True
    adapter.send_message.assert_awaited_once_with("c", "Hi there")
    adapter.edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_threshold_posts_content_then_final_edits_it():
    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_initial_chars=10)
    streamer = DraftStreamer(adapter, "c", cfg)
    await streamer.start()

    await streamer.on_event(_delta("Hello wonderful world"))
    await streamer._update_task

    adapter.send_message.assert_awaited_once_with("c", "Hello wonderful world")
    assert await streamer.finalize("Hello wonderful world!") is True
    adapter.edit_message.assert_awaited_with("c", "m1", "Hello wonderful world!")
    assert adapter.send_message.await_count == 1


@pytest.mark.asyncio
async def test_tokens_buffered_during_first_post_are_counted_as_new():
    started = asyncio.Event()
    release = asyncio.Event()
    adapter = _adapter()

    async def send(channel_id, text):
        started.set()
        await release.wait()
        return {"message_id": "m1"}

    adapter.send_message.side_effect = send
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_initial_chars=5, min_delta=5)
    streamer = DraftStreamer(adapter, "c", cfg)
    streamer._current_min_interval = 0
    await streamer.start()
    await streamer.on_event(_delta("first"))
    first_post = streamer._update_task
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        await streamer.on_event(_delta(" second"))
    finally:
        release.set()
        await first_post

    await streamer.on_event(_delta("!"))
    await streamer._update_task

    adapter.send_message.assert_awaited_once_with("c", "first")
    adapter.edit_message.assert_awaited_once_with("c", "m1", "first second!")


@pytest.mark.asyncio
async def test_abort_before_first_post_deletes_nothing():
    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_initial_chars=30)
    streamer = DraftStreamer(adapter, "c", cfg)
    await streamer.start()
    await streamer.abort()
    adapter.send_message.assert_not_awaited()
    adapter.delete_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_abort_after_deferred_post_deletes_posted_draft():
    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_initial_chars=5)
    streamer = DraftStreamer(adapter, "c", cfg)
    await streamer.start()
    await streamer.on_event(_delta("enough text"))
    await streamer.abort()  # waits for the in-flight first post
    adapter.delete_message.assert_awaited_once_with("c", "m1")


@pytest.mark.asyncio
async def test_preview_dwell_delays_final_edit(monkeypatch):
    slept = []

    async def _fake_sleep(seconds):
        slept.append(seconds)

    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, stream_min_preview_dwell_ms=1200)
    streamer = DraftStreamer(adapter, "c", cfg)
    await streamer.start()
    monkeypatch.setattr(_streaming.asyncio, "sleep", _fake_sleep)
    await streamer.finalize("done")

    assert slept and 0 < slept[0] <= 1.2
    adapter.edit_message.assert_awaited_with("c", "m1", "done")


@pytest.mark.asyncio
async def test_no_dwell_by_default(monkeypatch):
    slept = []

    async def _fake_sleep(seconds):
        slept.append(seconds)

    adapter = _adapter()
    streamer = DraftStreamer(adapter, "c", StreamingConfig(mode=StreamingMode.DRAFT))
    await streamer.start()
    monkeypatch.setattr(_streaming.asyncio, "sleep", _fake_sleep)
    await streamer.finalize("done")
    assert slept == []


def test_yaml_parsing_through_schema():
    raw = {"mode": "draft", "stream_min_initial_chars": 30, "stream_min_preview_dwell_ms": 1200}
    cfg = StreamingConfig.from_dict(StreamingConfigSchema(**raw).model_dump())
    assert cfg.stream_min_initial_chars == 30
    assert cfg.stream_min_preview_dwell_ms == 1200

    defaults = StreamingConfig.from_dict({"mode": "draft"})
    assert defaults.stream_min_initial_chars == 0
    assert defaults.stream_min_preview_dwell_ms == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("recoverable", [False, True])
async def test_failed_preview_never_replays_but_final_delivery_can(recoverable):
    from praisonai_bot.bots._resilience import BackoffPolicy, deliver_with_retry

    parked = AsyncMock()
    adapter = _adapter()

    async def send(channel, text):
        return await deliver_with_retry(
            AsyncMock(side_effect=RuntimeError("offline")),
            policy=BackoffPolicy(max_attempts=1),
            is_recoverable=lambda exc: recoverable,
            parked_store=parked,
            reply_data={"channel_id": channel, "reply_text": text},
        )

    adapter.send_message = send
    streamer = DraftStreamer(adapter, "c", StreamingConfig(mode=StreamingMode.DRAFT))
    with pytest.raises(RuntimeError, match="offline"):
        await streamer.start()
    parked.enqueue_outbound.assert_not_awaited()
    with pytest.raises(RuntimeError, match="offline"):
        await send("c", "final")
    parked.enqueue_outbound.assert_awaited_once()
    assert parked.enqueue_outbound.await_args.kwargs["reply_text"] == "final"


@pytest.mark.asyncio
async def test_tokens_buffered_during_an_edit_count_toward_next_delta():
    adapter = _adapter()
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_delta=5, min_interval=0)
    streamer = DraftStreamer(adapter, "c", cfg)
    await streamer.start()

    async def edit(channel_id, message_id, text):
        if text == "first":
            await streamer.on_event(_delta(" second"))

    adapter.edit_message.side_effect = edit
    await streamer.on_event(_delta("first"))
    await streamer._update_task
    await streamer.on_event(_delta("!"))
    await streamer._update_task
    adapter.edit_message.assert_awaited_with("c", "m1", "first second!")
