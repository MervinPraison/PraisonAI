"""Tests for the native "stream-is-the-message" contract (issue #6895).

When an adapter declares ``PlatformCapabilities.draft_stream_is_message`` the
streamed message IS the delivered reply: frames must be prefix-stable (settled
lines only, no ellipsis) and the final reconciles by edit, never by a duplicate
send. Adapters without the flag keep the edit-reconcile behaviour.
"""

import asyncio

from praisonaiagents.bots import PlatformCapabilities, verify_capability_contract
from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode


class _Adapter:
    def __init__(self, native=True, text_limit=0, fail_edits=0):
        self.capabilities = {"live_edit": True, "text_limit": text_limit}
        self.platform_capabilities = PlatformCapabilities(
            supports_edit=True, draft_stream_is_message=native
        )
        self.sent, self.edits = [], []
        self._fail_edits = fail_edits

    async def send_message(self, channel_id, content):
        self.sent.append(content)
        return {"message_id": "m1"}

    async def edit_message(self, channel_id, message_id, content):
        if self._fail_edits:
            self._fail_edits -= 1
            raise RuntimeError("edit failed")
        self.edits.append(content)


def _streamer(adapter):
    cfg = StreamingConfig(mode=StreamingMode.DRAFT, min_interval=0, min_delta=10**9)
    return DraftStreamer(adapter, "c", cfg)


async def _feed(s, *tokens):
    for tok in tokens:
        await s.on_event(StreamEvent(type=StreamEventType.DELTA_TEXT, content=tok))
        await s._perform_update()


def test_capability_defaults_off_round_trips_and_requires_edit():
    assert PlatformCapabilities().draft_stream_is_message is False
    caps = PlatformCapabilities(draft_stream_is_message=True)
    assert PlatformCapabilities.from_dict(caps.to_dict()).draft_stream_is_message is True

    class _Unbacked:
        platform_capabilities = PlatformCapabilities(draft_stream_is_message=True)

    assert any("draft_stream_is_message" in v for v in verify_capability_contract(_Unbacked()))


def test_native_frames_are_prefix_stable_and_hold_the_tail():
    adapter = _Adapter(text_limit=20)

    async def run():
        s = _streamer(adapter)
        await s.start()
        await _feed(s, "line one", "\nline t", "wo\n", "and a very long third line\n")

    asyncio.run(run())
    assert adapter.edits[0] == "line one"  # "line t" held back
    assert all(b.startswith(a) for a, b in zip(adapter.edits, adapter.edits[1:]))
    assert not any(e.endswith("...") for e in adapter.edits)
    assert all(len(e) <= 20 for e in adapter.edits)
    assert len(adapter.edits) == len(set(adapter.edits))  # no repeated snapshot


def test_native_non_prefix_frame_is_skipped():
    adapter = _Adapter()

    async def run():
        s = _streamer(adapter)
        await s.start()
        await _feed(s, "alpha\n")
        s._content_buffer = "rewritten\n"  # simulate a reflow
        await s._perform_update()

    asyncio.run(run())
    assert adapter.edits == ["alpha"]


def test_native_final_reconciles_by_edit_not_second_send():
    adapter = _Adapter()

    async def run():
        s = _streamer(adapter)
        await s.start()
        await _feed(s, "partial\n")
        adapter._fail_edits = 1  # first final edit fails, retry lands
        return await s.finalize("partial\nfinal answer")

    assert asyncio.run(run()) is True
    assert adapter.sent == ["🤔 Thinking..."]  # only the placeholder
    assert adapter.edits[-1] == "partial\nfinal answer"


def test_native_sealed_stream_holding_final_is_not_resent():
    adapter = _Adapter()

    async def run():
        s = _streamer(adapter)
        await s.start()
        await _feed(s, "done\n")
        adapter._fail_edits = 2
        return await s.finalize("done")

    assert asyncio.run(run()) is True
    assert adapter.sent == ["🤔 Thinking..."]


def test_without_flag_edit_reconcile_is_unchanged():
    adapter = _Adapter(native=False, fail_edits=0)

    async def run():
        s = _streamer(adapter)
        await s.start()
        await _feed(s, "half typed")
        adapter._fail_edits = 1
        return await s.finalize("half typed answer")

    assert asyncio.run(run()) is True
    assert adapter.edits == ["half typed"]  # tail not held; single edit attempt
    assert adapter.sent == ["🤔 Thinking...", "half typed answer"]
