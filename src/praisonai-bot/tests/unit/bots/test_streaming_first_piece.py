"""The first piece of a streamed answer comes as FIRST_TOKEN and must be shown."""

import asyncio
from types import SimpleNamespace

from praisonaiagents.streaming.events import StreamEvent, StreamEventType

from praisonai_bot.bots._streaming import DraftStreamer, StreamingConfig, StreamingMode
from praisonai_bot.gateway.server import WebSocketGateway

EVENTS = [
    StreamEvent(type=StreamEventType.FIRST_TOKEN),  # a time mark without text
    StreamEvent(type=StreamEventType.FIRST_TOKEN, content="Hmm. ", is_reasoning=True),
    StreamEvent(type=StreamEventType.FIRST_TOKEN, content="The answer "),
    StreamEvent(type=StreamEventType.DELTA_TEXT, content="is forty-two"),
]


def test_the_chat_preview_starts_with_the_first_piece():
    shown = []

    class Bot:
        platform = "telegram"

        async def send_message(self, channel_id, text, **kwargs):
            shown.append(text)
            return SimpleNamespace(message_id="1")

        async def edit_message(self, channel_id, message_id, text, **kwargs):
            shown.append(text)

    async def main():
        streamer = DraftStreamer(Bot(), "1", config=StreamingConfig(
            mode=StreamingMode.DRAFT, min_interval=0, min_delta=1))
        await streamer.start()
        for event in EVENTS:
            await streamer.on_event(event)
            await asyncio.sleep(0.05)
        await streamer.abort()

    asyncio.run(main())
    assert [text.strip() for text in shown[1:]] == ["The answer", "The answer is forty-two"]


def test_websocket_clients_get_the_whole_answer():
    sent = []

    async def main():
        gateway = WebSocketGateway()

        async def deliver(session, client_id, event):
            sent.append((event.to_dict()["type"], event.data["content"]))

        gateway._deliver_stream_event = deliver
        pending = []
        relay = gateway._make_stream_relay(
            "c", SimpleNamespace(session_id="s", agent_id="a"), pending)
        for event in EVENTS:
            relay(event)
        await asyncio.gather(*map(asyncio.wrap_future, pending))

    asyncio.run(main())
    assert sent == [("reasoning_stream", "Hmm. "), ("token_stream", "The answer "),
                    ("token_stream", "is forty-two")]
