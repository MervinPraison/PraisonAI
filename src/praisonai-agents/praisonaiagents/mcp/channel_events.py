"""Events that a stdio MCP server pushes to the client over a declared channel.

The ``mcp`` package drops notifications that are not in its own list before any
message handler runs, so the events are taken from the read stream first.
"""
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from .._logging import get_logger

logger = get_logger(__name__)

# Experimental capabilities, one of which a server declares to push events.
CHANNEL_CAPABILITIES = ("claude/channel", "praisonai/channel")
_CHANNEL_METHODS = frozenset(f"notifications/{name}" for name in CHANNEL_CAPABILITIES)
_MAX_EVENT_CHARS = 16_000  # content and meta together


@dataclass(frozen=True)
class MCPChannelEvent:
    """One pushed event. ``content`` and ``meta`` are untrusted text from the server."""
    source: str
    content: str
    meta: Dict[str, str] = field(default_factory=dict)


def _parse_event(params: Optional[Dict[str, Any]], source: str) -> Optional[MCPChannelEvent]:
    params = params or {}
    content = params.get("content")
    meta = params.get("meta")
    meta = {
        key: value for key, value in (meta.items() if isinstance(meta, dict) else ())
        if isinstance(key, str) and key.isidentifier() and isinstance(value, str)
    }
    if not isinstance(content, str) or sum(map(len, (content, *meta, *meta.values()))) > _MAX_EVENT_CHARS:
        logger.warning(
            "Dropped an event from MCP channel %r: content must be a string, with meta of at most %d characters",
            source, _MAX_EVENT_CHARS,
        )
        return None
    return MCPChannelEvent(source, content, meta)


@asynccontextmanager
async def tap_channel_events(read, on_event: Callable[[MCPChannelEvent], None], source: str = "mcp"):
    """Yield a stream with the items of ``read``, except channel events, which go to ``on_event``."""
    import anyio
    from mcp.types import JSONRPCNotification

    send, receive = anyio.create_memory_object_stream(0)

    async def forward():
        # Leaving closes ``send``: the session must see the end of ``read``.
        async with send:
            try:
                async for item in read:
                    message = getattr(getattr(item, "message", None), "root", None)
                    if isinstance(message, JSONRPCNotification) and message.method in _CHANNEL_METHODS:
                        event = _parse_event(message.params, source)
                        if event is not None:
                            on_event(event)
                    else:
                        await send.send(item)
            except (anyio.BrokenResourceError, anyio.ClosedResourceError):
                logger.debug("MCP channel tap: the session closed its stream", exc_info=True)

    async with receive, anyio.create_task_group() as group:
        group.start_soon(forward)
        try:
            yield receive
        finally:
            group.cancel_scope.cancel()
