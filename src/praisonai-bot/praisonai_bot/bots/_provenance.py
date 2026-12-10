"""Provenance of proactive deliveries (Issue #7163).

A scheduled report or push message reaches a user with no inbound trigger.
When the user later replies to or quotes it, the inbound adapter must be able
to tell "this quote is one of my own earlier reports" apart from "this is what
the user is asking for now", so the core ``BotMessage.prompt_text`` can frame
the referent as a past delivery instead of a fresh instruction.

Delivery paths do not surface the platform message id, so deliveries are
recorded by a normalised digest of their text (letters and digits only, case
folded — robust to Markdown rendering and whitespace changes). A quote matches
when it is the whole delivery or a substantial span of it (long reports may be
chunked into several platform messages). The store is in-process, bounded per
chat and across chats, and thread-safe.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from typing import Deque, Tuple

_MAX_PER_CHAT = 32
_MAX_CHATS = 1024
_MAX_TEXT_CHARS = 20000
# A partial quote shorter than this must match a delivery exactly, so a short
# common phrase cannot be mistaken for a span of an earlier report.
_MIN_SPAN_CHARS = 16

_lock = threading.Lock()
_deliveries: "OrderedDict[Tuple[str, str], Deque[Tuple[str, str]]]" = OrderedDict()


def _normalise(text: str) -> str:
    return "".join(ch for ch in str(text or "").casefold() if ch.isalnum())


def _key(platform: str, chat_id: str) -> Tuple[str, str]:
    return (str(platform or "").lower(), str(chat_id or ""))


def record_proactive_delivery(
    platform: str, chat_id: str, text: str, source: str = "scheduled",
) -> None:
    """Remember that ``text`` was proactively delivered to ``platform:chat_id``."""
    norm = _normalise(text)[:_MAX_TEXT_CHARS]
    if not norm or not chat_id:
        return
    key = _key(platform, chat_id)
    with _lock:
        entries = _deliveries.get(key)
        if entries is None:
            entries = deque(maxlen=_MAX_PER_CHAT)
            _deliveries[key] = entries
        else:
            _deliveries.move_to_end(key)
        entries.append((norm, source or "proactive"))
        while len(_deliveries) > _MAX_CHATS:
            _deliveries.popitem(last=False)


def lookup_proactive_source(platform: str, chat_id: str, quoted_text: str) -> str:
    """Return the provenance (``"scheduled"``/``"proactive"``) of a quote, or ``""``."""
    norm = _normalise(quoted_text)
    if not norm or not chat_id:
        return ""
    with _lock:
        entries = list(_deliveries.get(_key(platform, chat_id), ()))
    for delivered, source in reversed(entries):
        if norm == delivered or (len(norm) >= _MIN_SPAN_CHARS and norm in delivered):
            return source
    return ""


def clear_proactive_deliveries() -> None:
    """Forget every recorded delivery (tests and restarts)."""
    with _lock:
        _deliveries.clear()
