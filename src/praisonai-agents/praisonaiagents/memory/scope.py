"""The person a gateway turn belongs to, for long-term memory.

A gateway that recognises one person across platforms binds their id for the
turn (in a shared group session, the group's id). It applies to every agent in the turn, sub-agents included, and wins over
``MemoryConfig.user_id``; pass ``metadata={"user_id": ...}`` to write elsewhere.
``FileMemory`` keeps one directory per instance and does not filter by user.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_TURN_USER: ContextVar[Optional[str]] = ContextVar("praisonai_turn_memory_user_id", default=None)


def get_memory_user_id(config: Any = None) -> Optional[str]:
    """Return the turn's memory user id, else ``config.user_id``."""
    return _TURN_USER.get() or getattr(config, "user_id", None)


@contextmanager
def memory_user_scope(user_id: Optional[str]) -> Iterator[None]:
    """Bind ``user_id`` in this context; ``None`` or ``""`` changes nothing."""
    token = _TURN_USER.set(str(user_id) if user_id else _TURN_USER.get())
    try:
        yield
    finally:
        _TURN_USER.reset(token)
