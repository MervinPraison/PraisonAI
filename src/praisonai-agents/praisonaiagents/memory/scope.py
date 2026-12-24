"""Per-turn memory user scope.

A gateway that resolves one person across platforms binds that identity for
the turn so long-term memory reads and writes share one namespace. Unbound
(the default), the agent's configured ``MemoryConfig.user_id`` applies.

The bound id applies to every agent that runs in the turn, sub-agents included,
and takes precedence over their own ``MemoryConfig.user_id``. To write to a
shared scope from inside such a turn, pass ``metadata={"user_id": ...}``.

Backends that filter by user (``Memory`` and its adapters) honour the scope.
``FileMemory`` keeps one directory per instance and does not filter by user.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

_TURN_MEMORY_USER_ID: ContextVar[Optional[str]] = ContextVar(
    "praisonai_turn_memory_user_id", default=None
)


def get_memory_user_id(config: Any = None) -> Optional[str]:
    """Return the turn-bound memory user id, else ``config.user_id``."""
    return _TURN_MEMORY_USER_ID.get() or getattr(config, "user_id", None)


@contextmanager
def memory_user_scope(user_id: Optional[str]) -> Iterator[None]:
    """Scope memory reads/writes in this context to ``user_id``.

    ``None`` or ``""`` leaves the current scope unchanged.
    """
    if not user_id:
        yield
        return
    token = _TURN_MEMORY_USER_ID.set(str(user_id))
    try:
        yield
    finally:
        _TURN_MEMORY_USER_ID.reset(token)
