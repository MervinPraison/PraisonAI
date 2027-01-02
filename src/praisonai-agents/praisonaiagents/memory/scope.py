"""The person a gateway turn belongs to, for long-term memory.

A gateway that recognises one person across platforms binds their id for the
turn (in a shared group session, the group's id). It applies to every agent in the turn, sub-agents included, and wins over
``MemoryConfig.user_id``; pass ``metadata={"user_id": ...}`` to write elsewhere.
``FileMemory`` keeps one directory per instance and does not filter by user.
"""

import re
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, Optional

_TURN_USER: ContextVar[Optional[str]] = ContextVar("praisonai_turn_memory_user_id", default=None)


def get_memory_user_id(config: Any = None) -> Optional[str]:
    """Return the turn's memory user id, else ``config.user_id``."""
    return _TURN_USER.get() or getattr(config, "user_id", None)


_AUTO_ID = re.compile(r"agent-[0-9a-f]{12}")  # for stored records, which hold the bare text


class _GeneratedUserId(str):
    """An id made by :func:`new_agent_user_id`; a user who is named in the same form is not one."""


def new_agent_user_id() -> str:
    """An id for the store of an agent that names no user; it is new for each ``Agent``."""
    return _GeneratedUserId(f"agent-{uuid.uuid4().hex[:12]}")


def names_no_user(owner: Any) -> bool:
    """Whether ``owner`` is none, or an id made for an agent."""
    return not owner or bool(_AUTO_ID.fullmatch(str(owner)))


class _NoNamedUser:
    """Equal to the owner of a record that no user was named for: none, or an id made for an agent."""

    def __eq__(self, owner: Any) -> bool:
        return names_no_user(owner)


def get_store_scope(store: Any) -> Dict[str, Any]:
    """Search arguments for a search of ``store`` that names nobody.

    A store that belongs to a user is searched for that user. The store of an
    agent without a ``user_id`` may be a file that the caller shares between
    agents or keeps for the next run: what such agents stored is found, the
    records of a named user are not.
    """
    user_id = getattr(store, "_default_user_id", None)
    if not user_id:
        return {}
    if isinstance(user_id, _GeneratedUserId):
        return {"metadata_filter": {"user_id": _NoNamedUser()}}
    return {"user_id": user_id}


@contextmanager
def memory_user_scope(user_id: Optional[str]) -> Iterator[None]:
    """Bind ``user_id`` in this context; ``None`` or ``""`` changes nothing."""
    token = _TURN_USER.set(str(user_id) if user_id else _TURN_USER.get())
    try:
        yield
    finally:
        _TURN_USER.reset(token)
