"""Outbound delivery mirror for bot sessions.

W1 — When a bot pushes a message via ``Bot.send_message()`` (notifications,
scheduled deliveries, cross-platform replies), this module appends a
``{"mirror": True}`` entry to the user's session so the next inbound turn
carries that context. The entry's role records true authorship (#5928):
agent-authored text is an ``assistant`` turn; non-agent text (command stdout,
system notices) is a labelled ``user`` turn so the model never believes it
said something it did not.

Standalone helper — designed to be safe to call from any context (sync
handler, async coroutine, cron job, scheduled delivery). Errors are
swallowed and logged: a mirror failure must never break the outbound
delivery itself.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# @claude: No module-level lock here by design.
# A process-wide _mirror_lock = threading.RLock() would serialise mirror_to_session()
# calls across ALL BotSessionManager instances — slow disk I/O for one bot would
# block mirrors for every other bot in the process.
# Lock ownership belongs to the caller (passed via the optional ``lock`` param),
# or a fresh per-call RLock is created as fallback — scoped to one call only.


def mirror_to_session(
    session_mgr: Any,
    user_id: str,
    message_text: str,
    source_label: str = "delivery",
    metadata: Optional[dict] = None,
    lock: Optional[threading.RLock] = None,
    authored_by: str = "agent",
) -> bool:
    """Append a mirror entry to ``user_id``'s session history.

    Parameters
    ----------
    session_mgr
        A ``BotSessionManager``-shaped object that exposes
        ``_storage_key(user_id)``, ``_load_history(user_id)``, and
        ``_save_history(user_id, history)``. Any object with these three
        methods is acceptable (duck-typed, no Protocol required).
    user_id
        Raw platform user id. Will be passed through the manager's
        identity resolver if one is configured.
    message_text
        The outbound message text to mirror.
    source_label
        Free-form tag identifying the source of the delivery
        (e.g. ``"cron"``, ``"web"``, ``"cross_platform"``).
    metadata
        Optional extra metadata to merge into the mirror entry.
    authored_by
        ``"agent"`` (default) mirrors the text as an ``assistant`` turn.
        Anything else (e.g. ``"external"`` for command stdout or system
        notices) mirrors it as a ``user`` turn prefixed with
        ``[source_label]`` — inbound context the agent received, not
        something it said.

    Returns
    -------
    bool
        ``True`` on success, or when the save has been started on the running
        event loop. ``False`` if anything went wrong. Errors are logged at
        WARN level and never raised.
    """
    if not message_text:
        return False

    try:
        # Verify that session_mgr is a compatible BotSessionManager-shaped
        # object by probing its _storage_key method (duck-typing check).
        session_mgr._storage_key(user_id)
    except Exception as e:
        logger.warning("mirror: storage_key failed: %s", e)
        return False

    if authored_by == "agent":
        role, content = "assistant", message_text
    else:
        role, content = "user", f"[{source_label}] {message_text}"
    entry: dict = {
        "role": role,
        "content": content,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mirror": True,
        "mirror_source": source_label,
    }
    if metadata:
        # Filter out reserved fields to preserve entry invariants
        _reserved = {"role", "content", "timestamp", "mirror", "mirror_source"}
        entry.update({k: v for k, v in metadata.items() if k not in _reserved})

    # Check if the session manager has a thread-safe mirror method
    # This allows the session manager to handle synchronization properly
    # with its internal asyncio locks.
    if hasattr(session_mgr, '_add_mirror_entry_sync'):
        try:
            return session_mgr._add_mirror_entry_sync(user_id, entry)
        except Exception as e:
            logger.warning("mirror: _add_mirror_entry_sync failed: %s", e)
            return False
    
    # Fallback: session manager has no _add_mirror_entry_sync.
    # Use the caller-supplied lock, or a fresh per-call RLock — never a global.
    logger.warning(
        "mirror_to_session using fallback synchronization - "
        "session manager should implement _add_mirror_entry_sync for better safety"
    )
    _call_lock = lock if lock is not None else threading.RLock()
    with _call_lock:
        try:
            # Load current history
            history = list(session_mgr._load_history(user_id))
            history.append(entry)
            
            # Save updated history atomically within the lock
            session_mgr._save_history(user_id, history)
            
        except Exception as e:
            logger.warning("mirror: save_history failed: %s", e)
            return False

    return True


def coalesce_mirror_turns(history: list) -> list:
    """Merge a mirror entry into an adjacent same-role plain-text turn.

    Back-to-back deliveries (or a delivery right after the agent's own reply)
    leave consecutive same-role turns, which strict-alternation providers
    reject. Only pairs involving a ``mirror`` entry are merged, so ordinary
    history is passed through untouched.
    """
    out: list = []
    for msg in history:
        prev = out[-1] if out else None
        if (
            prev is not None
            and isinstance(msg, dict)
            and (msg.get("mirror") or prev.get("mirror"))
            and msg.get("role") == prev.get("role")
            and msg.get("role") in ("user", "assistant")
            and isinstance(msg.get("content"), str)
            and isinstance(prev.get("content"), str)
            and not msg.get("tool_calls")
            and not prev.get("tool_calls")
        ):
            out[-1] = {**prev, "content": f"{prev['content']}\n\n{msg['content']}"}
            continue
        out.append(msg)
    return out


def fold_trailing_user_mirror(history: list, prompt):
    """Fold a trailing ``user`` mirror into the inbound ``prompt``.

    The agent appends the current prompt as a ``user`` turn, so a history
    ending in an external-delivery mirror would otherwise send two ``user``
    turns in a row. Returns ``(history, prompt)``; unchanged when no fold
    applies.
    """
    last = history[-1] if history else None
    if (
        isinstance(prompt, str)
        and isinstance(last, dict)
        and last.get("mirror")
        and last.get("role") == "user"
        and isinstance(last.get("content"), str)
    ):
        return history[:-1], f"{last['content']}\n\n{prompt}"
    return history, prompt


__all__ = ["mirror_to_session", "coalesce_mirror_turns", "fold_trailing_user_mirror"]
