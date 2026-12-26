"""Conversion of database rows to sessions and messages, shared by the SQL conversation stores."""

import json
from typing import Any

from .base import ConversationMessage, ConversationSession

SESSION_COLUMNS = ("session_id", "user_id", "agent_id", "name", "state", "metadata", "created_at", "updated_at")
MESSAGE_COLUMNS = ("id", "session_id", "role", "content", "tool_calls", "tool_call_id", "metadata", "created_at")


def _decode_json(value: Any) -> Any:
    """Decode a JSON column: text, bytes (some drivers) or an already-decoded object."""
    if isinstance(value, (str, bytes, bytearray)):
        return json.loads(value) if value else None
    return value


def session_from_row(row: Any) -> ConversationSession:
    """Build a session from a row that is read by column name."""
    return ConversationSession(
        session_id=row["session_id"],
        user_id=row["user_id"],
        agent_id=row["agent_id"],
        name=row["name"],
        state=_decode_json(row["state"]),
        metadata=_decode_json(row["metadata"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def message_from_row(row: Any) -> ConversationMessage:
    """Build a message from a row that is read by column name."""
    return ConversationMessage(
        id=row["id"],
        session_id=row["session_id"],
        role=row["role"],
        content=row["content"],
        tool_calls=_decode_json(row["tool_calls"]),
        tool_call_id=row["tool_call_id"],
        metadata=_decode_json(row["metadata"]),
        created_at=row["created_at"],
    )
