"""Sessions of the Codex, Gemini and Grok command line tools.

Each tool gives its conversation an id of its own and reports it in its JSON
output. Only that id can be resumed; the session id of the agent means nothing
to the tool.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def json_objects(output: str) -> List[Dict[str, Any]]:
    """The JSON objects in ``output``: one object, or one per line."""
    try:
        found = [json.loads(output)]
    except ValueError:
        found = []
        for line in output.splitlines():
            try:
                found.append(json.loads(line))
            except ValueError:
                continue  # a log line between the events
    return [item for item in found if isinstance(item, dict)]


def reported_error(output: str) -> Optional[str]:
    """The last error that the tool wrote as JSON, or None."""
    for item in reversed(json_objects(output)):
        error = item.get("error") or (item if item.get("type") == "error" else None)
        message = error.get("message") if isinstance(error, dict) else error
        if message:
            return str(message)
    return None


def with_option(args: List[str], name: str, value: str) -> List[str]:
    """``args`` with ``name value`` instead of any earlier value of ``name``."""
    kept, skip = [], False
    for arg in args:
        if skip:
            skip = False
        elif arg == name:
            skip = True
        elif not arg.startswith(name + "="):
            kept.append(arg)
    return [*kept, name, value]


class ToolSessions:
    """Which conversation of the tool belongs to which session of the agent."""

    def __init__(self) -> None:
        self._ids: Dict[str, str] = {}

    def to_resume(self, session: Any) -> Optional[str]:
        """The tool's own id to go on with, or None to start a new conversation."""
        if session and session.session_id and getattr(session, "is_resume", False):
            tool_id = self._ids.get(session.session_id)
            if tool_id is None:
                logger.warning(
                    "Session %r not found in memory; starting a fresh backend conversation.",
                    session.session_id,
                )
            return tool_id
        return None

    def remember(self, session: Any, reply: Tuple[str, Optional[str]]) -> str:
        """Keep the id of ``reply`` (answer, tool id) for the next turn; return the answer."""
        content, tool_id = reply
        if tool_id and session and session.session_id:
            self._ids[session.session_id] = str(tool_id)
        return content.strip()
