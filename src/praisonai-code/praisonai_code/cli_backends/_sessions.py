"""Sessions of the Codex, Gemini and Grok command line tools.

Each tool gives its conversation an id of its own and reports it in its JSON
output. Only that id can be resumed; the session id of the agent means nothing
to the tool.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_STORE_FILENAME = "cli_backend_sessions.json"
_STORE_LOCK = threading.Lock()

_STALE_SESSION_PATTERNS = (
    re.compile(r"\bno\s+(?:such\s+)?(?:session|thread|conversation)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:session|thread|conversation)\b.{0,80}\b"
        r"(?:not\s+found|does\s+not\s+exist|doesn't\s+exist|expired|invalid|unknown|missing|gone|deleted|closed|archived)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:not\s+found|does\s+not\s+exist|doesn't\s+exist|expired|invalid|unknown|missing|gone|deleted|"
        r"cannot\s+find|could\s+not\s+find|unable\s+to\s+find|failed\s+to\s+find|failed\s+to\s+load|"
        r"failed\s+to\s+resume|cannot\s+resume|could\s+not\s+resume|unable\s+to\s+resume)\b"
        r".{0,80}\b(?:session|thread|conversation|resume)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bresume\b.{0,40}\b(?:failed|invalid|not\s+found|expired|unknown|does\s+not\s+exist)\b",
        re.IGNORECASE,
    ),
)
_STALE_ID_HINTS = (
    "not found",
    "does not exist",
    "doesn't exist",
    "expired",
    "invalid",
    "unknown",
    "missing",
    "gone",
    "deleted",
    "no such",
)


def _resolve_store_path() -> Path:
    """Resolve the JSON file storing CLI backend session mappings."""
    data_dir_env = os.environ.get("PRAISONAI_DATA_DIR")
    if data_dir_env:
        base = Path(data_dir_env).expanduser()
    else:
        try:
            from praisonaiagents.paths import get_data_dir

            base = get_data_dir()
        except Exception:
            env_home = os.environ.get("PRAISONAI_HOME")
            base = Path(env_home).expanduser() if env_home else Path.home() / ".praisonai"
    return base / _STORE_FILENAME


def _load_store(path: Path) -> Dict[str, Dict[str, str]]:
    """Load persisted backend session mappings, returning an empty dict on error."""
    try:
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Failed to load CLI backend sessions from %s: %s", path, exc)
        return {}
    if not isinstance(raw, dict):
        logger.warning("Ignoring malformed CLI backend session store at %s", path)
        return {}
    cleaned: Dict[str, Dict[str, str]] = {}
    for backend, mapping in raw.items():
        if isinstance(backend, str) and isinstance(mapping, dict):
            cleaned[backend] = {
                str(sid): str(tid)
                for sid, tid in mapping.items()
                if isinstance(sid, str) and isinstance(tid, str) and sid and tid
            }
    return cleaned


def _save_store(path: Path, data: Dict[str, Dict[str, str]]) -> None:
    """Atomically write backend session mappings, logging a warning on failure."""
    tmp_path: Optional[str] = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            json.dump(data, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except (OSError, ValueError, TypeError) as exc:
        logger.warning("Failed to persist CLI backend sessions to %s: %s", path, exc)
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError as exc:
                logger.debug("Failed to remove temporary session store %s: %s", tmp_path, exc)


def is_stale_session_error(message: str, tool_id: Optional[str] = None) -> bool:
    """Return True when a backend error indicates a dead or expired session ID."""
    if not message:
        return False
    if any(pattern.search(message) for pattern in _STALE_SESSION_PATTERNS):
        return True
    if tool_id and tool_id in message:
        lowered = message.lower()
        return any(hint in lowered for hint in _STALE_ID_HINTS)
    return False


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

    def __init__(
        self,
        backend: str = "default",
        *,
        store_path: Optional[Path] = None,
    ) -> None:
        self._backend = backend or "default"
        self._store_path = Path(store_path) if store_path is not None else None
        self._ids: Dict[str, str] = {}

    def _path(self) -> Path:
        return self._store_path or _resolve_store_path()

    def to_resume(self, session: Any) -> Optional[str]:
        """The tool's own id to go on with, or None to start a new conversation."""
        if session and session.session_id and getattr(session, "is_resume", False):
            sid = str(session.session_id)
            tool_id = self._ids.get(sid)
            if tool_id is None:
                with _STORE_LOCK:
                    persisted = _load_store(self._path()).get(self._backend, {})
                tool_id = persisted.get(sid)
                if tool_id is not None:
                    self._ids[sid] = tool_id
            if tool_id is None:
                logger.warning(
                    "Session %r not found; starting a fresh backend conversation.",
                    session.session_id,
                )
            return tool_id
        return None

    def remember(self, session: Any, reply: Tuple[str, Optional[str]]) -> str:
        """Keep the id of ``reply`` (answer, tool id) for the next turn; return the answer."""
        content, tool_id = reply
        if tool_id and session and session.session_id:
            sid = str(session.session_id)
            tid = str(tool_id)
            self._ids[sid] = tid
            with _STORE_LOCK:
                path = self._path()
                data = _load_store(path)
                bucket = data.setdefault(self._backend, {})
                if bucket.get(sid) != tid:
                    bucket[sid] = tid
                    _save_store(path, data)
        return content.strip()

    def forget(self, session: Any) -> bool:
        """Evict the backend id bound to ``session`` from both memory and disk."""
        sid = session if isinstance(session, str) else getattr(session, "session_id", None)
        if not sid:
            return False
        sid = str(sid)
        removed = self._ids.pop(sid, None) is not None
        with _STORE_LOCK:
            path = self._path()
            if path.exists():
                data = _load_store(path)
                bucket = data.get(self._backend)
                if isinstance(bucket, dict) and sid in bucket:
                    del bucket[sid]
                    if not bucket:
                        data.pop(self._backend, None)
                    _save_store(path, data)
                    removed = True
        return removed
