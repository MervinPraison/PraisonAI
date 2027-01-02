"""Sessions of the command line tools, kept across restarts.

Codex, Gemini, Grok and AtomCode give a conversation an id of their own and
report it in their JSON output. Only that id can be resumed; the session id of
the agent means nothing to the tool. Claude Code takes the id it is given, and
what is kept is that it has opened a conversation under it.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None

try:
    import msvcrt as _msvcrt
except ImportError:
    _msvcrt = None

logger = logging.getLogger(__name__)

_STORE_FILENAME = "cli_backend_sessions.json"
_STORE_LOCK = threading.Lock()

# Transient, transport, rate-limit, and authentication failures must NEVER evict
# a persisted backend session ID.
_TRANSIENT_OR_AUTH_RE = re.compile(
    r"(?:\b(?:401|403|429|500|502|503|504)\b|"
    r"\brate\s+limit(?:ed|ing)?\b|"
    r"\btoo\s+many\s+requests\b|"
    r"\btime(?:d)?\s*out\b|"
    r"\bconnection\b|"
    r"\bnetwork\b|"
    r"\bunauthorized\b|"
    r"\bauthentication\b|"
    r"\bapi\s+key\b|"
    r"\btoken\s+expired\b|"
    r"\bsession\s+token\b|"
    r"\bservice\s+unavailable\b)",
    re.IGNORECASE,
)

# Explicit missing/nonexistent/expired/deleted/unknown session-ID phrasing only.
_STALE_SESSION_PATTERNS = (
    re.compile(r"\bno\s+(?:such\s+)?(?:session|thread|conversation)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:session|thread|conversation)(?:\s+id)?"
        r"(?:\s+['\"`]?(?!token\b)[\w.:-]+['\"`]?)?\s+"
        r"(?:was\s+|is\s+|has\s+been\s+|has\s+)?"
        r"(?:not\s+found|does\s+not\s+exist|doesn't\s+exist|expired|invalid|unknown|missing|gone|deleted|closed|archived)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:cannot\s+find|could\s+not\s+find|unable\s+to\s+find|failed\s+to\s+find|"
        r"invalid|unknown|expired|missing|deleted|nonexistent|non-existent)\s+"
        r"(?:the\s+)?(?:session|thread|conversation)(?:\s+id)?\b(?!\s+token\b)",
        re.IGNORECASE,
    ),
)


def _resolve_store_path() -> Path:
    """Resolve the JSON file storing CLI backend session mappings."""
    data_dir_env = (os.environ.get("PRAISONAI_DATA_DIR") or "").strip()
    if data_dir_env:
        base = Path(data_dir_env).expanduser()
    else:
        raw_home = os.environ.get("PRAISONAI_HOME")
        env_home = (raw_home or "").strip()
        if env_home:
            base = Path(env_home).expanduser()
        elif raw_home is not None:
            base = Path.home() / ".praisonai"
        else:
            try:
                from praisonaiagents.paths import get_data_dir

                base = get_data_dir()
            except Exception:
                base = Path.home() / ".praisonai"
    return base / _STORE_FILENAME


@contextmanager
def _store_lock(path: Path, *, create_dir: bool = False) -> Iterator[None]:
    """Serialize store access across threads and (best-effort) across processes."""
    with _STORE_LOCK:
        lock_file = None
        locked = False
        try:
            parent = path.parent
            if create_dir:
                parent.mkdir(parents=True, exist_ok=True)
            if parent.is_dir():
                lock_path = parent / f".{path.name}.lock"
                if _fcntl is not None:
                    lock_file = open(lock_path, "a+", encoding="utf-8")
                    _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_EX)
                    locked = True
                elif _msvcrt is not None:
                    lock_file = open(lock_path, "a+b")
                    if lock_file.tell() == 0:
                        lock_file.write(b"\0")
                        lock_file.flush()
                    lock_file.seek(0)
                    _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_LOCK, 1)
                    locked = True
        except OSError as exc:
            logger.debug("Skipping cross-process lock for %s: %s", path, exc)
            if lock_file is not None:
                try:
                    lock_file.close()
                except OSError as close_exc:
                    logger.debug("Failed to close lock file for %s: %s", path, close_exc)
                lock_file = None
                locked = False
        try:
            yield
        finally:
            if lock_file is not None:
                try:
                    if locked:
                        if _fcntl is not None:
                            _fcntl.flock(lock_file.fileno(), _fcntl.LOCK_UN)
                        elif _msvcrt is not None:
                            lock_file.seek(0)
                            _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_UNLCK, 1)
                except OSError as exc:
                    logger.debug("Failed to unlock session store %s: %s", path, exc)
                try:
                    lock_file.close()
                except OSError as exc:
                    logger.debug("Failed to close session store lock %s: %s", path, exc)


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
        try:
            os.chmod(tmp_path, 0o600)
        except OSError as exc:
            logger.debug("Failed to chmod temporary session store %s: %s", tmp_path, exc)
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
    if _TRANSIENT_OR_AUTH_RE.search(message):
        return False
    if any(pattern.search(message) for pattern in _STALE_SESSION_PATTERNS):
        return True
    if tool_id:
        escaped = re.escape(str(tool_id))
        id_stale_re = re.compile(
            rf"(?:(?<!\w){escaped}(?!\w)['\"`]?[\s:,]+(?:was\s+|is\s+|has\s+been\s+|has\s+)?"
            rf"(?:not\s+found|does\s+not\s+exist|doesn't\s+exist|expired|invalid|unknown|missing|gone|deleted)\b|"
            rf"\b(?:no\s+such|cannot\s+find|could\s+not\s+find|unable\s+to\s+find|"
            rf"unknown|invalid|expired|missing|deleted)\s+['\"`]?(?<!\w){escaped}(?!\w))",
            re.IGNORECASE,
        )
        if id_stale_re.search(message):
            return True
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
        self._evicted: set[str] = set()

    def _path(self) -> Path:
        return self._store_path or _resolve_store_path()

    def to_resume(self, session: Any) -> Optional[str]:
        """The tool's own id to go on with, or None to start a new conversation."""
        tool_id = self.lookup(session)
        if tool_id is None and session and session.session_id and getattr(session, "is_resume", False):
            logger.warning(
                "Session %r was evicted; starting a fresh backend conversation."
                if self.was_forgotten(session)
                else "Session %r not found; starting a fresh backend conversation.",
                session.session_id,
            )
        return tool_id

    def lookup(self, session: Any) -> Optional[str]:
        """The id kept for ``session``, or None."""
        if not session or not session.session_id or self.was_forgotten(session):
            return None
        sid = str(session.session_id)
        tool_id = self._ids.get(sid)
        if tool_id is None:
            path = self._path()
            with _store_lock(path, create_dir=False):
                persisted = _load_store(path).get(self._backend, {})
            tool_id = persisted.get(sid)
            if tool_id is not None:
                self._ids[sid] = tool_id
        return tool_id

    def was_forgotten(self, session: Any) -> bool:
        """True after ``forget``, until a new id is kept for ``session``."""
        return str(session.session_id) in self._evicted

    def remember(self, session: Any, reply: Tuple[str, Optional[str]]) -> str:
        """Keep the id of ``reply`` (answer, tool id) for the next turn; return the answer."""
        content, tool_id = reply
        if tool_id and session and session.session_id:
            sid = str(session.session_id)
            tid = str(tool_id)
            self._evicted.discard(sid)
            self._ids[sid] = tid
            path = self._path()
            with _store_lock(path, create_dir=True):
                data = _load_store(path)
                bucket = data.setdefault(self._backend, {})
                if bucket.get(sid) != tid:
                    bucket[sid] = tid
                    _save_store(path, data)
        return content.strip()

    def forget(self, session: Any, *, expected_id: Optional[str] = None) -> bool:
        """Evict the backend id bound to ``session`` from both memory and disk.

        When ``expected_id`` is given, only evicts if the stored mapping still
        matches ``expected_id`` so a newer replacement id is never clobbered.
        """
        sid = session if isinstance(session, str) else getattr(session, "session_id", None)
        if not sid:
            return False
        sid = str(sid)
        expected = str(expected_id) if expected_id is not None else None
        removed = False

        current_mem = self._ids.get(sid)
        if current_mem is not None and (expected is None or current_mem == expected):
            self._ids.pop(sid, None)
            removed = True

        path = self._path()
        disk_has_other = False
        with _store_lock(path, create_dir=False):
            data = _load_store(path)
            bucket = data.get(self._backend)
            if isinstance(bucket, dict) and sid in bucket:
                if expected is None or bucket.get(sid) == expected:
                    del bucket[sid]
                    if not bucket:
                        data.pop(self._backend, None)
                    _save_store(path, data)
                    removed = True
                else:
                    disk_has_other = True

        if (removed or expected is None) and not disk_has_other:
            self._evicted.add(sid)
        return removed


class FolderSessions:
    """For a tool that keeps each conversation with the folder that it was started in."""

    def __init__(self, backend: str) -> None:
        self._backend = backend
        self._folders: Dict[str, ToolSessions] = {}

    def here(self, cwd: Optional[str] = None) -> ToolSessions:
        """The sessions of ``cwd``, by default the folder of the process."""
        folder = os.path.realpath(cwd or os.getcwd())
        return self._folders.setdefault(folder, ToolSessions(f"{self._backend}:{folder}"))
