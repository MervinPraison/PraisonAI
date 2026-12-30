"""
Audit log hook for PraisonAI agents.

Records every tool call to an append-only JSONL file.
Integrates with PraisonAI's AFTER_TOOL hook event.

Zero overhead when not enabled — all imports are local.
"""
import functools
import json
import logging
import os
import threading
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

try:  # POSIX only; on Windows we fall back to the in-process lock alone.
    import fcntl
except ImportError:  # pragma: no cover - platform dependent
    fcntl = None

logger = logging.getLogger(__name__)


@contextmanager
def _file_lock(fh):
    """Hold an exclusive advisory lock on ``fh`` so appends from multiple
    processes (e.g. ``gunicorn -w N``) sharing one audit file never interleave.
    """
    if fcntl is None:
        yield
        return
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

_DEFAULT_LOG_PATH = os.path.expanduser("~/.praisonai/audit.jsonl")

_DEFAULT_SENSITIVE_KEYS = frozenset({
    "api_key", "apikey", "authorization", "auth", "password", "passwd",
    "secret", "token", "access_token", "refresh_token", "bearer",
    "x-api-key", "openai_api_key", "anthropic_api_key", "cookie",
    "tokens", "passwords", "secrets", "api_keys", "access_tokens", "refresh_tokens",
})
_REDACTED = "***REDACTED***"


def _default_redactor(
    obj: Any,
    sensitive: frozenset = _DEFAULT_SENSITIVE_KEYS,
    _active: Optional[set] = None,
    redact_text: Optional[Callable[[str], str]] = None,
) -> Any:
    """Redact tool data and bound traversal of nested containers."""
    if redact_text is not None and isinstance(obj, str):
        return redact_text(obj)
    if not isinstance(obj, (dict, list, tuple)):
        return obj
    active = set() if _active is None else _active
    identity = id(obj)
    if identity in active or len(active) >= 100:
        return _REDACTED
    active.add(identity)
    try:
        if isinstance(obj, dict):
            redacted = {}
            next_suffix = {}
            for key, value in obj.items():
                cleaned_key = key
                if redact_text is not None and isinstance(key, str):
                    cleaned_key = redact_text(key)
                    if cleaned_key != key:
                        suffix = next_suffix.get(cleaned_key, 2)
                        candidate = cleaned_key
                        while candidate in obj or candidate in redacted:
                            candidate = f"{cleaned_key}_{suffix}"
                            suffix += 1
                        next_suffix[cleaned_key] = suffix
                        cleaned_key = candidate
                redacted[cleaned_key] = (
                    _REDACTED if isinstance(key, str) and key.lower() in sensitive
                    # A number of tokens is a count, unless the caller's own list names it.
                    and not (sensitive is _DEFAULT_SENSITIVE_KEYS and key.lower() == "tokens"
                             and isinstance(value, (int, float)))
                    else _default_redactor(value, sensitive, active, redact_text)
                )
            return redacted
        values = [_default_redactor(v, sensitive, active, redact_text) for v in obj]
        if isinstance(obj, tuple):
            return type(obj)._make(values) if hasattr(obj, "_fields") else tuple(values)
        return values
    finally:
        active.remove(identity)


class AuditLogHook:
    """
    Writes an append-only JSONL audit log of all agent tool calls.

    Each line is a JSON object with: timestamp, session_id, agent_name,
    tool_name, tool_input, execution_time_ms, and optional tool_output.

    Example:
        >>> audit = AuditLogHook(log_path="~/.praisonai/audit.jsonl")
        >>> hook_fn = audit.create_after_tool_hook()
        >>> from praisonaiagents.hooks import add_hook
        >>> add_hook("after_tool", hook_fn)
    """

    def __init__(
        self,
        log_path: Optional[str] = None,
        include_output: bool = False,
        max_output_chars: int = 500,
        redactor: Optional[Callable[[Any], Any]] = _default_redactor,
        sensitive_keys: Optional[frozenset] = None,
    ):
        """
        Args:
            log_path: Path to the JSONL audit log file.
                      Defaults to ~/.praisonai/audit.jsonl.
            include_output: Whether to include tool output in the log.
                            Default False to keep log compact.
            max_output_chars: Maximum characters of tool output to log
                              (only used when include_output=True).
            redactor: Callable applied to tool input, tool errors and included output.
                      Defaults to the built-in key-name redactor.
                      Pass None to disable redaction.
            sensitive_keys: Override the denylist of key names to redact.
        """
        self._log_path = os.path.expanduser(log_path or _DEFAULT_LOG_PATH)
        self._include_output = include_output
        self._max_output_chars = max_output_chars
        self._sensitive_keys = sensitive_keys or _DEFAULT_SENSITIVE_KEYS
        # Bind sensitive_keys to the built-in redactor so every redactor —
        # default or custom — honours the single-arg Callable[[Any], Any]
        # contract. Custom redactors are used exactly as supplied.
        if redactor is _default_redactor:
            redactor = functools.partial(_default_redactor, sensitive=self._sensitive_keys)
        self._redactor = redactor
        self._ensure_dir()
        self._lock = threading.Lock()
        # Single long-lived handle; reopened lazily if it gets rotated out.
        self._fh = None
        self._fh_pid = None

    def _ensure_dir(self) -> None:
        """Create parent directory if it doesn't exist."""
        parent = Path(self._log_path).parent
        parent.mkdir(parents=True, exist_ok=True)

    def _write(self, entry: dict) -> None:
        """Append a JSON line to the audit log."""
        line = json.dumps(entry, default=str) + "\n"
        try:
            with self._lock:
                # flock() locks belong to the open file description, which a
                # forked worker (e.g. gunicorn --preload) inherits. Drop an
                # inherited handle so each process opens its own and the file
                # lock below actually excludes the other workers.
                if self._fh is not None and self._fh_pid != os.getpid():
                    try:
                        self._fh.close()
                    except OSError:
                        pass
                    self._fh = None
                # Detect rotation: if the on-disk path is gone (rm) or now points
                # at a different inode than our open handle (logrotate/mv), our fd
                # refers to the unlinked/rotated file. Drop it so we reopen the
                # fresh path below and audit records keep landing on disk.
                if self._fh is not None:
                    try:
                        on_disk = os.stat(self._log_path)
                    except FileNotFoundError:
                        on_disk = None
                    try:
                        if on_disk is None or (
                            os.fstat(self._fh.fileno()).st_ino != on_disk.st_ino
                        ):
                            self._fh.close()
                            self._fh = None
                    except OSError:
                        # fstat/close raised: still close best-effort before
                        # dropping our only reference, so we don't leak the fd
                        # (repeated leaks could exhaust descriptors). The inner
                        # close is guarded so a failing close never masks the
                        # reopen below.
                        try:
                            self._fh.close()
                        except OSError:
                            pass
                        self._fh = None
                # Lazy initialize file handle
                if self._fh is None:
                    # Ensure the log file is user-only (0o600) regardless of
                    # the process umask before the first append.
                    try:
                        Path(self._log_path).touch(mode=0o600, exist_ok=True)
                        os.chmod(self._log_path, 0o600)
                    except OSError:
                        pass
                    self._fh = open(self._log_path, "a", encoding="utf-8")
                    self._fh_pid = os.getpid()
                # threading.Lock orders writers within this process; the file
                # lock orders writers across processes, so a JSONL entry larger
                # than PIPE_BUF can never be torn by a concurrent worker.
                with _file_lock(self._fh):
                    self._fh.write(line)
                    self._fh.flush()
                    os.fsync(self._fh.fileno())   # crash-durability
        except OSError as e:
            logger.error("[praisonai.security.audit] Failed to write audit log: %s", e)

    def close(self) -> None:
        """Close the audit log file handle."""
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except OSError:
                    pass
                finally:
                    self._fh = None

    def _format_tool_output(self, raw: Any) -> str:
        if self._redactor is None:
            return str(raw)

        from praisonaiagents.secrets import redact_outbound

        try:
            if isinstance(raw, str) and raw.lstrip().startswith(("{", "[")):
                try:
                    decoded = json.loads(raw)
                except ValueError:
                    pass
                else:
                    safe = self._redactor(decoded)
                    return redact_outbound(json.dumps(safe, ensure_ascii=False, default=str), assignments=True)
            return redact_outbound(str(self._redactor(deepcopy(raw))), assignments=True)
        except Exception:
            logger.warning("Could not redact audit tool output")
            return _REDACTED

    def create_after_tool_hook(self) -> Callable:
        """
        Create an AFTER_TOOL hook function.

        Returns:
            Hook function that accepts AfterToolInput and returns None.

        Example:
            >>> from praisonaiagents.hooks import add_hook
            >>> audit = AuditLogHook()
            >>> add_hook("after_tool", audit.create_after_tool_hook())
        """
        hook = self

        def _audit_hook(data: Any) -> None:
            raw_input = getattr(data, "tool_input", {})
            error = getattr(data, "tool_error", None)
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "session_id": getattr(data, "session_id", "unknown"),
                "agent_name": getattr(data, "agent_name", "unknown"),
                "tool_name": getattr(data, "tool_name", "unknown"),
                "tool_input": (
                    hook._redactor(raw_input)
                    if hook._redactor else raw_input
                ),
                "execution_time_ms": getattr(data, "execution_time_ms", 0.0),
                "error": hook._format_tool_output(error) if error else error,
            }
            if hook._include_output:
                raw = getattr(data, "tool_output", None)
                if raw is not None:
                    entry["tool_output"] = hook._format_tool_output(raw)[: hook._max_output_chars]
            hook._write(entry)
            return None

        return _audit_hook
