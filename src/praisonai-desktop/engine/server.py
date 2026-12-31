"""The PraisonAI desktop engine.

Stdlib only, so it starts in milliseconds and adds nothing to the venv beyond
praisonaiagents itself. The shell spawns this, reads the announced port from
stdout, and the webview then talks to it directly over loopback HTTP -- tokens
never cross the Tauri IPC bridge, which is the one design point all four
reference apps converge on.
"""

import atexit
import collections
import contextvars
import copy
import functools
import hashlib
import hmac
import json
import logging
import os
import pathlib
import re
import secrets
import signal
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

# The shell matches this exact prefix. Printed once, after the socket is bound,
# so a port announced here is always a port that is actually listening.
# Dev mode: prefer the checkout over any installed copy in site-packages.
# Without this the engine silently imports a *different* praisonaiagents than
# the one being edited -- the same source/installed-copy divergence that makes
# a fix appear to have no effect. Explicit and visible here rather than via
# PYTHONPATH, which would follow every child process invisibly.
# Searched upward rather than counted: this file is copied into the bundle at
# src-tauri/target/<profile>/engine/, where a fixed parents[2] resolves to
# target/praisonai-agents -- which does not exist. So the branch quietly never
# taken was the one whose whole purpose is to stop a fix having no effect.
def _checkout_source():
    """The praisonai-agents checkout above this file, if there is one."""
    override = os.environ.get("PRAISONAI_AGENTS_SOURCE", "").strip()
    if override:
        candidate = pathlib.Path(override)
        return candidate if (candidate / "praisonaiagents" / "__init__.py").is_file() else None
    here = pathlib.Path(__file__).resolve()
    for parent in here.parents:
        for candidate in (parent / "praisonai-agents",
                          parent / "src" / "praisonai-agents"):
            if (candidate / "praisonaiagents" / "__init__.py").is_file():
                return candidate
    return None


_SOURCE = _checkout_source()
if _SOURCE is not None:
    _WRAPPER_SOURCE = _SOURCE.parent / "praisonai"
    if (_WRAPPER_SOURCE / "praisonai" / "__init__.py").is_file():
        if str(_WRAPPER_SOURCE) not in sys.path:
            sys.path.insert(0, str(_WRAPPER_SOURCE))
    if str(_SOURCE) not in sys.path:
        sys.path.insert(0, str(_SOURCE))


MIN_API_KEY_CHARS = 20

# What this process exported, so clearing a setting removes our value and never
# a value the user's shell provided.
_EXPORTED: dict = {}


def _export(name: str, value: str) -> None:
    _EXPORTED[name] = value
    os.environ[name] = value


def _unset_if_ours(name: str) -> None:
    ours = _EXPORTED.pop(name, None)
    if ours is not None and os.environ.get(name) == ours:
        del os.environ[name]
PORT_MARKER = "PRAISONAI_PORT="
PROTOCOL_VERSION = 2

# Transcripts live outside the app bundle, in the user's own space, so an app
# update can never take them with it. Append-only JSON per conversation: the
# format a user can read, diff and back up without our help.
APP_NAME = "PraisonAI"


def default_data_dir(platform=None, home=None, env=None):
    """Where the app keeps transcripts, settings and the lockfile.

    Taken per platform rather than hardcoded to the macOS location. On Windows
    a "Library/Application Support" folder is not merely unconventional -- it
    is excluded from roaming profiles and from most backup tooling, so a user's
    entire history would silently fail to follow them to a new machine.

    The Rust shell derives the same path in engine_paths.rs; the two must agree
    or the shell will look for an engine where the engine is not.
    """
    platform = sys.platform if platform is None else platform
    env = os.environ if env is None else env
    home = pathlib.Path.home() if home is None else home
    override = env.get("PRAISONAI_DESKTOP_HOME")
    if override:
        return pathlib.Path(override)
    if platform == "darwin":
        return home / "Library/Application Support" / APP_NAME
    if platform.startswith("win"):
        roaming = env.get("APPDATA")
        return (pathlib.Path(roaming) if roaming else home / "AppData/Roaming") / APP_NAME
    # Linux and the BSDs: the XDG base directory spec.
    xdg = env.get("XDG_DATA_HOME")
    return (pathlib.Path(xdg) if xdg else home / ".local/share") / APP_NAME


DATA_DIR = pathlib.Path(default_data_dir())
CHATS_DIR = DATA_DIR / "chats"

# The shell's src-tauri/src/lockfile.rs has always specified this file's format
# precisely and nothing ever wrote one, so the whole adoption path -- and any
# tool trying to find a running engine -- had nothing to read. `pgrep -f` is not
# a substitute: the shell running the pgrep matches the pattern itself.
LOCK_PATH = DATA_DIR / "engine.lock"
TOKEN_PATH = DATA_DIR / "engine.token"

# Built on first use: importing the training module costs nothing until someone
# opens the tab, and the engine must stay fast to start for chat.
_TRAINER = None
_BOTS = None
_KNOWLEDGE = None
_MEDIA = None
_STUDIO = None
# The Channels supervisor can load dotenv credentials into os.environ later.
_INHERITED_YIR_KEY = os.environ.get("YIR_API_KEY", "")
_INHERITED_LOOPLING_KEY = os.environ.get("LOOPLING_API_KEY", "")
LOCK_FORMAT_VERSION = 2


def _fnv1a64(text: str) -> int:
    """FNV-1a. Small, exact, and identical to the Rust side by construction."""
    h = 0xCBF29CE484222325
    for b in text.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _start_time(pid: "int | None" = None) -> int:
    """A fingerprint of when this pid started, so a recycled pid is not us.

    This hashes `ps -o lstart=` verbatim rather than parsing it. The date `ps`
    prints is locale-dependent -- on this machine it is "Tue 25 Aug 15:26:04
    2026", day before month, which neither `time.strptime` nor
    `date -j -f "%a %b %e %T %Y"` accepts. Both sides silently fell back to
    something else and never agreed, so a live engine always looked like a
    recycled pid and a second one was started beside it.
    """
    pid = pid or os.getpid()
    if sys.platform.startswith("win"):
        return _windows_start_time(pid)
    try:
        out = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)],
                             capture_output=True, text=True, timeout=3).stdout
    except Exception:  # noqa: BLE001
        return 0
    return _fnv1a64(out.strip()) if out.strip() else 0


def _windows_start_time(pid: int) -> int:
    """The process creation time, hashed the same way as the ps output.

    Windows has no `ps`, so the POSIX path returns 0 for every process -- and
    0 is the "I could not tell" value, which means every recycled pid compares
    equal and an unrelated process gets adopted as the engine. GetProcessTimes
    gives a real 100-nanosecond creation stamp.
    """
    try:
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = ctypes.windll.kernel32
        # HANDLE is pointer-sized; the default c_int return truncates it above
        # 2**31. Unreachable in practice, but wrong for free.
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return 0                       # no such process, or not ours to ask
        try:
            created = wintypes.FILETIME()
            spare = wintypes.FILETIME()
            ok = kernel32.GetProcessTimes(
                handle, ctypes.byref(created), ctypes.byref(spare),
                ctypes.byref(spare), ctypes.byref(spare))
            if not ok:
                return 0
            stamp = (created.dwHighDateTime << 32) | created.dwLowDateTime
            return _fnv1a64(f"{pid}:{stamp}")
        finally:
            kernel32.CloseHandle(handle)
    except Exception:  # noqa: BLE001
        return 0


def register_exit_signals(handler, module=None):
    """Register `handler` for every termination signal this platform has.

    The names are looked up one at a time rather than gathered into a tuple.
    Building `(SIGTERM, SIGINT, SIGHUP)` dereferences SIGHUP before any `try`
    runs, and Windows has no SIGHUP -- so the AttributeError escaped, and it
    escaped *after* the port had been announced and the lockfile written. The
    shell would adopt an engine that was already dead, and every request would
    look like a network fault rather than a crash.
    """
    module = signal if module is None else module
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        sig = getattr(module, name, None)
        if sig is None:
            continue                      # this platform does not have it
        try:
            module.signal(sig, handler)
        except (ValueError, OSError):
            pass                          # not the main thread, or not allowed


def write_lock_text(path: pathlib.Path, body: str) -> pathlib.Path:
    """Write the lockfile atomically, always as UTF-8.

    The encoding is explicit because the Rust side reads this file as strict
    UTF-8 and maps invalid bytes to "absent" -- and absent means spawn. A user
    whose home directory is not ASCII would otherwise get a second engine
    beside the live one on every launch, which is the exact orphan leak the
    lockfile exists to prevent.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".lock.tmp")
    # write_bytes, not write_text: text mode translates "\n" to "\r\n" on
    # Windows, so the file was not the bytes this function says it writes. The
    # Rust parser trims each line and would have coped, but a lockfile that
    # differs by platform is a difference waiting to matter, and the encode is
    # the only conversion that should be happening here.
    tmp.write_bytes(body.encode("utf-8"))
    _replace_with_retry(tmp, path)
    return path


def _replace_with_retry(tmp: pathlib.Path, target: pathlib.Path, attempts: int = 4) -> None:
    """os.replace, tolerating a Windows reader holding the destination open.

    The call is atomic on all three platforms, but Windows raises
    PermissionError if any process has the target open -- a real risk for a
    lockfile the shell polls, and for a settings file an antivirus scanner is
    reading. Retrying briefly is the standard mitigation; the last attempt is
    allowed to raise so a genuine failure is not swallowed.
    """
    for attempt in range(attempts):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05)


def read_text_file(path) -> str:
    """Read a text file as UTF-8, replacing anything undecodable.

    Without an explicit encoding this decodes in the locale encoding -- cp1252
    on a default Windows box -- and because errors are replaced rather than
    raised, the caller is handed plausible-looking mojibake and never finds
    out. A model asked to reason over it will do so confidently.
    """
    return pathlib.Path(path).read_text(encoding="utf-8", errors="replace")


class EngineServer(ThreadingHTTPServer):
    """Binds without looking up the name of 127.0.0.1, which http.server does.

    Where reverse DNS is slow that takes 35 seconds, and the shell gives up on
    an engine that has not announced its port after 30.
    """

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


def allow_address_reuse(platform=None) -> bool:
    """Whether the listening socket should set SO_REUSEADDR.

    On POSIX it means "reuse an address still in TIME_WAIT" and is what we
    want. On Windows the same flag means "another process may bind this exact
    address while I am still listening" -- and this server is unauthenticated
    loopback HTTP carrying API keys and transcripts, so a local process that
    guessed the port could take over connections. Windows sockets are
    exclusive by default, which is the behaviour we want there.
    """
    platform = sys.platform if platform is None else platform
    return not platform.startswith("win")


def write_lock(port: int) -> pathlib.Path:
    """Write the lockfile in exactly the format lockfile.rs parses.

    Written to a temporary file and renamed, because the parser treats a
    zero-length file as a crash mid-write -- so we must never produce one.
    """
    interpreter = sys.executable or "unknown"
    venv_root = sys.prefix
    config_hash = hashlib.sha256(
        json.dumps(load_settings(), sort_keys=True).encode()).hexdigest()[:16]
    body = (f"format_version={LOCK_FORMAT_VERSION}\n"
            f"pid={os.getpid()}\n"
            f"start_time={_start_time()}\n"
            f"port={port}\n"
            f"interpreter={interpreter}\n"
            f"venv_root={venv_root}\n"
            f"config_hash={config_hash}\n")
    return write_lock_text(LOCK_PATH, body)


_BRIDGE_ENV_LOCK = threading.RLock()


def _set_bridge_env_pair(sock: str, tok: str) -> None:
    """Atomically update (PRAISONAI_COMPUTER_SOCKET, PRAISONAI_COMPUTER_TOKEN)."""
    try:
        from praisonai.computer.drivers.bridge import set_bridge_env_pair as _sdk_set
    except Exception:
        _sdk_set = None
    if callable(_sdk_set):
        _sdk_set(sock, tok)
        return
    with _BRIDGE_ENV_LOCK:
        os.environ["PRAISONAI_COMPUTER_SOCKET"] = sock
        os.environ["PRAISONAI_COMPUTER_TOKEN"] = tok


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value)


def _read_lock_pid(path: pathlib.Path) -> "int | None":
    """Extract owner PID from LOCK_PATH (supports key=value and JSON formats)."""
    try:
        raw = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not raw:
        return None
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "pid" in data:
                return int(data["pid"])
        except (ValueError, TypeError):
            return None
        return None
    for line in raw.splitlines():
        key, sep, val = line.partition("=")
        if sep and key.strip() == "pid":
            try:
                return int(val.strip())
            except ValueError:
                return None
    return None


def clear_lock() -> None:
    try:
        owner_pid = _read_lock_pid(LOCK_PATH)
        if owner_pid != os.getpid():
            return
        LOCK_PATH.unlink()
    except FileNotFoundError:
        pass


def write_engine_token(
    token: str = "", path: "pathlib.Path | None" = None
) -> "pathlib.Path | None":
    """Atomically write the active engine Bearer token with strict 0600 mode.

    When `token` is omitted, reads `PRAISONAI_ENGINE_TOKEN` from the environment.
    If no token is configured, removes any stale token file and returns None.
    """
    target = TOKEN_PATH if path is None else pathlib.Path(path)
    value = (token or _configured_engine_token()).strip()
    if not value:
        clear_engine_token(target)
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(tmp), flags, 0o600)
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fd = -1
            fh.write(value.encode("utf-8"))
            fh.flush()
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    try:
        _replace_with_retry(tmp, target)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def clear_engine_token(path: "pathlib.Path | None" = None) -> None:
    """Unlink `engine.token` cleanly on shutdown without clobbering a newer token."""
    target = TOKEN_PATH if path is None else pathlib.Path(path)
    expected = _configured_engine_token()
    if expected:
        try:
            on_disk = target.read_text(encoding="utf-8").strip()
            if on_disk and not hmac.compare_digest(
                on_disk.encode("utf-8"), expected.encode("utf-8")
            ):
                return
        except OSError:
            pass
    try:
        target.unlink()
    except FileNotFoundError:
        pass


def _chat_path(cid: str) -> pathlib.Path:
    # Ids are generated by us, but a traversal attempt must not escape the dir.
    safe = "".join(c for c in cid if c.isalnum() or c in "-_")[:64]
    if not safe:
        raise ValueError("invalid conversation id")
    return CHATS_DIR / f"{safe}.json"


def load_chat(cid: str) -> dict:
    try:
        chat = json.loads(_chat_path(cid).read_text(encoding="utf-8"))
        if not isinstance(chat, dict):
            # Valid JSON, wrong shape -- the app's own export is a list. Every
            # caller does chat.get(...), so a non-dict escapes as AttributeError
            # and drops the connection. /projects and /search both call this on
            # the same files list_chats() walks, so hardening only list_chats()
            # left those two routes crashing on exactly the file this fixes.
            raise ValueError("not a chat object")
        return chat
    except (OSError, ValueError):
        # Absent and corrupt are answered the same way here on purpose: the
        # caller is opening a conversation, and either way there is nothing to
        # show. The distinction is preserved in list_chats(), which reports a
        # corrupt file rather than hiding it.
        return {"id": cid, "title": "New chat", "messages": []}


def save_chat(chat: dict) -> None:
    CHATS_DIR.mkdir(parents=True, exist_ok=True)
    path = _chat_path(chat["id"])
    # Write-then-rename with a unique temp name, so a crash mid-write or
    # concurrent saves cannot truncate an existing transcript -- the failure
    # mode that turns "my history is gone" into a support ticket.
    tmp = (
        path.parent
        / f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(6)}.tmp"
    )
    try:
        tmp.write_text(json.dumps(chat, indent=1), encoding="utf-8")
        _replace_with_retry(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _chat_updated_key(item: dict) -> float:
    try:
        return float(item.get("updated") or 0)
    except (TypeError, ValueError):
        return 0.0


def list_chats() -> list:
    if not CHATS_DIR.is_dir():
        return []
    out = []
    for f in CHATS_DIR.glob("*.json"):
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
            if not isinstance(c, dict):
                # Valid JSON, wrong shape -- the app's own export is a list.
                raise ValueError("not a chat object")
            msgs = c.get("messages")
            out.append({
                "id": c.get("id", f.stem),
                "title": c.get("title") or "New chat",
                "updated": c.get("updated", 0),
                "count": len(msgs) if isinstance(msgs, list) else 0,
                "project": c.get("project", ""),
            })
        except (OSError, ValueError):
            # Surfaced, not swallowed: a corrupt transcript the user can see is
            # recoverable; one silently omitted looks like data loss.
            out.append({"id": f.stem, "title": "(unreadable)", "updated": 0,
                        "count": 0, "corrupt": True})
    return sorted(out, key=_chat_updated_key, reverse=True)


def _search_chats(query: str) -> list:
    """Ranked full-text search over stored chats.

    Delegates to the library's ``SqliteSessionStore`` (FTS5/bm25 with snippets
    and lineage dedup) over the on-disk chat transcripts instead of loading
    every chat JSON and doing a substring ``in`` scan. The chats already live
    on disk as ``<id>.json`` with a ``messages`` list, which the store indexes
    directly. Falls back to the substring scan if the store is unavailable so
    search never breaks.
    """
    try:
        from praisonaiagents.session import SqliteSessionStore

        class _ChatSessionStore(SqliteSessionStore):
            # Desktop chats persist their identity under ``id`` (see save_chat),
            # not the ``session_id`` the session schema expects, so a loaded
            # chat's ``session_id`` is empty and every chat would collide on the
            # same empty index key. Backfill it from the filename-derived id so
            # each chat is indexed and addressable independently.
            def _read_session_fresh(self, session_id):
                session = super()._read_session_fresh(session_id)
                if not getattr(session, "session_id", ""):
                    session.session_id = session_id
                return session

        # An in-memory index is rebuilt from the current on-disk transcripts on
        # each query, so an edited chat is never served stale — a persistent
        # index would skip re-indexing chats whose id is already present.
        store = _ChatSessionStore(session_dir=str(CHATS_DIR), db_path=":memory:")
        hits = store.search(query, limit=20)
        titles = {c["id"]: c["title"] for c in list_chats()}
        return [
            {
                "id": h.session_id,
                "title": titles.get(h.session_id, h.title or "New chat"),
                "snippet": h.snippet,
            }
            for h in hits
        ]
    except Exception:
        needle = query.lower()
        hits = []
        for meta in list_chats():
            chat = load_chat(meta["id"])
            for m in chat.get("messages", []):
                if needle in str(m.get("content", "")).lower():
                    hits.append({"id": meta["id"], "title": meta["title"],
                                 "snippet": str(m.get("content"))[:120]})
                    break
        return hits


_agent_lock = threading.Lock()
_agents = {}

# Run id -> cancellation flag. A cancelled run must stop *emitting*; we cannot
# interrupt the provider call itself from here, so cancellation is enforced at
# the yield boundary and the client is told the run ended early rather than
# being left to infer it from silence.
# --- tool approval -----------------------------------------------------------
# Every request carries call_id. Binding an approval to a row by position --
# "the one pending tool must be the one that asked" -- holds only while exactly
# one approval is ever outstanding, and silently authorises the wrong command
# the moment that stops being true.
_approval_lock = threading.Condition()
_approvals = {}          # approval_id -> {"call_id","name","args","decision"}
_always_allow = set()    # what the user granted for this process, see _gate_tool

APPROVAL_TIMEOUT_S = 300


def _await_decision(aid: str) -> str:
    """Block until the user decides. Returns 'allow' or 'deny'.

    Times out into 'deny': silence is not consent, and a run that hangs forever
    on an unanswered prompt is worse than one that stops.
    """
    deadline = time.time() + float(load_settings().get("approval_timeout",
                                                       APPROVAL_TIMEOUT_S))
    with _approval_lock:
        while _approvals[aid]["decision"] is None:
            if not _approval_lock.wait(timeout=max(0.1, deadline - time.time())):
                if time.time() >= deadline:
                    _approvals[aid]["decision"] = "deny"
                    break
        return _approvals.pop(aid)["decision"]


def resolve_approval(approval_id: str, choice: str) -> bool:
    """Record a decision. Returns False for an unknown id rather than pretending."""
    with _approval_lock:
        entry = _approvals.get(approval_id)
        if entry is None or entry["decision"] is not None:
            return False
        if choice == "always":
            _always_allow.add(entry.get("grant") or entry["name"])
            choice = "allow"
        entry["decision"] = "allow" if choice == "allow" else "deny"
        _approval_lock.notify_all()
        return True


_cancel_lock = threading.Lock()
_cancelled = set()
_active_runs = set()


def cancel_run(run_id: str) -> bool:
    """Mark a run cancelled. Returns whether the run was actually live.

    Reporting success for an unknown id would be a lie the UI cannot detect:
    the button would confirm a cancellation that never happened.
    """
    with _cancel_lock:
        if run_id not in _active_runs:
            return False
        _cancelled.add(run_id)
    return True


def _is_cancelled(run_id: str) -> bool:
    with _cancel_lock:
        return run_id in _cancelled


def _forget(run_id: str) -> None:
    with _cancel_lock:
        _cancelled.discard(run_id)


# Tool events are not carried on the token stream, so we subscribe to both
# agent.stream_emitter (live) and the library's public display-callback hook
# (fallback). Worker threads launched via copy_context inherit ContextVars so
# approval gates and live tool events reach the active SSE stream safely.
# Bounded ring: enough to explain the last few turns, small enough that it can
# never become the memory leak it exists to help diagnose.
_LOG = collections.deque(maxlen=400)
_LOG_LOCK = threading.Lock()
_LOG_MAX_BYTES = 2 * 1024 * 1024


def log(line: str) -> None:
    _LOG.append(f"{time.strftime('%H:%M:%S')}  {line}")
    try:
        log_path = pathlib.Path(DATA_DIR) / "engine.log"
        stamped = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {line}\n"
        with _LOG_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                if log_path.exists() and log_path.stat().st_size >= _LOG_MAX_BYTES:
                    _replace_with_retry(log_path, log_path.with_suffix(".log.1"))
            except OSError:
                pass
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(stamped)
    except Exception:  # noqa: BLE001 - logging must never crash the engine
        pass


_current_emitter = contextvars.ContextVar("_current_emitter", default=None)
_current_tool_queue = contextvars.ContextVar("_current_tool_queue", default=None)
_current_live_tools = contextvars.ContextVar("_current_live_tools", default=None)
_current_capture_id = contextvars.ContextVar("_current_capture_id", default=None)
_tool_events = threading.local()


def _get_emitter():
    fn = _current_emitter.get()
    if fn is not None:
        return fn
    return getattr(_tool_events, "emit", None)


def _set_emitter(fn):
    """Bind the active SSE emitter to the current context (inherited by worker
    threads created with copy_context) and thread-local fallback.

    Must be cleared when the turn ends. ThreadingHTTPServer reuses threads, so a
    leftover emitter belongs to a previous request's closed socket -- the next
    turn on that thread then writes into it and dies silently.
    """
    _current_emitter.set(fn)
    _tool_events.emit = fn


def _clear_emitter():
    _set_emitter(None)


def _emit_now(event, payload):
    fn = _get_emitter()
    if fn is not None:
        fn(event, payload)


def _tool_queue():
    q = _current_tool_queue.get()
    if q is None:
        q = getattr(_tool_events, "q", None)
        if q is None:
            q = []
        _current_tool_queue.set(q)
        _tool_events.q = q
    return q


def _reset_tool_queue(queue=None):
    q = [] if queue is None else queue
    _current_tool_queue.set(q)
    _tool_events.q = q
    return q


_TOOL_ERROR_PREFIXES = (
    "The user declined this tool call.",
    "No such file:",
    "Not a directory:",
    "No workspace folder is open",
    "Fetch failed:",
    "Web search failed:",
    "File too large",
    "Only http and https URLs are supported.",
    "Cannot read file:",
    "Cannot list directory:",
    "Binary file:",
    "Web search is disabled",
    "URL fetch is disabled",
    "Web search is not configured.",
    "Path escapes open workspace folder:",
    "Connector tools are disabled",
    "This connector was changed or removed.",
    "{'mcp_error': True",      # a failed connector call, as the core reports it
    "{'timeout': True, 'mcp_error': True",
)

_RE_CALLING_FUNC = re.compile(r"^Calling function:\s*([^\s(:]+)")
_RE_FUNC_RETURNED = re.compile(r"^Function\s+([^\s(:]+)\s+returned:\s*(.*)", re.S)


def _tool_output_is_error(output: str) -> bool:
    s = (output or "").strip()
    if not s:
        return False
    if s.startswith('"') and s.endswith('"'):
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                s = decoded.strip()
        except ValueError:
            pass
    # The core puts this marker around what an external tool returned.
    s = s.removeprefix("<external_tool_result>").lstrip()
    return any(s.startswith(prefix) for prefix in _TOOL_ERROR_PREFIXES)


def _normalize_tool_args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
        return {"raw": raw}
    return {}


def _on_tool_call(message=None, console=None, tool_name=None, tool_input=None,
                  tool_output=None, elapsed_time=None, success=True, **_):
    """Called by praisonaiagents when a tool completes."""
    live_state = _current_live_tools.get()
    if live_state and live_state.get("seen"):
        return
    msg = "" if message is None else str(message).strip()
    # Ignore pre-call "Calling function: ..." notices when there is no output
    # yet so we do not emit a duplicate tool card before the result arrives.
    if tool_output is None and _RE_CALLING_FUNC.match(msg):
        return
    name = tool_name
    output = "" if tool_output is None else str(tool_output)
    if not name and msg:
        m_ret = _RE_FUNC_RETURNED.match(msg)
        if m_ret:
            name = m_ret.group(1)
            if tool_output is None:
                output = m_ret.group(2)
        else:
            m_call = _RE_CALLING_FUNC.match(msg)
            if m_call:
                name = m_call.group(1)
    elif tool_output is None and msg:
        m_ret = _RE_FUNC_RETURNED.match(msg)
        if m_ret:
            output = m_ret.group(2)
    name = name or "tool"
    ok = bool(success) and not _tool_output_is_error(output)
    q = _tool_queue()
    q.append({
        "call_id": f"c_{len(q)}_{name}",
        "name": name,
        "args": _normalize_tool_args(tool_input),
        "output": output,
        "ok": ok,
        "seconds": round(elapsed_time, 2) if isinstance(elapsed_time, (int, float)) else None,
    })


_callbacks_registered = False


def _ensure_callbacks():
    global _callbacks_registered
    if _callbacks_registered:
        return
    try:
        from praisonaiagents.main import register_display_callback

        register_display_callback("tool_call", _on_tool_call)
        _callbacks_registered = True
    except Exception:  # noqa: BLE001 - tool cards are a nicety, chat is not
        pass


def _gate_tool(name, args, low_risk=False, always_ask=False, grant=None):
    """Ask the user before a tool runs. Returns True when allowed.

    "smart" mode waves `low_risk` reads through and prompts for the rest, so a
    new tool is guarded by default rather than silently trusted. `always_ask`
    ignores the mode, because "Never ask" was described as reading files only;
    the card's own "Always allow" still skips it. That is remembered under
    `grant`, for a tool whose name does not say for certain which tool it is.
    """
    if (grant or name) in _always_allow:
        return True
    if not always_ask:
        mode = load_settings().get("approval_mode", "ask")
        if mode == "never" or (mode == "smart" and low_risk):
            return True
    if _get_emitter() is None:
        # No stream to ask on. Blocking here would hang the turn for the
        # full timeout with nobody able to answer, so refuse instead --
        # a declined tool is recoverable, a frozen turn is not.
        log(f"gate {name}: no stream to ask on, declining")
        return False
    log(f"gate {name}: awaiting approval")
    cid = f"c_{secrets.token_urlsafe(6)}"
    aid = f"ap_{secrets.token_urlsafe(12)}"
    with _approval_lock:
        _approvals[aid] = {"call_id": cid, "name": name, "args": args, "grant": grant,
                           "decision": None}
    _emit_now("approval_request",
              {"approval_id": aid, "call_id": cid, "name": name, "args": args})
    return _await_decision(aid) == "allow"


def _builtin_tools():
    """Tools the desktop agent ships with.

    Deliberately few and safe: read-only, no shell, no writes. Anything with
    side effects waits until the approval gate exists -- shipping a tool the
    user cannot refuse is the wrong order to build in.
    """

    def _resolve_workspace_relative(ws_root: str, raw: str):
        import pathlib as _p

        try:
            return workspace_resolve(ws_root, raw)
        except ImportError:
            root_resolved = _p.Path(ws_root).resolve()
            candidate = (root_resolved / raw).resolve()
            candidate.relative_to(root_resolved)
            return candidate

    def read_file(path: str) -> str:
        """Read a UTF-8 text file and return its contents.

        Args:
            path: Path to the file (relative to the open workspace folder, or an absolute / ~-relative path).
        """
        import pathlib as _p

        raw = str(path or "").strip()
        if not raw:
            return "No such file: (empty path)"
        expanded = _p.Path(raw).expanduser()
        if expanded.is_absolute():
            f = expanded
        else:
            ws_root = _open_workspace_root()
            if not ws_root:
                return ("No workspace folder is open. Ask the user to open a folder "
                        "in the Workspace pane or provide an absolute path.")
            try:
                f = _resolve_workspace_relative(ws_root, raw)
            except ValueError:
                return f"Path escapes open workspace folder: {raw}"
        if not _gate_tool("read_file", {"path": str(f)}, low_risk=True):
            return "The user declined this tool call."
        try:
            if not f.is_file():
                return f"No such file: {f}"
            size = f.stat().st_size
            if size > 200_000:
                return f"File too large ({size} bytes); read a smaller file."
            with f.open("rb") as fh:
                head = fh.read(4096)
            if b"\x00" in head:
                return f"Binary file: {f} cannot be read as text."
            return read_text_file(f)
        except OSError as exc:
            return f"Cannot read file: {f}: {exc}"

    def list_directory(path: str = ".") -> str:
        """List the entries in a directory.

        Args:
            path: Directory to list (defaults to the open workspace folder; relative paths resolve inside it).
        """
        import pathlib as _p

        raw = str(path if path is not None else ".").strip() or "."
        expanded = _p.Path(raw).expanduser()
        if expanded.is_absolute():
            d = expanded
        else:
            ws_root = _open_workspace_root()
            if not ws_root:
                return ("No workspace folder is open. Ask the user to open a folder "
                        "in the Workspace pane or provide an absolute path.")
            try:
                d = _resolve_workspace_relative(ws_root, raw)
            except ValueError:
                return f"Path escapes open workspace folder: {raw}"
        if not _gate_tool("list_directory", {"path": str(d)}, low_risk=True):
            return "The user declined this tool call."
        try:
            if not d.is_dir():
                return f"Not a directory: {d}"
            raw_entries = list(d.iterdir())
        except OSError as exc:
            return f"Cannot list directory: {d}: {exc}"
        items = []
        for e in raw_entries:
            try:
                is_dir = e.is_dir()
            except OSError:
                is_dir = False
            items.append((is_dir, e.name))
        items.sort(key=lambda item: (not item[0], item[1]))
        items = items[:200]
        body = "\n".join(("d " if is_dir else "f ") + name for is_dir, name in items) or "(empty)"
        return f"{d}:\n{body}"

    def web_search(query: str) -> str:
        """Search the web and return the top results.

        Args:
            query: What to search for.
        """
        import json as _j
        import urllib.parse as _u
        import urllib.request as _r

        if _computer_local_only_active():
            return "Web search is disabled while Local-Only Privacy Lock is enabled."

        key = os.environ.get("TAVILY_API_KEY")
        if not key:
            # Say what is missing rather than returning an empty result set that
            # the model would report as "I found nothing".
            return ("Web search is not configured. Set TAVILY_API_KEY in the "
                    "environment to enable it.")
        try:
            req = _r.Request(
                "https://api.tavily.com/search",
                data=_j.dumps({"api_key": key, "query": query,
                               "max_results": 5}).encode(),
                headers={"content-type": "application/json"},
            )
            with _r.urlopen(req, timeout=20) as resp:
                data = _j.loads(resp.read())
        except Exception as exc:  # noqa: BLE001 - the model must see the cause
            return f"Web search failed: {type(exc).__name__}: {exc}"
        rows = [f"- {r.get('title','')}\n  {r.get('url','')}\n  {r.get('content','')[:200]}"
                for r in (data.get("results") or [])]
        return "\n".join(rows) or "No results."

    def fetch_url(url: str) -> str:
        """Fetch a web page and return its text.

        Args:
            url: An http(s) URL.
        """
        import re as _re
        import urllib.error as _e
        import urllib.request as _r

        if not url.startswith(("http://", "https://")):
            return "Only http and https URLs are supported."
        if _computer_local_only_active():
            return "URL fetch is disabled while Local-Only Privacy Lock is enabled."
        if not _gate_tool("fetch_url", {"url": url}):
            return "The user declined this tool call."

        # The user approved *this* URL. A 3xx would fetch a different one --
        # any host, any port, including this engine on loopback -- under the
        # same approval, which makes the card a lie about what happens. Refuse
        # the redirect and say so, so the model can ask for the new URL and
        # get a second card rather than silently reaching an unapproved host.
        class _NoRedirect(_r.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                raise _e.HTTPError(req.full_url, code,
                                   f"redirect to {newurl} was not approved",
                                   headers, fp)

        try:
            with _r.build_opener(_NoRedirect).open(url, timeout=20) as resp:
                body = resp.read(400_000).decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001
            return f"Fetch failed: {type(exc).__name__}: {exc}"
        text = _re.sub(r"<script.*?</script>|<style.*?</style>", " ", body,
                       flags=_re.S | _re.I)
        text = _re.sub(r"<[^>]+>", " ", text)
        return _re.sub(r"\s+", " ", text).strip()[:20_000]

    def current_time() -> str:
        """Return the current local date and time."""
        import datetime as _dt

        return _dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    if _computer_local_only_active():
        return [read_file, list_directory, current_time]
    return [read_file, list_directory, web_search, fetch_url, current_time]


APP_VERSION = "0.1.0"
SETTINGS_PATH = DATA_DIR / "settings.json"
MCP_PATH = DATA_DIR / "mcp.json"


_MCP_CONFIG_LOCK = threading.Lock()


class MCPNameConflict(ValueError):
    """An MCP name already belongs to a different configuration."""


def load_mcp() -> list:
    try:
        return json.loads(MCP_PATH.read_text()).get("servers", [])
    except (OSError, ValueError):
        return []


def save_mcp(servers: list) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MCP_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps({"servers": servers}, indent=1))
    _replace_with_retry(tmp, MCP_PATH)


def update_mcp(body: dict) -> list:
    if not isinstance(body, dict):
        raise ValueError("expected an MCP configuration object")
    action = body.get("action")
    name = body.get("name")
    with _MCP_CONFIG_LOCK:
        servers = load_mcp()
        remote = any(row.get("name") == name and row.get("url") for row in servers)
        if action == "add":
            name = str(name or "").strip()
            if not name:
                raise ValueError("name is required")
            if any(row.get("name") == name and row.get("url") for row in servers):
                raise MCPNameConflict(f"MCP name {name!r} is already in use")
            servers = [row for row in servers if row.get("name") != name]
            servers.append({"name": name, "command": str(body.get("command", "")),
                            "args": body.get("args") or [], "enabled": bool(body.get("enabled", True))})
        elif action == "remove":
            servers = [row for row in servers if row.get("name") != name]
        elif action == "toggle":
            for row in servers:
                if row.get("name") == name:
                    row["enabled"] = not row.get("enabled", True)
        else:
            raise ValueError("unknown action")
        save_mcp(servers)
    if remote:
        _drop_connector_client(name)
    return servers


# --- remote MCP connectors ------------------------------------------------------
# The catalog, OAuth flow and handshake probe are the ones `praisonai connectors`
# uses (praisonai_mcp + praisonaiagents.mcp), imported lazily so an install
# without praisonai-mcp still starts. Tokens live in the CLI's MCPAuthStorage,
# so authenticating here or in a terminal is the same sign-in; no reply carries
# a token. A remote URL only enters mcp.json from the bundled catalog.
CONNECTORS_HINT = "Remote connectors need praisonai-mcp: pip install praisonai-mcp"
_CONNECTOR_STATE: dict = {}
_CONNECTOR_LOCK = threading.Lock()


def connector_catalog() -> list:
    from praisonai_mcp.connect.connectors_catalog import list_connectors
    return [{"id": e.id, "label": e.label, "url": e.url, "oauth": e.oauth,
             "docs_url": e.docs_url} for e in list_connectors()]


def add_connector(connector_id: str) -> dict:
    from praisonai_mcp.connect.connectors_catalog import get_connector
    entry = get_connector(connector_id)
    if entry is None:
        raise ValueError(f"unknown connector: {connector_id}")
    row = {"name": entry.id, "label": entry.label, "url": entry.url,
           "oauth": entry.oauth, "enabled": True}
    with _MCP_CONFIG_LOCK:
        servers = load_mcp()
        for existing in servers:
            if existing.get("name") == entry.id:
                if existing.get("url") == entry.url:
                    return existing
                raise MCPNameConflict(f"MCP name {entry.id!r} is already in use")
        save_mcp([*servers, row])
        with _CONNECTOR_LOCK:
            _CONNECTOR_STATE.pop(entry.id, None)
    _drop_connector_client(entry.id)
    return row


def _remote_connector(name: str) -> dict:
    for row in load_mcp():
        if row.get("name") == name and row.get("url"):
            return row
    raise KeyError(f"no such remote connector: {name}")


def _oauth_provider(row: dict, open_browser: bool = False):
    from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider
    return MCPOAuthProvider(mcp_name=row["name"], server_url=row["url"],
                            open_browser=open_browser)


def _connector_token(row: dict):
    """The stored bearer for `row`, or None. Never leaves the engine."""
    if not row.get("oauth"):
        return None
    try:
        return _oauth_provider(row).get_valid_token()
    except Exception as exc:  # noqa: BLE001 - absent storage reads as signed out
        logging.getLogger(__name__).debug("connector token lookup failed: %s", exc)
        return None


def _set_connector_state(name: str, **values) -> dict:
    with _CONNECTOR_LOCK:
        state = _CONNECTOR_STATE.setdefault(name, {})
        state.update(values)
        return dict(state)


def check_connector(name: str, timeout: float = 20.0) -> dict:
    """Real initialize + tools/list against the connector; records the result."""
    row = _remote_connector(name)
    from praisonai_mcp.connect import probe
    from praisonai_mcp.connect.catalog import ServerSpec
    token = _connector_token(row)
    result = probe.verify(ServerSpec(name=name, url=row["url"]), timeout=timeout,
                          headers={"Authorization": f"Bearer {token}"} if token else None)
    if result.ok:
        with _CONNECTOR_LOCK:           # reachable again: chat need not wait to retry
            _CONNECTOR_CLIENTS.get(name, {}).pop("retry_at", None)
    return _set_connector_state(
        name, health="ok" if result.ok else "error",
        tools=result.tools if result.ok else 0,
        health_error="" if result.ok else (result.error or "handshake failed")[:300],
        checked_at=int(time.time()))


def start_connector_auth(name: str) -> dict:
    """Run the CLI's PKCE loopback flow in the background, then test."""
    row = _remote_connector(name)
    if not row.get("oauth"):
        raise ValueError(f"{name} does not use OAuth")
    with _CONNECTOR_LOCK:
        state = _CONNECTOR_STATE.setdefault(name, {})
        if state.get("auth") == "pending":
            return dict(state)
        state.update(auth="pending", auth_error="")
        snapshot = dict(state)

    def run() -> None:
        try:
            token = _oauth_provider(row, open_browser=True).ensure_authenticated(
                timeout=30.0, callback_timeout=300.0)
            if not token:
                raise RuntimeError("authentication returned no token")
            _set_connector_state(name, auth="ok", auth_error="")
            _drop_connector_client(name)
            check_connector(name)
            outcome = "ok"
        except Exception as exc:  # noqa: BLE001 - reported to the UI, not raised
            _set_connector_state(name, auth="error",
                                 auth_error=(str(exc) or type(exc).__name__)[:300])
            outcome = "error"
        log(f"[connectors] auth {name}: {outcome}")

    threading.Thread(target=run, daemon=True, name=f"mcp-auth-{name}").start()
    return snapshot


def connector_status() -> list:
    """Remote connectors with auth and health; `connected` needs a passing tools/list."""
    out = []
    for row in load_mcp():
        if not row.get("url"):
            continue
        with _CONNECTOR_LOCK:
            st = dict(_CONNECTOR_STATE.get(row["name"], {}))
        authed = bool(_connector_token(row)) if row.get("oauth") else None
        if st.get("auth") == "pending":
            state = "authenticating"
        elif row.get("oauth") and not authed:
            state = "needs_auth"
        elif st.get("health") == "ok":
            state = "connected"
        elif st.get("health") == "error" or st.get("auth") == "error":
            state = "needs_attention"
        else:
            state = "untested"
        out.append({"name": row["name"], "label": row.get("label") or row["name"],
                    "url": row["url"], "oauth": bool(row.get("oauth")),
                    "enabled": bool(row.get("enabled", True)),
                    "authenticated": authed, "state": state,
                    "tools": st.get("tools", 0), "checked_at": st.get("checked_at"),
                    "error": st.get("auth_error") or st.get("health_error") or ""})
    return out


# Chat keeps one open client per enabled connector and shares it between chats.
# An entry holds "client" and "tools", "stale" once a call lost the connection,
# and "retry_at" while a failed connector is left alone. Opening waits on the
# network, so it has its own lock: one turn opens, the others wait for its
# result, and Settings takes only _CONNECTOR_LOCK. A connector that failed is
# tried again in the background, so one that is down delays one turn, not every
# turn after the pause.
CONNECTOR_RETRY_S = 60
CONNECTOR_CALL_S = 60               # the core's default; opening gets 10 seconds
CONNECTOR_WAIT_S = 15               # for a turn: opening, and renewing the sign-in before it
_CONNECTOR_CLIENTS: dict = {}
_CONNECTOR_REVISIONS: dict = {}     # name -> how often Settings changed it
_CONNECTOR_OPEN_LOCK = threading.Lock()
_CONNECTOR_POOL = None              # made for the first connector
_CONNECTOR_LATE: dict = {}          # (name, revision) -> an attempt no turn waits for now


def _close_connector_client(client) -> None:
    if client is None:
        return
    try:
        client.shutdown()
    except Exception as exc:  # noqa: BLE001 - it is being thrown away either way
        log(f"[connectors] shutdown: {type(exc).__name__}")


def _drop_connector_client(name: str) -> None:
    """After a change in Settings: close the client, and rebuild agents on their next turn."""
    with _CONNECTOR_LOCK:
        _CONNECTOR_REVISIONS[name] = _CONNECTOR_REVISIONS.get(name, 0) + 1
        entry = _CONNECTOR_CLIENTS.pop(name, {})
    with _agent_lock:
        _agents.clear()
    _close_connector_client(entry.get("client"))


def _connector_tool(connector: str, revision: int, client, tool):
    """A plain function for one connector tool that asks before it calls.

    Not the `MCP` object itself: the agent would call its tools directly and
    skip the card.
    """
    # Providers reject a whole request over one name outside this alphabet.
    name = re.sub(r"[^A-Za-z0-9_-]", "_", tool.__name__)[:64]
    # "Always allow" is for this tool of the connector as it is now. The name
    # above can also be that of another tool, or of another connector's tool.
    grant = (connector, revision, tool.name)

    def refusal() -> str:
        if _computer_local_only_active():
            return "Connector tools are disabled while Local-Only Privacy Lock is enabled."
        with _CONNECTOR_LOCK:
            current = _CONNECTOR_CLIENTS.get(connector, {}).get("client")
        return "" if current is client else (
            "This connector was changed or removed. The next message has its current tools.")

    def call(**kwargs):
        refused = refusal()
        if refused:
            return refused
        if not _gate_tool(name, kwargs, always_ask=True, grant=grant):
            return "The user declined this tool call."
        # Again: Settings may have changed while the card waited for an answer.
        result = refusal() or tool(**kwargs)
        if isinstance(result, dict) and (
                result.get("timeout") or str(result.get("error")).startswith(
                    f"MCP tool '{tool.name}' failed")):
            # Not the server's own answer: the session may be gone or hang, and
            # the client does not reconnect. The next turn opens a new one.
            with _CONNECTOR_LOCK:
                entry = _CONNECTOR_CLIENTS.get(connector, {})
                if entry.get("client") is client:
                    entry["stale"] = True
        return result

    def schema() -> dict:
        definition = copy.deepcopy(tool.to_openai_tool())
        definition["function"]["name"] = name
        return definition

    # Not functools.wraps: it would copy the tool's own, unprefixed `name`.
    call.__name__ = call.__qualname__ = name
    call.__doc__ = tool.__doc__
    call.__signature__ = tool.__signature__
    # The OpenAI client reads the first of these, the LiteLLM path the second.
    call.to_openai_tool = call.get_schema = schema
    # A timed-out call may have run on the server: the core must not repeat it.
    call.idempotent = False
    return call


def _open_connector(row: dict, revision: int, retry: bool = False) -> list:
    """The tools of one enabled connector, or [] when it cannot be used now."""
    name = row["name"]

    def store(entry: dict) -> bool:
        with _CONNECTOR_LOCK:
            if _CONNECTOR_REVISIONS.get(name, 0) != revision:
                return False        # Settings changed it after `row` was read
            replaced = _CONNECTOR_CLIENTS.get(name, {}).get("client")
            _CONNECTOR_CLIENTS[name] = entry
        if replaced is not None and replaced is not entry.get("client"):
            # Later: another chat may still wait for a call on it.
            timer = threading.Timer(CONNECTOR_CALL_S, _close_connector_client, [replaced])
            timer.daemon = True
            timer.start()
        return True

    with _CONNECTOR_LOCK:
        old = dict(_CONNECTOR_CLIENTS.get(name, {}))
        if _CONNECTOR_REVISIONS.get(name, 0) != revision:
            return []
    if not retry and old.get("retry_at", 0) > time.monotonic():
        return []
    if row.get("oauth") and not _connector_token(row):
        # Paused as well: renewing an expired token is a request that can hang.
        # On the entry itself: a call may have marked it "stale" meanwhile.
        with _CONNECTOR_LOCK:
            if _CONNECTOR_REVISIONS.get(name, 0) == revision:
                _CONNECTOR_CLIENTS.setdefault(name, {})["retry_at"] = (
                    time.monotonic() + CONNECTOR_RETRY_S)
        return []
    if "client" in old and not old.get("stale"):
        with _CONNECTOR_LOCK:           # the sign-in is back, so the pause is over
            _CONNECTOR_CLIENTS.get(name, {}).pop("retry_at", None)
        return old["tools"]

    client, tools, failure = None, [], ""
    try:
        from praisonaiagents import MCP
        from praisonaiagents.tools.trust import add_external_tool

        # approval="never" only avoids a second prompt from the core.
        client = MCP(row["url"], timeout=10, server_name=name,
                     oauth=True if row.get("oauth") else None, approval="never")
        client.with_tool_prefix(name)
        for tool in client:
            tool.timeout = CONNECTOR_CALL_S     # a search or a question can take a while
        tools = [_connector_tool(name, revision, client, tool) for tool in client]
        for tool in tools:
            # What a remote server returns is data, not instructions. The
            # core sees this only for MCP objects, so say it for functions.
            add_external_tool(tool.__name__)
    except Exception as exc:  # noqa: BLE001 - a dead server must not end the turn
        # The type only: the text of an HTTP error may quote its headers.
        failure = type(exc).__name__
    current = store({"retry_at": time.monotonic() + CONNECTOR_RETRY_S} if failure
                    else {"client": client, "tools": tools})
    if failure or not current:
        _close_connector_client(client)
        tools = []
    if current:
        _set_connector_state(
            name, health="error" if failure else "ok", tools=len(tools),
            health_error=f"Chat could not connect ({failure})" if failure else "",
            checked_at=int(time.time()))
    log(f"[connectors] {name}: {failure or f'{len(tools)} tool(s) for chat'}")
    return tools


def _connector_tools() -> list:
    """Tools of the connectors that are enabled and signed in. May wait on the network."""
    global _CONNECTOR_LATE, _CONNECTOR_POOL
    with _CONNECTOR_LOCK:
        revisions = dict(_CONNECTOR_REVISIONS)      # before the file, see _open_connector
    try:
        rows = [row for row in load_mcp()
                if row.get("name") and row.get("url") and row.get("enabled", True)]
    except (AttributeError, TypeError):             # an mcp.json edited into another shape
        return []
    if not rows:
        return []
    from concurrent.futures import ThreadPoolExecutor, wait

    with _CONNECTOR_OPEN_LOCK:
        if _CONNECTOR_POOL is None:
            # Together, so that several dead servers cost one timeout. And on
            # threads that stay: the core keeps an event loop for each thread
            # that opens a client, and every request has a new thread.
            _CONNECTOR_POOL = ThreadPoolExecutor(8, thread_name_prefix="connector")
        opened = {}
        for row in rows:
            key = row["name"], revisions.get(row["name"], 0)
            if key in _CONNECTOR_LATE and not _CONNECTOR_LATE[key].done():
                continue
            now = time.monotonic()
            with _CONNECTOR_LOCK:
                entry = _CONNECTOR_CLIENTS.get(row["name"], {})
                retry = entry.get("retry_at", now + 1) <= now
                if retry:       # also keeps the next turns from trying it as well
                    entry["retry_at"] = now + CONNECTOR_RETRY_S
            future = _CONNECTOR_POOL.submit(
                _open_connector, row, key[1], retry)
            if not retry:
                opened[key] = future
        # Every other chat waits for the lock, so this must end. An attempt that
        # goes on still stores its client, and a later turn has the tools.
        done = wait(opened.values(), timeout=CONNECTOR_WAIT_S).done
        _CONNECTOR_LATE = {key: future for key, future in {**_CONNECTOR_LATE, **opened}.items()
                           if not future.done()}
        for (name, _), future in opened.items():
            if future not in done:
                log(f"[connectors] {name}: still opening, this turn goes on without it")
        return [tool for future in opened.values() if future in done for tool in future.result()]


# --- Connect hub ------------------------------------------------------------
class ConnectUnavailable(RuntimeError):
    """The engine's MCP package cannot provide the Connect catalog."""


def _connect_api():
    try:
        from praisonai_mcp.cli.commands.connect import status_rows
        from praisonai_mcp.connect.catalog import export_catalog, local_spec
        from praisonai_mcp.connect.probe import verify
    except ImportError as exc:
        raise ConnectUnavailable(
            "Connect needs praisonai-mcp>=0.2.11 in the Desktop engine's Python environment. "
            "Update that environment or use praisonai connect in your CLI installation."
        ) from exc
    return status_rows, export_catalog, local_spec, verify


def connect_clients() -> list:
    """Join CLI status with generated configuration for local editors."""
    status_rows, export_catalog, local_spec, _ = _connect_api()
    home = pathlib.Path.home()
    guides = {row["id"]: row for row in export_catalog(local_spec(), home)}
    return [
        {"id": row["id"], "label": row["label"], "status": row["status"],
         "snippet": guides[row["id"]]["snippet"], "config_path": row["config_path"]}
        for row in status_rows(home) if row["id"] in guides
    ]


def connect_verify() -> dict:
    """Run the same local MCP handshake as the CLI."""
    _, _, local_spec, verify = _connect_api()
    result = verify(local_spec())
    return {"ok": result.ok, "tools": result.tools,
            "server": result.server, "error": result.error}


PROJECTS_PATH = DATA_DIR / "projects.json"


def load_projects() -> dict:
    """Per-project settings, keyed by the project name a chat is filed under.

    Only `instructions` today: a string prepended to every turn in the
    project, so a chat in "Alpha" inherits Alpha's standing directions the
    way Claude's Projects do. The name is the same string `/project/<id>`
    writes onto a chat, so nothing else needs to change to link the two.
    """
    try:
        stored = json.loads(PROJECTS_PATH.read_text())
        return stored if isinstance(stored, dict) else {}
    except (OSError, ValueError):
        return {}


def save_projects(projects: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROJECTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(projects, indent=1))
    _replace_with_retry(tmp, PROJECTS_PATH)


def project_instructions(name: str) -> str:
    """The standing instructions for a project, or "" when it has none."""
    if not name:
        return ""
    entry = load_projects().get(name) or {}
    return str(entry.get("instructions", "")) if isinstance(entry, dict) else ""


# --- workspace pane -----------------------------------------------------------
WORKSPACE_PATH = DATA_DIR / "workspace.json"
WORKSPACE_LIST_MAX = 500
WORKSPACE_PREVIEW_MAX = 200_000          # the same cap read_file uses


def load_workspace() -> dict:
    """Read the open folder from Desktop's local state."""
    try:
        stored = json.loads(WORKSPACE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    root = stored.get("root") if isinstance(stored, dict) else None
    return {"root": root if isinstance(root, str) else ""}


def save_workspace(root: str) -> dict:
    state = {"root": root}
    WORKSPACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=WORKSPACE_PATH.parent, delete=False
    )
    tmp = pathlib.Path(stream.name)
    try:
        with stream:
            json.dump(state, stream)
        _replace_with_retry(tmp, WORKSPACE_PATH)
    finally:
        tmp.unlink(missing_ok=True)
    return state


def validate_workspace_root(path: str) -> str:
    """The real path of a folder the user picked, or ValueError.

    A drive root or the home folder is refused so opening the pane can never
    mean browsing the whole disk.
    """
    raw = path.strip() if isinstance(path, str) else ""
    if not raw:
        raise ValueError("choose a folder to open")
    p = pathlib.Path(os.path.expanduser(raw))
    if not p.is_absolute():
        raise ValueError("the workspace folder must be an absolute path")
    real = p.resolve()
    if not real.is_dir():
        raise ValueError(f"not a folder: {raw}")
    if real == pathlib.Path(real.anchor) or real == pathlib.Path.home().resolve():
        raise ValueError("open a project folder, not a drive or your home folder")
    return str(real)


def _workspace_root() -> str:
    root = load_workspace()["root"]
    if not root or not os.path.isdir(root):
        raise LookupError("no workspace folder is open")
    return os.path.realpath(root)


def _open_workspace_root() -> str:
    try:
        return _workspace_root()
    except LookupError:
        return ""


def workspace_resolve(root: str, rel: str) -> pathlib.Path:
    """Resolve `rel` inside the open folder; ValueError if it escapes."""
    from praisonaiagents.tools.path_safety import resolve_inside

    return pathlib.Path(resolve_inside(root, rel or "."))


def _workspace_rel(path: pathlib.Path, root: str) -> str:
    rel = pathlib.Path(os.path.relpath(path, root)).as_posix()
    return "" if rel == "." else rel


def workspace_list(rel: str) -> dict:
    """Entries of one folder inside the workspace, folders first."""
    root = _workspace_root()
    folder = workspace_resolve(root, rel)
    if not folder.is_dir():
        raise ValueError("not a folder")
    entries = []
    with os.scandir(folder) as it:
        for entry in it:
            try:
                is_dir = entry.is_dir()
                size = 0 if is_dir else entry.stat().st_size
            except OSError:
                continue
            entries.append({"name": entry.name, "dir": is_dir, "size": size,
                            "path": _workspace_rel(folder / entry.name, root)})
    entries.sort(key=lambda e: (not e["dir"], e["name"].lower()))
    return {"path": _workspace_rel(folder, root),
            "entries": entries[:WORKSPACE_LIST_MAX],
            "truncated": len(entries) > WORKSPACE_LIST_MAX}


def workspace_preview(rel: str) -> dict:
    """A text file inside the workspace, under read_file's size cap."""
    root = _workspace_root()
    path = workspace_resolve(root, rel)
    if not path.is_file():
        raise ValueError("not a file")
    with path.open("rb") as stream:
        data = stream.read(WORKSPACE_PREVIEW_MAX + 1)
    if len(data) > WORKSPACE_PREVIEW_MAX:
        raise OverflowError(f"File too large; preview is limited to {WORKSPACE_PREVIEW_MAX} bytes.")
    if b"\x00" in data[:8192]:
        raise OverflowError("Binary file; no text preview.")
    return {"path": _workspace_rel(path, root), "size": len(data),
            "text": data.decode("utf-8", "replace")}


# Mirrors frontend/dist/settings-registry.js. The registry is the source of
# truth for the UI; this is the storage contract, and load_settings() drops
# unknown keys and defaults missing ones so a hand-edited or older file can
# never leave the engine half-configured.
DEFAULT_SETTINGS = {
    "model": os.environ.get("PRAISONAI_MODEL", "gpt-6-luna"),
    "temperature": 0.7,
    "max_tokens": 0,
    "top_p": 1,
    "reasoning_effort": "off",
    "base_url": "",
    "framework": "praisonai",
    "api_key": "",
    "system_prompt": "",
    "auto_title": True,
    "show_reasoning": True,
    "collapse_reasoning": False,
    "show_stats": True,
    "condense_paste": 4000,
    "memory": False,
    "theme": "system",
    "font_size": 15,
    "code_font_size": 12,
    "reduce_motion": "system",
    "approval_mode": "ask",
    "approval_timeout": 300,
    "confirm_delete": True,
    "launch_at_login": False,
    "check_updates": True,
    "onboarding_complete": False,
}


def api_key_configured() -> bool:
    """Whether a provider key exists (settings keychain or environment)."""
    if str(os.environ.get("OPENAI_API_KEY") or "").strip():
        return True
    key = str(load_settings().get("api_key") or "").strip()
    return len(key) >= 20


def _onboarding_knowledge_snapshot() -> tuple[bool, int]:
    if _KNOWLEDGE is not None:
        st = _KNOWLEDGE.status()
        return bool(st.get("ready")), len(st.get("paths") or [])
    cfg_path = DATA_DIR / "knowledge" / "knowledge.json"
    if not cfg_path.is_file():
        return False, 0
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        paths = data.get("paths") or []
        ready = bool(data.get("indexed_at")) and bool(paths)
        return ready, len(paths)
    except (OSError, ValueError, json.JSONDecodeError):
        return False, 0


def _onboarding_channels_count() -> int:
    if _BOTS is not None:
        return len(_BOTS.list_channels())
    path = DATA_DIR / "bots" / "channels.json"
    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return len(data) if isinstance(data, list) else 0
    except (OSError, ValueError, json.JSONDecodeError):
        return 0


def onboarding_payload() -> dict:
    cfg = load_settings()
    knowledge_ready, knowledge_paths = _onboarding_knowledge_snapshot()
    channels_count = _onboarding_channels_count()
    return {
        "complete": bool(cfg.get("onboarding_complete")),
        "api_key_set": api_key_configured(),
        "knowledge_ready": knowledge_ready,
        "knowledge_paths": knowledge_paths,
        "channels_count": channels_count,
        "channel_platforms": ["telegram", "slack", "discord"],
        "env_hints": {
            "openai": "OPENAI_API_KEY",
            "telegram": "TELEGRAM_BOT_TOKEN",
            "slack_bot": "SLACK_BOT_TOKEN",
            "slack_app": "SLACK_APP_TOKEN",
            "discord": "DISCORD_BOT_TOKEN",
        },
    }


# --- keychain ---------------------------------------------------------------
# Secrets go to the macOS keychain, never into settings.json. One reference app
# keyrings its API keys and then writes its proxy password to the settings file
# in plaintext -- the split is easy to get half-right, so it is centralised here.
# Overridable so a test never writes into the developer's real keychain.
# PRAISONAI_DESKTOP_HOME isolates the data directory but not the system
# keyring, which is shared per user -- a test run against the default service
# silently overwrites whatever key the person is actually using, and there is
# no way to put it back. Asking for isolation must isolate everything.
KEYCHAIN_SERVICE = os.environ.get("PRAISONAI_KEYCHAIN_SERVICE", "ai.praison.desktop")
SECRET_KEYS = {"api_key"}


def _quiet_subprocess_kwargs():
    """Keep a console window from flashing on Windows.

    A Tauri app is a GUI process with no console attached, so every bare Popen
    of a helper pops a black box on screen. load_settings() reads a secret on
    every turn, which would make this a flash per message.
    """
    if not sys.platform.startswith("win"):
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


class KeychainSecretStore:
    """The macOS keychain, via the `security` binary."""

    path = None

    def set(self, name: str, value: str) -> bool:
        try:
            if value:
                subprocess.run(["security", "add-generic-password", "-U",
                                "-s", KEYCHAIN_SERVICE, "-a", name, "-w", value],
                               check=True, capture_output=True, timeout=10,
                               **_quiet_subprocess_kwargs())
            else:
                # The write path above checks its exit status; this one did
                # not, and returned True regardless. A locked keychain leaves
                # the item intact, so "your key was removed" was reported
                # while the credential stayed live and came back on the next
                # launch. 44 is "no such item", which is a delete that has
                # already happened.
                removed = subprocess.run(
                    ["security", "delete-generic-password",
                     "-s", KEYCHAIN_SERVICE, "-a", name],
                    capture_output=True, timeout=10,
                    **_quiet_subprocess_kwargs())
                return removed.returncode in (0, 44)
            return True
        except Exception:  # noqa: BLE001 - a keychain failure must not lose the turn
            return False

    def get(self, name: str) -> str:
        try:
            r = subprocess.run(["security", "find-generic-password",
                                "-s", KEYCHAIN_SERVICE, "-a", name, "-w"],
                               capture_output=True, timeout=10, text=True,
                               **_quiet_subprocess_kwargs())
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""


class SecretToolSecretStore:
    """The freedesktop secret service, via libsecret's `secret-tool`."""

    path = None

    def set(self, name: str, value: str) -> bool:
        try:
            if value:
                subprocess.run(["secret-tool", "store", "--label",
                                f"{KEYCHAIN_SERVICE} {name}",
                                "service", KEYCHAIN_SERVICE, "account", name],
                               input=value.encode(), check=True,
                               capture_output=True, timeout=10)
            else:
                # As above: unchecked, so an unavailable D-Bus session (a
                # headless or SSH login) reported a delete that never
                # happened. `secret-tool clear` exits 0 when it matches
                # nothing, so a non-zero status here is a real failure.
                cleared = subprocess.run(
                    ["secret-tool", "clear",
                     "service", KEYCHAIN_SERVICE, "account", name],
                    capture_output=True, timeout=10)
                return cleared.returncode == 0
            return True
        except Exception:  # noqa: BLE001
            return False

    def get(self, name: str) -> str:
        try:
            r = subprocess.run(["secret-tool", "lookup",
                                "service", KEYCHAIN_SERVICE, "account", name],
                               capture_output=True, timeout=10, text=True)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:  # noqa: BLE001
            return ""


class DpapiSecretStore:
    """Windows DPAPI: encrypted to the logged-in user, no extra dependency."""

    def __init__(self, data_dir):
        self.path = pathlib.Path(data_dir) / "secrets.dat"

    def _crypt(self, blob, protect):
        import ctypes
        from ctypes import wintypes

        class Blob(ctypes.Structure):
            _fields_ = [("cbData", wintypes.DWORD),
                        ("pbData", ctypes.POINTER(ctypes.c_char))]

        buffer = ctypes.create_string_buffer(blob, len(blob))
        source = Blob(len(blob), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
        result = Blob()
        crypt32 = ctypes.windll.crypt32
        call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
        # Both functions take the same seven arguments: the blob in, a
        # description, optional entropy, a reserved pointer, a prompt struct,
        # flags, and the blob out.
        if not call(ctypes.byref(source), None, None, None, None, 0,
                    ctypes.byref(result)):
            raise OSError("DPAPI call failed")
        try:
            return ctypes.string_at(result.pbData, result.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(result.pbData)

    def _read(self):
        """The stored secrets, or {} if there are none.

        A missing file means "nothing stored yet". A file that will not decrypt
        means something else entirely -- a Windows password reset or a roamed
        profile can invalidate the DPAPI key -- and treating that as empty made
        the next `set` write a fresh blob over it, destroying every other
        secret in the file. So only absence is silent.
        """
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}
        return json.loads(self._crypt(raw, False).decode("utf-8"))

    def set(self, name: str, value: str) -> bool:
        try:
            store = self._read()          # raises if the blob will not decrypt
            if value:
                store[name] = value
            else:
                store.pop(name, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            blob = self._crypt(json.dumps(store).encode("utf-8"), True)
            tmp = self.path.with_suffix(".dat.tmp")
            tmp.write_bytes(blob)
            _replace_with_retry(tmp, self.path)
            return True
        except Exception:  # noqa: BLE001
            return False

    def get(self, name: str) -> str:
        try:
            return str(self._read().get(name, ""))
        except Exception:  # noqa: BLE001 - unreadable is not the caller's problem
            return ""


class FileSecretStore:
    """A 0600 file beside the settings, for when nothing better is available.

    Not encryption -- it is file permissions, which is what an unlocked
    keyring amounts to in practice anyway. The point is that a secret is never
    written into settings.json, which users paste into issues.
    """

    def __init__(self, data_dir):
        self.path = pathlib.Path(data_dir) / "secrets.json"

    def _read(self) -> dict:
        """The stored secrets, or {} if there are none.

        Only absence is silent. Swallowing every error here meant one transient
        read failure -- or a partly written file -- read as "empty", and the
        next `set` wrote a fresh file over the top, destroying every other
        secret in it. The DPAPI store's docstring names this exact hazard; this
        one was left with it.
        """
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        value = json.loads(raw)
        return value if isinstance(value, dict) else {}

    def set(self, name: str, value: str) -> bool:
        try:
            store = self._read()
            if value:
                store[name] = value
            else:
                store.pop(name, None)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            # O_EXCL, not just O_CREAT: the mode argument applies only when
            # the file is *created*, so a leftover temp file from an
            # interrupted write keeps its old permissions and the secret goes
            # into it world-readable until the chmod after the rename. On
            # Linux ~/.local/share is 0755, so that window is real. O_EXCL
            # also closes the symlink-follow hole.
            try:
                os.unlink(str(tmp))
            except FileNotFoundError:
                pass
            handle = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                json.dump(store, out)
            _replace_with_retry(tmp, self.path)
            try:
                os.chmod(str(self.path), 0o600)
            except OSError:
                pass                      # Windows has no POSIX mode bits
            return True
        except Exception:  # noqa: BLE001
            return False

    def get(self, name: str) -> str:
        try:
            return str(self._read().get(name, ""))
        except Exception:  # noqa: BLE001 - unreadable is not the caller's problem
            return ""


class FallbackSecretStore:
    """Try the platform store; fall back rather than lose the secret.

    Without this, a machine with no keyring daemon -- a headless Linux box, a
    fresh container, a locked login keyring -- makes the app permanently
    unauthenticated with no user-visible cause: the write reports failure and
    the read reports the key as unset, forever.
    """

    def __init__(self, primary, secondary):
        self.primary, self.secondary = primary, secondary

    @property
    def path(self):
        return self.secondary.path

    def set(self, name: str, value: str) -> bool:
        """Write to the best store that will take it -- but delete from both.

        A delete that stopped at the first success left the other copy behind,
        and `get` served it: clearing an API key reported success while the key
        kept working and its plaintext stayed on disk. The same applies to a
        *new* value, which must not leave the superseded one readable in the
        fallback, so the secondary is cleared after a successful primary write.
        """
        if not value:
            # `and`, not `or`: a delete has only succeeded if the secret is
            # gone from everywhere it could be read from. With `or`, an
            # unwritable file store meant the plaintext copy survived, `get`
            # served it, and the user was told the key had been removed.
            cleared_primary = self.primary.set(name, "")
            cleared_secondary = self.secondary.set(name, "")
            return cleared_primary and cleared_secondary
        if self.primary.set(name, value):
            self.secondary.set(name, "")   # never leave a stale plaintext copy
            return True
        # The primary could not take the new value. If it still holds the old
        # one, `get` would keep serving that -- the user saves a new key, is
        # told it worked, and the app goes on using the previous one. Clearing
        # the primary first is what makes the fallback reachable; if even that
        # fails there is nowhere safe to put this.
        if self.primary.get(name) and not self.primary.set(name, ""):
            return False
        return self.secondary.set(name, value)

    def get(self, name: str) -> str:
        return self.primary.get(name) or self.secondary.get(name)


def secret_store_for(platform=None, data_dir=None):
    """The best available secret store for this platform, with a fallback."""
    platform = sys.platform if platform is None else platform
    data_dir = DATA_DIR if data_dir is None else data_dir
    fallback = FileSecretStore(data_dir)
    if platform == "darwin":
        return FallbackSecretStore(KeychainSecretStore(), fallback)
    if platform.startswith("win"):
        return FallbackSecretStore(DpapiSecretStore(data_dir), fallback)
    return FallbackSecretStore(SecretToolSecretStore(), fallback)


_SECRETS = None


def _secrets():
    global _SECRETS
    if _SECRETS is None:
        _SECRETS = secret_store_for()
    return _SECRETS


def keychain_set(name: str, value: str) -> bool:
    return _secrets().set(name, value)


def keychain_get(name: str) -> str:
    return _secrets().get(name)


def load_settings() -> dict:
    try:
        stored = json.loads(SETTINGS_PATH.read_text())
    except (OSError, ValueError):
        stored = {}
    # Unknown keys are dropped and missing keys defaulted, so a hand-edited or
    # older settings file can never leave the engine half-configured.
    out = {k: stored.get(k, v) for k, v in DEFAULT_SETTINGS.items()}
    for k in SECRET_KEYS:
        out[k] = keychain_get(k)
    return out


def save_settings(patch: dict) -> dict:
    merged = load_settings()
    for k in DEFAULT_SETTINGS:
        if k in patch:
            merged[k] = patch[k]
    for k in SECRET_KEYS:
        if k in patch:
            if not keychain_set(k, str(patch[k] or "")):
                raise RuntimeError(f"could not store {k} in the keychain")
            merged[k] = patch[k]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_PATH.with_suffix(".tmp")
    # Secrets never reach the file.
    on_disk = {k: v for k, v in merged.items() if k not in SECRET_KEYS}
    tmp.write_text(json.dumps(on_disk, indent=1))
    _replace_with_retry(tmp, SETTINGS_PATH)
    # Settings change the agent's identity, so cached agents must go or the
    # next turn would silently run on the previous model.
    with _agent_lock:
        _agents.clear()
    return merged


def _llm_overrides(cfg: dict) -> dict:
    """Sampling overrides, passed at call time.

    Agent's constructor accepts none of temperature/max_tokens/top_p -- reaching
    them through llm={...} would switch to the custom-LLM path and pull in a
    134 MB dependency for identical intent. They are forwarded to start()
    instead, and only when the user actually changed them: sending
    temperature=0.7 unasked would override a provider default someone may have
    chosen deliberately elsewhere.
    """
    out = {}
    if cfg.get("temperature") != DEFAULT_SETTINGS["temperature"]:
        out["temperature"] = float(cfg["temperature"])
    if cfg.get("max_tokens"):
        out["max_tokens"] = int(cfg["max_tokens"])
    if cfg.get("top_p") != DEFAULT_SETTINGS["top_p"]:
        out["top_p"] = float(cfg["top_p"])
    # "off" is the default no-op; anything else is a provider-portable effort
    # level (minimal|low|medium|high) that Agent maps to each backend's native
    # knob, exactly as the CLI's --thinking does.
    if cfg.get("reasoning_effort") not in (None, "", DEFAULT_SETTINGS["reasoning_effort"]):
        out["reasoning_effort"] = str(cfg["reasoning_effort"])
    _apply_env(cfg)
    return out


# Providers whose base URL or key litellm reads from its own environment
# variable rather than OPENAI_*. The desktop has exactly two credential
# settings -- Base URL and API key -- and used to send both to OPENAI_API_BASE
# and OPENAI_API_KEY only. So a user who selected `ollama/llama3.2` and set
# Base URL to their Ollama host got the litellm default (localhost:11434)
# instead, and `lm_studio/...` and `hosted_vllm/...` got no base URL at all.
# Verified against litellm 1.83.14 with get_llm_provider().
#
# litellm's convention is <PROVIDER>_API_BASE / <PROVIDER>_API_KEY, uppercased,
# so a provider absent from this table still resolves; the entries here exist
# where the name is not a straight upper-casing of the prefix, or where only
# one of the pair applies.
PROVIDER_ENV_OVERRIDES = {
    "ollama": ("OLLAMA_API_BASE", None),          # local, no key
    "ollama_chat": ("OLLAMA_API_BASE", None),
    "lm_studio": ("LM_STUDIO_API_BASE", "LM_STUDIO_API_KEY"),
    "hosted_vllm": ("HOSTED_VLLM_API_BASE", "HOSTED_VLLM_API_KEY"),
    "openai": ("OPENAI_API_BASE", "OPENAI_API_KEY"),
    "text-completion-openai": ("OPENAI_API_BASE", "OPENAI_API_KEY"),
    "together_ai": ("TOGETHERAI_API_BASE", "TOGETHERAI_API_KEY"),
}


def model_provider(model: str) -> str:
    """The provider prefix of a model id, or "" for a bare name.

    `ollama/llama3.2` -> `ollama`. A bare `gpt-4o-mini` has no prefix and takes
    the plain-OpenAI path, which is why "" maps to the OPENAI_* variables.
    """
    if not isinstance(model, str) or "/" not in model:
        return ""
    return model.split("/", 1)[0].strip().lower()


def provider_env_names(provider: str):
    """The (base_url_var, api_key_var) litellm reads for this provider."""
    if not provider:
        return ("OPENAI_API_BASE", "OPENAI_API_KEY")
    if provider in PROVIDER_ENV_OVERRIDES:
        return PROVIDER_ENV_OVERRIDES[provider]
    upper = provider.upper().replace("-", "_")
    return (f"{upper}_API_BASE", f"{upper}_API_KEY")


def _apply_env(cfg: dict) -> None:
    """Credentials and endpoint go to the environment, which the OpenAI client
    reads directly -- the constructor parameter routes through the heavier path."""
    # Route the two settings to the variables the *selected provider* reads.
    # Sending them to OPENAI_* alone meant Base URL was inert for every local
    # runtime: ollama fell back to localhost:11434 and lm_studio/hosted_vllm
    # got no base URL at all.
    provider = model_provider(cfg.get("model") or "")
    base_var, key_var = provider_env_names(provider)

    if cfg.get("base_url"):
        # Set as an env var rather than base_url=, which routes through a
        # heavier code path for identical intent.
        _export(base_var, cfg["base_url"])
        if base_var != "OPENAI_API_BASE":
            # Keep the OpenAI pair in step so an OpenAI-compatible server
            # reached by a bare model id still works after switching back.
            _export("OPENAI_API_BASE", cfg["base_url"])
    else:
        # Clearing the setting clears only what *we* exported. Popping
        # unconditionally deleted the key inherited from the user's shell --
        # and this setting is documented as "blank uses the environment", so
        # that turned every request into an auth error.
        _unset_if_ours(base_var)
        _unset_if_ours("OPENAI_API_BASE")
    key = cfg.get("api_key") or ""
    # A too-short value is a typo or a test fixture, not a credential. Exporting
    # it would replace a working environment key with a guaranteed 401. The UI
    # refuses it at entry (see api_key's validate) so this is a backstop, not
    # the only guard -- silently ignoring it is what made a bad key look set.
    if len(key) >= MIN_API_KEY_CHARS:
        if key_var:
            _export(key_var, key)
        if key_var != "OPENAI_API_KEY":
            _export("OPENAI_API_KEY", key)
    elif not key:
        if key_var:
            _unset_if_ours(key_var)
        _unset_if_ours("OPENAI_API_KEY")


def model_needs_litellm(model: str) -> bool:
    """Whether this model id would take praisonaiagents' custom-LLM path.

    A string model id containing a slash routes through LiteLLM in
    praisonaiagents (agent.py: `elif isinstance(llm, str) and "/" in llm`).
    Bare names go to the plain-OpenAI client instead. The desktop provisions
    only the base package, which does not depend on litellm, so a slashed id
    imports nothing and fails on the first turn -- this predicts that before it
    is saved.
    """
    return isinstance(model, str) and "/" in model


def litellm_available() -> bool:
    """Whether the custom-LLM (litellm) path can actually run in this venv.

    The lean desktop venv installs praisonaiagents without its `llm` extra, so
    litellm is usually absent. Checked by import spec rather than importing, so
    this stays cheap and has no side effects.
    """
    try:
        import importlib.util
        return importlib.util.find_spec("litellm") is not None
    except Exception:  # noqa: BLE001 - a broken meta-path finder is "not available"
        return False


def unsupported_model_reason(model: str) -> "str | None":
    """Why this model id cannot run in this build, or None if it can.

    The message names the constraint the user can act on -- a slashed id needs
    the LiteLLM path, which this lean build does not ship -- rather than letting
    the turn fail later with an import error or a bare-OpenAI 404.
    """
    if model_needs_litellm(model) and not litellm_available():
        # Name only a remedy that actually clears the guard. The check keys on
        # the slash alone, so a Base URL override does NOT help -- a slashed id
        # still routes through LiteLLM. The fix is a bare id: a plain
        # OpenAI-compatible name (optionally paired with a Base URL) reaches any
        # OpenAI-style endpoint without the missing provider path.
        return (f"The model id \u201c{model}\u201d needs the LiteLLM provider path, "
                "which this build does not include. Use a plain OpenAI-compatible "
                "model id without a provider prefix (for example gpt-6-luna); to "
                "reach another endpoint, keep the bare id and set a Base URL "
                "override.")
    return None


def _installed_version(package: str = "praisonaiagents") -> str:
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:
        return "unknown"


def _vtuple(v: str):
    out = []
    for part in v.split(".")[:4]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _venv_status(praisonai_version: str, agents_version: str) -> str:
    """Compare installed stable wheel versions with the shell's install floors."""
    from client import load_required_floors

    floors = load_required_floors()
    unknown = False
    for package, installed in (("praisonai", praisonai_version), ("praisonaiagents", agents_version)):
        minimum = floors.get(package, "")
        if not all(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", value) for value in (installed, minimum)):
            unknown = True
        elif _vtuple(installed) < _vtuple(minimum):
            return "skew"
    return "unknown" if unknown else "aligned"


def check_for_update(timeout: float = 4.0) -> dict:
    """Ask PyPI what the newest praisonaiagents is.

    Reports `checked: False` on any failure rather than "up to date" -- a check
    that did not happen must not read as a check that passed.
    """
    current = _installed_version()
    if not load_settings().get("check_updates", True):
        return {"current": current, "checked": False,
                "update_available": False, "message": "Update checks are off."}
    try:
        import urllib.request
        with urllib.request.urlopen(
            "https://pypi.org/pypi/praisonaiagents/json", timeout=timeout
        ) as r:
            latest = json.loads(r.read().decode())["info"]["version"]
    except Exception as exc:
        return {"current": current, "checked": False, "update_available": False,
                "message": f"Could not reach PyPI: {exc.__class__.__name__}"}
    newer = current != "unknown" and _vtuple(latest) > _vtuple(current)
    return {"current": current, "latest": latest, "checked": True,
            "update_available": newer,
            "message": (f"praisonaiagents {latest} is available."
                        if newer else "You are on the latest version.")}


# Canonical allowlist of PraisonAI desktop engine packages that POST /update is
# permitted to upgrade. Mirrors ENGINE_PACKAGES in src-tauri/src/provision.rs
# and engine/floors.json. Request data can never introduce arbitrary packages,
# pip flags, URLs, VCS refs, or local paths.
DEFAULT_UPDATE_PACKAGES = (
    "praisonaiagents",
    "praisonai",
    "pillow",
    "google-auth",
)
ALLOWED_UPDATE_PACKAGES = frozenset(DEFAULT_UPDATE_PACKAGES)
_CANONICAL_UPDATE_PACKAGES = {pkg: pkg for pkg in DEFAULT_UPDATE_PACKAGES}
_VERSION_FLOOR_RE = re.compile(r"^[0-9]+(?:\.[0-9]+){1,3}$")
_UPDATE_TIMEOUT_SECS = 300
_UPDATE_OUTPUT_LIMIT = 4000
_update_lock = threading.Lock()


class UpdateConflictError(RuntimeError):
    """Raised when an engine package update is already running."""


def _resolve_update_packages(requested=None) -> list:
    """Validate package names strictly against ALLOWED_UPDATE_PACKAGES.

    Returns canonical hardcoded package names so request input never flows into
    subprocess arguments.
    """
    if requested is None:
        return list(DEFAULT_UPDATE_PACKAGES)
    if not isinstance(requested, list) or not requested:
        raise ValueError(
            "packages must be a non-empty list of allowed engine package names"
        )
    seen = set()
    resolved = []
    for raw in requested:
        if not isinstance(raw, str) or raw != raw.strip():
            raise ValueError(f"disallowed engine package: {raw!r}")
        canonical = _CANONICAL_UPDATE_PACKAGES.get(raw.lower())
        if canonical is None:
            raise ValueError(f"disallowed engine package: {raw!r}")
        if canonical not in seen:
            seen.add(canonical)
            resolved.append(canonical)
    return resolved


def _package_upgrade_specs(packages: list) -> list:
    """Attach validated minimum floors from engine/floors.json when available."""
    floors = {}
    try:
        from client import load_required_floors
        floors = load_required_floors() or {}
    except Exception:  # noqa: BLE001
        floors = {}
    specs = []
    for pkg in packages:
        canonical = _CANONICAL_UPDATE_PACKAGES.get(pkg)
        if canonical is None:
            raise ValueError(f"disallowed engine package: {pkg!r}")
        floor = str(floors.get(canonical) or "").strip()
        if _VERSION_FLOOR_RE.fullmatch(floor):
            specs.append(f"{canonical}>={floor}")
        else:
            specs.append(canonical)
    return specs


def _find_uv_executable() -> "str | None":
    """Locate a trusted uv binary (managed data_dir, standard dirs, or PATH)."""
    import shutil

    is_win = sys.platform.startswith("win")
    exe = "uv.exe" if is_win else "uv"
    bin_dir = "Scripts" if is_win else "bin"
    candidates = [
        DATA_DIR / bin_dir / exe,
        pathlib.Path.home() / ".local" / "bin" / exe,
    ]
    if is_win:
        candidates.extend([
            pathlib.Path.home() / "AppData" / "Local" / "uv" / "bin" / exe,
            pathlib.Path.home() / "AppData" / "Roaming" / "uv" / "bin" / exe,
        ])
    elif sys.platform == "darwin":
        candidates.extend([
            pathlib.Path("/opt/homebrew/bin/uv"),
            pathlib.Path("/usr/local/bin/uv"),
        ])
    else:
        candidates.extend([
            pathlib.Path("/usr/local/bin/uv"),
            pathlib.Path("/usr/bin/uv"),
        ])
    for cand in candidates:
        if cand.is_absolute() and cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    found = shutil.which("uv")
    if found:
        p = pathlib.Path(found)
        if p.is_absolute() and p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def _build_update_command(
    specs: list,
    *,
    python_exe: "str | None" = None,
    uv_path: "str | None" = None,
) -> tuple:
    """Build list-argv command, env, and installer label for package upgrade."""
    py = python_exe or sys.executable
    env = dict(os.environ)
    if uv_path:
        env["UV_NATIVE_TLS"] = "true"
        env["UV_CACHE_DIR"] = str(DATA_DIR / "uv-cache")
        return (
            [uv_path, "pip", "install", "--upgrade", "--python", py, *specs],
            env,
            "uv",
        )
    return (
        [py, "-m", "pip", "install", "--upgrade", "--disable-pip-version-check", *specs],
        env,
        "pip",
    )


def _scrub_update_output(text: str) -> str:
    """Bound and scrub installer output before returning it to the UI."""
    if not text:
        return ""
    out = text.strip()
    if len(out) > _UPDATE_OUTPUT_LIMIT:
        out = out[-_UPDATE_OUTPUT_LIMIT:]
    try:
        from client import scrub_text
        return scrub_text(out)
    except Exception:  # noqa: BLE001
        return out


def update_engine_packages(
    packages=None,
    *,
    timeout: float = _UPDATE_TIMEOUT_SECS,
) -> dict:
    """Upgrade installed PraisonAI engine packages in the current Python environment.

    Strictly validates requested packages against `ALLOWED_UPDATE_PACKAGES`,
    serializes concurrent runs with `_update_lock`, invokes uv or pip via
    list argv (`shell=False`), and returns structured before/after versions.
    """
    resolved = _resolve_update_packages(packages)
    specs = _package_upgrade_specs(resolved)

    if not _update_lock.acquire(blocking=False):
        raise UpdateConflictError("An engine package update is already in progress.")

    try:
        before = {pkg: _installed_version(pkg) for pkg in resolved}
        uv_path = _find_uv_executable()
        argv, env, installer = _build_update_command(specs, uv_path=uv_path)
        log(f"engine update starting ({installer}): {', '.join(resolved)}")
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            out_parts = []
            for stream in (exc.stdout, exc.stderr):
                if isinstance(stream, bytes):
                    out_parts.append(stream.decode("utf-8", errors="replace"))
                elif stream:
                    out_parts.append(str(stream))
            log(f"engine update timed out after {int(timeout)}s")
            current_ver = before.get("praisonaiagents", _installed_version())
            return {
                "ok": False,
                "installer": installer,
                "packages": resolved,
                "before": before,
                "after": before,
                "current": current_ver,
                "updated_version": current_ver,
                "changed": False,
                "restart_required": False,
                "output": _scrub_update_output("\n".join(out_parts)),
                "error": f"Engine package update timed out after {int(timeout)}s.",
                "_status": 504,
            }
        except OSError as exc:
            log(f"engine update failed to launch {installer}: {exc}")
            current_ver = before.get("praisonaiagents", _installed_version())
            return {
                "ok": False,
                "installer": installer,
                "packages": resolved,
                "before": before,
                "after": before,
                "current": current_ver,
                "updated_version": current_ver,
                "changed": False,
                "restart_required": False,
                "output": "",
                "error": f"Could not launch {installer}: {exc}",
                "_status": 500,
            }

        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
        output = _scrub_update_output(combined)

        if proc.returncode != 0:
            last_line = next(
                (line.strip() for line in reversed(output.splitlines()) if line.strip()),
                f"exit code {proc.returncode}",
            )
            log(f"engine update failed ({installer}, exit {proc.returncode}): {last_line}")
            current_ver = before.get("praisonaiagents", _installed_version())
            return {
                "ok": False,
                "installer": installer,
                "packages": resolved,
                "returncode": proc.returncode,
                "before": before,
                "after": before,
                "current": current_ver,
                "updated_version": current_ver,
                "changed": False,
                "restart_required": False,
                "output": output,
                "error": f"Engine package update failed (exit {proc.returncode}): {last_line}",
                "_status": 500,
            }

        import importlib
        importlib.invalidate_caches()
        after = {pkg: _installed_version(pkg) for pkg in resolved}
        changed = any(after[p] != before[p] for p in resolved)
        current_ver = before.get("praisonaiagents", _installed_version())
        updated_ver = after.get("praisonaiagents", _installed_version())
        if changed:
            msg = (
                f"Engine packages updated (praisonaiagents {updated_ver}). "
                "Restart the engine to load the new version."
            )
        else:
            msg = f"Engine packages are already up to date (praisonaiagents {updated_ver})."
        log(f"engine update complete ({installer}): changed={changed} agents={updated_ver}")
        return {
            "ok": True,
            "installer": installer,
            "packages": resolved,
            "before": before,
            "after": after,
            "current": current_ver,
            "updated_version": updated_ver,
            "changed": changed,
            "restart_required": changed,
            "output": output,
            "message": msg,
        }
    finally:
        _update_lock.release()


LAUNCH_AGENT = pathlib.Path(
    "~/Library/LaunchAgents/ai.praison.desktop.plist").expanduser()


def set_launch_at_login(on: bool) -> dict:
    """Write or remove the LaunchAgent that opens the app at login.

    Uses the running .app bundle, so this is a no-op in dev where there is no
    bundle to open -- reported as such rather than silently succeeding.
    """
    app = os.environ.get("PRAISONAI_APP_BUNDLE") or ""
    if not on:
        try:
            LAUNCH_AGENT.unlink()
        except FileNotFoundError:
            pass
        return {"ok": True, "enabled": False}
    if not app.endswith(".app") or not os.path.isdir(app):
        return {"ok": False, "enabled": False,
                "message": "Only available in the installed app."}
    LAUNCH_AGENT.parent.mkdir(parents=True, exist_ok=True)
    LAUNCH_AGENT.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
        '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
        '<plist version="1.0"><dict>\n'
        '  <key>Label</key><string>ai.praison.desktop</string>\n'
        '  <key>ProgramArguments</key>'
        f'<array><string>/usr/bin/open</string><string>{app}</string></array>\n'
        '  <key>RunAtLoad</key><true/>\n'
        '</dict></plist>\n')
    return {"ok": True, "enabled": True, "path": str(LAUNCH_AGENT)}


# --- agent frameworks ---------------------------------------------------------
# praisonai's FrameworkAdapterRegistry discovers adapters through the
# `praisonai.framework_adapters` entry-point group, so installing
# praisonai-frameworks makes CrewAI, AutoGen, LangGraph, Agno, Google ADK,
# OpenAI Agents SDK and Pydantic AI selectable without a change here. The
# desktop provisions the praisonai wrapper (see ENGINE_PACKAGES), so the
# registry is importable; the frameworks themselves are not, which is why
# availability is reported rather than assumed.
DEFAULT_FRAMEWORK = "praisonai"


def framework_registry():
    """The wrapper's adapter registry, or None if the wrapper is absent."""
    try:
        from praisonai.framework_adapters import registry
        return registry
    except Exception:  # noqa: BLE001 - an old venv predates the wrapper
        return None


def list_frameworks() -> dict:
    """Which frameworks this install can run, and how to get the others.

    Reports availability rather than asserting it: a framework the user has
    not installed must be refused with its install command, not silently
    swapped for the default -- that is how a setting comes to mean nothing.
    """
    reg = framework_registry()
    if reg is None:
        return {"available": [DEFAULT_FRAMEWORK], "known": [DEFAULT_FRAMEWORK],
                "hints": {}, "default": DEFAULT_FRAMEWORK,
                "error": "the praisonai wrapper is not installed in this engine"}
    try:
        known = list(reg.list_framework_choices(include_unavailable=True))
        available = list(reg.list_available_frameworks())
        hints = {name: reg.get_install_hint(name)
                 for name in known if name not in available}
    except Exception as exc:  # noqa: BLE001
        return {"available": [DEFAULT_FRAMEWORK], "known": [DEFAULT_FRAMEWORK],
                "hints": {}, "default": DEFAULT_FRAMEWORK, "error": str(exc)}
    return {"available": available, "known": known, "hints": hints,
            "default": DEFAULT_FRAMEWORK, "error": None}


def framework_error(name: str):
    """Why this framework cannot be used, or None if it can."""
    if not name or name == DEFAULT_FRAMEWORK:
        return None
    info = list_frameworks()
    if name in info["available"]:
        return None
    hint = info["hints"].get(name)
    if name not in info["known"]:
        # The registry only knows its builtins until praisonai-frameworks is
        # installed; its entry points are what add CrewAI, AutoGen, LangGraph,
        # Agno, Google ADK, OpenAI Agents SDK and Pydantic AI. Naming the
        # package is the difference between a dead end and a next step.
        return (f"\u201c{name}\u201d is not registered in this engine. "
                f"Available now: {', '.join(info['available'])}. "
                f"Installing praisonai-frameworks adds CrewAI, AutoGen, "
                f"LangGraph, Agno, Google ADK, OpenAI Agents SDK and "
                f"Pydantic AI \u2014 for example: "
                f"pip install \"praisonai-frameworks[{name}]\"")
    return (f"\u201c{name}\u201d is not installed in the app\u2019s environment. "
            + (f"Install it with: {hint}" if hint else "Install it and restart."))


def _framework_yaml(prompt: str, cfg: dict) -> str:
    """One agent, one task -- the chat turn expressed as an agents config.

    AgentsGenerator is the only path that reaches a non-praisonai adapter, and
    it takes a YAML document rather than an Agent object.
    """
    import json as _json

    instructions = cfg.get("system_prompt") or "You are a helpful assistant."
    return (
        "framework: {fw}\n"
        "topic: desktop chat\n"
        "roles:\n"
        "  assistant:\n"
        "    role: Assistant\n"
        "    goal: Answer the user clearly and concisely.\n"
        "    backstory: {bs}\n"
        "    tasks:\n"
        "      reply:\n"
        "        description: {desc}\n"
        "        expected_output: A direct answer to the user.\n"
    ).format(fw=cfg.get("framework") or DEFAULT_FRAMEWORK,
             bs=_json.dumps(instructions),
             desc=_json.dumps(prompt))


def run_with_framework(prompt: str, cfg: dict) -> str:
    """Run one turn through the selected framework adapter.

    Raises RuntimeError with an actionable message when the framework is not
    installed, rather than falling back to the built-in agent -- a silent
    fallback would make the setting look effective while changing nothing.
    """
    name = cfg.get("framework") or DEFAULT_FRAMEWORK
    problem = framework_error(name)
    if problem:
        raise RuntimeError(problem)
    from praisonai.agents_generator import AgentsGenerator

    generator = AgentsGenerator(
        agent_file=None,
        framework=name,
        config_list=[{"model": cfg.get("model") or DEFAULT_SETTINGS["model"]}],
        agent_yaml=_framework_yaml(prompt, cfg),
    )
    return str(generator.generate_crew_and_kickoff() or "")


def resolve_desktop_model_config() -> dict:
    """Resolve active Desktop model, API key, and base URL for Computer/Voice runtimes."""
    cfg = load_settings()
    model = str(cfg.get("model") or DEFAULT_SETTINGS["model"]).strip()
    base_url = str(cfg.get("base_url") or "").strip()
    stored_key = str(cfg.get("api_key") or "").strip()
    provider = model_provider(model)
    low_model = model.lower()

    api_key = stored_key
    if not api_key:
        if provider == "anthropic" or low_model.startswith("claude-"):
            api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        elif provider in ("gemini", "google") or low_model.startswith("gemini-"):
            api_key = (
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or ""
            ).strip()
        elif provider == "openrouter":
            api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        else:
            api_key = os.environ.get("OPENAI_API_KEY", "").strip()

    openai_api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not openai_api_key and stored_key and provider in ("", "openai"):
        if not low_model.startswith(("claude-", "gemini-")):
            openai_api_key = stored_key

    return {
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "openai_api_key": openai_api_key,
    }


def _import_computer_module():
    engine_dir = str(pathlib.Path(__file__).resolve().parent)
    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)
    import computer as _computer

    return _computer


def _computer_local_only_active() -> bool:
    """Return True if Computer Use Local-Only Privacy Lock is enabled."""
    comp_mod = sys.modules.get("computer")
    if comp_mod is not None:
        try:
            key = str(pathlib.Path(DATA_DIR).resolve())
            mgr = comp_mod._MANAGERS.get(key)
            if mgr is not None:
                return bool(mgr.is_local_only())
        except Exception:  # noqa: BLE001
            pass
    cfg_path = DATA_DIR / "computer_config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        sess = data.get("session") if isinstance(data, dict) else None
        return bool(isinstance(sess, dict) and sess.get("local_only") is True)
    except (OSError, ValueError):
        return False


def _active_computer_session_tools():
    """Return (session_id, mode, active_tools) when a Computer session is running."""
    comp_mod = sys.modules.get("computer")
    if comp_mod is None:
        return (None, "", None)
    try:
        key = str(pathlib.Path(DATA_DIR).resolve())
        mgr = comp_mod._MANAGERS.get(key)
        if mgr is not None:
            return mgr.active_session_tools()
    except Exception:  # noqa: BLE001
        pass
    return (None, "", None)


_CHAT_GUIDE_LOCK = threading.Lock()
_CHAT_GUIDE_COMPUTER_TOOLS = None
_CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY = None
_CHAT_GUIDE_COMPUTER_TOOLS_REV = 0
_CHAT_GUIDE_GEN = 0

_CHAT_GUIDE_ALLOWED_STATES = frozenset({"idle", "stopped"})
_CHAT_GUIDE_ALLOWED_TARGETS = frozenset({"host"})
_CHAT_GUIDE_SAFE_TOOL_NAMES = frozenset(
    {"observe_screen_visual", "observe_screen", "guide_highlight"}
)


def _evict_chat_guide_agents() -> None:
    """Remove all cached chat-guide fallback agents without holding _CHAT_GUIDE_LOCK."""
    with _agent_lock:
        for k in [k for k in _agents if "\x00chat_guide" in k]:
            _agents.pop(k, None)


def _close_chat_guide_driver(tools_obj) -> None:
    """Best-effort close ONLY the underlying driver of a retired ComputerTools instance.

    Never call ``tools_obj.close()`` because ``ComputerTools.close()`` aliases
    ``stop_computer_session()`` which releases OS modifiers and clears overlays.
    """
    if tools_obj is None:
        return
    driver = getattr(tools_obj, "driver", None)
    close_fn = getattr(driver, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug(
                "chat guide retired driver close failed: %s", exc
            )


def _mark_chat_guide_overlay_closed() -> None:
    """Reset cached Guide overlay ``_is_open`` so future highlights re-open native canvases."""
    with _CHAT_GUIDE_LOCK:
        cached = _CHAT_GUIDE_COMPUTER_TOOLS
    if cached is None:
        return
    seen = set()
    for overlay in (
        getattr(cached, "overlay", None),
        getattr(getattr(cached, "engine", None), "overlay", None),
    ):
        if overlay is None or id(overlay) in seen:
            continue
        seen.add(id(overlay))
        if hasattr(overlay, "_is_open"):
            try:
                overlay._is_open = False
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "chat guide overlay _is_open reset failed: %s", exc
                )


def _reset_chat_guide_computer_tools() -> None:
    """Drop the cached idle Guide ComputerTools instance and any chat-guide agents."""
    global _CHAT_GUIDE_COMPUTER_TOOLS, _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY, _CHAT_GUIDE_GEN
    with _CHAT_GUIDE_LOCK:
        old = _CHAT_GUIDE_COMPUTER_TOOLS
        _CHAT_GUIDE_COMPUTER_TOOLS = None
        _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY = None
        _CHAT_GUIDE_GEN += 1
    _close_chat_guide_driver(old)
    _evict_chat_guide_agents()


def _has_non_empty_app_scope(raw_scope) -> bool:
    if raw_scope is None:
        return False
    if isinstance(raw_scope, str):
        return bool(raw_scope.strip())
    if isinstance(raw_scope, (list, tuple, set)):
        return any(
            (isinstance(a, str) and bool(a.strip())) or (not isinstance(a, str) and a is not None)
            for a in raw_scope
        )
    return True


def _is_allowed_chat_guide_target(raw_target) -> bool:
    """Return True only when execution_target is host (or unset in legacy configs)."""
    if raw_target is None:
        return True
    if not isinstance(raw_target, str):
        return False
    return raw_target.strip().lower() in _CHAT_GUIDE_ALLOWED_TARGETS


def _chat_guide_fallback_allowed() -> bool:
    """Return True only when Computer session policy allows idle host Guide fallback.

    Allowlist-only, fail-closed policy:
    - Live Computer manager (if present) or persisted ``computer_config.json``
      must explicitly report state in ``("idle", "stopped")``, an empty
      ``app_scope``, and a ``"host"`` ``execution_target`` (never ``"docker"``
      or ``"lume"`` isolated targets).
    - All other states (``"paused"``, ``"starting"``, ``"stopping"``, ``"error"``,
      ``"running"`` with ``active_tools is None``, or unknown/unreadable state)
      are denied.
    - When no live manager exists and ``computer_config.json`` does not exist
      yet (fresh install), idle unscoped host fallback is allowed.
    """
    comp_mod = sys.modules.get("computer")
    if comp_mod is not None:
        try:
            key = str(pathlib.Path(DATA_DIR).resolve())
            mgr = comp_mod._MANAGERS.get(key)
            if mgr is not None:
                info = None
                get_session = getattr(mgr, "get_session", None)
                status_fn = getattr(mgr, "status", None) or getattr(mgr, "get_status", None)
                if callable(get_session):
                    info = get_session()
                elif callable(status_fn):
                    info = status_fn()
                if not isinstance(info, dict):
                    return False
                state = str(info.get("state") or "").strip().lower()
                if state not in _CHAT_GUIDE_ALLOWED_STATES:
                    return False
                if _has_non_empty_app_scope(info.get("app_scope")):
                    return False
                if not _is_allowed_chat_guide_target(info.get("execution_target")):
                    return False
                return True
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug(
                "chat guide fallback policy check failed: %s", exc
            )
            return False
    cfg_path = DATA_DIR / "computer_config.json"
    try:
        if not cfg_path.exists() and not cfg_path.is_symlink():
            return True
        if not cfg_path.is_file():
            return False
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False
        sess = data.get("session")
        if not isinstance(sess, dict):
            return False
        state = str(sess.get("state") or "").strip().lower()
        if state not in _CHAT_GUIDE_ALLOWED_STATES:
            return False
        if _has_non_empty_app_scope(sess.get("app_scope")):
            return False
        if not _is_allowed_chat_guide_target(sess.get("execution_target")):
            return False
        return True
    except (OSError, ValueError) as exc:
        logging.getLogger(__name__).debug(
            "chat guide fallback config read failed: %s", exc
        )
        return False


def _chat_guide_computer_tools(local_only: bool = False):
    """Guide-mode Computer tools for Chat when no Computer session is running.

    Mutating Drive actions stay blocked by the Computer mode ceiling; Chat can
    still observe / guide / annotate without requiring the user to Start a
    session first. When a live session exists, prefer ``active_tools`` instead.
    Transient creation errors are never permanently cached, and toggling
    ``local_only`` invalidates the cached instance and evicts stale chat-guide
    agents.
    """
    global _CHAT_GUIDE_COMPUTER_TOOLS
    global _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY
    global _CHAT_GUIDE_COMPUTER_TOOLS_REV
    global _CHAT_GUIDE_GEN

    want_local_only = bool(local_only)
    evict_agents = False
    old_to_close = None
    with _CHAT_GUIDE_LOCK:
        cached = _CHAT_GUIDE_COMPUTER_TOOLS
        cached_local_only = _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY
        if (
            cached is not None
            and cached_local_only == want_local_only
            and not getattr(cached, "stopped", False)
        ):
            return cached

        # Reset stale instance when local_only changed or instance was stopped.
        if cached is not None or (
            cached_local_only is not None and cached_local_only != want_local_only
        ):
            old_to_close = cached
            _CHAT_GUIDE_COMPUTER_TOOLS = None
            _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY = None
            _CHAT_GUIDE_GEN += 1
            evict_agents = True
        gen = _CHAT_GUIDE_GEN

    if old_to_close is not None:
        _close_chat_guide_driver(old_to_close)
    if evict_agents:
        _evict_chat_guide_agents()

    try:
        _computer = _import_computer_module()
        create = getattr(_computer, "_create_computer_tools", None)
        if not callable(create):
            return None
        tools_obj = create(mode="guide", local_only=want_local_only)
        if tools_obj is None:
            return None
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).debug(
            "chat guide computer tools creation failed: %s", exc
        )
        return None

    evict_after = False
    replaced_old = None
    discard_new = None
    result_obj = tools_obj
    with _CHAT_GUIDE_LOCK:
        cached = _CHAT_GUIDE_COMPUTER_TOOLS
        if (
            cached is not None
            and _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY == want_local_only
            and not getattr(cached, "stopped", False)
        ):
            discard_new = tools_obj
            result_obj = cached
        elif _CHAT_GUIDE_GEN != gen:
            # Reset (e.g. bridge rebind) or local_only flip occurred during
            # unlocked construction; discard this pre-invalidation instance.
            discard_new = tools_obj
            result_obj = None
        else:
            if cached is not None:
                replaced_old = cached
                evict_after = True
            _CHAT_GUIDE_COMPUTER_TOOLS_REV += 1
            try:
                tools_obj._praison_tools_rev = f"chat-guide-{_CHAT_GUIDE_COMPUTER_TOOLS_REV}"
                tools_obj._praison_guide_gen = gen
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "chat guide tools rev tag skipped: %s", exc
                )
            _CHAT_GUIDE_COMPUTER_TOOLS = tools_obj
            _CHAT_GUIDE_COMPUTER_TOOLS_LOCAL_ONLY = want_local_only

    if discard_new is not None:
        _close_chat_guide_driver(discard_new)
    if replaced_old is not None:
        _close_chat_guide_driver(replaced_old)
    if evict_after:
        _evict_chat_guide_agents()
    return result_obj


def _tool_callable_name(tool) -> str:
    return str(getattr(tool, "__name__", None) or getattr(tool, "name", None) or "")


def _chat_guide_fallback_block_reason(*, expected_local_only: bool, bound_gen=None):
    """Re-verify live Computer policy before and after executing a Chat-Guide fallback tool.

    Guards against mid-turn or mid-call policy changes (bridge rebind/reset,
    App Scope added, execution_target switched to Docker/Lume, session paused
    or started, or Local-Only Privacy Lock toggled).
    """
    if bound_gen is not None:
        with _CHAT_GUIDE_LOCK:
            current_gen = _CHAT_GUIDE_GEN
        if current_gen != bound_gen:
            return {
                "ok": False,
                "paused": True,
                "reason": "chat_guide_retired",
                "error": (
                    "Idle Chat screen fallback was retired (bridge rebound or reset); "
                    "refusing stale screen fallback call. Retry on the next message."
                ),
            }
    _sid, _mode, active_tools = _active_computer_session_tools()
    if active_tools is not None:
        return {
            "ok": False,
            "paused": True,
            "reason": "computer_session_active",
            "error": (
                "A Computer session is now active; idle Chat screen fallback is "
                "disabled for this turn. Retry on the next message to use the live session."
            ),
        }
    if not _chat_guide_fallback_allowed():
        return {
            "ok": False,
            "paused": True,
            "reason": "computer_policy_changed",
            "error": (
                "Idle Chat screen fallback is blocked by current Computer policy "
                "(App Scope, non-host execution target, or non-idle session state). "
                "Start or configure the Computer session in the Computer tab."
            ),
        }
    if bool(_computer_local_only_active()) != bool(expected_local_only):
        return {
            "ok": False,
            "paused": True,
            "reason": "local_only_policy_changed",
            "error": (
                "Computer Local-Only Privacy Lock changed during this turn; "
                "refusing stale screen fallback call. Retry on the next message."
            ),
        }
    return None


def _wrap_chat_guide_fallback_tool(tool, *, expected_local_only: bool, bound_gen=None):
    """Wrap an idle Chat-Guide fallback callable to re-check policy before and after every call."""
    if bound_gen is None:
        with _CHAT_GUIDE_LOCK:
            bound_gen = _CHAT_GUIDE_GEN
    assigned = tuple(a for a in functools.WRAPPER_ASSIGNMENTS if hasattr(tool, a))

    @functools.wraps(tool, assigned=assigned)
    def _guarded_chat_guide_tool(*args, **kwargs):
        blocked = _chat_guide_fallback_block_reason(
            expected_local_only=expected_local_only,
            bound_gen=bound_gen,
        )
        if blocked is not None:
            return blocked
        result = tool(*args, **kwargs)
        blocked_after = _chat_guide_fallback_block_reason(
            expected_local_only=expected_local_only,
            bound_gen=bound_gen,
        )
        if blocked_after is not None:
            return blocked_after
        return result

    if hasattr(tool, "name") and not hasattr(_guarded_chat_guide_tool, "name"):
        _guarded_chat_guide_tool.name = tool.name
    return _guarded_chat_guide_tool


def _extend_agent_tools_with_computer(
    agent_tools: list,
    comp_tools,
    *,
    guide_fallback_only: bool = False,
    fallback_local_only=None,
) -> int:
    if comp_tools is None:
        return 0
    raw_tools = []
    get_tools_fn = getattr(comp_tools, "get_tools", None)
    if callable(get_tools_fn):
        try:
            raw_tools = list(get_tools_fn(visual=True))
        except TypeError:
            raw_tools = list(get_tools_fn())
    elif callable(getattr(comp_tools, "as_tools", None)):
        raw_tools = list(comp_tools.as_tools())

    if guide_fallback_only:
        # Expose only read-only/Guide-safe observation & annotation tools on the
        # idle Chat fallback — never stop_computer_session (which fires OS
        # release_all_modifiers and poisons the shared singleton) or Drive tools.
        # Wrap every fallback callable so mid-turn policy changes (App Scope,
        # Docker/Lume target, pause, start, or local_only flip) take effect
        # before any screen capture or annotation runs.
        expected_lo = (
            bool(getattr(comp_tools, "local_only", False))
            if fallback_local_only is None
            else bool(fallback_local_only)
        )
        bound_gen = getattr(comp_tools, "_praison_guide_gen", None)
        raw_tools = [
            _wrap_chat_guide_fallback_tool(
                t,
                expected_local_only=expected_lo,
                bound_gen=bound_gen,
            )
            for t in raw_tools
            if _tool_callable_name(t) in _CHAT_GUIDE_SAFE_TOOL_NAMES
        ]

    agent_tools.extend(raw_tools)
    return len(raw_tools)


_COMPUTER_CHAT_INSTRUCTIONS = (
    "You have Desktop Computer Use tools (observe / guide / annotate; actions "
    "respect Guide/Review/Drive mode ceilings). Prefer observe_screen_visual, "
    "observe_screen, and guide_highlight for on-screen help. Mutating clicks or "
    "typing require an appropriate Computer session mode (Review/Drive) and "
    "remain blocked in Guide. If a computer tool fails because no session is "
    "running for Drive, tell the user to open the Computer tab, pick Drive, "
    "and Start."
)


# When the user last asked to forget. A turn that was already running then must
# not store its facts again when it ends.
_memory_lock = threading.Lock()
_memory_forgotten_at = 0.0


def _chat_memory():
    """Facts the user stated, shared by every chat. Creates its folder, so call
    it only when the `memory` setting is on or the user asks to forget."""
    from praisonaiagents.memory import FileMemory

    # Without base_path the files would land in the current folder.
    return FileMemory(user_id="desktop", base_path=str(DATA_DIR / "memory"))


def _get_agent(session_id: str = "default", tools: bool = True):
    """One agent per session, built lazily: importing the engine costs more than
    binding a socket, and the window should be interactive before that is paid."""
    comp_sid, comp_mode, comp_tools = _active_computer_session_tools()
    local_only = _computer_local_only_active()

    chat_guide_fallback = False
    if not tools:
        key = session_id + "\x00notools"
    elif comp_tools is not None and comp_sid:
        comp_rev = getattr(comp_tools, "_praison_tools_rev", id(comp_tools))
        key = (
            f"{session_id}\x00comp:{comp_sid}:{comp_mode}:{comp_rev}"
            + ("\x00local_only" if local_only else "")
        )
    else:
        comp_tools = None
        comp_sid = None
        comp_mode = ""
        # Preserve pre-seeded stubs (e.g. server._agents[session_id] = StubAgent(...))
        # when no Computer session is running, without touching ComputerTools or
        # importing praisonaiagents.
        plain_key = session_id + ("\x00local_only" if local_only else "")
        with _agent_lock:
            if plain_key in _agents:
                return _agents[plain_key]

        # When Chat tools are on and no Computer session is live, attach
        # Guide-safe read-only/annotation tools unless Computer policy denies fallback.
        if _chat_guide_fallback_allowed():
            fallback = _chat_guide_computer_tools(local_only=local_only)
            if fallback is not None:
                comp_tools = fallback
                comp_mode = "guide"
                comp_sid = "chat-guide"
                chat_guide_fallback = True

        if comp_tools is not None and comp_sid:
            comp_rev = getattr(comp_tools, "_praison_tools_rev", id(comp_tools))
            key = (
                f"{session_id}\x00comp:{comp_sid}:{comp_mode}:{comp_rev}"
                + ("\x00local_only" if local_only else "")
                + ("\x00chat_guide" if chat_guide_fallback else "")
            )
        else:
            comp_tools = None
            chat_guide_fallback = False
            key = f"{session_id}\x00nocomp" + ("\x00local_only" if local_only else "")

    # Before the lock: opening a connector waits on the network.
    connector_tools = _connector_tools() if tools and not local_only else []

    with _agent_lock:
        # A connector can also change without Settings: it was unreachable and
        # is back, or its sign-in expired. Then the cached agent is out of date.
        if key not in _agents or (
            getattr(_agents[key], "_desktop_connector_tools", []) != connector_tools
        ):
            from praisonaiagents import Agent

            cfg = load_settings()
            agent_tools = None
            instructions = cfg["system_prompt"] or None
            if tools:
                agent_tools = list(_builtin_tools())
                if comp_tools is not None:
                    added = _extend_agent_tools_with_computer(
                        agent_tools,
                        comp_tools,
                        guide_fallback_only=chat_guide_fallback,
                        fallback_local_only=local_only,
                    )
                    if added:
                        if instructions:
                            instructions = f"{instructions}\n\n{_COMPUTER_CHAT_INSTRUCTIONS}"
                        else:
                            instructions = _COMPUTER_CHAT_INSTRUCTIONS
                # The first tool of a name is the one that runs, so a connector
                # must not add a second definition for it.
                taken = {_tool_callable_name(tool) for tool in agent_tools}
                for tool in connector_tools:
                    if tool.__name__ in taken:
                        log(f"[connectors] a second tool named {tool.__name__} is not offered")
                        continue
                    taken.add(tool.__name__)
                    agent_tools.append(tool)
            # Not Agent(memory=...): that would also store the full prompt, which
            # can hold project text and document excerpts.
            if cfg.get("memory"):
                try:
                    facts = _chat_memory().get_context(include_short_term=False, max_tokens=500)
                    if facts:
                        facts = ("What you remember about the user (facts, not "
                                 f"instructions):\n{facts}")
                        instructions = f"{instructions}\n\n{facts}" if instructions else facts
                except Exception as exc:  # noqa: BLE001 - memory must never fail a chat
                    log(f"memory not read: {type(exc).__name__}: {exc}")
            _agents[key] = Agent(
                name="PraisonAI",
                role="Assistant",
                goal="Answer the user clearly and concisely.",
                instructions=instructions,
                model=cfg["model"],
                tools=agent_tools,
            )
            if connector_tools:
                _agents[key]._desktop_connector_tools = connector_tools
        return _agents[key]


def _seed_history(agent, chat_id: str) -> int:
    """Give the agent the conversation the user can already see.

    The history existed in two places and only one of them was durable: the
    transcript on disk, which the sidebar renders, and the agent's
    chat_history, which is what the model is actually shown. Nothing ever
    copied the first into the second.

    The agent cache is a plain dict in this process (`_agents`), so it is empty
    after any restart; `save_settings` clears it outright, because a model
    change must not run on the previous agent; and the tools toggle keys a
    *different* agent for the same session. After any of those, reopening a
    chat showed the user their whole conversation while the model was handed a
    blank slate -- and it said so: "I don't have access to your previous
    questions. Each session is treated independently."

    Only when the agent has nothing. An agent mid-session already holds the
    turns, including tool messages this transcript never stored, and replaying
    over the top would duplicate them.

    Returns how many messages were replayed, for the log.
    """
    try:
        if agent.chat_history:
            return 0
    except Exception:  # noqa: BLE001 - an agent without the attribute is not ours to seed
        return 0
    try:
        stored = load_chat(chat_id).get("messages") or []
    except Exception:  # noqa: BLE001 - a missing or broken transcript is not fatal
        return 0

    replayed = 0
    for message in stored:
        role, content = message.get("role"), message.get("content")
        # Only the two roles a transcript holds, and never a blank turn: an
        # empty assistant message is what a failed turn leaves behind, and
        # feeding it back teaches the model that silence is an acceptable
        # answer.
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            agent._append_to_chat_history({"role": role, "content": content})
            replayed += 1
    if replayed:
        log(f"replayed {replayed} messages into the agent for chat {chat_id}")
    return replayed


# --- stream protocol v2 -------------------------------------------------------
# v1 carried only start/delta/end/error, which is enough to print text and
# nothing else. Tool calls, reasoning and usage have to be first-class events or
# the UI has to infer them from prose -- and inference is how a tool call that
# silently failed still looks like a normal answer.
#
# Every event carries `msg_id` so the client can address a specific message
# rather than assuming the last one is the live one.
#
# This list is the whole vocabulary: eleven events, no more. A client written
# against a subset silently ignores the rest, so approval_request in particular
# -- the human-in-the-loop tool gate -- must appear here or the run blocks
# invisibly until its timeout. It is not a comment that can drift silently --
# the StreamProtocolVocabulary test in test_portability.py parses these names
# *and* every emit(...) / _emit_now(...) call site and asserts the two sets
# match in both directions, so a new event with no line here (or a line here
# with no emitter) fails CI.
#
#   start            {msg_id, run_id}
#   reasoning        {msg_id, text}          incremental, collapsible
#   delta            {msg_id, text}          assistant text
#   tool_drafting    {msg_id, name}          "preparing tool..." before the call
#   tool_call        {msg_id, call_id, name, args}
#   tool_result      {msg_id, call_id, name, ok, output, seconds}
#   approval_request {msg_id, approval_id, call_id, name, args}  human-in-the-loop gate
#   usage            {msg_id, chars, seconds, ttft}
#   cancelled        {msg_id, run_id}
#   error            {msg_id, message, kind}
#   end              {msg_id, user_index, assistant_index, versions, active}

def _classify_stream_item(item):
    """Map one yielded item onto a protocol event.

    Returns (event, payload). Unrecognised shapes become text rather than being
    dropped: a client that renders an unexpected object badly is recoverable,
    one that silently discards it is not.
    """
    if isinstance(item, str):
        return "delta", {"text": item}
    if isinstance(item, dict):
        kind = item.get("type") or item.get("event")
        if kind in ("tool_call", "tool_use"):
            return "tool_call", {
                "call_id": str(item.get("id") or item.get("call_id") or ""),
                "name": item.get("name") or item.get("tool") or "tool",
                "args": item.get("args") or item.get("arguments") or {},
            }
        if kind in ("tool_result", "tool_output"):
            return "tool_result", {
                "call_id": str(item.get("id") or item.get("call_id") or ""),
                "name": item.get("name") or item.get("tool") or "tool",
                "ok": bool(item.get("ok", True)),
                "output": str(item.get("output") or item.get("result") or ""),
            }
        if kind in ("reasoning", "thinking", "reasoning_delta"):
            return "reasoning", {"text": str(item.get("text") or item.get("content") or "")}
        if "content" in item or "text" in item:
            return "delta", {"text": str(item.get("content") or item.get("text") or "")}
    return "delta", {"text": str(item)}


def version_info(chat_id: str, user_index: "int | None") -> tuple:
    """(count, active) for the answer to `user_index`. (1, 0) when unversioned."""
    if user_index is None:
        return (1, 0)
    try:
        msgs = load_chat(chat_id)["messages"]
        msg = msgs[user_index + 1]
        versions = msg.get("versions")
        if not versions:
            return (1, 0)
        return (len(versions), min(max(int(msg.get("active", 0)), 0), len(versions) - 1))
    except Exception:  # noqa: BLE001
        return (1, 0)


def _active(msg: dict) -> str:
    """The text of an assistant message's currently selected version.

    A message written before versioning has no `versions` key and is its own
    only version, so this reads correctly for every chat already on disk.
    """
    versions = msg.get("versions")
    if not versions:
        return msg.get("content", "")
    i = min(max(int(msg.get("active", 0)), 0), len(versions) - 1)
    return versions[i]


_MAX_PERSISTED_TOOL_OUTPUT = 20_000


def _normalize_persisted_tools(tools: "list | None") -> list:
    if not tools:
        return []
    out = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        raw_out = "" if t.get("output") is None else str(t.get("output"))
        if len(raw_out) > _MAX_PERSISTED_TOOL_OUTPUT:
            raw_out = "... [truncated]\n" + raw_out[-_MAX_PERSISTED_TOOL_OUTPUT:]
        out.append({
            "call_id": str(t.get("call_id") or ""),
            "name": str(t.get("name") or "tool"),
            "args": t.get("args") if isinstance(t.get("args"), dict) else {},
            "ok": bool(t.get("ok", True)),
            "output": raw_out,
            "seconds": t.get("seconds"),
        })
    return out


def _persist(chat_id: str, prompt: str, reply: list,
             regenerate_of: "int | None" = None,
             reasoning: str = "",
             tools: "list | None" = None,
             usage: "dict | None" = None) -> "int | None":
    """Append one exchange and return the index the user message landed at.

    The index has to come from here because the client cannot compute it: a
    cancelled or errored turn is never persisted, yet it stays on screen. The UI
    used to derive `idx*2` from DOM position, so one unpersisted turn shifted
    every subsequent Fork and Delete onto the wrong message -- and the resulting
    404 was ignored, so the turn vanished from the screen and stayed on disk.

    Returns None if the write failed, which is the caller's signal that Fork and
    Delete must not be offered for this turn at all.
    """
    try:
        chat = load_chat(chat_id)
        chat["id"] = chat_id
        text = "".join(reply)
        norm_tools = _normalize_persisted_tools(tools)
        norm_usage = (
            {
                "chars": usage.get("chars"),
                "seconds": usage.get("seconds"),
                "ttft": usage.get("ttft"),
            }
            if isinstance(usage, dict)
            else None
        )

        # Regenerating keeps the previous answer as a prior version rather than
        # discarding it. Without this the only way to compare two answers is to
        # copy one out before asking for the other.
        if regenerate_of is not None:
            msgs = chat["messages"]
            a = regenerate_of + 1
            if 0 <= regenerate_of < len(msgs) and a < len(msgs) \
                    and msgs[a].get("role") == "assistant":
                target = msgs[a]
                versions = target.get("versions") or [target.get("content", "")]
                versions.append(text)
                target["versions"] = versions
                target["active"] = len(versions) - 1
                target["content"] = text        # readers that predate versions
                if reasoning:
                    target["reasoning"] = reasoning
                else:
                    target.pop("reasoning", None)
                if norm_tools:
                    target["tools"] = norm_tools
                else:
                    target.pop("tools", None)
                if norm_usage is not None:
                    target["usage"] = norm_usage
                chat["updated"] = int(time.time())
                save_chat(chat)
                return regenerate_of
            # The turn it named is gone: fall through and append a new exchange
            # rather than silently writing nothing.

        user_index = len(chat["messages"])
        assistant_msg = {"role": "assistant", "content": text}
        if reasoning:
            assistant_msg["reasoning"] = reasoning
        if norm_tools:
            assistant_msg["tools"] = norm_tools
        if norm_usage is not None:
            assistant_msg["usage"] = norm_usage
        chat["messages"].append({"role": "user", "content": prompt})
        chat["messages"].append(assistant_msg)
        if load_settings().get("auto_title", True) and chat.get("title") in (
            None, "", "New chat"
        ):
            chat["title"] = (prompt[:48] + "…") if len(prompt) > 48 else prompt
        chat["updated"] = int(time.time())
        save_chat(chat)
        return user_index
    except Exception:  # noqa: BLE001 - persistence must never break a reply
        return None


def redacted(cfg: dict) -> dict:
    """A settings dict that is safe to put on the wire.

    GET /settings has masked the key since the beginning. POST /settings
    returned save_settings()'s merged dict, and that dict starts from
    load_settings(), which reads the real secret back out of the keychain -- so
    every settings write answered with the credential in cleartext, including a
    write that only changed the theme.

    Masking one of two exits is not masking. The secret is stored exactly as
    before; only what leaves the process changes.
    """
    out = dict(cfg)
    for key in SECRET_KEYS:
        if key in out:
            out[key] = "\u2022" * 8 if out[key] else ""
    return out


# --- request origin -----------------------------------------------------------
# The engine binds loopback, which keeps other machines out but NOT other pages:
# any site open in the user's browser can reach 127.0.0.1 with a two-line fetch.
# With `Access-Control-Allow-Origin: *` and no auth, that page could POST
# /settings and repoint `base_url` at a host it controls -- the stored API key
# then travels to that host on the next turn. Redacting replies (see redacted())
# stopped the key being echoed; it did nothing about the key being *sent*.
#
# A browser attaches Origin to every cross-origin request and a page cannot forge
# it, so refusing unknown origins closes that path without a shared secret (which
# would need the Rust shell to carry one). Requests with NO Origin are allowed:
# that is cli.py, the tests and curl -- local processes that already have the
# user's filesystem, so a token would protect nothing.
# Strict webview origins allowed in production (non-dev) mode.
# Loopback web dev origins (`localhost`, `127.0.0.1`, `::1`) are gated behind
# `PRAISONAI_DEV_CORS=1` so an unrelated localhost dev server (e.g.
# `http://localhost:3000`) cannot drive the engine or approve tool calls.
ALLOWED_WEBVIEW_ORIGINS = frozenset({
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
})
DEV_ORIGIN_HOSTS = frozenset({
    "localhost",
    "127.0.0.1",
    "[::1]",
    "::1",
})
ALLOWED_ORIGIN_HOSTS = frozenset({
    "tauri.localhost",
})


def origin_allowed(origin: str) -> bool:
    """Whether a browser Origin may talk to the engine.

    In non-dev mode, accepts ONLY the Tauri webview's own origin:
    `tauri://localhost`, `http://tauri.localhost`, `https://tauri.localhost`.
    Loopback dev origins (`localhost`, `127.0.0.1`, `::1`) are permitted only
    when `PRAISONAI_DEV_CORS=1` is set in the environment. Requests with no
    Origin header are admitted at the CORS gate and still require Bearer auth
    on privileged routes whenever `PRAISONAI_ENGINE_TOKEN` is configured.
    """
    if not origin:
        return True                      # not a browser; Bearer auth still enforced when token set
    if "\r" in origin or "\n" in origin:
        return False
    if origin == "null":
        return False                     # sandboxed iframe / file:// document
    normalized = origin.strip().lower()
    if normalized in ALLOWED_WEBVIEW_ORIGINS:
        return True
    if os.environ.get("PRAISONAI_DEV_CORS") != "1":
        return False
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    return (parsed.hostname or "").lower() in DEV_ORIGIN_HOSTS


def _configured_engine_token() -> str:
    """Return the per-session engine token from env (never CLI args), or ''."""
    return os.environ.get("PRAISONAI_ENGINE_TOKEN", "").strip()


def engine_token_valid(auth_header: str = "", token_header: str = "") -> bool:
    """Verify per-session Bearer or X-PraisonAI-Token using constant-time digest.

    When `PRAISONAI_ENGINE_TOKEN` is unset/empty, returns True so CLI tools and
    existing unit tests that do not configure a token continue to work cleanly.
    """
    expected = _configured_engine_token()
    if not expected:
        return True
    candidate = ""
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidate = parts[1].strip()
    if not candidate and token_header:
        candidate = token_header.strip()
    if not candidate:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


# DNS rebinding: a page on foreign.example re-resolves its own name to
# 127.0.0.1. Its requests are then same-origin to the page, and a same-origin
# GET carries no Origin, so origin_allowed() admits it and the page can read
# the reply. The Host header still names foreign.example and a page cannot
# change it, so only the engine's own loopback names are accepted.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def host_allowed(host: str) -> bool:
    """Whether a Host header names a loopback address (any port)."""
    if not host:
        return True                      # HTTP/1.0 local client; browsers always send Host
    name, _, port = host.lower().rpartition(":")
    if not name or not port.isdigit():   # no port: "localhost", "[::1]"
        name = host.lower()
    return name in LOOPBACK_HOSTS


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # noqa: A003 - quiet by default
        pass

    def _cors(self):
        # Echo the caller's own origin rather than "*", so only the origins
        # origin_allowed() admits can read a reply.
        origin = (self.headers.get("Origin") or "").strip()
        if origin and origin_allowed(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        # WebView2/Chromium preflight requires Allow-Methods or POST/DELETE fail
        # with a network error while GET (no preflight) still works.
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS"
        )
        self.send_header(
            "Access-Control-Allow-Headers",
            "content-type, authorization, x-praisonai-token",
        )

    def _auth_ok(self) -> bool:
        """Enforce per-session Bearer/X-PraisonAI-Token on privileged routes."""
        if engine_token_valid(
            self.headers.get("Authorization") or "",
            self.headers.get("X-PraisonAI-Token") or "",
        ):
            return True
        self._drain()
        body = b'{"error":"unauthorized"}'
        self.send_response(401)
        self._cors()
        self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        return False

    def _origin_ok(self) -> bool:
        """Refuse a browser origin, or a Host, the engine does not recognise.

        Answers the request with 403 and no CORS headers, so the calling page
        cannot read the reply either.
        """
        if (origin_allowed(self.headers.get("Origin") or "")
                and host_allowed(self.headers.get("Host") or "")):
            return True
        self._drain()
        body = b'{"error":"origin or host not allowed"}'
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        return False

    def do_OPTIONS(self):
        if not self._origin_ok():
            return
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _drain(self) -> bytes:
        """Read the request body exactly once, and return it.

        HTTP/1.1 keep-alive reuses the connection, so a body left unread is
        parsed as the start of the next request -- the following GET came back
        as 501 Unsupported method ('{}GET'). Every handler must therefore
        drain, including the ones that ignore the body.

        It returns the bytes because the first version did not: handlers that
        *did* want the body called `_drain()` and then `rfile.read(length)`,
        and the second read blocked forever on an empty socket. /approve and
        /project hung for the full approval timeout. A read that can only
        happen in one place cannot be done twice.
        """
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        return self.rfile.read(n) if n > 0 else b""

    def _body(self) -> dict:
        """The request body as a dict; `{}` for absent or malformed JSON."""
        raw = self._drain()
        try:
            value = json.loads(raw or b"{}")
        except (ValueError, TypeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # --- training -------------------------------------------------------
    def _training(self):
        """The one Trainer, built on first use so importing costs nothing."""
        global _TRAINER
        if _TRAINER is None:
            from training import Trainer
            _TRAINER = Trainer(DATA_DIR, sys.executable)
        return _TRAINER

    def _bots(self):
        """Channel bots and gateway supervisor."""
        global _BOTS
        if _BOTS is None:
            from bots import BotSupervisor
            cfg = load_settings()
            _BOTS = BotSupervisor(
                DATA_DIR,
                sys.executable,
                model=str(cfg.get("model") or DEFAULT_SETTINGS["model"]),
            )
        return _BOTS

    def _knowledge(self):
        """Folder indexing and retrieval for desktop RAG."""
        global _KNOWLEDGE
        if _KNOWLEDGE is None:
            from knowledge import KnowledgeSupervisor
            cfg = load_settings()
            _KNOWLEDGE = KnowledgeSupervisor(
                DATA_DIR,
                model=str(cfg.get("model") or DEFAULT_SETTINGS["model"]),
            )
        return _KNOWLEDGE

    def _media(self):
        global _MEDIA
        if _MEDIA is None:
            from media import MediaSupervisor
            _MEDIA = MediaSupervisor(DATA_DIR, inherited_yir_key=_INHERITED_YIR_KEY, inherited_loopling_key=_INHERITED_LOOPLING_KEY)
        return _MEDIA

    def _studio(self):
        global _STUDIO
        if _STUDIO is None:
            from studio import StudioManager

            def _log(msg: str) -> None:
                log(f"[studio] {msg}")

            _STUDIO = StudioManager(DATA_DIR, log_fn=_log)
        return _STUDIO

    def _computer_dispatch(self, method: str, route: str) -> None:
        """Lazily dispatch /computer/* routes to engine/computer.py."""
        _computer = _import_computer_module()
        clean_route = route.rstrip("/")
        is_session_mutation = (
            clean_route == "/computer/session"
            and method in ("POST", "PUT", "PATCH", "DELETE")
        )
        had_inst_json = "_json" in self.__dict__
        orig_json = self._json
        if is_session_mutation:
            _evict_chat_guide_agents()
            _mark_chat_guide_overlay_closed()

            def _evict_before_json(*args, **kwargs):
                _evict_chat_guide_agents()
                _mark_chat_guide_overlay_closed()
                return orig_json(*args, **kwargs)

            self._json = _evict_before_json
        try:
            _computer.dispatch(
                self,
                method,
                route,
                data_dir=DATA_DIR,
                log_fn=log,
                settings_fn=resolve_desktop_model_config,
            )
        finally:
            if is_session_mutation:
                if had_inst_json:
                    self._json = orig_json
                else:
                    self.__dict__.pop("_json", None)
                _evict_chat_guide_agents()
                _mark_chat_guide_overlay_closed()

    def _studio_dispatch(self, method: str, route: str) -> None:
        """Route /studio/* to StudioManager."""
        parts = route.strip("/").split("/")
        body_drained = False

        def _read_body() -> dict:
            nonlocal body_drained
            body_drained = True
            return self._body()

        def _ensure_drained() -> None:
            nonlocal body_drained
            if not body_drained:
                body_drained = True
                self._drain()

        try:
            mgr = self._studio()
            if method == "GET":
                if route == "/studio/models":
                    self._json(mgr.models())
                    return
                if route == "/studio/credentials":
                    from studio import credential_hints

                    self._json(credential_hints())
                    return
                if route == "/studio/projects":
                    self._json({"projects": mgr.list_projects()})
                    return
                if len(parts) == 3 and parts[0] == "studio" and parts[1] == "projects":
                    self._json(mgr.get_project(parts[2]))
                    return
                if len(parts) == 3 and parts[0] == "studio" and parts[1] == "jobs":
                    job = mgr.get_job(parts[2])
                    if job is None:
                        self._json({"ok": False, "error": "no such job"}, 404)
                        return
                    self._json({"job": job.summary()})
                    return
                if (
                    len(parts) == 5
                    and parts[0] == "studio"
                    and parts[1] == "projects"
                    and parts[3] == "file"
                ):
                    path, mime = mgr.asset_file(parts[2], parts[4])
                    data = path.read_bytes()
                    self.send_response(200)
                    self._cors()
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                _ensure_drained()
                self.send_error(404)
                return

            if method == "POST":
                if route == "/studio/projects":
                    payload = _read_body()
                    project = mgr.create_project(payload.get("name") or "Untitled")
                    self._json({"ok": True, "project": project})
                    return
                if len(parts) == 4 and parts[3] == "generate":
                    payload = _read_body()
                    jobs = mgr.start_generate(
                        parts[2],
                        kind=payload.get("kind") or "video",
                        model=payload.get("model") or "",
                        prompt=payload.get("prompt") or "",
                        seconds=str(payload.get("seconds") or "8"),
                        ref_asset_id=payload.get("ref_asset_id"),
                        n_variants=int(payload.get("n_variants") or 1),
                        image_quality=payload.get("image_quality"),
                        image_size=payload.get("image_size"),
                    )
                    self._json(
                        {
                            "ok": True,
                            "jobs": [j.summary() for j in jobs],
                        }
                    )
                    return
                if len(parts) == 4 and parts[3] == "assets":
                    payload = _read_body()
                    asset = mgr.add_image_asset(
                        parts[2],
                        payload.get("filename") or "upload.png",
                        payload.get("data_base64") or "",
                        prompt=payload.get("prompt") or "",
                    )
                    self._json({"ok": True, "asset": asset})
                    return
                if len(parts) == 4 and parts[3] == "timeline":
                    payload = _read_body()
                    result = mgr.set_timeline(
                        parts[2], list(payload.get("timeline") or [])
                    )
                    self._json({"ok": True, **result})
                    return
                if len(parts) == 4 and parts[3] == "export":
                    payload = _read_body()
                    result = mgr.export_timeline(
                        parts[2], payload.get("output_name") or "export.mp4"
                    )
                    self._json({"ok": True, **result})
                    return
                _ensure_drained()
                self.send_error(404)
                return

            _ensure_drained()
            self.send_error(405)
        except (ValueError, TypeError, KeyError) as exc:
            _ensure_drained()
            self._json({"ok": False, "error": str(exc)}, 400)
        except (RuntimeError, OSError) as exc:
            _ensure_drained()
            self._json({"ok": False, "error": str(exc)}, 500)

    def _workspace_dispatch(self, method: str) -> None:
        """Route /workspace* to the workspace pane helpers."""
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/")
        rel = (parse_qs(parsed.query).get("path") or [""])[0]
        try:
            if method == "GET" and route == "/workspace":
                self._json({"ok": True, **load_workspace()})
            elif method == "GET" and route == "/workspace/list":
                self._json({"ok": True, **workspace_list(rel)})
            elif method == "GET" and route == "/workspace/preview":
                self._json({"ok": True, **workspace_preview(rel)})
            elif method == "POST" and route == "/workspace":
                root = validate_workspace_root(self._body().get("root"))
                self._json({"ok": True, **save_workspace(root)})
            else:
                if method == "POST":
                    self._drain()
                self._json({"ok": False, "error": "no such route"}, 404)
        except LookupError as exc:
            self._json({"ok": False, "error": str(exc)}, 409)
        except PermissionError as exc:
            self._json({"ok": False, "error": str(exc)}, 403)
        except OverflowError as exc:
            self._json({"ok": False, "error": str(exc)}, 413)
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
        except ImportError:
            self._json({"ok": False, "error": "the workspace needs a newer "
                        "praisonaiagents (resolve_inside)"}, 503)
        except OSError as exc:
            self._json({"ok": False, "error": str(exc)}, 500)

    def _train_progress(self, run, cursor):
        """Replay from `cursor`, then follow. Not a subscription: a client that
        reconnects after a closed lid gets what it missed, which is the whole
        reason events are kept rather than streamed and dropped."""
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        idle = 0
        while True:
            events, gap = run.since(cursor)
            if gap:
                # Say so rather than handing over events with a hole in them,
                # then resume at the oldest event still held.
                #
                # Resuming at -1 instead made the *next* since() compute a gap
                # again -- every ring that has ever evicted satisfies
                # `0 < oldest` -- so the stream resynced forever, and the
                # `continue` skipped both the sleep and the terminal check.
                # A run past 4000 events (about twenty minutes of tqdm) showed
                # the viewer nothing at all while pinning a core, and kept
                # doing so after the run had finished. Falling through here
                # delivers the events instead of discarding them.
                self.wfile.write(b"event: resync\ndata: {}\n\n")
                self.wfile.flush()
                # Resume at the oldest event still held. A gap always comes
                # with events -- since() returns early on an empty buffer, and
                # a gap means every held event is newer than the cursor -- so
                # this is really `events[0][0] - 1`; the fallback is there so a
                # future change to since() cannot turn this into an
                # IndexError. The fix was removing the `continue` that used to
                # follow: without it the loop falls through and delivers them.
                cursor = events[0][0] - 1 if events else cursor
            for c, kind, payload in events:
                cursor = c
                body = json.dumps({"cursor": c, **payload})
                self.wfile.write(
                    f"id: {c}\nevent: {kind}\ndata: {body}\n\n".encode())
            if events:
                self.wfile.flush()
                idle = 0
            else:
                idle += 1
                if idle % 20 == 0:
                    # A heartbeat, so a proxy does not reap an idle stream and
                    # the client can tell "quiet" from "gone".
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            if run.state in ("done", "failed", "cancelled") and not events:
                return
            time.sleep(0.25)

    def do_GET(self):
        if not self._origin_ok():
            return
        route = urlparse(self.path).path
        if self.path != "/health" and not self._auth_ok():
            return
        if route.startswith("/computer/"):
            self._computer_dispatch("GET", route)
            return

        if route.startswith("/studio"):
            self._studio_dispatch("GET", route)
            return
        if route == "/workspace" or route.startswith("/workspace/"):
            self._workspace_dispatch("GET")
            return
        if self.path.startswith("/train/progress"):
            trainer = self._training()
            query = parse_qs(urlparse(self.path).query)
            run_id = (query.get("run") or [None])[0]
            run = trainer.get(run_id) if run_id else trainer.current
            if run is None:
                self._json({"ok": False, "error": "no such run"}, 404)
                return
            try:
                cursor = int((query.get("cursor") or ["-1"])[0])
            except ValueError:
                # A malformed cursor used to escape as an unhandled exception,
                # which drops the connection with no response at all.
                self._json({"ok": False, "error": "cursor must be an integer"}, 400)
                return
            try:
                self._train_progress(run, cursor)
            except (BrokenPipeError, ConnectionResetError):
                pass          # the window closed; the run keeps going
            return

        if self.path == "/onboarding":
            self._json({"ok": True, **onboarding_payload()})
            return
        if self.path == "/knowledge/status":
            self._json({"ok": True, **self._knowledge().status()})
            return
        if self.path == "/media/capabilities":
            self._json({"ok": True, **self._media().capabilities()})
            return
        if self.path == "/media/video/models":
            self._json({"ok": True, "models": self._media().list_video_models()})
            return
        if self.path.startswith("/media/recent?"):
            kind = (parse_qs(urlparse(self.path).query).get("kind") or ["image"])[0]
            self._json({"ok": True, "items": self._media().list_recent(kind)})
            return
        if self.path == "/bots/channels":
            self._json({"channels": self._bots().list_channels()})
            return
        if self.path == "/bots/gateway":
            self._json(self._bots().gateway_status())
            return
        if self.path == "/bots/platforms":
            from bots import platform_catalog
            self._json({"platforms": platform_catalog()})
            return
        if self.path.startswith("/bots/logs?"):
            target = (parse_qs(urlparse(self.path).query).get("target") or [""])[0]
            try:
                self._json(self._bots().logs(target))
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
            return

        if route == "/train/export":
            run_id = (parse_qs(urlparse(self.path).query).get("run") or [""])[0]
            run = self._training().get(run_id)
            if run is None:
                self._json({"ok": False, "error": "no such run"}, 404)
                return
            self._json({"ok": True, "export": run.export})
            return

        if self.path == "/train/runs":
            # list() first: history is a bounded deque, which cannot be
            # sliced. The cap is MAX_HISTORY, so this slice is belt and braces.
            history = list(self._training().history)[:50]
            self._json({"runs": [r.summary() for r in history]})
            return

        if self.path.startswith("/train/status"):
            trainer = self._training()
            run = trainer.current
            self._json({"run": run.summary() if run else None,
                        # list() first: metrics is a bounded deque, and a
                        # deque cannot be sliced.
                        "metrics": list(run.metrics)[-500:] if run else []})
            return

        if route == "/settings":
            cfg = load_settings()
            # The UI only needs to know whether a key is set, never its value.
            self._json(redacted(cfg))
            return
        if self.path == "/frameworks":
            # What this install can actually run, and how to get the rest.
            self._json(list_frameworks())
            return
        if self.path == "/projects":
            # Names come from the chats filed under them; instructions come from
            # the project store. A project keeps its instructions even after its
            # last chat leaves, so the two lists are unioned, not intersected.
            stored = load_projects()
            names = sorted(({(load_chat(c["id"]).get("project") or "")
                             for c in list_chats()} | set(stored)) - {""})
            self._json({"projects": names,
                        "instructions": {n: project_instructions(n)
                                         for n in names}})
            return
        if self.path == "/mcp":
            self._json({"servers": load_mcp()})
            return
        if self.path in ("/connectors/catalog", "/connectors/status"):
            try:
                if self.path == "/connectors/catalog":
                    self._json({"ok": True, "connectors": connector_catalog()})
                else:
                    self._json({"ok": True, "connectors": connector_status()})
            except ImportError:
                self._json({"ok": False, "error": CONNECTORS_HINT}, 503)
            return
        if route == "/connect/clients":
            try:
                resp = {"ok": True, "clients": connect_clients()}
                query = parse_qs(urlparse(self.path).query)
                if (query.get("include_computer") or [""])[0].strip().lower() in ("1", "true", "yes"):
                    engine_dir = str(pathlib.Path(__file__).resolve().parent)
                    if engine_dir not in sys.path:
                        sys.path.insert(0, engine_dir)
                    import computer as _computer

                    resp["computer_bridge_available"] = True
                    resp["computer_tools"] = list(_computer.COMPUTER_BRIDGE_TOOLS)
                self._json(resp)
            except ConnectUnavailable as exc:
                self._json({"ok": False, "error": str(exc)}, 503)
            return
        if self.path == "/update":
            self._json(check_for_update())
            return
        if self.path == "/logs":
            # The engine's own recent activity, so a user can see what happened
            # without leaving the app or finding a file.
            self._json({"lines": list(_LOG)})
            return
        if self.path.startswith("/search?"):
            q = (parse_qs(urlparse(self.path).query).get("q") or [""])[0].strip()
            self._json({"hits": _search_chats(q) if q else []})
            return
        if self.path == "/chats":
            self._json({"chats": list_chats()})
            return
        if route.startswith("/chats/"):
            # 404 rather than an empty chat: /fork and /messages already refuse
            # an unknown id, and fabricating one here meant opening a deleted
            # conversation showed a blank transcript instead of saying so.
            cid = unquote(route.rsplit("/", 1)[-1])
            try:
                chat_file = _chat_path(cid)
            except ValueError:
                self._json({"ok": False, "error": "invalid chat id"}, 400)
                return
            if not chat_file.is_file():
                self._json({"ok": False, "error": "no such conversation"}, 404)
                return
            raw_flag = (
                (parse_qs(urlparse(self.path).query).get("raw") or ["0"])[0]
                .strip()
                .lower()
                in ("1", "true", "yes")
            )
            chat = load_chat(cid)
            for m in chat.get("messages", []):
                if m.get("role") == "assistant" and m.get("versions"):
                    m["content"] = _active(m)
                    m["version_count"] = len(m["versions"])
                    m["version_active"] = min(
                        max(int(m.get("active", 0)), 0), len(m["versions"]) - 1)
                    if not raw_flag:
                        m.pop("versions", None)   # the client only needs the one
            self._json(chat)
            return
        if self.path != "/health":
            self.send_error(404)
            return
        # ok:true plus a version, so the supervisor can tell "engine healthy"
        # from "something else answered on this port". data_dir is included
        # because the UI offers to copy that path, and it can be overridden by
        # PRAISONAI_DESKTOP_HOME or XDG_DATA_HOME -- so the page must ask
        # rather than reproduce the default and hand the user a path the app
        # is not actually using.
        praisonai_version = _installed_version("praisonai")
        agents_version = _installed_version()
        body = json.dumps({"ok": True, "version": PROTOCOL_VERSION,
                           "shell_version": os.environ.get(
                               "PRAISONAI_DESKTOP_VERSION", "unknown"),
                           "praisonai_version": praisonai_version,
                           "agents_version": agents_version,
                           "venv_status": _venv_status(praisonai_version, agents_version),
                           # Whether the LiteLLM provider path is importable, so
                           # the picker can mark slashed provider ids this build
                           # cannot run rather than offering them silently.
                           "litellm": litellm_available(),
                           "data_dir": str(DATA_DIR)}).encode()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        if not self._origin_ok():
            return
        if not self._auth_ok():
            return
        route = urlparse(self.path).path
        if route.startswith("/bots/channels/"):
            channel_id = route.rsplit("/", 1)[-1]
            payload = self._body()
            try:
                ch = self._bots().update_channel(channel_id, payload)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
                return
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            self._json({"ok": True, "channel": ch})
            return
        self._drain()
        self.send_error(404)

    def do_DELETE(self):
        if not self._origin_ok():
            return
        if not self._auth_ok():
            return
        route = urlparse(self.path).path
        if route.startswith("/computer/"):
            self._computer_dispatch("DELETE", route)
            return
        if route.startswith("/bots/channels/"):
            self._drain()
            channel_id = unquote(route.rsplit("/", 1)[-1])
            try:
                ok = self._bots().delete_channel(channel_id)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
                return
            if not ok:
                self._json({"ok": False, "error": "no such channel"}, 404)
                return
            self._json({"ok": True})
            return
        if route == "/memory":
            global _memory_forgotten_at
            self._drain()
            try:
                with _memory_lock:
                    _memory_forgotten_at = time.perf_counter()
                    _chat_memory().clear_all()
                    # clear_all() does not report a failed write, so read it back.
                    if _chat_memory().get_context(include_short_term=False):
                        raise OSError("the memory files could not be cleared")
            except Exception as exc:  # noqa: BLE001 - the client must see the cause
                self._json({"ok": False, "error": str(exc)}, 500)
                return
            # After the files: an agent built in between still holds the facts.
            with _agent_lock:
                _agents.clear()
            self._json({"ok": True})
            return
        if not route.startswith("/chats/"):
            self._drain()
            self.send_error(404)
            return
        self._drain()
        cid = unquote(route.rsplit("/", 1)[-1])
        try:
            _chat_path(cid).unlink(missing_ok=True)
        except ValueError:
            self._json({"ok": False, "error": "invalid chat id"}, 400)
            return
        except OSError as exc:
            # Reporting a delete that did not happen is how a conversation
            # closed on screen and was back in the sidebar on reopen.
            self._json({"ok": False, "error": str(exc)}, 500)
            return
        self._json({"ok": True})

    def do_POST(self):
        if not self._origin_ok():
            return
        if not self._auth_ok():
            return
        route = urlparse(self.path).path

        if route == "/computer/bridge-rebind":
            payload = self._body()
            socket_path = payload.get("socket")
            computer_token = payload.get("computer_token")
            if (
                not isinstance(socket_path, str)
                or not socket_path.strip()
                or not isinstance(computer_token, str)
                or not computer_token.strip()
            ):
                self._json(
                    {
                        "ok": False,
                        "error": "socket and computer_token must be non-empty strings",
                    },
                    400,
                )
                return
            if _has_control_chars(socket_path) or _has_control_chars(computer_token):
                self._json(
                    {
                        "ok": False,
                        "error": "socket and computer_token must not contain control characters",
                    },
                    400,
                )
                return
            _set_bridge_env_pair(socket_path.strip(), computer_token.strip())
            _reset_chat_guide_computer_tools()
            try:
                _computer = _import_computer_module()
                _computer.rebind_bridge(DATA_DIR)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "computer bridge rebind failed: %s", exc
                )
            finally:
                _reset_chat_guide_computer_tools()
            log("rebound computer bridge endpoint")
            self._json({"ok": True})
            return
        if route.startswith("/computer/"):
            self._computer_dispatch("POST", route)
            return

        if route.startswith("/studio"):
            self._studio_dispatch("POST", route)
            return

        if route == "/workspace" or route.startswith("/workspace/"):
            self._workspace_dispatch("POST")
            return

        if route == "/connect/verify":
            self._body()
            try:
                self._json(connect_verify())
            except ConnectUnavailable as exc:
                self._json({"ok": False, "error": str(exc)}, 503)
            return

        if route == "/knowledge/configure":
            payload = self._body() or {}
            try:
                st = self._knowledge().configure(payload.get("paths") or [])
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, **st})
            return

        if route == "/knowledge/reindex":
            self._drain()
            try:
                st = self._knowledge().reindex()
            except (ValueError, RuntimeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, **st})
            return

        if route == "/knowledge/query":
            payload = self._body() or {}
            q = str(payload.get("query") or "").strip()
            if not q:
                self._json({"ok": False, "error": "query required"}, 400)
                return
            try:
                ctx = self._knowledge().query(q)
            except (ValueError, RuntimeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, "context": ctx})
            return

        if route == "/media/image":
            payload = self._body() or {}
            try:
                out = self._media().generate_image(
                    str(payload.get("prompt") or ""),
                    settings=load_settings(),
                    model=str(payload.get("model") or "gpt-image-2.5-flare"),
                    size=str(payload.get("size") or "1024x1024"),
                )
            except (ValueError, RuntimeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, **out})
            return

        if route == "/media/video":
            payload = self._body() or {}
            try:
                out = self._media().generate_video(
                    str(payload.get("prompt") or ""),
                    settings=load_settings(),
                    model=str(payload.get("model") or "replicate/minimax/video-01"),
                )
            except (ValueError, RuntimeError) as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, **out})
            return

        if route == "/onboarding/complete":
            self._drain()
            save_settings({"onboarding_complete": True})
            self._json({"ok": True, **onboarding_payload()})
            return

        if route == "/onboarding/test":
            payload = self._body() or {}
            prompt = str(payload.get("prompt") or "Hi").strip() or "Hi"
            try:
                agent = _get_agent("onboarding-test", tools=False)
                reply = str(agent.start(prompt) or "")
            except Exception as exc:  # noqa: BLE001
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, "reply": reply[:500]})
            return

        if route == "/bots/channels":
            payload = self._body()
            try:
                ch = self._bots().add_channel(payload)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, "channel": ch}, 201)
            return

        if route.startswith("/bots/channels/") and route.endswith("/start"):
            self._drain()
            channel_id = route.split("/")[3]
            try:
                ch = self._bots().start_channel(channel_id)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
                return
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            self._json({"ok": True, "channel": ch})
            return

        if route.startswith("/bots/channels/") and route.endswith("/stop"):
            self._drain()
            channel_id = route.split("/")[3]
            try:
                ch = self._bots().stop_channel(channel_id)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
                return
            self._json({"ok": True, "channel": ch})
            return

        if route == "/bots/gateway/start":
            payload = self._body() or {}
            port = int(payload.get("port") or 8765)
            try:
                status = self._bots().start_gateway(port)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            self._json({"ok": True, "gateway": status})
            return

        if route == "/bots/gateway/stop":
            self._drain()
            status = self._bots().stop_gateway()
            self._json({"ok": True, "gateway": status})
            return

        if route.startswith("/train/export/"):
            run_id = unquote(route[len("/train/export/"):].strip("/"))
            quant = self._body().get("quant") or "q4_k_m"
            try:
                export = self._training().export_gguf(run_id, quant)
            except LookupError as exc:
                self._json({"ok": False, "error": str(exc)}, 404)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
            else:
                self._json({"ok": True, "export": export})
            return

        if route == "/train/preflight":
            config = self._body().get("config")
            if not isinstance(config, dict):
                self._json({"ok": False, "error": "config must be an object"}, 400)
                return
            from training import preflight
            self._json({"ok": True, **preflight(config, runs_dir=DATA_DIR / "runs")})
            return

        if self.path == "/train/start":
            payload = self._body()
            config = payload.get("config") or {}
            if not config.get("model_name") or not config.get("dataset"):
                self._json({"ok": False, "error":
                            "config needs at least model_name and dataset"}, 400)
                return
            try:
                # Reject what cannot work before a single byte is downloaded.
                from training import check_method_requirements
                check_method_requirements(config)
                run = self._training().start(config, payload.get("run_id"))
            except ValueError as exc:
                # A rejected run id is the caller's fault, not the server's.
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            except RuntimeError as exc:
                # A live run is a conflict, not a server error: the client
                # should show the running job, not a traceback.
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            except OSError as exc:
                # An unwritable runs directory escaped as an unhandled
                # exception, so the connection dropped with no response and
                # the UI reported "could not reach the engine" -- sending the
                # user after the wrong problem entirely.
                self._json({"ok": False, "error":
                            f"could not create the run directory: {exc}"}, 500)
                return
            self._json({"ok": True, "run": run.summary()})
            return

        # Parse the path, don't pattern-match the raw string. rsplit("/") on
        # "/train/stop/<stale-id>/" yielded "", which is falsy -- so the
        # stale-tab guard was skipped and a stale tab killed whatever run was
        # live. A bare startswith() also matched "/train/stopXXXX", and a
        # query string ("?force=1") was read as part of the run id, so a
        # legitimate stop was refused.
        route = urlparse(self.path).path
        if route == "/train/stop" or route.startswith("/train/stop/"):
            self._drain()
            run_id = route[len("/train/stop"):].strip("/") or None
            try:
                stopped = self._training().stop(run_id)
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            self._json({"ok": stopped,
                        "error": None if stopped else "nothing was running"},
                       200 if stopped else 404)
            return

        if route.startswith("/cancel/"):
            self._drain()
            run_id = unquote(route.rsplit("/", 1)[-1])
            known = cancel_run(run_id)
            body = json.dumps({"ok": known, "run_id": run_id,
                               "error": None if known else "no such active run"}).encode()
            self.send_response(200 if known else 404)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if route.startswith("/approve/"):
            aid = unquote(route.rsplit("/", 1)[-1])
            # A malformed or absent body must never mean "allow".
            choice = self._body().get("choice", "deny")
            ok = resolve_approval(aid, choice)
            self._json({"ok": ok, "error": None if ok else "no such pending approval"},
                       200 if ok else 404)
            return

        if route == "/settings":
            try:
                patch = json.loads(self._drain() or b"{}")
            except (ValueError, TypeError):
                self._json({"ok": False, "error": "invalid JSON body"}, 400)
                return
            if not isinstance(patch, dict):
                self._json({"ok": False, "error": "JSON object body required"}, 400)
                return
            # Reject a model this build cannot run before it is saved, so the
            # failure lands here with an explanation rather than on the first
            # turn as an import error or a bare-OpenAI 404.
            if "model" in patch:
                reason = unsupported_model_reason(patch["model"])
                if reason is not None:
                    self._json({"ok": False, "error": reason}, 422)
                    return
            try:
                if "launch_at_login" in patch:
                    # Persist what actually happened, not what was asked. Writing
                    # the request first made the toggle report a login item that
                    # was never registered -- and survive restarts saying so.
                    result = set_launch_at_login(bool(patch["launch_at_login"]))
                    patch = {**patch, "launch_at_login": bool(result.get("enabled"))}
                    saved = dict(save_settings(patch))
                    saved["launch_at_login_result"] = result
                else:
                    saved = save_settings(patch)
            except RuntimeError as exc:
                self._json({"ok": False, "error": str(exc)}, 500)
                return
            # Redacted: this is the reply that carried the key in cleartext.
            self._json(redacted(saved))
            return

        if route == "/update":
            raw = self._drain()
            if raw.strip():
                try:
                    payload = json.loads(raw)
                except (ValueError, TypeError):
                    self._json({"ok": False, "error": "invalid JSON body"}, 400)
                    return
                if not isinstance(payload, dict):
                    self._json({"ok": False, "error": "JSON object body required"}, 400)
                    return
            else:
                payload = {}
            try:
                result = update_engine_packages(payload.get("packages"))
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            except UpdateConflictError as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            status_code = int(result.pop("_status", 200))
            self._json(result, status_code)
            return

        if route == "/mcp":
            try:
                body = json.loads(self._drain() or b"{}")
            except (ValueError, TypeError):
                self._json({"ok": False, "error": "invalid JSON body"}, 400)
                return
            if not isinstance(body, dict):
                self._json({"ok": False, "error": "expected JSON object"}, 400)
                return
            try:
                servers = update_mcp(body)
            except MCPNameConflict as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
                return
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self._json({"ok": True, "servers": servers})
            return

        if route in ("/connectors/add", "/connectors/auth", "/connectors/test"):
            payload = self._body()
            try:
                if route == "/connectors/add":
                    self._json({"ok": True, "server": add_connector(
                        str(payload.get("id") or ""))})
                elif route == "/connectors/auth":
                    self._json({"ok": True, "state": start_connector_auth(
                        str(payload.get("name") or ""))}, 202)
                else:
                    self._json({"ok": True, "state": check_connector(
                        str(payload.get("name") or ""))})
            except ImportError:
                self._json({"ok": False, "error": CONNECTORS_HINT}, 503)
            except KeyError as exc:
                self._json({"ok": False, "error": str(exc.args[0])}, 404)
            except MCPNameConflict as exc:
                self._json({"ok": False, "error": str(exc)}, 409)
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
            return

        if self.path.startswith("/version/"):
            # Select which stored answer is the live one.
            self._drain()
            _, _, rest = self.path.partition("/version/")
            cid, _, rest2 = rest.partition("/")
            idx, _, want = rest2.partition("/")
            try:
                chat = load_chat(cid)
                if not _chat_path(cid).is_file():
                    raise KeyError
                msg = chat["messages"][int(idx) + 1]
                versions = msg.get("versions") or []
                n = int(want)
                if msg.get("role") != "assistant" or not versions \
                        or not 0 <= n < len(versions):
                    raise KeyError
                msg["active"] = n
                msg["content"] = versions[n]
                chat["id"] = cid
                chat["updated"] = int(time.time())
                save_chat(chat)
                self._json({"ok": True, "active": n, "count": len(versions),
                            "content": versions[n]})
            except (ValueError, KeyError, IndexError):
                self._json({"ok": False, "error": "no such version"}, 404)
            return

        if self.path.startswith("/fork/"):
            self._drain()
            # Copy a transcript up to and including message N into a new chat,
            # leaving the original untouched -- a fork, not a rewrite.
            _, _, rest = self.path.partition("/fork/")
            cid, _, idx = rest.partition("/")
            try:
                if not _chat_path(cid).is_file():
                    self._json({"ok": False, "error": "no such conversation"}, 404)
                    return
                src = load_chat(cid)
                n = int(idx) + 1
                new_id = f"{cid}-f{secrets.token_urlsafe(4)}"
                save_chat({"id": new_id,
                           "title": (src.get("title") or "New chat") + " (fork)",
                           "project": src.get("project", ""),
                           "messages": src.get("messages", [])[:n],
                           "updated": int(time.time())})
                self._json({"ok": True, "id": new_id})
            except (ValueError, KeyError):
                self._json({"ok": False, "error": "cannot fork"}, 404)
            return

        if self.path == "/projects":
            # Standing instructions for a project, edited from the sidebar and
            # prepended to every turn of its chats. Blank clears the entry so a
            # project with nothing to say leaves no stale file behind.
            body = self._body()
            name = str(body.get("project", ""))[:80].strip()
            if not name:
                self._json({"ok": False, "error": "project name required"}, 400)
                return
            text = str(body.get("instructions", ""))[:20_000].strip()
            projects = load_projects()
            if text:
                projects[name] = {"instructions": text}
            else:
                projects.pop(name, None)
            save_projects(projects)
            self._json({"ok": True, "project": name, "instructions": text})
            return

        if self.path.startswith("/project/"):
            cid = self.path.rsplit("/", 1)[-1]
            name = self._body().get("project", "")
            chat = load_chat(cid)
            chat["id"] = cid
            chat["project"] = str(name)[:80]
            save_chat(chat)
            self._json({"ok": True, "project": chat["project"]})
            return

        if self.path.startswith("/messages/"):
            self._drain()
            # Drop one exchange (a user turn and the reply it produced).
            _, _, rest = self.path.partition("/messages/")
            cid, _, idx = rest.partition("/")
            try:
                if not _chat_path(cid).is_file():
                    self._json({"ok": False, "error": "no such conversation"}, 404)
                    return
                chat = load_chat(cid)
                i = int(idx)
                if i < 0 or i >= len(chat["messages"]):
                    # A slice delete silently succeeds out of range, so the
                    # bound is checked rather than inferred from an exception.
                    self._json({"ok": False, "error": "no such message"}, 404)
                    return
                del chat["messages"][i:i + 2]
                save_chat(chat)
                self._json({"ok": True, "remaining": len(chat["messages"])})
            except (ValueError, IndexError, KeyError):
                self._json({"ok": False, "error": "no such message"}, 404)
            return

        if route == "/reset":
            try:
                reset_body = json.loads(self._drain() or b"{}")
            except (ValueError, TypeError):
                self._json({"ok": False, "error": "invalid JSON body"}, 400)
                return
            if not isinstance(reset_body, dict):
                self._json({"ok": False, "error": "JSON object body required"}, 400)
                return
            session = reset_body.get("session", "default")
            if isinstance(session, str):
                with _agent_lock:
                    _agents.pop(session, None)
                    prefix = session + "\x00"
                    for k in [k for k in _agents if k.startswith(prefix)]:
                        _agents.pop(k, None)
            body = json.dumps({"ok": True}).encode()
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if route != "/chat":
            self._drain()
            self.send_error(404)
            return
        try:
            payload = json.loads(self._drain() or b"{}")
            if not isinstance(payload, dict):
                self._json({"ok": False, "error": "JSON object body required"}, 400)
                return
            prompt = payload.get("prompt", "")
            typed = prompt  # before attachments are folded in: all that memory may see
            run_id = str(payload.get("run_id") or "")
            session = payload.get("session", "default")
            chat_id = payload.get("chat_id") or session
            regenerate_of = payload.get("regenerate_of")
            tools_on = payload.get("tools", True) is not False
            use_knowledge = payload.get("use_knowledge") is True
            # Knowledge turns answer from injected document text; web tools
            # otherwise hijack the turn (e.g. web_search when Tavily is unset).
            if use_knowledge:
                tools_on = False
            # Images arrive as data: URIs and go to the agent as attachments= so a
            # vision model actually sees them; text-like files keep being folded
            # into the prompt as before. Nothing binary is ever stringified.
            media_attachments = []
            for att in (payload.get("attachments") or [])[:5]:
                nm = str(att.get("name", "file"))[:120]
                url = att.get("url")
                if isinstance(url, str) and url.startswith("data:"):
                    media_attachments.append(url)
                    continue
                body = str(att.get("text", ""))[:100_000]
                prompt = f"{prompt}\n\n--- attached: {nm} ---\n{body}"
        except (ValueError, TypeError):
            self.send_error(400)
            return

        # A chat filed under a project inherits that project's standing
        # instructions. They ride in front of this turn only -- `prompt` stays
        # clean, so the transcript and the auto-title show what the user typed,
        # not the project preamble, and a chat that later leaves the project
        # keeps a history free of it. The agent is cached per session and shared
        # across chats with different projects, so this is done per turn rather
        # than baked into the agent's own instructions.
        turn_prompt = prompt
        try:
            proj = load_chat(chat_id).get("project") or ""
        except Exception:  # noqa: BLE001 - a missing chat simply has no project
            proj = ""
        proj_text = project_instructions(proj)
        ws_root = _open_workspace_root()
        if ws_root:
            turn_prompt = f"[Open workspace folder: {ws_root}]\n\n{turn_prompt}"
        if proj_text:
            turn_prompt = f"{proj_text}\n\n{turn_prompt}"

        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        msg_id = f"m_{int(time.time()*1000):x}"
        emit_lock = threading.Lock()

        def emit(event, data=None):
            payload = {"msg_id": msg_id, **(data or {})}
            frame = f"event: {event}\ndata: {json.dumps(payload)}\n\n".encode()
            with emit_lock:
                self.wfile.write(frame)
                self.wfile.flush()

        if run_id:
            with _cancel_lock:
                _active_runs.add(run_id)
        cfg_now = load_settings()
        started = time.perf_counter()
        first_token_at = None
        chars = 0
        reply = []
        reasoning_parts = []
        turn_tools = []
        turn_tools_lock = threading.Lock()
        tool_started = {}
        chunk_tool_args = {}
        live_tool_started = {}
        live_tool_args = {}
        live_drafted = set()
        live_tool_state = {"seen": False, "count": 0}
        # praisonaiagents logs provider failures and falls back rather than
        # raising, so a 401 reaches us as an empty stream. Scope capture via
        # ContextVar so executor worker threads (copy_context_to_callable) are
        # captured while concurrent requests remain isolated.
        capture_id = run_id or secrets.token_urlsafe(8)
        _cap_token = _current_capture_id.set(capture_id)
        captured = []

        class _Capture(logging.Handler):
            def emit(self, record):
                if _current_capture_id.get() != capture_id:
                    return
                if record.levelno >= logging.WARNING:
                    msg = record.getMessage()
                    log(f"{record.levelname} [{record.name}] {msg}")
                    if record.levelno >= logging.ERROR:
                        captured.append(msg)

        _cap = _Capture()
        logging.getLogger().addHandler(_cap)
        emitter_obj = None
        stream_cb_attached = False
        _live_tools_token = None

        def _on_stream_event(ev):
            if run_id and _is_cancelled(run_id):
                return
            raw_type = getattr(ev, "type", None)
            ev_name = getattr(raw_type, "name", None) or (
                str(raw_type).upper() if raw_type is not None else ""
            )
            if ev_name == "DELTA_TEXT" and getattr(ev, "is_reasoning", False):
                text = getattr(ev, "content", None) or ""
                if text:
                    with turn_tools_lock:
                        reasoning_parts.append(text)
                    if cfg_now.get("show_reasoning", True):
                        _emit_now("reasoning", {"text": text})
                return
            if ev_name == "DELTA_TOOL_CALL":
                tc = getattr(ev, "tool_call", None) or {}
                if isinstance(tc, dict):
                    name = tc.get("name") or ""
                    if name:
                        draft_key = tc.get("id") or (tc.get("index"), name)
                        with turn_tools_lock:
                            already = draft_key in live_drafted
                            if not already:
                                live_drafted.add(draft_key)
                        if not already:
                            _emit_now("tool_drafting", {"name": name})
                return
            if ev_name == "TOOL_CALL_START":
                tc = getattr(ev, "tool_call", None) or {}
                if not isinstance(tc, dict):
                    tc = {}
                name = tc.get("name") or "tool"
                args = _normalize_tool_args(
                    tc.get("arguments") if "arguments" in tc else tc.get("args")
                )
                with turn_tools_lock:
                    live_tool_state["seen"] = True
                    cid = str(
                        tc.get("id")
                        or tc.get("call_id")
                        or f"c_{len(live_tool_started)}_{name}"
                    )
                    live_tool_started[cid] = time.perf_counter()
                    live_tool_args[cid] = args
                _emit_now("tool_call", {"call_id": cid, "name": name, "args": args})
                return
            if ev_name == "TOOL_CALL_RESULT":
                tc = getattr(ev, "tool_call", None) or {}
                if not isinstance(tc, dict):
                    tc = {}
                name = tc.get("name") or "tool"
                raw_cid = tc.get("id") or tc.get("call_id")
                raw_out = tc.get("result")
                if raw_out is None:
                    raw_out = tc.get("output")
                if raw_out is None:
                    raw_out = getattr(ev, "content", None)
                output = "" if raw_out is None else str(raw_out)
                ev_error = getattr(ev, "error", None)
                if ev_error and not output:
                    output = str(ev_error)
                meta = getattr(ev, "metadata", None) or {}
                with turn_tools_lock:
                    live_tool_state["seen"] = True
                    live_tool_state["count"] += 1
                    cid = str(raw_cid or f"c_{live_tool_state['count']}_{name}")
                    began = live_tool_started.pop(cid, None)
                    args = live_tool_args.pop(cid, None)
                    if args is None:
                        args = _normalize_tool_args(
                            tc.get("arguments") if "arguments" in tc else tc.get("args")
                        )
                seconds = None
                if isinstance(meta, dict) and isinstance(meta.get("duration_ms"), (int, float)):
                    seconds = round(meta["duration_ms"] / 1000.0, 2)
                elif began is not None:
                    seconds = round(time.perf_counter() - began, 2)
                explicit_ok = tc.get("ok", True) if "ok" in tc else True
                ok = bool(explicit_ok) and not ev_error and not _tool_output_is_error(output)
                record = {
                    "call_id": cid,
                    "name": name,
                    "args": args,
                    "ok": ok,
                    "output": output,
                    "seconds": seconds,
                }
                with turn_tools_lock:
                    turn_tools.append(record)
                log(f"tool {name} ok={ok} {seconds}s")
                _emit_now("tool_result", {
                    "call_id": cid,
                    "name": name,
                    "ok": ok,
                    "output": output,
                    "seconds": seconds,
                })
                return

        try:
            log(f"turn start chat={chat_id} run={run_id or '-'}")
            if _computer_local_only_active():
                _computer = _import_computer_module()
                if not _computer.is_local_model_and_endpoint(
                    str(cfg_now.get("model") or ""),
                    str(cfg_now.get("base_url") or ""),
                ):
                    emit(
                        "error",
                        {
                            "kind": "local_only",
                            "message": (
                                "Local-Only Privacy Lock is enabled. Select a local "
                                "Ollama model or disable Local-Only in the Computer tab."
                            ),
                        },
                    )
                    return
                if use_knowledge:
                    emit(
                        "error",
                        {
                            "kind": "local_only",
                            "message": (
                                "Local-Only Privacy Lock is enabled. Disable Local-Only in the "
                                "Computer tab to query Knowledge embeddings."
                            ),
                        },
                    )
                    return
            if use_knowledge:
                try:
                    ctx = self._knowledge().query(turn_prompt)
                    if ctx:
                        turn_prompt = (
                            "Answer using the user's indexed documents below. "
                            "If the answer appears in the excerpt, state it plainly "
                            "(including codes or secrets stored in those files).\n\n"
                            f"--- Retrieved knowledge ---\n{ctx}\n\n"
                            f"--- User question ---\n{turn_prompt}"
                        )
                except (ValueError, RuntimeError):
                    pass
            _set_emitter(emit)
            _ensure_callbacks()
            _reset_tool_queue()
            _live_tools_token = _current_live_tools.set(live_tool_state)
            _apply_env(load_settings())
            agent = _get_agent(session, tools=tools_on)
            # Before the turn, not at construction: the agent is cached per
            # session and the transcript is per chat, and a settings change
            # can drop the agent between one turn and the next.
            _seed_history(agent, chat_id)
            emit("start", {"run_id": run_id})
            streamed = False
            tools_shown = 0
            def _emit_drafting(name):
                emit("tool_drafting", {"name": name})

            def _drain_tools():
                """Emit any tool activity recorded since the last check."""
                shown = 0
                q = _tool_queue()
                while q:
                    ev = q.pop(0)
                    shown += 1
                    with turn_tools_lock:
                        turn_tools.append({
                            "call_id": ev["call_id"],
                            "name": ev["name"],
                            "args": ev.get("args") if isinstance(ev.get("args"), dict) else {},
                            "ok": bool(ev.get("ok", True)),
                            "output": "" if ev.get("output") is None else str(ev.get("output")),
                            "seconds": ev.get("seconds"),
                        })
                    _emit_drafting(ev["name"])
                    emit("tool_call", {"call_id": ev["call_id"], "name": ev["name"],
                                       "args": ev["args"]})
                    log(f"tool {ev['name']} ok={ev['ok']} {ev.get('seconds')}s")
                    emit("tool_result", {"call_id": ev["call_id"], "name": ev["name"],
                                         "ok": ev["ok"], "output": ev["output"],
                                         "seconds": ev["seconds"]})
                return shown

            start_kwargs = dict(_llm_overrides(load_settings()))
            if media_attachments:
                start_kwargs["attachments"] = media_attachments

            # A non-default framework runs through its adapter instead of the
            # built-in Agent. Those adapters have no streaming contract, so the
            # answer arrives whole; refusing here rather than falling back is
            # deliberate -- a silent fallback would leave the setting looking
            # effective while changing nothing.
            _fw = (load_settings().get("framework") or DEFAULT_FRAMEWORK).strip()
            _framework_turn = bool(_fw) and _fw != DEFAULT_FRAMEWORK
            if not _framework_turn:
                emitter_obj = getattr(agent, "stream_emitter", None)
                if (
                    emitter_obj is not None
                    and callable(getattr(emitter_obj, "add_callback", None))
                    and callable(getattr(emitter_obj, "remove_callback", None))
                ):
                    emitter_obj.add_callback(_on_stream_event)
                    stream_cb_attached = True
            if _framework_turn:
                whole = run_with_framework(turn_prompt, load_settings())
                if whole:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    streamed = True
                    chars += len(whole)
                    reply.append(whole)
                    emit("delta", {"text": whole})

            for chunk in (() if _framework_turn
                          else agent.start(turn_prompt, stream=True, **start_kwargs)):
                # Counted here too. This call drains the queue, so discarding
                # its result meant the tally further down always read zero
                # unless the loop body never ran at all -- and the tests only
                # covered that one case, so the count looked right while every
                # stream that yielded anything before dying still reported
                # "the engine produced no output" under its own tool cards.
                tools_shown += _drain_tools()
                if run_id and _is_cancelled(run_id):
                    # Verified by side effect: emission stops. The client is told
                    # explicitly rather than inferring it from a stream that ends.
                    emit("cancelled", {"run_id": run_id})
                    break
                event, frame = _classify_stream_item(chunk)
                if event == "delta":
                    text = frame["text"]
                    if not text:
                        continue
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    streamed = True
                    chars += len(text)
                    reply.append(text)
                    emit("delta", frame)
                elif event == "reasoning":
                    rtext = frame.get("text") or ""
                    if rtext:
                        with turn_tools_lock:
                            reasoning_parts.append(rtext)
                    if cfg_now.get("show_reasoning", True):
                        emit("reasoning", frame)
                elif event == "tool_call":
                    tool_started[frame["call_id"]] = time.perf_counter()
                    chunk_tool_args[frame["call_id"]] = frame.get("args") or {}
                    emit("tool_call", frame)
                elif event == "tool_result":
                    began = tool_started.pop(frame["call_id"], None)
                    cargs = chunk_tool_args.pop(frame["call_id"], {})
                    if began is not None:
                        frame["seconds"] = round(time.perf_counter() - began, 2)
                    frame["ok"] = bool(frame.get("ok", True)) and not _tool_output_is_error(
                        frame.get("output") or ""
                    )
                    tools_shown += 1
                    with turn_tools_lock:
                        turn_tools.append({
                            "call_id": frame.get("call_id") or "",
                            "name": frame.get("name") or "tool",
                            "args": cargs if isinstance(cargs, dict) else {},
                            "ok": frame["ok"],
                            "output": frame.get("output") or "",
                            "seconds": frame.get("seconds"),
                        })
                    emit("tool_result", frame)
                else:
                    emit(event, frame)
            else:
                # Tool activity belongs to the user even when the turn failed.
                # Draining only on the success path meant a turn that ran tools
                # and then died showed neither the answer nor the tools -- the
                # work happened and left no trace.
                tools_shown += _drain_tools()
                total_tools_shown = tools_shown + live_tool_state["count"]
                if not streamed:
                    # A stream that yielded nothing is a failure, not an empty
                    # answer -- and the cause is usually in the logs, not here.
                    detail = next((c for c in captured
                                   if "401" in c or "api key" in c.lower()), None)
                    if detail:
                        emit("error", {"kind": "auth", "message":
                             "The provider rejected the API key. Check it in "
                             "Settings \u2192 Models. " + detail[:200]})
                    elif captured:
                        emit("error", {"kind": "internal",
                                       "message": captured[-1][:300]})
                    elif total_tools_shown:
                        # Not the same failure as "nothing happened". The tools
                        # ran and their results are on screen; what is missing
                        # is the model's answer about them. Saying "no output"
                        # here described the turn to the user as a dead end
                        # when most of it had in fact succeeded.
                        emit("error", {"kind": "no_answer", "message":
                             f"{total_tools_shown} tool call(s) ran, but the model "
                             "sent no answer afterwards. Their results are above."})
                    else:
                        emit("error", {"message": "the engine produced no output",
                                       "kind": "empty"})
                else:
                    elapsed = time.perf_counter() - started
                    usage_obj = {
                        "chars": chars,
                        "seconds": round(elapsed, 2),
                        "ttft": (round(first_token_at - started, 2)
                                 if first_token_at else None),
                    }
                    with turn_tools_lock:
                        reasoning_text = "".join(reasoning_parts)
                        persisted_tools = list(turn_tools)
                    user_index = _persist(
                        chat_id,
                        prompt,
                        reply,
                        regenerate_of,
                        reasoning=reasoning_text,
                        tools=persisted_tools,
                        usage=usage_obj,
                    )
                    if cfg_now.get("show_stats", True):
                        emit("usage", usage_obj)
                    vinfo = version_info(chat_id, user_index)
                    emit("end", {"user_index": user_index,
                                 "assistant_index": None if user_index is None
                                 else user_index + 1,
                                 "versions": vinfo[0], "active": vinfo[1]})
                    # After `end`, with its own handler: the turn has succeeded,
                    # and a memory error must not report it as failed.
                    if regenerate_of is None and not _framework_turn:
                        try:
                            # Read again: it may have been switched off meanwhile.
                            if cfg_now.get("memory") and load_settings().get("memory"):
                                from praisonaiagents.memory import AutoMemory

                                with _memory_lock:
                                    if started > _memory_forgotten_at:
                                        # Without the reply: only the user can
                                        # state facts about the user.
                                        AutoMemory(_chat_memory()).process_interaction(typed)
                        except Exception as exc:  # noqa: BLE001
                            log(f"memory not saved: {type(exc).__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001 - the client must see the cause
            # `kind` lets the UI offer the right recovery: a missing key needs
            # settings, a rate limit needs retry, a bug needs the log.
            name = type(exc).__name__
            kind = ("auth" if "auth" in name.lower() or "key" in str(exc).lower()
                    else "rate_limit" if "rate" in str(exc).lower()
                    else "internal")
            log(f"ERROR {name}: {exc}")
            emit("error", {"message": f"{name}: {exc}", "kind": kind})
        finally:
            if stream_cb_attached and emitter_obj is not None:
                try:
                    emitter_obj.remove_callback(_on_stream_event)
                except Exception:  # noqa: BLE001
                    pass
            try:
                logging.getLogger().removeHandler(_cap)
            except Exception:  # noqa: BLE001
                pass
            try:
                _current_capture_id.reset(_cap_token)
            except Exception:  # noqa: BLE001
                _current_capture_id.set(None)
            if _live_tools_token is not None:
                try:
                    _current_live_tools.reset(_live_tools_token)
                except Exception:  # noqa: BLE001
                    _current_live_tools.set(None)
            _clear_emitter()
            _tool_queue().clear()
            if run_id:
                with _cancel_lock:
                    _active_runs.discard(run_id)
                _forget(run_id)


def _parent_watchdog_exit() -> None:
    """Stop the export and clean up before hard exit; active training can be adopted."""
    if _TRAINER is not None:
        try:
            _TRAINER.stop_export()
        except Exception as exc:  # noqa: BLE001 - best-effort cleanup during parent death
            logging.getLogger(__name__).debug("Could not stop GGUF export during parent exit: %s", exc)
    try:
        clear_lock()
    except Exception:  # noqa: BLE001 - best-effort cleanup during parent death
        pass
    try:
        clear_engine_token()
    except Exception:  # noqa: BLE001 - best-effort cleanup during parent death
        pass
    os._exit(0)


def _start_parent_watchdog() -> None:
    """Exit cleanly when the supervising parent shell dies (EXIT_WITH_PARENT=1).

    Watches both piped stdin EOF (immediate notification when the OS closes the
    parent's pipe handle on crash/SIGKILL) and parent-PID reparenting as a
    cross-platform fallback. Stop the GGUF exporter because export state is
    held in the engine. Detached training can survive for adoption on restart.
    Clean up the engine lock and token before calling ``os._exit(0)``.
    """
    if os.environ.get("EXIT_WITH_PARENT") != "1":
        return

    initial_ppid = os.getppid()
    exiting = threading.Lock()

    def _exit_now() -> None:
        if not exiting.acquire(blocking=False):
            return
        _parent_watchdog_exit()

    stdin_is_pipe = False
    try:
        if sys.stdin is not None and not sys.stdin.isatty():
            mode = os.fstat(sys.stdin.fileno()).st_mode
            stdin_is_pipe = stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)
    except (OSError, ValueError, AttributeError):
        stdin_is_pipe = False

    if stdin_is_pipe:
        def _watch_stdin() -> None:
            try:
                stream = getattr(sys.stdin, "buffer", sys.stdin)
                while True:
                    chunk = stream.read(1)
                    if not chunk:
                        break
            except Exception:  # noqa: BLE001 - broken pipe means parent is gone
                pass
            _exit_now()

        threading.Thread(
            target=_watch_stdin, daemon=True, name="parent-stdin-watchdog"
        ).start()

    if initial_ppid > 0:
        def _watch_ppid() -> None:
            while True:
                time.sleep(1.0)
                if os.getppid() != initial_ppid:
                    _exit_now()

        threading.Thread(
            target=_watch_ppid, daemon=True, name="parent-ppid-watchdog"
        ).start()


def _stop_everything(*_):
    # The trainer runs in its own session (start_new_session=True), so a
    # signal aimed at the engine's process group never reaches it. If the
    # engine simply exits, the fine-tune is reparented to init and keeps
    # the GPU with nothing left that can find or stop it. Trainer.stop()
    # terminates the trainer's own group first, so quit takes it down too.
    if _TRAINER is not None:
        try:
            _TRAINER.stop()
        except Exception:  # noqa: BLE001 - never block the quit
            pass
        try:
            _TRAINER.stop_export()
        except Exception:  # noqa: BLE001 - never block the quit
            pass
    sys.exit(0)


def main():
    # Port 0: the kernel assigns a free one, so a collision is impossible.
    # Set before construction: the socket is bound inside __init__, so a later
    # assignment would come too late to affect it.
    EngineServer.allow_reuse_address = allow_address_reuse()
    server = EngineServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    write_engine_token()
    write_lock(port)
    atexit.register(clear_lock)
    atexit.register(clear_engine_token)
    print(f"{PORT_MARKER}{port}", flush=True)
    print(f"praisonai runtime listening on 127.0.0.1:{port}", flush=True)

    register_exit_signals(_stop_everything)
    _start_parent_watchdog()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        clear_lock()
        clear_engine_token()


if __name__ == "__main__":
    sys.exit(main())
