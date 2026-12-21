"""Stdlib-only loopback client for the PraisonAI Desktop engine.

Every CLI surface (``praisonai-desktop`` and opt-in ``praisonai computer --target desktop``)
shares this module for engine discovery, lockfile/PID-reuse verification, Bearer token auth,
loopback HTTP/1.1 requests, Windows-safe interruptible SSE/NDJSON streaming, and secret scrubbing.

Security invariants:
- Uses ``http.client.HTTPConnection("127.0.0.1", port)`` directly: structurally immune to
  URL authority-injection SSRF (``@evil.com``), ignores ``HTTP_PROXY`` / macOS System Proxies,
  never follows 3xx redirects, omits ``Origin``, and sends ``Connection: close``.
- Fails closed on corrupt/incompatible lockfiles and on ``start_time <= 0`` PID identity checks.
- Never prints tokens, Authorization headers, or API keys in output or error diagnostics.
"""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import posixpath
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple

# Semantic exit codes (clig.dev / agent-friendly CLI convention).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_AUTH = 3
EXIT_NOT_FOUND = 4
EXIT_POLICY = 5
EXIT_TIMEOUT = 124
EXIT_SIGINT = 130

PROTOCOL_VERSION = 2
LOCK_FORMAT_VERSION = 2

# Internal shell-only routes refused by generic ``praisonai-desktop api`` unless explicitly overridden.
BLOCKED_API_ROUTES = frozenset({"/computer/bridge-rebind"})

_POLICY_ERROR_CODES = frozenset({
    "local_only_blocked",
    "local_only_locked",
    "accessibility_denied",
    "screen_recording_denied",
    "mic_denied",
    "mic_prompt",
    "execution_target_changed",
    "confirmation_required",
    "confirmation_denied",
    "confirmation_timed_out",
    "unmaskable_secure_frame",
    "privacy_paused",
})

_SECRET_RE_LIST = (
    re.compile(r"-----BEGIN [A-Z0-9 ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+PRIVATE KEY-----"),
    re.compile(r"(?i)\b(Bearer|Basic|Token)\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[0-9A-Za-z-]{16,}|AKIA[0-9A-Z]{16})\b"),
    re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+):([^/\s@]+)@"),
    re.compile(r"(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTH_KEY))\s*=\s*([^\s'\"&;]+)"),
)

_SENSITIVE_KEY_RE = re.compile(r"(?i)(?:api_?key|token|secret|password|passwd|authorization|private_?key)")


def default_data_dir(
    *,
    platform: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    home_dir: Optional[pathlib.Path] = None,
) -> pathlib.Path:
    """Resolve the desktop data directory identically to ``server.py`` and ``engine_paths.rs``."""
    e = os.environ if env is None else env
    override = (e.get("PRAISONAI_DESKTOP_HOME") or "").strip()
    if override:
        return pathlib.Path(override).expanduser()
    plat = (platform if platform is not None else sys.platform).lower()
    home = home_dir if home_dir is not None else pathlib.Path.home()
    if plat == "darwin":
        return home / "Library" / "Application Support" / "PraisonAI"
    if plat.startswith("win"):
        # Canonical desktop path is Roaming %APPDATA%\PraisonAI (NOT %LOCALAPPDATA%).
        appdata = (e.get("APPDATA") or "").strip()
        base = pathlib.Path(appdata) if appdata else home / "AppData" / "Roaming"
        return base / "PraisonAI"
    xdg = (e.get("XDG_DATA_HOME") or "").strip()
    base = pathlib.Path(xdg) if xdg else home / ".local" / "share"
    return base / "PraisonAI"


def resolve_data_dir(home: Optional[str] = None) -> pathlib.Path:
    if home:
        return pathlib.Path(home).expanduser()
    return default_data_dir()


def venv_python_path(data_dir: pathlib.Path, *, platform: Optional[str] = None) -> pathlib.Path:
    plat = (platform if platform is not None else sys.platform).lower()
    if plat.startswith("win"):
        return data_dir / "venv" / "Scripts" / "python.exe"
    return data_dir / "venv" / "bin" / "python3"


def load_required_floors(
    *,
    floors_path: Optional[pathlib.Path] = None,
    provision_rs_path: Optional[pathlib.Path] = None,
) -> Dict[str, str]:
    """Read required package floors from bundled ``engine/floors.json`` (or ``provision.rs`` fallback)."""
    here = pathlib.Path(__file__).resolve().parent
    fp = floors_path if floors_path is not None else (here / "floors.json")
    floors: Dict[str, str] = {}
    if fp.is_file():
        try:
            raw = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(k, str) and isinstance(v, str) and v.strip():
                        floors[k.strip()] = v.strip()
        except (OSError, ValueError):
            pass
    if floors:
        return floors

    pr = (
        provision_rs_path
        if provision_rs_path is not None
        else (here.parent / "src-tauri" / "src" / "provision.rs")
    )
    if pr.is_file():
        try:
            text = pr.read_text(encoding="utf-8")
        except OSError:
            return floors
        for pkg, ver in re.findall(r'"([A-Za-z0-9._-]+)>=([0-9][0-9A-Za-z.]*)"', text):
            floors[pkg] = ver
    return floors


def load_engine_token(home: Optional[str] = None) -> str:
    """Read the engine auth token: ``PRAISONAI_ENGINE_TOKEN`` env first, then ``<DATA_DIR>/engine.token``."""
    env_tok = (os.environ.get("PRAISONAI_ENGINE_TOKEN") or "").strip()
    if env_tok:
        return env_tok
    token_file = resolve_data_dir(home) / "engine.token"
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def load_engine_token_file(home: Optional[str] = None) -> str:
    """Read only the on-disk ``<DATA_DIR>/engine.token`` file (for stale-env diagnostics)."""
    token_file = resolve_data_dir(home) / "engine.token"
    try:
        return token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def scrub_text(text: str, *, extra_secrets: Tuple[str, ...] = ()) -> str:
    """Scrub secrets, Bearer tokens, private keys, and active engine tokens from CLI output."""
    if not text:
        return text
    out = str(text)
    for sec in extra_secrets:
        if sec and len(sec) >= 6:
            out = out.replace(sec, "[REDACTED]")
    for env_key in ("PRAISONAI_ENGINE_TOKEN", "PRAISONAI_COMPUTER_TOKEN", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        val = (os.environ.get(env_key) or "").strip()
        if val and len(val) >= 6:
            out = out.replace(val, "[REDACTED]")
    out = _SECRET_RE_LIST[0].sub("[REDACTED_PRIVATE_KEY]", out)
    out = _SECRET_RE_LIST[1].sub(r"\1 [REDACTED]", out)
    out = _SECRET_RE_LIST[2].sub("[REDACTED_SECRET]", out)
    out = _SECRET_RE_LIST[3].sub(r"\1[REDACTED]:[REDACTED]@", out)
    out = _SECRET_RE_LIST[4].sub(r"\1=[REDACTED]", out)
    return out


def scrub_data(obj: Any, *, extra_secrets: Tuple[str, ...] = ()) -> Any:
    """Recursively scrub sensitive keys and token patterns from structured payloads."""
    if isinstance(obj, str):
        return scrub_text(obj, extra_secrets=extra_secrets)
    if isinstance(obj, list):
        return [scrub_data(x, extra_secrets=extra_secrets) for x in obj]
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            if _SENSITIVE_KEY_RE.search(ks) and isinstance(v, str) and v and v != "••••••••":
                cleaned[ks] = "••••••••"
            else:
                cleaned[ks] = scrub_data(v, extra_secrets=extra_secrets)
        return cleaned
    return obj


# --- Lockfile & PID-reuse identity verification ----------------------------


def _fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


_WIN_KERNEL32: Any = None


def _win_kernel32() -> Any:
    """Return a private kernel32 WinDLL with explicit 64-bit HANDLE/arg types.

    Never mutates process-global ``ctypes.windll.kernel32``.
    """
    global _WIN_KERNEL32
    if _WIN_KERNEL32 is not None:
        return _WIN_KERNEL32
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    k32.GetProcessTimes.restype = wintypes.BOOL
    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    _WIN_KERNEL32 = k32
    return k32


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            SYNCHRONIZE = 0x00100000
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            k32 = _win_kernel32()
            h = k32.OpenProcess(
                SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid)
            )
            if not h:
                return False
            try:
                exit_code = wintypes.DWORD()
                ok = k32.GetExitCodeProcess(h, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
            finally:
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def process_start_time(pid: int, *, c_locale: bool = False) -> int:
    """Return process start-time token matching ``server._start_time(pid)`` (0 if unavailable)."""
    if pid <= 0:
        return 0
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            k32 = _win_kernel32()
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return 0
            try:
                creation = wintypes.FILETIME()
                exit_t = wintypes.FILETIME()
                kernel = wintypes.FILETIME()
                user = wintypes.FILETIME()
                ok = k32.GetProcessTimes(
                    h,
                    ctypes.byref(creation),
                    ctypes.byref(exit_t),
                    ctypes.byref(kernel),
                    ctypes.byref(user),
                )
                stamp = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
                if not ok or stamp == 0:
                    return 0
                return _fnv1a_64(f"{pid}:{stamp}".encode("utf-8"))
            finally:
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            return 0
    env = None
    if c_locale:
        env = dict(os.environ)
        env["LC_ALL"] = "C"
        env["LANG"] = "C"
    try:
        out = subprocess.check_output(
            ["ps", "-o", "lstart=", "-p", str(int(pid))],
            env=env,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
    except Exception:  # noqa: BLE001
        return 0
    s = out.decode("utf-8", errors="replace").strip()
    if not s:
        return 0
    return _fnv1a_64(s.encode("utf-8"))


def _matching_start_time(
    pid: int,
    recorded_st: int,
    start_time_fn: Callable[[int], int],
) -> Tuple[bool, int]:
    """Compare recorded lockfile start_time against live process (tolerating GUI C vs shell locale)."""
    if recorded_st <= 0:
        return False, 0
    observed = start_time_fn(pid)
    if observed > 0 and observed == recorded_st:
        return True, observed
    # macOS GUI apps launch under C locale ("Thu Dec 17 ...") while interactive shells
    # may use a regional locale ("Thu 17 Dec ..."). Check C locale too when using default probe.
    if start_time_fn is process_start_time and os.name != "nt":
        c_obs = process_start_time(pid, c_locale=True)
        if c_obs > 0 and c_obs == recorded_st:
            return True, c_obs
        if observed == 0:
            observed = c_obs
    return False, observed


def stop_pid(pid: int, *, timeout: float = 5.0) -> bool:
    """Terminate a verified engine PID and wait up to ``timeout`` seconds for exit."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            PROCESS_TERMINATE = 0x0001
            k32 = _win_kernel32()
            h = k32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
            if not h:
                return not pid_alive(pid)
            try:
                k32.TerminateProcess(h, 0)
            finally:
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            return False
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return True
        except OSError:
            return False
    deadline = time.monotonic() + max(0.1, timeout)
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.05)
    return not pid_alive(pid)


@dataclass
class LockInspection:
    """Structured result of inspecting ``<DATA_DIR>/engine.lock``."""

    state: str  # "absent" | "corrupt" | "incompatible" | "stale" | "pid_reused" | "live"
    fields: Dict[str, str] = field(default_factory=dict)
    pid: Optional[int] = None
    port: Optional[int] = None
    start_time: int = 0
    format_version: Optional[int] = None
    reason: str = ""


def inspect_lockfile(
    home: Optional[str] = None,
    *,
    alive_fn: Callable[[int], bool] = pid_alive,
    start_time_fn: Callable[[int], int] = process_start_time,
) -> LockInspection:
    """Parse ``engine.lock`` without collapsing corrupt/incompatible states into absent."""
    lock_path = resolve_data_dir(home) / "engine.lock"
    if not lock_path.exists():
        return LockInspection(state="absent", reason="engine.lock not found")
    try:
        raw = lock_path.read_text(encoding="utf-8")
    except OSError as exc:
        return LockInspection(state="corrupt", reason=f"unreadable engine.lock: {exc}")

    fields: Dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=" not in line:
            return LockInspection(state="corrupt", reason="malformed line in engine.lock")
        k, _, v = line.partition("=")
        k = k.strip()
        if not k:
            return LockInspection(state="corrupt", reason="empty key in engine.lock")
        fields[k] = v.strip()

    if not fields:
        return LockInspection(state="corrupt", reason="empty engine.lock")

    try:
        fmt = int(fields["format_version"]) if "format_version" in fields else None
    except ValueError:
        return LockInspection(state="corrupt", fields=fields, reason="non-numeric format_version")

    if fmt != LOCK_FORMAT_VERSION:
        return LockInspection(
            state="incompatible",
            fields=fields,
            format_version=fmt,
            reason=f"unsupported lockfile format_version={fmt!r} (expected {LOCK_FORMAT_VERSION})",
        )

    try:
        pid = int(fields["pid"])
        port = int(fields["port"])
        recorded_st = int(fields.get("start_time", "0"))
    except (KeyError, ValueError):
        return LockInspection(
            state="corrupt",
            fields=fields,
            format_version=fmt,
            reason="missing or non-numeric pid/port/start_time in engine.lock",
        )

    if pid <= 0 or not (1 <= port <= 65535):
        return LockInspection(
            state="corrupt",
            fields=fields,
            format_version=fmt,
            reason="invalid pid or port range in engine.lock",
        )

    if not alive_fn(pid):
        return LockInspection(
            state="stale",
            fields=fields,
            pid=pid,
            port=port,
            start_time=recorded_st,
            format_version=fmt,
            reason=f"recorded pid {pid} is not running",
        )

    matched, observed_st = _matching_start_time(pid, recorded_st, start_time_fn)
    # Fail closed if start_time is 0 or mismatched so we never signal a recycled PID.
    if not matched:
        return LockInspection(
            state="pid_reused",
            fields=fields,
            pid=pid,
            port=port,
            start_time=recorded_st,
            format_version=fmt,
            reason=(
                f"pid {pid} start_time mismatch (lock={recorded_st}, live={observed_st}); "
                "refusing to assume identity"
            ),
        )

    return LockInspection(
        state="live",
        fields=fields,
        pid=pid,
        port=port,
        start_time=recorded_st,
        format_version=fmt,
    )


# --- Safe loopback HTTP/1.1 + SSE transport --------------------------------


class EngineClientError(RuntimeError):
    """Structured error carrying HTTP status, machine code, exit code, and recovery hint."""

    def __init__(
        self,
        message: str,
        *,
        exit_code: int = EXIT_ERROR,
        status: Optional[int] = None,
        code: str = "error",
        hint: str = "",
        payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.exit_code = exit_code
        self.status = status
        self.code = code
        self.hint = hint
        self.payload = payload

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": False,
            "code": self.code,
            "error": self.message,
        }
        if self.status is not None:
            out["status"] = self.status
        if self.hint:
            out["suggested_action"] = self.hint
        return out


def validate_api_path(path: str, *, allow_internal: bool = False) -> str:
    """Validate an engine route path against authority/CRLF/control-char injection."""
    if not isinstance(path, str) or not path:
        raise EngineClientError("API path must be non-empty and start with '/'.", exit_code=EXIT_USAGE, code="invalid_path")
    if not path.startswith("/") or path.startswith("//"):
        raise EngineClientError(
            f"API path must start with a single '/': {path!r}",
            exit_code=EXIT_USAGE,
            code="invalid_path",
        )
    if "#" in path:
        raise EngineClientError(
            "API path must not contain a URL fragment ('#').",
            exit_code=EXIT_USAGE,
            code="invalid_path",
        )
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or ch in (" ", "\t") for ch in path):
        raise EngineClientError(
            "API path must not contain whitespace or control characters.",
            exit_code=EXIT_USAGE,
            code="invalid_path",
        )
    raw_route = urllib.parse.unquote(urllib.parse.urlsplit(path).path)
    collapsed = re.sub(r"/+", "/", raw_route)
    canon_route = posixpath.normpath(collapsed).rstrip("/")
    if not allow_internal and canon_route in BLOCKED_API_ROUTES:
        raise EngineClientError(
            f"Route {canon_route!r} is restricted to the Desktop shell.",
            exit_code=EXIT_POLICY,
            code="internal_route_blocked",
            hint="Pass --allow-internal only if intentionally testing shell IPC handoff.",
        )
    return path


def iter_sse(line_iter: Iterator[bytes]) -> Iterator[Tuple[str, Dict[str, Any]]]:
    """Yield ``(event_name, json_payload)`` pairs from an SSE byte-line stream."""
    event = "message"
    for raw in line_iter:
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        if not line:
            event = "message"
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_str = line[5:].strip()
            if not data_str:
                continue
            try:
                parsed = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                yield event, parsed
            else:
                yield event, {"value": parsed}


def iter_ndjson(line_iter: Iterator[bytes]) -> Iterator[Dict[str, Any]]:
    """Yield parsed JSON objects from an ``application/x-ndjson`` byte-line stream."""
    for raw in line_iter:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            yield parsed
        else:
            yield {"value": parsed}


def exit_code_for_error(status: Optional[int], code: str = "") -> int:
    low = (code or "").strip().lower()
    if low in _POLICY_ERROR_CODES:
        return EXIT_POLICY
    if status == 401:
        return EXIT_AUTH
    if status == 403:
        return EXIT_POLICY if low in _POLICY_ERROR_CODES else EXIT_AUTH
    if status == 404:
        return EXIT_NOT_FOUND
    if status in (400, 422):
        return EXIT_USAGE
    if status == 408 or low == "timeout":
        return EXIT_TIMEOUT
    return EXIT_ERROR


class DesktopEngineClient:
    """Thin loopback HTTP/1.1 + SSE client pinned strictly to ``127.0.0.1``."""

    def __init__(
        self,
        *,
        port: int,
        token: Optional[str] = None,
        home: Optional[str] = None,
        timeout: float = 10.0,
    ) -> None:
        if not (1 <= int(port) <= 65535):
            raise EngineClientError(f"Invalid loopback port: {port}", exit_code=EXIT_USAGE, code="invalid_port")
        self.port = int(port)
        self.home = home
        self.token = token if token is not None else load_engine_token(home)
        self.timeout = float(timeout)

    def _headers(self, extra: Optional[Mapping[str, str]] = None, *, include_auth: bool = True) -> Dict[str, str]:
        hdrs: Dict[str, str] = {
            "Host": f"127.0.0.1:{self.port}",
            "Connection": "close",
        }
        if include_auth and self.token:
            hdrs["Authorization"] = f"Bearer {self.token}"
        if extra:
            for k, v in extra.items():
                # Never allow callers to fabricate a forbidden Origin or override/duplicate Host.
                if k.strip().lower() in ("origin", "host"):
                    continue
                hdrs[k] = v
        return hdrs

    def _auth_hint(self) -> str:
        env_tok = (os.environ.get("PRAISONAI_ENGINE_TOKEN") or "").strip()
        file_tok = load_engine_token_file(self.home)
        if env_tok and file_tok and env_tok != file_tok:
            return (
                "PRAISONAI_ENGINE_TOKEN in your environment differs from engine.token. "
                "Unset PRAISONAI_ENGINE_TOKEN or restart the desktop app."
            )
        if not self.token:
            return "engine.token was not found. Start PraisonAI Desktop or set PRAISONAI_ENGINE_TOKEN."
        return "Verify engine.token matches the running PraisonAI Desktop engine."

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        body: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout: Optional[float] = None,
        include_auth: bool = True,
        allow_internal: bool = False,
    ) -> Tuple[int, Dict[str, str], bytes]:
        clean_path = validate_api_path(path, allow_internal=allow_internal)
        m = method.upper().strip()
        hdrs = self._headers(headers, include_auth=include_auth)
        if body is not None:
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(body))
        elif m in ("POST", "PUT", "PATCH"):
            hdrs["Content-Length"] = "0"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout or self.timeout)
        try:
            conn.request(m, clean_path, body=body, headers=hdrs)
            resp = conn.getresponse()
            raw_bytes = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw_bytes
        except TimeoutError as exc:
            raise EngineClientError(
                f"Timed out talking to desktop engine on 127.0.0.1:{self.port}.",
                exit_code=EXIT_TIMEOUT,
                code="timeout",
            ) from exc
        except OSError as exc:
            raise EngineClientError(
                scrub_text(
                    f"Could not connect to desktop engine on 127.0.0.1:{self.port}: {exc}",
                    extra_secrets=(self.token,),
                ),
                exit_code=EXIT_NOT_FOUND,
                code="engine_unreachable",
                hint="Start PraisonAI Desktop or run `praisonai-desktop engine start`.",
            ) from exc
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Any] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout: Optional[float] = None,
        include_auth: bool = True,
        allow_internal: bool = False,
    ) -> Tuple[int, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        status, _hdrs, raw = self.request_raw(
            method,
            path,
            body=body,
            headers=headers,
            timeout=timeout,
            include_auth=include_auth,
            allow_internal=allow_internal,
        )
        if not raw:
            data: Any = {}
        else:
            try:
                data = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                data = {"raw": raw.decode("utf-8", errors="replace")}
        if status >= 400:
            code = str(data.get("code") or "") if isinstance(data, dict) else ""
            err_msg = (
                str(data.get("error") or data.get("message") or f"HTTP {status}")
                if isinstance(data, dict)
                else f"HTTP {status}"
            )
            hint = self._auth_hint() if status == 401 else ""
            raise EngineClientError(
                scrub_text(err_msg, extra_secrets=(self.token,)),
                exit_code=exit_code_for_error(status, code),
                status=status,
                code=code or f"http_{status}",
                hint=hint,
                payload=data if isinstance(data, dict) else None,
            )
        return status, data

    def probe_health(self, *, verify_auth: bool = False) -> Dict[str, Any]:
        """Check ``GET /health`` protocol version and optionally verify Bearer auth."""
        _st, health = self.request_json("GET", "/health", timeout=3.0, include_auth=False)
        if not isinstance(health, dict) or health.get("ok") is not True:
            raise EngineClientError(
                "Engine health check failed.",
                exit_code=EXIT_NOT_FOUND,
                code="unhealthy_engine",
            )
        if health.get("version") != PROTOCOL_VERSION:
            raise EngineClientError(
                f"Engine protocol version mismatch: got {health.get('version')!r}, expected {PROTOCOL_VERSION}.",
                exit_code=EXIT_ERROR,
                code="protocol_mismatch",
            )
        if verify_auth:
            self.request_json("GET", "/computer/status", timeout=3.0, include_auth=True)
        return health

    def stream_interruptible(
        self,
        method: str,
        path: str,
        *,
        payload: Optional[Any] = None,
        headers: Optional[Mapping[str, str]] = None,
        timeout: Optional[float] = None,
        on_sse: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_ndjson: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_json: Optional[Callable[[int, Any], None]] = None,
        on_binary: Optional[Callable[[int, Dict[str, str], bytes], None]] = None,
        on_interrupt: Optional[Callable[[], None]] = None,
        allow_internal: bool = False,
    ) -> int:
        """Stream SSE/NDJSON (or handle JSON/binary) with Windows-safe ``SIGINT`` responsiveness.

        Reads the socket inside a daemon thread while the main thread waits in 200ms slices
        so ``KeyboardInterrupt`` fires immediately on Windows Winsock as well as POSIX.
        """
        clean_path = validate_api_path(path, allow_internal=allow_internal)
        m = method.upper().strip()
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        hdrs = self._headers(headers, include_auth=True)
        if body is not None:
            hdrs.setdefault("Content-Type", "application/json")
            hdrs["Content-Length"] = str(len(body))
        elif m in ("POST", "PUT", "PATCH"):
            hdrs["Content-Length"] = "0"

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout or self.timeout)
        done = threading.Event()
        err_holder: list[BaseException] = []
        aborted = threading.Event()

        def _worker() -> None:
            try:
                conn.request(m, clean_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
                ctype = resp_hdrs.get("content-type", "").lower()

                if resp.status >= 400:
                    raw = resp.read()
                    try:
                        data = json.loads(raw.decode("utf-8", errors="replace") or "{}")
                    except ValueError:
                        data = {"error": raw.decode("utf-8", errors="replace")}
                    code = str(data.get("code") or "") if isinstance(data, dict) else ""
                    msg = (
                        str(data.get("error") or data.get("message") or f"HTTP {resp.status}")
                        if isinstance(data, dict)
                        else f"HTTP {resp.status}"
                    )
                    hint = self._auth_hint() if resp.status == 401 else ""
                    err_holder.append(
                        EngineClientError(
                            scrub_text(msg, extra_secrets=(self.token,)),
                            exit_code=exit_code_for_error(resp.status, code),
                            status=resp.status,
                            code=code or f"http_{resp.status}",
                            hint=hint,
                            payload=data if isinstance(data, dict) else None,
                        )
                    )
                    return

                if "text/event-stream" in ctype:
                    def _lines() -> Iterator[bytes]:
                        while not aborted.is_set():
                            line = resp.readline()
                            if not line:
                                break
                            yield line

                    for ev, data in iter_sse(_lines()):
                        if aborted.is_set():
                            break
                        if on_sse is not None:
                            on_sse(ev, data)
                elif "application/x-ndjson" in ctype:
                    def _lines() -> Iterator[bytes]:
                        while not aborted.is_set():
                            line = resp.readline()
                            if not line:
                                break
                            yield line

                    for item in iter_ndjson(_lines()):
                        if aborted.is_set():
                            break
                        if on_ndjson is not None:
                            on_ndjson(item)
                elif "application/json" in ctype:
                    raw = resp.read()
                    parsed = json.loads(raw.decode("utf-8", errors="replace") or "{}")
                    if on_json is not None:
                        on_json(resp.status, parsed)
                else:
                    raw = resp.read()
                    if on_binary is not None:
                        on_binary(resp.status, resp_hdrs, raw)
            except BaseException as exc:  # noqa: BLE001
                if not aborted.is_set():
                    err_holder.append(exc)
            finally:
                done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            while not done.wait(timeout=0.2):
                pass
        except KeyboardInterrupt:
            aborted.set()
            if on_interrupt is not None:
                try:
                    on_interrupt()
                except Exception:  # noqa: BLE001
                    pass
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
            t.join(timeout=0.5)
            return EXIT_SIGINT
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass

        if err_holder:
            exc = err_holder[0]
            if isinstance(exc, EngineClientError):
                raise exc
            if isinstance(exc, TimeoutError):
                raise EngineClientError(
                    f"Timed out streaming from 127.0.0.1:{self.port}{clean_path}.",
                    exit_code=EXIT_TIMEOUT,
                    code="timeout",
                ) from exc
            raise EngineClientError(
                scrub_text(str(exc), extra_secrets=(self.token,)),
                exit_code=EXIT_ERROR,
                code="stream_error",
            ) from exc
        return EXIT_OK


def discover_client(
    *,
    home: Optional[str] = None,
    port: Optional[int] = None,
    timeout: float = 10.0,
    verify_auth: bool = False,
) -> Tuple[DesktopEngineClient, Dict[str, Any]]:
    """Discover a live Desktop engine and return ``(DesktopEngineClient, health_dict)``."""
    token = load_engine_token(home)
    if port is not None:
        client = DesktopEngineClient(port=port, token=token, home=home, timeout=timeout)
        health = client.probe_health(verify_auth=verify_auth)
        return client, health

    lock = inspect_lockfile(home)
    if lock.state == "absent":
        raise EngineClientError(
            "No running PraisonAI Desktop engine found (engine.lock absent).",
            exit_code=EXIT_NOT_FOUND,
            code="engine_not_running",
            hint="Open PraisonAI Desktop or run `praisonai-desktop engine start`.",
        )
    if lock.state in ("corrupt", "incompatible"):
        raise EngineClientError(
            f"Desktop lockfile is {lock.state}: {lock.reason}",
            exit_code=EXIT_ERROR,
            code=f"lockfile_{lock.state}",
            hint="Restart PraisonAI Desktop or remove the stale engine.lock.",
        )
    if lock.state in ("stale", "pid_reused"):
        raise EngineClientError(
            f"Desktop engine is not running ({lock.state}: {lock.reason}).",
            exit_code=EXIT_NOT_FOUND,
            code=f"engine_{lock.state}",
            hint="Open PraisonAI Desktop or run `praisonai-desktop engine start`.",
        )

    assert lock.port is not None
    client = DesktopEngineClient(port=lock.port, token=token, home=home, timeout=timeout)
    health = client.probe_health(verify_auth=verify_auth)
    return client, health
