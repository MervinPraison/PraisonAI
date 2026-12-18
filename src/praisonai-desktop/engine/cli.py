"""PraisonAI Desktop CLI — thin stdlib loopback driver for the live Desktop engine.

Bundled automatically inside ``PraisonAI.app`` (``Resources/engine/cli.py``),
Linux packages (``/usr/lib/PraisonAI/engine/cli.py``), and Windows installs
(``%LOCALAPPDATA%\\PraisonAI\\engine\\cli.py``).

Every command talks to the running Desktop engine over ``127.0.0.1`` using
``engine/client.py`` (``http.client.HTTPConnection``, Bearer token from
``engine.token``, no ``Origin`` header, ``Connection: close``), with semantic
exit codes, TTY-aware ``--json`` output, Windows-safe ``Ctrl+C`` remote
cancellation, and client-side secret scrubbing.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import os
import pathlib
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ENGINE_DIR = pathlib.Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

import client as _client  # noqa: E402
import server  # noqa: E402

_ORIG_URLOPEN = urllib.request.urlopen


# --- Hook delegation helpers (preserves test_cli.py & test_security_hardening.py monkeypatches) ---


def _hook(hooks: Optional[Mapping[str, Any]], name: str, default: Any) -> Any:
    if hooks is not None and name in hooks:
        return hooks[name]
    return default


def _emit_json(data: Any, *, stream: Any = None, scrub_secrets: Tuple[str, ...] = ()) -> None:
    target = sys.stdout if stream is None else stream
    cleaned = _client.scrub_data(data, extra_secrets=scrub_secrets)
    print(json.dumps(cleaned, indent=2, ensure_ascii=False), file=target, flush=True)


def _emit_ndjson(data: Any, *, stream: Any = None, scrub_secrets: Tuple[str, ...] = ()) -> None:
    target = sys.stdout if stream is None else stream
    cleaned = _client.scrub_data(data, extra_secrets=scrub_secrets)
    print(json.dumps(cleaned, ensure_ascii=False), file=target, flush=True)


def _emit_error(
    exc: _client.EngineClientError,
    *,
    as_json: bool = False,
    extra_secrets: Tuple[str, ...] = (),
) -> int:
    if as_json:
        _emit_json(exc.to_dict(), stream=sys.stderr, scrub_secrets=extra_secrets)
    else:
        msg = _client.scrub_text(exc.message, extra_secrets=extra_secrets)
        print(f"error: {msg}", file=sys.stderr)
        if exc.hint:
            print(f"hint: {exc.hint}", file=sys.stderr)
    return exc.exit_code


def _wants_json(args: Any) -> bool:
    if getattr(args, "json", False):
        return True
    fmt = getattr(args, "format", None)
    if fmt == "json":
        return True
    if fmt == "auto":
        try:
            return not sys.stdout.isatty()
        except Exception:  # noqa: BLE001
            return False
    return False


def _read_data_arg(raw: Optional[str]) -> Optional[Any]:
    if raw is None:
        return None
    if raw == "-":
        text = sys.stdin.read()
    elif raw.startswith("@") and len(raw) > 1:
        p = pathlib.Path(raw[1:]).expanduser()
        try:
            text = p.read_text(encoding="utf-8")
        except OSError as exc:
            raise _client.EngineClientError(
                f"Could not read payload file {p}: {exc}",
                exit_code=_client.EXIT_USAGE,
                code="payload_file_unreadable",
            ) from exc
    else:
        text = raw
    if not text.strip():
        return {}
    try:
        return json.loads(text)
    except ValueError as exc:
        raise _client.EngineClientError(
            f"Invalid JSON payload: {exc}",
            exit_code=_client.EXIT_USAGE,
            code="invalid_json",
        ) from exc


def _parse_cli_value(raw: str) -> Any:
    s = raw.strip()
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if s.lower() == "null":
        return None
    if re.fullmatch(r"-?\d+", s):
        try:
            return int(s)
        except ValueError:
            pass
    if re.fullmatch(r"-?\d+\.\d+", s):
        try:
            return float(s)
        except ValueError:
            pass
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
        try:
            return json.loads(s)
        except ValueError:
            pass
    return raw


def _installed_version_for_python(py_exe: pathlib.Path, pkg: str) -> Optional[str]:
    if not py_exe.is_file():
        return None
    code = (
        "import importlib.metadata as m, sys\n"
        "try:\n"
        "    print(m.version(sys.argv[1]))\n"
        "except Exception:\n"
        "    pass\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env["PYTHONUTF8"] = "1"
    try:
        out = subprocess.check_output(
            [str(py_exe), "-c", code, pkg],
            env=env,
            stderr=subprocess.DEVNULL,
            timeout=5.0,
            text=True,
            encoding="utf-8",
            errors="replace",
        ).strip()
        return out or None
    except Exception:  # noqa: BLE001
        return None


def _read_desktop_version() -> str:
    env_ver = (os.environ.get("PRAISONAI_DESKTOP_VERSION") or "").strip()
    if env_ver and env_ver != "unknown":
        return env_ver
    ver_file = ENGINE_DIR / "desktop_version.txt"
    if ver_file.is_file():
        try:
            v = ver_file.read_text(encoding="utf-8").strip()
            if v:
                return v
        except OSError:
            pass
    tauri_conf = ENGINE_DIR.parent / "src-tauri" / "tauri.conf.json"
    if tauri_conf.is_file():
        try:
            data = json.loads(tauri_conf.read_text(encoding="utf-8"))
            v = str(data.get("version") or "").strip()
            if v:
                return v
        except (OSError, ValueError):
            pass
    return "0.1.0"


# --- Backward-compatible primitives ----------------------------------------


def _required_floor() -> Optional[str]:
    """The minimum ``praisonaiagents`` version required by the desktop app."""
    floors = _client.load_required_floors()
    return floors.get("praisonaiagents")


def _lockfile_fields(home: Optional[str] = None) -> Optional[Dict[str, str]]:
    """Read key=value fields from ``engine.lock``, or ``None`` when absent/empty."""
    lock = _client.resolve_data_dir(home) / "engine.lock"
    try:
        text = lock.read_text(encoding="utf-8")
    except OSError:
        return None
    out: Dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out or None


def _load_engine_token(home: Optional[str] = None) -> str:
    return _client.load_engine_token(home)


def _auth_headers(home: Optional[str] = None, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = dict(extra or {})
    tok = _load_engine_token(home)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return headers


def _http_json(
    url: str,
    timeout: float = 4.0,
    home: Optional[str] = None,
    *,
    hooks: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    urllib_mod = _hook(hooks, "urllib", urllib)
    urlopen_fn = urllib_mod.request.urlopen
    auth_fn = _hook(hooks, "_auth_headers", _auth_headers)
    # Honor monkeypatched urlopen in unit tests; use pinned http.client in production.
    if urlopen_fn is not _ORIG_URLOPEN:
        try:
            req = urllib_mod.request.Request(url, headers=auth_fn(home))
            with urlopen_fn(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, ValueError):
            return None

    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in ("127.0.0.1", "localhost") or not parsed.port:
        return None
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    load_tok_fn = _hook(hooks, "_load_engine_token", _load_engine_token)
    c = _client.DesktopEngineClient(
        port=parsed.port,
        token=load_tok_fn(home),
        home=home,
        timeout=timeout,
    )
    try:
        _st, data = c.request_json("GET", path, timeout=timeout, include_auth=(path != "/health"))
        return data if isinstance(data, dict) else None
    except _client.EngineClientError:
        return None


def _live_port(
    home: Optional[str] = None,
    *,
    hooks: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Return the port of a healthy engine with matching protocol version, or ``None``."""
    lock_fn = _hook(hooks, "_lockfile_fields", _lockfile_fields)
    http_fn = _hook(hooks, "_http_json", _http_json)
    srv = _hook(hooks, "server", server)
    fields = lock_fn(home)
    if not fields or "port" not in fields:
        return None
    port = fields["port"]
    health = (
        http_fn(f"http://127.0.0.1:{port}/health")
        if home is None
        else http_fn(f"http://127.0.0.1:{port}/health", home=home)
    )
    if not health or not health.get("ok"):
        return None
    if health.get("version") != srv.PROTOCOL_VERSION:
        return None
    return port


def _iter_sse(resp: Iterable[bytes]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    return _client.iter_sse(iter(resp))


def _answer_approval(
    port: str,
    payload: Mapping[str, Any],
    choice: str,
    home: Optional[str] = None,
    *,
    hooks: Optional[Mapping[str, Any]] = None,
) -> None:
    aid = payload.get("approval_id")
    if not aid:
        return
    urllib_mod = _hook(hooks, "urllib", urllib)
    urlopen_fn = urllib_mod.request.urlopen
    auth_fn = _hook(hooks, "_auth_headers", _auth_headers)
    quoted_aid = urllib.parse.quote(str(aid), safe="")
    if urlopen_fn is not _ORIG_URLOPEN:
        body = json.dumps({"choice": choice}).encode("utf-8")
        req = urllib_mod.request.Request(
            f"http://127.0.0.1:{port}/approve/{quoted_aid}",
            data=body,
            headers=auth_fn(home, {"Content-Type": "application/json"}),
            method="POST",
        )
        try:
            with urlopen_fn(req, timeout=10):
                pass
        except (OSError, urllib.error.URLError):
            pass
        return

    load_tok_fn = _hook(hooks, "_load_engine_token", _load_engine_token)
    try:
        c = _client.DesktopEngineClient(port=int(port), token=load_tok_fn(home), home=home, timeout=10.0)
        c.request_json("POST", f"/approve/{quoted_aid}", payload={"choice": choice}, timeout=10.0)
    except (_client.EngineClientError, ValueError):
        pass


def _is_default_hook(fn: Any, canonical: Any) -> bool:
    return fn is canonical or getattr(fn, "_is_default_cli_wrapper", False) is True


def _get_client(
    args: Any,
    *,
    verify_auth: bool = False,
    hooks: Optional[Mapping[str, Any]] = None,
) -> Tuple[_client.DesktopEngineClient, Dict[str, Any]]:
    home = getattr(args, "home", None)
    explicit_port = getattr(args, "port", None)
    timeout = float(getattr(args, "timeout", None) or 15.0)
    load_tok_fn = _hook(hooks, "_load_engine_token", _load_engine_token)
    token = load_tok_fn(home)

    if explicit_port is not None:
        c = _client.DesktopEngineClient(port=int(explicit_port), token=token, home=home, timeout=timeout)
        health = c.probe_health(verify_auth=verify_auth)
        return c, health

    live_port_fn = _hook(hooks, "_live_port", _live_port)
    # If caller monkeypatched _live_port (unit tests), honor it.
    if not _is_default_hook(live_port_fn, _live_port):
        p = live_port_fn(home)
        if not p:
            raise _client.EngineClientError(
                "No running PraisonAI Desktop engine found.",
                exit_code=_client.EXIT_NOT_FOUND,
                code="engine_not_running",
                hint="Open PraisonAI Desktop or run `praisonai-desktop engine start`.",
            )
        c = _client.DesktopEngineClient(port=int(p), token=token, home=home, timeout=timeout)
        return c, {"ok": True, "version": _client.PROTOCOL_VERSION}

    return _client.discover_client(home=home, port=None, timeout=timeout, verify_auth=verify_auth)


# --- Engine commands -------------------------------------------------------


def cmd_engine_start(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    home = getattr(args, "home", None)
    data_dir = _client.resolve_data_dir(home)

    # Refuse to clobber an already-running engine for this data directory.
    lock = _client.inspect_lockfile(home)
    if lock.state == "live" and lock.port is not None:
        try:
            c = _client.DesktopEngineClient(
                port=lock.port, token=_client.load_engine_token(home), home=home, timeout=2.0
            )
            c.probe_health(verify_auth=False)
            return _emit_error(
                _client.EngineClientError(
                    f"Desktop engine is already running on port {lock.port} (pid {lock.pid}).",
                    exit_code=_client.EXIT_ERROR,
                    code="engine_already_running",
                    hint="Use `praisonai-desktop engine health` or `engine stop` first.",
                ),
                as_json=as_json,
            )
        except _client.EngineClientError:
            pass

    env = os.environ.copy()
    if home:
        env["PRAISONAI_DESKTOP_HOME"] = str(data_dir)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    # Mint a 256-bit Bearer token if none is configured so loopback HTTP is authenticated.
    if not (env.get("PRAISONAI_ENGINE_TOKEN") or "").strip():
        env["PRAISONAI_ENGINE_TOKEN"] = secrets.token_hex(32)

    py_override = getattr(args, "python", None)
    if py_override:
        py_exe = str(pathlib.Path(py_override).expanduser())
    else:
        venv_py = _client.venv_python_path(data_dir)
        py_exe = str(venv_py) if venv_py.is_file() else sys.executable

    server_py = ENGINE_DIR / "server.py"
    detach = bool(getattr(args, "detach", False))
    env_tok = env["PRAISONAI_ENGINE_TOKEN"]

    if detach:
        env.pop("PRAISONAI_EXIT_WITH_PARENT", None)
        env.pop("EXIT_WITH_PARENT", None)
        data_dir.mkdir(parents=True, exist_ok=True)
        start_log_path = data_dir / "engine-start.log"
        try:
            if os.name != "nt":
                fd = os.open(str(start_log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                os.chmod(start_log_path, 0o600)
                log_fh = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
            else:
                log_fh = start_log_path.open("w", encoding="utf-8", errors="replace")
        except OSError as exc:
            return _emit_error(
                _client.EngineClientError(
                    f"Could not open engine startup log {start_log_path}: {exc}",
                    exit_code=_client.EXIT_ERROR,
                    code="engine_start_log_error",
                ),
                as_json=as_json,
                extra_secrets=(env_tok,),
            )

        popen_kwargs: Dict[str, Any] = {
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": log_fh,
            "stderr": subprocess.STDOUT,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        try:
            proc = subprocess.Popen([py_exe, str(server_py)], **popen_kwargs)
        except OSError as exc:
            log_fh.close()
            return _emit_error(
                _client.EngineClientError(
                    f"Failed to launch desktop engine with {py_exe!r}: {exc}",
                    exit_code=_client.EXIT_ERROR,
                    code="engine_launch_failed",
                ),
                as_json=as_json,
                extra_secrets=(env_tok,),
            )
        finally:
            try:
                log_fh.close()
            except OSError:
                pass

        wait_timeout = float(getattr(args, "timeout", None) or 15.0)
        deadline = time.monotonic() + max(0.5, wait_timeout)
        port_found: Optional[int] = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            insp = _client.inspect_lockfile(home)
            if insp.state == "live" and insp.pid == proc.pid and insp.port is not None:
                try:
                    c_probe = _client.DesktopEngineClient(
                        port=insp.port, token=env_tok, home=home, timeout=1.0
                    )
                    c_probe.probe_health(verify_auth=False)
                    port_found = insp.port
                    break
                except _client.EngineClientError:
                    pass
            time.sleep(0.05)

        if port_found is not None:
            if as_json:
                _emit_json(
                    {
                        "ok": True,
                        "port": port_found,
                        "pid": proc.pid,
                        "detached": True,
                        "log": str(start_log_path),
                    },
                    scrub_secrets=(env_tok,),
                )
            else:
                print(f"PRAISONAI_PORT={port_found}", flush=True)
            return _client.EXIT_OK

        snippet = ""
        try:
            raw_log = start_log_path.read_text(encoding="utf-8", errors="replace").strip()
            if raw_log:
                tail_lines = raw_log.splitlines()[-8:]
                snippet = " | ".join(tail_lines)
        except OSError:
            snippet = ""

        if proc.poll() is not None:
            detail = f": {snippet}" if snippet else ""
            return _emit_error(
                _client.EngineClientError(
                    f"Desktop engine exited early (exit code {proc.returncode}){detail}",
                    exit_code=_client.EXIT_ERROR,
                    code="engine_start_failed",
                    hint=f"Inspect {start_log_path} for full startup output.",
                ),
                as_json=as_json,
                extra_secrets=(env_tok,),
            )

        return _emit_error(
            _client.EngineClientError(
                f"Timed out waiting for desktop engine to start (pid {proc.pid}).",
                exit_code=_client.EXIT_TIMEOUT,
                code="engine_start_timeout",
                hint=f"Inspect {start_log_path} for startup progress.",
            ),
            as_json=as_json,
            extra_secrets=(env_tok,),
        )

    popen_kwargs = {
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": None if not as_json else subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    try:
        proc = subprocess.Popen([py_exe, str(server_py)], **popen_kwargs)
    except OSError as exc:
        return _emit_error(
            _client.EngineClientError(
                f"Failed to launch desktop engine with {py_exe!r}: {exc}",
                exit_code=_client.EXIT_ERROR,
                code="engine_launch_failed",
            ),
            as_json=as_json,
            extra_secrets=(env_tok,),
        )
    port_found = None
    assert proc.stdout is not None
    stderr_tail: collections.deque = collections.deque(maxlen=40)
    stderr_thread: Optional[threading.Thread] = None
    if as_json and proc.stderr is not None:
        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for raw_err in proc.stderr:
                    cleaned = _client.scrub_text(raw_err.rstrip("\r\n"), extra_secrets=(env_tok,))
                    if cleaned:
                        stderr_tail.append(cleaned[:512])
            except Exception:  # noqa: BLE001
                pass
            finally:
                try:
                    proc.stderr.close()
                except Exception:  # noqa: BLE001
                    pass

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

    try:
        try:
            for line in proc.stdout:
                if line.startswith("PRAISONAI_PORT="):
                    raw_port = line.strip().split("=", 1)[-1]
                    try:
                        port_found = int(raw_port)
                    except ValueError:
                        port_found = None
                    if as_json:
                        _emit_ndjson({"event": "ready", "port": port_found, "pid": proc.pid})
                    else:
                        print(line, end="", flush=True)
                elif not as_json:
                    print(_client.scrub_text(line, extra_secrets=(env_tok,)), end="", flush=True)
        finally:
            try:
                proc.stdout.close()
            except Exception:  # noqa: BLE001
                pass
        rc = proc.wait()
        if stderr_thread is not None:
            stderr_thread.join(timeout=2.0)
        if as_json and rc != 0:
            tail_list = list(stderr_tail)
            detail = f": {' | '.join(tail_list[-8:])}" if tail_list else ""
            _emit_json(
                {
                    "ok": False,
                    "code": "engine_start_failed",
                    "error": f"Desktop engine exited with code {rc}{detail}",
                    "exit_code": rc,
                    "stderr_tail": tail_list,
                },
                stream=sys.stderr,
                scrub_secrets=(env_tok,),
            )
        return rc
    except KeyboardInterrupt:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        if stderr_thread is not None:
            stderr_thread.join(timeout=0.5)
        return _client.EXIT_SIGINT


def cmd_engine_health(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    home = getattr(args, "home", None)
    explicit_port = getattr(args, "port", None)
    live_port_fn = _hook(hooks, "_live_port", _live_port)
    http_fn = _hook(hooks, "_http_json", _http_json)
    lock_fn = _hook(hooks, "_lockfile_fields", _lockfile_fields)
    srv = _hook(hooks, "server", server)

    fields: Dict[str, str] = {}
    health: Dict[str, Any] = {}
    port: Optional[str] = None

    if explicit_port is not None:
        port_int = int(explicit_port)
        port = str(port_int)
        # Never mix an unrelated lockfile PID with an explicit --port target.
        fields = {}
        if _is_default_hook(http_fn, _http_json):
            try:
                c_probe = _client.DesktopEngineClient(
                    port=port_int, token=_client.load_engine_token(home), home=home, timeout=3.0
                )
                health = c_probe.probe_health(verify_auth=False)
            except _client.EngineClientError as exc:
                return _emit_error(exc, as_json=as_json)
        else:
            raw_health = (
                http_fn(f"http://127.0.0.1:{port}/health")
                if home is None
                else http_fn(f"http://127.0.0.1:{port}/health", home=home)
            )
            if not isinstance(raw_health, dict) or raw_health.get("ok") is not True:
                return _emit_error(
                    _client.EngineClientError(
                        f"No healthy desktop engine found on 127.0.0.1:{port}.",
                        exit_code=_client.EXIT_NOT_FOUND,
                        code="unhealthy_engine",
                    ),
                    as_json=as_json,
                )
            if raw_health.get("version") != srv.PROTOCOL_VERSION:
                return _emit_error(
                    _client.EngineClientError(
                        f"Engine protocol version mismatch: got {raw_health.get('version')!r}, expected {srv.PROTOCOL_VERSION}.",
                        exit_code=_client.EXIT_ERROR,
                        code="protocol_mismatch",
                    ),
                    as_json=as_json,
                )
            health = raw_health
    elif not _is_default_hook(live_port_fn, _live_port):
        port = live_port_fn(home)
        if not port:
            return _emit_error(
                _client.EngineClientError(
                    "No live desktop engine found.",
                    exit_code=_client.EXIT_NOT_FOUND,
                    code="engine_not_running",
                ),
                as_json=as_json,
            )
        health = (
            http_fn(f"http://127.0.0.1:{port}/health")
            if home is None
            else http_fn(f"http://127.0.0.1:{port}/health", home=home)
        ) or {}
        if not isinstance(health, dict) or health.get("ok") is not True:
            return _emit_error(
                _client.EngineClientError(
                    f"No healthy desktop engine found on 127.0.0.1:{port}.",
                    exit_code=_client.EXIT_NOT_FOUND,
                    code="unhealthy_engine",
                ),
                as_json=as_json,
            )
        fields = lock_fn(home) or {}
    else:
        lock = _client.inspect_lockfile(home)
        if lock.state == "absent":
            return _emit_error(
                _client.EngineClientError(
                    "No running PraisonAI Desktop engine found (engine.lock absent).",
                    exit_code=_client.EXIT_NOT_FOUND,
                    code="engine_not_running",
                    hint="Open PraisonAI Desktop or run `praisonai-desktop engine start`.",
                ),
                as_json=as_json,
            )
        if lock.state in ("corrupt", "incompatible"):
            return _emit_error(
                _client.EngineClientError(
                    f"Desktop lockfile is {lock.state}: {lock.reason}",
                    exit_code=_client.EXIT_ERROR,
                    code=f"lockfile_{lock.state}",
                    hint="Restart PraisonAI Desktop or remove the stale engine.lock.",
                ),
                as_json=as_json,
            )
        if lock.state in ("stale", "pid_reused"):
            return _emit_error(
                _client.EngineClientError(
                    f"Desktop engine is not running ({lock.state}: {lock.reason}).",
                    exit_code=_client.EXIT_NOT_FOUND,
                    code=f"engine_{lock.state}",
                    hint="Open PraisonAI Desktop or run `praisonai-desktop engine start`.",
                ),
                as_json=as_json,
            )
        assert lock.port is not None
        port = str(lock.port)
        fields = dict(lock.fields)
        if _is_default_hook(http_fn, _http_json):
            try:
                c_probe = _client.DesktopEngineClient(
                    port=lock.port, token=_client.load_engine_token(home), home=home, timeout=3.0
                )
                health = c_probe.probe_health(verify_auth=False)
            except _client.EngineClientError as exc:
                return _emit_error(exc, as_json=as_json)
        else:
            raw_health = (
                http_fn(f"http://127.0.0.1:{port}/health")
                if home is None
                else http_fn(f"http://127.0.0.1:{port}/health", home=home)
            )
            if not isinstance(raw_health, dict) or raw_health.get("ok") is not True:
                return _emit_error(
                    _client.EngineClientError(
                        f"No healthy desktop engine found on 127.0.0.1:{port}.",
                        exit_code=_client.EXIT_NOT_FOUND,
                        code="unhealthy_engine",
                    ),
                    as_json=as_json,
                )
            if raw_health.get("version") != srv.PROTOCOL_VERSION:
                return _emit_error(
                    _client.EngineClientError(
                        f"Engine protocol version mismatch: got {raw_health.get('version')!r}, expected {srv.PROTOCOL_VERSION}.",
                        exit_code=_client.EXIT_ERROR,
                        code="protocol_mismatch",
                    ),
                    as_json=as_json,
                )
            health = raw_health

    auth_ok: Optional[bool] = None
    auth_error: Optional[str] = None
    if not getattr(args, "no_auth_check", False) and _is_default_hook(http_fn, _http_json):
        try:
            c = _client.DesktopEngineClient(
                port=int(port), token=_client.load_engine_token(home), home=home, timeout=3.0
            )
            c.request_json("GET", "/computer/status", timeout=3.0, include_auth=True)
            auth_ok = True
        except _client.EngineClientError as exc:
            auth_ok = False
            auth_error = exc.message
            if exc.exit_code == _client.EXIT_AUTH:
                if as_json:
                    _emit_json(
                        {
                            "ok": False,
                            "port": int(port),
                            "pid": fields.get("pid"),
                            "auth_ok": False,
                            **exc.to_dict(),
                        },
                        stream=sys.stderr,
                    )
                else:
                    print(f"port           {port}")
                    print(f"auth           failed ({exc.message})", file=sys.stderr)
                    if exc.hint:
                        print(f"hint: {exc.hint}", file=sys.stderr)
                return _client.EXIT_AUTH

    if as_json:
        _emit_json({
            "ok": True,
            "port": int(port),
            "pid": fields.get("pid"),
            "protocol": health.get("version"),
            "shell_version": health.get("shell_version"),
            "agents_version": health.get("agents_version"),
            "litellm": health.get("litellm"),
            "data_dir": health.get("data_dir"),
            "interpreter": fields.get("interpreter"),
            "venv_root": fields.get("venv_root"),
            "auth_ok": auth_ok,
            "auth_error": auth_error,
        })
        return _client.EXIT_OK

    print(f"port           {port}")
    if explicit_port is None or fields.get("pid"):
        print(f"pid            {fields.get('pid', '?')}")
    print(f"protocol       {health.get('version', '?')}")
    print(f"agents_version {health.get('agents_version', '?')}")
    if health.get("shell_version"):
        print(f"shell_version  {health.get('shell_version')}")
    if fields.get("interpreter"):
        print(f"interpreter    {fields.get('interpreter')}")
    print(f"data_dir       {health.get('data_dir', '?')}")
    if auth_ok is not None:
        print(f"auth           {'ok' if auth_ok else 'failed'}")
    return _client.EXIT_OK


def cmd_engine_stop(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    home = getattr(args, "home", None)
    timeout = float(getattr(args, "timeout", None) or 5.0)
    lock = _client.inspect_lockfile(home)

    if lock.state == "absent":
        err = _client.EngineClientError(
            "No running engine found (engine.lock absent).",
            exit_code=_client.EXIT_NOT_FOUND,
            code="engine_not_running",
        )
        return _emit_error(err, as_json=as_json)
    if lock.state in ("corrupt", "incompatible", "pid_reused"):
        err = _client.EngineClientError(
            f"Refusing to stop unverified engine ({lock.state}): {lock.reason}",
            exit_code=_client.EXIT_POLICY,
            code=f"refused_{lock.state}",
            hint="Verify the process manually; PID identity did not match engine.lock.",
        )
        return _emit_error(err, as_json=as_json)
    if lock.state == "stale":
        if as_json:
            _emit_json({"ok": True, "stopped": False, "state": "stale", "pid": lock.pid})
        else:
            print(f"engine pid {lock.pid} is already not running (stale lockfile).")
        return _client.EXIT_OK

    assert lock.pid is not None
    stopped = _client.stop_pid(lock.pid, timeout=timeout)
    if as_json:
        _emit_json({"ok": stopped, "stopped": stopped, "pid": lock.pid, "port": lock.port})
    else:
        if stopped:
            print(f"stopped engine pid {lock.pid} (note: if PraisonAI.app GUI is open, it may auto-respawn).")
        else:
            print(f"timed out waiting for engine pid {lock.pid} to exit.", file=sys.stderr)
    return _client.EXIT_OK if stopped else _client.EXIT_TIMEOUT


# --- Doctor ----------------------------------------------------------------


def cmd_doctor(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    """Compare installed versions against required floors; inspect live engine & bundled venv."""
    as_json = _wants_json(args)
    home = getattr(args, "home", None)
    srv = _hook(hooks, "server", server)
    req_floor_fn = _hook(hooks, "_required_floor", _required_floor)
    live_port_fn = _hook(hooks, "_live_port", _live_port)
    http_fn = _hook(hooks, "_http_json", _http_json)
    lock_fn = _hook(hooks, "_lockfile_fields", _lockfile_fields)

    installed = srv._installed_version()
    required = req_floor_fn()
    floors = _client.load_required_floors()
    if required:
        floors["praisonaiagents"] = required

    explicit_port = getattr(args, "port", None)
    if explicit_port is not None:
        port: Optional[str] = str(explicit_port)
        fields: Dict[str, str] = {}
    else:
        port = live_port_fn(home)
        fields = lock_fn(home) or {}
    health: Dict[str, Any] = {}
    engine_running = False
    if port:
        health = (
            http_fn(f"http://127.0.0.1:{port}/health")
            if home is None
            else http_fn(f"http://127.0.0.1:{port}/health", home=home)
        ) or {}
        engine_running = bool(
            isinstance(health, dict)
            and health.get("ok") is True
            and health.get("version") == srv.PROTOCOL_VERSION
        )
        if not engine_running and explicit_port is not None:
            port = None

    data_dir = _client.resolve_data_dir(home)
    venv_py = (
        pathlib.Path(fields["interpreter"])
        if fields.get("interpreter") and pathlib.Path(fields["interpreter"]).is_file()
        else _client.venv_python_path(data_dir)
    )

    live_agents = health.get("agents_version") if isinstance(health, dict) else None
    using_real_discovery = _is_default_hook(live_port_fn, _live_port)
    venv_agents = _installed_version_for_python(venv_py, "praisonaiagents") if (
        venv_py.is_file() and using_real_discovery
    ) else None
    venv_praisonai = _installed_version_for_python(venv_py, "praisonai") if (
        venv_py.is_file() and using_real_discovery
    ) else None

    # Effective agents version: prefer live engine / bundled venv when running against a real install,
    # while keeping sys.executable fallback intact for test_cli.py monkeypatches.
    effective_agents = (
        live_agents
        if (live_agents and live_agents != "unknown" and using_real_discovery)
        else (venv_agents if venv_agents else installed)
    )

    problems: List[str] = []
    if not effective_agents or effective_agents == "unknown":
        problems.append("praisonaiagents is not installed in this Python")
    elif required and srv._vtuple(effective_agents) < srv._vtuple(required):
        problems.append(
            f"praisonaiagents {effective_agents} is below the required floor >={required}. "
            f"A tool-using turn can end without the model being asked for its answer; "
            f"upgrade with:  pip install -U 'praisonaiagents'"
        )

    req_praisonai = floors.get("praisonai")
    if venv_praisonai and req_praisonai and srv._vtuple(venv_praisonai) < srv._vtuple(req_praisonai):
        problems.append(
            f"bundled venv praisonai {venv_praisonai} is below the required floor >={req_praisonai}."
        )

    if as_json:
        _emit_json({
            "ok": not problems,
            "python": sys.executable,
            "python_version": sys.version.split()[0],
            "venv_python": str(venv_py) if venv_py.is_file() else None,
            "praisonaiagents": effective_agents,
            "cli_praisonaiagents": installed,
            "venv_praisonai": venv_praisonai,
            "required": floors,
            "engine": {
                "running": bool(port),
                "port": int(port) if port and str(port).isdigit() else port,
                "pid": fields.get("pid"),
                "agents_version": live_agents,
                "shell_version": health.get("shell_version") if isinstance(health, dict) else None,
            },
            "problems": problems,
        })
        return _client.EXIT_OK if not problems else _client.EXIT_ERROR

    print(f"python            {sys.version.split()[0]} ({sys.executable})")
    if venv_py.is_file() and str(venv_py) != sys.executable:
        print(f"app_venv          {venv_py}")
    print(f"praisonaiagents   {effective_agents or 'NOT INSTALLED'}")
    if venv_praisonai:
        print(f"praisonai         {venv_praisonai}")
    print(f"required          {('>=' + required) if required else 'unknown'}")
    print(f"engine            {f'running on port {port}' if port else 'not running'}")
    if problems:
        print()
        for p in problems:
            print(f"PROBLEM: {p}")
        return _client.EXIT_ERROR
    print("\nAll checks passed.")
    return _client.EXIT_OK


# --- Chat, Chats & Approvals -----------------------------------------------


_IMAGE_MIMES: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _chat_sse_error_exit_code(data: Mapping[str, Any]) -> int:
    kind = str(data.get("kind") or "").strip().lower()
    if kind == "local_only":
        return _client.EXIT_POLICY
    if kind == "auth":
        return _client.EXIT_AUTH
    return _client.EXIT_ERROR


def _format_annotation_text(data: Mapping[str, Any], *, extra_secrets: Tuple[str, ...] = ()) -> str:
    label = _client.scrub_text(
        str(data.get("label") or data.get("summary") or ""),
        extra_secrets=extra_secrets,
    )
    parts: List[str] = [label] if label else []
    pt = data.get("point")
    if isinstance(pt, Mapping) and pt.get("x") is not None and pt.get("y") is not None:
        try:
            parts.append(f"({float(pt['x']):g}, {float(pt['y']):g})")
        except (TypeError, ValueError):
            parts.append(f"({pt['x']}, {pt['y']})")
    if data.get("rendered") is False:
        parts.append("(headless)")
    return " ".join(parts)


def cmd_chat(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    home = getattr(args, "home", None)
    explicit_port = getattr(args, "port", None)
    timeout = float(getattr(args, "timeout", None) or 120.0)
    chat_id = str(getattr(args, "chat_id", None) or "cli")
    run_id = f"{chat_id}-{uuid.uuid4().hex[:8]}"

    raw_prompt = getattr(args, "prompt", None)
    if raw_prompt is None or raw_prompt == "-":
        stdin_is_tty = False
        try:
            stdin_is_tty = sys.stdin.isatty()
        except Exception:  # noqa: BLE001
            stdin_is_tty = False
        if raw_prompt is None and stdin_is_tty:
            prompt_text = ""
        else:
            prompt_text = sys.stdin.read()
    else:
        prompt_text = str(raw_prompt)
    if not prompt_text.strip():
        return _emit_error(
            _client.EngineClientError(
                "Prompt is required (pass a prompt argument or pipe text via stdin).",
                exit_code=_client.EXIT_USAGE,
                code="missing_prompt",
            ),
            as_json=as_json,
        )

    urllib_mod = _hook(hooks, "urllib", urllib)
    urlopen_fn = urllib_mod.request.urlopen
    live_port_fn = _hook(hooks, "_live_port", _live_port)
    auth_fn = _hook(hooks, "_auth_headers", _auth_headers)
    answer_fn = _hook(hooks, "_answer_approval", _answer_approval)
    iter_sse_fn = _hook(hooks, "_iter_sse", _iter_sse)

    attachments: List[Dict[str, str]] = []
    for raw_att in (getattr(args, "attach", None) or []):
        s = str(raw_att).strip()
        if not s:
            continue
        if s.startswith("data:"):
            attachments.append({"name": "attachment", "url": s})
        elif s.startswith(("http://", "https://")):
            attachments.append({"name": s.rsplit("/", 1)[-1] or "attachment", "url": s, "text": s})
        else:
            p = pathlib.Path(s).expanduser()
            if not p.is_file():
                return _emit_error(
                    _client.EngineClientError(
                        f"Attachment file not found: {p}",
                        exit_code=_client.EXIT_USAGE,
                        code="attachment_not_found",
                    ),
                    as_json=as_json,
                )
            mime = _IMAGE_MIMES.get(p.suffix.lower())
            if mime:
                b64 = base64.b64encode(p.read_bytes()).decode("ascii")
                attachments.append({"name": p.name, "url": f"data:{mime};base64,{b64}"})
            else:
                attachments.append({"name": p.name, "text": p.read_text(encoding="utf-8", errors="replace")})

    payload: Dict[str, Any] = {
        "prompt": prompt_text,
        "session": chat_id,
        "chat_id": chat_id,
        "run_id": run_id,
        "tools": not getattr(args, "no_tools", False),
    }
    if getattr(args, "knowledge", False):
        payload["use_knowledge"] = True
    if attachments:
        payload["attachments"] = attachments

    approve_flag = bool(getattr(args, "approve", False) or getattr(args, "yes", False))

    # Compatibility path when unit tests monkeypatch cli.urllib.request.urlopen.
    if urlopen_fn is not _ORIG_URLOPEN:
        port = str(explicit_port) if explicit_port is not None else live_port_fn(home)
        if not port:
            print("no live engine; run `cli.py engine start` first", file=sys.stderr)
            return _client.EXIT_ERROR
        body = json.dumps(payload).encode("utf-8")
        req = urllib_mod.request.Request(
            f"http://127.0.0.1:{port}/chat",
            data=body,
            headers=auth_fn(home, {"Content-Type": "application/json", "Accept": "text/event-stream"}),
            method="POST",
        )
        compat_tok = _hook(hooks, "_load_engine_token", _load_engine_token)(home)
        text_parts: List[str] = []
        got_delta = False
        got_error = False
        error_msg: Optional[str] = None
        error_rc = _client.EXIT_ERROR
        try:
            with urlopen_fn(req, timeout=timeout) as resp:
                for event, data in iter_sse_fn(resp):
                    if event == "delta":
                        chunk = str(data.get("text", ""))
                        if chunk:
                            got_delta = True
                        text_parts.append(chunk)
                        if not as_json:
                            print(_client.scrub_text(chunk, extra_secrets=(compat_tok,)), end="", flush=True)
                    elif event == "approval_request":
                        # Always "allow" (never "always", which mutates global engine state).
                        choice = "allow" if approve_flag else "deny"
                        answer_fn(port, data, choice, home=home)
                    elif event == "error":
                        got_error = True
                        error_msg = _client.scrub_text(
                            str(data.get("message") or data.get("error") or "unknown error"),
                            extra_secrets=(compat_tok,),
                        )
                        error_rc = _chat_sse_error_exit_code(data)
                    elif event == "end":
                        break
        except (OSError, urllib.error.URLError) as exc:
            print(f"engine request failed: {exc}", file=sys.stderr)
            return _client.EXIT_ERROR
        if not got_delta and not got_error:
            error_msg = "no assistant reply received"
            error_rc = _client.EXIT_ERROR
        if as_json:
            _emit_json(
                {"ok": error_msg is None, "chat_id": chat_id, "run_id": run_id, "text": "".join(text_parts), "error": error_msg},
                scrub_secrets=(compat_tok,),
            )
        else:
            if text_parts and not "".join(text_parts).endswith("\n"):
                print()
            if error_msg:
                print(f"ERROR: {error_msg}", file=sys.stderr)
        return error_rc if error_msg else _client.EXIT_OK

    try:
        c, _health = _get_client(args, verify_auth=False, hooks=hooks)
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)

    text_parts = []
    got_delta = False
    got_error = False
    error_msg = None
    error_rc = _client.EXIT_ERROR
    pending_approval: List[Optional[str]] = [None]
    is_tty = False
    try:
        is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:  # noqa: BLE001
        is_tty = False

    def _on_sse(event: str, data: Dict[str, Any]) -> None:
        nonlocal got_delta, got_error, error_msg, error_rc
        if as_json:
            _emit_ndjson({"event": event, **data}, scrub_secrets=(c.token,))
        if event == "delta":
            chunk = str(data.get("text", ""))
            if chunk:
                got_delta = True
            text_parts.append(chunk)
            if not as_json:
                print(_client.scrub_text(chunk, extra_secrets=(c.token,)), end="", flush=True)
        elif event == "approval_request":
            aid = str(data.get("approval_id") or "")
            pending_approval[0] = aid or None
            if approve_flag:
                choice = "allow"
            elif not as_json and is_tty and not getattr(args, "non_interactive", False):
                name = data.get("name", "tool")
                tool_args = _client.scrub_data(data.get("args", {}), extra_secrets=(c.token,))
                try:
                    ans = input(f"\n[approval] Allow tool `{name}` with args {json.dumps(tool_args)}? [y/N] ").strip().lower()
                    choice = "allow" if ans in ("y", "yes") else "deny"
                except (EOFError, KeyboardInterrupt):
                    choice = "deny"
            else:
                choice = "deny"
            answer_fn(str(c.port), data, choice, home=home)
            pending_approval[0] = None
        elif event == "error":
            got_error = True
            error_msg = _client.scrub_text(
                str(data.get("message") or data.get("error") or "unknown error"),
                extra_secrets=(c.token,),
            )
            error_rc = _chat_sse_error_exit_code(data)
            if not as_json:
                print(f"\nERROR: {error_msg}", file=sys.stderr)
        elif event == "cancelled":
            if not as_json:
                print("\n[cancelled]", file=sys.stderr)

    def _on_interrupt() -> None:
        if pending_approval[0]:
            try:
                quoted_aid = urllib.parse.quote(str(pending_approval[0]), safe="")
                c.request_json("POST", f"/approve/{quoted_aid}", payload={"choice": "deny"}, timeout=2.0)
            except _client.EngineClientError:
                pass
        try:
            quoted_run = urllib.parse.quote(str(run_id), safe="")
            c.request_json("POST", f"/cancel/{quoted_run}", payload={}, timeout=2.0)
        except _client.EngineClientError:
            pass

    try:
        rc = c.stream_interruptible(
            "POST",
            "/chat",
            payload=payload,
            headers={"Accept": "text/event-stream"},
            timeout=timeout,
            on_sse=_on_sse,
            on_interrupt=_on_interrupt,
        )
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json, extra_secrets=(c.token,))

    if rc == _client.EXIT_SIGINT:
        if not as_json:
            print("\nInterrupted; sent cancel to engine.", file=sys.stderr)
        return _client.EXIT_SIGINT
    if not as_json and text_parts and not "".join(text_parts).endswith("\n"):
        print()
    if rc == _client.EXIT_OK and not got_delta and not got_error:
        return _emit_error(
            _client.EngineClientError(
                "no assistant reply received",
                exit_code=_client.EXIT_ERROR,
                code="empty_reply",
            ),
            as_json=as_json,
            extra_secrets=(c.token,),
        )
    return error_rc if error_msg else rc


def cmd_chats(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    try:
        c, _ = _get_client(args, hooks=hooks)
        action = args.chats_cmd
        if action == "list":
            _st, data = c.request_json("GET", "/chats")
            if as_json:
                _emit_json(data, scrub_secrets=(c.token,))
            else:
                for ch in data.get("chats", []):
                    cid = _client.scrub_text(str(ch.get("id", "")), extra_secrets=(c.token,))
                    title = _client.scrub_text(str(ch.get("title", "")), extra_secrets=(c.token,))
                    print(f"{cid:24}  {ch.get('count', 0):>3} msgs  {title}")
            return _client.EXIT_OK
        if action == "show":
            q = "?raw=1" if getattr(args, "raw", False) else ""
            _st, data = c.request_json("GET", f"/chats/{urllib.parse.quote(args.chat_id, safe='')}{q}")
            if as_json:
                _emit_json(data, scrub_secrets=(c.token,))
            else:
                hdr = _client.scrub_text(
                    f"# {data.get('title') or data.get('id')} ({data.get('id')})",
                    extra_secrets=(c.token,),
                )
                print(hdr)
                for m in data.get("messages", []):
                    role = _client.scrub_text(str(m.get("role", "?")), extra_secrets=(c.token,))
                    content = _client.scrub_text(str(m.get("content", "")), extra_secrets=(c.token,))
                    print(f"\n[{role}] {content}")
            return _client.EXIT_OK
        if action == "delete":
            _st, data = c.request_json("DELETE", f"/chats/{urllib.parse.quote(args.chat_id, safe='')}")
            if as_json:
                _emit_json(data, scrub_secrets=(c.token,))
            else:
                print(f"deleted chat {_client.scrub_text(str(args.chat_id), extra_secrets=(c.token,))}")
            return _client.EXIT_OK
        if action == "search":
            qs = urllib.parse.urlencode({"q": args.query})
            _st, data = c.request_json("GET", f"/search?{qs}")
            if as_json:
                _emit_json(data, scrub_secrets=(c.token,))
            else:
                for hit in data.get("hits", []):
                    hid = _client.scrub_text(str(hit.get("id", "")), extra_secrets=(c.token,))
                    title = _client.scrub_text(str(hit.get("title", "")), extra_secrets=(c.token,))
                    snippet = _client.scrub_text(str(hit.get("snippet", "")), extra_secrets=(c.token,))
                    print(f"{hid:24}  {title}  {snippet}")
            return _client.EXIT_OK
        return _client.EXIT_USAGE
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)


def cmd_approve(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    choice = "allow" if getattr(args, "allow", False) else "deny"
    try:
        c, _ = _get_client(args, hooks=hooks)
        _st, data = c.request_json(
            "POST",
            f"/approve/{urllib.parse.quote(args.approval_id, safe='')}",
            payload={"choice": choice},
        )
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            print(f"approval {args.approval_id}: {choice}")
        return _client.EXIT_OK
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)


# --- Settings & Logs -------------------------------------------------------


def cmd_settings(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    try:
        c, _ = _get_client(args, hooks=hooks)
        if args.settings_cmd == "get":
            _st, data = c.request_json("GET", "/settings")
            if as_json:
                _emit_json(data, scrub_secrets=(c.token,))
            else:
                cleaned = _client.scrub_data(data, extra_secrets=(c.token,))
                for k in sorted(cleaned):
                    print(f"{k:24} {cleaned[k]}")
            return _client.EXIT_OK
        if args.settings_cmd == "set":
            if getattr(args, "value_stdin", False):
                raw_val = sys.stdin.read().strip()
            elif args.value is not None:
                raw_val = args.value
            else:
                raise _client.EngineClientError(
                    "Provide a value or pass --value-stdin.",
                    exit_code=_client.EXIT_USAGE,
                    code="missing_value",
                )
            val = raw_val if getattr(args, "raw_string", False) else _parse_cli_value(raw_val)
            _st, data = c.request_json("POST", "/settings", payload={args.key: val})
            scrub_secrets = (
                (c.token, str(val))
                if re.search(r"key|token|secret|password", str(args.key), re.IGNORECASE)
                else (c.token,)
            )
            if as_json:
                _emit_json(data, scrub_secrets=scrub_secrets)
            else:
                print(f"updated {args.key}")
            return _client.EXIT_OK
        return _client.EXIT_USAGE
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)


def cmd_logs(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    try:
        c, _ = _get_client(args, hooks=hooks)
        _st, data = c.request_json("GET", "/logs")
        lines = list(data.get("lines") or [])
        tail = getattr(args, "tail", None)
        if tail is not None:
            lines = [] if tail <= 0 else lines[-tail:]
        scrubbed = [_client.scrub_text(str(ln), extra_secrets=(c.token,)) for ln in lines]
        if as_json:
            _emit_json({"ok": True, "lines": scrubbed})
        else:
            for ln in scrubbed:
                print(ln)
        return _client.EXIT_OK
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)


# --- Computer Use & Voice (7 first-class verbs) ----------------------------


def _cmd_computer_doctor(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    path = "/computer/diagnostics" if getattr(args, "diagnostics", False) else "/computer/doctor"
    _st, data = c.request_json("GET", path)
    if as_json:
        _emit_json(data, scrub_secrets=(c.token,))
    else:
        if getattr(args, "diagnostics", False):
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            print(f"os              {data.get('os', '?')}")
            print(f"ram_gb          {data.get('ram_gb', '?')}")
            print(f"profile_tier    {data.get('profile_tier', '?')}")
            print(f"recommended_vlm {data.get('recommended_vlm', '?')}")
            print(f"ollama_status   {data.get('ollama_status', '?')}")
            print(f"available       {data.get('available', data.get('sdk_installed', '?'))}")
    return _client.EXIT_OK


_MACOS_BUNDLE_ID = "ai.praison.desktop"
_MACOS_TCC_SERVICES: Dict[str, str] = {
    "screen_recording": "ScreenCapture",
    "accessibility": "Accessibility",
    "microphone": "Microphone",
    "all": "All",
}
_MACOS_PERMISSION_URLS: Dict[str, str] = {
    "screen_recording": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "microphone": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
}


def _local_macos_open_permission_pane(kind: str) -> bool:
    """Open macOS System Settings pane locally when the Desktop engine is offline."""
    pane = "screen_recording" if kind == "all" else kind
    url = _MACOS_PERMISSION_URLS.get(pane)
    if not url:
        return False
    try:
        proc = subprocess.run(
            ["/usr/bin/open", url],
            timeout=5,
            check=False,
            capture_output=True,
            shell=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _stale_engine_message(running_ver: str, cli_ver: str) -> str:
    if running_ver and cli_ver and running_ver != cli_ver:
        return (
            f"Running PraisonAI.app engine (v{running_ver}) is older than this CLI (v{cli_ver}) "
            "and does not support this route. Quit and relaunch PraisonAI.app to finish upgrading."
        )
    if running_ver:
        return (
            f"Running PraisonAI.app engine (v{running_ver}) does not support this route. "
            "Quit and relaunch PraisonAI.app to load the updated engine."
        )
    return (
        f"Running PraisonAI.app engine does not support this route (CLI v{cli_ver}). "
        "Quit and relaunch PraisonAI.app to load the updated engine."
    )


def _local_macos_permissions_fallback(
    *,
    request_kind: Optional[str],
    reset_kind: Optional[str],
    open_settings: Optional[str],
    as_json: bool,
    stale_engine_warning: Optional[str] = None,
) -> Optional[int]:
    """Run local macOS fallback for --reset / --request / --open-settings when engine is offline or stale."""
    if sys.platform != "darwin":
        return None
    if reset_kind:
        service = _MACOS_TCC_SERVICES[reset_kind]
        try:
            proc = subprocess.run(
                ["/usr/bin/tccutil", "reset", service, _MACOS_BUNDLE_ID],
                timeout=10,
                capture_output=True,
                text=True,
                shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            err_data: Dict[str, Any] = {
                "ok": False,
                "kind": reset_kind,
                "reset_service": service,
                "bundle_id": _MACOS_BUNDLE_ID,
                "fallback": True,
                "error": f"Failed to run tccutil reset: {exc}",
            }
            if stale_engine_warning:
                err_data["stale_engine_warning"] = stale_engine_warning
            if as_json:
                _emit_json(err_data)
            else:
                if stale_engine_warning:
                    print(f"warning: {stale_engine_warning}", file=sys.stderr)
                print(f"error: {err_data['error']}", file=sys.stderr)
            return _client.EXIT_ERROR

        opened = _local_macos_open_permission_pane(reset_kind)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"tccutil exited {proc.returncode}").strip()
            err_data = {
                "ok": False,
                "kind": reset_kind,
                "reset_service": service,
                "bundle_id": _MACOS_BUNDLE_ID,
                "opened_settings": opened,
                "fallback": True,
                "error": detail,
            }
            if stale_engine_warning:
                err_data["stale_engine_warning"] = stale_engine_warning
            if as_json:
                _emit_json(err_data)
            else:
                if stale_engine_warning:
                    print(f"warning: {stale_engine_warning}", file=sys.stderr)
                print(f"error: {detail}", file=sys.stderr)
            return _client.EXIT_ERROR

        ok_data: Dict[str, Any] = {
            "ok": True,
            "kind": reset_kind,
            "reset_service": service,
            "bundle_id": _MACOS_BUNDLE_ID,
            "opened_settings": opened,
            "fallback": True,
            "message": (
                f"Reset macOS {service} permission for {_MACOS_BUNDLE_ID}. "
                "Re-enable PraisonAI in System Settings."
            ),
        }
        if stale_engine_warning:
            ok_data["stale_engine_warning"] = stale_engine_warning
        if as_json:
            _emit_json(ok_data)
        else:
            if stale_engine_warning:
                print(f"warning: {stale_engine_warning}", file=sys.stderr)
            print(f"reset_service     {service}")
            print(f"bundle_id         {_MACOS_BUNDLE_ID}")
            print(f"opened_settings   {opened}")
            print(ok_data["message"])
        return _client.EXIT_OK

    target = request_kind or open_settings
    if target:
        opened = _local_macos_open_permission_pane(target)
        data: Dict[str, Any] = {
            "ok": opened,
            "kind": target,
            "opened": opened,
            "opened_settings": opened,
            "fallback": True,
            "message": (
                f"Opened macOS System Settings for {target}."
                if opened
                else f"Could not open macOS System Settings for {target}."
            ),
        }
        if stale_engine_warning:
            data["stale_engine_warning"] = stale_engine_warning
        if as_json:
            _emit_json(data)
        else:
            if stale_engine_warning:
                print(f"warning: {stale_engine_warning}", file=sys.stderr)
            print(data["message"])
        return _client.EXIT_OK if opened else _client.EXIT_ERROR
    return None


def _cmd_computer_permissions(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    request_kind = getattr(args, "request_kind", None)
    reset_kind = getattr(args, "reset_kind", None)
    open_settings = getattr(args, "open_settings", None)

    if reset_kind:
        _st, data = c.request_json("POST", "/computer/permissions/reset", payload={"kind": reset_kind})
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            for k in ("ok", "kind", "reset_service", "bundle_id", "opened_settings", "message", "error"):
                if k in data and data[k] is not None:
                    print(f"{k:18} {data[k]}")
        return _client.EXIT_OK if data.get("ok", True) else _client.EXIT_ERROR

    if request_kind:
        _st, data = c.request_json("POST", "/computer/permissions/request", payload={"kind": request_kind})
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            for k in ("ok", "kind", "state", "opened", "opened_settings", "message", "error"):
                if k in data and data[k] is not None:
                    print(f"{k:18} {data[k]}")
        return _client.EXIT_OK if data.get("ok", True) else _client.EXIT_ERROR

    if open_settings:
        _st, data = c.request_json("POST", "/computer/permissions/open", payload={"permission": open_settings})
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            for k in ("ok", "permission", "opened", "error"):
                if k in data and data[k] is not None:
                    print(f"{k:18} {data[k]}")
        return _client.EXIT_OK if data.get("ok", True) else _client.EXIT_ERROR

    _st, data = c.request_json("GET", "/computer/permissions")
    if as_json:
        _emit_json(data, scrub_secrets=(c.token,))
    else:
        for k in ("screen_recording", "accessibility", "microphone", "wayland_tier", "needs_restart"):
            if k in data:
                print(f"{k:18} {data[k]}")
        sr = str(data.get("screen_recording") or "")
        ax = str(data.get("accessibility") or "")
        if sr == "revoked_but_cached":
            print("note               Screen Recording was revoked in System Settings — relaunch or reset to resync.")
        elif sr == "granted_needs_restart":
            print("note               Screen Recording was granted — relaunch PraisonAI Desktop to apply.")

        signing = data.get("signing")
        if isinstance(signing, Mapping):
            is_adhoc = bool(signing.get("is_adhoc"))
            stale = bool(signing.get("stale_tcc_likely"))
            dups = [
                str(p)
                for p in (signing.get("duplicate_bundles") or [])
                if isinstance(p, str) and p.strip()
            ]
            missing_kinds: List[str] = []
            if sr != "granted":
                missing_kinds.append("screen_recording")
            if ax != "granted":
                missing_kinds.append("accessibility")
            tcc_issue = is_adhoc or stale or len(dups) > 0
            if missing_kinds or stale or len(dups) > 0:
                reasons: List[str] = []
                if is_adhoc:
                    reasons.append("ad-hoc signed build")
                if stale:
                    reasons.append("stale macOS TCC entry / CDHash drift likely")
                if len(dups) > 0:
                    reasons.append(
                        f"{len(dups)} duplicate .app {'copy' if len(dups) == 1 else 'copies'} found"
                    )
                if reasons:
                    print(f"signing            {'; '.join(reasons)}")
                if len(dups) > 0:
                    print(f"duplicate_apps     {', '.join(dups)}")
                if tcc_issue:
                    reset_target = missing_kinds[0] if len(missing_kinds) == 1 else "all"
                    print(f"fix                praisonai-desktop computer permissions --reset {reset_target}")
                elif len(missing_kinds) == 1:
                    target = missing_kinds[0]
                    print(
                        f"fix                praisonai-desktop computer permissions --request {target} "
                        f"(or --open-settings {target})"
                    )
                elif len(missing_kinds) > 1:
                    first = missing_kinds[0]
                    rest = ", ".join(f"--request {k}" for k in missing_kinds[1:])
                    print(
                        f"fix                praisonai-desktop computer permissions --request {first} "
                        f"(or --open-settings {first}); then {rest}"
                    )
    return _client.EXIT_OK


def _cmd_computer_status(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    _st, data = c.request_json("GET", "/computer/status")
    if as_json:
        _emit_json(data, scrub_secrets=(c.token,))
    else:
        for k in ("state", "mode", "execution_target", "local_only", "session_id", "active_task_id"):
            if k in data:
                print(f"{k:18} {data[k]}")
    return _client.EXIT_OK


def _cmd_computer_session(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    sub = getattr(args, "session_action", None) or "show"
    if sub == "show":
        _st, data = c.request_json("GET", "/computer/session")
    else:
        payload: Dict[str, Any] = {}
        if sub in ("start", "pause", "resume", "stop"):
            payload["action"] = sub
        if getattr(args, "mode", None):
            payload["mode"] = args.mode
        if getattr(args, "target", None):
            payload["execution_target"] = args.target
        if getattr(args, "scope", None):
            payload["app_scope"] = list(args.scope)
        # Tri-state --local-only / --no-local-only: omit when None to avoid 403 local_only_locked.
        lo = getattr(args, "local_only", None)
        if lo is not None:
            payload["local_only"] = bool(lo)
        _st, data = c.request_json("POST", "/computer/session", payload=payload)

    if as_json:
        _emit_json(data, scrub_secrets=(c.token,))
    else:
        print(f"state             {data.get('state', '?')}")
        print(f"mode              {data.get('mode', '?')}")
        print(f"execution_target  {data.get('execution_target', '?')}")
        print(f"local_only        {data.get('local_only', '?')}")
        if data.get("session_id"):
            print(f"session_id        {data.get('session_id')}")
    return _client.EXIT_OK


def _cmd_computer_cancel(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    payload: Dict[str, Any] = {}
    if getattr(args, "task_id", None):
        payload["task_id"] = args.task_id
    _st, data = c.request_json("POST", "/computer/task/cancel", payload=payload)
    if as_json:
        _emit_json(data, scrub_secrets=(c.token,))
    else:
        print(f"cancelled={data.get('cancelled')} task_id={data.get('task_id') or ''}")
    return _client.EXIT_OK


def _cmd_computer_task(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    if getattr(args, "cancel", False):
        return _cmd_computer_cancel(args, c, as_json)

    goal = str(getattr(args, "goal", "") or "").strip()
    if not goal:
        raise _client.EngineClientError(
            "Task goal is required (or pass --cancel).",
            exit_code=_client.EXIT_USAGE,
            code="missing_goal",
        )

    mode = getattr(args, "mode", None)
    allow_drive = bool(getattr(args, "allow_drive", False))
    is_tty = False
    try:
        is_tty = sys.stdin.isatty()
    except Exception:  # noqa: BLE001
        is_tty = False

    effective_mode = mode
    pinned_mode = mode
    if effective_mode is None and not allow_drive:
        _st, status_data = c.request_json("GET", "/computer/status")
        sess_mode = (
            str(status_data.get("mode") or "").strip().lower()
            if isinstance(status_data, Mapping)
            else ""
        )
        if sess_mode == "drive":
            effective_mode = "drive"
        elif sess_mode in ("guide", "review", "dry-run"):
            effective_mode = sess_mode
            # Pin verified non-drive mode on non-interactive runs so a concurrent GUI
            # toggle to drive cannot bypass --allow-drive (TOCTOU protection).
            if not is_tty:
                pinned_mode = sess_mode
        elif not is_tty:
            effective_mode = "guide"
            pinned_mode = "guide"

    if effective_mode == "drive" and not allow_drive and not is_tty:
        source = "--mode drive" if mode == "drive" else "saved session mode 'drive'"
        raise _client.EngineClientError(
            f"Refusing {source} in non-interactive mode without --allow-drive.",
            exit_code=_client.EXIT_POLICY,
            code="drive_confirmation_required",
            hint="Pass --allow-drive to confirm live OS input, or use --mode guide / --mode dry-run.",
        )

    client_task_id = f"task-{uuid.uuid4().hex[:10]}"
    payload: Dict[str, Any] = {"goal": goal, "task_id": client_task_id}
    if pinned_mode is not None:
        payload["mode"] = pinned_mode
    if getattr(args, "max_steps", None) is not None:
        payload["max_steps"] = int(args.max_steps)
    if getattr(args, "model", None):
        payload["model"] = args.model
    if getattr(args, "target", None):
        payload["execution_target"] = args.target
    if getattr(args, "scope", None):
        payload["app_scope"] = list(args.scope)
    # Tri-state --local-only: omit when None so active Privacy Shield doesn't return 403.
    lo = getattr(args, "local_only", None)
    if lo is not None:
        payload["local_only"] = bool(lo)

    timeout = float(getattr(args, "timeout", None) or 180.0)
    active_task_id: List[Optional[str]] = [client_task_id]
    final_rc: List[int] = [_client.EXIT_OK]
    last_summary: List[str] = [""]

    def _on_sse(event: str, data: Dict[str, Any]) -> None:
        tid = data.get("task_id")
        if tid:
            active_task_id[0] = str(tid)

        blocked = str(data.get("blocked_reason") or "")
        low_blocked = blocked.lower()
        req_conf = bool(data.get("requires_confirmation"))
        is_conf_block = (
            req_conf
            or "confirmation" in low_blocked
            or "review_mode_mutation" in low_blocked
        )
        is_policy_block = (
            is_conf_block
            or "local_only" in low_blocked
            or low_blocked in _client._POLICY_ERROR_CODES
        )

        if event == "action":
            action_status = str(data.get("status") or "").lower()
            if is_policy_block:
                final_rc[0] = _client.EXIT_POLICY
            elif "timeout" in low_blocked or "timed_out" in low_blocked:
                final_rc[0] = _client.EXIT_TIMEOUT
            elif (
                "tools_unavailable" in low_blocked
                or "execution_error" in low_blocked
                or action_status in ("error", "unavailable", "failed")
                or (not data.get("ok", True) and bool(blocked))
            ):
                if final_rc[0] == _client.EXIT_OK:
                    final_rc[0] = _client.EXIT_ERROR
        elif event == "error":
            final_rc[0] = _client.exit_code_for_error(None, str(data.get("code") or ""))

        if as_json:
            _emit_ndjson({"event": event, **data}, scrub_secrets=(c.token,))
            return

        if event == "step":
            step_txt = _client.scrub_text(
                str(data.get("thought") or data.get("label") or data.get("summary") or ""),
                extra_secrets=(c.token,),
            )
            print(f"[step {data.get('step', '?')}] {step_txt}", flush=True)
        elif event == "annotation":
            print(f"[guide] {_format_annotation_text(data, extra_secrets=(c.token,))}", flush=True)
        elif event == "action":
            verb = _client.scrub_text(str(data.get("verb", "?")), extra_secrets=(c.token,))
            status = _client.scrub_text(str(data.get("status") or ""), extra_secrets=(c.token,))
            summary = _client.scrub_text(str(data.get("summary", "")), extra_secrets=(c.token,))
            print(f"[action] {verb} -> {status}: {summary}", flush=True)
            if is_conf_block:
                print(
                    "hint: Review mode requires the native Desktop ConfirmPill overlay. "
                    "Open PraisonAI Desktop or rerun with --mode guide / --mode dry-run.",
                    file=sys.stderr,
                )
        elif event == "error":
            code = str(data.get("code") or "")
            msg = _client.scrub_text(str(data.get("error") or data.get("message") or "task error"), extra_secrets=(c.token,))
            print(f"ERROR ({code or 'task_error'}): {msg}", file=sys.stderr)
        elif event == "done":
            last_summary[0] = _client.scrub_text(str(data.get("summary") or ""), extra_secrets=(c.token,))
            print(f"[done] {last_summary[0]}", flush=True)

    def _on_interrupt() -> None:
        cancel_payload: Dict[str, Any] = {}
        if active_task_id[0]:
            cancel_payload["task_id"] = active_task_id[0]
        try:
            c.request_json("POST", "/computer/task/cancel", payload=cancel_payload, timeout=2.0)
        except _client.EngineClientError:
            pass

    rc = c.stream_interruptible(
        "POST",
        "/computer/task",
        payload=payload,
        headers={"Accept": "text/event-stream"},
        timeout=timeout,
        on_sse=_on_sse,
        on_interrupt=_on_interrupt,
    )
    if rc == _client.EXIT_SIGINT:
        if not as_json:
            print("\nInterrupted; cancelled active computer task.", file=sys.stderr)
        return _client.EXIT_SIGINT
    return final_rc[0]


def _cmd_computer_voice(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    sub = args.voice_action
    if sub == "status":
        _st, data = c.request_json("GET", "/computer/voice/status")
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            for k in ("active", "voice_state", "voice_mode", "stt_backend", "tts_backend", "last_error"):
                if k in data:
                    print(f"{k:14} {data[k]}")
        return _client.EXIT_OK

    if sub == "stop":
        _st, data = c.request_json("POST", "/computer/voice/stop", payload={})
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            print("voice stopped")
        return _client.EXIT_OK

    if sub == "ptt":
        active = args.ptt_state == "on"
        _st, data = c.request_json("POST", "/computer/voice/ptt", payload={"active": active})
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            print(f"voice ptt: {'on' if active else 'off'}")
        return _client.EXIT_OK

    if sub == "start":
        raw_vm = getattr(args, "voice_mode", None) or "hands-free"
        norm_vm = "ptt" if raw_vm == "push-to-talk" else raw_vm
        payload: Dict[str, Any] = {"voice_mode": norm_vm}
        if getattr(args, "mode", None):
            payload["mode"] = args.mode
        _st, data = c.request_json("POST", "/computer/voice/start", payload=payload)
        follow = bool(getattr(args, "follow", False))
        if as_json:
            if follow:
                _emit_ndjson({"event": "started", "data": data}, scrub_secrets=(c.token,))
            else:
                _emit_json(data, scrub_secrets=(c.token,))
        else:
            print(f"voice started ({payload['voice_mode']})")
        if not follow:
            return _client.EXIT_OK
        # Fall through to event tailing, stopping voice on Ctrl+C unless --keep-running.
        return _stream_voice_events(
            c,
            as_json=as_json,
            once=False,
            stop_on_interrupt=not getattr(args, "keep_running", False),
            timeout=float(getattr(args, "timeout", None) or 3600.0),
        )

    if sub == "events":
        return _stream_voice_events(
            c,
            as_json=as_json,
            once=bool(getattr(args, "once", False)),
            stop_on_interrupt=False,
            timeout=float(getattr(args, "timeout", None) or 3600.0),
        )

    return _client.EXIT_USAGE


def _stream_voice_events(
    c: _client.DesktopEngineClient,
    *,
    as_json: bool,
    once: bool,
    stop_on_interrupt: bool,
    timeout: float,
) -> int:
    path = "/computer/voice/events?once=1" if once else "/computer/voice/events"

    def _on_sse(event: str, data: Dict[str, Any]) -> None:
        if as_json:
            _emit_ndjson({"event": event, **data}, scrub_secrets=(c.token,))
        else:
            if event == "transcript":
                txt = _client.scrub_text(str(data.get("text", "")), extra_secrets=(c.token,))
                print(f"[transcript] {txt}", flush=True)
            elif event == "state":
                st = _client.scrub_text(str(data.get("voice_state", data.get("state", ""))), extra_secrets=(c.token,))
                msg = _client.scrub_text(str(data.get("message", "")), extra_secrets=(c.token,))
                print(f"[state] {st} {msg}".strip(), flush=True)
            elif event == "step":
                txt = _client.scrub_text(
                    str(data.get("thought") or data.get("label") or data.get("summary") or ""),
                    extra_secrets=(c.token,),
                )
                print(f"[step {data.get('step', '?')}] {txt}", flush=True)
            elif event == "annotation":
                print(f"[guide] {_format_annotation_text(data, extra_secrets=(c.token,))}", flush=True)
            elif event == "action":
                verb = _client.scrub_text(str(data.get("verb", "?")), extra_secrets=(c.token,))
                status = _client.scrub_text(str(data.get("status", "")), extra_secrets=(c.token,))
                summary = _client.scrub_text(str(data.get("summary", "")), extra_secrets=(c.token,))
                print(f"[action] {verb} -> {status}: {summary}", flush=True)
            elif event == "error":
                msg = _client.scrub_text(str(data.get("error") or data.get("message") or ""), extra_secrets=(c.token,))
                print(f"[error] {msg}", file=sys.stderr, flush=True)

    def _on_interrupt() -> None:
        if stop_on_interrupt:
            try:
                c.request_json("POST", "/computer/voice/stop", payload={}, timeout=2.0)
            except _client.EngineClientError:
                pass

    rc = c.stream_interruptible(
        "GET",
        path,
        headers={"Accept": "text/event-stream"},
        timeout=timeout,
        on_sse=_on_sse,
        on_interrupt=_on_interrupt,
    )
    if rc == _client.EXIT_SIGINT and stop_on_interrupt and not as_json:
        print("\nInterrupted; stopped voice session.", file=sys.stderr)
    return rc


def _cmd_computer_runs(args: Any, c: _client.DesktopEngineClient, as_json: bool) -> int:
    sub = args.runs_action
    if sub == "list":
        params: Dict[str, Any] = {}
        if getattr(args, "query", None):
            params["q"] = args.query
        if getattr(args, "limit", None) is not None:
            params["limit"] = int(args.limit)
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        _st, data = c.request_json("GET", f"/computer/runs{qs}")
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            for r in data.get("runs", []):
                meta = r.get("metadata") if isinstance(r.get("metadata"), Mapping) else {}
                goal_txt = _client.scrub_text(
                    str(r.get("goal") or r.get("title") or meta.get("goal") or meta.get("title") or ""),
                    extra_secrets=(c.token,),
                )
                rid = _client.scrub_text(str(r.get("run_id", "")), extra_secrets=(c.token,))
                st = _client.scrub_text(str(r.get("status", "")), extra_secrets=(c.token,))
                print(f"{rid:28}  {st:10}  {goal_txt}")
        return _client.EXIT_OK

    if sub == "replay":
        rid = urllib.parse.quote(args.run_id, safe="")
        _st, data = c.request_json("GET", f"/computer/runs/{rid}/replay")
        _emit_json(data, scrub_secrets=(c.token,))
        return _client.EXIT_OK

    if sub == "delete":
        params = {}
        if getattr(args, "all", False):
            params["all"] = "1"
        if getattr(args, "retention", None):
            params["retention"] = args.retention
        qs = f"?{urllib.parse.urlencode(params)}" if params else ""
        _st, data = c.request_json("DELETE", f"/computer/runs{qs}")
        if as_json:
            _emit_json(data, scrub_secrets=(c.token,))
        else:
            print(f"deleted={data.get('deleted', 0)} retention={data.get('retention', '')}")
        return _client.EXIT_OK

    return _client.EXIT_USAGE


def cmd_computer(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    sub = args.computer_cmd
    try:
        c, health = _get_client(args, hooks=hooks)
    except _client.EngineClientError as exc:
        if sub == "permissions" and exc.exit_code == _client.EXIT_NOT_FOUND:
            fb_rc = _local_macos_permissions_fallback(
                request_kind=getattr(args, "request_kind", None),
                reset_kind=getattr(args, "reset_kind", None),
                open_settings=getattr(args, "open_settings", None),
                as_json=as_json,
            )
            if fb_rc is not None:
                return fb_rc
        return _emit_error(exc, as_json=as_json)

    try:
        if sub == "doctor":
            return _cmd_computer_doctor(args, c, as_json)
        if sub == "permissions":
            return _cmd_computer_permissions(args, c, as_json)
        if sub == "status":
            return _cmd_computer_status(args, c, as_json)
        if sub == "session":
            return _cmd_computer_session(args, c, as_json)
        if sub == "task":
            return _cmd_computer_task(args, c, as_json)
        if sub == "cancel":
            return _cmd_computer_cancel(args, c, as_json)
        if sub == "voice":
            return _cmd_computer_voice(args, c, as_json)
        if sub == "runs":
            return _cmd_computer_runs(args, c, as_json)
        return _client.EXIT_USAGE
    except _client.EngineClientError as exc:
        if exc.status == 404:
            running_ver = (
                str((health or {}).get("shell_version") or "").strip()
                if isinstance(health, Mapping)
                else ""
            )
            cli_ver = _read_desktop_version()
            warn_msg = _stale_engine_message(running_ver, cli_ver)
            if sub == "permissions" and sys.platform == "darwin":
                req_kind = getattr(args, "request_kind", None)
                rst_kind = getattr(args, "reset_kind", None)
                open_set = getattr(args, "open_settings", None)
                if req_kind or rst_kind or open_set:
                    fb_rc = _local_macos_permissions_fallback(
                        request_kind=req_kind,
                        reset_kind=rst_kind,
                        open_settings=open_set,
                        as_json=as_json,
                        stale_engine_warning=warn_msg,
                    )
                    if fb_rc is not None:
                        return fb_rc
            is_version_mismatch = bool(cli_ver and (not running_ver or running_ver != cli_ver))
            is_missing_route = "no such" in (exc.message or "").lower()
            if (is_version_mismatch or is_missing_route) and not exc.hint:
                exc.hint = warn_msg
        return _emit_error(exc, as_json=as_json)


# --- Generic authenticated API escape hatch (gh api pattern) ---------------


def cmd_api(args: Any, *, hooks: Optional[Mapping[str, Any]] = None) -> int:
    as_json = _wants_json(args)
    try:
        c, _ = _get_client(args, hooks=hooks)
        method = str(args.method).upper().strip()
        if method not in ("GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
            raise _client.EngineClientError(
                f"Unsupported HTTP method: {method}",
                exit_code=_client.EXIT_USAGE,
                code="invalid_method",
            )
        payload = _read_data_arg(getattr(args, "data", None))
        extra_headers: Dict[str, str] = {}
        if getattr(args, "sse", False):
            extra_headers["Accept"] = "text/event-stream"
        for h in (getattr(args, "header", None) or []):
            if ":" not in h:
                raise _client.EngineClientError(
                    f"Invalid header (expected Key:Value): {h!r}",
                    exit_code=_client.EXIT_USAGE,
                    code="invalid_header",
                )
            k, _, v = h.partition(":")
            extra_headers[k.strip()] = v.strip()

        out_path = getattr(args, "output", None)
        allow_internal = bool(getattr(args, "allow_internal", False))
        timeout = float(getattr(args, "timeout", None) or 60.0)

        stream_fh: List[Any] = [None]
        stream_bytes: List[int] = [0]

        def _write_stream_bytes(chunk: bytes) -> None:
            assert out_path is not None
            if stream_fh[0] is None:
                dest = pathlib.Path(out_path).expanduser()
                stream_fh[0] = dest.open("wb")
            stream_fh[0].write(chunk)
            stream_fh[0].flush()
            stream_bytes[0] += len(chunk)

        def _emit_written_summary(nbytes: int) -> None:
            assert out_path is not None
            dest = pathlib.Path(out_path).expanduser()
            if as_json:
                _emit_json({"ok": True, "path": str(dest), "bytes": nbytes})
            else:
                print(f"wrote {nbytes} bytes to {dest}")

        def _on_sse(ev: str, data: Dict[str, Any]) -> None:
            if out_path:
                cleaned = _client.scrub_data({"event": ev, **data}, extra_secrets=(c.token,))
                line = (json.dumps(cleaned, ensure_ascii=False) + "\n").encode("utf-8")
                _write_stream_bytes(line)
            else:
                _emit_ndjson({"event": ev, **data}, scrub_secrets=(c.token,))

        def _on_ndjson(item: Dict[str, Any]) -> None:
            if out_path:
                cleaned = _client.scrub_data(item, extra_secrets=(c.token,))
                line = (json.dumps(cleaned, ensure_ascii=False) + "\n").encode("utf-8")
                _write_stream_bytes(line)
            else:
                _emit_ndjson(item, scrub_secrets=(c.token,))

        def _on_json(_st: int, data: Any) -> None:
            if out_path:
                cleaned = _client.scrub_data(data, extra_secrets=(c.token,))
                raw_out = (json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                dest = pathlib.Path(out_path).expanduser()
                dest.write_bytes(raw_out)
                _emit_written_summary(len(raw_out))
            else:
                _emit_json(data, scrub_secrets=(c.token,))

        def _on_binary(_st: int, _hdrs: Dict[str, str], raw: bytes) -> None:
            if out_path:
                dest = pathlib.Path(out_path).expanduser()
                dest.write_bytes(raw)
                _emit_written_summary(len(raw))
            else:
                sys.stdout.buffer.write(raw)
                sys.stdout.buffer.flush()

        try:
            rc = c.stream_interruptible(
                method,
                args.path,
                payload=payload,
                headers=extra_headers,
                timeout=timeout,
                on_sse=_on_sse,
                on_ndjson=_on_ndjson,
                on_json=_on_json,
                on_binary=_on_binary,
                allow_internal=allow_internal,
            )
        finally:
            if stream_fh[0] is not None:
                try:
                    stream_fh[0].close()
                except OSError:
                    pass
        if out_path and stream_fh[0] is not None and rc == _client.EXIT_OK:
            _emit_written_summary(stream_bytes[0])
        return rc
    except OSError as exc:
        return _emit_error(
            _client.EngineClientError(
                f"I/O error writing output: {exc}",
                exit_code=_client.EXIT_ERROR,
                code="output_write_failed",
            ),
            as_json=as_json,
        )
    except _client.EngineClientError as exc:
        return _emit_error(exc, as_json=as_json)


# --- Parser construction ---------------------------------------------------


def _make_common_parent() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--home", default=argparse.SUPPRESS, help="desktop data directory override")
    p.add_argument("--port", type=int, default=argparse.SUPPRESS, help="loopback engine port override")
    p.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="emit machine-readable JSON/NDJSON")
    p.add_argument("--format", choices=["auto", "text", "json"], default=argparse.SUPPRESS, help="output format")
    p.add_argument("--timeout", type=float, default=argparse.SUPPRESS, help="request timeout in seconds")
    return p


def build_parser(*, bindings: Optional[Mapping[str, Callable[..., int]]] = None) -> argparse.ArgumentParser:
    bind = bindings or {}
    fn_engine_start = bind.get("cmd_engine_start", cmd_engine_start)
    fn_engine_health = bind.get("cmd_engine_health", cmd_engine_health)
    fn_engine_stop = bind.get("cmd_engine_stop", cmd_engine_stop)
    fn_chat = bind.get("cmd_chat", cmd_chat)
    fn_chats = bind.get("cmd_chats", cmd_chats)
    fn_approve = bind.get("cmd_approve", cmd_approve)
    fn_doctor = bind.get("cmd_doctor", cmd_doctor)
    fn_settings = bind.get("cmd_settings", cmd_settings)
    fn_logs = bind.get("cmd_logs", cmd_logs)
    fn_computer = bind.get("cmd_computer", cmd_computer)
    fn_api = bind.get("cmd_api", cmd_api)

    common = _make_common_parent()

    p = argparse.ArgumentParser(
        prog="praisonai-desktop",
        description="Drive and inspect the PraisonAI Desktop engine from the command line.",
        epilog="Desktop shell commands:\n  praisonai-desktop open  Launch or focus the desktop app window",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--home", default=None, help="desktop data directory override")
    p.add_argument("--port", type=int, default=None, help="loopback engine port override")
    p.add_argument("--json", action="store_true", default=False, help="emit machine-readable JSON/NDJSON")
    p.add_argument("--format", choices=["auto", "text", "json"], default="text", help="output format")
    p.add_argument("--timeout", type=float, default=None, help="request timeout in seconds")
    p.add_argument("-V", "--version", action="store_true", default=False, help="print desktop CLI version and exit")

    sub = p.add_subparsers(dest="cmd")

    # engine
    engine = sub.add_parser("engine", parents=[common], help="start, inspect, or stop the engine")
    engine_sub = engine.add_subparsers(dest="engine_cmd", required=True)
    e_start = engine_sub.add_parser("start", parents=[common], help="run the engine and print its port")
    e_start.add_argument("--python", default=None, help="explicit Python interpreter for engine")
    e_start.add_argument("--detach", action="store_true", help="wait for ready port then return immediately")
    e_start.set_defaults(func=fn_engine_start)

    e_health = engine_sub.add_parser("health", parents=[common], help="show a running engine's health")
    e_health.add_argument("--no-auth-check", action="store_true", help="skip authenticated probe")
    e_health.set_defaults(func=fn_engine_health)

    e_stop = engine_sub.add_parser("stop", parents=[common], help="stop a PID-verified local engine")
    e_stop.set_defaults(func=fn_engine_stop)

    # chat
    chat = sub.add_parser("chat", parents=[common], help="run one turn against a running engine")
    chat.add_argument("prompt", nargs="?", default=None, help="prompt text (omit or '-' to read from stdin)")
    chat.add_argument("--chat-id", default="cli")
    chat.add_argument("--no-tools", action="store_true")
    chat.add_argument("--approve", action="store_true", help="allow tool approval prompts (single-turn allow)")
    chat.add_argument("--yes", "-y", action="store_true", help="alias for --approve")
    chat.add_argument("--non-interactive", action="store_true", help="deny approvals without prompting")
    chat.add_argument("--knowledge", action="store_true", help="enable Desktop Knowledge context for this turn")
    chat.add_argument("--attach", action="append", default=[], help="attach a local file path or URL (repeatable)")
    chat.set_defaults(func=fn_chat)

    # chats
    chats = sub.add_parser("chats", parents=[common], help="list, inspect, search, or delete chat transcripts")
    chats_sub = chats.add_subparsers(dest="chats_cmd", required=True)
    chats_list = chats_sub.add_parser("list", parents=[common], help="list saved conversations")
    chats_list.set_defaults(func=fn_chats)
    chats_show = chats_sub.add_parser("show", parents=[common], help="show a conversation transcript")
    chats_show.add_argument("chat_id")
    chats_show.add_argument("--raw", action="store_true", help="include regenerated assistant versions")
    chats_show.set_defaults(func=fn_chats)
    chats_del = chats_sub.add_parser("delete", parents=[common], help="delete a conversation")
    chats_del.add_argument("chat_id")
    chats_del.set_defaults(func=fn_chats)
    chats_search = chats_sub.add_parser("search", parents=[common], help="full-text search conversations")
    chats_search.add_argument("query")
    chats_search.set_defaults(func=fn_chats)

    # approve
    appr = sub.add_parser("approve", parents=[common], help="resolve a pending chat tool approval")
    appr.add_argument("approval_id")
    appr_grp = appr.add_mutually_exclusive_group(required=True)
    appr_grp.add_argument("--allow", action="store_true")
    appr_grp.add_argument("--deny", action="store_true")
    appr.set_defaults(func=fn_approve)

    # doctor
    doctor = sub.add_parser("doctor", parents=[common], help="check installed versions vs required floors")
    doctor.set_defaults(func=fn_doctor)

    # settings
    settings = sub.add_parser("settings", parents=[common], help="read or update desktop settings")
    settings_sub = settings.add_subparsers(dest="settings_cmd", required=True)
    s_get = settings_sub.add_parser("get", parents=[common], help="show redacted settings")
    s_get.set_defaults(func=fn_settings)
    s_set = settings_sub.add_parser("set", parents=[common], help="update a setting key")
    s_set.add_argument("key")
    s_set.add_argument("value", nargs="?", default=None)
    s_set.add_argument("--value-stdin", action="store_true", help="read value from stdin (safe for secrets)")
    s_set.add_argument("--raw-string", action="store_true", help="do not coerce bool/number/JSON")
    s_set.set_defaults(func=fn_settings)

    # logs
    logs = sub.add_parser("logs", parents=[common], help="print scrubbed desktop engine logs")
    logs.add_argument("--tail", type=int, default=100, help="number of recent log lines")
    logs.set_defaults(func=fn_logs)

    # computer (7 first-class verbs + cancel alias)
    comp = sub.add_parser("computer", parents=[common], help="inspect and drive live Computer Use & Voice")
    comp_sub = comp.add_subparsers(dest="computer_cmd", required=True)

    c_doc = comp_sub.add_parser("doctor", parents=[common], help="hardware profile, VLM recommendation & Ollama status")
    c_doc.add_argument("--diagnostics", action="store_true", help="full scrubbed diagnostic snapshot")
    c_doc.set_defaults(func=fn_computer)

    c_perm = comp_sub.add_parser("permissions", parents=[common], help="OS Screen Recording, Accessibility & Mic TCC states")
    c_perm_act = c_perm.add_mutually_exclusive_group()
    c_perm_act.add_argument(
        "--request",
        dest="request_kind",
        choices=["screen_recording", "accessibility"],
        default=None,
        help="trigger native OS permission prompt/settings for screen_recording or accessibility",
    )
    c_perm_act.add_argument(
        "--reset",
        dest="reset_kind",
        choices=["screen_recording", "accessibility", "microphone", "all"],
        default=None,
        help="reset macOS TCC permission entry (tccutil reset) for stale/ad-hoc builds",
    )
    c_perm_act.add_argument(
        "--open-settings",
        dest="open_settings",
        choices=["screen_recording", "accessibility", "microphone"],
        default=None,
        help="open the OS privacy settings pane for a permission",
    )
    c_perm.set_defaults(func=fn_computer)

    c_stat = comp_sub.add_parser("status", parents=[common], help="live Computer Use runtime status")
    c_stat.set_defaults(func=fn_computer)

    c_sess = comp_sub.add_parser("session", parents=[common], help="inspect or control Computer Use session lifecycle")
    c_sess.add_argument("session_action", nargs="?", choices=["show", "start", "pause", "resume", "stop", "set"], default="show")
    c_sess.add_argument("--mode", choices=["guide", "review", "drive", "dry-run"], default=None)
    c_sess.add_argument("--target", choices=["host", "docker", "lume"], default=None)
    c_sess.add_argument("--scope", action="append", default=None, help="restrict to app name (repeatable)")
    c_sess_lo = c_sess.add_mutually_exclusive_group()
    c_sess_lo.add_argument("--local-only", dest="local_only", action="store_true", default=None)
    c_sess_lo.add_argument("--no-local-only", dest="local_only", action="store_false", default=None)
    c_sess.set_defaults(func=fn_computer)

    c_task = comp_sub.add_parser("task", parents=[common], help="run a vision-guided Computer Use task (SSE)")
    c_task.add_argument("goal", nargs="?", default="")
    c_task.add_argument("--mode", choices=["guide", "review", "drive", "dry-run"], default=None)
    c_task.add_argument("--max-steps", type=int, default=None)
    c_task.add_argument("--model", default=None)
    c_task.add_argument("--target", choices=["host", "docker", "lume"], default=None)
    c_task.add_argument("--scope", action="append", default=None)
    c_task_lo = c_task.add_mutually_exclusive_group()
    c_task_lo.add_argument("--local-only", dest="local_only", action="store_true", default=None)
    c_task_lo.add_argument("--no-local-only", dest="local_only", action="store_false", default=None)
    c_task.add_argument("--allow-drive", action="store_true", help="confirm live OS input in non-interactive --mode drive")
    c_task.add_argument("--cancel", action="store_true", help="cancel active task instead of starting one")
    c_task.add_argument("--task-id", default=None, help="task ID when cancelling")
    c_task.set_defaults(func=fn_computer)

    c_cancel = comp_sub.add_parser("cancel", parents=[common], help="cancel active Computer Use task")
    c_cancel.add_argument("--task-id", default=None)
    c_cancel.set_defaults(func=fn_computer)

    c_voice = comp_sub.add_parser("voice", parents=[common], help="control live Desktop Voice duplex")
    c_voice_sub = c_voice.add_subparsers(dest="voice_action", required=True)
    cv_st = c_voice_sub.add_parser("status", parents=[common], help="show voice status")
    cv_st.set_defaults(func=fn_computer)
    cv_start = c_voice_sub.add_parser("start", parents=[common], help="start voice session")
    cv_start.add_argument("--voice-mode", choices=["hands-free", "ptt", "push-to-talk"], default="hands-free")
    cv_start.add_argument("--mode", choices=["guide", "review", "drive", "dry-run"], default=None)
    cv_start.add_argument("--follow", action="store_true", help="stream voice events until Ctrl+C")
    cv_start.add_argument("--keep-running", action="store_true", help="keep voice running after Ctrl+C")
    cv_start.set_defaults(func=fn_computer)
    cv_stop = c_voice_sub.add_parser("stop", parents=[common], help="stop voice session")
    cv_stop.set_defaults(func=fn_computer)
    cv_ptt = c_voice_sub.add_parser("ptt", parents=[common], help="toggle push-to-talk")
    cv_ptt.add_argument("ptt_state", choices=["on", "off"])
    cv_ptt.set_defaults(func=fn_computer)
    cv_ev = c_voice_sub.add_parser("events", parents=[common], help="stream voice events (SSE)")
    cv_ev.add_argument("--once", action="store_true", help="emit current state snapshot and exit")
    cv_ev.set_defaults(func=fn_computer)

    c_runs = comp_sub.add_parser("runs", parents=[common], help="list, replay, or purge Computer Use runs")
    c_runs_sub = c_runs.add_subparsers(dest="runs_action", required=True)
    cr_ls = c_runs_sub.add_parser("list", parents=[common], help="list recorded runs")
    cr_ls.add_argument("--query", "-q", default=None)
    cr_ls.add_argument("--limit", type=int, default=50)
    cr_ls.set_defaults(func=fn_computer)
    cr_rep = c_runs_sub.add_parser("replay", parents=[common], help="dump run replay trace as JSON")
    cr_rep.add_argument("run_id")
    cr_rep.set_defaults(func=fn_computer)
    cr_del = c_runs_sub.add_parser("delete", parents=[common], help="purge recorded runs")
    cr_del.add_argument("--all", action="store_true", help="delete all recorded runs")
    cr_del.add_argument("--retention", default=None, help="apply retention window")
    cr_del.set_defaults(func=fn_computer)

    # api (generic authenticated loopback escape hatch for all 99 engine routes)
    api = sub.add_parser("api", parents=[common], help="call any authenticated Desktop engine HTTP/SSE route")
    api.add_argument("method", help="HTTP method (GET, POST, PUT, DELETE)")
    api.add_argument("path", help="Engine route path starting with '/' (e.g. /computer/doctor)")
    api.add_argument("-d", "--data", default=None, help="JSON body, '-' for stdin, or '@file'")
    api.add_argument("--sse", action="store_true", help="request text/event-stream via Accept header")
    api.add_argument("-o", "--output", default=None, help="write response body/stream to file")
    api.add_argument("-H", "--header", action="append", default=[], help="extra header 'Key: Value' (repeatable)")
    api.add_argument("--allow-internal", action="store_true", help="allow internal shell-only routes")
    api.set_defaults(func=fn_api)

    return p


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    parser_builder: Optional[Callable[[], argparse.ArgumentParser]] = None,
) -> int:
    parser = parser_builder() if parser_builder is not None else build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "version", False):
        ver = _read_desktop_version()
        if _wants_json(args):
            _emit_json({"name": "praisonai-desktop", "version": ver})
        else:
            print(f"praisonai-desktop {ver}")
        return _client.EXIT_OK
    func = getattr(args, "func", None)
    if not callable(func):
        parser.print_help()
        return _client.EXIT_USAGE
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
