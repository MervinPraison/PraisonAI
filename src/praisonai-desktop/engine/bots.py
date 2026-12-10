"""Manage Telegram/Slack channel bots and the multi-bot gateway from Desktop.

Subprocess lifecycle mirrors training.py: one supervisor, persisted state,
ring-buffer logs, start_new_session so stop() can reach the process group.
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import MutableMapping

SUPPORTED_PLATFORMS = frozenset({"telegram", "slack", "discord"})
MAX_LOG_LINES = 400
RUNNING = "running"
STOPPED = "stopped"
ERROR = "error"


def _quiet_spawn_kwargs() -> dict:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags} if flags else {}


def _praison_env_path() -> pathlib.Path:
    return pathlib.Path.home() / ".praisonai" / ".env"


def resolve_praison_python(fallback: str | None = None) -> str:
    """Return the PraisonAI venv interpreter for gateway/bot subprocesses.

    The desktop engine often runs under a bare ``uv`` python while PraisonAI and
    its channel deps (``python-telegram-bot``, etc.) live in
    ``%APPDATA%\\PraisonAI\\venv``. Spawning with ``sys.executable`` then starts
    a second, broken gateway beside the venv one.
    """
    candidates: list[pathlib.Path] = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        candidates.append(
            pathlib.Path(appdata) / "PraisonAI" / "venv" / "Scripts" / "python.exe"
        )
    candidates.append(pathlib.Path.home() / ".praisonai" / "venv" / "bin" / "python")
    candidates.append(pathlib.Path.home() / ".praisonai" / "venv" / "Scripts" / "python.exe")
    for path in candidates:
        if path.is_file():
            return str(path)
    return fallback or sys.executable


def _is_credential_env_key(key: str) -> bool:
    return key.endswith(("_TOKEN", "_API_KEY", "_KEY"))


def load_dotenv_file(
    path: pathlib.Path, *, environ: MutableMapping[str, str] | None = None,
) -> None:
    """Load KEY=VALUE lines into the given mapping or os.environ.

    Fills missing keys and replaces empty inherited placeholders (common when
    the desktop shell exports ``TELEGRAM_BOT_TOKEN=`` without a value).

    Credential keys from ``~/.praisonai/.env`` always win over stale values
    inherited from the desktop parent process.
    """
    if not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return
    environ = os.environ if environ is None else environ
    force_credentials = path.resolve() == _praison_env_path().resolve()
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not key:
            continue
        if force_credentials and _is_credential_env_key(key):
            environ[key] = value
        elif not environ.get(key, "").strip():
            environ[key] = value


_TOKEN_REF_FIELDS = ("token_ref", "app_token_ref")
_MASKED_TOKEN_REF = "***"


def resolve_token_ref(ref: str) -> str:
    """Resolve env:VAR references used in channel configs."""
    ref = (ref or "").strip()
    if ref.startswith("env:"):
        return os.environ.get(ref[4:].strip(), "")
    return ref


def channel_health(status: dict) -> str:
    """One status chip for a channel: running, error, needs_token or stopped."""
    if status.get("state") == RUNNING:
        return RUNNING
    if status.get("state") == ERROR or status.get("error"):
        return ERROR
    if not status.get("token_set") or status.get("app_token_set") is False:
        return "needs_token"
    return STOPPED


def platform_catalog() -> list[dict]:
    """Guided setup cards, read lazily from praisonai-bot's onboarding wizard.

    Reports only whether each credential env var is set, never its value.
    Platforms the wizard knows but Desktop cannot run are listed with
    ``desktop_supported: False`` so the UI can point at ``praisonai onboard``.
    """
    configured = dict(os.environ)
    load_dotenv_file(_praison_env_path(), environ=configured)
    try:
        from praisonai_bot.cli.features.onboard import PLATFORMS as wizard
    except Exception:  # noqa: BLE001 - praisonai-bot absent from this interpreter
        wizard = {}
    cards = []
    for plat in sorted(set(wizard) | SUPPORTED_PLATFORMS):
        info = wizard.get(plat) or {}
        names = [info.get("token_env") or f"{plat.upper()}_BOT_TOKEN", *(info.get("extra_env") or {})]
        if plat == "slack" and "SLACK_APP_TOKEN" not in names:
            names.append("SLACK_APP_TOKEN")
        help_text = str(info.get("token_help") or "")
        url = re.search(r"https?://\S+", help_text)
        env = [{"name": n, "set": bool(configured.get(n, "").strip())} for n in names]
        cards.append({
            "platform": plat,
            "name": info.get("name") or plat.title(),
            "desktop_supported": plat in SUPPORTED_PLATFORMS,
            "token_help": help_text,
            "doc_url": url.group(0) if url else None,
            "user_id_help": info.get("user_id_help") or "",
            "env": env,
            "ready": all(e["set"] for e in env),
        })
    return cards


def _yaml_token(key: str, token_ref: str) -> str:
    """YAML token line: write the resolved secret when available."""
    resolved = resolve_token_ref(token_ref)
    if resolved:
        return f"{key}: {json.dumps(resolved)}"
    var = token_ref[4:].strip() if token_ref.startswith("env:") else (token_ref or "TOKEN")
    return f'{key}: "${{{var}}}"'


def _default_agent_block(model: str = "gpt-4o-mini") -> dict:
    return {
        "name": "Desktop Assistant",
        "instructions": "You are a helpful assistant. Reply briefly and clearly.",
        "llm": model or "gpt-4o-mini",
    }


class _ProcessHandle:
    def __init__(self, name: str, log_path: pathlib.Path):
        self.name = name
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.log_lines: collections.deque = collections.deque(maxlen=MAX_LOG_LINES)
        self.error: str | None = None
        self.started_at: float | None = None
        self._reader: threading.Thread | None = None

    def _read_loop(self) -> None:
        if not self.proc or not self.proc.stdout:
            return
        try:
            for line in self.proc.stdout:
                text = line.rstrip("\n")
                self.log_lines.append(text)
                try:
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(line)
                except OSError:
                    pass
        except Exception:  # noqa: BLE001
            pass

    def start(self, argv: list[str], env: dict[str, str], cwd: pathlib.Path) -> None:
        self.stop()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.log_path.write_text("", encoding="utf-8")
        except OSError:
            pass
        try:
            self.proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
                **_quiet_spawn_kwargs(),
            )
        except OSError as exc:
            self.error = str(exc)
            self.proc = None
            return
        self.error = None
        self.started_at = time.time()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> bool:
        if not self.alive():
            self.proc = None
            return False
        proc = self.proc
        assert proc is not None
        try:
            if sys.platform.startswith("win"):
                proc.terminate()
            else:
                os.killpg(os.getpgid(proc.pid), subprocess.signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
        self.proc = None
        return True

    def summary(self) -> dict:
        alive = self.alive()
        state = RUNNING if alive else (ERROR if self.error else STOPPED)
        return {
            "name": self.name,
            "state": state,
            "pid": self.proc.pid if alive and self.proc else None,
            "error": self.error,
            "started_at": self.started_at,
            "log_tail": list(self.log_lines)[-80:],
        }


class BotSupervisor:
    """Channel bots + optional gateway, persisted under the desktop data dir."""

    def __init__(self, home: pathlib.Path, python: str, *, model: str = "gpt-4o-mini"):
        self.home = home
        self.python = resolve_praison_python(python)
        self.model = model
        self.root = home / "bots"
        self.config_dir = self.root / "configs"
        self.channels_path = self.root / "channels.json"
        self.gateway_config = self.root / "gateway.yaml"
        self.gateway_log = self.root / "gateway.log"
        # RLock: delete_channel -> stop_channel and start_gateway -> gateway_status
        # re-enter the same supervisor while holding the lock.
        self._lock = threading.RLock()
        self._channels: list[dict] = []
        self._gateway = _ProcessHandle("gateway", self.gateway_log)
        self._bots: dict[str, _ProcessHandle] = {}
        self.root.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        load_dotenv_file(pathlib.Path.home() / ".praisonai" / ".env")
        self._load_channels()
        self._reconcile()

    def _load_channels(self) -> None:
        try:
            data = json.loads(self.channels_path.read_text(encoding="utf-8"))
            self._channels = data if isinstance(data, list) else []
        except (OSError, ValueError, json.JSONDecodeError):
            self._channels = []

    def _save_channels(self) -> None:
        self.channels_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.channels_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._channels, indent=2), encoding="utf-8")
        os.replace(tmp, self.channels_path)

    def _find(self, channel_id: str) -> dict | None:
        for ch in self._channels:
            if ch.get("id") == channel_id:
                return ch
        return None

    def _bot_handle(self, channel_id: str) -> _ProcessHandle:
        if channel_id not in self._bots:
            log_path = self.root / f"channel-{channel_id}.log"
            self._bots[channel_id] = _ProcessHandle(channel_id, log_path)
        return self._bots[channel_id]

    def _channel_status(self, ch: dict) -> dict:
        handle = self._bots.get(ch["id"])
        proc = handle.proc if handle else None
        exit_code = proc.poll() if proc is not None else None
        out = dict(ch)
        out.setdefault("state", STOPPED)
        out["pid"] = None
        if proc is not None and exit_code is None:
            out.update(state=RUNNING, pid=proc.pid)
        elif exit_code:
            out.update(state=ERROR, error=f"Bot exited with code {exit_code}")
        elif out["state"] == RUNNING:
            out["state"] = STOPPED
        token_ref = ch.get("token_ref") or ""
        out["token_set"] = bool(resolve_token_ref(token_ref))
        if ch.get("platform") == "slack":
            app_ref = ch.get("app_token_ref") or "env:SLACK_APP_TOKEN"
            out["app_token_set"] = bool(resolve_token_ref(app_ref))
        for key in _TOKEN_REF_FIELDS:
            ref = str(out.get(key) or "").strip()
            if ref and not ref.startswith("env:"):
                out[key] = _MASKED_TOKEN_REF
        out["health"] = channel_health(out)
        return out

    def list_channels(self) -> list[dict]:
        with self._lock:
            return [self._channel_status(ch) for ch in self._channels]

    def add_channel(self, payload: dict) -> dict:
        platform = str(payload.get("platform") or "").strip().lower()
        if platform not in SUPPORTED_PLATFORMS:
            raise ValueError(f"platform must be one of: {', '.join(sorted(SUPPORTED_PLATFORMS))}")
        name = str(payload.get("name") or platform.title()).strip()
        token_ref = str(payload.get("token_ref") or "").strip()
        if not token_ref:
            token_ref = f"env:{platform.upper()}_BOT_TOKEN" if platform != "slack" else "env:SLACK_BOT_TOKEN"
        entry = {
            "id": uuid.uuid4().hex[:12],
            "platform": platform,
            "name": name,
            "token_ref": token_ref,
            "unknown_user_policy": payload.get("unknown_user_policy") or "allow",
            "state": STOPPED,
        }
        if platform == "slack":
            entry["app_token_ref"] = str(payload.get("app_token_ref") or "env:SLACK_APP_TOKEN").strip()
        with self._lock:
            self._channels.append(entry)
            self._save_channels()
            return self._channel_status(entry)

    def update_channel(self, channel_id: str, updates: dict) -> dict:
        with self._lock:
            ch = self._find(channel_id)
            if not ch:
                raise ValueError("no such channel")
            handle = self._bots.get(channel_id)
            if handle and handle.alive():
                raise RuntimeError("stop the channel before editing")
            for key in ("name", *_TOKEN_REF_FIELDS, "unknown_user_policy"):
                if updates.get(key) is None:
                    continue
                value = str(updates[key]).strip()
                if key not in _TOKEN_REF_FIELDS or value != _MASKED_TOKEN_REF:
                    ch[key] = value
            self._save_channels()
            return self._channel_status(ch)

    def delete_channel(self, channel_id: str) -> bool:
        with self._lock:
            self.stop_channel(channel_id)
            before = len(self._channels)
            self._channels = [c for c in self._channels if c.get("id") != channel_id]
            self._save_channels()
            cfg = self.config_dir / f"{channel_id}.yaml"
            try:
                cfg.unlink(missing_ok=True)
            except OSError:
                pass
            return len(self._channels) < before

    def _build_env(self) -> dict[str, str]:
        # Re-read ~/.praisonai/.env on every spawn so gateway/bot subprocesses
        # see tokens even when the engine inherited empty env placeholders.
        dotenv = pathlib.Path.home() / ".praisonai" / ".env"
        load_dotenv_file(dotenv)
        env = dict(os.environ)
        # Empty inherited placeholders block praisonai gateway from loading
        # ~/.praisonai/.env (it skips keys already in os.environ).
        for key in list(env):
            if key.endswith(("_TOKEN", "_API_KEY", "_KEY")) and not str(env.get(key) or "").strip():
                env.pop(key, None)
        env["PRAISONAI_ENV_FILE"] = str(dotenv)
        return env

    def _write_bot_yaml(self, ch: dict) -> pathlib.Path:
        platform = ch["platform"]
        token_ref = ch.get("token_ref") or ""
        token = resolve_token_ref(token_ref)
        if not token:
            var = token_ref[4:] if token_ref.startswith("env:") else token_ref
            raise ValueError(f"token not set ({var or 'missing'})")
        lines = [
            f"platform: {platform}",
            _yaml_token("token", token_ref),
            f"unknown_user_policy: {ch.get('unknown_user_policy') or 'allow'}",
            "agent:",
            f"  name: \"{ _default_agent_block(self.model)['name'] }\"",
            f"  instructions: \"{ _default_agent_block(self.model)['instructions'] }\"",
            f"  llm: \"{self.model}\"",
        ]
        if platform == "slack":
            app_ref = ch.get("app_token_ref") or "env:SLACK_APP_TOKEN"
            var = app_ref[4:].strip() if app_ref.startswith("env:") else "SLACK_APP_TOKEN"
            if not resolve_token_ref(app_ref):
                raise ValueError(f"app token not set ({var})")
            lines.insert(3, _yaml_token("app_token", app_ref))
        path = self.config_dir / f"{ch['id']}.yaml"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def start_channel(self, channel_id: str) -> dict:
        with self._lock:
            ch = self._find(channel_id)
            if not ch:
                raise ValueError("no such channel")
            if self._gateway.alive():
                raise RuntimeError("stop the gateway before starting an individual bot (one poller per token)")
            handle = self._bot_handle(channel_id)
            if handle.alive():
                return self._channel_status(ch)
            env = self._build_env()
            yaml_path = self._write_bot_yaml(ch)
            argv = [self.python, "-m", "praisonai", "bot", "start", "--config", str(yaml_path)]
            handle.start(argv, env, self.config_dir)
            if not handle.alive():
                ch["state"] = ERROR
                ch["error"] = handle.error or "bot failed to start"
                self._save_channels()
                raise RuntimeError(ch["error"])
            ch["state"] = RUNNING
            ch.pop("error", None)
            self._save_channels()
            return self._channel_status(ch)

    def stop_channel(self, channel_id: str) -> dict:
        with self._lock:
            ch = self._find(channel_id)
            if not ch:
                raise ValueError("no such channel")
            handle = self._bot_handle(channel_id)
            handle.stop()
            ch["state"] = STOPPED
            ch.pop("error", None)
            self._save_channels()
            return self._channel_status(ch)

    def _default_token_ref(self, ch: dict) -> str:
        plat = ch.get("platform") or ""
        if plat == "slack":
            return ch.get("token_ref") or "env:SLACK_BOT_TOKEN"
        if plat == "discord":
            return ch.get("token_ref") or "env:DISCORD_BOT_TOKEN"
        return ch.get("token_ref") or "env:TELEGRAM_BOT_TOKEN"

    def _write_gateway_yaml(self, port: int = 8765) -> None:
        load_dotenv_file(pathlib.Path.home() / ".praisonai" / ".env")
        agents = {
            "default": _default_agent_block(self.model),
        }
        channels_block: dict = {}
        for ch in self._channels:
            plat = ch["platform"]
            if plat == "telegram":
                ref = self._default_token_ref(ch)
                channels_block["telegram"] = {
                    "token": resolve_token_ref(ref) or ref,
                    "unknown_user_policy": ch.get("unknown_user_policy") or "allow",
                    "routing": {"dm": "default", "default": "default"},
                }
            elif plat == "slack":
                token_ref = ch.get("token_ref") or "env:SLACK_BOT_TOKEN"
                app_ref = ch.get("app_token_ref") or "env:SLACK_APP_TOKEN"
                channels_block["slack"] = {
                    "token": resolve_token_ref(token_ref) or token_ref,
                    "app_token": resolve_token_ref(app_ref) or app_ref,
                    "unknown_user_policy": ch.get("unknown_user_policy") or "allow",
                    "routing": {"dm": "default", "channel": "default", "default": "default"},
                }
            elif plat == "discord":
                token_ref = ch.get("token_ref") or "env:DISCORD_BOT_TOKEN"
                channels_block["discord"] = {
                    "token": resolve_token_ref(token_ref) or token_ref,
                    "unknown_user_policy": ch.get("unknown_user_policy") or "allow",
                    "routing": {"dm": "default", "default": "default"},
                }
        text = (
            "# Generated by PraisonAI Desktop\n"
            "gateway:\n"
            f'  host: "127.0.0.1"\n'
            f"  port: {port}\n\n"
            "agents:\n"
            "  default:\n"
            f"    name: \"Desktop Assistant\"\n"
            f"    instructions: \"You are a helpful assistant. Reply briefly.\"\n"
            f"    llm: \"{self.model}\"\n\n"
            "channels:\n"
        )
        for plat, cfg in channels_block.items():
            text += f"  {plat}:\n"
            for k, v in cfg.items():
                if isinstance(v, dict):
                    text += f"    {k}:\n"
                    for sk, sv in v.items():
                        text += f"      {sk}: \"{sv}\"\n"
                else:
                    text += f"    {k}: {json.dumps(str(v))}\n"
        self.gateway_config.write_text(text, encoding="utf-8")

    def _patch_gateway_unknown_user_policies(self) -> None:
        """Re-apply allow policies after PraisonAI migrates gateway.yaml on start."""
        path = self.gateway_config
        if not path.is_file():
            return
        text = path.read_text(encoding="utf-8")
        changed = False
        for ch in self._channels:
            plat = ch["platform"]
            policy = ch.get("unknown_user_policy") or "allow"
            pat = rf"(  {re.escape(plat)}:\n(?:    .+\n)*?)(?=  \w+:|config_version:|\Z)"
            match = re.search(pat, text)
            if not match:
                continue
            block = match.group(1)
            if "unknown_user_policy:" in block:
                new_block = re.sub(
                    r"unknown_user_policy:\s*\S+",
                    f"unknown_user_policy: {policy}",
                    block,
                )
            else:
                lines = block.splitlines(keepends=True)
                insert_at = 1
                for i, line in enumerate(lines[1:], 1):
                    if line.strip().startswith(("token:", "app_token:")):
                        insert_at = i + 1
                lines.insert(insert_at, f"    unknown_user_policy: {policy}\n")
                new_block = "".join(lines)
            if new_block != block:
                text = text[: match.start(1)] + new_block + text[match.end(1) :]
                changed = True
        if changed:
            path.write_text(text, encoding="utf-8")

    def _deferred_patch_gateway_policies(self) -> None:
        def _run() -> None:
            time.sleep(4)
            with self._lock:
                if not self._gateway.alive():
                    return
                self._patch_gateway_unknown_user_policies()

        threading.Thread(target=_run, daemon=True).start()

    def gateway_status(self) -> dict:
        with self._lock:
            alive = self._gateway.alive()
            return {
                "state": RUNNING if alive else STOPPED,
                "pid": self._gateway.proc.pid if alive and self._gateway.proc else None,
                "port": 8765,
                "config_path": str(self.gateway_config),
                "log_tail": list(self._gateway.log_lines)[-80:],
                "channels_configured": len(self._channels),
            }

    def start_gateway(self, port: int = 8765) -> dict:
        with self._lock:
            load_dotenv_file(pathlib.Path.home() / ".praisonai" / ".env")
            for ch in self._channels:
                handle = self._bots.get(ch["id"])
                if handle and handle.alive():
                    raise RuntimeError("stop individual channel bots before starting the gateway")
            if not self._channels:
                raise ValueError("add at least one channel before starting the gateway")
            for ch in self._channels:
                if ch["platform"] == "telegram" and not resolve_token_ref(self._default_token_ref(ch)):
                    raise ValueError("TELEGRAM_BOT_TOKEN is not set in ~/.praisonai/.env")
                if ch["platform"] == "slack":
                    if not resolve_token_ref(self._default_token_ref(ch)):
                        raise ValueError("SLACK_BOT_TOKEN is not set in ~/.praisonai/.env")
                    if not resolve_token_ref(ch.get("app_token_ref") or "env:SLACK_APP_TOKEN"):
                        raise ValueError("SLACK_APP_TOKEN is not set in ~/.praisonai/.env")
                if ch["platform"] == "discord":
                    if not resolve_token_ref(self._default_token_ref(ch)):
                        raise ValueError("DISCORD_BOT_TOKEN is not set in ~/.praisonai/.env")
            if self._gateway.alive():
                return self.gateway_status()
            self._write_gateway_yaml(port)
            argv = [
                self.python,
                "-m",
                "praisonai",
                "gateway",
                "start",
                "--config",
                str(self.gateway_config),
                # Desktop loads tokens from ~/.praisonai/.env; preflight often
                # false-fails when the shell inherited empty TOKEN= placeholders.
                "--no-preflight",
            ]
            self._gateway.start(argv, self._build_env(), self.root)
            if not self._gateway.alive():
                err = self._gateway.error or "gateway failed to start"
                raise RuntimeError(err)
            self._deferred_patch_gateway_policies()
            return self.gateway_status()

    def stop_gateway(self) -> dict:
        with self._lock:
            self._gateway.stop()
            return self.gateway_status()

    def logs(self, target: str) -> dict:
        with self._lock:
            if target == "gateway":
                return {"target": "gateway", "lines": list(self._gateway.log_lines)}
            handle = self._bots.get(target)
            if not handle:
                raise ValueError("no such target")
            return {"target": target, "lines": list(handle.log_lines)}

    def _reconcile(self) -> None:
        """Mark stale running states stopped after engine restart."""
        changed = False
        for ch in self._channels:
            if ch.get("state") == RUNNING:
                ch["state"] = STOPPED
                changed = True
        if changed:
            self._save_channels()
