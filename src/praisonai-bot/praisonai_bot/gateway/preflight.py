"""Gateway preflight helpers — probes, shell wiring, and offline turn tests.

Shared by ``praisonai gateway doctor``, ``praisonai gateway test``, and
``praisonai doctor bots`` so probe/turn logic lives in one place (not the CLI
module).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from praisonai_bot.bots._config_compose import load_composed_yaml, load_config_to_run
from praisonai_bot.gateway.port_utils import local_endpoint

logger = logging.getLogger(__name__)


@dataclass
class ShellReadinessResult:
    """Outcome of offline shell wiring validation."""

    ok: bool
    message: str
    issues: List[str] = field(default_factory=list)


def load_channels_mapping(config_path: str) -> dict:
    """Load the ``channels`` mapping from a gateway/bot YAML file."""

    cfg = load_config_to_run(config_path) or {}
    return cfg.get("channels") or {}


def resolve_gateway_endpoint(config_path: str) -> Tuple[str, int]:
    """Resolve ``(host, port)`` from config and ``GATEWAY_PORT`` env."""

    cfg = load_composed_yaml(config_path) or {}
    gateway_cfg = cfg.get("gateway") or {}
    host = str(gateway_cfg.get("host") or "127.0.0.1")
    raw_port = gateway_cfg.get("port")
    if raw_port is None:
        raw_port = os.environ.get("GATEWAY_PORT", "8765")
    try:
        port = int(raw_port)
    except (TypeError, ValueError):
        port = 8765
    return host, port


def probe_results_to_dict(results: dict) -> dict:
    """JSON-serializable per-channel probe payload."""
    return {
        name: r.to_dict() if hasattr(r, "to_dict") else vars(r)
        for name, r in results.items()
    }


def resolve_env_token(value):
    """Resolve a credential input to its value for probing."""
    if isinstance(value, dict) and "source" in value and "id" in value:
        try:
            from praisonaiagents.secrets import resolve_secret

            result = resolve_secret(value)
            return result.value or ""
        except Exception:  # pragma: no cover — defensive
            return ""
    if isinstance(value, str) and "${" in value:
        from praisonai_bot.gateway.server import WebSocketGateway

        return WebSocketGateway._substitute_env_vars(value)
    return value


def apply_probe_ca_bundle() -> None:
    """Point the probe HTTP client at a custom CA bundle if configured."""
    preferred = os.environ.get("PRAISONAI_SSL_CA_BUNDLE")
    ca_bundle = (
        preferred
        or os.environ.get("REQUESTS_CA_BUNDLE")
        or os.environ.get("SSL_CERT_FILE")
    )
    if not ca_bundle:
        return

    if not os.path.exists(ca_bundle):
        print(
            f"Warning: CA bundle path '{ca_bundle}' does not exist — "
            "SSL_CERT_FILE / REQUESTS_CA_BUNDLE not updated for probe."
        )
        return

    if preferred and preferred == ca_bundle:
        os.environ["SSL_CERT_FILE"] = ca_bundle
        os.environ["REQUESTS_CA_BUNDLE"] = ca_bundle
    else:
        os.environ.setdefault("SSL_CERT_FILE", ca_bundle)
        os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)


async def probe_channels(channels: dict, timeout: float = 15.0) -> dict:
    """Probe each channel's credentials without starting message processing."""
    try:
        from praisonai_bot.cli.features.gateway import _load_praisonai_env_file

        _load_praisonai_env_file()
    except Exception:  # pragma: no cover — defensive
        pass

    apply_probe_ca_bundle()

    from praisonai_bot.bots import Bot
    from praisonai_bot.bots._channel_access import channel_platform, whatsapp_mode
    from praisonaiagents.bots import ProbeResult

    def _resolve_all(value):
        """``value`` with each nested reference filled in, as ``verify.hmac.secret``."""
        value = resolve_env_token(value)
        if isinstance(value, dict):
            return {k: _resolve_all(v) for k, v in value.items()}
        return [_resolve_all(v) for v in value] if isinstance(value, list) else value

    async def _probe_one(name: str, ch_cfg: dict):
        platform = channel_platform(name, ch_cfg, resolve_env_token)
        token = resolve_env_token(ch_cfg.get("token", ""))
        extras = {
            k: _resolve_all(v)
            for k, v in ch_cfg.items()
            if k not in ("platform", "token")
        }
        if platform == "whatsapp":
            extras["mode"] = whatsapp_mode(extras)
        try:
            bot = Bot(platform, token=token, **extras)
            result = await asyncio.wait_for(bot.probe(), timeout=timeout)
            # As at run time, SLACK_APP_TOKEN applies when the channel sets no app_token.
            app_token = ch_cfg.get("app_token", os.environ.get("SLACK_APP_TOKEN", ""))
            if platform == "slack" and not resolve_env_token(app_token):
                warnings = list((result.details or {}).get("warnings") or [])
                warnings.append("SLACK_APP_TOKEN missing — Socket Mode will not start")
                result.details = {**(result.details or {}), "warnings": warnings}
            return name, result
        except asyncio.TimeoutError:
            return name, ProbeResult(
                ok=False,
                platform=platform,
                error=f"probe timed out after {timeout:g}s",
            )
        except Exception as e:  # pragma: no cover — defensive
            return name, ProbeResult(ok=False, platform=platform, error=str(e))

    results = await asyncio.gather(
        *(_probe_one(name, ch_cfg or {}) for name, ch_cfg in channels.items())
    )
    return dict(results)


async def probe_channels_from_config(
    config_path: str,
    channel_filter: Optional[str] = None,
    timeout: float = 15.0,
) -> dict:
    """Load config and probe channels, optionally filtering to one channel."""
    channels = load_channels_mapping(config_path)
    if channel_filter:
        if channel_filter not in channels:
            raise ValueError(f"Channel '{channel_filter}' not found in config")
        channels = {channel_filter: channels[channel_filter]}
    return await probe_channels(channels, timeout=timeout)


def _as_the_gateway_reads(config_path: str, cfg: dict) -> dict:
    """The file with variables, groups and defaults filled in."""
    from praisonai_bot.gateway.server import WebSocketGateway

    try:
        loaded = WebSocketGateway.load_gateway_config(config_path)
        return {**cfg, **loaded, "channels": {**cfg["channels"], **loaded["channels"]}}
    except ValueError as e:  # not a complete gateway file, such as one without agents
        logger.warning("Checked the channels as they are written: %s", e)
        return cfg


def run_shell_readiness_check(config_path: str) -> ShellReadinessResult:
    """Offline validation of ``allow_shell`` wiring (no LLM, no network)."""
    from praisonaiagents import Agent
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.approval.backends import CallbackBackend
    from praisonaiagents.bots.config import BotConfig
    from praisonai_bot.bots._channel_access import channel_access_kwargs, channel_platform
    from praisonai_bot.bots._defaults import apply_bot_smart_defaults, enable_shell_tools

    try:
        cfg = load_config_to_run(config_path) or {}  # a platform name below can be a command
    except ValueError as exc:
        return ShellReadinessResult(ok=False, message=str(exc))

    channels = cfg.get("channels") or {}
    agents_cfg = cfg.get("agents") or {}
    shell_channels = [
        name for name, ch in channels.items() if (ch or {}).get("allow_shell")
    ]

    if not shell_channels:
        return ShellReadinessResult(
            ok=True,
            message="No channels with allow_shell: true",
        )

    issues: List[str] = []
    read = _as_the_gateway_reads(config_path, cfg)
    channels, host = read["channels"], (read.get("gateway") or {}).get("host")

    for channel_name in shell_channels:
        ch_cfg = dict(channels[channel_name] or {})
        platform = ch_cfg["platform"] = channel_platform(channel_name, ch_cfg, resolve_env_token)
        bot_config = BotConfig(**channel_access_kwargs(ch_cfg))

        routing = ch_cfg.get("routing") or cfg.get("routing") or {}
        agent_id = routing.get("default") or next(iter(agents_cfg), None)
        if not agent_id or agent_id not in agents_cfg:
            issues.append(f"{channel_name}: no agent configured for shell routing")
            continue

        acfg = agents_cfg[agent_id] or {}
        agent = Agent(
            name=acfg.get("name", agent_id),
            instructions=acfg.get("instructions", ""),
        )
        agent = apply_bot_smart_defaults(agent, bot_config)
        agent = enable_shell_tools(
            agent, bot_config, ch_cfg, channel_type=platform, gateway_bind_host=host)

        tool_names = {
            getattr(t, "name", None) or getattr(t, "__name__", "")
            for t in (getattr(agent, "tools", None) or [])
        }
        if "execute_command" not in tool_names:
            issues.append(f"{channel_name}: execute_command not in agent tools")

        backend = getattr(agent, "_approval_backend", None)
        if backend is None:
            issues.append(f"{channel_name}: no approval backend on agent")
        elif isinstance(backend, CallbackBackend):  # wired where nobody can answer
            issues.append(
                f"{channel_name}: nobody may answer approvals, so commands are refused; "
                "set approval_users"
            )

        reg = get_approval_registry()
        agent_name = getattr(agent, "name", None)
        if agent_name and reg.get_backend(agent_name=agent_name) is None:
            issues.append(f"{channel_name}: approval registry not synced for agent")

    if issues:
        return ShellReadinessResult(
            ok=False,
            message=f"Shell wiring issues on {len(issues)} check(s)",
            issues=issues,
        )
    return ShellReadinessResult(
        ok=True,
        message=f"Shell wiring OK for {len(shell_channels)} channel(s)",
    )


async def run_turn_test(
    config_path: str,
    channel_name: str,
    prompt: str,
    run_timeout: Optional[float] = None,
) -> Tuple[bool, str]:
    """Simulate one inbound agent turn offline via ``BotSessionManager.chat``.

    Does **not** exercise Slack Bolt/socket handlers or @mention routing — only
    the BotSessionManager path after manual shell setup.

    ``run_timeout`` bounds the agent round-trip (seconds). When ``None`` the
    session default applies; preflight callers pass a short bound so a stalled
    provider fails fast instead of hanging on the 5-minute interactive default.
    """
    from praisonaiagents import Agent
    from praisonaiagents.bots.config import BotConfig
    from praisonai_bot.bots._channel_access import channel_access_kwargs, channel_platform
    from praisonai_bot.bots._defaults import apply_bot_smart_defaults, enable_shell_tools
    from praisonai_bot.bots._session import BotSessionManager

    try:
        cfg = load_config_to_run(config_path) or {}
    except ValueError as exc:
        return False, str(exc)

    channels = cfg.get("channels") or {}
    if channel_name not in channels:
        return False, f"Channel '{channel_name}' not found in config"

    ch_cfg = dict(channels[channel_name] or {})

    agents_cfg = cfg.get("agents") or {}
    routing = ch_cfg.get("routing") or cfg.get("routing") or {}
    agent_id = routing.get("default")
    if not agent_id:
        agent_id = next(iter(agents_cfg), None)
    if not agent_id or agent_id not in agents_cfg:
        return False, f"No agent configured for channel '{channel_name}'"

    acfg = agents_cfg[agent_id] or {}
    # Pass through any per-agent provider overrides so the preflight exercises
    # the SAME provider the live gateway will use — otherwise a valid custom
    # base_url/api_key config tests the default provider and gives a misleading
    # verdict (false abort, or invalid runtime creds passing).
    # An unset or ``"auto"`` model resolves to the detected provider's default
    # (Issue #5609) so the preflight tests the provider the operator actually
    # has instead of assuming OpenAI.
    model = acfg.get("model") or acfg.get("llm")
    if not model or str(model).strip().lower() == "auto":
        from praisonai_bot.bots._config_schema import resolve_model_by_provider

        model = resolve_model_by_provider()
    agent_kwargs: Dict[str, Any] = {
        "name": acfg.get("name", agent_id),
        "instructions": acfg.get("instructions", ""),
        "llm": model,
    }
    base_url = acfg.get("base_url") or acfg.get("api_base")
    if base_url:
        agent_kwargs["base_url"] = base_url
    if acfg.get("api_key"):
        agent_kwargs["api_key"] = acfg["api_key"]
    agent = Agent(**agent_kwargs)
    bot_config = BotConfig()
    agent = apply_bot_smart_defaults(agent, bot_config)
    platform = channel_platform(channel_name, ch_cfg, resolve_env_token)
    if ch_cfg.get("allow_shell"):
        # The gateway's view of the channel, except that a default group policy does
        # not make this test turn wait for an approval.
        loaded = {**_as_the_gateway_reads(config_path, cfg)["channels"][channel_name],
                  "group_policy": ch_cfg.get("group_policy")}
        agent = enable_shell_tools(
            agent, BotConfig(**channel_access_kwargs(loaded)), loaded, channel_type=platform)

    mgr = (
        BotSessionManager(platform=platform, run_timeout=run_timeout)
        if run_timeout is not None
        else BotSessionManager(platform=platform)
    )
    try:
        result = await mgr.chat(
            agent,
            "gateway-doctor-test",
            prompt,
            chat_id="gateway-doctor-test",
        )
    except Exception as exc:
        return False, str(exc)

    text = str(result or "").strip()
    if not text:
        return False, "Agent returned an empty response"
    return True, text[:500]


def _preflight_settings(config_path: str) -> Dict[str, Any]:
    """``gateway.preflight`` as the schema reads it, so ``"false"`` and ``${VAR}`` mean the same here."""
    from praisonai_bot.bots._config_schema import GatewayPreflightSchema

    try:
        cfg = load_config_to_run(config_path) or {}  # a value below can be a command
    except OSError:
        return {}
    except ValueError:  # the start that follows refuses the file and says why
        return {"verify_turn": False}
    block = (cfg.get("gateway") or {}).get("preflight") or {}
    if not isinstance(block, dict):  # the start that follows refuses the file and says why
        return {"verify_turn": False}
    if block:  # ``${VAR}`` may be set in ~/.praisonai/.env only
        from praisonai_bot.cli.features.gateway import _load_praisonai_env_file

        _load_praisonai_env_file()
    block = {key: resolve_env_token(value) for key, value in block.items()}
    block = {key: value for key, value in block.items() if value not in (None, "")}
    try:
        return GatewayPreflightSchema(**block).model_dump(exclude_none=True)
    except ValueError:  # the start that follows refuses the file and says why
        return {"verify_turn": False}  # so send no model request before it does


def resolve_verify_turn(config_path: str) -> Tuple[bool, str]:
    """Resolve the ``gateway.preflight.verify_turn`` toggle and its prompt.

    Returns ``(enabled, prompt)``. Defaults to ``(True, "ping")`` so the happy
    path proves a real agent reply at startup; operators can opt out for
    constrained/offline environments via ``verify_turn: false``.
    """
    pre = _preflight_settings(config_path)
    return pre.get("verify_turn", True), pre.get("verify_turn_prompt", "ping")


def resolve_strict_preflight(config_path: str) -> bool:
    """Resolve the ``gateway.preflight.strict`` toggle.

    Returns ``True`` when the operator opted into strict startup preflight —
    any bad channel credential hard-aborts the whole gateway. Defaults to
    ``False`` so a single rotated/expired token degrades ONLY that channel
    (parked in ``ChannelState.CREDENTIAL_UNAVAILABLE`` by the runtime) while
    every healthy channel keeps serving (#4862).
    """
    return _preflight_settings(config_path).get("strict", False)


def classify_preflight_action(
    healthy: "list[str]",
    cred_failures: "list[str]",
    strict: bool,
) -> str:
    """Decide what ``gateway start`` does when a credential probe fails (#4862).

    Pure decision function so the availability-critical isolate-vs-fail-closed
    branch is independently testable without ``typer``. Callers pass the already
    partitioned channel names (SSL-only failures are handled separately and must
    NOT appear in ``cred_failures``). Returns one of:

    - ``"ssl_only"`` — no real credential failures: warn-and-continue.
    - ``"abort"`` — fail closed: the operator set ``strict`` (with healthy
      channels remaining) OR no channel is serviceable (nothing left to serve).
    - ``"isolate"`` — park the failed channel(s) as credential-unavailable and
      serve every healthy channel (the runtime's degradation contract).
    """
    if not cred_failures:
        return "ssl_only"
    if strict or not healthy:
        return "abort"
    return "isolate"


VERIFY_TURN_TIMEOUT_DEFAULT = 60.0


async def verify_turn_preflight(
    config_path: str,
    channel_name: Optional[str] = None,
    prompt: str = "ping",
    run_timeout: Optional[float] = None,
) -> Tuple[bool, str]:
    """Run one bounded agent turn to prove the resolved agent actually replies.

    Reuses :func:`run_turn_test` against the first configured channel (or
    ``channel_name`` when given). A missing/invalid model credential is thus
    surfaced at setup/startup, not on the first user message.

    The round-trip is bounded (default 60s, overridable via
    ``gateway.preflight.verify_turn_timeout``) so a stalled provider fails fast
    instead of blocking startup/onboarding on the 5-minute interactive default.
    """
    channels = load_channels_mapping(config_path)
    if not channels:
        return True, "No channels configured — skipping turn verification"
    target = channel_name or next(iter(channels.keys()))
    if run_timeout is None:
        run_timeout = _resolve_verify_turn_timeout(config_path)
    return await run_turn_test(config_path, target, prompt, run_timeout=run_timeout)


def _resolve_verify_turn_timeout(config_path: str) -> float:
    """Resolve ``gateway.preflight.verify_turn_timeout`` (seconds)."""

    try:
        cfg = load_composed_yaml(config_path) or {}
    except OSError:
        return VERIFY_TURN_TIMEOUT_DEFAULT
    pre = ((cfg.get("gateway") or {}).get("preflight") or {})
    try:
        raw = pre.get("verify_turn_timeout")
        return float(raw) if raw is not None else VERIFY_TURN_TIMEOUT_DEFAULT
    except (TypeError, ValueError):
        return VERIFY_TURN_TIMEOUT_DEFAULT


def check_gateway_running(config_path: str, timeout: float = 5.0) -> Tuple[bool, str]:
    """Probe the gateway REST ``/info`` endpoint (advisory)."""
    import urllib.error
    import urllib.request

    host, port = resolve_gateway_endpoint(config_path)
    scheme, tls = local_endpoint(host, port)
    url = f"{scheme}://{host}:{port}/info"
    try:
        with urllib.request.urlopen(url, timeout=timeout, **tls) as resp:
            if resp.status == 200:
                return True, f"Gateway reachable at {url}"
            return False, f"Gateway returned HTTP {resp.status} at {url}"
    except urllib.error.URLError as exc:
        return False, f"Gateway not reachable at {url}: {exc.reason}"
    except Exception as exc:  # pragma: no cover — defensive
        return False, str(exc)


# ── Runtime / inbound / duplicate diagnostics (gateway test) ─────────────


@dataclass
class RuntimeProbeResult:
    """Outcome of a single HTTP runtime probe."""

    ok: bool
    status_code: Optional[int] = None
    body: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class RuntimeCheckResult:
    """Combined runtime reachability check."""

    ok: bool
    host: str
    port: int
    info: RuntimeProbeResult
    health: RuntimeProbeResult
    ready: RuntimeProbeResult
    live: RuntimeProbeResult

    def to_dict(self) -> Dict[str, Any]:
        def _probe_dict(p: RuntimeProbeResult, path: str) -> Dict[str, Any]:
            return {
                "ok": p.ok,
                "path": path,
                "status_code": p.status_code,
                "error": p.error,
                "body": p.body,
            }

        return {
            "ok": self.ok,
            "host": self.host,
            "port": self.port,
            "info": _probe_dict(self.info, "/info"),
            "health": _probe_dict(self.health, "/health"),
            "ready": _probe_dict(self.ready, "/ready"),
            "live": _probe_dict(self.live, "/live"),
        }


@dataclass
class InboundCheckResult:
    """Outcome of live inbound delivery verification."""

    ok: bool
    proves: str = "inbound_delivery"
    since_seconds: float = 0.0
    mentions_in_window: int = 0
    last_mention_at: Optional[str] = None
    last_mention_text: Optional[str] = None
    no_inbound_in_window: bool = False
    metrics_inbound_total: Optional[float] = None
    metrics_inbound_delta: Optional[float] = None
    hint: Optional[str] = None
    log_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "proves": self.proves,
            "since_seconds": self.since_seconds,
            "mentions_in_window": self.mentions_in_window,
            "last_mention_at": self.last_mention_at,
            "last_mention_text": self.last_mention_text,
            "no_inbound_in_window": self.no_inbound_in_window,
            "metrics_inbound_total": self.metrics_inbound_total,
            "metrics_inbound_delta": self.metrics_inbound_delta,
            "hint": self.hint,
            "log_path": self.log_path,
        }


@dataclass
class DuplicateService:
    """A detected gateway or bot service."""

    label: str
    installed: bool = False
    running: bool = False
    pid: Optional[int] = None
    plist_path: Optional[str] = None
    token_fingerprints: Dict[str, str] = field(default_factory=dict)


@dataclass
class DuplicateCheckResult:
    """Outcome of duplicate gateway / token conflict scan."""

    ok: bool
    services: List[DuplicateService] = field(default_factory=list)
    shared_tokens: List[str] = field(default_factory=list)
    hermes_platforms: Dict[str, Any] = field(default_factory=dict)
    pid_lock: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "services": [
                {
                    "label": s.label,
                    "installed": s.installed,
                    "running": s.running,
                    "pid": s.pid,
                    "plist_path": s.plist_path,
                    "token_fingerprints": s.token_fingerprints,
                }
                for s in self.services
            ],
            "shared_tokens": self.shared_tokens,
            "hermes_platforms": self.hermes_platforms,
            "pid_lock": self.pid_lock,
            "warnings": self.warnings,
        }


def default_log_path() -> str:
    """Return the default gateway stderr log path."""
    from .._paths import resolve_home_path

    return str(resolve_home_path("logs", "bot-stderr.log"))


def parse_since_window(since: str) -> float:
    """Parse a human duration like ``10m`` or ``2h`` into seconds."""
    raw = (since or "10m").strip().lower()
    if raw.isdigit():
        return float(raw)
    multipliers = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    if len(raw) >= 2 and raw[-1] in multipliers:
        try:
            return float(raw[:-1]) * multipliers[raw[-1]]
        except ValueError:
            pass
    return 600.0


def gateway_token_from_env() -> str:
    """``GATEWAY_AUTH_TOKEN`` from the environment, else from ``~/.praisonai/.env``.

    ``praisonai onboard`` and the daemon save the token there, not in every shell.
    """
    token = os.environ.get("GATEWAY_AUTH_TOKEN", "").strip()
    if token:
        return token
    from .._paths import resolve_home_path

    env_path = os.environ.get("PRAISONAI_ENV_FILE") or str(
        resolve_home_path(".env", migrate_legacy=True)
    )
    try:
        with open(env_path, encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                s = raw.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                key, _, val = s.partition("=")
                if key.strip() == "GATEWAY_AUTH_TOKEN":
                    return val.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def resolve_gateway_auth_token(config_path: str) -> str:
    """The token that the gateway of ``config_path`` expects: its own setting first."""
    try:
        gateway_cfg = (load_config_to_run(config_path) or {}).get("gateway") or {}
        token = resolve_env_token(gateway_cfg.get("auth_token"))
    except Exception:
        token = None
    if isinstance(token, str) and token.strip() not in ("", "***"):
        return token.strip()
    return gateway_token_from_env()


def _gateway_auth_headers(
    host: str, scheme: str = "http", token: Optional[str] = None
) -> Dict[str, str]:
    """Build auth headers for gateway endpoints that require a token.

    The bearer token is only attached when it cannot be exposed to a network
    observer: over loopback, or over HTTPS. Sending it over plaintext HTTP to a
    remote host would leak the credential, so it is deliberately withheld there.
    """
    token = token or gateway_token_from_env()
    if not token:
        return {}
    is_loopback = host in ("127.0.0.1", "localhost", "::1")
    if is_loopback or scheme == "https":
        return {"Authorization": f"Bearer {token}"}
    return {}


def _http_get_json(
    host: str,
    port: int,
    path: str,
    timeout: float = 5.0,
    auth: bool = False,
    token: Optional[str] = None,
) -> RuntimeProbeResult:
    """Fetch a JSON endpoint from the gateway."""
    import json
    import urllib.error
    import urllib.request

    scheme, tls = local_endpoint(host, port)
    url = f"{scheme}://{host}:{port}{path}"
    headers = _gateway_auth_headers(host, scheme=scheme, token=token) if auth else {}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, **tls) as resp:
            body = json.loads(resp.read().decode())
            ok = 200 <= resp.status < 300
            if path == "/ready" and isinstance(body, dict):
                ok = ok and bool(body.get("ready", False))
            if path == "/live" and isinstance(body, dict):
                ok = ok and bool(body.get("alive", False))
            return RuntimeProbeResult(ok=ok, status_code=resp.status, body=body)
    except urllib.error.HTTPError as exc:
        body = None
        try:
            body = json.loads(exc.read().decode())
        except Exception:
            pass
        ok = False
        if path in ("/ready", "/live") and exc.code == 503:
            ok = False
        return RuntimeProbeResult(
            ok=ok,
            status_code=exc.code,
            body=body,
            error=str(exc.reason),
        )
    except Exception as exc:
        return RuntimeProbeResult(ok=False, error=str(exc))


def check_runtime(
    config_path: str,
    timeout: float = 5.0,
) -> RuntimeCheckResult:
    """Probe gateway runtime endpoints: ``/info``, ``/health``, ``/ready``, ``/live``."""
    host, port = resolve_gateway_endpoint(config_path)
    # Without the token, /health and /ready keep the channels to themselves.
    token = resolve_gateway_auth_token(config_path)
    info = _http_get_json(host, port, "/info", timeout=timeout, auth=True, token=token)
    health = _http_get_json(host, port, "/health", timeout=timeout, auth=True, token=token)
    ready = _http_get_json(host, port, "/ready", timeout=timeout, auth=True, token=token)
    live = _http_get_json(host, port, "/live", timeout=timeout)
    ok = info.ok and health.ok and ready.ok and live.ok
    return RuntimeCheckResult(
        ok=ok,
        host=host,
        port=port,
        info=info,
        health=health,
        ready=ready,
        live=live,
    )


def _parse_log_timestamp(line: str) -> Optional[float]:
    """Best-effort parse of a log line timestamp."""
    import datetime
    import re

    match = re.match(
        r"^(\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:,\d+)?)",
        line,
    )
    if not match:
        return None
    raw = match.group(1).replace(",", ".")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(raw[:26], fmt).timestamp()
        except ValueError:
            continue
    return None


def parse_inbound_log(
    log_path: str,
    since_seconds: float,
    marker: str = "@mention received:",
) -> Tuple[int, Optional[str], Optional[str]]:
    """Scan a log file for inbound mention markers within a time window."""
    import time

    if not os.path.exists(log_path):
        return 0, None, None

    cutoff = time.time() - since_seconds
    count = 0
    last_at: Optional[str] = None
    last_text: Optional[str] = None

    try:
        with open(log_path, encoding="utf-8", errors="replace") as handle:
            lines = handle.readlines()
    except OSError:
        return 0, None, None

    for line in lines:
        if marker not in line:
            continue
        ts = _parse_log_timestamp(line)
        if ts is not None and ts < cutoff:
            continue
        count += 1
        if ts is not None:
            import datetime

            last_at = datetime.datetime.fromtimestamp(ts).isoformat()
        idx = line.find(marker)
        last_text = line[idx + len(marker) :].strip() if idx >= 0 else line.strip()

    return count, last_at, last_text


def _scrape_metrics_counter(
    host: str,
    port: int,
    counter: str,
    timeout: float = 5.0,
) -> Optional[float]:
    """Scrape a Prometheus counter value from ``GET /metrics``."""
    import re
    import urllib.error
    import urllib.request

    scheme, tls = local_endpoint(host, port)
    url = f"{scheme}://{host}:{port}/metrics"
    headers = _gateway_auth_headers(host, scheme=scheme)
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout, **tls) as resp:
            text = resp.read().decode()
    except Exception:
        return None

    total = 0.0
    found = False
    pattern = re.compile(rf"^{re.escape(counter)}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)")
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        match = pattern.match(line.strip())
        if match:
            found = True
            total += float(match.group(1))
    return total if found else None


def _metrics_baseline_path() -> str:
    from .._paths import resolve_home_path

    return str(resolve_home_path("state", "inbound_metrics_baseline.json"))


def _load_metrics_baseline(host: str, port: int) -> Optional[Dict[str, Any]]:
    import json

    path = _metrics_baseline_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if data.get("host") == host and int(data.get("port", -1)) == int(port):
            return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None


def _save_metrics_baseline(host: str, port: int, counter: Optional[float]) -> None:
    import json
    import time

    if counter is None:
        return
    path = _metrics_baseline_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"host": host, "port": int(port), "counter": counter, "ts": time.time()}
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
    except OSError:
        pass


def _metrics_inbound_delta(
    host: str,
    port: int,
    since_seconds: float,
    timeout: float = 5.0,
) -> Tuple[Optional[float], Optional[float], bool]:
    """Return ``(current_total, delta_since_baseline, had_baseline)``.

    ``had_baseline`` is ``False`` on the first check for a host/port (or after
    the state file is cleared), signalling that ``delta`` could not be computed
    yet because there was nothing to compare against — not that inbound traffic
    is absent. Callers use this to avoid a false "no inbound" verdict on the
    first run when the gateway already has a non-zero counter.
    """
    import time

    current = _scrape_metrics_counter(host, port, "messages_inbound_total", timeout=timeout)
    baseline = _load_metrics_baseline(host, port)
    had_baseline = baseline is not None and baseline.get("counter") is not None
    delta: Optional[float] = None
    if had_baseline and current is not None:
        age = time.time() - float(baseline.get("ts") or 0)
        if age <= since_seconds:
            delta = max(0.0, current - float(baseline["counter"]))
    _save_metrics_baseline(host, port, current)
    return current, delta, had_baseline


def _expected_bot_hint(probe_results: dict) -> Optional[str]:
    """Build expected bot identity hint from probe results."""
    for _name, probe in probe_results.items():
        if not getattr(probe, "ok", False):
            continue
        username = getattr(probe, "bot_username", None) or ""
        details = getattr(probe, "details", None) or {}
        user_id = details.get("user_id") if isinstance(details, dict) else None
        if username and user_id:
            return f"Expected bot: @{username} ({user_id})"
        if username:
            return f"Expected bot: @{username}"
    return None


def check_inbound(
    config_path: str,
    since: str = "10m",
    log_path: Optional[str] = None,
    timeout: float = 5.0,
    probe_results: Optional[dict] = None,
) -> InboundCheckResult:
    """Verify recent inbound delivery via logs and optional metrics."""
    since_seconds = parse_since_window(since)
    path = log_path or default_log_path()
    count, last_at, last_text = parse_inbound_log(path, since_seconds)

    host, port = resolve_gateway_endpoint(config_path)
    metrics_total, metrics_delta, had_baseline = _metrics_inbound_delta(
        host, port, since_seconds, timeout=timeout
    )

    has_delta = bool(metrics_delta and metrics_delta > 0)
    # First run for this host/port: we just seeded the baseline, so a windowed
    # delta cannot exist yet. Treat a pre-existing non-zero counter as evidence
    # rather than reporting a false "no inbound" for already-active traffic.
    baseline_just_seeded = (
        not had_baseline and metrics_total is not None and metrics_total > 0
    )

    hint = _expected_bot_hint(probe_results or {})
    no_inbound = count == 0 and not has_delta and not baseline_just_seeded
    ok = count > 0 or has_delta or baseline_just_seeded

    if no_inbound and hint:
        hint = (
            f"{hint}. Message may have hit a different Slack app. "
            "Use --check-duplicates to scan for competing gateways."
        )
    elif no_inbound:
        hint = (
            "No @mention received in the log window. "
            "Send a Slack message to your bot, then re-run with --check-inbound."
        )
    elif baseline_just_seeded and not has_delta and count == 0:
        hint = (
            "Inbound metrics baseline established from existing traffic; "
            "re-run with --check-inbound to confirm delivery within the window."
        )

    return InboundCheckResult(
        ok=ok,
        since_seconds=since_seconds,
        mentions_in_window=count,
        last_mention_at=last_at,
        last_mention_text=last_text,
        no_inbound_in_window=no_inbound,
        metrics_inbound_total=metrics_total,
        metrics_inbound_delta=metrics_delta,
        hint=hint,
        log_path=path,
    )


def _token_fingerprint(value: str) -> Optional[str]:
    """Return a short fingerprint for a token value."""
    if not value or not str(value).strip():
        return None
    import hashlib

    return hashlib.sha256(str(value).encode()).hexdigest()[:12]


def _read_env_file_tokens(path: str) -> Dict[str, str]:
    """Read ``KEY=value`` tokens from an env file."""
    tokens: Dict[str, str] = {}
    if not os.path.exists(path):
        return tokens
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key.endswith("_TOKEN") and val:
                    tokens[key] = _token_fingerprint(val) or ""
    except OSError:
        pass
    return tokens


def _scan_launch_agent(label: str) -> DuplicateService:
    """Inspect a macOS LaunchAgent plist by label."""
    import plistlib

    from .._guarded_subprocess import run_guarded

    plist_path = os.path.expanduser(f"~/Library/LaunchAgents/{label}.plist")
    service = DuplicateService(label=label, plist_path=plist_path)
    service.installed = os.path.exists(plist_path)

    if service.installed:
        try:
            with open(plist_path, "rb") as handle:
                data = plistlib.load(handle)
            env = data.get("EnvironmentVariables") or {}
            for key, val in env.items():
                if key.endswith("_TOKEN") and val:
                    fp = _token_fingerprint(str(val))
                    if fp:
                        service.token_fingerprints[key] = fp
        except Exception:
            pass

    try:
        # Bounded: preflight runs on the gateway's startup path, and a
        # launchctl that stalls would hold up service discovery indefinitely.
        result = run_guarded(["launchctl", "list", label], timeout=15)
        service.running = result.returncode == 0
        if service.running and result.stdout:
            parts = result.stdout.strip().split("\t")
            if len(parts) >= 1 and parts[0].isdigit():
                service.pid = int(parts[0])
    except Exception:
        pass

    return service


def _read_hermes_platform_state() -> Dict[str, Any]:
    """Read Hermes runtime platform state if present."""
    import json

    path = os.path.expanduser("~/.hermes/gateway_state.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        platforms = data.get("platforms") or {}
        return platforms if isinstance(platforms, dict) else {}
    except Exception:
        return {}


def check_duplicates(
    config_path: str,
) -> DuplicateCheckResult:
    """Scan for competing gateway services and shared Slack tokens."""
    warnings: List[str] = []
    services: List[DuplicateService] = []

    for label in ("ai.praison.bot", "ai.hermes.gateway"):
        services.append(_scan_launch_agent(label))

    from .._paths import resolve_home_path

    praison_env = _read_env_file_tokens(
        str(resolve_home_path(".env", migrate_legacy=True))
    )
    hermes_env = _read_env_file_tokens(os.path.expanduser("~/.hermes/.env"))

    fingerprint_map: Dict[str, List[str]] = {}
    for source, mapping in (("praisonai", praison_env), ("hermes", hermes_env)):
        for key, fp in mapping.items():
            fingerprint_map.setdefault(fp, []).append(f"{source}:{key}")

    for service in services:
        for key, fp in service.token_fingerprints.items():
            fingerprint_map.setdefault(fp, []).append(f"{service.label}:{key}")

    shared = [
        fp for fp, owners in fingerprint_map.items() if len(set(owners)) > 1
    ]

    hermes_platforms = _read_hermes_platform_state()
    if hermes_platforms.get("slack", {}).get("state") == "connected":
        warnings.append(
            "Hermes Slack is connected — events may split if SLACK_APP_TOKEN is shared."
        )
    if hermes_platforms.get("telegram", {}).get("state") == "connected":
        warnings.append(
            "Hermes Telegram is connected — stopping ai.hermes.gateway affects Telegram."
        )

    pid_lock: Optional[Dict[str, Any]] = None
    try:
        host, port = resolve_gateway_endpoint(config_path)
        from praisonai_bot.gateway.port_utils import GatewayPIDLock

        pid_lock = GatewayPIDLock(host=host, port=port).get_lock_info()
        if pid_lock and pid_lock.get("is_running"):
            daemon = _scan_launch_agent("ai.praison.bot")
            if daemon.pid and pid_lock.get("pid") and daemon.pid != pid_lock["pid"]:
                warnings.append(
                    f"LaunchAgent PID ({daemon.pid}) differs from gateway lock PID "
                    f"({pid_lock['pid']})."
                )
    except Exception:
        pass

    log_path = default_log_path()
    if os.path.exists(log_path):
        try:
            with open(log_path, encoding="utf-8", errors="replace") as handle:
                tail = handle.read()[-8000:]
            if "Conflict: terminated by other getUpdates request" in tail:
                warnings.append(
                    "Telegram getUpdates Conflict detected — another bot may be polling."
                )
        except OSError:
            pass

    ok = not shared and not any(
        s.label == "ai.hermes.gateway"
        and s.running
        and hermes_platforms.get("slack", {}).get("state") == "connected"
        for s in services
    )
    if shared:
        warnings.append(
            "Shared token fingerprint detected across services — inbound events may split."
        )

    return DuplicateCheckResult(
        ok=ok,
        services=services,
        shared_tokens=shared,
        hermes_platforms=hermes_platforms,
        pid_lock=pid_lock,
        warnings=warnings,
    )


def resolve_platform_dlq_path(platform: str) -> str:
    """Resolve the durable inbound DLQ path for a platform."""
    from praisonai_bot.bots._session import resolve_durable_store_dir

    store_dir = resolve_durable_store_dir(platform)
    return str(store_dir / "inbound_dlq.sqlite")


def _sessions_dir() -> str:
    from praisonaiagents.paths import get_sessions_dir

    return str(get_sessions_dir())


def list_gateway_sessions(
    platform: Optional[str] = None,
    active_seconds: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """List stored gateway bot session files."""
    import json
    import time

    sessions: List[Dict[str, Any]] = []
    base = _sessions_dir()
    if not os.path.isdir(base):
        return sessions

    prefix = f"bot_{platform}_" if platform else "bot_"
    for fname in sorted(os.listdir(base)):
        if not fname.endswith(".json") or not fname.startswith(prefix):
            continue
        path = os.path.join(base, fname)
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        updated = data.get("updated_at") or data.get("created_at")
        if active_seconds and updated:
            try:
                if time.time() - float(updated) > active_seconds:
                    continue
            except (TypeError, ValueError):
                pass
        sessions.append(
            {
                "session_id": data.get("session_id") or fname[:-5],
                "platform": platform or fname.split("_")[1] if fname.count("_") >= 2 else "",
                "user_id": data.get("user_id"),
                "message_count": len(data.get("messages") or []),
                "updated_at": updated,
                "path": path,
            }
        )
    return sessions


def _gateway_session_store():
    """Return the default session store bound to the gateway's sessions dir.

    This is the same store the gateway/bot actually persists to, so
    export/import operate on live conversation state (Issue #4267).
    """
    from praisonaiagents.session import get_default_session_store

    return get_default_session_store()


def export_gateway_sessions(
    session_id: Optional[str] = None,
    *,
    include_lineage: bool = True,
) -> Dict[str, Any]:
    """Export gateway conversation sessions to a portable, versioned payload.

    Args:
        session_id: When given, export just that session (lineage-aware);
            otherwise export every stored session.
        include_lineage: Include compacted/rotated ancestors for a single
            session export so it round-trips as one logical conversation.

    Returns:
        ``{"version": ..., "sessions": [...]}`` suitable for JSON serialisation.
    """
    store = _gateway_session_store()
    if session_id:
        return store.export_session(session_id, include_lineage=include_lineage)
    return store.export_all()


def import_gateway_sessions(
    payload: Dict[str, Any],
    *,
    max_sessions: int = 10_000,
    reset_live_fields: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Import gateway sessions from an exported payload (hardened restore).

    Live routing/activity fields are reset by default so restored state is
    inert until re-bound. Returns the :class:`ImportReport` as a dict.
    """
    store = _gateway_session_store()
    report = store.import_sessions(
        payload,
        max_sessions=max_sessions,
        reset_live_fields=reset_live_fields,
        overwrite=overwrite,
    )
    return report.as_dict()


def show_gateway_session(
    session_ref: str,
    tail: int = 20,
) -> Dict[str, Any]:
    """Show a stored session by id or user id suffix."""
    import json

    base = _sessions_dir()
    candidates = []
    if os.path.isfile(session_ref):
        candidates = [session_ref]
    elif os.path.isfile(os.path.join(base, f"{session_ref}.json")):
        candidates = [os.path.join(base, f"{session_ref}.json")]
    else:
        for fname in os.listdir(base) if os.path.isdir(base) else []:
            if session_ref in fname:
                candidates.append(os.path.join(base, fname))

    if not candidates:
        raise FileNotFoundError(f"Session not found: {session_ref}")

    path = sorted(candidates)[0]
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)

    messages = data.get("messages") or []
    return {
        "session_id": data.get("session_id"),
        "user_id": data.get("user_id"),
        "agent_name": data.get("agent_name"),
        "message_count": len(messages),
        "messages": messages[-tail:],
        "path": path,
        "footer": (
            "Sessions reflect stored history; use `praisonai gateway test "
            "--check-inbound` for live delivery."
        ),
    }
