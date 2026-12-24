"""
Onboarding wizard for PraisonAI bots.

Interactive setup that guides users through:
1. Platform selection
2. Token configuration
3. Connection test (probe)
4. Config file generation (bot.yaml)
5. Optional daemon install

Usage:
    praisonai onboard
"""

from __future__ import annotations

import asyncio
import getpass
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _detected_model() -> str:
    """Model for whichever provider credential is present (Issue #5609).

    Leads onboarding with the provider the operator already has
    (Anthropic/Gemini/Ollama/…) instead of writing ``gpt-6-luna``
    unconditionally. Reuses the gateway/bot config resolver (which itself
    bridges to the existing ``default_model_for_available_provider`` helper),
    falling back to ``gpt-6-luna`` only when nothing is detected.
    """
    try:
        from praisonai_bot.bots._config_schema import resolve_model_by_provider

        return resolve_model_by_provider()
    except Exception:  # pragma: no cover - detection is best-effort
        return "gpt-6-luna"


def _provider_key_hint(model: str) -> str:
    """Name the API-key env var the detected model needs (Issue #5609).

    Maps the detected/configured model back to its provider's credential env
    var (e.g. ``ANTHROPIC_API_KEY`` for ``anthropic/...``) so the failure hint
    points at the key the operator actually needs instead of always
    ``OPENAI_API_KEY``. Falls back to a generic hint when the provider cannot
    be resolved.
    """
    try:
        from praisonai_bot._code_bridge import import_code_module

        env = import_code_module("praisonai_code.llm.env")
        key_var, _base = env._provider_from_model(model)
        if key_var:
            return f"e.g. {key_var}"
    except Exception:  # pragma: no cover - best-effort hint
        pass
    return "e.g. OPENAI_API_KEY"


def _is_non_interactive() -> bool:
    """Return True when the wizard must not block on user input.

    Triggers on either:
      - ``PRAISONAI_NO_PROMPT=1`` (explicit opt-out; set by the ``--yes``
        CLI flag and by ``install.sh`` when running non-interactively), or
      - ``stdin`` is not a TTY (e.g. piped from a script or CI).

    In non-interactive mode every prompt short-circuits to its declared
    default. Tokens / allowlists already present in the environment are
    preserved; missing values are left blank and the generated
    ``bot.yaml`` simply references the env vars — the user can populate
    them later and re-run ``praisonai onboard --yes`` to finalise setup.
    """
    if os.environ.get("PRAISONAI_NO_PROMPT", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    try:
        if not sys.stdin.isatty():
            return True
    except (AttributeError, ValueError):
        return True
    return False


def _prompt_ask(prompt_cls: Any, *args, **kwargs) -> str:
    """Wrapper around ``rich.prompt.Prompt.ask`` that honours non-interactive mode.

    Returns the declared ``default`` (or empty string) without blocking.
    """
    if _is_non_interactive():
        return kwargs.get("default", "") or ""
    return prompt_cls.ask(*args, **kwargs)


def _confirm_ask(confirm_cls: Any, *args, **kwargs) -> bool:
    """Wrapper around ``rich.prompt.Confirm.ask`` that honours non-interactive mode."""
    if _is_non_interactive():
        return bool(kwargs.get("default", False))
    return confirm_cls.ask(*args, **kwargs)


def _plain_input(msg: str, default: str = "") -> str:
    """Non-blocking ``input()`` replacement for the plain fallback path."""
    if _is_non_interactive():
        return default
    try:
        return input(msg)
    except EOFError:
        return default


def _plain_getpass(msg: str) -> str:
    """Non-blocking ``getpass.getpass()`` replacement for the plain fallback path."""
    if _is_non_interactive():
        return ""
    try:
        return getpass.getpass(msg)
    except EOFError:
        return ""

# Platform info for the wizard. ``allowed_users_env`` is a per-platform
# allowlist of user IDs used by the channel adapter to restrict inbound
# traffic. We deliberately don't carry a ``home_channel_env`` any more:
# no code path in the gateway reads ``home_channel`` today (the scheduler
# uses an explicit DeliveryTarget.channel_id per job), and the prompt
# confused non-developers. If a proactive-delivery feature ships later
# it can reintroduce this on an opt-in basis.
PLATFORMS = {
    "telegram": {
        "name": "Telegram",
        "token_env": "TELEGRAM_BOT_TOKEN",
        "token_help": "Get from @BotFather on Telegram: https://t.me/BotFather",
        "install_hint": "pip install python-telegram-bot",
        "allowed_users_env": "TELEGRAM_ALLOWED_USERS",
        "user_id_help": "Find your user ID by messaging @userinfobot on Telegram",
    },
    "discord": {
        "name": "Discord",
        "token_env": "DISCORD_BOT_TOKEN",
        "token_help": "Create at https://discord.com/developers/applications",
        "install_hint": "pip install discord.py",
        "allowed_users_env": "DISCORD_ALLOWED_USERS",
        "user_id_help": "Enable Developer Mode (Settings > Advanced), right-click your name > Copy User ID",
    },
    "slack": {
        "name": "Slack",
        "token_env": "SLACK_BOT_TOKEN",
        "token_help": "Create at https://api.slack.com/apps",
        "install_hint": "pip install slack-bolt",
        "extra_env": {"SLACK_APP_TOKEN": "App token (xapp-...)"},
        "allowed_users_env": "SLACK_ALLOWED_USERS",
        "user_id_help": "Your Slack member ID (U...). Profile > More > Copy member ID",
    },
    "whatsapp": {
        "name": "WhatsApp",
        "token_env": "WHATSAPP_ACCESS_TOKEN",
        "token_help": "Get from Meta for Developers: https://developers.facebook.com",
        "install_hint": "pip install aiohttp",
        "extra_env": {"WHATSAPP_PHONE_NUMBER_ID": "Phone number ID"},
        "allowed_users_env": "WHATSAPP_ALLOWED_USERS",
        "user_id_help": "Your WhatsApp phone number in E.164 (e.g. 15551234567, no +)",
    },
}


def _plugin_platforms() -> Dict[str, Dict[str, Any]]:
    """Return onboarding info for discovered plugin channels (Issue #2801).

    Enumerates the channel registry (``list_platforms()`` — the single source of
    truth, incl. ``praisonai.channels`` entry points) and, for any platform not
    already covered by the built-in ``PLATFORMS`` dict, synthesises a wizard
    entry from its ``ChannelDescriptor`` so a ``pip install``-ed channel shows
    up in ``praisonai gateway onboard`` with zero core edits. Best-effort: any
    failure yields an empty dict and the wizard falls back to built-ins only.
    """
    result: Dict[str, Dict[str, Any]] = {}
    try:
        from praisonai_bot.bots._registry import (
            get_platform_descriptor,
            list_platforms,
        )
    except Exception:
        return result
    try:
        names = list_platforms()
    except Exception:
        return result
    for name in names:
        if name in PLATFORMS:
            continue
        try:
            descriptor = get_platform_descriptor(name)
        except Exception:
            descriptor = None
        if descriptor is None:
            continue
        info: Dict[str, Any] = {
            "name": name.capitalize(),
            "token_env": f"{name.upper()}_TOKEN",
            "token_help": getattr(descriptor, "system_prompt_hint", "") or "",
            "install_hint": f"pip install praisonai-{name}",
            "plugin": True,
        }
        fields = getattr(descriptor, "config_fields", None) or []
        extra_env: Dict[str, str] = {}
        for spec in fields:
            env_key = getattr(spec, "env", None)
            if env_key:
                extra_env[env_key] = getattr(spec, "prompt", "") or getattr(spec, "name", "")
        if extra_env:
            info["extra_env"] = extra_env
        info["config_fields"] = list(fields)
        # Keep the descriptor so the wizard can invoke an optional ``setup(io)``
        # hook for bespoke multi-step flows (Issue #2801).
        info["descriptor"] = descriptor
        result[name] = info
    return result


def _available_platforms() -> Dict[str, Dict[str, Any]]:
    """Built-in ``PLATFORMS`` merged with discovered plugin channels."""
    merged = dict(PLATFORMS)
    merged.update(_plugin_platforms())
    return merged


def _praison_home() -> Path:
    """Return ``$PRAISONAI_HOME`` or ``~/.praisonai``."""
    override = os.environ.get("PRAISONAI_HOME")
    return Path(override) if override else Path.home() / ".praisonai"


def _save_env_vars(env_vars: Dict[str, Optional[str]]) -> Optional[Path]:
    """Atomically merge ``env_vars`` into ``~/.praisonai/.env`` (chmod 600).

    - Non-empty string values are written (updating existing keys).
    - ``None`` values **remove** the key from the file (supports "clear" updates,
      e.g. dropping an allowlist).
    - Empty-string values are skipped.
    Existing keys not referenced in ``env_vars`` are preserved. Written with a
    temp-then-rename to avoid partial writes.
    """
    updates = {k: v for k, v in env_vars.items() if v}
    deletes = {k for k, v in env_vars.items() if v is None}
    if not updates and not deletes:
        return None

    env_file = _praison_home() / ".env"
    try:
        env_file.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("Could not create %s", env_file.parent)
        return None

    existing: Dict[str, str] = {}
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                existing[k.strip()] = v.strip()
    existing.update(updates)
    for k in deletes:
        existing.pop(k, None)

    body = ["# PraisonAI configuration",
            "# Managed by praisonai onboard / setup", ""]
    for k in sorted(existing):
        body.append(f"{k}={existing[k]}")

    tmp = env_file.with_name(env_file.name + ".tmp")
    tmp.write_text("\n".join(body) + "\n")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, env_file)
    try:
        os.chmod(env_file, 0o600)
    except OSError:
        pass
    return env_file


def _read_env_value(key: str) -> Optional[str]:
    """Read a single value from ``~/.praisonai/.env`` (if present)."""
    env_file = _praison_home() / ".env"
    if not env_file.exists():
        return None
    try:
        for line in env_file.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'") or None
    except OSError:
        return None
    return None


def _generate_bot_yaml_multi_channel(channels: Dict[str, Dict], agent_name: str = "assistant", agent_instructions: str = "") -> str:
    """Generate bot.yaml content for multiple channels.
    
    Args:
        channels: Dict of channel_key -> {platform, role, env_var, token, info}
        agent_name: Default agent name
        agent_instructions: Default agent instructions
    """
    # Sanitize instructions for YAML safety
    instructions = agent_instructions or "You are a helpful AI assistant."
    instructions = instructions.rstrip('. ')
    instructions_escaped = instructions.replace('\\', '\\\\').replace('"', '\\"')
    # Lead with the provider the operator already has (Issue #5609).
    model = _detected_model()

    from praisonai_bot.bots._config_schema import GATEWAY_SCHEMA_HEADER

    lines = [GATEWAY_SCHEMA_HEADER.rstrip("\n"),
             "# Generated by `praisonai onboard`. Multi-channel configuration.",
             "# Run all channels with `praisonai gateway start`.",
             "# Each channel can route to different agents.",
             ""]

    # Gateway server block
    lines.append("gateway:")
    lines.append('  host: "127.0.0.1"')
    lines.append("  port: 8765")
    lines.append("")

    # Legacy single-agent block for backward compatibility
    lines.append("agent:")
    lines.append(f'  name: "{agent_name}"')
    lines.append(f'  instructions: "{instructions_escaped}. You can search the web, manage schedules, and remember past conversations. Use your tools proactively."')
    lines.append(f'  model: "{model}"')
    lines.append("")

    # Multi-agent block with agents for each role
    lines.append("agents:")
    agents_added = set()
    for channel_key, channel in channels.items():
        role = channel["role"]
        if role not in agents_added:
            lines.append(f"  {role}:")
            if role == "assistant":
                lines.append(f'    instructions: "{instructions_escaped}. You can search the web, manage schedules, and remember past conversations. Use your tools proactively."')
            else:
                lines.append(f'    instructions: "You are a {role} agent. {instructions_escaped} Use your tools proactively to help with {role}-related tasks."')
            lines.append(f'    model: {model}')
            lines.append("    memory: false")
            lines.append("")
            agents_added.add(role)

    # Channels section with multiple channels per platform supported
    lines.append("channels:")
    for channel_key, channel in channels.items():
        platform = channel["platform"]
        role = channel["role"] 
        env_var = channel["env_var"]
        info = channel["info"]
        
        lines.append(f"  {channel_key}:")
        lines.append(f"    platform: {platform}")
        lines.append(f"    token: ${{{env_var}}}")
        lines.append("    group_policy: mention_only")
        
        allowed_env = info.get("allowed_users_env")
        if allowed_env:
            lines.append(f"    allowed_users: ${{{allowed_env}}}")
            
        lines.append("    # auto_approve_tools: true")
        lines.append("                               # Chat bots cannot show CLI approval prompts; safe tools auto-approved by default.")
        
        if platform == "whatsapp":
            lines.append("    phone_number_id: ${WHATSAPP_PHONE_NUMBER_ID}")

        # Plugin config-only fields collected during onboarding (Issue #2801):
        # a channel's own keys (e.g. IRC's ``server``) written verbatim so they
        # reach the adapter via ChannelConfigSchema(extra="allow").
        for cfg_key, cfg_val in (channel.get("config") or {}).items():
            safe_val = str(cfg_val).replace('\\', '\\\\').replace('"', '\\"')
            lines.append(f'    {cfg_key}: "{safe_val}"')

        # Routing to specific agent
        lines.append("    routes:")
        lines.append(f"      default: {role}")
        lines.append("")

    # Legacy routing block
    lines.append("routing:")
    lines.append(f"  default: {agent_name}")
    lines.append("")
    
    return "\n".join(lines)


def _generate_bot_yaml(platforms: List[str], agent_name: str = "assistant", agent_instructions: str = "", agent_names: Optional[List[str]] = None) -> str:
    """Generate bot.yaml content compatible with BOTH ``praisonai bot start``
    and ``praisonai gateway start``.

    Includes:
      - ``agent:`` (singular) — legacy single-bot schema used by ``bot start``.
      - ``agents:`` (plural) — required by the gateway validator so the same
        file can boot a daemonised gateway (which binds ``/health`` on 8765).
        When ``agent_names`` lists more than one agent every one is declared so
        a programmatic caller's full roster is honoured (Issue #3985); the
        channel routes to ``agent_name`` (the first).
      - ``channels:`` — per-platform, with env-var references so secrets stay
        in ``~/.praisonai/.env``.
    """
    roster = list(dict.fromkeys(agent_names)) if agent_names else [agent_name]
    if agent_name not in roster:
        roster.insert(0, agent_name)
    # Sanitize instructions for YAML safety
    instructions = agent_instructions or "You are a helpful AI assistant."
    instructions = instructions.rstrip('. ')  # Remove trailing periods to avoid double periods
    instructions_escaped = instructions.replace('\\', '\\\\').replace('"', '\\"')  # Escape quotes and backslashes
    # Lead with the provider the operator already has (Issue #5609).
    model = _detected_model()

    from praisonai_bot.bots._config_schema import GATEWAY_SCHEMA_HEADER

    lines = [GATEWAY_SCHEMA_HEADER.rstrip("\n"),
             "# Generated by `praisonai onboard`. Works with both",
             "# `praisonai bot start` (single-bot) and `praisonai gateway start`",
             "# (multi-bot daemon exposing /health on 8765).",
             ""]

    # Gateway server block — consumed by `gateway start`, ignored by `bot start`.
    lines.append("gateway:")
    lines.append('  host: "127.0.0.1"')
    lines.append("  port: 8765")
    lines.append("")

    # Legacy single-agent block — consumed by `bot start`.
    lines.append("agent:")
    lines.append(f'  name: "{agent_name}"')
    lines.append(f'  instructions: "{instructions_escaped}. You can search the web, manage schedules, and remember past conversations. Use your tools proactively."')
    lines.append(f'  model: "{model}"')
    lines.append("  # tools: []                  # Uncomment to override auto-injected defaults")
    lines.append("                               # (search_web, schedule_*, store_memory, search_memory, …)")
    lines.append("")

    # Multi-agent block — REQUIRED by `gateway start`, ignored by `bot start`.
    lines.append("agents:")
    for idx, name in enumerate(roster):
        lines.append(f"  {name}:")
        if idx == 0:
            lines.append(f'    instructions: "{instructions_escaped}. You can search the web, manage schedules, and remember past conversations. Use your tools proactively."')
        else:
            lines.append(f'    instructions: "You are the {name} agent. {instructions_escaped}. Use your tools proactively."')
        lines.append(f'    model: {model}')
        lines.append("    memory: false")
        lines.append("    # tools: []                # Override auto-injected defaults here")
        lines.append("")

    # Channels section — shared by both commands.
    lines.append("channels:")
    for plat in platforms:
        info = PLATFORMS.get(plat, {})
        env_var = info.get("token_env", f"{plat.upper()}_BOT_TOKEN")
        lines.append(f"  {plat}:")
        lines.append(f"    platform: {plat}")
        lines.append(f"    token: ${{{env_var}}}")
        lines.append("    group_policy: mention_only")
        allowed_env = info.get("allowed_users_env")
        if allowed_env:
            lines.append(f"    allowed_users: ${{{allowed_env}}}")
        lines.append("    # auto_approve_tools: true # Chat bots cannot show CLI approval prompts; safe tools auto-approved by default.")
        lines.append("                               # Set to false only if you add destructive tools AND have a chat-level approval flow.")
        lines.append('    ack_emoji: "⏳"            # Show processing indicator during long agent operations')
        lines.append('    done_emoji: "✅"           # Replace ack_emoji when operation completes')
        lines.append('    ack_scope: "group-mentions" # Who gets acked: off | direct | group-mentions | group-all | all')
        if plat == "whatsapp":
            lines.append("    phone_number_id: ${WHATSAPP_PHONE_NUMBER_ID}")
        # Gateway-style routing (ignored by `bot start` which uses top-level routing).
        lines.append("    routes:")
        lines.append(f"      default: {agent_name}")
    lines.append("")

    # Legacy routing block — consumed by `bot start`.
    lines.append("routing:")
    lines.append(f"  default: {agent_name}")
    lines.append("")
    return "\n".join(lines)


class OnboardWizard:
    """Interactive onboarding wizard using rich prompts."""

    def __init__(self):
        self.selected_platforms: List[str] = []
        self.channels: Dict[str, Dict] = {}  # channel_key -> {platform, token, role, env_var}
        self.tokens: Dict[str, str] = {}  # legacy/fallback compatibility
        self.agent_name: str = "assistant"
        self.agent_instructions: str = "You are a helpful AI assistant."
        self.config_path: str = "bot.yaml"

    def run(self) -> None:
        """Run the wizard interactively."""
        try:
            from rich.console import Console
            from rich.prompt import Prompt, Confirm
            from rich.panel import Panel
        except ImportError:
            self._run_plain()
            return

        console = Console()

        non_interactive = _is_non_interactive()

        # Welcome
        console.print(Panel(
            "[bold]Welcome to PraisonAI Bot Setup[/bold]\n\n"
            "This wizard will help you set up your AI bot in a few steps.\n"
            "You'll need a bot token from your chosen platform.",
            title="🤖 PraisonAI Onboard",
            border_style="blue",
        ))
        if non_interactive:
            console.print(
                "[dim]Non-interactive mode (PRAISONAI_NO_PROMPT=1 or --yes). "
                "Tokens/allowlists taken from env vars; missing values left blank. "
                "Existing bot.yaml will be kept (no overwrite).[/dim]"
            )

        # Step 1: Platform and channel selection
        console.print("\n[bold]Step 1: Configure your bot channels[/bold]\n")
        console.print(
            "You can create multiple bots on the same platform for different roles.\n"
            "For example: @company_cfo_bot, @company_ops_bot, @company_content_bot\n"
        )
        available = _available_platforms()
        for key, info in available.items():
            suffix = " [dim](plugin)[/dim]" if info.get("plugin") else ""
            console.print(f"  [cyan]{key}[/cyan] — {info['name']}{suffix}")

        # Start with first platform
        first_platform = _prompt_ask(
            Prompt,
            "\nChoose your first platform",
            default="telegram",
        ).strip().lower()
        
        if first_platform not in available:
            console.print(f"[red]Unknown platform: {first_platform}[/red]")
            return
            
        self.selected_platforms = [first_platform]
        
        # Configure first channel
        self._configure_channel(console, Prompt, first_platform, is_first=True)
        
        # Ask for additional channels
        while True:
            add_another = _confirm_ask(
                Confirm,
                f"\nAdd another bot channel?",
                default=False,
            )
            if not add_another:
                break
                
            # Ask for platform
            platform = _prompt_ask(
                Prompt,
                f"Platform ({', '.join(available)})",
                default=first_platform,
            ).strip().lower()
            
            if platform not in available:
                console.print(f"[red]Unknown platform: {platform}[/red]")
                continue
                
            if platform not in self.selected_platforms:
                self.selected_platforms.append(platform)
                
            self._configure_channel(console, Prompt, platform, is_first=False)
        
        # Step 2: Configure tokens
        env_to_save = self._configure_tokens(console, Prompt)

        # Persist everything collected above to ~/.praisonai/.env
        env_file = _save_env_vars(env_to_save)
        if env_file:
            console.print(f"\n  [green]✓[/green] Secrets saved to [cyan]{env_file}[/cyan] (chmod 600)")

        # Step 3: Test connection
        console.print("\n[bold]Step 3: Test connection[/bold]\n")
        for channel_key, channel in self.channels.items():
            if channel["token"]:
                console.print(f"  Testing {channel_key}...", end=" ")
                try:
                    result = asyncio.run(self._probe_channel(channel))
                    if result.ok:
                        console.print(f"[green]✓ @{result.bot_username}[/green] ({result.elapsed_ms:.0f}ms)")
                    else:
                        console.print(f"[red]✗ {result.error}[/red]")
                except Exception as e:
                    console.print(f"[red]✗ {str(e)[:100]}[/red]")

        # Step 4: Agent configuration
        #
        # We no longer ask for an agent name and instructions up-front:
        # 95% of first-time users pressed Enter through both prompts, and
        # the remaining 5% are better served editing the generated bot.yaml
        # afterwards (which also shows them the full schema). Defaults are
        # already set in __init__.
        console.print(
            "\n[bold]Step 4: Agent defaults applied[/bold] "
            f"[dim](name=[cyan]{self.agent_name}[/cyan], "
            f"instructions=[cyan]{self.agent_instructions!r}[/cyan] — "
            "edit bot.yaml to customise)[/dim]"
        )

        # Step 4b: Ensure a stable GATEWAY_AUTH_TOKEN is persisted. Without
        # this the gateway server auto-generates a random token on every
        # start (see server.py _check_auth), which means the dashboard link
        # we show in the Done panel would rotate each restart. Persisting
        # one value to ~/.praisonai/.env keeps clicks working across
        # daemon restarts.
        existing_gateway_token = _read_env_value("GATEWAY_AUTH_TOKEN")
        if not existing_gateway_token:
            import secrets as _secrets
            self._gateway_token = _secrets.token_hex(16)
            _save_env_vars({"GATEWAY_AUTH_TOKEN": self._gateway_token})
        else:
            self._gateway_token = existing_gateway_token

        # Step 5: Generate config
        #
        # We write to the canonical default path without asking. An earlier
        # free-text "Config file path" prompt caused real user pain: typing
        # 'n' (meaning 'no') created a literal file named ``n`` in cwd. The
        # canonical path is discoverable via ``praisonai doctor`` and is
        # honoured by both ``praisonai bot start`` and ``praisonai gateway
        # start`` with zero flags. Overwrite-confirm still guards existing
        # configs so power users who hand-edited the file aren't surprised.
        console.print("\n[bold]Step 5: Generate configuration[/bold]\n")
        yaml_content = _generate_bot_yaml_multi_channel(
            self.channels,
            agent_name=self.agent_name,
            agent_instructions=self.agent_instructions,
        )

        from praisonai_bot._code_bridge import import_code_module

        default_bot_config_path = import_code_module("praisonai_code.cli._paths").default_bot_config_path
        self.config_path = str(default_bot_config_path())
        os.makedirs(os.path.dirname(os.path.abspath(self.config_path)) or ".", exist_ok=True)

        if os.path.exists(self.config_path):
            if not _confirm_ask(
                Confirm,
                f"  {self.config_path} exists. Overwrite with fresh config?",
                default=False,
            ):
                console.print("  [dim]Kept existing file[/dim]")
                return

        from ...gateway.admin import _replace_gateway_config

        _replace_gateway_config(self.config_path, yaml_content)
        console.print(f"  [green]✓[/green] Written to [cyan]{self.config_path}[/cyan]")

        # Step 5c: Verify a real agent turn (#4042). The channel probe above
        # proves the token works; it never proves the agent's model credential
        # is present/valid. Run one bounded turn now so a missing/invalid model
        # key surfaces at setup, not on the first user message. Skipped when no
        # channel has a token, and opt-out via PRAISONAI_NO_VERIFY_TURN=1.
        self._verify_turn(console.print)

        # Step 6: Optional daemon install
        # Guard: refuse to install a daemon that has no tokens — it would loop
        # in a crash-restart cycle. List the channels missing tokens so the
        # user can rerun onboard once they have them.
        daemon_success = False
        missing_tokens = [
            channel_key
            for channel_key, channel in self.channels.items()
            if not channel["token"]
        ]
        if missing_tokens:
            console.print(
                f"\n  [yellow]⚠[/yellow] Skipping daemon install — missing token(s) for: "
                f"[bold]{', '.join(missing_tokens)}[/bold]."
            )
            console.print(
                "  [dim]Re-run [cyan]praisonai onboard[/cyan] once you have the token(s) and "
                "the service will be installed automatically.[/dim]"
            )
        else:
            # Install the daemon by default — no prompt. The previous
            # "Install as background service (daemon)? [Y/n]" question
            # confused non-developer users ("what does daemon mean?") and
            # 95% answered Yes anyway. If they really don't want it, they
            # run `praisonai gateway uninstall` afterwards. This keeps the
            # onboarding 'do-the-thing-for-me' feel instead of 'quiz me'.
            daemon_success = self._install_daemon_with_feedback(
                console.print, self.config_path
            )

        # Step 5b: Generate magic link
        # Generate a magic link for easy access to the gateway dashboard
        _magic_link_url = "(not available)"
        try:
            from praisonai_bot.cli.commands.mint_link import mint_fresh_link
            _magic_link_url = mint_fresh_link(ttl=600)  # 10 minutes
        except Exception:
            pass
        
        # Done panel. Commands referenced here must exist in `praisonai --help`.
        # OS-aware daemon management hints: non-developers struggle to find
        # launchctl/systemctl invocations themselves, so we surface the exact
        # line for their platform. Label ``ai.praison.bot`` is used for launchd,
        # while ``praisonai-bot`` is used for systemd.
        _tok = getattr(self, "_gateway_token", "")
        _masked = (_tok[:4] + "…" + _tok[-4:]) if len(_tok) >= 10 else "(set)"
        _health_url = "http://127.0.0.1:8765/health"
        _info_url = "http://127.0.0.1:8765/info"
        import platform as _platform  # stdlib, free
        _os = _platform.system().lower()
        if _os == "darwin":
            _restart_cmd = "launchctl kickstart -k gui/$(id -u)/ai.praison.bot"
        elif _os == "linux":
            _restart_cmd = "systemctl --user restart praisonai-bot"
        elif _os == "windows":
            _restart_cmd = "schtasks /End /TN PraisonAIGateway && schtasks /Run /TN PraisonAIGateway"
        else:
            _restart_cmd = "praisonai gateway install  # re-run installer"
        # Adjust headline based on daemon install success
        daemon_running_text = (
            "Your bot is now running in the background." if daemon_success
            else "Configuration complete."
        )
        
        console.print(Panel(
            f"[bold green]Setup complete![/bold green] "
            f"[dim]{daemon_running_text}[/dim]\n\n"
            f"[bold]🔗 Quick Access (magic link - expires in 10 min):[/bold]\n"
            f"  [cyan]{_magic_link_url}[/cyan]\n"
            f"  [dim]Click to authenticate instantly (no token needed)[/dim]\n\n"
            f"[bold]🦅 Dashboard UI:[/bold]\n"
            f"  [cyan]praisonai dashboard[/cyan]     [dim]→ http://127.0.0.1:8082[/dim]\n\n"
            f"[bold]Gateway endpoints:[/bold]\n"
            f"  Health (public):  [cyan]{_health_url}[/cyan]\n"
            f"  Info (authed):    [cyan]{_info_url}[/cyan]\n"
            f"  [dim]Use header: Authorization: Bearer {_masked}[/dim]\n"
            f"  [dim]Token stored in ~/.praisonai/.env as GATEWAY_AUTH_TOKEN[/dim]\n\n"
            f"[bold]Generate fresh magic links:[/bold]\n"
            f"  [cyan]praisonai gateway mint-link[/cyan]  [dim]# get a new magic link[/dim]\n\n"
            f"[bold]Manage the daemon:[/bold]\n"
            f"  [cyan]praisonai gateway status[/cyan]     [dim]# is it running?[/dim]\n"
            f"  [cyan]praisonai gateway logs[/cyan]       [dim]# tail the logs[/dim]\n"
            f"  [cyan]{_restart_cmd}[/cyan]\n"
            f"  [cyan]praisonai gateway uninstall[/cyan]  [dim]# remove the daemon[/dim]\n\n"
            f"[bold]Re-run or reconfigure:[/bold]\n"
            f"  [cyan]praisonai onboard[/cyan]            [dim]# change tokens / add platforms[/dim]\n"
            f"  [cyan]praisonai gateway start[/cyan]      [dim]# run in foreground (skip the daemon)[/dim]\n"
            f"  [cyan]praisonai doctor[/cyan]             [dim]# diagnose the whole stack[/dim]",
            title="✅ Done",
            border_style="green",
        ))

    def _configure_channel(self, console, prompt_cls, platform: str, is_first: bool = False) -> None:
        """Configure a single channel for a platform."""
        info = _available_platforms().get(platform, PLATFORMS.get(platform, {}))
        
        if is_first:
            # For first channel, use default channel name
            role = ""
            channel_key = platform
        else:
            # For additional channels, ask for role
            role = _prompt_ask(
                prompt_cls,
                f"Role for this {info['name']} bot (e.g., 'cfo', 'ops', 'support')",
                default="",
            ).strip().lower()
            # Sanitize role: only allow alphanumeric and underscores
            role = re.sub(r"[^a-z0-9_]+", "_", role).strip("_")
            
            if role:
                channel_key = f"{platform}_{role}"
                # Ensure channel key is unique
                if channel_key in self.channels:
                    console.print(f"[red]Channel '{channel_key}' already exists. Choose a different role.[/red]")
                    return
            else:
                # Count existing channels for this platform
                existing_count = sum(1 for k in self.channels.keys() if k.startswith(f"{platform}"))
                channel_key = f"{platform}_{existing_count + 1}"
        
        # Generate environment variable name
        if role:
            env_var = f"{platform.upper()}_{role.upper()}_BOT_TOKEN"
        else:
            # Use standard name for single channel
            env_var = info["token_env"]
            
        # Store channel configuration. ``config`` collects plugin-declared
        # config-only fields (a ``ChannelField`` with no ``env`` fallback, e.g.
        # IRC's ``server``) so they land in bot.yaml under this channel instead
        # of being silently skipped by the wizard (Issue #2801).
        self.channels[channel_key] = {
            "platform": platform,
            "role": role or "assistant",
            "env_var": env_var,
            "token": "",
            "info": info,
            "config": {},
        }
        
        console.print(f"  [green]✓[/green] Configured channel '[cyan]{channel_key}[/cyan]' (env: [cyan]{env_var}[/cyan])")

    def _configure_tokens(self, console, prompt_cls) -> Dict[str, Optional[str]]:
        """Configure tokens for all channels."""
        console.print("\n[bold]Step 2: Configure tokens[/bold]\n")
        console.print(
            "  [dim]Press Enter to keep the existing value, or type a new one to update.[/dim]\n"
        )
        env_to_save: Dict[str, Optional[str]] = {}

        def _mask(value: str) -> str:
            if not value:
                return ""
            if len(value) <= 6:
                return "*" * len(value)
            return f"{value[:2]}{'*' * (len(value) - 4)}{value[-2:]}"

        for channel_key, channel in self.channels.items():
            platform = channel["platform"]
            role = channel["role"]
            env_var = channel["env_var"]
            info = channel["info"]
            existing = os.environ.get(env_var, "")

            console.print(f"\n[bold]Channel: {channel_key}[/bold]")
            
            if existing:
                console.print(
                    f"  [green]✓[/green] {info['name']}: {env_var} = [cyan]{_mask(existing)}[/cyan]"
                )
                console.print(f"    [dim]{info['token_help']}[/dim]")
                new_token = _prompt_ask(
                    prompt_cls,
                    f"  Update token for {channel_key}? (Enter = keep current)",
                    password=True,
                    default="",
                    show_default=False,
                )
                if new_token:
                    channel["token"] = new_token
                    os.environ[env_var] = new_token
                    env_to_save[env_var] = new_token
                    console.print("  [green]✓[/green] Token updated")
                else:
                    channel["token"] = existing
            else:
                console.print(f"  [dim]{info['token_help']}[/dim]")
                token = _prompt_ask(
                    prompt_cls,
                    f"  Token for {channel_key} ({env_var})",
                    password=True,
                    default="",
                    show_default=False,
                )
                if token:
                    channel["token"] = token
                    os.environ[env_var] = token
                    env_to_save[env_var] = token
                    console.print("  [green]✓[/green] Token captured")
                else:
                    console.print(
                        f"  [yellow]⚠[/yellow] No token — you'll need to set {env_var} before starting"
                    )

            # Handle extra env vars (e.g., Slack app token)
            for extra_env, extra_desc in info.get("extra_env", {}).items():
                existing_extra = os.environ.get(extra_env, "")
                if existing_extra:
                    console.print(
                        f"    [green]✓[/green] {extra_env} = [cyan]{_mask(existing_extra)}[/cyan]"
                    )
                    new_extra = _prompt_ask(
                        prompt_cls,
                        f"    Update {extra_desc}? (Enter = keep current)",
                        password=True,
                        default="",
                        show_default=False,
                    )
                    if new_extra:
                        os.environ[extra_env] = new_extra
                        env_to_save[extra_env] = new_extra
                        console.print(f"    [green]✓[/green] {extra_env} updated")
                else:
                    extra_val = _prompt_ask(
                        prompt_cls,
                        f"  {extra_desc} ({extra_env})",
                        password=True,
                        default="",
                        show_default=False,
                    )
                    if extra_val:
                        os.environ[extra_env] = extra_val
                        env_to_save[extra_env] = extra_val

            # Plugin config-only fields (Issue #2801): a ``ChannelField`` with
            # no ``env`` fallback (e.g. IRC's ``server``) is written into
            # bot.yaml under this channel, not to the .env file. Without this,
            # required config-only fields were never surfaced and the user hit a
            # runtime error at gateway start. ``extra_env`` above already covers
            # env-backed fields, so we prompt only the rest here.
            env_backed = set((info.get("extra_env") or {}).keys())
            for spec in info.get("config_fields", []):
                field_name = getattr(spec, "name", None)
                field_env = getattr(spec, "env", None)
                if not field_name or (field_env and field_env in env_backed):
                    continue
                field_prompt = getattr(spec, "prompt", "") or field_name
                required = getattr(spec, "required", False)
                secret = getattr(spec, "secret", False)
                label = f"  {field_prompt} ({field_name})"
                if required:
                    label += " [required]"
                value = _prompt_ask(
                    prompt_cls,
                    label,
                    password=secret,
                    default="",
                    show_default=False,
                ).strip()
                if value:
                    channel.setdefault("config", {})[field_name] = value
                elif required:
                    console.print(
                        f"  [yellow]⚠[/yellow] Required field '{field_name}' left "
                        f"blank — set it in bot.yaml before starting."
                    )

            # Optional bespoke setup hook (Issue #2801): a descriptor MAY expose
            # ``setup(io)`` for multi-step flows the declarative field list can't
            # express. Best-effort; returned values are merged into the channel
            # config (or the .env file when the key names an env var).
            descriptor = info.get("descriptor")
            setup_hook = getattr(descriptor, "setup", None) if descriptor else None
            if callable(setup_hook):
                try:
                    collected = setup_hook(self) or {}
                except Exception as exc:  # never let a plugin break onboarding
                    console.print(
                        f"  [yellow]⚠[/yellow] Channel setup hook failed: {str(exc)[:100]}"
                    )
                    collected = {}
                for k, v in (collected or {}).items():
                    if not v:
                        continue
                    if k.isupper() and "_" in k:
                        os.environ[k] = v
                        env_to_save[k] = v
                    else:
                        channel.setdefault("config", {})[k] = v

            # Configure allowlist for this channel
            allowed_env = info.get("allowed_users_env")
            if allowed_env:
                existing_allow = os.environ.get(allowed_env, "").strip()
                if existing_allow:
                    console.print(
                        f"  [green]✓[/green] {allowed_env} = [cyan]{existing_allow}[/cyan]"
                    )
                    console.print(
                        f"    [dim]{info.get('user_id_help', 'Comma-separated user IDs')}[/dim]"
                    )
                    new_allow = _prompt_ask(
                        prompt_cls,
                        f"  Update allowed users for {channel_key}? (Enter = keep, 'clear' = remove)",
                        default="",
                        show_default=False,
                    ).strip()
                    if new_allow.lower() == "clear":
                        os.environ.pop(allowed_env, None)
                        env_to_save[allowed_env] = None
                        console.print(
                            "  [yellow]✓ Allowlist cleared — nobody is admitted until you add a user or set unknown_user_policy: allow[/yellow]"
                        )
                    elif new_allow:
                        new_allow = new_allow.replace(" ", "")
                        os.environ[allowed_env] = new_allow
                        env_to_save[allowed_env] = new_allow
                        console.print("  [green]✓[/green] Allowlist updated")
                else:
                    console.print(
                        f"  [bold]🔒 Security — restrict who can use {channel_key}[/bold]"
                    )
                    console.print(
                        f"  [dim]{info.get('user_id_help', 'Enter comma-separated user IDs')}[/dim]"
                    )
                    allow_val = _prompt_ask(
                        prompt_cls,
                        "  Allowed user IDs (comma-separated, empty = nobody yet)",
                        default="",
                        show_default=False,
                    )
                    allow_val = allow_val.replace(" ", "")
                    if allow_val:
                        os.environ[allowed_env] = allow_val
                        env_to_save[allowed_env] = allow_val
                        console.print(
                            "  [green]✓[/green] Allowlist saved — only listed users can talk to the bot"
                        )
                    else:
                        console.print(
                            f"  [yellow]⚠  Warning:[/yellow] no allowlist set for {channel_key} — nobody is admitted until you add a user or set unknown_user_policy: allow."
                        )

        return env_to_save

    async def _probe_channel(self, channel: Dict):
        """Run a probe for a channel."""
        from praisonai_bot.bots import Bot
        bot = Bot(channel["platform"], token=channel["token"])
        return await bot.probe()

    def _verify_turn(self, print_fn) -> None:
        """Prove one real agent turn against the written config (#4042).

        Reuses the gateway's ``verify_turn_preflight`` so onboarding and
        ``gateway start`` share one code path. Best-effort: a failure warns with
        a clear next step rather than aborting the wizard, since the config is
        already written and the operator may simply need to add a model key.
        """
        if os.environ.get("PRAISONAI_NO_VERIFY_TURN", "").strip().lower() in (
            "1", "true", "yes", "on",
        ):
            return
        if not any(ch.get("token") for ch in self.channels.values()):
            return
        print_fn("\n[bold]Step 5c: Verify the agent replies[/bold]\n")
        print_fn("  Running one test turn ('ping')...", )
        try:
            from praisonai_bot.gateway.preflight import verify_turn_preflight

            ok, detail = asyncio.run(
                verify_turn_preflight(self.config_path, prompt="ping")
            )
        except Exception as exc:  # never let verification break onboarding
            ok, detail = False, str(exc)[:200]
        if ok:
            print_fn("  [green]✓[/green] Agent replied — model credentials work")
        else:
            # Name the provider actually detected (Issue #5609) instead of
            # hardcoding OPENAI_API_KEY, so the remediation hint matches the
            # model onboarding chose (or says none was detected).
            model = _detected_model()
            key_hint = _provider_key_hint(model)
            print_fn(
                f"  [yellow]⚠[/yellow] Agent did not reply: {detail}\n"
                f"  [dim]Set the model/provider API key ({key_hint}) in "
                "~/.praisonai/.env, then re-run [cyan]praisonai onboard[/cyan] or "
                "[cyan]praisonai gateway test --turn ping[/cyan].[/dim]"
            )

    async def _probe(self, platform: str):
        """Run a probe for a platform (legacy method for backward compatibility)."""
        from praisonai_bot.bots import Bot
        bot = Bot(platform, token=self.tokens.get(platform, ""))
        return await bot.probe()

    def _install_daemon_with_feedback(self, print_fn, config_path: str) -> bool:
        """Install daemon with error handling and feedback. Returns success status."""
        try:
            # First check if already installed to make idempotent
            from praisonai_bot.daemon import get_daemon_status, install_daemon
            status = get_daemon_status()
            if status.get("installed") and status.get("running"):
                print_fn(
                    "  ✓ Daemon already installed and running"
                )
                return True
            
            result = install_daemon(config_path=config_path)
            if result.get("ok"):
                print_fn(
                    f"  ✓ {result.get('message', 'Service installed')}"
                )
                return True
            else:
                print_fn(
                    f"  ✗ {result.get('error', 'Install failed')}"
                )
                return False
        except Exception as e:
            print_fn(f"  ✗ {str(e)[:200]}")
            return False

    def _run_plain(self) -> None:
        """Fallback for when rich is not available.

        Parity with the rich path: hidden token input via ``getpass``,
        allowlist prompt, and persistence to
        ``~/.praisonai/.env``.
        """
        available = _available_platforms()
        print("\n=== PraisonAI Bot Setup ===\n")
        print(f"Available platforms: {', '.join(available)}")
        platforms_input = _plain_input(
            "Platform(s) [comma-separated, default=telegram]: ",
            default="telegram",
        ).strip() or "telegram"
        self.selected_platforms = [p.strip().lower() for p in platforms_input.split(",")]

        env_to_save: Dict[str, str] = {}
        for plat in self.selected_platforms:
            info = available.get(plat, {})
            env_var = info.get("token_env", f"{plat.upper()}_BOT_TOKEN")
            existing = os.environ.get(env_var)
            if existing:
                self.tokens[plat] = existing
            else:
                print(f"\n  {info.get('token_help', '')}")
                token = _plain_getpass(f"  {env_var} (hidden): ").strip()
                if token:
                    os.environ[env_var] = token
                    env_to_save[env_var] = token
                    self.tokens[plat] = token

            allowed_env = info.get("allowed_users_env")
            if allowed_env and not os.environ.get(allowed_env):
                print(f"\n  🔒 {info.get('user_id_help', 'Enter allowed user IDs')}")
                allow = _plain_input(
                    "  Allowed user IDs (comma-separated, empty = nobody yet): ",
                    default="",
                ).strip().replace(" ", "")
                if allow:
                    os.environ[allowed_env] = allow
                    env_to_save[allowed_env] = allow
                else:
                    print("  ⚠  No allowlist — nobody is admitted until you add a user or set unknown_user_policy: allow.")

            # Home-channel prompt intentionally removed — see PLATFORMS
            # docstring above. No code path consumes home_channel today.

        env_file = _save_env_vars(env_to_save)
        yaml_content = _generate_bot_yaml(self.selected_platforms)
        from praisonai_bot._code_bridge import import_code_module

        default_bot_config_path = import_code_module("praisonai_code.cli._paths").default_bot_config_path
        cfg_path = default_bot_config_path()
        os.makedirs(cfg_path.parent, exist_ok=True)
        from ...gateway.admin import _replace_gateway_config

        _replace_gateway_config(cfg_path, yaml_content)
        print(f"\n✓ Written to {cfg_path}")
        if env_file:
            print(f"✓ Secrets saved to {env_file} (chmod 600)")

        # Parity with rich flow: install daemon by default (no prompt)
        # when every selected platform has a token captured.
        if self.selected_platforms and all(
            p in self.tokens or os.environ.get(
                PLATFORMS.get(p, {}).get("token_env", f"{p.upper()}_BOT_TOKEN")
            )
            for p in self.selected_platforms
        ):
            self._install_daemon_with_feedback(print, str(cfg_path))

        print("\nNext steps:")
        print("  praisonai gateway status     # check if the daemon is running")
        print("  praisonai gateway logs       # see what the bot is doing")
        print("  praisonai onboard            # change tokens / add platforms")
        print(f"  praisonai gateway start --config {cfg_path}   # foreground run (no daemon)")


def run_onboard() -> None:
    """Entry point for 'praisonai onboard' command."""
    wizard = OnboardWizard()
    wizard.run()
