"""
Bot CLI commands for PraisonAI.

Provides CLI commands for managing messaging bots with full tool support.
Inspired by moltbot's comprehensive CLI options.

Features:
- Browser control integration
- Skills/tools enabling
- YAML agent configuration
- Memory support
- Knowledge/RAG integration
- Web search capability
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, Dict, List, NoReturn, Optional

from praisonai_bot.bots._channel_access import (
    ACCESS_KEYS, CONFIG_ONLY, access_setting, channel_access_kwargs, channel_settings, denies_unknown,
    is_sender_blocked, split_ids, user_ids, web_responds_to_all, whatsapp_filter, with_settings,
)
from praisonai_bot.bots._streaming import StreamingConfig

logger = logging.getLogger(__name__)


class BotStartupError(SystemExit):
    """A bot could not be started — the CLI must exit non-zero.

    Subclasses :class:`SystemExit` so every existing call site (the Typer
    commands, the legacy argparse dispatcher, a supervisor invoking the CLI)
    gets a real non-zero process exit with no rewiring, while tests can still
    assert on it by name and read ``.message``. Previously each of these paths
    printed ``Error: ...`` and ``return``\\ ed, so ``praisonai bot start
    --config /nope.yaml`` exited **0** and any script or systemd unit treating
    exit 0 as success was misled.
    """

    def __init__(self, message: str, code: int = 1) -> None:
        self.message = message
        super().__init__(code)


def _fail(message: str, *hints: str) -> NoReturn:
    """Print an operator-facing error (plus hints) and exit non-zero."""
    print(message)
    for hint in hints:
        print(hint)
    raise BotStartupError(message)


_LIMIT_KEYS = ("max_budget", "max_execution_time", "max_steps")
_AGENT_FILE_KEYS = ("name", "instructions", "model", "llm", "knowledge", "tools", *_LIMIT_KEYS)


def _fill_env(value: Any) -> Any:
    """Replace ``${VAR}`` as in a bot file, also without praisonai-code; an unset one stays."""
    if isinstance(value, str):
        return re.sub(r"\$\{([^}]+)\}", lambda m: os.environ.get(m[1], m[0]), value)
    if isinstance(value, dict):
        return {k: _fill_env(v) for k, v in value.items()}
    return [_fill_env(v) for v in value] if isinstance(value, list) else value


async def _serve_bot(bot: Any) -> None:
    """Start ``bot`` and stay up until its inbound source stops.

    Adapters split into two shapes. Telegram/Discord/Slack block inside
    ``start()`` for the life of the connection. Linear, Webhook, Email,
    AgentMail and WhatsApp-cloud instead arm a server or spawn a background
    task and *return* — so a bare ``asyncio.run(bot.start())`` closed the loop
    and tore the listening socket down immediately, and the command exited 0
    having printed "Press Ctrl+C to stop". Mirrors the fix already applied to
    ``Bot.start()`` (Issue #2869): once ``start()`` returns, hold the loop open
    while the adapter still reports ``is_running``.
    """
    await bot.start()
    try:
        for attr in ("_poll_task", "_run_task", "_serve_task"):
            task = getattr(bot, attr, None)
            if task is not None and hasattr(task, "__await__"):
                await task
                return
        while getattr(bot, "is_running", False):
            await asyncio.sleep(0.5)
    finally:
        if getattr(bot, "is_running", False):
            try:
                await bot.stop()
            except Exception:  # pragma: no cover - best-effort shutdown
                # e.g. WhatsApp-web's neonize Go threads may already be gone.
                logger.debug("Error during bot shutdown", exc_info=True)


def _run_bot(bot: Any) -> None:
    """Synchronous entry point: serve ``bot`` until stopped or interrupted."""
    try:
        asyncio.run(_serve_bot(bot))
    except KeyboardInterrupt:
        print("\nStopping bot...")
        try:
            asyncio.run(bot.stop())
        except Exception:  # pragma: no cover - best-effort shutdown
            logger.debug("Error during bot shutdown", exc_info=True)


@dataclass
class BotCapabilities:
    """Capabilities configuration for bot instances.
    
    Enables various agent capabilities when running bots.
    All capabilities are opt-in for zero performance impact.
    """
    
    # Browser control
    browser: bool = False
    browser_profile: str = "default"
    browser_headless: bool = False
    
    # Tools and skills
    tools: List[str] = field(default_factory=list)
    default_tools: bool = True  # False after an empty ``tools:`` list in the agent settings
    skills: List[str] = field(default_factory=list)
    skills_dir: Optional[str] = None
    
    # Memory
    memory: bool = False
    memory_provider: str = "default"
    
    # Knowledge/RAG
    knowledge: bool = False
    knowledge_sources: List[str] = field(default_factory=list)
    
    # Web search
    web_search: bool = False
    web_search_provider: str = "duckduckgo"
    
    # Execution
    sandbox: bool = False
    exec_enabled: bool = False
    auto_approve: bool = False
    
    # Optional primitive override
    recipe: Optional[str] = None
    
    # Model settings
    model: Optional[str] = None
    thinking: Optional[str] = None  # off, minimal, low, medium, high
    
    # Audio (TTS/STT)
    tts: bool = False  # Enable TTS tool
    tts_voice: str = "alloy"  # TTS voice
    tts_model: Optional[str] = None  # TTS model (default: openai/gpt-audio-1.5)
    auto_tts: bool = False  # Auto-convert responses to speech
    stt: bool = False  # Enable STT tool
    stt_model: Optional[str] = None  # STT model (default: openai/gpt-transcribe)
    
    # Streaming
    stream: bool = False  # Enable progressive streaming responses
    stream_edit_interval: int = 700  # Minimum interval between message edits (ms)
    
    # Group behavior
    group_policy: str = "mention_only"  # respond_all, mention_only, command_only
    allow_silence: bool = False  # Allow agent to return NO_REPLY to stay silent
    silence_token: Optional[str] = None  # Custom silence token

    # Inbound admission policy (Issue #5093): deny (default) | pair | allow.
    # Wired from bot.yaml so `praisonai bot start` honours the same field the
    # gateway path already reads.
    unknown_user_policy: Optional[str] = None
    owner_user_id: Optional[str] = None  # Owner user ID for pairing approvals
    # The channel's access settings, keyed as in the YAML (allowed_users, ...).
    access: Dict[str, Any] = field(default_factory=dict)

    # What the channel block of the file sets, for ``with_settings``.
    channel: Dict[str, Any] = field(default_factory=dict)

    # Bot-to-bot inbound opt-in + loop guard (Issue #5062). Default-off keeps
    # today's "drop bot-authored messages" behaviour; wired from bot.yaml so
    # `praisonai bot start` honours the same fields the gateway path reads.
    allow_bots: bool = False
    bot_loop_protection: Optional[Dict[str, Any]] = None
    
    # Session
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    streaming_config: Optional[StreamingConfig] = None

    # Voice replies
    voice_mode: Optional[str] = None  # off, always, match_inbound; wins over auto_tts
    voice: Optional[Any] = None  # The channel's ``voice:`` block; wins over the options

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "browser": self.browser,
            "browser_profile": self.browser_profile,
            "browser_headless": self.browser_headless,
            "tools": self.tools,
            "skills": self.skills,
            "skills_dir": self.skills_dir,
            "memory": self.memory,
            "memory_provider": self.memory_provider,
            "knowledge": self.knowledge,
            "knowledge_sources": self.knowledge_sources,
            "web_search": self.web_search,
            "web_search_provider": self.web_search_provider,
            "sandbox": self.sandbox,
            "exec_enabled": self.exec_enabled,
            "auto_approve": self.auto_approve,
            "model": self.model,
            "thinking": self.thinking,
            "tts": self.tts,
            "tts_voice": self.tts_voice,
            "tts_model": self.tts_model,
            "auto_tts": self.auto_tts,
            "voice_mode": self.voice_mode,
            "voice": self.voice,
            "stt": self.stt,
            "stt_model": self.stt_model,
            "stream": self.stream,
            "stream_edit_interval": self.stream_edit_interval,
            "group_policy": self.group_policy,
            "allow_silence": self.allow_silence,
            "silence_token": self.silence_token,
            "unknown_user_policy": self.unknown_user_policy,
            "owner_user_id": "***" if self.owner_user_id else None,
            "allow_bots": self.allow_bots,
            "bot_loop_protection": self.bot_loop_protection,
            "session_id": self.session_id,
            "user_id": self.user_id,
        }


class BotHandler:
    """Handler for bot CLI commands.
    
    Supports comprehensive tool/capability configuration inspired by moltbot.
    """
    
    @staticmethod
    def _load_dotenv() -> None:
        """Load the nearest .env without the settings only the operator may choose."""
        before = set(os.environ)
        from dotenv import find_dotenv, load_dotenv
        env_path = find_dotenv(usecwd=True)
        load_dotenv(env_path)
        logger.debug(".env file loaded")
        from praisonaiagents.config.project_env import drop_project_env
        drop_project_env(env_path, before)
    
    def start_from_config(self, config_file: str) -> None:
        """Start a bot from a single YAML config file.
        
        The YAML file contains platform, token, and agent configuration
        all in one place — designed for non-developers.
        
        Example YAML::
        
            platform: telegram
            token: "${TELEGRAM_BOT_TOKEN}"
            agent:
              name: "My Assistant"
              instructions: "You are a helpful assistant."
              llm: "gpt-6-luna"
              tools: [search_web]
              memory: true
              web_search: true
        
        Args:
            config_file: Path to the bot YAML configuration file
        """
        self._load_dotenv()
        
        if not os.path.exists(config_file):
            _fail(f"Error: Config file not found: {config_file}")
        
        try:
            # Use the canonical loader
            from praisonai_bot.bots._config_schema import load_and_validate_gateway_yaml
            
            validated_config = load_and_validate_gateway_yaml(config_file)
            
        except ValueError as e:
            _fail(f"Error: Invalid config: {e}")
        except Exception as e:
            _fail(f"Error loading config: {e}")
            
        if not validated_config.channels:
            _fail("Error: No channels configured in bot config")

        channel_name, *other_channels = validated_config.channels
        if other_channels:
            gateway_command = shlex.join(["praisonai", "gateway", "start", "--config", config_file])
            hint = f"Run `{gateway_command}` to start all channels."
            if not validated_config.agents:
                hint = f"Add an `agents:` mapping, then run `{gateway_command}` to start all channels."
            logger.warning(
                "bot start only starts channel %s. Skipping %s. %s",
                channel_name, ", ".join(other_channels), hint,
            )

        channel = validated_config.channels[channel_name]
        
        platform = channel.platform or channel_name
        platform = platform.lower().strip()
        
        token = channel.token
        app_token = channel.app_token or ""
        
        # Build capabilities from validated agent config
        agent_config = validated_config.agent
        if agent_config:
            agent_config_dict = agent_config.model_dump()
            if "tools" not in agent_config.model_fields_set:
                del agent_config_dict["tools"]  # left out is not the same as an empty list
            # Resolve an unset/"auto" model to the detected provider's default
            # (Issue #5609) so a non-OpenAI operator is not handed gpt-4o-mini.
            agent_config_dict["model"] = agent_config.resolved_model()
        else:
            agent_config_dict = {}
            
        capabilities = BotCapabilities(
            memory=agent_config_dict.get("memory", False),
            knowledge=bool(agent_config_dict.get("knowledge", False)),
            knowledge_sources=agent_config_dict.get("knowledge", []) if isinstance(agent_config_dict.get("knowledge"), list) else [],
            web_search=agent_config_dict.get("web_search", False),
            web_search_provider=agent_config_dict.get("web_search_provider", "duckduckgo"),
            # Taken out of the block: ``_load_agent`` adds the tools of both. A file
            # tool is a new object each time, so the agent refused the second one.
            tools=agent_config_dict.pop("tools") if agent_config_dict.get("tools") else [],
            model=agent_config_dict.get("model") or agent_config_dict.get("llm"),
            # A channel that writes ``auto_approve_tools: false`` asks.
            auto_approve=agent_config_dict.get("auto_approve", False)
            and channel_settings(channel.model_dump(exclude_unset=True)).get("auto_approve_tools") is not False,
            stream=channel.streaming.mode != "off" if channel.streaming else False,
            stream_edit_interval=int(channel.streaming.min_interval * 1000) if channel.streaming else 700,
            group_policy=channel.group_policy,
            allow_silence=channel.allow_silence,
            silence_token=channel.silence_token,
            unknown_user_policy=getattr(channel, "unknown_user_policy", None),
            owner_user_id=getattr(channel, "owner_user_id", None),
            access={k: v for k in ACCESS_KEYS if (v := getattr(channel, k, None)) not in (None, [])},
            channel=channel.model_dump(exclude_unset=True),
            allow_bots=bool(getattr(channel, "allow_bots", False)),
            bot_loop_protection=getattr(channel, "bot_loop_protection", None),
            # Only the written keys: the default ``enabled: False`` would switch
            # off a block that sets just ``mode``.
            voice=channel.voice if isinstance(channel.voice, bool)
            else channel.voice.model_dump(exclude_unset=True) if channel.voice is not None
            else (channel.model_extra or {}).get("tts"),
        )

        streaming = channel.streaming
        if capabilities.stream and streaming and (
            platform in ("telegram", "discord", "slack")
            or streaming.show_todos
            or streaming.stream_min_initial_chars
            or streaming.stream_min_preview_dwell_ms
        ):
            capabilities.streaming_config = StreamingConfig.from_dict(streaming.model_dump())

        # Start bot based on platform
        if platform == "telegram":
            self.start_telegram(
                token=token or None,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
            )
        elif platform == "discord":
            self.start_discord(
                token=token or None,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
            )
        elif platform == "slack":
            self.start_slack(
                token=token or None,
                app_token=app_token or None,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
            )
        elif platform == "whatsapp":
            only = whatsapp_filter(dict(channel))
            only["allowed_numbers"] = [
                *(only["allowed_numbers"] or []), *user_ids(dict(channel))] or None
            self.start_whatsapp(
                token=token or None,
                phone_number_id=channel.phone_number_id or None,
                verify_token=channel.verify_token or None,
                # Issue #5146: the shared ``webhook_port`` default is now None
                # (shared-listener mode). The standalone ``bot start`` WhatsApp
                # path always binds its own server, so keep the historical 8080
                # default when unset — preserving prior CLI behaviour.
                webhook_port=channel.webhook_port or 8080,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
                mode=channel.whatsapp_mode if hasattr(channel, 'whatsapp_mode') and channel.whatsapp_mode else "cloud",
                creds_dir=channel.creds_dir if hasattr(channel, 'creds_dir') else None,
                graph_api_version=getattr(channel, "graph_api_version", None),
                **{**only, "respond_to_all": web_responds_to_all(channel)},
            )
        elif platform == "email":
            self.start_email(
                token=token or None,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
                email_address=channel.email_address or "",
                imap_server=channel.imap_server or "",
                smtp_server=channel.smtp_server or "",
            )
        elif platform == "agentmail":
            self.start_agentmail(
                token=token or None,
                agent_file=None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
                inbox_id=channel.inbox_id or "",
                domain=channel.domain or "",
            )
        else:
            # Every other registered platform — the built-ins with an adapter
            # but no bespoke CLI verb (``signal``, ``webhook``, ``local``),
            # entry-point plugin channels, and ``adapter:`` drop-ins. Previously
            # this if/elif chain simply fell off the end: the command printed
            # nothing and exited 0 without starting anything.
            self.start_generic(
                platform=platform,
                token=token or None,
                capabilities=capabilities,
                agent_config_dict=agent_config_dict,
                channel=channel,
                display_policy=validated_config.display,
            )

    def start_generic(
        self,
        platform: str,
        token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
        channel: Optional[Any] = None,
        display_policy: Optional[Dict[str, Any]] = None,
        **extra: Any,
    ) -> None:
        """Start any registered platform through the generic ``Bot`` facade.

        Gives ``signal``, ``webhook`` and ``local`` — which ship adapters but
        never got a hand-written CLI verb — and every entry-point/drop-in plugin
        channel a first-class way in, without a ninth near-identical 90-line
        copy of ``start_telegram``. ``Bot`` already resolves the adapter from
        the platform registry, fills platform tokens from their documented env
        vars, and holds non-blocking adapters open under supervision.

        Args:
            platform: Registered platform name.
            token: Explicit token; falls back to the platform's own env var.
            agent_file: Optional path to an agent configuration file.
            capabilities: Optional capabilities configuration.
            agent_config_dict: Optional agent config dict from bot YAML.
            channel: Optional validated channel schema to source extra kwargs.
            display_policy: Optional display defaults from bot YAML.
            **extra: Additional platform-specific adapter kwargs.
        """
        self._load_dotenv()
        platform = (platform or "").lower().strip()
        if not platform:
            _fail("Error: No platform given")

        try:
            from praisonai_bot.bots._registry import list_platforms

            known = {p.lower() for p in list_platforms()}
        except Exception:
            known = set()
        if known and platform not in known:
            _fail(
                f"Error: Unknown platform '{platform}'",
                f"Registered platforms: {', '.join(sorted(known))}",
            )

        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")

        try:
            from praisonai_bot.bots import Bot
        except ImportError as e:
            _fail(f"Error: Bot adapter import failed. {e}")

        kwargs: Dict[str, Any] = dict(extra)
        streaming = getattr(channel, "streaming", None)
        if streaming is None and capabilities and capabilities.streaming_config is not None:
            kwargs.setdefault("streaming", capabilities.streaming_config)
        if channel is not None:
            # Forward the validated channel's adapter-specific configuration so
            # a ``bot start`` YAML routed through this generic facade reaches the
            # adapter with the same fidelity as the gateway/BotOS path (which
            # passes every channel key straight to ``Bot(...)`` at
            # botos.py:1678). Copying only ``webhook_port`` here silently dropped
            # Signal's ``account``/``bridge_url`` and — the security defect
            # Greptile flagged — the Webhook adapter's ``verify`` (no env
            # fallback), so a configured signature verifier was replaced by the
            # adapter's unverified default. ``Bot`` forwards ``**kwargs`` to the
            # adapter constructor, so this restores that fidelity.
            #
            # ``ChannelConfigSchema`` sets ``extra="allow"`` specifically so an
            # adapter's own config keys survive validation "instead of being
            # silently dropped … so they reach the adapter". Those live in
            # ``model_extra`` — this is where Signal's ``account``/``bridge_url``
            # and the Webhook adapter's ``path``/``verify`` land — so forward
            # them verbatim. Nothing declared as a *facade/session* field is
            # forwarded, so this cannot collide with ``Bot``'s own parameters.
            extra_cfg = dict(getattr(channel, "model_extra", None) or {})
            # The one explicit schema field the Webhook adapter also consumes:
            # ``webhook_port`` (its ``verify``/``path``/``routes`` are extras).
            port = getattr(channel, "webhook_port", None)
            if port is not None:
                extra_cfg.setdefault("webhook_port", port)
            for key, value in extra_cfg.items():
                if key in kwargs or value in (None, ""):
                    continue
                kwargs[key] = value

        if capabilities:
            # ``Bot`` builds the adapter's config from these.
            settings = {k: v for k, v in capabilities.channel.items() if k in CONFIG_ONLY}
            kwargs = {**capabilities.access, **settings, **kwargs}

        agent = self._load_agent(  # ``Bot`` applies the settings of the channel
            agent_file, capabilities, agent_config_dict=agent_config_dict, channel_workspace=False
        )
        try:
            if (streaming is not None or display_policy) and "streaming" not in kwargs:
                from praisonai_bot.bots._registry import resolve_adapter
                from praisonai_bot.bots._streaming import channel_streaming_defaults

                adapter = resolve_adapter(platform)
                if callable(getattr(adapter, "configure_streaming", None)):
                    # Keep omitted fields available for display defaults to fill.
                    options = streaming.model_dump(exclude_unset=True) if streaming is not None else None
                    if display_policy:
                        options = channel_streaming_defaults(
                            platform, options, display={"display": display_policy},
                        ) or options
                    if options is not None:
                        kwargs["streaming"] = options
            bot = Bot(platform, agent=agent, token=token or None, **kwargs)
        except Exception as e:
            _fail(f"Error: Could not build the '{platform}' channel. {e}")

        self._print_startup_info(platform.capitalize(), capabilities)
        _run_bot(bot)

    def start_telegram(
        self,
        token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Start a Telegram bot.
        
        Args:
            token: Telegram bot token (or use TELEGRAM_BOT_TOKEN env var)
            agent_file: Optional path to agent configuration file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
        """
        self._load_dotenv()
        token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
        if not token:
            _fail(
                "Error: Telegram bot token required",
                "Provide via --token or TELEGRAM_BOT_TOKEN environment variable",
            )
        
        # Set auto-approve if enabled - use environment variable (persists across async contexts)
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")
        
        try:
            from praisonai_bot.bots import TelegramBot
        except ImportError as e:
            _fail(
                f"Error: TelegramBot requires python-telegram-bot. {e}",
                "Install with: pip install python-telegram-bot",
            )
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        
        # Create bot config with streaming settings
        from praisonaiagents.bots import BotConfig
        bot_config = with_settings(BotConfig(
            token=token,
            streaming=capabilities.stream if capabilities else False,
            stream_edit_interval_ms=capabilities.stream_edit_interval if capabilities else 700,
            group_policy=capabilities.group_policy if capabilities else "mention_only",
            allow_silence=capabilities.allow_silence if capabilities else False,
            silence_token=capabilities.silence_token if capabilities else None,
            **self._policy_kwargs(capabilities),
        ), capabilities.channel if capabilities else {})
        
        bot = TelegramBot(token=token, agent=agent, config=bot_config)
        
        if capabilities and capabilities.streaming_config is not None:
            bot.configure_streaming(capabilities.streaming_config)
        self._print_startup_info("Telegram", capabilities, policy_applied=True)
        
        _run_bot(bot)
    
    def start_discord(
        self,
        token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Start a Discord bot.
        
        Args:
            token: Discord bot token (or use DISCORD_BOT_TOKEN env var)
            agent_file: Optional path to agent configuration file
            capabilities: Optional capabilities configuration
        """
        self._load_dotenv()
        token = token or os.environ.get("DISCORD_BOT_TOKEN")
        if not token:
            _fail(
                "Error: Discord bot token required",
                "Provide via --token or DISCORD_BOT_TOKEN environment variable",
            )
        
        # Set auto-approve if enabled - use environment variable (persists across async contexts)
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")
        
        try:
            from praisonai_bot.bots import DiscordBot
        except ImportError as e:
            _fail(
                f"Error: DiscordBot requires discord.py. {e}",
                "Install with: pip install discord.py",
            )
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        
        # Create bot config with group and silence settings
        from praisonaiagents.bots import BotConfig
        bot_config = with_settings(BotConfig(
            token=token,
            group_policy=capabilities.group_policy if capabilities else "mention_only",
            allow_silence=capabilities.allow_silence if capabilities else False,
            silence_token=capabilities.silence_token if capabilities else None,
            **self._policy_kwargs(capabilities),
        ), capabilities.channel if capabilities else {})
        
        bot = DiscordBot(token=token, agent=agent, config=bot_config)
        
        if capabilities and capabilities.streaming_config is not None:
            bot.configure_streaming(capabilities.streaming_config)
        self._print_startup_info("Discord", capabilities, policy_applied=True)
        
        _run_bot(bot)
    
    def start_slack(
        self,
        token: Optional[str] = None,
        app_token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Start a Slack bot.
        
        Args:
            token: Slack bot token (or use SLACK_BOT_TOKEN env var)
            app_token: Slack app token (or use SLACK_APP_TOKEN env var)
            agent_file: Optional path to agent configuration file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
        """
        self._load_dotenv()
        token = token or os.environ.get("SLACK_BOT_TOKEN")
        app_token = app_token or os.environ.get("SLACK_APP_TOKEN")
        
        if not token:
            _fail(
                "Error: Slack bot token required",
                "Provide via --token or SLACK_BOT_TOKEN environment variable",
            )

        # Socket Mode is the only inbound transport this command wires up, and
        # it needs an app token. Without one ``SlackBot.start()`` logs a warning
        # and returns having subscribed to nothing — the bot could send but
        # never receive. Fail here instead of pretending to run.
        if not app_token:
            _fail(
                "Error: Slack app token required (Socket Mode)",
                "Provide via --app-token or SLACK_APP_TOKEN environment variable",
                "Create one at https://api.slack.com/apps -> Basic Information "
                "-> App-Level Tokens (scope: connections:write)",
            )
        
        # Set auto-approve if enabled - use environment variable (persists across async contexts)
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")
        
        try:
            from praisonai_bot.bots import SlackBot
        except ImportError as e:
            _fail(
                f"Error: SlackBot requires slack-bolt. {e}",
                "Install with: pip install slack-bolt",
            )
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        
        # Create bot config with group and silence settings
        from praisonaiagents.bots import BotConfig
        # NOTE: ``app_token`` is deliberately NOT passed to ``BotConfig`` — it
        # is not one of its fields and doing so raised
        # ``TypeError: BotConfig.__init__() got an unexpected keyword argument
        # 'app_token'``, so ``praisonai bot slack`` (and ``bot start`` on any
        # Slack channel) could not start at all. Adding the field would have
        # been the same defect one layer along: nothing reads it. Socket Mode
        # reads ``SlackBot._app_token``, which the adapter's own constructor
        # parameter below sets.
        bot_config = with_settings(BotConfig(
            token=token,
            group_policy=capabilities.group_policy if capabilities else "mention_only",
            allow_silence=capabilities.allow_silence if capabilities else False,
            silence_token=capabilities.silence_token if capabilities else None,
            **self._policy_kwargs(capabilities),
        ), capabilities.channel if capabilities else {})
        
        bot = SlackBot(token=token, app_token=app_token, agent=agent, config=bot_config)
        
        if capabilities and capabilities.streaming_config is not None:
            bot.configure_streaming(capabilities.streaming_config)
        self._print_startup_info("Slack", capabilities, policy_applied=True)
        
        _run_bot(bot)
    
    def start_whatsapp(
        self,
        token: Optional[str] = None,
        phone_number_id: Optional[str] = None,
        verify_token: Optional[str] = None,
        webhook_port: int = 8080,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
        mode: str = "cloud",
        creds_dir: Optional[str] = None,
        allowed_numbers: Optional[List[str]] = None,
        allowed_groups: Optional[List[str]] = None,
        respond_to_all: bool = False,
        graph_api_version: Optional[str] = None,
    ) -> None:
        """Start a WhatsApp bot.
        
        Args:
            token: WhatsApp access token (Cloud mode, or WHATSAPP_ACCESS_TOKEN env var)
            phone_number_id: Phone number ID (Cloud mode, or WHATSAPP_PHONE_NUMBER_ID env var)
            verify_token: Webhook verify token (Cloud mode, or WHATSAPP_VERIFY_TOKEN env var)
            webhook_port: Port for webhook server (Cloud mode, default 8080)
            agent_file: Optional path to agent configuration file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
            graph_api_version: Meta Graph API version (Cloud mode, or WHATSAPP_GRAPH_API_VERSION env var)
            mode: Connection mode — 'cloud' (default) or 'web' (experimental)
            creds_dir: Credentials directory for Web mode
            allowed_numbers: Phone numbers the bot may respond to (besides self in Web mode)
            allowed_groups: Group JIDs the bot may respond in
            respond_to_all: If True, respond to every message (no filtering)
        """
        self._load_dotenv()
        mode = (mode or "cloud").lower().strip()
        
        if mode == "web":
            # Web mode: no tokens needed
            print("⚠️  WhatsApp Web mode is EXPERIMENTAL.")
            print("   Uses reverse-engineered protocol. Your number may be banned.")
        else:
            # Cloud mode: tokens required
            token = token or os.environ.get("WHATSAPP_ACCESS_TOKEN")
            phone_number_id = phone_number_id or os.environ.get("WHATSAPP_PHONE_NUMBER_ID")
            verify_token = verify_token or os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
            
            if not token:
                _fail(
                    "Error: WhatsApp access token required (Cloud mode)",
                    "Provide via --token or WHATSAPP_ACCESS_TOKEN environment variable",
                    "Or use --mode web (in a bot file: channels.whatsapp.whatsapp_mode: web) for token-free QR scan mode",
                )
            
            if not phone_number_id:
                _fail(
                    "Error: WhatsApp phone number ID required (Cloud mode)",
                    "Provide via --phone-id or WHATSAPP_PHONE_NUMBER_ID environment variable",
                    "Or use --mode web (in a bot file: channels.whatsapp.whatsapp_mode: web) for token-free QR scan mode",
                )
        
        # Set auto-approve if enabled
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")
        
        try:
            from praisonai_bot.bots import WhatsAppBot
        except ImportError as e:
            _fail(
                f"Error: WhatsAppBot import failed. {e}",
                "Install with: pip install 'praisonai[bot-whatsapp-web]'"
                if mode == "web"
                else "Install with: pip install aiohttp",
            )
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        if allowed_numbers == []:
            allowed_numbers = [""]  # --respond-to is written, but names nobody
        bot = WhatsAppBot(
            token=token or "",
            phone_number_id=phone_number_id or "",
            agent=agent,
            verify_token=verify_token or "",
            webhook_port=webhook_port,
            mode=mode,
            creds_dir=creds_dir,
            allowed_numbers=allowed_numbers,
            allowed_groups=allowed_groups,
            respond_to_all=respond_to_all,
            graph_api_version=graph_api_version or "",
            config=self._policy_config(token, capabilities),
        )
        
        if mode == "web":
            self._print_startup_info("WhatsApp (Web mode)", capabilities)
            chats = bot.config.allowed_channels
            numbers = split_ids([*split_ids(allowed_numbers), *bot.config.allowed_users])
            groups = split_ids(allowed_groups)
            everyone = bot.config.unknown_user_policy == "allow" and not chats
            answers_owner = bot.config.owner_user_id and not is_sender_blocked(
                bot.config, bot.config.owner_user_id, "whatsapp")
            owner = " + the owner" if answers_owner and not everyone else ""
            if respond_to_all and not chats:
                print("Filtering: responding to ALL messages")
            elif respond_to_all:  # allowed_channels limits it, and allowed_groups adds nothing
                listed = f"numbers: {', '.join(numbers)} + " if numbers else ""
                print(f"Filtering: self + {listed}everyone in chats: {', '.join(chats)}{owner}")
            elif everyone or numbers or groups:
                parts = []
                if everyone:
                    blocked = split_ids(access_setting(bot.config, "blocklist"))
                    parts.append("everyone in direct messages"
                                 + (" (except users on the blocklist)" if blocked else ""))
                elif numbers:
                    parts.append(f"numbers: {', '.join(numbers)}")
                if groups:
                    parts.append(f"groups: {', '.join(groups)}")
                print(f"Filtering: self + {' + '.join(parts)}{owner}")
            elif (denies_unknown(bot.config)
                  or bot.config.unknown_user_policy == "pair"
                  or (answers_owner and not chats)):
                print("Filtering: self + the owner and paired users")
            elif chats:
                print(f"Filtering: self + everyone in chats: {', '.join(chats)}{owner}")
            else:
                print("Filtering: self-only (message yourself to interact). To answer others, list them "
                      "in allowed_users, or set respond_to_all: true, in the bot file.")
        else:
            self._print_startup_info("WhatsApp", capabilities)
            print(f"Webhook server on port {webhook_port}")
        
        _run_bot(bot)

    def start_linear(
        self,
        token: Optional[str] = None,
        signing_secret: Optional[str] = None,
        webhook_port: int = 8080,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Start a Linear bot.
        
        Args:
            token: Linear OAuth token (or LINEAR_OAUTH_TOKEN env var)
            signing_secret: Webhook signing secret (or LINEAR_WEBHOOK_SECRET env var)
            webhook_port: Port for webhook server (default 8080)
            agent_file: Optional path to agent configuration file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
        """
        self._load_dotenv()
        
        # Environment variable fallbacks
        token = token or os.environ.get("LINEAR_OAUTH_TOKEN") or os.environ.get("LINEAR_API_KEY")
        signing_secret = signing_secret or os.environ.get("LINEAR_WEBHOOK_SECRET", "")
        
        if not token:
            _fail(
                "Error: Linear token required",
                "Provide via --token or LINEAR_OAUTH_TOKEN environment variable",
                "For personal API key, set LINEAR_API_KEY instead",
            )
        
        if not signing_secret:
            print("Warning: LINEAR_WEBHOOK_SECRET not set - webhook signatures will not be verified")
        
        # Set auto-approve if enabled
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
            logger.info("Auto-approve enabled for all tool executions")
        
        try:
            from praisonai_bot.bots import LinearBot
        except ImportError as e:
            _fail(
                f"Error: LinearBot import failed. {e}",
                "Install with: pip install aiohttp",
            )
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        bot = LinearBot(
            token=token,
            agent=agent,
            config=self._policy_config(token, capabilities),
            signing_secret=signing_secret,
            webhook_port=webhook_port,
        )
        
        self._print_startup_info("Linear", capabilities)
        print(f"Webhook server on port {webhook_port}")
        print(f"Webhook endpoint: http://0.0.0.0:{webhook_port}/webhook")
        if signing_secret:
            print("Webhook signature verification: enabled")
        else:
            print("Webhook signature verification: disabled (set LINEAR_WEBHOOK_SECRET)")
        
        _run_bot(bot)

    def start_email(
        self,
        token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
        email_address: Optional[str] = None,
        imap_server: Optional[str] = None,
        smtp_server: Optional[str] = None,
    ) -> None:
        """Start an Email bot (IMAP/SMTP).
        
        Args:
            token: Email app password (or EMAIL_APP_PASSWORD env var)
            agent_file: Optional path to agent config file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
            email_address: Email address to use
            imap_server: IMAP server hostname
            smtp_server: SMTP server hostname
        """
        self._load_dotenv()
        token = token or os.environ.get("EMAIL_APP_PASSWORD")
        if not token:
            _fail(
                "Error: Email app password required",
                "Provide via --token or EMAIL_APP_PASSWORD environment variable",
            )
        
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
        
        try:
            from praisonai_bot.bots import EmailBot
        except ImportError as e:
            _fail(f"Error: EmailBot import failed. {e}")
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        bot = EmailBot(
            token=token,
            agent=agent,
            email_address=email_address or None,
            imap_server=imap_server or None,
            smtp_server=smtp_server or None,
            config=self._policy_config(token, capabilities),
        )
        
        self._print_startup_info("Email (IMAP/SMTP)", capabilities)
        
        _run_bot(bot)

    def start_agentmail(
        self,
        token: Optional[str] = None,
        agent_file: Optional[str] = None,
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
        inbox_id: Optional[str] = None,
        domain: Optional[str] = None,
    ) -> None:
        """Start an AgentMail bot (API-first email).
        
        Args:
            token: AgentMail API key (or AGENTMAIL_API_KEY env var)
            agent_file: Optional path to agent config file
            capabilities: Optional capabilities configuration
            agent_config_dict: Optional agent config dict from bot YAML
            inbox_id: Existing inbox ID / email address to reuse
            domain: Custom domain for new inboxes
        """
        self._load_dotenv()
        token = token or os.environ.get("AGENTMAIL_API_KEY")
        if not token:
            _fail(
                "Error: AgentMail API key required",
                "Provide via --token or AGENTMAIL_API_KEY environment variable",
            )
        
        if capabilities and capabilities.auto_approve:
            os.environ["PRAISONAI_AUTO_APPROVE"] = "true"
        
        try:
            from praisonai_bot.bots import AgentMailBot
        except ImportError as e:
            _fail(
                f"Error: AgentMailBot import failed. {e}",
                "Install with: pip install agentmail",
            )
        
        inbox_id = inbox_id or os.environ.get("AGENTMAIL_INBOX_ID")
        domain = domain or os.environ.get("AGENTMAIL_DOMAIN")
        
        agent = self._load_agent(agent_file, capabilities, agent_config_dict=agent_config_dict)
        bot = AgentMailBot(
            token=token,
            agent=agent,
            inbox_id=inbox_id,
            domain=domain,
            config=self._policy_config(token, capabilities),
        )
        
        self._print_startup_info("AgentMail", capabilities)
        if inbox_id:
            print(f"Inbox: {inbox_id}")
        
        _run_bot(bot)

    @staticmethod
    def _policy_kwargs(capabilities: Optional[BotCapabilities]) -> Dict[str, Any]:
        """BotConfig kwargs for the inbound admission policy (Issue #5093).

        The ``praisonai bot start`` path previously built ``BotConfig`` without
        ``unknown_user_policy``/``owner_user_id``, so a bot.yaml declaring
        ``unknown_user_policy: allow`` was silently ignored and the secure
        ``deny`` default won — dropping every DM. This forwards the YAML fields
        the same way the gateway path already does. Omitted keys keep
        BotConfig's own defaults.
        """
        if not capabilities:
            return {}
        kwargs = channel_access_kwargs({
            "unknown_user_policy": capabilities.unknown_user_policy,
            "owner_user_id": capabilities.owner_user_id,
            **capabilities.access,
        })
        # Bot-to-bot opt-in + loop guard (Issue #5062). Only forward when set so
        # BotConfig's own defaults (allow_bots=False) remain the source of truth.
        if capabilities.allow_bots:
            kwargs["allow_bots"] = True
        if isinstance(capabilities.bot_loop_protection, dict):
            kwargs["bot_loop_protection"] = dict(capabilities.bot_loop_protection)
        if capabilities.stt_model:  # --stt-model also picks the voice note model
            kwargs.setdefault("metadata", {})["stt"] = {"model": capabilities.stt_model}
        voice = capabilities.voice
        mode = capabilities.voice_mode or ("always" if capabilities.auto_tts else None)
        if voice is None and mode:
            voice = {"mode": mode, "voice": capabilities.tts_voice}
            if capabilities.tts_model:
                voice["model"] = capabilities.tts_model
        if voice is not None:  # read by ``resolve_tts_config``
            kwargs.setdefault("metadata", {})["voice"] = voice
        return kwargs

    @classmethod
    def _policy_config(cls, token: Optional[str], capabilities: Optional[BotCapabilities]) -> Any:
        """A ``BotConfig`` with the channel's settings, or None when nothing sets one."""
        from praisonaiagents.bots import BotConfig

        kwargs = cls._policy_kwargs(capabilities)
        plain = BotConfig(token=token or "", **kwargs)
        config = with_settings(plain, capabilities.channel if capabilities else {})
        return config if kwargs or config is not plain else None

    def _get_agent_kwargs(self, capabilities: Optional[BotCapabilities]) -> Dict[str, Any]:
        """Extract Agent constructor kwargs from BotCapabilities (DRY).
        
        Follows progressive disclosure pattern from agents.md:
        - bool True enables defaults
        - List/Config provides custom configuration
        """
        if not capabilities:
            return {}
        
        kwargs: Dict[str, Any] = {}
        
        # LLM model
        if capabilities.model:
            kwargs["llm"] = capabilities.model
        
        # Memory: True enables defaults (agents.md pattern)
        if capabilities.memory:
            kwargs["memory"] = True
        
        # Knowledge: List of sources or True
        if capabilities.knowledge and capabilities.knowledge_sources:
            kwargs["knowledge"] = capabilities.knowledge_sources
        elif capabilities.knowledge:
            kwargs["knowledge"] = True
        
        # Skills: List of skill names
        if capabilities.skills:
            kwargs["skills"] = capabilities.skills
        
        # Thinking mode → reflection (maps off/minimal/low/medium/high)
        if capabilities.thinking:
            # Map thinking mode to reflection config
            # medium/high enables extended thinking, off/minimal/low disables
            if capabilities.thinking in ("medium", "high"):
                kwargs["reflection"] = True
        
        return kwargs

    def _print_startup_info(
        self,
        platform: str,
        capabilities: Optional[BotCapabilities],
        policy_applied: bool = False,
    ) -> None:
        """Print startup information with enabled capabilities.

        ``policy_applied`` gates the ``unknown_user_policy`` line so it is only
        printed on the platforms that actually forward it into ``BotConfig``
        (telegram/discord/slack). Printing it unconditionally would give
        operators a false confirmation on adapters that never receive the
        policy (Issue #5093).
        """
        print(f"Starting {platform} bot...")
        
        if capabilities:
            enabled = []
            if capabilities.browser:
                enabled.append(f"browser ({capabilities.browser_profile})")
            if capabilities.tools:
                enabled.append(f"tools ({len(capabilities.tools)})")
            if capabilities.skills:
                enabled.append(f"skills ({len(capabilities.skills)})")
            if capabilities.memory:
                enabled.append("memory")
            if capabilities.knowledge:
                enabled.append("knowledge")
            if capabilities.web_search:
                enabled.append(f"web ({capabilities.web_search_provider})")
            if capabilities.sandbox:
                enabled.append("sandbox")
            if capabilities.exec_enabled:
                enabled.append("exec")
            
            if enabled:
                print(f"Capabilities: {', '.join(enabled)}")

            # Issue #5093: surface the resolved admission policy so an operator
            # can confirm at a glance which policy is in effect. Only print on
            # platforms that actually wire it into BotConfig (``policy_applied``)
            # and show the effective ``deny`` default when the YAML omits it, so
            # the common secure-default path is visible rather than silent.
            if policy_applied:
                policy = capabilities.unknown_user_policy
                effective = (
                    policy.strip().lower()
                    if isinstance(policy, str) and policy.strip()
                    else "deny"
                )
                print(f"unknown_user_policy: {effective}")
        
        print("Press Ctrl+C to stop")
    
    def _load_agent(
        self,
        file_path: Optional[str],
        capabilities: Optional[BotCapabilities] = None,
        agent_config_dict: Optional[Dict[str, Any]] = None,
        channel_workspace: bool = True,
    ):
        """Load agent from configuration file with capabilities.
        
        Args:
            file_path: Path to agent YAML configuration
            capabilities: Bot capabilities to apply
            agent_config_dict: Optional pre-parsed agent config dict (from bot YAML)
            channel_workspace: Apply the workspace settings of the channel
            
        Returns:
            Configured Agent instance
        """
        # Intercept Recipe Adapter
        if capabilities and capabilities.recipe:
            from praisonaiagents.gateway.adapters.recipe_adapter import RecipeBotAdapter
            return RecipeBotAdapter(recipe_name=capabilities.recipe)
            
        if not agent_config_dict and file_path:
            agent_config_dict = self._read_agent_file(file_path)
        if capabilities and self._names_no_tools(agent_config_dict):
            capabilities.default_tools = False

        # Build tools list from capabilities
        tools = self._build_tools(capabilities) if capabilities else []
        
        # Get agent kwargs from capabilities (DRY)
        agent_kwargs = self._get_agent_kwargs(capabilities)

        # Neither a file nor a block gives the default assistant
        agent = self._agent_from(agent_config_dict or {}, tools, agent_kwargs)
        if channel_workspace and capabilities and capabilities.channel:
            from praisonai_bot.bots._defaults import apply_channel_workspace

            apply_channel_workspace(agent, capabilities.channel, session_key="bot-start")
        return agent

    @staticmethod
    def _names_no_tools(config: Optional[Dict[str, Any]]) -> bool:
        """Whether the agent settings hold an empty ``tools:`` list, which means no tools."""
        return isinstance((config or {}).get("tools"), list) and not config["tools"]

    @staticmethod
    def _read_agent_file(file_path: str) -> Dict[str, Any]:
        """Return the settings of the first agent in ``file_path``, or exit with a message."""
        from ...bots._config_compose import load_config_to_run

        if not os.path.exists(file_path):
            _fail(f"Error: Agent file not found: {file_path}")
        try:
            config = load_config_to_run(file_path)
        except ValueError as e:
            _fail(f"Error: {e}")
        except Exception as e:
            _fail(f"Error: Could not read agent file {file_path}: {' '.join(str(e).split())}")
        nested = isinstance(config, dict) and "agents" in config
        agent = config["agents"] if nested else config
        if nested and isinstance(agent, dict):
            agent = list(agent.values())
        if nested and isinstance(agent, list):
            agent = agent[0] if agent else None
        if not agent or not isinstance(agent, dict):
            _fail(f"Error: Agent file {file_path} has no agent settings")
        ignored = [k for k in agent if k not in _AGENT_FILE_KEYS] + [k for k in config if nested and k != "agents"]
        if ignored:
            logger.warning("Settings in %s that a bot does not use: %s", file_path, ", ".join(map(str, ignored)))
        settings = {k: v for k, v in agent.items() if k in _AGENT_FILE_KEYS}
        if not settings:
            _fail(f"Error: Agent file {file_path} has no agent settings that a bot uses: {', '.join(_AGENT_FILE_KEYS)}")
        return _fill_env(settings)

    def _agent_from(self, config: Dict[str, Any], tools: List, agent_kwargs: Dict[str, Any]):
        """Build the agent that ``config`` describes. Command line options in ``agent_kwargs`` win."""
        from praisonaiagents import Agent
        from ..._code_bridge import code_available
        from ...bots._config_schema import AgentConfigSchema, resolve_model_by_provider

        yaml_tools = [] if config.get("tools") is None else config["tools"]
        if not isinstance(yaml_tools, list) or not all(isinstance(t, str) for t in yaml_tools):
            _fail("Error: `tools` in the agent settings must be a list of tool names")
        all_tools = self._resolve_tools(yaml_tools)
        listed = {getattr(t, "__name__", None) for t in all_tools} - {None}
        all_tools += [t for t in tools if getattr(t, "__name__", None) not in listed]

        if config.get("memory"):
            agent_kwargs.setdefault("memory", True)
        knowledge = config.get("knowledge") or None
        if isinstance(knowledge, str):
            knowledge = [knowledge]
        if knowledge:
            if knowledge is not True and not (isinstance(knowledge, list) and all(isinstance(k, str) for k in knowledge)):
                _fail("Error: `knowledge` in the agent settings must be true or a list of files")
            agent_kwargs.setdefault("knowledge", knowledge)
        llm = config.get("model") or config.get("llm")
        if llm:
            if str(llm).strip().lower() == "auto":  # without praisonai-code, Agent picks the default
                llm = resolve_model_by_provider() if code_available() else None
            if llm:
                agent_kwargs.setdefault("llm", llm)
        limits = {k: config[k] for k in _LIMIT_KEYS if config.get(k) is not None}
        if limits:
            from praisonaiagents import ExecutionConfig

            try:  # the core takes a limit of the wrong type and fails, or ignores it, in each chat
                AgentConfigSchema(**limits)
            except ValueError as e:
                _fail("Error: Invalid agent settings: " + "; ".join(f"`{x['loc'][0]}`: {x['msg']}" for x in e.errors()))
            agent_kwargs["execution"] = ExecutionConfig(**limits)

        instructions = config.get("instructions")
        return Agent(
            name=config.get("name") or "assistant",
            instructions="You are a helpful assistant." if instructions is None else instructions,
            tools=all_tools if all_tools or config.get("tools") is not None else None,
            **agent_kwargs,
        )

    @staticmethod
    def _standard_tools() -> List:
        """The tools of a bot whose channel does not list its own ``default_tools``."""
        tools = []
        try:
            from praisonaiagents.tools import execute_command, search_web
            tools.append(execute_command)
            tools.append(search_web)
            logger.info("Default tools enabled: execute_command, search_web")
        except ImportError:
            logger.warning("Default tools not available from praisonaiagents.tools")

        try:
            from praisonaiagents.tools import schedule_add, schedule_list, schedule_remove
            tools.extend([schedule_add, schedule_list, schedule_remove])
            logger.info("Default schedule tools enabled: schedule_add, schedule_list, schedule_remove")
        except ImportError:
            logger.warning("Schedule tools not available from praisonaiagents.tools")
        return tools

    def _build_tools(self, capabilities: BotCapabilities) -> List:
        """Build tools list from capabilities."""
        import os
        tools = []
        
        # Set WEB_SEARCH_PROVIDER env var to respect --web-provider CLI flag
        # This must be done BEFORE importing search_web
        if capabilities.web_search_provider:
            os.environ["WEB_SEARCH_PROVIDER"] = capabilities.web_search_provider
            logger.info(f"Web search provider set to: {capabilities.web_search_provider}")
        
        # Default tools: the channel's own list, else execute_command, search_web and schedule
        # tools, unless an empty ``tools:`` list asked for none
        names = channel_settings(capabilities.channel).get("default_tools")
        if names is not None:
            if capabilities.exec_enabled and "execute_command" not in names:
                names = [*names, "execute_command"]
            tools.extend(self._resolve_tools([n for n in names if n not in capabilities.tools]))
            logger.info("Default tools of the channel: %s", ", ".join(names) or "none")
        elif capabilities.default_tools:
            tools.extend(self._standard_tools())
        
        # Browser tool: prefer praisonai-browser local (Playwright) automation
        # so navigate/snapshot/click work without cloud credentials. Fall back to
        # BrowserBaseTool (cloud scrape) only if praisonai-browser is unavailable.
        if capabilities.browser:
            try:
                from ..._browser_bridge import browser_available
                from ...tools.browser import create_browser_tool

                if browser_available():
                    tools.append(
                        create_browser_tool(
                            model=capabilities.model or "gpt-6-luna",
                            headless=capabilities.browser_headless,
                            profile=capabilities.browser_profile,
                        )
                    )
                    logger.info(
                        "Local browser automation enabled "
                        f"(headless={capabilities.browser_headless}, "
                        f"profile={capabilities.browser_profile})"
                    )
                else:
                    raise ImportError("praisonai-browser not installed")
            except ImportError:
                try:
                    from praisonai_tools import BrowserBaseTool
                    tools.append(BrowserBaseTool())
                    logger.info(
                        "Browser tool enabled via BrowserBaseTool (cloud fallback). "
                        "Install praisonai-browser for local automation."
                    )
                except ImportError:
                    logger.warning(
                        "Browser tool not available. "
                        "Install praisonai-browser (local) or praisonai-tools (cloud)."
                    )
        
        # Web search (additional provider-specific tool)
        if capabilities.web_search:
            try:
                from ._search_registry import SearchProviderRegistry
                
                registry = SearchProviderRegistry.default()
                provider = capabilities.web_search_provider or "duckduckgo"
                
                try:
                    tool_class = registry.resolve(provider)
                    tools.append(tool_class())
                except ValueError:
                    # Fallback to default
                    tool_class = registry.resolve("duckduckgo")
                    tools.append(tool_class())
                    
                logger.info(f"Web search provider enabled: {provider}")
            except ImportError:
                logger.warning("Web search tool not available. Install praisonai-tools.")
        
        # Exec tool (code execution): among the default tools, unless an empty list left them out
        if capabilities.exec_enabled:
            if "execute_command" not in [*capabilities.tools, *(getattr(t, "__name__", None) for t in tools)]:
                tools.extend(self._resolve_tools(["execute_command"]))
            logger.info("Exec mode enabled: execute_command")
        
        # TTS tool
        if capabilities.tts:
            try:
                from praisonai_bot.tools.audio import create_tts_tool
                tts_tool = create_tts_tool()
                tools.append(tts_tool)
                logger.info("TTS tool enabled")
            except ImportError as e:
                logger.warning(f"TTS tool not available: {e}")
        
        # STT tool
        if capabilities.stt:
            try:
                from praisonai_bot.tools.audio import create_stt_tool
                stt_tool = create_stt_tool(model=capabilities.stt_model)
                tools.append(stt_tool)
                logger.info("STT tool enabled")
            except ImportError as e:
                logger.warning(f"STT tool not available: {e}")
        
        # Named tools
        for tool_name in capabilities.tools:
            tool = self._resolve_tool_by_name(tool_name)
            if tool:
                tools.append(tool)
        
        return tools
    
    def _resolve_tool_by_name(self, name: str):
        """Resolve a tool by name using the canonical ToolResolver."""
        from praisonai_bot._code_bridge import code_available, import_code_module

        if not code_available():
            from praisonaiagents import tools as built_in

            if name in built_in.TOOL_MAPPINGS:  # needs no other package
                return getattr(built_in, name)
        ToolResolver = import_code_module("praisonai_code.tool_resolver").ToolResolver
        resolver = ToolResolver()
        tool = resolver.resolve(name, instantiate=True)
        if tool is None:
            logger.warning(f"Tool not found: {name}")
        return tool
    
    def _resolve_tools(self, tool_names: List[str]) -> List:
        """Resolve a list of tool names to tool instances."""
        tools = []
        for name in tool_names:
            tool = self._resolve_tool_by_name(name)
            if tool:
                tools.append(tool)
        return tools


def _add_capability_args(parser) -> None:
    """Add capability arguments to a parser."""
    from praisonai_bot.bots._tts import MODE_ALWAYS, MODE_MATCH_INBOUND, MODE_OFF, _coerce_mode

    # Agent configuration
    parser.add_argument("--agent", help="Path to agent YAML configuration file")
    parser.add_argument("--recipe", help="Recipe name to execute as the bot")
    parser.add_argument("--model", "-m", help="LLM model to use")
    
    # Browser
    parser.add_argument("--browser", action="store_true", help="Enable browser control")
    parser.add_argument("--browser-profile", default="default", help="Browser profile name")
    parser.add_argument("--browser-headless", action="store_true", help="Run browser in headless mode")
    
    # Tools
    parser.add_argument("--tools", "-t", nargs="*", default=[], help="Tools to enable (e.g., DuckDuckGoTool)")
    parser.add_argument("--skills", nargs="*", default=[], help="Skills to enable")
    parser.add_argument("--skills-dir", help="Custom skills directory")
    
    # Memory
    parser.add_argument("--memory", action="store_true", help="Enable memory")
    parser.add_argument("--memory-provider", default="default", help="Memory provider")
    
    # Knowledge/RAG
    parser.add_argument("--knowledge", action="store_true", help="Enable knowledge/RAG")
    parser.add_argument("--knowledge-sources", nargs="*", default=[], help="Knowledge sources")
    
    # Web search
    parser.add_argument("--web", "--web-search", dest="web_search", action="store_true", help="Enable web search")
    parser.add_argument("--web-provider", default="duckduckgo", help="Web search provider (duckduckgo, tavily, serper)")
    
    # Execution
    parser.add_argument("--sandbox", action="store_true", help="Enable sandbox mode")
    parser.add_argument("--exec", dest="exec_enabled", action="store_true", help="Enable exec tool")
    parser.add_argument("--auto-approve", dest="auto_approve", action="store_true", help="Auto-approve all tool executions")
    
    # Session
    parser.add_argument("--session-id", help="Session ID")
    parser.add_argument("--user-id", help="User ID for memory isolation")
    
    # Thinking mode
    parser.add_argument("--thinking", choices=["off", "minimal", "low", "medium", "high"], help="Thinking mode")
    
    # Audio (TTS/STT)
    parser.add_argument("--tts", action="store_true", help="Enable TTS tool for text-to-speech")
    parser.add_argument("--tts-voice", default="alloy", help="TTS voice (alloy, echo, fable, onyx, nova, shimmer)")
    parser.add_argument("--tts-model", help="TTS model (default: openai/gpt-audio-1.5)")
    parser.add_argument("--auto-tts", action="store_true", help="Auto-convert all responses to speech")
    parser.add_argument("--voice-mode", type=lambda v: _coerce_mode(v, v),
                        choices=[MODE_OFF, MODE_ALWAYS, MODE_MATCH_INBOUND],
                        help="When to also reply by voice (overrides --auto-tts)")
    parser.add_argument("--stt", action="store_true", help="Enable STT tool for speech-to-text")
    parser.add_argument("--stt-model", help="STT model (default: openai/gpt-transcribe)")


def _build_capabilities_from_args(args) -> BotCapabilities:
    """Build BotCapabilities from parsed arguments."""
    return BotCapabilities(
        browser=getattr(args, "browser", False),
        browser_profile=getattr(args, "browser_profile", "default"),
        browser_headless=getattr(args, "browser_headless", False),
        tools=getattr(args, "tools", []) or [],
        skills=getattr(args, "skills", []) or [],
        skills_dir=getattr(args, "skills_dir", None),
        memory=getattr(args, "memory", False),
        memory_provider=getattr(args, "memory_provider", "default"),
        knowledge=getattr(args, "knowledge", False),
        knowledge_sources=getattr(args, "knowledge_sources", []) or [],
        web_search=getattr(args, "web_search", False),
        web_search_provider=getattr(args, "web_provider", "duckduckgo"),
        sandbox=getattr(args, "sandbox", False),
        exec_enabled=getattr(args, "exec_enabled", False),
        auto_approve=getattr(args, "auto_approve", False),
        model=getattr(args, "model", None),
        thinking=getattr(args, "thinking", None),
        tts=getattr(args, "tts", False),
        tts_voice=getattr(args, "tts_voice", "alloy"),
        tts_model=getattr(args, "tts_model", None),
        auto_tts=getattr(args, "auto_tts", False),
        voice_mode=getattr(args, "voice_mode", None),
        stt=getattr(args, "stt", False),
        stt_model=getattr(args, "stt_model", None),
        session_id=getattr(args, "session_id", None),
        user_id=getattr(args, "user_id", None),
        recipe=getattr(args, "recipe", None),
    )


def handle_bot_command(args) -> int:
    """Handle bot CLI command, returning an exit code (0 ok, non-zero error).

    Thin wrapper that turns a :class:`BotStartupError` raised anywhere in the
    dispatch below back into the integer exit code this function's callers
    expect, so the legacy argparse path reports failure the same way the Typer
    path does.
    """
    try:
        return _handle_bot_command(args)
    except BotStartupError as exc:
        return int(exc.code or 1)


def _handle_bot_command(args) -> int:
    """Handle bot CLI command.
    
    Args:
        args: Either a list of command-line arguments (from main.py unknown_args)
              or an argparse.Namespace object (from legacy add_bot_parser).
    
    Returns:
        Exit code (0 for success, 1 for error)
    """
    import argparse
    
    # If args is a list, parse it using argparse
    if isinstance(args, list):
        parser = argparse.ArgumentParser(
            prog="praisonai bot",
            description="Start a messaging bot with full agent capabilities",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="""
Examples:
  # Basic bot
  praisonai bot telegram --token $TELEGRAM_BOT_TOKEN

  # Bot with agent YAML
  praisonai bot slack --token $SLACK_BOT_TOKEN --agent agents.yaml

  # Bot with browser and web search
  praisonai bot discord --token $DISCORD_BOT_TOKEN --browser --web

  # Bot with tools
  praisonai bot telegram --token $TELEGRAM_BOT_TOKEN --tools DuckDuckGoTool WikipediaTool

  # Full-featured bot
  praisonai bot slack --token $SLACK_BOT_TOKEN --agent agents.yaml --browser --web --memory --model gpt-6-luna
""",
        )
        subparsers = parser.add_subparsers(dest="platform", help="Bot platform")
        
        # Telegram
        telegram_parser = subparsers.add_parser("telegram", help="Start a Telegram bot")
        telegram_parser.add_argument("--token", help="Telegram bot token")
        _add_capability_args(telegram_parser)
        
        # Discord
        discord_parser = subparsers.add_parser("discord", help="Start a Discord bot")
        discord_parser.add_argument("--token", help="Discord bot token")
        _add_capability_args(discord_parser)
        
        # Slack
        slack_parser = subparsers.add_parser("slack", help="Start a Slack bot")
        slack_parser.add_argument("--token", help="Slack bot token")
        slack_parser.add_argument("--app-token", dest="app_token", help="Slack app token for Socket Mode")
        _add_capability_args(slack_parser)
        
        try:
            args = parser.parse_args(args)
        except SystemExit:
            return 1
    
    handler = BotHandler()
    capabilities = _build_capabilities_from_args(args)
    
    platform = getattr(args, "platform", None)
    
    if platform == "telegram":
        handler.start_telegram(
            token=getattr(args, "token", None),
            agent_file=getattr(args, "agent", None),
            capabilities=capabilities,
        )
        return 0
    elif platform == "discord":
        handler.start_discord(
            token=getattr(args, "token", None),
            agent_file=getattr(args, "agent", None),
            capabilities=capabilities,
        )
        return 0
    elif platform == "slack":
        handler.start_slack(
            token=getattr(args, "token", None),
            app_token=getattr(args, "app_token", None),
            agent_file=getattr(args, "agent", None),
            capabilities=capabilities,
        )
        return 0
    elif platform == "whatsapp":
        # Parse respond-to flags
        respond_to_raw = getattr(args, "respond_to", None)
        respond_to_groups_raw = getattr(args, "respond_to_groups", None)
        allowed_numbers = None if respond_to_raw is None else split_ids(respond_to_raw)
        allowed_groups = None if respond_to_groups_raw is None else split_ids(respond_to_groups_raw)
        handler.start_whatsapp(
            token=getattr(args, "token", None),
            phone_number_id=getattr(args, "phone_id", None),
            verify_token=getattr(args, "verify_token", None),
            webhook_port=getattr(args, "port", 8080),
            agent_file=getattr(args, "agent", None),
            capabilities=capabilities,
            allowed_numbers=allowed_numbers,
            allowed_groups=allowed_groups,
            respond_to_all=getattr(args, "respond_to_all", False),
        )
        return 0
    else:
        print("Available platforms: telegram, discord, slack, whatsapp")
        print("")
        print("Usage: praisonai bot <platform> [options]")
        print("")
        print("Capability Options:")
        print("  --agent FILE        Agent YAML configuration file")
        print("  --model MODEL       LLM model to use")
        print("  --browser           Enable browser control")
        print("  --web               Enable web search")
        print("  --memory            Enable memory")
        print("  --knowledge         Enable knowledge/RAG")
        print("  --tools TOOL...     Enable specific tools")
        print("  --sandbox           Enable sandbox mode")
        print("")
        print("Examples:")
        print("  praisonai bot telegram --token $TELEGRAM_BOT_TOKEN")
        print("  praisonai bot slack --token $SLACK_BOT_TOKEN --agent agents.yaml --browser --web")
        print("  praisonai bot discord --token $DISCORD_BOT_TOKEN --tools DuckDuckGoTool --memory")
        return 1


def add_bot_parser(subparsers) -> None:
    """Add bot subparser to CLI with full capability options."""
    bot_parser = subparsers.add_parser(
        "bot",
        help="Start a messaging bot with full agent capabilities",
    )
    
    bot_subparsers = bot_parser.add_subparsers(
        dest="platform",
        help="Bot platform",
    )
    
    # Telegram
    telegram_parser = bot_subparsers.add_parser(
        "telegram",
        help="Start a Telegram bot",
    )
    telegram_parser.add_argument(
        "--token",
        help="Telegram bot token (or use TELEGRAM_BOT_TOKEN env var)",
    )
    _add_capability_args(telegram_parser)
    
    # Discord
    discord_parser = bot_subparsers.add_parser(
        "discord",
        help="Start a Discord bot",
    )
    discord_parser.add_argument(
        "--token",
        help="Discord bot token (or use DISCORD_BOT_TOKEN env var)",
    )
    _add_capability_args(discord_parser)
    
    # Slack
    slack_parser = bot_subparsers.add_parser(
        "slack",
        help="Start a Slack bot",
    )
    slack_parser.add_argument(
        "--token",
        help="Slack bot token (or use SLACK_BOT_TOKEN env var)",
    )
    slack_parser.add_argument(
        "--app-token",
        dest="app_token",
        help="Slack app token for Socket Mode (or use SLACK_APP_TOKEN env var)",
    )
    _add_capability_args(slack_parser)
    
    # WhatsApp
    whatsapp_parser = bot_subparsers.add_parser(
        "whatsapp",
        help="Start a WhatsApp bot",
    )
    whatsapp_parser.add_argument(
        "--token",
        help="WhatsApp access token (or use WHATSAPP_ACCESS_TOKEN env var)",
    )
    whatsapp_parser.add_argument(
        "--phone-id",
        dest="phone_id",
        help="WhatsApp phone number ID (or use WHATSAPP_PHONE_NUMBER_ID env var)",
    )
    whatsapp_parser.add_argument(
        "--verify-token",
        dest="verify_token",
        help="Webhook verification token (or use WHATSAPP_VERIFY_TOKEN env var)",
    )
    whatsapp_parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Webhook server port (default: 8080)",
    )
    # WhatsApp message filtering
    whatsapp_parser.add_argument(
        "--respond-to",
        dest="respond_to",
        help="Comma-separated phone numbers the bot responds to (besides self)",
    )
    whatsapp_parser.add_argument(
        "--respond-to-groups",
        dest="respond_to_groups",
        help="Comma-separated group JIDs the bot responds in",
    )
    whatsapp_parser.add_argument(
        "--respond-to-all",
        dest="respond_to_all",
        action="store_true",
        help="Respond to ALL messages (default: self-only)",
    )
    _add_capability_args(whatsapp_parser)
    
    bot_parser.set_defaults(func=handle_bot_command)
