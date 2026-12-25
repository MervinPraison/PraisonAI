"""
Bot command group for PraisonAI CLI.

Provides commands for starting messaging bots with full agent capabilities.
Inspired by moltbot's comprehensive CLI options.
"""

from types import SimpleNamespace
from typing import List, Optional

import typer

app = typer.Typer(
    help="Start messaging bots with full agent capabilities",
    no_args_is_help=True,
)


def _common_options():
    """Common options for all bot commands."""
    pass


def _build_capabilities(
    *,
    browser: bool = False,
    browser_profile: str = "default",
    browser_headless: bool = False,
    tools: Optional[List[str]] = None,
    skills: Optional[List[str]] = None,
    skills_dir: Optional[str] = None,
    memory: bool = False,
    memory_provider: str = "default",
    knowledge: bool = False,
    knowledge_sources: Optional[List[str]] = None,
    web_search: bool = False,
    web_provider: str = "duckduckgo",
    sandbox: bool = False,
    exec_enabled: bool = False,
    auto_approve: bool = False,
    model: Optional[str] = None,
    thinking: Optional[str] = None,
    tts: bool = False,
    tts_voice: str = "alloy",
    tts_model: Optional[str] = None,
    auto_tts: bool = False,
    stt: bool = False,
    stt_model: Optional[str] = None,
    stream: bool = False,
    stream_edit_interval: int = 700,
    group_policy: str = "mention_only",
    allow_silence: bool = False,
    silence_token: Optional[str] = None,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> "BotCapabilities":
    """Build a BotCapabilities object from the given parameters.
    
    Centralizes the construction of BotCapabilities to avoid duplication
    across different bot platform commands.
    """
    from ..features.bots_cli import BotCapabilities
    
    return BotCapabilities(
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools or [],
        skills=skills or [],
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources or [],
        web_search=web_search,
        web_search_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        model=model,
        thinking=thinking,
        tts=tts,
        tts_voice=tts_voice,
        tts_model=tts_model,
        auto_tts=auto_tts,
        stt=stt,
        stt_model=stt_model,
        stream=stream,
        stream_edit_interval=stream_edit_interval,
        group_policy=group_policy,
        allow_silence=allow_silence,
        silence_token=silence_token,
        session_id=session_id,
        user_id=user_id,
    )


@app.command("start")
def bot_start(
    config: str = typer.Option(
        "bot.yaml", "--config", "-c",
        help="Path to bot YAML config file (defaults to ./bot.yaml if present, else ~/.praisonai/bot.yaml)",
    ),
):
    """Start a bot from a single YAML config file (zero-code).

    The config file contains platform, token, and agent settings all in one place.
    Resolution order when ``--config`` is not given:
    ``./bot.yaml`` (back-compat) → ``~/.praisonai/bot.yaml`` (canonical).
    Use ``gateway start`` to run all channels in a multi-channel config.

    Examples:
        praisonai bot start                              # auto-detect
        praisonai bot start --config ~/.praisonai/bot.yaml
        praisonai bot start -c my-telegram-bot.yaml
    """
    from praisonai_bot._code_bridge import import_code_module
    from ..features.bots_cli import BotHandler

    resolve_bot_config_path = import_code_module("praisonai_code.cli._paths").resolve_bot_config_path

    resolved = resolve_bot_config_path(config)
    handler = BotHandler()
    handler.start_from_config(resolved)


def _channel_field_kwargs(platform: str, args: List[str]) -> dict:
    """Map ``--field-name value`` flags onto the channel's declared fields.

    Gives ``bot run`` the CLI leg of a plugin channel's ``config_fields`` (the
    same fields YAML and the onboarding wizard already accept). Only fields
    the channel's ``ChannelDescriptor`` declares are accepted; anything else
    fails loudly instead of being silently ignored.
    """
    if not args:
        return {}
    from praisonai_bot.bots._registry import get_platform_descriptor

    descriptor = get_platform_descriptor(platform)
    declared = [
        name for spec in (getattr(descriptor, "config_fields", None) or [])
        if (name := getattr(spec, "name", None))
    ]
    flags = {f"--{name.replace('_', '-')}": name for name in declared}
    hint = ", ".join(sorted(flags)) or "none"

    values: dict = {}
    i = 0
    while i < len(args):
        flag, sep, value = args[i].partition("=")
        if flag not in flags:
            raise typer.BadParameter(
                f"Unknown option '{flag}' for platform '{platform}'. "
                f"Channel fields: {hint}"
            )
        if not sep:
            if i + 1 >= len(args) or args[i + 1].startswith("--"):
                raise typer.BadParameter(f"Option '{flag}' requires a value")
            i += 1
            value = args[i]
        values[flags[flag]] = value
        i += 1
    return values


@app.command(
    "run",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def bot_run(
    ctx: typer.Context,
    platform: str = typer.Option(..., "--platform", "-P", help="Registered channel platform to run"),
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Channel token (falls back to the platform's own env var)"),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Inbound port for webhook-style channels"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    group_policy: str = typer.Option("mention_only", "--group-policy", help="Group behaviour: respond_all, mention_only, command_only"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
):
    """Start any registered channel by name — including ones with no verb of their own.

    ``praisonai bot <platform>`` covers the seven platforms with hand-written
    commands. The registry also carries ``signal``, ``webhook`` and ``local``
    (adapters shipped, no verb) plus every entry-point and drop-in plugin
    channel — previously reachable only through ``bot start`` YAML. This is
    their first-class verb.

    Each field the channel declares in its ``config_fields`` is accepted as
    ``--field-name value`` (e.g. ``bridge_url`` -> ``--bridge-url``).

    Examples:
        praisonai bot run --platform local
        praisonai bot run --platform signal --account +15551234567 --agent agents.yaml
        praisonai bot run --platform webhook --port 8080
        praisonai bot run --platform irc --server irc.libera.chat --nickserv-password $NICK_PW
    """
    from ..features.bots_cli import BotHandler

    channel_fields = _channel_field_kwargs(platform.lower().strip(), ctx.args)

    capabilities = _build_capabilities(
        model=model,
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        group_policy=group_policy,
        session_id=session_id,
        user_id=user_id,
        thinking=thinking,
    )

    extra = {} if port is None else {"webhook_port": port}
    # Route the fields through the same ``channel.model_extra`` path a YAML
    # channel uses, so a field named like a ``start_generic`` parameter (e.g.
    # an IRC plugin's ``channel``) still reaches the adapter instead of
    # colliding with it.
    channel = SimpleNamespace(model_extra=channel_fields) if channel_fields else None
    handler = BotHandler()
    handler.start_generic(
        platform=platform,
        token=token,
        agent_file=agent,
        capabilities=capabilities,
        channel=channel,
        **extra,
    )


@app.command("telegram")
def bot_telegram(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Telegram bot token", envvar="TELEGRAM_BOT_TOKEN"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
    tts: bool = typer.Option(False, "--tts", help="Enable TTS tool for text-to-speech"),
    tts_voice: str = typer.Option("alloy", "--tts-voice", help="TTS voice (alloy, echo, fable, onyx, nova, shimmer)"),
    tts_model: Optional[str] = typer.Option(None, "--tts-model", help="TTS model (default: openai/gpt-audio-1.5)"),
    auto_tts: bool = typer.Option(False, "--auto-tts", help="Auto-convert all responses to speech"),
    stt: bool = typer.Option(False, "--stt", help="Enable STT tool for speech-to-text"),
    stt_model: Optional[str] = typer.Option(None, "--stt-model", help="STT model (default: openai/gpt-transcribe)"),
    stream: bool = typer.Option(False, "--stream", help="Enable progressive streaming responses (edit messages live)"),
    stream_edit_interval: int = typer.Option(700, "--stream-edit-interval", help="Minimum interval between message edits in milliseconds"),
    group_policy: str = typer.Option("mention_only", "--group-policy", help="Group behavior: respond_all, mention_only, command_only"),
    allow_silence: bool = typer.Option(False, "--allow-silence", help="Allow agent to return NO_REPLY to stay silent"),
    silence_token: Optional[str] = typer.Option(None, "--silence-token", help="Custom silence token (default: NO_REPLY)"),
):
    """Start a Telegram bot with full agent capabilities.
    
    Examples:
        praisonai bot telegram --token $TELEGRAM_BOT_TOKEN
        praisonai bot telegram --agent agents.yaml --browser --web
        praisonai bot telegram --tools DuckDuckGoTool WikipediaTool --memory
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        model=model,
        thinking=thinking,
        tts=tts,
        tts_voice=tts_voice,
        tts_model=tts_model,
        auto_tts=auto_tts,
        stt=stt,
        stt_model=stt_model,
        stream=stream,
        stream_edit_interval=stream_edit_interval,
        group_policy=group_policy,
        allow_silence=allow_silence,
        silence_token=silence_token,
        session_id=session_id,
        user_id=user_id,
    )
    
    handler = BotHandler()
    handler.start_telegram(token=token, agent_file=agent, capabilities=capabilities)


@app.command("discord")
def bot_discord(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Discord bot token", envvar="DISCORD_BOT_TOKEN"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
    tts: bool = typer.Option(False, "--tts", help="Enable TTS tool for text-to-speech"),
    tts_voice: str = typer.Option("alloy", "--tts-voice", help="TTS voice (alloy, echo, fable, onyx, nova, shimmer)"),
    tts_model: Optional[str] = typer.Option(None, "--tts-model", help="TTS model (default: openai/gpt-audio-1.5)"),
    auto_tts: bool = typer.Option(False, "--auto-tts", help="Auto-convert all responses to speech"),
    stt: bool = typer.Option(False, "--stt", help="Enable STT tool for speech-to-text"),
    stt_model: Optional[str] = typer.Option(None, "--stt-model", help="STT model (default: openai/gpt-transcribe)"),
    group_policy: str = typer.Option("mention_only", "--group-policy", help="Group behavior: respond_all, mention_only, command_only"),
    allow_silence: bool = typer.Option(False, "--allow-silence", help="Allow agent to return NO_REPLY to stay silent"),
    silence_token: Optional[str] = typer.Option(None, "--silence-token", help="Custom silence token (default: NO_REPLY)"),
):
    """Start a Discord bot with full agent capabilities.
    
    Examples:
        praisonai bot discord --token $DISCORD_BOT_TOKEN
        praisonai bot discord --agent agents.yaml --browser --web
        praisonai bot discord --tools DuckDuckGoTool --memory
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        model=model,
        thinking=thinking,
        tts=tts,
        tts_voice=tts_voice,
        tts_model=tts_model,
        auto_tts=auto_tts,
        stt=stt,
        stt_model=stt_model,
        group_policy=group_policy,
        allow_silence=allow_silence,
        silence_token=silence_token,
        session_id=session_id,
        user_id=user_id,
    )
    
    handler = BotHandler()
    handler.start_discord(token=token, agent_file=agent, capabilities=capabilities)


@app.command("slack")
def bot_slack(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Slack bot token", envvar="SLACK_BOT_TOKEN"),
    app_token: Optional[str] = typer.Option(None, "--app-token", help="Slack app token for Socket Mode", envvar="SLACK_APP_TOKEN"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
    tts: bool = typer.Option(False, "--tts", help="Enable TTS tool for text-to-speech"),
    tts_voice: str = typer.Option("alloy", "--tts-voice", help="TTS voice (alloy, echo, fable, onyx, nova, shimmer)"),
    tts_model: Optional[str] = typer.Option(None, "--tts-model", help="TTS model (default: openai/gpt-audio-1.5)"),
    auto_tts: bool = typer.Option(False, "--auto-tts", help="Auto-convert all responses to speech"),
    stt: bool = typer.Option(False, "--stt", help="Enable STT tool for speech-to-text"),
    stt_model: Optional[str] = typer.Option(None, "--stt-model", help="STT model (default: openai/gpt-transcribe)"),
):
    """Start a Slack bot with full agent capabilities.
    
    Examples:
        praisonai bot slack --token $SLACK_BOT_TOKEN
        praisonai bot slack --agent agents.yaml --browser --web
        praisonai bot slack --tools DuckDuckGoTool --memory --app-token $SLACK_APP_TOKEN
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        model=model,
        thinking=thinking,
        tts=tts,
        tts_voice=tts_voice,
        tts_model=tts_model,
        auto_tts=auto_tts,
        stt=stt,
        stt_model=stt_model,
        session_id=session_id,
        user_id=user_id,
    )
    
    handler = BotHandler()
    handler.start_slack(token=token, app_token=app_token, agent_file=agent, capabilities=capabilities)


@app.command("whatsapp")
def bot_whatsapp(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="WhatsApp access token (Cloud mode)", envvar="WHATSAPP_ACCESS_TOKEN"),
    phone_id: Optional[str] = typer.Option(None, "--phone-id", help="WhatsApp phone number ID (Cloud mode)", envvar="WHATSAPP_PHONE_NUMBER_ID"),
    verify_token: Optional[str] = typer.Option(None, "--verify-token", help="Webhook verification token (Cloud mode)", envvar="WHATSAPP_VERIFY_TOKEN"),
    port: int = typer.Option(8080, "--port", "-p", help="Webhook server port (Cloud mode)"),
    mode: str = typer.Option("cloud", "--mode", help="Connection mode: 'cloud' (Meta API) or 'web' (QR scan, experimental)"),
    creds_dir: Optional[str] = typer.Option(None, "--creds-dir", help="Credentials directory for Web mode"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
    tts: bool = typer.Option(False, "--tts", help="Enable TTS tool for text-to-speech"),
    tts_voice: str = typer.Option("alloy", "--tts-voice", help="TTS voice (alloy, echo, fable, onyx, nova, shimmer)"),
    tts_model: Optional[str] = typer.Option(None, "--tts-model", help="TTS model (default: openai/gpt-audio-1.5)"),
    auto_tts: bool = typer.Option(False, "--auto-tts", help="Auto-convert all responses to speech"),
    stt: bool = typer.Option(False, "--stt", help="Enable STT tool for speech-to-text"),
    stt_model: Optional[str] = typer.Option(None, "--stt-model", help="STT model (default: openai/gpt-transcribe)"),
    respond_to: Optional[List[str]] = typer.Option(None, "--respond-to", help="Phone numbers the bot responds to (besides self). Repeat or comma-separate."),
    respond_to_groups: Optional[List[str]] = typer.Option(None, "--respond-to-groups", help="Group JIDs the bot responds in. Repeat or comma-separate."),
    respond_to_all: bool = typer.Option(False, "--respond-to-all", help="Respond to ALL messages (default: self-only)"),
):
    """Start a WhatsApp bot with full agent capabilities.
    
    Cloud mode (default): Webhook server for Meta Cloud API.
    Web mode (experimental): QR code scan, no tokens needed.
    
    Examples:
        praisonai bot whatsapp --token $WHATSAPP_ACCESS_TOKEN --phone-id $WHATSAPP_PHONE_NUMBER_ID
        praisonai bot whatsapp --mode web
        praisonai bot whatsapp --mode web --creds-dir ~/.myapp/wa-creds
        praisonai bot whatsapp --agent agents.yaml --memory --web
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        model=model,
        thinking=thinking,
        tts=tts,
        tts_voice=tts_voice,
        tts_model=tts_model,
        auto_tts=auto_tts,
        stt=stt,
        stt_model=stt_model,
        session_id=session_id,
        user_id=user_id,
    )
    
    # Parse filtering values — support both repeated flags and comma-separated
    allowed_numbers = None
    if respond_to:
        allowed_numbers = [n.strip() for raw in respond_to for n in raw.split(",") if n.strip()]
    allowed_groups = None
    if respond_to_groups:
        allowed_groups = [g.strip() for raw in respond_to_groups for g in raw.split(",") if g.strip()]
    
    handler = BotHandler()
    handler.start_whatsapp(
        token=token,
        phone_number_id=phone_id,
        verify_token=verify_token,
        webhook_port=port,
        agent_file=agent,
        capabilities=capabilities,
        mode=mode,
        creds_dir=creds_dir,
        allowed_numbers=allowed_numbers,
        allowed_groups=allowed_groups,
        respond_to_all=respond_to_all,
    )


@app.command("linear")
def bot_linear(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Linear OAuth token", envvar="LINEAR_OAUTH_TOKEN"),
    signing_secret: Optional[str] = typer.Option(None, "--signing-secret", help="Linear webhook signing secret", envvar="LINEAR_WEBHOOK_SECRET"),
    port: int = typer.Option(8080, "--port", "-p", help="Webhook server port"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    browser: bool = typer.Option(False, "--browser", help="Enable browser control"),
    browser_profile: str = typer.Option("default", "--browser-profile", help="Browser profile name"),
    browser_headless: bool = typer.Option(False, "--browser-headless", help="Run browser headless"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    skills: Optional[List[str]] = typer.Option(None, "--skills", help="Skills to enable"),
    skills_dir: Optional[str] = typer.Option(None, "--skills-dir", help="Custom skills directory"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    memory_provider: str = typer.Option("default", "--memory-provider", help="Memory provider"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    knowledge_sources: Optional[List[str]] = typer.Option(None, "--knowledge-sources", help="Knowledge sources"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    web_provider: str = typer.Option("duckduckgo", "--web-provider", help="Web search provider"),
    sandbox: bool = typer.Option(False, "--sandbox", help="Enable sandbox mode"),
    exec_enabled: bool = typer.Option(False, "--exec", help="Enable exec tool"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
    session_id: Optional[str] = typer.Option(None, "--session-id", help="Session ID"),
    user_id: Optional[str] = typer.Option(None, "--user-id", help="User ID for memory isolation"),
    thinking: Optional[str] = typer.Option(None, "--thinking", help="Thinking mode (off, minimal, low, medium, high)"),
):
    """Start a Linear bot with full agent capabilities.
    
    Handles Linear AgentSession webhooks for issue mentions and assignments.
    
    Examples:
        praisonai bot linear --token $LINEAR_OAUTH_TOKEN --signing-secret $LINEAR_WEBHOOK_SECRET
        praisonai bot linear --agent agents.yaml --memory --web --tools linear_tools
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        model=model,
        browser=browser,
        browser_profile=browser_profile,
        browser_headless=browser_headless,
        tools=tools,
        skills=skills,
        skills_dir=skills_dir,
        memory=memory,
        memory_provider=memory_provider,
        knowledge=knowledge,
        knowledge_sources=knowledge_sources,
        web_search=web_search,
        web_provider=web_provider,
        sandbox=sandbox,
        exec_enabled=exec_enabled,
        auto_approve=auto_approve,
        session_id=session_id,
        user_id=user_id,
        thinking=thinking,
    )
    
    handler = BotHandler()
    handler.start_linear(
        token=token,
        signing_secret=signing_secret,
        webhook_port=port,
        agent_file=agent,
        capabilities=capabilities,
    )


@app.command("email")
def bot_email(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="Email app password", envvar="EMAIL_APP_PASSWORD"),
    email_address: Optional[str] = typer.Option(None, "--email", help="Email address", envvar="EMAIL_ADDRESS"),
    imap_server: Optional[str] = typer.Option(None, "--imap", help="IMAP server"),
    smtp_server: Optional[str] = typer.Option(None, "--smtp", help="SMTP server"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
):
    """Start an Email bot (IMAP/SMTP).
    
    Examples:
        praisonai bot email --token $EMAIL_APP_PASSWORD --email user@gmail.com
        praisonai bot email --agent agents.yaml --memory
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        tools=tools,
        memory=memory,
        knowledge=knowledge,
        web_search=web_search,
        auto_approve=auto_approve,
        model=model,
    )
    
    handler = BotHandler()
    handler.start_email(
        token=token,
        agent_file=agent,
        capabilities=capabilities,
        email_address=email_address,
        imap_server=imap_server,
        smtp_server=smtp_server,
    )


@app.command("agentmail")
def bot_agentmail(
    token: Optional[str] = typer.Option(None, "--token", "-t", help="AgentMail API key", envvar="AGENTMAIL_API_KEY"),
    inbox_id: Optional[str] = typer.Option(None, "--inbox", help="Existing inbox ID / email address", envvar="AGENTMAIL_INBOX_ID"),
    domain: Optional[str] = typer.Option(None, "--domain", help="Custom domain for new inboxes", envvar="AGENTMAIL_DOMAIN"),
    agent: Optional[str] = typer.Option(None, "--agent", "-a", help="Agent YAML configuration file"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="LLM model to use"),
    tools: Optional[List[str]] = typer.Option(None, "--tools", help="Tools to enable"),
    memory: bool = typer.Option(False, "--memory", help="Enable memory"),
    knowledge: bool = typer.Option(False, "--knowledge", help="Enable knowledge/RAG"),
    web_search: bool = typer.Option(False, "--web", "--web-search", help="Enable web search"),
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions"),
):
    """Start an AgentMail bot (API-first email for AI agents).
    
    Examples:
        praisonai bot agentmail --token $AGENTMAIL_API_KEY
        praisonai bot agentmail --inbox praison@agentmail.to
        praisonai bot agentmail --agent agents.yaml --memory
    """
    from ..features.bots_cli import BotHandler
    
    capabilities = _build_capabilities(
        tools=tools,
        memory=memory,
        knowledge=knowledge,
        web_search=web_search,
        auto_approve=auto_approve,
        model=model,
    )
    
    handler = BotHandler()
    handler.start_agentmail(
        token=token,
        agent_file=agent,
        capabilities=capabilities,
        inbox_id=inbox_id,
        domain=domain,
    )


@app.command("install-daemon")
def bot_install_daemon(
    config: str = typer.Option(
        "bot.yaml", "--config",
        help="Path to bot.yaml (defaults to ./bot.yaml → ~/.praisonai/bot.yaml)",
    ),
    start: bool = typer.Option(True, "--start/--no-start", help="Start after install"),
):
    """Install bot as OS daemon service (alias for 'praisonai gateway install').
    
    Examples:
        praisonai bot install-daemon
        praisonai bot install-daemon --config my-bot.yaml --no-start
    """
    from praisonai_bot.daemon import install_daemon
    from praisonai_bot._code_bridge import import_code_module
    from ..output.console import get_output_controller

    resolve_bot_config_path = import_code_module("praisonai_code.cli._paths").resolve_bot_config_path
    
    output = get_output_controller()
    config = resolve_bot_config_path(config)
    
    try:
        result = install_daemon(config_path=config)
        if result.get("ok"):
            output.print_success(result.get("message", "Service installed successfully"))
            if start:
                output.print_info("Starting the service...")
                from praisonai_bot.daemon import get_daemon_status
                status = get_daemon_status()
                if status.get("running"):
                    output.print_success("Service is now running")
                else:
                    output.print_warning("Service installed but not running. Check system logs.")
        else:
            error = result.get("error", "Installation failed")
            output.print_error(f"Installation failed: {error}")
            raise typer.Exit(1)
    except Exception as e:
        output.print_error(f"Installation error: {str(e)}")
        raise typer.Exit(1)


# ── N4: Inbound DLQ subcommand group ─────────────────────────────────
dlq_app = typer.Typer(
    help="Inspect / replay / purge the inbound dead-letter queue.",
    no_args_is_help=True,
)
app.add_typer(dlq_app, name="dlq")


def _resolve_dlq_path(path: Optional[str]) -> str:
    import os
    if path:
        return os.path.expanduser(path)
    return os.path.expanduser(
        os.environ.get("PRAISONAI_DLQ_PATH", "~/.praisonai/dlq.sqlite")
    )


@dlq_app.command("list")
def dlq_list(
    path: Optional[str] = typer.Option(
        None, "--path", "-p", help="Path to DLQ sqlite file."
    ),
    limit: int = typer.Option(20, "--limit", "-n", help="Max entries to show."),
):
    """List entries in the inbound DLQ (newest first)."""
    from praisonai_bot.bots import InboundDLQ

    dlq = InboundDLQ(path=_resolve_dlq_path(path))
    entries = dlq.list(limit=limit)
    if not entries:
        typer.echo(f"DLQ empty (path={dlq.path})")
        raise typer.Exit(0)

    typer.echo(f"DLQ {dlq.path} — {dlq.size()} entries (showing {len(entries)}):")
    for e in entries:
        prompt_preview = (e.prompt[:60] + "…") if len(e.prompt) > 60 else e.prompt
        typer.echo(
            f"  [{e.id:>5}] {e.platform:<10} user={e.user_id:<16} "
            f"attempts={e.attempts}  err={e.error[:50]}  prompt={prompt_preview!r}"
        )


@dlq_app.command("purge")
def dlq_purge(
    path: Optional[str] = typer.Option(None, "--path", "-p"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
):
    """Delete all entries from the DLQ."""
    from praisonai_bot.bots import InboundDLQ

    dlq = InboundDLQ(path=_resolve_dlq_path(path))
    n = dlq.size()
    if n == 0:
        typer.echo("DLQ already empty.")
        raise typer.Exit(0)

    if not yes:
        confirm = typer.confirm(f"Delete all {n} entries from {dlq.path}?")
        if not confirm:
            raise typer.Exit(0)

    removed = dlq.purge()
    typer.echo(f"Purged {removed} entries.")


@dlq_app.command("replay")
def dlq_replay(
    config: str = typer.Option(
        ..., "--config", "-c",
        help="Path to bot YAML config (provides agent + platform).",
    ),
    path: Optional[str] = typer.Option(None, "--path", "-p"),
    limit: int = typer.Option(50, "--limit", "-n"),
):
    """Replay DLQ entries through the configured agent.

    Loads the bot YAML, instantiates the agent, and re-runs each entry
    through ``BotSessionManager.chat()``. Successful entries are removed;
    failed entries are kept for the next attempt.
    """
    import asyncio
    from praisonai_bot.bots import InboundDLQ, BotSessionManager
    from praisonai_bot.bots._config_compose import load_composed_yaml
    from praisonai_bot.cli.features.bots_cli import BotHandler

    cfg = load_composed_yaml(config) or {}

    agent_config_dict = cfg.get("agent") if isinstance(cfg.get("agent"), dict) else None
    agent = BotHandler()._load_agent(config, agent_config_dict=agent_config_dict)
    platform = cfg.get("platform", "")

    dlq = InboundDLQ(path=_resolve_dlq_path(path))
    if dlq.size() == 0:
        typer.echo("DLQ empty — nothing to replay.")
        raise typer.Exit(0)

    mgr = BotSessionManager(platform=platform)

    async def replayer(entry):
        try:
            # Re-apply the toolset scope frozen at admission (Issue #7159);
            # legacy entries without one keep the agent's full toolset.
            raw = getattr(entry, "authority", "")
            grant = None
            if raw:
                import json

                from praisonai_bot.bots._ingress import _AdmittedTurn

                grant = _AdmittedTurn.from_dict(json.loads(raw))
            await mgr.chat(
                agent, entry.user_id, entry.prompt,
                chat_id=entry.chat_id,
                thread_id=entry.thread_id,
                user_name=entry.user_name,
                tool_policy=grant.tool_policy if grant else None,
            )
            return True
        except Exception as e:
            typer.echo(f"  entry {entry.id} failed: {e}")
            return False

    succeeded, failed = asyncio.run(dlq.replay(replayer, limit=limit))
    typer.echo(f"Replay done: succeeded={succeeded}, failed={failed}, "
               f"remaining={dlq.size()}")
    
    # Return non-zero exit code if any failures occurred and entries remain
    if failed > 0 and dlq.size() > 0:
        raise typer.Exit(1)


@app.callback(invoke_without_command=True)
def bot_callback(ctx: typer.Context):
    """Show bot help if no subcommand provided."""
    if ctx.invoked_subcommand is None:
        help_text = """
[bold cyan]PraisonAI Bot - Messaging Bots with Full Agent Capabilities[/bold cyan]

Start a bot on any platform with: praisonai bot <platform>

[bold]Platforms:[/bold]
  [green]telegram[/green]    Telegram Bot API
  [green]discord[/green]     Discord Bot API  
  [green]slack[/green]       Slack Socket Mode
  [green]whatsapp[/green]    WhatsApp Cloud API or Web mode (QR scan)
  [green]linear[/green]      Linear AgentSession webhooks
  [green]email[/green]       Email via IMAP/SMTP
  [green]agentmail[/green]   AgentMail API (API-first email for AI agents)

[bold]Daemon Management:[/bold]
  [green]install-daemon[/green]   Install bot as OS daemon service (auto-start)

[bold]Capability Options (all platforms):[/bold]
  [yellow]--agent FILE[/yellow]          Agent YAML configuration
  [yellow]--model MODEL[/yellow]         LLM model to use
  [yellow]--browser[/yellow]             Enable browser control
  [yellow]--web[/yellow]                 Enable web search
  [yellow]--memory[/yellow]              Enable memory
  [yellow]--knowledge[/yellow]           Enable knowledge/RAG
  [yellow]--tools TOOL...[/yellow]       Enable specific tools
  [yellow]--sandbox[/yellow]             Enable sandbox mode
  [yellow]--auto-approve[/yellow]        Auto-approve all tool executions
  [yellow]--tts[/yellow]                 Enable TTS tool
  [yellow]--stt[/yellow]                 Enable STT tool
  [yellow]--auto-tts[/yellow]            Auto-convert responses to speech

[bold]Zero-Code Mode (YAML config):[/bold]
  praisonai bot start --config bot.yaml

[bold]Examples:[/bold]
  praisonai bot telegram --token $TELEGRAM_BOT_TOKEN
  praisonai bot slack --agent agents.yaml --browser --web
  praisonai bot discord --tools DuckDuckGoTool --memory --model gpt-6-luna
  praisonai bot whatsapp --token $WHATSAPP_ACCESS_TOKEN --phone-id $WHATSAPP_PHONE_NUMBER_ID
  praisonai bot whatsapp --mode web
  praisonai bot linear --token $LINEAR_OAUTH_TOKEN --signing-secret $LINEAR_WEBHOOK_SECRET
"""
        try:
            from rich import print as rprint
            rprint(help_text)
        except ImportError:
            import re
            plain = re.sub(r'\[/?[^\]]+\]', '', help_text)
            print(plain)
