"""
Discord Bot implementation for PraisonAI.

Provides a full Discord bot runtime with slash commands,
message handling, and agent integration.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from functools import partial
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from praisonaiagents import Agent
    from .delivery import ChannelRef

from praisonai_bot.bots._protocol_mixin import ChatAdapterMixin, ChatCommandMixin, MessageHookMixin
from praisonaiagents.bots import (
    BotConfig,
    BotMessage,
    BotUser,
    BotChannel,
    MessageType,
    QuotedRef,
    PlatformCapabilities,
)

from ._commands import (
    format_status, 
    format_help, 
    handle_stop_command,
    handle_model_command,
    handle_usage_command,
    handle_compress_command,
    handle_queue_command,
    handle_learn_command,
    handle_undo_command,
    handle_sessions_command,
    handle_resume_command,
    handle_reasoning_command,
    handle_tasks_command,
    get_last_user_message,
    build_command_access_policy,
)
from ._failure import failure_reply_text
from ._debounce import ArrivalOrders
from ._media import sticker_label_part
from ._group_policy import decide_group_admission, record_passive_group_message
from praisonaiagents.bots.admission import MentionFacts
from ._session import RESTART_NOTICE, BotSessionManager
from ._streaming import (
    StreamingConfig,
    StreamingMode,
    DraftStreamer,
    build_streaming_config,
)
from ._debounce import InboundDebouncer, join_burst, should_debounce_inbound
from ._ack import AckReactor
from ._unknown_user import BotContext, UnknownUserHandler, is_sender_allowed
from ._pairing_ui import PairingUIBuilder, PairingCallbackHandler
from ._outbound_resilience import OutboundResilienceMixin
from ._resilience import mark_partial_delivery
from ..gateway.pairing import PairingStore

logger = logging.getLogger(__name__)


class DiscordBot(OutboundResilienceMixin, ChatAdapterMixin, ChatCommandMixin, MessageHookMixin):
    """Discord bot runtime for PraisonAI agents.
    
    Connects an agent to Discord, handling messages, slash commands,
    and providing full bot functionality.
    
    Example:
        from praisonai_bot.bots import DiscordBot
        from praisonaiagents import Agent
        
        agent = Agent(name="assistant")
        bot = DiscordBot(token="YOUR_BOT_TOKEN", agent=agent)
        
        @bot.on_command("help")
        async def help_command(message):
            await bot.send_message(message.channel.channel_id, "Help text...")
        
        await bot.start()
    
    Requires: pip install discord.py
    """
    
    _outbound_platform = "discord"
    _mention_template = "<@{}>"
    
    def __init__(
        self,
        token: str,
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        **kwargs,
    ):
        """Initialize the Discord bot.
        
        Args:
            token: Discord bot token
            agent: Optional agent to handle messages
            config: Optional bot configuration
            **kwargs: Additional arguments for forward compatibility
        """
        # B9: Store extra kwargs for forward compatibility
        self._extra_kwargs = kwargs
        self._token = token
        self._agent = agent
        self.config = config or BotConfig(token=token)
        
        # Initialize allow_silence from config
        self._allow_silence = getattr(self.config, 'allow_silence', False)

        # Initialize streaming config based on BotConfig (shared with Telegram /
        # Slack so ``streaming.mode: draft|auto`` is honoured identically across
        # channels that support in-place edits — Issue #5415).
        self._streaming_config = build_streaming_config(self.config)

        self._is_running = False
        self._bot_user: Optional[BotUser] = None
        self._client = None
        
        self._message_handlers: List[Callable] = []
        self._command_handlers: Dict[str, Callable] = {}
        self._started_at: Optional[float] = None

        # Per-command authorization, shared with Telegram/Slack so privileged
        # commands (e.g. /learn) can be restricted consistently across channels.
        self._command_policy = build_command_access_policy(self.config, "discord")
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session: BotSessionManager = build_session_manager(
            self.config,
            platform="discord"
        )
        self._debouncer: InboundDebouncer = InboundDebouncer(
            debounce_ms=self.config.debounce_ms,
        )
        self._ack: AckReactor = AckReactor(
            ack_emoji=self.config.ack_emoji,
            done_emoji=self.config.done_emoji,
            scope=getattr(self.config, "ack_scope", "group-mentions"),
        )
        
        # Pairing system
        self._pairing_store = PairingStore()
        self._pairing_callback_handler = PairingCallbackHandler(self._pairing_store)
        
        # Create adapter-specific registry and register handlers
        from praisonaiagents.bots import create_registry
        self._interactive_registry = create_registry()
        self._register_interactive_handlers()
        self._bot_context: Optional[BotContext] = None
    
    def configure_streaming(self, config: StreamingConfig) -> None:
        """Configure streaming reply mode.

        Args:
            config: Streaming configuration. Set mode=StreamingMode.OFF to disable.
        """
        self._streaming_config = config
        logger.debug("DiscordBot: streaming configured, mode=%s", config.mode)

    @property
    def platform(self) -> str:
        return "discord"

    def _event_classes(self) -> set:
        """Opt-in inbound platform-event classes for this gateway (Issue #5161).

        Sourced from the existing ``BotConfig.metadata`` seam under an
        ``events`` key (a list like ``["reactions", "edits", "members"]``); no
        new typed knob is added. Empty by default so nothing new is subscribed
        unless a gateway opts in — the capability is purely additive and
        capability-gated, mirroring the outbound reactions gate.
        """
        metadata = getattr(self.config, "metadata", None)
        if not isinstance(metadata, dict):
            return set()
        classes = metadata.get("events")
        if not classes:
            return set()
        if isinstance(classes, str):
            classes = [classes]
        return {str(c).strip().lower() for c in classes}

    @property
    def capabilities(self) -> Dict[str, Any]:
        """Discord supports edit, reactions, and typing."""
        return {
            "live_edit": True,
            "reactions": True,
            "typing": True,
            "text_limit": 2000,  # Discord message limit
            "edit_rate_limit": 1.0,
            "reaction_rate_limit": 0.25,  # Discord has generous rate limits
        }
    
    @property
    def platform_capabilities(self) -> PlatformCapabilities:
        """Return Discord platform capabilities."""
        return self.default_capabilities()
    
    @classmethod
    def default_capabilities(cls) -> PlatformCapabilities:
        """Default Discord platform capabilities."""
        from ._chunk import build_platform_capabilities

        return build_platform_capabilities(
            max_message_length=2000,  # Discord's limit for regular messages
            length_unit="codepoints",
            supports_edit=True,  # Discord supports message editing
            supports_delete=True,  # Discord supports deleting bot messages
            supports_typing=True,
            markdown_dialect="discord_markdown",
            needs_rate_limit=False,  # Discord.py handles rate limiting
            edit_interval_ms=500,  # Discord is less restrictive on edits
            max_files_per_message=10,
            max_file_size_mb=8,  # Default Discord limit (varies by boost level)
            supported_file_types=["*"],  # Discord supports most file types
            supports_media=True,
            max_split_messages=8,
        )
    
    async def start(self) -> None:
        """Start the Discord bot."""
        if self._is_running:
            logger.warning("Bot already running")
            return
        
        try:
            import discord
            from discord.ext import commands
        except ImportError:
            raise ImportError(
                "DiscordBot requires discord.py. "
                "Install with: pip install discord.py"
            )
        
        intents = discord.Intents.default()
        intents.message_content = True
        intents.guilds = True

        # Opt-in inbound platform events (Issue #5161): enable only the
        # privileged intents the gateway asked for so nothing new is subscribed
        # by default. Reactions/edits/deletes are covered by the default
        # intents; membership requires the privileged ``members`` intent.
        _event_classes = self._event_classes()
        if "members" in _event_classes:
            intents.members = True

        self._client = commands.Bot(
            command_prefix=self.config.command_prefix,
            intents=intents,
        )
        self._started_at = time.time()
        
        @self._client.event
        async def on_ready():
            self._bot_user = BotUser(
                user_id=str(self._client.user.id),
                username=self._client.user.name,
                display_name=self._client.user.display_name,
                is_bot=True,
            )
            
            # Initialize bot context for pairing system
            self._bot_context = BotContext(
                config=self.config,
                pairing_store=self._pairing_store,
                adapter=self
            )
            
            self._is_running = True
            logger.info(f"Discord bot started: {self._client.user.name}")

            # Project the shared command registry into Discord's native slash
            # menu so typing "/" surfaces the available commands.
            try:
                await self.publish_command_menu(self.build_command_menu_entries())
            except Exception as e:  # noqa: BLE001 — menu is best-effort, never fatal
                logger.debug(f"Failed to publish Discord command menu (non-fatal): {e}")
        
        # A text must not overtake the sender's voice note that is still being transcribed.
        orders = ArrivalOrders()

        @self._client.event
        async def on_message(message):
            with orders.join((message.author.id, message.channel.id)) as place:
                await run_message(message, place)

        async def run_message(message, place):
            _conversation_id = str(getattr(message.channel, "id", "") or "")
            if message.author.bot:
                # Never react to ourselves. Other bots are dropped unless the
                # channel opts into bot-authored messages (#5062); when it does,
                # the BotLoopGuard breaks a runaway A<->B reply loop.
                _self_id = getattr(self._client.user, "id", None)
                if _self_id is not None and message.author.id == _self_id:
                    return
                if not self.bot_loop_allows(
                    self._convert_message(message).sender,
                    self_bot_id=str(_self_id or ""),
                    conversation_id=_conversation_id,
                ):
                    return
            
            bot_message = self._convert_message(message)
            
            # Add channel type for pairing system
            bot_message._channel_type = "discord"
            
            if (await self.afire_message_received(bot_message)).get("drop"):
                logger.debug("Message dropped by MESSAGE_RECEIVED hook")
                return
            
            # Check if channel is allowed
            if not self.config.is_channel_allowed(bot_message.channel.channel_id if bot_message.channel else ""):
                return
            
            # Handle unknown users with pairing system
            user_id = bot_message.sender.user_id if bot_message.sender else ""
            is_explicitly_allowed = self.config.is_explicitly_allowed(user_id)
            if not is_explicitly_allowed:
                user_allowed = await UnknownUserHandler.handle(bot_message, self._bot_context)
                if not user_allowed:
                    return

            if not message.author.bot:
                self.bot_loop_allows(bot_message.sender, conversation_id=_conversation_id)

            # Issue #5929: transcribe an inbound voice note so the turn reaches
            # the agent (placeholder on disable/failure, never dropped). Runs
            # after the access gates so rejected senders trigger no STT work.
            inbound_was_voice = self._first_audio_attachment(message) is not None
            stickers = self._sticker_labels(message)
            if inbound_was_voice and (bot_message.content or "").strip() == stickers:
                transcript = await self._transcribe_audio(message)
                if transcript:
                    bot_message.content = f"{transcript}\n{stickers}".strip()
            
            if bot_message.is_command:
                command = bot_message.command
                # Per-command authorization: privileged commands (e.g. /learn)
                # can be restricted to admins independent of the channel/pairing
                # allow gate, consistent with Telegram and Slack.
                if command and not self._command_policy.can_run(
                    str(message.author.id), command
                ):
                    await message.reply(
                        f"⛔ You are not permitted to run /{command}"
                    )
                    return
                if command == "status":
                    await message.reply(self._format_status())
                    return
                elif command == "new":
                    user_id = str(message.author.id)
                    # Pass the chat route so a /new in a channel clears the
                    # shared per_chat session (Issue #2376); no-op for per_user.
                    self._session.reset(
                        user_id,
                        account=getattr(self.config, "account", "default"),
                        chat_id=str(message.channel.id),
                        chat_type=bot_message.channel.channel_type,
                    )
                    await message.reply("Session reset. Starting fresh conversation.")
                    return
                elif command == "help":
                    await message.reply(self._format_help())
                    return
                elif command == "stop":
                    user_id = str(message.author.id)
                    response = handle_stop_command(
                        self._session, user_id, str(message.channel.id), self._debouncer
                    )
                    await message.reply(response)
                    return
                elif command == "model":
                    user_id = str(message.author.id)
                    # Extract model name from message
                    parts = bot_message.text.split(maxsplit=1)
                    model_name = parts[1] if len(parts) > 1 else None
                    response = handle_model_command(
                        self._session, user_id, model_name, self._agent,
                        trusted_operator=self._command_policy.is_admin(user_id),
                    )
                    await message.reply(response)
                    return
                elif command == "usage":
                    user_id = str(message.author.id)
                    response = handle_usage_command(self._session, user_id, self._agent)
                    await message.reply(response)
                    return
                elif command == "compress":
                    user_id = str(message.author.id)
                    response = handle_compress_command(self._session, user_id, self._agent)
                    await message.reply(response)
                    return
                elif command == "queue":
                    user_id = str(message.author.id)
                    # Extract message text from command
                    parts = bot_message.text.split(maxsplit=1)
                    message_text = parts[1] if len(parts) > 1 else None
                    response = handle_queue_command(
                        self._session,
                        user_id,
                        message_text,
                        chat_id=str(message.channel.id),
                        thread_id=getattr(bot_message, "thread_id", None) or "",
                        account=getattr(self.config, "account", "default"),
                        message_id=str(message.id),
                    )
                    await message.reply(response)
                    return
                elif command == "learn":
                    # Extract request text from command
                    parts = bot_message.text.split(maxsplit=1)
                    request = parts[1] if len(parts) > 1 else None
                    response = handle_learn_command(self._agent, request)
                    await message.reply(response)
                    return
                elif command == "undo":
                    response = handle_undo_command(self._agent)
                    await message.reply(response)
                    return
                elif command == "sessions":
                    user_id = str(message.author.id)
                    response = handle_sessions_command(self._session, user_id)
                    await message.reply(response)
                    return
                elif command == "resume":
                    user_id = str(message.author.id)
                    parts = bot_message.text.split(maxsplit=1)
                    session_id = parts[1] if len(parts) > 1 else None
                    response = handle_resume_command(self._session, user_id, session_id)
                    await message.reply(response)
                    return
                elif command == "retry":
                    user_id = str(message.author.id)
                    await self.route_turn(bot_message)
                    route = {
                        "account": getattr(self.config, "account", "default"),
                        "chat_id": str(message.channel.id),
                        "chat_type": bot_message.channel.channel_type,
                    }
                    last_user_msg = get_last_user_message(self._session, user_id, **route)
                    if not last_user_msg:
                        await message.reply(
                            "ℹ️ Nothing to retry — no previous message found."
                        )
                        return
                    if getattr(self._session, "_draining", False):
                        await message.reply(RESTART_NOTICE)
                        return
                    await message.reply("🔁 Retrying your last message…")
                    try:
                        response = await self._session.chat(
                            self._agent, user_id, last_user_msg,
                            user_name=str(getattr(message.author, "name", "")),
                            message_id=str(message.id),
                            replay=True,
                            **route,
                        )
                        send_result = await self.afire_message_sending(route["chat_id"], str(response))
                        if send_result["cancel"]:
                            return
                        await self._send_long_message(message.channel, send_result["content"], reference=message)
                        await self.afire_message_sent(route["chat_id"], send_result["content"])
                    except Exception as e:  # noqa: BLE001 - surface a friendly message
                        logger.warning("retry failed: %s", e)
                        await message.reply(failure_reply_text(e))
                    return
                elif command == "reasoning":
                    user_id = str(message.author.id)
                    response = handle_reasoning_command(self._session, user_id, self._agent)
                    await message.reply(response)
                    return
                elif command == "tasks":
                    user_id = str(message.author.id)
                    parts = bot_message.text.split(maxsplit=1)
                    args = parts[1] if len(parts) > 1 else None
                    response = handle_tasks_command(user_id, args)
                    await message.reply(response)
                    return
                elif command and command in self._command_handlers:
                    handler = self._command_handlers[command]
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(bot_message)
                        else:
                            handler(bot_message)
                    except Exception as e:
                        logger.error(f"Command handler error: {e}")
                    return
                # Unknown/unimplemented slash command: fall through to normal
                # agent dispatch below rather than a silent no-op, matching the
                # Slack reference adapter so a misspelled or not-yet-implemented
                # command reaches the agent instead of vanishing (Issue #4318).
            
            # Issue #5962: shared group_policy decision (same as Telegram),
            # including reply-to-bot as an implicit mention and ``observe``.
            admission = decide_group_admission(
                self.config,
                chat_type="dm" if message.guild is None else "group",
                mention=MentionFacts(
                    explicit=self._client.user.mentioned_in(message),
                    reply_to_bot=self._is_reply_to_bot(message),
                ),
                is_command=bot_message.message_type == MessageType.COMMAND,
            )
            should_respond = admission.admit
            if admission.observe:
                record_passive_group_message(self, bot_message)

            if should_respond:
                for handler in self._message_handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(bot_message)
                        else:
                            handler(bot_message)
                    except Exception as e:
                        logger.error(f"Message handler error: {e}")
                
                if self._agent:
                    user_id = str(message.author.id)
                    
                    # Ack reaction - show processing indicator
                    # (scope-gated: quiet on ambient guild chatter)
                    _is_mention = (
                        message.guild is None
                        or self._client.user.mentioned_in(message)
                    )
                    ack_ctx = None
                    if self._ack.enabled and self._ack.should_ack_message(
                        bot_message, is_mention=_is_mention
                    ):
                        async def _discord_react(emoji, **kw):
                            try:
                                await message.add_reaction(emoji)
                            except Exception:
                                pass  # Reactions may not be supported
                        async def _discord_unreact(emoji, **kw):
                            try:
                                await message.remove_reaction(emoji, self._client.user)
                            except Exception:
                                pass
                        ack_ctx = await self._ack.ack(react_fn=_discord_react)
                    
                    async def _send_agent_response():
                        channel_id = str(message.channel.id)
                        # Quoted before a burst is merged, so each message
                        # keeps its referent.
                        text_to_send = bot_message.prompt_text
                        if should_debounce_inbound(
                            bot_message.text,
                            # Native attachments: ``_convert_message()`` does
                            # not populate ``BotMessage.attachments``, so a
                            # captioned upload must be detected here to stay
                            # out of the text debounce window.
                            has_media=bool(getattr(message, "attachments", None)),
                        ):
                            batch = await join_burst(
                                self._debouncer, self._session,
                                (user_id, channel_id), text_to_send,
                                user_id=user_id, chat_id=channel_id,
                                message_id=str(message.id),
                                account=getattr(self.config, "account", "default"),
                            )
                            if batch is None:
                                # Superseded by a later message in the same
                                # burst: that caller's single turn already
                                # carries this text. Clear this message's
                                # processing indicator — it never gets its
                                # own completion.
                                if ack_ctx:
                                    await self._ack.clear(
                                        ack_ctx, unreact_fn=_discord_unreact
                                    )
                                return
                            text_to_send = batch.final
                        # Control/empty/media-bearing message: never held in
                        # the debounce window, dispatch as its own turn.

                        await place.reached()
                        # Streaming path: progressively edit a placeholder in
                        # place using the shared DraftStreamer, mirroring Telegram
                        # (Issue #5415). Only engaged when streaming is configured.
                        streaming_enabled = (
                            self._streaming_config is not None
                            and self._streaming_config.mode != StreamingMode.OFF
                        )
                        if streaming_enabled:
                            streamer = DraftStreamer(
                                adapter=self,
                                channel_id=channel_id,
                                config=self._streaming_config,
                                platform="discord",
                                **self._reply_senders(message),
                            )
                            await streamer.start()
                            try:
                                with place.handoff():
                                    response = await self._session.chat(
                                        self._agent, user_id, text_to_send,
                                        chat_id=channel_id,
                                        user_name=str(getattr(message.author, "name", "")),
                                        message_id=str(message.id),
                                        account=getattr(self.config, "account", "default"),
                                        chat_type=bot_message.channel.channel_type,
                                        stream_callback=streamer.on_event,
                                    )
                                send_result = await self.afire_message_sending(
                                    channel_id, str(response),
                                )
                                if send_result["cancel"]:
                                    await streamer.abort()
                                    return
                                final_content = send_result["content"]
                                # Over-cap answers are chunked by the shared
                                # streamer (Issue #6078).
                                await streamer.finalize(final_content)
                            except Exception:
                                await streamer.abort()
                                raise
                            await self._maybe_send_voice_reply(
                                message.channel, final_content,
                                inbound_was_voice=inbound_was_voice,
                            )
                            await self.afire_message_sent(channel_id, final_content)
                            if ack_ctx:
                                await self._ack.done(
                                    ack_ctx, react_fn=_discord_react,
                                    unreact_fn=_discord_unreact,
                                )
                            return

                        with place.handoff():
                            response = await self._session.chat(
                                self._agent, user_id, text_to_send,
                                chat_id=channel_id,
                                chat_type=bot_message.channel.channel_type,
                                user_name=str(getattr(message.author, "name", "")),
                                message_id=str(message.id),
                                account=getattr(self.config, "account", "default"),
                            )
                        send_result = await self.afire_message_sending(
                            channel_id, str(response),
                        )
                        if send_result["cancel"]:
                            return
                        await self._send_long_message(message.channel, send_result["content"], reference=message)
                        await self._maybe_send_voice_reply(
                            message.channel, send_result["content"],
                            inbound_was_voice=inbound_was_voice,
                        )
                        await self.afire_message_sent(channel_id, send_result["content"])
                        # Done reaction - show completion
                        if ack_ctx:
                            await self._ack.done(ack_ctx, react_fn=_discord_react, unreact_fn=_discord_unreact)

                    if self.config.typing_indicator:
                        async with message.channel.typing():
                            try:
                                await _send_agent_response()
                            except Exception as e:
                                logger.error(f"Agent error: {e}")
                                await message.reply(failure_reply_text(e))
                    else:
                        try:
                            await _send_agent_response()
                        except Exception as e:
                            logger.error(f"Agent error: {e}")
                            await message.reply(failure_reply_text(e))

        # Inbound platform events (Issue #5161): opt-in, capability-gated.
        # Each handler translates the native discord.py event into a normalised
        # core ``PlatformEvent`` and emits it through the shared
        # ``fire_platform_event`` seam, so hooks/plugins subscribe uniformly.
        self._register_platform_event_handlers(_event_classes)

        await self._client.start(self._token)

    def _register_platform_event_handlers(self, event_classes: set) -> None:
        """Register opt-in discord.py handlers for inbound platform events.

        Only the event classes the gateway opted into (via
        ``config.metadata['events']``) are wired; everything else is left
        unsubscribed so the default request→reply behaviour is unchanged. The
        translation to a core :class:`PlatformEvent` is deliberately thin — the
        native payload is preserved in ``raw`` as an escape hatch.
        """
        if not event_classes:
            return
        from praisonaiagents.bots import PlatformEvent

        def _reaction_event(payload, kind: str):
            emoji = getattr(payload, "emoji", None)
            return PlatformEvent(
                kind=kind,
                platform="discord",
                chat_id=str(getattr(payload, "channel_id", "") or ""),
                user_id=str(getattr(payload, "user_id", "") or ""),
                message_id=str(getattr(payload, "message_id", "") or ""),
                emoji=str(emoji) if emoji is not None else None,
                raw={"payload": payload},
            )

        if "reactions" in event_classes:
            @self._client.event
            async def on_raw_reaction_add(payload):
                if str(getattr(payload, "user_id", "")) == str(
                    getattr(self._client.user, "id", "")
                ):
                    return
                self.fire_platform_event(_reaction_event(payload, "reaction_added"))

            @self._client.event
            async def on_raw_reaction_remove(payload):
                # Ignore the bot's own reaction removals (e.g. ack/done cleanup)
                # so internal acknowledgement housekeeping is never mistaken for
                # an inbound user reaction — symmetric with the add handler.
                if str(getattr(payload, "user_id", "")) == str(
                    getattr(self._client.user, "id", "")
                ):
                    return
                self.fire_platform_event(_reaction_event(payload, "reaction_removed"))

        if "edits" in event_classes:
            @self._client.event
            async def on_message_edit(before, after):
                if getattr(getattr(after, "author", None), "bot", False):
                    return
                self.fire_platform_event(PlatformEvent(
                    kind="message_edited",
                    platform="discord",
                    chat_id=str(getattr(getattr(after, "channel", None), "id", "") or ""),
                    user_id=str(getattr(getattr(after, "author", None), "id", "") or ""),
                    message_id=str(getattr(after, "id", "") or ""),
                    new_text=getattr(after, "content", None),
                    raw={"before": before, "after": after},
                ))

            @self._client.event
            async def on_message_delete(message):
                self.fire_platform_event(PlatformEvent(
                    kind="message_deleted",
                    platform="discord",
                    chat_id=str(getattr(getattr(message, "channel", None), "id", "") or ""),
                    user_id=str(getattr(getattr(message, "author", None), "id", "") or ""),
                    message_id=str(getattr(message, "id", "") or ""),
                    raw={"message": message},
                ))

        if "members" in event_classes:
            @self._client.event
            async def on_member_join(member):
                self.fire_platform_event(PlatformEvent(
                    kind="member_joined",
                    platform="discord",
                    chat_id=str(getattr(getattr(member, "guild", None), "id", "") or ""),
                    user_id=str(getattr(member, "id", "") or ""),
                    raw={"member": member},
                ))

            @self._client.event
            async def on_member_remove(member):
                self.fire_platform_event(PlatformEvent(
                    kind="member_left",
                    platform="discord",
                    chat_id=str(getattr(getattr(member, "guild", None), "id", "") or ""),
                    user_id=str(getattr(member, "id", "") or ""),
                    raw={"member": member},
                ))

        if "threads" in event_classes:
            @self._client.event
            async def on_thread_create(thread):
                self.fire_platform_event(PlatformEvent(
                    kind="thread_created",
                    platform="discord",
                    chat_id=str(getattr(getattr(thread, "parent", None), "id", "") or ""),
                    user_id=str(getattr(thread, "owner_id", "") or ""),
                    thread_id=str(getattr(thread, "id", "") or ""),
                    raw={"thread": thread},
                ))

    async def stop(self) -> None:
        """Stop the Discord bot."""
        if not self._is_running:
            return
        
        self._is_running = False
        self._debouncer.cancel_all()
        
        if self._client:
            await self._client.close()
        
        logger.info("Discord bot stopped")
    
    def _outbound_account(self) -> str:
        return self._token.partition(".")[0]  # the id of the bot, without the secret

    def _reply_senders(self, message: Any) -> Dict[str, Any]:
        """Streamer senders: the answer points at *message*, its later chunks do not."""
        # The answer is still sent if the question was deleted meanwhile.
        reference = message.to_reference(fail_if_not_exists=False)
        send = self.send_message
        reply_to = ""
        accepted = inspect.signature(send).parameters.values()
        if any(p.name == "reference" or p.kind is p.VAR_KEYWORD for p in accepted):
            send = partial(send, reference=reference)
            reply_to = str(getattr(message, "id", "") or "")
        # else: a subclass whose send_message was written before ``reference`` existed
        return {"send_message": send, "send_follow_on": self.send_message, "reply_to": reply_to}

    async def _resolve_channel(self, channel_id: str) -> Any:
        """The channel from the cache, or from the API: DM channels are not cached."""
        return self._client.get_channel(int(channel_id)) or await self._client.fetch_channel(int(channel_id))

    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
        *,
        reference: Any = None,
    ) -> BotMessage:
        """Send a message to a channel, as a reply to *reference* when given."""
        if not self._client:
            raise RuntimeError("Bot not started")
        
        text = content if isinstance(content, str) else str(content)
        channel = await self._resolve_channel(channel_id)
        
        if thread_id:
            thread = channel.get_thread(int(thread_id))
            if thread:
                channel = thread
        
        # Durable delivery: retry transient failures with backoff and park the
        # reply in the outbound DLQ on permanent failure instead of dropping it.
        from contextlib import asynccontextmanager
        from ._chunk import should_upload_as_file
        from ._resilience import _outbox_managed_send

        @asynccontextmanager
        async def _noop_stored():
            async def _noop() -> None:
                return None

            yield _noop

        send_kwargs = {"reference": reference} if reference is not None else {}
        chunks = self._chunk_message(text)
        caps = self.platform_capabilities
        use_file = (
            reference is None
            and not reply_to
            and should_upload_as_file(chunks, caps)
        )
        stored_cm = (
            self.stored_parts(
                chunks,
                channel_id=channel_id,
                thread_id=thread_id or "",
                reply_to=reply_to or "",
            )
            if use_file and not _outbox_managed_send.get()
            else _noop_stored()
        )
        async with stored_cm as settle_part:
            if use_file:
                from ._outbound_media import deliver_long_reply_as_file_with_receipt

                uploaded, receipt = await deliver_long_reply_as_file_with_receipt(
                    self,
                    channel_id,
                    text,
                    chunks_count=len(chunks),
                    caps=caps,
                    thread_id=thread_id,
                    reply_to=reference,
                    channel=channel,
                )
                if uploaded:
                    for _ in chunks:
                        await settle_part()
                    receipt_id = (
                        getattr(receipt, "id", None)
                        or getattr(receipt, "message_id", None)
                        or ""
                    )
                    return BotMessage(
                        message_id=str(receipt_id) if receipt_id else "",
                        content=text,
                        message_type=MessageType.FILE,
                        channel=BotChannel(channel_id=channel_id),
                    )
            for idx, chunk in enumerate(chunks):
                remainder = "\n".join(chunks[idx:]) if idx > 0 else text
                try:
                    sent = await self.deliver_outbound(
                        partial(channel.send, chunk, **send_kwargs),
                        channel_id=channel_id,
                        reply_text=remainder,
                        thread_id=thread_id,
                        reply_to=reply_to if idx == 0 else None,
                    )
                except Exception as exc:
                    if idx > 0:
                        marked = mark_partial_delivery(exc)
                        if marked is not exc:
                            raise marked from exc
                    raise
                send_kwargs = {}
        
        return BotMessage(
            message_id=str(sent.id),
            content=text,
            message_type=MessageType.TEXT,
            channel=BotChannel(channel_id=channel_id),
        )
    
    def list_channels(self) -> List["ChannelRef"]:
        """Enumerate reachable text channels across all joined guilds.

        Consumed by :meth:`ChannelDirectory.refresh_from_adapters` so channels
        the bot can address become known without waiting for inbound traffic.
        Walking cached ``guilds``/``text_channels`` is synchronous (the
        ``guilds`` intent is enabled in :meth:`start`), so no event-loop work is
        needed here. Returns an empty list when the client is not yet ready.
        """
        from .delivery import ChannelRef

        if not self._client:
            return []

        out: List[ChannelRef] = []
        try:
            guilds = list(getattr(self._client, "guilds", []) or [])
        except Exception as e:  # noqa: BLE001 — enumeration is best-effort
            logger.debug(f"Discord list_channels: could not read guilds: {e}")
            return []

        for guild in guilds:
            guild_name = getattr(guild, "name", "") or ""
            for ch in getattr(guild, "text_channels", []) or []:
                try:
                    ch_id = str(ch.id)
                except Exception:
                    continue
                ch_name = getattr(ch, "name", "") or ch_id
                display = f"{guild_name}/{ch_name}" if guild_name else ch_name
                out.append(ChannelRef(id=ch_id, name=display, type="channel"))
        return out

    def _is_reply_to_bot(self, message) -> bool:
        """Whether a Discord message replies to one of the bot's own messages.

        Issue #5029/#5962: tapping "Reply" on the bot's answer is an implicit
        mention. Best-effort: an unresolved reference means "not a reply".
        """
        try:
            ref = getattr(message, "reference", None)
            replied = getattr(ref, "resolved", None) or getattr(ref, "cached_message", None)
            author = getattr(replied, "author", None)
            return author is not None and author.id == self._client.user.id
        except Exception:  # pragma: no cover — defensive
            return False

    def _quoted_ref(self, message) -> Optional[QuotedRef]:
        """The message a Discord reply points at, so the agent sees the referent."""
        ref = getattr(message, "reference", None)
        replied = getattr(ref, "resolved", None) or getattr(ref, "cached_message", None)
        text = getattr(replied, "content", None)
        if not isinstance(text, str) or not text.strip():
            return None  # not a reply, or the original was deleted
        return QuotedRef(
            message_id=str(getattr(replied, "id", "") or ""), text=text,
            author="bot" if self._is_reply_to_bot(message) else "user",
        )

    def _chunk_message(self, text: str) -> List[str]:
        """The markdown-aware parts of ``text`` that fit into one message each."""
        max_len = min(self.config.max_message_length, 2000)
        if len(text) <= max_len:
            return [text]
        from ._chunk import chunk_message, enforce_hard_cap

        # Guarantee no chunk exceeds the 2000-char cap; an over-cap code
        # fence would otherwise raise a 400 and drop the entire reply
        # (Issue #4319).
        chunks = chunk_message(text, max_length=max_len, preserve_fences=True)
        return enforce_hard_cap(chunks, max_len) or [text]

    async def _send_long_message(self, channel, text: str, reference=None) -> None:
        """Send a long message, splitting with markdown-aware chunking."""
        from ._chunk import should_upload_as_file

        chunks = self._chunk_message(text)
        channel_id = str(channel.id)
        caps = self.platform_capabilities
        async with self.stored_parts(chunks, channel_id=channel_id) as settle_part:
            if reference is None and should_upload_as_file(chunks, caps):
                from ._outbound_media import deliver_long_reply_as_file_with_receipt

                uploaded, _ = await deliver_long_reply_as_file_with_receipt(
                    self,
                    channel_id,
                    text,
                    chunks_count=len(chunks),
                    caps=caps,
                    reply_to=reference,
                    channel=channel,
                )
                if uploaded:
                    for _ in chunks:
                        await settle_part()
                    return
            for i, chunk in enumerate(chunks):
                kwargs = {"reference": reference} if i == 0 and reference else {}
                await self.deliver_outbound(
                    lambda chunk=chunk, kwargs=kwargs: channel.send(chunk, **kwargs),
                    channel_id=channel_id, reply_text=chunk,
                )
    
    async def edit_message(
        self,
        channel_id: str,
        message_id: str,
        content: Union[str, Dict[str, Any]],
    ) -> BotMessage:
        """Edit an existing message."""
        if not self._client:
            raise RuntimeError("Bot not started")
        
        text = content if isinstance(content, str) else str(content)
        channel = await self._resolve_channel(channel_id)
        
        message = await channel.fetch_message(int(message_id))
        await message.edit(content=text)
        
        return BotMessage(
            message_id=message_id,
            content=text,
            message_type=MessageType.EDIT,
            channel=BotChannel(channel_id=channel_id),
        )
    
    async def delete_message(
        self,
        channel_id: str,
        message_id: str,
    ) -> bool:
        """Delete a message."""
        if not self._client:
            raise RuntimeError("Bot not started")
        
        try:
            channel = await self._resolve_channel(channel_id)
            message = await channel.fetch_message(int(message_id))
            await message.delete()
            return True
        except Exception as e:
            logger.error(f"Delete message error: {e}")
        return False
    
    async def send_typing(self, channel_id: str) -> None:
        """Send typing indicator."""
        if self._client:
            try:
                channel = await self._resolve_channel(channel_id)
                await channel.typing()
            except Exception as e:  # a hint only, it must not end the turn
                logger.debug(f"Failed to send typing indicator: {e}")
    
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Add a reaction to a message."""
        if not self._client:
            return False
        
        try:
            channel = await self._resolve_channel(channel_id)
            message = await channel.fetch_message(int(message_id))
            await message.add_reaction(emoji)
            return True
        except Exception as e:
            logger.debug(f"Failed to add reaction: {e}")
        return False
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Remove a reaction from a message."""
        if not self._client:
            return False
        
        try:
            channel = await self._resolve_channel(channel_id)
            message = await channel.fetch_message(int(message_id))
            await message.remove_reaction(emoji, self._client.user)
            return True
        except Exception as e:
            logger.debug(f"Failed to remove reaction: {e}")
        return False
    
    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user information."""
        if not self._client:
            return None
        
        try:
            user = await self._client.fetch_user(int(user_id))
            return BotUser(
                user_id=str(user.id),
                username=user.name,
                display_name=user.display_name,
                is_bot=user.bot,
            )
        except Exception:
            return None
    
    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel information."""
        if not self._client:
            return None
        
        try:
            channel = self._client.get_channel(int(channel_id))
            if channel:
                channel_type = "dm" if hasattr(channel, "recipient") else "channel"
                return BotChannel(
                    channel_id=str(channel.id),
                    name=getattr(channel, "name", None),
                    channel_type=channel_type,
                )
        except Exception:
            pass
        return None
    
    async def probe(self):
        """Test Discord API connectivity without starting the bot."""
        from praisonaiagents.bots import ProbeResult
        started = time.time()
        try:
            import aiohttp
            url = "https://discord.com/api/v10/users/@me"
            headers = {"Authorization": f"Bot {self._token}"}
            async with aiohttp.ClientSession() as session:
                async with session.get(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    elapsed = (time.time() - started) * 1000
                    if resp.status == 200:
                        data = await resp.json()
                        return ProbeResult(
                            ok=True, platform="discord", elapsed_ms=elapsed,
                            bot_username=data.get("username"),
                            details={"bot_id": data.get("id"), "discriminator": data.get("discriminator")},
                        )
                    else:
                        text = await resp.text()
                        return ProbeResult(ok=False, platform="discord", elapsed_ms=elapsed, error=f"HTTP {resp.status}: {text[:200]}")
        except Exception as e:
            return ProbeResult(ok=False, platform="discord", elapsed_ms=(time.time() - started) * 1000, error=str(e))

    async def health(self):
        """Get detailed health status of the Discord bot."""
        return await self._default_health()

    async def publish_command_menu(self, entries: List[tuple]) -> None:
        """Register commands as Discord application commands for ``/`` autocomplete.

        Projects the shared command registry's ``(name, description)`` pairs
        into Discord's native slash-command menu via the client's
        ``CommandTree`` so typing ``/`` shows the available commands with
        descriptions. Each registered command is a thin shim: on invocation it
        replies telling the user the command is recognised, since the existing
        text-command path (``on_message``) remains the execution route. This
        keeps discoverability (the world-class missing piece) additive and
        backward-compatible. Best-effort: any failure is logged and swallowed
        so bot startup is never blocked.

        Args:
            entries: ``(name, description)`` pairs to publish.
        """
        if not entries or self._client is None:
            return

        try:
            from discord import app_commands
        except ImportError:
            return

        tree = getattr(self._client, "tree", None)
        if tree is None:
            return

        import re

        prefix = getattr(self.config, "command_prefix", "/") or "/"

        def _make_callback(cmd_name: str, cmd_prefix: str):
            # Factory keeps captured values out of the callback signature so
            # discord.py 2.x's annotation inspection (which requires every
            # parameter after ``interaction`` to be annotated) does not reject it.
            async def _callback(interaction):
                try:
                    await interaction.response.send_message(
                        f"Type `{cmd_prefix}{cmd_name}` as a message to run this command.",
                        ephemeral=True,
                    )
                except Exception:  # noqa: BLE001 — never break the interaction
                    pass

            return _callback

        registered = 0
        for name, description in entries:
            if not name:
                continue
            safe_name = str(name).lower()
            if not re.fullmatch(r"[a-z0-9_-]{1,32}", safe_name):
                continue
            desc = (str(description) or "").strip()[:100] or safe_name

            try:
                cmd = app_commands.Command(
                    name=safe_name,
                    description=desc,
                    callback=_make_callback(safe_name, prefix),
                )
                tree.add_command(cmd, override=True)
                registered += 1
            except Exception as e:  # noqa: BLE001 — skip any bad entry
                logger.debug(f"Could not add Discord command /{safe_name}: {e}")

        if not registered:
            return

        try:
            await tree.sync()
            logger.info(f"Published {registered} commands to Discord slash menu")
        except Exception as e:  # noqa: BLE001 — best-effort
            logger.debug(f"Discord command sync failed (non-fatal): {e}")

    def _format_status(self) -> str:
        """Format /status response."""
        return format_status(self._agent, self.platform, self._started_at, self._is_running)
    
    def _format_help(self) -> str:
        """Format /help response."""
        extra = {cmd: "Custom command" for cmd in self._command_handlers}
        return format_help(self._agent, self.platform, extra)
    
    async def _maybe_send_voice_reply(
        self, channel, text: str, *, inbound_was_voice: bool = False
    ) -> None:
        """Send ``text`` as a spoken audio attachment per the ``voice`` policy."""
        from ._tts import deliver_voice_reply
        from .media import split_media_from_output

        async def _send(path: str) -> None:
            import discord

            await channel.send(file=discord.File(path))

        await deliver_voice_reply(
            split_media_from_output(text)["text"], self.config, _send,
            inbound_was_voice=inbound_was_voice,
        )

    @staticmethod
    def _sticker_labels(message) -> str:
        """The message's stickers as text, ``""`` without any."""
        return " ".join(
            f"[sticker: {sticker_label_part(sticker.name) or 'unknown'}]"
            for sticker in getattr(message, "stickers", None) or ()
        )

    @staticmethod
    def _first_audio_attachment(message):
        return next(
            (
                a for a in (getattr(message, "attachments", None) or [])
                if (getattr(a, "content_type", None) or "").lower().startswith("audio/")
            ),
            None,
        )

    async def _transcribe_audio(self, message) -> Optional[str]:
        """Transcribe the first audio attachment, or return the voice placeholder."""
        audio = self._first_audio_attachment(message)
        if audio is None:
            return None

        from ._media import resolve_max_inbound_media_bytes
        from ._stt import DEFAULT_VOICE_PLACEHOLDER, resolve_stt_config, transcribe_audio_bytes

        if not resolve_stt_config(self.config).enabled:
            return DEFAULT_VOICE_PLACEHOLDER
        max_bytes = resolve_max_inbound_media_bytes(self.config)
        if not max_bytes or max_bytes <= 0 or (getattr(audio, "size", 0) or 0) > max_bytes:
            return DEFAULT_VOICE_PLACEHOLDER
        try:
            data = await audio.read()
        except Exception as e:
            logger.warning("Discord audio download failed: %s", e)
            return DEFAULT_VOICE_PLACEHOLDER
        return await transcribe_audio_bytes(
            data, self.config, filename=getattr(audio, "filename", None)
        )

    def _convert_message(self, message) -> BotMessage:
        """Convert Discord Message to BotMessage."""
        sender = BotUser(
            user_id=str(message.author.id),
            username=message.author.name,
            display_name=message.author.display_name,
            is_bot=message.author.bot,
        )
        
        channel_type = "dm" if message.guild is None else "channel"
        channel = BotChannel(
            channel_id=str(message.channel.id),
            name=getattr(message.channel, "name", None),
            channel_type=channel_type,
        )
        
        content = message.content
        if self._client and self._client.user:
            content = content.replace(f"<@{self._client.user.id}>", "").strip()
            content = content.replace(f"<@!{self._client.user.id}>", "").strip()
        if not content.startswith(self.config.command_prefix):
            # Often the whole message (Issue #7786). Not an argument of a command.
            content = f"{content}\n{self._sticker_labels(message)}".strip()
        
        msg_type = MessageType.COMMAND if content.startswith(self.config.command_prefix) else MessageType.TEXT
        
        return BotMessage(
            message_id=str(message.id),
            content=content,
            message_type=msg_type,
            sender=sender,
            channel=channel,
            timestamp=message.created_at.timestamp() if message.created_at else 0,
            thread_id=str(message.thread.id) if hasattr(message, "thread") and message.thread else None,
            quoted=self._quoted_ref(message),
        )
    
    # Adapter methods for pairing system
    async def send_approval_dm(
        self, 
        owner_user_id: str, 
        user_name: str, 
        code: str, 
        channel: str,
        user_id: str
    ) -> Optional[str]:
        """Send approval DM to owner with inline buttons."""
        if not self._client:
            return None
        
        try:
            import discord
            
            components = PairingUIBuilder.create_discord_components(
                user_name=user_name,
                code=code,
                channel=channel,
                user_id=user_id
            )
            
            # Create view with buttons
            view = discord.ui.View()
            
            # Create buttons from components
            for row in components:
                for comp in row["components"]:
                    button = discord.ui.Button(
                        style=discord.ButtonStyle.success if comp["style"] == 3 else discord.ButtonStyle.danger,
                        label=comp["label"],
                        custom_id=comp["custom_id"]
                    )
                    
                    # Add callback
                    async def button_callback(interaction, custom_id=comp["custom_id"]):
                        await self._handle_pairing_interaction(interaction, custom_id)
                    
                    button.callback = button_callback
                    view.add_item(button)
            
            user = await self._client.fetch_user(int(owner_user_id))
            message = await user.send(
                content=f"**{user_name}** wants to chat. Approve access?",
                view=view
            )
            
            return str(message.id)
            
        except Exception as e:
            logger.error(f"Failed to send approval DM: {e}")
            return None
    
    async def reply(self, chat_id: str, text: str) -> None:
        """Reply to a chat/DM with a text message."""
        if not self._client:
            return
        
        try:
            if chat_id.isdigit():
                # Try channel first, then user, then fetch channel
                channel = self._client.get_channel(int(chat_id))
                if channel:
                    await channel.send(text)
                    return
                
                try:
                    user = await self._client.fetch_user(int(chat_id))
                    await user.send(text)
                    return
                except Exception:
                    # Last resort: fetch channel
                    channel = await self._client.fetch_channel(int(chat_id))
                    await channel.send(text)
            else:
                logger.error(f"Invalid chat_id format: {chat_id}")
        except Exception as e:
            logger.error(f"Failed to send reply: {e}")
    
    def _register_interactive_handlers(self):
        """Register handlers for interactive callbacks."""
        registry = self._interactive_registry
        
        # Register handler for command callbacks
        async def handle_command_callback(ctx):
            """Handle command callbacks from buttons."""
            payload = ctx.platform_data.get("decoded_payload", {})
            command = payload.get("command", "")
            
            # Get the Discord interaction object
            interaction = ctx.platform_data.get("interaction")
            if not interaction:
                return None
            
            # Parse the command (remove leading slash if present)
            if command.startswith("/"):
                command = command[1:]
            
            # Split command and args
            parts = command.split(maxsplit=1)
            cmd_name = parts[0] if parts else ""
            cmd_args = parts[1] if len(parts) > 1 else ""
            
            # Check if command exists in handlers
            if cmd_name in self._command_handlers:
                if denial := self.command_denial(ctx.user_id, cmd_name):
                    # Only to this user: the button stays for those who may use it.
                    try:
                        await interaction.followup.send(denial, ephemeral=True)
                    except Exception as e:  # noqa: BLE001 — the notice is best-effort
                        logger.debug("Could not send the command notice: %s", e)
                    return "Permission denied"
                handler = self._command_handlers[cmd_name]
                try:
                    # Create a minimal message object for the handler
                    from praisonaiagents.bots import BotMessage, BotUser, BotChannel
                    message = BotMessage(
                        message_id=str(interaction.message.id) if interaction.message else "",
                        content=f"/{command}",
                        sender=BotUser(user_id=ctx.user_id),
                        channel=BotChannel(
                            channel_id=str(interaction.channel_id) if hasattr(interaction, "channel_id") else ""
                        ),
                        metadata={
                            "command": cmd_name,
                            "command_args": cmd_args
                        }
                    )
                    
                    if asyncio.iscoroutinefunction(handler):
                        await handler(message)
                    else:
                        handler(message)
                    
                    # Update the message to show command was executed
                    await interaction.edit_original_response(
                        content=f"{interaction.message.content}\n\n✅ Command executed: /{cmd_name}",
                        view=None
                    )
                    return f"Command {cmd_name} executed"
                except Exception as e:
                    logger.error(f"Command handler error: {e}")
                    await interaction.edit_original_response(
                        content=f"{interaction.message.content}\n\n❌ Error executing command",
                        view=None
                    )
                    return f"Error: {e}"
            
            logger.debug(f"Unknown command from button: {cmd_name}")
            return None
        
        # Register the command handler
        registry.register("command", handle_command_callback)
        
        # Register handler for pairing callbacks using the new system
        async def handle_pairing_callback(ctx):
            """Handle pairing callbacks through the new registry."""
            interaction = ctx.platform_data.get("interaction")
            if not interaction:
                return None
            
            # The pairing handler already exists, we just wrap it
            result = await self._pairing_callback_handler.handle_approval_callback(
                callback_data=ctx.callback_data,
                owner_user_id=ctx.user_id,
                bot_adapter=self
            )
            
            # Update the message with result
            if interaction.message:
                await interaction.edit_original_response(
                    content=f"{interaction.message.content}\n\n{result.message}",
                    view=None  # Remove buttons
                )
            
            return f"Pairing {result.action}"
        
        # Register the pairing handler
        registry.register("pair", handle_pairing_callback)
    
    async def _handle_pairing_interaction(self, interaction, custom_id: str):
        """Handle button interaction through the interactive registry."""
        try:
            # Defer the interaction
            await interaction.response.defer()
            if not is_sender_allowed(
                self, interaction.user.id, getattr(interaction, "channel_id", ""),
                getattr(interaction.user, "name", None),
            ):
                return
            
            # Create interactive context
            from praisonaiagents.bots import InteractiveContext
            ctx = InteractiveContext(
                callback_data=custom_id,
                user_id=str(interaction.user.id),
                message_id=str(interaction.message.id) if interaction.message else None,
                chat_id=str(interaction.channel_id) if hasattr(interaction, "channel_id") else None,
                bot_adapter=self,
                platform_data={
                    "interaction": interaction,
                }
            )
            
            # Try to dispatch through the interactive registry
            handled = await self._interactive_registry.dispatch(ctx)
            
            if not handled:
                # Fallback: handle legacy pairing callbacks
                if custom_id.startswith("pair:"):
                    result = await self._pairing_callback_handler.handle_approval_callback(
                        callback_data=custom_id,
                        owner_user_id=str(interaction.user.id),
                        bot_adapter=self
                    )
                    
                    # Edit the message with result
                    await interaction.edit_original_response(
                        content=f"{interaction.message.content}\n\n{result.message}",
                        view=None  # Remove buttons
                    )
                else:
                    logger.debug(f"Unhandled callback: {custom_id}")
            
        except Exception as e:
            logger.error(f"Failed to handle pairing interaction: {e}")
