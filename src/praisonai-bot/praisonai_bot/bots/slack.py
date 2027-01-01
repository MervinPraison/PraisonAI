"""
Slack Bot implementation for PraisonAI.

Provides a full Slack bot runtime with slash commands,
event handling, and agent integration.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Tuple, Union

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
    PlatformCapabilities,
)

# Slack message metadata carrying our client-side idempotency key so a
# crash-recovered send can be reconciled (effectively-once) via was_delivered.
_OUTBOUND_EVENT_TYPE = "praisonai_outbound"


def _is_missing_metadata_scope(err: BaseException) -> bool:
    """Whether a Slack send failed only because the metadata scope is absent.

    Stamping ``metadata`` requires the ``metadata.message:write`` OAuth scope,
    which is not granted to existing Slack apps by default. When it is missing
    Slack raises ``missing_scope`` (or ``invalid_metadata`` / rejects the
    ``metadata`` argument). Detecting this lets the caller retry without
    metadata so delivery stays at-least-once instead of being lost.
    """
    text = str(getattr(err, "response", err)).lower() + " " + str(err).lower()
    return any(
        marker in text
        for marker in ("missing_scope", "invalid_metadata", "metadata")
    ) and any(
        marker in text
        for marker in ("scope", "invalid_metadata", "not authorized", "missing")
    )

from .media import split_media_from_output, is_audio_file
from ._failure import failure_reply_text
from ._group_policy import decide_group_admission, record_passive_group_message
from ._debounce import ArrivalOrders
from praisonaiagents.bots.admission import MentionFacts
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
from ..gateway.pairing import PairingStore

logger = logging.getLogger(__name__)

# Bounds for best-effort channel enumeration (list_channels). Caps worst-case
# pagination (50 pages x 200 = 10k channels) and prevents the sync refresh loop
# from blocking indefinitely on an unresponsive Slack API.
_MAX_LIST_CHANNELS_PAGES = 50
_LIST_CHANNELS_TIMEOUT = 30.0

# Built-in commands that a user can type in a message or a mention.
_TEXT_COMMANDS = frozenset({
    "status", "new", "help", "stop", "model", "usage", "compress", "queue",
    "learn", "undo", "sessions", "resume", "retry", "reasoning", "tasks",
})

# OAuth scope -> what stops working without it, reported by ``probe()``.
_SCOPE_EFFECTS = {
    "chat:write": "sending replies",
    "reactions:write": "acknowledgement reactions",
    "files:read": "reading files that users send",
    "files:write": "sending files and voice replies",
}


def _scope_details(header: Optional[str]) -> Dict[str, List[str]]:
    """Probe details for Slack's ``X-OAuth-Scopes`` header.

    Empty when Slack reported no scopes: unknown is not the same as missing.
    """
    scopes = sorted({s.strip() for s in (header or "").split(",")} - {""})
    if not scopes:
        return {}
    details = {"scopes": scopes}
    warnings = [
        f"Slack scope {scope} is missing: {effect} will not work."
        for scope, effect in _SCOPE_EFFECTS.items()
        if scope not in scopes
    ]
    if warnings:
        details["warnings"] = warnings
    return details


def _slack_author_bot_id(event: Dict[str, Any]) -> str:
    """The ``bot_id`` of a Slack event's author, including an edited bot message.

    Slack delivers an edit to a bot's own message as ``message_changed`` with
    the original message nested and no top-level ``bot_id``. Reading only the
    top level would classify that edit as a human turn, which resets the
    BotLoopGuard chain a cooldown is supposed to hold.
    """
    message = event.get("message")
    if isinstance(message, dict):
        nested = message.get("bot_id")
        if nested:
            return str(nested)
    top = event.get("bot_id")
    return str(top) if top else ""


def _slack_message_key(event: Dict[str, Any]) -> Tuple[str, str]:
    """Use the post timestamp shared across Slack event types and retries."""
    return str(event.get("channel") or ""), str(event.get("ts") or event.get("event_ts") or "")


def _slack_conversation_id(event: Dict[str, Any]) -> str:
    channel = str(event.get("channel") or "")
    thread = event.get("thread_ts")
    return f"{channel}:{thread}" if channel and thread else channel


# Without the variation selector (U+FE0F) that some of them are typed with.
_SLACK_EMOJI_NAMES = {
    "🤔": "thinking_face", "⏳": "hourglass", "⌛": "hourglass", "🔧": "wrench",
    "✅": "white_check_mark", "✔": "heavy_check_mark", "☑": "ballot_box_with_check",
    "❌": "x", "⚠": "warning", "🚫": "no_entry_sign", "🛑": "octagonal_sign",
    "👀": "eyes", "👍": "+1", "👎": "-1", "👌": "ok_hand", "👋": "wave", "🙏": "pray",
    "👏": "clap", "🙌": "raised_hands", "💪": "muscle", "🤝": "handshake", "🫡": "saluting_face",
    "🤖": "robot_face", "🧠": "brain", "💭": "thought_balloon", "💬": "speech_balloon",
    "🔍": "mag", "🔎": "mag_right", "⚙": "gear", "🛠": "hammer_and_wrench", "✍": "writing_hand",
    "📝": "memo", "🔄": "arrows_counterclockwise", "⏱": "stopwatch", "🕐": "clock1",
    "⚡": "zap", "🔥": "fire", "🚀": "rocket", "✨": "sparkles", "⭐": "star", "💡": "bulb",
    "🎉": "tada", "🏁": "checkered_flag", "💯": "100", "❤": "heart", "😊": "blush",
    "🟡": "large_yellow_circle", "🟢": "large_green_circle", "🔴": "red_circle",
}


@lru_cache(maxsize=256)  # so an emoji without a name is reported once, not per message
def _slack_emoji_name(emoji: str) -> str:
    """Slack's name for a common Unicode emoji, or *emoji* without its colons."""
    name = _SLACK_EMOJI_NAMES.get(emoji.replace("\ufe0f", "")) or emoji.strip(":")
    if re.search(r"[^\w:+-]", name):
        logger.warning(
            "Slack may refuse the reaction %r: write its Slack name instead, for example eyes for 👀", emoji
        )
    return name


class SlackBot(OutboundResilienceMixin, ChatAdapterMixin, ChatCommandMixin, MessageHookMixin):
    """Slack bot runtime for PraisonAI agents.
    
    Connects an agent to Slack, handling messages, slash commands,
    and providing full bot functionality.
    
    Example:
        from praisonai_bot.bots import SlackBot
        from praisonaiagents import Agent
        
        agent = Agent(name="assistant")
        bot = SlackBot(
            token="xoxb-YOUR-BOT-TOKEN",
            app_token="xapp-YOUR-APP-TOKEN",
            agent=agent,
        )
        
        @bot.on_command("help")
        async def help_command(message):
            await bot.send_message(message.channel.channel_id, "Help text...")
        
        await bot.start()
    
    Requires: pip install slack-bolt
    """
    
    _outbound_platform = "slack"
    _mention_template = "<@{}>"
    
    def __init__(
        self,
        token: str,
        app_token: Optional[str] = None,
        signing_secret: Optional[str] = None,
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        **kwargs,
    ):
        """Initialize the Slack bot.
        
        Args:
            token: Slack bot token (xoxb-...)
            app_token: Slack app token for Socket Mode (xapp-...)
            signing_secret: Signing secret for webhook verification
            agent: Optional agent to handle messages
            config: Optional bot configuration
            **kwargs: Additional arguments for forward compatibility
        """
        # B9: Store extra kwargs for forward compatibility
        self._extra_kwargs = kwargs
        self._token = token
        self._app_token = app_token
        self._signing_secret = signing_secret
        self._agent = agent
        self.config = config or BotConfig(token=token)
        
        # Initialize allow_silence from config
        self._allow_silence = getattr(self.config, 'allow_silence', False)

        # Initialize streaming config based on BotConfig (shared with Telegram /
        # Discord so ``streaming.mode: draft|auto`` is honoured identically
        # across channels that support in-place edits — Issue #5415).
        self._streaming_config = build_streaming_config(self.config)

        self._is_running = False
        self._bot_user: Optional[BotUser] = None
        self._app = None
        self._client = None
        
        self._message_handlers: List[Callable] = []
        self._command_handlers: Dict[str, Callable] = {}
        self._started_at: Optional[float] = None

        # Per-command authorization, shared with Telegram/Discord so privileged
        # commands (e.g. /learn) can be restricted consistently across channels.
        self._command_policy = build_command_access_policy(self.config, "slack")
        
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session: BotSessionManager = build_session_manager(
            self.config,
            platform="slack"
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
        
        # Audio capabilities
        self._stt_enabled: bool = False
    
    def configure_streaming(self, config: StreamingConfig) -> None:
        """Configure streaming reply mode.

        Args:
            config: Streaming configuration. Set mode=StreamingMode.OFF to disable.
        """
        self._streaming_config = config
        logger.debug("SlackBot: streaming configured, mode=%s", config.mode)

    def _outbound_account(self) -> str:
        return self._token.rpartition("-")[0]  # xoxb-<team>-<bot>, without the secret

    def _reply_needs_thread(self, thread_id: str) -> bool:
        """Whether a reply must be posted into a thread rather than the root.

        The shared ``DraftStreamer`` posts/edits its placeholder at the channel
        root (it only knows ``send_message(channel, text)``), so when a reply
        belongs in a thread — the inbound message was itself in a thread, or
        ``reply_in_thread`` is configured — streaming in place would strand the
        answer in the main channel (Greptile #2 / #5417). In that case the
        caller falls back to the existing threaded send path.
        """
        return bool(thread_id) or bool(getattr(self.config, "reply_in_thread", False))

    def _response_thread(self, event: Dict[str, Any], response: str) -> Optional[str]:
        """Apply the existing reply policy to text, media and voice together."""
        if self.config.reply_in_thread or 0 < self.config.thread_threshold < len(response):
            return event.get("thread_ts") or event.get("ts")
        return None

    async def _maybe_stream_reply(
        self,
        channel_id: str,
        user_id: str,
        text: str,
        *,
        thread_id: str = "",
        message_id: str = "",
        inbound_was_voice: bool = False,
    ) -> Optional[str]:
        """Progressively stream a reply via DraftStreamer when configured.

        Returns the final (hook-processed) response text when the streaming
        path handled delivery, or ``None`` when streaming is disabled — or when
        the reply must be threaded (the channel-agnostic streamer can only post
        at the channel root) — so the caller falls back to its normal
        single-message, thread-aware, media-aware send (Issue #5415).
        """
        streaming_enabled = (
            self._streaming_config is not None
            and self._streaming_config.mode != StreamingMode.OFF
        )
        if not streaming_enabled:
            return None

        # Defer to the standard send path when the reply must land in a thread:
        # the shared streamer posts/edits at the channel root and would
        # otherwise strand a threaded answer in the main channel (Greptile #2).
        if self._reply_needs_thread(thread_id):
            return None

        streamer = DraftStreamer(
            adapter=self,
            channel_id=channel_id,
            config=self._streaming_config,
            platform="slack",
        )
        await streamer.start()
        try:
            response = await self._session.chat(
                self._agent, user_id, text,
                chat_id=channel_id,
                thread_id=thread_id,
                message_id=message_id,
                account=getattr(self.config, "account", "default"),
                stream_callback=streamer.on_event,
            )
            send_result = await self.afire_message_sending(channel_id, str(response))
            if send_result["cancel"]:
                await streamer.abort()
                return ""

            # Extract any MEDIA: directives before finalizing so an audio
            # reply is uploaded via Slack's file path instead of being edited
            # into the placeholder as literal "MEDIA:/path" text (Greptile #4).
            parsed = split_media_from_output(send_result["content"])
            text_content = parsed["text"]
            media_urls = parsed.get("media_urls", [])

            await streamer.finalize(text_content if text_content else send_result["content"])
            await self._maybe_send_voice_reply(
                channel_id, text_content, inbound_was_voice=inbound_was_voice
            )

            for media_path in media_urls:
                if not os.path.exists(media_path):
                    logger.warning(f"Media file not found: {media_path}")
                    continue
                if is_audio_file(media_path) and self._client:
                    try:
                        await self._client.files_upload_v2(
                            channel=channel_id,
                            file=media_path,
                            title=os.path.basename(media_path),
                        )
                    except Exception as e:
                        logger.error(f"Failed to upload audio to Slack: {e}")
            return send_result["content"]
        except Exception:
            await streamer.abort()
            raise

    def enable_stt(self, enabled: bool = True) -> None:
        """Enable STT for audio file transcription."""
        self._stt_enabled = enabled

    @staticmethod
    def _is_audio_file(f: Dict[str, Any]) -> bool:
        """Return True if a Slack file object looks like inbound audio.

        Slack sometimes tags voice notes with a generic mimetype (e.g.
        ``application/octet-stream``) while carrying a recognisable
        ``filetype``, so both are checked. Shared by transcription selection
        and the placeholder fallback so an audio-only message is never dropped
        for want of an ``audio/`` mimetype (Issue #2721).
        """
        mimetype = (f.get("mimetype") or "").lower()
        filetype = (f.get("filetype") or "").lower()
        return mimetype.startswith("audio/") or filetype in (
            "m4a", "mp3", "ogg", "wav", "opus", "webm", "mp4",
        )

    async def _transcribe_audio(self, event: Dict[str, Any]) -> Optional[str]:
        """Transcribe an inbound Slack voice/audio file (Issue #2721).

        Downloads the first audio file attached to the event via the bot token
        (``url_private_download``), caches it through the shared SSRF-safe media
        helper, and transcribes it with the shared STT tool. Returns the
        transcript, or ``None`` when STT is disabled, no audio is present, or
        transcription fails — callers fall back to a visible placeholder rather
        than dropping the message.
        """
        if not self._stt_enabled:
            return None

        files = event.get("files") or []
        audio_file = next((f for f in files if self._is_audio_file(f)), None)
        if audio_file is None:
            return None

        url = audio_file.get("url_private_download") or audio_file.get("url_private")
        if not url:
            return None

        try:
            import aiohttp

            from ._media import (
                cache_inbound_media,
                is_safe_url,
                read_body,
                resolve_max_inbound_media_bytes,
            )
            from ._stt import resolve_stt_config, transcribe_media_path

            max_bytes = resolve_max_inbound_media_bytes(self.config)
            if not max_bytes or max_bytes <= 0:
                return None

            # SSRF guard (Issue #2721): a forged Slack event could point
            # ``url_private_download`` at an internal address (e.g. cloud
            # metadata). Vet the host before fetching, mirroring the guard the
            # shared media cache applies to string-URL inputs.
            if not is_safe_url(url):
                logger.warning("Refusing to fetch unsafe Slack audio URL")
                return None

            token = getattr(self.config, "token", "") or ""
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            timeout = aiohttp.ClientTimeout(total=30)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(url, headers=headers) as resp:
                    if resp.status != 200:
                        logger.warning("Slack audio download failed: HTTP %s", resp.status)
                        return None
                    data = await read_body(resp.content, max_bytes)
            if len(data) > max_bytes:
                logger.warning("Inbound Slack audio exceeds %s bytes; skipping", max_bytes)
                return None

            path = cache_inbound_media(
                data,
                kind="audio",
                max_bytes=max_bytes,
                filename=audio_file.get("name"),
            )
            try:
                stt_cfg = resolve_stt_config(self.config)
                text = await asyncio.to_thread(
                    transcribe_media_path,
                    path,
                    language=stt_cfg.language,
                    model=stt_cfg.model,
                )
                if text and stt_cfg.echo_transcripts:
                    return f"[Voice message]: {text}"
                return text
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        except Exception as e:
            logger.error("Slack audio transcription error: %s", e)
            return None
    
    @property
    def platform(self) -> str:
        return "slack"
    
    @property
    def capabilities(self) -> Dict[str, Any]:
        """Slack capabilities - supports edit and reactions, no typing."""
        return {
            "live_edit": True,
            "reactions": True,
            "typing": False,  # Slack doesn't support typing indicators via API
            "text_limit": 40000,  # Slack has a 40KB limit
            "edit_rate_limit": 1.0,
            "reaction_rate_limit": 0.5,
        }

    @property
    def platform_capabilities(self) -> PlatformCapabilities:
        """Return Slack platform capabilities."""
        return self.default_capabilities()

    @classmethod
    def default_capabilities(cls) -> PlatformCapabilities:
        """Default Slack platform capabilities.

        Slack can confirm whether a recently-sent message landed by reading
        back recent channel history and matching the client-side idempotency
        key carried in the message ``metadata`` (see :meth:`was_delivered`), so
        it opts into effectively-once delivery via ``reconciles_unknown_send``.
        """
        from ._chunk import build_platform_capabilities

        return build_platform_capabilities(
            max_message_length=40000,
            supports_edit=True,
            supports_delete=True,  # Slack supports chat.delete of bot messages
            markdown_dialect="slack",
            reconciles_unknown_send=True,
            supports_media=True,
            max_split_messages=8,
        )

    async def start(self) -> None:
        """Start the Slack bot."""
        if self._is_running:
            logger.warning("Bot already running")
            return
        
        try:
            from slack_bolt.async_app import AsyncApp
            from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
            from slack_sdk.web.async_client import AsyncWebClient
        except ImportError:
            raise ImportError(
                "SlackBot requires slack-bolt. "
                "Install with: pip install slack-bolt"
            )
        
        self._app = AsyncApp(
            token=self._token,
            signing_secret=self._signing_secret,
        )
        self._client = AsyncWebClient(token=self._token)
        self._started_at = time.time()
        
        auth_response = await self._client.auth_test()
        self._bot_user = BotUser(
            user_id=auth_response["user_id"],
            username=auth_response["user"],
            display_name=auth_response.get("bot_id", auth_response["user"]),
            is_bot=True,
        )
        # Slack tags our own outbound posts with this ``bot_id`` when they echo
        # back through the events API. Inbound events surface the sender via
        # ``bot_id`` (not ``user_id``), so the self-message drop in
        # ``_bot_sender_allowed`` must compare against this, not ``user_id``
        # (#5062) — otherwise ``allow_bots: true`` would let the agent answer
        # its own messages until the loop budget is exhausted.
        self._self_bot_id = str(auth_response.get("bot_id") or "")
        
        # Initialize bot context for pairing system
        self._bot_context = BotContext(
            config=self.config,
            pairing_store=self._pairing_store,
            adapter=self
        )
        
        # A text must not overtake the sender's voice note that is still being transcribed.
        orders = ArrivalOrders()

        def place_of(event):
            sender = event.get("user") or event.get("bot_id")
            return orders.join((sender, event.get("channel"), event.get("thread_ts")))

        @self._app.event("message")
        async def handle_message(event, say):
            with place_of(event) as place:
                await run_message(event, say, place)

        async def run_message(event, say, place):
            _subtype = event.get("subtype")
            if _subtype == "message_deleted":
                # A deletion is not a turn: it must neither count as a hop nor
                # reset the chain (the deleted author lives in previous_message,
                # which the top-level lookup cannot read).
                return
            bot_author = _slack_author_bot_id(event)
            if bot_author:
                # Bot-authored: drop unless the channel opts in (#5062). When it
                # does, the BotLoopGuard breaks a runaway A<->B reply loop. An
                # edit of a bot message is recognised as bot-authored so it
                # cannot reset the chain, but it is not a new turn: counting it
                # would let one streamed answer exhaust the hop budget.
                if _subtype == "message_changed":
                    return
                if not self._slack_bot_turn_allowed(event):
                    return
            elif _subtype == "message_changed" or not event.get("user"):
                # An edit or a thread update names no sender and has no text of
                # its own, so it is not a turn (as on Telegram and Discord).
                return
            
            bot_message = self._convert_event_to_message(event)

            # Issue #2721: transcribe an inbound voice/audio note so the turn
            # reaches the agent by voice. On disable/failure, fall back to a
            # visible placeholder instead of dropping an audio-only message.
            inbound_was_voice = any(
                self._is_audio_file(f) for f in (event.get("files") or [])
            )
            if inbound_was_voice and not (bot_message.content or "").strip():
                # Only for senders the checks below admit.
                transcript = is_sender_allowed(
                    self, event.get("user") or bot_author, event.get("channel")
                ) and await self._transcribe_audio(event)
                if transcript:
                    bot_message.content = transcript
                else:
                    from ._stt import DEFAULT_VOICE_PLACEHOLDER
                    bot_message.content = DEFAULT_VOICE_PLACEHOLDER

            # Add channel type for pairing system
            bot_message._channel_type = "slack"
            
            decision = await self.afire_message_received(bot_message)
            if decision.get("drop"):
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

            if not bot_author:
                self._slack_note_human_once(event)
            
            # Use the (possibly redacted) content from the inbound gate rather
            # than the raw Slack event so a MESSAGE_RECEIVED hook that rewrites
            # content (e.g. PII redaction) actually reaches command parsing and
            # agent dispatch.
            text = (decision.get("content") or bot_message.content or "").strip()
            if self._bot_user:
                text = text.replace(f"<@{self._bot_user.user_id}>", "").strip()
            if await self._run_text_command(text, event, say, bot_message):
                return
            
            for handler in self._message_handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(bot_message)
                    else:
                        handler(bot_message)
                except Exception as e:
                    logger.error(f"Message handler error: {e}")
            
            # Dispatch the (possibly redacted) content from the inbound gate so
            # a MESSAGE_RECEIVED hook rewrite reaches the agent, not the raw text.
            text = decision.get("content") or bot_message.content or ""
            channel_type = event.get("channel_type", "")
            bot_tag = f"<@{self._bot_user.user_id}>" if self._bot_user else ""
            explicit = bool(bot_tag) and bot_tag in text
            if explicit:
                text = text.replace(bot_tag, "").strip()

            # Issue #5962: shared group_policy decision (same as Telegram). A
            # thread reply under a bot-authored parent is a reply to the bot.
            admission = decide_group_admission(
                self.config,
                chat_type="dm" if channel_type == "im" else "group",
                mention=MentionFacts(
                    explicit=explicit,
                    reply_to_bot=bool(
                        self._bot_user
                        and event.get("thread_ts")
                        and event.get("thread_ts") != event.get("ts")
                        and event.get("parent_user_id") == self._bot_user.user_id
                    ),
                ),
                # Slack message events are always converted as TEXT, so detect
                # an (unhandled) slash command from the text itself.
                is_command=text.lstrip().startswith("/"),
            )
            should_respond = admission.admit
            if admission.observe:
                record_passive_group_message(self, bot_message)

            if should_respond and self._agent:
                if self.config.debounce_ms > 0 and not self._slack_claim_turn(event):
                    return
                channel_id = event.get("channel", "")
                msg_ts = event.get("ts", "")
                
                # Ack reaction - show processing indicator
                # (scope-gated: quiet on ambient channel chatter). A reply
                # inside a thread (thread_ts present) counts as engaging the
                # bot even without a fresh @mention, so a follow-up in an
                # ongoing thread is acked under group-mentions instead of being
                # misclassified as ambient (Greptile #4293).
                _in_thread = bool(event.get("thread_ts"))
                _is_mention = channel_type == "im" or _in_thread or (
                    bool(self._bot_user)
                    and f"<@{self._bot_user.user_id}>"
                    in (event.get("text", "") or "")
                )
                ack_ctx = None
                if (
                    self._ack.enabled
                    and self._client
                    and self._ack.should_ack(
                        is_direct=channel_type == "im",
                        is_mention=_is_mention,
                        is_ambient=channel_type != "im" and not _is_mention,
                    )
                ):
                    async def _slack_react(emoji, **kw):
                        try:
                            # Slack uses emoji names without colons
                            emoji_name = _slack_emoji_name(emoji)
                            await self._client.reactions_add(
                                channel=channel_id,
                                timestamp=msg_ts,
                                name=emoji_name,
                            )
                        except Exception:
                            pass  # Reactions may fail silently
                    async def _slack_unreact(emoji, **kw):
                        try:
                            emoji_name = _slack_emoji_name(emoji)
                            await self._client.reactions_remove(
                                channel=channel_id,
                                timestamp=msg_ts,
                                name=emoji_name,
                            )
                        except Exception:
                            pass
                    ack_ctx = await self._ack.ack(react_fn=_slack_react)
                
                try:
                    user_id = event.get("user", "unknown")
                    logger.info(f"Message received: {text[:100]}...")
                    if channel_id and should_debounce_inbound(
                        text, has_media=bool(event.get("files"))
                    ):
                        key = (user_id, channel_id, event.get("thread_ts"))
                        batch = await join_burst(
                            self._debouncer, self._session, key, text,
                            user_id=user_id, chat_id=str(channel_id),
                            message_id=event.get("ts", ""),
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
                                    ack_ctx, unreact_fn=_slack_unreact
                                )
                            return
                        text = batch.final

                    await place.reached()
                    # Streaming path: progressively edit a placeholder in place
                    # using the shared DraftStreamer, mirroring Telegram/Discord
                    # (Issue #5415). Returns None when streaming is disabled.
                    with place.handoff():
                        streamed = await self._maybe_stream_reply(
                            str(channel_id) if channel_id else "",
                            user_id, text,
                            thread_id=event.get("thread_ts", "") or "",
                            message_id=event.get("ts", ""),
                            inbound_was_voice=inbound_was_voice,
                        )
                    if streamed is not None:
                        if streamed:
                            await self.afire_message_sent(channel_id, streamed)
                            if ack_ctx and self._client:
                                await self._ack.done(
                                    ack_ctx, react_fn=_slack_react,
                                    unreact_fn=_slack_unreact,
                                )
                        return

                    with place.handoff():
                        response = await self._session.chat(
                            self._agent, user_id, text,
                            chat_id=str(channel_id) if channel_id else "",
                            thread_id=event.get("thread_ts", "") or "",
                            message_id=event.get("ts", ""),
                            account=getattr(self.config, "account", "default"),
                        )
                    logger.info(f"Response sent: {response[:100]}...")
                    
                    send_result = await self.afire_message_sending(channel_id, str(response))
                    if send_result["cancel"]:
                        return
                    response = send_result["content"]
                    
                    thread_ts = self._response_thread(event, response)
                    
                    await self._send_response_with_media(
                        channel_id, say, response, thread_ts=thread_ts,
                        inbound_was_voice=inbound_was_voice,
                    )
                    await self.afire_message_sent(channel_id, response)
                    
                    # Done reaction - show completion
                    if ack_ctx and self._client:
                        await self._ack.done(ack_ctx, react_fn=_slack_react, unreact_fn=_slack_unreact)
                except Exception as e:
                    logger.error(f"Agent error: {e}")
                    if not bot_author:
                        await say(text=failure_reply_text(e), thread_ts=event.get("ts"))
        
        @self._app.event("app_mention")
        async def handle_mention(event, say):
            with place_of(event) as place:
                await run_mention(event, say, place)

        async def run_mention(event, say, place):
            bot_author = _slack_author_bot_id(event)
            if bot_author:
                # Bot-authored @mention: drop unless the channel opts in (#5062).
                if not self._slack_bot_turn_allowed(event):
                    return
            bot_message = self._convert_event_to_message(event)
            bot_message._channel_type = "slack"

            decision = await self.afire_message_received(bot_message)
            if decision.get("drop"):
                logger.debug("@mention dropped by MESSAGE_RECEIVED hook")
                return

            if not self.config.is_channel_allowed(
                bot_message.channel.channel_id if bot_message.channel else ""
            ):
                return

            user_id = bot_message.sender.user_id if bot_message.sender else ""
            is_explicitly_allowed = self.config.is_explicitly_allowed(user_id)
            if not is_explicitly_allowed:
                user_allowed = await UnknownUserHandler.handle(bot_message, self._bot_context)
                if not user_allowed:
                    return

            if event.get("user") and not bot_author:
                self._slack_note_human_once(event)

            # fire_message_received always returns the (possibly hook-rewritten)
            # inbound content, seeded from the converted message. Use it
            # verbatim so a hook that intentionally redacts to empty is honoured
            # instead of silently restoring the raw Slack event text.
            text = (decision.get("content") or "").strip()
            if self._bot_user:
                text = text.replace(f"<@{self._bot_user.user_id}>", "").strip()
            if await self._run_text_command(text, event, say, bot_message):
                return

            # Gateway routing (shell opt-in, per-route agents) runs via on_message
            # handlers — mirror the regular message path so @mentions are not stuck
            # on a stale default agent missing execute_command.
            for handler in self._message_handlers:
                try:
                    if asyncio.iscoroutinefunction(handler):
                        await handler(bot_message)
                    else:
                        handler(bot_message)
                except Exception as e:
                    logger.error(f"Message handler error: {e}")

            # Issue #5962: an @mention still honours group_policy (e.g.
            # ``command_only`` must not run the agent for a plain mention).
            admission = decide_group_admission(
                self.config,
                chat_type="dm" if event.get("channel_type") == "im" else "group",
                mention=MentionFacts(explicit=True),
                is_command=text.startswith("/"),
            )
            if not admission.admit:
                logger.debug(f"@mention not run: {admission.reason_code}")
                return

            if self._agent and self.config.debounce_ms > 0:
                # The ``message`` event of this mention joins the burst. This one
                # answers only when that event does not come.
                await asyncio.sleep(self.config.debounce_ms / 1000)
                if not self._slack_claim_turn(event):
                    return

            if self._agent:
                try:
                    user_id = event.get("user", "unknown")
                    logger.info(f"@mention received: {text[:100]}...")
                    await place.reached()

                    # Streaming path: progressively edit a placeholder in place
                    # using the shared DraftStreamer (Issue #5415). Returns None
                    # when streaming is disabled so the plain path runs.
                    with place.handoff():
                        streamed = await self._maybe_stream_reply(
                            str(event.get("channel", "")),
                            user_id, text,
                            thread_id=event.get("thread_ts", "") or "",
                            message_id=event.get("ts", ""),
                        )
                    if streamed is not None:
                        if streamed:
                            await self.afire_message_sent(event.get("channel", ""), streamed)
                        return

                    with place.handoff():
                        response = await self._session.chat(
                            self._agent, user_id, text,
                            chat_id=str(event.get("channel", "")),
                            thread_id=event.get("thread_ts", "") or "",
                            message_id=event.get("ts", ""),
                            account=getattr(self.config, "account", "default"),
                        )
                    logger.info(f"Response sent: {response[:100]}...")
                    
                    # Check for silence
                    send_result = await self.afire_message_sending(event.get("channel", ""), str(response))
                    if send_result.get("cancel"):
                        return
                    response = send_result.get("content", response)
                    
                    thread_ts = self._response_thread(event, response)
                    
                    await self._send_response_with_media(
                        event.get("channel"), say, response, thread_ts=thread_ts
                    )
                    await self.afire_message_sent(event.get("channel", ""), response)
                except Exception as e:
                    logger.error(f"Agent error: {e}")
                    if not bot_author:
                        await say(text=failure_reply_text(e), thread_ts=event.get("ts"))
        
        for command, handler in self._command_handlers.items():
            self._register_slash_command(command, handler)

        # Add generic block action handler for all interactive buttons
        @self._app.action(re.compile(".*"))
        async def handle_block_actions(ack, body, action):
            await ack()
            
            # Extract callback data from button value
            callback_data = action.get("value", action.get("action_id", ""))
            if not callback_data:
                return
            channel_id = (body.get("channel") or {}).get("id", "")
            if not is_sender_allowed(self, (body.get("user") or {}).get("id"), channel_id):
                return
            
            # Create interactive context
            from praisonaiagents.bots import InteractiveContext
            ctx = InteractiveContext(
                callback_data=callback_data,
                user_id=body["user"]["id"],
                message_id=body["message"]["ts"] if "message" in body else None,
                chat_id=body["channel"]["id"] if "channel" in body else None,
                bot_adapter=self,
                platform_data={
                    "body": body,
                    "action": action,
                }
            )
            
            # Try to dispatch through the interactive registry
            handled = await self._interactive_registry.dispatch(ctx)
            
            if not handled:
                # Fallback: handle legacy pairing callbacks
                if callback_data.startswith("pair:"):
                    result = await self._pairing_callback_handler.handle_approval_callback(
                        callback_data=callback_data,
                        owner_user_id=body["user"]["id"],
                        bot_adapter=self
                    )
                    
                    # Update the message
                    blocks = body["message"]["blocks"]
                    # Remove the action block
                    blocks = [block for block in blocks if block["type"] != "actions"]
                    # Add result message
                    blocks.append({
                        "type": "section",
                        "text": {
                            "type": "mrkdwn", 
                            "text": result.message
                        }
                    })
                    
                    try:
                        await self._client.chat_update(
                            channel=body["channel"]["id"],
                            ts=body["message"]["ts"],
                            blocks=blocks,
                            text=body["message"]["text"]
                        )
                    except Exception as e:
                        logger.error(f"Failed to update message: {e}")
                else:
                    logger.debug(f"Unhandled callback: {callback_data}")
        
        self._is_running = True
        logger.info(f"Slack bot started: {self._bot_user.username}")
        
        if self._app_token:
            handler = AsyncSocketModeHandler(self._app, self._app_token)
            await handler.start_async()
        else:
            logger.warning("No app_token provided, bot will not receive events via Socket Mode")
    
    async def stop(self) -> None:
        """Stop the Slack bot."""
        if not self._is_running:
            return
        
        self._is_running = False
        self._debouncer.cancel_all()
        logger.info("Slack bot stopped")
    
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> BotMessage:
        """Send a message to a channel.

        When ``idempotency_key`` is supplied (e.g. by the durable outbox on a
        crash-recovered re-send), it is stamped into the Slack message
        ``metadata`` so a later :meth:`was_delivered` can confirm the send
        landed and avoid a duplicate (effectively-once delivery).
        """
        if not self._client:
            raise RuntimeError("Bot not started")
        
        text = content if isinstance(content, str) else str(content)
        
        kwargs = {"channel": channel_id, "text": text}
        if thread_id:
            kwargs["thread_ts"] = thread_id
        if idempotency_key:
            kwargs["metadata"] = {
                "event_type": _OUTBOUND_EVENT_TYPE,
                "event_payload": {"idempotency_key": str(idempotency_key)},
            }
        
        # Durable delivery: retry transient failures with backoff and park the
        # reply in the outbound DLQ on permanent failure instead of dropping it.
        send_kwargs = dict(kwargs)

        async def _post() -> Any:
            try:
                return await self._client.chat_postMessage(**send_kwargs)
            except Exception as e:  # noqa: BLE001
                # Stamping metadata needs the ``metadata.message:write`` OAuth
                # scope, which is not standard on existing Slack apps. If it is
                # missing, retry WITHOUT metadata so delivery degrades to
                # at-least-once instead of being lost as a permanent failure.
                if "metadata" in send_kwargs and _is_missing_metadata_scope(e):
                    logger.warning(
                        "Slack metadata scope missing; sending without "
                        "idempotency metadata (at-least-once fallback)"
                    )
                    send_kwargs.pop("metadata", None)
                    return await self._client.chat_postMessage(**send_kwargs)
                raise

        response = await self.deliver_outbound(
            _post,
            channel_id=channel_id,
            reply_text=text,
            thread_id=thread_id,
            reply_to=reply_to,
        )
        
        return BotMessage(
            message_id=response["ts"],
            content=text,
            message_type=MessageType.TEXT,
            channel=BotChannel(channel_id=channel_id),
        )

    async def was_delivered(
        self,
        target: str,
        idempotency_key: str,
        thread_id: Optional[str] = None,
    ) -> bool:
        """Confirm whether a prior send for ``idempotency_key`` already landed.

        Enables effectively-once delivery: after a crash between the Slack API
        call and the durable ack, the outbox asks this before re-sending. We
        read back recent messages and match the client-side idempotency key
        carried in each message's ``metadata.event_payload`` — so a confirmed
        send is marked ``sent`` instead of producing a duplicate.

        For a threaded send we query ``conversations.replies`` (thread replies
        are *not* returned by ``conversations.history``); otherwise we scan
        recent channel history.

        Returns ``False`` (fall back to at-least-once re-send) when the lookup
        is unavailable or the key is not found.
        """
        if not self._client or not idempotency_key:
            return False

        # ``target`` is the outbox target ("slack:<channel>"); strip the prefix.
        channel_id = target.split(":", 1)[1] if ":" in target else target
        try:
            if thread_id:
                response = await self._client.conversations_replies(
                    channel=channel_id,
                    ts=thread_id,
                    limit=200,
                    include_all_metadata=True,
                )
            else:
                response = await self._client.conversations_history(
                    channel=channel_id,
                    limit=100,
                    include_all_metadata=True,
                )
        except Exception as e:  # noqa: BLE001 — best-effort; never crash drain
            logger.debug("was_delivered lookup failed: %s", e)
            return False

        for message in response.get("messages", []) or []:
            metadata = message.get("metadata") or {}
            if metadata.get("event_type") != _OUTBOUND_EVENT_TYPE:
                continue
            payload = metadata.get("event_payload") or {}
            if str(payload.get("idempotency_key", "")) == str(idempotency_key):
                return True
        return False
    
    async def _send_long_message(
        self, say, text: str, thread_ts: Optional[str] = None, *, channel_id: str = "",
    ) -> None:
        """Send a long message, splitting with markdown-aware chunking.

        With ``channel_id`` it is stored first, retried and kept if it fails.
        """
        from ._chunk import chunk_message, enforce_hard_cap, should_upload_as_file

        max_len = min(self.config.max_message_length, 4000)
        
        if not text or not text.strip():
            logger.warning("Attempted to send empty message")
            return

        if len(text) <= max_len:
            chunks = [text]
        else:
            chunks = chunk_message(text, max_length=max_len, preserve_fences=True)
            # Guarantee no chunk exceeds the platform cap; an over-cap code
            # fence would otherwise raise "msg_too_long" and drop the entire
            # reply (Issue #4319).
            chunks = enforce_hard_cap(chunks, max_len)
        chunks = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
        if not channel_id:
            for chunk in chunks:
                await say(text=chunk, thread_ts=thread_ts)
            return
        caps = self.platform_capabilities
        async with self.stored_parts(
            chunks, channel_id=channel_id, thread_id=thread_ts or ""
        ) as settle_part:
            if should_upload_as_file(chunks, caps):
                from ._outbound_media import deliver_long_reply_as_file_with_receipt

                uploaded, _ = await deliver_long_reply_as_file_with_receipt(
                    self,
                    channel_id,
                    text,
                    chunks_count=len(chunks),
                    caps=caps,
                    thread_id=thread_ts,
                )
                if uploaded:
                    for _ in chunks:
                        await settle_part()
                    return
            for chunk in chunks:
                await self.deliver_outbound(
                    lambda chunk=chunk: say(text=chunk, thread_ts=thread_ts),
                    channel_id=channel_id, reply_text=chunk, thread_id=thread_ts,
                )
    
    async def _send_response_with_media(
        self,
        channel_id: str,
        say,
        response: str,
        thread_ts: Optional[str] = None,
        inbound_was_voice: bool = False,
    ) -> None:
        """Send response, extracting and uploading any MEDIA: files."""
        # Parse response for media
        parsed = split_media_from_output(response)
        text = parsed["text"]
        media_urls = parsed.get("media_urls", [])

        # Send text first if present
        if text:
            await self._send_long_message(say, text, thread_ts=thread_ts, channel_id=channel_id)
        await self._maybe_send_voice_reply(
            channel_id, text, thread_ts=thread_ts,
            inbound_was_voice=inbound_was_voice,
        )

        # Upload audio files to Slack
        for media_path in media_urls:
            if not os.path.exists(media_path):
                logger.warning(f"Media file not found: {media_path}")
                continue
            
            if is_audio_file(media_path) and self._client:
                try:
                    # Upload file to Slack
                    await self._client.files_upload_v2(
                        channel=channel_id,
                        file=media_path,
                        title=os.path.basename(media_path),
                        thread_ts=thread_ts,
                    )
                except Exception as e:
                    logger.error(f"Failed to upload audio to Slack: {e}")

    async def _maybe_send_voice_reply(
        self,
        channel_id: str,
        text: str,
        *,
        thread_ts: Optional[str] = None,
        inbound_was_voice: bool = False,
    ) -> None:
        """Upload ``text`` as a spoken audio file per the ``voice`` policy."""
        if not self._client:
            return
        from ._tts import deliver_voice_reply

        async def _upload(path: str) -> None:
            kwargs = {"thread_ts": thread_ts} if thread_ts else {}
            await self._client.files_upload_v2(
                channel=channel_id, file=path,
                title=os.path.basename(path), **kwargs,
            )

        await deliver_voice_reply(
            text, self.config, _upload, inbound_was_voice=inbound_was_voice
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
        
        await self._client.chat_update(
            channel=channel_id,
            ts=message_id,
            text=text,
        )
        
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
            await self._client.chat_delete(
                channel=channel_id,
                ts=message_id,
            )
            return True
        except Exception as e:
            logger.error(f"Delete message error: {e}")
            return False
    
    async def send_typing(self, channel_id: str) -> None:
        """Send typing indicator (not supported in Slack API)."""
        pass
    
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Add a reaction to a message."""
        if not self._client:
            return False
        
        try:
            await self._client.reactions_add(
                channel=channel_id,
                timestamp=message_id,
                name=_slack_emoji_name(emoji),
            )
            return True
        except Exception as e:
            logger.debug(f"Failed to add reaction: {e}")
            return False
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Remove a reaction from a message."""
        if not self._client:
            return False
        
        try:
            await self._client.reactions_remove(
                channel=channel_id,
                timestamp=message_id,
                name=_slack_emoji_name(emoji),
            )
            return True
        except Exception as e:
            logger.debug(f"Failed to remove reaction: {e}")
            return False
    
    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user information."""
        if not self._client:
            return None
        
        try:
            response = await self._client.users_info(user=user_id)
            user = response["user"]
            return BotUser(
                user_id=user["id"],
                username=user.get("name"),
                display_name=user.get("real_name") or user.get("name"),
                is_bot=user.get("is_bot", False),
            )
        except Exception:
            return None
    
    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel information."""
        if not self._client:
            return None
        
        try:
            response = await self._client.conversations_info(channel=channel_id)
            channel = response["channel"]
            channel_type = "dm" if channel.get("is_im") else "channel"
            return BotChannel(
                channel_id=channel["id"],
                name=channel.get("name"),
                channel_type=channel_type,
            )
        except Exception:
            return None
    
    async def _list_channels_async(self) -> List["ChannelRef"]:
        """Paginate the Slack Web API for every reachable conversation."""
        from .delivery import ChannelRef

        out: List[ChannelRef] = []
        if not self._client:
            return out

        cursor: Optional[str] = None
        for _ in range(_MAX_LIST_CHANNELS_PAGES):
            resp = await self._client.conversations_list(
                cursor=cursor,
                limit=200,
                types="public_channel,private_channel",
                exclude_archived=True,
            )
            for c in resp.get("channels", []) or []:
                cid = c.get("id")
                if not cid:
                    continue
                out.append(
                    ChannelRef(id=cid, name=c.get("name"), type="channel")
                )
            cursor = (resp.get("response_metadata") or {}).get("next_cursor")
            if not cursor:
                break
        return out

    def list_channels(self) -> List["ChannelRef"]:
        """Enumerate reachable Slack channels for the channel directory.

        Consumed synchronously by
        :meth:`ChannelDirectory.refresh_from_adapters`, but the Slack Web client
        is async, so the coroutine is driven to completion here. If an event
        loop is already running in this thread, the work is dispatched to a
        short-lived worker thread to avoid re-entrancy; otherwise it runs on a
        transient loop. Any failure degrades to an empty list, leaving the
        adapter observed-only.
        """
        if not self._client:
            return []

        try:
            import asyncio

            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._list_channels_async())

            # A loop is already running in this thread — run in a worker thread.
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(
                    lambda: asyncio.run(self._list_channels_async())
                )
                return future.result(timeout=_LIST_CHANNELS_TIMEOUT)
        except Exception as e:  # noqa: BLE001 — enumeration is best-effort
            logger.warning("Slack list_channels failed: %s", e)
            return []

    async def probe(self):
        """Test Slack API connectivity without starting the bot."""
        from praisonaiagents.bots import ProbeResult
        started = time.time()
        try:
            import aiohttp
            url = "https://slack.com/api/auth.test"
            headers = {"Authorization": f"Bearer {self._token}"}
            async with aiohttp.ClientSession() as session:
                async with session.post(url, headers=headers, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    data = await resp.json()
                    elapsed = (time.time() - started) * 1000
                    if data.get("ok"):
                        return ProbeResult(
                            ok=True, platform="slack", elapsed_ms=elapsed,
                            bot_username=data.get("user"),
                            details={
                                "team": data.get("team"), "team_id": data.get("team_id"), "user_id": data.get("user_id"),
                                **_scope_details(resp.headers.get("X-OAuth-Scopes")),
                            },
                        )
                    else:
                        return ProbeResult(ok=False, platform="slack", elapsed_ms=elapsed, error=data.get("error", "Unknown error"))
        except Exception as e:
            return ProbeResult(ok=False, platform="slack", elapsed_ms=(time.time() - started) * 1000, error=str(e))

    async def health(self):
        """Get detailed health status of the Slack bot."""
        return await self._default_health()

    def _format_status(self) -> str:
        """Format /status response."""
        return format_status(self._agent, self.platform, self._started_at, self._is_running)
    
    def _format_help(self) -> str:
        """Format /help response."""
        extra = {cmd: "Custom command" for cmd in self._command_handlers}
        return format_help(self._agent, self.platform, extra)
    
    def _slack_note_human_once(self, event: Dict[str, Any]) -> None:
        """Reset the chain once per human message, not once per listener.

        Slack can deliver one human mention to both listeners; a second reset
        could remove a bot chain that started between the two callbacks.
        """
        key = _slack_message_key(event)
        ts = key[1]
        seen = self.__dict__.setdefault("_slack_human_seen", {})
        if ts and key in seen:
            return
        guard = getattr(self, "_bot_loop_guard", None)
        note_human = getattr(guard, "note_human", None) if guard is not None else None
        if note_human is not None:
            note_human(_slack_conversation_id(event))
        if ts:
            seen[key] = None
            if len(seen) > 1024:
                del seen[next(iter(seen))]

    def _slack_claim_turn(self, event: Dict[str, Any]) -> bool:
        """Whether this is the first event for its message.

        With debounce on, the session sees only the id of a burst's last
        message, so it cannot tell that an earlier one was already answered.
        """
        key = _slack_message_key(event)
        seen = self.__dict__.setdefault("_slack_turns_seen", {})
        if key[1] and key in seen:
            return False
        seen[key] = None
        if len(seen) > 1024:
            del seen[next(iter(seen))]
        return True

    def _is_repeated_command(self, event: Dict[str, Any]) -> bool:
        """Whether a command in this Slack message was already answered.

        Slack sends a mention in a channel as a ``message`` and as an
        ``app_mention`` event. The second one must not run the command again.
        """
        key = _slack_message_key(event)
        if not key[1]:
            return False
        seen = self.__dict__.setdefault("_slack_commands_seen", {})
        if key in seen:
            return True
        seen[key] = None
        if len(seen) > 1024:
            del seen[next(iter(seen))]
        return False

    async def _run_text_command(self, text: str, event: Dict[str, Any], say, bot_message) -> bool:
        """Answer a built-in command typed in a message or a mention.

        Returns ``False`` when ``text`` is not one, so that the caller hands it
        to the agent. The caller has already admitted the sender.
        """
        if not text.startswith("/") or not text[1:].strip():
            return False
        command, *rest = text.split(maxsplit=1)
        name, argument = command[1:].lower(), rest[0] if rest else None
        user_id = event.get("user", "unknown")
        # Per-command authorization: privileged commands (e.g. /learn) can be
        # restricted to admins independent of the channel/pairing allow gate,
        # consistent with Telegram and Discord.
        allowed = self._command_policy.can_run(user_id, name)
        if allowed and name not in _TEXT_COMMANDS:
            return False
        if self._is_repeated_command(event):
            return True

        # A gateway picks the agent by route: /undo, /learn and /model must act on
        # the agent of this message, not on the one an earlier message left.
        await self.route_turn(bot_message)
        route = {
            "account": getattr(self.config, "account", "default"),
            "chat_id": str(event.get("channel", "")),
            "thread_id": event.get("thread_ts", "") or "",
        }
        thread_ts = event.get("ts")
        if not allowed:
            reply = f"⛔ You are not permitted to run /{name}"
        elif name == "status":
            reply = self._format_status()
        elif name == "new":
            # Pass the chat route so a /new in a channel/group clears the
            # shared per_chat session (Issue #2376); a no-op for per_user.
            self._session.reset(user_id, **route)
            reply = "Session reset. Starting fresh conversation."
        elif name == "help":
            reply = self._format_help()
        elif name == "stop":
            reply = handle_stop_command(
                self._session, user_id, str(event.get("channel", "")), self._debouncer
            )
        elif name == "model":
            reply = handle_model_command(
                self._session, user_id, argument, self._agent,
                trusted_operator=self._command_policy.is_admin(user_id),
            )
        elif name == "usage":
            reply = handle_usage_command(self._session, user_id, self._agent)
        elif name == "compress":
            reply = handle_compress_command(self._session, user_id, self._agent)
        elif name == "queue":
            reply = handle_queue_command(
                self._session,
                user_id,
                argument,
                chat_id=route["chat_id"],
                thread_id=route["thread_id"],
                account=route["account"],
                message_id=str(event.get("ts", "") or ""),
            )
        elif name == "learn":
            reply = handle_learn_command(self._agent, argument)
        elif name == "undo":
            reply = handle_undo_command(self._agent)
        elif name == "sessions":
            reply = handle_sessions_command(self._session, user_id)
        elif name == "resume":
            reply = handle_resume_command(self._session, user_id, argument)
        elif name == "reasoning":
            reply = handle_reasoning_command(self._session, user_id, self._agent)
        elif name == "tasks":
            reply = handle_tasks_command(user_id, argument)
        else:  # retry
            last_user_msg = get_last_user_message(self._session, user_id, **route)
            if last_user_msg:
                if getattr(self._session, "_draining", False):
                    await say(text=RESTART_NOTICE, thread_ts=thread_ts)
                    return True
                await say(text="🔁 Retrying your last message…", thread_ts=thread_ts)
                try:
                    response = await self._session.chat(
                        self._agent, user_id, last_user_msg,
                        message_id=event.get("ts", ""), replay=True, **route,
                    )
                    send_result = await self.afire_message_sending(route["chat_id"], str(response))
                    if send_result["cancel"]:
                        return True
                    await self._send_response_with_media(
                        route["chat_id"], say, send_result["content"], thread_ts=thread_ts
                    )
                    await self.afire_message_sent(route["chat_id"], send_result["content"])
                except Exception as e:  # noqa: BLE001 - surface a friendly message
                    logger.warning("retry failed: %s", e)
                    await say(text=failure_reply_text(e), thread_ts=thread_ts)
                return True
            else:
                reply = "ℹ️ Nothing to retry — no previous message found."
        await say(text=reply, thread_ts=thread_ts)
        return True

    def _register_slash_command(self, name: str, handler: Callable) -> None:
        """Tell Slack Bolt about a command registered with ``on_command``.

        Slack Bolt fills a listener's arguments by their names and passes
        ``None`` for a name it does not know, so ``name`` and ``handler`` must
        not be arguments of the listener itself.
        """
        @self._app.command(f"/{name}")
        async def handle_command(ack, command, respond):
            await ack()
            if not is_sender_allowed(
                self, command.get("user_id"), command.get("channel_id")
            ):
                await respond("⛔ You are not permitted to use this bot")
                return
            # Per-command authorization for registered slash commands, mirroring
            # the message-event gate so privileged commands can't bypass policy.
            if not self._command_policy.can_run(
                command.get("user_id", ""), name
            ):
                await respond(f"⛔ You are not permitted to run /{name}")
                return
            bot_message = BotMessage(
                message_id=command.get("trigger_id", ""),
                content=command.get("text", ""),
                message_type=MessageType.COMMAND,
                sender=BotUser(
                    user_id=command.get("user_id", ""),
                    username=command.get("user_name", ""),
                ),
                channel=BotChannel(
                    channel_id=command.get("channel_id", ""),
                    name=command.get("channel_name", ""),
                ),
            )
            try:
                if asyncio.iscoroutinefunction(handler):
                    await handler(bot_message)
                else:
                    handler(bot_message)
            except Exception as e:
                logger.error(f"Command handler error: {e}")
                await respond(f"Error: {str(e)}")

    def _slack_bot_turn_allowed(self, event: Dict[str, Any]) -> bool:
        """Admit a bot-authored event, counting each Slack message once.

        Slack can deliver one bot post to both the ``message`` and
        ``app_mention`` listeners. Recounting it would spend two chain hops on
        one turn, so the same message identity is admitted once per adapter.
        """
        key = _slack_message_key(event)
        ts = key[1]
        seen = self.__dict__.setdefault("_slack_loop_seen", {})
        if ts and key in seen:
            # A redelivery of a message already admitted. Allow it again and a
            # retry would bypass a cooldown the chain has since entered.
            return False
        allowed = self._bot_sender_allowed(event)
        if allowed and ts:
            seen[key] = None
            if len(seen) > 1024:
                del seen[next(iter(seen))]
        return allowed

    def _bot_sender_allowed(self, event: Dict[str, Any]) -> bool:
        """Whether a bot-authored Slack event may be dispatched (#5062).

        Slack surfaces the sending app via ``bot_id`` (not ``user``), so the
        loop-guard pair is keyed on that. Our own posts echo back with our
        ``bot_id``; those are always dropped (self-messages) regardless of
        ``allow_bots`` to avoid the agent answering itself. Otherwise returns
        ``False`` (drop) unless the channel opted into bot-authored messages and
        the pair is still within the ``BotLoopGuard`` budget.
        """
        sender_bot_id = _slack_author_bot_id(event) or str(event.get("user") or "")
        self_id = str(getattr(self, "_self_bot_id", "") or "")
        # Never react to ourselves: Slack echoes our own posts back with our
        # authenticated ``bot_id`` (#5062).
        if self_id and sender_bot_id == self_id:
            return False
        sender = BotUser(user_id=sender_bot_id, is_bot=True)
        return self.bot_loop_allows(
            sender,
            self_bot_id=self_id,
            conversation_id=_slack_conversation_id(event),
        )

    def _convert_event_to_message(self, event: Dict[str, Any]) -> BotMessage:
        """Convert Slack event to BotMessage."""
        sender = BotUser(
            user_id=event.get("user", ""),
            username=event.get("user", ""),
        )
        
        channel_type = "dm" if event.get("channel_type") == "im" else "channel"
        channel = BotChannel(
            channel_id=event.get("channel", ""),
            channel_type=channel_type,
        )
        
        text = event.get("text", "")
        msg_type = MessageType.TEXT
        
        return BotMessage(
            message_id=event.get("ts", ""),
            content=text,
            message_type=msg_type,
            sender=sender,
            channel=channel,
            timestamp=float(event.get("ts", "0").split(".")[0]) if event.get("ts") else 0,
            thread_id=event.get("thread_ts"),
        )
    
    # Adapter methods for pairing system
    def _register_interactive_handlers(self):
        """Register handlers for interactive callbacks."""
        registry = self._interactive_registry
        
        # Register handler for command callbacks
        async def handle_command_callback(ctx):
            """Handle command callbacks from buttons."""
            payload = ctx.platform_data.get("decoded_payload", {})
            command = payload.get("command", "")
            
            # Get the Slack body and action objects
            body = ctx.platform_data.get("body")
            action = ctx.platform_data.get("action")
            if not body or not action:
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
                    if self._client and ctx.chat_id:
                        try:
                            await self._client.chat_postEphemeral(
                                channel=ctx.chat_id, user=ctx.user_id, text=denial)
                        except Exception as e:  # noqa: BLE001 — the notice is best-effort
                            logger.debug("Could not send the command notice: %s", e)
                    return "Permission denied"
                handler = self._command_handlers[cmd_name]
                try:
                    # Create a minimal message object for the handler
                    from praisonaiagents.bots import BotMessage, BotUser, BotChannel
                    message = BotMessage(
                        message_id=body.get("message", {}).get("ts", ""),
                        content=f"/{command}",
                        sender=BotUser(user_id=ctx.user_id),
                        channel=BotChannel(channel_id=ctx.chat_id or ""),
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
                    if "message" in body:
                        blocks = body["message"]["blocks"]
                        blocks = [block for block in blocks if block["type"] != "actions"]
                        blocks.append({
                            "type": "section",
                            "text": {
                                "type": "mrkdwn",
                                "text": f"✅ Command executed: /{cmd_name}"
                            }
                        })
                        
                        await self._client.chat_update(
                            channel=body["channel"]["id"],
                            ts=body["message"]["ts"],
                            blocks=blocks,
                            text=body["message"]["text"]
                        )
                    return f"Command {cmd_name} executed"
                except Exception as e:
                    logger.error(f"Command handler error: {e}")
                    return f"Error: {e}"
            
            logger.debug(f"Unknown command from button: {cmd_name}")
            return None
        
        # Register the command handler
        registry.register("command", handle_command_callback)
        
        # Register handler for pairing callbacks using the new system
        async def handle_pairing_callback(ctx):
            """Handle pairing callbacks through the new registry."""
            body = ctx.platform_data.get("body")
            if not body:
                return None
            
            # The pairing handler already exists, we just wrap it
            result = await self._pairing_callback_handler.handle_approval_callback(
                callback_data=ctx.callback_data,
                owner_user_id=ctx.user_id,
                bot_adapter=self
            )
            
            # Update the message with result
            if "message" in body:
                blocks = body["message"]["blocks"]
                blocks = [block for block in blocks if block["type"] != "actions"]
                blocks.append({
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": result.message
                    }
                })
                
                await self._client.chat_update(
                    channel=body["channel"]["id"],
                    ts=body["message"]["ts"],
                    blocks=blocks,
                    text=body["message"]["text"]
                )
            
            return f"Pairing {result.action}"
        
        # Register the pairing handler
        registry.register("pair", handle_pairing_callback)
    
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
            blocks = PairingUIBuilder.create_slack_blocks(
                user_name=user_name,
                code=code,
                channel=channel,
                user_id=user_id
            )
            
            # Send direct message
            response = await self._client.chat_postMessage(
                channel=owner_user_id,
                text=f"{user_name} wants to chat. Approve access?",
                blocks=blocks
            )
            
            return response["ts"]
            
        except Exception as e:
            logger.error(f"Failed to send approval DM: {e}")
            return None
    
    async def reply(self, chat_id: str, text: str) -> None:
        """Reply to a chat/DM with a text message."""
        if not self._client:
            return
        
        try:
            await self._client.chat_postMessage(
                channel=chat_id,
                text=text
            )
        except Exception as e:
            logger.error(f"Failed to send reply: {e}")
