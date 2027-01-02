"""
Telegram Bot implementation for PraisonAI.

Provides a full Telegram bot runtime with webhook/polling support,
command handling, and agent integration.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from praisonaiagents import Agent
    from praisonaiagents.bots.presentation import (
        MessagePresentation,
        PresentationLimits,
    )

from praisonai_bot.bots._protocol_mixin import ChatAdapterMixin, ChatCommandMixin, MessageHookMixin
from praisonaiagents.bots import (
    BotConfig,
    BotMessage,
    BotUser,
    BotChannel,
    MessageType,
    PlatformCapabilities,
)

from .media import split_media_from_output, is_audio_file
from ._failure import failure_reply_text
from ._group_policy import decide_group_admission, record_passive_group_message
from praisonaiagents.bots.admission import MentionFacts
from ._commands import (
    format_status, 
    format_help, 
    handle_stop_command,
    handle_model_command,
    handle_usage_command,
    handle_compress_command,
    handle_recap_command,
    handle_queue_command,
    handle_learn_command,
    handle_undo_command,
    handle_sessions_command,
    handle_resume_command,
    handle_reasoning_command,
    handle_tasks_command,
    get_last_user_message,
    build_command_access_policy,
    get_command_registry,
    build_custom_command_resolver,
)
from . import _automations
from ._session import RESTART_NOTICE, BotSessionManager
from ._debounce import ArrivalOrder, InboundDebouncer, join_burst, should_debounce_inbound
from ._album import (
    AlbumCoalescer,
    resolve_album_window_ms,
    resolve_album_max_items,
)
from ._ack import AckReactor
from ._unknown_user import BotContext, UnknownUserHandler, is_sender_allowed
from ._pairing_ui import PairingUIBuilder, PairingCallbackHandler
from ._streaming import (
    StreamingConfig,
    StreamingMode,
    DraftStreamer,
    build_footer_line,
    append_footer,
)
from ._rate_limit import RateLimiter
from ._outbound_resilience import OutboundResilienceMixin
from ._resilience import deliver_with_retry, BackoffPolicy, TELEGRAM_BACKOFF
from ._dlq import OutboundDLQ
from ._media import sticker_label_part
from ..gateway.unicode_utils import safe_log_message
from ..gateway.pairing import PairingStore

logger = logging.getLogger(__name__)


class TelegramBot(OutboundResilienceMixin, ChatAdapterMixin, ChatCommandMixin, MessageHookMixin):
    """Telegram bot runtime for PraisonAI agents.
    
    Connects an agent to Telegram, handling messages, commands,
    and providing full bot functionality.
    
    Example:
        from praisonai_bot.bots import TelegramBot
        from praisonaiagents import Agent
        
        agent = Agent(name="assistant")
        bot = TelegramBot(token="YOUR_BOT_TOKEN", agent=agent)
        
        @bot.on_command("help")
        async def help_command(message):
            await bot.send_message(message.channel.channel_id, "Help text...")
        
        await bot.start()
    
    Requires: pip install python-telegram-bot
    """

    #: Telegram manages its own inbound reconnect loop internally
    #: (ConnectionMonitor-based polling in ``start``), so the single-``Bot``
    #: supervision wrapper opts out here to avoid double reconnect layers.
    supervised_inbound: bool = False

    _outbound_platform = "telegram"

    def __init__(
        self,
        token: str,
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        **kwargs,
    ):
        """Initialize the Telegram bot.
        
        Args:
            token: Telegram bot token from @BotFather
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
        
        # Initialize command access policy
        self._init_command_access_policy()
        
        # Initialize streaming config based on BotConfig
        if self.config.streaming:
            self._streaming_config = StreamingConfig(
                mode=StreamingMode.DRAFT,
                min_interval=self.config.stream_edit_interval_ms / 1000.0,  # Convert ms to seconds
                min_delta=50,  # Reasonable default for character delta
            )
        else:
            self._streaming_config = None
        self._rate_limiter = RateLimiter.for_platform("telegram")
        
        self._is_running = False
        self._bot_user: Optional[BotUser] = None
        self._application = None
        # id(update) -> message: accepted, and its turn has not ended.
        self._unanswered: Dict[int, Any] = {}
        
        self._message_handlers: List[Callable] = []
        self._command_handlers: Dict[str, Callable] = {}
        self._started_at: Optional[float] = None
        
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session: BotSessionManager = build_session_manager(
            self.config,
            platform="telegram",
        )
        self._debouncer: InboundDebouncer = InboundDebouncer(
            debounce_ms=self.config.debounce_ms,
        )
        # Coalesce inbound media albums (Issue #3298): a burst of updates
        # sharing one ``media_group_id`` is merged into a single multimodal
        # turn. Disabled by default (window 0) so behaviour is unchanged
        # unless the operator opts in via config metadata.
        self._album: AlbumCoalescer = AlbumCoalescer(
            window_ms=resolve_album_window_ms(self.config),
            max_items=resolve_album_max_items(self.config),
            on_orphan=self._remove_inbound_media,
        )
        self._ack: AckReactor = AckReactor(
            ack_emoji=self.config.ack_emoji,
            done_emoji=self.config.done_emoji,
            scope=getattr(self.config, "ack_scope", "group-mentions"),
        )
        
        # Pairing system
        self._pairing_store = PairingStore()
        self._pairing_callback_handler = PairingCallbackHandler(self._pairing_store)

        # Durable tool-approval-over-chat backend (wired via
        # register_approval_backend); None until a PresentationApprovalBackend
        # is attached so /approve taps resolve against the durable store.
        self._approval_backend = None
        
        # Create adapter-specific registry and register handlers.
        # A single callback-payload store is shared between the render side
        # (render_presentation) and the inbound registry so a reply/select
        # value too long for Telegram's 64-byte inline-callback cap is persisted
        # under a short ``@<ref>`` on send and resolved back to the exact value
        # on click, instead of being replaced by an unrecoverable hash. The
        # store is durable (SQLite) so rendered buttons keep working after a
        # restart or dormancy/wake; it falls back to in-memory if unavailable.
        from praisonaiagents.bots import create_registry
        from ._callback_store import build_callback_store
        # Telegram puts the stable bot account ID before the token separator.
        account_id = token.partition(":")[0]
        self._callback_store = build_callback_store("telegram", account_id=account_id)
        self._delivery_sources = build_callback_store(
            "telegram", account_id=account_id, filename="delivery_sources.sqlite",
        )
        # Who was asked by each card with reply buttons, so only they can answer.
        self._question_cards = build_callback_store(
            "telegram", account_id=account_id, filename="question_cards.sqlite",
        )
        self._tapped_answers: set[int] = set()  # update ids queued by a tap
        self._interactive_registry = create_registry(store=self._callback_store)
        self._register_interactive_handlers()
        # Telegram can omit the body of a replied-to message.
        self._sent_messages: Dict[tuple[str, str], str] = {}
        self._bot_context: Optional[BotContext] = None
        
        # Audio capabilities (set by BotCapabilities)
        self._stt_enabled: bool = False
        self._auto_tts: bool = False
        
        # Resilience
        self._monitor = None  # Lazy: ConnectionMonitor
        self._stop_event: Optional[asyncio.Event] = None
        
        # Outbound resilience configuration. The store opens on first use, see
        # _ensure_outbound_resilience; ``enabled: false`` leaves it closed.
        outbound_resilience = getattr(self.config, 'outbound_resilience', None)
        enabled = not outbound_resilience or getattr(outbound_resilience, 'enabled', True)
        self._outbound_dlq: Optional[OutboundDLQ] = None
        self._outbound_resilience_ready = not enabled
        if outbound_resilience and enabled:
            # Use configured values
            self._outbound_backoff: BackoffPolicy = BackoffPolicy(
                initial_ms=getattr(outbound_resilience, 'initial_ms', 1000),
                max_ms=getattr(outbound_resilience, 'max_ms', 10000),
                factor=getattr(outbound_resilience, 'factor', 1.5),
                max_attempts=getattr(outbound_resilience, 'max_attempts', 3),
                jitter=getattr(outbound_resilience, 'jitter', 0.25)
            )
        else:
            # Default resilience settings
            self._outbound_backoff = BackoffPolicy(initial_ms=1000, max_ms=10000, factor=1.5, max_attempts=3)

    def _ensure_outbound_resilience(self) -> None:
        """Open the outbound store once, keeping the retry settings of ``__init__``."""
        if getattr(self, "_outbound_resilience_ready", True) or self._outbound_dlq is not None:
            return
        backoff = self._outbound_backoff
        super()._ensure_outbound_resilience()
        self._outbound_backoff = backoff

    def _outbound_account(self) -> str:
        return self._token.partition(":")[0]  # the id of the bot, without the secret

    def _default_outbound_dlq_path(self) -> Optional[str]:
        """The default store of this bot account, beside its callback store.

        One store for all Telegram bots would let one bot send another's reply.
        """
        path = super()._default_outbound_dlq_path()
        if path is None:
            return None
        return os.path.join(
            os.path.dirname(path),
            hashlib.sha256(self._outbound_account().encode("utf-8")).hexdigest(),
            os.path.basename(path),
        )

    def configure_streaming(self, config: StreamingConfig) -> None:
        """Configure streaming reply mode.
        
        Args:
            config: Streaming configuration. Set mode=StreamingMode.OFF to disable.
        """
        self._streaming_config = config
        logger.debug("TelegramBot: streaming configured, mode=%s", config.mode)

    def _footer_line(self, turn_started_at: Optional[float]) -> str:
        """Build the opt-in runtime footer line for a final reply.

        Returns ``""`` (no footer) unless ``config.footer`` is enabled. The line
        is privacy-safe: it surfaces only the configured model name and turn
        latency, omitting any field that is unavailable. Best-effort — a build
        error never blocks the reply.

        The line is appended to the *text* of the final reply only (never to
        interim streamed frames, and never to the text handed to voice/TTS or
        media synthesis), so voice notes don't narrate the footer.
        """
        if not getattr(self.config, "footer", False):
            return ""
        try:
            model = None
            agent = self._agent
            if agent is not None:
                llm = getattr(agent, "llm", None)
                model = llm if isinstance(llm, str) else None
            latency = None
            if turn_started_at is not None:
                latency = max(0.0, time.monotonic() - turn_started_at)
            return build_footer_line(model=model, latency_s=latency)
        except Exception as e:  # pragma: no cover — never block a reply on footer
            logger.debug("footer build skipped: %s", e)
            return ""
    
    def enable_stt(self, enabled: bool = True) -> None:
        """Enable STT for voice message transcription."""
        self._stt_enabled = enabled
    
    def enable_auto_tts(self, enabled: bool = True) -> None:
        """Enable auto-TTS for responses."""
        self._auto_tts = enabled
    
    def _init_command_access_policy(self):
        """Initialize command access policy from config.

        Uses the shared :func:`build_command_access_policy` builder so every
        adapter (Telegram, Slack, Discord) parses ``admin_users`` /
        ``user_allowed_commands`` identically and can't silently diverge.
        """
        self._command_policy = build_command_access_policy(self.config, "telegram")

        # Get the global command registry
        self._command_registry = get_command_registry()

        # File-based custom slash commands bridged into chat (Issue #3729).
        # Consumed by the shared ChatCommandMixin for /help + dispatch; safe
        # defaults (shell off, project-scope only) unless the ``commands``
        # config block opts in.
        self._custom_command_resolver = build_custom_command_resolver(self.config)
    
    def _register_interactive_handlers(self):
        """Register handlers for interactive callbacks."""
        registry = self._interactive_registry
        
        # Register handler for command callbacks
        async def handle_command_callback(ctx):
            """Handle command callbacks from buttons."""
            payload = ctx.platform_data.get("decoded_payload", {})
            command = payload.get("command", "")
            
            # Get the Telegram query object
            query = ctx.platform_data.get("query")
            if not query:
                return None
            
            # Parse the command (remove leading slash if present)
            if command.startswith("/"):
                command = command[1:]
            
            # Split command and args
            parts = command.split(maxsplit=1)
            cmd_name = parts[0] if parts else ""
            cmd_args = parts[1] if len(parts) > 1 else ""

            # Durable tool-approval-over-chat: a `cmd:/approve <id> <decision>`
            # button tap resolves against the durable, actor-authorised backend
            # (see register_approval_backend). Actor authorisation is enforced by
            # the backend's allowed_actors set, not the generic command policy.
            if cmd_name == "approve" and self._approval_backend is not None:
                handled = await self._handle_approve_callback(ctx, cmd_args, query)
                return handled
            
            # Check permissions
            if not self._command_policy.can_run(ctx.user_id, cmd_name):
                await query.edit_message_text(
                    text=f"{query.message.text}\n\n⛔ You are not permitted to run /{cmd_name}"
                )
                return "Permission denied"
            
            # Check if command exists in handlers
            if cmd_name in self._command_handlers:
                handler = self._command_handlers[cmd_name]
                try:
                    # Create a minimal message object for the handler
                    from praisonaiagents.bots import BotMessage, BotUser, BotChannel
                    message = BotMessage(
                        message_id=ctx.message_id or "",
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
                    await query.edit_message_text(
                        text=f"{query.message.text}\n\n✅ Command executed: /{cmd_name}"
                    )
                    return f"Command {cmd_name} executed"
                except Exception as e:
                    logger.error(f"Command handler error: {e}")
                    await query.edit_message_text(
                        text=f"{query.message.text}\n\n❌ Error executing command"
                    )
                    return f"Error: {e}"
            
            logger.debug(f"Unknown command from button: {cmd_name}")
            return None
        
        # Register the command handler
        registry.register("command", handle_command_callback)
        
        # Register handler for pairing callbacks using the new system
        async def handle_pairing_callback(ctx):
            """Handle pairing callbacks through the new registry."""
            # The pairing handler already exists, we just wrap it
            result = await self._pairing_callback_handler.handle_approval_callback(
                callback_data=ctx.callback_data,
                owner_user_id=ctx.user_id,
                bot_adapter=self
            )
            
            # Update the message with result
            query = ctx.platform_data.get("query")
            if query and query.message:
                await query.edit_message_text(
                    text=f"{query.message.text}\n\n{result.message}"
                )
            
            return f"Pairing {result.action}"
        
        # Register the pairing handler
        registry.register("pair", handle_pairing_callback)

        # Register handler for automation-suggestion Accept/Dismiss taps.
        # Callback shape: ``sug:accept:<id>`` / ``sug:dismiss:<id>`` — the
        # registry strips the ``sug`` namespace and hands us ``accept:<id>``.
        async def handle_suggestion_callback(ctx):
            """Resolve a suggestion Accept/Dismiss inline-button tap."""
            payload = ctx.platform_data.get("decoded_payload", {})
            value = payload.get("value", "")
            action, sug_id = _automations.parse_callback(value)
            query = ctx.platform_data.get("query")
            if action is None or not sug_id:
                return None

            if not self._command_policy.can_run(ctx.user_id, "automations"):
                if query:
                    await query.edit_message_text(
                        text=f"{query.message.text}\n\n⛔ You are not permitted to manage automations"
                    )
                return "Permission denied"

            if action == "accept":
                result = _automations.accept_suggestion(sug_id)
            else:
                result = _automations.dismiss_suggestion(sug_id)

            if query and query.message:
                await query.edit_message_text(text=f"{query.message.text}\n\n{result}")
            return f"Suggestion {action}"

        registry.register("sug", handle_suggestion_callback)

        from praisonaiagents.bots import make_reply_handler
        registry.register("reply", make_reply_handler(self._answer_question))

    async def _send_question_card(self, update: Any, presentation: Any) -> None:
        """Send the buttons of a turn and remember whose turn it was."""
        asking = update.message
        thread = getattr(asking, "message_thread_id", None)
        topic = bool(thread and getattr(asking, "is_topic_message", False))
        sent = await self.render_presentation(
            str(asking.chat_id), presentation,
            **({"thread_id": str(thread)} if topic else {}),
        )
        if sent and asking.from_user:
            await asyncio.to_thread(
                self._question_cards.put,
                f"{asking.chat_id}:{sent}",
                json.dumps([str(asking.from_user.id), thread, topic]),
                expires_at=time.time() + 24 * 3600,
            )

    async def _answer_question(self, value: str, ctx: Any) -> str:
        """Queue a tapped reply as the next message of the user who was asked."""
        key = f"{ctx.chat_id}:{ctx.message_id}"
        raw = await asyncio.to_thread(self._question_cards.get, key)
        user_id, thread, topic = json.loads(raw) if raw else (None, None, False)
        if user_id != ctx.user_id:
            logger.debug("Reply tap ignored: this card did not ask this user")
            return "ignored"
        # One answer for each card.
        await asyncio.to_thread(self._question_cards.put, key, raw, expires_at=0)

        from telegram import Message, Update

        query = ctx.platform_data["query"]
        card = query.message
        message = Message(
            message_id=card.message_id,
            date=datetime.now(timezone.utc),
            chat=card.chat,
            from_user=query.from_user,
            # A tapped choice is an answer, also when it looks like a command.
            text=f" {value}" if value.startswith("/") else value,
            # The agent sees which question this answers.
            reply_to_message=card if isinstance(card, Message) else None,
            message_thread_id=thread,
            is_topic_message=topic,
        )
        message.set_bot(self._application.bot)
        update_id = ctx.platform_data["update"].update_id
        self._tapped_answers.add(update_id)
        # Queued like a typed message: same checks, route, turn order and answer.
        await self._application.update_queue.put(Update(update_id, message=message))
        try:
            await query.edit_message_text(text=f"{card.text}\n\n✅ {value}")
        except Exception as e:  # noqa: BLE001 — the answer is already queued
            logger.debug("Could not close the question card: %s", e)
        return "answered"

    async def _handle_approve_callback(self, ctx, cmd_args: str, query) -> Optional[str]:
        """Resolve a `/approve <approval_id> <decision>` button tap.

        Routes the tap into the durable, actor-authorised
        :class:`PresentationApprovalBackend` so the decision binds to a specific
        ``approval_id`` (not a message id), is single-use, actor-authorised, and
        survives a restart. Returns a non-empty string when handled so the
        interactive registry treats it as resolved.
        """
        approve_parts = cmd_args.split()
        if len(approve_parts) < 2:
            logger.warning("Malformed /approve callback args: %r", cmd_args)
            return None

        approval_id, decision = approve_parts[0], approve_parts[1]
        # Fail closed on an unexpected decision rather than letting the backend
        # silently treat it as a deny: the durable store maps only
        # allow/deny/always, so anything else is a malformed payload.
        if decision not in ("allow", "deny", "always"):
            logger.warning(
                "Unknown approval decision %r in /approve callback", decision
            )
            return None
        try:
            handled = await self._approval_backend.handle_callback(
                approval_id, decision, actor=ctx.user_id
            )
        except Exception as e:  # noqa: BLE001 — never crash the callback loop
            logger.error("Approval callback error: %s", e)
            handled = False

        username = getattr(getattr(query, "from_user", None), "username", None)
        who = f"@{username}" if username else f"user {ctx.user_id}"
        verdict = "✅ Approved" if decision in ("allow", "always") else "❌ Denied"
        note = f"{verdict} by {who}" if handled else (
            "⚠️ Approval could not be processed "
            "(expired, already resolved, or not authorised)."
        )
        state = "stale"
        try:
            if not handled and hasattr(self._approval_backend, "card_state"):
                state = self._approval_backend.card_state(approval_id, ctx.user_id)
            if state == "settled":
                # Keep the outcome on the card, only make sure no button is left.
                await query.edit_message_reply_markup(reply_markup=None)
            elif state != "open":  # someone else can still answer an open one
                body = query.message.text
                # Telegram counts UTF-16 units. A full card has no room for the note.
                if len(f"{body}\n\n{note}".encode("utf-16-le")) > 2 * 4096:
                    body = f"{body[:len(body) // 2]}…"
                # Plain text, as the card was sent: markup in an argument could
                # make Telegram refuse the edit and leave the buttons.
                await query.edit_message_text(text=f"{body}\n\n{note}")
        except Exception as e:  # noqa: BLE001 — message edit is best-effort
            # A settled card usually has no buttons left, which Telegram refuses.
            level = logging.DEBUG if state == "settled" else logging.WARNING
            logger.log(level, "Failed to update approval message: %s", e)
            if handled:
                try:
                    await self.send_message(ctx.chat_id, note)
                except Exception as e2:  # noqa: BLE001 — the decision stands without it
                    logger.warning("Failed to send approval outcome: %s", e2)

        return f"Approval {approval_id} {'resolved' if handled else 'unresolved'}"

    async def _handle_callback_query(self, update: Any, context: Any) -> None:
        """Dispatch an inline-button tap (interactive registry, then ``pair:``).

        Shared by standalone :meth:`start` and the gateway's polling path so
        both modes resolve pairing and tool-approval taps (Issue #6032).
        """
        query = update.callback_query
        if not query or not query.data:
            return

        # Answer the callback query to stop loading spinner
        await query.answer()
        chat_id = str(query.message.chat_id) if query.message else ""
        if not is_sender_allowed(
            self, query.from_user.id, chat_id, getattr(query.from_user, "username", None)
        ):
            logger.debug("Callback dropped: sender not allowed")
            return

        # Create interactive context
        from praisonaiagents.bots import InteractiveContext
        ctx = InteractiveContext(
            callback_data=query.data,
            user_id=str(query.from_user.id),
            message_id=str(query.message.message_id) if query.message else None,
            chat_id=str(query.message.chat_id) if query.message else None,
            bot_adapter=self,
            platform_data={
                "update": update,
                "context": context,
                "query": query
            }
        )

        # Try to dispatch through the interactive registry
        handled = await self._interactive_registry.dispatch(ctx)

        if not handled:
            # Fallback: handle legacy pairing callbacks
            if query.data.startswith("pair:"):
                result = await self._pairing_callback_handler.handle_approval_callback(
                    callback_data=query.data,
                    owner_user_id=str(query.from_user.id),
                    bot_adapter=self
                )

                # Update the message with result
                await query.edit_message_text(
                    text=f"{query.message.text}\n\n{result.message}"
                )
            else:
                logger.debug(f"Unhandled callback: {query.data}")

    async def _edit_approval_card(self, target: str, message_id: str, text: str) -> None:
        """Replace an approval card by *text*. An edit without markup drops its buttons."""
        await deliver_with_retry(
            lambda: self.edit_message(target, message_id, text),
            policy=self._outbound_backoff,
            platform="telegram",
        )

    def register_approval_backend(self, backend, target: Optional[str] = None) -> None:
        """Wire a durable :class:`PresentationApprovalBackend` to this channel.

        Connects the otherwise-orphaned durable approval stack to the live
        callback path:

        * gives the backend a ``channel_send_func`` (:meth:`render_presentation`)
          and default ``target`` so it can render Allow/Deny buttons onto the
          chat, and a ``channel_edit_func`` to close cards nobody answered; and
        * enables the ``/approve`` interactive route so inbound taps resolve
          against the backend's SQLite-persisted, actor-authorised store.

        Call :meth:`start` (or :meth:`rehydrate_approvals`) afterwards to restore
        any approvals left pending across a restart.

        Args:
            backend: A ``PresentationApprovalBackend`` instance.
            target: Default chat/channel id used to render approval buttons when
                the request does not carry its own ``target``.
        """
        # Keep the sender and target coupled so the backend never renders
        # through one transport while addressing another. Only claim a backend
        # that has no sender yet (a bare durable backend); if it already carries
        # its own channel_send_func it belongs to a different transport and we
        # leave both attributes untouched rather than redirecting only _target.
        if getattr(backend, "_channel_send_func", None) is None:
            try:
                backend._channel_send_func = self.render_presentation
                if target is not None:
                    backend._target = str(target)
                backend._channel_edit_func = self._edit_approval_card
            except Exception:  # noqa: BLE001
                pass
        elif target is not None:
            # Backend already has its own sender: only override the default
            # target when it has none, so we never split the transport.
            try:
                if getattr(backend, "_target", None) is None:
                    backend._target = str(target)
            except Exception:  # noqa: BLE001
                pass
        self._approval_backend = backend
        if bind_loop := getattr(backend, "bind_loop", None):
            bind_loop()  # A turn in a worker thread asks through this loop.

    async def rehydrate_approvals(self) -> int:
        """Restore approvals left pending across a restart, if a backend is wired.

        Returns the number of pending approvals re-hydrated (``0`` when no
        durable backend is registered or none were outstanding).
        """
        if self._approval_backend is None:
            return 0
        try:
            return await self._approval_backend.rehydrate()
        except Exception as e:  # noqa: BLE001
            logger.warning("Failed to rehydrate pending approvals: %s", e)
            return 0

    def _autowire_agent_approval_backend(self) -> None:
        """Auto-register a durable approval backend found on the agent.

        A ``PresentationApprovalBackend`` selected via ``--approval presentation``
        is attached to the agent (``Agent(approval=...)``), not the channel, so
        without this it would never receive a channel sender or inbound tap.
        Detect it here (duck-typed on ``handle_callback`` + ``rehydrate``) and
        wire it to this channel so the durable path becomes reachable.
        """
        if self._approval_backend is not None:
            return
        agent = getattr(self, "_agent", None)
        if agent is None:
            return
        backend = getattr(agent, "_approval_backend", None)
        if backend is None:
            return
        if not (
            hasattr(backend, "handle_callback") and hasattr(backend, "rehydrate")
        ):
            return
        target = getattr(backend, "_target", None) or getattr(
            self.config, "target", None
        )
        try:
            self.register_approval_backend(backend, target=target)
            logger.debug("Auto-wired durable approval backend to Telegram channel")
        except Exception as e:  # noqa: BLE001 — best-effort auto-wiring
            logger.debug("Failed to auto-wire approval backend: %s", e)
    
    @property
    def platform(self) -> str:
        return "telegram"
    
    @property
    def capabilities(self) -> Dict[str, Any]:
        """Return capabilities for existing channel consumers."""
        reactions = getattr(self.platform_capabilities, "supports_reactions", None)
        return {
            "live_edit": True,
            "reactions": True if reactions is None else reactions,
            "typing": True,
            "text_limit": 4096,
            "edit_rate_limit": 1.0,
            "reaction_rate_limit": 0.5,
        }
    
    @property
    def platform_capabilities(self) -> PlatformCapabilities:
        """Return Telegram platform capabilities."""
        return self.default_capabilities()
    
    @classmethod
    def default_capabilities(cls) -> PlatformCapabilities:
        """Default Telegram platform capabilities."""
        from ._chunk import build_platform_capabilities

        return build_platform_capabilities(
            max_message_length=4096,
            length_unit="utf16",  # Telegram uses UTF-16 for length calculation
            supports_edit=True,  # Telegram supports message editing
            supports_delete=True,  # Telegram supports deleting bot messages
            supports_typing=True,
            markdown_dialect="telegram_markdown_v2",
            needs_rate_limit=True,
            edit_interval_ms=1000,  # Telegram rate limits edits
            max_files_per_message=1,
            max_file_size_mb=50,  # Telegram supports up to 50MB for bots
            supported_file_types=["image/*", "audio/*", "video/*", "application/*"],
            supports_media=True,
            max_split_messages=8,
        )
    
    def _webhook_secret(self) -> str:
        """Webhook secret_token: config metadata, then env, else a fresh one."""
        secret = (self.config.metadata or {}).get("webhook_secret") or os.environ.get(
            "TELEGRAM_WEBHOOK_SECRET"
        )
        if not secret:
            import secrets

            secret = secrets.token_urlsafe(32)
            logger.info(
                "Telegram webhook: generated a secret_token for this run "
                "(set TELEGRAM_WEBHOOK_SECRET to pin one)"
            )
        return secret

    async def start(self) -> None:
        """Start the Telegram bot."""
        if self._is_running:
            logger.warning("Bot already running")
            return
        
        try:
            from telegram import Update
            from telegram.ext import Application, ContextTypes
        except ImportError:
            raise ImportError(
                "TelegramBot requires python-telegram-bot. "
                "Install with: pip install python-telegram-bot"
            )
        
        self._application = Application.builder().token(self._token).build()
        self._started_at = time.time()
        
        # Initialize bot context for pairing system
        self._bot_context = BotContext(
            config=self.config,
            pairing_store=self._pairing_store,
            adapter=self
        )
        
        bot_info = await self._application.bot.get_me()
        self._bot_user = BotUser(
            user_id=str(bot_info.id),
            username=bot_info.username,
            display_name=bot_info.first_name,
            is_bot=True,
        )
        
        # PTB waits for a blocking handler before it reads the next update, so a
        # turn runs with ``block=False``: /stop, /status and approval taps are
        # answered while it works. Turns, and commands that change the
        # conversation, still run one at a time in the order they arrived.
        # Every command runs so: a shutdown then knows each message that waits.
        order = ArrivalOrder()
        bursts = 0  # a command or a file ends the burst a text may join

        def in_turn_order(handler):
            async def _run(update: Update, context: ContextTypes.DEFAULT_TYPE):
                nonlocal bursts
                bursts += 1
                with order.join() as place:
                    self._track_unanswered(update)
                    try:
                        await place.reached()
                        await handler(update, context)
                    finally:
                        self._unanswered.pop(id(update), None)
            return _run

        async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
            nonlocal bursts
            inbound = getattr(update, "message", None)
            if not should_debounce_inbound(getattr(inbound, "text", None) or ""):
                bursts += 1
            with order.join() as place:
                try:
                    await _handle_message(update, place, bursts)
                finally:
                    self._unanswered.pop(id(update), None)

        async def _handle_message(update: Update, place, burst: int):
            # Use shared security pipeline for consistent enforcement
            passive: List[BotMessage] = []
            message = await process_inbound_telegram_message(
                update, self, on_passive=passive.append
            )
            if not message:
                # Dropped by security checks (incl. #5062 bot-loop guard)
                if passive:
                    # A running turn rewrites the history this is added to.
                    await place.reached()
                    _record_passive_group_message(self, passive[0])
                return

            def supersede():
                # This message waits for earlier turns before it reaches ``chat()``.
                if self._agent and not message.is_command:
                    self._session.supersede_run(
                        message.sender.user_id if message.sender else "unknown",
                        str(update.message.chat_id or ""),
                        str(update.message.message_id), message.content,
                    )

            grouped = None
            if self._message_handlers:
                # Handlers and turn stay one step, as before. A burst is one
                # turn, so its last message runs the handlers of all of them.
                grouped = [message]
                if (
                    self._agent
                    and not message.is_command
                    and should_debounce_inbound(
                        message.content, has_media=not update.message.text
                    )
                ):
                    sender_id = message.sender.user_id if message.sender else "unknown"
                    batch = await join_burst(
                        self._debouncer, self._session,
                        (sender_id, update.message.chat_id, message.thread_id, burst),
                        message.content, item=message,
                        user_id=sender_id, chat_id=str(update.message.chat_id or ""),
                        message_id=str(update.message.message_id),
                        account=getattr(self.config, "account", "default"),
                    )
                    if batch is None:
                        return
                    grouped = list(batch.items)
                supersede()
                await place.reached()
            for handled in grouped or ():
                for handler in self._message_handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(handled)
                        else:
                            handler(handled)
                    except Exception as e:
                        logger.error(f"Message handler error: {e}")
            
            if self._agent and not message.is_command:
                self._unanswered[id(update)] = update.message
                # Ack reaction (scope-gated: quiet on ambient group chatter)
                ack_ctx = None
                if self._ack.enabled and self._ack.should_ack_message(message):
                    async def _tg_react(emoji, **kw):
                        try:
                            from telegram import ReactionTypeEmoji
                            await self._application.bot.set_message_reaction(
                                chat_id=update.message.chat_id,
                                message_id=update.message.message_id,
                                reaction=[ReactionTypeEmoji(emoji=emoji)],
                            )
                        except Exception:
                            pass  # Reactions may not be supported in all chats
                    async def _tg_unreact(emoji, **kw):
                        try:
                            await self._application.bot.set_message_reaction(
                                chat_id=update.message.chat_id,
                                message_id=update.message.message_id,
                                reaction=[],
                            )
                        except Exception:
                            pass
                    ack_ctx = await self._ack.ack(react_fn=_tg_react)
                
                user_id = str(update.message.from_user.id) if update.message.from_user else "unknown"
                user_name = (
                    update.message.from_user.username or update.message.from_user.first_name or ""
                ) if update.message.from_user else ""
                # Download/validate any inbound photo or document so the agent's
                # vision capability can act on it (Issue #2350).
                attachments = await self._cache_inbound_telegram_media(update)

                # Coalesce media albums (Issue #3298): several photos/files sent
                # together arrive as N updates sharing one ``media_group_id``.
                # Buffer their parts and merge into one multimodal turn so the
                # agent reasons over the whole set. Sibling updates return None
                # here (their media folds into the owning update's turn).
                media_group_id = getattr(update.message, "media_group_id", None)
                if media_group_id:
                    merged = await self._album.collect(
                        str(media_group_id), attachments, message.content
                    )
                    if merged is None:
                        # This update's media was buffered into a sibling's
                        # turn; nothing more to do (and nothing to clean up —
                        # the owning turn owns those temp files).
                        return
                    attachments = merged.attachments
                    if merged.caption:
                        message.content = merged.caption

                try:
                    # Mark the turn start so the opt-in runtime footer can report
                    # latency ("inbound received -> reply delivered"). Cheap and
                    # unused unless config.footer is enabled.
                    turn_started_at = time.monotonic()
                    # Media eligibility comes from the native update, not the
                    # cached paths: a native voice/audio message is transcribed
                    # upstream and caches nothing, and caching may be disabled
                    # or fail — the message must still bypass the window.
                    _native_media = bool(
                        getattr(update.message, "photo", None)
                        or getattr(update.message, "video", None)
                        or getattr(update.message, "document", None)
                        or getattr(update.message, "voice", None)
                        or getattr(update.message, "audio", None)
                        or getattr(update.message, "sticker", None)
                    )
                    # Render any resolved reply/quote context (Issue #5223) as a
                    # compact quoted block above the text, before a burst is
                    # merged, so each message keeps its referent.
                    message_text = "\n".join(
                        m.prompt_text for m in grouped or (message,)
                    )
                    chat_id = update.message.chat_id
                    if grouped is None and chat_id is not None and should_debounce_inbound(
                        message.content,
                        has_media=bool(attachments) or _native_media,
                    ):
                        key = (user_id, chat_id, message.thread_id, burst)
                        batch = await join_burst(
                            self._debouncer, self._session, key, message_text,
                            user_id=user_id, chat_id=str(chat_id),
                            message_id=str(update.message.message_id),
                            account=getattr(self.config, "account", "default"),
                        )
                        if batch is None:
                            # Superseded by a later message in the same burst:
                            # that caller's single turn already carries this
                            # text. Clear this message's processing indicator
                            # (it never gets its own completion); the finally
                            # below still cleans this update's cached media.
                            if ack_ctx:
                                await self._ack.clear(
                                    ack_ctx, unreact_fn=_tg_unreact
                                )
                            return
                        message_text = batch.final
                    # Control/empty/media-bearing message: never held in the
                    # debounce window, dispatch as its own turn.

                    supersede()
                    await place.reached()

                    # Check if streaming is enabled and configured
                    streaming_enabled = (
                        self._streaming_config and 
                        self._streaming_config.mode != StreamingMode.OFF
                    )
                    topic_thread_id = (
                        int(message.thread_id)
                        if message.thread_id and getattr(update.message, "is_topic_message", False)
                        else None
                    )
                    
                    if streaming_enabled:
                        topic_sender = (
                            partial(self.send_message, thread_id=message.thread_id)
                            if topic_thread_id is not None
                            else None
                        )
                        streamer = DraftStreamer(
                            adapter=self,
                            channel_id=str(update.message.chat_id),
                            config=self._streaming_config,
                            rate_limiter=self._rate_limiter,
                            platform="telegram",
                            send_message=topic_sender,
                            thread_id=message.thread_id if topic_sender else "",
                        )
                        
                        # Start streaming (send placeholder unless deferred)
                        await streamer.start()
                        
                        try:
                            # Get response with streaming callback - include message_id and account for durability
                            response = await self._session.chat(
                                self._agent, user_id, message_text,
                                chat_id=str(update.message.chat_id) if update.message.chat_id else "",
                                thread_id=getattr(message, "thread_id", None) or "",
                                user_name=user_name,
                                message_id=str(update.message.message_id),
                                account=getattr(self.config, "account", "default"),
                                stream_callback=streamer.on_event,
                                attachments=attachments or None,
                            )

                            # Consume the agent-attached portable presentation
                            # now (the session-contract clearing step for this
                            # turn) so a later cancel/return doesn't leave stale
                            # buttons for the next turn. Rendered after the text.
                            presentation = self._session.pop_last_presentation(user_id)

                            # Apply message hooks to final response (same as non-streaming path)
                            send_result = await self.afire_message_sending(
                                str(update.message.chat_id), str(response),
                                reply_to=str(update.message.message_id),
                            )
                            if send_result["cancel"]:
                                # Cancel: delete the live draft (best-effort)
                                await streamer.abort()
                                return
                            
                            # Handle media content before finalizing (extract MEDIA: markers)
                            from .media import split_media_from_output
                            parsed = split_media_from_output(send_result["content"])
                            text_content = parsed["text"]
                            media_urls = parsed.get("media_urls", [])
                            
                            # Finalize with text content (after hook processing and media extraction).
                            # Append the opt-in runtime footer to the FINAL reply only
                            # (never to interim streamed frames, and never to the
                            # voice-synthesis text below — matching the non-streaming path).
                            final_text = text_content if text_content else send_result["content"]
                            final_text = append_footer(
                                final_text, self._footer_line(turn_started_at)
                            )
                            await streamer.finalize(final_text)

                            # Issue #3623: the streamed reply is delivered as text
                            # by the streamer, so the outbound voice-reply policy
                            # must be applied here too (the non-streaming path does
                            # this inside _send_response_with_media). Otherwise
                            # ``voice.mode: always``/``match_inbound`` would be a
                            # no-op whenever streaming is enabled. Best-effort.
                            await self._maybe_send_voice_reply(
                                update.message.chat_id,
                                text_content if text_content else send_result["content"],
                                inbound_was_voice=bool(
                                    update.message.voice or update.message.audio
                                ),
                                **({"message_thread_id": topic_thread_id} if topic_thread_id is not None else {}),
                            )
                            
                            # Send media files separately (same as non-streaming path)
                            if media_urls:
                                for media_path in media_urls:
                                    if os.path.exists(media_path):
                                        try:
                                            from .media import is_audio_file
                                            if is_audio_file(media_path):
                                                with open(media_path, "rb") as f:
                                                    media_kwargs = {"chat_id": update.message.chat_id}
                                                    if topic_thread_id is not None:
                                                        media_kwargs["message_thread_id"] = topic_thread_id
                                                    if parsed.get("audio_as_voice", False):
                                                        await self._application.bot.send_voice(
                                                            voice=f, **media_kwargs
                                                        )
                                                    else:
                                                        await self._application.bot.send_audio(
                                                            audio=f, **media_kwargs
                                                        )
                                        except Exception as e:
                                            logger.error(f"Failed to send media: {e}")
                            
                            # Render the agent-attached portable presentation
                            # (buttons/menus) natively after the streamed text.
                            # ``presentation`` was popped right after chat() above.
                            try:
                                if presentation is not None:
                                    await self._send_question_card(update, presentation)
                            except Exception as e:  # pragma: no cover — defensive
                                logger.debug("presentation render skipped: %s", e)

                            # Fire sent hooks
                            self._unanswered.pop(id(update), None)
                            await self.afire_message_sent(
                                str(update.message.chat_id), send_result["content"],
                            )
                            
                        except Exception as agent_error:
                            # Agent failed: clean up placeholder message
                            await streamer.abort()
                            # Re-raise the original error to be handled below
                            raise agent_error
                        
                    else:
                        # Legacy non-streaming path
                        # Show typing indicator with renewal during long operation
                        if self.config.typing_indicator:
                            from ._typing_indicator import with_typing_renewal
                            
                            async def _typing_action():
                                await update.message.chat.send_action("typing")
                            
                            response = await with_typing_renewal(
                                typing_func=_typing_action,
                                operation_coro=self._session.chat(
                                    self._agent, user_id, message_text,
                                    chat_id=str(update.message.chat_id) if update.message.chat_id else "",
                                    thread_id=getattr(message, "thread_id", None) or "",
                                    user_name=user_name,
                                    message_id=str(update.message.message_id),
                                    account=getattr(self.config, "account", "default"),
                                    attachments=attachments or None,
                                )
                            )
                        else:
                            response = await self._session.chat(
                                self._agent, user_id, message_text,
                                chat_id=str(update.message.chat_id) if update.message.chat_id else "",
                                thread_id=getattr(message, "thread_id", None) or "",
                                user_name=user_name,
                                message_id=str(update.message.message_id),
                                account=getattr(self.config, "account", "default"),
                                attachments=attachments or None,
                            )

                        # Consume the agent-attached portable presentation now
                        # (session-contract clearing step) so a cancel/return
                        # below doesn't leave stale buttons for the next turn.
                        presentation = self._session.pop_last_presentation(user_id)

                        # Normal send flow for non-streaming
                        send_result = await self.afire_message_sending(
                            str(update.message.chat_id), str(response),
                            reply_to=str(update.message.message_id),
                        )
                        if send_result["cancel"]:
                            return
                        # Opt-in runtime footer: appended to the final text reply
                        # only (never to voice/TTS or media synthesis).
                        await self._send_response_with_media(
                            update.message.chat_id,
                            send_result["content"],
                            reply_to=update.message.message_id,
                            inbound_was_voice=bool(
                                update.message.voice or update.message.audio
                            ),
                            footer_line=self._footer_line(turn_started_at),
                            message_thread_id=topic_thread_id,
                        )
                        # If the agent attached a portable presentation
                        # (buttons/menus), render it natively as an inline
                        # keyboard. The text reply above already serves as the
                        # plain-text fallback, so a render failure degrades
                        # gracefully rather than dropping the reply.
                        # ``presentation`` was popped right after chat() above.
                        try:
                            if presentation is not None:
                                await self._send_question_card(update, presentation)
                        except Exception as e:  # pragma: no cover — defensive
                            logger.debug("presentation render skipped: %s", e)
                        self._unanswered.pop(id(update), None)
                        await self.afire_message_sent(
                            str(update.message.chat_id), send_result["content"],
                        )
                    # Done reaction
                    if ack_ctx:
                        await self._ack.done(ack_ctx, react_fn=_tg_react, unreact_fn=_tg_unreact)
                except Exception as e:
                    logger.error(f"Agent error: {safe_log_message(e)}")
                    if ack_ctx:
                        await self._ack.clear(ack_ctx, unreact_fn=_tg_unreact)
                    await update.message.reply_text(failure_reply_text(e))
                finally:
                    # Inbound media is cached to temp files for this turn only;
                    # remove them so media-heavy bots don't fill the temp volume.
                    self._remove_inbound_media(attachments)
        
        self._add_handlers(handle_message, in_turn_order)
        await self._serve()

    def _add_handlers(
        self, handle_message: Callable, in_turn_order: Callable, *,
        accept: Optional[Callable] = None, agent_for: Optional[Callable] = None,
        run_prompt: Optional[Callable] = None, handle_new: Optional[Callable] = None,
    ) -> None:
        """Register every handler of this bot on ``self._application``.

        The gateway calls this too, so both offer the same commands and media.

        Args:
            handle_message: Runs a turn for a text, voice or media message.
            in_turn_order: Wraps a handler that must not run during a turn.
            accept: Checks an update and returns its message, or None to drop it.
            agent_for: Chooses the agent for ``(update, message)``.
            run_prompt: Runs a turn with a given prompt, for ``(update, message,
                prompt)``. Called inside ``in_turn_order``.
            handle_new: Answers ``/new`` in place of the handler below.
        """
        from telegram.ext import (
            CallbackQueryHandler, CommandHandler, MessageHandler, filters,
        )

        if accept is None:
            async def accept(update):
                return await process_inbound_telegram_message(update, self)
        if agent_for is None:
            def agent_for(update, message):
                return self._agent

        async def handle_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return

            message = await accept(update)
            if not message:
                return

            command = message.command
            user_id = message.sender.user_id if message.sender else "unknown"
            
            if command:
                # Check command permissions
                if not self._command_policy.can_run(user_id, command):
                    await update.message.reply_text(f"⛔ You are not permitted to run /{command}")
                    return
                
                # Handle custom registered commands
                if command in self._command_handlers:
                    handler = self._command_handlers[command]
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(message)
                        else:
                            handler(message)
                    except Exception as e:
                        logger.error(f"Command handler error: {e}")
                    return

                # File-based custom slash commands (Issue #3729): resolve
                # ``.praisonai/commands/{command}.md`` and submit the rendered
                # body as a normal chat turn. On a miss (no such custom command)
                # the raw command text is dispatched to the agent so an unknown
                # or misspelled slash command is never a silent no-op — matching
                # the Slack reference adapter's fall-through (Issue #4318).
                text = update.message.text or ""
                parts = text.split(maxsplit=1)
                arguments = parts[1] if len(parts) > 1 else ""
                rendered = self.render_custom_command(command, arguments)
                prompt = rendered if rendered is not None else text
                if run_prompt is not None:
                    await run_prompt(update, message, prompt)
                elif prompt is not None:
                    user_name = (
                        update.message.from_user.username
                        or update.message.from_user.first_name
                        or ""
                    ) if update.message.from_user else ""
                    self._unanswered[id(update)] = update.message
                    try:
                        # Mark turn start so the opt-in footer can report latency,
                        # matching the normal message path. Cheap, unused unless
                        # config.footer is enabled.
                        cmd_turn_started_at = time.monotonic()
                        response = await self._session.chat(
                            self._agent, user_id, prompt,
                            chat_id=str(update.message.chat_id) if update.message.chat_id else "",
                            thread_id=getattr(message, "thread_id", None) or "",
                            user_name=user_name,
                            message_id=str(update.message.message_id),
                            account=getattr(self.config, "account", "default"),
                        )
                        # Route through the same delivery pipeline as a normal
                        # chat turn so presentation cleanup, outbound hooks and
                        # media/long-response handling all apply (not a bare
                        # reply_text). Pop any agent-attached presentation first.
                        presentation = self._session.pop_last_presentation(user_id)
                        send_result = await self.afire_message_sending(
                            str(update.message.chat_id), str(response),
                            reply_to=str(update.message.message_id),
                        )
                        if send_result["cancel"]:
                            return
                        cmd_thread_id = (
                            int(message.thread_id)
                            if message.thread_id and getattr(update.message, "is_topic_message", False)
                            else None
                        )
                        await self._send_response_with_media(
                            update.message.chat_id,
                            send_result["content"],
                            reply_to=update.message.message_id,
                            footer_line=self._footer_line(cmd_turn_started_at),
                            message_thread_id=cmd_thread_id,
                        )
                        try:
                            if presentation is not None:
                                await self._send_question_card(update, presentation)
                        except Exception as e:  # pragma: no cover — defensive
                            logger.debug("presentation render skipped: %s", e)
                        self._unanswered.pop(id(update), None)
                        await self.afire_message_sent(
                            str(update.message.chat_id), send_result["content"],
                        )
                    except Exception as e:  # noqa: BLE001 - surface a friendly message
                        logger.warning(
                            "custom command /%s failed: %s",
                            command,
                            safe_log_message(e),
                        )
                        await update.message.reply_text(failure_reply_text(e))
        
        async def handle_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "status"):
                await update.message.reply_text("⛔ You are not permitted to run /status")
                return
            await update.message.reply_text(self._format_status())
        
        async def handle_new_here(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "new"):
                await update.message.reply_text("⛔ You are not permitted to run /new")
                return
            # Pass the chat route so a /new in a group/channel clears the
            # shared per_chat session (Issue #2376); a no-op for per_user.
            self._session.reset(
                user_id,
                account=getattr(self.config, "account", "default"),
                chat_id=str(update.message.chat_id) if update.message.chat_id else "",
                thread_id=getattr(message, "thread_id", None) or "",
            )
            await update.message.reply_text("Session reset. Starting fresh conversation.")
        
        async def handle_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Help is always allowed (in ALWAYS_ALLOWED set)
            # Use instance method to include custom commands
            help_text = self._format_help_with_permissions(user_id)
            await update.message.reply_text(help_text)
        
        async def handle_stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "stop"):
                await update.message.reply_text("⛔ You are not permitted to run /stop")
                return
            response = handle_stop_command(
                self._session, user_id, str(update.message.chat_id), self._debouncer
            )
            await update.message.reply_text(response)
        
        async def handle_whoami(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            username = message.sender.username if message.sender else None
            # Whoami is always allowed (in ALWAYS_ALLOWED set)
            response = self._command_registry.format_whoami(user_id, username, self._command_policy)
            await update.message.reply_text(response)
        
        async def handle_model(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "model"):
                await update.message.reply_text("⛔ You are not permitted to run /model")
                return
            # Extract model name from command
            parts = update.message.text.split(maxsplit=1)
            model_name = parts[1] if len(parts) > 1 else None
            response = handle_model_command(
                self._session, user_id, model_name, agent_for(update, message),
                trusted_operator=self._command_policy.is_admin(user_id),
            )
            await update.message.reply_text(response)
        
        async def handle_usage(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "usage"):
                await update.message.reply_text("⛔ You are not permitted to run /usage")
                return
            response = handle_usage_command(self._session, user_id, agent_for(update, message))
            await update.message.reply_text(response)
        
        async def handle_compress(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "compress"):
                await update.message.reply_text("⛔ You are not permitted to run /compress")
                return
            response = handle_compress_command(self._session, user_id, agent_for(update, message))
            await update.message.reply_text(response)

        async def handle_recap(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "recap"):
                await update.message.reply_text("⛔ You are not permitted to run /recap")
                return
            response = handle_recap_command(
                self._session, user_id, agent_for(update, message),
                account=getattr(self.config, "account", "default"),
                chat_id=str(update.message.chat_id or ""),
                thread_id=getattr(message, "thread_id", None) or "",
            )
            await update.message.reply_text(response)

        async def handle_queue(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            # Check command permissions
            if not self._command_policy.can_run(user_id, "queue"):
                await update.message.reply_text("⛔ You are not permitted to run /queue")
                return
            # Extract message text from command
            parts = update.message.text.split(maxsplit=1)
            message_text = parts[1] if len(parts) > 1 else None
            response = handle_queue_command(
                self._session,
                user_id,
                message_text,
                chat_id=str(update.message.chat_id or ""),
                thread_id=getattr(message, "thread_id", None) or "",
                account=getattr(self.config, "account", "default"),
                message_id=str(update.message.message_id),
            )
            await update.message.reply_text(response)

        async def handle_learn(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "learn"):
                await update.message.reply_text("⛔ You are not permitted to run /learn")
                return
            parts = update.message.text.split(maxsplit=1)
            request = parts[1] if len(parts) > 1 else None
            response = handle_learn_command(agent_for(update, message), request)
            await update.message.reply_text(response)

        async def handle_undo(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "undo"):
                await update.message.reply_text("⛔ You are not permitted to run /undo")
                return
            response = handle_undo_command(agent_for(update, message))
            await update.message.reply_text(response)

        async def handle_sessions(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "sessions"):
                await update.message.reply_text("⛔ You are not permitted to run /sessions")
                return
            response = handle_sessions_command(self._session, user_id)
            await update.message.reply_text(response)

        async def handle_resume(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "resume"):
                await update.message.reply_text("⛔ You are not permitted to run /resume")
                return
            parts = update.message.text.split(maxsplit=1)
            session_id = parts[1] if len(parts) > 1 else None
            response = handle_resume_command(self._session, user_id, session_id)
            await update.message.reply_text(response)

        async def handle_retry(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "retry"):
                await update.message.reply_text("⛔ You are not permitted to run /retry")
                return
            route = {
                "account": getattr(self.config, "account", "default"),
                "chat_id": str(update.message.chat_id or ""),
                "thread_id": getattr(message, "thread_id", None) or "",
            }
            last_user_msg = get_last_user_message(self._session, user_id, **route)
            if not last_user_msg:
                await update.message.reply_text(
                    "ℹ️ Nothing to retry — no previous message found."
                )
                return
            user_name = (
                update.message.from_user.username or update.message.from_user.first_name or ""
            ) if update.message.from_user else ""
            if getattr(self._session, "_draining", False):
                await update.message.reply_text(RESTART_NOTICE)
                return
            await update.message.reply_text("🔁 Retrying your last message…")
            if run_prompt is not None:
                await run_prompt(update, message, last_user_msg, replay=True)
                return
            self._unanswered[id(update)] = update.message
            try:
                response = await self._session.chat(
                    self._agent, user_id, last_user_msg,
                    user_name=user_name,
                    message_id=str(update.message.message_id),
                    replay=True,
                    **route,
                )
                send_result = await self.afire_message_sending(
                    route["chat_id"], str(response), reply_to=str(update.message.message_id),
                )
                if send_result["cancel"]:
                    self._unanswered.pop(id(update), None)
                    return
                retry_thread_id = (
                    int(message.thread_id)
                    if message.thread_id and getattr(update.message, "is_topic_message", False)
                    else None
                )
                await self._send_response_with_media(
                    update.message.chat_id,
                    send_result["content"],
                    reply_to=update.message.message_id,
                    message_thread_id=retry_thread_id,
                )
                self._unanswered.pop(id(update), None)
                await self.afire_message_sent(route["chat_id"], send_result["content"])
            except Exception as e:  # noqa: BLE001 - surface a friendly message
                logger.warning("retry failed: %s", e)
                await update.message.reply_text(failure_reply_text(e))
            finally:
                self._unanswered.pop(id(update), None)

        async def handle_reasoning(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "reasoning"):
                await update.message.reply_text("⛔ You are not permitted to run /reasoning")
                return
            response = handle_reasoning_command(self._session, user_id, agent_for(update, message))
            await update.message.reply_text(response)

        async def handle_tasks(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "tasks"):
                await update.message.reply_text("⛔ You are not permitted to run /tasks")
                return
            parts = (update.message.text or "").split(maxsplit=1)
            args = parts[1] if len(parts) > 1 else None
            response = handle_tasks_command(user_id, args)
            await update.message.reply_text(response)

        async def handle_automations(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "automations"):
                await update.message.reply_text("⛔ You are not permitted to run /automations")
                return
            items = _automations.list_suggestions()
            await update.message.reply_text(
                _automations.format_automations_header(len(items))
            )
            # One message per suggestion so each carries its own Accept/Dismiss
            # inline keyboard (reusing the existing callback-query path).
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            for item in items:
                keyboard = InlineKeyboardMarkup([[
                    InlineKeyboardButton(label, callback_data=cb)
                    for label, cb in item["buttons"]
                ]])
                await update.message.reply_text(item["text"], reply_markup=keyboard)

        async def handle_blueprint(update: Update, context: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            message = await accept(update)
            if not message:
                return
            user_id = message.sender.user_id if message.sender else "unknown"
            if not self._command_policy.can_run(user_id, "blueprint"):
                await update.message.reply_text("⛔ You are not permitted to run /blueprint")
                return
            parts = update.message.text.split(maxsplit=2)
            # /blueprint <name> [slot=value ...]
            name = parts[1] if len(parts) > 1 else ""
            args = parts[2] if len(parts) > 2 else ""
            response = _automations.create_from_blueprint(name, args)
            await update.message.reply_text(response)

        self._application.add_handler(CommandHandler("status", handle_status, block=False))
        self._application.add_handler(CommandHandler("new", handle_new or in_turn_order(handle_new_here), block=False))
        self._application.add_handler(CommandHandler("help", handle_help, block=False))
        self._application.add_handler(CommandHandler("stop", handle_stop, block=False))
        self._application.add_handler(CommandHandler("whoami", handle_whoami, block=False))
        self._application.add_handler(CommandHandler("model", in_turn_order(handle_model), block=False))
        self._application.add_handler(CommandHandler("usage", handle_usage, block=False))
        self._application.add_handler(CommandHandler("compress", in_turn_order(handle_compress), block=False))
        self._application.add_handler(CommandHandler("recap", handle_recap, block=False))
        self._application.add_handler(CommandHandler("queue", handle_queue, block=False))
        self._application.add_handler(CommandHandler("learn", in_turn_order(handle_learn), block=False))
        self._application.add_handler(CommandHandler("undo", in_turn_order(handle_undo), block=False))
        self._application.add_handler(CommandHandler("sessions", handle_sessions, block=False))
        self._application.add_handler(CommandHandler("resume", in_turn_order(handle_resume), block=False))
        self._application.add_handler(CommandHandler("retry", in_turn_order(handle_retry), block=False))
        self._application.add_handler(CommandHandler("reasoning", in_turn_order(handle_reasoning), block=False))
        self._application.add_handler(CommandHandler("tasks", handle_tasks, block=False))
        # ``automations`` / ``blueprint`` are generic names, so let an existing
        # custom @bot.on_command handler of the same name win instead of being
        # shadowed by these built-ins (the custom loop below registers it).
        if "automations" not in self._command_handlers:
            self._application.add_handler(CommandHandler("automations", handle_automations, block=False))
        if "blueprint" not in self._command_handlers:
            self._application.add_handler(CommandHandler("blueprint", handle_blueprint, block=False))
        
        for command in self._command_handlers:
            self._application.add_handler(CommandHandler(command, in_turn_order(handle_command), block=False))

        # Catch-all for any other slash command (Issue #3729): file-based and
        # entry-point custom commands are discovered at runtime by
        # ``_custom_command_resolver`` and are NOT registered as explicit
        # ``CommandHandler`` instances above. Because handlers in a group are
        # evaluated in registration order and the first match wins, this
        # ``MessageHandler(filters.COMMAND, …)`` only ever sees slash commands
        # that none of the built-in/registered handlers above claimed, routing
        # them into ``handle_command`` (which renders the custom command and
        # falls through to normal chat on a miss).
        self._application.add_handler(
            MessageHandler(filters.COMMAND, in_turn_order(handle_command), block=False)
        )

        self._application.add_handler(
            MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message, block=False)
        )
        
        # Add callback query handler for all interactive buttons
        self._application.add_handler(CallbackQueryHandler(self._handle_callback_query))
        
        # Add voice/audio handlers
        self._application.add_handler(
            MessageHandler(filters.VOICE | filters.AUDIO, handle_message, block=False)
        )

        # Add photo/document handlers (Issue #2350): route inbound media to the
        # agent's vision capability via the same message pipeline.
        self._application.add_handler(
            MessageHandler(
                (
                    filters.PHOTO
                    | filters.VIDEO
                    | filters.Document.ALL
                    | filters.Sticker.ALL
                )
                & ~filters.COMMAND,
                handle_message,
                block=False,
            )
        )

    async def _serve(self) -> None:
        """Receive updates until :meth:`stop` is called."""
        self._is_running = True
        logger.info(f"Telegram bot started: @{self._bot_user.username}")

        # Auto-wire a durable PresentationApprovalBackend configured on the agent
        # (e.g. via `--approval presentation`) so its Allow/Deny buttons render
        # on this chat and `/approve` taps resolve durably — even when the caller
        # did not call register_approval_backend explicitly.
        self._autowire_agent_approval_backend()

        # Restore any tool approvals left pending across a restart so a late
        # Allow/Deny tap still resolves against the durable store.
        try:
            restored = await self.rehydrate_approvals()
            if restored:
                logger.info("Rehydrated %d pending tool approval(s)", restored)
        except Exception as e:  # noqa: BLE001 — never block startup
            logger.debug(f"Approval rehydration skipped (non-fatal): {e}")

        # Project the shared command registry into Telegram's native command
        # menu so typing "/" surfaces the available commands with descriptions.
        try:
            await self.publish_command_menu(self.build_command_menu_entries())
        except Exception as e:  # noqa: BLE001 — menu is best-effort, never fatal
            logger.debug(f"Failed to publish Telegram command menu (non-fatal): {e}")

        # Initialize connection monitor for resilience
        from ._resilience import ConnectionMonitor, TELEGRAM_BACKOFF, is_recoverable_error, is_conflict_error, sleep_with_abort
        self._monitor = ConnectionMonitor(platform="telegram", policy=TELEGRAM_BACKOFF)
        
        if self.config.is_webhook_mode:
            # secret_token is registered with set_webhook and checked by
            # python-telegram-bot on every inbound request (403 on mismatch).
            # The listen host goes through the shared bind guard (V-A).
            from praisonaiagents.agent.launch_security import require_bind_token

            listen = os.environ.get("PRAISONAI_WEBHOOK_HOST", "0.0.0.0")
            secret = require_bind_token(
                listen, self._webhook_secret(), server="Telegram webhook",
                hint="Set TELEGRAM_WEBHOOK_SECRET",
            )
            self._stop_event = asyncio.Event()
            try:
                await self._application.initialize()
                await self._application.updater.start_webhook(
                    listen=listen,
                    port=self.config.webhook_port,
                    url_path=self.config.webhook_path,
                    webhook_url=f"{self.config.webhook_url}{self.config.webhook_path}",
                    secret_token=secret,
                )
                await self._application.start()
                await self._stop_event.wait()
            finally:
                for cleanup in (self._application.updater.stop,
                                self._application.stop, self._application.shutdown):
                    try:
                        await cleanup()
                    except Exception as cleanup_error:
                        logger.debug("Telegram cleanup: %s", cleanup_error)
                self._is_running = False
        else:
            # Resilient polling loop with exponential backoff.
            # Single-instance enforcement (Issue #5094): Telegram allows only
            # one getUpdates poller per token. A duplicate poller (second CLI
            # bot, gateway telegram channel, UI Channels worker, or orphaned
            # restart) surfaces as an HTTP 409 Conflict on start_polling. We
            # fail fast on that real conflict instead of silently looping — a
            # standalone getUpdates pre-flight probe cannot be used because the
            # probe is itself a competing consumer and would terminate the
            # incumbent poller (the incumbent gets the 409, the probe gets 200).
            self._stop_event = asyncio.Event()
            poll_conflict: Optional[str] = None
            while not self._stop_event.is_set():
                try:
                    await self._application.initialize()
                    await self._application.start()
                    await self._application.updater.start_polling(
                        poll_interval=self.config.polling_interval,
                    )
                    self._monitor.record_success()
                    self._is_running = True
                    
                    # Block until stop() is called
                    await self._stop_event.wait()
                    
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    if is_conflict_error(e):
                        poll_conflict = str(e)
                        logger.error(
                            "[telegram] Another process is already polling this "
                            "token (only one instance per token is allowed). "
                            "Stop the other bot/gateway/UI-channel instance first."
                        )
                        break  # Don't retry conflicts — fail fast below
                    
                    if is_recoverable_error(e, "telegram") and self._monitor.should_retry():
                        delay = self._monitor.record_error(e)
                        completed = await sleep_with_abort(delay, self._stop_event)
                        if not completed:
                            break  # Abort signaled during sleep
                        # Reinitialize the same application after finally cleans it
                        # up, retaining every registered command/message handler.
                        continue
                    else:
                        logger.error(f"[telegram] Unrecoverable error: {e}")
                        raise
                finally:
                    # A partial startup may leave the updater stopped while the
                    # application is running. Always attempt each cleanup step.
                    for cleanup in (self._application.updater.stop,
                                    self._application.stop, self._application.shutdown):
                        try:
                            await cleanup()
                        except Exception as cleanup_error:
                            logger.debug("Telegram cleanup: %s", cleanup_error)
                    self._is_running = False

            # Fail fast on a confirmed single-instance conflict so supervisors
            # (CLI, gateway, BotOS) mark startup as failed instead of treating a
            # silently-stopped poller as healthy (Issue #5094).
            if poll_conflict is not None:
                raise RuntimeError(
                    "Another process is already polling this Telegram token "
                    "(only one instance per token is allowed). Stop the other "
                    "bot/gateway/UI-channel instance first. "
                    f"Telegram reported: {poll_conflict}"
                )
    
    def _track_unanswered(self, update: Any) -> bool:
        """Register an admitted command update so ``drain()`` notifies it if cut."""
        inbound = getattr(update, "message", None)
        if inbound is None:
            return False
        from_user = getattr(inbound, "from_user", None)
        if from_user is None:
            return False
        if getattr(from_user, "is_bot", False) and not getattr(self.config, "allow_bots", False):
            return False
        user_id = str(getattr(from_user, "id", "") or "")
        username = getattr(from_user, "username", None)
        chat = getattr(inbound, "chat", None)
        chat_id = str(getattr(inbound, "chat_id", "") or (getattr(chat, "id", "") if chat is not None else ""))
        if not is_sender_allowed(self, user_id, chat_id, username):
            return False
        text = getattr(inbound, "text", None) or getattr(inbound, "caption", None) or ""
        stripped = text.strip()
        if stripped.startswith("/"):
            cmd = stripped.split(maxsplit=1)[0][1:].split("@", 1)[0].lower()
            policy = getattr(self, "_command_policy", None)
            if cmd and policy is not None and not policy.can_run(user_id, cmd):
                return False
        chat_type = str(getattr(chat, "type", "") or "").lower()
        if chat_type not in ("", "private", "dm"):
            bot_username = self._bot_user.username.lower() if self._bot_user and self._bot_user.username else ""
            mention_handle = f"@{bot_username}" if bot_username else ""
            mention = MentionFacts(
                explicit=bool(mention_handle and mention_handle in text.lower()),
                reply_to_bot=_is_reply_to_bot(update, self),
            )
            if not decide_group_admission(
                self.config, chat_type="group", mention=mention, is_command=True,
            ).admit:
                return False
        self._unanswered[id(update)] = inbound
        return True

    async def stop_fetching(self) -> None:
        """Take no more messages. Telegram keeps them for the next start."""
        updater = getattr(self._application, "updater", None)
        if updater is not None and updater.running:
            await updater.stop()

    async def drain(self, timeout: float) -> int:
        """Stop fetching and let the messages at hand be answered.

        Returns how many turns still ran after ``timeout`` seconds and were cut.
        """
        deadline = time.monotonic() + timeout
        # A tap on an approval card is an update, so keep fetching while a turn
        # waits for one, or may still ask (#8952). New messages are answered
        # with the restart notice.
        pending = getattr(self._approval_backend, "has_pending", None)

        def may_need_a_tap() -> bool:
            if not callable(pending):
                return False
            waiting = pending()
            return waiting is True or (waiting is False and self._session.running_turns() > 0)

        if may_need_a_tap():
            self._session._draining = True
            while may_need_a_tap() and time.monotonic() < deadline:
                await asyncio.sleep(0.1)
        await self.stop_fetching()
        if self._application is None or not self._application.running:
            return 0
        # The application waits for its handlers; cancelling that cancels them.
        stopping = asyncio.ensure_future(self._application.stop())
        done, _ = await asyncio.wait(
            {stopping}, timeout=max(0.1, deadline - time.monotonic())
        )
        cut = 0 if done else max(1, self._session.running_turns())
        if cut:
            stopping.cancel()
        # The turns that are cut get no answer, so their senders are told.
        unanswered = {
            (message.chat_id, message.is_topic_message and message.message_thread_id): message
            for message in self._unanswered.values()
        }
        await asyncio.gather(stopping, return_exceptions=True)
        if cut and unanswered:
            sent, late = await asyncio.wait(
                [asyncio.ensure_future(message.reply_text(
                    RESTART_NOTICE,
                    # PTB before 21.1 does not keep the topic by itself.
                    **({"message_thread_id": topic} if topic else {}),
                )) for (_, topic), message in unanswered.items()],
                timeout=2,
            )
            for notice in late:
                notice.cancel()
            failed = ["timed out" for _ in late]
            failed += [safe_log_message(notice.exception()) for notice in sent if notice.exception()]
            if failed:
                logger.warning("[telegram] Restart notices not sent: %s", "; ".join(failed))
        return cut

    async def stop(self) -> None:
        """Stop the Telegram bot, including a reconnect still in progress."""
        if self._stop_event is not None:
            self._stop_event.set()
        if not self._is_running:
            return
        
        # Cancel pending debounce timers
        self._debouncer.cancel_all()

        # Flush any pending media-album buffers (Issue #3298)
        self._album.cancel_all()
        
        # Signal the stop event so the start() loop exits cleanly
        if hasattr(self, '_stop_event') and self._stop_event:
            self._stop_event.set()
        else:
            # Fallback for webhook mode or direct stop
            self._is_running = False
            if self._application:
                try:
                    # Before the rest, or a message fetched meanwhile is lost.
                    await self.stop_fetching()
                    if self._application.running:
                        await self._application.stop()
                    await self._application.shutdown()
                except Exception as e:
                    logger.warning(f"Error during stop: {e}")
        
        logger.info("Telegram bot stopped")
    
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> BotMessage:
        """Send a message to a channel."""
        if not self._application:
            raise RuntimeError("Bot not started")
        
        text = content if isinstance(content, str) else str(content)
        
        kwargs = {"chat_id": int(channel_id), "text": text}
        if reply_to:
            kwargs["reply_to_message_id"] = int(reply_to)
        if thread_id:
            kwargs["message_thread_id"] = int(thread_id)
        
        # Use shared durable outbound helper for retry, DLQ parking, and drain tracking
        send_kwargs = dict(kwargs)  # Copy to avoid closure issues
        sent = await self.deliver_outbound(
            lambda: self._application.bot.send_message(**send_kwargs),
            channel_id=channel_id,
            reply_text=text,
            thread_id=thread_id,
            reply_to=reply_to,
        )
        self._record_sent(kwargs["chat_id"], getattr(sent, "message_id", None), text)

        return BotMessage(
            message_id=str(sent.message_id),
            content=text,
            message_type=MessageType.TEXT,
            channel=BotChannel(channel_id=channel_id),
        )
    
    async def _send_long_message(
        self,
        chat_id: int,
        text: str,
        reply_to: Optional[int] = None,
        message_thread_id: Optional[int] = None,
    ) -> None:
        """Send a long message, splitting with markdown-aware chunking."""
        from ._chunk import chunk_message, enforce_hard_cap, _calculate_length, should_upload_as_file

        max_len = self.config.max_message_length
        # Telegram measures message length in UTF-16 code units, not Python
        # codepoints — a single emoji is 2 UTF-16 units. Measuring in
        # codepoints lets an emoji-heavy reply exceed 4096 UTF-16 units and be
        # rejected as "message too long", so use the platform's declared unit
        # (Issue #4319).
        length_unit = self.platform_capabilities.length_unit
        thread_str = str(message_thread_id) if message_thread_id is not None else ""

        if _calculate_length(text, length_unit) <= max_len:
            kwargs = {"chat_id": chat_id, "text": text}
            if reply_to:
                kwargs["reply_to_message_id"] = reply_to
            if message_thread_id is not None:
                kwargs["message_thread_id"] = message_thread_id
            
            # Create a lambda that captures kwargs properly
            send_kwargs = dict(kwargs)  # Copy to avoid closure issues
            sent = await self.deliver_outbound(
                lambda: self._application.bot.send_message(**send_kwargs),
                channel_id=str(chat_id),
                reply_text=text,
                thread_id=thread_str,
                reply_to=str(reply_to) if reply_to else "",
            )
            self._record_sent(chat_id, getattr(sent, "message_id", None), text)
        else:
            chunks = chunk_message(
                text,
                max_length=max_len,
                preserve_fences=True,
                length_unit=length_unit,
            )
            # Guarantee no chunk exceeds the platform cap; an over-cap code
            # fence would otherwise raise "Message is too long" and drop the
            # entire reply (Issue #4319).
            chunks = enforce_hard_cap(chunks, max_len, length_unit=length_unit)
            caps = self.platform_capabilities
            async with self.stored_parts(
                chunks,
                channel_id=str(chat_id),
                thread_id=thread_str,
                reply_to=str(reply_to) if reply_to else "",
            ) as settle_part:
                if not reply_to and should_upload_as_file(chunks, caps):
                    from ._outbound_media import deliver_long_reply_as_file_with_receipt

                    uploaded, receipt = await deliver_long_reply_as_file_with_receipt(
                        self,
                        str(chat_id),
                        text,
                        chunks_count=len(chunks),
                        caps=caps,
                        thread_id=thread_str or None,
                        reply_to=reply_to,
                    )
                    if uploaded:
                        for _ in chunks:
                            await settle_part()
                        self._record_sent(
                            chat_id, getattr(receipt, "message_id", None), text
                        )
                        return
                for i, chunk in enumerate(chunks):
                    kwargs = {"chat_id": chat_id, "text": chunk}
                    if i == 0 and reply_to:
                        kwargs["reply_to_message_id"] = reply_to
                    if message_thread_id is not None:
                        kwargs["message_thread_id"] = message_thread_id
                
                    # Route each chunk through the shared outbound delivery helper
                    send_kwargs = dict(kwargs)  # Copy to avoid closure issues
                    sent = await self.deliver_outbound(
                        lambda: self._application.bot.send_message(**send_kwargs),
                        channel_id=str(chat_id),
                        reply_text=chunk,
                        thread_id=thread_str,
                        reply_to=str(reply_to) if reply_to and i == 0 else "",
                    )
                    self._record_sent(chat_id, getattr(sent, "message_id", None), chunk)

    async def _record_delivery_source(self, channel_id: str, message_id: str, source: str) -> None:
        await asyncio.to_thread(
            self._delivery_sources.put, f"{int(channel_id)}:{message_id}", source,
            expires_at=time.time() + 30 * 24 * 60 * 60,
        )

    @staticmethod
    def _remove_inbound_media(paths: List[str]) -> None:
        """Remove per-turn cached inbound media temp files (best effort).

        Shared by the post-turn ``finally`` cleanup and the album coalescer's
        orphan hook (Issue #3298) so a cancelled owning turn never leaks the
        merged album's temp files.
        """
        for _path in paths or []:
            try:
                os.remove(_path)
            except OSError:
                pass

    async def _cache_inbound_telegram_media(self, update) -> List[str]:
        """Download and validate inbound photo/document for the agent (Issue #2350).

        Returns a list of cached local file paths the agent's vision capability
        can act on. Empty when media handling is disabled or no media present.
        """
        try:
            from ._media import cache_inbound_media, resolve_max_inbound_media_bytes
        except Exception as e:  # pragma: no cover — defensive
            logger.warning("Inbound media helper unavailable: %s", e)
            return []

        # Core BotConfig has no media field; the operator's
        # max_inbound_media_bytes (including 0 to disable) is carried through
        # config.metadata. Defaults to the shared cap so inbound media is
        # enabled by default (Issue #2350).
        max_bytes = resolve_max_inbound_media_bytes(self.config)
        if not max_bytes or max_bytes <= 0:
            return []
        if not getattr(update, "message", None):
            return []

        paths: List[str] = []

        async def _fetch(file_obj, kind: str, filename: Optional[str] = None):
            try:
                tg_file = await file_obj.get_file()
                # Reject oversized files before buffering them in memory when
                # Telegram declares the size.
                file_size = getattr(tg_file, "file_size", None) or getattr(
                    file_obj, "file_size", None
                )
                if file_size and file_size > max_bytes:
                    logger.warning(
                        "Inbound %s exceeds %s bytes (declared %s); skipping",
                        kind, max_bytes, file_size,
                    )
                    return
                if file_size:
                    # Size is declared and within cap: in-memory download is safe.
                    data = bytes(await tg_file.download_as_bytearray())
                    path = cache_inbound_media(
                        data, kind=kind, max_bytes=max_bytes, filename=filename
                    )
                else:
                    # Unknown size: stream to disk first so the path-based cap
                    # (os.path.getsize) rejects oversized media before it is
                    # read into memory. Falls back to in-memory if the streaming
                    # download API is unavailable.
                    download_to_drive = getattr(tg_file, "download_to_drive", None)
                    if download_to_drive is not None:
                        tmp = tempfile.mkstemp(prefix="inbound_tg_")
                        os.close(tmp[0])
                        tmp_path = tmp[1]
                        try:
                            await download_to_drive(custom_path=tmp_path)
                            path = cache_inbound_media(
                                tmp_path, kind=kind, max_bytes=max_bytes,
                                filename=filename,
                            )
                        finally:
                            try:
                                os.remove(tmp_path)
                            except OSError:
                                pass
                    else:  # pragma: no cover — older PTB without download_to_drive
                        data = bytes(await tg_file.download_as_bytearray())
                        path = cache_inbound_media(
                            data, kind=kind, max_bytes=max_bytes, filename=filename
                        )
                paths.append(path)
            except Exception as e:
                logger.warning("Failed to cache inbound %s: %s", kind, e)

        # Photos arrive as a list of sizes; the last entry is the largest.
        if update.message.photo:
            await _fetch(update.message.photo[-1], "image")

        # Native videos (sent as a video, not a document attachment).
        video = getattr(update.message, "video", None)
        if video is not None:
            await _fetch(video, "video", filename=getattr(video, "file_name", None))

        doc = update.message.document
        if doc is not None:
            mime = (getattr(doc, "mime_type", "") or "").lower()
            if mime.startswith("image/"):
                kind = "image"
            elif mime.startswith("video/"):
                kind = "video"
            elif mime.startswith("audio/"):
                kind = "audio"
            else:
                kind = "document"
            await _fetch(doc, kind, filename=getattr(doc, "file_name", None))

        # Static stickers are WEBP images the vision path can read (Issue
        # #7786). Animated/video stickers keep only the text placeholder.
        sticker = getattr(update.message, "sticker", None)
        if _is_static_sticker(sticker):
            await _fetch(sticker, "image", filename="sticker.webp")

        return paths

    async def _transcribe_audio(self, update) -> Optional[str]:
        """Download and transcribe a voice/audio message (Issue #2721).

        Returns the transcript, or ``None`` when STT is disabled or
        transcription fails. Callers must fall back to a visible placeholder
        rather than dropping the message.
        """
        if not self._stt_enabled:
            return None

        from ._stt import resolve_stt_config, transcribe_media_path

        stt_cfg = resolve_stt_config(self.config)

        temp_path: Optional[str] = None
        try:
            # Get file info
            if update.message.voice:
                file = await update.message.voice.get_file()
            elif update.message.audio:
                file = await update.message.audio.get_file()
            else:
                return None

            # Download to temp file
            temp_path = os.path.join(tempfile.gettempdir(), f"voice_{file.file_id}.ogg")
            await file.download_to_drive(temp_path)

            text = transcribe_media_path(
                temp_path, language=stt_cfg.language, model=stt_cfg.model
            )
            if not text:
                return None
            if stt_cfg.echo_transcripts:
                return f"[Voice message]: {text}"
            return text
        except Exception as e:
            logger.error(f"Audio transcription error: {e}")
            return None
        finally:
            # Clean up temp file
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
    
    async def _send_response_with_media(
        self,
        chat_id: int,
        response: str,
        reply_to: Optional[int] = None,
        inbound_was_voice: bool = False,
        footer_line: str = "",
        *,
        send_text: bool = True,
        message_thread_id: Optional[int] = None,
    ) -> None:
        """Send response, extracting and sending any MEDIA: files.

        ``footer_line`` (opt-in, privacy-safe runtime footer) is appended to the
        delivered *text* only — never to the text handed to voice/TTS synthesis —
        so a voice note never narrates the model/latency footer and the
        streaming and non-streaming paths behave identically.
        """
        # Parse response for media
        parsed = split_media_from_output(response)
        text = parsed["text"]
        media_urls = parsed.get("media_urls", [])
        audio_as_voice = parsed.get("audio_as_voice", False)
        
        # Send text first if present. The footer attaches to the final text
        # reply only; the pre-footer ``text`` is what feeds voice synthesis.
        if text and send_text:
            await self._send_long_message(
                chat_id,
                append_footer(text, footer_line),
                reply_to=reply_to,
                **({"message_thread_id": message_thread_id} if message_thread_id is not None else {}),
            )
        elif footer_line:
            # Media-only reply: never emit a footer-only text bubble.
            pass

        # Issue #3623: outbound voice reply. When the operator has enabled a
        # ``voice`` policy, synthesise the agent's plain text and deliver it as
        # a native Telegram voice note — the symmetric counterpart to inbound
        # STT. The agent authors plain text; voice is a transport concern here.
        # Skipped silently (text already sent) when disabled or synthesis fails.
        # Footer is intentionally excluded from the synthesised text.
        await self._maybe_send_voice_reply(
            chat_id,
            text,
            inbound_was_voice=inbound_was_voice,
            **({"message_thread_id": message_thread_id} if message_thread_id is not None else {}),
        )
        
        # Send audio files
        for media_path in media_urls:
            if not os.path.exists(media_path):
                logger.warning(f"Media file not found: {media_path}")
                continue
            
            if is_audio_file(media_path):
                try:
                    with open(media_path, "rb") as f:
                        media_kwargs = {"chat_id": chat_id}
                        if message_thread_id is not None:
                            media_kwargs["message_thread_id"] = message_thread_id
                        if audio_as_voice:
                            # Use retry wrapper for voice messages with proper seek
                            async def send_voice():
                                f.seek(0)  # Reset file position before each attempt
                                return await self._application.bot.send_voice(
                                    voice=f, **media_kwargs
                                )
                            await deliver_with_retry(
                                send_voice,
                                policy=self._outbound_backoff,
                                platform="telegram",
                                parked_store=None,  # Don't DLQ media for now (complex replay)
                            )
                        else:
                            # Use retry wrapper for audio messages with proper seek
                            async def send_audio():
                                f.seek(0)  # Reset file position before each attempt
                                return await self._application.bot.send_audio(
                                    audio=f, **media_kwargs
                                )
                            await deliver_with_retry(
                                send_audio,
                                policy=self._outbound_backoff,
                                platform="telegram",
                                parked_store=None,  # Don't DLQ media for now (complex replay)
                            )
                except Exception as e:
                    logger.error(f"Failed to send audio: {e}")

    async def _maybe_send_voice_reply(
        self,
        chat_id: int,
        text: str,
        *,
        inbound_was_voice: bool = False,
        message_thread_id: Optional[int] = None,
    ) -> None:
        """Synthesise and send ``text`` as a voice note per the ``voice`` policy.

        The outbound mirror of :meth:`_transcribe_audio`: resolves the operator's
        ``voice`` config, decides whether to speak (``always`` /
        ``match_inbound``), synthesises via the shared TTS helper, and delivers a
        native Telegram voice note. Best-effort — any failure is logged and the
        already-sent text stands, so voice never breaks a reply.
        """
        from ._tts import deliver_voice_reply

        # Policy, sentence streaming (Issue #4918), fallback and cleanup are
        # shared with every adapter; Telegram only supplies the native send.
        await deliver_voice_reply(
            text,
            self.config,
            lambda path: self._deliver_voice_clip(
                chat_id, path, message_thread_id=message_thread_id
            ),
            inbound_was_voice=inbound_was_voice,
        )

    async def _deliver_voice_clip(
        self,
        chat_id: int,
        audio_path: str,
        *,
        message_thread_id: Optional[int] = None,
    ) -> None:
        """Send a single synthesised clip as a Telegram voice note, then delete.

        Shared by the whole-file and streaming voice-reply paths so both use the
        same retry policy and best-effort cleanup.
        """
        try:
            with open(audio_path, "rb") as f:
                voice_kwargs = {"chat_id": chat_id}
                if message_thread_id is not None:
                    voice_kwargs["message_thread_id"] = message_thread_id

                async def send_voice_reply():
                    f.seek(0)
                    return await self._application.bot.send_voice(
                        voice=f, **voice_kwargs
                    )

                await deliver_with_retry(
                    send_voice_reply,
                    policy=self._outbound_backoff,
                    platform="telegram",
                    parked_store=None,
                )
        finally:
            if audio_path and os.path.exists(audio_path):
                try:
                    os.remove(audio_path)
                except OSError:
                    pass

    
    async def edit_message(
        self,
        channel_id: str,
        message_id: str,
        content: Union[str, Dict[str, Any]],
    ) -> BotMessage:
        """Edit an existing message."""
        if not self._application:
            raise RuntimeError("Bot not started")
        
        text = content if isinstance(content, str) else str(content)
        
        chat_id, telegram_message_id = int(channel_id), int(message_id)
        await self._application.bot.edit_message_text(
            chat_id=chat_id,
            message_id=telegram_message_id,
            text=text,
        )
        self._record_sent(chat_id, telegram_message_id, text)
        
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
        if not self._application:
            raise RuntimeError("Bot not started")
        
        try:
            await self._application.bot.delete_message(
                chat_id=int(channel_id),
                message_id=int(message_id),
            )
            return True
        except Exception as e:
            logger.error(f"Delete message error: {e}")
            return False
    
    async def send_typing(self, channel_id: str) -> None:
        """Send typing indicator."""
        if self._application:
            await self._application.bot.send_chat_action(
                chat_id=int(channel_id),
                action="typing",
            )
    
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Add a reaction to a message."""
        if not self._application:
            return False
        
        try:
            from telegram import ReactionTypeEmoji
            await self._application.bot.set_message_reaction(
                chat_id=int(channel_id),
                message_id=int(message_id),
                reaction=[ReactionTypeEmoji(emoji=emoji)],
            )
            return True
        except Exception as e:
            logger.debug(f"Failed to add reaction: {e}")
            return False
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Remove a reaction from a message.
        
        Note: Telegram's setMessageReaction API is set-based - it replaces all bot reactions.
        To remove a specific emoji, we would need to fetch current reactions and filter out
        the target. Since there's no getMessageReactions API, we'll clear all bot reactions
        as a simpler approach (the bot typically has only one reaction anyway).
        """
        if not self._application:
            return False
        
        try:
            # Telegram API: send empty reaction list to remove all bot reactions
            # This is a known limitation - we can't selectively remove individual reactions
            await self._application.bot.set_message_reaction(
                chat_id=int(channel_id),
                message_id=int(message_id),
                reaction=[],
            )
            return True
        except Exception as e:
            logger.debug(f"Failed to remove reaction: {e}")
            return False
    
    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user information."""
        if not self._application:
            return None
        
        try:
            chat = await self._application.bot.get_chat(int(user_id))
            return BotUser(
                user_id=str(chat.id),
                username=chat.username,
                display_name=chat.first_name,
                is_bot=False,
            )
        except Exception:
            return None
    
    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel information."""
        if not self._application:
            return None
        
        try:
            chat = await self._application.bot.get_chat(int(channel_id))
            channel_type = "dm" if chat.type == "private" else chat.type
            return BotChannel(
                channel_id=str(chat.id),
                name=chat.title or chat.username,
                channel_type=channel_type,
            )
        except Exception:
            return None
    
    async def probe(self):
        """Test Telegram API connectivity without starting the bot."""
        from praisonaiagents.bots import ProbeResult
        started = time.time()
        try:
            import aiohttp
            url = f"https://api.telegram.org/bot{self._token}/getMe"
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    data = await resp.json()
                    elapsed = (time.time() - started) * 1000
                    if resp.status == 200 and data.get("ok"):
                        result = data.get("result", {})
                        return ProbeResult(
                            ok=True,
                            platform="telegram",
                            elapsed_ms=elapsed,
                            bot_username=result.get("username"),
                            details={
                                "bot_id": result.get("id"),
                                "can_join_groups": result.get("can_join_groups"),
                                "can_read_all_group_messages": result.get("can_read_all_group_messages"),
                                "supports_inline_queries": result.get("supports_inline_queries"),
                            },
                        )
                    else:
                        return ProbeResult(
                            ok=False,
                            platform="telegram",
                            elapsed_ms=elapsed,
                            error=data.get("description", f"HTTP {resp.status}"),
                        )
        except Exception as e:
            elapsed = (time.time() - started) * 1000
            return ProbeResult(
                ok=False,
                platform="telegram",
                elapsed_ms=elapsed,
                error=str(e),
            )

    async def health(self):
        """Get detailed health status of the Telegram bot."""
        return await self._default_health()

    async def publish_command_menu(self, entries: List[tuple]) -> None:
        """Register commands in Telegram's native menu via ``set_my_commands``.

        Projects the shared command registry's ``(name, description)`` pairs
        into the platform menu so typing ``/`` shows the available commands
        with descriptions. Telegram requires command names of 1-32 chars from
        ``[a-z0-9_]`` and descriptions of 1-256 chars, so entries are
        sanitised and out-of-range ones skipped. Best-effort: any failure is
        logged and swallowed so bot startup is never blocked.

        Args:
            entries: ``(name, description)`` pairs to publish.
        """
        if not entries or self._application is None:
            return

        try:
            from telegram import BotCommand
        except ImportError:
            return

        import re

        commands = []
        for name, description in entries:
            if not name:
                continue
            safe_name = str(name).lower()
            if not re.fullmatch(r"[a-z0-9_]{1,32}", safe_name):
                continue
            desc = (str(description) or "").strip()[:256] or safe_name
            commands.append(BotCommand(safe_name, desc))

        if not commands:
            return

        try:
            await self._application.bot.set_my_commands(commands)
            logger.info(f"Published {len(commands)} commands to Telegram menu")
        except Exception as e:  # noqa: BLE001 — best-effort
            logger.debug(f"set_my_commands failed (non-fatal): {e}")

    def _format_status(self) -> str:
        """Format /status response."""
        return format_status(self._agent, self.platform, self._started_at, self._is_running)
    
    def _format_help(self) -> str:
        """Format /help response."""
        extra = {cmd: "Custom command" for cmd in self._command_handlers}
        return format_help(self._agent, self.platform, extra)
    
    def _format_help_with_permissions(self, user_id: str) -> str:
        """Format /help response with permission filtering and custom commands."""
        # Get allowed commands for this user
        all_commands = self._command_registry.get_command_names() | set(self._command_handlers.keys())
        
        if self._command_policy:
            allowed = self._command_policy.get_allowed_commands(user_id, all_commands)
        else:
            allowed = all_commands
        
        agent_name = self._agent.name if self._agent else "No agent"
        model = getattr(self._agent, "llm", "default") if self._agent else "default"
        
        lines = ["Available Commands"]
        
        # Built-in commands from registry
        for cmd in sorted(allowed):
            if cmd in self._command_registry.get_all_commands():
                cmd_info = self._command_registry.get_command(cmd)
                desc = cmd_info.get("description", "No description")
                lines.append(f"/{cmd} - {desc}")
            elif cmd in self._command_handlers:
                # Custom commands
                lines.append(f"/{cmd} - Custom command")

        # File-based / entry-point custom commands (Issue #3729): merge them in
        # via the shared resolver so they surface in /help just like builtins.
        # Builtins and adapter-registered handlers keep precedence (skip names
        # already listed). Best-effort — a resolver error never breaks /help.
        resolver = getattr(self, "_custom_command_resolver", None)
        if resolver is not None:
            try:
                for name, desc in sorted(resolver.descriptions().items()):
                    if name in all_commands:
                        continue
                    lines.append(f"/{name} - {desc}")
            except Exception:  # noqa: BLE001 — /help must never raise
                pass

        lines.append(f"\nAgent: {agent_name}")
        lines.append(f"Model: {model}")
        
        return "\n".join(lines)
    
    def _convert_update_to_message(self, update, override_text: Optional[str] = None) -> BotMessage:
        """Convert Telegram Update to BotMessage."""
        msg = update.message
        
        sender = BotUser(
            user_id=str(msg.from_user.id),
            username=msg.from_user.username,
            display_name=msg.from_user.first_name,
            is_bot=msg.from_user.is_bot,
        ) if msg.from_user else None
        
        channel_type = "dm" if msg.chat.type == "private" else msg.chat.type
        channel = BotChannel(
            channel_id=str(msg.chat.id),
            name=msg.chat.title or msg.chat.username,
            channel_type=channel_type,
        )
        
        # Use override text for transcribed audio, otherwise message text
        content = override_text if override_text else (msg.text or "")
        msg_type = MessageType.COMMAND if content and content.startswith("/") else MessageType.TEXT
        
        return BotMessage(
            message_id=str(msg.message_id),
            content=content,
            message_type=msg_type,
            sender=sender,
            channel=channel,
            timestamp=msg.date.timestamp() if msg.date else 0,
            thread_id=str(msg.message_thread_id) if msg.message_thread_id else None,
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
        if not self._application:
            return None
        
        try:
            from telegram import InlineKeyboardButton, InlineKeyboardMarkup
            
            keyboard = PairingUIBuilder.create_telegram_keyboard(
                user_name=user_name,
                code=code, 
                channel=channel,
                user_id=user_id
            )
            
            message = await self._application.bot.send_message(
                chat_id=owner_user_id,
                text=f"{user_name} wants to chat. Approve access?",
                reply_markup=InlineKeyboardMarkup([
                    [InlineKeyboardButton(**button) for button in row]
                    for row in keyboard["inline_keyboard"]
                ]),
            )
            
            return str(message.message_id)
            
        except Exception as e:
            logger.error(f"Failed to send approval DM: {e}")
            return None
    
    async def reply(self, chat_id: str, text: str) -> None:
        """Reply to a chat/DM with a text message."""
        if not self._application:
            return
        
        try:
            await self._application.bot.send_message(
                chat_id=chat_id,
                text=text
            )
        except Exception as e:
            logger.error(f"Failed to send reply: {e}")

    @property
    def presentation_limits(self) -> "PresentationLimits":
        """Telegram presentation limits (see ``SupportsPresentation``)."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.telegram()

    def truncate_presentation(
        self, presentation: "MessagePresentation"
    ) -> "MessagePresentation":
        """Adapt a portable presentation to Telegram's limits."""
        from praisonaiagents.bots.presentation import adapt_presentation
        return adapt_presentation(presentation, self.presentation_limits)

    async def render_presentation(
        self,
        target: str,
        presentation: "MessagePresentation",
        *,
        thread_id: Optional[str] = None,
    ) -> Optional[str]:
        """Render a portable presentation as a Telegram inline keyboard.

        Implements ``SupportsPresentation``: delegates to
        ``TelegramPresentationRenderer`` (which runs ``adapt_presentation``
        internally), then sends the resulting text + ``reply_markup`` natively.
        Returns the sent message id, or ``None`` if delivery failed.
        """
        if not self._application:
            return None
        try:
            from telegram import (
                InlineKeyboardButton,
                InlineKeyboardMarkup,
                WebAppInfo,
            )
            from ._presentation_renderer import TelegramPresentationRenderer

            def _build_button(btn: Dict[str, Any]) -> "InlineKeyboardButton":
                # The portable renderer emits ``web_app`` as a plain dict, but
                # python-telegram-bot (>=20) requires a ``WebAppInfo`` object.
                web_app = btn.get("web_app")
                if isinstance(web_app, dict):
                    btn = {**btn, "web_app": WebAppInfo(**web_app)}
                return InlineKeyboardButton(**btn)

            rendered = await asyncio.to_thread(
                TelegramPresentationRenderer.render,
                presentation,
                callback_store=getattr(self, "_callback_store", None),
            )
            send_kwargs: Dict[str, Any] = {
                "chat_id": int(target),
                "text": rendered.get("text") or "\u200b",
            }
            if thread_id:
                send_kwargs["message_thread_id"] = int(thread_id)
            reply_markup = rendered.get("reply_markup")
            inline_keyboard = (reply_markup or {}).get("inline_keyboard")
            if inline_keyboard:
                send_kwargs["reply_markup"] = InlineKeyboardMarkup(
                    [
                        [_build_button(btn) for btn in row]
                        for row in inline_keyboard
                    ]
                )
            message = await self._application.bot.send_message(**send_kwargs)
            self._record_sent(send_kwargs["chat_id"], message.message_id, rendered.get("text") or "")
            return str(message.message_id)
        except Exception as e:
            logger.error(f"Failed to render presentation: {e}")
            return None


# Re-exported for back-compat; shared with Discord/Slack (Issue #5962).
_record_passive_group_message = record_passive_group_message


def _resolve_quoted_ref(update, bot: "TelegramBot") -> Optional["QuotedRef"]:
    """Resolve the content a Telegram reply/quote points at (Issue #5223).

    Telegram carries the referenced message on ``reply_to_message`` including
    its text/caption (and, on newer clients, an explicit ``quote`` of the
    selected span) for both peer *and* bot messages, so the referent is
    resolved directly from the inbound update first. When the update carries
    only the id (e.g. the bot's own rich message has no echoed text), the
    bot's sent-message index (Issue #7164) is consulted as a fallback.
    Best-effort: any missing field or error yields ``None`` (degrades to
    today's context-blind behaviour, never drops the turn). Quoted content is
    returned as context only; callers render it as a quoted block, never as a
    control frame.
    """
    try:
        from praisonaiagents.bots.protocols import QuotedRef

        replied = getattr(update.message, "reply_to_message", None)
        # Prefer the explicit quote span the user selected, if present.
        quote = getattr(update.message, "quote", None)
        quoted_text = getattr(quote, "text", "") if quote else ""
        if not quoted_text and replied is not None:
            quoted_text = getattr(replied, "text", "") or getattr(replied, "caption", "") or ""
        ref_id = str(getattr(replied, "message_id", "") or "")
        author_id = getattr(getattr(replied, "from_user", None), "id", None)
        bot_id = getattr(getattr(bot, "_bot_user", None), "user_id", None)
        author = "user"
        if author_id is not None and bot_id and str(author_id) == str(bot_id):
            author = "bot"
        chat_id = getattr(getattr(update.message, "chat", None), "id", None)
        if not quoted_text:
            if author_id is not None and bot_id and author != "bot":
                return None
            quoted_text = getattr(bot, "_sent_messages", {}).get((str(chat_id), ref_id))
            if not quoted_text:
                return None
            author = "bot"
        return QuotedRef(message_id=ref_id, text=quoted_text, author=author)
    except Exception:  # pragma: no cover — defensive
        return None


async def _resolve_delivery_quote(update, bot: "TelegramBot") -> Optional["QuotedRef"]:
    """Attach persisted send provenance without blocking Telegram's event loop."""
    ref = _resolve_quoted_ref(update, bot)
    sources = getattr(bot, "_delivery_sources", None)
    if ref is None or ref.author != "bot" or not ref.message_id or sources is None:
        return ref
    chat_id = getattr(getattr(update.message, "chat", None), "id", None)
    if chat_id is not None:
        try:
            source = await asyncio.to_thread(sources.get, f"{chat_id}:{ref.message_id}")
            if source:
                # Older Core can still resolve and render the ordinary quote.
                ref.source = source
        except Exception:
            logger.debug("Could not look up delivery provenance", exc_info=True)
    return ref


def _is_reply_to_bot(update, bot: "TelegramBot") -> bool:
    """Whether an inbound update replies to one of the bot's own messages.

    Issue #5029: in a ``mention_only`` group the most natural way to continue a
    conversation is to tap "Reply" on the bot's answer without re-typing
    ``@bot``. Telegram carries this as ``message.reply_to_message.from_user`` —
    when that sender is the bot itself the reply is an implicit mention.
    Best-effort: any missing field or error means "not a reply to the bot".
    """
    try:
        replied = getattr(update.message, "reply_to_message", None)
        if replied is None:
            return False
        from_user = getattr(replied, "from_user", None)
        if from_user is None:
            return False
        bot_id = bot._bot_user.user_id if bot._bot_user else None
        return bool(bot_id) and str(from_user.id) == str(bot_id)
    except Exception:  # pragma: no cover — defensive
        return False


def _sticker_placeholder(sticker) -> str:
    """Render a Telegram sticker as turn text, e.g. ``[sticker: 👍 (set: cats)]``."""
    emoji = sticker_label_part(getattr(sticker, "emoji", None), limit=16)
    set_name = sticker_label_part(getattr(sticker, "set_name", None))
    label = emoji or "unknown"
    if set_name:
        label = f"{label} (set: {set_name})"
    return f"[sticker: {label}]"


def _is_static_sticker(sticker) -> bool:
    """True for a static (WEBP) sticker; animated (TGS) and video (WEBM) are not."""
    return (
        sticker is not None
        and getattr(sticker, "is_animated", False) is False
        and getattr(sticker, "is_video", False) is False
    )


async def process_inbound_telegram_message(
    update,  # Telegram Update
    bot: TelegramBot,
    gateway_context: Optional[Dict] = None,
    on_passive: Optional[Callable[[BotMessage], None]] = None,
) -> Optional[BotMessage]:
    """
    Shared security pipeline for processing inbound Telegram messages.
    
    Used by both standalone bot (TelegramBot.handle_message) and 
    gateway polling (_start_telegram_bot_polling) to ensure consistent
    access control enforcement.
    
    Args:
        update: Telegram Update object
        bot: TelegramBot instance with config and security settings
        gateway_context: Optional dict with gateway-specific context
        on_passive: Receives a group message that is only observed, instead of
            it being recorded at once
        
    Returns:
        BotMessage if message passes all security checks, None if dropped
    """
    if not update.message:
        return None
    
    # Extract message text (including audio transcription)
    message_text = None
    if update.message.voice or update.message.audio:
        # Issue #2721: transcribe inbound voice notes. If STT is disabled or
        # transcription fails, fall back to a visible placeholder so the turn
        # still reaches the agent instead of being silently dropped.
        # Only for senders the checks below admit.
        from ._stt import DEFAULT_VOICE_PLACEHOLDER
        user, chat = update.message.from_user, update.message.chat
        if user and is_sender_allowed(bot, user.id, chat.id, user.username):
            message_text = await bot._transcribe_audio(update)
        message_text = message_text or DEFAULT_VOICE_PLACEHOLDER
    elif update.message.text:
        message_text = update.message.text
    elif update.message.photo or update.message.document:
        # Inbound photo/document (Issue #2350): use the caption as the prompt
        # so the message still flows through the security pipeline. The media
        # itself is downloaded and forwarded to the agent's vision capability
        # by the caller via TelegramBot._cache_inbound_telegram_media().
        message_text = update.message.caption or "[Media received]"
    elif getattr(update.message, "sticker", None) is not None:
        # Inbound sticker (Issue #7786): often the whole message. Describe it
        # from Telegram's own metadata so the turn is not silently dropped;
        # static stickers are also cached as an image for the vision path.
        message_text = _sticker_placeholder(update.message.sticker)

    if not message_text:
        return None
    
    # Convert to BotMessage for consistent processing
    message = bot._convert_update_to_message(update, override_text=message_text)

    # Resolve reply/quote context (Issue #5223): when the user taps Reply or
    # quotes an earlier message, attach the referenced content so the agent
    # sees the referent instead of answering context-blind. Best-effort.
    message.quoted = await _resolve_delivery_quote(update, bot)

    # Set channel type for pairing system
    message._channel_type = "telegram"
    media_group_id = getattr(update.message, "media_group_id", None)
    if media_group_id:
        message._inbound_media_group_id = str(media_group_id)

    # Fire message received event (inbound gate: may drop or redact)
    user, chat = message.sender, message.channel
    added_unanswered = False
    if (
        id(update) not in bot._unanswered
        and user
        and chat.channel_type == "dm"
        and is_sender_allowed(bot, user.user_id, chat.channel_id, user.username)
    ):
        bot._unanswered[id(update)] = update.message  # told if a shutdown cuts a slow hook
        added_unanswered = True
    try:
        decision = await bot.afire_message_received(message)
    finally:
        if added_unanswered:
            bot._unanswered.pop(id(update), None)
    if decision.get("drop"):
        logger.debug("Message dropped by MESSAGE_RECEIVED hook")
        return None
    
    # 1. Channel allowlist check
    channel_id = message.channel.channel_id if message.channel else ""
    if not bot.config.is_channel_allowed(channel_id):
        logger.debug(f"Message dropped: channel {channel_id} not in allowed_channels")
        return None
    
    # 2. User allowlist and pairing check
    user_id = message.sender.user_id if message.sender else ""
    is_explicitly_allowed = bot.config.is_explicitly_allowed(user_id)
    
    if not is_explicitly_allowed:
        # Check if bot context is available for pairing system
        if not hasattr(bot, '_bot_context') or bot._bot_context is None:
            # For gateway mode, we need to create bot context on demand
            if not hasattr(bot, '_pairing_store'):
                from ..gateway.pairing import PairingStore
                bot._pairing_store = PairingStore()
            
            bot._bot_context = BotContext(
                config=bot.config,
                pairing_store=bot._pairing_store,
                adapter=bot
            )
        
        user_allowed = await UnknownUserHandler.handle(message, bot._bot_context)
        if not user_allowed:
            logger.debug(f"Message dropped: user {user_id} not allowed by pairing system")
            return None
    
    # A human turn ends the bot chain in this conversation. Done before group
    # policy so an unmentioned message in a mention-only group still resets it
    # (the person interrupted the bots even though no agent turn runs).
    thread_id = getattr(message, "thread_id", None)
    conversation_id = f"{channel_id}:{thread_id}" if channel_id and thread_id else str(channel_id)
    is_bot = bool(getattr(message.sender, "is_bot", False))
    if not is_bot:
        bot.bot_loop_allows(message.sender, conversation_id=conversation_id)

    # 3. Group policy enforcement
    if message.channel and message.channel.channel_type not in ("dm", "private"):
        # This is a group/channel message, check group policies
        # Issue #5962: shared decision so group_policy behaves the same on
        # every channel. A reply to the bot is an implicit mention (#5029).
        bot_username = bot._bot_user.username.lower() if bot._bot_user and bot._bot_user.username else ""
        mention_handle = f"@{bot_username}" if bot_username else ""
        mention = MentionFacts(
            explicit=bool(mention_handle and mention_handle in message.content.lower()),
            reply_to_bot=_is_reply_to_bot(update, bot),
        )
        # For the ack scope, which the standalone and gateway handlers check later.
        message._addresses_bot = mention.explicit or mention.reply_to_bot
        admission = decide_group_admission(
            bot.config,
            chat_type=message.channel.channel_type,
            mention=mention,
            # The bot asked for a tapped answer, so every group policy takes it.
            is_command=(
                message.message_type == MessageType.COMMAND
                or update.update_id in getattr(bot, "_tapped_answers", ())
            ),
        )
        if not admission.admit:
            # Issue #3380: under ``observe`` an unmentioned group message is
            # recorded as passive context (no agent run).
            if admission.observe:
                if on_passive is not None:
                    on_passive(message)
                else:
                    _record_passive_group_message(bot, message)
            logger.debug(f"Message not run in group {channel_id}: {admission.reason_code}")
            return None
    
    # Bot-to-bot loop guard (#5062). A bot-authored message is dropped unless
    # the channel opted into ``allow_bots``; once opted in, the BotLoopGuard
    # breaks a runaway A<->B reply loop. Human senders are a zero-cost no-op.
    # Enforced here in the shared pipeline so the gateway polling path gets the
    # same protection as the standalone adapter.
    if is_bot and not bot.bot_loop_allows(
        message.sender,
        self_bot_id=str(getattr(bot._bot_user, "user_id", "") or "") if getattr(bot, "_bot_user", None) else "",
        conversation_id=conversation_id,
    ):
        logger.debug("Message dropped: bot-authored turn blocked by BotLoopGuard")
        return None

    # All security checks passed
    logger.debug(f"Message security checks passed for user {user_id} in channel {channel_id}")
    return message
