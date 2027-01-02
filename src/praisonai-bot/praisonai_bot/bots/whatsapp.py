"""
WhatsApp Bot implementation for PraisonAI.

Supports two connection modes:

**Cloud API mode** (default, stable, recommended):
    - Uses Meta Graph API with webhook server
    - Requires: WHATSAPP_ACCESS_TOKEN, WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_VERIFY_TOKEN
    - Optional: WHATSAPP_GRAPH_API_VERSION (or graph_api_version=) for another Graph API version

**Web mode** (experimental, token-free):
    - Uses neonize (whatsmeow) for WhatsApp Web protocol
    - QR code scan via Linked Devices — no Meta developer account needed
    - ⚠️ Uses reverse-engineered protocol; your number may be banned

Usage:
    # Cloud API (default)
    bot = WhatsAppBot(token="EAAx...", phone_number_id="123", agent=agent)

    # Web mode (no tokens needed)
    bot = WhatsAppBot(mode="web", agent=agent)
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import itertools
import json
import logging
import os
import re
import time
from pathlib import Path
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
    QuotedRef,
)

from ._failure import failure_reply_text
from ._session import BotSessionManager
from ._rate_limit import RateLimiter
from ._ack import AckReactor
from ._debounce import InboundDebouncer, join_burst, should_debounce_inbound
from ._outbound_resilience import OutboundResilienceMixin
from ._resilience import mark_partial_delivery
from ._channel_access import (
    split_ids, user_key, warn_if_nobody_matches, whatsapp_filter, with_numbers,
)
from ._unknown_user import is_open_channel_sender_allowed, is_web_sender_allowed
from ._webhook_lifecycle import (
    drain_tasks,
    make_app_runner,
    stop_aiohttp_server,
)
from ._whatsapp_web_adapter import jid_text, undump_jid

logger = logging.getLogger(__name__)

# Meta Graph API version. Meta switches a version off about two years after the
# next one is out (developers.facebook.com/docs/graph-api/changelog/versions).
GRAPH_API_VERSION = "v26.0"
GRAPH_API_BASE = f"https://graph.facebook.com/{GRAPH_API_VERSION}"  # the name earlier code imports


def graph_api_base(version: Any = "") -> str:
    """Base URL of the Graph API.

    ``version`` wins over ``WHATSAPP_GRAPH_API_VERSION``, which wins over
    :data:`GRAPH_API_VERSION`. ``v26.0`` and ``26.0`` are both accepted.
    """
    chosen = str(version or os.environ.get("WHATSAPP_GRAPH_API_VERSION") or GRAPH_API_VERSION).strip()
    if not re.fullmatch(r"v?[0-9]+\.[0-9]+", chosen):
        raise ValueError(f"Invalid Graph API version {chosen!r}. Use the form 'v26.0'.")
    return f"https://graph.facebook.com/v{chosen.removeprefix('v')}"


def _tapped_choice(msg: dict) -> tuple[str, str]:
    """The id and the visible title of the button or list row that was tapped.

    ``interactive`` answers a message with buttons or a list. ``button`` answers
    a template with quick-reply buttons. Both are empty for any other kind.
    """
    if msg.get("type") == "button":
        button = msg.get("button") or {}
        return str(button.get("payload") or ""), str(button.get("text") or "")
    interactive = msg.get("interactive") or {}
    choice = interactive.get("button_reply") or interactive.get("list_reply") or {}
    return str(choice.get("id") or ""), str(choice.get("title") or "")


def _jid_bare(jid_str: str) -> str:
    """Extract the bare user part from a JID string (drops server + device)."""
    return jid_str.split("@")[0].split(":")[0] if jid_str else ""


# WhatsApp JID server domains (exact-match, never substring — see #3886).
_LID_DOMAIN = "lid"
_PHONE_DOMAIN = "s.whatsapp.net"


def _jid_domain(jid_str: str) -> str:
    """Return the server domain of a JID (the part after the last ``@``)."""
    return jid_str.rsplit("@", 1)[-1] if jid_str and "@" in jid_str else ""


def _web_quote(ext_text: Any) -> Optional[QuotedRef]:
    """The message a WhatsApp Web reply quotes; the event carries its text."""
    context = getattr(ext_text, "contextInfo", None)
    original = getattr(context, "quotedMessage", None)
    text = (
        getattr(original, "conversation", "")
        or getattr(getattr(original, "extendedTextMessage", None), "text", "")
        or getattr(getattr(original, "imageMessage", None), "caption", "")
    )
    if not isinstance(text, str) or not text.strip():
        return None
    return QuotedRef(message_id=str(getattr(context, "stanzaID", "") or ""), text=text)


class WhatsAppIdentityCanonicalizer:
    """Reconcile WhatsApp LID and phone JID forms to one stable identity.

    WhatsApp addresses the *same* person with two interchangeable JID forms —
    the privacy LID form ``<lid>@lid`` and the phone form
    ``<phone>@s.whatsapp.net`` — and the web bridge can surface either one for
    the same person across messages. Keying identity on the raw form splits one
    user into two principals (Issue #3886), breaking session/memory continuity,
    the DM allowlist match and pairing.

    This canonicalizes any known LID to its phone form using the bridge's own
    LID<->phone mapping (learned from whatsmeow's ``SenderAlt`` alternate-JID
    field). It is deterministic and fail-open: an unknown address is returned
    unchanged, so behaviour is never worse than today.

    Implements :class:`praisonaiagents.gateway.IdentityCanonicalizerProtocol`.
    """

    def __init__(self) -> None:
        # bare LID number -> bare phone number
        self._lid_to_phone: Dict[str, str] = {}

    def learn(self, sender_jid: str, sender_alt_jid: str) -> None:
        """Record a LID<->phone mapping from a message's alternate-JID field.

        whatsmeow supplies the alternate address form (the phone JID when the
        sender arrives as LID, and vice versa) alongside each message. We only
        need the LID->phone direction to canonicalize toward the phone form.
        """
        if not sender_jid or not sender_alt_jid:
            return
        sender_dom = _jid_domain(sender_jid)
        alt_dom = _jid_domain(sender_alt_jid)
        lid_bare = phone_bare = ""
        # Only learn an exact LID<->phone pairing; reject any other domain
        # (e.g. group ``@g.us``) so we never store a bogus identity (#3886).
        if sender_dom == _LID_DOMAIN and alt_dom == _PHONE_DOMAIN:
            lid_bare, phone_bare = _jid_bare(sender_jid), _jid_bare(sender_alt_jid)
        elif sender_dom == _PHONE_DOMAIN and alt_dom == _LID_DOMAIN:
            lid_bare, phone_bare = _jid_bare(sender_alt_jid), _jid_bare(sender_jid)
        if lid_bare and phone_bare:
            self._lid_to_phone[lid_bare] = phone_bare

    def canonicalize(self, platform: str, raw_user_id: str) -> str:
        """Return the phone-form JID for a known LID, else ``raw_user_id``."""
        # Exact-domain match only: a malformed suffix like ``@lid-extra`` must
        # never be treated as a LID and canonicalized (#3886).
        if not raw_user_id or _jid_domain(raw_user_id) != _LID_DOMAIN:
            return raw_user_id
        phone_bare = self._lid_to_phone.get(_jid_bare(raw_user_id))
        if not phone_bare:
            return raw_user_id
        return f"{phone_bare}@{_PHONE_DOMAIN}"


class WhatsAppBot(OutboundResilienceMixin, ChatAdapterMixin, ChatCommandMixin, MessageHookMixin):
    """WhatsApp bot runtime for PraisonAI agents.

    Connects an agent to WhatsApp via the Cloud API, handling messages,
    commands, and providing full bot functionality through a webhook server.

    Example:
        from praisonai_bot.bots import WhatsAppBot
        from praisonaiagents import Agent

        agent = Agent(name="assistant")
        bot = WhatsAppBot(
            token="YOUR_ACCESS_TOKEN",
            phone_number_id="YOUR_PHONE_NUMBER_ID",
            agent=agent,
            verify_token="my-secret-verify-token",
        )

        await bot.start()
    """

    _outbound_platform = "whatsapp"
    #: Reads a chat id that an older version stored (see the gateway's scheduled delivery).
    read_stored_channel_id = staticmethod(undump_jid)

    def __init__(
        self,
        token: str = "",
        phone_number_id: str = "",
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        verify_token: str = "",
        app_secret: str = "",
        webhook_port: int = 8080,
        webhook_path: str = "/webhook",
        mode: str = "cloud",
        creds_dir: Optional[str] = None,
        allowed_numbers: Optional[List[str]] = None,
        allowed_groups: Optional[List[str]] = None,
        respond_to_all: bool = False,
        graph_api_version: str = "",
        **kwargs,
    ):
        # B9: Store extra kwargs for forward compatibility
        self._extra_kwargs = kwargs
        # Mode: "cloud" (default, Meta Cloud API) or "web" (neonize, experimental)
        self._mode = mode.lower().strip()
        if self._mode not in ("cloud", "web"):
            raise ValueError(f"Invalid mode '{self._mode}'. Use 'cloud' or 'web'.")

        self._token = token or os.environ.get("WHATSAPP_ACCESS_TOKEN", "")
        # Web mode never calls the Graph API, so it does not check the version either.
        self._graph_api_base = graph_api_base(graph_api_version) if self._mode == "cloud" else ""
        self._phone_number_id = phone_number_id or os.environ.get("WHATSAPP_PHONE_NUMBER_ID", "")
        self._agent = agent
        self.config = config or BotConfig(token=self._token)
        
        # Initialize allow_silence from config
        self._allow_silence = getattr(self.config, 'allow_silence', False)
        
        self._verify_token = verify_token or os.environ.get("WHATSAPP_VERIFY_TOKEN", "")
        self._app_secret = app_secret or os.environ.get("WHATSAPP_APP_SECRET", "")
        self._webhook_port = webhook_port
        self._webhook_path = webhook_path
        self._creds_dir = creds_dir

        # Message filtering (Web mode).
        # Default: respond only to self-messages (IsFromMe).
        # --respond-to-all opens to everyone.
        # --respond-to / --respond-to-groups whitelist specific senders
        # (in Cloud mode --respond-to adds to the config's allowed_users).
        only = whatsapp_filter({**kwargs, "allowed_numbers": allowed_numbers,
                                "allowed_groups": allowed_groups, "respond_to_all": respond_to_all})
        self._respond_to_all = bool(only["respond_to_all"])
        self._allowed_numbers: set[str] = set()
        self._allowed_groups: set[str] = set()
        # Where the account itself wrote: (sender, chat) -> phone form of that chat, "" for
        # its chat with itself. A config reload judges the runs of these messages by it.
        self._own_messages: Dict[tuple[str, str], str] = {}
        if self._mode == "cloud":
            self.config = with_numbers(self.config, only)
            if only["allowed_groups"]:
                logger.warning("whatsapp: allowed_groups/respond_to_groups apply to Web mode "
                               "only; Cloud mode has no group chats")
        users = self.config.allowed_users or []
        listed = [*split_ids(only["allowed_numbers"]), *users]
        self._allowed_numbers.update(key for n in listed if (key := user_key(n, "whatsapp")))
        warn_if_nobody_matches(listed if self._mode == "web" else users, "whatsapp")
        # A list that is written but names no group stays one: {""} matches none.
        self._allowed_groups.update(only["allowed_groups"] or ())

        self._is_running = False
        self._started_at: Optional[float] = None
        self._bot_user: Optional[BotUser] = None
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session_mgr = build_session_manager(
            self.config,
            platform="whatsapp",
            opened=self._mode == "web" and bool(
                self._respond_to_all or self._allowed_numbers or any(self._allowed_groups)),
            everyone=self._respond_to_all if self._mode == "web" else None,
        )
        self._message_handlers: List[Callable] = []
        self._runner: Any = None
        self._site: Any = None
        self._http_session: Any = None  # Shared aiohttp session for connection pooling
        self._background_tasks: set = set()  # Track background tasks to prevent silent failures
        self._rate_limiter = RateLimiter.for_platform("whatsapp")  # Rate limiting for API calls
        self._ack: AckReactor = AckReactor(
            ack_emoji=self.config.ack_emoji,
            done_emoji=self.config.done_emoji,
            scope=getattr(self.config, "ack_scope", "group-mentions"),
        )
        self._debouncer = InboundDebouncer(debounce_ms=self.config.debounce_ms)
        self._arrivals = itertools.count()  # Order in which messages came in
        self._held_ids: Dict[str, None] = {}  # Latest messages that entered a burst

        # Web mode adapter (lazy initialized)
        self._web_adapter: Any = None

        # LID<->phone identity reconciliation for the web bridge (Issue #3886).
        # WhatsApp surfaces the same person as both "<lid>@lid" and
        # "<phone>@s.whatsapp.net"; canonicalize toward the phone form so
        # session/memory/pairing and the DM allowlist all key on one identity.
        self._identity_canonicalizer = WhatsAppIdentityCanonicalizer()

        # Audio capabilities — inbound speech-to-text (Issue #2721).
        self._stt_enabled: bool = False

        # ChatCommandMixin setup
        self._command_handlers: Dict[str, Callable] = {}
        self._command_info: Dict[str, Dict[str, Any]] = {}

        # Register built-in commands
        self._register_builtins("_session_mgr", with_route=True)

    def enable_stt(self, enabled: bool = True) -> None:
        """Enable inbound speech-to-text transcription (Issue #2721)."""
        self._stt_enabled = enabled

    # ── Properties ──────────────────────────────────────────────────

    @property
    def platform(self) -> str:
        return "whatsapp"

    @property
    def mode(self) -> str:
        """Connection mode: 'cloud' (Meta Cloud API) or 'web' (neonize)."""
        return self._mode

    @property
    def capabilities(self) -> Dict[str, Any]:
        """WhatsApp has limited capabilities."""
        return {
            "live_edit": False,  # WhatsApp doesn't support message editing
            "reactions": False,  # WhatsApp reactions are limited/not available via API
            "typing": False,  # No typing indicator API
            "text_limit": 4096,
            "edit_rate_limit": 0,
            "reaction_rate_limit": 0,
        }

    # ── Message handlers ────────────────────────────────────────────

    def on_command(self, command: str) -> Callable:
        """Decorator to register a command handler."""
        def decorator(func: Callable) -> Callable:
            self.register_command(command, func)
            return func
        return decorator

    # ── Lifecycle ───────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the bot in the configured mode (cloud or web)."""
        if self._mode == "web":
            await self._start_web_mode()
        else:
            await self._start_cloud_mode()

    async def _start_cloud_mode(self) -> None:
        """Start the Cloud API webhook server."""
        try:
            import aiohttp
            from aiohttp import web
        except ImportError:
            raise ImportError("aiohttp is required for WhatsApp bot. Install with: pip install aiohttp")

        app = web.Application()
        app.router.add_get(self._webhook_path, self._handle_verification)
        app.router.add_post(self._webhook_path, self._handle_webhook)
        app.router.add_get("/health", self._handle_health)

        self._runner = make_app_runner(app)
        await self._runner.setup()
        from praisonai_bot.bots.webhook_security import webhook_bind_host

        host = webhook_bind_host(
            self._app_secret, server="WhatsApp webhook", hint="Set WHATSAPP_APP_SECRET"
        )
        self._site = web.TCPSite(self._runner, host, self._webhook_port)

        self._is_running = True
        self._started_at = time.time()
        self._http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        self._bot_user = BotUser(
            user_id=self._phone_number_id,
            username="whatsapp_bot",
            display_name="WhatsApp Bot",
            is_bot=True,
        )

        logger.info(f"WhatsApp webhook server starting on port {self._webhook_port}")
        logger.info(f"Webhook URL: http://{host}:{self._webhook_port}{self._webhook_path}")

        await self._site.start()

        # Keep running until cancelled
        try:
            while self._is_running:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        finally:
            await self.stop()

    async def _start_web_mode(self) -> None:
        """Start in Web mode using neonize (WhatsApp Web protocol).

        ⚠️ EXPERIMENTAL: Uses reverse-engineered protocol.
        """
        import aiohttp
        from ._whatsapp_web_adapter import WhatsAppWebAdapter

        async def _on_web_message(event: Any) -> None:
            """Bridge neonize message events to bot message handling."""
            current_task = asyncio.current_task()
            if current_task is not None:
                self._background_tasks.add(current_task)
            try:
                # Extract message info from neonize event
                info = getattr(event, 'Info', None) or getattr(event, 'info', None)
                msg = getattr(event, 'Message', None) or getattr(event, 'message', None)
                if not info or not msg:
                    return

                # Extract message source fields
                msg_source = getattr(info, 'MessageSource', None) or info
                sender_jid = jid_text(getattr(msg_source, 'Sender', '') or getattr(info, 'sender', ''))
                # ── Identity canonicalization (Issue #3886) ────────────
                # WhatsApp delivers the same person as either "<lid>@lid" or
                # "<phone>@s.whatsapp.net". whatsmeow supplies the alternate
                # form via SenderAlt; learn the LID<->phone mapping and
                # reconcile toward the phone form BEFORE the JID is used for
                # the allowlist, session, memory or pairing keys — otherwise
                # one user splits into two principals.
                sender_alt_jid = jid_text(
                    getattr(msg_source, 'SenderAlt', '')
                    or getattr(info, 'sender_alt', '')
                )
                self._identity_canonicalizer.learn(sender_jid, sender_alt_jid)
                # Keep the original neonize JID protobuf for Chat — this
                # preserves LID routing info needed by send_message.
                chat_jid_obj = getattr(msg_source, 'Chat', None) or getattr(info, 'chat', None)
                chat_jid = jid_text(chat_jid_obj)
                # The account's own messages carry the other form of the chat.
                self._identity_canonicalizer.learn(
                    chat_jid, jid_text(getattr(msg_source, 'RecipientAlt', '')))
                sender_jid = self._identity_canonicalizer.canonicalize(
                    "whatsapp", sender_jid
                )
                msg_id = str(getattr(info, 'ID', '') or getattr(info, 'id', ''))
                raw_ts = getattr(info, 'Timestamp', None)
                if hasattr(raw_ts, 'timestamp'):
                    timestamp = raw_ts.timestamp()
                elif isinstance(raw_ts, (int, float)) and raw_ts > 0:
                    # neonize/Go encodes timestamps as milliseconds (UnixMilli).
                    # Detect: any value > 1e12 is milliseconds, convert to seconds.
                    timestamp = raw_ts / 1000.0 if raw_ts > 1e12 else float(raw_ts)
                else:
                    timestamp = time.time()

                # ── Stale-message guard ────────────────────────────────
                # whatsmeow delivers offline/historical messages as regular
                # MessageEv upon reconnection.  Drop anything older than
                # the moment the adapter actually connected so the bot
                # never replies to old messages.
                connected_at = (
                    self._web_adapter.connected_at
                    if self._web_adapter else self._started_at
                ) or self._started_at or 0
                if timestamp and connected_at and timestamp < connected_at:
                    logger.debug(
                        "Skipping stale message %s (ts=%.1f < connected=%.1f)",
                        msg_id, timestamp, connected_at,
                    )
                    return

                # ── Message filtering ────────────────────────────────
                # Default: self-chat only (user messaging their own number).
                # Expand via allowed_numbers / groups / respond_to_all.
                is_from_me = bool(getattr(msg_source, 'IsFromMe', False))
                is_group = bool(getattr(msg_source, 'IsGroup', False)) or "@g.us" in chat_jid

                # Determine if this is a true self-chat (user→own number).
                # IsFromMe is True for ANY message the user sent in any chat,
                # but self-messaging means sender and chat are the same JID.
                _jid_user = _jid_bare

                # Compare on a canonicalized chat form so an LID-addressed
                # self-chat (sender canonicalized to phone, Chat still raw LID)
                # is not mistaken for an outgoing message and dropped (#3886).
                # chat_jid itself stays raw for reply routing.
                canonical_chat_jid = self._identity_canonicalizer.canonicalize(
                    "whatsapp", chat_jid
                )
                is_self_chat = (
                    is_from_me
                    and not is_group
                    and _jid_user(sender_jid) == _jid_user(canonical_chat_jid)
                )

                sender_num = _jid_user(sender_jid)
                if is_from_me:
                    self._own_messages[sender_jid, chat_jid] = "" if is_self_chat else canonical_chat_jid
                if is_self_chat:
                    pass  # always allow
                elif is_from_me and not self._respond_to_all:
                    # Outgoing message to someone else's chat — NEVER process.
                    # This prevents the bot from responding when the user
                    # sends messages to friends/groups.  Only self-chat
                    # (user → own number) should trigger the bot.
                    logger.debug(
                        "Filtered: outgoing msg %s to chat %s (not self-chat)",
                        msg_id, chat_jid,
                    )
                    return
                # An inbound DM is the sender's own chat, whichever form its JID has.
                elif not is_web_sender_allowed(
                    self, "" if is_from_me else sender_num,  # for its own message, the chat decides
                    canonical_chat_jid if is_group or is_from_me else sender_num,
                ):
                    logger.debug(
                        "Filtered: msg %s (from_me=%s, group=%s, chat=%s)",
                        msg_id, is_from_me, is_group, chat_jid,
                    )
                    return

                # Extract text content
                content = ""
                conversation = getattr(msg, 'conversation', None)
                ext_text = getattr(msg, 'extendedTextMessage', None)
                if conversation:
                    content = str(conversation)
                elif ext_text:
                    content = str(getattr(ext_text, 'text', ''))
                else:
                    content = "[Non-text message received]"

                if not content:
                    return

                # Determine if group
                is_group = "@g.us" in chat_jid
                sender_name = sender_jid.split("@")[0] if sender_jid else "unknown"

                sender = BotUser(
                    user_id=sender_jid,
                    username=sender_name,
                    display_name=sender_name,
                    is_bot=False,
                )
                channel = BotChannel(
                    channel_id=chat_jid,
                    name=f"whatsapp:{chat_jid}",
                    channel_type="group" if is_group else "dm",
                )

                bot_message = BotMessage(
                    message_id=msg_id,
                    content=content,
                    message_type=MessageType.TEXT,
                    sender=sender,
                    channel=channel,
                    timestamp=float(timestamp) if timestamp else time.time(),
                    quoted=_web_quote(ext_text),
                )

                decision = await self.afire_message_received(bot_message)
                if decision.get("drop"):
                    logger.debug("Message dropped by MESSAGE_RECEIVED hook")
                    return
                content = decision.get("content", content)

                # Fire registered message handlers
                for handler in self._message_handlers:
                    try:
                        await handler(bot_message)
                    except Exception as e:
                        logger.error(f"Message handler error: {e}")

                # Check for commands
                text = content.strip()
                if text.startswith("/"):
                    cmd_name = text.split()[0][1:].lower()
                    cmd_handler = self._command_handlers.get(cmd_name)
                    if cmd_handler:
                        try:
                            response = self.command_denial(sender_jid, cmd_name) or await cmd_handler(bot_message)
                            if response:
                                await self._web_send(chat_jid_obj or chat_jid, response)
                        except Exception as e:
                            logger.error(f"Command '{cmd_name}' error: {e}")
                            await self._web_send(chat_jid_obj or chat_jid, f"Error: {e}")
                        return

                # Route to agent
                if self._agent and content:
                    try:
                        response = await self._session_mgr.chat(
                            self._agent, sender_jid, self._with_quote(bot_message, content),
                            chat_id=chat_jid,
                            chat_type=channel.channel_type,
                            user_name=sender_name or "",
                            message_id=msg_id,
                            account=getattr(self.config, "account", "default"),
                        )
                        if response:
                            send_result = await self.afire_message_sending(chat_jid, str(response))
                            if not send_result["cancel"]:
                                await self._web_send(chat_jid_obj or chat_jid, send_result["content"])
                                await self.afire_message_sent(chat_jid, send_result["content"])
                    except Exception as e:
                        logger.error(f"Agent chat error: {e}")
                        await self._web_send(chat_jid_obj or chat_jid, failure_reply_text(e))

            except Exception as e:
                logger.error(f"Web mode message processing error: {e}")
            finally:
                if current_task is not None:
                    self._background_tasks.discard(current_task)

        async def _on_connected() -> None:
            logger.info("WhatsApp Web: connected and ready")

        self._web_adapter = WhatsAppWebAdapter(
            creds_dir=self._creds_dir,
            on_message=_on_web_message,
            on_connected=_on_connected,
        )

        self._is_running = True
        self._started_at = time.time()
        self._http_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30))
        self._bot_user = BotUser(
            user_id="web_user",
            username="whatsapp_web_bot",
            display_name="WhatsApp Web Bot",
            is_bot=True,
        )

        has_session = self._web_adapter.has_saved_session()
        if has_session:
            logger.info("WhatsApp Web: using saved session")
        else:
            logger.info("WhatsApp Web: no saved session — QR code will be displayed")

        try:
            await self._web_adapter.connect()
            # Keep running
            while self._is_running:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
        except KeyboardInterrupt:
            pass
        except Exception as e:
            logger.error(f"WhatsApp Web mode error: {e}")
            raise
        finally:
            # Graceful shutdown: stop the neonize log worker thread to
            # prevent "threading._shutdown" errors on Ctrl+C.
            try:
                from neonize.utils.log import shutdown_log_worker
                shutdown_log_worker()
            except Exception:
                pass
            await self.stop()

    async def _web_send(self, to: Any, text: str) -> None:
        """Send message via Web mode adapter.

        Args:
            to: Recipient — a native neonize JID protobuf (preferred) or
                a JID string as fallback.
            text: Message text.
        """
        if self._web_adapter and self._web_adapter.is_connected:
            from contextlib import nullcontext

            session_mgr = getattr(self, "_session_mgr", None)
            sending = getattr(session_mgr, "sending", None)
            ctx = sending() if callable(sending) else nullcontext()
            if not hasattr(ctx, "__enter__"):
                ctx = nullcontext()
            with ctx:
                await self._web_adapter.send_message(to, text)

    async def drain(self, timeout: float) -> int:
        """Stop accepting new webhook deliveries and let in-flight turns finish."""
        if self._site is not None and self._site is not getattr(self, "_stopped_site", None):
            site = self._site
            await site.stop()
            self._stopped_site = site
        return await drain_tasks(
            self._background_tasks, session_mgr=self._session_mgr, timeout=timeout
        )

    async def stop(self) -> None:
        """Stop the bot (both Cloud and Web modes)."""
        self._is_running = False
        self._debouncer.cancel_all()
        for task in list(self._background_tasks):
            task.cancel()
        # Cloud mode cleanup: stop listening and finish cancelled tasks before
        # runner.cleanup() so cleanup does not block on active requests.
        site = self._site if self._site is not getattr(self, "_stopped_site", None) else None
        runner = self._runner if self._runner is not getattr(self, "_cleaned_runner", None) else None
        await stop_aiohttp_server(site, runner, tasks=self._background_tasks)
        if site is not None:
            self._stopped_site = site
        if runner is not None:
            self._cleaned_runner = runner
        self._background_tasks.clear()
        # Web mode cleanup
        if self._web_adapter:
            adapter, self._web_adapter = self._web_adapter, None
            try:
                await adapter.disconnect()
            except Exception as e:
                logger.warning(f"Web adapter disconnect error: {e}")
        if self._http_session:
            await self._http_session.close()
            self._http_session = None
        logger.info("WhatsApp bot stopped")

    # ── Webhook handlers ────────────────────────────────────────────

    async def _handle_verification(self, request) -> Any:
        """Handle webhook verification (GET request from Meta).

        Meta sends: ?hub.mode=subscribe&hub.verify_token=<token>&hub.challenge=<challenge>
        We must respond with the challenge if the verify_token matches.
        """
        from aiohttp import web

        mode = request.query.get("hub.mode", "")
        token = request.query.get("hub.verify_token", "")
        challenge = request.query.get("hub.challenge", "")

        if mode == "subscribe" and token == self._verify_token:
            logger.info("Webhook verification successful")
            return web.Response(text=challenge, content_type="text/plain")
        else:
            logger.warning(f"Webhook verification failed: mode={mode}")
            return web.Response(status=403, text="Verification failed")

    async def _handle_health(self, request) -> Any:
        """Health check endpoint."""
        from aiohttp import web

        return web.json_response({
            "status": "healthy",
            "platform": "whatsapp",
            "is_running": self._is_running,
            "uptime": int(time.time() - self._started_at) if self._started_at else 0,
        })

    async def _handle_webhook(self, request) -> Any:
        """Handle incoming webhook POST from WhatsApp Cloud API."""
        from aiohttp import web

        try:
            body = await request.read()

            from praisonai_bot.bots.webhook_security import webhooks_require_verification

            if self._app_secret:
                signature = request.headers.get("X-Hub-Signature-256", "")
                if not self._verify_signature(body, signature):
                    logger.warning("Invalid webhook signature")
                    return web.Response(status=403, text="Invalid signature")
            elif webhooks_require_verification():
                logger.warning("Webhook rejected: app secret not configured")
                return web.Response(status=403, text="Webhook verification not configured")

            data = json.loads(body)
        except Exception as e:
            logger.error(f"Failed to parse webhook body: {e}")
            return web.Response(status=400, text="Bad request")

        # Process asynchronously so we respond 200 immediately
        # Track task to prevent silent failures
        task = asyncio.create_task(self._process_webhook_data(data))
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        # Always respond 200 to acknowledge receipt
        return web.Response(status=200, text="OK")

    def _verify_signature(self, body: bytes, signature: str) -> bool:
        """Verify webhook signature using app secret (shared HMAC helper)."""
        from praisonai_bot.bots.webhook_security import verify_hmac

        return verify_hmac(self._app_secret, body, signature, prefix="sha256=")

    async def _process_webhook_data(self, data: dict) -> None:
        """Process webhook data and route to appropriate handler."""
        together: List[List[tuple]] = [[]]  # With debounce on: texts that can join, beside all else in order
        try:
            entry = data.get("entry", [])
            for e in entry:
                changes = e.get("changes", [])
                for change in changes:
                    value = change.get("value", {})
                    messages = value.get("messages", [])
                    contacts = value.get("contacts", [])

                    for msg in messages:
                        contact = contacts[0] if contacts else {}
                        if self.config.debounce_ms > 0:
                            text = (msg.get("text") or {}).get("body") or ""
                            if msg.get("type", "text") == "text" and should_debounce_inbound(text):
                                together.append([(msg, contact, value)])
                            else:
                                together[0].append((msg, contact, value))
                        else:
                            await self._handle_incoming_message(msg, contact, value)
        except Exception as e:
            logger.error(f"Error processing webhook data: {e}")

        async def handle(messages: List[tuple]) -> None:
            for args in messages:
                try:
                    await self._handle_incoming_message(*args)
                except Exception as e:
                    logger.error(f"Error processing webhook data: {e}")

        await asyncio.gather(*map(handle, together))

    async def _handle_incoming_message(
        self, msg: dict, contact: dict, value: dict
    ) -> None:
        """Handle a single incoming WhatsApp message."""
        arrival = next(self._arrivals)
        msg_type = msg.get("type", "text")
        sender_id = msg.get("from", "")
        msg_id = msg.get("id", "")
        timestamp = msg.get("timestamp", "")

        # Before any media download.
        if not is_open_channel_sender_allowed(self, sender_id, sender_id):
            logger.warning("Dropped WhatsApp message from %s: sender not allowed", sender_id)
            return

        # Build sender
        sender = BotUser(
            user_id=sender_id,
            username=sender_id,
            display_name=contact.get("profile", {}).get("name", sender_id),
            is_bot=False,
        )

        # Build channel (WhatsApp is always DM-like)
        channel = BotChannel(
            channel_id=sender_id,
            name=f"whatsapp:{sender_id}",
            channel_type="dm",
        )

        attachments: List[str] = []
        try:
            # Extract message content
            content = ""
            bot_message_type = MessageType.TEXT
            metadata: Dict[str, Any] = {}
            tapped_id, tapped_title = _tapped_choice(msg)
            if msg_type == "text":
                content = msg.get("text", {}).get("body", "")
            elif tapped_id or tapped_title:
                bot_message_type = MessageType.CALLBACK
                metadata = {"callback_id": tapped_id, "callback_title": tapped_title}
                # The renderer writes a command button as ``cmd:/name arguments`` and a
                # quick reply as ``reply:value``, or as ``reply:#digest`` when the value
                # is too long to be sent.
                value = tapped_id.removeprefix("reply:")
                if tapped_id.startswith("cmd:/"):
                    content = tapped_id.removeprefix("cmd:")
                elif value in ("", tapped_title) or re.fullmatch(r"reply:#[0-9a-f]{16}", tapped_id):
                    content = tapped_title
                else:
                    # The title may be cut to 20 characters. The value never is.
                    content = f"{tapped_title} ({value})" if tapped_title else value
            elif msg_type == "image":
                content = msg.get("image", {}).get("caption", "")
                bot_message_type = MessageType.IMAGE
                path = await self._cache_inbound_media(msg.get("image", {}).get("id"), "image")
                if path:
                    attachments.append(path)
                elif not content:
                    content = "[Image received]"
            elif msg_type == "audio":
                content = ""
                bot_message_type = MessageType.AUDIO
                path = await self._cache_inbound_media(msg.get("audio", {}).get("id"), "audio")
                if path:
                    attachments.append(path)
                # Issue #2721: transcribe inbound voice notes and feed the transcript
                # to the agent. On failure/disable, fall back to a visible placeholder
                # (and still forward the cached audio) rather than dropping the turn.
                transcript = None
                if path and self._stt_enabled:
                    from ._stt import resolve_stt_config, transcribe_media_path
                    stt_cfg = resolve_stt_config(self.config)
                    transcript = await asyncio.to_thread(
                        transcribe_media_path,
                        path,
                        language=stt_cfg.language,
                        model=stt_cfg.model,
                    )
                    if transcript and stt_cfg.echo_transcripts:
                        transcript = f"[Voice message]: {transcript}"
                if transcript:
                    content = transcript
                if not content:
                    from ._stt import DEFAULT_VOICE_PLACEHOLDER
                    content = DEFAULT_VOICE_PLACEHOLDER
            elif msg_type == "video":
                content = msg.get("video", {}).get("caption", "")
                bot_message_type = MessageType.VIDEO
                path = await self._cache_inbound_media(msg.get("video", {}).get("id"), "video")
                if path:
                    attachments.append(path)
                elif not content:
                    content = "[Video received]"
            elif msg_type == "document":
                content = msg.get("document", {}).get("caption", "")
                bot_message_type = MessageType.FILE
                path = await self._cache_inbound_media(
                    msg.get("document", {}).get("id"),
                    "document",
                    filename=msg.get("document", {}).get("filename"),
                )
                if path:
                    attachments.append(path)
                elif not content:
                    content = "[Document received]"
            elif msg_type == "sticker":
                # Often the whole message. A static one is a WEBP image (Issue #7786).
                sticker = msg.get("sticker", {})
                content = "[sticker]"
                bot_message_type = MessageType.STICKER
                if not sticker.get("animated"):
                    path = await self._cache_inbound_media(sticker.get("id"), "image", filename="sticker.webp")
                    if path:
                        attachments.append(path)
            elif msg_type == "location":
                loc = msg.get("location", {})
                content = f"Location: {loc.get('latitude', 0)}, {loc.get('longitude', 0)}"
                bot_message_type = MessageType.LOCATION
            elif msg_type == "reaction":
                content = msg.get("reaction", {}).get("emoji", "")
                bot_message_type = MessageType.REACTION
            else:
                content = f"[{msg_type} message received]"

            bot_message = BotMessage(
                message_id=msg_id,
                content=content,
                message_type=bot_message_type,
                sender=sender,
                channel=channel,
                timestamp=float(timestamp) if timestamp else time.time(),
                metadata=metadata,
            )
            # A Cloud API reply names the message it answers, never its text.
            context = msg.get("context") or {}
            quoted_text = getattr(self, "_sent_messages", {}).get((sender_id, str(context.get("id"))))
            if quoted_text:
                bot_message.quoted = QuotedRef(
                    message_id=str(context["id"]), text=quoted_text,
                    author="user" if context.get("from") == sender_id else "bot",
                )

            decision = await self.afire_message_received(bot_message)
            if decision.get("drop"):
                logger.debug("Message dropped by MESSAGE_RECEIVED hook")
                return
            content = decision.get("content", content)
            self._record_sent(sender_id, msg_id, content)

            # Fire registered message handlers (e.g., gateway routing)
            for handler in self._message_handlers:
                try:
                    await handler(bot_message)
                except Exception as e:
                    logger.error(f"Message handler error: {e}")

            # Check for commands
            text = content.strip()
            if text.startswith("/"):
                cmd_name = text.split()[0][1:].lower()
                handler = self._command_handlers.get(cmd_name)
                if handler:
                    try:
                        response = self.command_denial(sender_id, cmd_name) or await handler(bot_message)
                        if response:
                            await self.send_message(sender_id, response)
                    except Exception as e:
                        logger.error(f"Command '{cmd_name}' error: {e}")
                        await self.send_message(sender_id, f"Error: {e}")
                    return
                # A button for a command that nobody registered: the agent gets its title.
                content = tapped_title or content

            # Route to agent
            if self._agent and (content or attachments):
                hold = self.config.debounce_ms > 0 and should_debounce_inbound(
                    content, has_media=bool(attachments) or msg_type != "text"
                )
                if hold and msg_id:
                    # A turn records only the id of its burst's last message, so a
                    # redelivered one would run again, or take a new text down with it.
                    if msg_id in self._held_ids:
                        return
                    self._held_ids[msg_id] = None
                    if len(self._held_ids) > 1024:
                        del self._held_ids[next(iter(self._held_ids))]
                async def _wa_react(emoji, **kw):
                    try:
                        await self.send_reaction(sender_id, msg_id, emoji)
                    except Exception:
                        pass
                async def _wa_unreact(emoji, **kw):
                    try:
                        # WhatsApp doesn't have unreact, send empty reaction to clear
                        await self.send_reaction(sender_id, msg_id, "")
                    except Exception:
                        pass
                async def _start_ack():
                    # Ack reaction - show processing indicator
                    # (scope-gated: quiet on ambient group chatter)
                    if self._ack.enabled and self._ack.should_ack_message(bot_message):
                        return await self._ack.ack(react_fn=_wa_react)
                    return None

                held: List[str] = []
                try:
                    # Quoted before a burst is merged, so each message keeps its referent.
                    prompt = self._with_quote(bot_message, content)
                    if hold:
                        # Side by side: a slow reaction must not keep a text out of its burst.
                        ack_ctx, batch = await asyncio.gather(
                            _start_ack(),
                            join_burst(
                                self._debouncer, self._session_mgr, (sender_id,), prompt,
                                item=(arrival, prompt, msg_id),
                                user_id=sender_id, chat_id=sender_id, message_id=msg_id,
                                account=getattr(self.config, "account", "default"),
                            ),
                        )
                        if batch is None:
                            # A later message of the burst carries this text in its turn.
                            if ack_ctx:
                                await self._ack.clear(ack_ctx, unreact_fn=_wa_unreact)
                            return
                        # A slow message handler may have let a later text pass.
                        items = sorted(batch.items)
                        prompt = "\n".join(text for _, text, _ in items)
                        held = [held_id for *_, held_id in items]
                    else:
                        ack_ctx = await _start_ack()
                    response = await self._session_mgr.chat(
                        self._agent, sender_id, prompt,
                        chat_id=sender_id,
                        chat_type="dm",
                        user_name=sender.display_name or "",
                        message_id=msg_id,
                        account=getattr(self.config, "account", "default"),
                        attachments=attachments or None,
                    )
                    if response:
                        send_result = await self.afire_message_sending(sender_id, str(response))
                        if not send_result["cancel"]:
                            await self.send_message(sender_id, send_result["content"])
                            await self._maybe_send_voice_reply(
                                sender_id, send_result["content"], inbound_was_voice=msg_type == "audio",
                            )
                            await self.afire_message_sent(sender_id, send_result["content"])
                            # Done reaction - show completion
                            if ack_ctx:
                                await self._ack.done(ack_ctx, react_fn=_wa_react, unreact_fn=_wa_unreact)
                except Exception as e:
                    logger.error(f"Agent chat error: {e}")
                    # Like without debounce, a message delivered again after this may retry.
                    for held_id in held:
                        self._held_ids.pop(held_id, None)
                    await self.send_message(sender_id, failure_reply_text(e))
        finally:
            # Cached inbound media belongs to one message, including commands
            # and messages interrupted before the agent starts.
            for path in attachments:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    pass

    # ── Sending messages ────────────────────────────────────────────

    async def _maybe_send_voice_reply(self, to: str, text: str, *, inbound_was_voice: bool = False) -> None:
        """Send ``text`` as a WhatsApp voice message per the ``voice`` policy (Cloud API)."""
        from ._tts import audio_mime_type, deliver_voice_reply
        from .media import split_media_from_output

        async def _send(path: str) -> None:
            import aiohttp

            async def _post(endpoint: str, **body: Any) -> dict:
                async with self._http_session.post(
                    f"{self._graph_api_base}/{self._phone_number_id}/{endpoint}",
                    headers={"Authorization": f"Bearer {self._token}"},
                    timeout=aiohttp.ClientTimeout(total=30), **body,
                ) as resp:
                    result = await resp.json()
                    if "error" in result:
                        raise RuntimeError(f"WhatsApp voice reply error: {result['error']}")
                    return result

            with open(path, "rb") as clip:
                form = aiohttp.FormData({"messaging_product": "whatsapp"})
                form.add_field("file", clip.read(), filename=os.path.basename(path),
                               content_type=audio_mime_type(path))
            media = await _post("media", data=form)
            await self._rate_limiter.acquire(to)
            await _post("messages", json={
                "messaging_product": "whatsapp", "to": to, "type": "audio", "audio": {"id": media["id"]},
            })

        await deliver_voice_reply(
            split_media_from_output(text)["text"], self.config, _send, inbound_was_voice=inbound_was_voice,
        )

    async def send_message(
        self,
        to: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> BotMessage:
        """Send a text message via WhatsApp Web or the Cloud API, by mode."""
        text = content if isinstance(content, str) else json.dumps(content)

        # Split long messages (WhatsApp limit: 4096 chars)
        max_len = self.config.max_message_length
        chunks = [text[i:i + max_len] for i in range(0, len(text), max_len)]

        sent_msg = None
        if getattr(self, "_mode", "cloud") == "web":
            for idx, chunk in enumerate(chunks):
                remainder = "".join(chunks[idx:]) if idx > 0 else text
                await self._rate_limiter.acquire(to)

                async def _send_chunk(chunk_text: str = chunk) -> str:
                    # The adapter logs a failed send and returns no id.
                    sent_id = self._web_adapter and await self._web_adapter.send_message(to, chunk_text)
                    if not sent_id:
                        raise RuntimeError("WhatsApp Web did not send the message (see the log)")
                    return sent_id

                try:
                    msg_id = await self.deliver_outbound(
                        _send_chunk,
                        channel_id=to,
                        reply_text=remainder,
                        reply_to=reply_to if idx == 0 else None,
                    )
                except Exception as exc:
                    if idx > 0:
                        marked = mark_partial_delivery(exc)
                        if marked is not exc:
                            raise marked from exc
                    raise
                sent_msg = BotMessage(
                    message_id=msg_id, content=chunk, message_type=MessageType.TEXT,
                    sender=self._bot_user, channel=BotChannel(channel_id=to, channel_type="dm"),
                )
            return sent_msg or BotMessage(content=text)

        try:
            import aiohttp
        except ImportError:
            raise ImportError("aiohttp is required for WhatsApp bot")

        for idx, chunk in enumerate(chunks):
            remainder = "".join(chunks[idx:]) if idx > 0 else text
            url = f"{self._graph_api_base}/{self._phone_number_id}/messages"
            headers = {
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            }
            payload = {
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"body": chunk},
            }

            # Add reply context if provided (only on the first chunk)
            if reply_to and idx == 0:
                payload["context"] = {"message_id": reply_to}

            # Rate limit before sending
            await self._rate_limiter.acquire(to)

            async def _post_chunk(chunk_text: str = chunk) -> dict:
                # Surface HTTP errors so the durable wrapper can retry transient
                # failures (5xx / rate-limit / network) instead of dropping the
                # reply. A returned ``{"error": ...}`` body is raised so the same
                # retry/DLQ path applies.
                async with self._http_session.post(
                    url, headers=headers, json=payload,
                    timeout=aiohttp.ClientTimeout(total=10),
                ) as resp:
                    result = await resp.json()
                    if isinstance(result, dict) and "error" in result:
                        raise RuntimeError(f"WhatsApp send error: {result['error']}")
                    return result

            # Durable delivery: retry transient failures with backoff and park
            # the unsent remainder in the outbound DLQ on permanent failure.
            try:
                result = await self.deliver_outbound(
                    _post_chunk,
                    channel_id=to,
                    reply_text=remainder,
                    reply_to=reply_to if idx == 0 else None,
                )
            except Exception as exc:
                if idx > 0:
                    marked = mark_partial_delivery(exc)
                    if marked is not exc:
                        raise marked from exc
                raise
            msg_id = result.get("messages", [{}])[0].get("id", "")
            self._record_sent(to.lstrip("+"), msg_id, chunk)
            sent_msg = BotMessage(
                message_id=msg_id,
                content=chunk,
                message_type=MessageType.TEXT,
                sender=self._bot_user,
                channel=BotChannel(channel_id=to, channel_type="dm"),
            )

        return sent_msg or BotMessage(content=text)

    @property
    def presentation_limits(self) -> "PresentationLimits":
        """WhatsApp presentation limits (see ``SupportsPresentation``)."""
        from praisonaiagents.bots.presentation import PresentationLimits
        return PresentationLimits.whatsapp()

    def truncate_presentation(
        self, presentation: "MessagePresentation"
    ) -> "MessagePresentation":
        """Adapt a portable presentation to WhatsApp's limits."""
        from praisonaiagents.bots.presentation import adapt_presentation
        return adapt_presentation(presentation, self.presentation_limits)

    async def render_presentation(
        self,
        target: str,
        presentation: "MessagePresentation",
    ) -> Optional[str]:
        """Render a portable presentation as a WhatsApp interactive message.

        Implements ``SupportsPresentation``: delegates to
        ``WhatsAppPresentationRenderer`` (which runs ``adapt_presentation``
        internally) to produce a native interactive ``button``/``list`` payload,
        then sends it via the Cloud API. When the presentation has no
        interactive content, falls back to a plain text send. Returns the sent
        message id, or ``None`` if delivery failed.
        """
        try:
            import aiohttp
        except ImportError:
            return None

        from ._presentation_renderer import WhatsAppPresentationRenderer

        # Rendering is pure/local: a failure here is a renderer bug, not a
        # delivery failure, so keep it isolated and return None gracefully.
        try:
            rendered = WhatsAppPresentationRenderer.render(presentation)
        except Exception as e:
            logger.error(f"Failed to render WhatsApp presentation: {e}")
            return None

        interactive = rendered.get("interactive")
        if not interactive:
            # No native interactive content — send as plain text. send_message
            # applies its own durable-delivery contract (propagating permanent
            # failures) so we don't swallow delivery errors here.
            msg = await self.send_message(target, rendered.get("text") or "\u200b")
            return msg.message_id or None

        url = f"{self._graph_api_base}/{self._phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": target,
            "type": "interactive",
            "interactive": interactive,
        }

        await self._rate_limiter.acquire(target)

        async def _post() -> dict:
            async with self._http_session.post(
                url, headers=headers, json=payload,
                timeout=aiohttp.ClientTimeout(total=10),
            ) as resp:
                result = await resp.json()
                if isinstance(result, dict) and "error" in result:
                    raise RuntimeError(
                        f"WhatsApp interactive send error: {result['error']}"
                    )
                return result

        # Durable delivery: let permanent failures propagate (parity with
        # send_message) so callers never treat an undelivered interactive
        # message as successfully sent.
        result = await self.deliver_outbound(
            _post,
            channel_id=target,
            reply_text=rendered.get("text") or "",
        )
        msg_id = result.get("messages", [{}])[0].get("id", "") or None
        self._record_sent(target.lstrip("+"), msg_id, rendered.get("text") or "")
        return msg_id

    async def _cache_inbound_media(
        self, media_id: Optional[str], kind: str, filename: Optional[str] = None
    ) -> Optional[str]:
        """Download WhatsApp media by id and cache a validated local path.

        Returns the cached file path, or ``None`` when media handling is
        disabled, the id is missing, or download/validation fails. The agent's
        vision capability acts on the returned path (Issue #2350).
        """
        from ._media import resolve_max_inbound_media_bytes
        # Core BotConfig has no media field; the operator's
        # max_inbound_media_bytes (including 0 to disable) is carried through
        # config.metadata. Defaults to the shared cap so inbound media is
        # enabled by default (Issue #2350).
        max_bytes = resolve_max_inbound_media_bytes(self.config)
        if not media_id or not max_bytes or max_bytes <= 0:
            return None
        try:
            data = await self._download_media(media_id, max_bytes=max_bytes)
        except Exception as e:
            logger.warning("Failed to download WhatsApp media %s: %s", media_id, e)
            return None
        if not data:
            return None
        try:
            from ._media import cache_inbound_media
            return cache_inbound_media(
                data, kind=kind, max_bytes=max_bytes, filename=filename
            )
        except Exception as e:
            logger.warning("Inbound media validation failed (%s): %s", kind, e)
            return None

    async def _download_media(
        self, media_id: str, max_bytes: Optional[int] = None
    ) -> Optional[bytes]:
        """Resolve a WhatsApp media id to a download URL and fetch its bytes.

        ``max_bytes``, when set, bounds both the declared media size and the
        actual read so an oversized attachment is rejected before the full
        payload is buffered in memory.
        """
        try:
            import aiohttp
        except ImportError:
            raise ImportError("aiohttp is required for WhatsApp bot")
        headers = {"Authorization": f"Bearer {self._token}"}
        # Step 1: resolve the media id to a temporary download URL.
        meta_url = f"{self._graph_api_base}/{media_id}"
        async with self._http_session.get(
            meta_url, headers=headers, timeout=aiohttp.ClientTimeout(total=15)
        ) as resp:
            if resp.status != 200:
                # A non-200 body is a Graph error (auth/expiry/etc.), not media
                # metadata. Don't treat it as a download descriptor.
                logger.warning(
                    "WhatsApp media %s metadata request failed: HTTP %s",
                    media_id, resp.status,
                )
                return None
            meta = await resp.json()
        download_url = meta.get("url")
        if not download_url:
            logger.warning("WhatsApp media %s has no download url", media_id)
            return None
        # Reject up front when the metadata already declares an oversized file.
        if max_bytes and max_bytes > 0:
            declared = meta.get("file_size")
            try:
                if declared is not None and int(declared) > max_bytes:
                    logger.warning(
                        "WhatsApp media %s exceeds %s bytes (declared %s)",
                        media_id, max_bytes, declared,
                    )
                    return None
            except (TypeError, ValueError):
                pass
        # Step 2: fetch the media bytes (Graph download URLs require the token).
        async with self._http_session.get(
            download_url, headers=headers, timeout=aiohttp.ClientTimeout(total=30)
        ) as resp:
            if resp.status != 200:
                logger.warning(
                    "WhatsApp media %s download failed: HTTP %s", media_id, resp.status
                )
                return None
            if not max_bytes or max_bytes <= 0:
                return await resp.read()
            # Bounded read: stop one byte past the cap so an oversized stream
            # is rejected without buffering the whole payload.
            from ._media import read_body

            data = await read_body(resp.content, max_bytes)
            if len(data) > max_bytes:
                logger.warning(
                    "WhatsApp media %s exceeds %s bytes", media_id, max_bytes
                )
                return None
            return data

    async def send_template(
        self,
        to: str,
        template_name: str,
        language: str = "en_US",
        components: Optional[List[Dict[str, Any]]] = None,
    ) -> BotMessage:
        """Send a template message via WhatsApp Cloud API."""
        try:
            import aiohttp
        except ImportError:
            raise ImportError("aiohttp is required for WhatsApp bot")

        url = f"{self._graph_api_base}/{self._phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "template",
            "template": {
                "name": template_name,
                "language": {"code": language},
            },
        }
        if components:
            payload["template"]["components"] = components

        # Rate limit before sending
        await self._rate_limiter.acquire(to)

        async with self._http_session.post(url, headers=headers, json=payload,
                                           timeout=aiohttp.ClientTimeout(total=10)) as resp:
            result = await resp.json()
        if "error" in result:
            # Raised like send_message(): a refused template never went out.
            raise RuntimeError(f"WhatsApp template error: {result['error']}")
        return BotMessage(
            message_id=result.get("messages", [{}])[0].get("id", ""),
            content=f"[Template: {template_name}]",
            sender=self._bot_user,
            channel=BotChannel(channel_id=to, channel_type="dm"),
        )

    async def send_reaction(self, to: str, message_id: str, emoji: str) -> None:
        """Send a reaction to a message."""
        try:
            import aiohttp
        except ImportError:
            return

        url = f"{self._graph_api_base}/{self._phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": to,
            "type": "reaction",
            "reaction": {"message_id": message_id, "emoji": emoji},
        }

        try:
            async with self._http_session.post(url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    await resp.json()
        except Exception as e:
            logger.error(f"Failed to send reaction: {e}")

    async def mark_as_read(self, message_id: str) -> None:
        """Mark a message as read."""
        try:
            import aiohttp
        except ImportError:
            return

        url = f"{self._graph_api_base}/{self._phone_number_id}/messages"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
        }

        try:
            async with self._http_session.post(url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    await resp.json()
        except Exception as e:
            logger.error(f"Failed to mark as read: {e}")

    # ── Convenience ─────────────────────────────────────────────────

    async def edit_message(self, channel_id: str, message_id: str, content: Union[str, Dict[str, Any]]) -> BotMessage:
        """WhatsApp doesn't support editing messages. Send a new one instead."""
        return await self.send_message(channel_id, content)

    async def delete_message(self, channel_id: str, message_id: str) -> bool:
        """WhatsApp doesn't support deleting sent messages."""
        return False

    async def send_typing(self, channel_id: str) -> None:
        """WhatsApp doesn't have a typing indicator API."""
        pass
    
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """WhatsApp reactions are not fully supported via API."""
        return False
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """WhatsApp reactions are not fully supported via API."""
        return False

    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user info (limited in WhatsApp API)."""
        return BotUser(user_id=user_id, username=user_id)

    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel info (WhatsApp is DM-only)."""
        return BotChannel(channel_id=channel_id, channel_type="dm")

    async def probe(self):
        """Test WhatsApp Cloud API connectivity."""
        from praisonaiagents.bots import ProbeResult
        started = time.time()
        if self._mode == "web":
            return ProbeResult(ok=True, platform="whatsapp", elapsed_ms=0.0, details={"mode": "web"})
        try:
            from contextlib import nullcontext

            import aiohttp
            url = f"{self._graph_api_base}/{self._phone_number_id}"
            headers = {"Authorization": f"Bearer {self._token}"}
            session = self._http_session
            timeout = aiohttp.ClientTimeout(total=10)
            # Preflight creates an adapter without starting its webhook server.
            # Health checks on a running adapter must keep its session open.
            client = nullcontext(session) if session is not None else aiohttp.ClientSession()
            async with client as http:
                async with http.get(url, headers=headers, timeout=timeout) as resp:
                    elapsed = (time.time() - started) * 1000
                    if resp.status == 200:
                        data = await resp.json()
                        return ProbeResult(
                            ok=True, platform="whatsapp", elapsed_ms=elapsed,
                            bot_username=data.get("display_phone_number", self._phone_number_id),
                            details={"phone_number_id": self._phone_number_id, "verified_name": data.get("verified_name")},
                        )
                    text = await resp.text()
                    if resp.status == 403 and re.search(r'"code"\s*:\s*(10|2\d\d)\b', text):
                        # Meta's codes for a missing permission. Sending needs only
                        # whatsapp_business_messaging; reading the number needs more.
                        return ProbeResult(
                            ok=True, platform="whatsapp", elapsed_ms=elapsed,
                            details={"phone_number_id": self._phone_number_id, "warnings": [
                                "The token may not read the phone number (whatsapp_business_management), "
                                "so the check could not confirm it"]},
                        )
                    return ProbeResult(ok=False, platform="whatsapp", elapsed_ms=elapsed, error=f"HTTP {resp.status}: {text[:200]}")
        except Exception as e:
            return ProbeResult(ok=False, platform="whatsapp", elapsed_ms=(time.time() - started) * 1000, error=str(e))

    async def health(self):
        """Get detailed health status of the WhatsApp bot."""
        from praisonaiagents.bots import HealthResult
        probe_result = await self.probe()
        uptime = (time.time() - self._started_at) if self._started_at else None
        session_count = len(self._session_mgr._histories) if hasattr(self._session_mgr, '_histories') else 0
        # Surface passive inbound liveness + in-flight runs so a reachable-but-
        # deaf WhatsApp receive path is subject to the stale-socket check rather
        # than reported HEALTHY forever (seeded from start time until the first
        # inbound message refreshes it via fire_message_received/_note_inbound).
        last_inbound = getattr(self, '_last_inbound_activity', None)
        if last_inbound is None:
            last_inbound = self._started_at
        return HealthResult(
            ok=self._is_running and probe_result.ok, platform="whatsapp",
            is_running=self._is_running, uptime_seconds=uptime,
            probe=probe_result, sessions=session_count,
            error=probe_result.error if not probe_result.ok else None,
            last_activity=last_inbound,
            last_run_progress=self._resolve_run_progress(),
            active_runs=self._active_run_count(),
        )
