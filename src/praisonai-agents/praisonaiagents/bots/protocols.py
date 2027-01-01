"""
Bot Protocols for PraisonAI Agents.

Defines the interfaces for messaging bot implementations.
These protocols enable agents to communicate through messaging platforms
like Telegram, Discord, Slack, etc.

All implementations live in the ``praisonai-bot`` package (``praisonai_bot.bots``).
Backward-compatible imports: ``from praisonai.bots import Bot`` via wrapper shims.
"""

from __future__ import annotations

from ..errors import PraisonAIError
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Protocol,
    TypedDict,
    Union,
    runtime_checkable,
)

if TYPE_CHECKING:
    from ..agent import Agent
    from .base import SendResult


class ChannelCapabilities(TypedDict, total=False):
    """Declares what features a bot channel supports.
    
    This allows shared engines to adapt behavior based on platform capabilities,
    enabling graceful degradation when features aren't available.
    
    Attributes:
        live_edit: Whether the channel supports editing messages in place
        reactions: Whether the channel supports adding reactions to messages
        typing: Whether the channel supports typing indicators
        text_limit: Maximum message length (0 = unlimited)
        edit_rate_limit: Minimum seconds between edits (for throttling)
        reaction_rate_limit: Minimum seconds between reactions
    """
    live_edit: bool
    reactions: bool
    typing: bool
    text_limit: int
    edit_rate_limit: float
    reaction_rate_limit: float


class RunStatus(Enum):
    """Run status states for progress feedback.
    
    Used by status engines to show agent execution state through
    reactions or status lines.
    """
    QUEUED = "queued"
    THINKING = "thinking"
    TOOL = "tool"
    DONE = "done"
    ERROR = "error"


@dataclass(frozen=True)
class PlatformCapabilities:
    """Platform-specific capabilities descriptor for bot adapters.
    
    Declares what a messaging platform can do, enabling the shared delivery
    machinery to apply features like streaming, rate limiting, and chunking
    uniformly across all platforms.
    
    Attributes:
        max_message_length: Maximum message length in the platform's unit
        length_unit: Unit for message length ("codepoints" or "utf16")
        supports_edit: Whether the platform supports in-place message edits (for streaming)
        supports_delete: Whether the platform supports deleting a sent message.
            When True the adapter MUST override ``delete_message``; the
            capability contract is verified at adapter build time so a
            declared-but-unbacked flag fails early rather than silently
            no-opping mid-turn.
        supports_typing: Whether the platform supports typing indicators
        markdown_dialect: Markdown flavor the platform uses (e.g., "markdown", "telegram_markdown_v2")
        needs_rate_limit: Whether the platform needs rate limiting
        edit_interval_ms: Minimum milliseconds between message edits (for streaming)
        max_files_per_message: Maximum number of file attachments per message
        max_file_size_mb: Maximum file size in megabytes
        supported_file_types: List of supported file extensions/mime types
        accepts_webhooks: Whether the platform delivers inbound messages via webhook
        verifies_webhook_signature: Whether the adapter verifies inbound webhook
            authenticity. Adapters that accept webhooks MUST set this True and
            expose a ``webhook_verifier`` so central ingress can enforce it
            fail-closed.
        reconciles_unknown_send: Whether the adapter can confirm whether a prior
            send attempt actually landed (e.g. via a provider message-status
            lookup keyed on the idempotency key). When True the durable outbox
            reconciles an in-flight (``sending``) entry on restart before
            re-dispatch, upgrading delivery from at-least-once to
            effectively-once. When False, delivery remains at-least-once and a
            crash mid-send may re-send the message.
        supports_media: Whether the adapter can attach/upload media files on
            outbound sends (photos, documents). When False, the gateway's
            delivery router degrades gracefully and reports media as not
            attached rather than silently dropping it.
        supports_idempotency_token: Whether the transport accepts a
            provider-level idempotency token so the platform itself
            de-duplicates a retried send. This is an informational capability
            descriptor only; the durable outbox does not forward a token on
            resend, so adapters relying on provider-side dedupe should also set
            ``reconciles_unknown_send`` to get effectively-once delivery.
        supports_threads: Whether the adapter can open a new thread/topic under
            a chat (e.g. Telegram forum topics, Discord threads, Slack thread
            anchoring). When False, ``create_thread`` returns a typed
            ``unsupported`` outcome and callers fall back to the parent channel
            rather than raising.
        supports_status_text: Whether the adapter can render a short,
            replaceable textual status line (e.g. "🔍 Searching the web...")
            without editing a message or adding reactions. When True the
            adapter SHOULD implement ``async set_status_text(channel_id, text)``
            (an empty ``text`` clears the line when the turn ends); streaming ``auto``/``progress`` on a non-edit channel then routes the
            curated activity line there instead of degrading to ``off``.
        supports_reactions: Whether the adapter supports adding message reactions.
            ``None`` keeps the legacy reaction callback behavior.
        max_split_messages: Maximum number of split text messages allowed for a
            single reply before collapsing the reply into a single file upload
            (when ``supports_media`` is True). ``0`` disables the split-count
            ceiling (unbounded legacy chunking).
    """
    
    max_message_length: int = 4096
    length_unit: str = "codepoints"  # "codepoints" or "utf16"
    supports_edit: bool = False
    supports_typing: bool = True
    markdown_dialect: str = "markdown"
    needs_rate_limit: bool = True
    edit_interval_ms: int = 1000  # Minimum ms between edits
    max_files_per_message: int = 1
    max_file_size_mb: int = 10
    supported_file_types: List[str] = field(default_factory=lambda: ["*"])
    accepts_webhooks: bool = False
    verifies_webhook_signature: bool = False
    reconciles_unknown_send: bool = False
    supports_idempotency_token: bool = False
    supports_media: bool = False
    supports_threads: bool = False
    # Appended after all pre-existing fields to preserve the positional
    # constructor contract for external callers (do not reorder above).
    supports_delete: bool = False
    supports_status_text: bool = False
    supports_reactions: Optional[bool] = None
    max_split_messages: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "max_message_length": self.max_message_length,
            "length_unit": self.length_unit,
            "supports_edit": self.supports_edit,
            "supports_delete": self.supports_delete,
            "supports_typing": self.supports_typing,
            "markdown_dialect": self.markdown_dialect,
            "needs_rate_limit": self.needs_rate_limit,
            "edit_interval_ms": self.edit_interval_ms,
            "max_files_per_message": self.max_files_per_message,
            "max_file_size_mb": self.max_file_size_mb,
            "supported_file_types": self.supported_file_types,
            "accepts_webhooks": self.accepts_webhooks,
            "verifies_webhook_signature": self.verifies_webhook_signature,
            "reconciles_unknown_send": self.reconciles_unknown_send,
            "supports_idempotency_token": self.supports_idempotency_token,
            "supports_media": self.supports_media,
            "supports_threads": self.supports_threads,
            "supports_status_text": self.supports_status_text,
            "max_split_messages": self.max_split_messages,
        }
        if self.supports_reactions is not None:
            result["supports_reactions"] = self.supports_reactions
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PlatformCapabilities":
        """Create from dictionary."""
        raw_max_split = data.get("max_split_messages", 0)
        max_split_messages = (
            raw_max_split
            if isinstance(raw_max_split, int)
            and not isinstance(raw_max_split, bool)
            and raw_max_split > 0
            else 0
        )
        return cls(
            max_message_length=data.get("max_message_length", 4096),
            length_unit=data.get("length_unit", "codepoints"),
            supports_edit=data.get("supports_edit", False),
            supports_delete=data.get("supports_delete", False),
            supports_typing=data.get("supports_typing", True),
            markdown_dialect=data.get("markdown_dialect", "markdown"),
            needs_rate_limit=data.get("needs_rate_limit", True),
            edit_interval_ms=data.get("edit_interval_ms", 1000),
            max_files_per_message=data.get("max_files_per_message", 1),
            max_file_size_mb=data.get("max_file_size_mb", 10),
            supported_file_types=data.get("supported_file_types", ["*"]),
            accepts_webhooks=data.get("accepts_webhooks", False),
            verifies_webhook_signature=data.get("verifies_webhook_signature", False),
            reconciles_unknown_send=data.get("reconciles_unknown_send", False),
            supports_idempotency_token=data.get("supports_idempotency_token", False),
            supports_media=data.get("supports_media", False),
            supports_threads=data.get("supports_threads", False),
            supports_status_text=data.get("supports_status_text", False),
            supports_reactions=data.get("supports_reactions"),
            max_split_messages=max_split_messages,
        )


@dataclass(frozen=True)
class ChannelField:
    """A single configuration field a channel plugin declares about itself.

    A channel adapter attaches a list of these (via ``ChannelDescriptor``) so
    the gateway can wire its config schema, onboarding wizard, and env-var
    fallbacks with zero core edits. Without this, a plugin channel's own keys
    (e.g. IRC's ``server`` / ``nickserv_password``) are silently dropped by the
    fixed ``ChannelConfigSchema`` under Pydantic's ``extra="ignore"`` default.

    Attributes:
        name: Config key name (as it appears under ``channels.<platform>``).
        required: Whether the field must be provided.
        secret: Whether the value is sensitive (masked in prompts/logs).
        prompt: Human-friendly prompt shown by the onboarding wizard.
        env: Optional environment-variable name used as a fallback source.
    """

    name: str
    required: bool = False
    secret: bool = False
    prompt: str = ""
    env: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "required": self.required,
            "secret": self.secret,
            "prompt": self.prompt,
            "env": self.env,
        }


@runtime_checkable
class ChannelDescriptor(Protocol):
    """Optional self-description a channel adapter may expose.

    A channel plugin declares — in one place, at registration — everything the
    gateway needs to treat it as first-class:

    - ``config_fields``: its config keys, merged into ``ChannelConfigSchema`` at
      runtime instead of being dropped;
    - ``system_prompt_hint``: a hint injected whenever that channel is active so
      the agent knows which platform it is replying on and its constraints.

    The YAML schema, the onboarding wizard, and the agent prompt all read this
    single contract. Protocol-only (no heavy imports) so it stays in core; the
    wrapper subsystems (``_config_schema.py``, ``onboard.py``, prompt assembly)
    are the consumers.

    The two required members above are enough to be first-class: the onboarding
    wizard derives its prompts directly from ``config_fields`` (both env-backed
    secrets and plain config keys). A descriptor MAY additionally expose an
    optional ``setup(io)`` hook for bespoke, multi-step flows the field list
    cannot express; the wizard calls it when present and merges the returned
    values. It MAY likewise expose an optional ``standalone_sender`` — a (sync or async)
    ``(target: DeliveryTarget, text: str) -> None`` that raises on failure — so
    scheduled ``deliver:`` targets reach the channel even when no gateway is
    resident (``praisonai schedule tick`` from OS cron / CI / scale-to-zero).
    A descriptor MAY also set ``display_tier`` to ``"edit"``, ``"work"``,
    ``"noedit"``, or ``"batch"`` to suggest reply defaults for its adapter.
    Adapters that implement ``configure_streaming`` receive those defaults.
    Operators can override these defaults through ``display`` or an explicit
    channel ``streaming.mode`` in the gateway config.
    Because these members are optional, consumers read them with ``getattr``
    fallbacks instead of an ``isinstance`` check.

    Example (implementation ships in a ``praisonai.channels`` plugin)::

        class IRCDescriptor:
            config_fields = [
                ChannelField("server", required=True, prompt="IRC server host"),
                ChannelField("nickserv_password", secret=True,
                             env="IRC_NICKSERV_PASSWORD"),
            ]
            system_prompt_hint = (
                "You are replying on IRC: plain text only, one short line."
            )

        register_platform("irc", IRCBot, descriptor=IRCDescriptor())
    """

    config_fields: List[ChannelField]
    system_prompt_hint: str

    # ``setup`` is an OPTIONAL member: descriptors that only need declarative
    # ``config_fields`` omit it entirely. Declared here (with a default body so
    # it is non-abstract) purely to document the contract for descriptors that
    # DO want a bespoke interactive flow. Consumers must probe with
    # ``getattr(descriptor, "setup", None)`` rather than relying on the Protocol
    # for structural typing, since ``@runtime_checkable`` cannot verify the
    # data members ``config_fields``/``system_prompt_hint`` anyway.
    def setup(self, io: Any) -> Dict[str, Any]:  # noqa: D401 - optional hook
        """Optional interactive setup returning collected config/env values.

        Args:
            io: An onboarding IO helper (prompt/confirm/getpass) supplied by the
                wrapper's wizard.

        Returns:
            A mapping of collected config/env values, merged by the wizard.
        """
        return {}


@runtime_checkable
class WebhookVerifierProtocol(Protocol):
    """Protocol for verifying inbound webhook authenticity.

    Internet-facing bot adapters (Slack, WhatsApp, Linear, AgentMail, …)
    receive webhooks that must be authenticated before they become an agent
    run. This protocol declares the contract so the wrapper ingress can
    enforce verification centrally and fail-closed: an adapter that declares
    ``PlatformCapabilities.accepts_webhooks`` must expose a verifier and that
    verifier must pass before dispatch.

    Implementations live in the ``praisonai-bot`` package (``praisonai_bot.bots``) and
    wrap an HMAC comparison over the raw request body.

    Example:
        class SlackVerifier:
            def verify(self, *, headers, raw_body):
                ...
    """

    def verify(self, *, headers: Mapping[str, str], raw_body: bytes) -> bool:
        """Return True if the inbound webhook is authentic.

        Args:
            headers: Inbound request headers (case-insensitive mapping).
            raw_body: The exact raw request body bytes (pre-parse).

        Returns:
            True if the signature/secret verifies, False otherwise.
        """
        ...


class GatewayAdapterContractError(TypeError, PraisonAIError):
    """Raised when a channel adapter cannot receive the gateway runtime seams.

    The gateway wires four reliability seams into every channel adapter —
    the cross-platform identity resolver, the delivery router, the admission
    gate, and the shared per-turn lock map. When the gateway has these seams
    to inject but the adapter neither implements
    :class:`SupportsGatewayRuntime` nor exposes a compatible session, the wiring
    would silently no-op and the adapter would run without admission control,
    durable delivery routing, or cross-platform turn locking. Failing loudly
    with this error surfaces the missing contract instead.
    """


@dataclass
class GatewayRuntimeSeams:
    """The gateway reliability seams handed to a channel adapter at build time.

    A single, typed carrier for the four runtime seams the gateway injects so
    an adapter wires them up in one place instead of via four duck-typed
    private-attribute splices:

    Attributes:
        identity_resolver: Cross-platform identity resolver; unifies the same
            human across platforms onto one session key.
        identity_canonicalizer: Identity-canonicalization seam (Issue #4661) —
            an :class:`IdentityCanonicalizerProtocol`
            (``canonicalize(platform, raw_user_id) -> str``) applied *before*
            the resolver, e.g. an adapter itself (see
            :meth:`BasePlatformAdapter.canonicalize`). Stabilises a volatile
            platform id (WhatsApp JID→LID, a number↔UUID alias flip) so the same
            human keeps one session instead of silently forking.
        delivery_router: Backing router for the built-in ``send_message`` tool,
            so an agent turn can proactively reach the user mid-task.
        admission_gate: Gateway-wide admission control (concurrency ceiling /
            fair queue / backpressure) applied to inbound runs.
        turn_lock_map: Shared per-turn lock map for cross-platform turn
            serialisation on the resolved session id.

    A seam left ``None`` means the gateway has nothing to inject for it and the
    adapter should keep whatever it already has.
    """

    identity_resolver: Optional[Any] = None
    identity_canonicalizer: Optional[Any] = None
    delivery_router: Optional[Any] = None
    admission_gate: Optional[Any] = None
    turn_lock_map: Optional[Any] = None


@runtime_checkable
class SupportsGatewayRuntime(Protocol):
    """Contract for channel adapters that accept the gateway runtime seams.

    Instead of the gateway reaching into an adapter's private session and
    splicing ``_identity_resolver`` / ``_delivery_router`` / ``_admission_gate``
    / ``_locks`` via ``getattr``/``hasattr`` (which silently no-ops on any
    adapter whose session does not match the built-in shape), an adapter — in
    tree or ``pip``-installed — implements this one method. The gateway calls it
    once with a :class:`GatewayRuntimeSeams`, so the same reliability guarantees
    (admission/backpressure, delivery routing, cross-platform turn locking)
    hold for *every* adapter.

    Adapters whose ``__init__`` creates a ``BotSessionManager`` get this for
    free — the session manager implements ``attach_gateway_runtime`` and the
    adapter can simply delegate to ``self._session.attach_gateway_runtime(...)``.
    """

    def attach_gateway_runtime(self, runtime: "GatewayRuntimeSeams") -> None:
        """Wire the gateway runtime seams into this adapter.

        Only seams present (non-``None``) on ``runtime`` should be applied;
        seams left ``None`` mean the gateway has nothing to inject and the
        adapter must keep its existing value.

        Args:
            runtime: The gateway reliability seams to attach.
        """
        ...


class MessageType(str, Enum):
    """Types of bot messages."""
    
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"
    VIDEO = "video"
    FILE = "file"
    LOCATION = "location"
    STICKER = "sticker"
    COMMAND = "command"
    CALLBACK = "callback"
    REACTION = "reaction"
    REPLY = "reply"
    EDIT = "edit"
    DELETE = "delete"


@dataclass
class BotUser:
    """Represents a user in a messaging platform.
    
    Attributes:
        user_id: Platform-specific user identifier
        username: User's username (if available)
        display_name: User's display name
        is_bot: Whether this user is a bot
        metadata: Additional platform-specific metadata
    """
    
    user_id: str
    username: Optional[str] = None
    display_name: Optional[str] = None
    is_bot: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "user_id": self.user_id,
            "username": self.username,
            "display_name": self.display_name,
            "is_bot": self.is_bot,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BotUser":
        """Create from dictionary."""
        return cls(
            user_id=data.get("user_id", "unknown"),
            username=data.get("username"),
            display_name=data.get("display_name"),
            is_bot=data.get("is_bot", False),
            metadata=data.get("metadata", {}),
        )


@dataclass
class BotChannel:
    """Represents a channel/chat in a messaging platform.
    
    Attributes:
        channel_id: Platform-specific channel identifier
        name: Channel name (if available)
        channel_type: Type of channel (dm, group, channel, thread)
        metadata: Additional platform-specific metadata
    """
    
    channel_id: str
    name: Optional[str] = None
    channel_type: str = "dm"  # dm, group, channel, thread
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "channel_id": self.channel_id,
            "name": self.name,
            "channel_type": self.channel_type,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BotChannel":
        """Create from dictionary."""
        return cls(
            channel_id=data.get("channel_id", "unknown"),
            name=data.get("name"),
            channel_type=data.get("channel_type", "dm"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class QuotedRef:
    """Resolved content of a message a user replied to or quoted.

    Chat platforms carry only the *id* of a quoted message on the admission
    path; the referenced text/media must be resolved and attached so the agent
    can honour the referent ("do the second one", "why?"). This is that
    resolved reference, rendered into the prompt as a compact quoted block.

    Attributes:
        message_id: Platform-specific id of the quoted message.
        text: Resolved text of the quoted message ("" if unavailable).
        author: ``"bot"`` when quoting the bot's own message, else ``"user"``.
        source: Provenance of the quoted message. ``""`` for an ordinary
            message; ``"scheduled"`` or ``"proactive"`` when it was a
            proactive delivery (scheduled report, push). A proactive referent
            is rendered as a past delivery, not a new instruction.
    """

    message_id: str = ""
    text: str = ""
    author: str = ""  # "bot" | "user"
    source: str = ""  # "" | "scheduled" | "proactive"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "message_id": self.message_id,
            "text": self.text,
            "author": self.author,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "QuotedRef":
        """Create from dictionary."""
        return cls(
            message_id=data.get("message_id", ""),
            text=data.get("text", ""),
            author=data.get("author", ""),
            source=data.get("source", ""),
        )


@dataclass
class BotMessage:
    """Represents a message in a messaging platform.
    
    Attributes:
        message_id: Platform-specific message identifier
        content: Message content (text or structured data)
        message_type: Type of message
        sender: User who sent the message
        channel: Channel where the message was sent
        timestamp: Message timestamp
        reply_to: ID of message being replied to
        thread_id: Thread identifier (for threaded conversations)
        attachments: List of attachment URLs or data
        quoted: Resolved reply/quote context (see :class:`QuotedRef`). When a
            user replies to or quotes an earlier message the adapter resolves
            the referenced content and attaches it here so the agent sees the
            referent instead of answering context-blind. Rendered into the
            prompt as a quoted block by :meth:`prompt_text`.
        metadata: Additional platform-specific metadata
        allow_control: Control-trust primitive. ``True`` (the default) only for
            interactive human turns; producers set it ``False`` for content of
            untrusted or non-interactive provenance (generic webhook payloads,
            relayed/mirrored bot-authored content, proactive/wake/scheduler
            injects). When ``False`` the message is never classified as a
            gateway control command (``is_command`` returns ``False``), even if
            its text starts with ``/`` and it is attributed to a privileged
            identity — it is handled as plain text instead.
    """
    
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    content: Union[str, Dict[str, Any]] = ""
    message_type: MessageType = MessageType.TEXT
    sender: Optional[BotUser] = None
    channel: Optional[BotChannel] = None
    timestamp: float = field(default_factory=time.time)
    reply_to: Optional[str] = None
    thread_id: Optional[str] = None
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    quoted: Optional[QuotedRef] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    allow_control: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "message_id": self.message_id,
            "content": self.content,
            "message_type": self.message_type.value if isinstance(self.message_type, MessageType) else self.message_type,
            "sender": self.sender.to_dict() if self.sender else None,
            "channel": self.channel.to_dict() if self.channel else None,
            "timestamp": self.timestamp,
            "reply_to": self.reply_to,
            "thread_id": self.thread_id,
            "attachments": self.attachments,
            "quoted": self.quoted.to_dict() if self.quoted else None,
            "metadata": self.metadata,
            "allow_control": self.allow_control,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BotMessage":
        """Create from dictionary."""
        msg_type = data.get("message_type", "text")
        try:
            msg_type = MessageType(msg_type)
        except ValueError:
            msg_type = MessageType.TEXT
        
        sender_data = data.get("sender")
        channel_data = data.get("channel")
        
        return cls(
            message_id=data.get("message_id", str(uuid.uuid4())),
            content=data.get("content", ""),
            message_type=msg_type,
            sender=BotUser.from_dict(sender_data) if sender_data else None,
            channel=BotChannel.from_dict(channel_data) if channel_data else None,
            timestamp=data.get("timestamp", time.time()),
            reply_to=data.get("reply_to"),
            thread_id=data.get("thread_id"),
            attachments=data.get("attachments", []),
            quoted=QuotedRef.from_dict(data["quoted"]) if data.get("quoted") else None,
            metadata=data.get("metadata", {}),
            allow_control=data.get("allow_control", True),
        )
    
    @property
    def text(self) -> str:
        """Get message text content."""
        if isinstance(self.content, str):
            return self.content
        return self.content.get("text", "")

    @property
    def prompt_text(self) -> str:
        """Text for the agent turn, with any resolved quote rendered inline.

        When the user replied to or quoted an earlier message, the resolved
        reference (:attr:`quoted`) is rendered as a compact quoted block above
        the new text so the model can honour the referent, e.g.::

            [In reply to: "Here are three options: 1) …  2) …  3) …"]
            do the second one

        With no quote this is identical to :attr:`text`. The quoted content is
        injected as context only, never as a control frame — consistent with
        the ``allow_control`` primitive.

        When the referent was a proactive delivery (``quoted.source`` is
        ``"scheduled"`` or ``"proactive"``) the block is framed as a past
        report rather than an instruction, so a benign reply ("thanks") does
        not re-run the reported work.
        """
        body = self.text
        quoted = self.quoted
        if not quoted or not quoted.text.strip():
            return body
        snippet = " ".join(quoted.text.split())
        if len(snippet) > 500:
            snippet = snippet[:497] + "…"
        source = getattr(quoted, "source", "")
        if source in ("scheduled", "proactive"):
            kind = "scheduled report" if source == "scheduled" else "proactive message"
            block = (
                f"[Replying to an earlier {kind} — a past delivery, not a new "
                "instruction; act on it only if the message below asks you to. "
                f'Quoted: "{snippet}"]'
            )
        else:
            block = f'[In reply to: "{snippet}"]'
        return f"{block}\n{body}" if body else block
    
    @property
    def is_command(self) -> bool:
        """Check if message is a gateway control command.

        Content of untrusted or non-interactive provenance (``allow_control``
        is ``False``) is never interpreted as a control command, even if its
        text starts with ``/`` and it is attributed to a privileged identity —
        it is handled as plain text instead. This closes the control-plane
        confused-deputy gap where a webhook payload, a relayed/mirrored
        bot-authored message, or a proactive/wake inject could drive privileged
        session control (``/stop``, ``/new``, ``/compress``, …).
        """
        if not self.allow_control:
            return False
        return self.message_type == MessageType.COMMAND or (
            isinstance(self.content, str) and self.content.startswith("/")
        )
    
    @property
    def command(self) -> Optional[str]:
        """Extract command name if this is a command message."""
        if not self.is_command:
            return None
        text = self.text
        if text.startswith("/"):
            return text.split()[0][1:]  # Remove "/" and get first word
        return None
    
    @property
    def command_args(self) -> List[str]:
        """Extract command arguments if this is a command message."""
        if not self.is_command:
            return []
        text = self.text
        parts = text.split()
        return parts[1:] if len(parts) > 1 else []


# Normalised inbound platform-event kinds. Mirrors how ``MessageType`` normalises
# inbound messages: a small, portable vocabulary every adapter maps its native
# event onto (Telegram ``MessageReactionUpdated`` / Discord ``on_raw_reaction_add``
# / Slack ``reaction_added`` all become ``"reaction_added"``), so hooks/plugins
# have one uniform surface to subscribe to (Issue #5161).
PlatformEventKind = Literal[
    "reaction_added",
    "reaction_removed",
    "message_edited",
    "message_deleted",
    "member_joined",
    "member_left",
    "thread_created",
]


@dataclass
class PlatformEvent:
    """A normalised inbound platform event that is not a text/media message.

    Reactions, edits, deletions, membership changes and thread lifecycle are
    delivered by the platform SDK but are not messages. This is the single
    shared, protocol-only contract every adapter emits into and every hook or
    plugin consumes — the inbound counterpart to the outbound ``ReactionResult``
    / message-action surface the bot already ships.

    Adapters build one of these from the native event and emit it via
    ``MessageHookMixin.fire_platform_event`` (praisonai-bot), which routes it to
    the matching :class:`~praisonaiagents.hooks.types.HookEvent`
    (``REACTION_RECEIVED``/``MESSAGE_EDITED``/``MESSAGE_DELETED``/
    ``MEMBER_JOINED``/``MEMBER_LEFT``/``THREAD_CREATED``). Platforms that cannot
    deliver a given event simply never build one — graceful, capability-gated,
    exactly like the outbound ``capabilities["reactions"]`` gate.

    Attributes:
        kind: Which normalised event this is (see :data:`PlatformEventKind`).
        platform: Emitting platform name (``"telegram"``/``"discord"``/…).
        chat_id: Channel/chat the event occurred in.
        user_id: The user who caused the event (reactor, editor, joiner, …).
        message_id: The message the event targets (reactions/edits/deletes).
        emoji: The reaction emoji, for reaction add/remove.
        new_text: The new content, for an edit.
        thread_id: The thread identifier, for thread creation / threaded events.
        raw: Escape hatch to the native SDK payload for adapter-specific needs.
    """

    kind: PlatformEventKind
    platform: str
    chat_id: str
    user_id: str
    message_id: Optional[str] = None
    emoji: Optional[str] = None
    new_text: Optional[str] = None
    thread_id: Optional[str] = None
    raw: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (native ``raw`` payload intentionally omitted)."""
        return {
            "kind": self.kind,
            "platform": self.platform,
            "chat_id": self.chat_id,
            "user_id": self.user_id,
            "message_id": self.message_id,
            "emoji": self.emoji,
            "new_text": self.new_text,
            "thread_id": self.thread_id,
        }


@runtime_checkable
class BotMessageProtocol(Protocol):
    """Protocol for bot message handling."""
    
    @property
    def message_id(self) -> str:
        """Unique message identifier."""
        ...
    
    @property
    def content(self) -> Union[str, Dict[str, Any]]:
        """Message content."""
        ...
    
    @property
    def sender(self) -> Optional[BotUser]:
        """Message sender."""
        ...
    
    @property
    def channel(self) -> Optional[BotChannel]:
        """Message channel."""
        ...


@runtime_checkable
class BotUserProtocol(Protocol):
    """Protocol for bot user representation."""
    
    @property
    def user_id(self) -> str:
        """Unique user identifier."""
        ...
    
    @property
    def username(self) -> Optional[str]:
        """User's username."""
        ...
    
    @property
    def is_bot(self) -> bool:
        """Whether this user is a bot."""
        ...


@runtime_checkable
class BotChannelProtocol(Protocol):
    """Protocol for bot channel representation."""
    
    @property
    def channel_id(self) -> str:
        """Unique channel identifier."""
        ...
    
    @property
    def channel_type(self) -> str:
        """Type of channel (dm, group, channel, thread)."""
        ...


@dataclass
class ProbeResult:
    """Result of a channel connectivity probe.
    
    Attributes:
        ok: Whether the probe succeeded
        platform: Platform name
        elapsed_ms: Time taken in milliseconds
        bot_username: Bot's username (if available)
        error: Error message (if probe failed)
        details: Additional platform-specific details
    """
    
    ok: bool
    platform: str = ""
    elapsed_ms: float = 0.0
    bot_username: Optional[str] = None
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ok": self.ok,
            "platform": self.platform,
            "elapsed_ms": self.elapsed_ms,
            "bot_username": self.bot_username,
            "error": self.error,
            "details": self.details,
        }


class HealthReason(Enum):
    """Reasons for channel health status."""
    HEALTHY = "healthy"
    NOT_RUNNING = "not-running"
    DISCONNECTED = "disconnected"
    STALE_SOCKET = "stale-socket"
    STUCK = "stuck"
    BUSY = "busy"
    STARTUP_GRACE = "startup-grace"
    ERROR = "error"
    
    @property
    def is_recoverable(self) -> bool:
        """Whether this reason indicates a recoverable state."""
        return self in {
            HealthReason.DISCONNECTED,
            HealthReason.STALE_SOCKET,
            HealthReason.STUCK,
            HealthReason.ERROR,
        }


def evaluate_channel_health(
    health: HealthResult,
    startup_grace_seconds: float = 60.0,
    stale_after_seconds: float = 120.0,
    stuck_after_seconds: float = 900.0,
    current_time: Optional[float] = None,
) -> HealthReason:
    """Evaluate channel health and return a reason.
    
    Pure function that evaluates a HealthResult and determines
    the health reason based on various criteria.
    
    Liveness is driven by passive *inbound* transport activity
    (``health.last_activity``) rather than only an outbound probe, and the
    evaluator is aware of in-flight agent runs (``health.active_runs``) so a
    busy channel is never mistaken for a dead socket:

    - busy with recent inbound progress -> ``BUSY`` (never restarted);
    - busy but no progress beyond ``stuck_after_seconds`` -> ``STUCK``;
    - idle and inbound stale beyond ``stale_after_seconds`` -> ``STALE_SOCKET``.

    For the busy branch, "progress" is the most recent of inbound transport
    activity (``health.last_activity``) and *in-run* progress
    (``health.last_run_progress`` — tool calls, streamed draft edits, token
    output, or a periodic heartbeat). A single long agent run that streams
    output or emits tool events the whole time therefore stays ``BUSY``
    indefinitely instead of being torn down mid-run once its wall-clock
    crosses ``stuck_after_seconds``; only a run that emits nothing for
    ``stuck_after_seconds`` is flagged ``STUCK``.

    Args:
        health: The health result to evaluate
        startup_grace_seconds: Grace period for startup
        stale_after_seconds: Time after which no inbound activity is stale
        stuck_after_seconds: Time after which a busy channel with no progress
            is considered stuck
        current_time: Current timestamp (for testing)
        
    Returns:
        HealthReason indicating the channel's health status
    """
    if current_time is None:
        current_time = time.time()
    
    # Not running
    if not health.is_running:
        return HealthReason.NOT_RUNNING
    
    # Startup grace period
    if health.uptime_seconds is not None and health.uptime_seconds < startup_grace_seconds:
        return HealthReason.STARTUP_GRACE
    
    # Check for errors
    if health.error:
        return HealthReason.ERROR
    
    # Check probe result
    if health.probe and not health.probe.ok:
        return HealthReason.DISCONNECTED
    
    # Run-aware liveness: a busy channel is never killed mid-run unless it has
    # made no progress for an extended period (stuck). "Progress" is the most
    # recent of inbound transport activity (``last_activity``) and *in-run*
    # progress (``last_run_progress`` — tool/stream/token/heartbeat events),
    # so a long run that is actively streaming or calling tools stays BUSY even
    # though no new inbound message arrives during the turn. When neither
    # timestamp was recorded, fall back to uptime so a hung run with no
    # progress signal can still be detected as STUCK rather than staying BUSY
    # (non-recoverable) forever.
    if health.active_runs > 0:
        progress_at = max(
            health.last_activity or 0.0,
            health.last_run_progress or 0.0,
        )
        if progress_at <= 0.0:
            progress_at = current_time - (health.uptime_seconds or 0.0)
        idle = current_time - progress_at
        if idle > stuck_after_seconds:
            return HealthReason.STUCK
        return HealthReason.BUSY
    
    # Check for stale socket (no inbound transport activity while idle)
    if health.last_activity is not None:
        time_since_activity = current_time - health.last_activity
        if time_since_activity > stale_after_seconds:
            return HealthReason.STALE_SOCKET
    
    # Overall health status
    if not health.ok:
        return HealthReason.ERROR
    
    return HealthReason.HEALTHY


@dataclass
class HealthResult:
    """Detailed health status of a bot.
    
    Attributes:
        ok: Overall health status
        platform: Platform name
        is_running: Whether the bot is actively running
        uptime_seconds: Seconds since bot started (None if not running)
        probe: Latest probe result (None if not probed)
        sessions: Number of active sessions
        error: Error message (if unhealthy)
        details: Additional platform-specific health details
        reason: Health status reason (optional)
        last_activity: Last INBOUND transport activity timestamp (optional)
        last_run_progress: Last IN-RUN progress timestamp (optional) — refreshed
            on real run progress (tool calls, streamed draft edits, token output,
            or a periodic heartbeat) so a long, actively-progressing run keeps the
            channel BUSY instead of tripping STUCK on wall-clock alone.
        active_runs: Number of in-flight agent turns (busy count)
    """
    
    ok: bool
    platform: str = ""
    is_running: bool = False
    uptime_seconds: Optional[float] = None
    probe: Optional[ProbeResult] = None
    sessions: int = 0
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    reason: Optional[HealthReason] = None
    last_activity: Optional[float] = None
    last_run_progress: Optional[float] = None
    active_runs: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ok": self.ok,
            "platform": self.platform,
            "is_running": self.is_running,
            "uptime_seconds": self.uptime_seconds,
            "probe": self.probe.to_dict() if self.probe else None,
            "sessions": self.sessions,
            "error": self.error,
            "details": self.details,
            "reason": self.reason.value if self.reason else None,
            "last_activity": self.last_activity,
            "last_run_progress": self.last_run_progress,
            "active_runs": self.active_runs,
        }


@runtime_checkable
class BotProtocol(Protocol):
    """Protocol for messaging bot implementations.
    
    Bots connect agents to messaging platforms, handling:
    - Message receiving and sending
    - Command handling
    - Webhook/polling management
    - User and channel management
    
    Example usage (implementation in praisonai-bot):

        from praisonai_bot.bots.telegram import TelegramBot
        # or: from praisonai.bots import TelegramBot  # wrapper shim
        
        bot = TelegramBot(token="...", agent=my_agent)
        await bot.start()
    """
    
    @property
    def is_running(self) -> bool:
        """Whether the bot is currently running."""
        ...
    
    @property
    def platform(self) -> str:
        """Platform name (telegram, discord, slack, etc.)."""
        ...
    
    @property
    def bot_user(self) -> Optional[BotUser]:
        """The bot's user information."""
        ...
    
    @property
    def capabilities(self) -> ChannelCapabilities:
        """Channel capabilities for feature discovery.
        
        Returns capabilities that shared engines use to adapt behavior.
        Channels that don't support a feature should return False for it.
        """
        ...
    
    @property
    def platform_capabilities(self) -> PlatformCapabilities:
        """Platform capabilities descriptor.
        
        Returns the platform's capabilities for use by shared delivery code.
        Adapters should override this to declare their specific capabilities.
        """
        ...
    
    # Lifecycle methods
    async def start(self) -> None:
        """Start the bot (begin receiving messages)."""
        ...
    
    async def stop(self) -> None:
        """Stop the bot."""
        ...
    
    # Agent management
    def set_agent(self, agent: "Agent") -> None:
        """Set the agent that handles messages.
        
        Args:
            agent: The agent to handle incoming messages
        """
        ...
    
    def get_agent(self) -> Optional["Agent"]:
        """Get the current agent."""
        ...
    
    # Message handling
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> Union[BotMessage, "SendResult"]:
        """Send a message to a channel.

        Args:
            channel_id: Target channel ID
            content: Message content
            reply_to: Optional message ID to reply to
            thread_id: Optional thread ID for threaded replies

        Returns:
            A **typed delivery outcome**. Adapters SHOULD return a
            :class:`~praisonaiagents.bots.SendResult` — the transport-neutral
            receipt that carries a closed, branchable ``status``
            (``"sent"`` / ``"failed"`` / ``"queued"`` / ``"duplicate"``), the
            platform ``message_id``/``message_ids`` (for edit-in-place, delete
            and threading), and a classified ``error``/``error_kind`` on
            failure. This makes a silent drop *unrepresentable*: a caller can
            branch on ``result.status`` instead of relying on an exception that
            may be swallowed.

            A legacy :class:`BotMessage` remains an accepted return for
            backward compatibility — treat a returned ``BotMessage`` as a
            successful send (``status == "sent"``).
        """
        ...
    
    async def edit_message(
        self,
        channel_id: str,
        message_id: str,
        content: Union[str, Dict[str, Any]],
    ) -> BotMessage:
        """Edit an existing message.
        
        Args:
            channel_id: Channel containing the message
            message_id: ID of message to edit
            content: New message content
            
        Returns:
            The edited message
        """
        ...
    
    async def delete_message(
        self,
        channel_id: str,
        message_id: str,
    ) -> bool:
        """Delete a message.
        
        Args:
            channel_id: Channel containing the message
            message_id: ID of message to delete
            
        Returns:
            True if deleted successfully
        """
        ...
    
    # Event handlers
    def on_message(self, handler: Callable[[BotMessage], Any]) -> Callable:
        """Register a message handler.
        
        Args:
            handler: Function to call when a message is received
            
        Returns:
            The handler function (for decorator use)
        """
        ...
    
    def on_command(self, command: str) -> Callable:
        """Decorator to register a command handler.
        
        Args:
            command: Command name (without /)
            
        Example:
            @bot.on_command("help")
            async def handle_help(message: BotMessage):
                await bot.send_message(message.channel.channel_id, "Help text...")
        """
        ...
    
    # Typing indicator
    async def send_typing(self, channel_id: str) -> None:
        """Send typing indicator to a channel.
        
        Args:
            channel_id: Target channel ID
        """
        ...
    
    # Reactions
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Add a reaction emoji to a message.
        
        Args:
            channel_id: Channel containing the message
            message_id: Message to react to
            emoji: Emoji to add (Unicode or custom emoji ID)
            
        Returns:
            True if reaction was added successfully
        """
        ...
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Remove a reaction emoji from a message.
        
        Args:
            channel_id: Channel containing the message
            message_id: Message to remove reaction from
            emoji: Emoji to remove
            
        Returns:
            True if reaction was removed successfully
        """
        ...
    
    # User/channel info
    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user information.
        
        Args:
            user_id: User ID to look up
            
        Returns:
            User information or None if not found
        """
        ...
    
    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel information.
        
        Args:
            channel_id: Channel ID to look up
            
        Returns:
            Channel information or None if not found
        """
        ...
    
    # Health & diagnostics
    async def probe(self) -> ProbeResult:
        """Test channel connectivity without starting the bot.
        
        Verifies the bot token is valid and the platform API is reachable.
        
        Returns:
            ProbeResult with connectivity status and bot info.
        """
        ...
    
    async def health(self) -> HealthResult:
        """Get detailed health status of the running bot.
        
        Returns:
            HealthResult with running state, uptime, probe, and session count.
        """
        ...


@dataclass
class ChatCommandInfo:
    """Metadata for a registered chat command.
    
    Attributes:
        name: Command name (without /)
        description: Human-readable description
        usage: Usage example (e.g., "/status")
        hidden: Whether to hide from /help listing
    """
    
    name: str
    description: str = ""
    usage: Optional[str] = None
    hidden: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "usage": self.usage,
            "hidden": self.hidden,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChatCommandInfo":
        """Create from dictionary."""
        return cls(
            name=data.get("name", ""),
            description=data.get("description", ""),
            usage=data.get("usage"),
            hidden=data.get("hidden", False),
        )


@runtime_checkable
class ChatCommandProtocol(Protocol):
    """Protocol for bots that support standardized chat commands.
    
    Extends BotProtocol with chat command registration and listing.
    Implementations should track registered commands and expose them
    for /help listings and command dispatching.
    """
    
    def register_command(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        usage: Optional[str] = None,
    ) -> None:
        """Register a chat command handler.
        
        Args:
            name: Command name (without /)
            handler: Async callable to handle the command
            description: Human-readable description
            usage: Usage example string
        """
        ...
    
    def list_commands(self) -> List[ChatCommandInfo]:
        """List all registered chat commands.
        
        Returns:
            List of ChatCommandInfo for all registered commands
        """
        ...


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# SupportsPresentation — interactive UI presentation protocol
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@runtime_checkable
class SupportsPresentation(Protocol):
    """Protocol for channel adapters that support presentations.
    
    Channel adapters implement this protocol to render
    portable presentations as native widgets.
    """
    
    @property
    def presentation_limits(self) -> "PresentationLimits":
        """Get channel-specific presentation limits."""
        ...
    
    async def render_presentation(
        self,
        target: str,
        presentation: "MessagePresentation",
    ) -> Optional[str]:
        """Render a presentation to a target (chat/channel).
        
        Args:
            target: Target identifier (chat_id, channel_id, etc.)
            presentation: The presentation to render
            
        Returns:
            Message ID if sent successfully, None otherwise
        """
        ...
    
    def truncate_presentation(
        self,
        presentation: "MessagePresentation",
    ) -> "MessagePresentation":
        """Truncate a presentation to fit channel limits.
        
        Args:
            presentation: The presentation to truncate
            
        Returns:
            Truncated presentation that fits channel limits
        """
        ...


@runtime_checkable
class PresentationRendererProtocol(Protocol):
    """Contract a channel presentation renderer implements.

    A renderer converts a portable :class:`MessagePresentation` into a native,
    platform-specific payload (Telegram inline keyboard, Slack blocks, …). It
    should run ``adapt_presentation`` against its own :meth:`get_limits` first
    so capability-driven degradation is applied uniformly.

    This protocol is the core seam that lets *any* channel — built-in or a
    pip-installed plugin — register a native renderer via
    ``register_presentation_renderer``, mirroring how a channel already
    contributes config via :class:`ChannelDescriptor`. Heavy renderer
    implementations still live in ``praisonai-bot``; only the contract and the
    registry live in core.
    """

    @staticmethod
    def get_limits() -> "PresentationLimits":
        """Return this channel's capability limits."""
        ...

    @staticmethod
    def render(presentation: "MessagePresentation") -> Dict[str, Any]:
        """Render *presentation* into a native, platform-specific payload."""
        ...


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# EmailProtocol — email-specific bot capabilities
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@dataclass
class EmailInbox:
    """Information about an email inbox.
    
    Attributes:
        id: Unique inbox identifier
        email_address: The inbox's email address
        domain: Domain of the inbox
        created_at: When the inbox was created (ISO format)
    """
    
    id: str
    email_address: str
    domain: str = ""
    created_at: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "email_address": self.email_address,
            "domain": self.domain,
            "created_at": self.created_at,
        }


@runtime_checkable
class EmailProtocol(Protocol):
    """Protocol for email bots with inbox lifecycle management.
    
    Extends BotProtocol with email-specific capabilities like
    programmatic inbox creation, listing, and deletion.
    
    This protocol is optional — only AgentMail-style bots that
    support API-based inbox management need to implement it.
    Traditional IMAP/SMTP bots (EmailBot) do not implement this.
    
    Example:
        # Check if a bot supports inbox management
        if isinstance(bot, EmailProtocol):
            inbox = await bot.create_inbox(domain="mycompany.com")
            print(f"Created: {inbox['email_address']}")
    """
    
    @property
    def email_address(self) -> Optional[str]:
        """The bot's current email address."""
        ...
    
    async def create_inbox(
        self,
        domain: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Create a new email inbox programmatically.
        
        Args:
            domain: Optional custom domain for the inbox
            **kwargs: Additional provider-specific parameters
            
        Returns:
            Dict with at least 'id' and 'email_address' keys
        """
        ...
    
    async def list_inboxes(self) -> List[Dict[str, Any]]:
        """List all inboxes accessible to this bot.
        
        Returns:
            List of inbox dicts with 'id' and 'email_address' keys
        """
        ...
    
    async def delete_inbox(self, inbox_id: str) -> bool:
        """Delete an inbox.
        
        Args:
            inbox_id: ID of the inbox to delete
            
        Returns:
            True if deleted successfully
        """
        ...


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# BotOS Protocol — multi-platform bot orchestration
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


@runtime_checkable
class BotOSProtocol(Protocol):
    """Protocol for BotOS — multi-platform bot orchestrator.

    BotOS manages multiple Bot instances across different messaging
    platforms (Telegram, Discord, Slack, WhatsApp, etc.) with a single
    unified lifecycle.

    Hierarchy::

        BotOS  (multi-platform orchestrator)
        └── Bot  (single platform)
            └── Agent / AgentTeam / AgentFlow  (AI brain)

    Implementations live in the ``praisonai-bot`` package (``praisonai_bot.bots``).
    """

    @property
    def is_running(self) -> bool:
        """Whether the orchestrator is currently running."""
        ...

    async def start(self) -> None:
        """Start all registered bots concurrently."""
        ...

    async def stop(self) -> None:
        """Gracefully stop all running bots."""
        ...

    def add_bot(self, bot: Any) -> None:
        """Register a Bot instance for orchestration.

        Args:
            bot: A Bot instance (satisfies BotProtocol).
        """
        ...

    def list_bots(self) -> List[str]:
        """List platform names of all registered bots.

        Returns:
            List of platform name strings.
        """
        ...

    def remove_bot(self, platform: str) -> bool:
        """Remove a registered bot by platform name.

        Args:
            platform: Platform identifier to remove.

        Returns:
            True if removed, False if not found.
        """
        ...

    def get_bot(self, platform: str) -> Optional[Any]:
        """Get a registered bot by platform name.

        Args:
            platform: Platform identifier (e.g. "telegram").

        Returns:
            The Bot instance, or None if not found.
        """
        ...


@runtime_checkable
class CallbackPayloadStoreProtocol(Protocol):
    """Protocol for durable, reference-addressable interactive callback values.

    Some channels hard-cap inline callback payloads (e.g. Telegram's 64-byte
    inline-callback limit). When an interactive ``reply``/``select`` value is
    too long to travel inline, the framework persists the canonical value under
    a short, collision-resistant reference and emits that reference in the
    callback instead. On click the registry resolves the reference back to the
    exact value — so long option values (URLs, file paths, free-text choices)
    round-trip losslessly on every channel.

    This mirrors :class:`ApprovalStoreProtocol`: the contract lives in core so
    any backend and any channel can interoperate; core ships a bounded
    in-memory default (:class:`InMemoryCallbackPayloadStore`) and heavier
    durable backends (e.g. SQLite) live in the ``praisonai-bot`` runtime.

    Behaviour is unchanged when no store is configured — values that fit inline
    are always sent inline, so this is additive and backward compatible.
    """

    def put(self, ref: str, value: str, *, expires_at: float) -> None:
        """Persist ``value`` under ``ref`` until ``expires_at`` (epoch seconds).

        Called from the synchronous render path, so this is a plain method.
        """
        ...

    def get(self, ref: str) -> Optional[str]:
        """Return the value stored for ``ref``, or ``None`` if unknown/expired.

        Stores that perform blocking I/O can also provide an async ``aget``
        method with the same arguments and result for async callback dispatch.
        """
        ...


class InMemoryCallbackPayloadStore:
    """Bounded, zero-dependency in-memory :class:`CallbackPayloadStoreProtocol`.

    The default store when a channel does not inject a durable one. Entries are
    kept until their ``expires_at`` and the store is capped at ``max_entries``
    (oldest inserted evicted first) so a long-running process cannot grow
    unbounded. This is per-process only; durable, restart-surviving persistence
    belongs to a runtime-provided backend (as approvals already do).
    """

    def __init__(self, *, max_entries: int = 4096) -> None:
        self._max_entries = max(1, int(max_entries))
        # ref -> (value, expires_at); insertion-ordered for FIFO eviction.
        self._entries: "Dict[str, tuple[str, float]]" = {}

    def _purge_expired(self, now: float) -> None:
        expired = [ref for ref, (_, exp) in self._entries.items() if exp <= now]
        for ref in expired:
            self._entries.pop(ref, None)

    def put(self, ref: str, value: str, *, expires_at: float) -> None:
        now = time.time()
        self._purge_expired(now)
        # Refresh insertion order on overwrite so it is treated as most-recent.
        self._entries.pop(ref, None)
        self._entries[ref] = (value, expires_at)
        while len(self._entries) > self._max_entries:
            oldest = next(iter(self._entries))
            self._entries.pop(oldest, None)

    def get(self, ref: str) -> Optional[str]:
        entry = self._entries.get(ref)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at <= time.time():
            self._entries.pop(ref, None)
            return None
        return value


# ``Protocol``-suffixed names (G-26, the project naming rule). The original
# names stay and are the same class, so existing imports keep working.
ChannelDescriptorProtocol = ChannelDescriptor
SupportsGatewayRuntimeProtocol = SupportsGatewayRuntime
SupportsPresentationProtocol = SupportsPresentation
