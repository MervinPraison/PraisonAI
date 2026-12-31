"""
Pydantic-based config schema validation for bot.yaml / gateway.yaml.

Provides clear, human-friendly error messages when configuration is invalid.
This is the canonical configuration schema for all bot/gateway configurations.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)


#: Stable, published URL for the ``gateway.yaml`` / ``bot.yaml`` JSON Schema,
#: mirroring the ``agents.yaml`` convention (``AGENTS_SCHEMA_URL``). Editors that
#: speak the YAML language server use this via a leading
#: ``# yaml-language-server: $schema=<url>`` header to provide autocomplete,
#: inline validation, and hover docs while authoring the gateway/bot config.
GATEWAY_SCHEMA_URL = (
    "https://raw.githubusercontent.com/MervinPraison/PraisonAI/main/"
    "src/praisonai-bot/praisonai_bot/bots/gateway.schema.json"
)

#: Leading YAML comment prepended to scaffolded ``gateway.yaml`` / ``bot.yaml``
#: files so editors wire up validation out of the box. A leading comment is
#: ignored by ``yaml.safe_load``, so execution is unaffected.
GATEWAY_SCHEMA_HEADER = f"# yaml-language-server: $schema={GATEWAY_SCHEMA_URL}\n"


def resolve_model_by_provider() -> str:
    """Resolve a default model for whichever provider credential is present.

    Reuses the existing detection helper
    (``praisonai_code.llm.env.default_model_for_available_provider``) through
    the lazy cross-tier bridge so the gateway path leads with the provider the
    operator already has (Anthropic/Gemini/Ollama/…) instead of assuming
    OpenAI. Falls back to ``gpt-6-luna`` only when no provider is detected or
    the helper is unavailable.
    """
    try:
        from praisonai_bot._code_bridge import import_code_module

        env = import_code_module("praisonai_code.llm.env")
        return env.default_model_for_available_provider()
    except Exception:  # pragma: no cover - detection is best-effort
        return "gpt-6-luna"


def _register_redaction(value: str) -> None:
    """Register a resolved secret value for log redaction (best-effort).

    Delegates to the core redaction registry (Issue #3102) but never fails
    config validation if core is unavailable.
    """
    try:
        from praisonaiagents.secrets import register_secret_for_redaction

        register_secret_for_redaction(value)
    except Exception:  # pragma: no cover - redaction is best-effort
        pass


class AgentConfigSchema(BaseModel):
    """Schema for agent configuration in bot.yaml."""
    name: str = "assistant"
    instructions: str = ""
    # Provider-agnostic by default (Issue #5609). ``None`` / ``"auto"`` resolve
    # at load time to the model for whichever provider credential is actually
    # present (via ``resolved_model()``), so an operator with only an
    # Anthropic/Gemini/Ollama key is not silently handed an OpenAI model. An
    # explicit ``model:`` always wins.
    model: Optional[str] = None
    llm: Optional[str] = None  # Alias for model
    memory: bool = False
    tools: List[str] = Field(default_factory=list)
    knowledge: Union[bool, List[str]] = False
    web_search: bool = False
    web_search_provider: str = "duckduckgo"
    auto_approve: bool = False
    # Limits passed to the SDK's own ``ExecutionConfig``.
    max_budget: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False, strict=True)  # USD per agent instance (each channel or room copy), until restart
    max_execution_time: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False, strict=True)  # seconds per turn
    max_steps: Optional[int] = Field(default=None, gt=0, strict=True)  # model/tool steps per turn

    @model_validator(mode="after")
    def handle_model_aliases(self):
        """Handle model/llm aliases."""
        # Use llm if provided and model wasn't explicitly set
        if self.llm and "model" not in self.model_fields_set:
            self.model = self.llm
        return self

    def resolved_model(self) -> str:
        """Return the effective model, detecting the provider when unset.

        An explicit, non-``"auto"`` ``model`` (or ``llm`` alias) always wins.
        When the model is unset or ``"auto"``, resolve it to the detected
        provider's default (Issue #5609), with ``gpt-6-luna`` as the
        last-resort fallback handled inside ``resolve_model_by_provider``.
        """
        model = self.model
        if model and model.strip().lower() != "auto":
            return model
        return resolve_model_by_provider()


class SessionResetConfigSchema(BaseModel):
    """Schema for session reset policy configuration."""
    mode: str = "none"  # none | idle | daily | both
    idle_minutes: int = 60  # Reset after N minutes of inactivity
    at_hour: Optional[int] = None  # Daily reset hour (0-23)
    
    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"none", "idle", "daily", "both"}
        if v not in allowed:
            raise ValueError(
                f"Invalid reset mode '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v
    
    @field_validator("idle_minutes")
    @classmethod
    def validate_idle_minutes(cls, v: int) -> int:
        if v < 1:
            raise ValueError("idle_minutes must be at least 1")
        return v
    
    @field_validator("at_hour")
    @classmethod
    def validate_at_hour(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and not (0 <= v <= 23):
            raise ValueError("at_hour must be between 0 and 23")
        return v
    
    @model_validator(mode="after")
    def validate_config_consistency(self):
        """Ensure at_hour is set when mode requires it."""
        if self.mode in ("daily", "both") and self.at_hour is None:
            raise ValueError(f"at_hour is required when mode is '{self.mode}'")
        return self


class SessionCompactionConfigSchema(BaseModel):
    """Schema for session history compaction configuration.

    When enabled, older turns in a long-lived bot/gateway session are
    summarised (rather than hard-truncated) once the history exceeds the
    configured budget, so context survives across weeks-long conversations
    and restarts. Disabled by default to preserve legacy behaviour.
    """
    enabled: bool = False
    strategy: str = "summarize"  # truncate | sliding | summarize | smart | prune | llm_summarize
    max_messages: int = 100  # Approx. compaction threshold (converted to a token budget; max_history remains a hard cap)
    max_tokens: Optional[int] = None  # Optional token-based budget (overrides messages)
    keep_recent: int = 10  # Number of most-recent messages kept verbatim

    @field_validator("strategy")
    @classmethod
    def validate_strategy(cls, v: str) -> str:
        allowed = {"truncate", "sliding", "summarize", "smart", "prune", "llm_summarize"}
        if v not in allowed:
            raise ValueError(
                f"Invalid compaction strategy '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v

    @field_validator("max_messages")
    @classmethod
    def validate_max_messages(cls, v: int) -> int:
        if v < 1:
            raise ValueError("max_messages must be at least 1")
        return v

    @field_validator("keep_recent")
    @classmethod
    def validate_keep_recent(cls, v: int) -> int:
        if v < 0:
            raise ValueError("keep_recent must be non-negative")
        return v


class SessionConfigSchema(BaseModel):
    """Schema for session configuration."""
    max_history: int = 100
    reset: Optional[SessionResetConfigSchema] = None
    compaction: Optional[SessionCompactionConfigSchema] = None
    # Group/channel session scope (Issue #2376). ``per_user`` (default) keeps
    # today's per-sender isolation; ``per_chat`` routes group/channel messages
    # to a single shared session so the agent follows one multi-party thread.
    session_scope: str = "per_user"
    # Sender-attribution template applied to each turn in per_chat scope.
    # Supports ``{sender}`` and ``{time}`` placeholders.
    attribution: str = "[{sender}] "
    # Temporal grounding (Issue #2834). When enabled, each inbound turn is
    # prefixed with its real arrival time so an always-on gateway agent can
    # reason about "now", gaps between messages and relative-time requests
    # ("in 2 hours"). Applied to both per_user (DM) and per_chat (group)
    # scopes. De-duplicated on history replay so prefixes never accumulate.
    timestamps: bool = False
    # strftime template for the per-message arrival-time prefix. To keep replay
    # de-duplication working (see ``strip_leading_timestamps`` in ``_session.py``),
    # a custom template should render a ``YYYY-MM-DD HH:MM`` date-time inside the
    # bracket (i.e. include ``%Y-%m-%d %H:%M``); the leading ``%a`` weekday and
    # ``%Z`` timezone are optional and locale-independent for de-duplication.
    timestamp_template: str = "[%a %Y-%m-%d %H:%M %Z] "

    @field_validator("session_scope")
    @classmethod
    def validate_session_scope(cls, v: str) -> str:
        allowed = {"per_user", "per_chat"}
        if v not in allowed:
            raise ValueError(
                f"Invalid session_scope '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v


class StreamingConfigSchema(BaseModel):
    """Schema for streaming reply configuration."""
    mode: str = "off"  # off | draft | progress | auto
    min_interval: float = 1.5  # Minimum seconds between edits
    min_delta: int = 120  # Minimum character delta before edit
    placeholder_text: str = "🤔 Thinking..."
    progress_prefix: str = "🤔 "
    # Progress rendering style: "line" (single overwritten tool line) or
    # "feed" (bounded multi-line rolling status feed). Applies to progress mode.
    progress_style: str = "line"
    progress_max_lines: int = 8  # Max trailing lines shown in feed style
    progress_max_line_chars: int = 120  # Per-line char cap in feed style
    # Flood-control / resilience for progressive edits
    disable_progressive_edits_after: int = 3  # Consecutive edit failures before giving up
    flood_backoff_factor: float = 2.0  # Multiply interval on each flood/429
    max_interval: float = 30.0  # Cap for the adaptively-widened interval
    strip_reasoning_tags: bool = True  # Strip <think>/<reasoning> from output
    # Opt-in privacy-safe activity surface (PROGRESS mode). Retained here so the
    # documented ``activity_status: {enabled, phrases}`` block (and the inline
    # ``activity_phrases`` catalogue) reach ``StreamingConfig.from_dict`` instead
    # of being silently dropped by the schema. Off by default.
    activity_status: Optional[Dict[str, Any]] = None
    activity_phrases: Optional[Dict[str, str]] = None
    show_todos: bool = Field(
        default=False,
        description="Show transient task text for Telegram, Discord, or Slack bot start.",
    )
    # Draft mode: hold the first post until this many answer chars exist (0 = off).
    stream_min_initial_chars: int = Field(default=0, ge=0)
    # Keep a posted preview visible at least this long before the final edit (0 = off).
    stream_min_preview_dwell_ms: int = Field(default=0, ge=0)

    @field_validator("mode")
    @classmethod
    def validate_streaming_mode(cls, v: str) -> str:
        allowed = {"off", "draft", "progress", "auto"}
        if v not in allowed:
            raise ValueError(
                f"Invalid streaming mode '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v
    
    @field_validator("min_interval")
    @classmethod
    def validate_min_interval(cls, v: float) -> float:
        if v < 0.1:
            raise ValueError("min_interval must be at least 0.1 seconds")
        return v
    
    @field_validator("min_delta")
    @classmethod
    def validate_min_delta(cls, v: int) -> int:
        if v < 1:
            raise ValueError("min_delta must be at least 1 character")
        return v

    @field_validator("progress_style")
    @classmethod
    def validate_progress_style(cls, v: str) -> str:
        allowed = {"line", "feed"}
        if v not in allowed:
            raise ValueError(
                f"Invalid progress_style '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v


class OutboundResilienceSchema(BaseModel):
    """Schema for outbound message retry configuration."""
    enabled: bool = True
    initial_ms: float = 1000.0  # Initial retry delay in ms
    max_ms: float = 10000.0  # Maximum retry delay in ms
    factor: float = 1.5  # Exponential backoff factor
    max_attempts: int = 3  # Maximum retry attempts
    jitter: float = 0.25  # Random jitter fraction
    dlq_path: Optional[str] = None  # Path to outbound DLQ database
    
    @field_validator("initial_ms")
    @classmethod
    def validate_initial_ms(cls, v: float) -> float:
        if v < 100:
            raise ValueError("initial_ms must be at least 100ms")
        return v
    
    @field_validator("max_attempts")
    @classmethod
    def validate_max_attempts(cls, v: int) -> int:
        if v < 1 or v > 10:
            raise ValueError("max_attempts must be between 1 and 10")
        return v


class DeliveryConfigSchema(BaseModel):
    """Schema for durable inbound/outbound delivery configuration.

    Durability is **on by default** for long-running gateway/bot runs: a
    deduplicating inbound journal and an inbound dead-letter queue are wired
    against a single canonical per-agent SQLite store so a crash mid-turn or a
    platform webhook redelivery never silently loses or double-processes a
    message. Advanced operators can override the store location or disable
    durability entirely.
    """
    durable: bool = True  # default on for gateway/bot runs
    store: Optional[str] = None  # optional canonical SQLite store override


class SttConfigSchema(BaseModel):
    """Schema for inbound speech-to-text (STT) configuration (Issue #2721).

    Inbound voice notes are transcribed and fed to the agent by default so the
    conversation continues seamlessly by voice. Set ``enabled: false`` to opt
    out; when disabled (or on failure) the turn still reaches the agent with a
    visible placeholder rather than being silently dropped.
    """
    enabled: bool = True
    echo_transcripts: bool = False  # Echo the recognised text back to the user
    language: Optional[str] = None  # Optional forced language code (e.g. "en")
    model: Optional[str] = None  # STT model override; unset = auto-detect provider by API key


class TtsConfigSchema(BaseModel):
    """Schema for outbound voice-reply (text-to-speech) configuration (Issue #3623).

    The symmetric outbound counterpart to :class:`SttConfigSchema`. Off by
    default (opt-in): set ``voice.enabled: true`` to have the gateway synthesise
    the agent's reply and deliver it as a native voice note on adapters that
    support one. ``mode`` chooses when to speak — ``always`` for every reply, or
    ``match_inbound`` to reply in voice only when the user sent a voice memo.
    """
    enabled: bool = False
    mode: str = "off"  # off | always | match_inbound
    model: Optional[str] = None  # Optional TTS model override (default openai/gpt-audio-1.5)
    voice: Optional[str] = None  # Optional voice name (e.g. "alloy")
    speed: Optional[float] = None  # Optional speaking-rate multiplier
    format: str = "ogg"  # Voice-note native formats: ogg/opus
    max_chars: int = Field(default=4000, ge=0)  # Skip TTS above this length (0 = no cap)
    # Incremental (sentence-level) synthesis (Issue #4918). When true the reply
    # is chunked into sentences and each is synthesised & delivered as it becomes
    # available, cutting time-to-first-audio to first-sentence latency. Off by
    # default (whole-clip synthesis).
    stream: bool = False


class BotCommandsConfigSchema(BaseModel):
    """Schema for exposing file-based custom slash commands in bot chats.

    Bridges the ``.praisonai/commands/{name}.md`` convention (and plugin-bundle
    commands) into Telegram/Slack/Discord/etc. with a safe-by-default posture:

    * ``allow_shell`` — live ``!`cmd``` substitution stays **off** by default
      regardless of a command's frontmatter, so a chat message never triggers
      server-side shell substitution silently. Opt in per deployment.
    * ``expose`` — optional allow-list of command names; when empty, all
      *project*-scope commands are exposed.
    * ``include_user_scope`` — user-home (``~/.praisonai``) commands are
      excluded by default; the operator's project defines the surface.
    """

    allow_shell: bool = False
    expose: List[str] = Field(default_factory=list)
    include_user_scope: bool = False


class DeliveryTargetSchema(BaseModel):
    """Schema for a scheduled job's delivery target (Issue #4913).

    Where a recurring job's output is posted. Mirrors the core
    ``praisonaiagents.scheduler.DeliveryTarget`` fields so the same dict shape
    is accepted from YAML, CLI and Python. ``channel`` is the platform name
    (``telegram``/``discord``/...) and ``channel_id`` the platform chat id.
    """

    channel: str
    channel_id: str = ""
    session_id: Optional[str] = None
    thread_id: Optional[str] = None
    # One-way notification vs. a resumable conversation opener. Default keeps
    # the core's continuable behaviour so a reply in the same chat resumes.
    continuable: bool = True

    @field_validator("channel_id", "thread_id", mode="before")
    @classmethod
    def coerce_channel_id(cls, value):
        # YAML reads a numeric chat id (``channel_id: -1001234567890``) or
        # topic id (``thread_id: 42``) as an int; the schedule loader accepts
        # both.
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        return value


class ScheduleConfigSchema(BaseModel):
    """Schema for a declarative recurring agent→channel delivery (Issue #4913).

    One entry under ``schedules:`` in gateway.yaml. Coerced at boot into the
    existing core ``ScheduleJob`` + ``DeliveryTarget`` and upserted into the
    ``ScheduleRunner`` store, so a recurring channel delivery is a few lines of
    YAML with no Python — reaching CLI+YAML+Python parity with every other
    gateway capability. Exactly one of ``cron``/``every``/``at`` must be set.
    """

    agent: str
    prompt: str
    cron: Optional[str] = None
    every: Optional[str] = None
    at: Optional[str] = None
    # IANA zone for cron/at wall-clock times (e.g. "Europe/London"); unset
    # falls back to PRAISONAI_SCHEDULE_TIMEZONE, then UTC.
    tz: Optional[str] = None
    deliver: Optional[DeliveryTargetSchema] = None
    # Separate lane for failure / recovery / hold notices; ``channel: none``
    # suppresses them. Unset falls back to ``deliver``.
    failure_deliver: Optional[DeliveryTargetSchema] = None
    # Optional cheap go/no-go gate run before the (expensive) model turn — an
    # existing core capability (a shell/python command). "nothing to do" skips
    # the run with no tokens spent and no delivery.
    pre_run: Optional[str] = None
    enabled: bool = True

    session_target: Literal["main", "isolated"] = "isolated"
    # Conversation a "main" job continues, independent of ``deliver``.
    session_id: Optional[str] = None
    idle_only: bool = Field(
        default=False,
        description="Skip a busy session's slot and count it toward the run limit, including one-shot jobs.",
    )
    idle_threshold_seconds: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("every", mode="before")
    @classmethod
    def coerce_every(cls, value):
        # ``every: 3600`` is read by YAML as an int; the schedule loader takes
        # it as a raw number of seconds.
        if isinstance(value, int) and not isinstance(value, bool):
            if value < 1:
                raise ValueError("every must be at least 1 second")
            return str(value)
        return value

    @field_validator("tz")
    @classmethod
    def validate_tz(cls, value):
        if value is None:
            return value
        from praisonaiagents.scheduler.due import resolve_schedule_timezone

        resolve_schedule_timezone(value)  # raises ValueError for an unknown zone
        return value

    @field_validator("idle_threshold_seconds", mode="before")
    @classmethod
    def validate_idle_threshold(cls, value):
        if isinstance(value, bool):
            raise ValueError("idle_threshold_seconds requires a number")
        return value

    @model_validator(mode="after")
    def validate_one_trigger(self):
        set_triggers = [
            name for name in ("cron", "every", "at") if getattr(self, name)
        ]
        if len(set_triggers) == 0:
            raise ValueError(
                "schedule requires exactly one of 'cron', 'every' or 'at'"
            )
        if len(set_triggers) > 1:
            raise ValueError(
                "schedule accepts only one of 'cron', 'every' or 'at'; got "
                f"{', '.join(set_triggers)}"
            )
        if self.session_id is not None and not (
            self.session_id.strip() and self.session_target == "main"
        ):
            raise ValueError("session_id requires a non-empty value and session_target: main")
        if self.idle_threshold_seconds is not None and not self.idle_only:
            raise ValueError("idle_threshold_seconds requires idle_only")
        delivery_session = (self.deliver.session_id or "").strip() if self.deliver else ""
        if self.idle_only and not (self.session_id or delivery_session):
            raise ValueError("idle_only requires session_id or deliver.session_id")
        return self


def _normalize_unknown_user_policy(v: Optional[str]) -> Optional[str]:
    """Validate + normalize an inbound admission policy (Issue #5093).

    Shared by the channel-level and top-level single-bot fields so a typo
    (``alow``/``deney``) fails closed at load time in either position rather
    than being silently accepted and ignored. ``None`` passes through so the
    secure ``deny`` default (applied by ``BotConfig``) still wins when omitted.
    """
    if v is None:
        return v
    allowed = {"deny", "pair", "allow"}
    normalized = str(v).strip().lower()
    if normalized not in allowed:
        raise ValueError(
            f"Invalid unknown_user_policy '{v}'. Must be one of: "
            f"{', '.join(sorted(allowed))}"
        )
    return normalized


def _coerce_owner_user_id(v):
    """Coerce a numeric or string owner id to a trimmed string (Issue #5093).

    Telegram/Discord owner ids are naturally numeric, so an unquoted YAML
    ``owner_user_id: 987654321`` arrives as an ``int``. Mirror the gateway
    path's ``str(...)`` coercion so the typed single-bot schema accepts it.
    """
    if v is None:
        return None
    text = str(v).strip()
    return text or None


# Ids as a list, a comma-separated string or one number.
_IdList = str | int | list[str | int] | None


def _is_number(v) -> bool:
    """An int from YAML, but not a bool (``True`` is an int in Python)."""
    return isinstance(v, int) and not isinstance(v, bool)


class ChannelConfigSchema(BaseModel):
    """Schema for a single channel configuration.

    Accepts plugin-declared config keys: a channel registered via
    ``register_platform(..., descriptor=...)`` (Issue #2801) can declare its
    own config fields (e.g. IRC's ``server``/``nickserv_password``) which are
    preserved here instead of being silently dropped. ``extra="allow"`` keeps
    unknown keys so they reach the adapter, and ``apply_channel_descriptor``
    resolves env fallbacks and enforces required plugin fields.
    """
    model_config = ConfigDict(extra="allow")

    platform: Optional[str] = None
    # Explicit enable/disable switch (Issue #4779). Defaults to True so every
    # declared channel keeps working. Set ``enabled: false`` to opt a channel
    # out — an explicit opt-out that also suppresses credential-presence
    # auto-enablement for that platform even when its token env var is set.
    enabled: bool = True
    # Zero-code custom channel (Issue #4104): point a channel at an adapter
    # class by dotted import string (``"pkg.mod:AdapterClass"``) so a custom
    # platform is reachable from YAML/CLI with no packaging or bootstrap Python.
    # When set and ``platform`` is not already registered, the adapter is
    # lazily imported, validated, and self-registered before startup.
    adapter: Optional[str] = None
    # Credential fields accept plaintext, a ``${ENV}`` reference, or the
    # additive secret-reference form ``{source: file|env|exec, id: ...}``
    # (Issue #3102). The reference form is resolved by the core secret
    # resolver and the resolved value is registered for log redaction.
    token: Union[str, Dict[str, Any]] = ""
    app_token: Optional[Union[str, Dict[str, Any]]] = None  # For Slack Socket Mode
    mode: str = Field(
        default="poll",
        description='One of poll, ws, webhook or hybrid. For WhatsApp: cloud (the default there) or web.',
    )
    group_policy: str = "mention_only"  # respond_all, mention_only, command_only, observe (record unmentioned msgs as context)
    system_prompt_hint: Optional[str] = Field(
        default=None,
        description='Override the gateway channel prompt hint. An empty string disables it.',
    )
    allow_silence: bool = False  # Allow agent to return NO_REPLY to stay silent
    silence_token: Optional[str] = None  # Custom silence token (defaults to NO_REPLY)
    # Bot-to-bot inbound (#5062). Off by default: bot-authored inbound messages
    # are dropped as before. When ``allow_bots: true`` the channel accepts
    # bot-authored messages and the core ``BotLoopGuard`` auto-breaks a runaway
    # A<->B reply loop using ``bot_loop_protection``'s sliding-window pair budget
    # (enabled / max_events_per_window / window_seconds / cooldown_seconds) and,
    # when ``max_hops`` is set, a per-conversation chain budget that catches a
    # rotating A->B->C->A loop. A human message or a full idle window resets it.
    allow_bots: bool = False
    bot_loop_protection: Optional[Dict[str, Any]] = None
    allowlist: List[str] = Field(default_factory=list)
    blocklist: List[str] = Field(default_factory=list)
    allowed_users: List[str] = Field(default_factory=list)  # Changed to List for consistency
    # Inbound admission policy for users not on the allowlist (Issue #2855 /
    # #5093): "deny" (default, silently drop), "pair" (route through pairing;
    # Telegram, Discord and Slack only), or "allow" (open DMs). Declared here so
    # both the gateway and the ``praisonai bot start`` CLI wire it into BotConfig
    # from the same field.
    unknown_user_policy: Optional[str] = None
    owner_user_id: Optional[str] = None  # Owner user ID for pairing approvals
    # Admin user IDs and allowed commands, stored as a comma-separated string.
    admin_users: _IdList = None
    user_allowed_commands: _IdList = None
    # Context -> agent_id mapping. A webhook channel takes a list of event filters.
    routes: Union[Dict[str, str], List[Dict[str, Any]]] = Field(default_factory=dict)
    routing: Optional[Dict[str, str]] = None  # Alias for routes
    bindings: List[Dict[str, Any]] = Field(default_factory=list)  # Priority-ordered route bindings (Issue #2225)
    webhook_url: Optional[str] = None
    # Issue #5146: default is now None ("shared-listener" mode) so a webhook
    # channel is served through the gateway's single HTTP listener at
    # ``/webhooks/<channel>`` — one port, one public URL, routed by path — with
    # no per-channel port collision. Setting an explicit port keeps the legacy
    # standalone-server behaviour (backward-compatible opt-out).
    webhook_port: Optional[int] = None
    streaming: Optional[Union[bool, StreamingConfigSchema]] = None  # a bool becomes a block below
    home_channel: Optional[str] = None  # Default channel for this platform
    aliases: Dict[str, str] = Field(default_factory=dict)  # Friendly name -> channel_id mapping
    outbound_resilience: Optional[OutboundResilienceSchema] = None
    delivery: Optional[DeliveryConfigSchema] = None  # Durable inbound/outbound delivery
    session: Optional[SessionConfigSchema] = None
    # File-based custom slash commands bridged into chat (Issue #3729). When
    # omitted, project-scope ``.praisonai/commands/*.md`` are still exposed
    # read-only with shell substitution off; this block tunes the exposure.
    commands: Optional[BotCommandsConfigSchema] = None
    max_history: Optional[int] = None  # Backward compatibility
    # Inbound media (Issue #2350): when a user sends a photo/document/video,
    # adapters download and validate it (SSRF-safe, magic-byte checked) and
    # forward the cached path to the agent's vision capability. Set to 0 to
    # disable inbound media handling.
    max_inbound_media_bytes: int = Field(default=20 * 1024 * 1024, ge=0)
    # Inbound speech-to-text (Issue #2721): when a user sends a voice note,
    # adapters transcribe it and feed the transcript to the agent. On by
    # default; set ``stt.enabled: false`` to opt out.
    # ``stt: false`` is short for ``stt: {enabled: false}``.
    stt: Optional[Union[bool, SttConfigSchema]] = None
    # Outbound voice reply (Issue #3623): when enabled, the gateway synthesises
    # the agent's reply and delivers it as a native voice note (the symmetric
    # counterpart to ``stt``). Off by default; ``voice.mode`` selects always vs.
    # match_inbound. ``tts`` is accepted as an alias via ``extra="allow"``.
    # ``voice: true`` is short for ``voice: {enabled: true, mode: always}``.
    voice: Optional[Union[bool, TtsConfigSchema]] = None

    # Shell execution opt-in for inbound channel bots (Slack/Telegram/etc.)
    allow_shell: bool = False
    auto_approve_shell: bool = True
    # Blanket auto-approval of shell is only safe on a loopback-bound, single
    # operator (DM) surface. On an externally-bound or multi-user/group channel
    # it silently grants RCE to every sender, so it is downgraded to explicit
    # approval unless the operator acknowledges the exposure here.
    auto_approve_shell_acknowledge_exposed: bool = False
    approval_channel: Optional[str] = None
    approval_users: _IdList = None
    # channel (default) | gateway | http | webhook
    approval_mode: Optional[str] = None
    approval_webhook_url: Optional[str] = None
    approval_notify_url: Optional[str] = Field(
        default=None,
        description='URL that gets a JSON POST when an approval waits in the gateway queue, such as a phone push relay.',
    )
    approval_http_host: Optional[str] = None
    approval_http_port: Optional[int] = None
    
    # Platform-specific fields
    phone_number_id: Optional[str] = None  # WhatsApp
    verify_token: Optional[Union[str, Dict[str, Any]]] = None  # WhatsApp
    whatsapp_mode: Optional[str] = None  # WhatsApp-specific mode: "cloud" or "web"
    creds_dir: Optional[str] = None  # WhatsApp web mode credentials directory
    email_address: Optional[str] = None  # Email
    imap_server: Optional[str] = None  # Email  
    smtp_server: Optional[str] = None  # Email
    sender_auth_server: Optional[str] = Field(
        default=None,
        description='Email: the name your mail server writes in its Authentication-Results header, such as mx.google.com. Mail whose sender it did not confirm is dropped.',
    )
    inbox_id: Optional[str] = None  # AgentMail
    domain: Optional[str] = None  # AgentMail
    
    @field_validator("mode")
    @classmethod
    def validate_mode(cls, v: str) -> str:
        allowed = {"poll", "ws", "webhook", "hybrid"}
        # "cloud" and "web" are for WhatsApp only: ``_check_platform_mode`` decides.
        if v not in allowed and v.strip().lower() not in ("cloud", "web"):
            raise ValueError(
                f"Invalid mode '{v}'. Must be one of: {', '.join(sorted(allowed))}, "
                "or for WhatsApp: cloud, web"
            )
        return v

    @model_validator(mode="after")
    def check_mode_of_named_platform(self):
        if self.platform:  # else ``GatewayConfigSchema`` sets it and then checks
            self._check_platform_mode()
        return self

    def _check_platform_mode(self) -> None:
        """WhatsApp runs in mode "cloud" or "web"; no other platform has these."""
        from ._channel_access import whatsapp_mode

        if self.platform.lower() == "whatsapp":
            mode = whatsapp_mode(vars(self))
            if mode not in ("cloud", "web"):
                raise ValueError(f"Invalid whatsapp_mode '{self.whatsapp_mode}'. Must be cloud or web")
            self.mode = self.whatsapp_mode = mode
        elif self.mode.strip().lower() in ("cloud", "web"):
            raise ValueError(
                f"Invalid mode '{self.mode}' for {self.platform}. "
                "Must be one of: hybrid, poll, webhook, ws"
            )

    @model_validator(mode="before")
    @classmethod
    def read_type_webhook(cls, data):
        """``type: webhook`` is the documented spelling of ``platform: webhook``."""
        from ._channel_access import channel_platform

        if isinstance(data, dict) and channel_platform("", data) == "webhook":
            data = {**data, "platform": "webhook"}
        return data

    @model_validator(mode="before")
    @classmethod
    def deny_when_user_list_names_nobody(cls, data):
        """A user list that is written but empty keeps unknown users out."""
        from ._channel_access import written_policy

        if isinstance(data, dict) and (policy := written_policy(data)):
            data = {**data, "unknown_user_policy": policy}
        return data

    @field_validator("streaming", mode="before")
    @classmethod
    def read_streaming_switch(cls, v: Any) -> Any:
        """``streaming: true`` is short for ``mode: draft``, ``false`` for ``mode: off``."""
        if isinstance(v, (str, int)):  # a string comes from ``${STREAMING}``
            word = str(v).strip().lower()  # the words Pydantic reads as a bool
            v = (True if word in ("1", "true", "t", "yes", "y", "on")
                 else False if word in ("0", "false", "f", "no", "n", "off", "") else v)
        return {"mode": "draft" if v else "off"} if isinstance(v, bool) else v

    @field_validator("allowlist", "blocklist", "allowed_users", mode="before")
    @classmethod
    def split_comma_separated(cls, v):
        """Accept a comma-separated string, not just a list.

        These were widened to List[str] "for consistency", which made YAML
        reject the exact form the CLI accepts: `--respond-to 123,456` is split
        on commas in bots_cli (allowed_numbers = respond_to_raw.split(",")),
        but `allowed_users: "123,456"` in bot.yaml raised a ValidationError.
        Same setting, same value, two entry points, one of them broken.

        Comma-separated strings are already this schema's convention -- see
        admin_users and user_allowed_commands directly below these fields.
        Lists pass through untouched.
        """
        if isinstance(v, str):
            return [item.strip() for item in v.split(",") if item.strip()]
        # YAML reads an unquoted Telegram/Discord/WhatsApp id as an int.
        if _is_number(v):
            return [str(v)]
        if isinstance(v, list):
            return [str(item) if _is_number(item) else item for item in v]
        return v

    @field_validator("home_channel", "approval_channel", "phone_number_id", mode="before")
    @classmethod
    def coerce_numeric_id(cls, v):
        """Accept an unquoted numeric chat or phone number id from YAML."""
        return str(v) if _is_number(v) else v

    @field_validator("aliases", mode="before")
    @classmethod
    def coerce_numeric_alias_targets(cls, v):
        """Accept ``aliases: {ops: -1001234567890}`` with an unquoted id."""
        if isinstance(v, dict):
            return {k: str(t) if _is_number(t) else t for k, t in v.items()}
        return v

    @field_validator("admin_users", "user_allowed_commands", "approval_users", mode="before")
    @classmethod
    def join_list(cls, v):
        """Accept a YAML list or an unquoted number, not just a comma string."""
        from ._channel_access import split_ids

        return ",".join(split_ids(v)) if isinstance(v, (list, int)) else v

    @field_validator("token", "app_token", "verify_token", mode="before")
    @classmethod
    def resolve_secret_ref(cls, v):
        """Resolve credential inputs for every secret field (Issue #3102).

        Backward compatible: plaintext and ``${ENV}`` continue to work. The
        additive reference form ``{source: file|env|exec, id: ...}`` (or a
        core ``SecretRef``) is resolved via the core secret resolver, and the
        resolved value is registered for log redaction so it never leaks into
        logs or tracebacks.
        """
        if v is None or v == "":
            return v

        # Plain ${ENV} kept inline to avoid importing core for the common case.
        if isinstance(v, str):
            if v.startswith("${") and v.endswith("}"):
                env_key = v[2:-1]
                resolved = os.environ.get(env_key, "")
                if not resolved:
                    # Partial-credential isolation (Issue #3159): an unset
                    # channel token env var (rotation, expiry, a fresh deploy)
                    # must NOT abort the whole gateway. Return an empty token
                    # so the runtime skips just this channel and every healthy
                    # channel keeps serving; ``gateway status``/``doctor``
                    # report it as configured-unavailable.
                    logger.warning(
                        "Channel token env var '%s' not set — channel will be "
                        "skipped (degraded). Set it with: export %s=your_token",
                        env_key,
                        env_key,
                    )
                    return ""
                _register_redaction(resolved)
                return resolved
            _register_redaction(v)
            return v

        # Reference form (dict / SecretRef) → resolve via core.
        try:
            from praisonaiagents.secrets import resolve_secret
        except ImportError:  # pragma: no cover - core always present in-tree
            raise ValueError(
                "Secret-reference form requires praisonaiagents.secrets; "
                "use a plaintext string or ${ENV} reference instead."
            )
        result = resolve_secret(v)
        if not result.available or result.value is None:
            # Partial-credential isolation (Issue #3159): a channel whose
            # secret is ``configured-but-unavailable``/``missing`` (rotation,
            # expiry, a secret-store blip) must NOT abort the whole gateway.
            # Return an empty token and mark the channel degraded so the
            # runtime skips just this channel and every healthy channel keeps
            # serving. Fail-closed stays reserved for structurally invalid
            # config and the gateway's own ingress/auth secret (validated
            # elsewhere). ``gateway status``/``doctor`` still report the
            # per-channel availability from the raw reference.
            detail = result.detail or "unavailable"
            logger.warning(
                "Channel secret configured-unavailable — channel will be "
                "skipped (degraded): %s",
                detail,
            )
            return ""
        return result.value
    
    @field_validator("group_policy")
    @classmethod
    def validate_group_policy(cls, v: str) -> str:
        allowed = {"respond_all", "mention_only", "command_only", "observe"}
        if v not in allowed:
            raise ValueError(
                f"Invalid group_policy '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v

    @field_validator("unknown_user_policy")
    @classmethod
    def validate_unknown_user_policy(cls, v: Optional[str]) -> Optional[str]:
        """Fail-closed on a typo'd admission policy (Issue #5093).

        A misspelled ``unknown_user_policy`` (``alow``/``deney``) must be
        rejected at load time rather than silently falling back to the secure
        ``deny`` default and leaving the operator debugging a "broken" bot.
        """
        return _normalize_unknown_user_policy(v)

    @field_validator("owner_user_id", mode="before")
    @classmethod
    def coerce_owner_user_id(cls, v):
        """Accept a numeric or string owner id (Issue #5093).

        Telegram/Discord owner ids are naturally numeric, so an unquoted
        ``owner_user_id: 987654321`` in YAML arrives as an ``int``. The gateway
        path already coerces via ``str(...)``; mirror that here so the typed
        ``praisonai bot start`` schema does not reject valid input.
        """
        return _coerce_owner_user_id(v)

    @field_validator("approval_mode")
    @classmethod
    def validate_approval_mode(cls, v: Optional[str]) -> Optional[str]:
        """Fail-closed on an unknown shell-approval backend selector.

        A typo (``chanel``/``webook``) must be rejected at load time rather
        than silently falling through to the gateway-queue fallback, which
        would leave shell approvals stuck where the operator never looks.
        """
        if v is None:
            return v
        allowed = {"channel", "gateway", "http", "webhook"}
        normalized = v.strip().lower()
        if normalized not in allowed:
            raise ValueError(
                f"Invalid approval_mode '{v}'. Must be one of: "
                f"{', '.join(sorted(allowed))}"
            )
        return normalized
    
    @model_validator(mode="after")
    def validate_security(self):
        """Validate security settings and warn about unsafe configurations."""
        # Merge routing and routes
        if self.routing and not self.routes:
            self.routes = self.routing
            
        # Report the effective access policy for empty allowlists. With no
        # allowlist configured the behaviour depends on unknown_user_policy, so
        # the message must match the resolved policy rather than always claiming
        # the bot responds to everyone (Issue #5092).
        if not self.allowed_users and not self.allowlist and not self.blocklist:
            policy = (self.unknown_user_policy or "deny").lower()
            if policy == "allow":
                chats = getattr(self, "allowed_channels", None) not in (None, [])
                logger.warning(
                    "Channel has no user restrictions (allowed_users/allowlist/blocklist) "
                    "and unknown_user_policy=allow. Bot will respond to %s. "
                    "Consider adding allowed_users for security.",
                    "everyone in the chats in allowed_channels" if chats else "EVERYONE",
                )
            elif policy == "pair":
                logger.info(
                    "Channel has no allowed_users and unknown_user_policy=pair. "
                    "Where the channel has pairing, unknown users must be paired before "
                    "the agent answers them."
                )
            elif self.platform:  # else ``GatewayConfigSchema`` sets it and then reports
                self._report_unanswered()

        # Warn about respond_all in production
        if self.group_policy == "respond_all":
            logger.warning(
                "Channel uses 'respond_all' group_policy. "
                "Consider 'mention_only' for better security."
            )
        return self

    def _report_unanswered(self) -> None:
        """Log that the default policy drops messages, on a platform where it does."""
        from ._channel_access import access_note

        if (
            self.allowed_users or self.allowlist or self.blocklist
            or self.unknown_user_policy in ("allow", "pair")
            or access_note(self, self.platform.lower())  # the adapter says who is answered
        ):
            return
        logger.warning(
            "Channel has no allowed_users and unknown_user_policy=deny. "
            "DMs from users not in allowed_users (and not already paired) "
            "are dropped and the bot responds to NOBODY new. Set "
            "unknown_user_policy=allow or add allowed_users to let users "
            "through."
        )

    def apply_channel_descriptor(self, descriptor: Any) -> "ChannelConfigSchema":
        """Wire plugin-declared config fields from a channel descriptor.

        For each ``ChannelField`` the descriptor declares (Issue #2801):
        - if the value is missing but an ``env`` fallback is set and present in
          the environment, populate it (so a plugin's secret can come from the
          environment just like the built-in ``token`` field);
        - if the field is ``required`` and still missing, raise a clear error
          instead of the value being silently dropped.

        No-op when the descriptor is None or declares no fields, so built-in
        platforms are unaffected.
        """
        fields = getattr(descriptor, "config_fields", None)
        if not fields:
            return self
        for spec in fields:
            name = getattr(spec, "name", None)
            if not name:
                continue
            current = getattr(self, name, None)
            if current in (None, ""):
                env_key = getattr(spec, "env", None)
                if env_key:
                    resolved = os.environ.get(env_key)
                    if resolved:
                        setattr(self, name, resolved)
                        current = resolved
            if getattr(spec, "required", False) and current in (None, ""):
                raise ValueError(
                    f"Missing required config field '{name}' for this channel. "
                    + (f"Set it in the config or via the '{getattr(spec, 'env', '')}' "
                       "environment variable." if getattr(spec, "env", None)
                       else "Set it in the channel config.")
                )
        return self


class RoutingConfigSchema(BaseModel):
    """Schema for agent routing configuration."""
    default: str = "assistant"
    rules: Dict[str, str] = Field(default_factory=dict)


class DaemonConfigSchema(BaseModel):
    """Schema for daemon/service configuration."""
    enabled: bool = False
    restart: str = "always"  # always, on_failure, never
    
    @field_validator("restart")
    @classmethod
    def validate_restart(cls, v: str) -> str:
        allowed = {"always", "on_failure", "never"}
        if v not in allowed:
            raise ValueError(f"Invalid restart policy '{v}'. Must be one of: {', '.join(sorted(allowed))}")
        return v


class HealthMonitorSchema(BaseModel):
    """Schema for the gateway channel health-monitor block (``gateway.health``).

    Mirrors the knobs read by ``gateway/server.py`` (via
    ``HealthMonitorConfig.from_dict``) so a misspelled threshold is caught at
    load time instead of silently falling back to the default.
    """
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    interval: float = Field(300.0, gt=0)
    startup_grace: float = Field(60.0, ge=0)
    stale_after: float = Field(120.0, gt=0)
    stuck_after: float = Field(900.0, gt=0)
    max_restarts_per_hour: int = Field(10, ge=0)
    # Issue #3840: fleet-level crash-loop breaker thresholds (aggregate view on
    # top of the per-channel ``max_restarts_per_hour`` budget).
    fleet_restarts_per_hour: int = Field(40, ge=1)
    failing_channel_fraction: float = Field(0.5, gt=0, le=1.0)
    breaker_cooldown_s: float = Field(120.0, ge=0)


class OperatorGrantSchema(BaseModel):
    """Per-token operator grant (Issue #6253). Unknown keys are rejected so a
    typo (``agnts``) cannot silently drop an agent confinement."""
    model_config = ConfigDict(extra="forbid")

    scopes: List[str] = Field(default_factory=list)
    agents: Optional[List[str]] = None


class TokenGrantSchema(BaseModel):
    """Per-token entry under ``gateway.auth.tokens``."""
    model_config = ConfigDict(extra="forbid")

    token: str
    scopes: Optional[List[str]] = None  # none: the token cannot sign in
    agents: Optional[List[str]] = None


class TrustedProxyAuthSchema(BaseModel):
    """Trusted-proxy operator auth policy under ``gateway.auth.trusted_proxy`` (#8279)."""
    model_config = ConfigDict(extra="forbid")

    identity_header: str = "X-Operator-Id"
    scopes_by_user: Dict[str, Union[List[str], OperatorGrantSchema]] = Field(
        default_factory=dict
    )
    allow_unlisted: bool = False
    default_scopes: List[str] = Field(default_factory=list)

    @field_validator("allow_unlisted", mode="before")
    @classmethod
    def _strict_allow_unlisted(cls, v: Any) -> bool:
        if v is None:
            return False
        if not isinstance(v, bool):
            raise ValueError("trusted_proxy.allow_unlisted must be a boolean")
        return v

    @field_validator("default_scopes", mode="before")
    @classmethod
    def _strict_default_scopes(cls, v: Any) -> Any:
        if v is None:
            return []
        if isinstance(v, str) or not isinstance(v, (list, tuple)):
            raise ValueError("trusted_proxy.default_scopes must be a list of scope names")
        return list(v)


class GatewayAuthSchema(BaseModel):
    """Typed schema for ``gateway.auth`` (tokens and trusted_proxy)."""
    model_config = ConfigDict(extra="forbid")

    tokens: Optional[List[TokenGrantSchema]] = None
    trusted_proxy: Optional[TrustedProxyAuthSchema] = None


class GatewayExecutorLimitsSchema(BaseModel):
    """Limits of one turn in its own process (``gateway.executor.limits``)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    wall_seconds: Optional[float] = Field(
        None, gt=0, description="End the process of a turn after this time.",
    )
    memory_mb: Optional[int] = Field(
        None, gt=0, description="Address space of the process, and of each program it starts. This is more than the memory they use. Not applied on Windows and macOS.",
    )


class GatewayExecutorSchema(BaseModel):
    """Where the turns of WebSocket sessions run (``gateway.executor``)."""
    model_config = ConfigDict(extra="forbid")

    kind: Literal["in_process", "subprocess"]
    limits: Optional[GatewayExecutorLimitsSchema] = None


class GatewayPreflightSchema(BaseModel):
    """``gateway.preflight``: the checks that ``gateway start`` runs first."""
    model_config = ConfigDict(extra="forbid")

    strict: Optional[bool] = None
    verify_turn: Optional[bool] = None
    verify_turn_prompt: Optional[str] = None
    verify_turn_timeout: Optional[float] = Field(None, gt=0)


class RedisSchema(BaseModel):
    """``gateway.push.redis``: the Redis server that several gateways share."""
    model_config = ConfigDict(extra="forbid")

    url: Optional[str] = None
    host: Optional[str] = None
    port: Optional[int] = Field(None, ge=1, le=65535)
    db: Optional[int] = Field(None, ge=0)
    password: Optional[str] = None
    prefix: Optional[str] = None


class PushSchema(BaseModel):
    """``gateway.push``. No code starts the rest of the push service yet, so
    only ``redis`` is accepted."""
    model_config = ConfigDict(extra="forbid")

    redis: Optional[RedisSchema] = None


class GatewayServerSchema(BaseModel):
    """Typed schema for the ``gateway:`` server block (issue #3050).

    Replaces the previous opaque ``Dict[str, Any]`` so a misspelled or
    mistyped server knob (``drain_timout``, ``"10s"`` instead of ``10``) is
    rejected at load time with a friendly, field-named error instead of being
    silently dropped and running with the default. Field names/types/ranges
    mirror core's ``praisonaiagents.gateway.config.GatewayConfig`` so there is
    one definition of a gateway server setting.

    ``extra="forbid"`` surfaces unknown keys; ``hooks`` is validated as a
    nested list here too since the runtime accepts hooks nested under
    ``gateway:``.
    """
    model_config = ConfigDict(extra="forbid")

    host: Optional[str] = None
    port: Optional[int] = Field(None, ge=1, le=65535)
    bind_host: Optional[str] = None
    # Issue #5312 / #6428: declared upstream proxies, and the opt-in to trust
    # their ``X-Operator-Id`` as the approval identity (default off).
    trusted_proxies: Optional[List[str]] = None
    trust_operator_header: Optional[bool] = None
    cors_origins: Optional[List[str]] = None
    allowed_origins: Optional[List[str]] = None
    auth_token: Optional[str] = None
    auth: Optional[GatewayAuthSchema] = None
    # Issue #6253: token -> [scopes] or {scopes: [...], agents: [...]}.
    auth_scopes: Optional[Dict[str, Union[List[str], OperatorGrantSchema]]] = None
    max_connections: Optional[int] = Field(None, ge=0)
    max_sessions_per_agent: Optional[int] = Field(None, ge=0)
    session_config: Optional[Dict[str, Any]] = None
    heartbeat_interval: Optional[int] = Field(None, ge=0)
    reconnect_timeout: Optional[int] = Field(None, ge=0)
    # Per-turn wall-clock ceiling (#3467). 0 = disabled (default).
    per_turn_timeout: Optional[float] = Field(None, ge=0)
    # Process isolation of a turn (#8580). Unset = in_process.
    executor: Optional[GatewayExecutorSchema] = Field(
        None, description="With kind subprocess, each turn of a WebSocket session runs in a new process that can be killed alone. Such a turn has no live token stream, denies tools that need approval and does not run hooks added in Python. The limits apply only to it. Set max_concurrent_runs to bound the number of processes. Read when the gateway starts.",
    )
    ssl_cert: Optional[str] = None
    ssl_key: Optional[str] = None
    max_buffered_bytes: Optional[int] = Field(None, ge=0)
    max_queued_frames: Optional[int] = Field(None, ge=0)
    # Admission control (#2454)
    max_concurrent_runs: Optional[int] = Field(None, ge=0)
    queue_depth: Optional[int] = Field(None, ge=0)
    overflow_policy: Optional[str] = None
    # Per-user inbound request budget (#6215). 0 = unlimited (default).
    per_user_per_minute: Optional[int] = Field(None, ge=0)
    # Shared admission state (#7061): ``{store: {backend: sqlite, path: ...}}``
    # or ``{store: {backend: redis, url: ...}}``
    admission: Optional[Dict[str, Any]] = Field(
        None, description="Share per_user_per_minute across workers on one host using a local SQLite file, or across replicas on different hosts using Redis. Store errors temporarily reject new turns.",
    )
    preauth_max_connections_per_ip: Optional[int] = Field(None, ge=0)
    max_unauthorized_frames: Optional[int] = Field(None, ge=0)
    # Graceful-drain windows (#2375 / #2533)
    drain_timeout: Optional[float] = Field(None, ge=0)
    reload_drain_timeout: Optional[float] = Field(None, ge=0)
    # Single-switch reliability preset (#2531)
    reliability: Optional[str] = None
    # Gateway-wide durable-runs opt-in (#4028). When true, gateway agents are
    # built with ExecutionConfig(durable=True) so each turn is journalled to the
    # core RunJournal. Default-off. Per-agent ``durable`` overrides this.
    durable_runs: Optional[bool] = None
    # Close-the-loop on permanently-undelivered replies (#3297). Opt-in; when
    # enabled a permanent delivery failure fires MESSAGE_UNDELIVERED and
    # best-effort sends a short plain-text notice on the same channel.
    notify_on_undelivered: Optional[bool] = None
    undelivered_template: Optional[str] = None
    # Notification policy (#6138): ``{defaults: {...}, recipients: {"<platform>:
    # <channel_id>": {categories, quiet_hours, timezone, detail}}}`` gating
    # categorised proactive sends (scheduled results = ``agent_finished``).
    notifications: Optional[Dict[str, Any]] = None
    # Additive protocol surfaces (#2715), liveness (#2798), health monitor
    api: Optional[Dict[str, Any]] = None
    liveness: Optional[Dict[str, Any]] = None
    health: Optional[HealthMonitorSchema] = None
    # Cluster-wide per-turn serialisation (#3643) and the global operator
    # emergency-stop / pause brake (#4220). Parsed by the core GatewayConfig
    # (TurnLockConfig / EmergencyStopConfig); declared here so ``extra="forbid"``
    # accepts the documented ``gateway.turn_lock`` / ``gateway.control`` blocks.
    turn_lock: Optional[Dict[str, Any]] = None
    # Shared by the turn lock, the webhook duplicate check and the sign-in limits.
    push: Optional[PushSchema] = None
    control: Optional[Dict[str, Any]] = None
    # Crash/shutdown forensics (#2436)
    forensics: Optional[Dict[str, Any]] = None
    # Blocks that the gateway runtime reads from this section. One missing here
    # makes ``gateway start`` refuse a documented setting (``extra="forbid"``).
    session: Optional[Dict[str, Any]] = None
    watchdog: Optional[Union[bool, str, Dict[str, Any]]] = None
    lifecycle: Optional[Dict[str, Any]] = None
    preflight: Optional[GatewayPreflightSchema] = None
    logging: Optional[Dict[str, Any]] = None
    # Publish trace events of each WebSocket and channel turn on the default
    # EventBus (#8577). Read at start: a change needs a restart.
    tracing: Optional[bool] = None
    hooks_idempotency: Optional[Union[str, Dict[str, Any]]] = None
    max_concurrent_runs_per_scope: Optional[int] = Field(None, ge=0)
    max_rss_mb: Optional[float] = Field(
        None, ge=0, allow_inf_nan=False,
        description="Memory limit of the gateway process in MiB. New turns are refused above it. Above 90% of it they wait for a running turn to end, if max_concurrent_runs is set too. 0 = no limit.",
    )
    revoke_on_secret_rotation: Optional[bool] = None
    # Hooks may be nested under ``gateway:`` for grouping
    hooks: Optional[List["HookSchema"]] = None
    # Outbound lifecycle sinks (#6140): shell commands run on core hook events
    # (event JSON on stdin) — the config-only counterpart to inbound ``hooks``.
    hooks_outbound: Optional[List["OutboundHookSchema"]] = None
    # Installed program that gives the gateway a public address (#8519)
    tunnel: Optional[Literal["cloudflared", "ngrok"]] = None

    @field_validator("overflow_policy")
    @classmethod
    def validate_overflow_policy(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ("reject", "queue", "shed_oldest"):
            raise ValueError(
                "overflow_policy must be one of 'reject', 'queue', 'shed_oldest'"
            )
        return v

    @field_validator("notifications")
    @classmethod
    def validate_notifications(
        cls, v: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        # Fail at load on an unknown category/detail or malformed quiet_hours
        # rather than silently at send time.
        if v:
            from ._notifications import NotificationGate

            NotificationGate(v)
        return v


class HookCoalesceSchema(BaseModel):
    """``hooks[].coalesce`` — mirrors core ``CoalesceConfig`` (#5867)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    group_key: str = Field(min_length=1)
    window_seconds: float = Field(default=30.0, gt=0)
    max_wait_seconds: float = Field(default=300.0, gt=0)

    @model_validator(mode="after")
    def validate_max_wait(self) -> "HookCoalesceSchema":
        if not self.group_key.strip():
            raise ValueError("coalesce.group_key must be a non-empty template")
        if self.max_wait_seconds < self.window_seconds:
            raise ValueError("coalesce.max_wait_seconds must be >= window_seconds")
        return self


class HookSchema(BaseModel):
    """Schema for a single inbound trigger hook (``hooks:`` entries, #2281).

    Mirrors ``praisonaiagents.gateway.hooks.HookConfig``; ``extra="allow"``
    keeps free-form extras (folded into ``metadata`` by ``HookConfig.from_dict``)
    while still requiring a non-empty ``path`` and a valid ``action``.
    """
    model_config = ConfigDict(extra="allow")

    path: str
    agent: Optional[str] = None
    action: str = "agent"
    auth: Optional[str] = None
    session_key: Optional[str] = None
    idempotency_key: Optional[str] = None
    deliver_to: Optional[str] = None
    message: Optional[str] = None
    enabled: bool = True
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # Provider signature verification (#3165)
    secret: Optional[str] = None
    signature_header: Optional[str] = None
    signature_algo: str = "sha256"
    signature_prefix: Optional[str] = None
    # Signature scheme + replay window (#5866)
    signature_scheme: Literal[
        "hmac_hex", "hmac_base64", "hmac_timestamped", "structured"
    ] = "hmac_hex"
    timestamp_header: Optional[str] = None
    signature_tolerance_seconds: int = Field(default=300, ge=0)
    # Event-type filtering (#3165)
    events: Optional[List[str]] = None
    event_header: Optional[str] = None
    # No-LLM pass-through delivery (#3165)
    deliver_only: bool = False
    # Burst coalescing (#5867): {group_key, window_seconds, max_wait_seconds}
    coalesce: Optional[HookCoalesceSchema] = None

    @field_validator("path")
    @classmethod
    def validate_path(cls, v: str) -> str:
        if not (v or "").strip().strip("/"):
            raise ValueError("hook 'path' must be a non-empty path segment")
        return v

    @field_validator("action")
    @classmethod
    def validate_action(cls, v: str) -> str:
        allowed = {"agent", "wake"}
        if v not in allowed:
            raise ValueError(
                f"Invalid hook action '{v}'. Must be one of: {', '.join(sorted(allowed))}"
            )
        return v


class OutboundHookSchema(BaseModel):
    """``gateway.hooks_outbound[]`` — a core ``CommandHook`` on lifecycle events (#6140)."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    command: str = Field(min_length=1)
    events: List[str] = Field(min_length=1)
    timeout: float = Field(default=30.0, gt=0)

    @field_validator("events")
    @classmethod
    def validate_events(cls, v: List[str]) -> List[str]:
        from praisonaiagents.hooks.types import HookEvent

        allowed = {e.value for e in HookEvent}
        bad = [e for e in v if e not in allowed]
        if bad:
            raise ValueError(f"Unknown hook event(s): {', '.join(bad)}")
        return v


# Resolve the forward references to ``HookSchema``/``OutboundHookSchema`` in
# ``GatewayServerSchema`` now that both are defined.
GatewayServerSchema.model_rebuild()


class GatewayConfigSchema(BaseModel):
    """Unified schema for gateway.yaml/bot.yaml configuration.
    
    This is the canonical schema that supports all configuration patterns:
    - Single-bot bot.yaml (platform + token + agent)
    - Gateway gateway.yaml (agents dict + channels dict with routing)
    - BotOS config (agent + platforms dict)
    """
    # Top-level fields for single-bot compatibility
    platform: Optional[str] = None
    token: Optional[str] = None
    # Slack Socket Mode needs an app-level token in addition to the bot token.
    # Accepted at the top level of a single-bot ``bot.yaml`` and carried into
    # the migrated Slack channel below so ``app_token`` is not silently dropped
    # (a plaintext top-level ``app_token`` used to never reach the adapter).
    app_token: Optional[Union[str, Dict[str, Any]]] = None
    # Single-bot access settings (Issue #5093): a ``bot.yaml`` may declare
    # them at the top level alongside ``platform:``/``token:``. They are
    # migrated onto the synthesised channel below so the ``praisonai bot start``
    # path wires them into BotConfig.
    unknown_user_policy: Optional[str] = None
    owner_user_id: Optional[str] = None
    allowed_users: _IdList = None
    allowlist: _IdList = None
    blocklist: _IdList = None
    allowed_channels: _IdList = None
    admin_users: _IdList = None
    user_allowed_commands: _IdList = None
    respond_to: _IdList = None  # these three: WhatsApp
    respond_to_groups: _IdList = None
    respond_to_all: Optional[Union[bool, str]] = None

    # Set by the single-bot migration when a top-level ``platform:`` was
    # declared. Credential-presence autofill uses it to refuse to bring up any
    # *other* platform behind the operator's back (a ``platform: telegram``
    # config must never start a Discord bot because ``DISCORD_BOT_TOKEN``
    # happened to be exported).
    _explicit_single_platform: Optional[str] = PrivateAttr(default=None)

    # Agent configuration (single or multiple)
    agent: Optional[AgentConfigSchema] = None
    agents: Optional[Dict[str, AgentConfigSchema]] = None
    
    # Channel configuration
    channels: Dict[str, ChannelConfigSchema] = Field(default_factory=dict)

    # Named sender sets referenced from channel allow/block lists as
    # ``group:<name>`` (Issue #5775); expanded by the gateway loader.
    # Built-in generics keep the published union order independent of typing's cache.
    access_groups: dict[str, str | int | list[str | int]] | None = None

    # Credential-presence auto-enablement (Issue #4779). When true (default),
    # the gateway auto-registers a channel for any known platform whose
    # credential env var(s) are present and that the user has neither declared
    # nor explicitly disabled — so ``export TELEGRAM_BOT_TOKEN=... && praisonai
    # gateway`` brings up a working bot with no ``channels:`` block. Explicit
    # ``channels:`` entries and ``enabled: false`` always win. Set to false to
    # restore the strict "must declare a channel" behaviour.
    auto_enable_from_env: bool = True
    
    # A top-level ``platform: email``: whose sender check counts (see ChannelConfigSchema).
    sender_auth_server: Optional[str] = None

    # Platform dict for BotOS compatibility
    platforms: Optional[Dict[str, Dict[str, Any]]] = None
    
    # Routing and daemon config
    routing: Optional[RoutingConfigSchema] = None
    daemon: Optional[DaemonConfigSchema] = None

    # Declarative recurring agent→channel deliveries (Issue #4913). Each entry
    # is coerced into a core ``ScheduleJob`` and loaded into the existing
    # ``ScheduleRunner`` store at boot, so an unattended automation lives in the
    # same file as agents/channels (config-as-code parity). Keyed by a stable
    # name used to derive an idempotent job id.
    #
    # Kept as raw dicts (not strict ``ScheduleConfigSchema``) so a single
    # malformed entry does not reject the entire gateway config and block
    # startup — the boot-time loader validates each entry independently and
    # skips only the bad one (best-effort). ``normalize_and_validate`` still
    # surfaces a warning per invalid entry so the operator sees it.
    schedules: Optional[Dict[str, Dict[str, Any]]] = None

    # Multi-agent conversation rooms (Issue #5768). Each ``rooms.<name>`` entry
    # (``agents:``/``roster:``, ``max_rounds``, ``max_messages``, ``lead``) is
    # parsed by core ``RoomConfig.from_dict`` and bound like an agent via
    # ``room:<name>``. ``voices: {member: channel}`` posts each member's turn
    # through that channel's bot. ``max_steps`` and ``permission_mode``
    # (``dont_ask`` or ``plan``) limit every member turn and only tighten.
    rooms: Optional[Dict[str, Dict[str, Any]]] = None

    # Downstream MCP tool servers (Issue #6004). Each ``mcp_servers.<name>``
    # (``command``/``args``/``env`` or ``url``/``headers``) is opened once as a
    # shared ``MCP`` client and handed to agents that list ``<name>`` in tools.
    mcp_servers: Optional[Dict[str, Union[Dict[str, Any], str]]] = None

    # Gateway server settings (host/port, drain_timeout, admission control,
    # etc.) and inbound trigger hooks. Kept as dicts/lists on this model so
    # downstream consumers (``gateway/server.py`` reads them via ``.get(...)``)
    # and existing dict-style access keep working, but validated field-by-field
    # in ``normalize_and_validate`` via ``GatewayServerSchema``/``HookSchema``
    # so a misspelled or mistyped server knob is rejected at load time with a
    # friendly, field-named error instead of being silently dropped (#3050).
    # Display defaults shared by the gateway and standalone plugin channels.
    display: Optional[Dict[str, Any]] = None

    gateway: Optional[Dict[str, Any]] = None
    hooks: Optional[List[Dict[str, Any]]] = None

    @field_validator("rooms")
    @classmethod
    def validate_rooms(
        cls, v: Optional[Dict[str, Dict[str, Any]]]
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        """Reject an unbuildable room at load time, naming it (Issue #5768)."""
        if v:
            from ._room import _room_config, _validate_routing, _validate_voices

            for name, data in v.items():
                try:
                    config = _room_config(name, data)
                    _validate_routing((data or {}).get("routing", "mentions"))
                    _validate_voices(config.name, (data or {}).get("voices"), config.roster)
                except (TypeError, ValueError) as e:
                    raise ValueError(f"rooms.{name}: {e}") from e
        return v

    @field_validator("unknown_user_policy")
    @classmethod
    def validate_top_level_unknown_user_policy(
        cls, v: Optional[str]
    ) -> Optional[str]:
        """Fail-closed on a typo'd top-level admission policy (Issue #5093).

        A top-level ``unknown_user_policy`` is only migrated onto a synthesised
        channel when ``platform`` is set and no ``channels:`` block exists, so
        without this it could be silently accepted (and ignored) in mixed
        configs. Validate it here too, sharing the channel-level rule.
        """
        return _normalize_unknown_user_policy(v)

    @field_validator("owner_user_id", mode="before")
    @classmethod
    def coerce_top_level_owner_user_id(cls, v):
        """Coerce an unquoted numeric top-level owner id (Issue #5093)."""
        return _coerce_owner_user_id(v)

    @model_validator(mode="after")
    def normalize_and_validate(self):
        """Normalize different config formats to canonical form and validate."""
        # Validate the gateway server block + inbound hooks field-by-field
        # (#3050). These are stored as dicts for downstream dict access, but a
        # typo/wrong-type/out-of-range value must fail closed here instead of
        # silently running with the default. ``GatewayServerSchema`` forbids
        # unknown keys, so ``drain_timout`` names itself in the error.
        if self.gateway is not None:
            GatewayServerSchema(**self.gateway)
        if self.hooks is not None:
            for entry in self.hooks:
                HookSchema(**entry)
        # Validate declarative schedules per-entry, non-fatally (#4913). A bad
        # schedule must NOT block the whole gateway from starting — the
        # boot-time loader already skips invalid entries — so we surface a
        # warning here for early operator feedback instead of raising.
        if self.schedules:
            import logging as _logging
            _log = _logging.getLogger(__name__)
            for _name, _spec in self.schedules.items():
                if not isinstance(_spec, dict):
                    _log.warning(
                        "Ignoring malformed schedule %r (not a mapping)", _name
                    )
                    continue
                try:
                    ScheduleConfigSchema(**_spec)
                except Exception as _e:
                    _log.warning("Ignoring invalid schedule %r: %s", _name, _e)
        # Migrate single-bot format (``platform:`` at top level).
        #
        # ``token:`` is deliberately NOT required here. Supplying the token via
        # the environment (``export TELEGRAM_BOT_TOKEN=...``) is the documented
        # way to run a single-bot ``bot.yaml``, and the old ``and self.token``
        # guard dropped the declared platform entirely in that case — leaving
        # ``channels`` empty so ``_autofill_channels_from_env`` below invented
        # channels from whatever unrelated credentials happened to be in the
        # environment. A config saying ``platform: telegram`` could therefore
        # start a *Discord* bot with no warning. The declared platform now
        # always wins, wherever its token comes from.
        if self.platform and not self.channels:
            declared_platform = self.platform.lower().strip()
            token = self.token
            if not token:
                # No inline token: point the channel at the declared platform's
                # own credential env var. This narrows nothing and widens
                # nothing — it resolves exactly the variable this platform
                # already documents, and an unset one degrades through the
                # existing "channel skipped" path rather than silently
                # switching platforms.
                token = self._credential_env_ref(declared_platform)
            channel_kwargs: Dict[str, Any] = {
                "platform": declared_platform,
                "token": token,
            }
            # Carry a top-level ``app_token`` (Slack Socket Mode's app-level
            # token) into the channel so it reaches the adapter. Without this a
            # plaintext top-level ``app_token`` was silently dropped and Socket
            # Mode fell back to (or failed on) the env var alone. Scoped to
            # Slack: ``app_token`` is Slack-specific, so forwarding it to a
            # non-Slack custom adapter with a strict constructor could keep the
            # channel from starting.
            if declared_platform == "slack" and self.app_token is not None:
                channel_kwargs["app_token"] = self.app_token
            # A security setting must not be dropped in silence (empty is refused by the adapter).
            if declared_platform == "email" and self.sender_auth_server is not None:
                channel_kwargs["sender_auth_server"] = self.sender_auth_server
            # Carry the top-level single-bot access settings (Issue #5093) onto
            # the synthesised channel so ``praisonai bot start`` wires them into
            # BotConfig. Only forward when set so channel defaults/validation are
            # unaffected when the operator omits them.
            from ._channel_access import top_level_access

            channel_kwargs.update(top_level_access(vars(self)))
            self.channels = {
                declared_platform: ChannelConfigSchema(**channel_kwargs)
            }
            self._explicit_single_platform = declared_platform

        else:
            from ._channel_access import top_level_access

            if ignored := top_level_access(vars(self)):
                logger.warning(
                    "Ignoring top-level %s: with `channels:` or `platforms:`, access "
                    "settings belong under each channel (channels.<name>.<setting>).",
                    ", ".join(ignored),
                )

        # Migrate BotOS platforms format to channels
        if self.platforms and not self.channels:
            for platform_name, platform_config in self.platforms.items():
                self.channels[platform_name] = ChannelConfigSchema(
                    platform=platform_name,
                    **platform_config
                )
                
        # Credential-presence auto-enablement (Issue #4779). Runs BEFORE the
        # "no channels configured" guard so a present platform credential
        # brings a channel up with zero ``channels:`` config. Explicit
        # ``channels:`` entries and ``enabled: false`` always win (handled
        # inside), so this is fully backward compatible.
        self._autofill_channels_from_env()

        # Drop channels the user explicitly disabled (``enabled: false``) so
        # they are neither started nor validated as active. Captured after
        # auto-enable (which already skips disabled platforms) so an explicit
        # opt-out stays authoritative.
        self.channels = {
            name: channel
            for name, channel in self.channels.items()
            if getattr(channel, "enabled", True)
        }

        # Ensure at least one channel is configured
        if not self.channels:
            raise ValueError(
                "No channels configured. Add at least one channel "
                "(telegram, discord, slack, whatsapp) to your config, "
                "or set a platform credential env var (e.g. "
                "TELEGRAM_BOT_TOKEN) to auto-enable one."
            )
            
        # Zero-code custom channels (Issue #4104): a channel may point at an
        # adapter class by dotted import string (``adapter: "pkg.mod:Class"``).
        # Lazily import and self-register any such adapter before validation so
        # the YAML/CLI surface can add a custom platform with no packaging or
        # bootstrap Python. No-op when no channel declares ``adapter``.
        self._register_adapter_refs()

        # Validate platform names against the platform registry (single source
        # of truth). This includes built-in platforms, entry-point discovered
        # channels (``praisonai.channels`` / ``praisonai.bots``), and any
        # channel registered at runtime via ``register_platform()``.
        try:
            from ._registry import list_platforms
            valid_platforms = set(list_platforms())
        except Exception:
            import logging
            logging.getLogger(__name__).debug(
                "Platform registry unavailable; falling back to built-in "
                "platform list.", exc_info=True
            )
            # Fall back to the built-in set (single source of truth) if the
            # registry is unavailable.
            try:
                from ._registry import _BUILTIN_PLATFORMS
                valid_platforms = set(_BUILTIN_PLATFORMS)
            except Exception:
                valid_platforms = {
                    "telegram", "discord", "slack", "whatsapp",
                    "email", "agentmail", "linear",
                }
        for name, channel in self.channels.items():
            platform = (channel.platform or name).lower()
            if platform not in valid_platforms:
                raise ValueError(
                    f"Unknown channel '{name}' (platform '{platform}'). "
                    f"Supported platforms: {', '.join(sorted(valid_platforms))}"
                )
                
        # Expand ``group:<name>`` for loaders that did not (``bot start``). Core
        # is only touched when groups are used, so older releases keep loading.
        from ._channel_access import split_ids, written_policy

        for name, channel in self.channels.items():
            for key in ("allowed_users", "allowlist", "blocklist"):
                ids = getattr(channel, key)
                if any(i.startswith("group:") for i in split_ids(ids)):
                    from praisonaiagents.bots.admission import expand_access_groups

                    ids = expand_access_groups(ids, self.access_groups)
                    setattr(channel, key, ids)
                    if key == "blocklist":
                        continue  # a group without members blocks nobody
                    channel.unknown_user_policy = (
                        written_policy({**vars(channel), key: ids or [""]}) or None
                    )

        # Set platform if not explicitly set
        for name, channel in self.channels.items():
            unnamed = not channel.platform
            channel.platform = channel.platform or name
            if isinstance(channel.routes, list) and channel.platform.lower() != "webhook":
                raise ValueError(
                    f"channel '{name}': 'routes' must map a context to an agent, "
                    "for example {default: assistant}. Only a webhook channel "
                    "takes a list"
                )
            channel._check_platform_mode()
            if unnamed:
                channel._report_unanswered()

        # Fail fast on route/binding targets that don't name a declared agent
        # (Issue #3468). A one-character typo in ``routes``/``routing`` or a
        # ``bindings`` ``agent`` key must not silently misroute to some other
        # agent at runtime — surface it here (and in ``gateway doctor``, which
        # loads via this schema) with the channel, the bad target, and the
        # closest valid agent id. Only enforced when ``agents:`` is declared,
        # so single-bot configs (top-level ``agent``/``platform``) are
        # unaffected and stay backward-compatible.
        self._validate_route_targets()

        # Wire plugin-declared config fields (Issue #2801): a channel registered
        # with a descriptor can resolve env fallbacks and enforce its required
        # fields. Descriptor lookup is best-effort — built-in platforms without
        # a descriptor are unaffected.
        try:
            from ._registry import get_platform_descriptor
        except Exception:
            get_platform_descriptor = None
        if get_platform_descriptor is not None:
            for name, channel in self.channels.items():
                platform = (channel.platform or name).lower()
                try:
                    descriptor = get_platform_descriptor(platform)
                except Exception:
                    descriptor = None
                if descriptor is not None:
                    channel.apply_channel_descriptor(descriptor)

        return self

    def _default_agent_id(self) -> str:
        """Resolve the agent id to route auto-enabled channels to (#4779).

        Prefer a declared ``routing.default``, then an agent named ``default`` and
        the first declared ``agents:`` key. Single-bot configs use their agent
        name or fall back to ``"assistant"``.
        """
        default = self.routing.default if self.routing else ""
        declared_room = (
            default.startswith("room:")
            and default.removeprefix("room:") in (self.rooms or {})
        )
        if default and (not self.agents or default in self.agents or declared_room):
            return default
        if self.agents:
            return "default" if "default" in self.agents else next(iter(self.agents))
        if self.agent and getattr(self.agent, "name", None):
            return self.agent.name
        return "assistant"

    def _autofill_channels_from_env(self) -> None:
        """Auto-register channels from present platform credentials (#4779).

        For every registered platform whose credential env var(s) are all
        present, and which the user has neither declared under ``channels:``
        nor explicitly disabled (``enabled: false``), register a channel with
        default routes (all traffic → the default agent). No-op when
        ``auto_enable_from_env`` is false. Explicit config always wins: a
        platform already present in ``self.channels`` (enabled or disabled) is
        never touched. Best-effort — a registry failure leaves ``channels``
        unchanged so the existing "no channels" guard still applies.
        """
        if not self.auto_enable_from_env:
            return
        try:
            from ._registry import (
                get_platform_credential_env,
                list_platforms,
            )
        except Exception:  # pragma: no cover - registry always in-tree
            return

        # Platforms the user already spoke to — by config key or by the
        # channel's ``platform`` — must not be auto-enabled again (explicit
        # config, incl. an explicit ``enabled: false`` opt-out, wins).
        declared = set()
        for name, channel in self.channels.items():
            declared.add(name.lower())
            plat = getattr(channel, "platform", None)
            if plat:
                declared.add(plat.lower())

        try:
            platforms = list(list_platforms())
        except Exception:
            return

        default_agent = self._default_agent_id()
        # A single-bot config that names one ``platform:`` has *declared* what
        # it wants to run. Auto-enabling a second platform from an unrelated
        # credential that happens to be in the environment would silently widen
        # the config beyond what the operator wrote, so it is refused — loudly,
        # naming each platform that was skipped and how to opt in.
        explicit_single = self._explicit_single_platform
        skipped_for_explicit: List[str] = []
        for platform in platforms:
            key = platform.lower()
            if key in declared:
                continue
            try:
                cred_vars = get_platform_credential_env(key)
            except Exception:
                cred_vars = ()
            if not cred_vars:
                continue
            if not all(os.environ.get(v) for v in cred_vars):
                continue
            if explicit_single is not None and key != explicit_single:
                skipped_for_explicit.append(key)
                continue
            self.channels[key] = ChannelConfigSchema(
                platform=key,
                token="${%s}" % cred_vars[0],
                routes={
                    "dm": default_agent,
                    "group": default_agent,
                    "default": default_agent,
                },
            )
            logger.info(
                "Auto-enabled channel %r from %s", key, cred_vars[0]
            )

        if skipped_for_explicit:
            logger.warning(
                "Config declares 'platform: %s'; NOT auto-enabling %s despite "
                "their credentials being present in the environment. The "
                "declared platform wins. To run them too, list them under "
                "'channels:' explicitly.",
                explicit_single,
                ", ".join(sorted(skipped_for_explicit)),
            )

    @staticmethod
    def _credential_env_ref(platform: str) -> str:
        """``"${ENV}"`` for a platform's primary credential var, else ``""``.

        Used by the single-bot migration when ``platform:`` is declared without
        an inline ``token:``. Resolves only the variable that *this* platform
        already documents — it discovers nothing new from the environment.
        """
        try:
            from ._registry import get_platform_credential_env

            cred_vars = get_platform_credential_env(platform)
        except Exception:
            return ""
        if not cred_vars:
            return ""
        return "${%s}" % cred_vars[0]

    def _register_adapter_refs(self) -> None:
        """Import & self-register any channel declaring an ``adapter:`` ref.

        Restores the CLI/YAML surface for custom channels (Issue #4104): a
        channel whose ``adapter`` is a dotted ``"module:Class"`` import string
        is lazily imported, validated against the core ``BasePlatformAdapter``
        protocol, and registered under the channel key (using the class's own
        descriptor when it self-describes) before platform validation runs.

        Backward compatible: channels without ``adapter`` are untouched, and an
        adapter whose ``platform`` name is already registered is left as-is so
        an explicit ``platform:`` still wins.
        """
        for name, channel in self.channels.items():
            ref = getattr(channel, "adapter", None)
            if not ref:
                continue
            platform = (channel.platform or name).lower()
            try:
                from ._registry import (
                    list_platforms,
                    register_platform,
                    resolve_adapter,
                )
            except Exception:  # pragma: no cover - registry always in-tree
                return
            # Respect an already-registered platform (built-in, entry point, or
            # prior programmatic registration) — don't let an import string
            # shadow it.
            try:
                if platform in {p.lower() for p in list_platforms()}:
                    continue
            except Exception:
                pass

            adapter_cls = self._import_adapter_ref(ref)
            descriptor = None
            candidate = getattr(adapter_cls, "channel_descriptor", None)
            if candidate is not None:
                try:
                    descriptor = candidate() if callable(candidate) else candidate
                except Exception:
                    descriptor = None
            register_platform(platform, adapter_cls, descriptor=descriptor)
            # Make sure the channel carries the resolved platform name so the
            # rest of validation/startup resolves the freshly-registered class.
            channel.platform = platform
            # Sanity-check the registration is now resolvable (surfaces a broken
            # loader immediately rather than at startup).
            try:
                resolve_adapter(platform)
            except Exception as exc:  # pragma: no cover - defensive
                raise ValueError(
                    f"Channel '{name}' adapter '{ref}' failed to register: {exc}"
                ) from exc

    @staticmethod
    def _import_adapter_ref(ref: str):
        """Import a ``"module:Class"`` adapter ref and validate the protocol.

        Raises a clear ``ValueError`` on a malformed ref, a missing module or
        attribute, or a class that is not a ``BasePlatformAdapter`` subclass.
        """
        if not isinstance(ref, str) or ":" not in ref:
            raise ValueError(
                f"Invalid channel adapter ref {ref!r}: expected dotted "
                "'module.path:ClassName'."
            )
        module_path, _, class_name = ref.partition(":")
        module_path = module_path.strip()
        class_name = class_name.strip()
        if not module_path or not class_name:
            raise ValueError(
                f"Invalid channel adapter ref {ref!r}: expected dotted "
                "'module.path:ClassName'."
            )
        import importlib

        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ValueError(
                f"Channel adapter module '{module_path}' could not be "
                f"imported: {exc}"
            ) from exc
        try:
            adapter_cls = getattr(module, class_name)
        except AttributeError as exc:
            raise ValueError(
                f"Channel adapter class '{class_name}' not found in "
                f"module '{module_path}'."
            ) from exc
        try:
            from praisonaiagents.bots import BasePlatformAdapter
        except Exception:  # pragma: no cover - core always present in-tree
            BasePlatformAdapter = None
        if (
            BasePlatformAdapter is not None
            and isinstance(adapter_cls, type)
            and not issubclass(adapter_cls, BasePlatformAdapter)
        ):
            raise ValueError(
                f"Channel adapter '{ref}' must subclass BasePlatformAdapter."
            )
        return adapter_cls

    def _validate_route_targets(self) -> None:
        """Fail fast when a route/binding names an undeclared agent (#3468).

        Cross-checks every channel's ``routes``/``routing`` targets (including
        the ``default`` slot) and each ``bindings`` entry's ``agent`` against
        the declared ``agents:`` map. A typo becomes an actionable load-time
        error naming the channel, the bad target, and the closest valid agent
        id — instead of a runtime ``logger.warning`` and a silent misroute.

        Only runs when ``agents:`` is declared. Single-bot configs (top-level
        ``agent``/``platform``) have no agent map to check against and are
        left untouched for backward compatibility.
        """
        agent_ids = set(self.agents or {})
        if not agent_ids:
            return
        # Declared rooms are routable as ``room:<name>`` (Issue #5768).
        agent_ids |= {f"room:{name}" for name in (self.rooms or {})}

        import difflib

        def _hint(target: str) -> str:
            valid = ", ".join(sorted(agent_ids))
            close = difflib.get_close_matches(target, agent_ids, n=1)
            if close:
                return f"did you mean '{close[0]}'? valid agents: {valid}"
            return f"valid agents: {valid}"

        for ch_name, channel in self.channels.items():
            if isinstance(channel.routes, list):
                routes = {
                    str(number): route.get("agent")
                    for number, route in enumerate(channel.routes, 1)
                }
                named = {
                    target
                    for target in (*routes.values(), *(channel.routing or {}).values())
                    if target is not None
                }
                if len(named) > 1:
                    raise ValueError(
                        f"channel '{ch_name}' names more than one agent in its "
                        f"routes ({', '.join(sorted(map(str, named)))}); a webhook "
                        "channel runs one agent, so use one channel for each agent"
                    )
            else:
                routes = dict(channel.routes or {})
            if channel.routing:
                routes.update(channel.routing)
            for slot, target in routes.items():
                if target is not None and target not in agent_ids:
                    raise ValueError(
                        f"channel '{ch_name}' route '{slot}' -> unknown agent "
                        f"'{target}'; {_hint(target)}"
                    )
            for binding in channel.bindings or []:
                target = binding.get("agent") if isinstance(binding, dict) else None
                if target is not None and target not in agent_ids:
                    raise ValueError(
                        f"channel '{ch_name}' binding -> unknown agent "
                        f"'{target}'; {_hint(target)}"
                    )
        # A room voice must name a declared channel, or its turns would
        # silently fall back into the combined reply. Case-insensitive, like
        # the runtime lookup (``_resolve_channel_bot``).
        declared = {
            str(c).lower(): str(getattr(cfg, "platform", "") or c).lower()
            for c, cfg in (self.channels or {}).items()
        }
        for room_name, data in (self.rooms or {}).items():
            for member, channel in ((data or {}).get("voices") or {}).items():
                if str(channel).lower() not in declared:
                    valid = ", ".join(sorted(self.channels or {})) or "none declared"
                    raise ValueError(
                        f"rooms.{room_name}.voices.{member} -> unknown channel "
                        f"'{channel}'; valid channels: {valid}"
                    )
                if declared[str(channel).lower()] != "telegram":
                    raise ValueError(
                        f"rooms.{room_name}.voices.{member} -> channel '{channel}' "
                        "is not a Telegram channel; voices post only in Telegram groups"
                    )


# Legacy alias for backward compatibility
BotYamlSchema = GatewayConfigSchema


def _allow_integer_owner_id(node: Any) -> None:
    """Widen an ``owner_user_id`` property to also accept an integer (#5414).

    ``GatewayConfigSchema``/``ChannelConfigSchema`` type ``owner_user_id`` as
    ``Optional[str]`` but a ``mode="before"`` validator (``_coerce_owner_user_id``)
    accepts an unquoted numeric YAML id (``owner_user_id: 987654321``) by casting
    it to ``str``. Pydantic emits the schema from the *field type* only, so the
    published schema would reject a config the runtime explicitly accepts. Mirror
    the runtime coercion by adding ``integer`` to the allowed types so editor/CI
    validation agrees with the gateway.
    """
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    owner = props.get("owner_user_id")
    if not isinstance(owner, dict):
        return
    variants = owner.get("anyOf")
    if isinstance(variants, list):
        has_int = any(
            isinstance(v, dict) and v.get("type") == "integer" for v in variants
        )
        if not has_int:
            variants.append({"type": "integer"})
    elif owner.get("type") == "string":
        owner.pop("type", None)
        owner["anyOf"] = [{"type": "string"}, {"type": "integer"}]


def _allow_env_ref_list(node: Any, field_names: tuple) -> None:
    """Allow an array-typed field to also be a single ``${ENV}`` string (#5414).

    ``${VAR}`` references are expanded *before* validation at load time, so an
    operator may author ``allowed_users: ${TELEGRAM_ALLOWED_USERS}`` and have it
    expand to a list. Editors validate the *unexpanded* YAML, so the published
    schema must accept the string form for these fields too; otherwise it
    false-flags a config the runtime happily accepts.
    """
    if not isinstance(node, dict):
        return
    props = node.get("properties")
    if not isinstance(props, dict):
        return
    for name in field_names:
        field = props.get(name)
        if not isinstance(field, dict):
            continue
        if field.get("type") == "array":
            array_variant = {k: v for k, v in field.items() if k not in ("default", "title")}
            new_field: Dict[str, Any] = {
                "anyOf": [array_variant, {"type": "string"}]
            }
            if "default" in field:
                new_field["default"] = field["default"]
            if "title" in field:
                new_field["title"] = field["title"]
            props[name] = new_field
        elif isinstance(field.get("anyOf"), list):
            variants = field["anyOf"]
            if not any(
                isinstance(v, dict) and v.get("type") == "string" for v in variants
            ):
                variants.append({"type": "string"})


def gateway_config_json_schema() -> Dict[str, Any]:
    """Canonical JSON Schema for ``gateway.yaml`` / ``bot.yaml`` (draft-07).

    Derived directly from :class:`GatewayConfigSchema` (Pydantic's
    ``model_json_schema``) and decorated with the standard ``$schema``/``$id``/
    ``title`` metadata so the artefact is self-describing and mirrors the
    ``agents.yaml`` convention (``generate_agents_schema``). This is the single
    source of truth surfaced to editors (via the ``# yaml-language-server``
    header) and to CI linting, so a mistyped key is flagged at author time
    instead of only at gateway startup.

    The raw ``model_json_schema()`` is post-processed so the *published* schema
    faithfully reflects what the runtime actually validates (#5414):

    - ``gateway`` / ``hooks`` are stored as opaque ``Dict``/``List[Dict]`` on the
      model for downstream dict-style access, but validated field-by-field at
      load time via :class:`GatewayServerSchema` / :class:`HookSchema`
      (``extra="forbid"`` for the server block). Inline those typed schemas so a
      misspelled server knob (``drain_timout``) or hook key is caught at author
      time, not only at startup.
    - ``owner_user_id`` (top-level and per-channel) also accepts an integer,
      mirroring the runtime ``str(...)`` coercion of unquoted numeric ids.
    - Unknown top-level keys are rejected so a typo (``auto_enable_from_en``)
      that the runtime silently ignores is surfaced while authoring. Channel
      configs keep ``additionalProperties`` open for plugin-declared keys.
    """
    from ._config_compose import INCLUDE_KEY

    base = GatewayConfigSchema.model_json_schema()
    defs = base.setdefault("$defs", {})

    # Inline the typed gateway-server + hook schemas so the published schema
    # carries the same field-by-field constraints the runtime enforces, instead
    # of the opaque ``{"type": "object"}`` Pydantic emits for ``Dict[str, Any]``.
    server_schema = GatewayServerSchema.model_json_schema(
        ref_template="#/$defs/{model}"
    )
    for name, definition in server_schema.pop("$defs", {}).items():
        defs.setdefault(name, definition)
    defs["GatewayServerSchema"] = server_schema

    hook_schema = HookSchema.model_json_schema(ref_template="#/$defs/{model}")
    for name, definition in hook_schema.pop("$defs", {}).items():
        defs.setdefault(name, definition)
    defs["HookSchema"] = hook_schema

    props = base.get("properties", {})
    if "gateway" in props:
        props["gateway"] = {
            "anyOf": [{"$ref": "#/$defs/GatewayServerSchema"}, {"type": "null"}],
            "default": None,
            "title": props["gateway"].get("title", "Gateway"),
        }
    if "hooks" in props:
        props["hooks"] = {
            "anyOf": [
                {"type": "array", "items": {"$ref": "#/$defs/HookSchema"}},
                {"type": "null"},
            ],
            "default": None,
            "title": props["hooks"].get("title", "Hooks"),
        }

    # Accept unquoted numeric owner ids wherever they appear (top level +
    # ChannelConfigSchema), matching the runtime coercion.
    _allow_integer_owner_id(base)
    channel_def = defs.get("ChannelConfigSchema")
    if isinstance(channel_def, dict):
        _allow_integer_owner_id(channel_def)
        # ``${VAR}`` env references are substituted BEFORE validation at load time
        # (``validate_gateway_config``), so a list-typed field may legitimately be
        # authored as a single ``${ENV}`` string that expands to a list. The
        # scaffolder writes ``allowed_users: ${TELEGRAM_ALLOWED_USERS}``, so an
        # editor validating the *authored* (unexpanded) YAML must accept the
        # string form too — otherwise the schema false-flags a config the runtime
        # accepts. Widen the array-typed env-ref channel fields accordingly.
        _allow_env_ref_list(channel_def, ("allowed_users", "allowlist", "blocklist"))

    # Reject unknown top-level keys so an author-time typo is caught (the runtime
    # silently ignores it, keeping the mistyped opt-out ineffective). Channels
    # keep ``additionalProperties`` open for plugin-declared config keys.
    #
    # ``config_version`` is not a ``GatewayConfigSchema`` field — it is stamped at
    # the top level by the doctor/start config-version machinery (and shipped in
    # the sample ``gateway.yaml``). Declare it so the stricter schema accepts a
    # stamped/migrated config instead of false-flagging it.
    base.setdefault("properties", {}).setdefault(
        "config_version",
        {
            "type": "integer",
            "title": "Config Version",
            "description": (
                "Stamped by `praisonai gateway doctor --fix` / `start` to track "
                "config migrations. Managed automatically."
            ),
        },
    )
    props[INCLUDE_KEY] = {
        "title": "Configuration Includes",
        "description": "YAML files relative to this file, composed in order before applying its overrides.",
        "anyOf": [
            {"type": "string"},
            {"type": "array", "items": {"type": "string"}},
        ],
    }
    base.setdefault("additionalProperties", False)

    schema: Dict[str, Any] = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "$id": GATEWAY_SCHEMA_URL,
        **base,
        "title": "PraisonAI Gateway / Bot Configuration",
        "description": (
            "Schema for gateway.yaml / bot.yaml consumed by the PraisonAI "
            "gateway and single-bot runtime (gateway server, agents, channels, "
            "routing, schedules, hooks, streaming and delivery)."
        ),
    }
    return schema


def validate_gateway_config(raw: Dict[str, Any], apply_env_substitution: bool = True) -> GatewayConfigSchema:
    """Validate a raw YAML dict against the unified gateway config schema.
    
    Args:
        raw: Parsed YAML dictionary
        apply_env_substitution: Whether to apply ${VAR} substitution
        
    Returns:
        Validated GatewayConfigSchema
        
    Raises:
        ValueError: With human-friendly error messages
    """
    # Apply environment variable substitution if requested
    if apply_env_substitution:
        from praisonai_bot._code_bridge import import_code_module

        substitute_env_vars = import_code_module("praisonai_code.cli.utils.env_utils").substitute_env_vars
        raw = substitute_env_vars(raw)
        
    try:
        return GatewayConfigSchema(**raw)
    except Exception as e:
        # Re-raise with user-friendly message
        msg = str(e)
        # Strip pydantic internals for cleaner output
        if "validation error" in msg.lower():
            lines = msg.split("\n")
            clean_lines = [line for line in lines if line.strip() and not line.strip().startswith("For further")]
            msg = "\n".join(clean_lines)
        raise ValueError(f"Invalid gateway/bot configuration:\n{msg}") from None


def validate_bot_config(raw: Dict[str, Any]) -> GatewayConfigSchema:
    """Validate a raw YAML dict against the bot config schema.
    
    Legacy function for backward compatibility.
    
    Args:
        raw: Parsed YAML dictionary
        
    Returns:
        Validated GatewayConfigSchema
        
    Raises:
        ValueError: With human-friendly error messages
    """
    return validate_gateway_config(raw)


def load_and_validate_gateway_yaml(path: str, apply_env_substitution: bool = True) -> GatewayConfigSchema:
    """Load and validate a gateway.yaml or bot.yaml file.
    
    This is the canonical loader for all bot/gateway configurations.
    
    Args:
        path: Path to the YAML file
        apply_env_substitution: Whether to apply ${VAR} substitution
        
    Returns:
        Validated config schema
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If config is invalid
    """
    import yaml
    
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Config file not found: {path}\n"
            f"Run 'praisonai onboard' to create one, or create it manually."
        )
    
    # Load env file if not already loaded
    from praisonai_bot._code_bridge import import_code_module

    load_env_file = import_code_module("praisonai_code.cli.utils.env_utils").load_env_file
    load_env_file()
    
    from praisonai_bot.bots._config_compose import load_config_to_run

    raw = load_config_to_run(path) or {}

    return validate_gateway_config(raw, apply_env_substitution)


def load_and_validate_bot_yaml(path: str) -> GatewayConfigSchema:
    """Load and validate a bot.yaml file.
    
    Legacy function for backward compatibility.
    
    Args:
        path: Path to the YAML file
        
    Returns:
        Validated config schema
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If config is invalid
    """
    return load_and_validate_gateway_yaml(path)


def migrate_legacy_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Migrate legacy configuration formats to the canonical schema.
    
    Handles migration from:
    - Old single-bot format (top-level platform/token)
    - Old BotOS format (platforms dict)
    - Old gateway format (missing security defaults)
    
    Args:
        raw: Raw configuration dictionary
        
    Returns:
        Migrated configuration dictionary
    """
    migrated = dict(raw)
    
    # Log migrations for transparency
    migrations = []
    
    # Migrate old allowed_users string to list
    if "channels" in migrated:
        for channel_name, channel in migrated["channels"].items():
            if isinstance(channel.get("allowed_users"), str):
                ids = [u.strip() for u in channel["allowed_users"].split(",") if u.strip()]
                # "" stays "" so the schema can tell it from an unset list.
                channel["allowed_users"] = ids or ""
                migrations.append(f"Migrated {channel_name}.allowed_users from string to list")
                
            # Set secure defaults if not specified
            if "group_policy" not in channel:
                channel["group_policy"] = "mention_only"
                migrations.append(f"Set {channel_name}.group_policy to secure default 'mention_only'")
                
    # Log any migrations performed
    if migrations:
        logger.info(f"Config migrations applied: {'; '.join(migrations)}")
        
    return migrated
