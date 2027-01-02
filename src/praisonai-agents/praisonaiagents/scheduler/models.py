"""
Schedule models for PraisonAI Agents.

Lightweight dataclasses — no heavy dependencies.
"""

import json
import math
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional


def turn_tool_limits() -> Optional[Dict[str, Any]]:
    """Tool limits of the running chat turn, for a job that it makes or rewrites."""
    # No turn is running unless the module was imported already.
    execution = sys.modules.get("praisonaiagents.agent.tool_execution")
    limits = getattr(execution, "turn_tool_limits", None)
    return limits() if limits is not None else None


def _coerce_optional_float(value: Any) -> Optional[float]:
    """Coerce a persisted/hand-edited value to ``Optional[float]``.

    A hand-written config.yaml may quote a numeric field (``'3600'``) so it
    arrives as a string. Left as-is it would raise ``TypeError`` in a later
    numeric comparison (e.g. the misfire age check), aborting the whole claim
    pass and starving every other due job. Coerce leniently: ``None`` stays
    ``None``; a non-numeric value is treated as unset rather than exploding.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


def _idle_threshold(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    seconds = _coerce_optional_float(value)
    return seconds if seconds is not None and math.isfinite(seconds) and seconds >= 0 else None


@dataclass
class Schedule:
    """When to run a scheduled job.

    Supports three kinds:
    - ``every``: recurring interval in seconds
    - ``cron``: 5-field cron expression (requires optional ``croniter``)
    - ``at``: one-shot ISO 8601 timestamp
    """

    kind: Literal["every", "cron", "at"] = "every"
    every_seconds: Optional[int] = None
    cron_expr: Optional[str] = None
    at: Optional[str] = None
    tz: Optional[str] = None

    # ── serialisation ────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"kind": self.kind}
        if self.every_seconds is not None:
            d["every_seconds"] = self.every_seconds
        if self.cron_expr is not None:
            d["cron_expr"] = self.cron_expr
        if self.at is not None:
            d["at"] = self.at
        if self.tz is not None:
            d["tz"] = self.tz
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Schedule":
        return cls(
            kind=d.get("kind", "every"),
            every_seconds=d.get("every_seconds"),
            cron_expr=d.get("cron_expr"),
            at=d.get("at"),
            tz=d.get("tz"),
        )


@dataclass
class DeliveryTarget:
    """Where to deliver the result when a scheduled job fires.

    Attributes:
        channel: Platform name (``"telegram"``, ``"discord"``,
                 ``"slack"``, ``"whatsapp"``).
        channel_id: Platform-specific chat / channel / group ID.
        thread_id: Optional thread ID for threaded delivery.
        session_id: Optional session ID to preserve conversation
                    context when the cron fires.
        deliver: Optional routing token (e.g., "origin", "telegram", "all").
                 Takes precedence over channel/channel_id when set.
        continuable: When ``True`` (default) a delivered result seeds a
                    resumable session so the user's reply in the same chat
                    resumes the job's conversation with full context — the
                    delivery is a *conversation opener*, not a dead-end.
                    Set ``False`` for pure fire-and-forget notifications.
                    A declarable contract only; the seeding itself is done by
                    the gateway delivery path in the ``praisonai-bot`` layer.
    """

    channel: str = ""
    channel_id: str = ""
    thread_id: Optional[str] = None
    session_id: Optional[str] = None
    deliver: str = ""
    continuable: bool = True
    account: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "channel": self.channel,
            "channel_id": self.channel_id,
        }
        if self.thread_id is not None:
            d["thread_id"] = self.thread_id
        if self.session_id is not None:
            d["session_id"] = self.session_id
        if self.deliver:
            d["deliver"] = self.deliver
        if self.account:
            d["account"] = self.account
        # Only persist when opting out — the default (True) is implied by
        # absence so existing serialised targets keep behaving unchanged.
        if not self.continuable:
            d["continuable"] = False
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DeliveryTarget":
        return cls(
            channel=d.get("channel", ""),
            channel_id=d.get("channel_id", ""),
            thread_id=d.get("thread_id"),
            session_id=d.get("session_id"),
            deliver=d.get("deliver", ""),
            continuable=d.get("continuable", True),
            account=d.get("account"),
        )

    @classmethod
    def parse(cls, token: str) -> Optional["DeliveryTarget"]:
        """Parse a ``deliver`` token into a :class:`DeliveryTarget`.

        Accepts the same symbolic grammar the delivery router resolves, so a
        scheduled/interval agent can be told where to send its result from
        Python, YAML or the CLI without constructing the model by hand:

        - ``""`` / ``None`` → ``None`` (no delivery configured).
        - ``"telegram"`` → platform only; the router resolves the platform's
          home channel (``channel="telegram"``, ``deliver="telegram"``).
        - ``"telegram:123456"`` → explicit channel
          (``channel="telegram"``, ``channel_id="123456"``).
        - ``"telegram:123456:789"`` → explicit channel + thread
          (``thread_id="789"``).
        - ``"origin"`` / ``"all"`` → routing token preserved in ``deliver`` for
          the router to resolve (no concrete channel here).

        Args:
            token: A delivery token string.

        Returns:
            A :class:`DeliveryTarget`, or ``None`` when the token is empty.

        Raises:
            ValueError: A ``platform:chat_id`` token with an empty platform or chat.
        """
        if not token or not str(token).strip():
            return None
        token = str(token).strip()

        # Symbolic routing tokens carry no concrete channel here; the router
        # resolves them (e.g. "origin" needs request context, "all" fans out).
        if token.lower() in ("origin", "all"):
            return cls(deliver=token.lower())

        if ":" in token:
            parts = [p.strip() for p in token.split(":")]
            channel = parts[0]
            channel_id = parts[1] if len(parts) > 1 else ""
            thread_id = parts[2] if len(parts) > 2 and parts[2] else None
            if not channel or not channel_id:
                raise ValueError(
                    f"Invalid delivery target '{token}': expected "
                    "'<platform>:<chat_id>[:<thread_id>]', or '<platform>' alone "
                    "for its home channel"
                )
            return cls(
                channel=channel,
                channel_id=channel_id,
                thread_id=thread_id,
                deliver=token,
            )

        # Bare platform name → resolve to its home channel via the router.
        return cls(channel=token, deliver=token)

    def preview(self, *, session_target: str = "") -> str:
        """Return a human-readable, dry-run preview of where this will deliver.

        A pure, dependency-free description of the resolved destination so the
        creator — user, agent, or a blueprint accept — sees "where will this
        go?" the moment a scheduled / agent-initiated send is created, not only
        at fire time. Symbolic tokens (``origin`` / ``all``) are surfaced as
        such; concrete targets render as ``platform:channel_id[:thread_id]``.

        Args:
            session_target: Optional ``"main"`` / ``"isolated"`` session hint to
                append (e.g. ``" (session main)"``), when known by the caller.

        Returns:
            A short, display-only string such as ``"telegram:@alice"`` or
            ``"telegram:123:789 (session main)"``.
        """
        token = (self.deliver or "").strip()
        symbolic = token.lower()
        if symbolic in ("origin", "all"):
            base = symbolic
        elif self.channel:
            base = self.channel
            if self.channel_id:
                base = f"{base}:{self.channel_id}"
            if self.thread_id:
                base = f"{base}:{self.thread_id}"
        else:
            base = token or "<unrouted>"
        if session_target:
            base = f"{base} (session {session_target})"
        return base


@dataclass
class RunRecord:
    """A single execution record for a scheduled job.

    Attributes:
        job_id: ID of the job that was executed.
        job_name: Human-readable name of the job.
        status: Execution status. One of ``"succeeded"``, ``"failed"``,
                ``"skipped"``, ``"no_change"``, ``"missed"`` or ``"abandoned"``. ``"no_change"``
                is the stateful "monitor mode" outcome — a watched source was
                unchanged since the last tick, so the model turn was suppressed
                silently (no tokens, no delivery). It is distinct from
                ``"skipped"`` (a generic gate go/no-go) so an operator can tell
                "nothing changed" apart from "the gate said don't run".
                ``"missed"`` records a recurring occurrence that landed while
                the process was down and fell outside the job's
                ``misfire_grace_seconds`` — it was not run, but is recorded
                (not silently dropped) so an operator can see the gap.
                ``"abandoned"`` records a claimed run whose lease expired
                without completing (crash or restart mid-run).
        result: Agent response text (truncated if very long).
        error: Error message if status is ``"failed"``.
        duration: Wall-clock seconds for execution.
        delivered: Whether result was delivered to a channel bot.
        timestamp: Epoch timestamp of execution.
    """

    job_id: str
    job_name: str = ""
    status: Literal["succeeded", "failed", "skipped", "no_change", "missed", "abandoned"] = "succeeded"
    result: Optional[str] = None
    error: Optional[str] = None
    duration: float = 0.0
    delivered: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "job_name": self.job_name,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "duration": self.duration,
            "delivered": self.delivered,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RunRecord":
        return cls(
            job_id=d.get("job_id", ""),
            job_name=d.get("job_name", ""),
            status=d.get("status", "succeeded"),
            result=d.get("result"),
            error=d.get("error"),
            duration=d.get("duration", 0.0),
            delivered=d.get("delivered", False),
            timestamp=d.get("timestamp", time.time()),
        )


@dataclass
class ScheduleJob:
    """A persisted scheduled job.

    Attributes:
        id: Unique identifier (auto-generated).
        name: Human-readable name.
        schedule: When to run.
        message: Prompt / payload to deliver when triggered.
        agent_id: Optional owning agent.
        session_target: ``"main"`` injects into running session;
                        ``"isolated"`` creates a fresh agent turn.
        session_id: Optional conversation a ``"main"`` job continues,
                    independent of ``delivery`` so a silent job can keep
                    context without a notification channel. Ignored for
                    ``"isolated"`` jobs; when unset a ``"main"`` job falls
                    back to the legacy ``delivery.session_id``.
        enabled: Toggle without deleting.
        delete_after_run: Auto-remove after first execution (one-shot).
                          Sugar for ``max_runs=1``; either retires the job.
        max_runs: Optional run-count bound for a recurring schedule — fire at
                  most this many times, then auto-remove (generalises
                  ``delete_after_run``). ``None`` (default) means unbounded.
        run_count: Number of times the job has fired; incremented on each
                   claim. Compared against ``max_runs`` to retire a spent job.
        until: Optional ISO 8601 wall-clock instant after which a recurring
               schedule stops firing and is retired (timezone-resolved exactly
               like ``at`` via ``localize_wall_clock``). ``None`` ⇒ no end date.
        created_at: Epoch timestamp.
        last_run_at: Epoch timestamp of most recent execution.
        delivery: Optional delivery target for routing results back
                  to a channel bot (e.g. Telegram chat).
        origin: Optional original delivery target where the job was created
                (for "origin" token resolution).
        failure_delivery: Optional separate target for operational notices
                (failure summaries, recovery notes, quota holds). ``None``
                (default) falls back to ``delivery``; a ``"none"`` target
                suppresses them from every channel (run history still records
                the failure).
        pre_run: Optional cheap, deterministic pre-run gate evaluated before
                 the (expensive) model turn — a shell/python command or a
                 registered gate name. When it reports "nothing to do" the
                 tick is recorded as ``skipped`` with no tokens spent and no
                 delivery. When it reports "go", any output it prints is
                 appended to ``message`` as context. A cost/efficiency gate,
                 distinct from the wrapper's safety ``RunPolicy``.
        condition: Optional natural-language / expression label describing the
                   gate's intent. Advisory metadata only — it is round-tripped
                   and surfaced for readability but is NOT itself enforced; the
                   default :class:`ShellConditionGate` gates on ``pre_run``. A
                   custom ``condition_resolver`` may interpret it.
        principal: Optional resolved canonical identity of the *end-user* who
                   owns this job (from the gateway's identity resolver).
                   Distinct from ``agent_id`` (the owning agent) and ``origin``
                   (where it was created): ``principal`` is the access-control
                   key used by ``store.list(principal=...)`` to isolate one
                   gateway user's automations from another's. ``None`` means
                   global / single-tenant — preserving pre-scoping behaviour.
        command: Optional shell command whose stdout is delivered verbatim.
                 When set, the job runs this command on its schedule and
                 delivers the output as-is to ``delivery`` — with NO agent
                 resolved and NO model turn taken. This is a first-class
                 model-free execution *action* (a cheap, deterministic
                 watchdog: ``df -h``, ``uptime``, a health-check ``curl``),
                 distinct from ``pre_run`` which is only a go/no-go *gate*
                 feeding the model turn. Additive and backward-compatible:
                 jobs without a ``command`` keep the existing agent path.
        command_timeout: Maximum seconds the ``command`` may run before it is
                 killed (with its process group on POSIX) and the tick is
                 recorded as ``failed``. Bounds the action so a hung command
                 cannot stall the ticker. Defaults to 60s.
        backend: Optional external coding-CLI backend id (e.g.
                 ``"claude-code"``, ``"codex-cli"``). When set, the job's
                 ``message`` is executed as one headless turn through the
                 named backend from the backend registry — no native agent is
                 resolved and no in-process model turn is taken. Like
                 ``command``, this is a trusted operator-configured action:
                 it spawns a host CLI subprocess and is deliberately not
                 exposed on the LLM-callable scheduling tools. Additive and
                 backward-compatible: jobs without a ``backend`` are
                 unchanged.
        backend_options: Optional mapping of overrides for the backend run.
                 Recognised keys are validated by the executor/backend (e.g.
                 ``cwd`` for the working directory, ``timeout_ms`` for the
                 subprocess bound); unknown config overrides are rejected at
                 resolution time rather than silently ignored.
        provider: Optional model *provider* snapshotted when the job was
                 created (e.g. ``"openai"``). Advisory metadata paired with
                 ``model`` so a drift check can report both. ``None`` means no
                 snapshot was taken — the job keeps today's follow-the-default
                 behaviour and no drift is enforced.
        model: Optional model identifier snapshotted when the job was created
                 (e.g. ``"gpt-4o-mini"``). Because unattended runs fire with no
                 human present, a job created against a cheap/local default
                 must not silently inherit a later, pricier default. When set
                 and ``pin_model`` is ``True`` the wrapper executor pins the run
                 to this model and *fails closed* if the resolved agent has
                 drifted. ``None`` preserves the pre-snapshot behaviour, so
                 existing jobs are fully backward-compatible.
        pin_model: When ``True`` (default) a ``model`` snapshot is enforced —
                 the run is pinned and drift fails closed. Set ``False`` to opt
                 into following whatever the default becomes. Only meaningful
                 when ``model`` is set; a job with no snapshot never enforces.
        monitor: Optional *change-detection source* spec that turns the job
                 into a stateful monitor. A small mapping naming a cheap source
                 to probe each tick — ``{"command": "..."}`` (shell) or
                 ``{"url": "..."}`` (a bounded fetch). The wrapper's monitor
                 gate hashes the source's output and compares it to the last
                 seen hash held in per-job state: **unchanged** suppresses the
                 model turn (recorded as ``no_change`` — no tokens, no
                 delivery); **changed / first run** seeds a bounded diff into
                 ``message`` and runs once. The core owns only the shape (a
                 declarable spec round-tripped through storage) — the probe,
                 hashing, diffing and state persistence live in the wrapper.
                 ``None`` (default) keeps the existing stateless behaviour, so
                 jobs that set neither ``monitor`` nor state behave exactly as
                 today. Distinct from ``pre_run`` (a stateless go/no-go gate)
                 and ``command`` (a model-free delivery action).
        context_from: Optional list of upstream job ids/names whose most-recent
                 *successful* output is injected into this job's ``message`` as
                 bounded context at fire time — turning isolated jobs into a
                 composable pipeline (fetch → analyse → deliver) without one
                 mega-job or out-of-band glue. The runner resolves each ref's
                 last successful result from execution history, truncates it to
                 ``context_max_chars``, and prepends it as clearly-delimited
                 context. ``None`` (default) keeps the existing stateless
                 behaviour. The core owns only the shape and pure resolution
                 contract (``ScheduleRunner.resolve_context``); the wrapper
                 executor injects the resolved text into the assembled prompt.
        context_max_chars: Per-upstream truncation budget for injected context
                 (default 4000) so a large upstream output cannot blow up the
                 downstream prompt.
        on_missing_context: Policy when a declared upstream has no resolvable
                 successful output yet — ``"run"`` (default) fires anyway with
                 whatever context resolved, ``"skip"`` records the tick as
                 ``skipped`` (no tokens, no delivery) so a downstream never runs
                 on empty inputs. Consistent with the existing ``skipped``
                 outcome.
        misfire_grace_seconds: Misfire policy for a recurring occurrence missed
                 while the process was down — the maximum age (seconds) of the
                 occurrence being recovered for it to still run. When the slot
                 the job is firing for is older than this on recovery, the
                 occurrence is recorded as ``missed`` (an observable
                 :class:`RunRecord`) rather than fired — so a daily brief whose
                 gateway was down for hours does not surface a stale run long
                 after it was useful, yet the gap is never silently dropped. An
                 occurrence still within the window (or a first run) coalesces
                 into a single normal fire on recovery. ``None`` (default)
                 disables the check, so existing jobs are byte-for-byte
                 unchanged and keep firing exactly as before.
        hold_until: Optional epoch instant before which the job is parked and
                 not due, even when its schedule would otherwise fire. Set when
                 a run fails with a provider rate-limit / quota signal (the
                 provider's own ``Retry-After`` / reset window plus a small
                 slack): the recurring job stops re-firing and re-failing every
                 tick against a benched provider. Intervening fires coalesce
                 into the first legal instant after the hold; the executor
                 clears it on the first run that reaches the model (proof the
                 window reopened). ``None`` (default) keeps today's behaviour,
                 so jobs that never hit a quota wall are unchanged.
        idle_only: When ``True`` the tick fires only if the target session
                 (``delivery.session_id``) is idle; otherwise it is recorded
                 as ``skipped`` with reason ``"session_active"`` (no tokens,
                 no delivery). Skips consume one scheduled slot, including
                 for bounded jobs. The executor's ``session_activity`` probe
                 supplies the activity. Default ``False`` (unchanged).
        idle_threshold_seconds: Minimum seconds since the last session
                 activity for ``idle_only``. ``None`` means 60s.
        tool_policy: Tools that a run of the job may use: a dict of the plain lists
                 ``allow_tools``, ``deny_tools`` and ``deny_substrings``. A job made in a chat turn that has only some of
                 its agent's tools gets the limits of that turn by itself.
                 ``None`` gives the job all tools of its agent.
    """

    name: str = ""
    schedule: Schedule = field(default_factory=Schedule)
    message: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    agent_id: Optional[str] = None
    session_target: Literal["main", "isolated"] = "isolated"
    enabled: bool = True
    delete_after_run: bool = False
    max_runs: Optional[int] = None
    run_count: int = 0
    until: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    last_run_at: Optional[float] = None
    delivery: Optional[DeliveryTarget] = None
    origin: Optional[DeliveryTarget] = None
    failure_delivery: Optional[DeliveryTarget] = None
    pre_run: Optional[str] = None
    condition: Optional[str] = None
    principal: Optional[str] = None
    command: Optional[str] = None
    command_timeout: float = 60.0
    provider: Optional[str] = None
    model: Optional[str] = None
    pin_model: bool = True
    monitor: Optional[Dict[str, Any]] = None
    context_from: Optional[List[str]] = None
    context_max_chars: int = 4000
    on_missing_context: Literal["run", "skip"] = "run"
    misfire_grace_seconds: Optional[float] = None
    backend: Optional[str] = None
    backend_options: Dict[str, Any] = field(default_factory=dict)
    hold_until: Optional[float] = None
    idle_only: bool = False
    idle_threshold_seconds: Optional[float] = None
    session_id: Optional[str] = None
    tool_policy: Optional[Dict[str, Any]] = field(default_factory=turn_tool_limits)

    def __post_init__(self) -> None:
        if self.session_id is not None:
            if not isinstance(self.session_id, str) or not self.session_id.strip():
                raise ValueError("session_id must be a non-empty string")
            self.session_id = self.session_id.strip()
        if not isinstance(self.idle_only, bool):
            raise ValueError("idle_only must be a boolean")
        if self.idle_threshold_seconds is not None:
            value = _idle_threshold(self.idle_threshold_seconds)
            if value is None:
                raise ValueError("idle_threshold_seconds must be finite and nonnegative")
            self.idle_threshold_seconds = value
        try:
            json.dumps(self.tool_policy)  # it is saved with the job
        except TypeError:
            raise ValueError("tool_policy must be a dict of lists of tool names") from None

    @property
    def execution_session_id(self) -> Optional[str]:
        """Conversation continued by a main-session job."""
        if self.session_target != "main":
            return None
        return self.session_id or (self.delivery.session_id if self.delivery else None)

    # ── bounded-run retirement ───────────────────────────────────────

    def should_retire(self, now: Optional[float] = None) -> bool:
        """Return ``True`` when the job has met a stop condition and is spent.

        The single source of truth for "auto-remove this job now?", shared by
        every claim path so the retire decision is defined once. A job retires
        when it is:

        * a one-shot (``delete_after_run``) that has fired,
        * at or past its ``max_runs`` budget, or
        * past its ``until`` end instant (when ``now`` is supplied).

        The ``until`` bound is *also* short-circuited earlier in
        :func:`due.is_due` (a spent-by-date job stops being due immediately),
        but it is repeated here so a job that has already elapsed is actively
        retired by the claim path rather than lingering forever in listings.

        Assumes ``run_count`` has already been incremented for the current
        fire, so ``max_runs=1`` retires after the first run (matching the
        one-shot semantics ``delete_after_run`` provides).

        Args:
            now: Epoch to evaluate ``until`` against. When ``None`` the
                ``until`` check is skipped (callers that only ran a job and
                want the run-count/one-shot decision).
        """
        # A one-shot that has not fired yet is waiting, not spent.
        if self.delete_after_run and self.run_count > 0:
            return True
        if self.max_runs is not None and self.run_count >= self.max_runs:
            return True
        if now is not None and self.until is not None:
            # Fail safe: a stop bound that cannot be evaluated must retire the
            # job (never run forever). Import lazily to keep models.py free of
            # the timezone helpers at import time.
            from datetime import datetime
            from .due import localize_wall_clock

            try:
                until_ts = localize_wall_clock(
                    datetime.fromisoformat(self.until),
                    self.schedule.tz,
                ).timestamp()
            except (ValueError, TypeError):
                return True
            if now >= until_ts:
                return True
        return False

    # ── serialisation ────────────────────────────────────────────────

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "schedule": self.schedule.to_dict(),
            "message": self.message,
            "agent_id": self.agent_id,
            "session_target": self.session_target,
            "enabled": self.enabled,
            "delete_after_run": self.delete_after_run,
            "created_at": self.created_at,
            "last_run_at": self.last_run_at,
        }
        if self.session_id:
            d["session_id"] = self.session_id
        # Bounded-run stop conditions. Only persist when configured / non-zero
        # so unbounded jobs stay byte-for-byte unchanged and fully backward
        # compatible; ``run_count`` is persisted only once it starts counting.
        if self.max_runs is not None:
            d["max_runs"] = self.max_runs
        if self.run_count:
            d["run_count"] = self.run_count
        if self.until is not None:
            d["until"] = self.until
        if self.delivery is not None:
            d["delivery"] = self.delivery.to_dict()
        if self.origin is not None:
            d["origin"] = self.origin.to_dict()
        if self.failure_delivery is not None:
            d["failure_delivery"] = self.failure_delivery.to_dict()
        if self.pre_run is not None:
            d["pre_run"] = self.pre_run
        if self.condition is not None:
            d["condition"] = self.condition
        if self.principal is not None:
            d["principal"] = self.principal
        if self.command is not None:
            d["command"] = self.command
            # Only persist the timeout when a command is configured and it
            # differs from the default, keeping agent-only jobs unchanged.
            if self.command_timeout != 60.0:
                d["command_timeout"] = self.command_timeout
        # Model pin snapshot. Only persist when a snapshot exists so agent-only
        # jobs stay byte-for-byte unchanged; ``pin_model`` is likewise persisted
        # only when opting out of the default (True), keeping the payload minimal.
        if self.provider is not None:
            d["provider"] = self.provider
        if self.model is not None:
            d["model"] = self.model
            if not self.pin_model:
                d["pin_model"] = False
        # Monitor source spec. Only persist when configured so stateless jobs
        # stay byte-for-byte unchanged; the shape is opaque to the core. Use an
        # ``is not None`` check so an explicitly configured empty mapping
        # round-trips faithfully instead of silently reverting to stateless.
        if self.monitor is not None:
            d["monitor"] = self.monitor
        # Job-to-job context chaining. Only persist when an upstream is declared
        # so isolated jobs stay byte-for-byte unchanged; the budget and policy
        # are persisted only when they differ from their defaults.
        if self.context_from:
            d["context_from"] = list(self.context_from)
            if self.context_max_chars != 4000:
                d["context_max_chars"] = self.context_max_chars
            if self.on_missing_context != "run":
                d["on_missing_context"] = self.on_missing_context
        # Misfire policy. Only persist when configured so a job with no misfire
        # grace stays byte-for-byte unchanged.
        if self.misfire_grace_seconds is not None:
            d["misfire_grace_seconds"] = self.misfire_grace_seconds
        # External CLI backend action. Only persist when configured so agent
        # and command jobs stay byte-for-byte unchanged; options are opaque to
        # the core (the executor validates them against the backend registry).
        if self.backend is not None:
            d["backend"] = self.backend
            if self.backend_options:
                d["backend_options"] = dict(self.backend_options)
        # Provider-quota hold. Only persist when parked so a job that never hit
        # a quota wall stays byte-for-byte unchanged; the parked instant must
        # survive a restart so a benched job stays parked across processes.
        if self.hold_until is not None:
            d["hold_until"] = self.hold_until
        # Idle-only gate. Persisted only when enabled so other jobs are unchanged.
        if self.idle_only:
            d["idle_only"] = True
            if self.idle_threshold_seconds is not None:
                d["idle_threshold_seconds"] = self.idle_threshold_seconds
        if self.tool_policy is not None:
            d["tool_policy"] = self.tool_policy
        # Atomic-claim lease metadata (set dynamically by stores that support
        # ``claim_due``). Persisted so a lease is visible across processes and
        # survives a restart; omitted when no lease is held.
        lease_until = getattr(self, "_lease_until", 0.0) or 0.0
        if lease_until:
            d["lease_until"] = lease_until
            d["lease_owner"] = getattr(self, "_lease_owner", None)
        # Spent job claimed for its final run: 1 = first attempt, 2 = the one
        # retry after a crashed (abandoned) attempt. Omitted otherwise.
        retiring = getattr(self, "_retiring", 0)
        if retiring:
            d["retiring"] = retiring
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScheduleJob":
        sched_data = d.get("schedule", {})
        delivery_data = d.get("delivery")
        origin_data = d.get("origin")
        failure_data = d.get("failure_delivery")
        # Accept a bare string for a single upstream (YAML/CLI ergonomics) and
        # normalise to a list; drop empties. ``None`` stays ``None`` (stateless).
        context_from = d.get("context_from")
        if isinstance(context_from, str):
            context_from = [context_from]
        if context_from is not None:
            context_from = [str(r).strip() for r in context_from if str(r).strip()]
            if not context_from:
                context_from = None
        session_target = d.get("session_target", "isolated")
        saved_session_id = d.get("session_id")
        session_id = saved_session_id.strip() if isinstance(saved_session_id, str) else None
        invalid_binding = session_target == "main" and saved_session_id is not None and not session_id
        job = cls(
            id=d.get("id", uuid.uuid4().hex[:12]),
            name=d.get("name", ""),
            schedule=Schedule.from_dict(sched_data) if isinstance(sched_data, dict) else Schedule(),
            message=d.get("message", ""),
            agent_id=d.get("agent_id"),
            session_target=session_target,
            session_id=session_id or None,
            enabled=False if invalid_binding else d.get("enabled", True),
            delete_after_run=d.get("delete_after_run", False),
            max_runs=d.get("max_runs"),
            run_count=d.get("run_count", 0),
            until=d.get("until"),
            created_at=d.get("created_at", time.time()),
            last_run_at=d.get("last_run_at"),
            delivery=DeliveryTarget.from_dict(delivery_data) if isinstance(delivery_data, dict) else None,
            origin=DeliveryTarget.from_dict(origin_data) if isinstance(origin_data, dict) else None,
            failure_delivery=(
                DeliveryTarget.from_dict(failure_data)
                if isinstance(failure_data, dict) else None
            ),
            pre_run=d.get("pre_run"),
            condition=d.get("condition"),
            principal=d.get("principal"),
            command=d.get("command"),
            command_timeout=d.get("command_timeout", 60.0),
            provider=d.get("provider"),
            model=d.get("model"),
            pin_model=d.get("pin_model", True),
            monitor=d.get("monitor"),
            context_from=context_from,
            context_max_chars=d.get("context_max_chars", 4000),
            on_missing_context=d.get("on_missing_context", "run"),
            misfire_grace_seconds=_coerce_optional_float(
                d.get("misfire_grace_seconds")
            ),
            backend=d.get("backend"),
            backend_options=(
                dict(d["backend_options"])
                if isinstance(d.get("backend_options"), dict)
                else {}
            ),
            hold_until=d.get("hold_until"),
            idle_only=str(d.get("idle_only", False)).strip().lower() == "true",
            # Malformed stored values fall back to the default so other jobs still load.
            idle_threshold_seconds=_idle_threshold(d.get("idle_threshold_seconds")),
            # A saved job has its own limits, not those of the turn that reads it.
            tool_policy=d.get("tool_policy"),
        )
        # Restore atomic-claim lease metadata if present (see ``to_dict``).
        job._lease_until = d.get("lease_until", 0.0) or 0.0
        job._lease_owner = d.get("lease_owner")
        job._retiring = d.get("retiring", 0) or 0
        return job
