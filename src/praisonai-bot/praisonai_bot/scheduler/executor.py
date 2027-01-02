"""
ScheduledAgentExecutor — bridges ScheduleRunner + agent resolution.

This is a thin reusable bridge that any consumer (UI, CLI, custom app)
can use to poll the scheduler and dispatch due jobs to agents, without
reimplementing the same polling + agent-lookup logic each time.

Lives in the **bot** layer because the gateway polls due jobs and dispatches
to registered agents. Optional :class:`RunPolicy` (wrapper safety gate) is
supported when co-installed via ``praisonai.scheduler.run_policy``.

Usage::

    from praisonaiagents.scheduler import ScheduleRunner, FileScheduleStore
    from praisonai_bot.scheduler.executor import ScheduledAgentExecutor

    store = FileScheduleStore()
    runner = ScheduleRunner(store)

    executor = ScheduledAgentExecutor(
        runner=runner,
        agent_resolver=lambda agent_id: my_gateway.get_agent(agent_id),
    )

    # In your async event loop:
    async for job_result in executor.tick():
        print(f"Job {job_result.job.name}: {job_result.result}")
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import logging
import math
import os
import socket
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Optional,
    Tuple,
    TYPE_CHECKING,
)

from ._command_output import LAST_OUTPUT_SECONDS, read_output

if TYPE_CHECKING:
    from praisonaiagents.scheduler import ScheduleRunner, ScheduleJob
    from praisonaiagents.scheduler.models import DeliveryTarget
    from praisonaiagents.scheduler.protocols import JobConditionProtocol, SessionActivityProtocol

    RunPolicy = Any  # optional wrapper ``praisonai.scheduler.run_policy.RunPolicy``

logger = logging.getLogger(__name__)

# Bound the delivered output so a chatty command cannot flood the channel or
# disk. stdout is truncated to this many characters (with a marker) verbatim.
_MAX_COMMAND_OUTPUT_CHARS = 8000


@contextmanager
def job_tool_limits(job: Any, agent: Any) -> Iterator[Dict[str, Any]]:
    """Give *agent* only the tools of ``job.tool_policy`` in the block; yields arguments for its ``chat()``.

    Runs on the thread of the chat, because it may start the sandbox of the agent.
    """
    raw = getattr(job, "tool_policy", None)
    if raw is None:
        yield {}
        return
    from praisonaiagents import Agent
    from praisonaiagents.agent.tool_execution import route_tool_policy
    from praisonaiagents.agent.tools_placement import ensure_tools_placed
    from praisonaiagents.gateway.protocols import ToolPolicy

    from ..bots._ingress import _AdmittedTurn
    from ..bots._session import BotSessionManager

    policy = getattr(_AdmittedTurn.from_dict({"tool_policy": raw}), "tool_policy", None)
    if policy is None or policy.is_noop:  # unreadable limits allow no tool
        logger.warning(
            "Job '%s' runs without tools: its 'tool_policy' names none of allow_tools, deny_tools and "
            "deny_substrings, or one is not a list of names. Remove the job and add it again.", job.id,
        )
        policy = ToolPolicy(allow_tools=set())
    if getattr(agent, "__dict__", {}).get("_cli_backend") is not None:
        raise ValueError(
            "An agent with 'cli_backend' cannot apply the job's tool limits ('tool_policy'). "
            "Run the job with an agent without 'cli_backend', or create it outside of a limited chat."
        )
    if isinstance(agent, Agent):
        # chat() adds the sandbox and skill tools to the agent, not to a list it is given.
        ensure_tools_placed(agent)
        agent._ensure_skills_ready()
    restore, noted = None, route_tool_policy.set((agent, policy))  # also for a job that this run makes
    try:
        if "tools" in inspect.signature(agent.chat).parameters:  # leaves other turns of the agent alone
            tools = getattr(agent, "tools", None) or []
            tools = list(tools) if isinstance(tools, (list, tuple, set, frozenset)) else [tools]
            kept = policy.filter_tools(tools)
            logger.info("Job '%s' runs with %d of %d tools (its 'tool_policy')", job.id, len(kept), len(tools))
            yield {"tools": kept}
        else:
            restore = BotSessionManager._apply_tool_policy(agent, policy)
            tools = getattr(agent, "tools", None)
            if restore is None and tools:  # None also means that the limits could not be applied
                tools = list(tools) if isinstance(tools, (list, tuple, set, frozenset)) else [tools]
                kept = policy.filter_tools(tools)
                if len(kept) != len(tools) or any(a is not b for a, b in zip(kept, tools)):
                    raise ValueError("The job's tool limits ('tool_policy') cannot be applied to this agent.")
            yield {}
    finally:
        if restore is not None:
            restore()
        route_tool_policy.reset(noted)


@dataclass
class JobResult:
    """Result of a single scheduled job execution.

    Attributes:
        job: The ScheduleJob that was executed.
        result: Agent response (str) or None on failure.
        status: ``"succeeded"``, ``"failed"``, ``"skipped"``, or
            ``"no_change"``.
        error: Error message if status is ``"failed"``.
        duration: Wall-clock seconds for agent execution.
        delivered: Whether the result was delivered to a channel bot.
        delivery_error: Delivery failure message, separate from execution
            ``error`` so a job that ran but failed to deliver is auditable.
        audit_path: Local path where full output was persisted (if any).
    """

    job: Any  # ScheduleJob
    result: Optional[str] = None
    status: str = "succeeded"
    error: Optional[str] = None
    duration: float = 0.0
    delivered: bool = False
    delivery_error: Optional[str] = None
    audit_path: Optional[str] = None


@dataclass
class _IncidentRecord:
    """Minimal ``RunRecord``-shaped view fed to the core ``IncidentTracker``.

    The tracker reads only ``status``/``error``/``job_id``/``job_name``/
    ``timestamp`` (via ``getattr``); this adapts a :class:`JobResult` + job to
    that shape without depending on the core ``RunRecord`` model.
    """

    status: str
    error: Optional[str]
    job_id: str
    job_name: str
    timestamp: float


def _bind_to_session(agent: Any, session_id: str) -> Any:
    """Return a copy of ``agent`` for one turn in ``session_id``, or ``None`` if it has no copy method.

    Raises when the agent refuses to be copied. The copy is not closed after
    the turn: it shares its tools, such as MCP clients, with ``agent``.
    """
    # Asked of the class: a wrapper that forwards attributes would otherwise
    # give a copy of the agent inside it, without what the wrapper adds.
    cls = type(agent)
    if not callable(getattr(cls, "_clone_for_bound_channel", None)):
        return None
    from praisonaiagents import Agent

    # Core rebuilds a copy from the options of ``Agent`` alone. A RouterAgent,
    # for example, would come back with other models than the configured ones.
    if (
        cls.__init__ is not Agent.__init__
        and getattr(cls, "clone_for_channel", None) is Agent.clone_for_channel
    ):
        raise TypeError(f"a copy would lose the settings of {cls.__name__}")
    cloned = agent._clone_for_bound_channel(session_id)
    backend = getattr(agent, "llm_instance", None)
    if backend is not None:
        # Keep endpoint and provider settings, but not the history callback.
        configured = copy.deepcopy(backend, {id(agent): cloned})
        if configured is backend:
            raise TypeError("agent backend cannot be copied")
        cloned.llm_instance = configured
        cloned._using_custom_llm = agent._using_custom_llm
        # The setter above clears these; fallback models take the endpoint from them.
        cloned._llm_init_params = copy.copy(agent._llm_init_params)
    cli_config = getattr(getattr(agent, "_cli_backend", None), "config", None)
    if getattr(cli_config, "session_arg", None) and getattr(cli_config, "session_mode", "none") != "none":
        # Every run makes a new copy. With its own record of started sessions, the
        # second run would start the CLI conversation again instead of resuming it.
        # Only for a CLI that gets our session id in its first run, as Claude does:
        # Codex, Gemini and Grok choose their own, and cannot resume ours.
        _, started, locks = agent._cli_backend_session_state(session_id)
        cloned._cli_backend_sessions_started = started
        cloned._cli_backend_session_locks = locks
    # A host may set these on a built agent, so the copy lacks them. The usage
    # totals are shared, so that ``max_budget`` also counts these runs.
    for name in (
        "_session_store", "_approval_backend", "_approve_all_tools", "_approval_timeout",
        "_yaml_tool_choice", "_workspace", "_cost_lock", "_usage_totals",
    ):
        if hasattr(agent, name):
            setattr(cloned, name, getattr(agent, name))
    return cloned


class ScheduledAgentExecutor:
    """Bridges ScheduleRunner + agent resolution for any consumer.

    This is a **stateless** helper — it does not own a loop or thread.
    Callers decide how and when to call :meth:`tick` or :meth:`run_loop`.

    Parameters:
        runner: An SDK ``ScheduleRunner`` instance.
        agent_resolver: A callable ``(agent_id: str | None) -> Agent``
            that returns an agent for the given ID.  May return ``None``
            if no agent is available.  A resolver with a ``job`` parameter
            also gets the job, so it can build an agent with the job's model.
        delivery_handler: Optional async callable
            ``(delivery: DeliveryTarget, text: str) -> None``.
            Called after successful execution when the job has a
            delivery target.  Typically routes to a channel bot's
            ``send_message()``.  When it is ``None`` (``praisonai schedule
            tick`` run out of process with no live gateway) delivery falls back
            to a stateless, token-authenticated standalone sender for the target
            platform (Telegram/Slack/Discord) using the same ``{PLATFORM}_BOT_TOKEN``
            env the gateway uses, so scheduled delivery works unattended.
        on_success: Optional callback ``(job, result) -> None``.
        on_failure: Optional callback ``(job, error) -> None``.
        run_policy: Optional :class:`~praisonai.scheduler.run_policy.RunPolicy`
            applied to every unattended run — scopes the agent's toolset,
            scans the assembled prompt, persists a durable output audit, and
            (when configured) delivers a failure summary on failure.
        condition_resolver: Optional callable ``(job) -> JobConditionProtocol``
            returning a *pre-run gate* for the job, or ``None`` for no gate.
            The gate is evaluated **before** the model turn: when it returns
            ``run=False`` the tick is recorded as ``skipped`` (no tokens spent,
            no delivery); when it returns ``run=True`` with ``context`` the
            context is appended to the job message. Defaults to a resolver that
            returns a :class:`~praisonai.scheduler.condition_gate.MonitorGate`
            for jobs with ``monitor`` configured, or a
            :class:`~praisonai.scheduler.condition_gate.ShellConditionGate` for
            jobs with a ``pre_run`` command. Pass ``condition_resolver=False``
            (or a resolver returning ``None``) to disable gating entirely.
            This is a *cost/efficiency* gate, complementary to the *safety*
            ``run_policy``.
        session_activity: Optional ``SessionActivityProtocol`` consulted for
            jobs with ``idle_only``. When the target session is busy or was
            recently active, the tick is recorded as ``skipped`` with reason
            ``"session_active"``. ``None`` (default) never skips.
    """

    def __init__(
        self,
        runner: "ScheduleRunner",
        agent_resolver: Callable[[Optional[str]], Any],
        *,
        delivery_handler: Optional[Callable[..., Any]] = None,
        on_success: Optional[Callable[..., None]] = None,
        on_failure: Optional[Callable[..., None]] = None,
        run_policy: Optional["RunPolicy"] = None,
        condition_resolver: Any = None,
        owner_id: Optional[str] = None,
        lease_seconds: float = 300.0,
        session_activity: Any = None,
        _delivery_activity: Optional[Callable[["DeliveryTarget"], "SessionActivityProtocol"]] = None,
    ) -> None:
        self._runner = runner
        self._session_activity = session_activity
        self._delivery_activity = _delivery_activity
        self._resolve = agent_resolver
        self._deliver = delivery_handler
        self._on_success = on_success
        self._on_failure = on_failure
        self._run_policy = run_policy
        # ``None`` → use the default shell gate resolver; ``False`` → disable
        # gating; otherwise a user-supplied ``(job) -> gate | None`` callable.
        self._condition_resolver = condition_resolver
        # Stable-per-process identity for atomic job claims so a due job fires
        # at most once across tickers/processes/hosts when the store supports
        # ``claim_due``. Defaults to host+pid+uuid.
        self._owner_id = owner_id or f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
        self._lease_seconds = lease_seconds
        self._kept_not_before = 0.0  # when results kept by earlier runs may be sent again

    # ── public API ───────────────────────────────────────────────────

    async def tick(self) -> AsyncIterator[JobResult]:
        """Check for due jobs and execute them, yielding results.

        Each due job is dispatched to the resolved agent via
        ``agent.chat(job.message)`` in a background thread (so sync
        agents work correctly in an async context).

        Yields:
            :class:`JobResult` for each due job.

        When the backing store supports an atomic claim (``claim_due``), each
        due job is reserved under a cross-process lock before running so it
        fires **at most once** across all tickers/processes/hosts. Stores
        without that support fall back to the non-atomic ``get_due_jobs`` path.
        """
        claim = getattr(self._runner, "claim_due_jobs", None)
        if callable(claim):
            due_jobs: List["ScheduleJob"] = claim(self._owner_id, self._lease_seconds)
            atomic = getattr(self._runner, "supports_atomic_claim", None)
            atomic_claim = bool(atomic()) if callable(atomic) else False
        else:  # pragma: no cover - older runner without claim support
            due_jobs = self._runner.get_due_jobs()
            atomic_claim = False

        for job in due_jobs:
            try:
                # ``_execute_one`` observes recovery on success and latches
                # failures internally — the shared choke point for every caller
                # (tick, CLI poller, host bridge), so recovery is not duplicated
                # or skipped depending on entry path.
                result = await self._execute_one(job)
            finally:
                if atomic_claim:
                    # Release the lease so it does not linger until expiry.
                    try:
                        complete = getattr(self._runner, "complete_claim", None)
                        if callable(complete):
                            complete(job, self._owner_id)
                        else:
                            self._runner.complete_run(job.id, self._owner_id)
                    except Exception as e:  # pragma: no cover - defensive
                        logger.warning(
                            "Failed to release lease for job '%s': %s", job.id, e,
                        )
            yield result

    async def tick_all(self) -> List[JobResult]:
        """Like :meth:`tick` but collects all results into a list."""
        results: List[JobResult] = []
        async for r in self.tick():
            results.append(r)
        return results

    async def run_loop(
        self,
        interval: float = 15.0,
        *,
        max_ticks: Optional[int] = None,
    ) -> None:
        """Convenience loop that calls :meth:`tick` at a fixed interval.

        Args:
            interval: Seconds between ticks (default 15).
            max_ticks: Stop after this many ticks (``None`` = forever).
        """
        tick_count = 0
        logger.info(
            "ScheduledAgentExecutor loop started (interval=%.1fs)", interval,
        )
        try:
            while max_ticks is None or tick_count < max_ticks:
                async for result in self.tick():
                    logger.info(
                        "Job '%s' %s (%.1fs)",
                        getattr(result.job, "name", result.job),
                        result.status,
                        result.duration,
                    )
                tick_count += 1
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            pass
        finally:
            logger.info("ScheduledAgentExecutor loop stopped after %d ticks", tick_count)

    # ── internals ────────────────────────────────────────────────────

    async def _execute_one(self, job: "ScheduleJob") -> JobResult:
        """Execute a single job, observe recovery, and return the result.

        This is the one choke point every production run flows through —
        ``tick()``, the CLI poller (``schedule.py``), and the host integration
        (``schedules_runner.py``) all call it. Recovery observation lives here
        (not in ``tick()``) so a success through any path closes an open
        incident and emits a single recovery note. Failures are latched inside
        the inner run via ``_maybe_deliver_failure``.

        Without a live handler, results that an earlier run could not send are
        sent first (see :func:`._handoff.send_kept`). If that is slow, the jobs
        claimed together with this one do not wait for it again: their lease runs.
        """
        if self._deliver is None and time.monotonic() >= self._kept_not_before:
            from ._handoff import _KEPT_START_SECONDS, send_kept

            kept_started = time.monotonic()
            await send_kept()
            if time.monotonic() - kept_started > _KEPT_START_SECONDS:
                self._kept_not_before = time.monotonic() + self._lease_seconds
        result = await self._execute_one_inner(job)
        if getattr(result, "status", None) == "succeeded":
            try:
                await self._maybe_deliver_recovery(job, result)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "Recovery observation failed for job '%s': %s", job.id, e,
                )
        return result

    async def _execute_one_inner(self, job: "ScheduleJob") -> JobResult:
        """Execute a single job and return the result."""
        started = time.time()

        # Model-free command action: when the job carries a ``command`` it runs
        # that command on its schedule and delivers stdout verbatim — no agent
        # is resolved and no model turn is taken. Checked before the agent path
        # so a deterministic watchdog (``df -h``, ``uptime``, a health-check
        # ``curl``) costs no tokens and cannot be reformatted by a model.
        command = str(getattr(job, "command", "") or "").strip()
        # Defensive: a persisted job carrying BOTH model-free actions is
        # ambiguous — fail loudly instead of silently preferring one. (The CLI
        # rejects this combination at creation; this guards hand-edited or
        # legacy store payloads.)
        if command and str(getattr(job, "backend", "") or "").strip():
            err = (
                "Job configures both 'command' and 'backend'; exactly one "
                "model-free action is allowed. Remove one and re-save."
            )
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            result = JobResult(job=job, status="failed", error=err, duration=duration)
            await asyncio.to_thread(self._audit_output, job, result)
            await self._maybe_deliver_failure(job, result)
            return result
        if command:
            return await self._execute_command(job, command, started)

        message = str(getattr(job, "message", "") or "")
        agent_id = getattr(job, "agent_id", None)

        # Skip jobs with no message
        if not message:
            duration = time.time() - started
            self._runner.mark_run(
                job,
                status="skipped",
                error="No message configured",
                duration=duration,
            )
            return JobResult(
                job=job,
                status="skipped",
                error="No message configured",
                duration=duration,
            )

        # Idle-only gate: do not start a proactive turn while the target
        # session has a turn in flight or recent activity.
        skipped = self._skip_active_session(job, started)
        if skipped is not None:
            return skipped

        # Model-free external-backend action: when the job names a CLI
        # backend, the message runs as one headless turn through that backend
        # — no native agent is resolved and no in-process model turn is taken.
        # Checked after the empty-message guard (the message IS the prompt)
        # and before agent resolution, mirroring the ``command`` action.
        backend_id = str(getattr(job, "backend", "") or "").strip()
        if backend_id and getattr(job, "tool_policy", None) is not None:
            err = (
                f"CLI backend {backend_id!r} cannot apply the job's tool limits ('tool_policy'). "
                "Remove 'backend' so that an agent runs the job, or create it outside of a limited chat."
            )
            logger.warning("Skipping job '%s': %s", job.id, err)
            return await self._fail_early(job, err, started)
        if backend_id:
            return await self._execute_backend(job, backend_id, message, started)

        # Resolve the agent
        try:
            agent = self._resolve(agent_id, **self._resolver_options(agent_id, job))
        except Exception as e:
            logger.warning("Agent resolution failed for job '%s': %s", job.id, e)
            err = f"Agent resolution failed: {e}"
            return await self._fail_early(job, err, started)

        if agent is None:
            err = f"No agent found for agent_id={agent_id!r}"
            logger.warning("Skipping job '%s': %s", job.id, err)
            return await self._fail_early(job, err, started)

        # Model pin / drift guard: an unattended job created against one model
        # must not silently start running on whatever the default later becomes
        # (a switch to a pricier frontier model would inflate cost and change
        # behaviour with nobody watching). When the job carries a ``model``
        # snapshot and ``pin_model`` is set, compare it with the resolved
        # agent's current model; on drift, fail closed (recorded as an error
        # and, where configured, delivered) rather than running on the new one.
        # Jobs with no snapshot skip this entirely, preserving prior behaviour.
        drift, _restore_pin = self._check_model_drift(job, agent)
        if drift is not None:
            logger.warning("Job '%s' blocked by model drift: %s", job.id, drift)
            duration = time.time() - started
            self._runner.mark_run(
                job, status="failed", error=drift, duration=duration,
            )
            if self._on_failure:
                self._on_failure(job, drift)
            failed = JobResult(
                job=job, status="failed", error=drift, duration=duration,
            )
            await asyncio.to_thread(self._audit_output, job, failed)
            await self._maybe_deliver_failure(job, failed)
            return failed

        # The pin above mutates the shared agent's ``llm`` for the duration of
        # this run only. From here every exit path — the pre-run gate skip, a
        # run-policy block, the model turn, or a raised exception — must restore
        # it, so the pin never leaks into another (attended) turn on the same
        # agent. ``_run_pinned`` wraps the remainder in a single try/finally.
        try:
            return await self._run_pinned(job, agent, message, started)
        finally:
            if _restore_pin is not None:
                _restore_pin()

    def _resolver_options(self, agent_id: Optional[str], job: "ScheduleJob") -> Dict[str, Any]:
        """``job`` for a resolver that takes it by name next to the agent id, else nothing."""
        try:
            signature = inspect.signature(self._resolve)
            if "job" not in signature.parameters:
                return {}
            signature.bind(agent_id, job=job)
        except (TypeError, ValueError):  # its "job" is the agent id, or is positional only
            return {}
        return {"job": job}

    @staticmethod
    async def _ask(agent: Any, chat: Callable, message: str, chat_kwargs: Dict[str, Any], job: Any = None) -> Any:
        """Return the answer of ``chat``, or raise if the model call failed or the turn was cut.

        The chat has the tools that the ``tool_policy`` of *job* leaves.
        """
        from ..bots._turn_outcome import answer_or_raise, recorded_turn

        def limited_chat():
            target, call = agent, chat
            clone = getattr(agent, "clone_for_channel", None)
            if (getattr(job, "tool_policy", None) is not None and callable(clone)
                    and getattr(chat, "__self__", None) is agent
                    and "tools" not in inspect.signature(chat).parameters):
                # Its tool list would be swapped under other turns, so limit a private copy.
                target = clone()
                call = getattr(target, chat.__name__)
            with job_tool_limits(job, target) as limits:
                return call(message, **chat_kwargs, **limits)

        with recorded_turn() as turns:
            return answer_or_raise(turns, agent, await asyncio.to_thread(limited_chat))

    async def _fail_early(self, job: "ScheduleJob", err: str, started: float) -> JobResult:
        """Record, audit and announce a job that failed before it could run."""
        duration = time.time() - started
        self._runner.mark_run(job, status="failed", error=err, duration=duration)
        if self._on_failure:
            self._on_failure(job, err)
        result = JobResult(job=job, status="failed", error=err, duration=duration)
        await asyncio.to_thread(self._audit_output, job, result)
        await self._maybe_deliver_failure(job, result)
        return result

    def _skip_active_session(self, job: "ScheduleJob", started: float) -> Optional[JobResult]:
        if not self._session_is_idle(job):
            logger.info("Job '%s' skipped: target session is active", job.id)
            duration = time.time() - started
            self._runner.mark_run(
                job, status="skipped", error="session_active", duration=duration,
            )
            return JobResult(
                job=job, status="skipped", error="session_active", duration=duration,
            )
        return None

    def _session_is_idle(self, job: "ScheduleJob") -> bool:
        """Apply the core idle-only rule, requiring evidence for explicit targets."""
        if not getattr(job, "idle_only", False):
            return True
        bound = getattr(job, "session_target", None) == "main" and bool(getattr(job, "session_id", None))
        try:
            from praisonaiagents.scheduler.due import is_session_idle
        except ImportError:
            logger.warning(
                "Job '%s' sets idle_only but praisonaiagents is too old to "
                "enforce it", job.id,
            )
            return not bound
        try:
            probe = self._session_activity
            delivery = self._concrete(getattr(job, "delivery", None), job)
            if not bound and self._delivery_activity and getattr(delivery, "session_id", None):
                probe = self._delivery_activity(delivery)
            return is_session_idle(job, probe)
        except Exception as e:
            logger.warning(
                "Session activity probe failed for job '%s': %s",
                job.id, e,
            )
            return not bound

    async def _run_pinned(
        self, job: "ScheduleJob", agent: Any, message: str, started: float,
    ) -> "JobResult":
        """Gate, policy-scan, and run the model turn for a resolved agent.

        Split out from :meth:`_dispatch` so the run-scoped model pin can be
        restored in a single ``finally`` around every exit path below.
        """
        # Cross-run memory: load the job's persisted scratchpad (cursor /
        # watermark / last-seen hash) so both the pre-run gate and the model
        # turn can do *incremental* work — "only what's new since last run".
        # ``prior`` is ``{}`` when the store has no per-job state support or the
        # job has none, preserving today's stateless behaviour exactly.
        prior_state = self._get_job_state(job)
        # The unmodified baseline used when persisting after the run so a
        # merge that only re-adds an already-present gate watermark is still
        # detected as a change and written (``prior_state`` below gets the gate
        # watermark folded in for the notepad, so it can't serve as the base).
        original_state = dict(prior_state)
        # Accumulates state to persist after the run — a monitor gate's
        # watermark and/or state the agent emits. Kept separate from
        # ``prior_state`` so we only ever *write* when something actually
        # changed (an empty accumulator → no write, today's behaviour).
        pending_updates: Dict[str, Any] = {}

        # Pre-run condition gate (cost/efficiency): a cheap, deterministic
        # check that decides whether the (expensive) model turn is warranted.
        # When it reports "nothing to do" the tick is recorded as ``skipped`` —
        # no tokens spent, no empty message delivered.  When it reports "go"
        # any context it produced is appended to the message before the turn.
        gate = self._resolve_condition(job)
        if gate is not None:
            # Only pass ``state=`` to a gate that opts into it — a legacy
            # stateless gate (``should_run(self, job)``) would raise TypeError.
            pass_state = self._gate_accepts_state(gate)
            try:
                # Run off the event loop: the default gate shells out via
                # subprocess.run(), which would otherwise block every other
                # tick / delivery / health-check coroutine for the gate's
                # timeout. Mirrors the agent.chat() offload below.
                if pass_state:
                    decision = await asyncio.to_thread(
                        gate.should_run, job, state=prior_state,
                    )
                else:
                    decision = await asyncio.to_thread(gate.should_run, job)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "Pre-run gate raised for job '%s': %s; running anyway",
                    job.id, e,
                )
                decision = None
            # A user may have started a turn while the condition ran off-loop.
            skipped = self._skip_active_session(job, started)
            if skipped is not None:
                return skipped
            if decision is not None and not getattr(decision, "run", True):
                reason = getattr(decision, "reason", None) or "pre-run gate: nothing to do"
                logger.info("Job '%s' skipped by pre-run gate: %s", job.id, reason)
                # A monitor gate may carry a watermark forward even on a
                # suppressed tick (e.g. ``no_change`` recording the last-seen
                # hash). Persist it so the *next* tick sees the advance.
                self._persist_job_state(
                    job, prior_state, getattr(decision, "state_updates", None),
                )
                duration = time.time() - started
                status = (
                    "no_change"
                    if getattr(decision, "no_change", False)
                    else "skipped"
                )
                self._runner.mark_run(
                    job, status=status, error=reason, duration=duration,
                )
                return JobResult(
                    job=job, status=status, error=reason, duration=duration,
                )
            if decision is not None:
                context = getattr(decision, "context", None)
                if context:
                    message = f"{message}\n\n{context}"
                # Fold any gate watermark into the state visible to this run
                # (so the notepad reflects the latest cursor) AND queue it for
                # persistence after the run — a go-path gate watermark must land
                # too, not only a skip-path one.
                updates = getattr(decision, "state_updates", None)
                if isinstance(updates, dict) and updates:
                    prior_state = {**prior_state, **updates}
                    pending_updates.update(updates)

        # Give the model turn memory of the last run by injecting a compact,
        # clearly-delimited notepad. No-op when there is no prior state.
        message = self._with_notepad(message, prior_state)

        # Run-scoped policy: scan the *untrusted* portion of the run before it
        # reaches the model — the user message plus any runtime-loaded skill or
        # recipe content, which is where injected text actually arrives.  The
        # agent's own admin-authored system prompt / instructions / backstory
        # are trusted configuration and are deliberately NOT fed to the built-in
        # heuristic scanner (it would false-positive on common defensive phrases
        # like "do not reveal your system prompt").  A deployment that wants to
        # scan the full context can supply its own ``scanner``.
        if self._run_policy is not None:
            scan_target = self._assemble_scan_target(agent, message)
            scan = self._run_policy.scan_prompt(scan_target)
            if not scan.ok:
                err = f"Blocked by run policy: {scan.reason}"
                logger.warning(
                    "Job '%s' blocked by run policy: %s", job.id, scan.reason,
                )
                duration = time.time() - started
                self._runner.mark_run(
                    job, status="failed", error=err, duration=duration,
                )
                if self._on_failure:
                    self._on_failure(job, err)
                result = JobResult(
                    job=job, status="failed", error=err, duration=duration,
                )
                await asyncio.to_thread(self._audit_output, job, result)
                await self._maybe_deliver_failure(job, result)
                return result

        # Execute via agent.chat() in a thread (sync-safe)
        # Wire session_target: "main" preserves context, "isolated" is fresh
        # Toolset scoping: restrict the agent's tools for the duration of this
        # unattended run, restoring them afterwards so the policy never leaks
        # into other (attended) uses of the same agent instance.
        _restore_tools = self._apply_toolset_scope(agent)
        try:
            session_target = getattr(job, "session_target", "isolated")
            delivery = getattr(job, "delivery", None)
            # Older core releases store a main session on the delivery target.
            session_id = None
            explicit_session = None
            if session_target == "main":
                explicit_session = getattr(job, "session_id", None)
                session_id = getattr(
                    job, "execution_session_id", getattr(delivery, "session_id", None),
                )

            # Build chat kwargs — only pass session_id if the agent
            # actually accepts it (Core SDK's Agent.chat signature does
            # not currently expose session_id; older assumption caused a
            # TypeError on every scheduled job).
            chat_kwargs: Dict[str, Any] = {}
            try:
                chat_params = inspect.signature(agent.chat).parameters
            except (TypeError, ValueError):  # C-callable or builtin
                chat_params = {}
            # Generic kwargs do not establish that an adapter can switch sessions.
            supports_session_id = "session_id" in chat_params or (
                not explicit_session and any(
                    param.kind == inspect.Parameter.VAR_KEYWORD
                    for param in chat_params.values()
                )
            )
            if supports_session_id:
                chat_kwargs["session_id"] = session_id or f"cron_{job.id}"
            elif explicit_session:
                current_session = getattr(agent, "session_id", None)
                if callable(current_session):
                    current_session = current_session()
                elif current_session is None:
                    current_session = getattr(agent, "_session_id", None)
                if session_id != current_session:
                    # Copy the agent with all its tools, because an emptied list
                    # would bring default tools back, and limit the copy instead.
                    if _restore_tools is not None:
                        _restore_tools()
                        _restore_tools = None
                    bound = cause = None
                    try:
                        bound = await asyncio.to_thread(_bind_to_session, agent, session_id)
                    except Exception as e:
                        logger.debug("Job '%s': no copy of the agent", job.id, exc_info=True)
                        cause = e
                    if bound is None:
                        raise RuntimeError(
                            f"Session '{session_id}' is unavailable: agent "
                            f"'{getattr(job, 'agent_id', None) or 'default'}' cannot be "
                            "copied for another session. Use an agent configured with "
                            "memory=MemoryConfig(session_id=...) for that session, or "
                            "set session_target='isolated'."
                        ) from cause
                    agent = bound
                    self._apply_toolset_scope(agent)

            chat = agent.chat
            if session_target == "main":
                from praisonaiagents import Agent

                if isinstance(agent, Agent):
                    try:
                        from praisonaiagents.agent.turn_history import chat_with_transcript_filter
                        from praisonaiagents.bots.silence import is_intentional_silence_response
                    except ImportError:
                        # Bot and Core are published independently. Older Core
                        # still runs the wake with its original history behavior.
                        logger.warning(
                            "Shared-session wake '%s' requires a newer praisonaiagents "
                            "to keep silent replies out of the transcript", job.id,
                        )
                    else:
                        chat = partial(
                            chat_with_transcript_filter,
                            agent,
                            should_commit=lambda reply: not is_intentional_silence_response(str(reply)),
                        )
            result = await self._ask(agent, chat, message, chat_kwargs, job)
            result_str = "" if result is None else str(result)
        except Exception as e:
            logger.warning("Job '%s' execution failed: %s", job.id, e)
            err = str(e)
            duration = time.time() - started
            # Provider-quota hold: a 429 / quota failure parks the job past the
            # provider's own reset window so it stops re-firing and re-failing
            # every tick against a benched provider. ``e`` (not ``err``) is
            # passed so the classifier can read the response headers.
            held_until = self._maybe_hold_on_rate_limit(job, e)
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            failed = JobResult(
                job=job, status="failed", error=err, duration=duration,
            )
            await asyncio.to_thread(self._audit_output, job, failed)
            if held_until is not None and self._runs_after(job, held_until):
                await self._maybe_deliver_hold(job, failed, held_until)
            else:
                await self._maybe_deliver_failure(job, failed)
            return failed
        finally:
            if _restore_tools is not None:
                _restore_tools()

        # The turn reached the model and returned — clear any prior quota hold
        # (proof the provider's window reopened), fingerprinted so a stale error
        # can't keep the job parked.
        self._clear_quota_hold(job)

        # Success - calculate duration before delivery
        duration = time.time() - started

        # Build the success result up-front so the durable output audit is
        # written regardless of whether delivery later succeeds or fails.
        job_result = JobResult(
            job=job,
            result=result_str,
            status="succeeded",
            duration=duration,
        )
        await asyncio.to_thread(self._audit_output, job, job_result)

        # Persist cross-run memory: any gate watermark queued above plus any
        # state the agent emitted (a ``state`` / ``state_updates`` mapping on a
        # rich chat result) are merged onto the original baseline and written,
        # keyed by job id and size-bounded by the store. No-op for stores
        # without ``set_state`` or when nothing changed — today's behaviour.
        agent_updates = self._agent_state_updates(result)
        if isinstance(agent_updates, dict):
            pending_updates.update(agent_updates)
        self._persist_job_state(job, original_state, pending_updates)

        # Honour the core intentional-silence contract: a run whose whole
        # output is an exact silence marker (NO_REPLY / [SILENT] / SILENT) means
        # "nothing worth sending — stay quiet". The run is still recorded as
        # succeeded (audited above, history below); only delivery is suppressed
        # so an unattended monitor does not post the raw control token. Prose
        # that merely mentions the token is unaffected (exact-match check).
        silent = False
        try:
            from praisonaiagents.bots.silence import is_intentional_silence_response
            silent = is_intentional_silence_response(result_str)
        except Exception:  # pragma: no cover - core primitive always present
            silent = False
        silent = silent or result is None  # no answer, for example a hook stopped the turn

        # Deliver to channel bot if delivery target exists
        delivered = False
        delivery_error: Optional[str] = None
        delivery = self._concrete(getattr(job, "delivery", None), job)
        if silent:
            logger.info(
                "Job '%s' has nothing to say; delivery suppressed", job.id,
            )
        elif delivery and self._can_deliver(delivery):
            try:
                delivered = await self._dispatch_delivery(delivery, result_str, job=job)
                if delivered:
                    logger.info(
                        "Delivered job '%s' result to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                else:
                    delivery_error = (
                        f"delivery to {delivery.preview()} did not complete"
                    )
                    logger.warning(
                        "Delivery did not complete for job '%s' to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
            except Exception as e:
                delivery_error = str(e)
                logger.warning(
                    "Delivery failed for job '%s' to %s:%s: %s",
                    job.id, delivery.channel, delivery.channel_id, e,
                )

        # Log history with execution results.  last_status is the *execution*
        # status (succeeded) recorded separately from any delivery error, so a
        # job that ran but failed to deliver is auditable.
        self._runner.mark_run(
            job,
            status="succeeded",
            result=result_str,
            duration=duration,
            delivered=delivered,
        )

        if self._on_success:
            self._on_success(job, result_str)

        job_result.delivered = delivered
        job_result.delivery_error = delivery_error
        return job_result

    # ── command-action helpers ───────────────────────────────────────

    async def _execute_backend(
        self, job: "ScheduleJob", backend_id: str, message: str, started: float,
    ) -> JobResult:
        """Run the job's message as one headless turn through a CLI backend.

        Resolution goes through the sanctioned ``_code_bridge`` seam so the bot
        package never hard-depends on ``praisonai-code``; when the optional
        code package is unavailable the tick is recorded as ``failed`` with a
        clear remediation instead of crashing the ticker. The job's pinned
        ``model`` is passed straight to the backend (the pin is an input here,
        not a drift guard — there is no in-process agent to compare against),
        output is bounded like command output, and failures flow through the
        same run-record, audit, and failure-delivery plumbing as agent turns.
        """
        options = dict(getattr(job, "backend_options", None) or {})
        cwd = options.pop("cwd", None)

        # Pre-run condition gate: backend turns are real (expensive) turns, so
        # they honour the same cheap go/no-go gate as native-agent jobs. On
        # "nothing to do" the tick is recorded ``skipped`` with no subprocess
        # spawned; gate context is appended to the prompt like the agent path.
        pending_state_updates = None
        gate = self._resolve_condition(job)
        if gate is not None:
            # State-aware like the native-agent path: a monitor gate's cursor /
            # watermark must be loaded, passed when the gate supports it, and
            # persisted on the skip path; go-path updates are held back until
            # the backend turn succeeds (see below).
            prior_state = self._get_job_state(job)
            try:
                if self._gate_accepts_state(gate):
                    decision = await asyncio.to_thread(
                        gate.should_run, job, state=prior_state,
                    )
                else:
                    decision = await asyncio.to_thread(gate.should_run, job)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "Pre-run gate raised for backend job '%s': %s; running anyway",
                    job.id, e,
                )
                decision = None
            # A user may have started a turn while the condition ran off-loop.
            skipped = self._skip_active_session(job, started)
            if skipped is not None:
                return skipped
            if decision is not None and not getattr(decision, "run", True):
                reason = getattr(decision, "reason", None) or "pre-run gate: nothing to do"
                logger.info("Backend job '%s' skipped by pre-run gate: %s", job.id, reason)
                self._persist_job_state(
                    job, prior_state, getattr(decision, "state_updates", None),
                )
                duration = time.time() - started
                status = (
                    "no_change"
                    if getattr(decision, "no_change", False)
                    else "skipped"
                )
                self._runner.mark_run(job, status=status, error=reason, duration=duration)
                return JobResult(job=job, status=status, error=reason, duration=duration)
            if decision is not None:
                context = getattr(decision, "context", None)
                if context:
                    message = f"{message}\n\n{context}"
                # Defer go-path watermark persistence until the backend turn
                # actually succeeds — persisting here would advance the cursor
                # past unprocessed work when the run is later blocked by
                # policy, fails to resolve, times out, or errors.
                updates = getattr(decision, "state_updates", None)
                if isinstance(updates, dict) and updates:
                    pending_state_updates = updates

        # Run-scoped policy: the message is the untrusted portion of a backend
        # turn (there is no in-process agent whose skills could load content),
        # so scan it with the same policy as native-agent jobs.
        if self._run_policy is not None:
            scan = self._run_policy.scan_prompt(message)
            if not scan.ok:
                err = f"Blocked by run policy: {scan.reason}"
                logger.warning(
                    "Backend job '%s' blocked by run policy: %s", job.id, scan.reason,
                )
                duration = time.time() - started
                self._runner.mark_run(job, status="failed", error=err, duration=duration)
                if self._on_failure:
                    self._on_failure(job, err)
                result = JobResult(job=job, status="failed", error=err, duration=duration)
                await asyncio.to_thread(self._audit_output, job, result)
                await self._maybe_deliver_failure(job, result)
                return result

        try:
            from praisonai_bot._code_bridge import import_code_module
            backends_mod = import_code_module("praisonai_code.cli_backends")
            spec = {"id": backend_id, "overrides": options} if options else backend_id
            backend = backends_mod.resolve_cli_backend_config(spec)
        except Exception as e:
            err = (
                f"CLI backend {backend_id!r} unavailable: {e}. "
                "Backend jobs require the praisonai-code package "
                "(pip install praisonai-code)."
            )
            logger.warning("Job '%s' %s", job.id, err)
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            result = JobResult(job=job, status="failed", error=err, duration=duration)
            await asyncio.to_thread(self._audit_output, job, result)
            await self._maybe_deliver_failure(job, result)
            return result

        try:
            from praisonaiagents.cli_backend.protocols import CliSessionBinding
            session = CliSessionBinding(session_id=f"cron_{job.id}")
        except Exception:  # pragma: no cover - core primitive always present
            session = None

        # Belt-and-braces bound on top of the backend's own timeout_ms
        # enforcement, so a wedged subprocess can never stall the ticker.
        timeout_ms = getattr(getattr(backend, "config", None), "timeout_ms", 300_000)
        try:
            timeout_s = float(timeout_ms) / 1000.0
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                timeout_s = 300.0
        except (TypeError, ValueError):
            timeout_s = 300.0

        exec_kwargs: Dict[str, Any] = {"session": session}
        if cwd:
            exec_kwargs["cwd"] = str(cwd)
        model = getattr(job, "model", None)
        if model:
            exec_kwargs["model"] = model

        try:
            result_obj = await asyncio.wait_for(
                backend.execute(message, **exec_kwargs), timeout=timeout_s + 30.0,
            )
        except asyncio.TimeoutError:
            err = f"backend turn timed out after {timeout_s + 30.0:.0f}s"
            logger.warning("Job '%s' %s", job.id, err)
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            result = JobResult(job=job, status="failed", error=err, duration=duration)
            await asyncio.to_thread(self._audit_output, job, result)
            await self._maybe_deliver_failure(job, result)
            return result
        except Exception as e:
            err = f"backend turn failed to launch: {e}"
            logger.warning("Job '%s' %s", job.id, err)
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            result = JobResult(job=job, status="failed", error=err, duration=duration)
            await asyncio.to_thread(self._audit_output, job, result)
            await self._maybe_deliver_failure(job, result)
            return result

        duration = time.time() - started
        error = getattr(result_obj, "error", None)
        text = str(getattr(result_obj, "content", "") or "")
        if len(text) > _MAX_COMMAND_OUTPUT_CHARS:
            text = text[:_MAX_COMMAND_OUTPUT_CHARS] + "\n…[output truncated]"
        succeeded = not error

        # Honour the intentional-silence contract like agent turns do: the
        # backend ran fine but chose to say nothing worth delivering.
        silent = False
        if succeeded:
            try:
                from praisonaiagents.bots.silence import is_intentional_silence_response
                silent = is_intentional_silence_response(text)
            except Exception:  # pragma: no cover - core primitive always present
                silent = False

        delivered = False
        delivery_error: Optional[str] = None
        delivery = self._concrete(getattr(job, "delivery", None), job)
        if succeeded and text and not silent and delivery and self._can_deliver(delivery):
            try:
                delivered = await self._dispatch_delivery(delivery, text, authored_by="external", job=job)
                if delivered:
                    logger.info(
                        "Delivered backend job '%s' output to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                else:
                    delivery_error = (
                        f"delivery to {delivery.preview()} did not complete"
                    )
                    logger.warning(
                        "Delivery did not complete for backend job '%s'", job.id,
                    )
            except Exception as e:
                delivery_error = str(e)
                logger.warning(
                    "Delivery failed for backend job '%s': %s", job.id, e,
                )

        if succeeded and pending_state_updates:
            self._persist_job_state(job, prior_state, pending_state_updates)

        # Provider-quota hold: a backend turn that reached the model reopens the
        # window (clear any prior hold); a 429/quota error parks the job past
        # the provider's reset window like the native-agent path.
        held_until: Optional[float] = None
        if succeeded:
            self._clear_quota_hold(job)
        else:
            held_until = self._maybe_hold_on_rate_limit(job, Exception(str(error)))

        status = "succeeded" if succeeded else "failed"
        self._runner.mark_run(
            job,
            status=status,
            result=text if succeeded else None,
            error=None if succeeded else str(error),
            duration=duration,
            delivered=delivered,
        )
        if succeeded and self._on_success:
            self._on_success(job, text)
        elif not succeeded and self._on_failure:
            self._on_failure(job, str(error))

        result = JobResult(
            job=job,
            result=text if succeeded else None,
            status=status,
            error=None if succeeded else str(error),
            duration=duration,
            delivered=delivered,
            delivery_error=delivery_error,
        )
        await asyncio.to_thread(self._audit_output, job, result)
        if not succeeded:
            if held_until is not None and self._runs_after(job, held_until):
                await self._maybe_deliver_hold(job, result, held_until)
            else:
                await self._maybe_deliver_failure(job, result)
        return result

    async def _execute_command(
        self, job: "ScheduleJob", command: str, started: float,
    ) -> JobResult:
        """Run a job's ``command`` and deliver its stdout verbatim.

        No agent is resolved and no model turn is taken. The command runs off
        the event loop (via :func:`asyncio.to_thread`) so a slow command does
        not block other ticks / deliveries; it is bounded by
        ``job.command_timeout`` and killed with its process group on POSIX. A
        non-zero exit surfaces the exit code and output rather than being
        silently dropped, and output is bounded before delivery.
        """
        # Defensively normalise the timeout: a corrupt persisted value (e.g.
        # ``"five"`` from a hand-edited store) must fail only *this* job, never
        # escape ``float(...)`` and break the ticker loop for every other job.
        # Non-numeric, non-positive, or non-finite values fall back to 60s.
        raw_timeout = getattr(job, "command_timeout", 60.0)
        try:
            timeout = float(raw_timeout)
            if not math.isfinite(timeout) or timeout <= 0:
                timeout = 60.0
        except (TypeError, ValueError):
            timeout = 60.0
        try:
            output, code = await asyncio.to_thread(
                self._run_command, command, timeout,
            )
        except Exception as e:  # pragma: no cover - defensive
            err = f"command failed to launch: {e}"
            logger.warning("Job '%s' %s", job.id, err)
            return await self._fail_early(job, err, started)

        duration = time.time() - started
        succeeded = code == 0
        text = output if succeeded else f"[exit {code}] {output}".rstrip()

        # Deliver verbatim through the existing DeliveryTarget path, unchanged.
        delivered = False
        delivery_error: Optional[str] = None
        delivery = self._concrete(getattr(job, "delivery", None), job)
        if text and delivery and self._can_deliver(delivery):
            try:
                delivered = await self._dispatch_delivery(delivery, text, authored_by="external", job=job)
                if delivered:
                    logger.info(
                        "Delivered command job '%s' output to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                else:
                    delivery_error = (
                        f"delivery to {delivery.preview()} did not complete"
                    )
                    logger.warning(
                        "Delivery did not complete for command job '%s'", job.id,
                    )
            except Exception as e:
                delivery_error = str(e)
                logger.warning(
                    "Delivery failed for command job '%s': %s", job.id, e,
                )

        status = "succeeded" if succeeded else "failed"
        self._runner.mark_run(
            job,
            status=status,
            result=text if succeeded else None,
            error=None if succeeded else text,
            duration=duration,
            delivered=delivered,
        )
        if succeeded and self._on_success:
            self._on_success(job, text)
        elif not succeeded and self._on_failure:
            self._on_failure(job, text)

        return JobResult(
            job=job,
            result=text if succeeded else None,
            status=status,
            error=None if succeeded else text,
            duration=duration,
            delivered=delivered,
            delivery_error=delivery_error,
        )

    @staticmethod
    def _run_command(command: str, timeout: float) -> Tuple[str, int]:
        """Run ``command`` in a shell, returning ``(bounded_output, exit_code)``.

        On POSIX the shell runs in its own session so a timeout kills the whole
        process group (shell + children) instead of orphaning them. On timeout
        the process is killed and a ``124`` exit code (the conventional
        ``timeout(1)`` code) is returned with whatever output was captured.

        Output is bounded *as it is read* rather than buffered in full: a chatty
        or runaway command in the long-running gateway cannot grow the capture
        past ``_MAX_COMMAND_OUTPUT_CHARS`` (+ marker), so it cannot exhaust
        gateway memory. The wall-clock ``timeout`` still bounds total runtime and
        kills the process group on breach. A process that the command left behind
        may keep running and hold the output; it is not waited for after that.
        """
        from praisonaiagents.utils.process import kill_tree

        # Hard cap the number of chars we retain in memory regardless of how much
        # the command emits; once past the cap we keep reading (to let the pipe
        # drain / the process finish) but discard the excess.
        cap = _MAX_COMMAND_OUTPUT_CHARS
        chunks: List[str] = []
        retained = 0
        truncated = False
        deadline = time.monotonic() + max(timeout, 0.0)

        def _drain(stream) -> None:
            nonlocal retained, truncated
            for line in read_output(stream):
                room = cap - retained
                if room > 0:
                    chunks.append(line[:room])
                    retained += min(len(line), room)
                if len(line) > room:
                    truncated = True

        proc = None
        timed_out = False
        try:
            proc = subprocess.Popen(
                command,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,  # for kill_tree()
            )
            reader = threading.Thread(
                target=_drain, args=(proc.stdout,), daemon=True,
            )
            reader.start()
            remaining = deadline - time.monotonic()
            reader.join(timeout=max(remaining, 0.0))
            # A process that has already exited (stdout at EOF) may not have its
            # status reaped yet, so ``proc.poll()`` can transiently return None
            # right after a fast exit. Never infer a timeout from process state
            # alone — only the wall-clock deadline decides. Otherwise a command
            # that exits quickly (e.g. ``sys.exit(3)``) races into a false
            # ``124`` kill on a loaded runner.
            if proc.poll() is None:
                # Give the process a brief chance to be reaped before deciding.
                grace = deadline - time.monotonic()
                if grace > 0:
                    try:
                        proc.wait(timeout=grace)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.poll() is None and time.monotonic() >= deadline:
                    # Genuinely past the deadline and still running → timed out.
                    timed_out = True
                    kill_tree(proc)
            proc.wait(timeout=5)
            reader.join(timeout=LAST_OUTPUT_SECONDS)
            code = 124 if timed_out else (proc.returncode if proc.returncode is not None else 0)
        except Exception:  # pragma: no cover - defensive: reap and surface
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            raise

        output = "".join(chunks)
        if timed_out:
            output = f"{output}\n[timed out after {timeout:.0f}s]"
        output = output.rstrip("\n")
        if truncated:
            output += "\n…[output truncated]"
        return output, code

    # ── condition-gate helpers ───────────────────────────────────────

    def _resolve_condition(self, job: "ScheduleJob") -> Optional["JobConditionProtocol"]:
        """Resolve the condition gate for ``job`` (or ``None`` for no gate).

        Resolution order:
        - ``condition_resolver is False`` → gating disabled, return ``None``.
        - a user-supplied callable → call it with the job and return its result.
                - default (``None``) → return a :class:`MonitorGate` for ``monitor``,
                    otherwise a :class:`ShellConditionGate` for ``pre_run``, else ``None``.
        """
        resolver = self._condition_resolver
        if resolver is False:
            return None
        if resolver is not None:
            try:
                return resolver(job)
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "condition_resolver raised for job '%s': %s; no gate applied",
                    getattr(job, "id", "?"), e,
                )
                return None
        # A stateful monitor is the default gate when configured.
        if getattr(job, "monitor", None) is not None:
            from .condition_gate import MonitorGate
            return MonitorGate()
        # Otherwise only build a gate when there is something to gate on.
        if not (getattr(job, "pre_run", None) or "").strip():
            return None
        from .condition_gate import ShellConditionGate
        return ShellConditionGate()

    @staticmethod
    def _gate_accepts_state(gate: Any) -> bool:
        """Whether ``gate.should_run`` opts into a keyword-only ``state=``.

        A legacy stateless gate (``should_run(self, job)``) must never be
        passed ``state=`` — it would raise ``TypeError`` and break every tick.
        We detect the capability by signature (an explicit ``state`` parameter
        or ``**kwargs``) so stateless gates keep working unchanged.
        """
        should_run = getattr(gate, "should_run", None)
        if should_run is None:
            return False
        try:
            params = inspect.signature(should_run).parameters
        except (TypeError, ValueError):  # pragma: no cover - C-callable
            return False
        if "state" in params:
            return True
        return any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    # ── cross-run state helpers (JobStateStoreProtocol) ───────────────

    def _state_store(self) -> Optional[Any]:
        """Return the backing store if it supports per-job state, else ``None``.

        Reuses the runner's existing schedule store when it implements the core
        :class:`JobStateStoreProtocol` (``get_state`` / ``set_state``). Detected
        with ``hasattr`` so a store without state support (or an older runner)
        transparently yields ``None`` — the stateless behaviour of today.
        """
        store = getattr(self._runner, "_store", None)
        if store is None:
            return None
        if hasattr(store, "get_state") and hasattr(store, "set_state"):
            return store
        return None

    def _get_job_state(self, job: "ScheduleJob") -> Dict[str, Any]:
        """Load the job's persisted scratchpad (``{}`` when unsupported/empty)."""
        store = self._state_store()
        if store is None:
            return {}
        try:
            state = store.get_state(job.id)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Could not read state for job '%s': %s", job.id, e)
            return {}
        return dict(state) if isinstance(state, dict) else {}

    def _persist_job_state(
        self,
        job: "ScheduleJob",
        prior: Dict[str, Any],
        updates: Optional[Dict[str, Any]],
    ) -> None:
        """Merge ``updates`` onto ``prior`` and persist, if anything changed.

        ``updates is None`` means "write nothing" (an error/no-op probe leaves
        prior state untouched); an empty dict likewise changes nothing. No-op
        when the store has no state support.

        One-shot jobs (``delete_after_run``) are retired from the store once
        their run completes, and their state is popped with them. Persisting
        would recreate an orphan ``job_state`` entry that nothing ever cleans
        up (the schedule is gone, so ``remove`` is a no-op) — and which
        would be injected if the same explicit id is reused.
        A single-run job has no "next run" to read a watermark, so skip it.
        """
        if getattr(job, "delete_after_run", False):
            return
        if not isinstance(updates, dict) or not updates:
            return
        store = self._state_store()
        if store is None:
            return
        merged = {**prior, **updates}
        if merged == prior:
            return
        try:
            store.set_state(job.id, merged)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Could not persist state for job '%s': %s", job.id, e)

    @staticmethod
    def _agent_state_updates(result: Any) -> Optional[Dict[str, Any]]:
        """Extract a state mapping the agent emitted on a rich chat result.

        Most agents return a plain string (no state) — this returns ``None``
        then, so nothing is written. A richer result object MAY expose a
        ``state_updates`` or ``state`` mapping to carry a watermark forward.
        """
        for attr in ("state_updates", "state"):
            value = getattr(result, attr, None)
            if isinstance(value, dict) and value:
                return value
        return None

    @staticmethod
    def _with_notepad(message: str, state: Dict[str, Any]) -> str:
        """Prepend a compact, delimited "state since last run" notepad.

        Returns ``message`` unchanged when there is no prior state so a
        stateless job's prompt is byte-for-byte what it was before. The block
        is rendered as sorted ``key=value`` lines so the agent can pick up a
        cursor / watermark and do incremental work. The executor's own record
        of open failures lives in the same state and is not for the model.
        """
        state = {k: v for k, v in state.items() if k not in ("incident", "consecutive")}
        if not state:
            return message
        try:
            lines = "\n".join(
                f"{k}={state[k]}" for k in sorted(state, key=str)
            )
        except Exception:  # pragma: no cover - defensive
            lines = str(state)
        notepad = f"Notepad (state since last run):\n{lines}"
        return f"{notepad}\n\n{message}"

    # ── model pin / drift helpers ────────────────────────────────────

    @staticmethod
    def _split_provider_model(
        provider: Optional[str], model: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        """Normalise a ``(provider, model)`` pair to separate parts.

        A model string may embed its provider (e.g. ``"openai/gpt-4o"``). When
        an explicit ``provider`` is absent and the model carries a ``/`` prefix,
        the prefix is lifted out so a provider-qualified pin and a bare-model
        resolution (or vice versa) compare as the same provider/model — avoiding
        a false drift purely from representation. A prefix that repeats the
        explicit ``provider`` is dropped too. Only the *first* ``/`` splits
        (model paths like ``"openai/ft:gpt-4o:org::id"`` keep their tail).
        """
        if not isinstance(model, str) or not model:
            model = None
        if not isinstance(provider, str) or not provider:
            provider = None
        if provider is None and model is not None and "/" in model:
            head, _, tail = model.partition("/")
            if head and tail:
                provider, model = head, tail
        elif provider and model:
            model = model.removeprefix(f"{provider}/") or model
        return provider, model

    @classmethod
    def _agent_model(cls, agent: Any) -> Tuple[Optional[str], Optional[str]]:
        """Best-effort normalised ``(provider, model)`` for a resolved agent.

        The core ``Agent`` carries its model as ``agent.llm`` (a string that may
        embed the provider, e.g. ``"openai/gpt-4o"``); an explicit ``provider``
        attribute is honoured when present. Returns ``(None, None)`` when the
        agent exposes nothing recognisable so an unreadable agent never *causes*
        a false drift — the snapshot comparison simply cannot fire.
        """
        provider = getattr(agent, "provider", None)
        model = getattr(agent, "model", None)
        if not isinstance(model, str) or not model:
            llm = getattr(agent, "llm", None)
            model = llm if isinstance(llm, str) and llm else None
        return cls._split_provider_model(provider, model)

    def _check_model_drift(
        self, job: "ScheduleJob", agent: Any
    ) -> Tuple[Optional[str], Optional[Callable[[], None]]]:
        """Enforce a pinned job's model snapshot.

        Returns ``(drift_reason, restore)``:
        - ``drift_reason`` is a string when a pinned job has drifted (the run
          must fail closed), else ``None``.
        - ``restore`` is a zero-arg callable that undoes the run-scoped pin, or
          ``None`` when nothing was pinned. It **must** be invoked in a
          ``finally`` after the turn so the pin never leaks into other
          (attended) uses of the same shared agent instance.

        No-op (``(None, None)``) unless the job carries a ``model`` snapshot and
        ``pin_model`` is truthy — an unpinned or unsnapshotted job follows the
        default exactly as before. Both sides are normalised (provider prefix
        lifted out of the model) before comparison so equivalent representations
        (``openai/gpt-4o`` vs ``gpt-4o``+``openai``) do not false-drift.
        """
        pinned_model = getattr(job, "model", None)
        if not pinned_model or not getattr(job, "pin_model", True):
            return None, None
        pinned_provider, pinned_model = self._split_provider_model(
            getattr(job, "provider", None), pinned_model
        )
        provider, model = self._agent_model(agent)
        # Compare provider only when both sides carry one — a snapshot without a
        # provider (model-only pin) must not fail closed just because the agent
        # happens to expose a provider attribute, and vice versa.
        provider_drift = (
            pinned_provider is not None
            and provider is not None
            and provider != pinned_provider
        )
        model_drift = model is not None and model != pinned_model
        if provider_drift or model_drift:
            reason = (
                f"model drift: pinned {pinned_provider or '?'}/{pinned_model}, "
                f"resolver now {provider or '?'}/{model or '?'}"
            )
            return reason, None
        # No drift → pin the run to the snapshot so the turn is stable even if
        # the resolver's default later changes between this check and the call.
        # The pin is **run-scoped**: the resolved agent is typically a shared
        # registry instance, so we snapshot the prior ``llm`` and return a
        # restore callable the caller invokes in ``finally`` — the pin never
        # bleeds into another (attended) turn on the same agent.
        pin_value = (
            f"{pinned_provider}/{pinned_model}" if pinned_provider else pinned_model
        )
        try:
            had_llm = hasattr(agent, "llm")
            prev_llm = getattr(agent, "llm", None)
            agent.llm = pin_value
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "Could not pin job '%s' to model %r: %s",
                job.id, pin_value, e,
            )
            return None, None

        def _restore() -> None:
            try:
                if had_llm:
                    agent.llm = prev_llm
                else:  # pragma: no cover - defensive
                    delattr(agent, "llm")
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "Could not restore model after pinned job '%s': %s",
                    job.id, e,
                )

        return None, _restore

    # ── provider-quota hold helpers ──────────────────────────────────

    def _maybe_hold_on_rate_limit(
        self, job: "ScheduleJob", error: Exception,
    ) -> Optional[float]:
        """Park ``job`` past a provider's rate-limit window on a 429/quota fail.

        Returns the epoch the job is parked until when a hold was applied, else
        ``None`` (non-quota failure, no usable reset window, or policy disabled).
        The decision is the core pure helper ``quota_hold_from_failure`` — the
        reschedule contract lives next to ``is_due``; here we only apply it to
        the in-memory job so the subsequent ``mark_run`` persists it. The parked
        instant coalesces intervening fires: ``is_due`` returns ``False`` until
        it elapses, so the job stops re-firing and re-failing every tick.
        """
        policy = self._run_policy
        if policy is None or not getattr(policy, "hold_on_rate_limit", False):
            return None
        try:
            from praisonaiagents.scheduler import quota_hold_from_failure
        except Exception:  # pragma: no cover - core primitive always present
            return None
        slack = getattr(policy, "hold_slack_seconds", 60.0)
        hold_until = quota_hold_from_failure(error, time.time(), slack)
        if hold_until is None:
            return None
        # Coalesce: never shorten an existing (later) hold. A fingerprint of the
        # schedule ties the hold to the job's current cadence so a stale error
        # cannot keep re-parking a job whose schedule changed underneath it.
        prior = getattr(job, "hold_until", None)
        if isinstance(prior, (int, float)) and prior > hold_until:
            hold_until = prior
        try:
            job.hold_until = hold_until
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Could not set quota hold for job '%s': %s", job.id, e)
            return None
        logger.info(
            "Job '%s' held until %.0f after provider rate-limit", job.id, hold_until,
        )
        return hold_until

    @staticmethod
    def _clear_quota_hold(job: "ScheduleJob") -> None:
        """Clear a prior quota hold once a run reaches the model.

        A completed model turn is proof the provider's window reopened, so the
        park is lifted; the subsequent ``mark_run`` persists the cleared field.
        No-op when the job was never parked.
        """
        if getattr(job, "hold_until", None) is not None:
            try:
                job.hold_until = None
            except Exception:  # pragma: no cover - defensive
                pass

    @staticmethod
    def _runs_after(job: "ScheduleJob", instant: float) -> bool:
        """Whether a job that has just run and failed can still run after ``instant``."""
        return job.enabled and job.schedule.kind != "at" and not job.should_retire(instant)

    async def _maybe_deliver_hold(
        self, job: "ScheduleJob", result: JobResult, held_until: float,
    ) -> None:
        """Emit one "held until N" notice for a parked job via the incident path.

        Reuses the same de-duplicating incident/alert plumbing as
        :meth:`_maybe_deliver_failure` so a benched provider produces a single
        notice, not one alert per skipped tick. Falls back to nothing extra when
        failure delivery is disabled — the hold itself still applies.
        """
        if self._run_policy is None or not self._run_policy.deliver_on_failure:
            return
        delivery = self._ops_target(job)
        if not delivery or not self._can_deliver(delivery):
            return
        # A hold is a distinct operational state (the job is now silenced for a
        # whole provider-reset window) and is emitted at most once per window:
        # ``is_due`` coalesces intervening fires, so this method only runs on the
        # tick that *newly* parks the job. It must therefore NOT be gated on the
        # failure ``alert_after_failures`` threshold — otherwise a job configured
        # to alert only after N failures would park silently and the operator
        # would never learn it was held (greptile #3). We still fold the failure
        # through the incident tracker so failure/recovery accounting stays
        # consistent, but deliver the hold notice regardless of its alert state.
        pending: Optional[Dict[str, Any]] = None
        observed = self._observe_incident(job, result)
        if observed is not None:
            _incident, pending = observed
        try:
            when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(held_until))
        except Exception:  # pragma: no cover - defensive
            when = str(held_until)
        summary = (
            f"⏸️ Scheduled job '{getattr(job, 'name', job.id)}' held until "
            f"{when} (provider rate-limited): {result.error or 'quota exceeded'}"
        )
        try:
            if await self._dispatch_delivery(delivery, summary, authored_by="external"):
                result.delivered = True
                self._commit_incident(job, pending)
                logger.info("Delivered hold notice for job '%s'", job.id)
            else:
                result.delivery_error = (
                    f"hold-notice delivery to {delivery.preview()} did not complete"
                )
                logger.warning(
                    "Hold-notice delivery did not complete for job '%s'; "
                    "leaving incident un-alerted to retry", job.id,
                )
        except Exception as e:  # pragma: no cover - defensive
            result.delivery_error = str(e)
            logger.warning(
                "Hold-notice delivery failed for job '%s': %s", job.id, e,
            )

    # ── run-policy helpers ───────────────────────────────────────────

    def _assemble_scan_target(self, agent: Any, message: str) -> str:
        """Build the *untrusted* content to scan for injection.

        Combines the user message with any runtime-loaded skill or recipe
        content — the surfaces through which attacker-controlled text actually
        reaches an unattended run.  The agent's admin-authored ``system_prompt``
        / ``instructions`` / ``backstory`` are trusted configuration set at
        agent-construction time and are intentionally excluded: feeding them to
        the heuristic scanner caused false positives on common defensive
        instructions (e.g. "do not reveal your system prompt"), which would
        silently block every scheduled run for affected agents.
        """
        parts: List[str] = []
        # Loaded skill/recipe content, if the agent exposes it — this is loaded
        # at run construction and can carry injected text.
        for attr in ("loaded_skills", "skills", "recipes"):
            value = getattr(agent, attr, None)
            if isinstance(value, (list, tuple)):
                for item in value:
                    parts.append(str(item))
            elif isinstance(value, str) and value.strip():
                parts.append(value)
        parts.append(message)
        return "\n".join(parts)

    def _apply_toolset_scope(self, agent: Any) -> Optional[Callable[[], None]]:
        """Scope the agent's tools per the run policy for one run.

        Returns a callable that restores the agent's original tools, or
        ``None`` when no scoping was applied.  Restoration ensures the policy
        does not leak into other (attended) uses of the same agent instance.
        """
        if self._run_policy is None:
            return None
        original = getattr(agent, "tools", None)
        if not original:
            return None
        # A lone tool, such as ``tools=MCP(...)``, counts as a list of one.
        tools = list(original) if isinstance(original, (list, tuple, set, frozenset)) else [original]
        filtered = self._run_policy.filter_tools(tools)
        # An MCP server that keeps some of its tools is replaced, not removed.
        if len(filtered) == len(tools) and all(a is b for a, b in zip(filtered, tools)):
            return None
        try:
            agent.tools = filtered
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("RunPolicy could not scope agent tools: %s", e)
            return None

        def _restore() -> None:
            try:
                agent.tools = original
            except Exception as e:  # pragma: no cover - defensive
                logger.warning(
                    "RunPolicy could not restore agent tools: %s", e,
                )

        return _restore

    def _audit_output(self, job: "ScheduleJob", result: JobResult) -> None:
        """Persist the full run output to a durable audit path.

        Writes regardless of delivery outcome so a run that succeeded but
        failed to deliver is recoverable.  No-op unless the policy configures
        an ``audit_dir``.
        """
        if self._run_policy is None or not self._run_policy.audit_dir:
            return
        audit_dir = self._run_policy.audit_dir
        try:
            os.makedirs(audit_dir, exist_ok=True)
            ts = time.time_ns()
            # Sanitise job.id into a safe basename so path separators / ".."
            # cannot escape audit_dir, and use a nanosecond stamp so two runs
            # of the same job in the same second do not overwrite each other.
            safe_job_id = "".join(
                ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
                for ch in str(getattr(job, "id", "") or "job")
            ) or "job"
            path = os.path.join(audit_dir, f"{safe_job_id}_{ts}.txt")
            body = result.result if result.result is not None else (result.error or "")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    f"job_id={job.id}\n"
                    f"job_name={getattr(job, 'name', '')}\n"
                    f"status={result.status}\n"
                    f"duration={result.duration:.3f}\n"
                    f"timestamp={ts}\n"
                    f"---\n"
                )
                fh.write(body)
            result.audit_path = path
            logger.info("Persisted run audit for job '%s' to %s", job.id, path)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Failed to write run audit for job '%s': %s", job.id, e)

    @staticmethod
    def _concrete(
        delivery: Optional["DeliveryTarget"], job: "ScheduleJob",
    ) -> Optional["DeliveryTarget"]:
        """A copy of ``delivery`` with the chat that its ``deliver`` token names.

        ``origin`` becomes the job's origin and ``telegram:123`` its parts. ``all``,
        a platform alone and an alias depend on who sends, so they stay as they are.
        """
        token = str(getattr(delivery, "deliver", "") or "").strip()
        if not token or getattr(delivery, "channel", ""):
            return delivery
        if token.lower() == "origin":
            named = getattr(job, "origin", None)
        else:
            from praisonaiagents.scheduler.models import DeliveryTarget

            try:
                named = DeliveryTarget.parse(token)
            except ValueError as e:  # stored or written by hand, and it names no chat
                logger.warning("Scheduled job %s: %s", getattr(job, "id", "?"), e)
                return delivery
        if named is None or not named.channel:
            return delivery
        return replace(
            delivery, channel=named.channel, channel_id=named.channel_id,
            thread_id=delivery.thread_id or named.thread_id,
            account=delivery.account or named.account,
        )

    @classmethod
    def _ops_target(cls, job: "ScheduleJob") -> Optional["DeliveryTarget"]:
        """Target for operational notices (failure / recovery / hold).

        An explicit ``failure_delivery`` wins; a ``"none"`` target suppresses
        the notice from every channel; ``"origin"`` resolves to the job's
        origin. Unset falls back to the result lane.
        """
        target = getattr(job, "failure_delivery", None)
        if target is None:
            return cls._concrete(getattr(job, "delivery", None), job)
        token = (target.deliver or target.channel or "").strip().lower()
        if token == "none":
            return None
        if token == "origin":
            return getattr(job, "origin", None) or cls._concrete(getattr(job, "delivery", None), job)
        return cls._concrete(target, job)

    def _can_deliver(self, delivery: "DeliveryTarget") -> bool:
        """Whether a configured ``delivery`` target should be dispatched.

        A configured target is *always* dispatched so that a target with no
        delivery mechanism (no live handler and no standalone sender for its
        platform) surfaces an actionable ``delivery_error`` via
        :meth:`_dispatch_delivery` instead of being silently dropped. Only a
        missing target (``None``) short-circuits — there is nothing to deliver.
        The capability decision (live handler vs. standalone sender vs. neither)
        is made in :meth:`_dispatch_delivery`, which raises when neither exists.
        """
        return delivery is not None

    async def _dispatch_delivery(
        self, delivery: "DeliveryTarget", text: str, authored_by: str = "agent",
        *, job: Optional["ScheduleJob"] = None, notice_key: Optional[str] = None,
    ) -> bool:
        """Deliver ``text`` to ``delivery``, preferring the live adapter.

        When a live ``delivery_handler`` is wired (a running gateway) it is used
        unchanged. When it is absent — ``praisonai schedule tick`` run out of
        process as a plain OS-cron / CI / serverless job — this falls back to a
        stateless, token-authenticated standalone sender for the target platform
        so scheduled delivery works without a persistent gateway. If neither is
        available the send raises, so the caller records ``delivery_error``
        exactly as it does for any other delivery failure.

        Returns whether the payload actually reached the target. A handler that
        signals a non-raising failure by returning ``False`` (issue #4193) is
        propagated so the caller does not record a failed delivery as
        ``delivered``; a handler that returns ``None`` is treated as delivered,
        preserving the prior behaviour of adapters that report success by not
        raising.

        ``authored_by`` (#5928) is ``"external"`` for non-agent text (command
        stdout, backend output, system notices) so a session-seeding handler
        mirrors it honestly; it is only forwarded to handlers that accept it.
        So is ``run_key``, which names the run that produced a job's result.

        ``job`` is given for a job's result, not for notices. If this process
        cannot send the result itself, a running gateway that has the channel
        is asked to send it (see :mod:`._handoff`). If its own send fails for a
        temporary reason, the result is kept for a later run and this raises.

        ``notice_key`` names a failure or recovery notice. Without a name an
        equal text counts as a repeat, and the second alert for an error that
        came back is not sent.
        """
        if job is not None:
            from ._handoff import hand_over, handed_over_before, run_key

            if await handed_over_before(job, delivery):
                return True
        if self._deliver is not None:
            kwargs = {}
            if authored_by != "agent":
                kwargs["authored_by"] = authored_by
            if job is not None and run_key(job):
                kwargs["run_key"] = run_key(job)
            elif notice_key:
                kwargs["run_key"] = notice_key
            if kwargs:
                try:
                    accepted = inspect.signature(self._deliver).parameters
                except (TypeError, ValueError):  # pragma: no cover - builtins
                    accepted = ()
                kwargs = {name: value for name, value in kwargs.items() if name in accepted}
            result = self._deliver(delivery, text, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result is not False
        from ._standalone_sender import can_send_directly, home_targets, resolve_standalone_sender

        channel = getattr(delivery, "channel", "")
        if not channel and str(getattr(delivery, "deliver", "")).strip().lower() == "all":
            sent, errors = False, []
            for home in home_targets(delivery):
                try:
                    sent = await self._dispatch_delivery(home, text, authored_by, job=job) or sent
                except Exception as e:
                    errors.append(f"{home.channel}: {e}")
                    logger.warning("Delivery to %s failed: %s", home.channel, e)
            if not sent:
                raise RuntimeError("; ".join(errors) or "deliver='all' found no home channel")
            return True
        account = getattr(delivery, "account", None)
        if (job is not None and not can_send_directly(channel, account=account)
                and await hand_over(delivery, text, job, authored_by)):
            return True
        sender = resolve_standalone_sender(channel, account=account)
        if sender is None:
            raise RuntimeError(
                "no live adapter and no standalone sender for channel "
                f"{getattr(delivery, 'channel', '')!r}"
            )
        try:
            result = sender(delivery, text)
            if inspect.isawaitable(result):  # plugin senders may be sync (#6099)
                result = await result
        except Exception as e:
            from ..bots._resilience import is_recoverable_error

            if job is None or not is_recoverable_error(e, channel.lower()):
                raise
            from ._handoff import keep_for_later

            if not await keep_for_later(delivery, text, job, e, authored_by):
                raise
            raise RuntimeError(
                f"{type(e).__name__}: {e} (the result is kept and will be sent on a later run)"
            ) from e
        return result is not False

    def _incident_tracker(self) -> Optional[Any]:
        """Lazily build the shared core incident brain from the run policy.

        Returns ``None`` when there is no policy — the stateless behaviour of
        today. The tracker holds no per-job state itself (that round-trips
        through the existing :class:`JobStateStoreProtocol`), so one instance
        per executor is reused across all jobs.
        """
        if self._run_policy is None:
            return None
        tracker = getattr(self, "_incident_tracker_obj", None)
        if tracker is None:
            from praisonaiagents.scheduler import IncidentTracker

            after = getattr(self._run_policy, "alert_after_failures", 1)
            tracker = IncidentTracker(after_failures=after)
            self._incident_tracker_obj = tracker
        return tracker

    def _observe_incident(
        self, job: "ScheduleJob", result: JobResult,
    ) -> Optional[Tuple[Optional[Any], Optional[Dict[str, Any]]]]:
        """Fold one run outcome into the job's incident state via the tracker.

        Loads the per-job incident scratchpad from the existing state store,
        feeds a lightweight record (``status``/``error``/``job_id``/
        ``job_name``/``timestamp``) to the core :class:`IncidentTracker`, and
        computes the post-observation scratchpad **without persisting it**.

        Returns ``(incident, pending_state)`` where ``incident`` is the
        :class:`Incident` when an operator alert (or recovery note) is due
        (else ``None``), and ``pending_state`` is the full scratchpad to write
        once delivery is confirmed (``None`` when nothing changed or a one-shot
        job is already gone). The caller commits via :meth:`_commit_incident`
        **after** a successful delivery so a failed send does not consume the
        alert/recovery and permanently suppress later retries.

        Returns ``None`` (the tuple, not a value) when there is no policy or no
        state store — the tracker needs durable state to latch, so without it we
        fall back to the prior stateless behaviour (the caller delivers as
        before).
        """
        store = self._state_store()
        tracker = self._incident_tracker()
        if tracker is None or store is None:
            return None
        prior = self._get_job_state(job)
        # The tracker mutates the ``incident``/``consecutive`` keys of the dict
        # passed in (including the nested ``incident`` sub-dict) — deep-copy them
        # so observation is side-effect-free until :meth:`_commit_incident`
        # actually persists. A store that returns aliased nested dicts (or an
        # in-memory fake) must not see the ``resolved``/``alerted`` transition
        # before delivery is confirmed, otherwise a failed send is silently
        # consumed. ``copy.deepcopy`` keeps the round-trip through the same
        # per-job scratchpad without disturbing any agent/gate watermark.
        state = {
            k: copy.deepcopy(prior[k])
            for k in ("incident", "consecutive")
            if k in prior
        }
        # A new error replaces the open incident before its own alert arrives.
        # "told" keeps in mind that the user still waits for a recovery note.
        before = state.get("incident")
        told = isinstance(before, dict) and (before.get("state") == "alerted" or before.get("told"))
        if told and result.status == "succeeded":
            before["state"] = "alerted"
        record = _IncidentRecord(
            status=result.status,
            error=result.error,
            job_id=getattr(job, "id", "") or "",
            job_name=getattr(job, "name", "") or "",
            timestamp=time.time(),
        )
        try:
            incident = tracker.observe(record, state)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Incident tracking failed for job '%s': %s", job.id, e)
            return None
        if told and "incident" in state:
            state["incident"]["told"] = True
        # Rebuild the would-be scratchpad from prior, replacing the incident
        # keys with the tracker's post-observation view (``incident`` may have
        # been popped on a recovery, so drop it when absent). One-shot jobs are
        # already gone from the store, so there is nothing to persist for them.
        if getattr(job, "delete_after_run", False):
            return incident, None
        merged = {k: v for k, v in prior.items() if k not in ("incident", "consecutive")}
        merged.update(state)
        pending = merged if merged != prior else None
        return incident, pending

    def _commit_incident(
        self, job: "ScheduleJob", pending_state: Optional[Dict[str, Any]],
    ) -> None:
        """Persist a pending incident scratchpad computed by :meth:`_observe_incident`.

        Re-reads the current scratchpad and re-applies only the incident keys so
        a concurrent tick that updated an unrelated watermark is not clobbered
        by a stale snapshot. No-op when there is nothing to write.
        """
        if not pending_state:
            return
        store = self._state_store()
        if store is None:  # pragma: no cover - defensive
            return
        current = self._get_job_state(job)
        merged = {k: v for k, v in current.items() if k not in ("incident", "consecutive")}
        for key in ("incident", "consecutive"):
            if key in pending_state:
                merged[key] = pending_state[key]
        if merged == current:
            return
        try:
            store.set_state(job.id, merged)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "Could not persist incident state for job '%s': %s",
                job.id, e,
            )

    def _name_notice(
        self, job: "ScheduleJob", incident: Optional[Any], kind: str, delivery: "DeliveryTarget",
    ) -> Optional[str]:
        """Name one notice about an incident, so that a repeated send is recognised.

        Every later run reads the incident from the state store. If the store
        does not have it, a name would change with every run: return ``None``.
        The target is part of the name, so a corrected chat gets the notice too.
        """
        stored = self._get_job_state(job).get("incident") or {}
        if incident is None or stored.get("first_seen") != incident.first_seen:
            return None
        target = [getattr(delivery, k, None) for k in ("channel", "account", "channel_id", "thread_id")]
        return f"{incident.job_id}:{incident.signature[:16]}:{incident.first_seen!r}:{kind}:{target}"

    async def _maybe_deliver_recovery(
        self, job: "ScheduleJob", result: JobResult,
    ) -> None:
        """On a success that closes an open incident, send one recovery note.

        No-op unless failure delivery is enabled (the recovery note is the
        mirror of the failure alert). The incident transition is committed to
        durable state **only after** the recovery note is delivered, so a failed
        send leaves the incident alerted and a later success retries the note.
        """
        if self._run_policy is None or not self._run_policy.deliver_on_failure:
            return
        observed = self._observe_incident(job, result)
        if observed is None:
            return
        incident, pending = observed
        if incident is None or getattr(incident, "state", None) != "resolved":
            # A plain success with no open incident: commit the cleared
            # ``consecutive`` counter (delivery-independent) and stop.
            self._commit_incident(job, pending)
            return
        delivery = self._ops_target(job)
        if not delivery or not self._can_deliver(delivery):
            # No channel to notify: still commit the resolution so the incident
            # does not stay latched forever with no way to close it.
            self._commit_incident(job, pending)
            return
        summary = f"✅ Scheduled job '{getattr(job, 'name', job.id)}' recovered."
        try:
            if await self._dispatch_delivery(
                delivery, summary, authored_by="external",
                notice_key=self._name_notice(job, incident, "recovered", delivery),
            ):
                self._commit_incident(job, pending)
                logger.info("Delivered recovery note for job '%s'", job.id)
            else:
                logger.warning(
                    "Recovery-note delivery did not complete for job '%s'; "
                    "leaving incident open to retry", job.id,
                )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(
                "Recovery-note delivery failed for job '%s': %s", job.id, e,
            )

    async def _maybe_deliver_failure(
        self, job: "ScheduleJob", result: JobResult,
    ) -> None:
        """Fail-closed delivery: send a compact failure summary on failure.

        Active only when the run policy sets ``deliver_on_failure`` and the job
        has a delivery target.  When the summary reaches the channel the result
        is marked ``delivered`` (the payload arrived, so run history and
        delivery monitoring stay accurate); a non-arriving summary records a
        ``delivery_error`` separately from the execution ``error``.

        The failure is folded through the core :class:`IncidentTracker` (when a
        state store is available): a distinct error alerts **once** and repeats
        of the same error stay silent until it changes or recovers, so an
        hourly job with an expired token no longer re-sends the identical
        summary every tick (alert fatigue). Without a state store the tracker
        cannot latch, so it falls back to the prior send-on-every-failure path.

        The alerted transition is committed to durable state **only after** the
        summary is delivered, so a failed send does not consume the alert and
        permanently silence later identical failures — the next tick re-observes
        and retries the alert.
        """
        if self._run_policy is None or not self._run_policy.deliver_on_failure:
            return
        delivery = self._ops_target(job)
        if not delivery or not self._can_deliver(delivery):
            return
        # Latch through the incident brain when durable state is available;
        # deliver only when a fresh alert is due. When no state store backs the
        # executor, ``_observe_incident`` returns ``None`` and we fall through
        # to the prior stateless send so failure alerting still works.
        incident: Optional[Any] = None
        pending: Optional[Dict[str, Any]] = None
        observed = self._observe_incident(job, result)
        if observed is not None:
            incident, pending = observed
            if incident is None or getattr(incident, "state", None) != "alerted":
                # Sub-threshold blip or already-alerted repeat: no alert due.
                # Still commit the advanced counters so the threshold tracks.
                self._commit_incident(job, pending)
                return
            if pending:  # saved before the send, so a retry finds the same incident
                self._commit_incident(
                    job, {**pending, "incident": {**pending["incident"], "state": "detected"}},
                )
        summary = (
            f"⚠️ Scheduled job '{getattr(job, 'name', job.id)}' failed: "
            f"{result.error or 'unknown error'}"
        )
        try:
            if await self._dispatch_delivery(
                delivery, summary, authored_by="external",
                notice_key=self._name_notice(job, incident, "failed", delivery),
            ):
                result.delivered = True
                self._commit_incident(job, pending)
                logger.info("Delivered failure summary for job '%s'", job.id)
            else:
                result.delivery_error = (
                    f"failure-summary delivery to {delivery.preview()} did not complete"
                )
                logger.warning(
                    "Failure-summary delivery did not complete for job '%s'; "
                    "leaving incident un-alerted to retry", job.id,
                )
        except Exception as e:
            result.delivery_error = str(e)
            logger.warning(
                "Failure-summary delivery failed for job '%s': %s", job.id, e,
            )
