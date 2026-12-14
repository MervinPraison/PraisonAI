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
import sqlite3
import subprocess
import threading
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
    TYPE_CHECKING,
)

if TYPE_CHECKING:
    from praisonaiagents.scheduler import ScheduleRunner, ScheduleJob
    from praisonaiagents.scheduler.models import DeliveryTarget
    from praisonaiagents.scheduler.protocols import JobConditionProtocol

    RunPolicy = Any  # optional wrapper ``praisonai.scheduler.run_policy.RunPolicy``

logger = logging.getLogger(__name__)

# On POSIX, start the command in its own session so a timeout can kill the whole
# process group (shell + children) rather than orphaning them. Mirrors the
# pattern used by the pre-run ``ShellConditionGate``.
_POSIX = os.name == "posix"

# Bound the delivered output so a chatty command cannot flood the channel or
# disk. stdout is truncated to this many characters (with a marker) verbatim.
_MAX_COMMAND_OUTPUT_CHARS = 8000
# A stored notice and its incident can each include the provider error.
_MAX_INCIDENT_ERROR_BYTES = 1000
_fresh_delivery_claim: ContextVar[Optional[Tuple[Any, set[str]]]] = ContextVar(
    "_fresh_delivery_claim", default=None,
)


def _compact_incident_error(error: Optional[str]) -> Optional[str]:
    if not error:
        return error
    encoded = error.encode("utf-8", errors="replace")
    if len(encoded) <= _MAX_INCIDENT_ERROR_BYTES:
        return error
    return encoded[:_MAX_INCIDENT_ERROR_BYTES].decode("utf-8", errors="ignore") + "…"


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
        delivery_queued: Whether the gateway still needs to settle delivery.
    """

    job: Any  # ScheduleJob
    result: Optional[str] = None
    status: str = "succeeded"
    error: Optional[str] = None
    duration: float = 0.0
    delivered: bool = False
    delivery_error: Optional[str] = None
    audit_path: Optional[str] = None
    delivery_queued: bool = False
    delivery_handoff_id: Optional[str] = None


@dataclass(frozen=True)
class _QueuedDelivery:
    key: str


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


class ScheduledAgentExecutor:
    """Bridges ScheduleRunner + agent resolution for any consumer.

    This is a **stateless** helper — it does not own a loop or thread.
    Callers decide how and when to call :meth:`tick` or :meth:`run_loop`.

    Parameters:
        runner: An SDK ``ScheduleRunner`` instance.
        agent_resolver: A callable ``(agent_id: str | None) -> Agent``
            that returns an agent for the given ID.  May return ``None``
            if no agent is available.
        delivery_handler: Optional async callable
            ``(delivery: DeliveryTarget, text: str) -> None``.
            Called after successful execution when the job has a
            delivery target.  Typically routes to a channel bot's
            ``send_message()``.  When it is ``None`` (``praisonai schedule
            tick`` run out of process), delivery is queued for the gateway
            that owns the target channel. An available standalone sender handles
            channels the gateway does not own.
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
    ) -> None:
        self._runner = runner
        self._session_activity = session_activity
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
                        self._runner.complete_run(job.id, self._owner_id)
                    except Exception as e:  # pragma: no cover - defensive
                        logger.warning(
                            "Failed to release lease for job '%s': %s", job.id, e,
                        )
            yield result

        # Reconcile queued notices even when none of their jobs are due.
        await self._replay_idle_incidents()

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
        """
        claimed_fresh = getattr(job, "_run_counted", False) and getattr(job, "_retiring", 0) != 2
        claim = (job, set()) if claimed_fresh else None
        token = _fresh_delivery_claim.set(claim)
        try:
            result = await self._execute_one_inner(job)
            if getattr(result, "status", None) == "succeeded":
                try:
                    recovery = JobResult(job=job, status="succeeded", error=result.error)
                    await self._maybe_deliver_recovery(job, recovery)
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning(
                        "Recovery observation failed for job '%s': %s", job.id, e,
                    )
            return result
        finally:
            _fresh_delivery_claim.reset(token)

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
            return await self._finish_failed_run(job, err, duration)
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
        if backend_id:
            return await self._execute_backend(job, backend_id, message, started)

        # Resolve the agent
        try:
            agent = self._resolve(agent_id)
        except Exception as e:
            logger.warning("Agent resolution failed for job '%s': %s", job.id, e)
            err = f"Agent resolution failed: {e}"
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            return JobResult(
                job=job, status="failed", error=err, duration=duration,
            )

        if agent is None:
            err = f"No agent found for agent_id={agent_id!r}"
            logger.warning("Skipping job '%s': %s", job.id, err)
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            return JobResult(
                job=job, status="failed", error=err, duration=duration,
            )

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
        """Apply the core idle-only rule; fail open when it cannot be evaluated."""
        if self._session_activity is None or not getattr(job, "idle_only", False):
            return True
        try:
            from praisonaiagents.scheduler.due import is_session_idle
        except ImportError:
            logger.warning(
                "Job '%s' sets idle_only but praisonaiagents is too old to "
                "enforce it; running anyway", job.id,
            )
            return True
        try:
            return is_session_idle(job, self._session_activity)
        except Exception as e:
            logger.warning(
                "Session activity probe failed for job '%s': %s; running anyway",
                job.id, e,
            )
            return True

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
                return await self._finish_failed_run(job, err, duration)

        # Execute via agent.chat() in a thread (sync-safe)
        # Wire session_target: "main" preserves context, "isolated" is fresh
        # Toolset scoping: restrict the agent's tools for the duration of this
        # unattended run, restoring them afterwards so the policy never leaks
        # into other (attended) uses of the same agent instance.
        _restore_tools = self._apply_toolset_scope(agent)
        try:
            session_target = getattr(job, "session_target", "isolated")
            delivery = getattr(job, "delivery", None)
            session_id = (
                getattr(delivery, "session_id", None)
                if delivery else None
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
            supports_session_id = (
                "session_id" in chat_params
                or any(p.kind == inspect.Parameter.VAR_KEYWORD
                       for p in chat_params.values())
            )
            if supports_session_id:
                if session_target == "main" and session_id:
                    chat_kwargs["session_id"] = session_id
                else:
                    chat_kwargs["session_id"] = f"cron_{job.id}"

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
            result = await asyncio.to_thread(chat, message, **chat_kwargs)
            result_str = str(result)
        except Exception as e:
            logger.warning("Job '%s' execution failed: %s", job.id, e)
            err = str(e)
            duration = time.time() - started
            # Provider-quota hold: a 429 / quota failure parks the job past the
            # provider's own reset window so it stops re-firing and re-failing
            # every tick against a benched provider. ``e`` (not ``err``) is
            # passed so the classifier can read the response headers.
            held_until = self._maybe_hold_on_rate_limit(job, e)
            return await self._finish_failed_run(job, err, duration, held_until=held_until)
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

        # Deliver to channel bot if delivery target exists
        delivered = False
        queued_delivery = None
        delivery_error: Optional[str] = None
        delivery = getattr(job, "delivery", None)
        if silent:
            logger.info(
                "Job '%s' chose intentional silence; delivery suppressed", job.id,
            )
        elif delivery and self._can_deliver(delivery):
            try:
                outcome = await self._dispatch_delivery(delivery, result_str, job=job)
                delivered = outcome is True
                queued_delivery = outcome if isinstance(outcome, _QueuedDelivery) else None
                if delivered:
                    logger.info(
                        "Delivered job '%s' result to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                elif queued_delivery is None:
                    delivery_error = (
                        f"delivery to {delivery.channel}:{delivery.channel_id} "
                        "did not complete"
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
        self._mark_run_with_delivery(
            job, queued_delivery,
            status="succeeded",
            result=result_str,
            duration=duration,
            delivered=delivered,
        )

        if self._on_success:
            self._on_success(job, result_str)

        job_result.delivered = delivered
        job_result.delivery_error = delivery_error
        job_result.delivery_queued = queued_delivery is not None
        return job_result

    def _mark_run_with_delivery(
        self, job: "ScheduleJob", queued: Optional[_QueuedDelivery], **kwargs: Any,
    ) -> None:
        mark_run = self._runner.mark_run
        if queued is not None:
            try:
                params = inspect.signature(mark_run).parameters
            except (TypeError, ValueError):
                params = {}
            if "delivery_handoff_id" in params or any(
                param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
            ):
                kwargs["delivery_handoff_id"] = queued.key
        mark_run(job, **kwargs)

    async def _finish_failed_run(
        self, job: "ScheduleJob", error: str, duration: float, *,
        held_until: Optional[float] = None,
    ) -> JobResult:
        result = JobResult(job=job, status="failed", error=error, duration=duration)
        try:
            await asyncio.to_thread(self._audit_output, job, result)
            if held_until is None:
                await self._maybe_deliver_failure(job, result)
            else:
                await self._maybe_deliver_hold(job, result, held_until)
        finally:
            queued = _QueuedDelivery(result.delivery_handoff_id) if result.delivery_handoff_id else None
            self._mark_run_with_delivery(
                job, queued, status="failed", error=error, duration=duration,
                delivered=result.delivered,
            )
            if self._on_failure:
                self._on_failure(job, error)
        return result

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
                return await self._finish_failed_run(job, err, duration)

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
            return await self._finish_failed_run(job, err, duration)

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
            return await self._finish_failed_run(job, err, duration)
        except Exception as e:
            err = f"backend turn failed to launch: {e}"
            logger.warning("Job '%s' %s", job.id, err)
            duration = time.time() - started
            return await self._finish_failed_run(job, err, duration)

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
        queued_delivery = None
        delivery_error: Optional[str] = None
        delivery = getattr(job, "delivery", None)
        if succeeded and text and not silent and delivery and self._can_deliver(delivery):
            try:
                outcome = await self._dispatch_delivery(
                    delivery, text, authored_by="external", job=job,
                )
                delivered = outcome is True
                queued_delivery = outcome if isinstance(outcome, _QueuedDelivery) else None
                if delivered:
                    logger.info(
                        "Delivered backend job '%s' output to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                elif queued_delivery is None:
                    delivery_error = (
                        f"delivery to {delivery.channel}:{delivery.channel_id} "
                        "did not complete"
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
        if not succeeded:
            message = str(error)
            held_until = self._maybe_hold_on_rate_limit(job, Exception(message))
            return await self._finish_failed_run(job, message, duration, held_until=held_until)
        self._clear_quota_hold(job)

        self._mark_run_with_delivery(
            job, queued_delivery, status="succeeded", result=text,
            duration=duration, delivered=delivered,
        )
        if self._on_success:
            self._on_success(job, text)

        result = JobResult(
            job=job, result=text, status="succeeded",
            duration=duration, delivered=delivered,
            delivery_error=delivery_error, delivery_queued=queued_delivery is not None,
        )
        await asyncio.to_thread(self._audit_output, job, result)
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
            duration = time.time() - started
            self._runner.mark_run(job, status="failed", error=err, duration=duration)
            if self._on_failure:
                self._on_failure(job, err)
            return JobResult(job=job, status="failed", error=err, duration=duration)

        duration = time.time() - started
        succeeded = code == 0
        text = output if succeeded else f"[exit {code}] {output}".rstrip()

        # Deliver verbatim through the existing DeliveryTarget path, unchanged.
        delivered = False
        queued_delivery = None
        delivery_error: Optional[str] = None
        delivery = getattr(job, "delivery", None)
        if text and delivery and self._can_deliver(delivery):
            try:
                outcome = await self._dispatch_delivery(
                    delivery, text, authored_by="external", job=job,
                )
                delivered = outcome is True
                queued_delivery = outcome if isinstance(outcome, _QueuedDelivery) else None
                if delivered:
                    logger.info(
                        "Delivered command job '%s' output to %s:%s",
                        job.id, delivery.channel, delivery.channel_id,
                    )
                elif queued_delivery is None:
                    delivery_error = (
                        f"delivery to {delivery.channel}:{delivery.channel_id} "
                        "did not complete"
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
        self._mark_run_with_delivery(
            job, queued_delivery,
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
            delivery_queued=queued_delivery is not None,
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
        kills the process group on breach.
        """
        popen_kwargs: dict = {}
        if _POSIX:
            popen_kwargs["start_new_session"] = True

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
            for line in iter(stream.readline, ""):
                if retained < cap:
                    room = cap - retained
                    chunks.append(line[:room])
                    retained += min(len(line), room)
                    if retained >= cap:
                        truncated = True
                else:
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
                **popen_kwargs,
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
                    try:
                        if _POSIX:
                            os.killpg(os.getpgid(proc.pid), 9)
                        else:  # pragma: no cover - non-POSIX
                            proc.kill()
                    except (ProcessLookupError, PermissionError, OSError):  # pragma: no cover
                        proc.kill()
            proc.wait(timeout=5)
            reader.join(timeout=5)
            code = 124 if timed_out else (proc.returncode if proc.returncode is not None else 0)
        except Exception:  # pragma: no cover - defensive: reap and surface
            if proc is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
            raise
        finally:
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:  # pragma: no cover
                    pass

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
        cursor / watermark and do incremental work.
        """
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
        a false drift purely from representation. Only the *first* ``/`` splits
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

    async def _maybe_deliver_hold(
        self, job: "ScheduleJob", result: JobResult, held_until: float,
        *, deferred_key: Optional[str] = None,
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
        if deferred_key is None and not await self._prepare_incident_notice(
            job, result, "hold", held_until,
        ):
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
            f"{when} (provider rate-limited): {_compact_incident_error(result.error) or 'quota exceeded'}"
        )
        try:
            outcome = await self._dispatch_delivery(
                delivery, summary, authored_by="external", job=job, lane="hold",
                incident_state=pending, handoff_key=deferred_key, notice_result=result,
            )
            if outcome is True:
                result.delivered = True
                self._commit_incident(job, pending)
                logger.info("Delivered hold notice for job '%s'", job.id)
            elif outcome is False:
                result.delivery_error = (
                    f"hold-notice delivery to {delivery.channel}:"
                    f"{delivery.channel_id} did not complete"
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
        filtered = self._run_policy.filter_tools(list(original))
        if len(filtered) == len(original):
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
    def _ops_target(job: "ScheduleJob") -> Optional["DeliveryTarget"]:
        """Target for operational notices (failure / recovery / hold).

        An explicit ``failure_delivery`` wins; a ``"none"`` target suppresses
        the notice from every channel; ``"origin"`` resolves to the job's
        origin. Unset falls back to the result lane.
        """
        target = getattr(job, "failure_delivery", None)
        if target is None:
            return getattr(job, "delivery", None)
        token = (target.deliver or target.channel or "").strip().lower()
        if token == "none":
            return None
        if token == "origin":
            return getattr(job, "origin", None) or getattr(job, "delivery", None)
        return target

    def _can_deliver(self, delivery: "DeliveryTarget") -> bool:
        """Whether there is a delivery target to dispatch or queue."""
        return delivery is not None

    async def _dispatch_delivery(
        self, delivery: "DeliveryTarget", text: str, authored_by: str = "agent",
        *, job: Optional["ScheduleJob"] = None, lane: str = "result",
        incident_state: Optional[Dict[str, Any]] = None,
        handoff_key: Optional[str] = None, notice_result: Optional[JobResult] = None,
    ) -> bool | _QueuedDelivery:
        """Return a synchronous outcome or the ID of a queued delivery."""
        # Replay uses the same durable key in every process, including the
        # gateway, which normally has a direct delivery handler.
        if self._deliver is not None and handoff_key is None:
            kwargs = {}
            if authored_by != "agent":
                try:
                    if "authored_by" in inspect.signature(self._deliver).parameters:
                        kwargs["authored_by"] = authored_by
                except (TypeError, ValueError):  # pragma: no cover - builtins
                    pass
            result = self._deliver(delivery, text, **kwargs)
            if inspect.isawaitable(result):
                result = await result
            return result is not False
        from ._delivery_handoff import ScheduledDeliveryHandoff
        from ._standalone_sender import resolve_standalone_sender
        from ..gateway.port_utils import resolve_state_dir, state_lock

        channel = getattr(delivery, "channel", "")
        if not channel:
            raise RuntimeError("no live adapter and no standalone sender for an empty channel")

        # The scheduler stamps last_run_at when it claims an occurrence. Include
        # the lane so an operational notice never replaces a result from that run.
        occurrence = getattr(job, "last_run_at", None)
        key = handoff_key or (
            f"{job.id}:{occurrence!r}:{lane}" if occurrence is not None else uuid.uuid4().hex
        )
        state_dir = resolve_state_dir()
        handoff = ScheduledDeliveryHandoff(state_dir)
        fresh = handoff_key is None and occurrence is None
        claim = _fresh_delivery_claim.get()
        if handoff_key is None and claim is not None and claim[0] is job:
            fresh = key not in claim[1]
            claim[1].add(key)
        status_error = None
        try:
            status = await asyncio.to_thread(handoff.status, key)
        except (sqlite3.Error, OSError) as exc:
            if not fresh:
                raise
            status = None
            status_error = exc
        if status is None:
            lock = state_lock(state_dir).get_lock_info() if state_dir.is_dir() else None
            if handoff_key is None and not await asyncio.to_thread(handoff.gateway_owns, lock, channel):
                sender = resolve_standalone_sender(channel)
                if sender is not None:
                    result = sender(delivery, text)
                    if inspect.isawaitable(result):  # plugin senders may be sync (#6099)
                        result = await result
                    return result is not False
            if job is not None and lane != "result":
                notice = {
                    "target": delivery.to_dict(), "text": text,
                    "authored_by": authored_by,
                }
                if not self._commit_incident(job, incident_state, handoff_key=key, notice=notice):
                    return False
            if status_error is not None:
                raise status_error
            enqueue = asyncio.to_thread(handoff.enqueue, key, delivery, text, authored_by)
            if notice_result is None:
                status = await enqueue
            else:
                task = asyncio.create_task(enqueue)
                try:
                    status = await asyncio.shield(task)
                except asyncio.CancelledError:
                    # A cancelled await cannot stop the SQLite transaction.
                    joined = asyncio.gather(task, return_exceptions=True)
                    while not joined.done():
                        try:
                            await asyncio.shield(joined)
                        except asyncio.CancelledError:
                            continue
                    saved = joined.result()[0]
                    if isinstance(saved, str):
                        notice_result.delivery_handoff_id = key
                        notice_result.delivery_queued = saved in ("pending", "claimed")
                    raise
        if notice_result is not None and status is not None:
            notice_result.delivery_handoff_id = key
            notice_result.delivery_queued = status in ("pending", "claimed")
        if status in ("pending", "claimed"):
            logger.info("Queued scheduled delivery %s for gateway channel %s", key, channel)
            return _QueuedDelivery(key)
        return status == "delivered"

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
        record = _IncidentRecord(
            status=result.status,
            error=_compact_incident_error(result.error),
            job_id=getattr(job, "id", "") or "",
            job_name=getattr(job, "name", "") or "",
            timestamp=time.time(),
        )
        try:
            incident = tracker.observe(record, state)
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Incident tracking failed for job '%s': %s", job.id, e)
            return None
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
        *, handoff_key: Optional[str] = None, expected_handoff: Optional[str] = None,
        notice: Optional[Dict[str, Any]] = None, outcome: Optional[str] = None,
    ) -> bool:
        """Stage an asynchronous notice or persist its incident transition."""
        store = self._state_store()
        if store is None or (handoff_key and getattr(job, "delete_after_run", False)):
            return True
        if pending_state is None and handoff_key is None and expected_handoff is None:
            return True
        current = self._get_job_state(job)
        current_key = (current.get("incident_handoff") or {}).get("key")
        if expected_handoff is not None:
            if current_key != expected_handoff:
                return False
        elif current_key is not None and current_key != handoff_key:
            return False
        merged = dict(current)
        transition = (
            {key: pending_state[key] for key in ("incident", "consecutive") if key in pending_state}
            if pending_state is not None else None
        )
        if handoff_key is not None:
            merged["incident_handoff"] = {
                "key": handoff_key, "transition": transition, "notice": notice,
            }
        elif transition is not None:
            merged.pop("incident", None)
            merged.pop("consecutive", None)
            merged.update(transition)
        if expected_handoff is not None:
            merged.pop("incident_handoff", None)
            observations = current.get("incident_observations", [])
            if observations and observations[0]["key"] == expected_handoff:
                event = observations[0]
                if outcome == "failed" and event["lane"] == "recovery":
                    # A definite failure may be retried as a distinct attempt.
                    retry = {**event, "key": f"{job.id}:deferred:{uuid.uuid4().hex}"}
                    merged["incident_observations"] = [retry, *observations[1:]]
                elif len(observations) == 1:
                    merged.pop("incident_observations", None)
                else:
                    merged["incident_observations"] = observations[1:]
        if merged == current and handoff_key is None:
            return True
        try:
            compare_and_set = getattr(store, "compare_and_set_state", None)
            if callable(compare_and_set):
                return compare_and_set(job.id, current, merged)
            store.set_state(job.id, merged)
            if handoff_key is not None:
                recorded = store.get_state(job.id).get("incident_handoff")
                if recorded != merged["incident_handoff"]:
                    logger.warning("Could not stage incident delivery for job '%s'", job.id)
                    return False
        except Exception as e:  # pragma: no cover - defensive
            logger.warning("Could not persist incident state for job '%s': %s", job.id, e)
            return False
        return True

    async def _reconcile_incident_handoff(self, job: "ScheduleJob") -> bool:
        """Return whether the scheduler may send another incident notice."""
        state = self._get_job_state(job)
        pending = state.get("incident_handoff")
        if pending is None:
            return True
        from praisonaiagents.scheduler.models import DeliveryTarget
        from ._delivery_handoff import ScheduledDeliveryHandoff
        from ..gateway.port_utils import resolve_state_dir

        handoff = ScheduledDeliveryHandoff(resolve_state_dir())
        key = pending["key"]
        try:
            outcome = await asyncio.to_thread(handoff.status, key)
            notice = pending.get("notice")
            if outcome is None and notice is not None:
                # The original enqueue may have failed after the notice was staged.
                outcome = await asyncio.to_thread(
                    handoff.enqueue, key, DeliveryTarget.from_dict(notice["target"]),
                    notice["text"], notice["authored_by"],
                )
            observations = state.get("incident_observations", [])
            if outcome == "pending" and notice is not None and observations and observations[0]["key"] == key:
                outcome = await self._send_deferred_standalone(handoff, key, notice["target"]["channel"])
        except Exception:
            logger.warning("Could not reconcile incident delivery for job '%s'", job.id, exc_info=True)
            return False
        if outcome in ("pending", "claimed"):
            return False
        # A confirmed failure leaves the notice eligible for retry. An unknown
        # send may have landed, so consume it without a second send.
        transition = pending["transition"] if outcome in ("delivered", "unknown") else None
        committed = self._commit_incident(job, transition, expected_handoff=key, outcome=outcome)
        if outcome == "failed" and observations and observations[0]["key"] == key:
            return False  # Wait for the next poll before attempting a deferred retry.
        return committed

    async def _send_deferred_standalone(self, handoff: Any, key: str, channel: str) -> str:
        from ._standalone_sender import _StandaloneSendNotConfigured, resolve_standalone_sender
        from ..gateway.port_utils import state_lock

        lock = state_lock(handoff.path.parent.parent).get_lock_info()
        if await asyncio.to_thread(handoff.gateway_owns, lock, channel):
            return "pending"
        sender = resolve_standalone_sender(channel)
        if sender is None:
            return "pending"
        claim = asyncio.create_task(asyncio.to_thread(handoff.claim_standalone, key))
        try:
            entry = await asyncio.shield(claim)
        except asyncio.CancelledError:
            joined = asyncio.gather(claim, return_exceptions=True)
            while not joined.done():
                try:
                    await asyncio.shield(joined)
                except asyncio.CancelledError:
                    continue
            entry = joined.result()[0]
            if entry is not None and not isinstance(entry, BaseException):
                await asyncio.to_thread(handoff.release_unattempted_claim, key)
            raise
        if entry is None:
            return await asyncio.to_thread(handoff.status, key) or "pending"

        async def send():
            response = await asyncio.to_thread(sender, entry.target, entry.text)
            return await response if inspect.isawaitable(response) else response

        status = "unknown"
        try:
            delivered = await asyncio.wait_for(send(), timeout=30)
            status = "delivered" if delivered is not False else "failed"
        except _StandaloneSendNotConfigured as exc:
            status = "pending"
            logger.info("Standalone incident delivery %s is waiting for configuration: %s", key, exc)
        except Exception:
            logger.warning("Standalone incident delivery %s ended without confirmation", key, exc_info=True)
        finally:
            if status == "pending":
                await asyncio.shield(asyncio.to_thread(handoff.release_unattempted_claim, key))
            else:
                await asyncio.shield(asyncio.to_thread(handoff.settle, key, status))
        return status

    def _save_incident_observations(
        self, job: "ScheduleJob", prior: List[Dict[str, Any]], observations: List[Dict[str, Any]],
    ) -> bool:
        store = self._state_store()
        if store is None or getattr(job, "delete_after_run", False):
            return False
        current = self._get_job_state(job)
        if current.get("incident_observations", []) != prior:
            return False
        state = dict(current)
        if observations:
            state["incident_observations"] = observations
        else:
            state.pop("incident_observations", None)
        try:
            compare_and_set = getattr(store, "compare_and_set_state", None)
            if callable(compare_and_set):
                return compare_and_set(job.id, current, state)
            store.set_state(job.id, state)
            if store.get_state(job.id).get("incident_observations", []) == observations:
                return True
        except Exception:
            logger.debug("Could not update incident observations", exc_info=True)
        logger.warning("Could not preserve incident observations for job '%s'", job.id)
        return False

    def _defer_incident_observation(
        self, job: "ScheduleJob", result: JobResult, lane: str, held_until: Optional[float],
    ) -> None:
        from praisonaiagents.scheduler.incidents import error_signature

        error = _compact_incident_error(result.error)
        observation = {"lane": lane, "error": error, "held_until": held_until}
        key = f"{job.id}:deferred:{uuid.uuid4().hex}"
        item = {**observation, "key": key}
        for _ in range(3):
            state = self._get_job_state(job)
            observations = state.get("incident_observations", [])
            if not observations and lane == "failure":
                transition = state.get("incident_handoff", {}).get("transition") or {}
                incident = transition.get("incident") or {}
                if incident.get("state") == "alerted" and incident.get("signature") == error_signature(error or ""):
                    return
            if lane != "failure" and observations and all(
                observations[-1].get(field) == value for field, value in observation.items()
            ):
                if lane == "hold":
                    result.delivery_handoff_id = observations[-1]["key"]
                return
            if self._save_incident_observations(job, observations, [*observations, item]):
                if lane != "recovery":
                    result.delivery_handoff_id = key
                return
            if self._get_job_state(job) == state:
                break  # Persistent write error rather than a competing update.
        logger.warning("Could not defer %s notice for job '%s'", lane, job.id)

    async def _replay_idle_incidents(self) -> None:
        store = self._state_store()
        list_jobs = getattr(store, "list", None)
        if self._run_policy is None or not self._run_policy.deliver_on_failure or not callable(list_jobs):
            return
        now = time.time()
        for job in list_jobs():
            if getattr(job, "_lease_until", 0.0) > now:
                continue
            state = self._get_job_state(job)
            if state.get("incident_handoff") or state.get("incident_observations"):
                await self._replay_incident_observations(job)

    async def _replay_incident_observations(self, job: "ScheduleJob") -> bool:
        """Reconcile and replay stored observations in execution order."""
        while await self._reconcile_incident_handoff(job):
            observations = self._get_job_state(job).get("incident_observations", [])
            if not observations:
                return True
            event = observations[0]
            kind = event["lane"]
            previous = JobResult(
                job=job, status="succeeded" if kind == "recovery" else "failed",
                error=event["error"],
            )
            if kind == "recovery":
                await self._maybe_deliver_recovery(job, previous, deferred_key=event["key"])
            elif kind == "hold":
                await self._maybe_deliver_hold(
                    job, previous, event["held_until"], deferred_key=event["key"],
                )
            else:
                await self._maybe_deliver_failure(job, previous, deferred_key=event["key"])
            if previous.delivery_queued:
                await self._reconcile_incident_handoff(job)
                return False
            if previous.delivery_error and not previous.delivery_handoff_id:
                return False
            if not self._save_incident_observations(job, observations, observations[1:]):
                return False
        return False

    async def _prepare_incident_notice(
        self, job: "ScheduleJob", result: JobResult, lane: str,
        held_until: Optional[float] = None,
    ) -> bool:
        if await self._replay_incident_observations(job):
            return True
        self._defer_incident_observation(job, result, lane, held_until)
        return False

    async def _maybe_deliver_recovery(
        self, job: "ScheduleJob", result: JobResult, *, deferred_key: Optional[str] = None,
    ) -> None:
        """On a success that closes an open incident, send one recovery note.

        No-op unless failure delivery is enabled (the recovery note is the
        mirror of the failure alert). The incident transition is committed to
        durable state **only after** the recovery note is delivered, so a failed
        send leaves the incident alerted and a later success retries the note.
        """
        if self._run_policy is None or not self._run_policy.deliver_on_failure:
            return
        if deferred_key is None and not await self._prepare_incident_notice(job, result, "recovery"):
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
            outcome = await self._dispatch_delivery(
                delivery, summary, authored_by="external", job=job, lane="recovery",
                incident_state=pending, handoff_key=deferred_key, notice_result=result,
            )
            if outcome is True:
                self._commit_incident(job, pending)
                logger.info("Delivered recovery note for job '%s'", job.id)
            elif outcome is False:
                result.delivery_error = "recovery-note delivery did not complete"
                logger.warning(
                    "Recovery-note delivery did not complete for job '%s'; "
                    "leaving incident open to retry", job.id,
                )
        except Exception as e:  # pragma: no cover - defensive
            result.delivery_error = str(e)
            logger.warning(
                "Recovery-note delivery failed for job '%s': %s", job.id, e,
            )

    async def _maybe_deliver_failure(
        self, job: "ScheduleJob", result: JobResult, *, deferred_key: Optional[str] = None,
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
        if deferred_key is None and not await self._prepare_incident_notice(job, result, "failure"):
            return
        # Latch through the incident brain when durable state is available;
        # deliver only when a fresh alert is due. When no state store backs the
        # executor, ``_observe_incident`` returns ``None`` and we fall through
        # to the prior stateless send so failure alerting still works.
        pending: Optional[Dict[str, Any]] = None
        observed = self._observe_incident(job, result)
        if observed is not None:
            incident, pending = observed
            if incident is None or getattr(incident, "state", None) != "alerted":
                # Sub-threshold blip or already-alerted repeat: no alert due.
                # Still commit the advanced counters so the threshold tracks.
                self._commit_incident(job, pending)
                return
        summary = (
            f"⚠️ Scheduled job '{getattr(job, 'name', job.id)}' failed: "
            f"{_compact_incident_error(result.error) or 'unknown error'}"
        )
        try:
            outcome = await self._dispatch_delivery(
                delivery, summary, authored_by="external", job=job, lane="failure",
                incident_state=pending, handoff_key=deferred_key, notice_result=result,
            )
            if outcome is True:
                result.delivered = True
                self._commit_incident(job, pending)
                logger.info("Delivered failure summary for job '%s'", job.id)
            elif outcome is False:
                result.delivery_error = (
                    f"failure-summary delivery to {delivery.channel}:"
                    f"{delivery.channel_id} did not complete"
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
