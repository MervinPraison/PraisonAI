"""
Goal-loop mixin for the Agent class.

Provides the goal-gated autonomous loop surface as a mixin so ``agent.py`` stays
lean. The completion judge (:func:`~praisonaiagents.goal.judge.judge_goal`)
gates the tool-using ``run_autonomous`` loop against the agent's stated goal.

Off by default: when ``self._goal_state`` is ``None`` the autonomous loop is
byte-for-byte unchanged. Set it via :meth:`GoalLoopMixin.run_goal` (or the
``goal=``/``goal_criteria=`` params on ``start``).
"""

from datetime import datetime, timezone
from typing import Any, Optional, Tuple, TYPE_CHECKING

from praisonaiagents._logging import get_logger


if TYPE_CHECKING:
    from .models import GoalCriteria, GoalState

logger = get_logger(__name__)

# Fail-open safety valve: after this many consecutive unparseable judge
# responses, auto-pause so a weak judge cannot silently burn the whole budget.
_MAX_CONSECUTIVE_PARSE_FAILURES = 3


class GoalLoopMixin:
    """Goal-gated autonomous loop helpers for :class:`Agent`."""

    # -- state -----------------------------------------------------------------

    def _init_goal_state(self) -> None:
        """Initialise goal-loop attributes (default: disabled)."""
        self._goal_state: Optional["GoalState"] = None
        self._goal_judge_model: Optional[str] = None

    # -- persistence -----------------------------------------------------------

    def _goal_state_key(self) -> str:
        session_id = getattr(self, "_session_id", None) or getattr(
            self, "session_id", None
        ) or "default"
        return f"goal:{session_id}"

    def _persist_goal_state(self, *, required: bool = False) -> None:
        """Persist goal state, requiring confirmation for a new deadline."""
        state = getattr(self, "_goal_state", None)
        if state is None:
            return
        store = getattr(self, "_session_store", None) or getattr(
            self, "session_store", None
        )
        if store is None:
            if required:
                raise RuntimeError("deadline_utc requires session persistence. Configure a memory session_id.")
            return
        if required and not callable(getattr(store, "get_session_strict", None)):
            raise RuntimeError("deadline_utc requires storage with strict session reads")
        try:
            saved = store.update_session_metadata(
                self._goal_state_key().split(":", 1)[1],
                goal_state=state.to_dict(),
            )
            if required and saved is not True:
                raise OSError("Session metadata write was not confirmed")
        except Exception as exc:
            if required:
                raise RuntimeError("Could not persist goal deadline") from exc
            logger.debug("Persisting goal state failed: %s", exc)

    def _ensure_goal_session_store(self, *, required: bool = False) -> None:
        """Resolve session storage before accessing goal metadata."""
        if required:
            # Generic history initialisation may repair malformed files. A
            # durable resume must validate the saved deadline before that.
            if (
                getattr(self, "_session_store", None) is None
                and getattr(self, "session_store", None) is None
                and getattr(self, "_session_id", None) is not None
                and getattr(self, "_db", None) is None
            ):
                from ..session import get_default_session_store

                self._session_store = get_default_session_store()
            return
        init_store = getattr(self, "_init_session_store", None)
        if init_store is not None:
            try:
                init_store()
            except Exception as exc:  # pragma: no cover - best-effort
                logger.debug("Initialising session store failed: %s", exc)

    def _load_goal_state(self, *, required: bool = False) -> Optional["GoalState"]:
        """Load a persisted GoalState from the session store, if any."""
        self._ensure_goal_session_store(required=required)
        store = getattr(self, "_session_store", None) or getattr(
            self, "session_store", None
        )
        if store is None:
            if required:
                raise RuntimeError("deadline_utc requires session persistence. Configure a memory session_id.")
            return None
        try:
            read_session = store.get_session_strict if required else store.get_session
            session = read_session(self._goal_state_key().split(":", 1)[1])
            data = getattr(session, "metadata", {}).get("goal_state")
        except Exception as exc:
            if required:
                raise RuntimeError("Could not read goal state before setting a deadline") from exc
            logger.debug("Loading goal state failed: %s", exc)
            return None
        if data is None or (not required and not data):
            return None
        if required and (not isinstance(data, dict) or not isinstance(data.get("goal"), str)):
            raise RuntimeError("Could not read goal state. The saved goal state is invalid.")
        from .models import GoalState

        self._goal_state = GoalState.from_dict(data)
        return self._goal_state

    # -- judge gate ------------------------------------------------------------

    def _goal_continuation_prompt(self, state: "GoalState") -> str:
        """Return a self-contained continuation nudge.

        Restates the goal (and acceptance criteria, if any) so the loop keeps
        working even when history-clearing configs (``clear_context=True``)
        strip the earlier turns, which would otherwise leave the model with no
        idea what task to continue.
        """
        reason = state.last_reason or "the goal is not yet met"
        lines = [
            "The goal is not complete yet. Keep working with your tools until "
            "the acceptance criteria are met.",
            f"GOAL: {state.goal}",
        ]
        criteria = state.criteria
        if criteria is not None:
            if criteria.outcome:
                lines.append(f"DEFINITION OF DONE: {criteria.outcome}")
            if criteria.verification:
                lines.append(f"VERIFICATION: {criteria.verification}")
            if criteria.constraints:
                lines.append(
                    "CONSTRAINTS (never violate): "
                    + "; ".join(criteria.constraints)
                )
        lines.append(f"Reason it is not done yet: {reason}")
        return "\n".join(lines)

    def _expire_goal_gate(self, state: "GoalState") -> Optional[Tuple[str, str]]:
        if state.deadline_utc is None:
            return None
        if datetime.now(timezone.utc) < self._parse_goal_deadline(state.deadline_utc):
            return None
        state.status = "expired"
        self._persist_goal_state()
        return "timeout", "Goal deadline expired"

    def _goal_gate(self, response: str) -> Optional[Tuple[str, str]]:
        """Evaluate the goal judge after an autonomous iteration.

        Returns:
            ``None`` when no goal loop is active (caller falls through to the
            existing heuristics), otherwise a ``(outcome, reason)`` tuple where
            outcome is one of:
              - ``"done"``          → goal met, stop with success
              - ``"budget_paused"`` → budget exhausted, recoverable pause
              - ``"timeout"``       → deadline reached, terminal partial result
              - ``"continue"``      → run another iteration with a nudge
        """
        state = getattr(self, "_goal_state", None)
        if state is None or state.status != "active":
            return None
        if expired := self._expire_goal_gate(state):
            return expired

        # Executable verification: run configured hooks and gate on the result.
        # A failing BLOCKING hook short-circuits to "continue" WITHOUT spending
        # a judge call. Passing/non-blocking results become authoritative
        # evidence in the judge prompt.
        verification_block: Optional[str] = None
        if getattr(self, "_verification_hooks", None):
            results = self._run_verification_hooks()
            self._last_verification_results = results
            self._record_verification_journal(results)
            if expired := self._expire_goal_gate(state):
                return expired
            verification_block = self._verification_summary_tail(results)
            blocking_failed = [
                r for r in results
                if r.get("blocking", True) and not r.get("success")
            ]
            if blocking_failed:
                state.turns_used += 1
                state.last_verdict = "continue"
                # Carry the failing hooks' captured stdout/stderr into the
                # continuation prompt so the next turn has the diagnostics
                # needed to repair the failure (not just a bare label).
                failure_detail = self._verification_summary_tail(blocking_failed)
                reason = "verification gate failed"
                if failure_detail:
                    reason = f"{reason}:\n{failure_detail}"
                state.last_reason = reason
                if state.turns_used >= state.max_turns:
                    state.status = "paused"
                    self._persist_goal_state()
                    return "budget_paused", reason
                self._persist_goal_state()
                return "continue", reason

        from .judge import judge_goal, _tail  # lazy: goal loop is opt-in

        state.turns_used += 1
        verdict, reason = judge_goal(
            state,
            _tail(response),
            judge_model=getattr(self, "_goal_judge_model", None),
            verification_block=verification_block,
        )
        if expired := self._expire_goal_gate(state):
            return expired
        state.last_verdict, state.last_reason = verdict, reason

        # Track consecutive judge parse failures; auto-pause a wedged judge.
        if reason == "judge response unparseable":
            state.consecutive_parse_failures += 1
        else:
            state.consecutive_parse_failures = 0

        if verdict == "done":
            state.status = "done"
            self._persist_goal_state()
            return "done", reason

        if state.consecutive_parse_failures >= _MAX_CONSECUTIVE_PARSE_FAILURES:
            state.status = "paused"
            self._persist_goal_state()
            return "budget_paused", "judge repeatedly unparseable"

        if state.turns_used >= state.max_turns:
            state.status = "paused"
            self._persist_goal_state()
            return "budget_paused", reason

        self._persist_goal_state()
        return "continue", reason

    async def _goal_gate_async(self, response: str) -> Optional[Tuple[str, str]]:
        """Async counterpart of :meth:`_goal_gate`.

        Both the configured verification hooks (which may shell out) and the
        completion judge's ``litellm.completion(...)`` call are blocking I/O, so
        the whole gate is offloaded to a worker thread. Mirrors
        ``_verification_gate_async``'s existing pattern for the same reason: a
        slow judge/hook must never stall the event loop shared by other
        concurrent agents.

        Cancellation safety: the gate mutates shared goal state
        (``_goal_state``, verdict counters, journal, persisted metadata). A bare
        ``asyncio.to_thread`` worker keeps running after the awaiting coroutine
        is cancelled, so its late writes could race with ``run_goal_async``'s
        teardown (which nulls ``_goal_state``) or a subsequent run reusing the
        same agent. We therefore join the worker before propagating the
        cancellation, guaranteeing the gate finishes against the goal state it
        started on and no orphaned thread mutates a newer run.
        """
        state = getattr(self, "_goal_state", None)
        if state is None or state.status != "active":
            return None
        import asyncio
        task = asyncio.ensure_future(asyncio.to_thread(self._goal_gate, response))
        try:
            return await task
        except asyncio.CancelledError:
            # Let the in-flight gate finish so its state mutations complete
            # before run_goal_async's finally clears _goal_state, then re-raise.
            try:
                await asyncio.shield(task)
            except Exception:
                logger.debug(
                    "Goal gate failed while the run was being cancelled",
                    exc_info=True,
                )
            raise

    # -- public API ------------------------------------------------------------

    def _resume_or_new_goal_state(
        self,
        goal: str,
        criteria: Optional["GoalCriteria"],
        max_turns: int,
        resume: bool,
        *,
        require_persistence: bool = False,
    ) -> "GoalState":
        """Resume a persisted paused/active state for the same goal, else start fresh.

        A saved ``active`` state means the previous process died mid-run, so
        it is resumed like a ``paused`` one.
        """
        from .models import GoalState

        if resume:
            saved = self._load_goal_state(required=require_persistence)
            if saved and saved.goal == goal and saved.status == "expired":
                self._goal_state = saved
                return saved
            if (
                saved is not None
                and saved.status in ("paused", "active")
                and saved.goal == goal
            ):
                # Resume the paused run in place (keep turns_used/verdict).
                saved.status = "active"
                if criteria is not None:
                    saved.criteria = criteria
                saved.max_turns = max_turns
                saved.consecutive_parse_failures = 0
                self._goal_state = saved
                return saved
        state = GoalState(goal=goal, criteria=criteria, max_turns=max_turns)
        self._goal_state = state
        return state

    @staticmethod
    def _parse_goal_deadline(value: str) -> datetime:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if parsed.utcoffset() is None:
                raise ValueError("time zone is missing")
            return parsed.astimezone(timezone.utc)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("deadline_utc must be an ISO 8601 timestamp with a time zone") from exc

    def _prepare_goal_run(
        self,
        goal: str,
        criteria: Optional["GoalCriteria"],
        max_turns: int,
        resume: bool,
        deadline_utc: Optional[str],
    ) -> Optional[datetime]:
        deadline = self._parse_goal_deadline(deadline_utc) if deadline_utc is not None else None
        self._ensure_goal_autonomy()
        try:
            state = self._resume_or_new_goal_state(
                goal, criteria, max_turns, resume, require_persistence=deadline is not None
            )
            if state.deadline_utc is not None:
                saved = self._parse_goal_deadline(state.deadline_utc)
                if deadline is not None and deadline != saved:
                    raise ValueError(
                        "A resumed goal keeps its deadline. Use resume=False to start a new run."
                    )
                return saved
            if deadline is not None:
                state.deadline_utc = deadline.isoformat().replace("+00:00", "Z")
                self._ensure_goal_session_store(required=True)
                self._persist_goal_state(required=True)
        except (ValueError, RuntimeError):
            self._goal_state = None
            raise
        return deadline

    def _apply_goal_deadline(self, deadline: Optional[datetime], kwargs: dict):
        if deadline is None:
            return None
        state = self._goal_state
        now = datetime.now(timezone.utc)
        remaining = (deadline - now).total_seconds()
        if state.status != "expired" and remaining > 0:
            timeout = kwargs.get("timeout_seconds")
            kwargs["timeout_seconds"] = min(remaining, timeout) if timeout and timeout > 0 else remaining
            return None
        from ..agent.autonomy import AutonomyResult

        state.status = "expired"
        return AutonomyResult(
            success=False,
            output="Goal deadline expired",
            completion_reason="timeout",
            started_at=now.isoformat().replace("+00:00", "Z"),
            metadata={"deadline_utc": state.deadline_utc},
        )

    def _finish_goal_run(self, deadline: Optional[datetime], result):
        state = self._goal_state
        if deadline is not None and state.status != "done" and (
            state.status == "expired" or datetime.now(timezone.utc) >= deadline
        ):
            state.status = "expired"
            result.success = False
            result.completion_reason = "timeout"
            result.metadata = {
                **(result.metadata or {}), "deadline_utc": state.deadline_utc,
            }
        return result

    def run_goal(
        self,
        task: str,
        goal: str,
        *,
        criteria: Optional["GoalCriteria"] = None,
        max_turns: int = 20,
        judge_model: Optional[str] = None,
        resume: bool = True,
        deadline_utc: Optional[str] = None,
        **kwargs: Any,
    ):
        """Run a goal-gated autonomous loop.

        Loops with tools; after each iteration an independent completion judge
        evaluates the run against the goal's acceptance criteria. Stops on
        ``done``; pauses recoverably when ``max_turns`` is reached.

        Args:
            task: The task/prompt to execute.
            goal: The goal text.
            criteria: Optional structured :class:`GoalCriteria`.
            max_turns: Judged iterations before a recoverable pause.
            judge_model: Independent judge model (defaults to gpt-6-luna).
            resume: When ``True`` (default), a previously persisted ``paused``
                (or crashed, still ``active``) run for the same goal is resumed (turns are not reset) instead
                of restarting at ``turns_used=0``.
            deadline_utc: Optional ISO 8601 deadline with a time zone. Requires
                session storage that supports confirmed metadata writes and
                strict reads. Supply the same deadline on resume to require
                a fresh storage read. A resumed goal with a saved deadline
                cannot change it. Use ``resume=False`` to start a new run.
                The deadline caps dispatch and reporting but cannot interrupt
                an in-flight judge, external tool, or provider on its own.
            **kwargs: Passed to ``run_autonomous``. A positive ``timeout_seconds``
                remains a per-call limit, capped by any remaining goal deadline.

        Returns:
            :class:`~praisonaiagents.agent.autonomy.AutonomyResult`.
        """
        deadline = self._prepare_goal_run(goal, criteria, max_turns, resume, deadline_utc)
        self._goal_judge_model = judge_model
        try:
            expired = self._apply_goal_deadline(deadline, kwargs)
            if expired is not None:
                return expired
            return self._finish_goal_run(deadline, self.run_autonomous(task, **kwargs))
        finally:
            # Persist a terminal/paused state before clearing so a later call
            # can resume it; do not clobber the store on the way out.
            self._persist_goal_state()
            self._goal_state = None
            self._goal_judge_model = None

    def _ensure_goal_autonomy(self) -> None:
        """Enable an iterative autonomy loop for goal runs if not already on."""
        if not getattr(self, "autonomy_enabled", False):
            self._init_autonomy({
                "level": "full_auto",
                "mode": "iterative",
                # Re-initialising resets the hooks, so carry the existing ones.
                "verification_hooks": getattr(self, "_verification_hooks", None),
            })

    async def run_goal_async(
        self,
        task: str,
        goal: str,
        *,
        criteria: Optional["GoalCriteria"] = None,
        max_turns: int = 20,
        judge_model: Optional[str] = None,
        resume: bool = True,
        deadline_utc: Optional[str] = None,
        **kwargs: Any,
    ):
        """Async variant of :meth:`run_goal`."""
        deadline = self._prepare_goal_run(goal, criteria, max_turns, resume, deadline_utc)
        self._goal_judge_model = judge_model
        try:
            expired = self._apply_goal_deadline(deadline, kwargs)
            if expired is not None:
                return expired
            result = await self.run_autonomous_async(task, **kwargs)
            return self._finish_goal_run(deadline, result)
        finally:
            self._persist_goal_state()
            self._goal_state = None
            self._goal_judge_model = None
