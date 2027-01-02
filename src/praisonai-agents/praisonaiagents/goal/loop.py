"""
Goal-loop mixin for the Agent class.

Provides the goal-gated autonomous loop surface as a mixin so ``agent.py`` stays
lean. The completion judge (:func:`~praisonaiagents.goal.judge.judge_goal`)
gates the tool-using ``run_autonomous`` loop against the agent's stated goal.

Off by default: when ``self._goal_state`` is ``None`` the autonomous loop is
byte-for-byte unchanged. Set it via :meth:`GoalLoopMixin.run_goal` (or the
``goal=``/``goal_criteria=`` params on ``start``).
"""

from contextlib import suppress
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple, Union, TYPE_CHECKING

from praisonaiagents._logging import get_logger
from praisonaiagents.errors import BudgetExceededError, PraisonAIError


if TYPE_CHECKING:
    from ..agent.autonomy import AutonomyResult
    from .models import GoalCriteria, GoalState

logger = get_logger(__name__)


class _GoalResumeError(RuntimeError, PraisonAIError):
    """An existing goal checkpoint could not be read safely."""


def _goal_resume_failure(exc: _GoalResumeError) -> "AutonomyResult":
    from ..agent.autonomy import AutonomyResult

    logger.warning("Goal resume stopped: %s", exc.__cause__ or exc)
    return AutonomyResult(
        success=False,
        output="Could not read saved goal state. Retry the resume.",
        completion_reason="error",
        error=str(exc.__cause__ or exc),
    )


# Fail-open safety valve: after this many consecutive unparseable judge
# responses, auto-pause so a weak judge cannot silently burn the whole budget.
_MAX_CONSECUTIVE_PARSE_FAILURES = 3


def _parse_deadline(value: Any) -> datetime:
    """Return ``value`` (aware datetime or ISO 8601 string) as a UTC datetime.

    Raises:
        ValueError: If it cannot be parsed or has no time zone.
    """
    parsed = value
    try:
        if isinstance(value, str):
            # Python 3.10 cannot parse a final "Z".
            parsed = datetime.fromisoformat(
                value[:-1] + "+00:00" if value.endswith("Z") else value
            )
        if isinstance(parsed, datetime) and parsed.utcoffset() is not None:
            return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid goal deadline {value!r}: {exc}") from exc
    raise ValueError(
        f"Invalid goal deadline {value!r}: use a datetime with a time zone, or an "
        "ISO 8601 string with an offset or 'Z', such as '2030-01-31T17:00:00Z'"
    )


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

    def _persist_goal_state(self) -> None:
        """Persist the current GoalState into the session store, if available."""
        state = getattr(self, "_goal_state", None)
        if state is None:
            return
        store = getattr(self, "_session_store", None) or getattr(
            self, "session_store", None
        )
        if store is None:
            return
        try:
            store.update_session_metadata(
                self._goal_state_key().split(":", 1)[1],
                goal_state=state.to_dict(),
            )
        except Exception as exc:  # pragma: no cover - persistence is best-effort
            logger.debug("Persisting goal state failed: %s", exc)

    def _ensure_goal_session_store(self) -> None:
        """Create the session store now instead of on the first chat()."""
        init_store = getattr(self, "_init_session_store", None)
        if init_store is not None:
            try:
                init_store()
            except Exception as exc:  # pragma: no cover - best-effort
                logger.debug("Initialising session store failed: %s", exc)

    async def _aensure_goal_session_store(self) -> None:
        """Finish lazy history restoration before propagating cancellation."""
        import asyncio

        pending = asyncio.create_task(asyncio.to_thread(self._ensure_goal_session_store))
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Initialization can restore chat_history and mutate the session
            # store reference. A cancelled caller must not race those writes.
            while not pending.done():
                try:
                    await asyncio.shield(pending)
                except asyncio.CancelledError:
                    continue
            pending.result()
            raise

    def _goal_checkpoint_source(self) -> Tuple[Any, str]:
        store = getattr(self, "_session_store", None) or getattr(
            self, "session_store", None
        )
        if (
            store is None
            and getattr(self, "_session_id", None) is not None
            and getattr(self, "_db", None) is None
        ):
            raise _GoalResumeError("Saved goal checkpoint is unreadable")
        return store, self._goal_state_key().split(":", 1)[1]

    def _load_goal_state(self) -> Optional["GoalState"]:
        """Load a persisted GoalState, initializing the lazy session first."""
        self._ensure_goal_session_store()
        return self._read_goal_state(*self._goal_checkpoint_source())

    @staticmethod
    def _read_goal_state(store: Any, session_id: str) -> Optional["GoalState"]:
        """Read a checkpoint using only the captured store and session ID."""
        if store is None:
            return None
        try:
            from ..session.protocols import StrictSessionReadProtocol

            try:
                from sqlite3 import OperationalError
            except ImportError:
                retry_errors: tuple[type[Exception], ...] = (OSError,)
            else:
                retry_errors = (OSError, OperationalError)
            read = (
                store.get_session_strict if isinstance(store, StrictSessionReadProtocol)
                else getattr(store, "get_session", None)
            )
            if not callable(read):
                return None
            try:
                session = read(session_id)
            except retry_errors:
                session = read(session_id)
            data = getattr(session, "metadata", {}).get("goal_state")
            if not data:
                return None
            from .models import GoalState

            return GoalState.from_dict(data)
        except Exception as exc:
            raise _GoalResumeError("Saved goal checkpoint is unreadable") from exc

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

    def _goal_gate(self, response: str) -> Optional[Tuple[str, str]]:
        """Evaluate the goal judge after an autonomous iteration.

        Returns:
            ``None`` when no goal loop is active (caller falls through to the
            existing heuristics), otherwise a ``(outcome, reason)`` tuple where
            outcome is one of:
              - ``"done"``          → goal met, stop with success
              - ``"budget_paused"`` → budget exhausted, recoverable pause
              - ``"continue"``      → run another iteration with a nudge
        """
        state = getattr(self, "_goal_state", None)
        if state is None or state.status != "active":
            return None

        # Executable verification: run configured hooks and gate on the result.
        # A failing BLOCKING hook short-circuits to "continue" WITHOUT spending
        # a judge call. Passing/non-blocking results become authoritative
        # evidence in the judge prompt.
        verification_block: Optional[str] = None
        if getattr(self, "_verification_hooks", None):
            results = self._run_verification_hooks()
            self._last_verification_results = results
            self._record_verification_journal(results)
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

        judge_model, judge_api_key, judge_base_url = self._goal_judge_options()
        judge_kwargs: Dict[str, Any] = {
            "judge_model": judge_model,
            "verification_block": verification_block,
            "on_reply": self._count_goal_judge_reply,
            "before_request": self._check_goal_judge_budget,
        }
        if judge_api_key is not None:
            judge_kwargs["api_key"] = judge_api_key
        if judge_base_url is not None:
            judge_kwargs["base_url"] = judge_base_url

        state.turns_used += 1
        with self._bind_model_middleware() as model_hooks:
            verdict, reason = judge_goal(
                state,
                _tail(response),
                **judge_kwargs,
            )
        state.last_verdict, state.last_reason = verdict, reason

        # Track consecutive judge parse/availability failures; auto-pause a wedged judge.
        if reason in ("judge response unparseable", "judge unavailable"):
            state.consecutive_parse_failures += 1
        else:
            state.consecutive_parse_failures = 0

        if verdict == "done":
            state.status = "done"
            self._persist_goal_state()
            return "done", reason

        if model_hooks is not None and model_hooks.failures:
            state.status = "paused"
            self._persist_goal_state()
            return "budget_paused", f"a model hook failed on the judge's request: {model_hooks.failures[0]}"

        if state.consecutive_parse_failures >= _MAX_CONSECUTIVE_PARSE_FAILURES:
            state.status = "paused"
            self._persist_goal_state()
            pause_reason = (
                "judge repeatedly unavailable"
                if reason == "judge unavailable"
                else "judge repeatedly unparseable"
            )
            return "budget_paused", pause_reason

        if state.turns_used >= state.max_turns:
            state.status = "paused"
            self._persist_goal_state()
            return "budget_paused", reason

        self._persist_goal_state()
        return "continue", reason

    def _goal_judge_options(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Resolve ``(judge_model, api_key, base_url)`` for the goal judge.

        Defaults ``judge_model`` to the agent's own model when a custom
        ``base_url`` is configured and no explicit ``judge_model`` was given,
        and forwards ``api_key``/``base_url`` only when the judge targets the
        same provider (matching ``_planning_model_options``).
        """
        from ..llm.model_providers import resolve_provider
        from .judge import _default_judge_model

        init_params = getattr(self, "_llm_init_params", None) or {}
        llm_inst = getattr(self, "_llm_instance", None)
        primary = getattr(self, "llm", None)
        if not isinstance(primary, str) or not primary:
            primary = getattr(llm_inst, "model", None) or init_params.get("model")
        if not isinstance(primary, str):
            primary = None

        agent_base_url = (
            init_params.get("base_url")
            or init_params.get("api_base")
            or getattr(self, "base_url", None)
            or (getattr(llm_inst, "base_url", None) if llm_inst is not None else None)
        )
        agent_api_key = (
            init_params.get("api_key")
            or getattr(self, "api_key", None)
            or (getattr(llm_inst, "api_key", None) if llm_inst is not None else None)
        )

        explicit_judge = getattr(self, "_goal_judge_model", None)
        if explicit_judge:
            judge_model = explicit_judge
        elif agent_base_url and primary:
            judge_model = primary
        else:
            judge_model = None

        if not (agent_api_key or agent_base_url):
            return judge_model, None, None

        effective_judge = judge_model or _default_judge_model()
        if effective_judge != primary:
            primary_provider = resolve_provider(primary) if primary else None
            judge_provider = resolve_provider(effective_judge)
            if judge_provider != primary_provider or (
                primary_provider is None and not agent_base_url
            ):
                return judge_model, None, None

        return judge_model, agent_api_key, agent_base_url

    def _check_goal_judge_budget(self) -> None:
        """Refuse a paid goal-judge request once ``max_budget`` is spent."""
        spent = getattr(self, "_budget_spent", None)
        if spent and spent():
            current_cost = self._budget_cost()
            raise BudgetExceededError(
                f"Agent '{self.name}' exceeded budget: ${current_cost:.4f} >= ${self._max_budget:.4f}",
                budget_type="cost",
                limit=self._max_budget,
                used=current_cost,
                agent_id=self.name,
            )

    def _count_goal_judge_reply(self, reply: Any, model: str) -> None:
        """Count a paid judge reply in this agent's totals and budget.

        A verdict that spends the budget is still used: the next request of the
        run is refused.
        """
        with suppress(BudgetExceededError):
            self._reply_counter(model)(reply)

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
            # A cancelled task handle cannot be joined, even if its thread is still running.
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # Let the in-flight gate finish so its state mutations complete
            # before run_goal_async's finally clears _goal_state, then re-raise.
            try:
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue  # a second cancel must not skip the join
                task.result()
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
        deadline: Optional[Union[str, datetime]] = None,
    ) -> "GoalState":
        """Resume a persisted paused/active state for the same goal, else start fresh.

        A saved ``active`` state means the previous process died mid-run, so
        it is resumed like a ``paused`` one. A saved deadline is kept unless a
        new one is given.
        """
        deadline_utc = None if deadline is None else _parse_deadline(deadline).isoformat()
        saved = self._load_goal_state() if resume else None
        return self._activate_goal_state(goal, criteria, max_turns, deadline_utc, saved)

    def _activate_goal_state(
        self,
        goal: str,
        criteria: Optional["GoalCriteria"],
        max_turns: int,
        deadline_utc: Optional[str],
        saved: Optional["GoalState"],
    ) -> "GoalState":
        from .models import GoalState

        if saved is not None and saved.status in ("paused", "active") and saved.goal == goal:
            saved.status = "active"
            if criteria is not None:
                saved.criteria = criteria
            if deadline_utc is not None:
                saved.deadline = deadline_utc
            saved.max_turns = max_turns
            saved.consecutive_parse_failures = 0
            self._goal_state = saved
            return saved
        state = GoalState(
            goal=goal, criteria=criteria, max_turns=max_turns, deadline=deadline_utc
        )
        self._goal_state = state
        return state

    def _apply_goal_deadline(
        self, kwargs: Dict[str, Any]
    ) -> Optional["AutonomyResult"]:
        """Limit ``kwargs["timeout_seconds"]`` to the time left for the goal.

        Saves the state first, so a crash in the first turn keeps the deadline.
        Returns the ``timeout`` result when no time is left, otherwise ``None``.
        Does nothing for a goal without a deadline.
        """
        state = self._goal_state
        if state is None or state.deadline is None:
            return None
        try:
            deadline = _parse_deadline(state.deadline)
        except ValueError as exc:
            logger.warning("Ignoring the saved goal deadline: %s", exc)
            state.deadline = None
            return None
        self._ensure_goal_session_store()  # not created yet with resume=False
        self._persist_goal_state()
        remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        if remaining <= 0:
            from ..agent.autonomy import AutonomyResult

            # The caller's ``finally`` saves this.
            state.status = "paused"
            state.last_reason = "deadline reached"
            return AutonomyResult(
                success=False,
                output="Goal deadline reached",
                completion_reason="timeout",
                iterations=0,
            )
        # 0 and None both mean "no limit" in the autonomous loop.
        kwargs["timeout_seconds"] = min(
            remaining, kwargs.get("timeout_seconds") or remaining
        )
        return None

    def run_goal(
        self,
        task: str,
        goal: str,
        *,
        criteria: Optional["GoalCriteria"] = None,
        max_turns: int = 20,
        judge_model: Optional[str] = None,
        resume: bool = True,
        deadline: Optional[Union[str, datetime]] = None,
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
            deadline: Moment at which the goal must stop, as a datetime with a
                time zone or an ISO 8601 string with an offset or ``Z``. It is
                saved with the goal in the agent's session, so a resumed run
                keeps it; pass a new one to replace it. Once it has passed, the
                result has ``completion_reason="timeout"`` and no model is
                called. ``timeout_seconds`` alone still counts from each call;
                with both, the earlier limit applies.

        Returns:
            :class:`~praisonaiagents.agent.autonomy.AutonomyResult`.

        Raises:
            ValueError: If ``deadline`` has no time zone or cannot be parsed.
        """
        if deadline is not None:  # reject a bad value before changing the agent
            deadline = _parse_deadline(deadline)
        self._ensure_goal_autonomy()
        try:
            self._resume_or_new_goal_state(goal, criteria, max_turns, resume, deadline)
        except _GoalResumeError as exc:
            return _goal_resume_failure(exc)
        self._goal_judge_model = judge_model
        try:
            expired = self._apply_goal_deadline(kwargs)
            if expired is not None:
                return expired
            return self.run_autonomous(task, **kwargs)
        finally:
            # Persist a terminal/paused state before clearing so a later call
            # can resume it; do not clobber the store on the way out.
            self._persist_goal_state()
            self._goal_state = None
            self._goal_judge_model = None

    def _ensure_goal_autonomy(self) -> None:
        """Enable an iterative autonomy loop for goal runs if not already on."""
        if not getattr(self, "autonomy_enabled", False):
            prev_backend = getattr(self, "_approval_backend", None)
            prev_level = getattr(self, "_autonomy_level_for_approval", None)
            try:
                self._init_autonomy({
                    "level": "full_auto",
                    "mode": "iterative",
                    # Re-initialising resets the hooks, so carry the existing ones.
                    "verification_hooks": getattr(self, "_verification_hooks", None),
                })
            finally:
                self._approval_backend = prev_backend
                self._autonomy_level_for_approval = prev_level

    async def run_goal_async(
        self,
        task: str,
        goal: str,
        *,
        criteria: Optional["GoalCriteria"] = None,
        max_turns: int = 20,
        judge_model: Optional[str] = None,
        resume: bool = True,
        deadline: Optional[Union[str, datetime]] = None,
        **kwargs: Any,
    ):
        """Async variant of :meth:`run_goal`.

        ``deadline`` works the same: it is saved with the goal and kept on
        resume, while ``timeout_seconds`` alone still counts from each call.
        """
        import asyncio

        deadline_utc = None if deadline is None else _parse_deadline(deadline).isoformat()
        if not resume and deadline is not None:
            await self._aensure_goal_session_store()
        self._ensure_goal_autonomy()
        try:
            saved = None
            if resume:
                await self._aensure_goal_session_store()
                # This read no longer initializes the agent or restores its
                # history, and its result is activated only on the loop thread.
                saved = await asyncio.to_thread(
                    self._read_goal_state, *self._goal_checkpoint_source()
                )
            self._activate_goal_state(goal, criteria, max_turns, deadline_utc, saved)
        except _GoalResumeError as exc:
            return _goal_resume_failure(exc)
        self._goal_judge_model = judge_model
        try:
            expired = self._apply_goal_deadline(kwargs)
            if expired is not None:
                return expired
            return await self.run_autonomous_async(task, **kwargs)
        finally:
            self._persist_goal_state()
            self._goal_state = None
            self._goal_judge_model = None
