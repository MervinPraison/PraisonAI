"""Autonomous skill self-improvement loop.

Closes the loop on the existing skill subsystem: after a task finishes, an
opt-in *guarded* review pass runs a short, isolated turn restricted to the
``skill_manage`` tool and asks the agent whether the session revealed a
reusable technique worth persisting as a skill.

Design guarantees (see issue #2231):
- Off by default — only runs when ``self_improve`` is enabled.
- Never runs with the full toolset — the review turn is restricted to the
  single skill-mutation tool.
- Re-entrancy guarded — the review turn itself cannot trigger another review.
- Best-effort — any failure is swallowed so it never breaks the main task.

This logic lives in its own mixin so ``agent.py`` stays lean.
"""

from praisonaiagents._logging import get_logger
import threading
import uuid

logger = get_logger(__name__)


class SkillReviewMixin:
    """Mixin providing the guarded skill-review pass for ``Agent``."""

    def _skill_review_lock(self):
        """Return the per-agent lock serialising the guarded review turn.

        The review mutates shared per-agent state (``chat_history`` and the
        ``_in_skill_review`` guard). In ``"background"`` mode it runs off the
        hot path on a worker thread, so the caller may start the next turn on
        the *same* agent before it finishes. Holding this lock for the whole
        review keeps its history snapshot/restore atomic and prevents it from
        interleaving with another turn (or a second review) on the same agent.
        """
        lock = getattr(self, "_skill_review_lock_obj", None)
        if lock is None:
            lock = threading.RLock()
            self._skill_review_lock_obj = lock
        return lock

    def _skill_review_policy(self):
        """Return the active review policy, building the default lazily."""
        policy = getattr(self, "_self_improve_policy", None)
        if policy is not None:
            return policy
        from ..skills import DefaultSkillReviewPolicy
        policy = DefaultSkillReviewPolicy()
        self._self_improve_policy = policy
        return policy

    def _build_skill_review_tool(self):
        """Return the restricted toolset for the review turn.

        Always exposes the single skill-mutation tool (``skill_manage``). When
        the agent has memory enabled, ``store_memory`` is added so the same
        guarded pass can also persist a durable fact / user-model detail
        (issue #4030) — closing the learning loop for memory, not just skills,
        without a second review turn or a parallel knob. The set stays
        restricted: never the agent's full toolset.
        """
        tools = []
        try:
            from ..tools.skill_tools import create_skill_tools
            skill_tools = create_skill_tools()
            tools.append(skill_tools.skill_manage)
        except Exception as e:  # pragma: no cover - defensive
            logger.debug("Could not build skill review tool: %s", e, exc_info=True)
        if getattr(self, "memory", None):
            try:
                from ..tools.memory import store_memory
                tools.append(store_memory)
            except Exception as e:  # pragma: no cover - defensive
                logger.debug("Could not build memory review tool: %s", e, exc_info=True)
        return tools

    def _skill_review_log_context(self):
        """Return (agent_name, session_id) for swallowed-failure warnings."""
        return (
            getattr(self, "name", None),
            getattr(self, "_session_id", None),
        )

    def _prepare_skill_review(self, prompt, response, tools_used=None):
        """Gate + build the review turn. Returns (review_prompt, review_tools) or None.

        Shared by the sync and async paths so they stay in lock-step. Applies
        the opt-in switch, the re-entrancy guard, the policy decision, and the
        restricted-toolset build.
        """
        # Opt-in only.
        if not getattr(self, "_self_improve", False):
            return None
        # Re-entrancy guard: never review a review.
        if getattr(self, "_in_skill_review", False):
            return None

        trajectory = {
            "prompt": prompt if isinstance(prompt, str) else str(prompt),
            "response": response or "",
            "tools_used": list(tools_used or []),
        }

        try:
            policy = self._skill_review_policy()
            if not policy.should_review(trajectory):
                return None
            review_prompt = policy.review_prompt(trajectory)
        except Exception as e:
            name, session_id = self._skill_review_log_context()
            logger.warning(
                "Skill review policy failed for agent=%s session_id=%s: %s",
                name, session_id, e, exc_info=True,
            )
            return None

        review_tools = self._build_skill_review_tool()
        if not review_tools:
            logger.debug("Skill review skipped: skill_manage tool unavailable")
            return None

        return review_prompt, review_tools

    def _snapshot_chat_history_len(self):
        """Return the current chat_history length, or None if unavailable."""
        history = getattr(self, "chat_history", None)
        return len(history) if isinstance(history, list) else None

    def _restore_chat_history(self, snapshot_len):
        """Trim chat_history back to ``snapshot_len`` so the review turn is isolated.

        The review turn is internal: any user/assistant messages it appended to
        the shared, persistent chat_history must not leak into subsequent turns
        of a reused agent (chatbot, REPL, agentic loop).
        """
        if snapshot_len is None:
            return
        history = getattr(self, "chat_history", None)
        if isinstance(history, list) and len(history) > snapshot_len:
            del history[snapshot_len:]

    def _run_skill_review(self, prompt, response, tools_used=None):
        """Run the guarded skill-review pass.

        Args:
            prompt: The original user prompt for the finished task.
            response: The final response produced for the task.
            tools_used: Names of tools used during the task (if known).
        """
        with self._skill_review_lock():
            prepared = self._prepare_skill_review(prompt, response, tools_used)
            if prepared is None:
                return
            review_prompt, review_tools = prepared

            self._in_skill_review = True
            history_len = self._snapshot_chat_history_len()
            try:
                if getattr(self, "verbose", False):
                    logger.info("Agent %s running guarded skill-review pass", self.name)
                # Restricted turn: only skill_manage is exposed via the tools= arg.
                self.chat(review_prompt, tools=review_tools)
            except Exception as e:
                name, session_id = self._skill_review_log_context()
                logger.warning(
                    "Skill review pass failed for agent=%s session_id=%s: %s",
                    name, session_id, e, exc_info=True,
                )
            finally:
                self._restore_chat_history(history_len)
                self._in_skill_review = False

    async def _arun_skill_review(self, prompt, response, tools_used=None):
        """Async variant of :meth:`_run_skill_review`."""
        with self._skill_review_lock():
            prepared = self._prepare_skill_review(prompt, response, tools_used)
            if prepared is None:
                return
            review_prompt, review_tools = prepared

            self._in_skill_review = True
            history_len = self._snapshot_chat_history_len()
            try:
                if getattr(self, "verbose", False):
                    logger.info("Agent %s running guarded skill-review pass", self.name)
                await self.achat(review_prompt, tools=review_tools)
            except Exception as e:
                name, session_id = self._skill_review_log_context()
                logger.warning(
                    "Skill review pass failed for agent=%s session_id=%s: %s",
                    name, session_id, e, exc_info=True,
                )
            finally:
                self._restore_chat_history(history_len)
                self._in_skill_review = False

    def _schedule_self_improvement(self, run_review):
        """Enqueue the guarded skill-review pass on the core background runner.

        The reply has already been returned to the caller by the time this is
        called; the review turn (a full extra LLM round-trip) runs off the hot
        path on the shared :class:`BackgroundJobManager` so a long-lived
        gateway/bot agent never pays its latency on the user-visible path
        (issue #2985). Best-effort: if the runner cannot be reached the review
        falls back to running inline so behaviour is never silently dropped.

        Args:
            run_review: A zero-arg callable that performs the guarded review
                (already bound to the captured trajectory).
        """
        try:
            from ..background.job_manager import get_job_manager
            name, session_id = self._skill_review_log_context()
            scope = session_id or name or "default"
            # Unique per invocation: the job manager keys its job/future maps by
            # job_id, so a stable id would let a later review replace (and drop)
            # an earlier one still queued for the same agent/session. The short
            # uuid suffix keeps ids human-scannable while guaranteeing each
            # scheduled review is tracked independently.
            get_job_manager().start_job(
                run_review,
                job_id=f"self-improve:{scope}:{uuid.uuid4().hex[:8]}",
            )
        except Exception as e:  # pragma: no cover - defensive fallback
            logger.debug(
                "Backgrounding skill review failed (%s); running inline", e,
                exc_info=True,
            )
            run_review()
