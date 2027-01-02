"""
Execution and orchestration mixin for the Agent class.

Contains all methods for run/start/launch lifecycle, planning,
and server endpoints. Extracted from agent.py for maintainability.
"""

import time
from praisonaiagents._logging import get_logger
import inspect
from functools import partial
import os

import asyncio
import contextvars
import threading
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import dataclass


# Shared lazy display helpers (cached, thread-safe; avoid circular imports)
from ._lazy_display import _get_console, _get_live, _get_display_functions
from .tool_execution import (
    ToolExecutionMixin, _RETRY_ON_KINDS, _answer_scope, _AskedRetryError, approver_edits_scope,
)
_DEFAULT_CHECK_POLICY = ToolExecutionMixin._check_tool_policy_and_guardrails
_DEFAULT_CHECK_PER_TOOL_INPUT = ToolExecutionMixin._check_per_tool_input_guardrails
_DEFAULT_APPLY_RESULT_GUARDRAILS = ToolExecutionMixin._apply_tool_result_guardrails
_DEFAULT_APPLY_PER_TOOL_OUTPUT = ToolExecutionMixin._apply_per_tool_output_guardrails
from .turn_lock import _bind_turn_id, _loop_lock, serial_aturn, serial_stream_turn
from ..utils.turn_limit import acall as arun_limited, call as run_limited, tool_limit, wait_for
from ..llm.model_providers import DEFAULT_MODEL, resolve_provider
from ..errors import BudgetExceededError

logger = get_logger(__name__)
_PLANNING_FAILED = "planning_failed"
# A provider/model agent reports a cut turn as text ("Task interrupted: ..."), with one of these.
_CUT_REASONS = ("timeout", "cancelled")
# The caller's schema describes the final answer of a plan, not each step.
_NO_OUTPUT_SCHEMA = {"output_json": None, "output_pydantic": None}
_planned_turn_block = contextvars.ContextVar("praisonai_planned_turn_block", default=None)


@dataclass
class _PlannedTurn:
    agent: object
    blocked: bool = False

# A tool's compact model-facing view (ToolResult.model_output / to_model_output),
# resolved from the raw result in _execute_tool_async_impl and swapped in by
# execute_tool_async after tracing, AFTER_TOOL hooks and loop detection saw the
# full result: the sync path's order. A mutable holder, so it survives the
# context copies of the tool-middleware worker thread.
_model_facing_holder = contextvars.ContextVar("praisonai_model_facing", default=None)
_tool_retry_key = contextvars.ContextVar("praisonai_async_tool_retry_key", default=None)


def _swap_in_model_facing(result, holder):
    """Return the compact view (with model-facing annotations) if one was set."""
    override = holder.get("override") if holder else None
    if override is None:
        return result
    for annotation in holder.get("annotations", ()):
        if isinstance(override, str):
            override = f"{override}\n\n{annotation}"
        elif isinstance(override, dict):
            override.setdefault("_additional_context", annotation)
        else:
            override = {"value": override, "_additional_context": annotation}
    return override

from typing import List, Optional, Any, Dict, Union, Generator, Literal, Type, TypeVar, overload, TYPE_CHECKING


def _expand_prompt_variables(prompt):
    """Expand dynamic variables in a text prompt."""
    if isinstance(prompt, str) and "{{" in prompt:
        from praisonaiagents.utils.variables import substitute_variables

        return substitute_variables(prompt, {})
    return prompt


async def _expand_prompt_variables_async(prompt):
    """Resolve synchronous variable providers off the event loop."""
    if isinstance(prompt, str) and "{{" in prompt:
        return await asyncio.to_thread(_expand_prompt_variables, prompt)
    return prompt


def cleanup_launch_registration(agent_id: str) -> None:
    """Remove launch() endpoints registered for ``agent_id`` from the shared
    HTTP state that ``Agent.launch()`` actually populates.

    ``Agent.launch()`` reserves routes on the shared ``_server_registry``. This
    tears those routes back down so a closed agent's endpoint stops accepting
    requests and the request handler closure no longer keeps the Agent object
    graph alive.

    The endpoint-registry removal and the matching FastAPI route teardown are
    performed together under the registry lock (see
    ``_AgentServerRegistry.teardown_routes_for``) so cleanup cannot race a
    concurrent launch that reserves and registers a route on the same port.
    """
    from .server_registry import _server_registry  # lazy: launch path only

    _server_registry.teardown_routes_for(agent_id)

if TYPE_CHECKING:
    from pydantic import BaseModel  # return annotations only

_OutputT = TypeVar("_OutputT", bound="BaseModel")


class ExecutionMixin:
    """Mixin providing execution methods for the Agent class."""

    def generate_task(self) -> 'Task':
        """Generate a Task object from the agent's instructions"""
        from ..task.task import Task
        
        description = self.instructions if self.instructions else f"Execute task as {self.role} with goal: {self.goal}"
        expected_output = "Complete the assigned task successfully"
        
        return Task(
            name=self.name,
            description=description,
            expected_output=expected_output,
            agent=self,
            tools=self.tools
        )

    def as_tool(
        self,
        description: Optional[str] = None,
        tool_name: Optional[str] = None,
    ) -> 'Handoff':
        """Convert this agent to a callable tool for use by other agents.
        
        Unlike handoffs which pass conversation context, as_tool() creates a tool
        where the child agent receives only the generated input (no history).
        The parent agent retains control and receives the result.
        
        This is useful for hierarchical agent composition where you want to
        invoke a specialist agent as a subordinate tool.
        
        Args:
            description: Tool description for the LLM (what this agent does)
            tool_name: Custom tool name (default: invoke_<agent_name>)
        
        Returns:
            Handoff configured as a tool with no context passed
        
        Example:
            researcher = Agent(name="Researcher", instructions="Research topics")
            coder = Agent(name="Coder", instructions="Write Python code")
            
            writer = Agent(
                name="Writer",
                tools=[
                    researcher.as_tool("Research a topic and return findings"),
                    coder.as_tool("Write Python code for a given task"),
                ]
            )
            
            result = writer.chat("Write an article about async Python")
        """
        from .handoff import Handoff, HandoffConfig, ContextPolicy, _default_tool_name
        
        # Generate default tool name
        default_tool_name = _default_tool_name("invoke_", self.name.replace("-", "_"))
        
        return Handoff(
            agent=self,
            tool_name_override=tool_name or default_tool_name,
            tool_description_override=description or f"Invoke {self.name} to complete a subtask and return the result",
            config=HandoffConfig(context_policy=ContextPolicy.NONE),
        )

    async def arun(self, prompt: str, **kwargs) -> Optional[Union[str, "BaseModel"]]:
        """Async version of run() - silent, non-streaming, returns structured result.
        
        Production-friendly async execution. Does not stream or display output.
        
        Args:
            prompt: The input prompt to process
            **kwargs: Additional arguments passed to achat()
            
        Returns:
            The agent's response as a string
        """
        # Remove stream from kwargs since achat() doesn't accept it
        kwargs.pop('stream', None)
        if getattr(self, 'backend', None) is None:
            prompt = await _expand_prompt_variables_async(prompt)
        return await self._aexecute_run_prompt(prompt, **kwargs)

    async def astart(self, prompt: Optional[str] = None, **kwargs) -> Union[str, "BaseModel", Any, None]:
        """Async version of start() - interactive, streaming-aware.
        
        Beginner-friendly async execution. Streams by default when in TTY.
        
        Args:
            prompt: The input prompt. Defaults to the agent's instructions.
            **kwargs: Additional arguments passed to achat():
                - return_outcome (bool): If True, return a canonical
                  ``RunOutcome`` (completed | hard_timeout | cancelled |
                  aborted | failed) instead of raising on error/timeout/
                  cancellation. Default: False.
                - timeout (float): When used with ``return_outcome=True``,
                  a hard timeout budget for the run.
            
        Returns:
            The agent's response as a string, or AutonomyResult if autonomy
            enabled, or a ``RunOutcome`` when ``return_outcome=True``.
            
        Note:
            If autonomy=True was set on the agent, astart() automatically uses
            the autonomous loop (run_autonomous_async) instead of single-turn chat.
        """
        import sys

        return_outcome = kwargs.pop('return_outcome', False)
        if return_outcome:
            outcome_timeout = kwargs.pop('timeout', None)
            return await self._astart_with_outcome(
                prompt, outcome_timeout, **kwargs
            )

        if prompt is None:
            prompt = self.instructions or "Hello"
        prompt = await _expand_prompt_variables_async(prompt)
        
        # ─────────────────────────────────────────────────────────────────────
        # UNIFIED AUTONOMY API: If autonomy is enabled, route to run_autonomous_async
        # This allows: Agent(autonomy=True) + await agent.astart("Task") to just work!
        # ─────────────────────────────────────────────────────────────────────
        if self.autonomy_enabled:
            auto_config = self.autonomy_config or {}
            mode = auto_config.get('mode', 'caller')
            
            if mode == 'iterative':
                # Iterative mode: use run_autonomous_async (backward compat for full_auto)
                timeout = kwargs.pop('timeout', None)
                kwargs.pop('stream', None)  # Not used in autonomous mode
                max_iterations = auto_config.get('max_iterations', 20)
                completion_promise = auto_config.get('completion_promise')
                clear_context = auto_config.get('clear_context', False)
                
                # The scope also stops the achat() turns that the loop starts.
                from .chat_mixin import _stop_scope
                cancel = kwargs.get('cancel_token')
                with _stop_scope(cancel) if cancel is not None else nullcontext():
                    return await self.run_autonomous_async(
                        prompt=prompt,
                        max_iterations=max_iterations,
                        timeout_seconds=timeout,
                        completion_promise=completion_promise,
                        clear_context=clear_context,
                    )
            else:
                # Caller mode: single achat() call, wrapper-equivalent
                import time as time_module
                from datetime import datetime, timezone
                start_time = time_module.time()
                started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

                # achat() has no timeout param: enforce it as a run budget here
                from .chat_mixin import _record_turns
                timeout = kwargs.pop('timeout', None)
                if timeout is not None and timeout > 0:
                    with _record_turns() as turns:  # the task copies this context
                        task = asyncio.ensure_future(self.achat(prompt, **kwargs))
                    try:
                        done, _ = await asyncio.wait({task}, timeout=timeout)
                    except asyncio.CancelledError:
                        task.cancel()
                        raise
                    if task not in done:
                        task.cancel()
                        # Let achat()'s cleanup finish and collect its outcome
                        for exc in await asyncio.gather(task, return_exceptions=True):
                            if isinstance(exc, Exception):
                                logger.debug("achat() cleanup after timeout failed: %s", exc)
                        self._last_stop_reason = "timeout"  # a cancelled achat() cannot know why
                        return self._caller_mode_timeout_result(start_time, started_at)
                    response = task.result()
                else:
                    with _record_turns() as turns:
                        response = await self.achat(prompt, **kwargs)
                
                # Auto-save session after chat. Offloaded to a worker thread so
                # the synchronous FileLock/JSON read-modify-write never stalls
                # the shared event loop (the session store is a process-wide
                # singleton, so a blocking write here blocks every concurrent
                # async agent task on the same loop).
                await asyncio.to_thread(self._auto_save_session)
                
                return self._caller_mode_result(response, turns, start_time, started_at)
        
        # Determine streaming behavior (same logic as start())
        stream_requested = kwargs.get('stream')
        if stream_requested is None:
            if getattr(self, 'stream', None) is not None:
                stream_requested = self.stream
            else:
                stream_requested = sys.stdout.isatty()
        
        kwargs['stream'] = stream_requested
        if (
            getattr(self, '_output_file', None)
            and getattr(self, 'backend', None) is None
            and getattr(self, '_cli_backend', None) is None
        ):
            return await self._astart_with_output(prompt, **kwargs)
        return await self._aexecute_run_prompt(prompt, **kwargs)

    @serial_stream_turn
    def _save_after_stream(self, stream):
        """Yield from *stream*, then save its turn and the output file, as ``start()`` does."""
        pieces = []
        before = self.chat_history[-1] if self.chat_history else None
        with closing(stream):
            for piece in stream:
                pieces.append(piece)
                yield piece
        self._auto_save_session()
        if pieces and self._output_file and self._last_stop_reason not in ("error", "cancelled", "timeout"):
            # The stored answer, as start() saves it: without the text before a tool call.
            last = self.chat_history[-1] if self.chat_history else {}
            stored = last.get("content") if last is not before and last.get("role") == "assistant" else None
            answer = "".join(pieces) if stored is None else str(stored)
            if answer:
                self._save_output_to_file(answer)

    def _save_answer(self, result, turns):
        """Write ``result`` to the output file, unless a limit or a cancel cut the last of ``turns``."""
        from .chat_mixin import _raise_if_cut
        try:
            _raise_if_cut(turns, self, result)
        except InterruptedError as cut:
            logger.warning("Output file %s is left as it was. %s", self._output_file, cut)
        else:
            self._save_output_to_file(str(result))

    @serial_aturn
    async def _astart_with_output(self, prompt, **kwargs):
        async def finish_cancelled(work):
            done = asyncio.gather(work, return_exceptions=True)
            while not done.done():
                try:
                    await asyncio.shield(done)
                except asyncio.CancelledError:
                    continue
            (error,) = done.result()
            if isinstance(error, Exception):
                logger.warning("Async output turn failed after cancellation", exc_info=error)

        # Keep observing caller cancellation even if the provider suppresses it.
        from .chat_mixin import _record_turns
        with _record_turns() as turns:  # the task copies this context
            model = asyncio.create_task(self._aexecute_run_prompt(prompt, **kwargs))
        try:
            result = await asyncio.shield(model)
        except asyncio.CancelledError:
            model.cancel()
            await finish_cancelled(model)
            raise
        if not result:
            return result

        # A nested hard timeout can release its turn during a write. Wait for
        # that write before submitting another worker to the executor.
        async with _loop_lock(self, "_output_write_loop_locks"):
            gate = threading.Lock()
            cancelled = started = False

            def write_output():
                nonlocal started
                with gate:
                    if cancelled:
                        return
                    started = True
                self._save_answer(result, turns)

            loop = asyncio.get_running_loop()
            write = loop.run_in_executor(None, contextvars.copy_context().run, write_output)
            try:
                await asyncio.shield(write)
            except asyncio.CancelledError:
                with gate:
                    cancelled = True
                    in_flight = started
                if in_flight:
                    await finish_cancelled(write)
                else:
                    write.cancel()
                raise
        return result

    async def _aexecute_run_prompt(self, prompt, **kwargs):
        if getattr(self, "auto_save", None):
            return await self._aexecute_and_save(prompt, **kwargs)
        return await self._aexecute_prompt(prompt, **kwargs)

    @serial_aturn
    async def _aexecute_and_save(self, prompt, **kwargs):
        """One turn and its save. The next turn waits: its unsaved messages must not be saved here."""
        result = await self._aexecute_prompt(prompt, **kwargs)
        await asyncio.to_thread(self._auto_save_session)  # file work stays off the loop
        return result

    async def _aexecute_prompt(self, prompt, **kwargs):
        if self.planning:
            kwargs.pop("show_progress", None)  # start() takes it; async planning prints no panels
        # Without init params (a model object, a panel) a planner could only rebuild the model by name: answer directly.
        if (
            self.planning
            and getattr(self, 'backend', None) is None
            and getattr(self, '_cli_backend', None) is None
            and (not self._using_custom_llm or self._llm_init_params)
        ):
            return await self._astart_with_planning(prompt, **kwargs)
        return await self.achat(prompt, **kwargs)

    def _plans_on_native_client(self):
        """Whether astart() and arun() send the plan request through the Agent's own async client."""
        return (
            not self._using_custom_llm
            and getattr(self, "_use_unified_llm_dispatch", True)
            and not self.planning_tools
            and getattr(self._planning_config, "llm", None) in (None, "", self.llm)
        )

    def _caller_mode_result(self, response, turns, start_time, started_at):
        """AutonomyResult for a caller-mode run; as in iterative mode, only an answer is a success."""
        from .autonomy import AutonomyResult
        from .chat_mixin import _last_turn
        turn = _last_turn(turns, self) or {}
        reason, output, error = "caller_mode", str(response) if response else "", None
        if response is None:
            reason = "error"
            output = error = str(turn.get("error") or "the turn produced no response")
        elif turn.get("notice"):  # LiteLLM's reply for a turn that a limit or a cancel cut
            reason = "timeout" if turn["timed_out"] else "interrupted"
        return AutonomyResult(
            success=reason == "caller_mode",
            output=output,
            completion_reason=reason,
            iterations=1,
            stage="direct",
            actions=[],
            duration_seconds=time.time() - start_time,
            error=error,
            started_at=started_at,
        )

    @staticmethod
    def _caller_mode_timeout_result(start_time, started_at):
        """AutonomyResult for a caller-mode run that exceeded ``timeout``."""
        from .autonomy import AutonomyResult
        return AutonomyResult(
            success=False,
            output="Task timed out",
            completion_reason="timeout",
            iterations=1,
            stage="direct",
            actions=[],
            duration_seconds=time.time() - start_time,
            started_at=started_at,
        )

    async def _astart_with_outcome(self, prompt, timeout=None, **kwargs):
        """Run astart() and normalise its result/exception into a RunOutcome.

        Optionally enforces a hard run-level timeout budget. The budget is the
        *authoritative* source of ``hard_timeout``: when our own
        ``asyncio.wait_for`` fires we return ``hard_timeout`` directly, so a
        nested operation timeout (which surfaces as a generic
        ``asyncio.TimeoutError`` from inside the run) is never misreported as a
        run-budget timeout — it falls through to ``failed`` via
        ``RunOutcome.from_exception``.

        External ``asyncio.CancelledError`` (e.g. the enclosing task being
        cancelled during host shutdown) is re-raised, not swallowed, so
        cooperative cancellation semantics are honoured.
        """
        import asyncio
        from .run_outcome import RunOutcome
        from .chat_mixin import _raise_if_cut, _record_turns, _turn_error

        enforce_budget = timeout is not None and timeout > 0

        # Enforce the run budget with an explicit deadline on a task we own, so
        # that only *our* budget expiry maps to hard_timeout. This deliberately
        # avoids ``asyncio.wait_for`` catching a bare inner ``TimeoutError``:
        # a nested operation timeout raised inside the run must fall through to
        # ``failed`` rather than be misreported as a run-budget ``hard_timeout``.
        try:
            if enforce_budget:
                with _record_turns() as turns:  # the task copies this context
                    task = asyncio.ensure_future(self.astart(prompt, **kwargs))
                try:
                    done, _ = await asyncio.wait({task}, timeout=timeout)
                except asyncio.CancelledError:
                    # Enclosing task cancelled (e.g. host shutdown): cancel the
                    # child and propagate so cooperative cancellation is honoured.
                    task.cancel()
                    raise
                if task not in done:
                    # Our budget expired first: authoritative, sticky hard_timeout.
                    task.cancel()
                    self._last_stop_reason = "timeout"
                    return RunOutcome(reason="hard_timeout")
                result = task.result()
            else:
                with _record_turns() as turns:
                    result = await self.astart(prompt, **kwargs)
            _raise_if_cut(turns, self, result)  # LiteLLM replies with a notice
        except asyncio.CancelledError:
            # External cancellation of the awaiting task: honour asyncio
            # cancellation / host shutdown by propagating instead of converting
            # it into a benign RunOutcome.
            raise
        except Exception as exc:  # noqa: BLE001 - normalised into outcome
            return RunOutcome.from_exception(exc)
        return self._outcome_for_result(result, _turn_error(turns, self))

    def _outcome_for_result(self, result, error=None):
        """Map a normally-returned run result into a canonical RunOutcome.

        A run that returned without raising is ``completed`` *unless* the core
        recorded a provider block/refusal/truncation on ``last_stop_reason`` from
        the LLM ``finish_reason``/refusal signal — in which case the specific,
        actionable terminal reason (``content_filtered | refused |
        length_truncated``) is surfaced instead of a silent empty ``completed``.
        A failed planned turn also keeps its failure classification, and a turn
        that returned ``None`` because of an ``error`` is ``failed``. Other
        stop reasons (``completed``/``max_steps``/unknown) preserve the existing
        ``completed`` semantics. An autonomous run says itself that it was
        stopped or that a model call failed.
        """
        from .run_outcome import RunOutcome, PROVIDER_BLOCK_REASONS
        output = str(result) if result is not None else None
        # Read the recorded classification without letting a lookup problem mask a
        # provider block as a successful ``completed``. Only an expected
        # missing-state lookup (``AttributeError``) is treated as "no reason
        # recorded"; anything else propagates rather than silently succeeding.
        reason = None
        try:
            reason = getattr(self, "last_stop_reason", None)
        except AttributeError:
            reason = None
        if reason in PROVIDER_BLOCK_REASONS:
            return RunOutcome(reason=reason, output=output)
        if reason == _PLANNING_FAILED or (result is None and error is not None):
            return RunOutcome.from_exception(error or self._last_error, output=output)
        from .autonomy import AutonomyResult
        if isinstance(result, AutonomyResult) and not result.success:
            if result.completion_reason in ("timeout", "interrupted"):
                return RunOutcome(reason="cancelled")
            if result.completion_reason == "error":
                return RunOutcome(reason="failed", error=result.error)
        return RunOutcome.completed(output=output)

    def run(self, prompt: str, **kwargs: Any) -> Optional[Union[str, "BaseModel"]]:
        """Execute agent silently and return structured result.
        
        Production-friendly execution. Always uses silent mode with no streaming
        or verbose display, regardless of TTY status. Use this for programmatic,
        scripted, or automated usage where you want just the result.
        
        Args:
            prompt: The input prompt to process
            **kwargs: Additional arguments:
                - stream (bool): Force streaming if True. Default: False
                - output (str): Output preset override (rarely needed)
                - return_outcome (bool): If True, return a canonical
                  ``RunOutcome`` describing how the run ended
                  (completed | hard_timeout | cancelled | aborted | failed)
                  instead of raising on error. Default: False.
                
        Returns:
            The agent's response as a string, or a ``RunOutcome`` when
            ``return_outcome=True``.
            
        Example:
            ```python
            agent = Agent(instructions="You are helpful")
            result = agent.run("What is 2+2?")  # Silent, returns "4"
            print(result)
            ```
            
        Note:
            Unlike .start() which enables verbose output in TTY for interactive
            use, .run() is always silent. This makes it suitable for:
            - Production pipelines
            - Automated scripts
            - Background processing
            - API endpoints
        """
        return_outcome = kwargs.pop('return_outcome', False)

        # Check if external managed backend is configured
        if hasattr(self, 'backend') and self.backend is not None:
            if return_outcome:
                return self._run_with_outcome(
                    lambda: self._delegate_to_backend(prompt, **kwargs)
                )
            return self._delegate_to_backend(prompt, **kwargs)
        
        # Production defaults: no streaming, no display
        if 'stream' not in kwargs:
            kwargs['stream'] = False
        
        prompt = _expand_prompt_variables(prompt)
        
        # Load history context
        self._load_history_context()

        def _execute():
            if self.planning:
                _result = self._start_with_planning(prompt, **{"show_progress": False, **kwargs})
            else:
                _result = self.chat(prompt, **kwargs)
            # Auto-save session if enabled
            self._auto_save_session()
            return _result

        if return_outcome:
            return self._run_with_outcome(_execute)

        return _execute()

    def _run_with_outcome(self, executor):
        """Run ``executor`` and normalise its result/exception into a RunOutcome.

        Keeps the canonical terminal-outcome logic in one place so callers get
        a single, closed description of how the run ended instead of inferring
        it from exception identity.
        """
        from .run_outcome import RunOutcome
        from .chat_mixin import _raise_if_cut, _record_turns, _turn_error
        try:
            with _record_turns() as turns:
                result = executor()
            _raise_if_cut(turns, self, result)  # LiteLLM replies with a notice
        except BaseException as exc:  # noqa: BLE001 - normalised into outcome
            return RunOutcome.from_exception(exc)
        return self._outcome_for_result(result, _turn_error(turns, self))

    def _delegate_to_backend(self, prompt: str, context: Optional[str] = None, **kwargs) -> Optional[str]:
        """Delegate execution to external managed backend (e.g., ManagedAgentIntegration).
        
        Also records the prompt and response in the Agent's chat_history so that
        PraisonAI's session management (SessionStore, auto_save) stays consistent
        with managed-backend conversations. ``context`` goes to the backend only.
        """
        import asyncio
        message, prompt = prompt, self._with_context_block(prompt, context)
        
        # Check if backend satisfies ManagedBackendProtocol
        from praisonaiagents.agent.protocols import ManagedBackendProtocol
        if not (isinstance(self.backend, ManagedBackendProtocol) or hasattr(self.backend, 'execute')):
            raise RuntimeError(f"Backend {type(self.backend).__name__} does not support execute() method")
        
        # Handle streaming vs non-streaming
        stream_requested = kwargs.get('stream', False)
        
        if stream_requested and hasattr(self.backend, '_execute_sync'):
            # Fast path: backend supports sync streaming (prints token-by-token)
            result = self.backend._execute_sync(prompt, stream_live=True)
        elif stream_requested:
            if hasattr(self.backend, 'stream'):
                result = self._delegate_streaming_to_backend(prompt, **kwargs)
            else:
                result = self._execute_backend_sync(prompt, **kwargs)
        else:
            result = self._execute_backend_sync(prompt, **kwargs)
        
        if inspect.isgenerator(result):
            return self._record_backend_stream(message, result)
        if result is not None:
            self._record_backend_turn(message, str(result))
        return result

    def _record_backend_stream(self, prompt: str, chunks):
        """Pass the pieces of an answer on, and record the turn when it is complete."""
        parts = []
        try:
            for chunk in chunks:
                parts.append(chunk)
                yield chunk
        finally:
            # Also reached when the caller stops early: close the backend stream.
            chunks.close()
        self._record_backend_turn(prompt, "".join(parts))

    def _record_backend_turn(self, prompt: str, answer: str) -> None:
        """Keep a turn of a managed backend the way chat() keeps its own turns.

        The turn goes to chat_history and to the database or the session store of
        the agent, and the ID of the managed session is linked to the session.
        """
        self._init_db_session()
        self._init_session_store()
        turn = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        self._append_to_chat_history(*turn)
        # An answer is never written without its question.
        if self._db is None:
            if self.auto_save and self.auto_save == self._session_id:
                # Writes earlier turns that the store refused first. The call
                # at the end tries once more if this one is refused.
                self._auto_save_session()
            else:
                self._persist_messages([{**turn[0], "_staged_at": None}, turn[1]])
        elif self._persist_message("user", prompt):
            self._persist_message("assistant", answer)
        msid = getattr(self.backend, 'managed_session_id', None)
        if msid and self._session_store is not None:
            sid = getattr(self, 'auto_save', None) or getattr(self, '_session_id', None)
            try:
                if sid and hasattr(self._session_store, 'set_gateway_info'):
                    self._session_store.set_gateway_info(sid, gateway_session_id=msid)
            except Exception as e:
                # Log session linkage failures for debugging
                logger.warning(
                    "Session gateway linkage failed: %s",
                    e,
                    extra={"session_id": sid, "managed_session_id": msid},
                    exc_info=True,
                )
        self._auto_save_session()

    async def _adelegate_to_backend(self, prompt: str, **kwargs) -> Optional[str]:
        """Async delegation to an external managed backend (async parity with
        ``_delegate_to_backend``). Awaits the backend's async ``execute`` directly
        instead of bridging through a worker thread, then records prompt/response
        in chat_history so session management stays consistent.
        """
        from praisonaiagents.agent.protocols import ManagedBackendProtocol
        if not (isinstance(self.backend, ManagedBackendProtocol) or hasattr(self.backend, 'execute')):
            raise RuntimeError(f"Backend {type(self.backend).__name__} does not support execute() method")

        result = await self.backend.execute(prompt, **kwargs)

        if result is not None:
            # Offload the blocking session writes off the event loop.
            await asyncio.to_thread(self._record_backend_turn, prompt, str(result))

        return result

    def _execute_backend_sync(self, prompt: str, **kwargs) -> Optional[str]:
        """Execute backend in sync mode, handling async backends."""
        from ..utils.async_bridge import run_coroutine_from_any_context
        # Single shared bridge: copies contextvars and surfaces backend errors
        # unchanged, whether or not an event loop is already running.
        return run_coroutine_from_any_context(
            self.backend.execute(prompt, **kwargs), timeout=None
        )
    
    def _delegate_streaming_to_backend(self, prompt: str, **kwargs):
        """Delegate to backend's streaming method."""
        try:
            # For streaming, we need to return an iterator/generator
            # The backend's stream method is async, so we need to handle that
            import asyncio
            
            import threading
            import queue

            def _to_text(item):
                # Managed backends may yield event dicts; convert them to the
                # string chunks expected by Agent and skip other event types
                # (session.status_idle, etc.).
                if isinstance(item, str):
                    return item
                if isinstance(item, dict) and item.get('type') == 'agent.message':
                    content = item.get('content', [])
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        text_parts = []
                        for block in content:
                            if isinstance(block, dict) and block.get('type') == 'text':
                                text_parts.append(block.get('text', ''))
                            elif isinstance(block, str):
                                text_parts.append(block)
                        if text_parts:
                            return ''.join(text_parts)
                return None

            # Convert async generator to sync generator. The backend's async
            # generator is always driven on a private loop in a background
            # thread, whether or not the caller already has a running loop, so
            # the caller receives chunks incrementally and a backend error
            # (including RuntimeError) can never re-run the stream.
            def sync_stream():
                # Bounded queue so an abandoned consumer applies back-pressure
                # instead of letting the producer fill memory unbounded.
                # ``cancel_event`` lets the producer stop early when the caller
                # closes the generator.
                bridge_queue = queue.Queue(maxsize=64)
                cancel_event = threading.Event()

                def run_in_thread():
                    new_loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(new_loop)
                    try:
                        async def pump():
                            agen = self.backend.stream(prompt, **kwargs)
                            try:
                                async for item in agen:
                                    if cancel_event.is_set():
                                        break
                                    # Block until space is available or the
                                    # consumer signals cancellation, so we
                                    # never spin nor grow the queue forever.
                                    while not cancel_event.is_set():
                                        try:
                                            bridge_queue.put(('item', item), timeout=0.1)
                                            break
                                        except queue.Full:
                                            continue
                                if not cancel_event.is_set():
                                    bridge_queue.put(('done', None))
                            except Exception as e:
                                if not cancel_event.is_set():
                                    bridge_queue.put(('error', e))
                            finally:
                                # Run the backend's own cleanup (e.g. stopping
                                # its producer) when the consumer closes early.
                                aclose = getattr(agen, 'aclose', None)
                                if aclose is not None:
                                    try:
                                        await aclose()
                                    except Exception as e:
                                        logger.debug(f"Backend stream cleanup failed: {e}")

                        new_loop.run_until_complete(pump())
                    finally:
                        try:
                            new_loop.run_until_complete(new_loop.shutdown_asyncgens())
                        finally:
                            new_loop.close()

                # Daemon thread so a stalled/abandoned producer can never
                # block interpreter shutdown.
                thread = threading.Thread(target=run_in_thread, daemon=True)
                thread.start()

                try:
                    while True:
                        msg_type, data = bridge_queue.get()
                        if msg_type == 'item':
                            text = _to_text(data)
                            if text is not None:
                                yield text
                        elif msg_type == 'done':
                            break
                        elif msg_type == 'error':
                            raise data
                finally:
                    # Runs on normal completion AND on early generator
                    # close/GC: signal the producer to stop, drain one slot
                    # so a blocked put() can observe the cancel, and join.
                    cancel_event.set()
                    try:
                        bridge_queue.get_nowait()
                    except queue.Empty:
                        pass
                    thread.join(timeout=5)

            return sync_stream()
            
        except Exception as e:
            # Fallback to non-streaming
            logger.warning(f"Backend streaming failed, falling back to non-streaming: {e}")
            return self._execute_backend_sync(prompt, **kwargs)

    def _planning_model_name(self):
        config = getattr(self, "_planning_config", None)
        model = getattr(config, "llm", None) if config is not None else None
        if model:
            return model
        return self.llm if hasattr(self, "llm") else (
            self.llm_instance.model if hasattr(self, "llm_instance") else DEFAULT_MODEL
        )

    def _request_plan(self, ask, prompt, **options):
        """Send the plan request through ``ask`` with the BEFORE_LLM / AFTER_LLM hooks of any turn.

        ``options`` reach the planner's own LLM only.
        """
        request, model = {"prompt": prompt, **options}, self._planning_model_name()
        data = self._before_llm_input(self._custom_llm_hook_messages(request), None, model)
        if data is not None:
            results = self._hook_runner.execute_sync(data.event_name, data)
            request, blocked = self._adopt_custom_llm_before(request, data, results)
            if blocked:
                self._mark_planned_turn_blocked()
                return ""
        start_time = time.time()
        response = ask(request)
        self._emit_after_llm_hook(self._custom_llm_hook_messages(request), response, start_time, model=model)
        return response

    def _ask_planner_agent(self, planner, request):
        """Plan with the planner's own agent, which has the planning tools."""
        from .run_outcome import PROVIDER_BLOCK_REASONS

        messages = self._custom_llm_hook_messages(request)
        req_verbose = request.get("verbose")
        effective_verbose = bool(self.verbose) if req_verbose is None else bool(req_verbose)
        agent = planner._get_agent(verbose=effective_verbose)
        agent._charge_to(self)  # each time: the budget may have changed

        def middleware(**options):
            """This agent's model hooks for a turn of the research agent, whose reply is a plan."""
            hooks = self._model_middleware(**options)
            return hooks and hooks.for_helper(options.get("model") or planner.llm_model)

        agent._model_middleware = middleware
        try:
            reply = agent.chat("\n\n".join(str(message.get("content") or "") for message in messages))
            last_error = agent._last_error
            last_stop_reason = agent.last_stop_reason
        finally:
            if agent is not planner._agent and hasattr(agent, "close"):
                agent.close()
        if reply is None:
            if last_error is not None:
                raise last_error  # a failed request or model hook, not a plan
            if last_stop_reason in PROVIDER_BLOCK_REASONS:
                self._last_stop_reason = last_stop_reason
        return reply

    def _planning_text(self, request):
        """Plan through the same native client as a normal turn."""
        messages = self._custom_llm_hook_messages(request)
        self._check_budget_before_request(messages)
        completion = self._chat_completion_with_retry(
            messages=messages,
            tools=[],
            stream=False,
            emit_events=False,
        )
        if isinstance(completion, str):
            return completion
        self._reply_counter(self.llm)(completion)
        return self._extract_llm_response_content(completion) or ""

    def _ask_planner_model(self, planner, request):
        """Plan with the planner's own LLM, through this agent's model hooks."""
        from ..llm._model_middleware import adopt
        llm = planner._get_llm()
        # The request is planning, not the answer: print it only for a verbose agent.
        options = {"verbose": self.verbose, "markdown": self.markdown, "stream": False, **request}
        if options["verbose"] is None:
            options["verbose"] = bool(self.verbose)
        self._check_budget_before_request(self._custom_llm_hook_messages(request), model=planner.llm_model)
        with self._llm_usage_sink(llm), self._bind_model_middleware(), adopt(llm):
            return llm.get_response(**options)

    def _planning_model_options(self, model):
        options = dict(self._llm_init_params or {})
        primary = options.pop("model", None) or self.llm
        # The planner emits steps, independent of the answer schema.
        options.pop("response_format", None)
        if model != primary:
            provider = resolve_provider(primary)
            # Unqualified models with no known provider can share an explicit server.
            if resolve_provider(model) != provider or (
                provider is None and not options.get("base_url")
            ):
                return {}
        if self._llm_init_params:
            return options
        return {key: value for key in ("base_url", "api_key", "auth") if (value := getattr(self, key, None))}

    def _get_planning_agent(self):
        """Lazy load PlanningAgent for planning mode."""
        model = self._planning_model_name()
        if getattr(self, "_planning_agent_model", model) != model:
            self._planning_agent = None  # built before switch_model()
        if self._planning_agent is None and self.planning:
            from ..planning import PlanningAgent

            planner = PlanningAgent(
                llm=model,
                tools=self.planning_tools,
                reasoning=self.planning_reasoning,
                verbose=1 if self.verbose else 0,
            )
            planner._model_options = self._planning_model_options(model)
            planner._count_usage = self._record_model_llm_usage
            if planner.tools:
                ask = partial(self._ask_planner_agent, planner)
            elif not self._using_custom_llm and model == self.llm:
                ask = self._planning_text
            else:
                ask = partial(self._ask_planner_model, planner)
            planner._completer = partial(self._request_plan, ask)
            self._planning_agent, self._planning_agent_model = planner, model
        return self._planning_agent

    @serial_aturn
    async def _astart_with_planning(self, prompt: str, **kwargs):
        """Own cancellation for planning and all the turns it starts."""
        explicit = kwargs.get("cancel_token") is not None
        source = kwargs["cancel_token"] if explicit else getattr(self, "interrupt_controller", None)
        cancel = self._turn_cancel_token(source, explicit=explicit)
        if cancel is not None:
            kwargs["cancel_token"] = cancel
        try:
            return await self._aexecute_plan(prompt, cancel, **kwargs)
        finally:
            if cancel is not None:
                if cancel.timed_out:
                    self._last_stop_reason = "timeout"
                cancel.close()

    def _mark_planned_turn_blocked(self):
        state = _planned_turn_block.get()
        if state is not None and state.agent is self:
            state.blocked = True

    @contextmanager
    def _track_planned_turn(self):
        state = _PlannedTurn(self)
        token = _planned_turn_block.set(state)
        try:
            yield state
        except BudgetExceededError:
            self._last_stop_reason = "error"  # the budget ended the planning or a step of the plan
            raise
        finally:
            _planned_turn_block.reset(token)

    def _fail_planning(self, result, message):
        self._last_stop_reason = _PLANNING_FAILED
        self._last_error = self._last_error or RuntimeError(message)
        return result

    def _finish_planned_turn(self, result, turn):
        from .run_outcome import PROVIDER_BLOCK_REASONS

        if self.last_stop_reason not in (*PROVIDER_BLOCK_REASONS, *_CUT_REASONS):
            if turn.blocked:
                return self._fail_planning(result, "A planned turn was blocked by a guardrail or hook")
            if result is None:
                return self._fail_planning(result, "A planned turn did not complete")
        return result

    def _plan_step_prompt(self, step, results):
        """The step, with the earlier results that the chat history does not already hold.

        With context management all are repeated, as it may drop them from the request.
        """
        known = [] if self.context_manager else [message.get("content") for message in self.chat_history]
        context = "".join(
            f"\n\nStep {r['step']} result: {r['result'] if r['result'] else 'No result'}"
            for r in results if r["result"] not in known
        )
        if not context:
            return step.description
        return f"{step.description}\n\nContext from previous steps:\n{context}"

    def _shows_plan(self, output_override=None):
        """Whether start() prints the plan panels: always, unless a quiet output mode was chosen."""
        from ..config.presets import OUTPUT_PRESETS

        settings = OUTPUT_PRESETS.get(output_override) if isinstance(output_override, str) else None
        if settings is None:
            config = getattr(self, "_output_config", None)
            if config is None:
                return True
            settings = vars(config)
        if settings.get("json_output"):
            return False
        return any(settings.get(key) for key in (
            "verbose", "actions_trace", "editor_output", "metrics", "output_file"))

    async def _aexecute_plan(self, prompt, cancel, **kwargs):
        from .run_outcome import PROVIDER_BLOCK_REASONS, classify_finish_reason

        def check_cancelled():
            if cancel is not None:
                cancel.check()

        failed = self._fail_planning

        async def execute_prompt(step_prompt, final=True):
            self._last_error = None
            options = kwargs if final else {**kwargs, **_NO_OUTPUT_SCHEMA}
            with self._track_planned_turn() as turn:
                result = await self.achat(step_prompt, **options)
            check_cancelled()
            return self._finish_planned_turn(result, turn)

        check_cancelled()
        self._last_stop_reason = "completed"
        self._last_error = None
        planning_prompt = self._resolve_skill_invocation(prompt)
        allowed, planning_prompt = await self._aprepare_guarded_prompt(planning_prompt)
        check_cancelled()
        if not allowed:
            return failed(planning_prompt, "The planning input was blocked by a guardrail")
        allowed, planning_prompt = await self._aprepare_before_agent_prompt(planning_prompt, kwargs.get("tools"))
        check_cancelled()
        if not allowed:
            return failed(None, "The planning input was blocked by a BEFORE_AGENT hook")
        planner = self._get_planning_agent()
        planner_prompt = planner._format_planning_prompt(planning_prompt, [self], None, None)
        if self._plans_on_native_client():
            with self._track_planned_turn() as turn:
                completion = await self._achat_completion_with_retry_dispatch(
                    messages=[{"role": "user", "content": planner_prompt}],
                    tools=[],
                    stream=False,
                    emit_events=False,
                    cancel_token=cancel,
                )
            check_cancelled()
            choices = getattr(completion, "choices", None)
            if choices:
                choice = choices[0]
                reason = classify_finish_reason(
                    getattr(choice, "finish_reason", None),
                    getattr(getattr(choice, "message", None), "refusal", None),
                )
                if reason in PROVIDER_BLOCK_REASONS:
                    self._last_stop_reason = reason
                    return None
            response = self._extract_llm_response_content(completion)
        else:
            from .chat_mixin import _stop_scope
            from .tool_execution import abandoned_stop

            stop = abandoned_stop()

            def check_needed():
                if stop.is_set():
                    raise InterruptedError("Nobody waits for this plan any more")

            failure = None
            try:
                # The same request as in start(), off the event loop. Cancelling cannot stop a
                # thread, so once nobody waits for the plan its worker leaves the request behind.
                with self._track_planned_turn() as turn, _stop_scope(stop):
                    try:
                        response = await arun_limited(check_cancelled, asyncio.to_thread(
                            run_limited, check_needed, planner._completer, planner_prompt, verbose=False))
                    except BaseException:
                        stop.set()
                        raise
                if response is None:  # chat() of the agent with the planning tools keeps its error
                    failure = getattr(planner._agent, "_last_error", None)
            except ImportError as error:
                failure = error
            check_cancelled()
            if isinstance(failure, ImportError):  # LiteLLM is not installed
                logger.warning("Agent %s: planning was skipped, answering without a plan: %s", self.name, failure)
                return await execute_prompt(prompt)
            self._last_error = failure
            if not turn.blocked:
                if self._last_stop_reason in PROVIDER_BLOCK_REASONS:
                    return None
                reason = (planner._agent.last_stop_reason if planner._agent is not None
                          else getattr(planner._llm, "_last_stop_reason", None))
                if reason in PROVIDER_BLOCK_REASONS:
                    self._last_stop_reason = reason
                    return None
        if turn.blocked or not response:
            return failed(None, "The planning model did not produce a plan")

        plan = planner._parse_plan_response(response)
        if not plan.steps:
            return failed(None, "The planning model returned an empty plan")

        results = []
        for i, step in enumerate(plan.steps, start=1):
            result = await execute_prompt(self._plan_step_prompt(step, results), final=len(plan.steps) == 1)
            if self.last_stop_reason in (*PROVIDER_BLOCK_REASONS, *_CUT_REASONS, _PLANNING_FAILED):
                return result
            results.append({"step": i, "description": step.description, "result": result})

        if len(results) == 1:
            return results[0]["result"]
        return await execute_prompt(self._planning_compilation_prompt(results))

    def _start_with_planning(self, prompt: str, *, show_progress: bool = True, **kwargs):
        """Execute with planning mode - creates plan then executes each step."""
        from .run_outcome import PROVIDER_BLOCK_REASONS

        console = _get_console()() if show_progress else None

        def show(message):
            if console is not None:
                console.print(message)

        def execute_prompt(step_prompt, final=True):
            self._last_error = None
            options = kwargs if final else {**kwargs, **_NO_OUTPUT_SCHEMA}
            with self._track_planned_turn() as turn:
                result = self.chat(step_prompt, **options)
            return self._finish_planned_turn(result, turn)

        self._last_stop_reason = "completed"
        self._last_error = None
        
        # Step 1: Create the plan
        show("\n[bold blue]📋 PLANNING PHASE[/bold blue]")
        show("[dim]Creating implementation plan...[/dim]\n")
        
        # The input takes the same checks as in astart() before it is sent for a plan.
        allowed, planning_prompt, error = self._validate_input_with_guardrail(prompt)
        if not allowed:
            logger.warning("Agent %s: input blocked by guardrail: %s", self.name, error)
            self._last_guardrail_error = error
            return self._fail_planning(
                self._guardrail_blocked_message(error), "The planning input was blocked by a guardrail")
        allowed, planning_prompt = self._prepare_before_agent_prompt(planning_prompt, kwargs.get("tools"))
        if not allowed:
            return self._fail_planning(None, "The planning input was blocked by a BEFORE_AGENT hook")
        from ..planning.planner import _accepts_verbose

        planner = self._get_planning_agent()
        plan_kwargs = {"request": planning_prompt, "agents": [self]}
        if _accepts_verbose(planner.create_plan_sync):
            plan_kwargs["verbose"] = bool(self.verbose) and bool(show_progress)
        with self._track_planned_turn() as turn:
            plan = planner.create_plan_sync(**plan_kwargs)
        if turn.blocked:
            return self._fail_planning(None, "The planning model call was blocked by a hook")

        if not plan or not plan.steps:
            show("[yellow]⚠️ Planning failed, falling back to direct execution[/yellow]")
            return execute_prompt(prompt)
        
        # Display the plan
        if console is not None:
            from rich.markdown import Markdown
            from rich.panel import Panel

            console.print(Panel(
                Markdown(plan.to_markdown()),
                title="[bold green]Generated Plan[/bold green]",
                border_style="green",
            ))
        
        # Step 2: Execute each step
        show("\n[bold blue]🚀 EXECUTION PHASE[/bold blue]\n")
        
        results = []
        
        for i, step in enumerate(plan.steps):
            progress = (i + 1) / len(plan.steps)
            bar_length = 30
            filled = int(bar_length * progress)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            show(f"[dim]Progress: [{bar}] {progress * 100:.0f}%[/dim]")
            show(f"\n[bold]📌 Step {i + 1}/{len(plan.steps)}:[/bold] {step.description[:60]}...")
            
            # Execute the step
            result = execute_prompt(self._plan_step_prompt(step, results), final=len(plan.steps) == 1)
            if self.last_stop_reason in (*PROVIDER_BLOCK_REASONS, *_CUT_REASONS, _PLANNING_FAILED):
                show(f"   [red]❌ Step {i + 1} failed; stopping plan[/red]")
                return result
            results.append({"step": i + 1, "description": step.description, "result": result})
            
            show("   [green]✅ Completed[/green]")
        
        show("\n[bold green]🎉 EXECUTION COMPLETE[/bold green]")
        show(f"[dim]Progress: [{'█' * bar_length}] 100%[/dim]")
        show(f"Completed {len(plan.steps)}/{len(plan.steps)} steps!\n")
        
        # Compile all results into a comprehensive final output
        if len(results) > 1:
            show("\n[bold blue]📝 COMPILING FINAL REPORT[/bold blue]")
            show("[dim]Creating comprehensive output from all steps...[/dim]\n")
            return execute_prompt(self._planning_compilation_prompt(results))

        # Return the single result if only one step
        return results[0]["result"] if results else None

    @staticmethod
    def _planning_compilation_prompt(results):
        all_results_text = "\n\n".join(
            f"## Step {r['step']}: {r['description']}\n\n{r['result']}"
            for r in results
        )
        return f"""You are tasked with compiling a comprehensive, detailed report from the following research steps.

IMPORTANT: Write a DETAILED and COMPREHENSIVE report. Do NOT summarize or compress the information. 
Include ALL relevant details, data, statistics, and findings from each step.
Organize the information logically with clear sections and subsections.

## Research Results to Compile:

{all_results_text}

## Instructions:
1. Combine all the information into a single, well-organized document
2. Preserve ALL details, numbers, statistics, and specific findings
3. Use clear headings and subheadings
4. Do not omit any important information
5. Make it comprehensive and detailed

Write the complete compiled report:"""

    def switch_model(self, new_model: str) -> None:
        """
        Switch the agent's LLM model while preserving conversation history.
        
        Args:
            new_model: The new model name to switch to (e.g., "gpt-4o", "claude-3-sonnet")
        """
        from ..llm.model_providers import qualify_model_for_route
        new_model = qualify_model_for_route(
            new_model,
            base_url=self._openai_base_url,
            settings=getattr(self, "_llm_init_params", None),
        )
        # Serialise against an in-flight sync model fallback (which also swaps
        # self.llm / self._unified_dispatcher) so the two can't interleave.
        # A turn with a model of its own keeps it; the switch is for the later ones.
        with self._get_model_fallback_lock().sync(), self._bind_turn_model(None):
            # Resolve params BEFORE mutating self.llm so cross-provider
            # credential stripping compares against the previous primary model.
            params = self._resolve_switched_llm_params(new_model)

            # Store the new model name
            self.llm = new_model

            # Drop any cached dispatcher bound to the old model so the next
            # chat()/achat() rebuilds against new_model. Without this, the
            # OpenAI path keeps dispatching on the old model even though
            # self.llm now reads the new name (mirrors _apply_default_llm).
            if getattr(self, '_unified_dispatcher', None) is not None:
                self._unified_dispatcher = None

            # Recreate the LLM instance with the new model
            adapted = None
            if isinstance(new_model, str) and "/" in new_model:
                from ..llm.provider_registry import resolve_adapted_llm_provider
                adapted = resolve_adapted_llm_provider(new_model, params)
            if adapted is not None:
                self._llm_instance = adapted
                self._llm_init_params = dict(params)
                self._using_custom_llm = True
                self._wire_deferred_history_callback()
            else:
                try:
                    from ..llm.llm import LLM
                    self._llm_instance = LLM(**params)
                    self._llm_init_params = dict(params)
                    self._using_custom_llm = True
                    self._wire_deferred_history_callback()
                except ImportError:
                    # If LLM class not available, just update the model string
                    if getattr(self, '_llm_init_params', None) is not None:
                        self._llm_init_params = dict(params)

    @overload
    def start(self, prompt: Optional[str] = None, *, stream: Literal[True], **kwargs: Any) -> Generator[str, None, None]: ...
    @overload
    def start(self, prompt: Optional[str] = None, *, output_pydantic: Type[_OutputT], stream: Literal[False] = ..., **kwargs: Any) -> Optional[_OutputT]: ...
    @overload
    def start(self, prompt: Optional[str] = None, *, output_pydantic: None = None, stream: Literal[False], **kwargs: Any) -> Optional[str]: ...
    @overload
    def start(self, prompt: Optional[str] = None, **kwargs: Any) -> Union[str, "BaseModel", Generator[str, None, None], None]: ...

    def start(self, prompt: Optional[str] = None, **kwargs: Any) -> Union[str, "BaseModel", Generator[str, None, None], None]:
        """Start the agent interactively with verbose output.
        
        Beginner-friendly execution. Defaults to verbose output with streaming
        when running in a TTY. Use this for interactive/terminal usage where 
        you want to see output in real-time with rich formatting.
        
        Args:
            prompt: The input prompt to process. If not provided, uses the 
                    agent's instructions as the task (useful when instructions
                    already describe what the agent should do).
            **kwargs: Additional arguments:
                - stream (bool | None): Override streaming. None = auto-detect TTY
                - output (str): Output preset override (e.g., "silent", "verbose")
                
        Returns:
            - If streaming: Generator yielding response chunks
            - If not streaming: The complete response as a string
            
        Example:
            ```python
            # Minimal usage - instructions IS the task
            agent = Agent(instructions="Research AI trends and summarize")
            result = agent.start()  # Uses instructions as task
            
            # With explicit prompt (overrides/adds to instructions)
            agent = Agent(instructions="You are a helpful assistant")
            result = agent.start("What is 2+2?")  # Uses prompt as task
            ```
            
        Note:
            Unlike .run() which is always silent (production use), .start()
            enables verbose output by default when in a TTY for beginner-friendly
            interactive use. Use .run() for programmatic/scripted usage.
            
            If autonomy=True was set on the agent, start() automatically uses
            the autonomous loop (run_autonomous) instead of single-turn chat.
        """
        import sys
        
        # If no prompt provided, use instructions as the task
        if prompt is None:
            prompt = self.instructions or "Hello"
        
        prompt = _expand_prompt_variables(prompt)
        
        # Check if external managed backend is configured
        if hasattr(self, 'backend') and self.backend is not None:
            # Detect streaming preference BEFORE delegating (same logic as normal path)
            if 'stream' not in kwargs:
                if getattr(self, 'stream', None) is not None:
                    kwargs['stream'] = self.stream
                else:
                    kwargs['stream'] = sys.stdout.isatty()
            return self._delegate_to_backend(prompt, **kwargs)
        
        # ─────────────────────────────────────────────────────────────────────
        # UNIFIED AUTONOMY API: If autonomy is enabled, route to run_autonomous
        # This allows: Agent(autonomy=True) + agent.start("Task") to just work!
        # ─────────────────────────────────────────────────────────────────────
        if self.autonomy_enabled:
            auto_config = self.autonomy_config or {}
            mode = auto_config.get('mode', 'caller')
            
            if mode == 'iterative':
                # Iterative mode: use run_autonomous (backward compat for full_auto)
                timeout = kwargs.pop('timeout', None)
                max_iterations = auto_config.get('max_iterations', 20)
                completion_promise = auto_config.get('completion_promise')
                clear_context = auto_config.get('clear_context', False)
                
                return self.run_autonomous(
                    prompt=prompt,
                    max_iterations=max_iterations,
                    timeout_seconds=timeout,
                    completion_promise=completion_promise,
                    clear_context=clear_context,
                )
            else:
                # Caller mode: single chat() call, wrapper-equivalent
                # All init-time features (approval, doom-loop per-tool,
                # track_changes, sandbox, default_tools) are already wired.
                import time as time_module
                from datetime import datetime, timezone
                start_time = time_module.time()
                started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                
                # Load history from past sessions
                self._load_history_context()
                
                # chat() has no timeout param: enforce it via cooperative
                # cancellation (cancel_token), unless the caller supplied one.
                from .chat_mixin import _cut_by_limit, _emptied, _last_turn, _record_turns, _TurnCancelToken
                timeout = kwargs.pop('timeout', None)
                cancel = None
                if timeout is not None and timeout > 0 and kwargs.get('cancel_token') is None:
                    # Still honour stop requests on the agent's own controller
                    inner = self._turn_cancel_token(
                        getattr(self, "interrupt_controller", None), explicit=False
                    )
                    self._load_llm_before_clock(inner)
                    cancel = kwargs['cancel_token'] = _TurnCancelToken(
                        inner, deadline=time.monotonic() + timeout)

                # Use chat() — all tools, approval, doom-loop per-tool work
                try:
                    with _record_turns() as turns:
                        response = self.chat(prompt, **kwargs)
                except InterruptedError:
                    if cancel is None or cancel.reason != "timeout":
                        raise
                    return self._caller_mode_timeout_result(start_time, started_at)
                finally:
                    if cancel is not None and inner is not None:
                        inner.close()
                response_str = str(response) if response else ""
                turn = _last_turn(turns, self)
                # The LLM tool loop returns this text (LiteLLM) or nothing
                # (native) when the timeout stops it, so the run did not finish.
                # An answer that the guardrail emptied is still an answer.
                if (
                    cancel is not None
                    and cancel.is_set()
                    and cancel.reason == "timeout"
                    and not _emptied(turn, response)
                    and (not response_str or (
                        _cut_by_limit(turns, self, response) if turn
                        else response_str.startswith("Task interrupted: timeout")))
                ):
                    return self._caller_mode_timeout_result(start_time, started_at)
                
                # Auto-save session after chat
                self._auto_save_session()
                
                return self._caller_mode_result(response, turns, start_time, started_at)
        
        # Load history from past sessions
        self._load_history_context()
        
        # Determine if we're in an interactive TTY
        is_tty = sys.stdout.isatty()
        
        # Determine streaming behavior
        # Priority: explicit kwarg > agent's stream attribute > TTY detection
        stream_requested = kwargs.get('stream')
        if stream_requested is None:
            # Check agent's stream attribute first
            if getattr(self, 'stream', None) is not None:
                stream_requested = self.stream
            else:
                # Auto-detect: stream if stdout is a TTY (interactive terminal)
                stream_requested = is_tty
        
        # ─────────────────────────────────────────────────────────────────────
        # Enable verbose output in TTY for beginner-friendly interactive use
        # Priority: agent's explicit output config > start() override > TTY auto
        # ─────────────────────────────────────────────────────────────────────
        original_verbose = self.verbose
        original_markdown = self.markdown
        output_override = kwargs.pop('output', None)  # Pop to prevent passing to chat()
        
        # Check if agent was configured with explicit output mode (not default)
        # If so, respect it and don't auto-enable verbose for TTY
        has_explicit_output = getattr(self, '_has_explicit_output_config', False)
        
        from .chat_mixin import _record_turns
        recording = ExitStack()
        turns = recording.enter_context(_record_turns())
        try:
            # Apply output override from start() call if provided
            if output_override:
                # Apply explicit output preset for this call
                from ..config.presets import OUTPUT_PRESETS
                if output_override in OUTPUT_PRESETS:
                    preset = OUTPUT_PRESETS[output_override]
                    self.verbose = preset.get('verbose', False)
                    self.markdown = preset.get('markdown', False)
            # Only auto-enable verbose for TTY if NO explicit output was configured
            elif is_tty and not has_explicit_output:
                self.verbose = True
                self.markdown = True
            
            # Check if planning mode is enabled
            if self.planning:
                kwargs.setdefault("show_progress", self._shows_plan(output_override))
                result = self._start_with_planning(prompt, **kwargs)
            elif stream_requested:
                # Return a generator for streaming response
                if kwargs.get('output_pydantic') or kwargs.get('output_json'):
                    import warnings
                    warnings.warn(
                        "start(stream=True) yields raw text chunks; output_pydantic/output_json "
                        "is not applied. Use stream=False to get the parsed result.",
                        UserWarning, stacklevel=2,
                    )
                kwargs['stream'] = True
                return self._save_after_stream(self._start_stream(prompt, **kwargs))
            else:
                # Return regular chat response with animated working status
                kwargs['stream'] = False
                
                # Show animated status during LLM call if verbose
                if self.verbose and is_tty:
                    from ..main import PRAISON_COLORS
                    import time as time_module
                    
                    console = _get_console()()
                    start_time = time_module.time()
                    
                    # ─────────────────────────────────────────────────────────────
                    # Shared state for dynamic status messages (thread-safe)
                    # Updated by callbacks during tool execution
                    # ─────────────────────────────────────────────────────────────
                    current_status = ["Analyzing query..."]
                    tools_called = []
                    
                    # Register a temporary callback to track tool calls
                    def status_tool_callback(**kwargs):
                        tool_name = kwargs.get('tool_name', '')
                        if tool_name:
                            tools_called.append(tool_name)
                            current_status[0] = f"Calling tool: {tool_name}..."
                    
                    # Our status line takes tool_call for this run's thread only
                    # (main._tool_call_override); the global registry is untouched.
                    from ..main import _tool_call_override
                    
                    # Animation state
                    result_holder = [None]
                    error_holder = [None]
                    
                    # Temporarily disable verbose in chat to prevent duplicate output
                    original_verbose_chat = self.verbose
                    
                    @_bind_turn_id(self)  # the steering check below belongs to the turn of chat()
                    def run_chat():
                        _override_token = _tool_call_override.set(status_tool_callback)
                        try:
                            # Suppress verbose during animation - we'll display result ourselves
                            self.verbose = False
                            current_status[0] = "Sending to LLM..."
                            
                            # Check for steering messages before starting chat
                            chat_prompt = prompt
                            if hasattr(self, '_check_steering_messages'):
                                try:
                                    steering_msg = self._check_steering_messages()
                                    if steering_msg:
                                        # Inject steering message into prompt with clear separator
                                        chat_prompt = self._prompt_with_steering(prompt, [{"content": steering_msg}])
                                        current_status[0] = "Processing steering guidance..."
                                except Exception as e:
                                    logger.warning(f"Steering check failed, continuing without steering: {e}")
                                    current_status[0] = "Steering failed, proceeding normally..."
                            # Outside the ``try``: a failed or stopped turn is not run again.
                            result_holder[0] = self.chat(chat_prompt, **kwargs)
                                
                            current_status[0] = "Finalizing response..."
                        except Exception as e:
                            error_holder[0] = e
                        finally:
                            self.verbose = original_verbose_chat
                            _tool_call_override.reset(_override_token)
                    
                    # Start chat in background thread
                    # daemon: a Ctrl-C in the display loop must not leave the
                    # process waiting on an in-flight LLM call to exit.
                    chat_thread = threading.Thread(target=contextvars.copy_context().run, args=(run_chat,), daemon=True)
                    chat_thread.start()
                    
                    from rich.panel import Panel
                    from rich.text import Text
                    from rich.markdown import Markdown
                    
                    # ─────────────────────────────────────────────────────────────
                    # Smart Agent Info: Only show if user provided meaningful info
                    # Skip if using defaults ("Agent"/"Assistant") with single agent
                    # ─────────────────────────────────────────────────────────────
                    has_custom_name = self.name and self.name not in ("Agent", "agent", None, "")
                    has_custom_role = self.role and self.role not in ("Assistant", "AI Assistant", "assistant", None, "")
                    has_tools = bool(self.tools)
                    
                    show_agent_info = has_custom_name or has_custom_role or has_tools
                    
                    agent_panel = None
                    if show_agent_info:
                        agent_info_parts = []
                        if has_custom_name:
                            agent_info_parts.append(f"[bold {PRAISON_COLORS['task']}]👤 Agent:[/] [{PRAISON_COLORS['agent_text']}]{self.name}[/]")
                        if has_custom_role:
                            agent_info_parts.append(f"[bold {PRAISON_COLORS['metrics']}]Role:[/] [{PRAISON_COLORS['agent_text']}]{self.role}[/]")
                        if has_tools:
                            tools_list = [t.__name__ if hasattr(t, '__name__') else str(t) for t in self.tools][:5]
                            tools_str = ", ".join(f"[italic {PRAISON_COLORS['response']}]{tool}[/]" for tool in tools_list)
                            agent_info_parts.append(f"[bold {PRAISON_COLORS['agent']}]Tools:[/] {tools_str}")
                        
                        agent_panel = Panel(
                            "\n".join(agent_info_parts), 
                            border_style=PRAISON_COLORS["agent"], 
                            title="[bold]Agent Info[/]", 
                            title_align="left", 
                            padding=(1, 2)
                        )
                    
                    # Create task panel
                    task_panel = Panel.fit(
                        Markdown(prompt) if self.markdown else Text(prompt),
                        title="Task",
                        border_style=PRAISON_COLORS["task"]
                    )
                    
                    # Show initial panels (agent info if applicable, then task)
                    if agent_panel:
                        console.print(agent_panel)
                    console.print(task_panel)
                    
                    # ─────────────────────────────────────────────────────────────
                    # Animate with Rich.Status showing DYNAMIC status from callbacks
                    # ─────────────────────────────────────────────────────────────
                    with console.status(
                        f"[bold yellow]Working...[/]  {current_status[0]}", 
                        spinner="dots",
                        spinner_style="yellow"
                    ) as status:
                        last_status = current_status[0]
                        while chat_thread.is_alive():
                            # Wait on the thread, not a fixed sleep: the loop
                            # ends the moment the turn does (R-04, was +150 ms).
                            chat_thread.join(0.15)
                            # Only update if status changed (reduces flicker)
                            if current_status[0] != last_status:
                                last_status = current_status[0]
                            status.update(f"[bold yellow]Working...[/]  {current_status[0]}")
                    
                    # Calculate elapsed time
                    elapsed = time_module.time() - start_time
                    
                    # Re-raise any error from chat
                    if error_holder[0]:
                        raise error_holder[0]
                    
                    result = result_holder[0]
                    
                    # Display response panel
                    response_panel = Panel.fit(
                        Markdown(str(result)) if self.markdown else Text(str(result)),
                        title=f"Response ({elapsed:.1f}s)",
                        border_style=PRAISON_COLORS["response"]
                    )
                    console.print(response_panel)
                    
                    # Show tool activity summary if tools were called (deduplicated)
                    if tools_called:
                        # Use dict.fromkeys to preserve order while removing duplicates
                        unique_tools = list(dict.fromkeys(tools_called))
                        tools_summary = ", ".join(unique_tools)
                        console.print(f"[dim]🔧 Tools used: {tools_summary}[/dim]")
                else:
                    result = self.chat(prompt, **kwargs)
            
            # Auto-save session if enabled
            self._auto_save_session()
            
            # Auto-save output to file if configured
            if result and self._output_file:
                self._save_answer(result, turns)
            
            return result
        finally:
            recording.close()
            # Restore original output settings
            self.verbose = original_verbose
            self.markdown = original_markdown

    def learn_skill(self, request: str, **kwargs: Any) -> Union[str, Generator[str, None, None], None]:
        """Author a grounded, reusable skill from sources you describe.

        Point the agent at real source material — a directory of code, API docs,
        PDFs/manuals, configs, pasted notes, or "what we just did in this chat" —
        and it gathers them with the tools it already has (file read, fetch, PDF
        read) and authors **one grounded SKILL.md** via the ``skill_manage`` tool.

        House-style rules keep self-written skills trustworthy: only flags, paths,
        and APIs that appear verbatim in the source are used (never invented), the
        SKILL.md is kept tight (~100-200 lines), and long material is moved to
        supporting files referenced by relative path. The result is a permanent,
        reusable skill, immediately invocable like any other skill.

        This is the **skill authoring** path and is intentionally distinct from
        the memory ``learn=`` constructor param (conversation→memory extraction)
        and the automatic ``self_improve`` loop. It is a prompt + entry point on
        top of existing tools, not a new distillation engine: it ensures
        ``skill_manage`` is available, then runs a single turn with :meth:`start`.

        Args:
            request: Natural-language description of the sources to learn from and
                the skill to produce, e.g.
                ``"Read ./my-repo and the docs in ./docs/*.pdf and make a
                'deploy-flow' skill"``.
            **kwargs: Additional arguments forwarded to :meth:`start`.

        Returns:
            The agent's response (the authored skill summary), as returned by
            :meth:`start`.

        Example::

            agent = Agent()
            agent.learn_skill("Read ./my-repo and make a 'deploy-flow' skill")
        """
        from praisonaiagents.skills import build_learn_prompt

        self._ensure_skill_management_tools()
        return self.start(build_learn_prompt(request), **kwargs)

    async def alearn_skill(self, request: str, **kwargs: Any) -> Union[str, Generator[str, None, None], None]:
        """Async variant of :meth:`learn_skill` (parity with ``start``/``astart``).

        Ensures ``skill_manage`` is available, then awaits a single turn via
        :meth:`astart` so async callers never block the event loop.

        Args:
            request: See :meth:`learn_skill`.
            **kwargs: Additional arguments forwarded to :meth:`astart`.

        Returns:
            The agent's response (the authored skill summary).
        """
        from praisonaiagents.skills import build_learn_prompt

        self._ensure_skill_management_tools()
        return await self.astart(build_learn_prompt(request), **kwargs)

    def learn(self, request: str, **kwargs: Any) -> Union[str, Generator[str, None, None], None]:
        """Backward-compatible alias for :meth:`learn_skill`.

        Retained so existing ``agent.learn("...")`` calls keep working. Prefer
        :meth:`learn_skill` to avoid confusion with the memory ``learn=`` param.
        """
        return self.learn_skill(request, **kwargs)

    async def alearn(self, request: str, **kwargs: Any) -> Union[str, Generator[str, None, None], None]:
        """Backward-compatible async alias for :meth:`alearn_skill`."""
        return await self.alearn_skill(request, **kwargs)

    def optimize_instructions(
        self,
        evalset: List[Any],
        *,
        metric: Optional[Any] = None,
        scorer: Optional[Any] = None,
        criteria: str = "",
        n_candidates: int = 6,
        apply: bool = True,
    ) -> Any:
        """Optimise this agent's own ``instructions`` against an eval set.

        Opt-in, off by default. Generates ``n_candidates`` instruction variants,
        scores each over ``evalset`` (LLM ``Judge`` by default, or a numeric
        ``metric`` you supply), keeps the highest-scoring one, and — when
        ``apply=True`` — writes it back to ``self.instructions``.

        Args:
            evalset: List of ``(prompt, expected)`` cases to score candidates on.
            metric: Optional numeric metric ``(output, expected) -> float``.
                When set, empirical scoring replaces the LLM Judge.
            scorer: Optional custom ``Judge`` instance (ignored if ``metric`` set).
            criteria: Optional criteria for the default Judge.
            n_candidates: Number of instruction variants to try (default: 6).
            apply: Write the winning instructions back to the agent (default: True).

        Returns:
            ``OptimizeResult`` with ``best_instructions``, ``best_score``,
            ``base_score`` and the full ``trials`` list.

        Example::

            result = agent.optimize_instructions(
                evalset=[("summarise X", gold_x)], metric=rouge_l,
            )
            print(result.best_score, result.best_instructions)
        """
        from praisonaiagents.eval.prompt_optimizer import PromptOptimizer

        return PromptOptimizer(
            self,
            evalset,
            scorer=scorer,
            metric=metric,
            criteria=criteria,
            n_candidates=n_candidates,
            apply=apply,
        ).optimize()

    async def aoptimize_instructions(
        self,
        evalset: List[Any],
        *,
        metric: Optional[Any] = None,
        scorer: Optional[Any] = None,
        criteria: str = "",
        n_candidates: int = 6,
        apply: bool = True,
    ) -> Any:
        """Async twin of :meth:`optimize_instructions`.

        The optimiser runs synchronous agent calls internally; this variant
        offloads the run to a worker thread so async callers never block the
        event loop.
        """
        import asyncio

        return await asyncio.to_thread(
            self.optimize_instructions,
            evalset,
            metric=metric,
            scorer=scorer,
            criteria=criteria,
            n_candidates=n_candidates,
            apply=apply,
        )

    def _ensure_skill_management_tools(self) -> None:
        """Ensure the agent has the ``skill_manage`` tool for authoring skills.

        Adds the skill-management tool (and lightweight file readers) to
        ``self.tools`` if they are not already present, so :meth:`learn` can
        author a skill without the caller wiring tools manually. Idempotent.
        """
        if not hasattr(self, 'tools') or self.tools is None:
            self.tools = []

        def _tool_id(tool: Any) -> str:
            # Mirror tool_execution.py: handle callables, dict/JSON specs, and
            # anything else via a stable string fallback so dedup never lets a
            # dict-form spec slip past the callable form (or vice versa).
            name = getattr(tool, '__name__', None)
            if isinstance(tool, dict):
                name = name or tool.get('name') or (tool.get('function') or {}).get('name')
            return name or str(tool)

        existing_names = {_tool_id(t) for t in self.tools}

        try:
            from praisonaiagents.tools.skill_tools import (
                skill_manage,
                read_skill_file,
                list_skill_scripts,
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(f"Could not import skill tools for learn_skill(): {exc}")
            return

        for tool in (skill_manage, read_skill_file, list_skill_scripts):
            if _tool_id(tool) not in existing_names:
                self.tools.append(tool)
                existing_names.add(_tool_id(tool))

    def execute(self, task: Any, context: Optional[Any] = None) -> Optional[Union[str, "BaseModel"]]:
        """Execute a task synchronously - backward compatibility method"""
        if hasattr(task, 'description'):
            prompt = task.description
        elif isinstance(task, str):
            prompt = task
        else:
            prompt = str(task)
        return self.chat(prompt)

    async def aexecute(self, task, context=None) -> Optional[Union[str, "BaseModel"]]:
        """Execute a task asynchronously - backward compatibility method"""
        if hasattr(task, 'description'):
            prompt = task.description
        elif isinstance(task, str):
            prompt = task
        else:
            prompt = str(task)
        # Extract task info if available
        task_name = getattr(task, 'name', None)
        task_description = getattr(task, 'description', None)
        task_id = getattr(task, 'id', None)
        return await self.achat(prompt, task_name=task_name, task_description=task_description, task_id=task_id)

    async def execute_tool_async(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, tools_override: Optional[List] = None) -> Any:
        """Async version of execute_tool with retry policy support.

        The model receives the tool's compact view when it declares one, after
        every hook and trace has seen the full result (as on the sync path).
        """
        if self._turn_is_over():  # e.g. stopped by an earlier tool of the same reply
            return self._tool_not_started(function_name)
        if (getattr(self, '_tool_search_config', None) is not None and
                function_name in ("tool_search", "tool_describe", "tool_call")):
            result = self._handle_bridge_tool_call(
                function_name, arguments, tool_call_id,
                execute=lambda *call: self.execute_tool_async(*call, tools_override=tools_override),
            )
            return await result if inspect.isawaitable(result) else result
        from ..hooks.middleware import work_clock
        from .tool_execution import _ToolArgumentError, _retry_key_for
        if hasattr(self, "_clean_tool_arguments"):
            try:  # hooks and traces see the names the tool will get
                arguments = self._clean_tool_arguments(function_name, arguments, tools_override)
            except _ToolArgumentError:
                pass  # refused in _execute_tool_async_impl
        holder = {}
        token = _model_facing_holder.set(holder)
        # Middleware can call its downstream handler more than once per dispatch.
        key_token = _tool_retry_key.set(_retry_key_for(function_name, arguments))
        # A call made by a hook or tool of another call must not touch its clock.
        clock_token = work_clock.set(None)
        try:
            result = await self._execute_tool_async_dispatch(function_name, arguments, tool_call_id, tools_override)
        finally:
            work_clock.reset(clock_token)
            _tool_retry_key.reset(key_token)
            _model_facing_holder.reset(token)
        result = _swap_in_model_facing(result, holder)
        # Small test classes use this mixin alone, without the sync tool methods.
        return self._note_tool_result(result) if hasattr(self, "_note_tool_result") else result

    async def _gate_tool_async(self, function_name: str, arguments: Dict[str, Any], tools_override=None):
        """BEFORE_TOOL hook, loop detection and argument validation, once per call.

        Same order as the sync path. Returns ``(refusal, blocked_result)``:
        a refusal is the final answer (no AFTER_TOOL), a blocked result replaces
        the tool's own and still goes through AFTER_TOOL. Both None: run the tool.
        """

        # Record the tool name for this turn so the self-improve review policy
        # sees async tool usage too (issue #3037). Mirrors the sync path in
        # _execute_tool_with_context; skipped during a guarded review turn so
        # the review's own calls are not tracked and cannot recurse. Locked so
        # concurrent turns on the same Agent don't corrupt the buffer (#3307).
        self._record_turn_tool(function_name)

        # A high-priority steering note stops the call and is answered as its result (as on the sync path).
        if hasattr(self, '_steering_refusal'):
            refusal = self._steering_refusal(function_name)
            if refusal is not None:
                return refusal, None

        # Enforce BEFORE_TOOL security hooks for every async caller,
        # mirroring the sync execute_tool path in tool_execution.py. Without
        # this the primary async path (_execute_unified_achat_completion) would
        # silently skip HookEvent.BEFORE_TOOL gating registered via
        # Agent(hooks=HookRegistry(...)). Zero overhead when no hooks apply.
        hook_runner = getattr(self, '_hook_runner', None)
        if hook_runner is not None:
            from ..hooks import HookEvent
            if hook_runner.registry.has_hooks(HookEvent.BEFORE_TOOL):
                from ..hooks import BeforeToolInput
                before_tool_input = BeforeToolInput(
                    session_id=getattr(self, '_session_id', 'default'),
                    cwd=os.getcwd(),
                    event_name=HookEvent.BEFORE_TOOL,
                    timestamp=str(time.time()),
                    agent_name=self.name,
                    tool_name=function_name,
                    tool_input=arguments,
                )
                before_results = await hook_runner.execute(
                    HookEvent.BEFORE_TOOL, before_tool_input, target=function_name
                )
                if hook_runner.is_blocked(before_results):
                    logger.warning(f"Tool {function_name} execution blocked by BEFORE_TOOL hook")
                    return f"Execution of {function_name} was blocked by security policy.", None
                for res in before_results:
                    if res.output and res.output.modified_input:
                        if hasattr(self, "_update_tool_arguments"):
                            self._update_tool_arguments(
                                function_name, arguments, res.output.modified_input, tools_override)
                        else:
                            arguments.update(res.output.modified_input)

        # Result-aware tool-loop detection (async parity with the sync path in
        # tool_execution.py). Without this, an agent driven via achat()/astart()
        # that repeatedly calls the same tool with the same args gets no
        # stuck-loop detection, while the identical sync agent would be caught.
        # Zero overhead when the detector is disabled.
        blocked_result = None
        if hasattr(self, '_ensure_loop_detector'):
            from . import loop_detection as _loop_detection
            _ld_history, _ld_config = self._ensure_loop_detector()
            if _ld_config.enabled:
                _loop_detection.record_tool_call(
                    _ld_history, function_name, arguments, _ld_config
                )
                _verdict = _loop_detection.detect_tool_loop(
                    _ld_history, function_name, arguments, _ld_config
                )
                if _verdict.get("stuck"):
                    if _verdict.get("level") == "critical":
                        # Async parity with the sync path in tool_execution.py:
                        # route the critical verdict through the unified approval
                        # pipeline (human override / per-project policy) instead
                        # of an unconditional hard stop. Use the native async
                        # helper so an async-only / event-loop-bound approval
                        # backend runs on *this* loop via ``approve_async``,
                        # preserving loop-bound resources — the sync bridge would
                        # otherwise run the backend on a throwaway worker-thread
                        # loop and turn its failure into a spurious denial.
                        _approved = await self._doom_loop_approved_async(
                            function_name, arguments, _verdict,
                        )
                        if _approved:
                            _loop_detection.reset_matching_history(
                                _ld_history, function_name, arguments
                            )
                        else:
                            blocked_result = {
                                "error": _verdict.get("message", "loop detected"),
                                "loop_blocked": True,
                            }
                    elif not getattr(self, '_loop_warned_this_turn', False):
                        self._loop_warned_this_turn = True
                        self._pending_self_correction = (
                            f"[System: repeated {_verdict.get('detector')} detected. "
                            f"Try a different approach. {_verdict.get('message', '')}]"
                        )

        validator = getattr(self, '_tool_validator', None)
        if validator is not None:
            try:
                # On a thread, as the policy gate: a validator may block on I/O.
                verdict = await asyncio.to_thread(validator.validate_args, function_name, arguments)
                if inspect.isawaitable(verdict):
                    verdict = await verdict
                refusal = self._tool_args_refusal(function_name, verdict)
            except Exception as e:  # noqa: BLE001 — a validator bug never breaks the tool (sync parity)
                logger.warning(f"Tool validator raised; skipping validation: {e}")
            else:
                if refusal is not None:
                    return refusal, None
        return None, blocked_result

    async def _after_tool_async(
        self, function_name, arguments, result, duration_ms, *, loop_blocked=False, show=None
    ):
        """AFTER_TOOL hook and outcome recording for a finished async tool call.

        ``await show(result)`` runs once, with the result as the hook leaves it.
        """

        def _record_async_loop_outcome(_result):
            # Back-fill the result hash so the result-aware detector can tell a
            # genuine stall (identical output) from legitimate polling (changing
            # output) on the async path too. Without this, records keep
            # result_hash=None and no-progress detection never accumulates a
            # streak, so async poll-loops go undetected. Mirrors the sync
            # back-fill in tool_execution.py.
            if hasattr(self, '_ensure_loop_detector'):
                from . import loop_detection as _loop_detection
                _ld_history, _ld_config = self._ensure_loop_detector()
                if _ld_config.enabled:
                    _loop_detection.record_tool_outcome(
                        _ld_history, function_name, arguments, _result, _ld_config
                    )
            # A successful tool is progress, not a doom loop, also when it returns None.
            tracker = getattr(self, '_doom_loop_tracker', None)
            if tracker is not None and not (
                isinstance(_result, dict) and _result.get("error")
            ):
                tracker.mark_progress(f"tool:{function_name}")
            # Autonomy can use this count as evidence that a tool executed.
            if not loop_blocked:
                self._autonomy_turn_tool_count = getattr(self, '_autonomy_turn_tool_count', 0) + 1
            return _result

        hook_runner = getattr(self, '_hook_runner', None)
        if hook_runner is not None:
            from ..hooks import HookEvent
            if hook_runner.registry.has_hooks(HookEvent.AFTER_TOOL):
                from ..hooks import AfterToolInput
                from .tool_execution import _tool_error
                after_tool_input = AfterToolInput(
                    session_id=getattr(self, '_session_id', 'default'),
                    cwd=os.getcwd(),
                    event_name=HookEvent.AFTER_TOOL,
                    timestamp=str(time.time()),
                    agent_name=self.name,
                    tool_name=function_name,
                    tool_input=arguments,
                    tool_output=result,
                    tool_error=_tool_error(result),
                    execution_time_ms=duration_ms,
                )
                after_results = await hook_runner.execute(
                    HookEvent.AFTER_TOOL, after_tool_input, target=function_name
                )
                # Honour a post-tool block so a redacted/denied result never
                # reaches the model (mirrors the BEFORE_TOOL block path above).
                if hook_runner.is_blocked(after_results):
                    reason = hook_runner.get_blocking_reason(after_results)
                    logger.warning(f"Tool {function_name} result blocked by AFTER_TOOL hook")
                    (_model_facing_holder.get() or {}).clear()  # the block wins over the view
                    reason = reason or f"Result of {function_name} was blocked by security policy."
                    if show is not None:
                        await show(reason)
                    return _record_async_loop_outcome(reason)
                # Read back any rewritten/redacted tool_output so a plugin can
                # scrub secrets before the result reaches the model.
                if getattr(after_tool_input, "tool_output", result) is not result:
                    result = after_tool_input.tool_output
                    (_model_facing_holder.get() or {}).clear()  # made from the output the hook replaced
                if show is not None:
                    await show(result)
                    show = None
                extra_context = hook_runner.aggregate_context(after_results)
                if extra_context:
                    from .tool_execution import _with_additional_context
                    result = _with_additional_context(result, extra_context)
                    _holder = _model_facing_holder.get()
                    if _holder is not None:
                        _holder.setdefault("annotations", []).insert(0, extra_context)  # sync order: hook context first
        if show is not None:
            await show(result)
        return _record_async_loop_outcome(result)

    async def _execute_tool_async_dispatch(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, tools_override: Optional[List] = None) -> Any:
        """Route an async tool call through the middleware chain (if any) then retry loop."""
        # Route async tool calls through the same tool middleware chain as the
        # sync path. The chain (before_tool/after_tool/wrap_tool_call) is
        # synchronous, so we run it in a worker thread and bridge its final
        # handler back to this event loop via run_coroutine_threadsafe.
        manager = self._get_tool_middleware_manager()
        if manager is not None:
            return await self._execute_tool_async_via_middleware(
                manager, function_name, arguments, tool_call_id, tools_override
            )
        return await self._execute_tool_async_with_retry(
            function_name, arguments, tool_call_id, tools_override
        )

    async def _execute_tool_async_via_middleware(
        self, manager, function_name, arguments, tool_call_id, tools_override
    ):
        """Drive the (sync) tool middleware chain around an async tool call.

        The middleware manager and its ``wrap_tool_call`` chain are synchronous
        by contract, so they run in a thread-pool worker; the innermost handler
        schedules the actual async execution back on the current running loop
        and blocks the worker on the result. Async before/after hooks run on
        that same loop. This preserves short-circuit,
        audit, and argument-mutation semantics for async tools.
        """
        from ..hooks import ToolRequest, ToolResponse, InvocationContext
        from ..hooks.middleware import run_sync_chain, work_clock_paused

        import concurrent.futures
        from .tool_execution import _hook_depth, _loop_tool_pool

        depth = _hook_depth.get()
        request = ToolRequest(
            tool_name=function_name,
            arguments=arguments,
            context=InvocationContext(
                agent_id=self.name,
                run_id=getattr(self, '_current_run_id', 'unknown'),
                session_id=getattr(self, '_session_id', None) or 'default',
                tool_name=function_name,
                metadata={"tool_call_id": tool_call_id},
                cancel_event=self._current_cancel_event(),
            ),
        )

        # Bound the worker thread's wait on the async tool by the same per-agent
        # tool timeout the direct path applies (ToolConfig.timeout, seconds). The
        # inner coroutine already wraps itself in asyncio.wait_for, but the worker
        # blocking on future.result() has no bound of its own: if the inner path
        # hangs (or no timeout is configured) the middleware worker would block a
        # thread-pool worker indefinitely. Give it a slightly larger grace bound so
        # the inner wait_for surfaces its structured timeout first when configured.
        tool_timeout = tool_limit(getattr(self, '_tool_timeout', None))
        worker_timeout = (tool_timeout + 1.0) if tool_timeout and tool_timeout > 0 else None

        _handled = []  # what the innermost handler returned, to spot a middleware rewrite

        def _final_handler(submit, req):
            clock = {}
            started = time.monotonic()
            try:
                result = submit(self._execute_tool_async_with_retry(
                    req.tool_name, req.arguments, tool_call_id, tools_override
                ), clock)
            except concurrent.futures.TimeoutError:
                # The scheduled coroutine did not finish within the bound. Request
                # cancellation on the running loop so it stops rather than leaking,
                # and surface the same structured timeout error the direct async
                # path returns (retryable=False: an uncancellable side effect must
                # not be re-run).
                logger.warning(
                    "Middleware async tool '%s' timed out after %ss (agent=%s, run_id=%s, tool_call_id=%s)",
                    req.tool_name,
                    tool_timeout,
                    self.name,
                    getattr(self, '_current_run_id', 'unknown'),
                    tool_call_id,
                )
                result = {
                    "error": f"Tool timed out after {tool_timeout}s",
                    "timeout": True,
                    "_praison_retryable": False,
                }

                async def _after_timeout():
                    with work_clock_paused():
                        return await self._after_tool_async(
                            req.tool_name, req.arguments, result, (time.monotonic() - started) * 1000)

                result = submit(_after_timeout())
            _handled.append(result)
            return ToolResponse(tool_name=req.tool_name, result=result)

        def _run_chain(submit):
            _hook_depth.set(depth + 1)  # in this chain's own context copy, which its tasks inherit
            return manager.execute_tool_call(request, lambda req: _final_handler(submit, req))

        # run_in_executor does not copy ContextVars (unlike asyncio.to_thread);
        # run the chain in a copy of the caller's context so hooked async tools
        # still see session identity, cancel state and the handoff chain.
        # The chain blocks its thread until the tool is done, and the tool needs
        # the default executor (policy checks), so it gets a pool of its own.
        # A tool may run another agent's hooked tool on this loop: each nesting
        # level has its own pool, so waiting outer chains never block inner ones.
        response = await run_sync_chain(_run_chain, _loop_tool_pool(f"hook{depth or ''}"), worker_timeout)
        final = response.result if isinstance(response, ToolResponse) else response
        # On the sync path middleware wraps the swap, so it sees (and may redact)
        # the compact view. Here it sees the full result: if it replaced that
        # result, its replacement wins over the view.
        holder = _model_facing_holder.get()
        if holder and not (_handled and final is _handled[-1]):
            holder.clear()
        return final

    async def _execute_tool_async_with_retry(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, tools_override: Optional[List] = None) -> Any:
        """One async tool call: gates, retry policy and AFTER_TOOL, framed by trace events.

        Emits ``tool_call_start``/``tool_call_end`` once per tool call, as the
        sync ``_execute_tool_with_context`` does. The default emitter is a
        disabled NoOp, so this costs nothing unless tracing is on.
        """
        from ..hooks.middleware import work_clock, work_clock_paused
        from ..trace.context_events import get_context_emitter
        from ..streaming.events import StreamEventType
        (_model_facing_holder.get() or {}).clear()  # a middleware retry must not inherit an earlier view
        _trace_emitter = get_context_emitter()
        _trace_emitter.tool_call_start(self.name, function_name, arguments)
        # Same TOOL_CALL_* stream lifecycle as the sync path (AG-UI/AIUI consumers).
        _get_stream_emitter = getattr(self, "_get_existing_stream_emitter", None)
        _stream_emitter = _get_stream_emitter() if _get_stream_emitter else None
        _stream_active = _stream_emitter is not None and _stream_emitter.has_callbacks
        _tool_start_time = time.time()
        _trace_open = True
        _end_event = None

        async def _show(shown):
            nonlocal _end_event
            if _stream_active:
                _a2ui = (_model_facing_holder.get() or {}).get("a2ui")
                result_event = self._tool_stream_event(
                    StreamEventType.TOOL_CALL_RESULT, function_name, arguments, tool_call_id, shown, _duration_ms,
                    a2ui=_a2ui,
                )
                # Build the end event before the hook's note can mutate the result.
                _end_event = self._tool_stream_event(
                    StreamEventType.TOOL_CALL_END, function_name, arguments, tool_call_id, shown, _duration_ms,
                    a2ui=_a2ui,
                )
                await _stream_emitter.emit_async(result_event)

        try:
            if _stream_active:
                await _stream_emitter.emit_async(self._tool_stream_event(
                    StreamEventType.TOOL_CALL_START, function_name, arguments, tool_call_id,
                ))
            with work_clock_paused():
                refusal, result = await self._gate_tool_async(function_name, arguments, tools_override)
            if refusal is not None:
                result = refusal
            elif result is None:
                with approver_edits_scope():
                    result = await self._execute_tool_async_retry_loop(function_name, arguments, tool_call_id, tools_override)
            # The loop detector (a gate) and the loop guard (in the retry loop) both set it.
            loop_blocked = isinstance(result, dict) and result.get("loop_blocked") is True
            _duration_ms = (time.time() - _tool_start_time) * 1000
            _trace_open = False
            if _trace_emitter.enabled:
                # A tool that failed gives an error dict, not an exception.
                _failure = result.get("error") if isinstance(result, dict) else None
                _trace_emitter.tool_call_end(
                    self.name, function_name, str(result) if result is not None else None, _duration_ms,
                    str(_failure) if _failure else None,
                )
            if refusal is not None:
                await _show(result)
            elif not (work_clock.get() or {}).get("abandoned"):
                # The stream gets the result after the hook, which may block or redact it.
                with work_clock_paused():
                    result = await self._after_tool_async(
                        function_name, arguments, result, _duration_ms, loop_blocked=loop_blocked, show=_show
                    )
        except BaseException as e:  # cancellation and other escapes still close the trace
            _duration_ms = (time.time() - _tool_start_time) * 1000
            if _trace_open:
                _trace_emitter.tool_call_end(self.name, function_name, None, _duration_ms, str(e) or type(e).__name__)
            if _stream_active:
                try:
                    await _stream_emitter.emit_async(self._tool_stream_event(
                        StreamEventType.TOOL_CALL_END, function_name, arguments, tool_call_id,
                        duration_ms=_duration_ms, error="Tool execution failed",
                    ))
                except asyncio.CancelledError:
                    # A second cancellation during notification must not replace the original.
                    logger.debug("Tool stream end delivery was cancelled")
            raise
        if _stream_active:
            if _end_event is None:
                _end_event = self._tool_stream_event(
                    StreamEventType.TOOL_CALL_END, function_name, arguments, tool_call_id,
                    duration_ms=_duration_ms, error="Tool execution failed",
                )
            else:
                _end_event.timestamp = time.perf_counter()
            await _stream_emitter.emit_async(_end_event)
        return result

    async def _execute_tool_async_retry_loop(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, tools_override: Optional[List] = None) -> Any:
        """Async tool execution with retry policy (middleware-agnostic core)."""
        from ..errors import ToolExecutionError
        from ..hooks.middleware import work_clock
        from .retry_utils import interruptible_sleep

        # Get retry policy (tool-level > agent-level > default)
        retry_policy = self._get_tool_retry_policy(function_name)
        
        last_exception = None

        async def _finish(result):
            # Strip the private control-plane tag before it reaches the model.
            # D-03: a tool that *raised* is reported to the model once as its
            # tool result, the same as the sync path, instead of ending the turn.
            # Only transient errors were retried before reaching here.
            result.pop("_praison_retryable", None)
            if raised:
                return await self._raised_error_for_model_async(function_name, result, tool_call_id, tools_override)
            return result

        # Retry loop with exponential backoff
        for attempt in range(retry_policy.max_attempts):
            if self._turn_is_over():
                return self._tool_not_started(function_name)
            try:
                # Same scope as the sync path (_execute_tool_impl): hooks run outside it.
                policy = getattr(self, "_policy", None)
                if policy is None:
                    result = await self._execute_tool_async_impl(function_name, arguments, tool_call_id, tools_override)
                else:
                    from ..tools.url_safety import egress_policy_scope
                    with egress_policy_scope(policy):
                        result = await self._execute_tool_async_impl(function_name, arguments, tool_call_id, tools_override)
                raw_error_type, raised = None, False
                if isinstance(result, dict):
                    raised = result.pop("_praison_raised", False)
                    raw_error_type = result.pop("_praison_error_type", None)
                
                # Check if result is an error that should be retried
                if isinstance(result, dict) and result.get("error"):
                    # Skip retry for non-retryable errors (approval, permission, etc.).
                    # `retryable is False` covers async tool timeouts, whose executor
                    # work cannot be cancelled — retrying would duplicate side effects.
                    # `loop_blocked` is a terminal loop-guard decision — retrying would
                    # defeat the doom-loop protection this stop is meant to add.
                    if (result.get("approval_denied") or 
                        result.get("permission_denied") or 
                        result.get("approval_error") or
                        result.get("policy_denied") or
                        result.get("guardrail_denied") or
                        result.get("circuit_open") or
                        result.get("loop_blocked") or
                        # Middleware timed this call out: the model has its answer.
                        (work_clock.get() or {}).get("abandoned") or
                        result.get("_praison_retryable") is False):
                        return await _finish(result)

                    # The body already ran and may have completed its side effect
                    # before failing. Honour an explicit restart_safe=False /
                    # idempotent=False declaration, exactly as the sync loops do
                    # (tool_execution.py:884 and :2115). Without this the async
                    # path accepts the declaration and silently re-runs the tool
                    # up to max_attempts times -- charging a card three times for
                    # a tool the author marked "must never be silently re-executed".
                    if self._tool_declares_not_idempotent(function_name, tools_override):
                        # Must not run again: report the error to the model once.
                        return await _finish(result)

                    # Determine error type for retry policy
                    error_type = raw_error_type or self._classify_error_type(result, last_exception)
                    
                    # Check if we should retry. A tool that *raised* is flattened
                    # into an error dict before it can be classified, so it always
                    # arrives here as "unknown" — which no default retry_on
                    # contains. The sync path escalates exactly those error types
                    # to its own retry loop (tool_execution.py:853-866); honouring
                    # the impl's explicit `retryable` flag is how the async path
                    # reaches the same decision instead of never retrying at all.
                    # `_praison_retryable` is a private control-plane key (see
                    # _execute_tool_async_impl): a tool's own result may legitimately
                    # contain "retryable" (common for HTTP-API wrappers) and must
                    # never steer our retry loop.
                    if (not retry_policy.should_retry(error_type, attempt)
                            and (result.get("_praison_retryable") is not True
                                 or (error_type in _RETRY_ON_KINDS and not isinstance(result, _AskedRetryError))
                                 or getattr(result, "kind", None) not in (None, *retry_policy.retry_on))):
                        return await _finish(result)
                    
                    # Don't retry on last attempt
                    if attempt == retry_policy.max_attempts - 1:
                        return await _finish(result)
                    
                    # Emit retry hook event  
                    delay_ms = retry_policy.get_delay_ms(attempt)
                    await self._emit_retry_hook_async(function_name, attempt + 1, delay_ms, result.get("error", "Unknown error"), retry_policy.max_attempts, error_type)
                    
                    # Wait before retry (async)
                    await interruptible_sleep(delay_ms / 1000.0, interrupt_fn=self._turn_is_over)
                    continue
                else:
                    # Success - return result
                    return result
                    
            except ToolExecutionError:
                # A loop-guard HALT (raised in _execute_tool_async_impl) is a
                # terminal, non-retryable decision — let it propagate to stop the
                # run instead of retrying or swallowing it into an error dict.
                raise
            except Exception as e:
                last_exception = e
                # Determine if retryable
                is_retryable = not isinstance(e, (ValueError, TypeError, AttributeError))
                
                # Check if retryable and not last attempt
                if not is_retryable or attempt == retry_policy.max_attempts - 1:
                    # A framework-internal failure escaping the impl (not a tool
                    # body raise — those are flattened and handled above) is
                    # returned as an error dict.
                    return {"error": f"Error in execute_tool_async: {str(e)}"}
                
                # Determine error type  
                error_type = self._classify_error_type(None, e)
                
                if not retry_policy.should_retry(error_type, attempt):
                    return {"error": f"Error in execute_tool_async: {str(e)}"}
                
                # Emit retry hook event
                delay_ms = retry_policy.get_delay_ms(attempt)
                await self._emit_retry_hook_async(function_name, attempt + 1, delay_ms, str(e), retry_policy.max_attempts, error_type)
                
                # Wait before retry (async)
                await interruptible_sleep(delay_ms / 1000.0, interrupt_fn=self._turn_is_over)
                continue
        
        # Should never reach here due to loop logic, but safety fallback
        if last_exception:
            return {"error": f"Error in execute_tool_async: {str(last_exception)}"}
        return {"error": "Maximum retry attempts exceeded"}

    async def _raised_error_for_model_async(self, function_name, error, tool_call_id=None, tools_override=None):
        """The error of a tool that raised, through the same steps as a result and as on the sync path:
        the tool-result guardrails, the external-content fence, then the output limit."""
        from ..tools.trust import wrap_if_external
        function_name = self._canonical_tool_name(function_name, tools_override)  # the tool that ran

        def steps():  # in a thread: a guardrail and the artifact store may block on I/O
            result = self._apply_tool_result_guardrails(function_name, error, tools_override)
            result = wrap_if_external(function_name, result)
            return self._truncate_tool_result(function_name, result, tool_call_id) if result else result

        return await asyncio.to_thread(steps)

    async def _execute_tool_async_impl(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, tools_override: Optional[List] = None) -> Any:
        """Internal async tool execution implementation"""
        from ..errors import ToolExecutionError
        from ..hooks.middleware import work_clock_paused
        from .tool_execution import (
            _CALLER_ERROR_TYPES, _checking_tools, _class_tool_arguments,
            _class_tool_method, _get_base_tool_cls, _goes_by_another_name, _offered_first,
            _raised_error, _raised_retry_verdict, _ToolArgumentError, _with_tool_idempotency_key,
        )
        _holder = _model_facing_holder.get()
        if _holder is not None:
            _holder.clear()  # a retried attempt must not inherit an earlier view
        _model_facing_override, _model_facing_annotations = None, []
        try:
            logger.info(f"Executing async tool: {function_name} with arguments: {arguments}")

            # Gate on the tool that will actually run (parity with the sync path).
            if hasattr(self, "_canonical_tool_name"):
                function_name = self._canonical_tool_name(function_name, tools_override)
            if hasattr(self, "_turn_tool_denial"):
                turn_denial = self._turn_tool_denial(function_name)
                if turn_denial is not None:
                    return turn_denial

            # Check if approval is required for this tool (protocol-driven)
            try:
                with work_clock_paused(), _checking_tools(self, tools_override):
                    if hasattr(self, "_clean_tool_arguments"):
                        arguments = self._clean_tool_arguments(function_name, arguments, tools_override)
                    result = await self._check_tool_approval_async(function_name, arguments)
                if isinstance(result, dict):
                    return result  # Error dict
                _, arguments = result
            except _ToolArgumentError as e:
                return {"error": str(e), "_praison_retryable": False}
            except Exception as e:
                error_msg = f"Error during approval process: {str(e)}"
                logger.error(error_msg)
                return {"error": error_msg, "approval_error": True}

            # Policy/guardrail gate (protocol-driven). Mirrors the sync path in
            # _execute_tool_impl so async callers cannot bypass a PolicyEngine
            # deny or a tool-call guardrail. A user-supplied guardrail/policy may
            # do blocking work (an LLM moderation call, a DB/network lookup), so
            # offload to a worker thread when any policy, availability check,
            # agent-wide guardrail, per-tool input guardrail, or override is active;
            # otherwise skip the unnecessary worker-thread hop.
            check = getattr(self, "_check_tool_policy_and_guardrails", None)
            if check is not None:
                _needs_policy_thread = True
                if (
                    getattr(check, "__func__", None) is _DEFAULT_CHECK_POLICY
                    and getattr(getattr(self, "_check_per_tool_input_guardrails", None), "__func__", None)
                    is _DEFAULT_CHECK_PER_TOOL_INPUT
                    and getattr(self, "_policy", None) is None
                    and not getattr(self, "_tool_call_guardrails", None)
                ):
                    _find_run_tool = getattr(self, "_find_run_tool", None)
                    if _find_run_tool is not None:
                        _run_tool = _find_run_tool(function_name, tools_override)
                        _avail_check = getattr(_run_tool, "check_availability", None)
                        _has_avail = callable(_avail_check) and not isinstance(_run_tool, type)
                        if not _has_avail and getattr(_run_tool, "input_guardrails", None) is None:
                            _needs_policy_thread = False
                if _needs_policy_thread:
                    # ``tools_override`` is threaded through so a run-scoped tool
                    # list cannot bypass the per-tool guardrails its tools declare.
                    policy_result = await asyncio.to_thread(
                        check, function_name, arguments, tools_override
                    )
                    if isinstance(policy_result, dict):
                        return policy_result  # Error dict
                    _, arguments = policy_result

            # Use the same progress channel for MCP and native tools.
            _progress_sink = None
            _stream_emitter = self._get_existing_stream_emitter() if hasattr(self, "_get_existing_stream_emitter") else None
            if _stream_emitter is not None and _stream_emitter.has_callbacks:
                def _progress_sink(_event, _emitter=_stream_emitter):  # noqa: ANN001 — StreamEvent forwarder
                    _event.tool_call = {"name": function_name, "id": tool_call_id}
                    _event.agent_id = self.name
                    _emitter.emit(_event)

            from ..streaming.events import tool_progress_channel

            # MCP tools first — parity with the sync path (_execute_tool_impl).
            # Only consult MCP when searching the agent's own tools (no override),
            # matching the sync path which resolves MCP against self.tools. The
            # call itself then runs below like any other tool.
            _find_mcp = getattr(self, "_find_mcp_tool", None) if tools_override is None else None
            mcp_tool = _find_mcp(function_name) if _find_mcp is not None else None

            # Try to find the function in the override tools list first, then agent's tools list.
            # Resolve by BaseTool/FunctionTool ``.name`` (instances like BrowserBaseTool or
            # aliased decorated tools), plain callable ``__name__``, or class name so async
            # dispatch matches the robust sync resolution in _execute_tool_impl.
            func = None
            if tools_override is not None:
                tools_to_search = tools_override
            elif mcp_tool is not None:
                tools_to_search = (mcp_tool,)
            elif getattr(self, "_turn_scope_tools", None) and self._turn_scope_tools():
                # Per-turn ``tools=`` (e.g. ``Task(tools=...)``) are advertised,
                # so they must be dispatchable too (parity with the sync path).
                tools_to_search = self._dispatch_tools()
            else:
                tools_to_search = self.tools
            BaseTool = _get_base_tool_cls()
            plugin_owners = getattr(self, "_plugin_tool_owners", None)
            for tool in _offered_first(tools_to_search, function_name):
                if plugin_owners and not self._is_plugin_tool_active(tool):
                    continue
                if isinstance(tool, BaseTool) and getattr(tool, 'name', None) == function_name:
                    func = tool
                    break
                if getattr(tool, 'name', None) == function_name and not _goes_by_another_name(tool, function_name):
                    func = tool
                    break
                if (callable(tool) and getattr(tool, '__name__', '') == function_name) or \
                   (inspect.isclass(tool) and tool.__name__ == function_name):
                    func = tool
                    break

            if func is None and tools_override is None:
                func = self._find_global_tool(function_name)

            # Name self-repair — parity with the sync path. A slightly hallucinated
            # tool name (e.g. 'WebSearch' for 'web_search') is re-matched instead of
            # hard-failing. Only over the agent's own active tools (no override).
            if func is None and tools_override is None:
                repair = getattr(self, "_self_repair_tool_name", None)
                if repair is not None:
                    func = repair(function_name)

            if func is None:
                # Corrective, model-readable message with the available tools and a
                # closest-match hint, mirroring the sync path so the model can retry.
                available = None
                if hasattr(self, "_available_active_tool_names"):
                    try:
                        available = self._available_active_tool_names()
                    except Exception:
                        available = None
                if available is not None:
                    suggestion = None
                    try:
                        import difflib
                        near = difflib.get_close_matches(function_name, available, n=1, cutoff=0.5)
                        suggestion = near[0] if near else None
                    except Exception:
                        logger.debug(
                            "Could not compute a closest-match hint for tool %r",
                            function_name, exc_info=True,
                        )
                    hint = f" Did you mean '{suggestion}'?" if suggestion else ""
                    error_msg = f"Tool '{function_name}' not found.{hint} Available tools: {available}"
                    logger.error(error_msg)
                    return {"error": error_msg, "available_tools": available}
                logger.error(f"Function {function_name} not found in tools")
                return {"error": f"Function {function_name} not found in tools"}

            # Circuit breaker (pre-execution) — parity with the sync path
            # (_execute_tool_with_circuit_breaker_impl). Without this the async
            # tool path never engages the per-agent breaker, so a persistently
            # failing external tool is hammered indefinitely via achat()/astart()
            # and the model never receives the ``circuit_open`` signal the async
            # retry loop already checks for. The helpers are pure/sync.
            breaker_precheck = getattr(self, '_circuit_breaker_precheck', None)
            if breaker_precheck is not None:
                open_result = breaker_precheck(function_name)
                if open_result is not None:
                    return open_result

            # Loop guard (pre-execution) — parity with the sync path in
            # tool_execution.py. The async path previously had no loop-guard or
            # doom-loop protection, so a repeatedly-failing tool could be hammered
            # every turn via achat()/async workflows. check() is pure/sync, so it
            # is safe to call here without awaiting.
            loop_guard = None
            if hasattr(self, '_ensure_loop_guard'):
                loop_guard = self._ensure_loop_guard()
                from ..escalation.loop_guard import GuardAction
                decision = loop_guard.check(function_name, arguments, is_pre_execution=True)
                if decision.action == GuardAction.BLOCK:
                    logger.warning(f"Loop guard blocked {function_name}: {decision.message}")
                    return {"error": f"[loop-guard] {decision.message}", "loop_blocked": True}
                elif decision.action == GuardAction.HALT and self._turn_is_over():
                    return self._tool_not_started(function_name)
                elif decision.action == GuardAction.HALT:
                    raise self._turn_error(f"[loop-guard] {decision.message}", function_name, False)
                elif decision.action == GuardAction.WARN:
                    logger.warning(f"Loop guard warning for {function_name}: {decision.message}")

            # breaker.acall() records the invocation outcome itself. Both record
            # sites below then recorded the same failure a SECOND time -- once
            # off the returned error dict, once in the raised-exception handler
            # -- so every async tool failure counted twice and the breaker
            # opened after ceil(threshold/2) calls (3 instead of the configured
            # 5), out of parity with the sync path. This flag marks that the
            # breaker already owns the outcome; it stays False when
            # asyncio.wait_for times out, since the breaker never got a result.
            #
            # Declared outside the try: the except handler below reads it, and
            # roughly seventy lines run between the try and the breaker setup.
            # An exception in that window would otherwise raise NameError here
            # and mask the original failure.
            breaker_saw_outcome = {"done": False}
            breaker = None
            bind_target, call_arguments = func, arguments

            try:
                method_name = _class_tool_method(func)
                if method_name:
                    bind_target = None  # a constructor that fails says nothing about the arguments
                    call_target = getattr(func, method_name)
                elif isinstance(func, BaseTool):
                    call_target = func.run
                else:
                    call_target = func
                call_arguments = _class_tool_arguments(call_target, arguments) if method_name else arguments

                # Establish the injection context (Injected[T] params, including
                # the cooperative cancel_event) around dispatch so the async path
                # matches the sync execute_tool path. Without this, a long-running
                # tool (e.g. shell) executed via achat()/astart() never observes an
                # interrupt and runs until its own timeout. Built lazily and reused
                # for both the coroutine and executor branches.
                from ..tools.injected import with_injection_context
                _inject_state = None
                if hasattr(self, "_build_agent_state"):
                    try:
                        _inject_state = self._build_agent_state(_tool_retry_key.get())
                    except Exception:
                        _inject_state = None
                sig_target = func._signature_target() if isinstance(func, BaseTool) else call_target
                if mcp_tool is not None:
                    pass  # the server's schema is the contract: send the arguments as they are
                elif hasattr(self, "_cast_arguments"):
                    injection = (
                        with_injection_context(_inject_state) if _inject_state is not None else nullcontext()
                    )
                    with injection:
                        call_arguments = self._cast_arguments(
                            sig_target, call_arguments, bind_idempotency_key=True,
                        )
                else:
                    call_arguments = _with_tool_idempotency_key(sig_target, call_arguments, _inject_state)
                if not isinstance(func, BaseTool):
                    from ..tools.injected import inject_into_plain_callable
                    call_arguments = inject_into_plain_callable(call_target, call_arguments, _inject_state)

                from ..approval import get_approval_registry
                _approval_scope = _answer_scope(self, function_name)

                from ..tools.path_safety import read_filter_scope
                _filter_for = getattr(self, "_read_filter_for", None)
                with _checking_tools(self, tools_override):
                    _read_filter = _filter_for(function_name, arguments) if _filter_for else None

                async def _invoke():
                    with read_filter_scope(_read_filter):
                        return await _invoke_in_scope()

                async def _invoke_in_scope():
                    # Set the tool-progress channel and active approval scope BEFORE
                    # dispatch so both propagate into the executor thread via contextvars,
                    # mirroring the sync execute_tool path.
                    _scope_cm = get_approval_registry().active_scope(_approval_scope)
                    if method_name is None and inspect.iscoroutinefunction(call_target):
                        logger.debug(f"Executing async function: {function_name}")
                        from .chat_mixin import _stop_scope
                        from .tool_execution import abandoned_stop
                        abandoned = abandoned_stop()  # for the threads this tool starts
                        try:
                            with _stop_scope(abandoned):
                                if _inject_state is not None:
                                    with _scope_cm, with_injection_context(_inject_state), tool_progress_channel(_progress_sink):
                                        return await call_target(**call_arguments)
                                with _scope_cm, tool_progress_channel(_progress_sink):
                                    return await call_target(**call_arguments)
                        except asyncio.CancelledError:  # cancelled, or out of time (wait_for)
                            abandoned.set()
                            raise
                    logger.debug(f"Executing sync function in executor: {function_name}")
                    from ..trace.context_events import copy_context_to_callable
                    from .chat_mixin import _stop_scope
                    from .tool_execution import abandoned_stop

                    def call():
                        nonlocal bind_target
                        # Construct class tools inside the worker and its timeout.
                        if method_name:
                            bind_target = getattr(func(), method_name)
                        return (bind_target if method_name else call_target)(**call_arguments)

                    async def _invoke_sync():
                        abandoned = abandoned_stop()
                        try:
                            with _stop_scope(abandoned):
                                result = await _run_sync(copy_context_to_callable(call))
                                # Sync wrappers such as FunctionTool.run can return an awaitable.
                                result = await result if inspect.isawaitable(result) else result
                        except asyncio.CancelledError:  # cancelled, or out of time (wait_for)
                            abandoned.set()
                            raise
                        # An MCP transport timeout arrives as text: make it an error dict.
                        return result if mcp_tool is None else self._normalize_mcp_result(result)

                    # copy_context_to_callable snapshots the CURRENT context (incl.
                    # the injection contextvar) into the executor thread, so setting
                    # it here propagates cancel_event to the sync tool body too.
                    if _inject_state is not None:
                        with _scope_cm, with_injection_context(_inject_state), tool_progress_channel(_progress_sink):
                            return await _invoke_sync()
                    with _scope_cm, tool_progress_channel(_progress_sink):
                        return await _invoke_sync()

                async def _run_sync(fn):
                    # With a tool timeout, a timed-out sync tool keeps its thread
                    # (wait_for cannot stop it). Run it on the bounded per-agent
                    # pool (sync-path parity) instead of the shared default
                    # executor, so hung tools cannot starve asyncio.to_thread
                    # callers elsewhere in the process.
                    # Without a timeout nothing is ever abandoned, so the call goes
                    # to the loop's shared tool pool, which queues when full.
                    if not (tool_timeout and tool_timeout > 0) or not hasattr(self, "_submit_to_tool_pool"):
                        from .tool_execution import _loop_tool_pool
                        return await asyncio.get_running_loop().run_in_executor(_loop_tool_pool(), fn)
                    # spill=True: when every worker is busy the call runs at once
                    # on a counted overflow thread (executor is None) instead of
                    # queueing into its timeout; refused once that cap is hit.
                    future, executor, orphaned = self._submit_to_tool_pool(fn, spill=True)
                    if future is None:
                        logger.warning(
                            f"Tool worker pool exhausted; refusing to queue '{function_name}' "
                            f"behind {orphaned} hung tool call(s)."
                        )
                        return {
                            "error": (
                                f"Tool worker pool exhausted: {orphaned} earlier tool call(s) "
                                f"are still running past their timeout. Refusing to queue "
                                f"'{function_name}'."
                            ),
                            "tool_pool_exhausted": True,
                            "_praison_retryable": False,
                        }
                    try:
                        return await asyncio.wrap_future(future)
                    except asyncio.CancelledError:
                        # Timed out (or caller cancelled) while still running:
                        # retire the stuck pool so the next call gets a fresh worker.
                        if executor is not None and not future.done():
                            self._retire_tool_executor(executor)
                        raise

                # Circuit-breaker parity with the sync path (tool_execution.py).
                # The async tool path previously had no breaker, so a repeatedly
                # failing tool could be hammered every turn via achat()/async
                # workflows. Wrap the invocation through the same per-agent/per-tool
                # breaker (CircuitBreaker.acall is event-loop safe) so repeated
                # failures OPEN the circuit and short-circuit further calls. A
                # CircuitBreakerException is surfaced as an error dict carrying
                # circuit_open=True, which the retry loop in
                # _execute_tool_async_with_retry already treats as terminal.
                # Sentinel exception type so the `except` clause below is always a
                # valid type even when the circuit_breaker module is unavailable
                # (a never-raised local class never matches a real exception).
                class _CircuitBreakerException(Exception):
                    pass
                _NeutralOutcome = _CircuitBreakerException
                try:
                    from ..tools.circuit_breaker import (
                        CircuitBreakerException as _CircuitBreakerException,
                        _NeutralOutcome,
                    )
                    # Same per-agent breaker and policy as the sync path.
                    if hasattr(self, "_get_tool_circuit_breaker"):
                        breaker = self._get_tool_circuit_breaker(function_name)
                except ImportError:
                    # Circuit breaker not available - fall back to direct invocation.
                    logger.debug("Circuit breaker not available on async path, executing directly")

                # Sentinel used to register an error-dict result as a breaker
                # failure without losing the dict, mirroring the sync path's
                # _ToolFailure wrapper (tool_execution.py). Approval/permission/
                # policy/guardrail denials are NOT treated as breaker failures.
                class _ToolFailure(Exception):
                    def __init__(self, error_dict):
                        self.error_dict = error_dict
                        super().__init__(error_dict.get("error", "Tool execution failed"))

                async def _invoke_for_breaker():
                    # Caller errors (bad input) say nothing about the tool's health:
                    # recorded as neither failure nor success (sync parity), so they
                    # can neither open the breaker for other callers nor close a
                    # half-open one. Unwrapped in _invoke_guarded.
                    try:
                        r = await _invoke()
                    except Exception as e:
                        if _raised_retry_verdict(e) is False:
                            raise _NeutralOutcome(e)
                        raise
                    if isinstance(r, dict) and r.get("error") and \
                       r.get("_praison_retryable") is False:
                        raise _NeutralOutcome(r)
                    if isinstance(r, dict) and r.get("error") and \
                       not r.get("approval_denied") and \
                       not r.get("permission_denied") and \
                       not r.get("approval_error") and \
                       not r.get("policy_denied") and \
                       not r.get("guardrail_denied"):
                        raise _ToolFailure(r)
                    return r

                async def _invoke_guarded():
                    if breaker is None:
                        return await _invoke()
                    # Set before the await: acall records an outcome however it
                    # exits (returning, raising _ToolFailure, or letting a raw
                    # tool exception through). The only exit that records
                    # nothing is _CircuitBreakerException, and that path returns
                    # _circuit_open_result() without reaching either record site.
                    breaker_saw_outcome["done"] = True
                    try:
                        return await breaker.acall(_invoke_for_breaker)
                    except _ToolFailure as tf:
                        # Failure was counted by the breaker; return the original dict.
                        return tf.error_dict
                    except _NeutralOutcome as n:
                        neutral = n.value
                    if isinstance(neutral, BaseException):
                        raise neutral
                    return neutral

                def _circuit_open_result():
                    # Record the rejection as a failure so repeated open-circuit
                    # rejections still feed the loop guard, then surface an error
                    # dict carrying circuit_open=True — the retry loop in
                    # _execute_tool_async_with_retry treats it as terminal.
                    if loop_guard is not None:
                        loop_guard.record(function_name, arguments, False, result=None)
                    return self._circuit_breaker_open_result(function_name)

                # Apply the per-agent tool timeout (ToolConfig.timeout) so the async
                # path matches the sync path in tool_execution.py. asyncio.wait_for
                # cannot kill a stuck sync tool running in the executor (same caveat
                # the sync path has with future.cancel()), but it stops the awaiting
                # coroutine from hanging forever, which is the actual defect.
                tool_timeout = tool_limit(getattr(self, '_tool_timeout', None))
                if tool_timeout and tool_timeout > 0:
                    own_timeout = []  # a TimeoutError the tool raised is its error, not this limit

                    async def _invoke_limited():
                        try:
                            return await _invoke_guarded()
                        except asyncio.TimeoutError as error:
                            own_timeout.append(error)
                            raise

                    try:
                        result = await wait_for(_invoke_limited(), timeout=tool_timeout)
                    except _CircuitBreakerException as cbe:
                        logger.warning(f"Tool '{function_name}' circuit breaker open: {cbe}")
                        return _circuit_open_result()
                    except asyncio.TimeoutError:
                        if own_timeout:
                            raise
                        logger.warning(f"Tool {function_name} timed out after {tool_timeout}s")
                        # Mark as non-retryable: asyncio.wait_for cannot cancel a sync
                        # tool already running in the executor, so retrying would launch
                        # a duplicate invocation while the original keeps executing —
                        # duplicating DB writes / API calls / file mutations. Surface the
                        # timeout once instead of re-running an uncancellable side effect.
                        # Fall through (not return) so the loop guard records this
                        # timeout as a failure — repeated timeouts must accumulate
                        # toward the BLOCK/HALT thresholds like any other failure.
                        #
                        # A timeout cancels the awaited ``_invoke_guarded``; the
                        # cancellation surfaces inside ``breaker.acall`` as
                        # ``asyncio.CancelledError`` (a BaseException, not
                        # Exception), so ``acall`` never ran ``_on_failure`` for
                        # it. The fall-through breaker-record block below only
                        # runs when ``breaker is None``, so without recording it
                        # here a repeatedly timing-out tool would never open the
                        # circuit. Record the one failure directly on the breaker
                        # (the block below stays disabled, so it is counted once).
                        # A cut by the turn's own limit says nothing about the tool.
                        if breaker is not None and tool_timeout == getattr(self, '_tool_timeout', None):
                            try:
                                breaker._on_failure()
                            except Exception:
                                logger.debug(
                                    "Failed to record tool timeout on circuit breaker",
                                    exc_info=True,
                                )
                        result = {
                            "error": f"Tool timed out after {tool_timeout}s",
                            "timeout": True,
                            "_praison_retryable": False,
                        }
                else:
                    try:
                        result = await _invoke_guarded()
                    except _CircuitBreakerException as cbe:
                        logger.warning(f"Tool '{function_name}' circuit breaker open: {cbe}")
                        return _circuit_open_result()

                # Circuit breaker (post-execution) — record the outcome so
                # repeated failures open the breaker, mirroring the sync path's
                # breaker.call. Approval/permission/policy/guardrail denials are
                # NOT counted as tool failures (same exclusions the sync wrapper
                # applies in _execute_tool_with_circuit_breaker_impl), so a gated
                # tool never trips the breaker.
                #
                # Only when the breaker wrapper did not already run. When
                # ``breaker`` is set, ``breaker.acall`` above has already called
                # _on_success/_on_failure for this invocation, and recording
                # again counted every outcome twice -- halving the configured
                # failure_threshold (a breaker set to 5 opened after 3) and, on
                # the success side, closing a HALF_OPEN circuit in half the
                # required successes.
                breaker_record = (
                    getattr(self, '_circuit_breaker_record', None)
                    if breaker is None else None
                )
                if breaker_record is not None:
                    is_breaker_failure = (
                        isinstance(result, dict)
                        and result.get("error")
                        and not result.get("approval_denied")
                        and not result.get("permission_denied")
                        and not result.get("approval_error")
                        and not result.get("policy_denied")
                        and not result.get("guardrail_denied")
                    )
                    breaker_record(function_name, not is_breaker_failure)

                # A tool can complete successfully without a return value. Capture
                # that before a guardrail can redact a result to None.
                tool_returned_none = result is None

                # Tool-result guardrail gate (protocol-driven) — parity with the
                # sync path in tool_execution.py. Runs on the raw result before it
                # re-enters the LLM context so a guardrail can inspect or redact
                # unsafe tool output. Fail-closed. Zero overhead when unset.
                # Offloaded to a thread: a user guardrail may block on I/O (an LLM
                # moderation call, a network lookup), which would otherwise stall
                # the event loop for every other coroutine sharing it.
                apply_result_guardrails = getattr(self, "_apply_tool_result_guardrails", None)
                if apply_result_guardrails is not None:
                    _needs_result_guardrail_thread = True
                    if (
                        getattr(apply_result_guardrails, "__func__", None)
                        is _DEFAULT_APPLY_RESULT_GUARDRAILS
                        and getattr(getattr(self, "_apply_per_tool_output_guardrails", None), "__func__", None)
                        is _DEFAULT_APPLY_PER_TOOL_OUTPUT
                        and not getattr(self, "_tool_result_guardrails", None)
                    ):
                        _find_run_tool = getattr(self, "_find_run_tool", None)
                        if _find_run_tool is not None:
                            _run_tool_out = _find_run_tool(function_name, tools_override)
                            if getattr(_run_tool_out, "output_guardrails", None) is None:
                                _needs_result_guardrail_thread = False
                    if _needs_result_guardrail_thread:
                        result = await asyncio.to_thread(
                            apply_result_guardrails, function_name, result, tools_override
                        )

                # Prompt-injection fence for external tools — same place as the
                # sync path: after the guardrails saw the raw result, before
                # truncation. Zero-cost for trusted tools. Multimodal results
                # pass through untouched (their text parts are fenced when the
                # tool message is built).
                from .tool_execution import (
                    _extract_a2ui_payload, _normalize_multimodal_result, _with_loop_guard_notice,
                )
                _is_multimodal_result = _normalize_multimodal_result(result) is not None
                _resolve_view = getattr(self, "_resolve_model_facing_result", None)
                if not _is_multimodal_result and _resolve_view is not None:
                    _model_facing_override = _resolve_view(function_name, result)
                raw_error_type = None
                if not _is_multimodal_result:
                    try:
                        from ..tools.trust import wrap_if_external
                        raw, result = result, wrap_if_external(function_name, result)
                        if isinstance(result, dict) and result is not raw:
                            # The fence holds every field of the error: classify it from ``error`` alone.
                            raw_error_type = self._classify_error_type(raw, None)
                        if _model_facing_override is not None:  # untrusted too: fence it
                            _model_facing_override = wrap_if_external(function_name, _model_facing_override)
                    except Exception:
                        # Trust module unavailable (partial install) must not
                        # abort tool execution; fall through with the raw result.
                        logger.debug(
                            "Could not apply the external-content fence to tool %r; "
                            "passing its result through unfenced",
                            function_name, exc_info=True,
                        )

                # Cap the result before it re-enters the context — the same
                # helper and order as the sync path (after guardrails, before
                # the loop guard). Multimodal results pass through untouched.
                truncate_result = getattr(self, "_truncate_tool_result", None)
                if truncate_result is not None and result and not _is_multimodal_result:
                    _pre_trunc = result
                    if isinstance(result, dict) or getattr(self, "_artifact_store", None) is not None:
                        # Spilling to the artifact store / tool-output store
                        # (large dict fields) is file I/O; keep it off the loop.
                        result = await asyncio.to_thread(
                            truncate_result, function_name, result, tool_call_id
                        )
                    else:
                        result = truncate_result(function_name, result, tool_call_id)
                    if result is not _pre_trunc and _holder is not None:
                        _a2ui_payload = _extract_a2ui_payload(_pre_trunc)
                        if _a2ui_payload is not None:
                            _holder["a2ui"] = _a2ui_payload
                if raw_error_type is not None and isinstance(result, dict):
                    result["_praison_error_type"] = raw_error_type

                # Loop guard (post-execution) — record the outcome and surface a
                # block/halt decision back to the model on this same turn, mirroring
                # the sync path in tool_execution.py so repeated failures accumulate
                # toward the BLOCK/HALT thresholds instead of retrying unbounded.
                if loop_guard is not None:
                    is_success = (tool_returned_none or result is not None) and not (
                        isinstance(result, dict) and result.get("error")
                    )
                    loop_guard.record(function_name, arguments, is_success, result=result)
                    decision = loop_guard.check(function_name, arguments, is_pre_execution=False)
                    if decision.action.value in ("warn", "block", "halt"):
                        result = _with_loop_guard_notice(result, decision)
                        _model_facing_annotations.append(f"[loop-guard] {decision.message}")

                # Hand the compact view to execute_tool_async, which swaps it in
                # once hooks and tracing have seen the full result; direct
                # callers of this method get it now.
                if _model_facing_override is not None:
                    if _holder is not None:
                        _holder.update(override=_model_facing_override, annotations=_model_facing_annotations)
                    else:
                        return _swap_in_model_facing(
                            result, {"override": _model_facing_override, "annotations": _model_facing_annotations})

                # Raw, as on the sync path: each loop encodes it once for the model.
                logger.debug("Raw result from tool: %s", result)
                return result

            except Exception as e:
                logger.error(f"Error executing {function_name}: {str(e)}", exc_info=True)
                # The breaker counts failures from acall itself. Caller
                # errors such as invalid arguments never count against a tool.
                breaker_record = (
                    getattr(self, '_circuit_breaker_record', None)
                    if breaker is None and not isinstance(e, _CALLER_ERROR_TYPES) else None
                )
                if breaker_record is not None:
                    breaker_record(function_name, False)
                # Record the failed invocation so repeated identical failures
                # accumulate toward the loop-guard BLOCK/HALT thresholds — a raised
                # tool exception is a failure just like an error-dict result on the
                # sync path. The next pre-execution check will then BLOCK/HALT.
                if loop_guard is not None:
                    loop_guard.record(function_name, arguments, False, result=None)
                # Carry the retry verdict with the flattened exception. Without it
                # the caller only sees an opaque error string, classifies it as
                # "unknown" (never in RetryPolicy.retry_on) and gives up — while
                # the sync path, which still has the exception object, retries.
                # _raised_error() adds the verdict, the same as on the sync path.
                # Private control-plane key: a tool's own result may legitimately
                # contain "retryable" (common for HTTP-API wrappers) and must not
                # collide with the framework's verdict nor leak to the model.
                # ``_praison_raised`` marks the dict as a flattened *raised*
                # exception (timeouts/pool exhaustion also carry
                # ``_praison_retryable`` but did not raise), so the retry loop can
                # surface it as ToolExecutionError exactly like the sync path.
                error = self._raised_call_error(e, function_name, func, bind_target, call_arguments)
                # The retry loop decides on this raw error; what the model gets of
                # it goes through _raised_error_for_model_async.
                error["_praison_raised"] = True  # kept as it is: its class says how it is retried
                return error

        except ToolExecutionError:
            # A loop-guard HALT must propagate to stop the run, mirroring the sync
            # path; do not swallow it into an error dict.
            raise
        except Exception as e:
            logger.error(f"Error in execute_tool_async: {str(e)}", exc_info=True)
            return {"error": f"Error in execute_tool_async: {str(e)}"}

    def launch(self, path: str = '/', port: int = 8000, host: str = '127.0.0.1', debug: bool = False, protocol: str = "http"):
        """
        Launch the agent as an HTTP API endpoint or MCP server.
        
        This method now delegates to protocol-based launchers to follow
        the protocol-driven architecture. Heavy implementations (FastAPI/uvicorn)
        are only imported when needed through lazy loading.

        Request authorisation matches ``PraisonAIAgents.launch``: when
        ``PRAISONAI_LAUNCH_AUTH_TOKEN`` is set, every HTTP route requires that
        bearer token (401 otherwise). When it is unset and ``host`` is
        non-loopback, a one-time token is generated and printed rather than
        serving an unauthenticated endpoint on all interfaces.

        Args:
            path: API endpoint path (default: '/') for HTTP, or base path for MCP.
            port: Server port (default: 8000)
            host: Server host (default: '127.0.0.1'; changed from '0.0.0.0' to
                avoid binding all interfaces by default — pass '0.0.0.0'
                explicitly to expose externally).
            debug: Enable debug mode (default: False)
            protocol: "http" to launch as FastAPI, "mcp" to launch as MCP server.
            
        Returns:
            None
        """
        # Delegate to protocol-specific launcher
        if protocol == "http":
            return self._launch_http_server(path, port, host, debug)
        elif protocol == "mcp":
            return self._launch_mcp_server(path, port, host, debug)
        else:
            raise ValueError(f"Unsupported protocol: {protocol}. Use 'http' or 'mcp'")

    def _launch_http_server(self, path: str, port: int, host: str, debug: bool):
        """
        Launch HTTP server using FastAPI (internal implementation).
        
        NOTE: This implementation will be moved to wrapper layer in future version.
        For now, it maintains backward compatibility while following lazy import patterns.
        """
        from .chat_mixin import _chat_or_raise_if_cut
        from .launch_security import authorise_launch_request, resolve_launch_host

        # Try to import FastAPI dependencies - lazy loading
        try:
            from fastapi import HTTPException, Request
            from fastapi.responses import JSONResponse
            from pydantic import BaseModel
            import asyncio
            
            # Define the request model here since we need pydantic
            class AgentQuery(BaseModel):
                query: str
                    
        except ImportError as e:
            # Check which specific module is missing
            missing_module = str(e).split("No module named '")[-1].rstrip("'")
            _get_display_functions()['display_error'](f"Missing dependency: {missing_module}. Required for launch() method with HTTP mode.")
            logger.error(f"Missing dependency: {missing_module}. Required for launch() method with HTTP mode.")
            print(f"\nTo add API capabilities, install the required dependencies:")
            print(f"pip install {missing_module}")
            print("\nOr install all API dependencies with:")
            print("pip install 'praisonaiagents[api]'")
            return None

        # Fail-closed bind guard: refuse to serve keyless on a non-loopback host
        # (auto-generates and prints a one-time token instead). Matches the
        # serve/jobs precedent and keeps this path in lock-step with
        # PraisonAIAgents.launch. Applied only after the dependency guard above
        # so a launch that bails out (missing deps) cannot mutate the
        # process-wide launch token and retroactively 401 a running endpoint.
        host = resolve_launch_host(host)

        # Get or create the shared FastAPI app for this port (shared with
        # PraisonAIAgents.launch via the same _server_registry singleton, so a
        # standalone Agent and a team on one port cannot double-bind it).
        # Imported lazily: only the HTTP launch path needs the registry.
        from .server_registry import _server_registry

        app, is_new_app = _server_registry.get_or_create_app(
            port,
            title=f"PraisonAI Agents API (Port {port})",
        )

        if is_new_app:
            # Add a root endpoint with a welcome message
            @app.get("/")
            async def root():
                return {
                    "message": f"Welcome to PraisonAI Agents API on port {port}. See /docs for usage.",
                    "endpoints": _server_registry.list_routes(port)
                }

            # Add healthcheck endpoint
            @app.get("/health")
            async def healthcheck():
                return {
                    "status": "ok",
                    "endpoints": _server_registry.list_routes(port)
                }

        # Normalize path to ensure it starts with /
        if not path.startswith('/'):
            path = f'/{path}'

        # Atomically reserve the route; on collision the registry returns a
        # de-duplicated path so multiple agents can share a single port.
        path, original_path = _server_registry.reserve_route(port, path, self.agent_id)
        if original_path is not None:
            logger.warning(f"Path '{original_path}' is already registered on port {port}.")
            print(f"⚠️ Warning: Path '{original_path}' is already registered on port {port}.")
            print(f"🔄 Using '{path}' instead")

        # Define the endpoint handler
        @app.post(path)
        async def handle_agent_query(request: Request, query_data: Optional[AgentQuery] = None):
            if not authorise_launch_request(request):
                raise HTTPException(status_code=401, detail="Unauthorized")
            # Handle both direct JSON with query field and form data
            if query_data is None:
                try:
                    request_data = await request.json()
                    if "query" not in request_data:
                        raise HTTPException(status_code=400, detail="Missing 'query' field in request")
                    query = request_data["query"]
                except Exception:
                    # Fallback to form data or query params
                    form_data = await request.form()
                    if "query" in form_data:
                        query = form_data["query"]
                    else:
                        raise HTTPException(status_code=400, detail="Missing 'query' field in request")
            else:
                query = query_data.query

            try:
                # Use async version if available, otherwise use sync version
                if asyncio.iscoroutinefunction(self.chat):
                    response = await self.achat(query, task_name=None, task_description=None, task_id=None)
                else:
                    # Run sync function in a thread to avoid blocking
                    loop = asyncio.get_running_loop()
                    response = await loop.run_in_executor(None, lambda p=query: _chat_or_raise_if_cut(self, p))

                return {"response": response}
            except Exception as e:
                logger.error(f"Error processing query: {str(e)}", exc_info=True)
                return JSONResponse(
                    status_code=500,
                    content={"error": f"Error processing query: {str(e)}"}
                )

        # Invalidate the cached OpenAPI schema so routes registered by later
        # shared-port launch() calls still show up in /openapi.json and /docs.
        # FastAPI caches app.openapi_schema on first access and does not
        # regenerate it when new routes are added afterwards.
        app.openapi_schema = None

        print(f"🚀 Agent '{self.name}' available at http://{host}:{port}")

        # Start the shared server for this port if it is not already running.
        # start_server_if_needed atomically checks-and-marks the port and blocks
        # on the registry's readiness Event (configurable via
        # PRAISONAI_SERVER_READY_TIMEOUT) instead of a heuristic sleep, matching
        # PraisonAIAgents.launch().
        started = _server_registry.start_server_if_needed(
            port, host, log_level="debug" if debug else "info"
        )
        endpoints = _server_registry.list_routes(port)
        if started:
            print(f"✅ FastAPI server started at http://{host}:{port}")
            print(f"📚 API documentation available at http://{host}:{port}/docs")
        print(f"🔌 Available endpoints on port {port}: {', '.join(endpoints)}")

        # Keep the daemon server threads alive once the script finishes
        # (no source-text inspection of the caller).
        _server_registry.keep_alive_at_exit()
        return None

    def _launch_mcp_server(self, path: str, port: int, host: str, debug: bool):
        """
        Launch this single agent as an MCP server.

        Delegates to the ``praisonai-mcp`` agent adapter via ``serve_agents([self])``
        so that ``Agent.launch(protocol="mcp")`` and
        ``PraisonAIAgents.launch(protocol="mcp")`` share one code path and one
        vocabulary (publishing ``ask_{agent_name}`` + ``list_agents``). The mcp
        package is an optional dependency imported lazily here so core keeps no
        hard dependency on it.
        """
        try:
            from praisonai_mcp import serve_agents

            # Keep the call inside the ImportError guard: serve_agents() lazily
            # imports its transport backend, so a package that is installed
            # without its optional transport extras surfaces the missing
            # dependency here rather than at the import line above. Catching it
            # in the same place yields one actionable install message instead of
            # an uncaught traceback.
            return serve_agents([self], host=host, port=port)
        except ImportError:
            _get_display_functions()['display_error'](
                "MCP serving requires the 'praisonai-mcp' package."
            )
            print("\nTo add MCP capabilities, install: pip install praisonai-mcp")
            return None

    async def _emit_retry_hook_async(self, tool_name, attempt, delay_ms, error, max_attempts, error_type):
        """Emit ON_RETRY hook event (async version).
        
        Args:
            tool_name: Name of the tool being retried
            attempt: Current attempt number (1-based)
            delay_ms: Delay before retry in milliseconds
            error: Error message or description
            max_attempts: Maximum number of attempts configured
            error_type: Classified error type
        """
        try:
            from ..hooks import HookEvent, OnRetryInput
            
            # Only emit if we have a hook runner
            hook_runner = getattr(self, '_hook_runner', None)
            if hook_runner is None:
                return
            
            retry_input = OnRetryInput(
                session_id=getattr(self, '_session_id', 'default'),
                cwd=os.getcwd(),
                event_name=HookEvent.ON_RETRY,
                timestamp=str(time.time()),
                agent_name=self.name,
                tool_name=tool_name,
                attempt=attempt,
                delay_ms=delay_ms,
                error=error,
                max_attempts=max_attempts,
                error_type=error_type
            )
            
            # Execute hook asynchronously if supported, otherwise use sync
            if hasattr(hook_runner, 'execute_async'):
                await hook_runner.execute_async(HookEvent.ON_RETRY, retry_input, target=tool_name)
            else:
                # Fallback to sync execution in executor to avoid blocking event loop
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(
                    None,
                    lambda: hook_runner.execute_sync(HookEvent.ON_RETRY, retry_input, target=tool_name)
                )
            
        except Exception as e:
            # Don't let hook failures break retry logic
            logger.debug(f"Failed to emit async retry hook: {e}")

