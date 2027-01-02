"""
Subagent Tool for PraisonAI Agents.

Provides a tool for spawning subagents to handle specific tasks,
enabling hierarchical task delegation and multi-agent coordination.
"""

import threading
import time as _time
from contextlib import contextmanager
from praisonaiagents._logging import get_logger
from praisonaiagents.session.provenance import JOB_TURN_NOTE, wrap_inter_agent
from typing import Any, Callable, Dict, List, Optional

logger = get_logger(__name__)

# From the most to the least that a subagent may do without being asked.
_MODE_ORDER = ("bypass_permissions", "accept_edits", "default", "dont_ask", "plan")
_mode_lock = threading.Lock()


def _is_stricter(mode: str, than: Optional[str]) -> bool:
    return _MODE_ORDER.index(mode) > _MODE_ORDER.index(than or "default")


def _mode_name(value: Any) -> Optional[str]:
    """The canonical name of a permission mode, ``None`` for no mode."""
    if not value:
        return None
    from ..permissions.rules import PermissionMode
    mode = PermissionMode.resolve(value)
    if mode is None:
        raise ValueError(f"Unknown permission mode {value!r}")
    return mode.value


def _takes_mode(factory: Callable[..., Any]) -> bool:
    from inspect import signature
    try:
        return "permission_mode" in signature(factory).parameters
    except (TypeError, ValueError):
        return False


@contextmanager
def _in_mode(agent: Any, mode: Optional[str], *, named: bool = False, told: bool = False):
    """Run *agent* in *mode* for the block and yield the mode it is in.

    An agent that has a mode of its own, or a definition of its own (*named*),
    only gets a stricter one. *told*: the factory was given the mode. Calls that
    share an agent run in the strictest of their modes until the last one ends.
    """
    if not hasattr(agent, "_permission_mode"):
        if mode and not told and _is_stricter(mode, None):
            raise ValueError(f"This subagent cannot run in permission mode '{mode}'")
        yield mode if told else None
        return
    from ..permissions.rules import PermissionMode
    with _mode_lock:
        before, running = agent.__dict__.get("_subagent_modes") or (agent._permission_mode, [])
        own = PermissionMode.resolve(before)
        own = own.value if own else None
        applies = bool(mode) and (_is_stricter(mode, own) or own is None and not named)
        if applies:
            running.append(mode)
            agent._subagent_modes = before, running
            agent._permission_mode = PermissionMode(max(running, key=_MODE_ORDER.index))
    if not applies:
        yield own
        return
    try:
        yield mode
    finally:
        with _mode_lock:
            running.remove(mode)
            if running:
                agent._permission_mode = PermissionMode(max(running, key=_MODE_ORDER.index))
            else:  # the host may use the same agent elsewhere
                agent._permission_mode = before
                del agent._subagent_modes


def _get_parent_session_id(parent: Any) -> Optional[str]:
    session_id = getattr(parent, "session_id", None)
    return session_id() if callable(session_id) else None


def _emit_subagent_stop(
    result: Dict[str, Any],
    task: str,
    agent_name: Optional[str],
    effective_llm: Optional[str],
    effective_permission_mode: Optional[str],
    depth: int,
    duration_ms: float,
    session_id: Optional[str],
    job_id: Optional[str],
) -> None:
    """Best-effort emit of SUBAGENT_STOP when a subagent reaches a terminal state.

    Called from the single completion chokepoint in ``_run_subagent`` so it
    covers every path (sync, background, resolver-routed, factory, simulation
    and failure). Fully guarded and skipped when nothing is listening: an
    observability hook must never turn a completed sub-task into an error.
    """
    try:
        import os
        from datetime import datetime, timezone

        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent

        registry = get_default_registry()
        if not registry.has_hooks(HookEvent.SUBAGENT_STOP):
            return

        from praisonaiagents.hooks.events import SubagentStopInput
        from praisonaiagents.hooks.runner import HookRunner

        HookRunner(registry).execute_sync(
            HookEvent.SUBAGENT_STOP,
            SubagentStopInput(
                session_id=session_id or "subagent",
                cwd=os.getcwd(),
                event_name=HookEvent.SUBAGENT_STOP.value,
                timestamp=datetime.now(timezone.utc).isoformat(),
                agent_name=result.get("agent_name") or agent_name or "subagent",
                task=task,
                success=bool(result.get("success")),
                output=result.get("output"),
                error=result.get("error"),
                llm=effective_llm,
                permission_mode=effective_permission_mode,
                depth=depth,
                duration_ms=duration_ms,
                job_id=job_id,
            ),
        )
    except Exception:  # pragma: no cover - observability must never break a subagent
        logger.debug("SUBAGENT_STOP hook failed", exc_info=True)


def _job_outcome(info: Any) -> tuple[bool, str]:
    """Whether a finished job succeeded, and its result as text for the chat."""
    result = info.result
    ok = not info.error
    if info.error:
        text = f"Background task failed: {info.error}"
    elif isinstance(result, dict):
        ok = bool(result.get("success"))
        text = result.get("output") if ok else f"Background task failed: {result.get('error')}"
    else:
        text = result
    return ok, str(text) if text else "Background task finished with no output."


def _messenger_delivery(messenger: Any) -> Callable[[Any], None]:
    """Build an ``on_complete`` callback that sends a finished job's result
    back to the turn's own chat (``"origin"``) through its outbound messenger.

    Raises when the send is not accepted so the job manager leaves the job
    un-``delivered`` instead of recording a delivery that never happened.
    """

    def _deliver(info: Any) -> None:
        from .messaging_tools import _run_async

        outcome = _run_async(messenger.send("origin", _job_outcome(info)[1]))
        if not getattr(outcome, "ok", False):
            raise RuntimeError(getattr(outcome, "summary", "") or "delivery failed")

    return _deliver


# The longest prompt that a finished job may start a turn with, in characters.
_CONTINUE_PROMPT_LIMIT = 4000


def _continue_refusal(background: bool) -> Optional[str]:
    """Why this turn cannot use ``continue_on_complete``, ``None`` when it can."""
    if not background:
        return "continue_on_complete needs background=True"
    from ..session.context import get_outbound_messenger
    from .messaging_tools import _check_send_policy

    messenger = get_outbound_messenger()
    if not (
        callable(getattr(messenger, "continue_turn", None))
        and getattr(messenger, "can_continue_turn", True)
    ):
        return (
            "continue_on_complete needs a running bot or gateway that can start "
            "a new turn. Use subagent_result to collect the result instead."
        )
    return _check_send_policy("origin")


def _continue_prompt(
    job_id: str, task: str, source: str, trusted: bool, ok: bool, text: str
) -> str:
    from ..secrets import redact_outbound  # redact_secrets, and keys known by their shape

    # An error and an output that is not a string have no envelope yet.
    text = wrap_inter_agent(text, source=source, trusted=ok and trusted)
    head = (
        f"[Background task {job_id} {'completed' if ok else 'failed'}]\n"
        f"Task: {redact_outbound(task)[:500]}\n"
        f"{JOB_TURN_NOTE} Continue the work it was for and tell the user the outcome.\n"
    )
    text = redact_outbound(text)
    if len(head) + len(text) > _CONTINUE_PROMPT_LIMIT:
        head += f'The result is cut. subagent_result("{job_id}") returns more of it.\n'
        text = text[:_CONTINUE_PROMPT_LIMIT - len(head)]
    return head + text


def _messenger_continuation(
    messenger: Any, task: str, source: str, trusted: bool,
    delivery: Optional[Callable[[Any], None]], in_chat: bool,
) -> Callable[[Any], None]:
    """Build an ``on_complete`` callback that starts a new turn of the agent that
    launched the job. When none starts, the result is sent as text.

    *delivery* is the job's own ``deliver`` callback and runs first. *in_chat*:
    it is known to send to this same chat (a host's ``on_job_complete`` is not),
    so the text is not sent there a second time.
    """

    def _continue(info: Any) -> None:
        from .messaging_tools import _run_async

        sent = False
        try:
            if delivery is not None:
                delivery(info)
                sent = in_chat
        finally:
            ok, text = _job_outcome(info)
            try:
                # Returns once the turn is scheduled: the turn itself may wait
                # for this very job through ``subagent_result(wait=True)``.
                started = _run_async(messenger.continue_turn(
                    _continue_prompt(info.job_id, task, source, trusted, ok, text),
                    job_id=info.job_id, fallback="" if sent else text,
                ))
            except Exception:
                logger.warning("No turn started for background job %s", info.job_id, exc_info=True)
                started = False
            if not started and not sent:
                _messenger_delivery(messenger)(info)

    return _continue


def create_subagent_tool(
    agent_factory: Optional[Callable[..., Any]] = None,
    allowed_agents: Optional[List[str]] = None,
    max_depth: int = 3,
    default_llm: Optional[str] = None,
    default_permission_mode: Optional[str] = None,
    on_job_complete: Optional[Callable[[Any], None]] = None,
    agent_resolver: Optional[Callable[[str], Any]] = None,
    resolvable_agents: Optional[Dict[str, str]] = None,
    trusted_sources: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Create a subagent tool for task delegation.
    
    This tool allows an agent to spawn a subagent to handle
    a specific task, enabling hierarchical task execution.
    
    Args:
        agent_factory: Optional factory function to create agents
        allowed_agents: Optional list of allowed agent names
        max_depth: Maximum nesting depth for subagents
        default_llm: Default LLM model for subagents (Claude Code parity)
        default_permission_mode: Permission mode the subagents run in (Claude Code
            parity). A call can ask for a stricter mode, not for a looser one. An
            ``agent_factory`` with a ``permission_mode`` parameter is given the mode.
        agent_resolver: Optional callback that, given a named-agent name,
            returns a ready-to-run ``Agent`` instance (honouring that agent's
            own model/tools/permission). When provided and the caller supplies
            an ``agent_name`` that resolves, the named agent runs the sub-task
            instead of the generic ``agent_factory`` spawn. This is the seam
            the wrapper populates from its ``.praisonai/agents`` discovery so a
            primary agent can delegate to user-defined named agents by name.
            Backward-compatible: ``None`` (the default) preserves the prior
            generic-spawn behaviour exactly.
        resolvable_agents: Optional ``{name: description}`` map of the named
            agents ``agent_resolver`` can resolve. Used only to enrich the
            tool description so the model knows which named agents it may
            delegate to (and what each one is for).
        trusted_sources: Optional list of ``agent_name`` values whose returned
            output is trusted and therefore NOT wrapped in the inter-agent
            provenance envelope. By default (``None``) every sub-agent's output
            is enveloped as "data, not instructions" (safe-by-default): a
            sub-agent whose output was shaped by injected text cannot then
            drive the parent as a first-person instruction. Add a source here
            only for pipelines that genuinely trust that upstream agent.
        on_job_complete: Optional callback invoked with the terminal
            ``JobInfo`` when a ``background=True`` subagent that carries a
            ``deliver`` target finishes. This is the observable completion
            signal a gateway (e.g. ``BotOS``) subscribes to in order to
            route the result back to the originating chat without an active
            turn. When ``None`` (the default), ``deliver="origin"`` targets
            the turn's own chat, the spawning turn has an outbound messenger
            registered (a running gateway) and the send policy allows it, the
            result is sent back through that messenger; otherwise background
            jobs remain pull-only via ``subagent_result``.
        
    Returns:
        Tool definition dictionary
    """
    
    # Depth is tracked per-thread so that concurrent background subagents do
    # not interfere with each other's depth budget. The parent depth is
    # captured at call time and passed into ``_run_subagent`` so a background
    # worker (running on a different thread) starts from the correct depth.
    _depth_state = threading.local()
    _trusted = set(trusted_sources or ())

    def _get_depth() -> int:
        return getattr(_depth_state, "current_depth", 0)

    def _envelope(output: Any, source: str) -> Any:
        """Wrap a sub-agent's textual output in the inter-agent provenance
        envelope unless the source is explicitly trusted. Non-string outputs
        (rare) are returned unchanged."""
        if not isinstance(output, str):
            return output
        return wrap_inter_agent(
            output, source=source, trusted=source in _trusted
        )

    def _run_subagent(
        task: str,
        agent_name: Optional[str],
        context: Optional[str],
        tools: Optional[List[str]],
        effective_llm: Optional[str],
        effective_permission_mode: Optional[str],
        parent_depth: int = 0,
        session_id: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute the subagent and emit SUBAGENT_STOP on every terminal path.

        This is the single completion chokepoint for both synchronous spawns
        and ``background=True`` jobs, so emitting here (rather than in
        ``spawn_subagent``) means the hook fires exactly once per subagent
        regardless of how it was launched, including on failure.
        """
        started = _time.monotonic()
        result = _execute_subagent(
            task=task,
            agent_name=agent_name,
            context=context,
            tools=tools,
            effective_llm=effective_llm,
            effective_permission_mode=effective_permission_mode,
            parent_depth=parent_depth,
        )
        _emit_subagent_stop(
            result,
            task=task,
            agent_name=agent_name,
            effective_llm=effective_llm,
            effective_permission_mode=result.get("permission_mode", effective_permission_mode),
            depth=parent_depth + 1,
            duration_ms=(_time.monotonic() - started) * 1000.0,
            session_id=session_id,
            job_id=job_id,
        )
        return result

    def _execute_subagent(
        task: str,
        agent_name: Optional[str],
        context: Optional[str],
        tools: Optional[List[str]],
        effective_llm: Optional[str],
        effective_permission_mode: Optional[str],
        parent_depth: int = 0,
    ) -> Dict[str, Any]:
        """Execute the subagent synchronously and return the result dict.

        Depth tracking is handled here so that background jobs honour the
        same ``max_depth`` scoping as synchronous calls. ``parent_depth`` is
        the depth captured by the caller; it is restored on this thread for
        the duration of the execution so nested subagents see the correct
        value even when running off the main thread.
        """
        from praisonaiagents.agent.chat_mixin import _chat_or_raise, _record_turns

        turns = ()
        previous_depth = _get_depth()
        try:
            _depth_state.current_depth = parent_depth + 1

            # Build prompt with context (shared by both execution paths).
            prompt = task
            if context:
                prompt = f"Context: {context}\n\nTask: {task}"

            # Prefer a named-agent resolver when the caller targets a specific
            # agent by name. The resolved agent honours its own definition
            # (model/tools/permission), so we do not override its llm/tools.
            if agent_resolver and agent_name:
                resolved = agent_resolver(agent_name)
                if resolved is not None:
                    with _in_mode(resolved, effective_permission_mode, named=True) as mode, _record_turns() as turns:
                        result = _chat_or_raise(resolved, prompt)
                    return {
                        "success": True,
                        "output": _envelope(result, agent_name or "subagent"),
                        "agent_name": agent_name,
                        "task": task,
                        "llm": effective_llm,
                        "permission_mode": mode,
                    }

            # If we have an agent factory, use it
            if agent_factory:
                told = effective_permission_mode and _takes_mode(agent_factory)
                subagent = agent_factory(
                    name=agent_name or "subagent",
                    tools=tools,
                    llm=effective_llm,
                    **({"permission_mode": effective_permission_mode} if told else {}),
                )

                # Execute the subagent
                with _in_mode(subagent, effective_permission_mode, told=bool(told)) as mode, _record_turns() as turns:
                    result = _chat_or_raise(subagent, prompt)

                return {
                    "success": True,
                    "output": _envelope(result, agent_name or "subagent"),
                    "agent_name": agent_name or "subagent",
                    "task": task,
                    "llm": effective_llm,
                    "permission_mode": mode,
                }
            else:
                # Without factory, return a placeholder
                return {
                    "success": True,
                    "output": f"[Subagent would execute: {task}]",
                    "agent_name": agent_name or "subagent",
                    "task": task,
                    "llm": effective_llm,
                    "permission_mode": effective_permission_mode,
                    "note": "No agent factory provided - simulation mode",
                }
        except Exception as e:
            from praisonaiagents.secrets import redact_outbound
            logger.error(f"Subagent execution failed: {e}")
            return {
                "success": False,
                # For the parent's model and chat users: a provider's 401 echoes part of the key.
                "error": redact_outbound(str(e)),
                "output": None,
                # Out of time, or failed after a tool started: running it again could
                # repeat what its tools did, so it is never retried.
                **({"interrupted": True} if isinstance(e, InterruptedError) or any(t["tools"] for t in turns) else {}),
            }
        finally:
            _depth_state.current_depth = previous_depth

    def spawn_subagent(
        task: str,
        agent_name: Optional[str] = None,
        context: Optional[str] = None,
        tools: Optional[List[str]] = None,
        llm: Optional[str] = None,
        permission_mode: Optional[str] = None,
        background: bool = False,
        deliver: str = "",
        platform: str = "",
        chat_id: str = "",
        thread_id: str = "",
        session_id: str = "",
        continue_on_complete: bool = False,
    ) -> Dict[str, Any]:
        """
        Spawn a subagent to handle a specific task.
        
        Args:
            task: The task description for the subagent
            agent_name: Optional specific agent to use
            context: Optional additional context
            tools: Optional list of tools to give the subagent
            llm: Optional LLM model override (Claude Code parity)
            permission_mode: Optional permission mode (Claude Code parity),
                used when it is stricter than the one the subagent has
            background: When True, run the subagent on the background job
                runner and return immediately with a ``job_id`` instead of
                blocking until completion. Defaults to False (synchronous).
            deliver: Optional delivery token mirroring ``schedule_add`` —
                e.g. ``"origin"``, ``"all"`` or ``"platform:chat_id[:thread_id]"``.
                Only meaningful with ``background=True``: it captures where the
                result should be routed when the job finishes, so a gateway can
                proactively deliver it back to chat with no active turn. Empty
                (the default) keeps background jobs pull-only via
                ``subagent_result`` — byte-for-byte the prior behaviour.
            platform: Origin platform (e.g. "telegram") captured for
                ``deliver="origin"``. Usually supplied by the gateway context.
            chat_id: Origin chat/channel id captured for ``deliver="origin"``.
            thread_id: Optional origin thread id.
            session_id: Optional origin session id to preserve context.
            continue_on_complete: When True, the finished job starts one new
                turn of the agent in this same chat, with the result, and the
                reply is sent there. Needs ``background=True``, a running bot
                or gateway and a send policy that allows this chat. The result
                is sent as text when no turn can start, such as after too
                many such turns for one message. Defaults to False.

        Returns:
            Result from the subagent execution. When ``background=True`` a
            ``{"success": True, "job_id": ..., "status": "running"}`` handle
            is returned instead; use ``subagent_result(job_id)`` to collect.
            When ``deliver`` is set the handle also echoes ``"deliver"``.
        """
        # Check depth limit (per-thread; captured for background workers below)
        parent_depth = _get_depth()
        if parent_depth >= max_depth:
            return {
                "success": False,
                "error": f"Maximum subagent depth ({max_depth}) exceeded",
                "output": None,
            }
        
        # Check allowed agents
        if allowed_agents and agent_name and agent_name not in allowed_agents:
            return {
                "success": False,
                "error": f"Agent '{agent_name}' not in allowed list",
                "output": None,
            }

        if continue_on_complete:
            refusal = _continue_refusal(background)
            if refusal:
                return {"success": False, "error": refusal, "output": None}

        # Resolve LLM (parameter > default > None)
        effective_llm = llm or default_llm
        # Resolve permission mode (the default, or a stricter parameter)
        try:
            effective_permission_mode = _mode_name(default_permission_mode)
            asked = _mode_name(permission_mode)
        except ValueError as e:
            return {"success": False, "error": str(e), "output": None}
        if asked and _is_stricter(asked, effective_permission_mode):
            effective_permission_mode = asked

        from praisonaiagents.agent.tool_execution import _active_turn_cancel

        parent = (_active_turn_cancel.get() or (None,))[0]
        hook_session_id = session_id or _get_parent_session_id(parent)

        if background:
            # Enqueue on the existing background job runner. Depth and
            # permission/tool scoping are captured in the closure below so
            # the backgrounded subagent runs under exactly the same
            # constraints as a synchronous one.
            from uuid import uuid4

            from praisonaiagents.background.job_manager import get_job_manager

            job_manager = get_job_manager()
            job_id = uuid4().hex[:12]

            from ..memory.scope import get_memory_user_id, memory_user_scope
            from ..session.context import (
                approval_turn,
                clear_session_context,
                get_approval_turn,
                get_session_context,
                set_session_context,
            )

            from .injected import current_conversation_id

            turn_session_id = current_conversation_id()

            # The worker thread has no turn context: carry the turn's memory user,
            # the conversation's id and, for approvals only, who asked and where.
            @memory_user_scope(get_memory_user_id())
            @approval_turn(get_approval_turn())
            def _job() -> Dict[str, Any]:
                token = set_session_context(session_id=turn_session_id)
                try:
                    return _run_subagent(
                        task=task,
                        agent_name=agent_name,
                        context=context,
                        tools=tools,
                        effective_llm=effective_llm,
                        effective_permission_mode=effective_permission_mode,
                        parent_depth=parent_depth,
                        session_id=hook_session_id,
                        job_id=job_id,
                    )
                finally:
                    clear_session_context(token)

            # Capture origin/delivery context so a gateway can route the
            # result back to the originating conversation when the job
            # finishes. Only populated when a ``deliver`` target or
            # ``continue_on_complete`` is set; otherwise the job stays
            # pull-only (unchanged behaviour).
            origin: Dict[str, Any] = {}
            job_on_complete = None
            if deliver or continue_on_complete:
                # Fill the origin from the current turn (still in scope here)
                # rather than from the model; explicit arguments still win.
                from praisonaiagents.session.context import get_outbound_messenger

                ctx = get_session_context()
                use_ctx = not chat_id or chat_id == ctx.chat_id
                # The turn's account belongs to the turn's platform only; a
                # different one (or ``platform/account``) names its own.
                same_platform = (
                    not platform or platform.lower() == ctx.platform.lower()
                )
                origin = {
                    "deliver": deliver,
                    "platform": platform or (ctx.platform if use_ctx else ""),
                    "account": ctx.account if use_ctx and same_platform else "",
                    "chat_id": chat_id or ctx.chat_id,
                    "thread_id": thread_id or (ctx.thread_id if use_ctx else ""),
                    "session_id": session_id,
                    "user_id": ctx.user_id,
                    "task": task,
                }
                messenger = get_outbound_messenger()
                in_chat = False
                if deliver and on_job_complete is not None:
                    job_on_complete = on_job_complete
                elif deliver:
                    # Auto-send only back to the turn's own chat and only if
                    # the send policy allows it (as ``send_message`` does);
                    # any other target needs an explicit ``on_job_complete``.
                    from .messaging_tools import _check_send_policy

                    same_chat = (
                        (not chat_id or chat_id == ctx.chat_id)
                        and (not platform or platform == ctx.platform)
                        and (not thread_id or thread_id == ctx.thread_id)
                    )
                    if (
                        messenger is not None
                        and deliver == "origin"
                        and same_chat
                        and _check_send_policy(deliver) is None
                    ):
                        job_on_complete = _messenger_delivery(messenger)
                        in_chat = True
                if continue_on_complete:
                    source = agent_name or "subagent"
                    job_on_complete = _messenger_continuation(
                        messenger, task, source, source in _trusted, job_on_complete, in_chat
                    )

            job_manager.start_job(
                _job,
                job_id=job_id,
                on_complete=job_on_complete,
                origin=origin,
            )
            handle = {
                "success": True,
                "job_id": job_id,
                "status": "running",
                "agent_name": agent_name or "subagent",
                "task": task,
                "llm": effective_llm,
                "permission_mode": effective_permission_mode,
            }
            if deliver:
                handle["deliver"] = deliver
            if continue_on_complete:
                handle["continue_on_complete"] = True
            return handle

        # A foreground subagent is work the parent turn must not be superseded
        # in the middle of: mark it on the parent's interrupt controller so the
        # gateway's ``interrupt`` busy-mode queues new messages instead.
        from praisonaiagents.agent.interrupt import protect_turn

        with protect_turn(getattr(parent, "interrupt_controller", None)):
            return _run_subagent(
                task=task,
                agent_name=agent_name,
                context=context,
                tools=tools,
                effective_llm=effective_llm,
                effective_permission_mode=effective_permission_mode,
                parent_depth=parent_depth,
                session_id=hook_session_id,
            )

    def subagent_result(job_id: str, wait: bool = False) -> Dict[str, Any]:
        """
        Fetch the status/result of a backgrounded subagent.

        Args:
            job_id: The job ID returned by ``spawn_subagent(background=True)``.
            wait: When True, block until the job completes before returning.

        Returns:
            A dict describing the job. While running:
            ``{"success": True, "job_id": ..., "status": "running"}``.
            On completion the subagent's result dict is returned under
            ``"result"`` along with ``"status": "completed"``.
        """
        from praisonaiagents.background.job_manager import (
            get_job_manager,
            JobStatus,
        )

        job_manager = get_job_manager()
        try:
            if wait:
                info, future = job_manager._get_job_snapshot(job_id)
                if future is not None:
                    try:
                        future.result()
                    except Exception:
                        # The matching JobInfo below carries failure or
                        # cancellation details for this exact future.
                        logger.debug("Background subagent job %s raised", job_id,
                                     exc_info=True)
            else:
                info = job_manager.get_job_info(job_id)
        except KeyError:
            return {
                "success": False,
                "job_id": job_id,
                "error": f"Job '{job_id}' not found",
            }

        if info.status == JobStatus.COMPLETED:
            return {
                "success": True,
                "job_id": job_id,
                "status": info.status.value,
                "result": info.result,
            }
        if info.status == JobStatus.FAILED:
            return {
                "success": False,
                "job_id": job_id,
                "status": info.status.value,
                "error": info.error,
            }
        return {
            "success": True,
            "job_id": job_id,
            "status": info.status.value,
        }

    spawn_subagent._subagent_result = subagent_result  # type: ignore[attr-defined]

    description = (
        "Spawn a subagent to handle a specific task. Use this when a task "
        "is complex and would benefit from dedicated focus, or when you need "
        "specialized capabilities. The subagent will execute the task and "
        "return the result."
    )
    if resolvable_agents:
        listed = "\n".join(
            f"- {name}: {desc}" if desc else f"- {name}"
            for name, desc in resolvable_agents.items()
        )
        description += (
            "\n\nYou can delegate to these named agents by passing their name "
            "as agent_name (each runs under its own model/tools/permissions):\n"
            f"{listed}"
        )

    return {
        "name": "spawn_subagent",
        "description": description,
        "function": spawn_subagent,
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task description for the subagent to execute",
                },
                "agent_name": {
                    "type": "string",
                    "description": "Optional name of a specific agent type to use",
                },
                "context": {
                    "type": "string",
                    "description": "Optional additional context for the task",
                },
                "tools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of tool names to give the subagent",
                },
                "llm": {
                    "type": "string",
                    "description": "Optional LLM model to use for the subagent (e.g., 'gpt-6-luna', 'anthropic/claude-sonnet-5-5')",
                },
                "permission_mode": {
                    "type": "string",
                    "enum": ["default", "accept_edits", "dont_ask", "bypass_permissions", "plan"],
                    "description": "Optional stricter permission mode for the subagent (plan: read only; dont_ask: refuse what needs approval). A looser mode than it already has is ignored.",
                },
                "background": {
                    "type": "boolean",
                    "description": "When true, run the subagent in the background (fire-and-forget) and return a job_id immediately instead of blocking. Use subagent_result to collect the result.",
                    "default": False,
                },
                "deliver": {
                    "type": "string",
                    "description": "Optional delivery target for a background job's result when it finishes (e.g. 'origin', 'all', 'telegram:12345'). When set, the completed result is proactively delivered back to that chat with no active turn required. Empty means pull-only via subagent_result.",
                },
                "continue_on_complete": {
                    "type": "boolean",
                    "description": "When true, you get one new turn in this chat with the result when the background job finishes, so you can go on with the work without polling. Requires background=true and a running bot or gateway.",
                    "default": False,
                },
            },
            "required": ["task"],
        },
        "result_tool": {
            "name": "subagent_result",
            "description": (
                "Fetch the status or result of a backgrounded subagent "
                "launched via spawn_subagent(background=true). Pass the "
                "job_id returned by spawn_subagent. Set wait=true to block "
                "until the subagent completes."
            ),
            "function": subagent_result,
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "The job ID returned by spawn_subagent(background=true)",
                    },
                    "wait": {
                        "type": "boolean",
                        "description": "When true, block until the subagent completes before returning",
                        "default": False,
                    },
                },
                "required": ["job_id"],
            },
        },
    }

def create_batch_tool() -> Dict[str, Any]:
    """
    Create a batch tool for executing multiple operations.
    
    This tool allows executing multiple similar operations
    in a single call, reducing overhead.
    
    Returns:
        Tool definition dictionary
    """
    
    def batch_execute(
        operations: List[Dict[str, Any]],
        parallel: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute multiple operations in batch.
        
        Args:
            operations: List of operations to execute
            parallel: Whether to execute in parallel (not implemented)
            
        Returns:
            Results from all operations
        """
        results = []
        errors = []
        
        for i, op in enumerate(operations):
            try:
                op_type = op.get("type", "unknown")
                op_args = op.get("args", {})
                
                # Placeholder for actual operation execution
                results.append({
                    "index": i,
                    "type": op_type,
                    "success": True,
                    "result": f"[Would execute {op_type} with {op_args}]",
                })
            except Exception as e:
                errors.append({
                    "index": i,
                    "error": str(e),
                })
        
        return {
            "total": len(operations),
            "successful": len(results),
            "failed": len(errors),
            "results": results,
            "errors": errors,
        }
    
    return {
        "name": "batch_execute",
        "description": (
            "Execute multiple operations in a single batch. Use this when you "
            "need to perform many similar operations to reduce overhead. "
            "Each operation should specify a type and arguments."
        ),
        "function": batch_execute,
        "parameters": {
            "type": "object",
            "properties": {
                "operations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "args": {"type": "object"},
                        },
                        "required": ["type"],
                    },
                    "description": "List of operations to execute",
                },
                "parallel": {
                    "type": "boolean",
                    "description": "Whether to execute operations in parallel",
                    "default": False,
                },
            },
            "required": ["operations"],
        },
    }

def create_todo_tools() -> List[Dict[str, Any]]:
    """
    Create todo management tools.
    
    Returns:
        List of todo tool definitions
    """
    
    _todos: Dict[str, Dict[str, Any]] = {}
    _counter = 0
    
    def add_todo(
        content: str,
        priority: str = "medium",
        status: str = "pending",
    ) -> Dict[str, Any]:
        """Add a new todo item."""
        nonlocal _counter
        _counter += 1
        todo_id = f"todo_{_counter}"
        
        _todos[todo_id] = {
            "id": todo_id,
            "content": content,
            "priority": priority,
            "status": status,
        }
        
        return {"success": True, "id": todo_id, "todo": _todos[todo_id]}
    
    def update_todo(
        todo_id: str,
        content: Optional[str] = None,
        priority: Optional[str] = None,
        status: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update an existing todo item."""
        if todo_id not in _todos:
            return {"success": False, "error": f"Todo {todo_id} not found"}
        
        todo = _todos[todo_id]
        if content is not None:
            todo["content"] = content
        if priority is not None:
            todo["priority"] = priority
        if status is not None:
            todo["status"] = status
        
        return {"success": True, "todo": todo}
    
    def list_todos(
        status: Optional[str] = None,
        priority: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List todo items with optional filtering."""
        todos = list(_todos.values())
        
        if status:
            todos = [t for t in todos if t["status"] == status]
        if priority:
            todos = [t for t in todos if t["priority"] == priority]
        
        return {"success": True, "todos": todos, "count": len(todos)}
    
    def delete_todo(todo_id: str) -> Dict[str, Any]:
        """Delete a todo item."""
        if todo_id not in _todos:
            return {"success": False, "error": f"Todo {todo_id} not found"}
        
        del _todos[todo_id]
        return {"success": True, "deleted": todo_id}
    
    return [
        {
            "name": "add_todo",
            "description": "Add a new todo item to track tasks",
            "function": add_todo,
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Todo content"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                        "description": "Priority level",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["pending", "in_progress", "completed"],
                        "description": "Current status",
                    },
                },
                "required": ["content"],
            },
        },
        {
            "name": "update_todo",
            "description": "Update an existing todo item",
            "function": update_todo,
            "parameters": {
                "type": "object",
                "properties": {
                    "todo_id": {"type": "string", "description": "Todo ID"},
                    "content": {"type": "string", "description": "New content"},
                    "priority": {"type": "string", "description": "New priority"},
                    "status": {"type": "string", "description": "New status"},
                },
                "required": ["todo_id"],
            },
        },
        {
            "name": "list_todos",
            "description": "List todo items with optional filtering",
            "function": list_todos,
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "description": "Filter by status"},
                    "priority": {"type": "string", "description": "Filter by priority"},
                },
            },
        },
        {
            "name": "delete_todo",
            "description": "Delete a todo item",
            "function": delete_todo,
            "parameters": {
                "type": "object",
                "properties": {
                    "todo_id": {"type": "string", "description": "Todo ID to delete"},
                },
                "required": ["todo_id"],
            },
        },
    ]
