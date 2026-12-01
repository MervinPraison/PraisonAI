"""
Subagent Tool for PraisonAI Agents.

Provides a tool for spawning subagents to handle specific tasks,
enabling hierarchical task delegation and multi-agent coordination.
"""

import inspect
import threading
import time as _time
import uuid
from praisonaiagents._logging import get_logger
from praisonaiagents.session.provenance import wrap_inter_agent
from typing import Any, Callable, Dict, List, Optional

logger = get_logger(__name__)


def _resolve_session_id(session_id: str = "") -> str:
    if session_id:
        return session_id
    try:
        from praisonaiagents.session.context import get_session_context

        ctx_sid = getattr(get_session_context(), "session_id", "") or ""
        if ctx_sid:
            return ctx_sid
    except Exception:
        logger.debug("Could not resolve session_id from session context", exc_info=True)
    return "subagent"


def _emit_subagent_start(
    task: str,
    agent_name: Optional[str],
    effective_llm: Optional[str],
    effective_permission_mode: Optional[str],
    depth: int,
    *,
    session_id: str = "",
    job_id: Optional[str] = None,
    background: bool = False,
) -> None:
    """Best-effort emit of SUBAGENT_START when a subagent is spawned."""
    try:
        import os
        from datetime import datetime, timezone

        from praisonaiagents.hooks.registry import get_default_registry
        from praisonaiagents.hooks.types import HookEvent

        registry = get_default_registry()
        if not registry.has_hooks(HookEvent.SUBAGENT_START):
            return

        from praisonaiagents.hooks.events import SubagentStartInput
        from praisonaiagents.hooks.runner import HookRunner

        HookRunner(registry).execute_sync(
            HookEvent.SUBAGENT_START,
            SubagentStartInput(
                session_id=_resolve_session_id(session_id),
                cwd=os.getcwd(),
                event_name=HookEvent.SUBAGENT_START.value,
                timestamp=datetime.now(timezone.utc).isoformat(),
                agent_name=agent_name or "subagent",
                task=task,
                job_id=job_id,
                background=background,
                llm=effective_llm,
                permission_mode=effective_permission_mode,
                depth=depth,
            ),
        )
    except Exception:  # pragma: no cover - observability must never break a subagent
        logger.debug("SUBAGENT_START hook failed", exc_info=True)


def _emit_subagent_stop(
    result: Dict[str, Any],
    task: str,
    agent_name: Optional[str],
    effective_llm: Optional[str],
    effective_permission_mode: Optional[str],
    depth: int,
    duration_ms: float,
    *,
    session_id: str = "",
    job_id: Optional[str] = None,
    background: bool = False,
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
                session_id=_resolve_session_id(session_id),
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
                background=background,
            ),
        )
    except Exception:  # pragma: no cover - observability must never break a subagent
        logger.debug("SUBAGENT_STOP hook failed", exc_info=True)


def _call_agent_factory(
    agent_factory: Callable[..., Any],
    *,
    name: str,
    tools: Optional[List[str]],
    llm: Optional[str],
    permission_mode: Optional[str],
) -> Any:
    """Invoke ``agent_factory`` while forwarding ``permission_mode`` and ``message_steering`` when supported."""
    base_kwargs: Dict[str, Any] = {"name": name, "tools": tools, "llm": llm}
    extra_kwargs: Dict[str, Any] = {}
    try:
        sig = inspect.signature(agent_factory)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if permission_mode is not None and ("permission_mode" in params or has_var_kw):
            extra_kwargs["permission_mode"] = permission_mode
        if "message_steering" in params:
            extra_kwargs["message_steering"] = True
    except (TypeError, ValueError):
        logger.debug("Could not inspect agent_factory signature", exc_info=True)

    if extra_kwargs:
        try:
            return agent_factory(**base_kwargs, **extra_kwargs)
        except TypeError:
            logger.debug("agent_factory rejected optional kwargs %s; retrying base signature", list(extra_kwargs))
    return agent_factory(**base_kwargs)


def _messenger_delivery(messenger: Any) -> Callable[[Any], None]:
    """Build an ``on_complete`` callback that sends a finished job's result
    back to the turn's own chat (``"origin"``) through its outbound messenger.

    Raises when the send is not accepted so the job manager leaves the job
    un-``delivered`` instead of recording a delivery that never happened.
    """

    def _deliver(info: Any) -> None:
        from .messaging_tools import _run_async

        result = info.result
        if info.error:
            text = f"Background task failed: {info.error}"
        elif isinstance(result, dict):
            text = result.get("output") if result.get("success") else (
                f"Background task failed: {result.get('error')}"
            )
        else:
            text = result
        if not text:
            text = "Background task finished with no output."
        outcome = _run_async(messenger.send("origin", str(text)))
        if not getattr(outcome, "ok", False):
            raise RuntimeError(getattr(outcome, "summary", "") or "delivery failed")

    return _deliver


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
    default_background: bool = False,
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
        default_permission_mode: Default permission mode for subagents (Claude Code parity)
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
    _handles: Dict[str, Dict[str, Any]] = {}
    _handles_lock = threading.Lock()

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
        *,
        session_id: str = "",
        handle: Optional[Dict[str, Any]] = None,
        background: bool = False,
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
            handle=handle,
        )
        job_id = handle.get("job_id") if handle else None
        if handle is not None:
            with _handles_lock:
                if handle.get("status") != "cancelled":
                    handle["status"] = "completed" if result.get("success") else "failed"
                handle["output"] = result.get("output")
                handle["error"] = result.get("error")
        _emit_subagent_stop(
            result,
            task=task,
            agent_name=agent_name,
            effective_llm=effective_llm,
            effective_permission_mode=effective_permission_mode,
            depth=parent_depth + 1,
            duration_ms=(_time.monotonic() - started) * 1000.0,
            session_id=session_id,
            job_id=job_id,
            background=background,
        )
        return result

    def _drain_pending_messages(subagent: Any, handle: Optional[Dict[str, Any]], result: Any) -> Any:
        """Deliver any messages queued while this subagent was running without live steering."""
        if handle is None:
            return result
        while True:
            with _handles_lock:
                pending = handle.get("pending_messages")
                if not pending or handle.get("status") == "cancelled":
                    return result
                next_msg = pending.pop(0)
            result = subagent.chat(next_msg)

    def _execute_subagent(
        task: str,
        agent_name: Optional[str],
        context: Optional[str],
        tools: Optional[List[str]],
        effective_llm: Optional[str],
        effective_permission_mode: Optional[str],
        parent_depth: int = 0,
        handle: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute the subagent synchronously and return the result dict.

        Depth tracking is handled here so that background jobs honour the
        same ``max_depth`` scoping as synchronous calls. ``parent_depth`` is
        the depth captured by the caller; it is restored on this thread for
        the duration of the execution so nested subagents see the correct
        value even when running off the main thread.
        """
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
                    if handle is not None:
                        with _handles_lock:
                            handle["agent"] = resolved
                    result = _drain_pending_messages(resolved, handle, resolved.chat(prompt))
                    return {
                        "success": True,
                        "output": _envelope(result, agent_name or "subagent"),
                        "agent_name": agent_name,
                        "task": task,
                        "llm": effective_llm,
                        "permission_mode": effective_permission_mode,
                    }

            # If we have an agent factory, use it
            if agent_factory:
                subagent = _call_agent_factory(
                    agent_factory,
                    name=agent_name or "subagent",
                    tools=tools,
                    llm=effective_llm,
                    permission_mode=effective_permission_mode,
                )
                if handle is not None:
                    with _handles_lock:
                        handle["agent"] = subagent

                # Execute the subagent
                result = _drain_pending_messages(subagent, handle, subagent.chat(prompt))

                return {
                    "success": True,
                    "output": _envelope(result, agent_name or "subagent"),
                    "agent_name": agent_name or "subagent",
                    "task": task,
                    "llm": effective_llm,
                    "permission_mode": effective_permission_mode,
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
            logger.error(f"Subagent execution failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "output": None,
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
        background: Optional[bool] = None,
        deliver: str = "",
        platform: str = "",
        chat_id: str = "",
        thread_id: str = "",
        session_id: str = "",
    ) -> Dict[str, Any]:
        """
        Spawn a subagent to handle a specific task.
        
        Args:
            task: The task description for the subagent
            agent_name: Optional specific agent to use
            context: Optional additional context
            tools: Optional list of tools to give the subagent
            llm: Optional LLM model override (Claude Code parity)
            permission_mode: Optional permission mode (Claude Code parity)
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

        # Resolve LLM (parameter > default > None)
        effective_llm = llm or default_llm
        # Resolve permission mode (parameter > default > None)
        effective_permission_mode = permission_mode or default_permission_mode
        use_background = default_background if background is None else bool(background)
        resolved_sid = _resolve_session_id(session_id)

        if use_background:
            # Enqueue on the existing background job runner. Depth and
            # permission/tool scoping are captured in the closure below so
            # the backgrounded subagent runs under exactly the same
            # constraints as a synchronous one.
            from praisonaiagents.background.job_manager import get_job_manager

            job_manager = get_job_manager()
            entry: Dict[str, Any] = {
                "job_id": None,
                "agent_name": agent_name or "subagent",
                "task": task,
                "background": True,
                "status": "running",
                "session_id": resolved_sid,
                "agent": None,
                "pending_messages": [],
                "output": None,
                "error": None,
            }
            ready = threading.Event()

            def _job() -> Dict[str, Any]:
                ready.wait(timeout=5.0)
                return _run_subagent(
                    task=task,
                    agent_name=agent_name,
                    context=context,
                    tools=tools,
                    effective_llm=effective_llm,
                    effective_permission_mode=effective_permission_mode,
                    parent_depth=parent_depth,
                    session_id=resolved_sid,
                    handle=entry,
                    background=True,
                )

            # Capture origin/delivery context so a gateway can route the
            # result back to the originating conversation when the job
            # finishes. Only populated when a ``deliver`` target is set;
            # otherwise the job stays pull-only (unchanged behaviour).
            origin: Dict[str, Any] = {}
            job_on_complete = None
            if deliver:
                # Fill the origin from the current turn (still in scope here)
                # rather than from the model; explicit arguments still win.
                from praisonaiagents.session.context import (
                    get_outbound_messenger,
                    get_session_context,
                )

                ctx = get_session_context()
                use_ctx = not chat_id or chat_id == ctx.chat_id
                origin = {
                    "deliver": deliver,
                    "platform": platform or (ctx.platform if use_ctx else ""),
                    "chat_id": chat_id or ctx.chat_id,
                    "thread_id": thread_id or (ctx.thread_id if use_ctx else ""),
                    "session_id": session_id,
                    "user_id": ctx.user_id,
                    "task": task,
                }
                if on_job_complete is not None:
                    job_on_complete = on_job_complete
                else:
                    # Auto-send only back to the turn's own chat and only if
                    # the send policy allows it (as ``send_message`` does);
                    # any other target needs an explicit ``on_job_complete``.
                    from .messaging_tools import _check_send_policy

                    messenger = get_outbound_messenger()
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

            job_id = job_manager.start_job(
                _job,
                on_complete=job_on_complete,
                origin=origin,
            )
            with _handles_lock:
                entry["job_id"] = job_id
                _handles[job_id] = entry
            _emit_subagent_start(
                task=task,
                agent_name=agent_name,
                effective_llm=effective_llm,
                effective_permission_mode=effective_permission_mode,
                depth=parent_depth + 1,
                session_id=resolved_sid,
                job_id=job_id,
                background=True,
            )
            ready.set()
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
            return handle

        # A foreground subagent is work the parent turn must not be superseded
        # in the middle of: mark it on the parent's interrupt controller so the
        # gateway's ``interrupt`` busy-mode queues new messages instead.
        from praisonaiagents.agent.interrupt import protect_turn
        from praisonaiagents.agent.tool_execution import _active_turn_cancel

        sync_id = f"sub_{uuid.uuid4().hex[:8]}"
        sync_entry: Dict[str, Any] = {
            "job_id": sync_id,
            "agent_name": agent_name or "subagent",
            "task": task,
            "background": False,
            "status": "running",
            "session_id": resolved_sid,
            "agent": None,
            "pending_messages": [],
            "output": None,
            "error": None,
        }
        with _handles_lock:
            _handles[sync_id] = sync_entry
        _emit_subagent_start(
            task=task,
            agent_name=agent_name,
            effective_llm=effective_llm,
            effective_permission_mode=effective_permission_mode,
            depth=parent_depth + 1,
            session_id=resolved_sid,
            job_id=sync_id,
            background=False,
        )

        parent = (_active_turn_cancel.get() or (None,))[0]
        with protect_turn(getattr(parent, "interrupt_controller", None)):
            return _run_subagent(
                task=task,
                agent_name=agent_name,
                context=context,
                tools=tools,
                effective_llm=effective_llm,
                effective_permission_mode=effective_permission_mode,
                parent_depth=parent_depth,
                session_id=resolved_sid,
                handle=sync_entry,
                background=False,
            )

    def _deliver_to_entry(entry: Dict[str, Any], message: str, priority: int, wait: bool) -> Dict[str, Any]:
        jid = entry["job_id"]
        with _handles_lock:
            status = entry.get("status")
            agent = entry.get("agent")
        if status == "running":
            if agent is not None and callable(getattr(agent, "steer", None)) and getattr(agent, "message_steering_enabled", True):
                steer_id = agent.steer(message, priority=priority)
                if steer_id:
                    return {"success": True, "job_id": jid, "agent_name": entry["agent_name"], "delivery": "steered", "steer_id": steer_id, "status": "running"}
            with _handles_lock:
                entry.setdefault("pending_messages", []).append(message)
            return {"success": True, "job_id": jid, "agent_name": entry["agent_name"], "delivery": "queued", "status": "running"}

        if agent is None:
            return {"success": False, "job_id": jid, "error": f"Subagent '{jid}' has no stateful agent to message"}

        def _followup() -> Dict[str, Any]:
            with _handles_lock:
                entry["status"] = "running"
            try:
                out = _drain_pending_messages(agent, entry, agent.chat(message))
                enveloped = _envelope(out, entry["agent_name"])
                with _handles_lock:
                    entry["status"] = "completed"
                    entry["output"] = enveloped
                return {"success": True, "job_id": jid, "agent_name": entry["agent_name"], "output": enveloped}
            except Exception as exc:
                with _handles_lock:
                    entry["status"] = "failed"
                    entry["error"] = str(exc)
                return {"success": False, "job_id": jid, "error": str(exc)}

        if wait:
            res = _followup()
            res["delivery"] = "resumed"
            return res

        from praisonaiagents.background.job_manager import get_job_manager

        followup_job_id = get_job_manager().start_job(_followup)
        return {"success": True, "job_id": jid, "followup_job_id": followup_job_id, "agent_name": entry["agent_name"], "delivery": "resumed_background", "status": "running"}

    def subagent_send_message(job_id: str, message: str, priority: int = 5, wait: bool = False) -> Dict[str, Any]:
        """Send a live steering update to a running subagent or resume a completed one."""
        clean = (message or "").strip()
        if not clean:
            return {"success": False, "error": "Message must not be empty"}
        if job_id == "all":
            with _handles_lock:
                running = [e for e in _handles.values() if e.get("status") == "running"]
            targets = [_deliver_to_entry(e, clean, priority, False) for e in running]
            return {"success": True, "forwarded_count": len(targets), "targets": targets}
        with _handles_lock:
            entry = _handles.get(job_id)
        if entry is None:
            return {"success": False, "job_id": job_id, "error": f"Subagent '{job_id}' not found"}
        return _deliver_to_entry(entry, clean, priority, wait)

    def subagent_list(active_only: bool = False) -> Dict[str, Any]:
        """List subagents spawned through this tool along with active/total counts."""
        with _handles_lock:
            entries = list(_handles.values())
        items = [
            {
                "job_id": e["job_id"],
                "agent_name": e["agent_name"],
                "task": e["task"],
                "status": e["status"],
                "background": e["background"],
            }
            for e in entries
            if (not active_only or e.get("status") == "running")
        ]
        active_count = sum(1 for e in entries if e.get("status") == "running")
        return {"success": True, "active_count": active_count, "total_count": len(entries), "subagents": items}

    def subagent_cancel(job_id: str) -> Dict[str, Any]:
        """Cancel a running background subagent and trigger its interrupt controller if present."""
        with _handles_lock:
            entry = _handles.get(job_id)
        if entry is None:
            return {"success": False, "job_id": job_id, "error": f"Subagent '{job_id}' not found"}
        agent = entry.get("agent")
        ic = getattr(agent, "interrupt_controller", None)
        if ic is not None and callable(getattr(ic, "request_interrupt", None)):
            ic.request_interrupt("cancelled by parent")
        cancelled = False
        try:
            from praisonaiagents.background.job_manager import get_job_manager

            cancelled = bool(get_job_manager().cancel_job(job_id))
        except KeyError:
            cancelled = False
        with _handles_lock:
            entry["status"] = "cancelled"
        return {"success": True, "job_id": job_id, "status": "cancelled", "job_cancelled": cancelled}

    def steer_active(message: str, priority: int = 5) -> Dict[str, Any]:
        """Forward a message to every currently running subagent (live steer or queued follow-up)."""
        return subagent_send_message("all", message, priority=priority, wait=False)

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
    spawn_subagent._subagent_send_message = subagent_send_message  # type: ignore[attr-defined]
    spawn_subagent._subagent_list = subagent_list  # type: ignore[attr-defined]
    spawn_subagent._subagent_cancel = subagent_cancel  # type: ignore[attr-defined]
    spawn_subagent._steer_active = steer_active  # type: ignore[attr-defined]
    if default_background and spawn_subagent.__doc__:
        spawn_subagent.__doc__ = spawn_subagent.__doc__.replace(
            "Defaults to False (synchronous).",
            "Defaults to True (non-blocking background; pass background=False to wait inline).",
        )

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

    result_tool_def: Dict[str, Any] = {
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
    }
    send_message_tool_def: Dict[str, Any] = {
        "name": "subagent_send_message",
        "description": (
            "Send a message or updated guidance to a subagent. When the subagent "
            "is still running, steers it live mid-flight (or queues the update). "
            "Pass job_id='all' to forward guidance to all currently running subagents. "
            "When completed, resumes the same stateful subagent with its prior context."
        ),
        "function": subagent_send_message,
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Subagent job_id, or 'all' for every running subagent"},
                "message": {"type": "string", "description": "Instruction or context update to deliver"},
                "priority": {"type": "integer", "description": "Steering priority (1=low, 5=normal, 10=high, 20=urgent)", "default": 5},
                "wait": {"type": "boolean", "description": "When resuming a completed subagent, wait inline if true", "default": False},
            },
            "required": ["job_id", "message"],
        },
    }
    list_tool_def: Dict[str, Any] = {
        "name": "subagent_list",
        "description": "List subagents spawned in this session with active/total counts and current status.",
        "function": subagent_list,
        "parameters": {
            "type": "object",
            "properties": {
                "active_only": {"type": "boolean", "description": "Return only currently running subagents", "default": False},
            },
        },
    }
    cancel_tool_def: Dict[str, Any] = {
        "name": "subagent_cancel",
        "description": "Cancel a running background subagent by job_id.",
        "function": subagent_cancel,
        "parameters": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "The job_id of the subagent to cancel"},
            },
            "required": ["job_id"],
        },
    }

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
                    "description": "Optional LLM model to use for the subagent (e.g., 'gpt-4o-mini', 'claude-3-sonnet')",
                },
                "permission_mode": {
                    "type": "string",
                    "enum": ["default", "accept_edits", "dont_ask", "bypass_permissions", "plan"],
                    "description": "Optional permission mode for the subagent (default, accept_edits, dont_ask, bypass_permissions, plan)",
                },
                "background": {
                    "type": "boolean",
                    "description": (
                        "When true, run the subagent in the background and return a job_id immediately instead of blocking. "
                        f"Defaults to {'true' if default_background else 'false'}."
                    ),
                    "default": bool(default_background),
                },
                "deliver": {
                    "type": "string",
                    "description": "Optional delivery target for a background job's result when it finishes (e.g. 'origin', 'all', 'telegram:12345'). When set, the completed result is proactively delivered back to that chat with no active turn required. Empty means pull-only via subagent_result.",
                },
            },
            "required": ["task"],
        },
        "result_tool": result_tool_def,
        "send_message_tool": send_message_tool_def,
        "list_tool": list_tool_def,
        "cancel_tool": cancel_tool_def,
        "companion_tools": [result_tool_def, send_message_tool_def, list_tool_def, cancel_tool_def],
        "steer_active": steer_active,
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
