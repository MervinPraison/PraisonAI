"""ContextVar-backed per-run and per-branch agent history isolation.

Two complementary scopes share this module:

1. **History scope** (``_history_scope`` / ``_enter_history_scope``):
   Isolates ``Agent.chat_history`` per orchestrator run, batch row, or
   sequential loop iteration via ``_SCOPED_HISTORIES`` without shallow-copying
   the ``Agent`` object. Within one scope, repeated steps using the same agent
   share the same scoped history state (preserving intra-run continuity) and
   attribute mutations on the agent (e.g. ``_last_error`` or subclass counters)
   remain visible on the original instance. Across runs, rows, or loop items,
   each scope starts cleanly from the agent's baseline ``chat_history``.

2. **Branch scope** (``_branch_scope`` / ``_enter_branch`` / ``_branch_agent``):
   Isolates concurrent fan-out (``Parallel``, ``Loop(parallel=True)``, and
   concurrent ``async_execution=True`` task batches sharing an agent) by
   lazily shallow-forking each shared ``Agent`` via ``Agent._fork_history()``
   seeded from its baseline ``chat_history`` so concurrent threads/tasks never
   race on ``chat_history`` or per-turn state.

Standalone ``Agent.chat()`` / ``Agent.achat()`` calls run outside both scopes
and retain their existing stateful history behavior unchanged.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, Optional

# Per-branch shallow agent clones for concurrent fan-out.
# Maps id(shared agent) -> that branch's clone (created lazily), or None if unset.
_BRANCH_AGENTS: contextvars.ContextVar[Optional[Dict[int, Any]]] = contextvars.ContextVar(
    "praisonai_workflow_branch_agents", default=None
)

# Per-run / per-row / per-sequential-loop-item chat_history state isolation.
# Maps id(agent) -> that scope's AsyncSafeState (created lazily), or None if unset.
_SCOPED_HISTORIES: contextvars.ContextVar[Optional[Dict[int, Any]]] = contextvars.ContextVar(
    "praisonai_scoped_chat_histories", default=None
)


def _enter_branch(shared_agents: Iterable[Any]) -> contextvars.Token:
    """Mark ``shared_agents`` for per-branch shallow cloning in this context."""
    clones = dict(_BRANCH_AGENTS.get() or {})
    for agent in shared_agents:
        if agent is not None:
            clones[id(agent)] = None
    return _BRANCH_AGENTS.set(clones)


@contextmanager
def _branch_scope(shared_agents: Iterable[Any]) -> Iterator[None]:
    """Context manager wrapper around :func:`_enter_branch` and token reset."""
    token = _enter_branch(shared_agents)
    try:
        yield
    finally:
        _BRANCH_AGENTS.reset(token)


def _branch_agent(agent: Any) -> Any:
    """Return this branch's private clone of ``agent`` if it is shared across
    concurrent branches, otherwise ``agent`` itself.

    One Agent instance appends every call to its own ``chat_history``, so
    running it from several threads/tasks at once leaks sibling prompts into
    each request. The fork shares config, tools and memory while owning an
    isolated ``chat_history`` seeded from the enclosing scope's active history
    (or the agent's baseline when unscoped).
    """
    clones = _BRANCH_AGENTS.get()
    if not clones or id(agent) not in clones or not hasattr(agent, "_fork_history"):
        return agent
    clone = clones[id(agent)]
    if clone is None:
        # Load a saved session into the shared agent once, before any sibling
        # forks; forks never reload it, so a sibling cannot pick up turns an
        # earlier sibling already saved.
        restore = getattr(agent, "_restore_saved_history", None)
        if restore is not None:
            restore()
        # Preserve history accumulated earlier in the enclosing run/loop item
        # (e.g. a setup step before Parallel or a prior task before an async
        # batch) while keeping sibling branches isolated from each other.
        scoped_state = _scoped_history_state(agent)
        if scoped_state is not None:
            with scoped_state.lock():
                seed = list(scoped_state.value)
            clone = clones[id(agent)] = agent._fork_history(initial_history=seed)
        else:
            baseline = (
                agent._baseline_chat_history()
                if hasattr(agent, "_baseline_chat_history")
                else None
            )
            if baseline is not None:
                clone = clones[id(agent)] = agent._fork_history(initial_history=baseline)
            else:
                clone = clones[id(agent)] = agent._fork_history()
    return clone


def _materialized_branch_clone(agent: Any) -> Any:
    """Return this branch's already-created clone of ``agent``, or None.

    Lets reads through the shared agent (e.g. ``task.agent.chat_history`` in a
    task callback) see the history of the fork that actually ran the task.
    """
    clones = _BRANCH_AGENTS.get()
    if not clones:
        return None
    return clones.get(id(agent))


def _enter_history_scope(agents: Iterable[Any]) -> contextvars.Token:
    """Isolate ``chat_history`` for ``agents`` within the current context."""
    scoped = dict(_SCOPED_HISTORIES.get() or {})
    for agent in agents:
        if agent is not None and hasattr(agent, "_fork_history"):
            scoped[id(agent)] = None
    return _SCOPED_HISTORIES.set(scoped)


@contextmanager
def _history_scope(agents: Iterable[Any]) -> Iterator[None]:
    """Context manager isolating ``chat_history`` for ``agents`` in this scope.

    If an enclosing concurrent ``_BRANCH_AGENTS`` scope already tracks any of
    these agents (e.g. a sequential ``Loop`` nested inside a ``Parallel``
    branch), those entries are also reset for the duration of this scope so
    the inner iterations stay isolated from one another.
    """
    agent_list = [a for a in agents if a is not None and hasattr(a, "_fork_history")]
    history_token = _enter_history_scope(agent_list)
    active_branches = _BRANCH_AGENTS.get()
    branch_token = None
    if active_branches:
        overlapping = [a for a in agent_list if id(a) in active_branches]
        if overlapping:
            branch_token = _enter_branch(overlapping)
    try:
        yield
    finally:
        if branch_token is not None:
            _BRANCH_AGENTS.reset(branch_token)
        _SCOPED_HISTORIES.reset(history_token)


def _register_history_agent(agent: Any) -> None:
    """Include a lazily constructed agent in the active history scope, if any."""
    scoped = _SCOPED_HISTORIES.get()
    if (
        scoped is not None
        and agent is not None
        and id(agent) not in scoped
        and hasattr(agent, "_fork_history")
    ):
        scoped[id(agent)] = None


def _peek_scoped_history_state(agent: Any) -> Any:
    """Return an already-materialized scoped ``AsyncSafeState`` for ``agent``, or None."""
    scoped = _SCOPED_HISTORIES.get()
    if not scoped:
        return None
    return scoped.get(id(agent))


def _scoped_history_state(agent: Any) -> Any:
    """Return this context's private ``AsyncSafeState`` for ``agent``, or None."""
    scoped = _SCOPED_HISTORIES.get()
    if not scoped or id(agent) not in scoped:
        return None
    state = scoped[id(agent)]
    if state is None:
        from .async_safety import AsyncSafeState

        # Load a saved session into the baseline first, so every scope starts
        # from the same restored history.
        restore = getattr(agent, "_restore_saved_history", None)
        if restore is not None:
            restore()
        baseline = (
            agent._baseline_chat_history()
            if hasattr(agent, "_baseline_chat_history")
            else []
        )
        state = AsyncSafeState(baseline)
        # Baseline messages predate this scope; start auto-save after them so
        # each scope saves only its own new messages once.
        state._auto_save_last_index = len(baseline)
        scoped[id(agent)] = state
    return state
