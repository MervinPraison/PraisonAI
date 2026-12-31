"""
Approval registry for PraisonAI Agents.

Centralises approval state that was previously scattered across module-level
globals.  Supports **per-agent** backends so different agents can use
different approval channels (console, webhook, Slack, …) without touching
the ``Agent`` class.

Usage (no Agent param needed)::

    from praisonaiagents.approval import get_approval_registry, AutoApproveBackend

    registry = get_approval_registry()
    registry.set_backend(AutoApproveBackend(), agent_name="bot-agent")
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import threading
import time
from praisonaiagents._logging import get_logger
import os
from typing import Callable, Dict, List, Optional, Set

from ..utils.turn_limit import tool_limit
from .protocols import ApprovalDecision, ApprovalProtocol, ApprovalRequest
from .utils import approved_arguments, removed_names

logger = get_logger(__name__)

# Default dangerous tools — same as old approval.py
DEFAULT_DANGEROUS_TOOLS: Dict[str, str] = {
    "execute_command": "critical",
    "kill_process": "critical",
    "execute_code": "critical",
    "acp_execute_command": "critical",
    "write_file": "high",
    "edit_file": "high",
    "apply_patch": "high",
    "delete_file": "high",
    "move_file": "high",
    "copy_file": "high",
    "acp_create_file": "high",
    "acp_edit_file": "high",
    "acp_delete_file": "high",
    "multiedit": "high",
    "code_execute_command": "critical",
    "code_write_file": "high",
    "code_apply_diff": "high",
    "code_search_replace": "high",
    "execute_query": "high",
    "github_create_branch": "high",
    "github_commit_and_push": "high",
    "github_create_pull_request": "high",
    # Outbound mail and messages act as the operator, outside the workspace.
    "send_email": "high",
    "reply_email": "high",
    "forward_email": "high",
    "send_draft": "high",
    "smtp_send_email": "high",
    "send_message": "high",
    "ask_conversation": "medium",
    "draft_email": "medium",
    "smtp_draft_email": "medium",
    "archive_email": "medium",
    "smtp_archive_email": "medium",
    "create_inbox": "medium",
    # Scheduled jobs run the agent later, unattended.
    "schedule_add": "medium",
    "schedule_update": "medium",
    "schedule_remove": "low",
    "schedule_pause": "low",
    "schedule_resume": "low",
    # The dispatcher starts an agent for a kanban task that is ready. A link makes a
    # waiting task ready once its parents are done.
    "kanban_create": "medium",
    "kanban_link": "medium",
    "execute_code_with_tools": "critical",
    # Computer control acts directly on the operator's desktop.
    "computer_click": "critical",
    "computer_move": "critical",
    "computer_type": "critical",
    "computer_key": "critical",
    "computer_scroll": "critical",
    "evaluate": "medium",
    "crawl": "medium",
    "scrape_page": "medium",
}

# Internal, namespaced synthetic approval target for the runaway-safety gate.
# A detected doom/repeat loop routes through the approval pipeline as this
# target instead of unconditionally blocking. The double-underscore name can
# never collide with a real agent tool (tool names are identifiers the model
# emits), so registering it does NOT force approval onto — or block — an
# ordinary user tool, and it is intentionally kept OUT of
# ``DEFAULT_DANGEROUS_TOOLS`` so the ``safe``/``read_only`` presets are
# unaffected. It is registered at ``critical`` risk (see ``__init__``) so the
# default posture (no explicit allow) still stops, preserving the historical
# hard-block; an explicit allow (``__doom_loop__``/``doom_loop`` policy,
# env/YAML auto-approve, or a human continue) lets a legitimate repeat
# (e.g. polling a build status) proceed.
DOOM_LOOP_TARGET = "__doom_loop__"

# Permission presets — resolved to deny frozensets at Agent.__init__ time.
# Usage: Agent(approval="safe") — or set PRAISONAI_TOOL_SAFETY=<preset>
# which applies as the default when no ``approval=`` kwarg is passed.
#
# ``default`` is the baseline we apply when nothing is configured: it
# only blocks operations the LLM should never execute unattended —
# destructive file ops (delete/move/copy) and arbitrary shell/code
# execution. Read, create and edit stay allowed because those are
# what 99% of useful agent workflows need. Users who want the old
# ``trust the LLM with everything`` behaviour pass ``approval="full"``
# or set ``PRAISONAI_TOOL_SAFETY=off``; users who want stricter
# controls can opt into ``approval="safe"`` or ``"read_only"``.
PERMISSION_PRESETS = {
    # "default" — blocks delete + shell/code exec + git push/PR. Allows read/create/edit.
    "default": frozenset({
        "execute_command", "kill_process", "execute_code", "acp_execute_command", "code_execute_command",
        "execute_code_with_tools", "delete_file", "move_file", "copy_file", "acp_delete_file",
        "github_create_branch", "github_commit_and_push", "github_create_pull_request",
        "computer_click", "computer_move", "computer_type", "computer_key", "computer_scroll",
    }),
    # "safe" — blocks all dangerous tools (file writes, shell exec, etc.)
    "safe": frozenset(DEFAULT_DANGEROUS_TOOLS.keys()),
    # "read_only" — alias of "safe" (blocks all dangerous tools)
    "read_only": frozenset(DEFAULT_DANGEROUS_TOOLS.keys()),
    # "full" — no restrictions (trust the LLM). Equivalent to "off" env.
    "full": frozenset(),
    # "off" — alias of "full" for the env-var off-switch.
    "off": frozenset(),
}

# Optional host hook (Issue #5912): a runner that bounds concurrent work (e.g.
# the gateway's admission gate) binds a zero-arg factory here for the duration
# of an admitted turn. The registry enters ``factory()`` — a sync *and* async
# context manager — around the backend's human wait so a turn parked on a
# person does not occupy a run slot. Unbound (the default) is a no-op.
HUMAN_WAIT_SCOPE: contextvars.ContextVar[Optional[Callable[[], object]]] = contextvars.ContextVar(
    "praisonai_approval_human_wait_scope", default=None
)


def _human_wait_scope() -> object:
    factory = HUMAN_WAIT_SCOPE.get()
    if factory is None:
        import contextlib
        return contextlib.nullcontext()
    return factory()


# Marks "use the registry's own timeout" for a backend asked via ``backend=``.
_REGISTRY_TIMEOUT = object()


def _approval_deadline(timeout) -> Optional[float]:
    """A positive wait bounds the answer even when a backend ignores cancellation."""
    if timeout is _REGISTRY_TIMEOUT or timeout is None or timeout <= 0:
        return None
    return time.monotonic() + timeout


def _accepts_timeout(backend) -> bool:
    """True if ``backend.request_approval_sync`` takes a ``timeout`` keyword."""
    import inspect
    try:
        params = inspect.signature(backend.request_approval_sync).parameters
    except (AttributeError, TypeError, ValueError):
        return False
    return "timeout" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _hash_each(arguments: Optional[Dict]) -> Dict[str, str]:
    """The identity hash of every single argument, to compare calls argument by argument."""
    from .utils import hash_tool_args
    return {name: hash_tool_args({name: value}) for name, value in (arguments or {}).items()}


async def _ask_with_timeout(backend: ApprovalProtocol, request: ApprovalRequest, timeout):
    """Bound the console worker too. Cancelling its future cannot stop a blocking read.

    A positive *timeout* is the configured one; the time left in the turn bounds every wait.
    """
    from .backends import _OFF_TERMINAL_WAIT_SECONDS, ConsoleBackend
    limit = tool_limit(timeout)
    if type(backend) is ConsoleBackend and limit is not None:
        # Without a configured timeout the console keeps its own, unless the turn ends sooner.
        wait = limit if timeout is not None else min(limit, _OFF_TERMINAL_WAIT_SECONDS)
        pending = asyncio.to_thread(backend.request_approval_sync, request, timeout=wait)
    else:
        pending = backend.request_approval(request)
    return await asyncio.wait_for(pending, timeout=limit)


# Arguments that change where or how a call runs, beside its command or path.
_CALL_CONTEXT_ARGS = frozenset({
    "cwd", "env", "shell", "dst", "dest", "destination", "spill_dir", "workspace", "allow_dangerous",
})


def _session_target(tool_name: str, arguments: Optional[Dict]) -> str:
    """What a "this session" answer covers: the reusable target, with where and how the call runs."""
    from .utils import approval_key, build_permission_target, fold_argument_names

    target = build_permission_target(tool_name, arguments)
    # An edited call comes as the approver wrote it, so its names may still end in ``=``.
    given = fold_argument_names({k: v for k, v in (arguments or {}).items() if v})
    rest = {k: v for k, v in given.items() if k in _CALL_CONTEXT_ARGS}
    return f"{approval_key(rest)} {target}" if rest and not target.startswith("tool:") else target


def _answered_all_uses(backend, decision, tool_name, agent_name) -> bool:
    """Return whether *decision* is an "always allow all uses" answer for a read tool.

    A backend with rules of its own saves that answer as the rule ``<tool>:*``.
    """
    from .utils import READ_CONTENT_TOOLS
    if tool_name not in READ_CONTENT_TOOLS:
        return False
    try:
        if (decision.metadata or {}).get("persistent") is not True:
            return False
        rules = backend.get_permission_manager().get_rules(agent_name)
        newest = max(rules, key=lambda rule: rule.created_at)
        return newest.pattern == f"{tool_name}:*" and newest.action.value == "allow"
    except (AttributeError, TypeError, ValueError):  # no rules of its own
        return False


def _scope_of(scope, ids) -> bool:
    """Whether *scope* belongs to an agent in *ids*.

    An answer given in a handoff belongs to two: ``(target, agent that was asked)``.
    """
    return any(one in ids for one in scope) if type(scope) is tuple else scope in ids


class ApprovalRegistry:
    """Per-agent approval configuration.

    Replaces the old global mutable sets/dicts while keeping the same
    semantics.  The singleton instance is obtained via
    :func:`get_approval_registry`.
    """

    # Upper bound on per-context approval-cache entries (see ``mark_approved``).
    _MAX_CONTEXT_APPROVALS = 1024

    def __init__(self) -> None:
        # Backends
        self._global_backend = None  # type: ignore[assignment]
        self._agent_backends: Dict[str, object] = {}

        # Tool requirements (mirrors old APPROVAL_REQUIRED_TOOLS / TOOL_RISK_LEVELS).
        # These hold process-wide defaults (e.g. DEFAULT_DANGEROUS_TOOLS and any
        # intentional global registration).
        self._required_tools: Set[str] = set()
        self._risk_levels: Dict[str, str] = {}

        # Per-agent tool requirements. A PermissionManager ``ask`` rule belongs
        # to a single agent, so it must not leak an approval gate onto unrelated
        # agents sharing the same process. Mirrors the agent-keyed pattern used
        # by ``_agent_backends`` / ``_agent_tool_auto_approve``.
        self._agent_required_tools: Dict[str, Set[str]] = {}
        self._agent_risk_levels: Dict[tuple[str, str], str] = {}

        # Guards the process-global scoped grant collections
        # (``_agent_tool_auto_approve`` and ``_session_scoped_targets``) so a
        # concurrent ``release_scope`` (Agent shutdown) cannot drop another
        # agent's grant that is being written at the same time. Only wraps these
        # small in-memory mutations, so it adds no hot-path cost.
        self._scope_lock = threading.Lock()
        # Scope ids whose release a GC finalizer could not apply because
        # ``_scope_lock`` was held (possibly by the very frame the collector
        # interrupted). Drained by the next ``release_scope``.
        self._pending_scope_releases: List[str] = []
        # Scope ids of agents that have been closed or collected. A finalizer
        # appends here (deque.append is atomic, so no lock); the next ordinary
        # ``mark_approved`` drains it and prunes those agents' keys from the
        # per-context cache it is already copying. Bounded: if a dead scope
        # falls off the end its keys are still bounded by the cache cap below.
        self._dead_scope_ids: collections.deque = collections.deque(maxlen=4096)
        self._dead_scopes: Dict[str, None] = {}

        # Per-agent, per-tool auto-approval (G-A fix)
        self._agent_tool_auto_approve: Dict[tuple[str, str], bool] = {}

        # In-memory "this session" scoped approvals: (agent_name, target) grants
        # that live only for the current process (never written to disk), keyed
        # by the reusable permission target so they cover matching calls for the
        # rest of the run. Cleared by ``clear_approved``.
        self._session_scoped_targets: Set[tuple[Optional[str], str]] = set()

        # Context variables (per-coroutine / per-thread)
        # Per-context approval cache: an insertion-ordered ``{cache_key: (scope,
        # {argument: hash})}`` mapping, replaced (never mutated) on every write.
        # ``None`` = empty.
        self._approved_context: contextvars.ContextVar[Optional[Dict[str, tuple]]] = contextvars.ContextVar(
            "approved_context", default=None
        )
        self._active_scope: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
            "active_approval_scope", default=None
        )
        # ``{tool: whether an ask rule still asks}``
        self._yaml_approved_tools: contextvars.ContextVar[Dict[str, bool]] = contextvars.ContextVar(
            "yaml_approved_tools", default={}
        )

        # Timeout for async approval calls
        self.timeout: float = 300.0

        # Initialise with dangerous-tool defaults
        for tool_name, risk in DEFAULT_DANGEROUS_TOOLS.items():
            self._required_tools.add(tool_name)
            self._risk_levels[tool_name] = risk

        # Register the internal runaway-safety gate at ``critical`` risk so a
        # detected doom-loop stops by default (backward compatible) while still
        # routing through the approval pipeline. Kept separate from the public
        # dangerous-tool set so it can never gate a real user tool.
        self._required_tools.add(DOOM_LOOP_TARGET)
        self._risk_levels[DOOM_LOOP_TARGET] = "critical"

    # ── Backend management ───────────────────────────────────────────────

    def set_backend(self, backend: object, agent_name: Optional[str] = None) -> None:
        """Set the approval backend globally or for a specific agent.

        Args:
            backend:    Any object satisfying :class:`ApprovalProtocol`.
            agent_name: If provided, apply only to this agent.
        """
        if agent_name:
            self._agent_backends[agent_name] = backend
        else:
            self._global_backend = backend

    def remove_backend(self, agent_name: Optional[str] = None) -> None:
        """Remove a previously set backend."""
        if agent_name:
            self._agent_backends.pop(agent_name, None)
        else:
            self._global_backend = None

    def _configured_backend(self, agent_name: Optional[str] = None) -> Optional[object]:
        """The backend set for *agent_name* or globally; ``None`` means console fallback."""
        if agent_name and agent_name in self._agent_backends:
            return self._agent_backends[agent_name]
        return self._global_backend

    def _reuses_answers(self, backend: Optional[object], agent_name: Optional[str]) -> bool:
        """Whether an earlier answer covers an identical call.

        A backend with ``reuse_answers = False`` is asked about every call.
        """
        if backend is None:
            backend = self._configured_backend(agent_name)
        return getattr(backend, "reuse_answers", True)

    def _unattended_denial(
        self, interactive: bool, agent_name: Optional[str], tool_name: str
    ) -> Optional[ApprovalDecision]:
        """Deny instead of a console prompt that nobody can answer.

        Only applies when the caller says no terminal is attached and no backend
        is configured; every standing grant has already been checked by then.
        """
        if interactive or self._configured_backend(agent_name) is not None:
            return None
        # YAML grants never cover a critical target, so only offer it otherwise.
        yaml_hint = "" if self.get_risk_level(tool_name, agent_name) == "critical" else ", approve it in YAML"
        logger.warning(
            "Approval for %s (agent %s) needs a person, but no approval backend is "
            "set and there is no terminal, so it is denied. To allow it, configure an "
            "approval backend%s, or set PRAISONAI_AUTO_APPROVE=true (which approves "
            "every gated tool).",
            tool_name, agent_name, yaml_hint,
        )
        return ApprovalDecision(approved=False, reason="No approval backend and no terminal")

    def get_backend(self, agent_name: Optional[str] = None) -> object:
        """Resolve the backend for *agent_name* (falls back to global, then console)."""
        backend = self._configured_backend(agent_name)
        if backend is not None:
            return backend
        # Lazy import to avoid circular / heavy import at module level
        from .backends import ConsoleBackend
        return ConsoleBackend()

    # ── Tool requirement management ──────────────────────────────────────

    def add_requirement(
        self,
        tool_name: str,
        risk_level: str = "high",
        agent_name: Optional[str] = None,
    ) -> None:
        """Mark *tool_name* as requiring approval.

        When *agent_name* is given the requirement is scoped to that agent only
        (used for per-agent ``PermissionManager`` ``ask`` rules), so it never
        forces approval onto other agents in the same process. Omitting
        *agent_name* keeps the historical process-wide behaviour used for
        genuinely dangerous tools registered at startup.
        """
        if agent_name:
            self._agent_required_tools.setdefault(agent_name, set()).add(tool_name)
            self._agent_risk_levels[(agent_name, tool_name)] = risk_level
        else:
            self._required_tools.add(tool_name)
            self._risk_levels[tool_name] = risk_level

    def remove_requirement(
        self, tool_name: str, agent_name: Optional[str] = None
    ) -> None:
        if agent_name:
            tools = self._agent_required_tools.get(agent_name)
            if tools is not None:
                tools.discard(tool_name)
            self._agent_risk_levels.pop((agent_name, tool_name), None)
        else:
            self._required_tools.discard(tool_name)
            self._risk_levels.pop(tool_name, None)

    def is_required(self, tool_name: str, agent_name: Optional[str] = None) -> bool:
        if agent_name and tool_name in self._agent_required_tools.get(agent_name, ()):
            return True
        return tool_name in self._required_tools

    def get_risk_level(
        self, tool_name: str, agent_name: Optional[str] = None
    ) -> Optional[str]:
        if agent_name:
            level = self._agent_risk_levels.get((agent_name, tool_name))
            if level is not None:
                return level
        return self._risk_levels.get(tool_name)

    def list_requirements(self) -> List[Dict[str, Optional[str]]]:
        """Public, stable view of every approval requirement.

        Returns one entry per (tool, agent) pair -- ``agent`` is ``None`` for a
        global requirement -- so callers (e.g. an HTTP ``/approvals`` surface)
        can enumerate requirements without reaching into private fields. Keeps
        the internal storage shape free to change without breaking consumers.
        """
        requirements: List[Dict[str, Optional[str]]] = []
        for tool_name in sorted(self._required_tools):
            requirements.append({
                "tool": tool_name,
                "agent": None,
                "risk_level": self.get_risk_level(tool_name),
            })
        for agent_name, tools in self._agent_required_tools.items():
            for tool_name in sorted(tools):
                requirements.append({
                    "tool": tool_name,
                    "agent": agent_name,
                    "risk_level": self.get_risk_level(tool_name, agent_name),
                })
        return requirements

    # ── Per-tool auto-approval (G-A fix) ─────────────────────────────────

    def auto_approve_tool(self, tool_name: str, agent_name: str) -> None:
        """Pre-approve a single tool for a specific agent."""
        if not agent_name:
            raise ValueError("Skill auto-approval requires a stable agent/session scope")
        with self._scope_lock:
            self._agent_tool_auto_approve[(agent_name, tool_name)] = True

    def is_auto_approved(self, tool_name: str, agent_name: str) -> bool:
        """Check if a tool is auto-approved for a specific agent."""
        if not agent_name:
            return False
        return self._agent_tool_auto_approve.get((agent_name, tool_name), False)

    def _skill_grant_covers(self, tool_name: str, agent_name: str) -> bool:
        """Whether a skill's ``allowed-tools`` grant may skip the prompt.

        A skill file can come from a cloned repository, so its grant never
        widens approval: it covers only tools registered at ``low`` risk, never
        a tool at medium risk or above, nor one with no registered risk (an
        external/MCP tool or an ``ask`` rule).
        """
        return (
            self.is_auto_approved(tool_name, agent_name)
            and self.get_risk_level(tool_name) == "low"
        )

    # ── Context helpers ──────────────────────────────────────────────────

    @staticmethod
    def _approval_cache_key(
        tool_name: str,
        arguments: Dict,
        agent_name: Optional[str] = None,
        scope_id: Optional[str] = None,
    ) -> str:
        # Scope the key to the requesting agent so one agent's approval never
        # silently pre-authorizes an identical call from a different, stricter
        # agent in the same context. Prefer the per-instance ``scope_id`` (e.g.
        # ``Agent._approval_scope_id``) when supplied: the display ``agent_name``
        # defaults to ``"Agent"`` for every unnamed agent, so keying the
        # context cache by name alone lets two same-named instances sharing an
        # execution context pre-authorize each other before the per-instance
        # session lookup runs. Falls back to ``agent_name`` for backward compat.
        # ``*`` is the sentinel for calls made outside any Agent (e.g. bare
        # module-level tool calls).
        from .utils import approval_key
        scope = scope_id or agent_name or '*'
        return f"{scope}:{tool_name}:{approval_key(arguments)}"

    def mark_approved(
        self,
        tool_name: str,
        arguments: Optional[Dict] = None,
        agent_name: Optional[str] = None,
        scope_id: Optional[str] = None,
    ) -> None:
        # Copy-on-write: ``contextvars.copy_context()`` copies the mapping, not
        # the cache object, so mutating it in place would leak an approval
        # granted in a child context (worker thread, task) into its parent and
        # siblings. The copy also prunes keys of agents that have since died
        # and keeps at most ``_MAX_CONTEXT_APPROVALS`` (oldest dropped first;
        # a dropped entry only means a human may be asked again).
        key = self._approval_cache_key(tool_name, arguments or {}, agent_name, scope_id)
        scope = scope_id or agent_name or '*'
        dead = self._drain_dead_scopes()
        current = self._approved_context.get(None) or {}
        if key in current and not dead:
            return
        if isinstance(current, dict):
            fresh = {k: v for k, v in current.items() if not _scope_of(v[0], dead)} if dead else dict(current)
        else:  # tolerate a plain set written by older code or tests
            # Keys are "{scope}:{tool}:{hash}" and scope ids themselves contain
            # a colon ("{name}:{uuid}"), so strip the last two fields.
            fresh = {k: (k.rsplit(":", 2)[0], None) for k in current}
        fresh.pop(key, None)
        fresh[key] = (scope, _hash_each(arguments))
        overflow = len(fresh) - self._MAX_CONTEXT_APPROVALS
        if overflow > 0:
            for old in list(fresh)[:overflow]:
                del fresh[old]
        self._approved_context.set(fresh)

    def adopt_approvals(self, context: contextvars.Context) -> None:
        """Keep the calls approved so far in *context*, a copy of the current one."""
        approved = context.get(self._approved_context)
        if approved:
            self._approved_context.set(approved)

    def _drain_dead_scopes(self) -> Dict[str, None]:
        """Move finalizer-reported dead scopes into the bounded lookup map.

        Called only from ordinary (non-finalizer) code. Returns the map so the
        caller can prune with an O(1) membership test per cached key.
        """
        if self._dead_scope_ids:
            with self._scope_lock:
                self._drain_dead_scopes_locked()
        return self._dead_scopes

    def _drain_dead_scopes_locked(self) -> Dict[str, None]:
        """:meth:`_drain_dead_scopes` for a caller that holds ``_scope_lock``, which is not reentrant."""
        while self._dead_scope_ids:
            self._dead_scopes[self._dead_scope_ids.popleft()] = None
        overflow = len(self._dead_scopes) - self._dead_scope_ids.maxlen
        if overflow > 0:
            for old in list(self._dead_scopes)[:overflow]:
                del self._dead_scopes[old]
        return self._dead_scopes

    def _handoff_released(self, scope, *, locked: bool = False) -> bool:
        """Whether *scope* is that of a handoff and one of its two agents was closed.

        Its answers count for the call that asked, not for later ones.
        """
        if type(scope) is not tuple:
            return False
        return _scope_of(scope, self._drain_dead_scopes_locked() if locked else self._drain_dead_scopes())

    @contextlib.contextmanager
    def active_scope(self, scope_id: Optional[str]):
        """Bind *scope_id* for the duration of a single approved tool call."""
        token = self._active_scope.set(scope_id)
        try:
            yield
        finally:
            self._active_scope.reset(token)

    def _leave_handoff(self) -> None:
        """In this context, only what the running agent itself was allowed counts from now on."""
        scope = self._active_scope.get(None)
        if type(scope) is tuple:
            self._active_scope.set(scope[0])

    def is_already_approved(
        self,
        tool_name: str,
        arguments: Optional[Dict] = None,
        agent_name: Optional[str] = None,
        scope_id: Optional[str] = None,
        defaults: Optional[Dict] = None,
    ) -> bool:
        """Return whether this exact call was approved in this context.

        *defaults* are those of the function about to run. With them, leaving an
        argument out and passing its default are the same call.
        """
        if scope_id is None and agent_name is None:
            scope_id = self._active_scope.get(None)
        # Honour an explicit mark_approved() from the agent approval path even
        # for critical tools (e.g. execute_command after AutoApproveBackend).
        key = self._approval_cache_key(tool_name, arguments or {}, agent_name, scope_id)
        approved = self._approved_context.get(None) or ()
        if key in approved:
            return True
        if not defaults or not isinstance(approved, dict):
            return False
        call = _hash_each(arguments)
        if "unhashable" in call.values():  # says nothing about the value
            return False
        implied = {item for item in _hash_each(defaults).items() if item[1] != "unhashable"}
        tool = key.rpartition(":")[0]
        return any(
            hashes is not None and k.rpartition(":")[0] == tool
            and hashes.items() - implied == call.items() - implied
            for k, (_, hashes) in approved.items()
        )

    def _is_session_scoped(
        self,
        agent_name: Optional[str],
        tool_name: str,
        arguments: Optional[Dict],
        scope_id: Optional[str] = None,
    ) -> bool:
        """Return True if a "this session" grant covers this call for the run.

        Checks the in-memory session store by the reusable permission target so
        a single ``session`` approval covers matching calls (e.g. the same
        ``bash:git status *`` prefix) without persisting anything to disk.

        ``scope_id`` is a per-Agent-instance key (e.g. ``Agent._approval_scope_id``).
        When provided it is used as the store key instead of the display name so
        two same-named agents (every unnamed ``Agent()`` defaults to ``"Agent"``)
        can't inherit each other's human-granted session approval. Falls back to
        ``agent_name`` for backward compatibility when no id is supplied.
        """
        if not self._session_scoped_targets:
            return False
        try:
            target = _session_target(tool_name, arguments)
        except Exception:  # noqa: BLE001 — never block on target derivation
            return False
        key = scope_id if scope_id is not None else agent_name
        return (key, target) in self._session_scoped_targets

    def allows_all_uses(self, tool_name: str, scope_key: Optional[str]) -> bool:
        """Return whether "always allow all uses" of a read tool was answered in this run."""
        return (scope_key, f"{tool_name}:*") in self._session_scoped_targets

    def _persist_scoped_decision(
        self,
        agent_name: Optional[str],
        tool_name: str,
        arguments: Optional[Dict],
        decision: ApprovalDecision,
        scope_id: Optional[str] = None,
        backend: Optional[object] = None,
    ) -> None:
        """Record a ``session``/``always`` decision for reuse this run (or beyond).

        * ``always`` decisions are routed into :class:`PermissionManager` (which
          writes to ``approvals.json``) so future runs short-circuit too.
        * ``session`` decisions are recorded **only** in the in-memory
          ``_session_scoped_targets`` store — never on disk — so they cover
          matching calls for the rest of *this* run and then vanish. Persisting
          them via ``PermissionManager`` would reload them next run and violate
          the "this session only" contract shown in the prompt.

        A missing ``agent_name`` is skipped for the durable ``always`` path: an
        approval stored without an agent boundary matches *any* later agent
        making the same target call, so a nameless grant is not persisted where
        it could cross agent boundaries (it still gets the in-memory fast-path).
        Nor is an answer given in a handoff: the store has no place for the agent
        whose approver gave it, and it does not count for another one.

        Any failure is swallowed — the in-memory fast-path still applies, so a
        persistence hiccup never blocks execution.
        """
        if self._handoff_released(scope_id):
            return  # answered after the agent was closed
        if decision.approved is True and _answered_all_uses(backend, decision, tool_name, agent_name):
            with self._scope_lock:
                if not self._handoff_released(scope_id, locked=True):  # closed since the check above
                    self._session_scoped_targets.add(
                        (scope_id if scope_id is not None else agent_name, f"{tool_name}:*"))

        scope = getattr(decision, "scope", "once")
        if scope not in ("session", "always"):
            return
        if decision.approved is not True:
            return
        # An answer that changes the call is about the call as changed.
        if removed_names(decision):
            return  # a removal counts for this call: the next one asks again
        arguments = approved_arguments(decision, arguments)

        # In-memory "this session" grants are keyed per Agent instance
        # (scope_id) when available, so a session approval granted on one worker
        # cannot silently unlock the same tool for a distinct same-named worker.
        session_key = scope_id if scope_id is not None else agent_name

        # An "always" grant is also kept here: this run's permission managers
        # have loaded their saved approvals already.
        try:
            target = _session_target(tool_name, arguments)
            with self._scope_lock:
                if not self._handoff_released(scope_id, locked=True):
                    self._session_scoped_targets.add((session_key, target))
        except Exception as e:  # noqa: BLE001 — best-effort, in-memory only
            logger.debug(
                "Could not record %s approval for tool '%s': %s", scope, tool_name, e,
                exc_info=True,
            )
        if scope == "session" or type(scope_id) is tuple:
            return

        # scope == "always" — persist to the durable store.
        if not agent_name:
            logger.debug(
                "Skipping persistent 'always' approval for tool '%s': no agent "
                "name (would match any agent). Kept in-memory for this run.",
                tool_name,
            )
            return
        try:
            from ..permissions import PermissionManager
            from .utils import build_permission_target

            target = build_permission_target(tool_name, arguments)
            if target.startswith(f"tool:{tool_name}:unhashable-"):
                return  # no later call can match it
            manager = PermissionManager(agent_name=agent_name)
            manager.approve(
                target,
                decision.approved,
                scope=scope,
                agent_name=agent_name,
                reusable_scope=True,
                pattern=getattr(decision, "scope_pattern", None),
            )
        except Exception as e:  # noqa: BLE001 — persistence is best-effort
            logger.warning(
                "Could not persist %s approval for tool '%s': %s", scope, tool_name, e
            )

    def clear_approved(self) -> None:
        self._approved_context.set(None)
        with self._scope_lock:
            self._session_scoped_targets.clear()

    def release_scope(self, scope_id: str, *, from_finalizer: bool = False) -> None:
        """Drop all grants recorded under a per-instance approval scope id.

        ``auto_approve_tool`` (skill ``allowed-tools`` pre-approval),
        ``_persist_scoped_decision`` ("this session" human approvals) and
        ``mark_approved`` (per-context approval cache) all write entries keyed by
        an Agent's globally-unique ``_approval_scope_id``. Those ids never repeat,
        so without eviction a long-running process that creates one Agent per
        request/session grows these dicts/sets without bound. Called from
        ``Agent.close()``/``aclose()``/``__del__`` to reclaim a dead agent's
        entries without touching any other agent's grants.

        ``from_finalizer=True`` must be used from a garbage-collection
        finalizer, which runs in whichever thread and context the collector
        fires in, possibly in the middle of a ContextVar update or while this
        thread already holds ``_scope_lock``. It therefore never writes the
        ContextVar (the "current" context there is not the agent's anyway) and
        never blocks on the lock: if the lock is busy the release is queued and
        applied by the next ``release_scope`` call.

        Mutates the shared collections **in place under ``_scope_lock``** (rather
        than rebuilding-and-replacing) so a concurrent writer's grant for a
        *different* scope can never be lost to a read-modify-write race, and
        iteration can't observe a half-swapped collection.
        """
        if not scope_id:
            return
        # Lets every context prune this agent's cache keys on its next write.
        self._dead_scope_ids.append(scope_id)
        if from_finalizer:
            if not self._scope_lock.acquire(blocking=False):
                self._pending_scope_releases.append(scope_id)
                return
        else:
            self._scope_lock.acquire()
        try:
            scopes = {scope_id}
            while self._pending_scope_releases:
                scopes.add(self._pending_scope_releases.pop())
            for key in [k for k in self._agent_tool_auto_approve if k[0] in scopes]:
                self._agent_tool_auto_approve.pop(key, None)
            for entry in [t for t in self._session_scoped_targets if _scope_of(t[0], scopes)]:
                self._session_scoped_targets.discard(entry)
        finally:
            self._scope_lock.release()

        # Evict this scope's per-context approval-cache keys. ``mark_approved``
        # stores ``"{scope_id}:{tool}:{hash}"`` entries in the ``_approved_context``
        # ContextVar; a long-lived context that creates/closes many short-lived
        # agents would otherwise retain one key per approved call forever. This
        # only touches the *current* context's set (ContextVars are per
        # coroutine/thread), which is the context the closing agent ran in.
        if from_finalizer:
            return
        try:
            approved = self._approved_context.get(None)
            if isinstance(approved, dict) and approved:
                remaining = {k: v for k, v in approved.items() if not _scope_of(v[0], (scope_id,))}
                if len(remaining) != len(approved):
                    self._approved_context.set(remaining)
            elif approved:  # a plain set written by older code or tests
                prefix = f"{scope_id}:"
                remaining = {k for k in approved if not k.startswith(prefix)}
                if len(remaining) != len(approved):
                    self._approved_context.set(remaining)
        except Exception:  # noqa: BLE001 — cache eviction is best-effort
            logger.debug(
                "Could not evict approval cache keys for scope %s",
                scope_id, exc_info=True,
            )

    def set_yaml_approved_tools(self, tools: List[str]) -> contextvars.Token:
        return self._yaml_approved_tools.set(dict.fromkeys(tools, False))

    def add_yaml_approved_tools(self, tools: List[str], unless_asked: bool = False) -> contextvars.Token:
        """Merge ``tools`` into the YAML-approved set without clobbering it.

        With *unless_asked*, for tools that an app approves by default, an ``ask`` rule
        about the call still asks.

        Unlike :meth:`set_yaml_approved_tools`, this preserves any tools already
        approved in the current context. Returns a token that can be passed to
        :meth:`reset_yaml_approved_tools` to restore the prior approval set.
        """
        current = self._yaml_approved_tools.get()
        added = {tool: unless_asked and current.get(tool, True) for tool in tools}
        return self._yaml_approved_tools.set({**current, **added})

    def reset_yaml_approved_tools(self, token: contextvars.Token) -> None:
        self._yaml_approved_tools.reset(token)

    def is_yaml_approved(self, tool_name: str, asked: bool = False) -> bool:
        """Whether *tool_name* is approved in this context; *asked* if a rule asks about this call."""
        unless_asked = self._yaml_approved_tools.get().get(tool_name)
        if unless_asked is None or (asked and unless_asked):
            return False
        if self.get_risk_level(tool_name) == "critical":
            return False
        return True

    # ── Env-var check ────────────────────────────────────────────────────

    @staticmethod
    def is_env_auto_approve() -> bool:
        return os.environ.get("PRAISONAI_AUTO_APPROVE", "").lower() in ("true", "1", "yes")

    # ── Approval entry points ────────────────────────────────────────────

    def approve_sync(
        self,
        agent_name: Optional[str],
        tool_name: str,
        arguments: Dict,
        force: bool = False,
        auto_approve_scope: Optional[str] = None,
        scope_id: Optional[str] = None,
        liveness: Optional[Callable[[], bool]] = None,
        risk_level: Optional[str] = None,
        interactive: bool = True,
        backend: Optional[ApprovalProtocol] = None,
        backend_timeout: object = _REGISTRY_TIMEOUT,
        sticky: bool = True,
    ) -> ApprovalDecision:
        """Synchronous approval — used by ``Agent._execute_tool_impl``.

        ``force`` gates this single call even when the tool is not otherwise
        registered as requiring approval (e.g. a per-agent ``PermissionManager``
        ``ask`` rule). It applies only to this call and never mutates shared
        registry state, so it cannot leak an approval gate onto other agents.

        ``auto_approve_scope`` is the unique per-instance key used *only* for
        the skill auto-approval check. It defaults to ``agent_name`` so callers
        that don't pass it keep the old behaviour; passing a per-instance id
        (e.g. ``Agent._approval_scope_id``) prevents skill grants from leaking
        across unrelated agents that share the same display name.

        ``scope_id`` is the same per-instance key applied to the in-memory
        "this session" grant store, so a human "[s] this session" approval on
        one agent can't silently unlock the tool for a distinct same-named
        agent. ``agent_name`` is still used for name-keyed lookups (per-agent
        backend, risk level, ``ask`` rules, durable ``always`` persistence).

        ``interactive=False`` tells the registry no terminal is attached: when
        no backend is configured, the call is denied after the standing grants
        are checked, instead of waiting on a console prompt.

        ``backend`` asks this backend instead of the registry's own (for
        example the agent's ``approval=`` backend). It applies to this call only.
        A positive ``backend_timeout`` expires the answer even if a synchronous
        backend ignores its timeout and keeps running. None removes the
        registry deadline. A console without a terminal still bounds its read.
        Omitting the timeout keeps backend or registry defaults.

        ``sticky=False`` neither uses nor records the per-context cache of
        approved calls, so a one-time answer covers this call only.
        """
        auto_scope = auto_approve_scope or agent_name
        # Fast-path: not required (checks both global and this agent's scope)
        if not force and not self.is_required(tool_name, agent_name):
            return ApprovalDecision(approved=True, reason="No approval required")

        sticky = sticky and self._reuses_answers(backend, agent_name)

        # Already approved in this context
        if sticky and self.is_already_approved(tool_name, arguments, agent_name, scope_id):
            return ApprovalDecision(approved=True, reason="Already approved in context")

        # "This session" scoped grant covers matching calls for the run
        if self._is_session_scoped(agent_name, tool_name, arguments, scope_id):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Approved (session)", approver="session")

        # Check per-tool auto-approval (G-A fix)
        if self._skill_grant_covers(tool_name, auto_scope):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (skill)", approver="skill")

        # Env auto-approve
        if self.is_env_auto_approve():
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (env)", approver="env")

        # YAML auto-approve
        if self.is_yaml_approved(tool_name, asked=force):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (yaml)", approver="yaml")

        unattended = (None if backend is not None
                      else self._unattended_denial(interactive, agent_name, tool_name))
        if unattended is not None:
            return unattended

        # Delegate to backend
        if backend is None:
            backend = self.get_backend(agent_name)
        request = ApprovalRequest(
            tool_name=tool_name,
            arguments=arguments,
            risk_level=self.get_risk_level(tool_name, agent_name) or risk_level or "medium",
            agent_name=agent_name,
            liveness=liveness,
        )

        # Replay: a person is actually being asked (the fast paths above are not).
        from ..trace.context_events import _approval_begin, _approval_end
        _trace = _approval_begin(request)
        try:
            sync = hasattr(backend, "request_approval_sync")
            wait = tool_limit(self.timeout if backend_timeout is _REGISTRY_TIMEOUT else backend_timeout)
            # Sync methods keep their own default. The bridge enforces the registry wait.
            deadline = _approval_deadline(backend_timeout if sync else wait)
            with _human_wait_scope():
                if sync:
                    if backend_timeout is not _REGISTRY_TIMEOUT and _accepts_timeout(backend):
                        decision = backend.request_approval_sync(request, timeout=wait)
                    else:
                        decision = backend.request_approval_sync(request)
                else:
                    # Use shared utility for consistent async-to-sync bridging
                    from .utils import run_coroutine_safely
                    decision = run_coroutine_safely(
                        backend.request_approval(request),
                        timeout=wait
                    )

            # Live-authority gate: a resolution that lands after the originating
            # turn was stopped/superseded is dropped fail-closed — the tool does not
            # run and no durable session/always grant is persisted.
            stale = self._reject_if_stale(request, deadline)
            if stale is not None:
                decision = stale
                return stale

            decision = self._validate_backend_decision(decision)
            if decision.approved is True and sticky and approved_arguments(decision, arguments) is arguments:
                self.mark_approved(tool_name, arguments, agent_name, scope_id)
            self._persist_scoped_decision(agent_name, tool_name, arguments, decision, scope_id, backend)
            return decision
        except BaseException as exc:
            _approval_end(_trace, error=exc)
            _trace = None
            raise
        finally:
            if _trace is not None:
                _approval_end(_trace, decision)

    async def approve_async(
        self,
        agent_name: Optional[str],
        tool_name: str,
        arguments: Dict,
        force: bool = False,
        auto_approve_scope: Optional[str] = None,
        scope_id: Optional[str] = None,
        liveness: Optional[Callable[[], bool]] = None,
        risk_level: Optional[str] = None,
        interactive: bool = True,
        backend: Optional[ApprovalProtocol] = None,
        backend_timeout: object = _REGISTRY_TIMEOUT,
    ) -> ApprovalDecision:
        """Asynchronous approval — used by async tool execution path.

        See :meth:`approve_sync` for the ``force``, ``auto_approve_scope`` and
        ``scope_id`` semantics (per-call gate, no shared-state mutation,
        per-instance session-grant keying), and for ``interactive``, ``backend`` and ``backend_timeout``.
        """
        auto_scope = auto_approve_scope or agent_name
        # Fast-path: not required (checks both global and this agent's scope)
        if not force and not self.is_required(tool_name, agent_name):
            return ApprovalDecision(approved=True, reason="No approval required")

        sticky = self._reuses_answers(backend, agent_name)
        if sticky and self.is_already_approved(tool_name, arguments, agent_name, scope_id):
            return ApprovalDecision(approved=True, reason="Already approved in context")

        # "This session" scoped grant covers matching calls for the run
        if self._is_session_scoped(agent_name, tool_name, arguments, scope_id):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Approved (session)", approver="session")

        # Check per-tool auto-approval (G-A fix)
        if self._skill_grant_covers(tool_name, auto_scope):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (skill)", approver="skill")

        if self.is_env_auto_approve():
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (env)", approver="env")

        if self.is_yaml_approved(tool_name, asked=force):
            self.mark_approved(tool_name, arguments, agent_name, scope_id)
            return ApprovalDecision(approved=True, reason="Auto-approved (yaml)", approver="yaml")

        unattended = (None if backend is not None
                      else self._unattended_denial(interactive, agent_name, tool_name))
        if unattended is not None:
            return unattended

        if backend is None:
            backend = self.get_backend(agent_name)
        request = ApprovalRequest(
            tool_name=tool_name,
            arguments=arguments,
            risk_level=self.get_risk_level(tool_name, agent_name) or risk_level or "medium",
            agent_name=agent_name,
            liveness=liveness,
        )

        # Replay: a person is actually being asked (the fast paths above are not).
        from ..trace.context_events import _approval_begin, _approval_end
        _trace = _approval_begin(request)
        try:
            wait = self.timeout if backend_timeout is _REGISTRY_TIMEOUT else backend_timeout
            deadline = _approval_deadline(wait)
            try:
                async with _human_wait_scope():
                    decision = await _ask_with_timeout(backend, request, wait)
            except asyncio.TimeoutError:
                decision = ApprovalDecision(approved=False, reason="Approval timed out")

            # Live-authority gate: a resolution that lands after the originating
            # turn was stopped/superseded is dropped fail-closed — the tool does not
            # run and no durable session/always grant is persisted.
            stale = self._reject_if_stale(request, deadline)
            if stale is not None:
                decision = stale
                return stale

            decision = self._validate_backend_decision(decision)
            if decision.approved is True and sticky and approved_arguments(decision, arguments) is arguments:
                self.mark_approved(tool_name, arguments, agent_name, scope_id)
            self._persist_scoped_decision(agent_name, tool_name, arguments, decision, scope_id, backend)
            return decision
        except BaseException as exc:
            _approval_end(_trace, error=exc)
            _trace = None
            raise
        finally:
            if _trace is not None:
                _approval_end(_trace, decision)

    @staticmethod
    def _validate_backend_decision(decision: ApprovalDecision) -> ApprovalDecision:
        # Keep compatible decision objects, including their backend metadata.
        if isinstance(getattr(decision, "approved", None), bool):
            return decision
        return ApprovalDecision(approved=False, reason="Invalid approval decision from backend")

    @staticmethod
    def _reject_if_stale(request: ApprovalRequest, deadline: Optional[float] = None) -> Optional[ApprovalDecision]:
        """Drop late answers before persisting grants, even if a backend ignored its timeout.

        A ``None`` liveness (the default) keeps today's behaviour by returning
        ``None`` (no rejection). A liveness probe that raises is treated as live
        (fail-open on the *probe*, not the decision) so a buggy predicate can
        never wedge the approval path. When the predicate returns falsy the
        originating turn was stopped or superseded while awaiting the human, so
        the decision is dropped and no grant is persisted.
        """
        if deadline is not None and time.monotonic() >= deadline:
            return ApprovalDecision(approved=False, reason="Approval timed out")
        live = getattr(request, "liveness", None)
        if live is None:
            return None
        try:
            if live():
                return None
        except Exception:  # noqa: BLE001 - a liveness probe must never crash
            return None
        return ApprovalDecision(
            approved=False,
            reason="Turn no longer live (stopped or superseded)",
        )
