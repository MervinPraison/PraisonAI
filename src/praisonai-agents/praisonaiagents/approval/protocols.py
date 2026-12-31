"""
Approval protocol definitions for PraisonAI Agents.

Defines the structural contract for approval backends via typing.Protocol.
Any class implementing ``request_approval`` satisfies the protocol without
explicit inheritance (structural subtyping).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, runtime_checkable


def _new_approval_id() -> str:
    """Generate a stable correlation id for an approval request."""
    return uuid.uuid4().hex


@dataclass
class ApprovalRequest:
    """Immutable request for tool-execution approval.

    Attributes:
        tool_name:   Name of the tool requesting approval.
        arguments:   Arguments the tool will be called with.
        risk_level:  Risk classification (critical / high / medium / low).
        agent_name:  Name of the agent that triggered the call (optional).
        session_id:  Session identifier for tracking (optional).
        context:     Arbitrary context dict for backend-specific data. For
                     file-mutating tools (``edit_file``, ``write_file``,
                     ``apply_patch`` …) the agent populates ``context["diff"]``
                     with a pre-apply unified diff so any frontend (CLI,
                     gateway, Python callback) can show the reviewer the
                     concrete change before approving. ``context["ask_rule"]``
                     is true when an ``ask`` rule of another agent caused the
                     request. Only the backend can honour that: it should ask a
                     person, not apply a mode or an allow rule of its own.
                     ``context["workspace"]`` is the folder in which a shell
                     command starts, where that is not the current one.
        approval_id: Stable correlation id that survives a process restart
                     and can be matched to an inbound channel callback.
                     Auto-generated when not supplied.
        authorized_reviewers: Optional set of reviewer identities allowed to
                     resolve this request. ``None`` (default) keeps today's
                     behaviour (any scope-holder may resolve). When populated a
                     backend may bind resolution to these reviewers so that in a
                     multi-operator deployment a request addressed to one
                     operator cannot be resolved by another.
        liveness:    Optional zero-arg predicate returning ``True`` while the
                     originating turn is still the current one. ``None``
                     (default) is a no-op — the request is treated as always
                     live, preserving today's behaviour. A backend may consult
                     this at the resolution/execution boundary to drop a
                     resolution that arrives after the turn was superseded or
                     stopped (fail-closed), so a stale approval never fires a
                     tool or delivers a reply for an abandoned turn.
    """

    tool_name: str
    arguments: Dict[str, Any]
    risk_level: str
    agent_name: Optional[str] = None
    session_id: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)
    approval_id: str = field(default_factory=_new_approval_id)
    authorized_reviewers: Optional[List[str]] = None
    liveness: Optional[Callable[[], bool]] = None


@dataclass
class ApprovalDecision:
    """Result of an approval request.

    Attributes:
        approved:      Whether execution is allowed.
        reason:        Human-readable reason for the decision.
        modified_args: Arguments to change, by name (empty = use originals).
                       An argument that is left out keeps the model's value and
                       is named in a warning; to drop it, use ``removed_args``.
        removed_args:  Names of arguments to remove, also of ones a tool takes
                       through ``**kwargs``. The tool then runs with its default.
                       A name may not be in ``modified_args`` too. Such an
                       approval is not kept for the session or for always.
        approver:      Who/what approved (user, system, webhook, …).
        metadata:      Backend-specific metadata (timestamps, IPs, …).
        scope:         How long the decision should be remembered:
                       ``"once"`` (default — this call only, backward
                       compatible), ``"session"`` (auto-approve matching calls
                       for the rest of this run) or ``"always"`` (persist an
                       allow-rule to disk so future runs don't re-ask). The
                       registry bridges ``session``/``always`` into the durable
                       :class:`PermissionManager` store; ``once`` keeps the
                       existing in-memory fast-path.
        scope_pattern: Optional reusable target/pattern to persist for
                       ``session``/``always`` scopes (e.g. ``"bash:git status *"``
                       or ``"edit:src/app.py"``). When ``None`` the registry
                       derives one from the tool call.
        feedback:      Optional free-text guidance supplied by the user when
                       denying a tool call ("deny with guidance"). When present
                       on a denial it is surfaced back to the model as a
                       course-correction for the next turn instead of a bare
                       "denied" result. ``None`` (default) keeps today's
                       terminal-deny semantics.
        escalate:      When ``True`` the decision is a *deferral*, not a final
                       verdict: an autonomous reviewer was uncertain and asks for
                       a human to decide instead of failing open or blindly
                       denying. ``approved`` is always ``False`` on an escalation
                       (fail-closed), so a consumer that ignores this flag keeps
                       today's safe deny-by-default behaviour; a human-in-the-loop
                       backend may instead route the request to a person.
                       ``False`` (default) preserves existing semantics.
    """

    approved: bool
    reason: str = ""
    modified_args: Dict[str, Any] = field(default_factory=dict)
    approver: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    scope: str = "once"
    scope_pattern: Optional[str] = None
    feedback: Optional[str] = None
    escalate: bool = False
    removed_args: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Enforce the fail-closed escalation invariant.

        An escalation is a *deferral to a human*, never an authorisation, so
        ``escalate=True`` always forces ``approved=False``. This guarantees a
        consumer that inspects only ``approved`` can never execute an escalated
        request, upholding the deny-by-default compatibility guarantee even if a
        backend constructs ``ApprovalDecision(approved=True, escalate=True)``.
        """
        from .utils import explicit_approval, match_name

        # Reviewer payloads sometimes arrive as strings. ``bool("false")`` is
        # True, so coerce before any gate inspects ``approved``.
        self.approved = explicit_approval(self.approved)
        if self.escalate:
            self.approved = False
        names = self.removed_args or ()
        self.removed_args = [names] if isinstance(names, str) else list(names)
        changed = {match_name(name) for name in self.modified_args or ()}
        both = [name for name in self.removed_args if match_name(name) in changed]
        if both:
            raise ValueError(f"Arguments both modified and removed: {both}")


@dataclass
class ApprovalConfig:
    """Configuration for agent-level approval behaviour.

    Follows PraisonAI's ``False/True/Config`` progressive-disclosure pattern:

    - ``approval=False`` — disabled (no approval checks).
    - ``approval=True``  — auto-approve all tools.
    - ``approval=SlackApproval()`` — custom backend, dangerous tools only.
    - ``approval=ApprovalConfig(...)`` — full control.

    Attributes:
        backend:    An :class:`ApprovalProtocol` backend (``SlackApproval``,
                    ``ConsoleBackend``, etc.).  ``None`` falls back to the
                    global :class:`ApprovalRegistry`.
        all_tools:  When ``True`` every tool call goes through approval.
                    When ``False`` (default) only tools in
                    ``DEFAULT_DANGEROUS_TOOLS`` are checked.
        timeout:    Seconds to wait for an approval response.
                    - *positive float* — wait up to that many seconds.
                    - ``None`` — wait **indefinitely** (no timeout).
                    - *unset / 0* — use the backend's own default timeout.
        permissions: Declarative permission rules mapping patterns to actions
                    (e.g., {"read:*": "allow", "bash:rm *": "deny"}).
                    Used for CI-safe, non-interactive permission policies.
        permission_mode: Optional Claude-Code-parity mode controlling the
                    overall permission behaviour (``PermissionMode`` enum or its
                    string value). ``bypass_permissions`` skips all checks,
                    ``plan`` denies write operations, ``dont_ask`` auto-denies
                    prompts. ``None``/``default`` uses the normal rule flow.
    """

    backend: Any = None
    all_tools: bool = False
    timeout: Optional[float] = 0
    permissions: Optional[Dict[str, Any]] = None
    permission_mode: Optional[Any] = None


@runtime_checkable
class ApprovalProtocol(Protocol):
    """Protocol for tool-execution approval backends.

    Implement ``request_approval`` to create custom approval channels:
    - Console prompts
    - Webhook / HTTP callbacks
    - Messaging platform replies (Slack, WhatsApp, Telegram)
    - External UI dashboards
    - Auto-approve policies

    Example::

        class MyBackend:
            async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
                # … your logic …
                return ApprovalDecision(approved=True)
    """

    async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
        """Request approval for a tool execution.

        Args:
            request: The approval request with tool info and context.

        Returns:
            ApprovalDecision indicating whether execution is approved.
        """
        ...

    # Backends MAY also implement an optional synchronous entry point:
    #
    #     def request_approval_sync(self, request, timeout=None) -> ApprovalDecision
    #
    # It is deliberately NOT declared on this runtime-checkable Protocol so an
    # async-only backend still satisfies ``isinstance(b, ApprovalProtocol)``.
    # When present, the per-call ``timeout`` (seconds; ``None`` = wait forever)
    # is passed explicitly by the caller so shared backend state is never
    # mutated — mutating a shared backend's timeout leaks between agents.
    # Legacy sync backends without the ``timeout`` parameter are still
    # supported; the caller falls back to a no-argument call on ``TypeError``.


@runtime_checkable
class ApprovalStoreProtocol(Protocol):
    """Protocol for durable persistence of pending approvals.

    A store lets pending approvals survive a process restart: requests are
    persisted with a stable ``approval_id``, outstanding ones are re-hydrated
    on startup, and decisions are recorded as a durable audit trail.

    Behaviour is unchanged when no store is configured — in-memory remains the
    zero-dependency default.  Heavy backends (e.g. SQLite) live in the wrapper
    package; this contract lives in core so any backend and any channel can
    interoperate.

    Example::

        class MyStore:
            async def persist(self, approval_id, request, *, expires_at):
                ...
            async def list_pending(self):
                return []
            async def resolve(self, approval_id, decision):
                ...
    """

    async def persist(
        self,
        approval_id: str,
        request: ApprovalRequest,
        *,
        expires_at: float,
    ) -> None:
        """Durably store a pending approval keyed by ``approval_id``."""
        ...

    async def list_pending(self) -> List[Tuple[str, ApprovalRequest]]:
        """Return outstanding (un-resolved, un-expired) pending approvals."""
        ...

    async def resolve(self, approval_id: str, decision: ApprovalDecision) -> None:
        """Record a final decision for ``approval_id`` as an audit trail.

        ``decision.metadata['terminal']`` may carry an explicit terminal state
        (``"approved"``, ``"denied"`` or ``"expired"``) so the timeout path can
        be recorded distinctly from a user denial.  When absent the state is
        derived from ``decision.approved``.
        """
        ...
