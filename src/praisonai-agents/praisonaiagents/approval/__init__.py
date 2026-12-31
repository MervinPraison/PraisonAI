"""
Extensible Approval Protocol for PraisonAI Agents.

This package provides a protocol-driven, per-agent approval system for
tool executions.  It is fully backward-compatible with the old
``approval.py`` module — all existing imports continue to work.

Quick start (no Agent class changes needed)::

    from praisonaiagents.approval import get_approval_registry, AutoApproveBackend

    # Global auto-approve for all agents
    get_approval_registry().set_backend(AutoApproveBackend())

    # Per-agent backend
    get_approval_registry().set_backend(AutoApproveBackend(), agent_name="bot")

Custom backend::

    from praisonaiagents.approval import ApprovalProtocol, ApprovalRequest, ApprovalDecision

    class WebhookBackend:
        async def request_approval(self, request: ApprovalRequest) -> ApprovalDecision:
            # POST to external service, wait for response
            return ApprovalDecision(approved=True)

    get_approval_registry().set_backend(WebhookBackend())
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import logging
from praisonaiagents._logging import get_logger
import os
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Dict, List, Literal, Optional, Set

# ── New protocol-driven exports ──────────────────────────────────────────────

from .protocols import ApprovalProtocol, ApprovalRequest, ApprovalConfig  # noqa: F401
from .protocols import ApprovalDecision, ApprovalStoreProtocol  # noqa: F401
from .backends import AutoApproveBackend, ConsoleBackend, CallbackBackend, AgentApproval  # noqa: F401
from .registry import ApprovalRegistry, DEFAULT_DANGEROUS_TOOLS, PERMISSION_PRESETS  # noqa: F401
from .utils import (
    approved_arguments, bare_argument_name, kept_arguments, match_name, removed_names, warn_left_out,
)

logger = get_logger(__name__)

# ── Singleton registry ───────────────────────────────────────────────────────

import threading

_registry: Optional[ApprovalRegistry] = None
_registry_lock = threading.Lock()

def get_approval_registry() -> ApprovalRegistry:
    """Return the global singleton :class:`ApprovalRegistry`."""
    global _registry
    with _registry_lock:
        if _registry is None:
            _registry = ApprovalRegistry()
        return _registry

# ── Backward-compatible API (delegates to registry) ─────────────────────────

# These globals are kept for code that imports them directly.
# NOTE: Accessing these will trigger lazy initialization of the registry
def __getattr__(name):
    """Module-level attribute access for lazy initialization."""
    if name == "APPROVAL_REQUIRED_TOOLS":
        return get_approval_registry()._required_tools
    elif name == "TOOL_RISK_LEVELS":
        return get_approval_registry()._risk_levels
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

# Legacy global callback holder — set_approval_callback wraps it into a backend
approval_callback: Optional[Callable] = None

def set_approval_callback(callback_fn: Optional[Callable]) -> None:
    """Set a custom approval callback (legacy API).

    The callback is wrapped into a :class:`CallbackBackend` and set as the
    global backend on the registry.
    """
    global approval_callback
    approval_callback = callback_fn
    reg = get_approval_registry()
    if callback_fn is not None:
        reg.set_backend(CallbackBackend(callback_fn))
    else:
        reg.remove_backend()

def get_approval_callback() -> Optional[Callable]:
    """Get the current approval callback function (legacy API)."""
    return approval_callback

def mark_approved(
    tool_name: str,
    arguments: Optional[Dict] = None,
    agent_name: Optional[str] = None,
    scope_id: Optional[str] = None,
) -> None:
    get_approval_registry().mark_approved(tool_name, arguments, agent_name, scope_id)

def is_already_approved(
    tool_name: str,
    arguments: Optional[Dict] = None,
    agent_name: Optional[str] = None,
    scope_id: Optional[str] = None,
    defaults: Optional[Dict] = None,
) -> bool:
    return get_approval_registry().is_already_approved(tool_name, arguments, agent_name, scope_id, defaults)

def is_yaml_approved(tool_name: str) -> bool:
    return get_approval_registry().is_yaml_approved(tool_name)

def is_env_auto_approve() -> bool:
    return ApprovalRegistry.is_env_auto_approve()

def set_yaml_approved_tools(tools: List[str]) -> contextvars.Token:
    return get_approval_registry().set_yaml_approved_tools(tools)

def add_yaml_approved_tools(tools: List[str], unless_asked: bool = False) -> contextvars.Token:
    return get_approval_registry().add_yaml_approved_tools(tools, unless_asked)

def reset_yaml_approved_tools(token: contextvars.Token) -> None:
    get_approval_registry().reset_yaml_approved_tools(token)

def clear_approval_context() -> None:
    get_approval_registry().clear_approved()

def configure_default_approvals() -> None:
    """Re-configure default dangerous tools (idempotent)."""
    reg = get_approval_registry()
    for tool_name, risk_level in DEFAULT_DANGEROUS_TOOLS.items():
        reg.add_requirement(tool_name, risk_level)

def add_approval_requirement(tool_name: str, risk_level: str = "high") -> None:
    reg = get_approval_registry()
    reg.add_requirement(tool_name, risk_level)
    reg._required_tools.add(tool_name)
    reg._risk_levels[tool_name] = risk_level

def remove_approval_requirement(tool_name: str) -> None:
    reg = get_approval_registry()
    reg.remove_requirement(tool_name)
    reg._required_tools.discard(tool_name)
    reg._risk_levels.pop(tool_name, None)

def is_approval_required(tool_name: str) -> bool:
    return get_approval_registry().is_required(tool_name)

def get_risk_level(tool_name: str) -> Optional[str]:
    return get_approval_registry().get_risk_level(tool_name)

# ── Legacy console callback (kept for direct callers) ───────────────────────

def console_approval_callback(function_name: str, arguments: Dict, risk_level: str) -> ApprovalDecision:
    """Default console-based approval callback (legacy API)."""
    backend = ConsoleBackend()
    request = ApprovalRequest(
        tool_name=function_name,
        arguments=arguments,
        risk_level=risk_level,
    )
    return backend.request_approval_sync(request)

# ── Legacy async request_approval ────────────────────────────────────────────

async def request_approval(function_name: str, arguments: Dict) -> ApprovalDecision:
    """Request approval for a tool execution (legacy async API)."""
    return await get_approval_registry().approve_async(None, function_name, arguments)

# ── require_approval decorator (unchanged semantics) ─────────────────────────

RiskLevel = Literal["critical", "high", "medium", "low"]


def _bind_call_args(func: Callable, args: tuple, kwargs: Dict) -> Dict:
    """Normalise a call's positional + keyword args into a single dict.

    The approval cache is keyed by the tool's arguments, so a directly-invoked
    ``@require_approval`` tool must reduce positional args to the same named
    form the cache uses — otherwise ``read_file("/a")`` and ``read_file("/b")``
    would share the empty-argument key and one approval would unlock the other.

    Falls back to a shallow merge of ``kwargs`` plus an ``__args__`` tuple when
    the signature cannot be bound (e.g. C-implemented callables), so distinct
    positional calls still produce distinct keys instead of collapsing.
    """
    try:
        sig = inspect.signature(func)
        bound = sig.bind_partial(*args, **kwargs)
        result = dict(bound.arguments)
        # Drop bound-method receiver (self/cls) only when it is the first
        # parameter, so normalized args match Agent._check_tool_approval_*
        # and do not leak the tool instance into approval hashes or prompts.
        first_param = next(iter(sig.parameters), None)
        if first_param in ("self", "cls"):
            result.pop(first_param, None)
        return result
    except (TypeError, ValueError):
        merged = dict(kwargs)
        if args:
            merged["__args__"] = args
        return merged


def _call_defaults(func: Callable) -> Dict:
    """The arguments *func* fills in when a call leaves them out."""
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return {}
    return {p.name: p.default for p in params if p.default is not p.empty}


def _call_with_names(func: Callable, values: Dict, given: int = 0, flat: bool = False) -> tuple:
    """``(args, kwargs)`` of a call of *func* with these values by name; the reverse of binding a call.

    The first *given* arguments go by position, and more only where the tool needs it. In a
    *flat* view each of the tool's ``**kwargs`` stands under its own name.
    """
    try:
        params = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return (), values
    named, options, rest = dict(values), {}, ()
    extra = given > sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)
    extra = extra or not any(p.kind is p.VAR_KEYWORD for p in params)
    for p in params:
        if p.kind is p.VAR_KEYWORD and not flat:
            options = named.pop(p.name, {})
        elif p.kind is p.VAR_POSITIONAL and (extra or not flat):  # else an option has that name
            rest = named.pop(p.name, ())
            rest = (rest,) if isinstance(rest, str) else tuple(rest)
    args = []
    for p in params:
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) or not (
                rest or p.kind is p.POSITIONAL_ONLY or len(args) < given):
            break
        if p.name not in named and p.default is p.empty:
            rest = ()  # the call fails for the missing argument
            break
        args.append(named.pop(p.name, p.default))
    return (*args, *rest), {**options, **named}


def _call_with_edits(func: Callable, args: tuple, kwargs: Dict, decision: ApprovalDecision, tool_name: str,
                     flat: bool = False) -> tuple:
    """``(args, kwargs)`` of the call with the approver's changes, also to arguments passed by position.

    The approver was shown the tool's ``**kwargs`` as one entry, or each under its own name when *flat*;
    the name of that entry means all of them, or when *flat* an option with that name.
    Names match the parameters as in the tool loop: ``Path`` and ``path=`` are ``path``.
    """
    edits, removed = decision.modified_args or {}, removed_names(decision)
    if not edits and not removed:
        return args, kwargs
    try:
        params = inspect.signature(func).parameters
        values = dict(inspect.signature(func).bind_partial(*args, **kwargs).arguments)
    except (TypeError, ValueError):  # no signature, or a call that fails anyway
        return args, approved_arguments(decision, kwargs, tool_name)
    rest = next((p.name for p in params.values() if p.kind is p.VAR_KEYWORD), None)
    options = values.pop(rest, {})
    own = [n for n, p in params.items() if n != rest and not (
        flat and rest and p.kind is p.VAR_POSITIONAL and n not in values)]  # there an option may have that name
    names = {match_name(name): name for name in own}
    edits = {name if name in params or name in options else names.get(match_name(name), name): v
             for k, v in edits.items() for name in ([k] if k in options else [bare_argument_name(k)])}
    shown = {k: v for k, v in values.items() if k not in ("self", "cls")}
    if rest and (match_name(rest) in removed and not (flat and rest in options)
                 or rest in edits and not flat):  # all at once
        warn_left_out(decision, {**shown, rest: options}, tool_name)
        options = edits.pop(rest, {})
    else:
        warn_left_out(decision, {**shown, **options}, tool_name)
    for name in own:
        if match_name(name) in removed:
            values.pop(name, None)
            if params[name].default is not params[name].empty:
                values[name] = params[name].default  # later arguments by position stay in place
        elif name in edits:
            values[name] = edits.pop(name)
    options = {**kept_arguments(options, edits, removed), **edits}
    return _call_with_names(func, {**values, rest: options} if rest else {**values, **options}, len(args))


def require_approval(risk_level: RiskLevel = "high"):
    """Decorator to mark a tool as requiring human approval."""
    def decorator(func):
        tool_name = getattr(func, '__name__', str(func))
        defaults = _call_defaults(func)
        reg = get_approval_registry()
        reg.add_requirement(tool_name, risk_level)
        reg._required_tools.add(tool_name)
        reg._risk_levels[tool_name] = risk_level

        @wraps(func)
        def wrapper(*args, **kwargs):
            # Bind positional args into a normalized dict so the approval key
            # reflects the *actual* call. Without this, positional-only calls
            # (e.g. read_file("/etc/passwd")) would all collapse to the same
            # empty-argument key, letting one approval unlock any later value.
            approval_args = _bind_call_args(func, args, kwargs)
            if is_already_approved(tool_name, approval_args, defaults=defaults):
                return func(*args, **kwargs)
            if is_yaml_approved(tool_name):
                mark_approved(tool_name, approval_args)
                return func(*args, **kwargs)
            if is_env_auto_approve():
                mark_approved(tool_name, approval_args)
                return func(*args, **kwargs)
            try:
                from ..utils.async_bridge import is_async_context, run_coroutine_from_any_context
                registry = get_approval_registry()
                if is_async_context():
                    # We're in an async context - cannot safely use console I/O
                    raise RuntimeError(
                        f"Tool '{tool_name}' requires approval but cannot use console I/O from async context. "
                        f"Configure a non-console approval backend or call from sync context."
                    )
                else:
                    # Safe to run async approval using registry
                    decision = run_coroutine_from_any_context(request_approval(tool_name, approval_args))
            except Exception as e:
                logger.warning(f"Approval request failed: {e}", exc_info=True)
                # Fail closed - do not fall back to console
                raise PermissionError(f"Approval request failed for {tool_name}: {e}") from e
            if decision.approved is not True:
                raise PermissionError(f"Execution of {tool_name} denied: {decision.reason}")
            args, kwargs = _call_with_edits(func, args, kwargs, decision, tool_name)
            if get_approval_registry()._reuses_answers(None, None):
                mark_approved(tool_name, _bind_call_args(func, args, kwargs))
            return func(*args, **kwargs)

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            approval_args = _bind_call_args(func, args, kwargs)
            if is_already_approved(tool_name, approval_args, defaults=defaults):
                return await func(*args, **kwargs)
            if is_yaml_approved(tool_name):
                mark_approved(tool_name, approval_args)
                return await func(*args, **kwargs)
            if is_env_auto_approve():
                mark_approved(tool_name, approval_args)
                return await func(*args, **kwargs)
            decision = await request_approval(tool_name, approval_args)
            if decision.approved is not True:
                raise PermissionError(f"Execution of {tool_name} denied: {decision.reason}")
            args, kwargs = _call_with_edits(func, args, kwargs, decision, tool_name)
            if get_approval_registry()._reuses_answers(None, None):
                mark_approved(tool_name, _bind_call_args(func, args, kwargs))
            return await func(*args, **kwargs)

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        else:
            return wrapper

    return decorator

# ── PermissionAllowlist (kept as-is) ─────────────────────────────────────────

@dataclass
class ToolPermission:
    """Permission entry for a tool."""
    tool_name: str
    allowed_paths: List[str] = field(default_factory=list)
    session_only: bool = False

class PermissionAllowlist:
    """Persistent permission allowlist for tools."""

    def __init__(self):
        self._tools: Dict[str, ToolPermission] = {}
        self._session_tools: Set[str] = set()

    def add_tool(self, tool_name: str, paths: Optional[List[str]] = None, session_only: bool = False) -> None:
        self._tools[tool_name] = ToolPermission(tool_name=tool_name, allowed_paths=paths or [], session_only=session_only)
        if session_only:
            self._session_tools.add(tool_name)

    def remove_tool(self, tool_name: str) -> bool:
        if tool_name in self._tools:
            del self._tools[tool_name]
            self._session_tools.discard(tool_name)
            return True
        return False

    def is_allowed(self, tool_name: str, path: Optional[str] = None) -> bool:
        if tool_name not in self._tools:
            return False
        permission = self._tools[tool_name]
        if not permission.allowed_paths:
            return True
        if path is None:  # the tool is limited to paths, and this call names none
            return False
        from ..tools.path_safety import is_within_root
        return any(is_within_root(path, allowed) for allowed in permission.allowed_paths)

    def is_empty(self) -> bool:
        return len(self._tools) == 0

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def clear_session_permissions(self) -> None:
        for tool_name in list(self._session_tools):
            if tool_name in self._tools:
                del self._tools[tool_name]
        self._session_tools.clear()

    def save(self, filepath: str) -> None:
        data = {
            "tools": {
                name: {"allowed_paths": perm.allowed_paths, "session_only": perm.session_only}
                for name, perm in self._tools.items()
                if not perm.session_only
            }
        }
        from ..utils.atomic_io import atomic_write_json
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        atomic_write_json(filepath, data, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "PermissionAllowlist":
        allowlist = cls()
        if not os.path.exists(filepath):
            return allowlist
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            # Fail closed: a corrupt allowlist grants nothing.
            from ..utils.atomic_io import quarantine_corrupt_file
            try:
                dest = quarantine_corrupt_file(filepath)
                logger.warning("Corrupt permission allowlist %s moved to %s; starting empty", filepath, dest)
            except OSError:
                logger.warning("Corrupt permission allowlist %s; ignoring it", filepath)
            return allowlist
        for tool_name, tool_data in data.get("tools", {}).items():
            allowlist.add_tool(tool_name, paths=tool_data.get("allowed_paths", []), session_only=tool_data.get("session_only", False))
        return allowlist

_permission_allowlist: Optional[PermissionAllowlist] = None

def get_permission_allowlist() -> PermissionAllowlist:
    global _permission_allowlist
    if _permission_allowlist is None:
        _permission_allowlist = PermissionAllowlist()
    return _permission_allowlist

def set_permission_allowlist(allowlist: PermissionAllowlist) -> None:
    global _permission_allowlist
    _permission_allowlist = allowlist
