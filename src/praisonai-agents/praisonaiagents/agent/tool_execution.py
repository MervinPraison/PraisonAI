"""
Tool execution mixin for the Agent class.

Contains all methods for tool resolution, execution, approval,
cost tracking, and hook integration. Extracted from agent.py
for maintainability.
"""

import sys
import os
import copy
import dataclasses
import functools
import typing
import time
import json
import re
from praisonaiagents._logging import get_logger
import asyncio
import inspect
import contextlib
import contextvars
import concurrent.futures
import threading
import weakref
import random
from uuid import uuid4
from typing import List, Optional, Any, Dict, Union, TYPE_CHECKING
from ..errors import PraisonAIError, ToolExecutionError
from ..config.feature_configs import DEFAULT_TOOL_OUTPUT_LIMIT
from ..utils.turn_limit import run_deadline, time_left, tool_limit
from .message_steering import without_events
from ..llm._helpers import tool_parse_error_message  # noqa: F401 - re-exported for chat_mixin

logger = get_logger(__name__)


_PLUGIN_MANAGER_MODULE = "praisonaiagents.plugins.manager"
_BASE_TOOL_CLS = None
_AGENT_CLS = None
_MANGLED_STREAM_EMITTER_KEYS_CACHE: "weakref.WeakKeyDictionary[type, tuple[str, ...]]" = (
    weakref.WeakKeyDictionary()
)
_MANGLED_STREAM_EMITTER_KEYS_LOCK = threading.Lock()


def _mangled_stream_emitter_keys(cls: type) -> tuple:
    """Return cached private-mangled ``__stream_emitter`` attribute names for ``cls``."""
    with _MANGLED_STREAM_EMITTER_KEYS_LOCK:
        try:
            keys = _MANGLED_STREAM_EMITTER_KEYS_CACHE.get(cls)
        except TypeError:
            logger.debug("Cannot look up mangled stream emitter keys for %r", cls)
            keys = None
    if keys is not None:
        return keys
    keys = tuple(
        dict.fromkeys(
            f"_{stripped}__stream_emitter" if stripped else "__stream_emitter"
            for c in cls.__mro__
            if c is not object
            and (
                c.__name__ == "Agent"
                or not (c.__module__ or "").startswith("praisonaiagents.agent.")
            )
            for stripped in (c.__name__.lstrip("_"),)
        )
    )
    with _MANGLED_STREAM_EMITTER_KEYS_LOCK:
        try:
            _MANGLED_STREAM_EMITTER_KEYS_CACHE[cls] = keys
        except TypeError:
            logger.debug("Cannot cache mangled stream emitter keys for %r", cls)
    return keys


def _get_base_tool_cls():
    """Return ``BaseTool`` lazily so importing ``tool_execution`` stays lightweight."""
    global _BASE_TOOL_CLS
    if _BASE_TOOL_CLS is None:
        from ..tools.base import BaseTool
        _BASE_TOOL_CLS = BaseTool
    return _BASE_TOOL_CLS


def _has_registered_plugins() -> bool:
    """Return whether any plugin is registered, without importing the manager.

    Every registered plugin lives on a ``PluginManager``, so if the manager
    module has never been imported no plugin can exist. This keeps the
    zero-plugin Agent init path from parsing ``plugins/manager.py`` and
    ``plugins/plugin.py``. Once loaded, the module's own check is used.
    """
    manager_module = sys.modules.get(_PLUGIN_MANAGER_MODULE)
    if manager_module is None:
        return False
    return manager_module.has_registered_plugins()


def _class_tool_method(tool):
    """Return the execution entry point for a registered tool class."""
    if inspect.isclass(tool):
        for name in ("_run", "run"):
            if hasattr(tool, name):
                return name
    return None


def _class_tool_arguments(method, arguments):
    parameters = inspect.signature(method).parameters
    accepts_extra_keywords = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )
    return {
        key: value
        for key, value in arguments.items()
        if key != "self" and (accepts_extra_keywords or key in parameters)
    }


def _with_tool_idempotency_key(target, arguments, state):
    """Use the journal key, or fill a tool's explicit retry key parameter."""
    try:
        from .durable import _accepts_idempotency_key, get_durable_idempotency_key
    except ImportError:
        return arguments

    durable_key = get_durable_idempotency_key()
    key = durable_key or (state.metadata.get("idempotency_key") if state is not None else None)
    if not key or (not durable_key and arguments.get("idempotency_key") not in (None, "")):
        return arguments
    if not _accepts_idempotency_key(target, allow_kwargs=bool(durable_key)):
        return arguments
    return {**arguments, "idempotency_key": key}


def _retry_key_for(function_name, arguments):
    """One key for all tries of a tool call. A retried task gives the call its earlier key."""
    new_key = lambda: uuid4().hex  # noqa: E731
    try:
        from .durable import get_durable_idempotency_key, repeat_key
    except ImportError:
        return new_key()
    # A durable run chose the key before it called the tool.
    return get_durable_idempotency_key() or repeat_key(function_name, arguments, new_key)


def _loaded_mcp_class():
    """The ``MCP`` class if its module is already imported, else ``None`` (X-16).

    No tool can be an ``MCP`` instance unless ``praisonaiagents.mcp.mcp`` was
    imported, so an ``isinstance`` check needs no import; importing it pulls in
    the ``mcp`` package (about 0.4 s) on runs that use no MCP tool at all.
    """
    return getattr(sys.modules.get("praisonaiagents.mcp.mcp"), "MCP", None)

# Upper bound on how many timed-out (still-blocked) tool executors a single
# agent may retire before it stops recycling and falls back to reusing the
# existing bounded pool. This keeps the "fresh worker after a timeout"
# throughput win while capping leaked threads from pathological repeated
# timeouts so they cannot exhaust process resources.
_MAX_ORPHANED_TOOL_EXECUTORS = 4

# Effective cancel token of the turn running in *this* context, as
# ``(agent, token, counters)``. ``self._active_turn_token`` is a single slot overwritten by
# whichever concurrent turn started last; this ContextVar (copied into tool
# executor threads and asyncio tasks) lets each turn's tools/approvals see their
# own token. Set/reset by ``chat``/``achat``.
_active_turn_cancel: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_active_turn_cancel", default=None
)

# Per-turn tool allow-set as ``(agent, frozenset_of_names, tools, shared_by, outer_scope)``. Set by
# ``chat``/``achat`` only when the caller passed ``tools=[...]`` (e.g. a handoff
# ``intersect`` policy) so the subset is enforced at dispatch, not only in the
# schema sent to the model.
_turn_tool_scope: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_turn_tool_scope", default=None
)

# ``(agent, policy)`` of the turn in this context: the tool policy of its gateway route, or of the
# scheduled job it runs. The agent is ``None`` on a thread that only keeps the limits of the turn.
route_tool_policy: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_route_tool_policy", default=None
)


def _policy_tool_names(tools) -> set:
    """Names that ``ToolPolicy`` uses for *tools*, with an MCP server's tools one by one."""
    from ..gateway.protocols import ToolPolicy
    server = _loaded_mcp_class() or ()
    each = [t for tool in tools for t in (tool if isinstance(tool, server) else [tool])]
    return {t.__name__ if isinstance(getattr(t, "__original_name__", None), str) else ToolPolicy._tool_name(t)
            for t in each}


def turn_tool_limits() -> Optional[Dict[str, Any]]:
    """Limits that this turn puts on its agent's tools, as ``ScheduleJob.tool_policy``, else ``None``."""
    agent, policy = route_tool_policy.get() or (None, None)
    if policy is not None:
        from ..gateway.protocols import ToolPolicy
        if type(policy) is ToolPolicy and policy.is_noop:  # a subclass may have rules of its own
            policy = None
    allow, tools = getattr(policy, "allow_tools", None), getattr(agent, "tools", None)
    if policy is not None and tools is not None:
        # By name, because the job may run on another agent.
        tools = list(tools) if isinstance(tools, (list, tuple, set, frozenset)) else [tools]
        allow = _policy_tool_names(policy.filter_tools(tools))
    scope = _turn_tool_scope.get()
    while scope is not None:  # the turn, then the turns that started it
        given = scope[1] | set(getattr(scope[0], "_framework_tool_names", ()))
        own = getattr(scope[0], "tools", None)
        hosted = [t for t in own if isinstance(t, dict)] if isinstance(own, (list, tuple)) else []
        if (any(name not in given for name, _t in scope[0]._iter_active_named_tools())
                or (hosted and not _policy_tool_names(hosted) <= given)):
            allow = scope[1] if allow is None else scope[1] & set(allow)
        scope = scope[4]
    if allow is None and policy is None:
        return None
    return {
        "allow_tools": None if allow is None else sorted(allow),
        "deny_tools": sorted(getattr(policy, "deny_tools", ())),
        "deny_substrings": list(getattr(policy, "deny_substrings", ())),
    }


def keep_tool_limits(func):
    """Wrap *func* so that a job it makes on another thread has the limits of this turn."""
    limits = turn_tool_limits()
    if limits is None:
        return func
    from ..gateway.protocols import ToolPolicy
    policy = ToolPolicy(**limits)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        token = route_tool_policy.set((None, policy))
        try:
            return func(*args, **kwargs)
        finally:
            route_tool_policy.reset(token)
    return wrapper


def _tools_shared_with(agent) -> tuple:
    """The agents that shared the tools of *agent*'s current turn in a handoff.

    None while an MCP server's own name for a tool is judged: each agent does that by its own rules.
    """
    if _server_name_rules.get() is not None:
        return ()
    scope = _turn_tool_scope.get()
    return scope[3] if scope is not None and scope[0] is agent and len(scope) > 3 else ()


# ``(agent, tools_override)`` of the async call whose paths are being checked.
_checked_tools: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_checked_tools", default=None
)


# ``(agent, manager)`` while the rules are asked about an MCP server's own name for a tool.
_server_name_rules: "contextvars.ContextVar[Optional[tuple]]" = contextvars.ContextVar(
    "praisonai_server_name_rules", default=None
)


@contextlib.contextmanager
def _checking_tools(agent, tools):
    """Look up the tool of a path check in *tools* (``None``: the agent's own) in the block."""
    token = _checked_tools.set((agent, tools))
    try:
        yield
    finally:
        _checked_tools.reset(token)


def _server_names(agent, function_name, remote=False) -> tuple:
    """The MCP server's own name of the tool offered as *function_name* with a prefix, if any.

    Rules and approvals go by the offered name; what restricts the own name
    restricts the tool too. *remote* leaves out the tools of stdio servers.
    """
    if _loaded_mcp_class() is None or _server_name_rules.get() is not None or not hasattr(agent, "tools"):
        return ()
    owner, tools = _checked_tools.get() or (None, None)
    if owner is not agent or tools is None:
        tools = (tool for _, tool in agent._iter_active_named_tools())
    elif not isinstance(tools, (list, tuple)):
        tools = (tools,)
    for tool in tools:
        own = getattr(tool, "__original_name__", None)
        if isinstance(own, str) and own != function_name and getattr(tool, "__name__", None) == function_name \
                and (not remote or getattr(tool, "name", None) == own):
            return (own,)
    return ()


def _suffix_may_be_cut(function_name) -> bool:
    """Whether *function_name* may not end with the own name of the tool it stands for.

    A number can follow the own name, and the length limit of a tool name can cut it.
    """
    return len(function_name) >= 64 or function_name.rpartition("_")[2].isdigit()


def _goes_by_another_name(tool, name) -> bool:
    """Whether *name* is only the MCP server's own name of *tool*, which is offered with a prefix."""
    return getattr(tool, "__original_name__", None) == name != getattr(tool, "__name__", name)


def _offered_first(tools, name):
    """*tools*, with the ones offered to the model as *name* in front.

    A call also finds a tool by its ``__name__``. ``tool(search, name="search_a")`` must not
    take the calls of another tool that is offered as ``search``.
    """
    if isinstance(tools, (list, tuple)) and len(tools) <= 1:
        return tools
    return sorted(tools, key=lambda tool: ToolExecutionMixin._get_tool_display_name(tool) != name)


def _permission_rules(agent):
    """The agent's ``PermissionManager``, or the view of it in :func:`_server_name_check`."""
    view = _server_name_rules.get()
    return view[1] if view and view[0] is agent else getattr(agent, "_permission_manager", None)


def _server_name_check(agent, function_name, check):
    """The result of ``check(<own name>)`` for an MCP tool offered with a prefix, else ``None``.

    The check sees the rules that do not cover *function_name* itself.
    """
    manager = _permission_rules(agent)
    for own in _server_names(agent, function_name) if manager is not None else ():
        view = getattr(manager, "rules_on_own_name", None)
        token = _server_name_rules.set(
            (agent, view(function_name, getattr(agent, "name", None)) if view else manager))
        try:
            return check(own)
        finally:
            _server_name_rules.reset(token)
    return None


def _server_name_risk(agent, tool_name):
    """Risk of an MCP tool that needs approval under its server's own name, else ``None``."""
    from ..approval import get_approval_registry
    from ..approval.registry import DEFAULT_DANGEROUS_TOOLS
    registry, name = get_approval_registry(), getattr(agent, "name", None)
    parts = tool_name.split("_")  # ``srv_pay``: most calls end here, without a look at every tool
    if not _suffix_may_be_cut(tool_name) and not any(
            registry.is_required("_".join(parts[i:]), name) for i in range(1, len(parts))):
        return None
    for own in _server_names(agent, tool_name):
        # The built-in names count for remote servers only, as they always did.
        if registry.is_required(own, name) and (
                own not in DEFAULT_DANGEROUS_TOOLS or _server_names(agent, tool_name, remote=True)):
            return registry.get_risk_level(own, name) or "medium"
    return None


def _reported_by_tool(agent, function_name, attribute):
    """Return *attribute* of the tool that a call of *agent* runs, or ``None``.

    A tool with a workspace of its own says there which folder it works in.
    """
    owner, tools = _checked_tools.get() or (None, None)
    if tools is None or owner is not agent:
        find = getattr(agent, "_dispatch_tools", None)
        tools = find() if find else ()
    for tool in _offered_first(tools if isinstance(tools, (list, tuple)) else [tools], function_name):
        if function_name in (getattr(tool, "name", None), getattr(tool, "__name__", None)):
            return getattr(tool, attribute, None)
    return None


def _command_workspace(agent, function_name):
    """The folder in which the tool that a call runs starts its commands, ``None`` for the current one."""
    folder = _reported_by_tool(agent, function_name, "command_folder")
    return folder() if callable(folder) else None


def _resolve_command_run(agent, function_name, arguments):
    """Resolve effective ``env``, expanded ``also`` targets, and ``cwd`` for ``execute_command``."""
    from ..approval.utils import fold_argument_names
    from ..permissions.command_parser import expand_nested_home
    from ..tools import shell_tools

    run = {}
    elsewhere = None
    call = fold_argument_names(arguments)
    env = _coerce_value(call.get("env"), typing.Dict[str, str])
    env = run["env"] = {
        k: v for k, v in (env.items() if isinstance(env, dict) else ())
        if isinstance(k, str) and isinstance(v, str)
    }
    command, cwd = call.get("command"), call.get("cwd")
    if isinstance(command, str):
        command = shell_tools._strip_command_quotes(command)
        # A list such as PATH must not read as one path here.
        values = {
            k: v.replace("/", "") if shell_tools._is_path_list(v) else v
            for k, v in env.items()
        }
        command = shell_tools._expandvars(command, values).strip()
        run["also"] = [f"bash:{command}"]
        if "~" in command and env.get("HOME"):
            run["also"].append(f"bash:{expand_nested_home(command, env['HOME'])}")
    folder = _reported_by_tool(agent, function_name, "command_folder")
    if callable(folder):  # it starts there, not in the current directory
        cwd = folder(cwd, env)
    if cwd and isinstance(cwd, str):
        process_env = shell_tools._build_subprocess_env(env)
        given = shell_tools._expandvars(os.path.expanduser(cwd), process_env)
        if os.path.isabs(given) and not os.path.isdir(given):
            # Not here, but the command may run where it is, such as in a compute.
            elsewhere = os.path.normpath(given)
        cwd = shell_tools._resolve_cwd(cwd, process_env)
        # Follow symlinks before ``..``, as the OS does.
        run["cwd"] = os.path.realpath(cwd)
    return run, elsewhere


# Exceptions a tool body raises about its *input* (bad value, missing key or
# path). They are terminal for the same arguments and say nothing about the
# tool's health, so they are never retried and never count toward the per-tool
# circuit breaker. Timeouts, connection errors and other OSErrors still do.
_CALLER_ERROR_TYPES = (
    ValueError, TypeError, AttributeError, LookupError,
    FileNotFoundError, FileExistsError, IsADirectoryError, NotADirectoryError, PermissionError,
)


# The body runs so far of the call that the outer retry loop is making, as ``[count]``.
_body_runs: "contextvars.ContextVar" = contextvars.ContextVar("praison_tool_body_runs", default=None)


def abandoned_stop():
    """A stop for the thread of one tool call, to be set when nobody waits for that call any more.

    A thread cannot be ended. Bound with ``_stop_scope`` while the thread's context is copied,
    the stop reaches the turns that the tool runs there (``chat()`` of another agent, a handoff).
    """
    stop = threading.Event()
    stop.ends_with_scope = True  # background work that the tool started goes on: leave_turn()
    return stop


def leave_turn():
    """For work that outlives the turn that started it: drop its limit and stops, keep its agent."""
    from .chat_mixin import _run_loop_window, _run_stops, _turn_counters
    from .handoff import _handoff_sources_var
    run_deadline.set(None)
    _handoff_sources_var.set(())  # it outlives the handoff too: those agents no longer answer for it
    from ..approval import get_approval_registry
    get_approval_registry()._leave_handoff()
    _turn_counters.set(())  # its turns are not a result of whoever started it
    _run_loop_window.set(None)  # nor iterations of the autonomous run that started it
    # A team or parallel step sets its stop when it returns. The runner's own stop stays.
    _run_stops.set(tuple(s for s in _run_stops.get() if not getattr(s, "ends_with_scope", False)))
    turn = _active_turn_cancel.get()
    if turn:
        _active_turn_cancel.set((turn[0], None))


def _stopped_inside(exc):
    """Whether ``exc`` ended an agent's turn midway, so that its tools may have run already."""
    return isinstance(exc, InterruptedError) or getattr(exc, "target_started", False) is True


def _raised_retry_verdict(exc):
    """``_praison_retryable`` value for a tool body that raised (D-03).

    True: a timeout or connection failure, the only raised errors re-run
    (class names across the MRO also cover requests/httpx/aiohttp).
    False: a caller error, neutral for the circuit breaker.
    None: any other failure; counts toward the breaker, runs once and is
    reported to the model.
    A ``ToolExecutionError`` whose author gave ``is_retryable`` is taken at its word.
    """
    if _stopped_inside(exc):
        return None
    if isinstance(exc, ToolExecutionError) and not exc._from_agent:
        if not exc.is_retryable:
            return False
        if exc._asked_for_retry:
            return True
    if isinstance(exc, (TimeoutError, ConnectionError)) or any(
            "Timeout" in c.__name__ or "Connection" in c.__name__
            for c in type(exc).__mro__):
        return True
    return False if isinstance(exc, _CALLER_ERROR_TYPES) else None


# The kinds of failure that a RetryPolicy names in ``retry_on``: only it decides on them.
_RETRY_ON_KINDS = frozenset({"timeout", "rate_limit", "connection_error"})


class _FinalToolError(dict):
    """An error that is never retried, whatever its text says: the tool is unavailable, or its author said so."""


class _TransientToolError(dict):
    """The error of a timeout or a connection failure, which keeps its ``kind`` when its text does not say it."""

    def __init__(self, error, kind):
        super().__init__(error)
        self.kind = kind


class _AskedRetryError(dict):
    """The error of a ``ToolExecutionError`` whose author asked for a retry: it gets
    one whatever ``retry_on`` names."""


def _raised_error(exc):
    """The error dict for a tool body that raised ``exc``, named by its type if it has no message."""
    message = str(exc)
    if not message.strip():
        message = type(exc).__name__
    elif isinstance(exc, KeyError):  # str() is only the quoted key
        message = f"KeyError: {message}"
    error = {"error": message, "_praison_retryable": _raised_retry_verdict(exc)}
    if _stopped_inside(exc):
        error["interrupted"] = True
    if getattr(exc, "policy_denied", False) is True:  # final, although its text says "network"
        error["policy_denied"] = True
    if isinstance(exc, ToolExecutionError) and error["_praison_retryable"] is False:
        return _FinalToolError(error)
    if isinstance(exc, ToolExecutionError) and not exc._from_agent and exc._asked_for_retry and exc.is_retryable:
        return _AskedRetryError(error)
    if error["_praison_retryable"] is True:
        names = [c.__name__ for c in type(exc).__mro__]
        if isinstance(exc, TimeoutError) or any("Timeout" in name for name in names):
            return _TransientToolError(error, "timeout")
        if isinstance(exc, ConnectionError) or any("Connection" in name for name in names):
            return _TransientToolError(error, "connection_error")
    return error


# Worker count for the per-agent tool ThreadPoolExecutor. Used both when the
# pool is created and to decide (with the per-executor in-flight counter)
# whether a fresh call would have to queue behind hung workers. Matches the
# default ParallelToolCallExecutor width so a parallel batch never queues.
_TOOL_POOL_MAX_WORKERS = 5

# Upper bound on overflow ("spill") threads a single agent may run at once for
# timed async tool calls that find every pool worker busy. A hung spill thread
# cannot be reclaimed, so without this cap leaked threads would grow with
# concurrency instead of staying bounded (#5356).
_MAX_SPILL_TOOL_THREADS = 8

# Threads one event loop may use for sync tools called from async agents. Tools
# mostly wait on I/O, so this is well above asyncio's default executor
# (cpu + 4, at most 32); threads start on demand and are reused.
_LOOP_TOOL_POOL_MAX_WORKERS = 64

_loop_tool_pools: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_loop_tool_pools_lock = threading.Lock()


# How many tool middleware chains the current task runs inside of.
_hook_depth: "contextvars.ContextVar[int]" = contextvars.ContextVar("_hook_depth", default=0)

_ASKED_BACKEND = object()  # with the tool name, the key of the backend that is asked
_ANSWER_SCOPE = object()  # with the tool name, the key of the scope its answers are kept under
# Arguments an approver chose for the running tool call, by tool name. Approval runs on
# each attempt, so a retry starts from these. A dict, as attempts may run in worker threads.
_approved_call: "contextvars.ContextVar[Optional[dict]]" = contextvars.ContextVar("_approved_call", default=None)


@contextlib.contextmanager
def approver_edits_scope():
    """Keep the approver's edits for the later attempts of one tool call."""
    token = _approved_call.set({})
    try:
        yield
    finally:
        _approved_call.reset(token)


def _answer_scope(agent, function_name):
    """The scope that the approval of the running tool call was recorded under."""
    scope = (_approved_call.get() or {}).get((_ANSWER_SCOPE, function_name))
    return scope or getattr(agent, "_approval_scope_id", None) or getattr(agent, "name", None)


def _attempt_arguments(function_name, arguments):
    """Arguments of this attempt: the approver's, when an earlier attempt was approved with edits."""
    approved = (_approved_call.get() or {}).get(function_name)
    return arguments if approved is None else _own_copy(approved)


def _own_copy(value, seen=None):
    """*value* with its own dicts, lists, tuples and sets at every depth; other objects are shared."""
    seen = {} if seen is None else seen  # copies by id, as a value may contain itself
    if id(value) in seen:
        return seen[id(value)]
    if type(value) is tuple:
        own = seen[id(value)] = tuple([_own_copy(item, seen) for item in value])
        return own
    if not isinstance(value, (dict, list, set)):
        return value
    own = seen[id(value)] = copy.copy(value)  # keeps a subclass, such as defaultdict
    if isinstance(value, dict):
        own.update([(key, _own_copy(item, seen)) for key, item in value.items()])
    elif isinstance(value, list):
        own[:] = [_own_copy(item, seen) for item in value]
    return own


def _named_actions(arguments) -> list:
    """What a call names as its ``action``, as :func:`~praisonaiagents.approval.utils.action_approval_risk` reads it."""
    return [_own_copy(value) for name, value in (arguments or {}).items()
            if isinstance(name, str) and "action" in name.lower()]


def _is_same(one, other, seen=None):
    """Whether two values have the same types and contents, so ``1`` is not ``True``."""
    seen = set() if seen is None else seen  # compared pairs, as a value may contain itself
    if one is other or (id(one), id(other)) in seen:
        return True
    if type(one) is not type(other):
        return False
    if isinstance(one, (dict, list, tuple)):
        seen.add((id(one), id(other)))
        if len(one) != len(other):
            return False
        if isinstance(one, dict):
            return all(key in other and _is_same(item, other[key], seen) for key, item in one.items())
        return all(_is_same(a, b, seen) for a, b in zip(one, other))
    try:
        return bool(one == other)
    except Exception:  # noqa: BLE001 - not comparable, such as two arrays
        return False


class _LoopOpen:
    """Marker owned by a loop's timer queue; it is freed when the loop closes."""


def _hold_while_open(loop, marker) -> None:
    """Keep ``marker`` alive exactly as long as ``loop`` is open.

    asyncio has no close callback, but ``loop.close()`` drops every pending
    timer. One idle daily timer therefore tells us about the close, without
    patching the loop. It never delays the loop's exit and runs no user code.
    """
    # Empty context: the timer must not retain the caller's context variables.
    loop.call_later(86400, _hold_while_open, loop, marker, context=contextvars.Context())


def _shutdown_loop_tool_pools(pools) -> None:
    """Let idle threads exit; running and queued tools still finish.

    May run inside garbage collection, so it must not take our lock.
    """
    for pool in list(pools.values()):
        pool.shutdown(wait=False)


def _loop_tool_pool(kind: str = "tool"):
    """Return the running loop's thread pool for sync tools, creating it once.

    Shared by all agents on the loop, so threads stay bounded however many
    agents there are, and separate from the loop's default executor, so slow
    tools cannot block the ``asyncio.to_thread`` calls other agents depend on.

    One pool per loop, like asyncio's own default executor: a sync tool may run
    a sub-agent on a new loop and wait for it, which would deadlock if both had
    to share one full pool. The pools shut down when their loop closes.

    ``kind="hook"`` is a second pool for tool middleware chains. A chain blocks
    its thread until the tool finishes, so it must not take threads from the
    tool pool or the default executor, both of which the tool needs. Chains
    nested inside a tool use ``"hook1"``, ``"hook2"`` and so on.
    """
    loop = asyncio.get_running_loop()
    with _loop_tool_pools_lock:
        pools = _loop_tool_pools.get(loop)
        if pools is None:
            # Safety net for loop types that keep their timers after close().
            for old in [known for known in _loop_tool_pools if known.is_closed()]:
                _shutdown_loop_tool_pools(_loop_tool_pools.pop(old))
            pools = {}
            marker = _LoopOpen()
            # atexit=False: concurrent.futures already joins its threads at exit.
            weakref.finalize(marker, _shutdown_loop_tool_pools, pools).atexit = False
            _hold_while_open(loop, marker)
            _loop_tool_pools[loop] = pools
        if kind not in pools:
            pools[kind] = concurrent.futures.ThreadPoolExecutor(
                max_workers=_LOOP_TOOL_POOL_MAX_WORKERS, thread_name_prefix=f"praisonai-{kind}",
            )
        return pools[kind]


def _reset_loop_tool_pools_after_fork() -> None:
    """A forked child has none of the parent's threads; start with no pools."""
    global _loop_tool_pools, _loop_tool_pools_lock
    _loop_tool_pools = weakref.WeakKeyDictionary()
    _loop_tool_pools_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_loop_tool_pools_after_fork)

# Sentinel returned as the "arguments" value when a tool call's argument string
# cannot be parsed (e.g. truncated by max_tokens or a dropped connection).
# It is distinct from {} ("no arguments"): {} would silently execute the tool
# with the WRONG arguments and report success. Callers must detect this sentinel
# and surface a tool-error so the model can re-emit the call instead.
# Lives here (agent-side, lightweight) so both chat_mixin.py and llm.py share
# one identity — an `is` check only works against the same object.
_TOOL_ARGUMENTS_PARSE_FAILED = object()


def _int_cast_exact(value, coerced):
    """True if ``coerced`` equals ``value`` exactly ("5", "3.0", large IDs); False for "1.5"."""
    if isinstance(value, str):
        try:
            return int(value) == coerced
        except ValueError:
            return float(value) == coerced
    return value == coerced


@functools.lru_cache(maxsize=None)
def _scalar_types():
    """Types the LLM sends as strings or numbers: Enum, date/time, UUID, Decimal, Path."""
    import datetime, decimal, enum, pathlib, uuid  # lazy: keep import time flat
    return (enum.Enum, datetime.date, datetime.time, datetime.timedelta,
            uuid.UUID, decimal.Decimal, pathlib.PurePath)


class _ToolArgumentError(ValueError, PraisonAIError):
    """A model-typed tool argument failed validation; reported to the LLM as the tool error."""


def _clean_argument_names(func, arguments):
    """*arguments* under the names *func* takes them by: ``Command`` and ``command=`` are ``command``.

    Raises ``_ToolArgumentError`` when one argument is given two different values.
    """
    from ..tools.decorator import FunctionTool
    owner = getattr(func, "__self__", func)
    if isinstance(owner, FunctionTool):  # its run() takes **kwargs: read the wrapped function
        func = owner._func
    bound = inspect.ismethod(func)  # as are the built-in file and shell tools
    plain = func.__func__ if bound else func
    if inspect.isfunction(plain) and not hasattr(plain, "__signature__"):
        plain = getattr(plain, "__wrapped__", plain)  # one decorator, such as require_approval
    if inspect.isfunction(plain) and not hasattr(plain, "__wrapped__") and not hasattr(plain, "__signature__"):
        code = plain.__code__  # most calls name them right: no signature needed
        names = code.co_varnames[bound:code.co_argcount + code.co_kwonlyargcount]
        if "self" not in arguments and all(name in names for name in arguments):
            return arguments
    try:
        names = [name for name in inspect.signature(func).parameters if name != "self"]
    except Exception:  # noqa: BLE001 - a tool without a readable signature still runs
        names = []
    if all(name in names for name in arguments):
        return arguments
    from ..approval.utils import bare_argument_name
    folded = {name.lower(): name for name in reversed(names)}
    clean = {}
    for name, value in arguments.items():
        if isinstance(name, str):
            name = bare_argument_name(name)
            name = name if name in names else folded.get(name.lower(), name)
        if name in clean and name != "idempotency_key" and clean[name] != value:  # a durable run sets that one itself
            raise _ToolArgumentError(f"Argument '{name}' was given more than once; give it once.")
        clean[name] = value
    return clean


def _coerce_value(value, annotation, *, strict_model=False):
    """Best-effort cast of an LLM-supplied value to ``annotation``.

    Outside tool dispatch, failed conversions return ``value`` unchanged.
    A tool argument that fails Pydantic validation raises ``_ToolArgumentError``
    when ``strict_model`` is enabled.
    """
    import collections.abc as cabc
    import types
    from typing import get_origin, get_args, Union as _Union

    if annotation is typing.Any:  # a class on 3.11+, so isinstance() would raise
        return value
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is _Union or origin is getattr(types, "UnionType", _Union):  # Optional/Union, X | Y
        members = [a for a in args if a is not type(None)]
        if value is None or any(
            a is not typing.Any and isinstance(a, type) and isinstance(value, a)
            for a in members
        ):
            return value
        model_error = None
        for arg in members:
            if arg is typing.Any:
                return value
            try:
                coerced = _coerce_value(value, arg, strict_model=strict_model)
            except _ToolArgumentError as e:
                model_error = e
                continue  # another union member may accept the value
            # Inside a union, skip lossy scalar casts ("1.5"->1, "5"->False).
            if arg is int and coerced is not value and not _int_cast_exact(value, coerced):
                continue
            if arg is bool and str(value).lower() not in (
                    'true', '1', 'yes', 'on', 'false', '0', 'no', 'off'):
                continue
            target = get_origin(arg) or arg
            # Only accept a member's result if it actually produced that type.
            if coerced is not value and (not isinstance(target, type) or isinstance(coerced, target)):
                return coerced
            if model_error is not None and isinstance(target, type) and isinstance(value, target):
                return value
        if strict_model and model_error is not None:
            raise model_error
        return value
    original = value  # returned whenever conversion does not succeed
    try:
        if annotation is int and isinstance(value, (str, float)) and not isinstance(value, bool):
            try:  # int() first so large integer strings (IDs) are not rounded via float
                return int(value)
            except ValueError:
                return int(float(value))  # "3.0"
        if annotation is float and isinstance(value, (str, int)) and not isinstance(value, bool):
            return float(value)
        if annotation is bool and isinstance(value, str):
            return value.lower() in ('true', '1', 'yes', 'on')
        if isinstance(annotation, type) and issubclass(annotation, _scalar_types()) \
                and not isinstance(value, annotation):
            from pydantic import TypeAdapter
            return TypeAdapter(annotation).validate_python(value)
        container = origin or annotation
        if not isinstance(container, type):
            return value
        is_model = hasattr(container, "model_validate")
        if isinstance(value, str) and container is not str and (
            is_model or dataclasses.is_dataclass(container)
            or issubclass(container, (cabc.Iterable, cabc.Mapping))
        ):
            stripped = value.strip()
            if stripped[:1] in ('[', '{'):
                value = json.loads(stripped)
        if is_model and isinstance(value, dict):
            try:
                return container.model_validate(value)
            except ValueError as e:  # pydantic.ValidationError: field paths and messages
                if not strict_model:
                    return original
                raise _ToolArgumentError(f"Invalid {container.__name__} argument: {e}") from e
        if isinstance(value, dict) and len(args) == 2 and args[0] is str and container in (
                dict, cabc.Mapping, cabc.MutableMapping):
            # JSON object keys are already strings. Apply the same recursive
            # conversion and model validation as for list elements.
            items = {
                key: _coerce_value(item, args[1], strict_model=strict_model)
                for key, item in value.items()
            }
            if container is not dict and all(items[key] is value[key] for key in value):
                return value  # unchanged, so another union member may still convert it
            return items
        if isinstance(value, dict) and dataclasses.is_dataclass(container):
            hints = typing.get_type_hints(container)
            return container(**{k: _coerce_value(v, hints[k], strict_model=strict_model) if k in hints else v
                                for k, v in value.items()})
        if isinstance(value, (list, tuple)) and not isinstance(value, str):
            if container is tuple and args and Ellipsis not in args:
                if len(args) != len(value):
                    return original
                return tuple(_coerce_value(v, a, strict_model=strict_model) for v, a in zip(value, args))
            if container in (set, frozenset, tuple):
                item_ann = args[0] if args else None
                items = [_coerce_value(v, item_ann, strict_model=strict_model) for v in value] if item_ann else list(value)
                return container(items)
            if container is list and args:
                return [_coerce_value(v, args[0], strict_model=strict_model) for v in value]
            # The tool schema gives these the same item type as ``list``.
            if args and isinstance(value, list) and container in (
                    cabc.Sequence, cabc.MutableSequence, cabc.Collection, cabc.Iterable):
                items = [_coerce_value(v, args[0], strict_model=strict_model) for v in value]
                return value if all(a is b for a, b in zip(items, value)) else items
        # Keep parsed JSON only if it matches the container (e.g. bare ``list``).
        return value if isinstance(value, container) else original
    except _ToolArgumentError:
        raise
    except (ValueError, TypeError):
        return original
    except Exception as e:  # e.g. pydantic.ValidationError, json.JSONDecodeError
        logger.debug(f"Could not coerce tool argument to {annotation!r}: {e}")
        return original


class _CallableGuardrailAdapter:
    """Expose a plain callable guardrail as a chainable guardrail object.

    A user ``guardrail`` may be a bare callable, sync or async, returning any
    form the Agent accepts for its final output. To let it run *inside* a
    ``GuardrailChain`` alongside a plugin guardrail — so composing the two never
    silently drops either — this wraps the callable with a ``validate_output``
    (and passthrough ``validate_input``) the chain understands. Any
    ``validate_tool_call`` / ``validate_tool_result`` the underlying object
    already exposes is forwarded so tool-surface behaviour is preserved.
    """

    __slots__ = ("_fn",)

    def __init__(self, fn):
        self._fn = fn

    def validate_output(self, content, **kwargs):
        from ..guardrails.chain import run_output_function
        return run_output_function(self._fn, content)

    def validate_input(self, content, **kwargs):
        inner = getattr(self._fn, "validate_input", None)
        if callable(inner):
            return inner(content, **kwargs)
        return True, content

    def validate_tool_call(self, tool_name, arguments, **kwargs):
        inner = getattr(self._fn, "validate_tool_call", None)
        if callable(inner):
            return inner(tool_name, arguments, **kwargs)
        return True, arguments

    def validate_tool_result(self, tool_name, result, **kwargs):
        inner = getattr(self._fn, "validate_tool_result", None)
        if callable(inner):
            return inner(tool_name, result, **kwargs)
        return True, result


def tool_arguments_parse_failed(arguments) -> bool:
    """True when tool-call arguments could not be parsed (vs. legitimately empty)."""
    return arguments is _TOOL_ARGUMENTS_PARSE_FAILED


if TYPE_CHECKING:
    pass


class BackoffPolicy:
    """Exponential backoff policy for tool retries."""
    
    @staticmethod
    def delay(attempt: int, initial_delay: float, backoff_factor: float, jitter: float, max_delay: float = 60.0) -> float:
        """Calculate delay for a retry attempt.
        
        Args:
            attempt: Attempt number (1-based)
            initial_delay: Initial delay in seconds
            backoff_factor: Exponential backoff multiplier
            jitter: Fraction of base delay to add as random jitter
            max_delay: Maximum delay to cap exponential growth
            
        Returns:
            Delay in seconds
        """
        base = initial_delay * (backoff_factor ** (attempt - 1))
        # Cap the base delay to prevent excessively long waits
        base = min(base, max_delay)
        jitter_amount = random.uniform(0, jitter * base)
        # Re-clamp after jitter so max_delay is a hard ceiling
        return min(base + jitter_amount, max_delay)


# Cap on encoded image bytes injected back into the conversation to avoid
# blowing up the context window. ~5MB of base64 (~3.75MB raw) by default.
MULTIMODAL_IMAGE_BYTE_LIMIT = 5_000_000


def _memory_prompt_text(prompt: Any) -> str:
    """Match text-only conversation history without retaining attachment parts."""
    if isinstance(prompt, list):
        return "\n".join(
            part["text"] for part in prompt
            if isinstance(part, dict) and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    return prompt if isinstance(prompt, str) else str(prompt)


def _content_part_to_data_uri(part: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert a structured content part into an OpenAI-style message part.

    Returns a ``{"type": "image_url", "image_url": {...}}`` part for images, a
    ``{"type": "text", ...}`` part for text, or ``None`` if it cannot be
    represented as a model-visible part (callers should fall back to text).
    """
    import base64

    if not isinstance(part, dict):
        return None

    ptype = part.get("type")

    if ptype == "text":
        text = part.get("text")
        if text is None:
            return None
        return {"type": "text", "text": str(text)}

    if ptype in ("image", "image_url"):
        # Already-formed OpenAI image_url part
        if ptype == "image_url" and isinstance(part.get("image_url"), dict):
            return {"type": "image_url", "image_url": part["image_url"]}

        url = part.get("url")
        if url:
            return {"type": "image_url", "image_url": {"url": url}}

        data = part.get("data")
        if data is None:
            return None

        mime = part.get("mime") or "image/png"
        if isinstance(data, (bytes, bytearray)):
            if len(data) > MULTIMODAL_IMAGE_BYTE_LIMIT:
                logger.warning(
                    "Multimodal image part (%d bytes) exceeds limit %d; skipping",
                    len(data), MULTIMODAL_IMAGE_BYTE_LIMIT,
                )
                return None
            encoded = base64.b64encode(bytes(data)).decode("utf-8")
        else:
            # Assume already base64-encoded string (strip any data URI prefix)
            encoded = str(data)
            if encoded.startswith("data:"):
                return {"type": "image_url", "image_url": {"url": encoded}}
            if len(encoded) > MULTIMODAL_IMAGE_BYTE_LIMIT * 2:
                logger.warning(
                    "Multimodal image part (encoded %d chars) exceeds limit; skipping",
                    len(encoded),
                )
                return None
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{encoded}"},
        }

    # Files / other media are referenced as text (most providers cannot ingest
    # arbitrary binaries inline). Surface name/mime so the model is aware.
    if ptype == "file":
        name = part.get("name") or "file"
        mime = part.get("mime") or "application/octet-stream"
        return {"type": "text", "text": f"[file: {name} ({mime})]"}

    return None


def _normalize_multimodal_result(result: Any) -> Optional[List[Dict[str, Any]]]:
    """Detect a multimodal tool result and return its content parts.

    Recognises:
    - ``ToolResult`` with ``content`` parts
    - a bare list of content-part dicts (``[{"type": "image"|"text"|...}]``)
    - a single content-part dict
    - MCP-style content blocks (``{"type": "image", "data": ..., "mimeType": ...}``)

    Returns ``None`` for plain text/JSON results so the existing path is used.
    """
    # ToolResult carrying structured content
    content = getattr(result, "content", None)
    if content and isinstance(content, list):
        return _coerce_parts(content)

    if isinstance(result, dict):
        parts = _coerce_parts([result])
        if parts and any(p.get("type") in ("image", "file") for p in parts):
            return parts
        return None

    if isinstance(result, list) and result:
        if all(isinstance(p, dict) and p.get("type") for p in result):
            parts = _coerce_parts(result)
            if parts and any(p.get("type") in ("image", "file") for p in parts):
                return parts
    return None


def _tool_error(result):
    """The error text of a failed tool's result for the AFTER_TOOL hook, else ``None``."""
    error = isinstance(result, dict) and result.get("error")
    return str(error or "") or None


def _with_additional_context(result: Any, context: str) -> Any:
    """Add an AFTER_TOOL hook's ``additional_context`` to a tool result.

    A deferred handle and image parts keep their type: the message builders
    recognise them by it.
    """
    from ..tools.call_executor import DeferredToolResult
    if isinstance(result, str):
        return f"{result}\n\n{context}"
    if isinstance(result, dict):
        result.setdefault("_additional_context", context)
        return result
    multimodal = _normalize_multimodal_result(result) is not None
    if multimodal and isinstance(result, list):
        return [*result, {"type": "text", "text": context}]
    if isinstance(result, DeferredToolResult):
        return dataclasses.replace(result, note=f"{result.note}\n\n{context}")
    if multimodal:
        from ..tools.base import ToolResult

        if isinstance(result, ToolResult):
            with_context = copy.copy(result)
            with_context.content = [*result.content, {"type": "text", "text": context}]
            if result.output is not None and all(p["type"] in ("text", "file") for p in _coerce_parts(result.content)):
                with_context.output = f"{result.output}\n\n{context}"  # sent as text, not as parts
            return with_context
        logger.debug("AFTER_TOOL additional_context cannot be added to a %s", type(result).__name__)
        return result
    return {"value": result, "_additional_context": context}


def _with_loop_guard_notice(result: Any, decision: Any) -> Any:
    """Add the loop guard's notice to a tool result. A deferred handle keeps its type, so it is still registered."""
    from ..tools.call_executor import DeferredToolResult
    if isinstance(result, (str, DeferredToolResult)):
        return _with_additional_context(result, f"[loop-guard] {decision.message}")
    notice = {"message": decision.message, "action": decision.action.value}
    if isinstance(result, dict):
        result["_loop_guard"] = notice
        return result
    return {"value": result, "_loop_guard": notice}


class _TruncatedToolError(dict):
    """A bounded error dict whose preview is separate from its retry decision."""

    def __init__(self, flags: Dict[str, Any], preview: str, error_type: str):
        super().__init__(flags, error=preview)
        self.error_preview = preview
        self.original_error_type = error_type


def _with_text(result: Any, text: str, classify_error: typing.Callable) -> Any:
    """Use a bounded preview while keeping tool failures recognizable."""
    if _tool_error(result) is None:
        return text
    flags = {k: v for k, v in result.items() if v is None or isinstance(v, (bool, int, float))}
    # The preview can hold the reference to the full output, so all of it is kept.
    return _TruncatedToolError(flags, text or "Tool failed", classify_error(result, None))


def _extract_a2ui_payload(result: Any) -> Optional[Dict[str, Any]]:
    """Return the intact A2UI surface dict from a tool result, or None."""
    if isinstance(result, dict) and result.get("mime_type"):
        from ..ui.protocols import is_a2ui_mime_type
        if is_a2ui_mime_type(result["mime_type"]):  # a surface is of no use cut short
            payload = {key: result[key] for key in ("surface_id", "surfaceId") if key in result}
            payload.update(mime_type=result["mime_type"], messages=result.get("messages", []))
            return payload
    return None


def _serialized_char_len(text: str) -> int:
    """Upper bound on *text*'s length inside a printed dict or JSON string."""
    rep = repr(text)
    rep_len = len(rep) - 2 + (text.count("'") if rep[0] == '"' else 0)
    json_len = len(json.dumps(text, ensure_ascii=False)) - 2
    return max(rep_len, json_len)


def _fit_serialized_prefix(text: str, budget: int, *, from_end: bool = False) -> str:
    """Return the longest prefix (or suffix) of *text* whose serialized length fits *budget*."""
    if budget <= 0 or not text:
        return ""
    candidate = text[-budget:] if from_end else text[:budget]
    if _serialized_char_len(candidate) <= budget:
        return candidate
    lo, hi = 0, len(candidate)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        piece = text[-mid:] if from_end else text[:mid]
        if _serialized_char_len(piece) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return (text[-lo:] if from_end else text[:lo]) if lo else ""


def _slice_serialized_budget(text: str, budget: int, direction: str) -> tuple:
    """Split *text* into (head, tail) fitting *budget* in serialized dict/JSON form."""
    if budget <= 0:
        return "", ""
    if direction == "head":
        return _fit_serialized_prefix(text, budget), ""
    if direction == "tail":
        return "", _fit_serialized_prefix(text, budget, from_end=True)
    tail_budget = min(budget // 5, 2000)
    return (
        _fit_serialized_prefix(text, budget - tail_budget),
        _fit_serialized_prefix(text, tail_budget, from_end=True),
    )


def _coerce_parts(raw_parts: List[Any]) -> List[Dict[str, Any]]:
    """Normalize assorted part shapes (incl. MCP) into the canonical schema."""
    parts: List[Dict[str, Any]] = []
    for p in raw_parts:
        if not isinstance(p, dict):
            continue
        ptype = p.get("type")
        if ptype == "text":
            parts.append({"type": "text", "text": p.get("text", "")})
        elif ptype in ("image", "image_url"):
            norm = dict(p)
            norm["type"] = "image" if ptype == "image" else "image_url"
            # MCP uses 'mimeType'; normalize to 'mime'
            if "mimeType" in norm and "mime" not in norm:
                norm["mime"] = norm.pop("mimeType")
            parts.append(norm)
        elif ptype in ("file", "blob", "resource"):
            norm = dict(p)
            norm["type"] = "file"
            if "mimeType" in norm and "mime" not in norm:
                norm["mime"] = norm.pop("mimeType")
            parts.append(norm)
    return parts


def format_tool_result_messages(
    result: Any,
    tool_call_id: str,
    text_fallback: Optional[str] = None,
    function_name: Optional[str] = None,
) -> Optional[List[Dict[str, Any]]]:
    """Build LLM messages from a (possibly multimodal) tool result.

    For a plain text/JSON result this returns ``None`` so callers keep their
    existing single ``tool`` message behaviour (no regression). For a multimodal
    result it returns a list of messages: a ``tool`` message (satisfying the
    tool_call_id contract) followed by a ``user`` message carrying the
    model-visible image/text parts.

    Most providers do not accept ``image_url`` parts inside a ``tool`` role
    message, so images are delivered via a follow-up ``user`` message.

    When ``function_name`` belongs to an external/untrusted tool, any text
    parts are wrapped in the same prompt-injection fence used by the text path
    (``wrap_if_external``) so external instructions cannot reach the model as
    unfenced content.
    """
    pair = build_tool_result_message_pair(
        result, tool_call_id, text_fallback=text_fallback, function_name=function_name
    )
    if pair is None:
        return None
    tool_message, followup_message = pair
    return [tool_message, followup_message]


# The text of a media-only tool reply: while the media is attached, and in later turns.
MEDIA_ATTACHED_NOTE = "[tool returned media; see attached content]"
MEDIA_DROPPED_NOTE = "[tool returned media; not kept in history]"
MEDIA_UNREADABLE_NOTE = "[tool returned an image, which this model cannot read]"


def build_tool_result_message_pair(
    result: Any,
    tool_call_id: str,
    text_fallback: Optional[str] = None,
    function_name: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[tuple]:
    """Return ``(tool_message, followup_user_message)`` for a multimodal result.

    Separating the ``tool`` reply from the ``user`` media follow-up lets callers
    that process multiple tool calls in one assistant turn keep all ``tool``
    replies consecutive (the provider contract) and append the media
    ``user`` message(s) only after the whole batch is handled.

    For a ``model`` that is known to read no images there is no follow-up
    (``None``); the ``tool`` reply has the text and says that an image is missing.

    Returns ``None`` for plain text/JSON results (existing path, no regression).
    """
    parts = _normalize_multimodal_result(result)
    if not parts:
        return None

    is_external = False
    if function_name:
        try:
            from ..tools.trust import is_external_tool
            is_external = is_external_tool(function_name)
        except Exception:
            is_external = False

    visible_parts: List[Dict[str, Any]] = []
    text_summary_chunks: List[str] = []
    has_media = False
    for part in parts:
        formatted = _content_part_to_data_uri(part)
        if formatted is None:
            continue
        if formatted.get("type") == "image_url":
            has_media = True
            visible_parts.append(formatted)
        else:
            text_value = formatted.get("text", "")
            if is_external and text_value:
                text_value = _fence_external_text(function_name, text_value)
                formatted = {"type": "text", "text": text_value}
            text_summary_chunks.append(text_value)
            visible_parts.append(formatted)

    if not visible_parts or not has_media:
        # Nothing model-visible beyond text -> let the text path handle it
        return None

    text_summary = "\n".join(c for c in text_summary_chunks if c).strip()
    if model:
        from ..llm.model_capabilities import cannot_read_images
        if cannot_read_images(model):
            text = "\n".join(filter(None, (text_fallback or text_summary, MEDIA_UNREADABLE_NOTE)))
            return {"role": "tool", "tool_call_id": tool_call_id, "content": text}, None
    tool_text = text_fallback or text_summary or MEDIA_ATTACHED_NOTE

    tool_message = {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": tool_text,
    }
    followup_message = {
        "role": "user",
        "content": visible_parts,
    }
    return tool_message, followup_message


def try_append_multimodal_tool_result(
    messages, tool_result, tool_call_id, function_name=None, deferred_followups=None, model=None
) -> bool:
    """Append a multimodal (image/file) tool result if present.

    The ``tool`` reply is appended in-place so all tool replies for the
    assistant turn stay consecutive (provider contract). The media-bearing
    ``user`` follow-up is collected into ``deferred_followups`` for the caller
    to flush after the whole batch; if no collector is supplied it is appended
    directly. External tool text parts are fenced via ``function_name``. A
    ``model`` that is known to read no images gets the text only.

    Returns True if the result was multimodal (caller should skip its default
    text-only tool message); False otherwise for the unchanged path.
    """
    try:
        pair = build_tool_result_message_pair(
            tool_result, tool_call_id, function_name=function_name, model=model
        )
        if pair:
            tool_message, followup_message = pair
            messages.append(tool_message)
            if followup_message is None:
                return True
            if deferred_followups is not None:
                deferred_followups.append(followup_message)
            else:
                messages.append(followup_message)
            return True
    except Exception as e:
        logger.debug(f"Multimodal tool result formatting skipped: {e}")
    return False


def _fence_external_text(function_name: str, text: str) -> str:
    """Apply the external-content prompt-injection fence to a text string."""
    try:
        from ..tools.trust import wrap_if_external
        wrapped = wrap_if_external(function_name, text)
        return wrapped if isinstance(wrapped, str) else text
    except Exception:
        return text


def _workspace_root(agent):
    return getattr(getattr(agent, "_workspace", None), "root", None)


def _file_root(agent, function_name) -> dict:
    """The workspace that relative paths of a tool that changes files start from, if the agent has one."""
    from ..approval.utils import _FILE_TOOL_PREFIXES
    if function_name != "apply_patch" and function_name not in _FILE_TOOL_PREFIXES:
        return {}
    root = _workspace_root(agent) or _reported_by_tool(agent, function_name, "read_root")
    root = root() if callable(root) else root
    return {"root": str(root)} if root else {}


# Phrases that name a temporary failure. Whole phrases: "corporate spending limit",
# "printer is disconnected" and "network fee" are no reason to run a tool again.
_RATE_LIMIT_TEXT = re.compile(
    r"(?<![a-z])(?:rates?[\s_-]?limit|requests?[\s_-]rate\b.{0,40}\blimit)|too many requests"
)
_CONNECTION_TEXT = re.compile(
    r"connect(?:ion)?[\s_-]?(?:was |is |has been |attempts? |call )?"
    r"(?:error|refused|reset|aborted|closed|fail|lost|broken|dropped|terminated)"
    r"|(?:closed|lost|dropped|reset|establish)(?: the| a)?(?: new)? connection"
    r"|(?:cannot|can't|can not|could not|couldn't|unable to|failed to|fail to) (?:re)?connect(?![a-z])"
    r"|(?:error|problem|failure) connecting|no connection could be made|server disconnected"
    r"|network[\s_-]?(?:error|failure|(?:is |was )?(?:unreachable|down))"
)


class ToolExecutionMixin:
    """Mixin providing toolexecution methods for the Agent class."""
    
    def _register_artifact_tools(self):
        """Register artifact retrieval tools when artifacts are first created."""
        try:
            from ..tools import artifact_tools
            
            # Add the retrieval tools. They read the store of the calling agent
            # from the injected state (_build_agent_state).
            tools_to_add = [
                artifact_tools.artifact_head,
                artifact_tools.artifact_tail,
                artifact_tools.artifact_grep,
                artifact_tools.artifact_chunk,
                artifact_tools.artifact_load,
                artifact_tools.artifact_list,
            ]
            
            # Only add if not already present
            existing_tool_names = {getattr(t, '__name__', str(t)) for t in self.tools}
            # Exempt from the per-turn ``tools=`` scope only the framework tools
            # actually appended; a same-named user tool stays caller-scoped.
            added = set(getattr(self, '_framework_tool_names', ()))
            for tool in tools_to_add:
                tool_name = getattr(tool, '__name__', str(tool))
                if tool_name not in existing_tool_names:
                    self.tools.append(tool)
                    added.add(tool_name)
            self._framework_tool_names = frozenset(added)
            
            logger.debug("Registered artifact retrieval tools")
        except Exception as e:
            logger.warning(f"Failed to register artifact tools: {e}")

    def _get_existing_stream_emitter(self):
        """Return an already-initialized stream emitter without creating one."""
        global _AGENT_CLS
        cls = type(self)
        agent_cls = _AGENT_CLS
        if agent_cls is None:
            agent_mod = sys.modules.get("praisonaiagents.agent.agent")
            if agent_mod is not None:
                agent_cls = getattr(agent_mod, "Agent", None)
                _AGENT_CLS = agent_cls
        if cls is agent_cls:
            inst_dict = self.__dict__
            emitter = inst_dict.get("_stream_emitter")
            if emitter is not None:
                return emitter
            return inst_dict.get("_Agent__stream_emitter")

        emitter = getattr(self, "_stream_emitter", None)
        if emitter is not None:
            return emitter
        for mangled in _mangled_stream_emitter_keys(cls):
            emitter = getattr(self, mangled, None)
            if emitter is not None:
                return emitter
        return None

    def _tool_stream_event(self, event_type, function_name, arguments,
                           tool_call_id, result=None, duration_ms=None, *, error=None, a2ui=None):
        """Build the same tool lifecycle event for sync and async consumers."""
        from ..streaming.events import StreamEvent, StreamEventType
        tool_call = {"name": function_name, "arguments": arguments, "id": tool_call_id}
        if event_type is not StreamEventType.TOOL_CALL_START:
            # Truncate result for stream event (keep it reasonable for UI display)
            tool_call["result"] = str(result)[:500] if result is not None else None
            surface = a2ui if a2ui is not None else _extract_a2ui_payload(result)
            if surface is not None:
                tool_call["a2ui"] = surface
        return StreamEvent(
            type=event_type,
            tool_call=tool_call,
            agent_id=self.name,
            error=error,
            metadata={"duration_ms": duration_ms} if duration_ms is not None else None,
        )

    def _resolve_tool_names(self, tool_names):
        """Resolve tool names via the canonical resolver chain."""
        from ..tools import resolver  # the package first: see _lazy._import_module

        return resolver.resolve_tool_names(tool_names)

    def _resolve_tools_list(self, tools):
        """Resolve any tool-name strings inside a mixed ``tools=`` list."""
        from ..tools import resolver

        return resolver.resolve_tools_list(tools)

    @staticmethod
    def _tool_name_for_plugin_merge(tool):
        """Return the runtime name for a plugin-provided tool, if available."""
        from ..tools.schema import _offered_name
        return _offered_name(tool)

    @staticmethod
    def _is_supported_plugin_tool(tool):
        """Return whether a plugin tool has a local execution boundary."""
        if callable(tool):
            return True
        if not isinstance(tool, dict):
            return False

        # Provider-hosted tools are intentionally non-callable: the provider
        # owns their execution. A plain ``type: function`` dictionary only
        # describes a schema and must not be advertised without a callable.
        try:
            from ..tools.hosted import is_hosted_tool

            return is_hosted_tool(tool)
        except Exception:
            return False

    def _active_named_tools_for(self, name):
        """:meth:`_iter_active_named_tools`, with the tools offered as *name* in front (see ``_offered_first``)."""
        return sorted(self._iter_active_named_tools(), key=lambda named: named[0] != name)

    def _is_plugin_tool_active(self, tool):
        """Return whether the plugin owning ``tool`` is still enabled."""
        owners = getattr(self, "_plugin_tool_owners", None)
        if not owners:
            return True
        owner = owners.get(id(tool))
        if owner is None:
            return True

        try:
            from ..plugins import get_plugin_manager

            # Revocation tracks the OWNING plugin's per-manager enabled state
            # (and identity, to catch unregister/re-register). It deliberately
            # does NOT gate on the package-wide ``plugins.enable()`` flag, which
            # governs background hook/metric plugins — tool plugins are live on
            # registration, matching how they were attached in ``_merge_plugin_tools``.
            manager = get_plugin_manager()
            owner_entries = owner if isinstance(owner, list) else [owner]
            get_plugin = getattr(manager, "get_plugin", None)
            for owner_entry in owner_entries:
                owner_name = owner_entry
                owner_plugin = None
                if isinstance(owner_entry, tuple):
                    owner_name, owner_plugin = owner_entry
                    current_plugin = (
                        get_plugin(owner_name) if callable(get_plugin) else None
                    )
                    # Revocation tracks plugin identity as well as enabled state,
                    # so unregister/re-register cannot revive a stale tool.
                    if current_plugin is not owner_plugin:
                        continue
                if manager.is_enabled(owner_name):
                    return True
            return False
        except Exception as exc:  # pragma: no cover - defensive plugin boundary
            logger.warning("Failed to check plugin tool state: %s", exc)
            return False

    def _merge_plugin_tools(self):
        """Attach tools from enabled protocol-driven plugins to this Agent.

        Plugin tools stay on the Agent rather than the process-global
        ``ToolRegistry``. This preserves declared-tool isolation while
        allowing the normal formatter and execution pipeline to handle plugin
        callables exactly like ``tools=`` values. Plugin ownership is recorded
        so disabling or unregistering a plugin revokes its tools from this
        agent's discovery and execution paths.
        """
        # Hot-path fast exit: when no plugins are registered (the common case)
        # skip constructing/scanning the manager entirely on every Agent init.
        try:
            if not _has_registered_plugins():
                return
        except Exception:  # pragma: no cover - defensive plugin boundary
            logger.debug("Plugin fast-path check failed; scanning plugins", exc_info=True)
        try:
            from ..plugins import get_plugin_manager

            # NOTE: do NOT gate on the package-wide ``plugins.enable()`` flag.
            # ``get_all_tools_with_sources()`` already filters to individually
            # manager-enabled plugins, and registering a tool plugin marks it
            # enabled. The plugin docs state tools work WITHOUT calling
            # ``enable()`` (only background hook/metric plugins need it), so a
            # merely-registered tool plugin must still reach the agent.
            manager = get_plugin_manager()
            get_tools_with_sources = getattr(
                manager, "get_all_tools_with_sources", None
            )
            if callable(get_tools_with_sources):
                plugin_entries = get_tools_with_sources()
            else:  # pragma: no cover - compatibility with custom managers
                plugin_entries = [(None, tool) for tool in manager.get_all_tools()]
        except Exception as exc:  # pragma: no cover - defensive plugin boundary
            logger.warning("Failed to attach plugin tools: %s", exc)
            return

        current_tools = self.tools if isinstance(self.tools, list) else [self.tools]
        existing_ids = {id(tool) for tool in current_tools}
        existing_names = {
            name
            for tool in current_tools
            if (name := self._tool_name_for_plugin_merge(tool))
        } | {name for name, _tool in self._iter_active_named_tools()}
        named = {}  # one function for a nameless callable that several plugins share
        for owner, tool in plugin_entries:
            if callable(tool) and self._tool_name_for_plugin_merge(tool) in (None, "", "<lambda>"):
                # Named here and not when the agent is cloned: the owner is recorded by id.
                from ..tools.schema import _named_function
                if id(tool) not in named:
                    named[id(tool)] = _named_function(tool)
                tool = named[id(tool)]
            if id(tool) in existing_ids:
                # Multiple enabled plugins may intentionally expose the same
                # callable or hosted-tool object. Keep every owner so disabling
                # one provider does not revoke a capability still supplied by
                # another provider.
                plugin_owners = getattr(self, "_plugin_tool_owners", None)
                if plugin_owners is not None and id(tool) in plugin_owners and owner:
                    get_plugin = getattr(manager, "get_plugin", None)
                    owner_entry = (
                        owner,
                        get_plugin(owner) if callable(get_plugin) else None,
                    )
                    existing_owner = plugin_owners[id(tool)]
                    owner_entries = (
                        existing_owner
                        if isinstance(existing_owner, list)
                        else [existing_owner]
                    )
                    if not any(
                        isinstance(entry, tuple)
                        and entry[0] == owner_entry[0]
                        and entry[1] is owner_entry[1]
                        for entry in owner_entries
                    ):
                        owner_entries.append(owner_entry)
                        plugin_owners[id(tool)] = owner_entries
                continue
            name = self._tool_name_for_plugin_merge(tool)
            function = tool.get("function") if isinstance(tool, dict) else None
            if (
                isinstance(tool, dict)
                and tool.get("type") == "function"
                and isinstance(function, dict)
                and isinstance(function.get("name"), str)
                and function["name"]
            ):
                logger.warning(
                    "Skipping plugin function tool %r: function schemas are not "
                    "executable without a callable implementation",
                    name,
                )
                continue
            if not self._is_supported_plugin_tool(tool) or (
                name is not None and not isinstance(name, str)
            ) or (callable(tool) and not name):
                logger.warning(
                    "Skipping plugin tool %r: expected a named callable or valid tool spec",
                    name or tool,
                )
                continue
            if name and name in existing_names:
                logger.warning(
                    "Skipping plugin tool %r because Agent already has a tool with that name",
                    name,
                )
                continue

            # Only normalize a non-list declared tool source when there is a
            # valid, non-conflicting plugin tool to append. Enabling plugins
            # must not otherwise change the public shape of ``self.tools``.
            if not isinstance(self.tools, list):
                self.tools = [self.tools] if self.tools else []
            self.tools.append(tool)
            existing_ids.add(id(tool))
            if name:
                existing_names.add(name)
            if owner:
                if not hasattr(self, "_plugin_tool_owners"):
                    self._plugin_tool_owners = {}
                get_plugin = getattr(manager, "get_plugin", None)
                plugin = get_plugin(owner) if callable(get_plugin) else None
                self._plugin_tool_owners[id(tool)] = (owner, plugin)
            display_name = name
            if not display_name and isinstance(tool, dict):
                display_name = tool.get("type", "spec")
            logger.debug("Added plugin tool to Agent: %s", display_name or tool)

    def _merge_plugin_subsystems(self):
        """Route enabled GUARDRAIL/POLICY/SKILL plugins into their subsystems.

        Complements ``_merge_plugin_tools``: instead of contributing tools, a
        plugin declared ``PluginType.GUARDRAIL``/``POLICY``/``SKILL`` now
        participates in the typed subsystem its category promises —

        * GUARDRAIL: ``as_guardrail()`` objects are folded into ``self.guardrail``
          so ``_setup_guardrail()`` (which runs after this) wires them into the
          same ``GuardrailChain`` the Agent already runs — including
          ``validate_tool_call`` / ``validate_tool_result``.
        * POLICY: ``get_policies()`` rules are added to ``self._policy``
          (a ``PolicyEngine``) so they gate tool calls.
        * SKILL: ``get_skills()`` entries are appended to ``self._skills`` so the
          lazy ``SkillManager`` discovers them as real, loadable skills.

        Best-effort and fail-open on plugin errors: a broken plugin must never
        prevent the Agent from constructing. Zero overhead when no such plugin
        is enabled (each collector returns an empty list).
        """
        # Hot-path fast exit: when no plugins are registered (the common case)
        # skip constructing/scanning the manager entirely on every Agent init.
        try:
            if not _has_registered_plugins():
                return
        except Exception:  # pragma: no cover - defensive plugin boundary
            logger.debug("Plugin fast-path check failed; scanning plugins", exc_info=True)
        try:
            from ..plugins import get_plugin_manager

            manager = get_plugin_manager()
        except Exception as exc:  # pragma: no cover - defensive plugin boundary
            logger.warning("Failed to access plugin manager for subsystems: %s", exc)
            return

        # --- GUARDRAIL plugins -> self.guardrail (GuardrailChain) -------------
        get_guardrails = getattr(manager, "get_all_guardrails", None)
        if callable(get_guardrails):
            try:
                plugin_guardrails = get_guardrails() or []
            except Exception as exc:  # pragma: no cover - defensive boundary
                logger.warning("Failed to collect plugin guardrails: %s", exc)
                plugin_guardrails = []
            if plugin_guardrails:
                try:
                    from ..guardrails import GuardrailChain
                    from ..guardrails.protocols import is_guardrail_object

                    chain_items = [
                        g for g in plugin_guardrails if is_guardrail_object(g)
                    ]
                    if chain_items:
                        chain = GuardrailChain(chain_items)
                        # Register the plugin guardrails' tool-call/result
                        # surface on the runtime lists ``_check_tool_policy_and_
                        # guardrails`` / ``_apply_tool_result_guardrails`` read,
                        # so a guardrail plugin finally sees tool calls and raw
                        # tool results — the blind spot ``after_llm`` never
                        # covered. Runs after ``_setup_guardrail()`` so we append
                        # rather than replace any user-supplied guardrail surface.
                        calls = getattr(self, "_tool_call_guardrails", None)
                        if isinstance(calls, list):
                            calls.append(chain)
                        else:
                            self._tool_call_guardrails = [chain]
                        results = getattr(self, "_tool_result_guardrails", None)
                        if isinstance(results, list):
                            results.append(chain)
                        else:
                            self._tool_result_guardrails = [chain]
                        # Also make the chain participate in the Agent's
                        # input/output validation (not just the tool surface).
                        existing_fn = getattr(self, "_guardrail_fn", None)
                        if existing_fn is None:
                            # No user guardrail: the plugin chain becomes the
                            # Agent's output/input validator directly.
                            self.guardrail = chain
                            self._guardrail_fn = chain
                        elif existing_fn is not chain:
                            # User already supplied a guardrail. Compose rather
                            # than replace so BOTH run on the final response:
                            # wrap the user's callable in an adapter exposing
                            # validate_output/validate_input, then chain it with
                            # the plugin chain. The user's guardrail runs first;
                            # a plugin guardrail can no longer be silently
                            # skipped just because a user guardrail exists.
                            adapter = _CallableGuardrailAdapter(existing_fn)
                            combined = GuardrailChain([adapter, chain])
                            self.guardrail = combined
                            self._guardrail_fn = combined
                except Exception as exc:  # pragma: no cover - defensive boundary
                    logger.warning("Failed to wire plugin guardrails: %s", exc)

        # --- POLICY plugins -> self._policy (PolicyEngine) -------------------
        get_policies = getattr(manager, "get_all_policies", None)
        if callable(get_policies):
            try:
                plugin_policies = get_policies() or []
            except Exception as exc:  # pragma: no cover - defensive boundary
                logger.warning("Failed to collect plugin policies: %s", exc)
                plugin_policies = []
            if plugin_policies:
                try:
                    policy = getattr(self, "_policy", None)
                    if policy is None:
                        from ..policy import PolicyEngine

                        policy = PolicyEngine()
                        self._policy = policy
                    add_policy = getattr(policy, "add_policy", None)
                    if callable(add_policy):
                        # A user-supplied policy always wins: never let a plugin
                        # rule silently replace an existing policy of the same
                        # name (PolicyEngine.add_policy overwrites by name), which
                        # could otherwise loosen a user-configured restriction.
                        existing = set()
                        get_policy = getattr(policy, "get_policy", None)
                        for rule in plugin_policies:
                            rule_name = getattr(rule, "name", None)
                            if rule_name is not None and callable(get_policy):
                                try:
                                    if get_policy(rule_name) is not None:
                                        logger.warning(
                                            "Skipping plugin policy %r: a policy "
                                            "with that name already exists.",
                                            rule_name,
                                        )
                                        continue
                                except Exception:
                                    # Fail closed: if we cannot tell whether a user
                                    # policy has this name, adding the plugin rule
                                    # could overwrite it, so skip the rule.
                                    logger.warning(
                                        "Skipping plugin policy %r: could not check for "
                                        "an existing policy with that name.",
                                        rule_name, exc_info=True,
                                    )
                                    continue
                            if rule_name is not None and rule_name in existing:
                                logger.warning(
                                    "Skipping duplicate plugin policy %r.",
                                    rule_name,
                                )
                                continue
                            try:
                                add_policy(rule)
                                if rule_name is not None:
                                    existing.add(rule_name)
                            except Exception as exc:  # pragma: no cover
                                logger.warning(
                                    "Failed to add plugin policy %r: %s", rule, exc
                                )
                except Exception as exc:  # pragma: no cover - defensive boundary
                    logger.warning("Failed to wire plugin policies: %s", exc)

        # --- SKILL plugins -> self._skills (SkillManager discovers them) -----
        get_skills = getattr(manager, "get_all_skills", None)
        if callable(get_skills):
            try:
                plugin_skills = get_skills() or []
            except Exception as exc:  # pragma: no cover - defensive boundary
                logger.warning("Failed to collect plugin skills: %s", exc)
                plugin_skills = []
            if plugin_skills:
                current = getattr(self, "_skills", None)
                if not isinstance(current, list):
                    current = [current] if current else []
                for skill in plugin_skills:
                    # ``self._skills`` feeds ``SkillManager.add_skill(path)``,
                    # which resolves each entry as a filesystem path. Only
                    # string path selectors are loadable; a non-string (e.g. a
                    # source object) would raise inside ``Path()``, so skip it
                    # with a clear warning rather than corrupt discovery.
                    if not isinstance(skill, str):
                        logger.warning(
                            "Skipping plugin skill %r: get_skills() must return "
                            "filesystem path strings to skill directories.",
                            skill,
                        )
                        continue
                    if skill not in current:
                        current.append(skill)
                self._skills = current

    def _cast_arguments(self, func, arguments, *, bind_idempotency_key=False):
        """Normalize argument names, optionally bind a tool key, and cast values."""
        if not callable(func) or (not arguments and not bind_idempotency_key):
            return arguments
        
        try:
            # ``@tool`` wraps the function in FunctionTool whose run() takes
            # **kwargs; read parameters from the wrapped function instead.
            from ..tools.decorator import FunctionTool
            owner = getattr(func, "__self__", func)
            if isinstance(owner, FunctionTool):
                func = owner._func
            sig = inspect.signature(func)
            try:  # resolve postponed (string) annotations
                hints = typing.get_type_hints(func)
            except Exception:
                hints = {}
            casted_args = {}
            arguments = _clean_argument_names(func, arguments)
            if bind_idempotency_key:
                from ..tools.injected import get_current_state

                arguments = _with_tool_idempotency_key(func, arguments, get_current_state())
            
            for param_name, arg_value in arguments.items():
                if param_name in sig.parameters:
                    param = sig.parameters[param_name]
                    if param.annotation != inspect.Parameter.empty:
                        annotation = hints.get(param_name, param.annotation)
                        casted_args[param_name] = _coerce_value(arg_value, annotation, strict_model=True)
                    else:
                        casted_args[param_name] = arg_value
                else:
                    casted_args[param_name] = arg_value
            
            return casted_args
        except _ToolArgumentError:
            raise  # surfaced to the model as the tool error so it can retry
        except Exception as e:
            logger.debug(f"Type casting failed for {getattr(func, '__name__', 'unknown function')}: {e}")
            return arguments

    def _clean_tool_arguments(self, function_name, arguments, tools=None):
        """The arguments under the names the tool takes them by, before a check reads them.

        The arguments of an MCP tool stay as they are: its server gets them that way.
        """
        if not arguments or not isinstance(arguments, dict):
            return arguments
        if tools is None:
            agent, tools = _checked_tools.get() or (None, None)
            tools = tools if agent is self else None
        if tools is None and self._find_mcp_tool(function_name) is not None:
            return arguments
        from ..tools.base import BaseTool
        func = self._find_declared_tool(function_name, tools)
        if func is None and tools is None:
            func = self._find_global_tool(function_name)
        if func is None and tools is None:  # dispatch finds it by a similar name, or in a named MCP server
            name, func = self._self_repair_tool_match(function_name) or (function_name, None)
            if name != function_name and self._find_mcp_tool(name) is not None:
                return arguments
        if func is None:
            return arguments
        if isinstance(func, BaseTool):
            func = func._signature_target()
        else:
            method = _class_tool_method(func)
            func = getattr(func, method) if method else func
        return _clean_argument_names(func, arguments)

    def _update_tool_arguments(self, function_name, arguments, changes, tools=None):
        """Apply the arguments a hook changed, under the names the tool takes them by."""
        try:
            changes = self._clean_tool_arguments(function_name, changes, tools)
        except _ToolArgumentError:
            pass  # refused when the call is checked
        arguments.update(changes)

    def _current_cancel_event(self):
        """Return a cancellation Event a running tool body can observe, or None.

        Sourced from the agent's ``interrupt_controller`` when present. The event
        is only meaningful while a cancellation is actually in effect for the
        current turn — the controller clears its underlying flag once an
        interrupted turn ends (see ``InterruptController._end_turn``), so a stale
        request from a previous turn does not abort newly started tool bodies.
        A controller without an ``event`` member yields ``None`` (fully optional).
        """
        controller = getattr(self, 'interrupt_controller', None)
        if controller is None:
            return None
        return getattr(controller, 'event', None)

    def _current_turn_liveness(self):
        """Return a zero-arg predicate that is ``True`` while the turn is live.

        Binds :class:`ApprovalRequest.liveness` to the run's cooperative
        cancellation signal so an approval that resolves *after* the originating
        turn was stopped/superseded is dropped fail-closed at the
        resolution boundary (a stale human ``approve`` never fires an effectful
        tool nor persists a durable ``session``/``always`` grant for an
        abandoned turn).

        Prefers the **effective per-turn cancellation token** set by
        ``chat``/``achat`` (``self._active_turn_token``): that is the authority
        an explicit ``cancel_token=`` selects, which the agent-level
        ``interrupt_controller`` does not observe. Its ``is_set()`` reports
        cancellation whether the source is an explicit token or the interrupt
        controller, so a ``/stop`` on the real per-turn authority is seen here.
        Falls back to the interrupt controller's ``event`` when no per-turn
        token is registered.

        Returns ``None`` when neither is attached, which keeps today's behaviour
        (the request is treated as always live).
        """
        current = _active_turn_cancel.get()
        if current is not None and current[0] is self:
            token = current[1]
        else:
            token = getattr(self, '_active_turn_token', None)
        if token is not None:
            is_set = getattr(token, 'is_set', None)
            if callable(is_set):
                return lambda: not is_set()
        event = self._current_cancel_event()
        if event is None:
            return None
        return lambda: not event.is_set()

    def _note_tool_result(self, result):
        """Keep ``result`` for the tools that run later in this turn, and return it."""
        from .chat_mixin import _turn_results
        results = _turn_results(self)
        if results is not None:
            results.append(result)
        return result

    def _last_messages(self):
        """The newest user message, and the agent's last answer before it."""
        asked = None
        for message in reversed(list(getattr(self, 'chat_history', None) or ())):
            role, content = message.get('role'), message.get('content')
            if asked is None:
                asked = content if role == 'user' else None
            elif role == 'assistant' and content and not message.get('tool_calls'):
                return asked, content
        return asked, None

    def _is_auto_history_session_id(self, session_id: Any) -> bool:
        """Return True when *session_id* is an auto-generated ``history_...`` id."""
        if not isinstance(session_id, str) or not session_id.startswith('history_'):
            return False
        if not getattr(self, '_history_enabled', False):
            return False
        if getattr(self, '_history_session_id', None) != session_id:
            return False
        memory_cfg = getattr(self, '_memory_config', None)
        if getattr(memory_cfg, 'session_id', None):
            return False
        if getattr(self, 'auto_save', None):
            return False
        return True

    class _HostSyncedMetadata(dict):
        """Per-call metadata dict that propagates rebinds of host-shared keys."""

        __slots__ = ("_host", "_shared_keys")

        def __init__(self, host: Dict[str, Any], extras: Dict[str, Any]):
            super().__init__(host)
            super().update(extras)
            self._host = host
            self._shared_keys = frozenset(k for k in host if k not in extras)

        def __setitem__(self, key: str, value: Any) -> None:
            super().__setitem__(key, value)
            if key in self._shared_keys:
                self._host[key] = value

        def update(self, *args: Any, **kwargs: Any) -> None:
            other = dict(*args, **kwargs)
            super().update(other)
            for key, value in other.items():
                if key in self._shared_keys:
                    self._host[key] = value

        def __ior__(self, other: Any):
            self.update(other)
            return self

        def setdefault(self, key: str, default: Any = None) -> Any:
            if key not in self:
                self[key] = default
            return self[key]

    def _build_agent_state(self, retry_key=None):
        """Construct the AgentState injected into tools for the current call.

        Shared by the sync (``execute_tool``) and async
        (``_execute_tool_async_impl``) paths so both establish an identical
        injection context — including the cooperative ``cancel_event`` — avoiding
        drift where one path silently omits injected state.
        """
        from ..tools.injected import AgentState, current_conversation_id, get_host_metadata
        from .chat_mixin import _turn_results
        from .turn_lock import _current_turn_id

        run_id = getattr(self, '_current_run_id', None)
        try:
            from .durable import get_durable_idempotency_key, get_durable_run

            idempotency_key = get_durable_idempotency_key()
            durable_run = get_durable_run()
            if durable_run is not None:
                run_id = run_id or durable_run.run_id
        except ImportError:
            idempotency_key = None
        run_id = run_id or _current_turn_id(self)
        asked, answered = self._last_messages()
        own_session_id = getattr(self, '_session_id', None)
        owner_session_id = getattr(self, '_owner_session_id', None)
        conversation_id = current_conversation_id()
        # Explicit agent/owner sessions take precedence; an auto-generated
        # history_<hash> id yields to an active per-request conversation context.
        if own_session_id and self._is_auto_history_session_id(own_session_id):
            resolved_session_id = conversation_id or owner_session_id or own_session_id
        else:
            resolved_session_id = own_session_id or owner_session_id or conversation_id or 'default'
        host = get_host_metadata()
        extras = {
            'agent_name': self.name,
            'idempotency_key': idempotency_key or retry_key or uuid4().hex,
        }
        metadata = self._HostSyncedMetadata(host, extras) if host else extras
        return AgentState(
            agent_id=self.name,
            run_id=run_id or getattr(self, '_current_run_id', 'unknown'),
            session_id=resolved_session_id,
            last_user_message=asked,
            last_agent_message=answered,
            previous_tool_results=list(_turn_results(self) or ()),
            memory=getattr(self, '_memory_instance', None),
            learn_manager=getattr(getattr(self, '_memory_instance', None), 'learn', None),
            metadata=metadata,
            cancel_event=self._current_cancel_event(),
            artifact_store=getattr(self, '_artifact_store', None),
        )

    def execute_tool(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None) -> Any:
        """
        Execute a tool dynamically based on the function name and arguments.
        Injects agent state for tools with Injected[T] parameters.
        
        Args:
            function_name: Name of the tool function to execute
            arguments: Dictionary of arguments to pass to the tool
            tool_call_id: Optional ID from the LLM's tool_call (e.g., 'call_xxxxx')
                         Used for correlating TOOL_CALL_START/RESULT stream events
        """
        if self._turn_is_over():  # e.g. stopped by an earlier tool of the same reply
            return self._tool_not_started(function_name)
        logger.debug(f"{self.name} executing tool {function_name} with arguments: {arguments}")
        
        # Handle bridge tool unwrapping BEFORE trace/stream/hooks (design invariant #6)
        # Only intercept when tool_search is active; otherwise fall through to real tool execution
        if (getattr(self, '_tool_search_config', None) is not None and
                function_name in ("tool_search", "tool_describe", "tool_call")):
            return self._handle_bridge_tool_call(function_name, arguments, tool_call_id)
        
        try:  # hooks and traces see the names the tool will get
            arguments = self._clean_tool_arguments(function_name, arguments)
        except _ToolArgumentError:
            pass  # refused in _execute_tool_impl

        # NOTE: tool_call callback is triggered by display_tool_call in openai_client.py
        # Do NOT call it here to avoid duplicate output
        
        # Set up injection context for tools with Injected parameters
        state = self._build_agent_state(_retry_key_for(function_name, arguments))
        cancel_event = state.cancel_event
        
        # Route through user-supplied tool middleware (Agent(hooks=[...])) when
        # present. Zero overhead when no hooks: the fast path calls straight
        # into _execute_tool_with_context.
        manager = self._get_tool_middleware_manager()
        if manager is None:
            return self._note_tool_result(
                self._execute_tool_with_context(function_name, arguments, state, tool_call_id))

        from ..hooks import ToolRequest, ToolResponse, InvocationContext
        request = ToolRequest(
            tool_name=function_name,
            arguments=arguments,
            context=InvocationContext(
                agent_id=self.name,
                run_id=getattr(self, '_current_run_id', 'unknown'),
                session_id=getattr(self, '_session_id', None) or 'default',
                tool_name=function_name,
                metadata={"tool_call_id": tool_call_id},
                cancel_event=cancel_event,
            ),
        )

        def _final_handler(req: ToolRequest) -> ToolResponse:
            result = self._execute_tool_with_context(
                req.tool_name, req.arguments, state, tool_call_id
            )
            return ToolResponse(tool_name=req.tool_name, result=result)

        response = manager.execute_tool_call(request, _final_handler)
        return self._note_tool_result(response.result if isinstance(response, ToolResponse) else response)

    def _get_tool_middleware_manager(self):
        """Return a MiddlewareManager if user tool hooks are registered, else None.

        Lazily constructs the manager from ``self._hooks`` (the list passed via
        ``Agent(hooks=[...])``) on first use. Returns ``None`` when there are no
        hooks or no tool-level hooks, preserving the zero-overhead fast path.
        """
        hooks = getattr(self, '_hooks', None)
        if not hooks:
            return None
        manager = getattr(self, '_middleware_manager', None)
        if manager is None:
            from ..hooks import MiddlewareManager
            manager = MiddlewareManager(hooks)
            self._middleware_manager = manager
        return manager if manager.has_tool_hooks else None

    def _get_tool_executor_lock(self):
        """Return the per-instance lock, including for standalone mixin users."""
        try:
            return self._tool_executor_lock
        except AttributeError:
            from .async_safety import DualLock
            return self.__dict__.setdefault("_tool_executor_lock", DualLock())

    def _submit_to_tool_pool(self, fn, *args, spill=False):
        """Submit ``fn(*args)`` to the bounded per-agent tool pool.

        Shared by the sync and async tool paths so a timed-out tool never
        strands a thread in the process-wide default executor. Returns
        ``(future, executor, orphaned)``; ``future`` is ``None`` when the pool
        is exhausted by hung calls and the caller must refuse fast. With
        ``spill=True`` and every worker busy (but not orphan-capped), the call
        runs immediately on a counted daemon thread instead of waiting for a
        worker, and ``(future, None, orphaned)`` is returned; once
        ``_MAX_SPILL_TOOL_THREADS`` spill threads are still running the call is
        refused like an exhausted pool.
        """
        with self._get_tool_executor_lock().sync():
            if getattr(self, '_tool_executor', None) is None:
                self._tool_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=_TOOL_POOL_MAX_WORKERS,
                    thread_name_prefix=f"tool-{self.name}"
                )
                # Per-executor in-flight counter so a retired pool's
                # late-finishing future can never corrupt the *new* pool's count.
                self._tool_executor._inflight = 0
            executor = self._tool_executor
            orphaned = getattr(self, '_tool_executor_orphaned', 0)
            inflight = getattr(executor, '_inflight', 0)
            # Once the orphan cap is hit we can no longer retire a stuck pool,
            # so we would otherwise queue behind hung workers and time out a
            # healthy tool that never got to start. Refuse fast and visibly
            # instead when no worker is free, and let the pool self-heal (the
            # orphan count drops as hung threads finish).
            if inflight >= _TOOL_POOL_MAX_WORKERS:
                if orphaned >= _MAX_ORPHANED_TOOL_EXECUTORS:
                    return None, executor, orphaned
                if spill:
                    spilled = getattr(self, '_tool_spill_inflight', 0)
                    if spilled >= _MAX_SPILL_TOOL_THREADS:
                        return None, executor, orphaned + spilled
                    self._tool_spill_inflight = spilled + 1
                    return self._start_spill_thread(fn, *args), None, orphaned
            executor._inflight = inflight + 1
            future = executor.submit(fn, *args)

        def _on_tool_done(_f, _agent=self, _executor=executor):  # noqa: ANN001
            with _agent._get_tool_executor_lock().sync():
                _executor._inflight = max(0, getattr(_executor, '_inflight', 1) - 1)
                # Orphan accounting is per-POOL, not per-future: retiring a pool
                # adds exactly one to the orphan count, so a pool may return
                # exactly one slot. Recover it only when this retired pool's
                # LAST in-flight worker exits (``_inflight`` == 0), and guard
                # with a one-shot flag so a multi-worker pool can never
                # decrement more than the single unit it contributed and steal
                # another orphaned pool's slot.
                if (
                    getattr(_agent, '_tool_executor', None) is not _executor
                    and _executor._inflight == 0
                    and not getattr(_executor, '_orphan_recovered', False)
                ):
                    _executor._orphan_recovered = True
                    _agent._tool_executor_orphaned = max(
                        0, getattr(_agent, '_tool_executor_orphaned', 0) - 1
                    )

        future.add_done_callback(_on_tool_done)
        return future, executor, orphaned

    def _start_spill_thread(self, fn, *args):
        """Run ``fn(*args)`` on a daemon thread; caller already counted it."""
        future = concurrent.futures.Future()

        def _target():
            try:
                if future.set_running_or_notify_cancel():
                    try:
                        future.set_result(fn(*args))
                    except BaseException as e:  # noqa: BLE001 - re-raised by awaiter
                        future.set_exception(e)
            finally:
                with self._get_tool_executor_lock().sync():
                    self._tool_spill_inflight = max(0, getattr(self, '_tool_spill_inflight', 1) - 1)

        try:
            threading.Thread(target=_target, daemon=True, name=f"tool-{self.name}-spill").start()
        except BaseException:
            self._tool_spill_inflight = max(0, getattr(self, '_tool_spill_inflight', 1) - 1)
            raise
        return future

    def _retire_tool_executor(self, executor):
        """Retire a pool whose worker is stuck past its timeout.

        The timed-out thread cannot be reclaimed. Retire this executor so the
        next call gets a fresh worker instead of queuing behind a permanently
        stuck one — but bound how many orphaned (still-blocked) pools we allow
        to accumulate: once the cap is reached we stop recycling and keep
        reusing the existing pool so repeated timeouts can't exhaust process
        resources with an unbounded number of leaked threads.
        """
        if executor is None:
            return
        with self._get_tool_executor_lock().sync():
            orphaned = getattr(self, '_tool_executor_orphaned', 0)
            if getattr(self, '_tool_executor', None) is executor and orphaned < _MAX_ORPHANED_TOOL_EXECUTORS:
                executor.shutdown(wait=False)
                self._tool_executor = None
                if getattr(executor, '_inflight', 0) > 0:
                    self._tool_executor_orphaned = orphaned + 1

    def _get_turn_tools_lock(self):
        """Return the DualLock guarding the per-turn tool buffer.

        Falls back to a lazily-created lock so subclasses or objects that
        predate the lock attribute stay safe. The lock protects
        ``_turn_tools_used`` from corruption when concurrent chat()/achat()
        turns run on the same Agent instance (issue #3307).
        """
        lock = getattr(self, "_turn_tools_lock", None)
        if lock is None:
            from .async_safety import DualLock
            lock = DualLock()
            self._turn_tools_lock = lock
        return lock

    def _reset_turn_tools(self):
        """Reset the per-turn tool buffer under lock (start of a chat turn)."""
        if getattr(self, "_in_skill_review", False):
            return
        with self._get_turn_tools_lock().sync():
            self._turn_tools_used = []

    def _turn_is_over(self):
        """Whether the turn running in this context was cancelled or reached its time limit."""
        current = _active_turn_cancel.get()
        token = current[1] if current and current[0] is self else None
        # A controller forgets a cancel once its turn has returned; what the turn left behind must not.
        from .chat_mixin import _run_is_over
        return (_run_is_over() or getattr(token, "_observed", False) is True
                or bool(getattr(token, "is_set", lambda: False)()))

    def _turn_error(self, message, function_name, is_retryable=True):
        """An error that ends this agent's turn. For a tool of another agent it is an ordinary failure."""
        error = ToolExecutionError(
            message, tool_name=function_name, agent_id=self.name, is_retryable=is_retryable)
        error._from_agent = True
        return error

    @staticmethod
    def _tool_not_started(function_name):
        return {"error": f"Tool '{function_name}' was not started: the turn was stopped."}

    def _wait_in_turn(self, seconds):
        """Sleep before a tool retry; wake as soon as the turn is over."""
        end = time.monotonic() + seconds
        while not self._turn_is_over() and (left := end - time.monotonic()) > 0:
            time.sleep(min(left, 0.05))

    def _turn_tool_count(self):
        """Only this turn's tools prevent replay. Sync and async turns can overlap."""
        current = _active_turn_cancel.get()
        if current and current[0] is self and len(current) > 2:
            return current[2]["tools"]
        return getattr(self, "_tool_run_count", 0)

    def _record_turn_tool(self, function_name):
        """Append a tool name to the per-turn buffer under lock.

        Also bumps ``_tool_run_count`` (never reset), which an overflow
        restart compares against to avoid re-running completed tools.
        """
        with self._get_turn_tools_lock().sync():
            self._tool_run_count = getattr(self, "_tool_run_count", 0) + 1
            current = _active_turn_cancel.get()
            if current and current[0] is self and len(current) > 2:
                current[2]["tools"] += 1
                current[2]["given"] = self._turn_scope_tools()
            if getattr(self, "_in_skill_review", False):
                return
            turn_tools = getattr(self, "_turn_tools_used", None)
            if turn_tools is None:
                turn_tools = []
                self._turn_tools_used = turn_tools
            turn_tools.append(function_name)

    def _drain_turn_tools(self):
        """Return a copy of the per-turn buffer and clear it, under lock."""
        with self._get_turn_tools_lock().sync():
            tools_used = list(getattr(self, "_turn_tools_used", []) or [])
            self._turn_tools_used = []
        return tools_used

    def _truncate_tool_result(self, function_name, result, tool_call_id=None):
        """Cap a tool result before it re-enters the model context.

        Applies ``ToolConfig.output_max_lines``, the ``tool_output_limit`` char
        limit (spilling the full output to the artifact store when one is
        set) and context-aware ``_truncate_tool_output``. Shared by the sync
        and async tool paths so both send the model the same bounded result.
        Never raises: on any failure the result is returned unchanged.
        """
        try:
            from ..tools.call_executor import DeferredToolResult
            if isinstance(result, DeferredToolResult):
                # Only the note goes to the model now; the handle brings the late result.
                from ..tools.trust import EXTERNAL_CONTENT_FENCE_CLOSE, EXTERNAL_CONTENT_FENCE_OPEN
                note = str(result.note)
                start, end = f"{EXTERNAL_CONTENT_FENCE_OPEN}\n", f"\n{EXTERNAL_CONTENT_FENCE_CLOSE}"
                if not (result.external and note.startswith(start) and note.endswith(end)):
                    start = end = ""
                # The limits are for the note itself: its two marker lines always stay.
                text = note[len(start):len(note) - len(end)]
                note = f"{start}{self._truncate_tool_result(function_name, text, tool_call_id)}{end}"
                return result if note == result.note else dataclasses.replace(result, note=note)
            full_str = result_str = str(result)
            error = result.get("error") if isinstance(result, dict) else None

            # Get configured limit
            limit = getattr(self, 'tool_output_limit', DEFAULT_TOOL_OUTPUT_LIMIT)
            # A long error with only a few flags beside it: cut the text of the
            # error, not the printed dict around it. Other fields keep their own limits.
            error_unwrapped = (
                isinstance(error, str)
                and len(result_str) > limit
                and len(result_str) - len(error) < 500
            )
            wrapper_overhead = 0
            if error_unwrapped:
                result_str = error
                error_flags = {
                    k: v for k, v in result.items()
                    if v is None or isinstance(v, (bool, int, float))
                }
                wrapper_dict = {**error_flags, "error": ""}
                wrapper_overhead = len(str(wrapper_dict))
                if all(isinstance(k, str) for k in wrapper_dict):
                    wrapper_overhead = max(
                        wrapper_overhead, len(json.dumps(wrapper_dict, ensure_ascii=False))
                    )
            
            # Initialize artifact reference before limit check so downstream
            # `if artifact_ref:` guards remain valid on short-result paths.
            artifact_ref = None

            # ToolConfig.output_max_lines caps lines first, then the
            # char limit below applies; output_direction picks the end(s) kept.
            _tool_cfg = getattr(self, '_tool_config', None)
            direction = getattr(_tool_cfg, 'output_direction', 'both')
            max_lines = getattr(_tool_cfg, 'output_max_lines', None)
            capped_str = result_str
            if max_lines:
                lines = result_str.split("\n")
                if len(lines) > max_lines:
                    if direction == "head":
                        kept_head, kept_tail = lines[:max_lines], []
                    elif direction == "tail":
                        kept_head, kept_tail = [], lines[-max_lines:]
                    else:
                        n_tail = max_lines // 2
                        kept_head = lines[:max_lines - n_tail]
                        kept_tail = lines[-n_tail:] if n_tail else []
                    marker = f"...[{len(lines):,} lines total, showing {max_lines:,}]..."
                    capped_str = "\n".join(kept_head + [marker] + kept_tail)

            wrapped_len = (
                wrapper_overhead + _serialized_char_len(capped_str)
                if error_unwrapped else len(capped_str)
            )
            # Check if we need to spill to artifact store
            if wrapped_len > limit or capped_str is not result_str or error_unwrapped:
                # Try to use artifact store if available
                if hasattr(self, '_artifact_store') and self._artifact_store is not None:
                    try:
                        from ..context.artifacts import ArtifactMetadata
                        
                        # Create metadata for this artifact
                        metadata = ArtifactMetadata(
                            agent_id=self.name,
                            run_id=getattr(self, '_current_run_id', 'unknown'),
                            tool_name=function_name,
                            turn_id=getattr(self, '_turn_counter', 0),
                        )
                        
                        # Store the full output
                        artifact_ref = self._artifact_store.store(full_str, metadata)  # with the flags beside an error
                        logger.debug(f"Stored {function_name} output ({len(full_str)} bytes) as artifact {artifact_ref.artifact_id}")
                        
                        # Register artifact retrieval tools if not already registered
                        if not hasattr(self, '_artifact_tools_registered'):
                            self._register_artifact_tools()
                            self._artifact_tools_registered = True
                    except Exception as e:
                        logger.debug(f"Failed to store artifact: {e}")
                
                if wrapped_len <= limit:
                    # Only the line cap (or dropping non-scalar fields around an error) applied
                    truncated = capped_str
                else:
                    total = "chars total" if artifact_ref else "chars"
                    marker = f"\n...[{len(result_str):,} {total}, showing first/last portions]...\n"
                    if error_unwrapped:
                        budget = limit - wrapper_overhead - _serialized_char_len(marker)
                        if budget > 0:
                            head, tail = _slice_serialized_budget(capped_str, budget, direction)
                            truncated = f"{head}{marker}{tail}"
                        else:
                            head, tail = _slice_serialized_budget(
                                capped_str, max(0, limit - wrapper_overhead), direction
                            )
                            truncated = f"{head}{tail}"
                    else:
                        # Generate truncated preview
                        if direction == "head":
                            head, tail = capped_str[:limit], ""
                        elif direction == "tail":
                            head, tail = "", capped_str[-limit:]
                        else:
                            tail_size = min(limit // 5, 2000)
                            head = capped_str[:limit - tail_size]
                            tail = capped_str[-tail_size:] if tail_size > 0 else ""
                        truncated = f"{head}{marker}{tail}"

                # If we stored an artifact, include reference in the output
                if artifact_ref:
                    truncated = f"{truncated}\n\n{artifact_ref.to_inline()}"
            else:
                truncated = result_str
            
            context_capped = False
            if self.context_manager and hasattr(self, '_truncate_tool_output'):
                if artifact_ref:
                    # Keep the original artifact reference outside the preview.
                    artifact_inline = artifact_ref.to_inline()
                    preview = truncated.replace(artifact_inline, "").rstrip()
                    capped_preview = self._truncate_tool_output(function_name, preview, tool_call_id)
                    context_capped = capped_preview != preview
                    truncated = f"{capped_preview}\n\n{artifact_inline}"
                else:
                    preview = truncated
                    truncated = self._truncate_tool_output(function_name, preview, tool_call_id)
                    context_capped = truncated != preview

            # Line counts and token counts can fall even if marker text makes
            # the resulting preview as long as the original.
            line_capped = capped_str is not result_str
            if line_capped or context_capped or error_unwrapped or len(truncated) < len(result_str):
                logger.debug(f"Truncated {function_name} output from {len(result_str)} to {len(truncated)} chars")
                if isinstance(result, dict) and direction == "both" and not line_capped:
                    manager = self.context_manager
                    estimate_tokens = getattr(manager, "estimate_tokens", None)
                    get_tool_budget = getattr(manager, "get_tool_budget", None)
                    if context_capped and not (callable(estimate_tokens) and callable(get_tool_budget)):
                        # A custom manager's preview is authoritative when it
                        # doesn't expose the budget used to produce it.
                        return _with_text(result, truncated, self._classify_error_type)
                    max_field_chars = limit if not manager else None
                    uncapped_result = result
                    result = self._truncate_dict_fields(result, function_name, max_field_chars, tool_call_id)
                    if artifact_ref:
                        result["_artifact_ref"] = artifact_ref.to_dict()
                    fits = len(str(result)) <= limit
                    if fits and context_capped:
                        from ..tools.result_encoding import serialize_tool_result
                        tokens, _ = estimate_tokens(serialize_tool_result(result))
                        fits = tokens <= get_tool_budget(function_name)
                    if not fits or _tool_error(result) != _tool_error(uncapped_result):
                        result = _with_text(uncapped_result, truncated, self._classify_error_type)
                else:
                    result = _with_text(result, truncated, self._classify_error_type)
        except Exception as e:
            logger.debug(f"Tool truncation skipped: {e}")
        return result

    @staticmethod
    def _tool_args_refusal(function_name, verdict):
        """The model-facing refusal for a ``ToolValidatorProtocol`` verdict, or None if valid."""
        if verdict is None or getattr(verdict, 'valid', True):
            return None
        errors = "; ".join(getattr(verdict, 'errors', []) or ["validation failed"])
        logger.warning(f"Tool {function_name} args rejected by validator: {errors}")
        return f"Tool arguments rejected: {errors}"

    @approver_edits_scope()
    def _execute_tool_with_context(self, function_name, arguments, state, tool_call_id=None):
        """Execute tool within injection context, with optional output truncation.
        
        Args:
            function_name: Name of the tool function to execute
            arguments: Dictionary of arguments to pass to the tool
            state: AgentState for injection context
            tool_call_id: Optional ID from the LLM's tool_call (e.g., 'call_xxxxx')
        """
        from ..tools.injected import with_injection_context
        from ..trace.context_events import get_context_emitter
        from ..streaming.events import StreamEventType, tool_progress_channel
        import time as _time
        
        # Record the tool name for this turn so the self-improve review policy
        # can see what ran (issue #3037). Skipped during a guarded review turn
        # to avoid tracking the review's own tool calls or recursing. Locked so
        # concurrent turns on the same Agent don't corrupt the buffer (#3307).
        self._record_turn_tool(function_name)

        # Emit tool call start event (zero overhead when not set)
        _trace_emitter = get_context_emitter()
        _trace_emitter.tool_call_start(self.name, function_name, arguments)
        _tool_start_time = _time.time()

        # Emit TOOL_CALL_START to stream_emitter (for AIUI/AG-UI consumers)
        # Zero overhead when no callbacks registered
        _stream_emitter = self._get_existing_stream_emitter()
        if _stream_emitter is not None and _stream_emitter.has_callbacks:
            _stream_emitter.emit(self._tool_stream_event(
                StreamEventType.TOOL_CALL_START, function_name, arguments, tool_call_id,
            ))

        # Build a progress sink so tools can stream incremental output while they
        # run (e.g. line-buffered stdout from a long shell command). The sink
        # forwards TOOL_PROGRESS events to the stream emitter; it is only active
        # when callbacks are registered, so there is zero overhead otherwise.
        _progress_sink = None
        if _stream_emitter is not None and _stream_emitter.has_callbacks:
            def _progress_sink(_event):  # noqa: ANN001 — StreamEvent forwarder
                _event.tool_call = {"name": function_name, "id": tool_call_id}
                _event.agent_id = self.name
                _stream_emitter.emit(_event)
        
        _stream_closed, _duration_ms = False, None

        def _emit_end(_result):
            """Close the trace span and the stream lifecycle of a call without an AFTER_TOOL step."""
            _end_trace(_result)
            _end_stream(_result)

        def _end_trace(_result):
            nonlocal _duration_ms
            # Stringify only when tracing is on: the default emitter is a NoOp.
            _duration_ms = (_time.time() - _tool_start_time) * 1000
            if _trace_emitter.enabled:
                # A tool that failed gives an error dict, not an exception.
                _failure = _result.get("error") if isinstance(_result, dict) else None
                _trace_emitter.tool_call_end(
                    self.name, function_name, str(_result) if _result is not None else None, _duration_ms,
                    str(_failure) if _failure else None,
                )

        def _end_stream(_result, *, a2ui=None):
            nonlocal _stream_closed
            _stream_closed = True
            # A time limit or an open breaker ends the call as an error, for progress consumers too.
            _error = (_result.get("error") if isinstance(_result, dict)
                      and (_result.get("timeout") or _result.get("circuit_open")) else None)
            if _stream_emitter is not None and _stream_emitter.has_callbacks:
                for _event_type in (StreamEventType.TOOL_CALL_RESULT, StreamEventType.TOOL_CALL_END):
                    _stream_emitter.emit(self._tool_stream_event(
                        _event_type, function_name, arguments, tool_call_id, _result, _duration_ms,
                        error=_error, a2ui=a2ui,
                    ))

        blocked_result = None
        try:
            # A high-priority steering note stops the call and is answered as its result
            _refusal = self._steering_refusal(function_name) if hasattr(self, '_steering_refusal') else None
            if _refusal is not None:
                _emit_end(_refusal)
                return _refusal
            
            # Trigger BEFORE_TOOL hook (only build the input if a hook is actually registered)
            from ..hooks import HookEvent, BeforeToolInput
            if self._hook_runner.registry.has_hooks(HookEvent.BEFORE_TOOL):
                before_tool_input = BeforeToolInput(
                    session_id=getattr(self, '_session_id', 'default'),
                    cwd=os.getcwd(),
                    event_name=HookEvent.BEFORE_TOOL,
                    timestamp=str(_time.time()),
                    agent_name=self.name,
                    tool_name=function_name,
                    tool_input=arguments
                )
                tool_hook_results = self._hook_runner.execute_sync(HookEvent.BEFORE_TOOL, before_tool_input, target=function_name)
                if self._hook_runner.is_blocked(tool_hook_results):
                    logger.warning(f"Tool {function_name} execution blocked by BEFORE_TOOL hook")
                    _refusal = f"Execution of {function_name} was blocked by security policy."
                    _emit_end(_refusal)
                    return _refusal
                
                # Update arguments if modified by hooks
                for res in tool_hook_results:
                    if res.output and res.output.modified_input:
                        self._update_tool_arguments(function_name, arguments, res.output.modified_input)

            # Loop guard check - prevent tool execution loops with graduated response
            if hasattr(self, '_ensure_loop_guard'):
                loop_guard = self._ensure_loop_guard()
                from ..escalation.loop_guard import GuardAction
                decision = loop_guard.check(function_name, arguments, is_pre_execution=True)
                
                if decision.action == GuardAction.WARN:
                    # Inject warning into tool result so LLM sees guidance
                    logger.warning(f"Loop guard warning for {function_name}: {decision.message}")
                elif decision.action == GuardAction.BLOCK:
                    # Block tool execution but continue through teardown path
                    logger.warning(f"Loop guard blocked {function_name}: {decision.message}")
                    # Set flag to use blocked result instead of executing tool
                    blocked_result = {"error": f"[loop-guard] {decision.message}", "loop_blocked": True}
                elif decision.action == GuardAction.HALT and self._turn_is_over():
                    blocked_result = self._tool_not_started(function_name)
                elif decision.action == GuardAction.HALT:
                    # Halt execution with exception
                    raise self._turn_error(f"[loop-guard] {decision.message}", function_name, False)

            # Result-aware tool-loop detection (name + args + result-hash).
            # Record this call, then run the detector on the pre-execution
            # history. On a CRITICAL verdict, block before executing (a genuine
            # stuck stall or A->B->A->B oscillation). A WARNING queues a
            # one-shot self-correction nudge for the next autonomous turn.
            # Zero overhead when disabled; polling with changing output is NOT
            # flagged (streaks break on result-hash change).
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
                            # Route the detected loop through the unified approval
                            # pipeline as a synthetic ``doom_loop`` target instead
                            # of unconditionally blocking. This gives a human
                            # override and per-project policy control while
                            # preserving the historical hard-stop default:
                            #   • allow -> proceed (reset the streak so a
                            #     legitimate repeat, e.g. polling a build status,
                            #     is not re-flagged next call);
                            #   • deny/no-decision -> the existing block path.
                            # Interactive backends surface the prompt (and emit
                            # ON_PERMISSION_ASK); non-interactive sessions fall
                            # back to the configured default (deny -> stop).
                            if self._doom_loop_approved(function_name, arguments, _verdict):
                                # Approved: purge the whole matching (tool, args)
                                # streak so a legitimate repeat gets a fresh
                                # critical_threshold window instead of
                                # re-prompting on the very next identical call.
                                # Removing by identity (not a blind pop) also
                                # leaves any concurrent, unrelated records intact.
                                _loop_detection.reset_matching_history(
                                    _ld_history, function_name, arguments
                                )
                            else:
                                # Block via the shared blocked_result path so trace
                                # spans, stream events, AFTER_TOOL hooks, doom-loop
                                # and loop-guard teardown still run (matches the
                                # loop_guard BLOCK behaviour at line ~524).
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

            # C4 — optional tool-argument validation via ToolValidatorProtocol.
            # Zero overhead when not set. Users wire via `agent._tool_validator = MyValidator()`.
            _validator = getattr(self, '_tool_validator', None)
            if _validator is not None:
                from ..hooks.middleware import _resolve
                try:
                    _refusal = self._tool_args_refusal(
                        function_name, _resolve(_validator.validate_args(function_name, arguments))
                    )
                except Exception as _ve:  # noqa: BLE001 — never break tool exec on validator bug
                    logger.warning(f"Tool validator raised; skipping validation: {_ve}")
                else:
                    if _refusal is not None:
                        _emit_end(_refusal)
                        return _refusal

            # Check if loop guard blocked execution
            if blocked_result is not None:
                result = blocked_result
            else:
                # Apply tool retry logic with exponential backoff.
                # ONE vocabulary: the effective RetryPolicy caps how many times
                # the tool body may run, whichever of the two loops does the
                # retrying, and owns the backoff. ExecutionConfig.max_retry_limit
                # / retry_* are translated into it (see
                # _effective_tool_retry_policy) rather than run as a second,
                # independent budget in different units.
                retry_policy = self._effective_tool_retry_policy(function_name)
                max_attempts = retry_policy.max_attempts

                result = None
                last_exception = None
                runs = [0]  # body runs of this call, counted by both loops

                # max_attempts is the total number of tool-body runs.
                for attempt in range(1, max_attempts + 1):
                    if self._turn_is_over():
                        result = self._tool_not_started(function_name)
                        break
                    try:
                        # P8/G11: Apply tool timeout if configured
                        tool_timeout = tool_limit(getattr(self, '_tool_timeout', None))
                        if tool_timeout and tool_timeout > 0:
                            # Guard the sink so a tool that keeps running after a
                            # timeout (future.cancel() cannot stop a started thread)
                            # can no longer emit progress once the result is decided.
                            _attempt_sink = _progress_sink
                            _progress_active = None
                            if _progress_sink is not None:
                                _progress_active = threading.Event()
                                _progress_active.set()

                                def _attempt_sink(_event, _src=_progress_sink, _flag=_progress_active):  # noqa: ANN001
                                    if _flag.is_set():
                                        _src(_event)

                            # Activate the progress channel BEFORE copy_context so the
                            # sink propagates into the executor thread via contextvars.
                            with tool_progress_channel(_attempt_sink):
                                # Use copy_context to preserve injection context in executor thread
                                from .chat_mixin import _stop_scope
                                abandoned = abandoned_stop()
                                with _stop_scope(abandoned):
                                    ctx = contextvars.copy_context()
                                started = threading.Event()

                                def execute_with_context():
                                    started.set()
                                    with with_injection_context(state):
                                        return self._execute_within_budget(function_name, arguments, runs)

                                # Use reusable executor to prevent resource leaks
                                future, executor, orphaned = self._submit_to_tool_pool(ctx.run, execute_with_context)
                                if future is None:
                                    logger.warning(
                                        f"Tool worker pool exhausted; refusing to queue '{function_name}' "
                                        f"behind {orphaned} hung tool call(s)."
                                    )
                                    result = {
                                        "error": (
                                            f"Tool worker pool exhausted: {orphaned} earlier tool call(s) "
                                            f"are still running past their timeout. Refusing to queue "
                                            f"'{function_name}'."
                                        ),
                                        "tool_pool_exhausted": True,
                                    }
                                    break
                                try:
                                    # Charge tool_timeout from when the body starts,
                                    # not from submit, so time spent queued for a
                                    # worker never times out a healthy tool. The
                                    # queue wait is itself bounded by tool_timeout
                                    # so a pool stuck behind hung workers still fails.
                                    if not started.wait(timeout=tool_timeout):
                                        raise concurrent.futures.TimeoutError()
                                    # The turn's limit went on during that wait.
                                    result = future.result(
                                        timeout=tool_limit(getattr(self, '_tool_timeout', None)))
                                except concurrent.futures.TimeoutError:
                                    abandoned.set()  # first: a late approval must see it
                                    if _progress_active is not None:
                                        _progress_active.clear()
                                    future.cancel()
                                    logger.warning(f"Tool {function_name} timed out after {tool_timeout}s")
                                    # Tag as an OUTER wall-clock timeout: unlike an
                                    # inner-loop timeout (already retried to
                                    # exhaustion), the body ran once here and the
                                    # inner budget never saw it, so this one still
                                    # earns an outer retry pass under the single budget.
                                    result = {"error": f"Tool timed out after {tool_timeout}s", "timeout": True, "_outer_timeout": True}
                                    self._retire_tool_executor(executor)
                                except KeyboardInterrupt:
                                    abandoned.set()  # first: a late approval must see it
                                    if _progress_active is not None:
                                        _progress_active.clear()
                                    future.cancel()
                                    self._retire_tool_executor(executor)
                                    raise
                                finally:
                                    # As without a limit, the same call is not asked about again.
                                    from ..approval import get_approval_registry
                                    get_approval_registry().adopt_approvals(ctx)
                        else:
                            with tool_progress_channel(_progress_sink), with_injection_context(state):
                                result = self._execute_within_budget(function_name, arguments, runs)
                        
                        # Check if the result indicates a retryable error
                        if isinstance(result, dict) and result.get("error"):
                            # Approval/permission/policy/guardrail denials are
                            # legitimate non-retryable outcomes: stop immediately.
                            # So is an open circuit breaker: it recovers after a
                            # minute, not within this call's retries.
                            if result.get("approval_denied") or result.get("permission_denied") or result.get("approval_error") or result.get("policy_denied") or result.get("guardrail_denied") or result.get("circuit_open"):
                                result.pop("_praison_retryable", None)  # private, see below
                                break
                            # ONE budget: the inner loop
                            # (_execute_tool_with_circuit_breaker) already retries
                            # its retry_on error types (timeout/rate_limit/
                            # connection_error) to exhaustion before returning here,
                            # so re-escalating them as retryable would restart the
                            # whole inner budget on every outer attempt and run the
                            # tool up to max_attempts² times.
                            error_type = self._classify_error_type(result, None)
                            inner_policy = self._get_tool_retry_policy(function_name)
                            # Only escalate to an outer retry pass when the failure is
                            # a transient the inner loop did NOT already re-drive:
                            #   • _outer_timeout — this loop's own wall-clock guard
                            #     tripped; the body ran once and the inner budget
                            #     never saw it. BUT the timed-out body is still
                            #     running in an orphaned thread (future.cancel() is
                            #     a no-op once started), so retrying a mutating tool
                            #     would duplicate its side effects. Only re-drive it
                            #     when the tool is known idempotent/read-only.
                            #   • _praison_retryable — a raised exception was flattened
                            #     into this error dict (see _execute_tool_impl); honour
                            #     that verdict, but ONLY for error types the inner loop
                            #     does not itself retry, or inner×outer would run the
                            #     body max_attempts² times.
                            # A plain error dict the tool body *returned* carries no tag
                            # — it is the tool's own reported outcome, not a transient
                            # the framework must re-drive. The body already ran to
                            # completion, so re-running it would duplicate its side
                            # effects (charge money, send a message, write a row) for a
                            # decision the tool already made. If a user genuinely wants
                            # such an outcome retried, its error type belongs in the
                            # RetryPolicy.retry_on the inner loop honours — not a word
                            # in the tool's own payload. Surface it once.
                            is_retryable = bool(
                                (result.get("_outer_timeout")
                                    and self._is_tool_idempotent(function_name))
                                or (result.get("_praison_retryable") is True
                                    and error_type not in inner_policy.retry_on | (
                                        frozenset() if isinstance(result, _AskedRetryError) else _RETRY_ON_KINDS)
                                    # nor for a timeout or connection failure that
                                    # retry_on does not name, whatever its text says
                                    and getattr(result, "kind", None) in (None, *inner_policy.retry_on)
                                    # The body already ran and may have completed
                                    # its side effect before raising. Honour an
                                    # explicit non-idempotent declaration here, as
                                    # the _outer_timeout clause above already does.
                                    and not self._tool_declares_not_idempotent(function_name))
                            )
                            # NOTE: an unknown tool is deliberately NOT escalated
                            # here. GHSA-gmjg-hv98-qggq's regression tests in
                            # tests/unit/agent/test_tool_resolution_boundary.py
                            # pin the contract that execute_tool returns None or
                            # an error dict for an unresolved name rather than
                            # raising, and the self-repair feature depends on it:
                            # the corrective dict (with its "Did you mean" hint
                            # and the tool inventory) is fed back so the model
                            # can retry with a real tool name. Raising would
                            # abort the run and make repair impossible.
                            # Strip the private control-plane tag before it can reach
                            # the model or be re-surfaced as the tool's payload.
                            result.pop("_praison_retryable", None)
                            # D-03: an error is retried only while it is transient
                            # and attempts remain; otherwise it falls through to
                            # ``break`` and reaches the model once. That includes a
                            # time limit that an idempotent tool misses every time.
                            if is_retryable and max(attempt, runs[0]) < max_attempts:
                                raise self._turn_error(
                                    result.get("error", f"Tool '{function_name}' failed"), function_name)
                            # A plain tool-authored {"error": ...} with none of the
                            # transient/denial markers and no raised-exception tag is
                            # the tool's own documented way of *returning* a
                            # recoverable failure (see tools/shell_tools.py and the
                            # other bundled tools). It is the tool's answer, not a
                            # framework-level crash — hand it back as a normal tool
                            # result so the LLM can see it and self-correct, instead
                            # of aborting the whole run.
                            break
                        else:
                            # Success path - return the result
                            break
                            
                    except ToolExecutionError as e:
                        last_exception = e
                        # Only retry if the error is marked as retryable and the
                        # policy still has attempts left.
                        if not e.is_retryable or max(attempt, runs[0]) >= max_attempts:
                            raise e

                        # Calculate delay for exponential backoff (policy owns it)
                        delay = retry_policy.get_delay_ms(attempt - 1) / 1000.0
                        logger.warning(
                            f"Tool {function_name} failed (attempt {attempt}/{max_attempts}): {e}. "
                            f"Retrying in {delay:.2f}s..."
                        )
                        self._wait_in_turn(delay)
                        
                    except Exception as e:
                        # Wrap unexpected exceptions in ToolExecutionError
                        # Most tool errors are considered retryable unless they're programming errors
                        is_retryable = not isinstance(e, (ValueError, TypeError, AttributeError))
                        tool_error = self._turn_error(
                            f"Tool '{function_name}' failed: {e}", function_name, is_retryable)
                        last_exception = tool_error

                        if not is_retryable or max(attempt, runs[0]) >= max_attempts:
                            raise tool_error from e

                        # Calculate delay for exponential backoff (policy owns it)
                        delay = retry_policy.get_delay_ms(attempt - 1) / 1000.0
                        logger.warning(
                            f"Tool {function_name} failed (attempt {attempt}/{max_attempts}): {e}. "
                            f"Retrying in {delay:.2f}s..."
                        )
                        self._wait_in_turn(delay)
            
            # A tool can complete successfully without a return value. Capture
            # that before a guardrail or hook can redact a result to None.
            tool_returned_none = result is None

            # Tool-result guardrail gate (protocol-driven). Runs on the raw
            # result before any middleware/trust-wrapping/hooks so a guardrail
            # can inspect or redact unsafe tool output (a leaked secret, a
            # prompt-injection payload) before it re-enters the LLM context.
            # Fail-closed. Zero overhead when unset. These steps go by the tool that
            # ran, as in execute_tool_async(): ``WebSearch`` runs ``web_search``.
            ran_name = self._canonical_tool_name(function_name)
            result = self._apply_tool_result_guardrails(ran_name, result)

            # Apply runtime-scoped middleware normalization BEFORE hooks fire
            # Plugin harnesses can register middleware to normalize vendor-specific results
            runtime_id = getattr(self, '_runtime_id', 'praisonai')  # Default to native runtime
            normalized_result = None  # Track normalized result for hooks
            if runtime_id != 'praisonai':  # Skip for native runtime to avoid allocation
                try:
                    from ..runtime import get_middleware, MiddlewareContext
                    middleware = get_middleware(runtime_id)
                    
                    # Only allocate context and normalize if not using default pass-through
                    if middleware.runtime_id != 'praisonai':
                        mw_ctx = MiddlewareContext(
                            tool_name=function_name,
                            runtime_id=runtime_id,
                            agent_id=self.name,
                            session_id=getattr(self, '_session_id', None),
                            execution_time_ms=(_time.time() - _tool_start_time) * 1000,
                            metadata={'original_result_type': type(result).__name__}
                        )
                        
                        normalized_result = middleware.normalize(result, function_name, mw_ctx)
                        
                        # Handle error cases by propagating error message as result
                        if not normalized_result.success and normalized_result.error_message:
                            # For failed tools, include error context in the result
                            result = f"Tool Error: {normalized_result.error_message}"
                        else:
                            # For successful tools, use the normalized content
                            result = normalized_result.content
                        
                        logger.debug(f"Applied runtime middleware for {runtime_id}: {function_name}")
                except ImportError:
                    # Runtime middleware not available - continue without normalization
                    logger.debug("Runtime middleware not available, skipping normalization")
                except Exception as e:
                    # Don't let middleware failures break tool execution
                    logger.warning(f"Runtime middleware failed for {runtime_id}: {e}")
            
            # Detect multimodal tool results (images/files) BEFORE any trust
            # wrapping or truncation mutates/stringifies them. Multimodal results
            # are returned as-is so the message-building layer can emit
            # model-visible image parts via format_tool_result_messages().
            _is_multimodal_result = _normalize_multimodal_result(result) is not None

            # Context economy: if the tool declared a compact, model-facing view
            # (ToolResult.model_output, or a to_model_output(result) hook on the
            # @tool/BaseTool), resolve it now while the FULL result is still
            # intact for tracing/hooks/display below. The compact view is only
            # swapped in at the very end, right before the string returned to
            # the model is built, so downstream consumers keep the full payload.
            _model_facing_override = None
            if not _is_multimodal_result:
                _model_facing_override = self._resolve_model_facing_result(ran_name, result)

            # Apply prompt injection protection for external tools
            # Zero-cost for trusted tools, wraps external content in security markers
            if not _is_multimodal_result:
                try:
                    from ..tools.trust import wrap_if_external
                    result = wrap_if_external(ran_name, result)
                    # The compact, model-facing view is untrusted external
                    # content too when the producing tool is external, so it
                    # MUST pass through the same prompt-injection fence before
                    # it can reach the model. Resolving it above (pre-fence)
                    # kept the full payload intact for hooks/tracing; fence the
                    # override here so it never bypasses the security markers.
                    if _model_facing_override is not None:
                        _model_facing_override = wrap_if_external(ran_name, _model_facing_override)
                except Exception:
                    # Trust module unavailable (partial/broken install) must not
                    # abort tool execution; fall through with the raw result.
                    logger.debug("Could not fence the model-facing view of %r", function_name, exc_info=True)
            
            # Apply tool output truncation to prevent context overflow
            # Uses context manager budget if enabled, otherwise applies default limit.
            # Preserve any intact A2UI surface before truncation cuts oversized dicts.
            _a2ui_payload = None
            if result and not _is_multimodal_result:
                _pre_trunc = result
                result = self._truncate_tool_result(ran_name, result, tool_call_id)
                if result is not _pre_trunc:
                    _a2ui_payload = _extract_a2ui_payload(_pre_trunc)
            
            _end_trace(result)

            # Trigger AFTER_TOOL hook. The stream gets the result after it: a hook may block or redact it.
            from ..hooks import HookEvent, AfterToolInput
            
            # The failure an AFTER_TOOL hook is told about, as in execute_tool_async()
            tool_error = _tool_error(result)
            if normalized_result is not None and not normalized_result.success:
                tool_error = normalized_result.error_message or tool_error

            # Context economy: ``result`` stays the FULL output through the
            # AFTER_TOOL hook, result-aware loop detection, and the loop guard
            # (below), so those channels keep seeing real, changing outcomes.
            # A tool-declared compact model-facing view (if any) is only swapped
            # in at the very end, right before ``return``, purely to shrink what
            # the LLM sees. No override => behaviour is unchanged. Model-facing
            # annotations added below (AFTER_TOOL additional_context, loop-guard
            # notices) are collected here so they can be re-applied to the
            # compact view and therefore always reach the model.
            _model_facing_annotations = []

            # Only build the input if an AFTER_TOOL hook is actually registered
            if self._hook_runner.registry.has_hooks(HookEvent.AFTER_TOOL):
                after_tool_input = AfterToolInput(
                    session_id=getattr(self, '_session_id', 'default'),
                    cwd=os.getcwd(),
                    event_name=HookEvent.AFTER_TOOL,
                    timestamp=str(_time.time()),
                    agent_name=self.name,
                    tool_name=function_name,
                    tool_input=arguments,
                    tool_output=result,
                    tool_error=str(tool_error) if tool_error else None,
                    execution_time_ms=(_time.time() - _tool_start_time) * 1000
                )
                after_tool_results = self._hook_runner.execute_sync(HookEvent.AFTER_TOOL, after_tool_input, target=function_name)

                # Honour a post-tool block: a plugin/hook can deny the result
                # (e.g. secret/PII detected) so the original output never
                # reaches the model. Mirrors the BEFORE_TOOL block path above.
                if self._hook_runner.is_blocked(after_tool_results):
                    reason = self._hook_runner.get_blocking_reason(after_tool_results)
                    logger.warning(f"Tool {function_name} result blocked by AFTER_TOOL hook")
                    reason = reason or f"Result of {function_name} was blocked by security policy."
                    _end_stream(reason)
                    return reason

                # Read back any rewritten/redacted tool_output so a plugin can
                # scrub secrets before the result reaches the model. The bridge
                # mutates ``after_tool_input.tool_output`` in place.
                if getattr(after_tool_input, "tool_output", result) is not result:
                    result = after_tool_input.tool_output
                    _model_facing_override = None  # made from the output the hook replaced
                    _a2ui_payload = None
                _end_stream(result, a2ui=_a2ui_payload)

                # Surface any additional_context returned by AFTER_TOOL hooks
                # back to the model by appending it to the tool result (mirrors
                # the loop-guard injection pattern below). Without this the
                # neutral additional_context channel would be silently dropped.
                extra_context = self._hook_runner.aggregate_context(after_tool_results)
                if extra_context:
                    result = _with_additional_context(result, extra_context)
                    # Mirror any model-facing annotation onto the compact view so
                    # it survives the context-economy swap at the end.
                    _model_facing_annotations.append(extra_context)
            else:
                _end_stream(result, a2ui=_a2ui_payload)
            
            # Back-fill the result hash so the result-aware detector can tell a
            # genuine stall (identical output) from legitimate polling (changing
            # output). This is the key data-fix: fingerprints now include output.
            if hasattr(self, '_ensure_loop_detector'):
                from . import loop_detection as _loop_detection
                _ld_history, _ld_config = self._ensure_loop_detector()
                if _ld_config.enabled:
                    _loop_detection.record_tool_outcome(
                        _ld_history, function_name, arguments, result, _ld_config
                    )

            # G10 fix: Mark progress after successful tool execution
            # This prevents false doom loop detection when tools succeed
            if self._doom_loop_tracker is not None and result is not None:
                is_error = isinstance(result, dict) and result.get('error')
                if not is_error:
                    self._doom_loop_tracker.mark_progress(f"tool:{function_name}")
            
            # Record tool execution in loop guard
            if hasattr(self, '_ensure_loop_guard'):
                loop_guard = self._ensure_loop_guard()
                is_success = (tool_returned_none or result is not None) and not (
                    isinstance(result, dict) and result.get("error")
                )
                loop_guard.record(function_name, arguments, is_success, result=result)
                # Surface the loop-guard decision back to the model on this same
                # iteration. Previously only WARN was injected, so a post-exec
                # BLOCK/HALT (e.g. the call that first reaches a threshold) was
                # silently discarded and only took effect on the next
                # pre-execution check. Injecting block/halt here ensures the stop
                # signal reaches the model immediately without raising mid-turn.
                decision = loop_guard.check(function_name, arguments, is_pre_execution=False)
                if decision.action.value in ("warn", "block", "halt"):
                    result = _with_loop_guard_notice(result, decision)
                    # Ensure the loop-guard notice also reaches the model when a
                    # compact model-facing view replaces ``result`` below.
                    _model_facing_annotations.append(f"[loop-guard] {decision.message}")
            
            # Increment per-turn tool count for no-tool-call detection
            self._autonomy_turn_tool_count = getattr(self, '_autonomy_turn_tool_count', 0) + 1

            # Context economy: now that tracing, hooks, loop detection and the
            # loop guard have all observed the FULL result, swap in the compact,
            # tool-declared model-facing view for the LLM. Re-apply any
            # model-facing annotations so they are never lost. No override =>
            # the full result is returned exactly as before.
            if _model_facing_override is not None:
                result = _model_facing_override
                for _annotation in _model_facing_annotations:
                    if isinstance(result, str):
                        result = f"{result}\n\n{_annotation}"
                    elif isinstance(result, dict):
                        result.setdefault("_additional_context", _annotation)
                    else:
                        result = {"value": result, "_additional_context": _annotation}

            return result
        except BaseException as e:
            # Emit tool call end with error for exceptions that escape the retry loop
            _duration_ms = (_time.time() - _tool_start_time) * 1000
            _trace_emitter.tool_call_end(self.name, function_name, None, _duration_ms, str(e) or type(e).__name__)
            if not _stream_closed and _stream_emitter is not None and _stream_emitter.has_callbacks:
                _stream_emitter.emit(self._tool_stream_event(
                    StreamEventType.TOOL_CALL_END, function_name, arguments, tool_call_id,
                    duration_ms=_duration_ms, error="Tool execution failed",
                ))
            if not isinstance(e, Exception):  # an interrupt, not a failed tool
                raise
            
            # Wrap the exception if it's not already a ToolExecutionError
            if not isinstance(e, ToolExecutionError):
                is_retryable = not isinstance(e, (ValueError, TypeError, AttributeError))
                raise self._turn_error(
                    f"Tool '{function_name}' failed: {e}", function_name, is_retryable) from e
            raise  # Re-raise if already wrapped

    def _build_after_agent_input(self, prompt, response, start_time, tools_used=None):
        """Build the AfterAgentInput payload shared by sync/async hook dispatch.

        Loop-agnostic (no ``await``, no event-loop interaction) so it can be
        reused by both ``_trigger_after_agent_hook`` and
        ``_atrigger_after_agent_hook`` without any async-safety change.
        """
        from ..hooks import HookEvent, AfterAgentInput
        # AfterAgentInput.response is typed/serialized as a string (its
        # to_dict truncates via ``response[:500]``). Structured-output turns
        # (output_pydantic) return a Pydantic instance, so coerce to str here
        # to keep string-only hooks (e.g. command hooks) from crashing while
        # the public chat() return value stays the model.
        return AfterAgentInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=HookEvent.AFTER_AGENT,
            timestamp=str(time.time()),
            agent_name=self.name,
            prompt=prompt if isinstance(prompt, str) else str(prompt),
            response=response if isinstance(response, str) else (str(response) if response else ""),
            tools_used=tools_used or [],
            total_tokens=0,
            execution_time_ms=(time.time() - start_time) * 1000
        )

    def _apply_after_agent_results(self, response, after_agent_input, results, *, update_history=True):
        """Honour AFTER_AGENT hook outcomes on the final response.

        A blocking hook/plugin (``GuardrailBlocked`` / ``PluginDecision.deny``)
        replaces the returned value with a visible refusal marker, mirroring
        the BEFORE_LLM block. Otherwise a string rewrite (e.g. PII redaction)
        is adopted so it actually reaches the caller. The matching in-memory
        assistant turn is updated by default, so later turns and auto-memory
        never see the withheld or unredacted text. Set update_history=False
        for an outcome whose turn recorded no assistant message.
        Interaction callbacks, verbose display and session/DB persistence run
        earlier and are not gated here.
        """
        if self._hook_runner.is_blocked(results):
            reason = self._hook_runner.get_blocking_reason(results) or "Blocked by hook"
            logger.warning(f"Agent {self.name} response blocked by AFTER_AGENT hook: {reason}")
            final = f"[Response blocked by hook: {reason}]"
        elif isinstance(response, str) and isinstance(after_agent_input.response, str):
            final = after_agent_input.response
        else:
            return response
        if update_history and final != response and isinstance(response, str):
            # Prefer this turn's own messages (by identity) so a concurrent
            # turn with identical text is never touched; fall back to a
            # content match over shared history for untracked callers.
            from .memory_mixin import _active_turn_owned
            owned = _active_turn_owned.get() or []
            with self._history_lock:
                for candidates in (owned, self.chat_history):
                    msg = next((m for m in reversed(candidates)
                                if isinstance(m, dict) and m.get("role") == "assistant"
                                and m.get("content") == response), None)
                    if msg is not None:
                        msg["content"] = final
                        break
        return final

    def _turn_outcome(self):
        """Use the guardrail's verdict, not the wording of a possible model reply."""
        turn = _active_turn_cancel.get()
        return turn[2] if turn and turn[0] is self and len(turn) > 2 else {}

    def _after_agent_side_effects(self, prompt, response, *, process_auto_memory=True, defer_nudge_save=False):
        """Run loop-agnostic after-agent side effects (no ``await`` inside).

        Covers auto-memory extraction, auto-learning extraction, and the
        periodic learning nudge. Skill-review and hook dispatch remain in the
        respective sync/async public methods because they differ on the async
        boundary.
        """
        # Auto-memory extraction (opt-in via MemoryConfig(auto_memory=True))
        if response and process_auto_memory and not self._turn_outcome().get("notice"):
            prompt_str = without_events(self, _memory_prompt_text(prompt))
            if getattr(self, "_auto_memory", False):
                self._process_auto_memory(prompt_str, str(response))
            # Persist the raw turn whenever memory is enabled so a later Agent
            # sharing the same store (e.g. memory={"user_id": uid}) can recall it.
            # Runs even with auto_memory on: the pattern extractor is best-effort
            # and misses arbitrary facts (e.g. "codename ORANGE-PANDA"), so it
            # must augment — not replace — durable turn storage. Without this,
            # cross-instance recall silently returned empty (issues #5595, #5667).
            # No-op when _memory_instance is None.
            self._persist_memory_turn(prompt_str, str(response))

        # Auto-learning extraction (opt-in via LearnConfig(mode=LearnMode.AGENTIC))
        self._process_auto_learning()

        # Periodic nudge (opt-in via LearnConfig(nudge_interval>0)).
        # Appends a system note to chat_history so it is visible on the NEXT
        # LLM call — encourages the agent to persist non-trivial procedures
        # as skills/memory. No-op when nudge_interval=0 (default).
        try:
            nudge = self._maybe_emit_nudge(prompt if isinstance(prompt, str) else str(prompt))
            if nudge and hasattr(self, "chat_history") and isinstance(self.chat_history, list):
                note = {"role": "system", "content": nudge.strip()}
                self._append_to_chat_history(note)
                if self._db is None and self.auto_save and self.auto_save == self._session_id:
                    # A later streamed turn can advance the shared cursor before
                    # the next autosave. Persist the note with the completed turn.
                    if defer_nudge_save:
                        return note
                    self._persist_messages([note])
        except Exception as e:
            # Log learning nudge failures for debugging
            logger.warning("Learning nudge generation failed: %s", e, exc_info=True)

    def _trigger_after_agent_hook(self, prompt, response, start_time, tools_used=None):
        """Trigger AFTER_AGENT hook and return response."""
        # During a guarded skill-review turn, skip the entire after-agent
        # side-effect pipeline (hooks, auto-memory, auto-learning, nudge,
        # skill-review). The review turn is internal and must not re-fire
        # these effects or recurse into another review.
        if getattr(self, "_in_skill_review", False):
            return response
        # Default tools_used from the per-turn buffer when the caller did not
        # pass it explicitly (issue #3037). Chat paths return without wiring
        # tools_used, so without this the review policy always sees an empty
        # list and never runs. Consume the buffer so the next turn starts clean.
        if tools_used is None:
            tools_used = self._drain_turn_tools()
        else:
            self._drain_turn_tools()
        # Trigger AFTER_AGENT hook (only build the input if a hook is actually registered)
        from ..hooks import HookEvent
        if self._hook_runner.registry.has_hooks(HookEvent.AFTER_AGENT):
            after_agent_input = self._build_after_agent_input(prompt, response, start_time, tools_used)
            results = self._hook_runner.execute_sync(HookEvent.AFTER_AGENT, after_agent_input)
            response = self._apply_after_agent_results(response, after_agent_input, results)

        self._after_agent_side_effects(prompt, response)

        # Autonomous skill self-improvement loop (opt-in via self_improve=True).
        # Runs a guarded review pass restricted to skill_manage. No-op when
        # disabled or already inside a review (re-entrancy guarded). In
        # "background" mode (self_improve="background") the extra LLM review
        # turn is deferred to the core background runner so the reply is not
        # gated on it (issue #2985).
        try:
            run_review = getattr(self, "_run_skill_review", None)
            if run_review is not None:
                self._dispatch_skill_review(run_review, prompt, response, tools_used)
        except Exception as e:
            logger.warning(
                "Skill self-improvement review failed for agent=%s session_id=%s; "
                "set self_improve=False to disable this best-effort pass. error=%s",
                getattr(self, "name", None),
                getattr(self, "_session_id", None),
                e,
                exc_info=True,
            )

        return response

    def _dispatch_skill_review(self, run_review, prompt, response, tools_used):
        """Run the guarded skill review inline or in the background per mode.

        Central routing so the sync and async after-agent paths stay in
        lock-step. When ``self._self_improve_mode == "background"`` the review
        (a full extra LLM turn) is enqueued on the core background runner via
        the mixin's :meth:`_schedule_self_improvement`; otherwise it runs
        inline exactly as before (default, backward compatible).
        """
        if getattr(self, "_self_improve_mode", "inline") == "background":
            schedule = getattr(self, "_schedule_self_improvement", None)
            if schedule is not None:
                schedule(lambda: run_review(prompt, response, tools_used))
                return
        run_review(prompt, response, tools_used)

    async def _atrigger_after_agent_hook(self, prompt, response, start_time, tools_used=None):
        """Async version: Trigger AFTER_AGENT hook and return response."""
        # During a guarded skill-review turn, skip the entire after-agent
        # side-effect pipeline (see sync variant for rationale).
        if getattr(self, "_in_skill_review", False):
            return response
        # Default tools_used from the per-turn buffer when the caller did not
        # pass it explicitly (issue #3037); mirrors the sync path.
        if tools_used is None:
            tools_used = self._drain_turn_tools()
        else:
            self._drain_turn_tools()
        # Trigger AFTER_AGENT hook (only build the input if a hook is actually registered)
        from ..hooks import HookEvent
        if self._hook_runner.registry.has_hooks(HookEvent.AFTER_AGENT):
            after_agent_input = self._build_after_agent_input(prompt, response, start_time, tools_used)
            results = await self._hook_runner.execute(HookEvent.AFTER_AGENT, after_agent_input)
            response = self._apply_after_agent_results(response, after_agent_input, results)

        if response and getattr(self, '_memory_instance', None) and not self._turn_outcome().get("notice"):
            prompt_str = without_events(self, _memory_prompt_text(prompt))
            if getattr(self, '_auto_memory', False):
                await asyncio.to_thread(self._process_auto_memory, prompt_str, str(response))
            else:
                await asyncio.to_thread(self._persist_memory_turn, prompt_str, str(response))
        pending_nudge = self._after_agent_side_effects(
            prompt, response, process_auto_memory=False, defer_nudge_save=True,
        )
        if pending_nudge is not None:
            await asyncio.to_thread(self._persist_messages, [pending_nudge])

        # Autonomous skill self-improvement loop (opt-in via self_improve=True).
        # In "background" mode the review runs off the hot path on the core
        # background runner (issue #2985); otherwise it is awaited inline.
        try:
            if getattr(self, "_self_improve_mode", "inline") == "background":
                run_review = getattr(self, "_run_skill_review", None)
                schedule = getattr(self, "_schedule_self_improvement", None)
                if run_review is not None and schedule is not None:
                    schedule(lambda: run_review(prompt, response, tools_used))
                elif run_review is not None:
                    run_review(prompt, response, tools_used)
            else:
                arun_review = getattr(self, "_arun_skill_review", None)
                if arun_review is not None:
                    await arun_review(prompt, response, tools_used)
        except Exception as e:
            logger.warning(
                "Skill self-improvement review failed for agent=%s session_id=%s; "
                "set self_improve=False to disable this best-effort pass. error=%s",
                getattr(self, "name", None),
                getattr(self, "_session_id", None),
                e,
                exc_info=True,
            )

        return response

    def _calculate_llm_cost(self, prompt_tokens: int, completion_tokens: int, response: any = None, model: Optional[str] = None) -> float:
        """Calculate estimated cost for LLM call.
        
        Uses litellm for accurate pricing (1000+ models) when available,
        falls back to built-in pricing table otherwise.
        
        Args:
            prompt_tokens: Number of tokens in the prompt
            completion_tokens: Number of tokens in the completion
            response: Optional LLM response object for more accurate cost calculation
            model: Model that answered (e.g. a fallback model); defaults to ``self.llm``
            
        Returns:
            Estimated cost in USD
        """
        from praisonaiagents.utils.cost_utils import calculate_llm_cost
        return calculate_llm_cost(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model or self.llm,
            response=response,
        )

    DEFAULT_OUTPUT_RESERVATION_TOKENS = 1024

    def _estimate_min_call_cost(self, messages, max_tokens=None) -> float:
        return self._estimate_model_min_call_cost(messages, max_tokens)

    def _estimate_model_min_call_cost(self, messages, max_tokens=None, *, model=None) -> float:
        """Estimate the minimum cost of an upcoming LLM call before dispatch.

        Uses the known input size (messages) plus an output-token reservation
        so the budget can be enforced as a hard pre-call ceiling. When the agent
        has no ``max_tokens`` configured, a conservative default reservation
        (``DEFAULT_OUTPUT_RESERVATION_TOKENS``) is used so a small prompt with a
        large provider-default response cannot trivially bypass the guard and
        then overshoot the cap. Input tokens are approximated as ~4 characters
        per token, matching the rest of the codebase.

        Note: This is intentionally a *minimum* estimate. It counts message
        content only and does not include tool-schema tokens, so a tool-heavy
        request may still cost more than estimated; the reactive post-call
        accounting remains the backstop for that case.

        Args:
            messages: The messages that will be sent to the LLM.
            max_tokens: Optional output-token reservation. Falls back to
                ``DEFAULT_OUTPUT_RESERVATION_TOKENS`` when not provided.

        Returns:
            Estimated minimum cost in USD for the call.
        """
        texts = []
        if messages:
            for _msg in messages:
                _content = _msg.get("content") if isinstance(_msg, dict) else None
                if isinstance(_content, str):
                    texts.append(_content)
                elif isinstance(_content, list):
                    for _part in _content:
                        if isinstance(_part, dict):
                            _text = _part.get("text")
                            if isinstance(_text, str):
                                texts.append(_text)
                elif _content is not None:
                    texts.append(str(_content))

        from ..context.tokens import estimate_tokens_heuristic
        prompt_text = "".join(texts)
        prompt_chars = len(prompt_text)
        prompt_tokens = estimate_tokens_heuristic(prompt_text)
        if max_tokens:
            completion_tokens = int(max_tokens)
        elif prompt_chars > 0:
            completion_tokens = self.DEFAULT_OUTPUT_RESERVATION_TOKENS
        else:
            completion_tokens = 0
        if model is None:
            return self._calculate_llm_cost(prompt_tokens, completion_tokens)
        return self._calculate_llm_cost(prompt_tokens, completion_tokens, model=model)

    def _truncate_dict_fields(self, data: dict, tool_name: str, max_field_chars: int = None, tool_call_id: str = None) -> dict:
        """Truncate large string fields in a dict to prevent context overflow."""
        if max_field_chars is None:
            # Use tool budget from context manager (default 5000 tokens * 4 chars/token = 20000 chars)
            max_tokens = self.context_manager.get_tool_budget(tool_name) if self.context_manager else 5000
            max_field_chars = max_tokens * 4
        
        result = {}
        for key, value in data.items():
            if isinstance(value, str) and len(value) > max_field_chars:
                # Smart truncate large string fields preserving head and tail
                head_limit = int(max_field_chars * 0.8)
                tail_limit = int(max_field_chars * 0.15)
                head = value[:head_limit]
                tail = value[-tail_limit:] if tail_limit > 0 else ""
                truncated = f"{head}\n...[{len(value):,} chars, showing first/last portions]...\n{tail}"
                
                # Store full field value for later retrieval
                try:
                    from ..runtime.tool_output_store import get_tool_output_store
                    from uuid import uuid4
                    store = get_tool_output_store(getattr(self, '_current_run_id', None))
                    # Add unique suffix to prevent collisions with repeated keys
                    unique_suffix = uuid4().hex[:8]
                    field_call_id = f"{tool_call_id}_{key}_{unique_suffix}" if tool_call_id else f"{tool_name}_{key}_{unique_suffix}"
                    metadata = store.store(f"{tool_name}.{key}", value, call_id=field_call_id)
                    if metadata:
                        truncated = store.format_reference(metadata, truncated)
                        logger.debug(f"Stored full {tool_name}.{key} field ({len(value)} bytes) at {metadata.get('path')}")
                except Exception as e:
                    logger.debug(f"Failed to store dict field: {e}")
                
                result[key] = truncated
                logger.debug(f"Smart truncated field '{key}' from {len(value)} to ~{max_field_chars} chars")
            elif isinstance(value, dict):
                result[key] = self._truncate_dict_fields(value, tool_name, max_field_chars, tool_call_id)
            elif isinstance(value, list):
                result[key] = [
                    self._truncate_dict_fields(item, tool_name, max_field_chars, tool_call_id) if isinstance(item, dict)
                    else (self._smart_truncate_str(item, max_field_chars) if isinstance(item, str) and len(item) > max_field_chars else item)
                    for item in value
                ]
            else:
                result[key] = value
        return result

    def _smart_truncate_str(self, text: str, max_chars: int) -> str:
        """Smart truncate a string preserving head and tail."""
        if len(text) <= max_chars:
            return text
        head_limit = int(max_chars * 0.8)
        tail_limit = int(max_chars * 0.15)
        head = text[:head_limit]
        tail = text[-tail_limit:] if tail_limit > 0 else ""
        return f"{head}\n...[{len(text):,} chars, showing first/last portions]...\n{tail}"

    def _resolve_approval_decision(self, tool_name: str, tool_args: dict, is_async: bool = False, sticky: bool = True):
        """Shared approval logic for both sync and async paths.
        
        Args:
            tool_name: Name of the tool to check approval for
            tool_args: Arguments to pass to the tool
            is_async: Whether this is called from async context
            sticky: Whether an earlier answer for the same arguments may be reused
            
        Returns:
            ApprovalDecision or coroutine: The approval decision (sync) or coroutine (async)
        """
        from ..approval import get_approval_registry
        from ..approval.protocols import ApprovalRequest, ApprovalDecision
        from ..approval.registry import DEFAULT_DANGEROUS_TOOLS
        from ..approval.utils import approved_arguments
        from ..permissions.rules import PermissionAction, PermissionMode
        from ..tools import get_registry as get_tool_registry

        # PermissionMode / PermissionManager gate. This must run *before* the
        # backend/registry approval logic so an explicit ``ask`` rule actually
        # prompts, a ``deny`` rejects, ``PermissionMode.BYPASS`` short-circuits
        # to always-allow, and ``PLAN``/``DONT_ASK`` deny as documented.
        mode_decision = self._resolve_permission_mode_decision(
            tool_name, is_async=is_async, arguments=tool_args
        )
        if mode_decision is not None:
            return mode_decision
        # This check uses up a one-time approval, so its answer counts even where an
        # earlier look at the rules still saw the approval.
        asking: list = []
        rule_action = self._permission_manager_restriction(tool_name, tool_args, asking=asking)
        if rule_action == PermissionAction.DENY or (
                rule_action and getattr(self, "_permission_mode", None) == PermissionMode.DONT_ASK):
            refusal = ApprovalDecision(approved=False, reason=f"'{tool_name}' is not allowed by a permission rule")
            if is_async:
                async def _refused():
                    return refusal
                return _refused()
            return refusal
        manager_forces_approval = rule_action is not None
        mcp_risk = self._mcp_tool_approval_risk(tool_name)
        action_risk = None if mcp_risk else self._action_approval_risk(tool_name, tool_args)
        own_name_risk = _server_name_risk(self, tool_name)

        backend = getattr(self, '_approval_backend', None)
        own_scope = scope_id = getattr(self, '_approval_scope_id', None) or getattr(self, 'name', None)
        if asking and self not in asking and (
                backend is None or getattr(backend, "attached_by_default", False) is True
        ) and get_approval_registry()._configured_backend(getattr(self, "name", None)) is None:
            # Nobody was named to answer for this agent: ask whom the agent asks whose rule it is.
            # One that approves everything does not answer for the rule of another agent.
            from ..approval.backends import AutoApproveBackend
            owners = asking[::-1]
            owner = next((o for o in owners if not isinstance(o._approval_backend, AutoApproveBackend)), owners[0])
            backend, scope_id = owner._approval_backend, self._scope_with(owner)
        approve_all = getattr(self, '_approve_all_tools', False)
        
        # Check tool trust level if available
        tool_registry = get_tool_registry()
        trust_level = tool_registry.get_trust_level(tool_name)
        
        # A rule of the user answers the default prompt. A backend that was configured,
        # for this agent or in the registry, still decides about the calls it allows.
        if ((backend is None or getattr(backend, "attached_by_default", False) is True)
                and not manager_forces_approval and not mcp_risk and self._user_rules_allow(tool_name, tool_args)):
            configured = get_approval_registry()._configured_backend(getattr(self, "name", None))
            if configured is not None and getattr(configured, "attached_by_default", False) is not True:
                backend = None  # the registry asks the configured one
            else:
                decision = ApprovalDecision(approved=True, reason="Allowed by a permission rule")
                if is_async:
                    async def _allowed():
                        return decision
                    return _allowed()
                return decision
        mcp_risk = mcp_risk or action_risk
        inherited = None
        if getattr(backend, "attached_by_default", False) is True or (backend is None and (
                manager_forces_approval or mcp_risk or own_name_risk
                or get_approval_registry().is_required(tool_name, getattr(self, "name", None)))):
            # Nobody was named to answer for this agent. A call that runs unasked stays so.
            inherited, scope = self._handoff_source_backend()
            if inherited is not None:
                backend, scope_id = inherited, scope
        attempts = _approved_call.get()
        if attempts is not None:
            attempts[_ASKED_BACKEND, tool_name] = backend  # None: the registry asks its own
            attempts[_ANSWER_SCOPE, tool_name] = scope_id

        if backend is not None:
            # Also honour approval requirements registered through the public
            # registry (e.g. a plugin/startup hook marking a custom destructive
            # tool as requiring approval). Without this, the backend path would
            # only gate the built-in DEFAULT_DANGEROUS_TOOLS and silently skip
            # registry-required tools.
            approval_registry = get_approval_registry()
            registry_required = approval_registry.is_required(
                tool_name, getattr(self, 'name', None)
            )
            # Check if tool needs approval based on multiple criteria
            needs_approval = (
                approve_all 
                or tool_name in DEFAULT_DANGEROUS_TOOLS
                or registry_required
                or manager_forces_approval  # explicit PermissionManager ``ask`` rule
                or bool(mcp_risk or own_name_risk)  # MCP tool annotations / per-server approval override
                or (trust_level == "external")  # External tools need approval
            )
            if needs_approval:
                sticky = (sticky and approval_registry._reuses_answers(backend, None)
                          and not approval_registry._handoff_released(scope_id))
                # Consult the registry's standing grants before prompting.
                # This branch used to go straight to the backend, skipping
                # is_env_auto_approve / is_yaml_approved / is_auto_approved /
                # is_already_approved entirely -- and it is the DEFAULT branch,
                # since a bare Agent() on a TTY installs a ConsoleBackend. So
                # PRAISONAI_AUTO_APPROVE=true still prompted (measured: 3 of 3
                # identical calls), a YAML approval was ignored, and an
                # "approve for this session" grant was never remembered.
                agent_name_for_registry = getattr(self, 'name', None)
                grant_scopes = self._grant_scopes(scope_id)
                try:
                    standing_grant = (
                        (approval_registry.is_env_auto_approve()
                         # Rules about other tools do not lift a default denial.
                         and not (getattr(backend, "implied_by_rules", False) is True
                                  and not manager_forces_approval
                                  and not self._is_interactive_session()
                                  and self._resolve_default_deny_set().intersection(
                                      (tool_name, *_server_names(self, tool_name, remote=True)))))
                        or approval_registry.is_yaml_approved(
                            tool_name, asked=bool(manager_forces_approval or mcp_risk or own_name_risk))
                        or approval_registry._skill_grant_covers(tool_name, own_scope)
                        or (sticky and approval_registry.is_already_approved(
                            tool_name, tool_args, scope_id
                        ))
                        # A "[s] this session" grant is stored by reusable
                        # permission target, not by exact arguments, so a later
                        # call with different args (same target, e.g. the same
                        # ``bash:git status *`` prefix) is covered too. Without
                        # this check the attached backend re-prompts for a call
                        # the user already blessed for the session -- the exact
                        # re-prompting this PR set out to stop.
                        or any(approval_registry._is_session_scoped(
                            agent_name_for_registry, tool_name, tool_args, one
                        ) for one in grant_scopes)
                        # "All uses of this tool"; an ``ask`` rule still asks.
                        or (not manager_forces_approval
                            and any(approval_registry.allows_all_uses(tool_name, one) for one in grant_scopes))
                    )
                except Exception:  # noqa: BLE001 - a grant lookup must never
                    # block the call; fall through and ask, which is the safe
                    # direction to fail in.
                    standing_grant = False
                if standing_grant:
                    decision = ApprovalDecision(
                        approved=True,
                        reason="Approved by a standing registry grant",
                    )
                    if is_async:
                        async def _granted():
                            return decision
                        return _granted()
                    return decision

                # Attach a rendered unified diff for file-mutating tools so the
                # reviewer approves the actual change rather than a truncated
                # argument dump. Non-edit tools get no diff (``None``) and keep
                # the existing argument summary.
                from ..approval.utils import build_diff_preview
                diff_preview = build_diff_preview(tool_name, tool_args)
                context = {"diff": diff_preview} if diff_preview else {}
                if manager_forces_approval and inherited is not None:
                    context["ask_rule"] = True  # the backend does not know this rule
                if workspace := _command_workspace(self, tool_name):
                    context["workspace"] = workspace  # where the command starts
                request = ApprovalRequest(
                    tool_name=tool_name,
                    arguments=self._in_declared_order(tool_name, tool_args),
                    risk_level=(
                        approval_registry.get_risk_level(tool_name, getattr(self, 'name', None))
                        or own_name_risk
                        or mcp_risk
                        or DEFAULT_DANGEROUS_TOOLS.get(tool_name, "medium")
                    ),
                    agent_name=getattr(self, 'name', None),
                    context=context,
                    liveness=self._current_turn_liveness(),
                )
                
                # Record a backend decision back into the registry so a
                # "[s] this session" (or "always") grant the user gives at the
                # prompt is remembered -- exactly as the no-backend
                # registry.approve_* path does via _persist_scoped_decision.
                # Without this, the fast-path _is_session_scoped check above can
                # never match, and the user is re-prompted on every matching
                # call for the rest of the run. Best-effort: a bookkeeping error
                # must never change or block the returned decision.
                def _remember(decision):
                    # Live-authority gate: if the originating turn was stopped or
                    # superseded while awaiting the human, drop the resolution
                    # fail-closed. The tool must not run and no durable
                    # session/always grant may be persisted for an abandoned turn.
                    live = getattr(request, "liveness", None)
                    if live is not None:
                        try:
                            still_live = live()
                        except Exception:  # noqa: BLE001 - a liveness probe must
                            # never crash the approval path; treat a failing probe
                            # as live so we fall back to today's behaviour.
                            still_live = True
                        if not still_live:
                            return ApprovalDecision(
                                approved=False,
                                reason="Turn no longer live (stopped or superseded)",
                            )
                    try:
                        if sticky and getattr(decision, "approved", False) is True:
                            if approved_arguments(decision, tool_args) is tool_args:
                                approval_registry.mark_approved(
                                    tool_name, tool_args, agent_name_for_registry, scope_id
                                )
                        approval_registry._persist_scoped_decision(
                            agent_name_for_registry, tool_name, tool_args,
                            decision, scope_id, backend=backend,
                        )
                    except Exception:  # noqa: BLE001 - bookkeeping only
                        logger.debug("Could not persist approval decision for %r", tool_name, exc_info=True)
                    return decision

                if is_async:
                    # Async path - return the coroutine for caller to await
                    cfg_timeout = getattr(self, '_approval_timeout', 0)

                    async def _ask_backend_async():
                        from ..approval.registry import _ask_with_timeout
                        # 0 keeps the backend's own default.
                        decision = await _ask_with_timeout(
                            backend, request, cfg_timeout if cfg_timeout and cfg_timeout > 0 else None)
                        return _remember(decision)

                    return _ask_backend_async()
                else:
                    # Sync path - handle timeout and sync/async backend compatibility.
                    #
                    # The per-call timeout is passed explicitly rather than
                    # mutated onto the (often SHARED) backend object. Mutating
                    # ``backend._timeout`` here leaked between agents that pass
                    # one backend instance: an overlapping call captured the
                    # first agent's temporary value as its "original" and
                    # restored it, leaving the backend permanently wrong.
                    cfg_timeout = getattr(self, '_approval_timeout', 0)

                    # Compute effective timeout from agent configuration.
                    #   None  -> indefinite wait
                    #   > 0   -> explicit per-call timeout
                    #   == 0  -> backend default (or 60s fallback)
                    if cfg_timeout is None:
                        effective_timeout = None
                    elif cfg_timeout > 0:
                        effective_timeout = cfg_timeout
                    else:
                        effective_timeout = getattr(backend, '_timeout', 60)

                    if hasattr(backend, 'request_approval_sync'):
                        # Decide *up front* whether the backend accepts a
                        # ``timeout`` kwarg by inspecting its signature, rather
                        # than calling and catching ``TypeError``. A try/except
                        # would re-invoke the backend when the *user callback*
                        # inside it raised its own ``TypeError`` — duplicating
                        # side effects and masking the real error. Signature
                        # introspection is side-effect free.
                        from ..approval.registry import _accepts_timeout
                        if _accepts_timeout(backend):
                            return _remember(backend.request_approval_sync(
                                request, timeout=effective_timeout
                            ))
                        # Legacy backend whose request_approval_sync has no
                        # timeout kwarg: honour its own default, no mutation of
                        # (often shared) backend state.
                        return _remember(backend.request_approval_sync(request))
                    else:
                        # Use the shared utility to avoid code duplication and handle timeout correctly
                        from ..approval.utils import run_coroutine_safely

                        return _remember(run_coroutine_safely(
                            backend.request_approval(request),
                            timeout=effective_timeout
                        ))
            else:
                if is_async:
                    # For async, wrap the decision in a coroutine
                    async def _async_approval():
                        return ApprovalDecision(approved=True, reason="Not a dangerous tool")
                    return _async_approval()
                else:
                    return ApprovalDecision(approved=True, reason="Not a dangerous tool")
        else:
            # No approval backend configured. An explicit PermissionManager
            # ``ask`` rule must still gate the call. Rather than mutating shared
            # registry state (which leaked onto other agents when this agent had
            # no stable name), pass the intent per-call via ``force`` so the
            # registry prompts for *this* call only without side effects.
            # Skill auto-approval grants are keyed by this agent's unique
            # per-instance scope id (not the display name, which defaults to
            # "Agent" for every unnamed agent), so a skill grant on one agent
            # can never unlock the tool for an unrelated agent in the process.
            auto_approve_scope = getattr(self, '_approval_scope_id', None)
            # A read that rules or the secret-file default gate is refused at once
            # when nobody can answer, instead of waiting for a line on stdin.
            from ..approval.utils import build_permission_target, patch_targets, read_tool_paths
            interactive = (not manager_forces_approval or read_tool_paths(tool_name) is None
                           or tool_name in ("copy_file", "move_file")
                           or self._doom_loop_interactive())
            console = {}
            # Nor does a prompt wait on a silent stdin where the user gave rules, unless
            # a rule set in Python code asks.
            if (interactive and get_approval_registry()._configured_backend(getattr(self, "name", None)) is None
                    and (tool_name in ("copy_file", "move_file")
                         or getattr(self._permission_manager, "host_rule_asks", lambda *_: False)(
                        tool_name, getattr(self, "name", None),
                        build_permission_target(tool_name, tool_args),
                        *patch_targets(tool_name, tool_args, _workspace_root(self))) is True if manager_forces_approval
                        else self._manager_with_user_rules() is not None)):
                from ..approval.backends import ConsoleBackend
                console = {"backend": ConsoleBackend(ready_answers_only=True)}
            # Pass the per-instance scope id as ``scope_id`` too, so the
            # in-memory "this session" grant store is keyed per Agent instance
            # rather than by the display name (every unnamed Agent() defaults to
            # "Agent"). Without this, one worker's human-granted "[s] this
            # session" approval silently unlocks the same tool for a distinct
            # same-named worker. ``self.name`` remains the ``agent_name`` for the
            # name-keyed lookups (per-agent backend, risk level, ask rules,
            # durable "always" persistence).
            if is_async:
                return get_approval_registry().approve_async(
                    getattr(self, 'name', None), tool_name, tool_args,
                    force=manager_forces_approval or bool(mcp_risk or own_name_risk),
                    auto_approve_scope=auto_approve_scope,
                    scope_id=auto_approve_scope,
                    liveness=self._current_turn_liveness(),
                    risk_level=own_name_risk or mcp_risk,
                    interactive=interactive,
                    **console,
                )
            else:
                return get_approval_registry().approve_sync(
                    getattr(self, 'name', None), tool_name, tool_args,
                    force=manager_forces_approval or bool(mcp_risk or own_name_risk),
                    auto_approve_scope=auto_approve_scope,
                    scope_id=auto_approve_scope,
                    liveness=self._current_turn_liveness(),
                    risk_level=own_name_risk or mcp_risk,
                    interactive=interactive,
                    **console,
                    **({} if sticky else {"sticky": False}),
                )

    def _handoff_source_backend(self):
        """The approval backend of the nearest agent that handed over and has one to ask, and the scope of its answers.

        They do not count where another agent hands over, so the scope names both agents. Only
        handoffs that lead to this agent count, not one that it merely runs inside of, as an agent
        used by a tool does. ``(None, None)`` if none has a backend, outside a handoff, and where
        the registry or ``PRAISONAI_AUTO_APPROVE`` answers.
        """
        from .handoff import _handoff_sources_var
        handoffs = _handoff_sources_var.get()
        if not handoffs or handoffs[-1][1] is not self:
            return None, None
        from ..approval import get_approval_registry
        from ..approval.backends import AutoApproveBackend
        registry = get_approval_registry()
        if registry.is_env_auto_approve() or registry._configured_backend(getattr(self, "name", None)) is not None:
            return None, None
        waiting = [self, *(source for source, _ in handoffs)]
        agent = self
        for source, target in reversed(handoffs):
            if target is not agent:
                break
            agent = source
            backend = getattr(source, "_approval_backend", None)
            if backend is None or getattr(backend, "attached_by_default", False) is True:
                backend = registry._configured_backend(getattr(source, "name", None))
            if backend is None or getattr(backend, "attached_by_default", False) is True:
                continue
            # One that approves everything does not answer for another agent. An approver that
            # waits for this very handoff cannot answer.
            approver = getattr(backend, "_approver_agent", None)
            if (isinstance(backend, AutoApproveBackend)
                    or getattr(backend, "permission_mode", None) == "bypass_permissions"
                    or source._is_bypass_mode()
                    or any(approver is one for one in waiting)):
                continue
            return backend, self._scope_with(source)
        return None, None

    def _scope_with(self, other) -> tuple:
        """The scope of the answers that the approver of *other* gives for this agent."""
        return tuple(getattr(one, "_approval_scope_id", None) or getattr(one, "name", None) for one in (self, other))

    def _grant_scopes(self, scope) -> tuple:
        """The scopes whose answers for the session cover a call that is asked about under *scope*.

        What the user allowed this agent itself counts too where the approver of another agent is asked.
        """
        own = getattr(self, "_approval_scope_id", None) or getattr(self, "name", None)
        return (scope,) if scope == own else (scope, own)

    def _in_declared_order(self, tool_name, arguments):
        """*arguments* in the order of the tool's parameters: some rules name the first one."""
        if not isinstance(arguments, dict) or len(arguments) < 2:
            return arguments
        names: list = []
        try:
            agent, tools = _checked_tools.get() or (None, None)  # the tools of this call, if it has its own
            tool = self._find_declared_tool(tool_name, tools) if agent is self and tools is not None else next(
                (t for n, t in self._active_named_tools_for(tool_name)
                 if tool_name in (n, getattr(t, "__name__", None))), None)
            target = getattr(tool, "_signature_target", None)
            if tool is not None:
                names = list(inspect.signature(target() if target else tool).parameters)
        except Exception:  # noqa: BLE001 - the names are put in alphabetical order then
            logger.debug("No readable signature for tool '%s'", tool_name, exc_info=True)
        # The same dict, as an approver may edit the request in place.
        for k in sorted(arguments, key=lambda k: (names.index(k) if k in names else len(names), str(k))):
            arguments[k] = arguments.pop(k)
        return arguments

    def _denied_by_tier(self, tool_name, tool_args, *, every_call=False) -> bool:
        """Whether the tier set at construction refuses this call.

        A user rule that allows the call lifts a default denial, but not a preset
        that was chosen in code (``approval="read_only"``). With *every_call*:
        whether no call at all is allowed, so that the tool need not be offered.
        """
        if not self._perm_deny:
            return False
        names = [tool_name] if tool_name in self._perm_deny else []
        if _suffix_may_be_cut(tool_name) or any(  # cheap: this runs for every tool
                tool_name.endswith(f"_{n}") for n in self._perm_deny):
            names += [n for n in _server_names(self, tool_name) if n in self._perm_deny]
        if not names:
            return False
        defaults = self._resolve_default_deny_set()
        if isinstance(self._approval_config, str) or any(n not in defaults for n in names):
            return True
        if tool_name not in names and not _server_names(self, tool_name, remote=True):
            return False  # the default denials never counted for the own name of a stdio tool
        if not every_call:
            return not self._user_rules_allow(tool_name, tool_args)
        from ..permissions.user_rules import user_rules_approve
        manager = self._manager_with_user_rules() if user_rules_approve() else None
        return manager is None or not manager.user_may_allow(tool_name, getattr(self, "name", None))

    def _manager_with_user_rules(self):
        """The ``PermissionManager``, if the user gave this process rules, else ``None``."""
        manager = getattr(self, "_permission_manager", None)
        if manager is None:
            return None
        from ..permissions import PermissionManager
        return manager if isinstance(manager, PermissionManager) and getattr(manager, "_user_rules", None) else None

    def _user_rules_allow(self, tool_name, tool_args) -> bool:
        """Whether the user's rules allow this call, and no other rule asks about it.

        A rule on the arguments decides before one on the tool's name, which covers
        what no other rule matches: each part of a command, but no secret file and no
        path or ``cwd`` outside the workspace. An ``env`` is not covered, see
        :meth:`PermissionManager.uncovered`. One-time approvals are not used up.
        """
        from ..permissions.user_rules import user_rules_approve
        manager = self._manager_with_user_rules()
        if manager is None or not user_rules_approve():
            return False
        from ..approval.utils import build_permission_target, fold_argument_names
        from ..permissions import PermissionAction
        agent = getattr(self, "name", None)

        try:
            target = build_permission_target(tool_name, tool_args)
            with manager._lock:
                everything = copy.copy(manager)
                everything._approvals = list(manager._approvals)
                workspace = _command_workspace(self, tool_name)
                return all(rules.check_call(
                    tool_name, target, agent, tool_args, workspace).action == PermissionAction.ALLOW
                           for rules in (manager.user_rules_only(), everything))
        except Exception as e:  # noqa: BLE001
            logger.warning("Permission check failed for %s, asking for approval: %s", tool_name, e)
            return False

    def _doom_loop_approved(self, function_name, arguments, verdict) -> bool:
        """Resolve a critical loop verdict through the unified approval pipeline.

        Routes the detected loop as an internal, namespaced ``__doom_loop__``
        permission target so the existing ask/allow/deny machinery (backends,
        ``ON_PERMISSION_ASK``, env/YAML/PermissionManager rules) decides whether
        to continue. Returns ``True`` only on an explicit *allow* (human
        continue, a ``doom_loop=allow`` policy, env/YAML auto-approve); every
        other outcome — deny, timeout, no backend, or any error — returns
        ``False`` so the caller falls back to the historical hard-stop.

        The synthetic target is namespaced (double-underscore) so it can never
        collide with a real agent tool. An explicit ``PermissionManager`` rule
        keyed on the friendly ``doom_loop`` alias is honoured first so a
        configured ``allow``/``deny`` short-circuits before any backend prompt.
        The original call's arguments are folded into a stable fingerprint so an
        approval is scoped to *this* repeated call, not any doom-loop.
        ``force=True`` gates the call even though the target is never executed.
        """
        try:
            from ..approval import get_approval_registry
            from ..approval.registry import DOOM_LOOP_TARGET

            # Honour an explicit PermissionManager allow/deny on the friendly
            # ``doom_loop`` policy alias before consulting a backend, so an
            # Agent-level ``tool:doom_loop=allow`` continues (and ``deny`` stops)
            # without being overridden by the default critical prompt.
            from ..permissions import PermissionAction
            action = self._permission_manager_tool_action("doom_loop")
            if action == PermissionAction.ALLOW:
                return True
            if action == PermissionAction.DENY:
                return False

            registry = get_approval_registry()
            request_args = {
                "tool": function_name,
                "detector": verdict.get("detector"),
                "count": verdict.get("count"),
                # Scope the approval to this exact repeated call so an allow for
                # one looping call cannot silently authorise a different one.
                "args_fingerprint": self._doom_loop_args_fingerprint(
                    function_name, arguments
                ),
            }
            # Key the "this session" grant by the per-instance scope id so a
            # doom-loop continue granted on one worker cannot silently authorise
            # a same-named sibling worker, matching the per-instance scoping used
            # for regular tool approvals above. ``self.name`` stays as agent_name
            # for the name-keyed lookups.
            decision = registry.approve_sync(
                getattr(self, "name", None),
                DOOM_LOOP_TARGET,
                request_args,
                force=True,
                scope_id=getattr(self, "_approval_scope_id", None),
                interactive=self._doom_loop_interactive(),
                **self._doom_loop_backend_kwargs(),
                liveness=self._current_turn_liveness(),
            )
            return getattr(decision, "approved", False) is True
        except Exception as e:  # noqa: BLE001 — fail closed to the block path
            logger.debug(
                "doom_loop approval routing failed for %s (%s); blocking",
                function_name, e,
            )
            return False

    async def _doom_loop_approved_async(self, function_name, arguments, verdict) -> bool:
        """Async twin of :meth:`_doom_loop_approved`.

        Identical decision semantics, but routes the backend prompt through the
        registry's native ``approve_async`` so an async-only or event-loop-bound
        approval backend runs on the *caller's* loop (preserving loop-bound
        resources) instead of the sync bridge's throwaway worker-thread loop.
        Every non-allow outcome — deny, timeout, no backend, or any error —
        returns ``False`` so the caller falls back to the historical hard-stop.
        """
        try:
            from ..approval import get_approval_registry
            from ..approval.registry import DOOM_LOOP_TARGET

            from ..permissions import PermissionAction
            action = self._permission_manager_tool_action("doom_loop")
            if action == PermissionAction.ALLOW:
                return True
            if action == PermissionAction.DENY:
                return False

            registry = get_approval_registry()
            request_args = {
                "tool": function_name,
                "detector": verdict.get("detector"),
                "count": verdict.get("count"),
                "args_fingerprint": self._doom_loop_args_fingerprint(
                    function_name, arguments
                ),
            }
            decision = await registry.approve_async(
                getattr(self, "name", None),
                DOOM_LOOP_TARGET,
                request_args,
                force=True,
                scope_id=getattr(self, "_approval_scope_id", None),
                interactive=self._doom_loop_interactive(),
                **self._doom_loop_backend_kwargs(),
                liveness=self._current_turn_liveness(),
            )
            return getattr(decision, "approved", False) is True
        except Exception as e:  # noqa: BLE001 — fail closed to the block path
            logger.debug(
                "doom_loop async approval routing failed for %s (%s); blocking",
                function_name, e,
            )
            return False

    def _doom_loop_backend_kwargs(self) -> dict:
        """Use the agent backend for this verdict only. Auto-approval does not cover loops."""
        backend = getattr(self, "_approval_backend", None)
        if backend is None:
            return {}
        from ..approval.backends import AutoApproveBackend
        if isinstance(backend, AutoApproveBackend):
            return {}
        timeout = getattr(self, "_approval_timeout", 0)
        if timeout is not None and timeout <= 0:
            return {"backend": backend}  # Keep the backend or registry default.
        return {"backend": backend, "backend_timeout": timeout}

    def _doom_loop_interactive(self) -> bool:
        """Whether a person at a terminal can answer a loop prompt.

        Without one, the registry denies instead of a console prompt that would
        block forever on a non-terminal stdin (pipes, services, CI).
        """
        interactive = getattr(self, "_is_interactive_session", None)
        return True if interactive is None else bool(interactive())

    @staticmethod
    def _doom_loop_args_fingerprint(function_name, arguments) -> str:
        """Stable, immutable fingerprint of the looping (tool, args) pair."""
        try:
            from . import loop_detection as _loop_detection
            return _loop_detection.hash_tool_call(function_name, arguments)
        except Exception:  # noqa: BLE001 — fingerprint is best-effort scoping
            return str(function_name)

    def _permission_manager_tool_action(self, function_name, consume=True, **context):
        """Return the ``PermissionManager`` action for a tool name.

        ``None`` without a manager and when no rule or saved approval applies.
        A manager that cannot answer counts as ``ask``.
        """
        manager = _permission_rules(self)
        resolve = getattr(manager, "resolve_tool_action", None)
        if resolve is None:
            return None
        name = getattr(self, "name", None)
        try:
            options = _class_tool_arguments(resolve, context if consume else {**context, "consume": False})
            if not consume and "consume" not in options and hasattr(manager, "_preview"):  # overridden without it
                return manager._preview(function_name, name, decide=lambda *names: resolve(*names, **options))
            return resolve(function_name, name, **options)
        except Exception as e:  # noqa: BLE001
            from ..permissions import PermissionAction
            logger.warning("Permission check failed for %s, asking for approval: %s", function_name, e)
            return PermissionAction.ASK

    def _permission_manager_read_action(self, function_name, arguments, consume=True):
        """Return the ``PermissionManager`` action for the paths a read tool names.

        ``None`` without a manager, for tools that do not read files, and when
        no rule, saved approval or secret-file default applies.
        """
        call = self._read_call("resolve_read_action", function_name, arguments)
        if call is None:
            return None
        resolve, paths, context = call
        return resolve(paths, getattr(self, "name", None), consume=consume,
                       **self._read_kind(function_name), **context)

    def _read_kind(self, function_name) -> dict:
        """Which rules and defaults ``resolve_read_action`` applies to this tool."""
        from ..approval import get_approval_registry
        from ..approval.utils import reaches_contents
        scope = getattr(self, "_approval_scope_id", None) or getattr(self, "name", None)
        backend = getattr(self, "_approval_backend", None)
        if backend is None or getattr(backend, "attached_by_default", False) is True:
            scope = self._handoff_source_backend()[1] or scope
        return {"read_file": function_name.endswith("read_file"),
                "contents": reaches_contents(function_name),
                "ask_secrets": not any(get_approval_registry().allows_all_uses(function_name, one)
                                       for one in self._grant_scopes(scope))}

    def _read_refusal_hint(self, function_name, arguments) -> str:
        """Name the paths that made a refused read ask and the rules that permit them.

        Empty when the prompt had another cause, which such a rule would not lift.
        """
        try:
            from ..permissions import PermissionAction
            call = self._read_call("resolve_read_action", function_name, arguments)
            name = getattr(self, "name", None)
            if call is None or getattr(self, "_approve_all_tools", False) \
                    or self._permission_manager_tool_action(
                        function_name, consume=False) == PermissionAction.ASK:
                return ""
            resolve, paths, context = call
            kind = {**self._read_kind(function_name), **context, "consume": False}

            def _asking(paths, **options):
                return [p for p in dict.fromkeys(paths)
                        if resolve([p], name, **{**kind, **options}) == PermissionAction.ASK]

            asking = _asking(paths)
            if not asking:
                return ""
            # ``[`` in a file name would start a character set in the rule.
            rules = ", ".join(json.dumps("read:" + p.replace("[", "[[]"), ensure_ascii=False)
                              + ': "allow"' for p in asking)
            order = " before the rule that asks" if _asking(asking, ask_secrets=False) else ""
            return (f". Reading {', '.join(map(repr, asking))} needs approval. "
                    f"To permit it without asking, add this to the permission rules{order}: {rules}")
        except Exception as e:  # noqa: BLE001 - the refusal itself must not change
            logger.debug("could not describe the refusal of %s: %s", function_name, e)
            return ""

    def _read_call(self, method, function_name, arguments):
        """Return a ``PermissionManager`` method, the paths of a read tool call and its context.

        ``None`` without a manager and for tools that do not read files.
        """
        method = getattr(self._deny_manager(), method, None)
        if method is None:
            return None
        from ..approval.utils import build_call_target, read_tool_paths
        root = _reported_by_tool(self, function_name, "read_root")
        root = root() if callable(root) else root
        paths = read_tool_paths(function_name, arguments, root)
        if paths is None:
            return None
        workspace = getattr(getattr(self, "_workspace", None), "root", None) or os.environ.get("PRAISONAI_WORKSPACE")
        return method, paths, {
            "call_targets": (function_name, f"tool:{function_name}",
                             build_call_target(function_name, arguments)),
            # Rules may be written relative to either folder.
            "root": (root, workspace) if root and workspace and str(root) != str(workspace) else workspace or root,
        }

    def _read_filter_for(self, function_name, arguments):
        """Return the check for files that a permitted read tool call finds by itself.

        ``None`` when no rules apply to the call.
        """
        bypass = self._is_bypass_mode()
        call = self._read_call("resolve_read_action" if bypass else "read_filter", function_name, arguments)
        if call is None:
            return None
        build, paths, context = call
        if bypass:
            from ..permissions import PermissionAction
            return lambda path: build([path], getattr(self, "name", None), consume=False,
                                      **context) != PermissionAction.DENY
        return build(paths, getattr(self, "name", None), **context)

    def _permission_manager_restriction(self, function_name, arguments=None, consume=True, asking=None):
        """Return ``ASK`` or ``DENY`` when an explicit rule restricts *function_name*, else ``None``.

        The rules of an agent that shared the tool in a handoff count as well.
        The agents whose rules restrict the call are added to the list *asking*.
        """
        action = self._own_rule_restriction(function_name, arguments, consume)
        if action and asking is not None:
            asking.append(self)
        for source in _tools_shared_with(self):
            if action == "deny":
                break
            # What the source is not asked about by its mode, nobody is.
            if source._is_bypass_mode() or (
                    getattr(source, "_permission_mode", None) == "accept_edits"
                    and self._is_edit_tool(next(iter(_server_names(self, function_name)), function_name))):
                continue
            if by_source := source._own_rule_restriction(function_name, arguments, consume):
                action = by_source
                if asking is not None:
                    asking.append(source)
        return action

    def _own_rule_restriction(self, function_name, arguments=None, consume=True):
        """:meth:`_permission_manager_restriction` by the rules of this agent.

        With *arguments*, a read tool is also gated by the rules on its path
        and by the default ``ask`` for secret files.

        Consults the attached ``PermissionManager`` so a rule with
        ``action="ask"`` actually drives the approval prompt at execution time
        (previously only a hard ``deny`` had any effect). ``allow`` and the "no
        matching rule" default do not restrict. ``consume`` uses up a matching
        one-time approval, for one call only when several run in parallel. An
        error while asking the manager requires approval.
        """
        manager = _permission_rules(self)
        if manager is None:
            return None
        from ..permissions import PermissionAction, PermissionManager
        restricting = (PermissionAction.DENY, PermissionAction.ASK)
        try:
            # Another type of manager looks after its own lock, if it has one.
            with manager._lock if isinstance(manager, PermissionManager) else contextlib.nullcontext():
                # For a read, the check of its paths below uses up one-time approvals.
                is_read = arguments is not None and self._read_call(
                    "resolve_read_action", function_name, arguments) is not None
                context = {}
                if arguments and getattr(manager, "is_call_denied", None):
                    from ..approval.utils import build_permission_target, patch_targets
                    # A copy or move also has its own rules (``copy:<path>``).
                    context["call_target"] = "read:" if is_read and function_name not in (
                        "copy_file", "move_file") else build_permission_target(function_name, arguments)
                    if also := patch_targets(function_name, arguments, _workspace_root(self)):
                        context["also"] = also
                    context.update(_file_root(self, function_name))
                    if workspace := _command_workspace(self, function_name):
                        context["workspace"] = workspace
                    if function_name == "execute_command" and isinstance(arguments, dict):
                        cmd_run, _ = _resolve_command_run(self, function_name, arguments)
                        if "cwd" in cmd_run:
                            context["cwd"] = cmd_run["cwd"]
                        if "env" in cmd_run:
                            context["env"] = cmd_run["env"]
                action = self._permission_manager_tool_action(
                    function_name, consume=consume and not is_read, **context)
                if is_read and action not in restricting:
                    action = self._permission_manager_read_action(function_name, arguments, consume=consume)
                elif action == PermissionAction.DENY and not is_read:
                    # _check_permission_manager_deny judged the rules, or a one-time approval
                    # lifted them. A deny that only another manager's own method returns asks.
                    own = isinstance(manager, PermissionManager) and PermissionManager.resolve_tool_action(
                        manager, function_name, getattr(self, "name", None), consume=False, **context,
                    ) == PermissionAction.DENY
                    action = None if own else PermissionAction.ASK
            return action if action in restricting else _server_name_check(
                self, function_name, lambda own: self._permission_manager_restriction(own, arguments, consume))
        except Exception as e:  # noqa: BLE001
            logger.warning("Permission check failed for %s, asking for approval: %s", function_name, e)
            return PermissionAction.ASK

    def _resolve_permission_mode_decision(self, function_name, is_async=False, arguments=None):
        """Apply ``PermissionMode`` to *function_name*, if a mode is set.

        Returns an ``ApprovalDecision`` (or its awaitable in async context) when
        the mode determines the outcome, else ``None`` to defer to the normal
        approval flow.

        - ``BYPASS``: skip all permission checks → always allow. A ``deny`` of the
          user was applied before.
        - ``PLAN``: read-only exploration → deny any tool not tagged read-only.
        - ``DONT_ASK``: auto-deny anything that would otherwise prompt for input
          (an explicit ``ask`` rule or a known dangerous tool).
        - ``ACCEPT_EDITS``: auto-approve file edit/write tools; defer the rest so
          non-edit prompts (shell exec, deletes, external tools) still apply.
        - ``DEFAULT``/unset: defer (return ``None``).

        An approval backend in plan mode (``--plan``, ``/plan``) refuses every
        changing tool too, and is asked about the rest as usual.
        """
        mode = getattr(self, "_permission_mode", None)
        in_backend = not self._is_bypass_mode() and self._backend_plan_refuses(function_name, arguments)
        if in_backend:
            mode = "plan"
        if mode is None:
            return None
        try:
            from ..permissions import PermissionMode
        except Exception:  # noqa: BLE001
            return None

        # Normalise string values to the enum for robustness.
        if isinstance(mode, str):
            try:
                mode = PermissionMode(mode)
            except ValueError:
                return None

        from ..approval.protocols import ApprovalDecision

        def _wrap(decision):
            if is_async:
                async def _coro():
                    return decision
                return _coro()
            return decision

        if mode == PermissionMode.BYPASS:
            return _wrap(ApprovalDecision(
                approved=True, reason="PermissionMode.BYPASS: permission checks skipped"
            ))

        # The words in a server's prefix say nothing about what its tool does.
        kind = next(iter(_server_names(self, function_name)), function_name)

        if mode == PermissionMode.PLAN:
            # PLAN allows only side-effect-free exploration. A tool is treated as
            # read-only only when its name has no mutation marker *and* it is not
            # flagged as approval-worthy elsewhere (dangerous / external /
            # registry-required / explicit ``ask`` rule). This closes the gap
            # where a write-capable tool (e.g. ``send_email``) whose name misses
            # the marker list would otherwise be allowed in plan mode.
            if (not in_backend and self._is_read_only_tool(kind)
                    and not self._tool_would_prompt(function_name, arguments)
                    # Uses up a one-time approval, which the check above only looked at.
                    and not self._permission_manager_restriction(function_name, arguments)):
                return _wrap(ApprovalDecision(
                    approved=True, reason="PermissionMode.PLAN: read-only tool allowed"
                ))
            return _wrap(ApprovalDecision(
                approved=False,
                reason=f"PermissionMode.PLAN: '{function_name}' is not read-only; write operations are not allowed",
            ))

        if mode == PermissionMode.DONT_ASK:
            # Auto-deny anything that would otherwise prompt so a non-interactive
            # run never hangs — including tools that prompt only because of their
            # ``external`` trust level or a registry approval requirement.
            if self._tool_would_prompt(function_name, arguments):
                return _wrap(ApprovalDecision(
                    approved=False,
                    reason=f"PermissionMode.DONT_ASK: auto-denied prompt for '{function_name}'",
                ))
            return None

        if mode == PermissionMode.ACCEPT_EDITS:
            # Auto-approve file edit/write tools so edits flow without prompting,
            # while deferring everything else (shell exec, deletes, external
            # tools) to the normal approval flow so they still gate as usual.
            if self._is_edit_tool(kind):
                return _wrap(ApprovalDecision(
                    approved=True,
                    reason=f"PermissionMode.ACCEPT_EDITS: auto-approved edit tool '{function_name}'",
                ))
            return None

        return None

    def _mcp_tool_approval_risk(self, tool_name: str) -> Optional[str]:
        """Return annotation/override-derived risk level for an active MCP tool, or None."""
        if not hasattr(self, "tools") and not self._turn_scope_tools():
            return None
        for name, tool in self._active_named_tools_for(tool_name):
            if name == tool_name or getattr(tool, "__name__", None) == tool_name:
                risk = getattr(tool, "_approval_risk_level", None)
                if risk is not None:
                    return risk
                if getattr(tool, "_mcp_approval_mode", None) == "never":
                    return None
                ann = getattr(tool, "annotations", None)
                if ann is not None:
                    flag = ann.get("destructiveHint") if isinstance(ann, dict) else getattr(ann, "destructiveHint", None)
                    if flag is True:
                        return "high"
        return None

    def _action_approval_risk(self, tool_name: str, arguments: Optional[dict]) -> Optional[str]:
        """Risk level of the action this call names, for a tool with ``approval_actions``."""
        if not hasattr(self, "tools"):
            return None
        agent, tools = _checked_tools.get() or (None, None)
        tools = tools if agent is self else None
        tool = self._find_declared_tool(tool_name, tools)
        if tool is None and tools is None and getattr(self, "_allow_global_tools", False):
            from ..tools.registry import get_registry
            tool = get_registry().get(tool_name)
        if tool is None:
            return None
        from ..approval.utils import action_approval_risk
        return action_approval_risk(tool, arguments)

    def _backend_plan_refuses(self, function_name, arguments=None) -> bool:
        """Whether the approval backend of this agent is in plan mode and the tool may change something.

        The mode is read from the backend at every call, because ``/plan`` switches it.
        """
        from ..approval import get_approval_registry
        registry, name = get_approval_registry(), getattr(self, "name", None)
        backend = getattr(self, "_approval_backend", None)
        if backend is None or getattr(backend, "attached_by_default", False) is True:
            backend = registry._configured_backend(name)
        if getattr(backend, "permission_mode", None) != "plan":
            return False
        from ..approval.utils import READ_APPROVAL_TOOLS
        kind = next(iter(_server_names(self, function_name)), function_name)
        return kind not in READ_APPROVAL_TOOLS and bool(  # those are asked about, whatever their name contains
            not self._is_read_only_tool(kind)
            or registry.is_required(function_name, name) or self._mcp_tool_approval_risk(function_name)
            or self._action_approval_risk(function_name, arguments) or _server_name_risk(self, function_name))

    def _mode_refuses_action(self, function_name, arguments) -> bool:
        """Whether this agent's mode refuses the action a call names, for a tool with ``approval_actions``."""
        return self._action_approval_risk(function_name, arguments) is not None and (
            getattr(self, "_permission_mode", None) in ("plan", "dont_ask")
            or self._backend_plan_refuses(function_name, arguments))

    def _tool_would_prompt(self, function_name, arguments=None) -> bool:
        """Return ``True`` when *function_name* would trigger an approval prompt.

        Mirrors the ``needs_approval`` criteria in ``_resolve_approval_decision``
        so ``DONT_ASK`` and ``PLAN`` see the same set of prompt-worthy tools:
        an explicit ``ask`` rule, a built-in dangerous tool, a registry-required
        tool, an MCP annotation/override requirement, an action that asks, or an
        ``external`` trust level.
        """
        try:
            from ..approval.registry import DEFAULT_DANGEROUS_TOOLS
            if function_name in DEFAULT_DANGEROUS_TOOLS:
                return True
            if self._permission_manager_restriction(function_name, arguments, consume=False):
                return True
            if (self._mcp_tool_approval_risk(function_name) or self._action_approval_risk(function_name, arguments)
                    or _server_name_risk(self, function_name)):
                return True
            from ..approval import get_approval_registry
            if get_approval_registry().is_required(
                function_name, getattr(self, 'name', None)
            ):
                return True
            from ..tools import get_registry as get_tool_registry
            if get_tool_registry().get_trust_level(function_name) == "external":
                return True
        except Exception as e:  # noqa: BLE001
            logger.debug("_tool_would_prompt failed for %s: %s", function_name, e)
        return False

    @staticmethod
    def _is_read_only_tool(function_name) -> bool:
        """Best-effort heuristic for whether a tool only reads (no writes).

        Used by ``PermissionMode.PLAN``. Tools whose names imply mutation
        (write/edit/delete/create/run/exec/…) are treated as non-read-only.
        """
        if not function_name:
            return True
        name = str(function_name).lower()
        write_markers = (
            "write", "edit", "append", "delete", "remove", "create", "mkdir",
            "rm", "put", "post", "patch", "update", "insert", "save", "move",
            "rename", "chmod", "chown", "exec", "run", "shell", "bash", "command",
            "kill", "apply_patch", "install", "deploy", "send", "publish",
            "upload", "push", "notify", "forward", "reply", "archive", "commit",
        )
        return not any(marker in name for marker in write_markers)

    @staticmethod
    def _is_edit_tool(function_name) -> bool:
        """Whether *function_name* is one of the tools that only edit or write files.

        Used by ``PermissionMode.ACCEPT_EDITS``. Every other tool, such as
        ``create_payment`` or ``github_create_pull_request``, follows the normal
        approval flow, whatever words its name contains.
        """
        from ..approval.utils import FILE_EDIT_TOOLS
        return str(function_name or "").lower() in FILE_EDIT_TOOLS

    def _check_permission_manager_deny(self, function_name, arguments=None):
        """Return an error dict if the PermissionManager hard-denies the tool.

        Ensures the pattern-based ``PermissionManager`` (rules from
        ``.praisonai/permissions/``, YAML or Python) gates every tool-call path
        uniformly — native functions **and** MCP tools — since both flow through
        ``_execute_tool_impl``. Returns ``None`` when no manager is attached or
        the tool is not denied, preserving backward compatibility.

        Both the tool *name* and the argument-scoped target (e.g.
        ``bash:rm -rf /tmp/x`` built from ``execute_command(command=...)``) are
        checked so an argument-level ``deny`` rule — which the rule engine can
        already match — actually fires. Without this the deny tier was a
        name-only decision: once a shell tool was allowed by name, no rule could
        narrow it. The argument target reuses ``build_permission_target`` so it
        speaks the same vocabulary as the allow side's scoped grants.

        The rules of an agent that shared the tool in a handoff count as well, and
        its mode for the action the call names.
        """
        for source in _tools_shared_with(self):
            if source._mode_refuses_action(function_name, arguments):
                return {"error": f"Tool '{function_name}' blocked by permission policy", "permission_denied": True}
            if (denial := source._check_permission_manager_deny(function_name, arguments)) is not None:
                return denial
        manager = self._deny_manager()
        if manager is None:
            return None
        agent_name = getattr(self, "name", None)
        targets = [function_name]
        run = {}
        elsewhere = None
        files = []
        if arguments:
            try:
                from ..approval.utils import (
                    bare_argument_name, build_call_target, build_permission_target, fold_argument_names, named_targets,
                    patch_targets,
                )
                # Names are usually settled by ``_clean_tool_arguments`` already. The
                # arguments of an MCP tool or an unknown one arrive as they were sent.
                normalized_args = arguments
                if isinstance(arguments, dict):
                    normalized_args = {
                        (bare_argument_name(k) if isinstance(k, str) else k): v
                        for k, v in arguments.items()
                    }
                scoped_target = build_permission_target(function_name, normalized_args)
                if scoped_target.startswith("read:"):
                    # Paths are checked below; this keeps ``tool:<name>:<args-hash>``
                    # denials saved for this exact call.
                    scoped_target = build_call_target(function_name, normalized_args)
                if scoped_target and scoped_target != function_name:
                    targets.append(scoped_target)
                named = named_targets(function_name, arguments)
                if function_name in ("copy_file", "move_file"):
                    named += [t for t in patch_targets(function_name, arguments, _workspace_root(self))
                              if t not in named]
                targets += [t for t in named if t not in targets]
                if named and function_name != "execute_command":
                    root = _reported_by_tool(self, function_name, "read_root")
                    root = root() if callable(root) else root
                    files = [(t, str(root)) for t in named] if root else []
                if function_name == "execute_command" and isinstance(arguments, dict):
                    cmd_run, elsewhere = _resolve_command_run(self, function_name, arguments)
                    run.update(cmd_run)
            except Exception as e:  # noqa: BLE001
                logger.debug(
                    "could not build argument-scoped permission target for %s: %s",
                    function_name, e,
                )
        denied = {
            "error": f"Tool '{function_name}' blocked by permission policy",
            "permission_denied": True,
        }
        from ..approval.utils import patch_targets, read_tool_paths
        targets += [t for t in patch_targets(function_name, arguments, _workspace_root(self)) if t not in targets]
        run.update(_file_root(self, function_name))
        if workspace := _command_workspace(self, function_name):
            run["workspace"] = workspace
        is_read = read_tool_paths(function_name) is not None
        call = self._read_call("resolve_read_action", function_name, arguments) if is_read else None
        if call is not None:  # its one-time approvals are used up when its paths are resolved
            run["consume"] = False
        try:
            # A manager of another type may only have ``is_denied``.
            judge = getattr(manager, "is_call_denied", None)
            judge_run = _class_tool_arguments(judge, run) if judge else run
            refused = bool(judge and elsewhere) and judge(
                targets, agent_name, **{**judge_run, "cwd": elsewhere, "consume": False})
            refused = refused or (judge(targets, agent_name, **judge_run) if judge else any(
                manager.is_denied(t, agent_name) for t in targets
            ))
            judge = getattr(manager, "is_file_denied", None)
            refused = refused or bool(judge) and any(judge(t, root, agent_name) for t, root in files)
        except Exception as e:  # noqa: BLE001
            logger.warning("Permission check failed for %s, refusing it: %s", function_name, e)
            refused = True
        if refused:
            return denied
        if call is not None:
            from ..permissions import PermissionAction
            resolve, paths, context = call
            for path in paths:
                if resolve([path], agent_name, consume=False,
                           **self._read_kind(function_name), **context) == PermissionAction.DENY:
                    denied["error"] += f" for path '{path}'"
                    return denied
        return denied if _server_name_check(
            self, function_name, lambda own: self._check_permission_manager_deny(own, arguments)) else None

    def _check_permission_manager_doom_loop(self, function_name, arguments=None):
        """Return an error dict if the PermissionManager detects a doom loop.

        Deliver the doom-loop detection the ``PermissionManager`` advertises:
        record this call in its detector and deny on a genuine loop. Previously
        ``check_doom_loop()`` was unreachable dead code so a configured manager
        gave zero doom-loop protection.

        This is intentionally **separate** from :meth:`_check_permission_manager_deny`
        and invoked exactly **once per approved tool call**, with the final
        (post-approval, possibly rewritten) arguments. Folding it into the deny
        gate would record the call on every gate pass — counting a rejected
        attempt, or counting an approved call twice when its args are rewritten —
        which could trip the threshold early and deny legitimate repeats.
        """
        manager = getattr(self, "_permission_manager", None)
        if manager is None:
            return None
        check_loop = getattr(manager, "check_doom_loop", None)
        if not callable(check_loop):
            return None
        try:
            loop_result = check_loop(function_name, arguments)
            if loop_result is not None and getattr(loop_result, "is_loop", False):
                return {
                    "error": (
                        f"Tool '{function_name}' blocked: "
                        f"{getattr(loop_result, 'reason', 'doom loop detected')}"
                    ),
                    "permission_denied": True,
                    "loop_blocked": True,
                }
        except Exception as e:  # noqa: BLE001
            logger.debug("permission manager doom-loop check failed for %s: %s", function_name, e)
        return None

    def _deny_manager(self):
        """The ``PermissionManager`` whose ``deny`` rules hold in the current mode.

        In BYPASS mode it has only the rules the user gave this process, or is
        ``None`` without any.
        """
        manager = _permission_rules(self)
        if manager is None or not self._is_bypass_mode():
            return manager
        return manager.user_rules_only() if getattr(manager, "_user_rules", None) else None

    def _is_bypass_mode(self) -> bool:
        """Return ``True`` when ``PermissionMode.BYPASS`` is active.

        BYPASS skips every permission check except the rules the user gave this
        process (see :meth:`_deny_manager`).
        """
        mode = getattr(self, "_permission_mode", None)
        if mode is None:
            return False
        try:
            from ..permissions import PermissionMode
            if isinstance(mode, str):
                try:
                    mode = PermissionMode(mode)
                except ValueError:
                    return False
            return mode == PermissionMode.BYPASS
        except Exception:  # noqa: BLE001
            return False

    def _record_approved_call(self, function_name, arguments, decision, edited):
        """Remember that this call may run; arguments the approver edited also hold for its later attempts."""
        from ..approval import get_approval_registry
        registry, name = get_approval_registry(), getattr(self, "name", None)
        registry.mark_approved(
            function_name, arguments, agent_name=name, scope_id=_answer_scope(self, function_name),
        )
        attempts = _approved_call.get()
        if not edited or attempts is None:
            return
        # A backend that is asked on each attempt edits what the model asked for. After an
        # answer for the session it is not asked again.
        if (getattr(decision, "scope", "once") != "once"
                or registry._reuses_answers(attempts.get((_ASKED_BACKEND, function_name)), name)):
            attempts[function_name] = _own_copy(arguments)

    def _edited_call_denial(self, function_name, arguments):
        """The refusal of a call, as the approver changed it, by a rule, the tier or the mode of this agent."""
        denial = self._check_permission_manager_deny(function_name, arguments)
        if denial is not None:
            return denial
        mode = self._resolve_permission_mode_decision(function_name, arguments=arguments)
        refused = mode is not None and mode.approved is not True
        if refused or self._denied_by_tier(function_name, arguments):
            reason = f": {mode.reason}" if refused and mode.reason else ""
            return {"error": f"Tool '{function_name}' blocked by permission policy{reason}", "permission_denied": True}
        return None

    def _check_tool_approval_sync(self, function_name, arguments):
        """Check tool approval synchronously. Returns (decision, arguments) or error dict."""
        arguments = _attempt_arguments(function_name, arguments)
        # Permission tier fast-path (O(1) frozenset lookup, resolved at __init__)
        if self._denied_by_tier(function_name, arguments):
            return {"error": f"Tool '{function_name}' blocked by permission policy", "permission_denied": True}
        if self._perm_allow is not None and function_name not in self._perm_allow:
            return {"error": f"Tool '{function_name}' not in allowed tools list", "permission_denied": True}

        # Pattern-based PermissionManager deny gate (native + MCP, uniform).
        # In BYPASS mode only the user's own rules count here.
        manager_denial = self._check_permission_manager_deny(function_name, arguments)
        if manager_denial is not None:
            return manager_denial

        shown = _own_copy(arguments or {})  # an approver may also change the request itself
        decision = self._resolve_approval_decision(function_name, shown, is_async=False)
        
        if decision.approved is not True:
            error_msg = f"Tool execution denied: {decision.reason}"
            error_msg += self._read_refusal_hint(function_name, arguments)
            logger.warning(error_msg)
            feedback = getattr(decision, "feedback", None)
            if feedback:
                error_msg = (
                    f"Tool '{function_name}' was denied by the user. "
                    f"Do not retry it as-is. User guidance: {feedback}"
                )
            return {"error": error_msg, "approval_denied": True}
        
        from ..approval.utils import approved_arguments
        final_args = approved_arguments(decision, shown, function_name)
        edited = final_args is not shown or not _is_same(shown, arguments or {})
        if edited:
            arguments = self._clean_tool_arguments(function_name, final_args)
            logger.info(f"Using modified arguments: {arguments}")
            # Re-authorize: an approval backend may have rewritten the arguments
            # into a command that an argument-scoped deny rule prohibits. The
            # earlier gate only saw the original args, so re-run it against the
            # final ones before dispatch.
            manager_denial = self._edited_call_denial(function_name, arguments)
            if manager_denial is not None:
                return manager_denial

        # Record the (approved, final-args) call in the doom-loop detector once,
        # after approval, so rejected attempts and arg rewrites are not counted.
        if not self._is_bypass_mode():
            loop_denial = self._check_permission_manager_doom_loop(function_name, arguments)
            if loop_denial is not None:
                return loop_denial

        self._record_approved_call(function_name, arguments, decision, edited)
        return None, arguments

    async def _check_tool_approval_async(self, function_name, arguments):
        """Check tool approval asynchronously. Returns (decision, arguments) or error dict."""
        arguments = _attempt_arguments(function_name, arguments)
        # Permission tier fast-path (O(1) frozenset lookup, resolved at __init__)
        if self._denied_by_tier(function_name, arguments):
            return {"error": f"Tool '{function_name}' blocked by permission policy", "permission_denied": True}
        if self._perm_allow is not None and function_name not in self._perm_allow:
            return {"error": f"Tool '{function_name}' not in allowed tools list", "permission_denied": True}

        # Pattern-based PermissionManager deny gate (native + MCP, uniform).
        # In BYPASS mode only the user's own rules count here.
        manager_denial = self._check_permission_manager_deny(function_name, arguments)
        if manager_denial is not None:
            return manager_denial

        shown = _own_copy(arguments or {})  # an approver may also change the request itself
        decision_coro = self._resolve_approval_decision(function_name, shown, is_async=True)
        decision = await decision_coro
        
        if decision.approved is not True:
            error_msg = f"Tool execution denied: {decision.reason}"
            error_msg += self._read_refusal_hint(function_name, arguments)
            logger.warning(error_msg)
            feedback = getattr(decision, "feedback", None)
            if feedback:
                error_msg = (
                    f"Tool '{function_name}' was denied by the user. "
                    f"Do not retry it as-is. User guidance: {feedback}"
                )
            return {"error": error_msg, "approval_denied": True}
        
        from ..approval.utils import approved_arguments
        final_args = approved_arguments(decision, shown, function_name)
        edited = final_args is not shown or not _is_same(shown, arguments or {})
        if edited:
            arguments = self._clean_tool_arguments(function_name, final_args)
            logger.info(f"Using modified arguments: {arguments}")
            # Re-authorize modified args against the deny gate — see the sync
            # path for rationale.
            manager_denial = self._edited_call_denial(function_name, arguments)
            if manager_denial is not None:
                return manager_denial

        # Record the (approved, final-args) call in the doom-loop detector once,
        # after approval, so rejected attempts and arg rewrites are not counted.
        if not self._is_bypass_mode():
            loop_denial = self._check_permission_manager_doom_loop(function_name, arguments)
            if loop_denial is not None:
                return loop_denial

        self._record_approved_call(function_name, arguments, decision, edited)
        return None, arguments

    def _execute_within_budget(self, function_name, arguments, runs):
        """``_execute_tool_with_circuit_breaker``, with the body runs already made in this call."""
        token = _body_runs.set(runs)
        try:
            return self._execute_tool_with_circuit_breaker(function_name, arguments)
        finally:
            _body_runs.reset(token)

    def _execute_tool_with_circuit_breaker(self, function_name, arguments):
        """Execute tool with retry policy and circuit breaker protection.
        
        Args:
            function_name: Name of the tool to execute
            arguments: Arguments for the tool
            
        Returns:
            Tool execution result or circuit breaker error
        """
        # Get retry policy (tool-level > agent-level > default)
        retry_policy = self._get_tool_retry_policy(function_name)
        
        last_exception = None
        
        # Retry loop with exponential backoff
        runs = _body_runs.get() or [0]
        for attempt in range(min(runs[0], retry_policy.max_attempts - 1), retry_policy.max_attempts):
            if self._turn_is_over():
                return self._tool_not_started(function_name)
            runs[0] += 1
            try:
                result = self._execute_tool_with_circuit_breaker_impl(function_name, arguments)
                
                # Check if result is an error that should be retried
                if isinstance(result, dict) and result.get("error"):
                    # Skip retry for non-retryable errors (approval, permission, etc.)
                    if (result.get("approval_denied") or 
                        result.get("permission_denied") or 
                        result.get("approval_error") or
                        result.get("policy_denied") or
                        result.get("guardrail_denied") or
                        result.get("circuit_open") or
                        isinstance(result, _FinalToolError)):
                        return result

                    # The body already ran and may have completed its side effect
                    # before failing. Honour an explicit non-idempotent declaration
                    # rather than re-driving it (send a second email, charge twice).
                    if self._tool_declares_not_idempotent(function_name):
                        return result

                    # Determine error type for retry policy
                    error_type = self._classify_error_type(result, last_exception)
                    
                    # Check if we should retry
                    if not retry_policy.should_retry(error_type, attempt):
                        return result
                    
                    # Don't retry on last attempt
                    if attempt == retry_policy.max_attempts - 1:
                        return result
                    
                    # Emit retry hook event  
                    delay_ms = retry_policy.get_delay_ms(attempt)
                    self._emit_retry_hook(function_name, attempt + 1, delay_ms, result.get("error", "Unknown error"), retry_policy.max_attempts, error_type)
                    
                    # Wait before retry
                    self._wait_in_turn(delay_ms / 1000.0)
                    continue
                else:
                    # Success - return result
                    return result
                    
            except ToolExecutionError as e:
                last_exception = e
                # Check if the error is retryable
                if not e.is_retryable or attempt == retry_policy.max_attempts - 1:
                    raise
                
                # Determine error type
                error_type = self._classify_error_type(None, e) 
                
                if not retry_policy.should_retry(error_type, attempt):
                    raise
                
                # Emit retry hook event
                delay_ms = retry_policy.get_delay_ms(attempt)
                self._emit_retry_hook(function_name, attempt + 1, delay_ms, str(e), retry_policy.max_attempts, error_type)
                
                # Wait before retry
                self._wait_in_turn(delay_ms / 1000.0)
                continue
                
            except Exception as e:
                # Wrap in ToolExecutionError for consistency
                is_retryable = not isinstance(e, (ValueError, TypeError, AttributeError))
                wrapped_error = self._turn_error(
                    f"Tool '{function_name}' failed: {e}", function_name, is_retryable)
                
                # Check if retryable and not last attempt
                if not is_retryable or attempt == retry_policy.max_attempts - 1:
                    raise wrapped_error from e
                
                # Determine error type  
                error_type = self._classify_error_type(None, wrapped_error)
                
                if not retry_policy.should_retry(error_type, attempt):
                    raise wrapped_error from e
                
                # Emit retry hook event
                delay_ms = retry_policy.get_delay_ms(attempt)
                self._emit_retry_hook(function_name, attempt + 1, delay_ms, str(e), retry_policy.max_attempts, error_type)
                
                # Wait before retry
                self._wait_in_turn(delay_ms / 1000.0)
                continue
        
        # Should never reach here due to loop logic, but safety fallback
        if last_exception:
            raise last_exception
        return {"error": "Maximum retry attempts exceeded"}

    @staticmethod
    def _remove_circuit_breaker(breaker_name):
        """Remove a circuit breaker entry from the process-global registry."""
        try:
            from ..tools.circuit_breaker import _get_global_registry
        except Exception:
            return
        try:
            _get_global_registry().remove(breaker_name)
        except Exception:
            pass

    def _register_breaker_finalizer(self, breaker_name):
        """Register a weakref finalizer so this agent's breaker entry is removed
        the moment the agent is garbage-collected, even if close() is never called.
        """
        registered = self.__dict__.setdefault('_breaker_finalizer_names', set())
        if breaker_name in registered:
            return
        registered.add(breaker_name)
        try:
            import weakref
            finalizers = self.__dict__.setdefault('_breaker_finalizers', [])
            finalizers.append(
                weakref.finalize(self, self._remove_circuit_breaker, breaker_name)
            )
        except Exception:
            logger.debug("Could not register circuit-breaker finalizer for %r", breaker_name, exc_info=True)

    def _get_tool_circuit_breaker(self, function_name):
        """Return this agent's circuit breaker for *function_name*, or None.

        Shared between the sync tool path (_execute_tool_with_circuit_breaker_impl)
        and the async tool path (_execute_tool_async_impl) so both engage the
        same per-agent breaker. Uses the identical instance-scoped key so one
        agent's failing tool cannot trip another agent's same-named tool.
        Returns None when the circuit_breaker module is unavailable.
        """
        try:
            from ..tools.circuit_breaker import get_circuit_breaker, CircuitBreakerConfig
        except ImportError:
            return None
        breaker_name = f"tool_{id(self)}_{function_name}"
        config = CircuitBreakerConfig(
            failure_threshold=5,        # Open after 5 failures
            recovery_timeout=60.0,      # Wait 60s before trying half-open
            graceful_degradation=True,  # Return error instead of raising exception
        )
        breaker = get_circuit_breaker(breaker_name, config)
        # Ensure the registry entry is removed the moment this Agent is
        # actually garbage-collected, regardless of whether close()/aclose()
        # was ever called. This closes the CPython id-reuse window where a
        # new Agent at the same address could inherit a stale OPEN breaker.
        self._register_breaker_finalizer(breaker_name)
        return breaker

    def _circuit_breaker_open_result(self, function_name):
        """Return the standard ``circuit_open`` error dict for *function_name*."""
        breaker = self._get_tool_circuit_breaker(function_name)
        recovery = breaker.config.recovery_timeout if breaker is not None else 60.0
        return {
            "error": f"Tool '{function_name}' circuit breaker open - too many recent failures",
            "circuit_open": True,
            "agent_name": getattr(self, "name", None),
            "session_id": getattr(self, "_session_id", None),
            "remediation": f"Wait for recovery_timeout ({recovery:g}s) or investigate recent tool failures.",
        }

    def _circuit_breaker_precheck(self, function_name):
        """Short-circuit an OPEN breaker before running the tool body.

        Mirrors the OPEN-state rejection logic of ``CircuitBreaker.call`` so the
        async tool path gets the same protection as the sync path without needing
        to funnel its async ``_invoke`` through the sync ``breaker.call``.

        Returns a ``circuit_open`` error dict when the call must be rejected, or
        None when the tool is allowed to run (and mutates the breaker into
        HALF_OPEN when the recovery timeout has elapsed, exactly like ``call``).
        """
        breaker = self._get_tool_circuit_breaker(function_name)
        if breaker is None:
            return None
        try:
            from ..tools.circuit_breaker import CircuitState
        except ImportError:
            return None
        with breaker._lock:
            breaker._stats.total_requests += 1
            if breaker._stats.state == CircuitState.OPEN:
                if not breaker._should_attempt_reset():
                    breaker._stats.rejected_requests += 1
                    return self._circuit_breaker_open_result(function_name)
                breaker._stats.state = CircuitState.HALF_OPEN
                breaker._stats.success_count = 0
        return None

    def _circuit_breaker_record(self, function_name, is_success):
        """Record a tool outcome against this agent's breaker.

        Used by the async path after ``_invoke`` so repeated failures open the
        breaker just as the sync path's ``breaker.call`` does. Treated as a
        no-op when the breaker is unavailable.
        """
        breaker = self._get_tool_circuit_breaker(function_name)
        if breaker is None:
            return
        if is_success:
            breaker._on_success()
        else:
            breaker._on_failure()

    def _execute_tool_with_circuit_breaker_impl(self, function_name, arguments):
        """Execute tool with circuit breaker protection (internal implementation).
        
        Args:
            function_name: Name of the tool to execute
            arguments: Arguments for the tool
            
        Returns:
            Tool execution result or circuit breaker error
        """
        # Import circuit breaker components first (lazy import for performance)
        try:
            from ..tools.circuit_breaker import CircuitBreakerException, _NeutralOutcome
        except ImportError:
            # Circuit breaker not available - fallback to direct execution
            logger.debug("Circuit breaker not available, falling back to direct tool execution")
            return self._execute_tool_impl(function_name, arguments)

        try:
            
            # Get or create this agent's circuit breaker for this tool (shared
            # with the async path so both use the same key and policy).
            breaker = self._get_tool_circuit_breaker(function_name)

            # Execute tool through circuit breaker with failure detection wrapper
            def _tool_wrapper():
                result = self._execute_tool_impl(function_name, arguments)
                # Caller errors (bad input: _CALLER_ERROR_TYPES, tagged
                # non-retryable) say nothing about the tool's health: record
                # them as neither failure nor success, so they can neither open the
                # breaker for other callers nor close a half-open one.
                if isinstance(result, dict) and result.get("error") and \
                   result.get("_praison_retryable") is False:
                    raise _NeutralOutcome(result)
                # Convert error dicts to exceptions so circuit breaker can detect failures
                # Don't treat approval/permission denials as circuit breaker failures
                if isinstance(result, dict) and result.get("error") and \
                   not result.get("approval_denied") and \
                   not result.get("permission_denied") and \
                   not result.get("approval_error") and \
                   not result.get("policy_denied") and \
                   not result.get("guardrail_denied"):
                    # Create a sentinel exception to register failure with circuit breaker
                    class _ToolFailure(Exception):
                        def __init__(self, error_dict):
                            self.error_dict = error_dict
                            super().__init__(error_dict.get("error", "Tool execution failed"))
                    raise _ToolFailure(result)
                return result
            
            try:
                return breaker.call(_tool_wrapper)
            except _NeutralOutcome as n:
                return n.value
            except Exception as e:
                # Check if this is our sentinel exception
                if hasattr(e, 'error_dict'):
                    return e.error_dict  # Return the original error dict
                else:
                    raise  # Re-raise other exceptions
            
        except CircuitBreakerException as e:
            # Circuit breaker is open - return error dict instead of raising
            logger.warning(f"Tool '{function_name}' circuit breaker open: {e}")
            return self._circuit_breaker_open_result(function_name)

    def _find_global_tool(self, function_name):
        """The tool of this name in the process-global registry, or ``None``.

        Only with ToolConfig(allow_global_tools=True): by default an agent is scoped
        strictly to its declared ``tools=[...]`` and cannot execute an @tool-decorated
        callable it was never given. Also respects a per-turn ``tools=`` allow-set so
        explicit turn tools never silently dispatch an unlisted global tool. Shared by
        the sync and the async dispatch.
        """
        if not getattr(self, "_allow_global_tools", False):
            return None
        scope = _turn_tool_scope.get()
        if scope is not None and scope[0] is self and function_name not in scope[1]:
            return None
        from ..tools.registry import get_registry
        return get_registry().get(function_name)

    def _find_declared_tool(self, function_name, tools=None):
        """Return the tool OBJECT named ``function_name``, or ``None``.

        Per-tool guardrails are declared on the tool the user wrote
        (``@tool(input_guardrails=...)``), so gating them needs the object, not
        just the name. Searched over the agent's own tools (or the caller's
        ``tools_override``, so a run-scoped tool list cannot silently bypass its
        own guardrails). Deliberately does NOT fall back to the global tool
        registry: a guardrail must come from the tool this agent was actually
        given, never from a same-named tool registered elsewhere.
        """
        candidates = tools if tools is not None else self._dispatch_tools()
        if not isinstance(candidates, (list, tuple, set, frozenset)):
            return None
        plugin_owners = getattr(self, "_plugin_tool_owners", None)
        for tool_obj in _offered_first(candidates, function_name):
            if plugin_owners and not self._is_plugin_tool_active(tool_obj):
                continue
            if getattr(tool_obj, "name", None) == function_name and not _goes_by_another_name(tool_obj, function_name):
                return tool_obj
            if getattr(tool_obj, "__name__", None) == function_name:
                return tool_obj
        return None

    def _find_run_tool(self, function_name, tools=None):
        """The tool object whose own checks apply to a call of this name.

        The declared tool; without one, the global tool that dispatch would run
        instead (never with the caller's own tool list, nor before an MCP tool).
        """
        tool = self._find_declared_tool(function_name, tools)
        if tool is None and tools is None and self._find_mcp_tool(function_name) is None:
            tool = self._find_global_tool(function_name)
        return tool

    def _check_per_tool_input_guardrails(self, function_name, arguments, tools=None):
        """Run the guardrails declared on THIS tool against its arguments.

        ORDERING (deliberate, see also ``_apply_per_tool_output_guardrails``):
        this runs LAST on the way in - after the human approval gate, after the
        agent-wide PolicyEngine, and after any agent-wide tool-call guardrail -
        so it sits immediately before dispatch. That is the safest order for two
        reasons:

        1. Nothing can rewrite the arguments between this verdict and the call.
           A guardrail that approved ``send_email(to=alice@corp.com)`` and then
           had the arguments rewritten underneath it would be a guardrail in
           name only, and the rewrite is exactly the capability an attacker-
           steered agent-wide component would reach for. "The tool never runs
           with arguments its own guardrail did not see" is the whole promise of
           this feature, so it is the invariant that gets protected.
        2. Human approval stays *upstream* of every automated rewrite. The human
           is auditing what the MODEL proposed; if a guardrail could sanitise
           the arguments first, an approval prompt would show a call the model
           never made, and a rewriting guardrail could launder a call past human
           review.

        Returns an error dict when blocked (never raises), or ``(None, arguments)``
        with the possibly-rewritten arguments when allowed. Zero overhead for
        tools that declared no guardrail: one attribute read, then out.
        """
        tool_obj = self._find_run_tool(function_name, tools)
        if tool_obj is None:
            return None, arguments
        from ..guardrails.tool_guardrails import get_tool_guardrail_chain, INPUT
        chain = get_tool_guardrail_chain(tool_obj, INPUT)
        if chain is None:
            return None, arguments
        with self._bind_model_middleware():
            is_valid, processed = chain.validate_tool_call(function_name, arguments)
        if not is_valid:
            # Hand the reason back to the MODEL as this tool's result so it can
            # react (pick different arguments, choose another tool, explain to
            # the user). Raising here would abort the run and surface a stack
            # trace to the user for what is a normal, expected policy outcome.
            logger.warning(
                f"Tool '{function_name}' blocked by its input guardrail: {processed}"
            )
            return {
                "error": (
                    f"Tool '{function_name}' was blocked by an input guardrail: "
                    f"{processed}"
                ),
                "guardrail_denied": True,
                "tool_guardrail": "input",
            }
        if isinstance(processed, dict):
            arguments = processed
        return None, arguments

    def _apply_per_tool_output_guardrails(self, function_name, result, tools=None):
        """Run the guardrails declared on THIS tool against its raw result.

        ORDERING (deliberate): this runs FIRST on the way out - before any
        agent-wide tool-result guardrail and before the ``trust_level``
        external-content fence (``tools.trust.wrap_if_external``) and output
        truncation. Mirroring the input side, the per-tool guardrail is the
        layer closest to the tool in both directions:

        * It sees the RAW result. If the trust fence ran first, every guardrail
          would have to parse and strip ``<external_tool_result>`` markers to
          find the content it cares about, and a guardrail that redacts by
          rewriting could damage or forge the fence.
        * The fence therefore stays outermost, wrapping whatever the guardrails
          finally allow, so a substituted result is fenced exactly like an
          original one and cannot escape the injection markers.

        Returns the (possibly substituted) result, or an error dict tagged
        ``guardrail_denied`` when blocked. Never raises.
        """
        tool_obj = self._find_run_tool(function_name, tools)
        if tool_obj is None:
            return result
        from ..guardrails.tool_guardrails import get_tool_guardrail_chain, OUTPUT
        chain = get_tool_guardrail_chain(tool_obj, OUTPUT)
        if chain is None:
            return result
        with self._bind_model_middleware():
            is_valid, processed = chain.validate_tool_result(function_name, result)
        if not is_valid:
            logger.warning(
                f"Tool '{function_name}' result blocked by its output guardrail: {processed}"
            )
            return {
                "error": (
                    f"Tool '{function_name}' result was blocked by an output "
                    f"guardrail: {processed}"
                ),
                "guardrail_denied": True,
                "tool_guardrail": "output",
            }
        return processed

    def _check_tool_policy_and_guardrails(self, function_name, arguments, tools=None):
        """Gate a tool call through the tool's availability check, the attached
        PolicyEngine and tool guardrails.

        First asks the declared tool's own ``availability`` check again: the model
        can name a tool from an earlier turn, or one that became unavailable after
        the request. Its answer does not count when an MCP tool of that name runs instead.
        Then consults ``self._policy`` (a ``PolicyEngine``) via
        ``check_tool`` and any tool-call guardrails exposing ``validate_tool_call``.
        Returns an error dict when the call is refused, or ``(None, arguments)``
        (arguments possibly rewritten by a guardrail) when allowed. Only a tool
        lookup is added when none of them is set.
        """
        from ..tools.schema import _tool_availability
        asked = _named_actions(arguments)
        available, reason = _tool_availability(self._find_run_tool(function_name, tools))
        # Without a list of its own a call goes to an MCP tool of that name first.
        if not available and (tools is not None or self._find_mcp_tool(function_name) is None):
            error = f"Tool '{function_name}' is not available" + (f": {reason}" if reason else "")
            logger.info(error)
            return _FinalToolError(error=error, _praison_retryable=False)

        offered, own, remote = function_name, (), ()
        if getattr(self, "_policy", None) is not None or getattr(self, "_tool_call_guardrails", None):
            with _checking_tools(self, tools):
                own = _server_names(self, offered)
                remote = own and _server_names(self, offered, remote=True)
            function_name = next(iter(remote), offered)  # guardrails know a remote tool by its server's name
        policy = getattr(self, "_policy", None)
        if policy is not None and hasattr(policy, "check_tool"):
            try:
                if own and hasattr(type(policy), "check_server_tool"):
                    result = policy.check_server_tool(offered, *own, arguments, own_allows=bool(remote))
                else:
                    result = policy.check_tool(function_name, arguments)
            except Exception as e:  # noqa: BLE001
                # Fail closed: an operator opted into policy enforcement, so a
                # broken/misconfigured PolicyEngine must deny rather than let a
                # protected tool run without a decision.
                logger.warning(
                    f"Tool '{offered}' denied: policy check_tool raised: {e}"
                )
                return {
                    "error": f"Tool '{offered}' denied: policy check failed ({e})",
                    "policy_denied": True,
                }
            if not getattr(result, "allowed", True):
                reason = getattr(result, "reason", "denied by policy")
                logger.warning(
                    f"Tool '{offered}' denied by policy: {reason}"
                )
                return {
                    "error": f"Tool '{offered}' denied by policy: {reason}",
                    "policy_denied": True,
                }

        for guardrail in getattr(self, "_tool_call_guardrails", None) or []:
            validate = getattr(guardrail, "validate_tool_call", None)
            if validate is None:
                continue
            # A callable guardrail (or a GuardrailConfig validator) is
            # registered here directly, not chain-wrapped, so read its
            # verdict the way the chain reads a member's: an ``async def``
            # method is awaited and every verdict form (bare bool,
            # GuardrailResult, GuardrailRetry) counts, instead of unpacking
            # a coroutine and denying every call.
            from ..guardrails.chain import _read_tool_verdict
            from ..guardrails.retry import GuardrailRetry
            try:
                with self._bind_model_middleware():
                    is_valid, processed, reason = _read_tool_verdict(
                        validate(function_name, arguments), arguments,
                        keep_on_none=True)
            except GuardrailRetry as e:
                is_valid, processed, reason = False, arguments, e.feedback
            except Exception as e:  # noqa: BLE001
                # Fail closed: mirror the guardrail-chain default. A guardrail
                # dependency/implementation error must block, not permit, the
                # unchecked call.
                logger.warning(
                    f"Tool '{function_name}' denied: guardrail validate_tool_call raised: {e}"
                )
                return {
                    "error": f"Tool '{function_name}' denied: guardrail check failed ({e})",
                    "guardrail_denied": True,
                }
            if not is_valid:
                logger.warning(
                    f"Tool '{function_name}' rejected by tool-call guardrail"
                )
                return {
                    "error": f"Tool '{function_name}' rejected by guardrail"
                             + (f": {reason}" if reason else ""),
                    "guardrail_denied": True,
                }
            if isinstance(processed, dict):
                arguments = processed

        # Per-tool guardrails run LAST, immediately before dispatch, so nothing
        # can rewrite the arguments between the tool's own verdict and the call.
        # See _check_per_tool_input_guardrails for the full ordering rationale.
        per_tool = self._check_per_tool_input_guardrails(offered, arguments, tools)
        if isinstance(per_tool, dict):
            return per_tool  # Error dict -> handed back to the model
        _, arguments = per_tool

        if not _is_same(_named_actions(arguments), asked):
            denial = self._rewritten_action_denial(offered, arguments, tools)
            if denial is not None:
                return denial
        return None, arguments

    def _rewritten_action_denial(self, function_name, arguments, tools=None):
        """Ask about the action that a guardrail's rewrite names, for a tool with ``approval_actions``.

        Approval came before the rewrite and was for the action the model named.
        Returns an error dict, or ``None`` when the call may run.
        """
        from ..approval.utils import approved_arguments
        with _checking_tools(self, tools):
            if self._action_approval_risk(function_name, arguments) is None:
                return None
            if self._denied_by_tier(function_name, arguments):
                return {"error": f"Tool '{function_name}' blocked by permission policy", "permission_denied": True}
            shown = _own_copy(arguments)
            decision = self._resolve_approval_decision(function_name, shown, sticky=False)
        reason = None
        if decision.approved is not True:
            reason = decision.reason
        elif approved_arguments(decision, shown, function_name) is not shown or not _is_same(shown, arguments):
            reason = "the arguments changed after its guardrails had checked them; call it with the arguments you want"
        return reason and {"error": f"Tool execution denied: {reason}", "approval_denied": True}

    def _apply_tool_result_guardrails(self, function_name, result, tools=None):
        """Gate a tool's raw result through any tool-result guardrails.

        Runs after execution and before the result re-enters the LLM context so
        a guardrail can inspect or redact unsafe tool output (a leaked secret, a
        prompt-injection payload) that ``validate_output`` never sees. Returns
        the (possibly rewritten) result when allowed, or an error dict tagged
        ``guardrail_denied`` when rejected. Fail-closed on guardrail error,
        mirroring ``_check_tool_policy_and_guardrails``. Zero overhead when no
        tool-result guardrail is set. Denial error dicts pass straight through
        untouched so a gated/failed tool is not re-inspected.

        Order: per-tool guardrails (``@tool(output_guardrails=...)``) run first,
        then agent-wide ones, then - back in the caller - the ``trust_level``
        external-content fence and truncation. The tool's own validator is
        therefore closest to the tool and always sees raw, unfenced output.
        """
        guardrails = getattr(self, "_tool_result_guardrails", None)
        # NOTE: the early return here used to be ``if not guardrails: return``.
        # Per-tool output guardrails are declared on the TOOL, not on the agent,
        # so an agent with no agent-wide result guardrail must still run them -
        # bailing out on the agent-wide list alone would make
        # ``@tool(output_guardrails=...)`` silently dead for the common case.
        if not guardrails and self._find_run_tool(function_name, tools) is None:
            return result
        # Only skip results the framework itself already gated/denied — those
        # carry an explicit control marker and were never real tool output. An
        # ordinary tool-authored ``{"error": ...}`` (a crawl result with both
        # ``error`` and ``content``, a shell tool's recoverable failure) is still
        # untrusted content that can carry a secret or an injection payload, so
        # it MUST be validated like any other result.
        if isinstance(result, dict) and (
            result.get("guardrail_denied")
            or result.get("policy_denied")
            or result.get("approval_denied")
            or result.get("permission_denied")
            or result.get("approval_error")
        ):
            return result

        # Per-tool guardrails run FIRST on the way out, so the tool's own
        # validator sees the raw result before any agent-wide guardrail rewrites
        # it and before the trust fence wraps it. See
        # _apply_per_tool_output_guardrails for the full ordering rationale.
        result = self._apply_per_tool_output_guardrails(function_name, result, tools)
        if isinstance(result, dict) and result.get("guardrail_denied"):
            return result

        for guardrail in guardrails or []:
            validate = getattr(guardrail, "validate_tool_result", None)
            if validate is None:
                continue
            # As on the call side: a directly registered callable guardrail's
            # verdict is read whole (awaited when async, every form), and an
            # explicit ``(True, None)`` stays a rewrite to None here.
            from ..guardrails.chain import _read_tool_verdict
            from ..guardrails.retry import GuardrailRetry
            try:
                with self._bind_model_middleware():
                    is_valid, processed, reason = _read_tool_verdict(
                        validate(function_name, result), result)
            except GuardrailRetry as e:
                is_valid, processed, reason = False, result, e.feedback
            except Exception as e:  # noqa: BLE001
                # Fail closed: a guardrail dependency/implementation error must
                # block, not deliver, the unchecked result.
                logger.warning(
                    f"Tool '{function_name}' result denied: guardrail validate_tool_result raised: {e}"
                )
                return {
                    "error": f"Tool '{function_name}' result denied: guardrail check failed ({e})",
                    "guardrail_denied": True,
                }
            if not is_valid:
                logger.warning(
                    f"Tool '{function_name}' result rejected by tool-result guardrail"
                )
                return {
                    # A chain echoes the result itself on denial; that echo
                    # is not a reason and must not leak into the error.
                    "error": f"Tool '{function_name}' result rejected by guardrail"
                             + (f": {reason}" if reason and reason != result else ""),
                    "guardrail_denied": True,
                }
            result = processed  # Accept the (possibly redacted) result
        return result

    def _execute_tool_impl(self, function_name, arguments):
        """Internal tool execution implementation.

        Runs the tool under the agent policy's network egress rules
        (``create_network_policy``), enforced by ``tools/url_safety``.
        """
        policy = getattr(self, "_policy", None)
        if policy is None:
            return self._execute_tool_impl_scoped(function_name, arguments)
        from ..tools.url_safety import egress_policy_scope
        with egress_policy_scope(policy):
            return self._execute_tool_impl_scoped(function_name, arguments)

    def _execute_tool_impl_scoped(self, function_name, arguments):
        """Body of :meth:`_execute_tool_impl`."""

        # Gate on the tool that will actually run, not the raw model-emitted name.
        function_name = self._canonical_tool_name(function_name)
        turn_denial = self._turn_tool_denial(function_name)
        if turn_denial is not None:
            return turn_denial

        # Check if approval is required for this tool (protocol-driven)
        try:
            arguments = self._clean_tool_arguments(function_name, arguments)
            result = self._check_tool_approval_sync(function_name, arguments)
            if isinstance(result, dict):
                return result  # Error dict
            _, arguments = result
        except _ToolArgumentError as e:
            return {"error": str(e), "_praison_retryable": False}
        except Exception as e:
            error_msg = f"Error during approval process: {str(e)}"
            logger.error(error_msg)
            return {"error": error_msg, "approval_error": True}

        # Availability/policy/guardrail gate (protocol-driven). Runs after approval
        # so an explicit PolicyEngine deny or a tool-call guardrail can block a
        # tool before dispatch (native + MCP, uniform).
        policy_result = self._check_tool_policy_and_guardrails(function_name, arguments)
        if isinstance(policy_result, dict):
            return policy_result  # Error dict
        _, arguments = policy_result

        # A person may answer (or a guardrail finish) after the tool's time limit or the
        # turn has ended. The model has been told so by then: do not start the tool any more.
        if self._turn_is_over():
            logger.warning(f"Tool {function_name} was not started: its time limit or the turn had ended")
            return {**self._tool_not_started(function_name), "_praison_retryable": False}

        # Resolve MCP-backed tools via the shared helper (also used by the async
        # path) so chat()/achat() behave identically for MCP tool calls. MCP
        # transport/timeout failures are normalized (via the shared
        # _normalize_mcp_result) into a native {"error": ..., "timeout": True}
        # dict so they participate in retry/doom-loop/circuit handling instead of
        # looking like a successful string result.
        try:
            found, result = self._resolve_mcp_tool_result(function_name, arguments)
        except Exception as e:
            # Reported like any other raised tool error, as on the async path.
            error = _raised_error(e)
            logger.error(f"Error executing tool {function_name}: {error['error']}")
            return error
        if found:
            return self._normalize_mcp_result(result)

        # Try to find the function in the agent's tools list first
        func = None
        BaseTool = _get_base_tool_cls()
        plugin_owners = getattr(self, "_plugin_tool_owners", None)
        for tool in _offered_first(self._dispatch_tools(), function_name):
            if plugin_owners and not self._is_plugin_tool_active(tool):
                continue
            # Check for BaseTool instances (plugin system)
            if isinstance(tool, BaseTool) and tool.name == function_name:
                func = tool
                break
            # Check for FunctionTool (decorated functions)
            if getattr(tool, 'name', None) == function_name and not _goes_by_another_name(tool, function_name):
                func = tool
                break
            if (callable(tool) and getattr(tool, '__name__', '') == function_name) or \
               (inspect.isclass(tool) and tool.__name__ == function_name):
                func = tool
                break
        
        if func is None:
            func = self._find_global_tool(function_name)
        
        if func is None:
            # Tool not found in declared tools or registry — do not fall back to
            # globals() or __main__ as that allows undeclared callables to execute.
            # Cheap, deterministic self-repair via the shared helper (also used by
            # the async path): the model often emits a name that only differs by
            # case/separator (e.g. 'WebSearch' -> 'web_search').
            func = self._self_repair_tool_name(function_name)

        if func:
            bind_target = func
            bind_arguments = arguments
            try:
                # Any of the callables below (BaseTool.run, LangChain .run,
                # CrewAI ._run, or a plain function) may be `async def`. On this
                # sync tool-calling path we must await it, otherwise a bare
                # un-awaited coroutine is handed to the model as the tool result
                # and the tool body never runs (silent data loss).
                from .async_safety import run_async_in_sync_context

                def _resolve_result(value):
                    if inspect.iscoroutine(value):
                        return run_async_in_sync_context(value)
                    return value

                from ..approval import get_approval_registry
                _approval_scope = _answer_scope(self, function_name)

                from ..tools.path_safety import read_filter_scope
                _read_filter = self._read_filter_for(function_name, arguments)

                def _invoke_approved(target, kw):
                    with get_approval_registry().active_scope(_approval_scope), \
                            read_filter_scope(_read_filter):
                        return _resolve_result(target(**kw))

                # BaseTool instances (plugin system) - call run() method
                if isinstance(func, BaseTool):
                    bind_target = func.run
                    # Introspect the real parameters (e.g. the @tool-wrapped
                    # function) so casting and key injection match
                    # plain functions instead of seeing run(**kwargs).
                    sig_target = func._signature_target()
                    casted_arguments = self._cast_arguments(sig_target, arguments, bind_idempotency_key=True)
                    bind_arguments = casted_arguments
                    return _invoke_approved(func.run, casted_arguments)
                
                method_name = _class_tool_method(func)
                if method_name:
                    from ..tools.injected import inject_into_plain_callable

                    bind_target = None  # a constructor that fails says nothing about the arguments
                    bind_target = getattr(func(), method_name)
                    run_params = _class_tool_arguments(bind_target, arguments)
                    casted_params = self._cast_arguments(bind_target, run_params, bind_idempotency_key=True)
                    bind_arguments = inject_into_plain_callable(bind_target, casted_params)
                    return _invoke_approved(bind_target, bind_arguments)

                # Otherwise treat as regular function
                elif callable(func):
                    bind_target = func
                    casted_arguments = self._cast_arguments(func, arguments, bind_idempotency_key=True)
                    from ..tools.injected import inject_into_plain_callable
                    casted_arguments = inject_into_plain_callable(func, casted_arguments)
                    bind_arguments = casted_arguments
                    return _invoke_approved(func, casted_arguments)
            except Exception as e:
                error = self._raised_call_error(e, function_name, func, bind_target, bind_arguments)
                logger.error(f"Error executing tool {function_name}: {error['error']}")
                # A tool that *raised* is flattened into an error dict here, which
                # erases the exception type the retry policy needs. Carry the same
                # verdict the exception paths use so the outer loop can retry a
                # transient failure without re-running a tool that merely *returned*
                # an error dict of its own. Programming errors are terminal;
                # everything else may be retried. Private key: never leaks to the
                # model and cannot collide with a tool's own "retryable" field.
                return error

        # Unresolved: return a corrective, model-readable message so the model can
        # retry with a valid name instead of repeating the same mistake.
        available = self._available_active_tool_names()
        suggestion = None
        try:
            import difflib
            near = difflib.get_close_matches(function_name, available, n=1, cutoff=0.5)
            suggestion = near[0] if near else None
        except Exception:
            logger.debug("Could not suggest a tool name for %r", function_name, exc_info=True)
        hint = f" Did you mean '{suggestion}'?" if suggestion else ""
        error_msg = (
            f"Tool '{function_name}' not found.{hint} "
            f"Available tools: {available}"
        )
        logger.error(error_msg)
        return {"error": error_msg, "available_tools": available}

    @staticmethod
    def _get_tool_display_name(tool):
        """Best-effort display name for an agent tool of any supported kind but a definition."""
        from ..tools.schema import _offered_name
        return None if isinstance(tool, dict) else _offered_name(tool)

    def _resolve_model_facing_result(self, function_name, result):
        """Return a tool's compact, model-facing view for ``result``, or ``None``.

        Resolution order (first hit wins):

        1. ``result.model_output`` — a ToolResult carrying its own compact view.
        2. The producing tool's ``to_model_output(output)`` hook — set via
           ``@tool(to_model_output=fn)`` or a ``BaseTool`` override.

        The hook is invoked with the tool's raw output **value**, matching the
        single ``BaseTool.to_model_output`` contract: if ``result`` is a
        ``ToolResult`` the enclosed ``output`` is passed, otherwise ``result``
        itself. ``None`` means the tool opted out, so the caller keeps today's
        full stringification (fully backward-compatible).
        """
        try:
            from ..tools.base import resolve_model_output
            compact = resolve_model_output(result)
            if compact is not None:
                return compact
        except Exception:
            logger.debug("resolve_model_output failed for %r; using the full result", function_name, exc_info=True)

        # Unwrap to the raw output value so the hook receives the same payload
        # BaseTool.safe_run passes (the ``output`` channel), keeping one contract.
        hook_input = getattr(result, 'output', result)
        try:
            for name, tool in self._iter_active_named_tools():
                if name != function_name:
                    continue
                hook = getattr(tool, 'to_model_output', None)
                if callable(hook):
                    try:
                        return hook(hook_input)
                    except Exception as e:
                        logger.debug(
                            f"to_model_output hook failed for '{function_name}': {e}"
                        )
                return None
        except Exception:
            logger.debug("Model-facing view lookup failed for %r; using the full result", function_name, exc_info=True)
        return None

    def _iter_active_named_tools(self):
        """Yield ``(name, tool)`` for every active tool.

        MCP instances are expanded into their contained tools (each MCP tool is
        an iterable callable with a ``__name__``/``name``) so they participate
        in name repair and appear in the corrective inventory, rather than only
        exposing the opaque container.
        """
        MCP = _loaded_mcp_class()

        def _expand(tool):
            if MCP is not None and isinstance(tool, MCP):
                try:
                    for sub in tool:
                        sub_name = self._get_tool_display_name(sub)
                        if sub_name:
                            yield sub_name, sub
                except Exception:
                    logger.debug("Could not expand tool %r into sub-tools", tool, exc_info=True)
                return
            name = self._get_tool_display_name(tool)
            if name:
                yield name, tool

        turn = self._turn_scope_tools()
        for tool in turn:
            if self._is_plugin_tool_active(tool):
                yield from _expand(tool)
        tools = self.tools
        if MCP is not None and isinstance(tools, MCP):
            if not any(tools is t for t in turn):
                yield from _expand(tools)
            return
        for tool in tools if isinstance(tools, (list, tuple, set, frozenset)) else []:
            if not self._is_plugin_tool_active(tool) or any(tool is t for t in turn):
                continue
            yield from _expand(tool)

    def _available_active_tool_names(self):
        """Names of the agent's currently active tools, for corrective feedback."""
        names = [name for name, _tool in self._iter_active_named_tools()]
        return sorted(set(names))

    @staticmethod
    def _normalize_mcp_result(res):
        """Normalize MCP transport/timeout failures into a native error dict.

        ``MCPClient.call_tool`` surfaces transport/timeout failures as bare
        ``"Error: ..."`` strings. Converting MCP's own unambiguous
        internally-generated timeout signatures into ``{"error": ..., "timeout":
        True}`` lets them participate in retry, doom-loop detection and circuit
        breaking instead of looking like a successful string result. Shared by
        the sync (``_execute_tool_impl``) and async (``_execute_tool_async_impl``)
        paths so achat()/chat() classify an MCP timeout identically.

        A successful MCP tool may legitimately return text starting with
        ``"Error: "`` (e.g. a linter/grep/echo tool), so only MCP's own
        unambiguous timeout messages are converted, never any string that merely
        starts with the prefix.
        """
        if not isinstance(res, str) or not res.startswith("Error: "):
            return res
        message = res[len("Error: "):]
        is_mcp_timeout = (
            message.startswith("MCP tool call timed out after")
            or message.startswith("MCP initialization timed out after")
        )
        if is_mcp_timeout:
            return {"error": message, "timeout": True}
        return res

    def _resolve_mcp_tool_result(self, function_name, arguments):
        """Run an MCP-backed tool; ``(found, result)``, or ``(False, None)`` when none matches."""
        tool = self._find_mcp_tool(function_name)
        return (False, None) if tool is None else (True, tool(**arguments))

    def _find_mcp_tool(self, function_name):
        """The MCP-backed tool for ``function_name`` as a plain callable, or ``None``.

        Shared by the sync (``_execute_tool_impl``) and async
        (``_execute_tool_async_impl``) paths so an MCP tool call behaves
        identically regardless of chat()/achat(). Nothing is called here, so the
        async path can put its breaker, loop guard and timeout around the call.
        The callable may return an awaitable, which the async caller awaits.
        """
        MCP = _loaded_mcp_class()
        if MCP is None:
            return None

        def _lookup(mcp_instance, function_name):
            permitted = getattr(mcp_instance, "_tool_permitted", None)
            if permitted is not None and not permitted(function_name):
                return None  # filtered out by allowed_tools/disabled_tools
            for transport in ("sse", "http_stream", "websocket"):
                if getattr(mcp_instance, f"is_{transport}", False):
                    client = getattr(mcp_instance, f"{transport}_client", None)
                    for tool in getattr(client, "tools", ()):
                        if tool.name == function_name:
                            return tool
            if hasattr(mcp_instance, 'runner'):
                for tool in mcp_instance.runner.tools:
                    if getattr(tool, 'name', None) == function_name:
                        return lambda **arguments: mcp_instance._call_stdio_tool(function_name, arguments)
            return None

        def _find(mcp_instance):
            prefix = getattr(mcp_instance, "_tool_prefix", None)
            own = function_name[len(prefix) + 1:] if prefix else function_name
            call = _lookup(mcp_instance, own) if not prefix or function_name == f"{prefix}_{own}" else None
            if call is None:
                return None

            def run(**arguments):
                # An MCP server is a third party: fence its output as external.
                from ..tools.trust import add_external_tool
                add_external_tool(function_name)
                add_external_tool(own)
                return call(**arguments)
            run.__name__ = function_name
            return run

        def _first(tools):
            """``(decided, tool)`` for the first of *tools* with this name; ``tool`` is None for a function."""
            from ..tools.schema import _tool_availability
            before = []
            for tool in tools:
                if isinstance(tool, MCP):
                    found = _find(tool)
                    if found is not None:
                        # The model was offered the first one that is available.
                        return True, None if any(_tool_availability(t)[0] for t in before) else found
                elif self._get_tool_display_name(tool) == function_name and self._is_plugin_tool_active(tool):
                    before.append(tool)
            return bool(before), None  # native dispatch runs a function

        # Per-turn ``tools=`` take precedence (same order as _dispatch_tools).
        own_tools = self.tools if isinstance(self.tools, (list, tuple, set, frozenset)) else (self.tools,)
        for tools in (self._turn_scope_tools(), own_tools):
            decided, found = _first(tools)
            if decided:
                return found
        return None

    def _self_repair_tool_name(self, function_name):
        """Case/separator-insensitive re-match of a hallucinated tool name.

        Returns the matched tool object when exactly one active tool normalizes
        to the same key (e.g. 'WebSearch' -> 'web_search'), else ``None``.
        Shared by the sync and async tool-resolution paths.
        """
        match = self._self_repair_tool_match(function_name)
        if match is None:
            return None
        matched_name, tool = match
        logger.debug(f"Self-repaired tool name {function_name!r} -> {matched_name!r}")
        return tool

    def _self_repair_tool_match(self, function_name):
        """Return ``(canonical_name, tool)`` for a unique self-repair match, else ``None``."""
        def _norm(n):
            return str(n).lower().replace('_', '').replace('-', '').replace(' ', '')

        normalised = {}
        for name, tool in self._iter_active_named_tools():
            normalised.setdefault(_norm(name), []).append((name, tool))
        match = normalised.get(_norm(function_name))
        if match and len(match) == 1:
            return match[0]
        return None

    def _canonical_tool_name(self, function_name, tools=None):
        """Resolve a model-emitted tool name to the name of the tool that will run.

        Permission/approval/policy gates must see the same name dispatch uses,
        otherwise a case/separator variant (``DeleteFile``) that self-repair maps
        to ``delete_file`` would bypass a ``delete_file`` deny rule. ``tools`` is
        an explicit lookup list (async ``tools_override``); dispatch then does
        no self-repair, so only the ``__name__`` alias is mapped.
        """
        if not isinstance(function_name, str):
            return function_name
        if tools is not None:
            tools = tools if isinstance(tools, (list, tuple)) else [tools]
            for tool in _offered_first(tools, function_name):
                name = self._get_tool_display_name(tool)
                if name == function_name or (name and getattr(tool, '__name__', None) == function_name):
                    return name
            for tool in tools:
                if getattr(tool, "__original_name__", None) == function_name:
                    return self._get_tool_display_name(tool)
            return function_name
        # Dispatch also accepts a tool's ``__name__`` (e.g. ``@tool(name="delete_file")``
        # on ``def remove_file``); map that alias to the declared name so gates see it.
        for name, tool in self._active_named_tools_for(function_name):
            if name == function_name or getattr(tool, '__name__', None) == function_name:
                return name
        for name, tool in self._iter_active_named_tools():  # an MCP server's own name for its tool
            if getattr(tool, "__original_name__", None) == function_name:
                return name
        if getattr(self, '_allow_global_tools', False):
            try:
                from ..tools.registry import get_registry
                if get_registry().get(function_name) is not None:
                    return function_name
            except ImportError:
                pass
        match = self._self_repair_tool_match(function_name)
        return match[0] if match is not None else function_name

    def _turn_tool_denial(self, function_name):
        """Error dict when ``function_name`` is an agent tool outside this turn's ``tools=``."""
        scope = _turn_tool_scope.get()
        if scope is None or scope[0] is not self or function_name in scope[1]:
            return None
        # Framework tools added mid-turn (artifact retrieval) are not caller-scoped.
        if function_name in getattr(self, '_framework_tool_names', ()):
            return None
        if not any(name == function_name for name, _t in self._iter_active_named_tools()):
            return None
        return {
            "error": f"Tool '{function_name}' is not available in this turn",
            "permission_denied": True,
        }

    def _enter_turn_tool_scope(self, tools):
        """Bind the per-turn ``tools=`` allow-set for dispatch; ``None`` = inherit.

        Tools that a handoff shares also name the agents whose rules come with them.
        """
        if tools is None:
            return None
        objs = tuple(
            t for t in (tools if isinstance(tools, (list, tuple)) else [tools])
            if not isinstance(t, (str, dict))
        )
        return _turn_tool_scope.set((self, self._turn_tool_names(tools), objs, getattr(tools, "shared_by", ()),
                                     _turn_tool_scope.get()))

    def _turn_scope_tools(self):
        """Tool objects passed for the current turn via ``tools=`` (empty when none)."""
        scope = _turn_tool_scope.get()
        if scope is None or scope[0] is not self or len(scope) < 3:
            return ()
        return scope[2]

    def _dispatch_tools(self):
        """Tools resolvable this turn: per-turn ``tools=`` first, then the agent's own.

        ``Task(tools=...)`` / ``chat(tools=...)`` are advertised to the model, so
        they must also be dispatchable even when absent from ``Agent(tools=...)``.
        """
        own = list(self.tools) if isinstance(self.tools, (list, tuple, set, frozenset)) else []
        turn = self._turn_scope_tools()
        if not turn:
            return own
        return list(turn) + [t for t in own if not any(t is x for x in turn)]

    @staticmethod
    def _exit_turn_tool_scope(token):
        if token is not None:
            _turn_tool_scope.reset(token)

    def _turn_tool_names(self, tools):
        """Names of every tool in a per-turn ``tools=`` list (MCP containers expanded)."""
        MCP = _loaded_mcp_class()
        names, given = set(), set()  # given: by the tools passed as callables
        pending = list(tools) if isinstance(tools, (list, tuple)) else [tools]
        for tool in pending:
            if isinstance(tool, str):
                names.add(tool)
            elif isinstance(tool, (list, tuple)):  # e.g. the definitions of a whole MCP server
                pending.extend(tool)
            elif isinstance(tool, dict):  # a hosted tool may have no name of its own
                from ..gateway.protocols import ToolPolicy
                names.add(ToolPolicy._tool_name(tool))
            elif MCP is not None and isinstance(tool, MCP):
                try:
                    for sub in tool:
                        sub_name = self._get_tool_display_name(sub)
                        if sub_name:
                            given.add(sub_name)
                except Exception:
                    logger.debug("Could not expand tool %r into sub-tools", tool, exc_info=True)
            else:
                name = self._get_tool_display_name(tool)
                if name:
                    given.add(name)
        # A call is checked under the name of the tool it runs, see _canonical_tool_name().
        names.update([name for name, tool in self._iter_active_named_tools()
                      if getattr(tool, '__name__', None) in names - given])
        names.update([self._canonical_tool_name(name) for name in names - given])
        names |= given
        return frozenset(names)

    def _resolve_callable_signature_target(self, func):
        """Return the callable whose signature describes ``func``'s arguments."""
        target = func
        try:
            from ..tools.base import BaseTool
            if isinstance(func, BaseTool):
                return func.run
        except ImportError:
            pass
        if inspect.isclass(func):
            run = _class_tool_method(func)
            if run is not None:
                target = getattr(func, run)
        return target

    def _is_argument_binding_error(self, func, arguments) -> bool:
        """True only when ``arguments`` cannot bind to ``func``'s signature.

        Distinguishes a genuine call-boundary failure (wrong/missing/extra
        kwargs) from a ``TypeError``/``ValueError`` raised *inside* a
        successfully-bound tool during its own domain logic. Only the former
        should receive a parameter-schema hint; the latter is a runtime error
        the model must fix by changing the value, not the parameter names.
        """
        target = self._resolve_callable_signature_target(func)
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            return False
        try:
            sig.bind(**(arguments or {}))
        except TypeError:
            return True
        return False

    def _raised_call_error(self, exc, function_name, func, bind_target, bind_arguments):
        """The error dict for a call of ``func`` that raised ``exc``, on the sync and async paths."""
        error = _raised_error(exc)
        # Only echo the parameter schema when the failure is a genuine
        # argument-binding error (wrong/missing/extra kwargs). A
        # TypeError/ValueError raised *inside* a successfully-bound tool
        # (domain validation) must not be mislabelled as a parameter
        # problem, or the model would alter valid call arguments instead
        # of fixing the offending value.
        if self._is_argument_binding_error(bind_target, bind_arguments):
            schema = self._tool_parameter_hint(func)
            if schema:
                # Fold the parameter names into the error string itself so
                # the hint survives conversion to ToolExecutionError (which
                # keeps only the message) and actually reaches the model.
                error["error"] += (
                    f" Expected parameters for '{function_name}' — "
                    f"required: {schema['required']}, optional: {schema['optional']}."
                )
                # An argument-binding error is a programming error — the same
                # call will always fail — so mark it terminal and never retry.
                error.update(expected_parameters=schema, _praison_retryable=False)
        return error

    def _tool_parameter_hint(self, func):
        """Return {'required': [...], 'optional': [...]} for a callable tool."""
        target = func
        try:
            from ..tools.base import BaseTool
            if isinstance(func, BaseTool):
                target = func.run
            elif inspect.isclass(func):
                target = getattr(func, _class_tool_method(func) or 'run', None)
            if target is None or not callable(target):
                return None
            sig = inspect.signature(target)
            required, optional = [], []
            for pname, param in sig.parameters.items():
                if pname == 'self' or param.kind in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ):
                    continue
                if param.default is inspect.Parameter.empty:
                    required.append(pname)
                else:
                    optional.append(pname)
            if not required and not optional:
                return None
            return {"required": required, "optional": optional}
        except (ValueError, TypeError):
            return None

    async def submit_for_approval(self, function_name: str, arguments: Dict[str, Any]) -> str:
        """Fire an approval request in the background without blocking.

        Returns a tracking ID.  The agent can continue other work while the
        approval is pending.  Call :meth:`check_pending_approvals` to poll
        for results and auto-execute approved tools.
        """
        import uuid
        backend = getattr(self, '_approval_backend', None)
        if backend is None:
            raise RuntimeError("No approval backend configured on this agent")

        from ..approval.protocols import ApprovalRequest
        from ..approval.registry import DEFAULT_DANGEROUS_TOOLS
        from ..approval.utils import build_diff_preview

        arguments = self._clean_tool_arguments(function_name, arguments)
        diff_preview = build_diff_preview(function_name, arguments)
        request = ApprovalRequest(
            tool_name=function_name,
            arguments=arguments,
            risk_level=DEFAULT_DANGEROUS_TOOLS.get(function_name, "medium"),
            agent_name=getattr(self, 'name', None),
            context={"diff": diff_preview} if diff_preview else {},
        )

        tracking_id = str(uuid.uuid4())[:8]
        task = asyncio.ensure_future(backend.request_approval(request))
        
        # Make defensive copy to prevent TOCTOU mutations
        import copy
        frozen_args = copy.deepcopy(arguments)
        
        async with self._approvals_lock:
            self._pending_approvals[tracking_id] = {
                "task": task,
                "function_name": function_name,
                "arguments": frozen_args,
                "request": request,
            }
        logger.info(f"Approval request submitted: {tracking_id} for {function_name}")
        return tracking_id

    async def check_pending_approvals(self) -> Dict[str, Any]:
        """Check and process any completed approval requests.

        Returns a dict of ``{tracking_id: result}`` for approvals that
        completed since the last check.  Approved tools are auto-executed
        and their results included.
        """
        from ..approval.utils import approved_arguments
        results = {}
        # Collect completed items under the lock, then execute tools outside the lock
        # to avoid holding it during potentially slow async tool execution.
        approved_items = []
        denied_items = []
        error_items = []

        async with self._approvals_lock:
            completed_ids = []
            for tid, info in list(self._pending_approvals.items()):
                task = info["task"]
                if task.done():
                    completed_ids.append(tid)
                    try:
                        decision = task.result()
                        if decision.approved is True:
                            approved_items.append((tid, info, decision))
                        else:
                            denied_items.append((tid, info, decision))
                    except Exception as e:
                        error_items.append((tid, info, e))

            # Remove completed entries while still holding the lock
            for tid in completed_ids:
                del self._pending_approvals[tid]

        # Execute approved tools outside the lock to avoid long lock hold
        for tid, info, decision in approved_items:
            try:
                # An approver may edit the arguments, as the chat loop already honours
                tool_result = await self.execute_tool_async(
                    info["function_name"],
                    approved_arguments(decision, info["arguments"], info["function_name"]),
                )
                results[tid] = {
                    "status": "approved_and_executed",
                    "tool_name": info["function_name"],
                    "decision": decision,
                    "result": tool_result,
                }
            except Exception as e:
                results[tid] = {
                    "status": "error",
                    "tool_name": info["function_name"],
                    "error": str(e),
                }

        for tid, info, decision in denied_items:
            results[tid] = {
                "status": "denied",
                "tool_name": info["function_name"],
                "decision": decision,
            }

        for tid, info, exc in error_items:
            results[tid] = {
                "status": "error",
                "tool_name": info["function_name"],
                "error": str(exc),
            }

        return results

    def pending_approval_count(self) -> int:
        """Number of approval requests still waiting."""
        return len(self._pending_approvals)
    
    def _handle_bridge_tool_call(self, function_name: str, arguments: Dict[str, Any], tool_call_id: Optional[str] = None, execute=None) -> Any:
        """
        Handle bridge tool calls (tool_search, tool_describe, tool_call).
        
        This implements the tool search unwrapping logic before trace/stream/hooks
        as required by design invariant #6.
        
        Args:
            function_name: Bridge tool name
            arguments: Arguments passed to bridge tool
            tool_call_id: Optional tool call ID
            execute: Runs the unwrapped call (default ``execute_tool``; the async path passes its own)
            
        Returns:
            Result of bridge tool execution or unwrapped real tool call
        """
        # Ensure tool search metadata is available
        if not hasattr(self, '_tool_search_metadata') or self._tool_search_metadata is None:
            return "Tool search not available or not in bridge mode"
        
        metadata = self._tool_search_metadata
        
        # Check if we're in bridge mode
        if not metadata.get("bridge_mode", False):
            return "Tool search not in bridge mode"
        
        # Get deferrable tools from metadata
        # Hide permission-denied tools from search/describe; the cached
        # metadata is built before pruning, so filter locally here.
        deferrable_tools = [
            t for t in metadata.get("deferrable_tools", [])
            if self._tool_name_allowed(t.get("function", {}).get("name", ""))
        ]

        if function_name == "tool_search":
            # Handle tool_search bridge call
            try:
                from ..tools.tool_search import dispatch_tool_search
                query = arguments.get("query", "")
                limit = arguments.get("limit", None)
                
                result = dispatch_tool_search(
                    query=query,
                    limit=limit, 
                    deferrable_tools=deferrable_tools,
                    config=self._tool_search_config
                )
                return self._note_tool_result(json.dumps(result, indent=2))
            except ImportError:
                return "Tool search module not available"
            except Exception as e:
                logger.error(f"Error in tool_search: {e}")
                return f"Error searching tools: {e}"
        
        elif function_name == "tool_describe":
            # Handle tool_describe bridge call
            try:
                from ..tools.tool_search import dispatch_tool_describe
                tool_name = arguments.get("tool_name", "")
                
                result = dispatch_tool_describe(
                    tool_name=tool_name,
                    deferrable_tools=deferrable_tools
                )
                return self._note_tool_result(json.dumps(result, indent=2))
            except ImportError:
                return "Tool search module not available"
            except Exception as e:
                logger.error(f"Error in tool_describe: {e}")
                return f"Error describing tool: {e}"
        
        elif function_name == "tool_call":
            # Handle tool_call bridge - unwrap and recurse with real tool
            try:
                from ..tools.tool_search import resolve_underlying_call
                
                # Unwrap the real tool call
                real_function_name, real_arguments = resolve_underlying_call(function_name, arguments)
                
                # Validate that the real tool is in our deferrable set (security check)
                deferrable_names = {
                    tool_def.get("function", {}).get("name", "") 
                    for tool_def in deferrable_tools
                }
                
                if real_function_name not in deferrable_names:
                    return f"Tool '{real_function_name}' is not available for execution"
                
                # Recursively execute the real tool (this will go through normal execution path)
                return (execute or self.execute_tool)(real_function_name, real_arguments, tool_call_id)
                
            except ImportError:
                return "Tool search module not available"
            except Exception as e:
                logger.error(f"Error in tool_call unwrap: {e}")
                return f"Error executing tool: {e}"
        
        else:
            return f"Unknown bridge tool: {function_name}"

    def _tool_declares_not_idempotent(self, tool_name, tools_override=None):
        """True only when the tool *explicitly* declares itself unsafe to re-run.

        Deliberately narrower than ``_is_tool_idempotent``, which answers False
        for unknown tools as a safe default: gating a retry on that would stop
        retrying every unregistered user tool.

        This keys on an explicit declaration and nothing else. In particular it
        must NOT consult the shared ``MUTATING_TOOLS`` name registry -- that is a
        73-name list maintained for the escalation loop guard, and using it here
        silently removed the retry from any *undeclared* tool that happened to
        share a name with an entry (``write_file``, ``store_memory``, ``mkdir``...).

        ``tools_override`` mirrors the resolution order in ``_execute_tool_impl`` /
        ``_execute_tool_async_impl``: a task-scoped tool passed via ``tools_override``
        shadows an agent-level tool of the same name, so its declaration must win.
        Without this an override-only ``restart_safe=False`` tool would be missed
        here and silently retried.
        """
        tools = self._dispatch_tools()
        if isinstance(tools_override, (list, tuple)):
            tools = list(tools_override) + tools
        tool = self._find_declared_tool(tool_name, tools)
        if tool is not None:
            explicit = getattr(tool, 'idempotent', None)
            if not isinstance(explicit, bool):
                explicit = getattr(tool, 'restart_safe', None)
            return explicit is False
        # A tool from the process-global registry (only reachable under
        # ToolConfig(allow_global_tools=True)) can carry its own declaration;
        # ``_is_tool_idempotent`` consults it, so this must too.
        if getattr(self, '_allow_global_tools', False):
            try:
                from ..tools.registry import get_registry
                global_tool = get_registry().get(tool_name)
                for attr in ('idempotent', 'restart_safe'):
                    explicit = getattr(global_tool, attr, None)
                    if isinstance(explicit, bool):
                        return not explicit
            except Exception:
                logger.debug("Registry lookup for %r failed; using the default", tool_name, exc_info=True)
        return False

    def _is_tool_idempotent(self, tool_name):
        """Whether re-running ``tool_name`` is safe (no duplicated side effects).

        Used to decide if an OUTER wall-clock timeout may be retried: the timed-out
        tool body is still running in an orphaned thread (``future.cancel()`` is a
        no-op once started), so auto-retrying a mutating tool would duplicate its
        side effects (send a second email, charge twice). Only tools classified as
        read-only/idempotent are safe to re-drive.

        Precedence: explicit ``idempotent`` attribute on the tool > the shared
        read-only/mutating name registry (reused from the escalation loop guard).
        Unknown tools default to NOT idempotent (safe: surface the timeout once).
        """
        tool = self._find_declared_tool(tool_name)
        if tool is not None:
            explicit = getattr(tool, 'idempotent', None)
            if not isinstance(explicit, bool):
                explicit = getattr(tool, 'restart_safe', None)
            if isinstance(explicit, bool):
                return explicit
        # A tool from the process-global registry (only reachable when
        # ToolConfig(allow_global_tools=True)) can carry its own explicit
        # ``idempotent`` flag even when its name is absent from the shared
        # read-only/mutating registries below.
        if getattr(self, '_allow_global_tools', False):
            try:
                from ..tools.registry import get_registry
                global_tool = get_registry().get(tool_name)
                explicit = getattr(global_tool, 'idempotent', None)
                if isinstance(explicit, bool):
                    return explicit
            except Exception:
                logger.debug("Registry lookup for %r failed; using the default", tool_name, exc_info=True)
        try:
            from ..escalation.loop_guard import IDEMPOTENT_TOOLS, MUTATING_TOOLS
        except Exception:
            return False
        if tool_name in IDEMPOTENT_TOOLS:
            return True
        if tool_name in MUTATING_TOOLS:
            return False
        return False

    def _get_tool_retry_policy(self, tool_name):
        """Get retry policy for a tool (tool-level > agent-level > default).

        Kept as the historical name; both retry loops now go through
        ``_effective_tool_retry_policy`` so they share one policy object.

        Args:
            tool_name: Name of the tool to get retry policy for
            
        Returns:
            RetryPolicy instance
        """
        return self._effective_tool_retry_policy(tool_name)

    def _effective_tool_retry_policy(self, tool_name):
        """The one RetryPolicy that governs every retry of ``tool_name``.

        Precedence: per-tool ``.retry_policy`` > agent-level
        ``ToolConfig(retry_policy=...)`` > a policy translated from the
        ExecutionConfig spelling of the same knobs.

        ``ExecutionConfig`` speaks a second vocabulary for the same thing --
        ``max_retry_limit`` counts *retries* (so total runs = limit + 1),
        ``retry_initial_delay`` is in *seconds*, and ``retry_jitter`` is a
        *fraction*. Translating it here, once, is what keeps the two retry loops
        from running two independent budgets in two different units.
        """
        from ..tools.retry import RetryPolicy

        tool = self._find_declared_tool(tool_name)
        tool_policy = getattr(tool, 'retry_policy', None)
        if tool_policy is not None:
            return tool_policy

        # Check for agent-level retry policy
        agent_policy = getattr(self, '_tool_retry_policy', None)
        if agent_policy is not None:
            return agent_policy

        # Translate the ExecutionConfig spelling into the RetryPolicy vocabulary.
        execution_config = getattr(self, '_execution_config', None)
        if execution_config is None:
            max_retry_limit = getattr(self, 'max_retry_limit', 2)
            initial_delay_s, backoff_factor, jitter_fraction = 1.0, 2.0, 0.1
        else:
            max_retry_limit = execution_config.max_retry_limit
            initial_delay_s = execution_config.retry_initial_delay
            backoff_factor = execution_config.retry_backoff_factor
            jitter_fraction = execution_config.retry_jitter

        cached = getattr(self, '_translated_retry_policy', None)
        key = (max_retry_limit, initial_delay_s, backoff_factor, jitter_fraction)
        if cached is not None and cached[0] == key:
            return cached[1]
        # Reproduce BackoffPolicy.delay's 60s base cap so ExecutionConfig users
        # keep the exact same delay ceiling they had before this consolidation
        # (RetryPolicy defaults to a 30s cap). initial_delay_ms must not exceed
        # max_delay_ms per RetryPolicy validation, so lift the cap to whichever
        # is larger.
        initial_delay_ms = int(initial_delay_s * 1000)
        policy = RetryPolicy(
            max_attempts=max(1, max_retry_limit + 1),
            backoff_factor=max(1.0, backoff_factor),
            initial_delay_ms=initial_delay_ms,
            max_delay_ms=max(60000, initial_delay_ms),
            jitter=jitter_fraction > 0,
            jitter_factor=min(max(jitter_fraction, 0.0), 1.0),
        )
        self._translated_retry_policy = (key, policy)
        return policy

    def _classify_error_type(self, error_dict, exception):
        """Classify error type for retry policy matching.
        
        Args:
            error_dict: Error dictionary from tool execution (if any)
            exception: Exception that was raised (if any)
            
        Returns:
            String error type for retry policy checking
        """
        # A turn that was stopped inside the tool may have run tools of its own, and
        # its limit is spent, although its message says "timeout".
        if _stopped_inside(exception) or (
                isinstance(error_dict, dict) and error_dict.get("interrupted") is True):
            return "interrupted"

        # A truncated preview can include text from non-error fields. Use the
        # original category unless a hook has explicitly rewritten the error.
        if isinstance(error_dict, _TruncatedToolError) and error_dict.get("error") == error_dict.error_preview:
            if error_dict.original_error_type != "unknown":
                return error_dict.original_error_type
        elif isinstance(error_dict, dict):
            error_msg = str(error_dict.get("error") or "").lower()
            if "timeout" in error_msg or "timed out" in error_msg:
                return "timeout"
            elif _RATE_LIMIT_TEXT.search(error_msg):
                return "rate_limit"
            elif _CONNECTION_TEXT.search(error_msg):
                return "connection_error"
        
        # Check exception type
        if exception:
            exc_msg = str(exception).lower()
            exc_type = type(exception).__name__.lower()
            
            if "timeout" in exc_msg or "timed out" in exc_msg or "timeout" in exc_type:
                return "timeout"
            elif _RATE_LIMIT_TEXT.search(exc_msg):
                return "rate_limit"  
            elif _CONNECTION_TEXT.search(exc_msg) or "connect" in exc_type:
                return "connection_error"
        
        return "unknown"

    def _emit_retry_hook(self, tool_name, attempt, delay_ms, error, max_attempts, error_type):
        """Emit ON_RETRY hook event.
        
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
            
            # Execute hook synchronously
            hook_runner.execute_sync(HookEvent.ON_RETRY, retry_input, target=tool_name)
            
        except Exception as e:
            # Don't let hook failures break retry logic
            logger.debug(f"Failed to emit retry hook: {e}")
