"""
Handoff functionality for agent-to-agent delegation.

This module provides handoff capabilities that allow agents to delegate tasks
to other agents, similar to the OpenAI Agents SDK implementation.

Unified Handoff System:
- Handoff: LLM-driven (tool call) or programmatic agent-to-agent transfer
- HandoffConfig: Configuration for context policy, timeouts, concurrency, safety
- Replaces/absorbs Agent.delegate() and SubagentDelegator functionality
"""

from typing import Optional, Any, Callable, Dict, List, Union, TYPE_CHECKING, Literal, TypeVar, Type, Generic
import dataclasses
from dataclasses import dataclass, field
from enum import Enum
import copy
import inspect
import re
import sys
from contextlib import ExitStack, contextmanager, asynccontextmanager, nullcontext
from praisonaiagents._logging import get_logger
from ..llm.model_providers import DEFAULT_MODEL
import asyncio
import contextvars
import threading
import time
import json

try:
    from pydantic import BaseModel, ValidationError as PydanticValidationError
    PYDANTIC_AVAILABLE = True
except ImportError:
    PYDANTIC_AVAILABLE = False
    if TYPE_CHECKING:
        from pydantic import BaseModel, ValidationError as PydanticValidationError
    else:
        # Provide a safe sentinel for runtime
        class BaseModel:  # type: ignore
            pass
        PydanticValidationError = Exception

from ..run_outcome import AgentRunOutcome, RunStatus

if TYPE_CHECKING:
    from .agent import Agent

logger = get_logger(__name__)

class ContextPolicy(Enum):
    """Policy for context sharing during handoff."""
    FULL = "full"       # Share full conversation history
    SUMMARY = "summary" # Share summarized context (default - safe)
    NONE = "none"       # No context sharing
    LAST_N = "last_n"   # Share last N messages

@dataclass
class HandoffToolPolicy:
    """
    Policy for tool boundary enforcement during handoff.
    
    Defines how tools are filtered when handing off to a target agent.
    Default mode is 'intersect' for security by default - sub-agents only
    get tools that both they and the source agent have access to.
    
    Attributes:
        mode: Tool filtering mode
            - "intersect": Target gets intersection of source and target tools (DEFAULT - secure).
              A tool the source is configured not to use (permissions rule, named
              preset, plan / dont_ask mode) is not shared. Rules are matched by tool
              name: argument rules such as ``bash:rm *`` stay on the source, so give
              the target its own rule where it needs one.
            - "passthrough": Target keeps its full tool set (legacy behavior - opt-in)
        blocked_tools: List of tool names to always strip, regardless of intersection
    """
    mode: Literal["intersect", "passthrough"] = "intersect"
    blocked_tools: List[str] = field(default_factory=list)

@dataclass
class HandoffConfig:
    """
    Unified configuration for handoff behavior.
    
    This consolidates all handoff-related settings including context policy,
    timeouts, concurrency control, and safety features.
    
    Attributes:
        context_policy: How to share context during handoff (default: summary for safety)
        max_context_tokens: Maximum tokens to include in context
        max_context_messages: Maximum messages to include (for LAST_N policy)
        preserve_system: Whether to preserve system messages in context
        tool_policy: Tool boundary enforcement policy (NEW - security by default)
        timeout_seconds: Timeout for handoff execution
        max_concurrent: Maximum concurrent handoffs (0 = unlimited)
        detect_cycles: Enable cycle detection to prevent infinite loops
        max_depth: Maximum handoff chain depth
        async_mode: Enable async execution
        allow_parallel: Enable parallel execution (from Delegator)
        on_handoff: Callback when handoff starts
        on_complete: Callback when handoff completes
        on_error: Callback when handoff fails
    """
    # Context control
    context_policy: ContextPolicy = ContextPolicy.SUMMARY
    max_context_tokens: int = 4000
    max_context_messages: int = 10
    preserve_system: bool = True
    
    # Tool security boundary (NEW)
    tool_policy: HandoffToolPolicy = field(default_factory=HandoffToolPolicy)
    
    # Execution control
    timeout_seconds: float = 300.0
    max_concurrent: int = 5
    
    # Safety
    detect_cycles: bool = True
    max_depth: int = 10
    
    # Execution mode
    async_mode: bool = False
    allow_parallel: bool = False
    
    # Callbacks
    on_handoff: Optional[Callable] = None
    on_complete: Optional[Callable] = None
    on_error: Optional[Callable] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "context_policy": self.context_policy.value,
            "max_context_tokens": self.max_context_tokens,
            "max_context_messages": self.max_context_messages,
            "preserve_system": self.preserve_system,
            "tool_policy": {
                "mode": self.tool_policy.mode,
                "blocked_tools": self.tool_policy.blocked_tools.copy()
            },
            "timeout_seconds": self.timeout_seconds,
            "max_concurrent": self.max_concurrent,
            "detect_cycles": self.detect_cycles,
            "max_depth": self.max_depth,
            "async_mode": self.async_mode,
            "allow_parallel": self.allow_parallel,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HandoffConfig':
        """Create config from dictionary."""
        data_copy = data.copy()
        
        # Handle context_policy enum conversion
        if "context_policy" in data_copy and isinstance(data_copy["context_policy"], str):
            data_copy["context_policy"] = ContextPolicy(data_copy["context_policy"])
        
        # Handle tool_policy conversion
        if "tool_policy" in data_copy and isinstance(data_copy["tool_policy"], dict):
            tool_policy_data = data_copy["tool_policy"]
            data_copy["tool_policy"] = HandoffToolPolicy(
                mode=tool_policy_data.get("mode", "intersect"),
                blocked_tools=tool_policy_data.get("blocked_tools", [])
            )
        
        return cls(**{k: v for k, v in data_copy.items() if k in cls.__dataclass_fields__})

# Import structured error hierarchy from central errors module
from ..errors import (
    HandoffError, 
    HandoffCycleError, 
    HandoffDepthError, 
    HandoffTimeoutError,
    HandoffValidationError,
    PraisonAIConfigError,
)

_UNSAFE_TOOL_NAME = re.compile(r"[^a-z0-9_-]+")
_MAX_TOOL_NAME_LENGTH = 64


def _default_tool_name(prefix: str, agent_name: str) -> str:
    """Preserve valid defaults and suffix names that would lose information."""
    normalized = agent_name.lower().replace(" ", "_")
    room = _MAX_TOOL_NAME_LENGTH - len(prefix)
    if len(normalized) <= room and not _UNSAFE_TOOL_NAME.search(normalized):
        return f"{prefix}{normalized}"

    # FNV-1a over UTF-8. The TypeScript SDK uses the same digest.
    digest = 0x811C9DC5
    for byte in normalized.encode("utf-8"):
        digest = ((digest ^ byte) * 0x01000193) & 0xFFFFFFFF
    stem = _UNSAFE_TOOL_NAME.sub("_", normalized)[:room - 10].strip("_")
    # Uppercase H distinguishes a generated suffix from a valid lowercased name.
    return f"{prefix}{stem + '_' if stem else ''}H{digest:08x}"


# Per-task/per-thread storage for tracking handoff chains.
#
# ``contextvars.ContextVar`` isolates the chain per :class:`asyncio.Task`
# (and per OS thread), unlike ``threading.local()`` which shares one list
# across every coroutine running on the same event-loop thread. Concurrent
# async handoffs (``asyncio.gather``, a server handling parallel requests, or
# any ``max_concurrent`` workflow) would otherwise push/pop into the same list
# and corrupt each other's cycle/depth state. Combined with the copy-on-write
# push/pop below, this fully isolates sibling handoff tasks (e.g. those spawned
# by ``parallel_handoffs`` via ``asyncio.gather``).
_handoff_chain_var: "contextvars.ContextVar[Optional[List[str]]]" = contextvars.ContextVar(
    "handoff_chain", default=None
)

# ``(source, target)`` of each running handoff, one for each name in the chain (None if not given).
# The approval backend of the source answers for a target that has none of its own.
_handoff_sources_var: "contextvars.ContextVar[tuple[tuple, ...]]" = contextvars.ContextVar(
    "handoff_sources", default=()
)

# Targets (by id) already running a sync handoff in this context.
_handoff_targets_var: "contextvars.ContextVar[Dict[int, Optional[float]]]" = contextvars.ContextVar(
    "handoff_targets", default={}
)

# Targets (by id) whose handoff waits for the code that runs in this context. The value is a
# set of owning task/thread places that is emptied when the handoff ends, because a copied
# context may outlive it or be inherited by a detached background task.
_handoff_waiting_var: "contextvars.ContextVar[Dict[int, set]]" = contextvars.ContextVar(
    "handoff_waiting", default={}
)


def _is_waiting_here(mark) -> bool:
    """True if an active waiting handoff owns the current task/thread."""
    if not mark:
        return False
    from .turn_lock import _place
    place = _place()
    if place in mark:
        return True
    # Sync tool-pool and timeout worker threads inherit contextvars from their
    # awaiting parent thread/task; detached asyncio tasks have a distinct Task.
    return isinstance(place, threading.Thread)


def _active_waiting_marks() -> List[set]:
    """Return waiting marks owned by the current task/thread (captured before spawning a child)."""
    return [mark for mark in _handoff_waiting_var.get().values() if _is_waiting_here(mark)]


@contextmanager
def _inherit_waiting(marks: Optional[List[set]] = None):
    """Mark the current child task/thread as awaited by the caller's active handoffs."""
    targets = _active_waiting_marks() if marks is None else marks
    if not targets:
        yield
        return
    from .turn_lock import _place
    place = _place()
    added = []
    for mark in targets:
        if mark and place not in mark:
            mark.add(place)
            added.append(mark)
    try:
        yield
    finally:
        for mark in added:
            mark.discard(place)

def _get_handoff_chain() -> List[str]:
    """Get current handoff chain for this task/thread."""
    chain = _handoff_chain_var.get()
    if chain is None:
        chain = []
        _handoff_chain_var.set(chain)
    return chain

def _with_the_conversation(source: 'Agent') -> 'Agent':
    """``source``, or the fork of it whose turn calls the handoff now: that one has the messages."""
    from .tool_execution import _active_turn_cancel

    turn = _active_turn_cancel.get()
    return turn[0] if turn and getattr(turn[0], "_fork_of", None) is source else source


def _get_handoff_depth() -> int:
    """Get current handoff depth."""
    return len(_get_handoff_chain())

def _tool_pair_safe_tail(messages: List[Any], n: int) -> List[Any]:
    """Return the last ``n`` messages without splitting tool_calls/tool pairs.

    A count-based slice can cut between an assistant ``tool_calls`` message and
    its ``tool`` responses; providers reject the resulting orphans. Drop tool
    results whose call was cut off, and assistant tool_calls whose responses
    are incomplete (together with their partial responses).
    """
    if n <= 0:
        return []
    tail = list(messages[-n:])

    def _call_ids(msg: Any) -> set:
        calls = msg.get('tool_calls') if isinstance(msg, dict) else None
        return {c.get('id') if isinstance(c, dict) else getattr(c, 'id', None) for c in calls or ()}

    def _is_tool(msg: Any) -> bool:
        return isinstance(msg, dict) and msg.get('role') == 'tool'

    kept = []
    pending = []
    missing_ids: set = set()
    for msg in tail:
        if _is_tool(msg):
            call_id = msg.get('tool_call_id')
            if call_id in missing_ids:
                missing_ids.remove(call_id)
                pending.append(msg)
                if not missing_ids:
                    kept.extend(pending)
            continue
        # A new turn ends the previous exchange, even if a later call reuses its ID.
        missing_ids = _call_ids(msg)
        if missing_ids:
            pending = [msg]
        else:
            kept.append(msg)
    return kept

def _push_handoff(agent_name: str, source: Optional['Agent'] = None, target: Optional['Agent'] = None) -> None:
    """Push agent to handoff chain, and ``source``, the agent itself, with its ``target`` to the sources.

    Uses copy-on-write so a push made inside a child task does not leak back
    into the parent task's chain once the child completes.
    """
    chain = list(_get_handoff_chain())
    chain.append(agent_name)
    _handoff_chain_var.set(chain)
    _handoff_sources_var.set((*_handoff_sources_var.get(), (source, target)))

def _pop_handoff() -> Optional[str]:
    """Pop agent from handoff chain."""
    chain = list(_get_handoff_chain())
    popped = chain.pop() if chain else None
    _handoff_chain_var.set(chain)
    _handoff_sources_var.set(_handoff_sources_var.get()[:-1])
    return popped

def _clear_handoff_chain() -> None:
    """Clear the handoff chain."""
    _handoff_chain_var.set([])
    _handoff_sources_var.set(())


# Serializes lazy creation of each target agent's ``_handoff_seed_lock`` so two
# threads that make the first concurrent handoff to the same target observe the
# same lock object (double-checked locking) instead of each minting — and then
# seeding under — its own, which would defeat the per-target serialization.
_HANDOFF_SEED_LOCK_INIT_GUARD = threading.Lock()


def _get_handoff_seed_lock(agent: 'Agent') -> 'DualLock':
    """Return a per-target-agent lock serializing handoff history seeding.

    Concurrent handoffs (e.g. ``parallel_handoffs``) can target the *same*
    agent object. ``_seed_target_history`` mutates that shared instance's
    ``chat_history`` in place, so overlapping seeds would interleave and leak
    one caller's prior context into another's. Serializing per target agent
    keeps each seeded chat call atomic without changing the public API.

    Creation is serialized through a module-level guard (double-checked locking)
    so racing first-handoffs to the same target can't each create a distinct
    lock and seed concurrently.
    """
    from .async_safety import DualLock
    lock = getattr(agent, '_handoff_seed_lock', None)
    if lock is None:
        with _HANDOFF_SEED_LOCK_INIT_GUARD:
            lock = getattr(agent, '_handoff_seed_lock', None)
            if lock is None:
                lock = DualLock()
                try:
                    agent._handoff_seed_lock = lock
                except Exception:
                    # Target can't hold the attribute (e.g. __slots__). Return a
                    # transient lock; correctness for that exotic case is no
                    # worse than before, and the common path is fully guarded.
                    logger.debug(
                        "Could not store handoff seed lock on %s; using a transient lock",
                        type(agent).__name__, exc_info=True,
                    )
    return lock


def _handoff_tool_name(tool: Any) -> str:
    """Name a tool is matched by, for callables, tool objects and schema dicts."""
    if isinstance(tool, dict):
        function = tool.get('function')
        name = (function if isinstance(function, dict) else tool).get('name')
        return name if isinstance(name, str) and name else str(tool)
    return getattr(tool, 'name', getattr(tool, '__name__', str(tool)))


def _handoff_mcp_member(tool: Any, advertised: str) -> Any:
    """A prefixed MCP tool to share without its handle; the model still sees the prefix.

    ``name`` stays the server's own, so the target's rules apply as they do
    for the whole handle. A stdio tool is a function that carries the prefix itself.
    """
    if not hasattr(tool, 'to_openai_tool'):
        return tool

    def to_openai_tool():
        schema = tool.to_openai_tool()
        return {**schema, 'function': {**schema['function'], 'name': advertised}}

    member = copy.copy(tool)
    member.to_openai_tool = to_openai_tool
    return member


def _handoff_tool_members(tool: Any) -> List[tuple]:
    """``(names, tool)`` for each tool behind ``tool``: MCP handles and lists expand.

    ``names`` is the name the model sees, the name the tool's own calls are
    checked under, and the MCP server's name for it. They differ only under a
    server prefix. ``blocked_tools`` may use any of them, permission rules the
    first two.
    """
    def original(t, name):
        return getattr(t, '__original_name__', name)

    from .tool_execution import _loaded_mcp_class
    mcp_class = _loaded_mcp_class()
    if mcp_class is not None and isinstance(tool, mcp_class):
        members = []
        for member in tool:
            own = _handoff_tool_name(member)
            members.append(((getattr(member, '__name__', own), own, original(member, own)), member))
        return members
    flat = [(_handoff_tool_name(t), t) for t in (tool if isinstance(tool, list) else [tool])]
    return [((name, name, original(t, name)), t) for name, t in flat]


def _handoff_tool_list(agent: Any) -> List[Any]:
    """``agent.tools`` as a list; a lone MCP handle counts as one entry."""
    tools = getattr(agent, 'tools', None) or []
    return list(tools) if isinstance(tools, (list, tuple, set)) else [tools]


def _filter_handoff_tools(tools: List[Any], allowed: Callable[[tuple], bool]) -> List[Any]:
    """Keep the tools whose names are ``allowed``.

    An MCP handle or nested list stays whole when all its members are allowed;
    otherwise only the allowed members are kept.
    """
    kept: List[Any] = []
    for tool in tools:
        members = _handoff_tool_members(tool)
        allowed_members = [(names, m) for names, m in members if allowed(names)]
        if len(allowed_members) == len(members):
            kept.append(tool)
        else:
            kept.extend(
                m if names[0] == names[-1] else _handoff_mcp_member(m, names[0])
                for names, m in allowed_members
            )
    return kept


class _SharedTools(list):
    """The tools that a handoff gives the target, with the agents whose rules come with them."""

    shared_by: tuple = ()


def _source_permits_tool(agent: 'Agent', tool_name: str, own_name: Optional[str] = None) -> bool:
    """Whether the source agent's own rules let it use ``tool_name`` (#7944).

    A tool offered with the prefix of its MCP server also has the server's
    ``own_name``. A preset counts for both names; the rules look it up themselves.

    Counts what was configured on the source: ``permissions`` rules, a named
    preset (``approval="read_only"``) and ``PermissionMode`` PLAN / DONT_ASK.
    The process-wide default deny set (``PRAISONAI_TOOL_SAFETY``) does not
    count: every agent, the target included, already applies it for itself, so
    a target that was approved for such a tool keeps it.
    """
    # Duck-typed sources (and mocks) carry no permission rules to read.
    from .agent import Agent as AgentCls
    if not isinstance(agent, AgentCls):
        return True
    for name in {tool_name, own_name or tool_name} & agent._perm_deny:
        if isinstance(agent._approval_config, str) or name not in agent._resolve_default_deny_set():
            return False
    if agent._perm_allow is not None and tool_name not in agent._perm_allow:
        return False
    manager = agent._permission_manager
    # Nothing runs here, so a one-time approval or denial must not be used up.
    with manager.preview() if manager is not None else nullcontext():
        if (not agent._is_bypass_mode()
                and agent._check_permission_manager_deny(tool_name) is not None):
            return False
        decision = agent._resolve_permission_mode_decision(tool_name)
    return decision is None or bool(decision.approved)


@dataclass
class HandoffInputData:
    """Data passed to a handoff target agent."""
    messages: list = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    source_agent: Optional[str] = None
    handoff_depth: int = 0
    handoff_chain: List[str] = field(default_factory=list)

@dataclass 
class HandoffResult:
    """
    Result of a handoff operation.
    
    Now includes typed outcome information while maintaining backward
    compatibility with the legacy boolean success field.
    """
    success: bool
    response: Optional[str] = None
    target_agent: Optional[str] = None
    source_agent: Optional[str] = None
    duration_seconds: float = 0.0
    error: Optional[str] = None
    handoff_depth: int = 0
    
    # New typed outcome field
    outcome: Optional[AgentRunOutcome] = None
    
    def __post_init__(self):
        """Initialize outcome field if not provided."""
        if self.outcome is None:
            # Create outcome based on legacy success field
            if self.success:
                self.outcome = AgentRunOutcome.success(
                    output=self.response or "",
                    elapsed_s=self.duration_seconds,
                    agent_name=self.target_agent,
                    context={
                        "source_agent": self.source_agent,
                        "handoff_depth": self.handoff_depth,
                    }
                )
            else:
                error_text = (self.error or "").lower()
                context = {
                    "source_agent": self.source_agent,
                    "handoff_depth": self.handoff_depth,
                }
                if any(keyword in error_text for keyword in ["timeout", "timed out"]):
                    self.outcome = AgentRunOutcome.timeout(
                        error=self.error or "Handoff failed",
                        elapsed_s=self.duration_seconds,
                        agent_name=self.target_agent,
                        context=context,
                    )
                else:
                    self.outcome = AgentRunOutcome.failure(
                        error=self.error or "Handoff failed",
                        elapsed_s=self.duration_seconds,
                        agent_name=self.target_agent,
                        context=context,
                    )
    
    @classmethod
    def from_outcome(
        cls,
        outcome: AgentRunOutcome,
        target_agent: Optional[str] = None,
        source_agent: Optional[str] = None,
        handoff_depth: int = 0,
    ) -> "HandoffResult":
        """Create HandoffResult from AgentRunOutcome."""
        return cls(
            success=outcome.is_success(),
            response=outcome.output,
            target_agent=target_agent or outcome.agent_name,
            source_agent=source_agent,
            duration_seconds=outcome.elapsed_s,
            error=outcome.error,
            handoff_depth=handoff_depth,
            outcome=outcome,
        )
    
    
class _HandoffDeadlineExpired(asyncio.TimeoutError):
    """The handoff's own wait expired."""


async def _wait_for_handoff(run, timeout: float) -> Any:
    """Keep the timeout of the wait distinct from a timeout raised by the target."""
    if not timeout > 0:
        return await run

    # wait_for runs a positive-timeout coroutine in the caller's task on 3.12+.
    if sys.version_info >= (3, 12):
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                return await run
        except asyncio.TimeoutError as err:
            if deadline.expired():
                raise _HandoffDeadlineExpired from err
            raise

    # Here it runs in a task: hand back the context variables it sets, such as answers to approvals.
    from ..hooks.middleware import _keep_changes
    before, after = contextvars.copy_context(), []
    caller_marks = _active_waiting_marks()

    async def keep_context():
        with _inherit_waiting(caller_marks):
            try:
                return await run
            finally:
                after.append(contextvars.copy_context())

    task = asyncio.ensure_future(keep_context())
    try:
        try:
            done, _ = await asyncio.wait((task,), timeout=timeout)
        except asyncio.CancelledError:
            task.cancel()
            await asyncio.wait((task,))  # unlike gather(), it never cancels the task again
            raise
        if task in done:
            return task.result()

        task.cancel()
        await asyncio.wait((task,))
        if task.cancelled():
            raise _HandoffDeadlineExpired
        try:
            return task.result()
        except asyncio.TimeoutError as err:
            raise _HandoffDeadlineExpired from err
    finally:
        if after:
            _keep_changes(after[0], before)


def _remaining(deadline: Optional[float]) -> Optional[float]:
    """Seconds until ``deadline`` (``time.monotonic()``), or None without one."""
    if deadline is None:
        return None
    return min(threading.TIMEOUT_MAX, max(0.0, deadline - time.monotonic()))


def _context_until(deadline: Optional[float]) -> contextvars.Context:
    """A copy of this context for a target's thread: once abandoned, it sends no request and starts no tool."""
    from ..utils.turn_limit import run_deadline
    ctx = contextvars.copy_context()
    if deadline is not None:
        outer = run_deadline.get()
        ctx.run(run_deadline.set, deadline if outer is None else min(deadline, outer))
    return ctx


class Handoff:
    """
    Represents a handoff configuration for delegating tasks to another agent.
    
    Handoffs are represented as tools to the LLM, allowing agents to transfer
    control to specialized agents for specific tasks.
    
    This is the unified mechanism for agent-to-agent task transfer, supporting:
    - LLM-driven handoffs (via tool calls)
    - Programmatic handoffs (direct Python API)
    - Async handoffs with concurrency control
    - Cycle detection and depth limiting
    - Configurable context policies
    """

    # Class-level lock guarding lazy creation of each instance's async
    # semaphore. The semaphore itself is per-instance (so every Handoff
    # enforces its own max_concurrent), but the brief init critical section is
    # only ever touched under this shared threading.Lock, which keeps
    # double-checked lazy creation thread-safe without a per-instance lock.
    _semaphore_lock: threading.Lock = threading.Lock()

    def __init__(
        self,
        agent: 'Agent',
        tool_name_override: Optional[str] = None,
        tool_description_override: Optional[str] = None,
        on_handoff: Optional[Callable] = None,
        input_type: Optional[type] = None,
        input_filter: Optional[Union[Callable[[HandoffInputData], HandoffInputData], List[Callable[[HandoffInputData], HandoffInputData]]]] = None,
        config: Optional[HandoffConfig] = None,
    ):
        """
        Initialize a Handoff configuration.
        
        Args:
            agent: The target agent to hand off to
            tool_name_override: Custom tool name (defaults to transfer_to_<agent_name>)
            tool_description_override: Custom tool description
            on_handoff: Callback function executed when handoff is invoked
            input_type: Type of input expected by the handoff (for structured data)
            input_filter: Function or list of functions to filter/transform input.
                When a list is provided, filters are applied in order (chaining).
            config: HandoffConfig for advanced settings (context policy, timeouts, etc.)
        """
        self.agent = agent
        self.tool_name_override = tool_name_override
        self.tool_description_override = tool_description_override
        self.on_handoff = on_handoff
        self.input_type = input_type
        self.input_filter = input_filter
        # Own a copy so a HandoffConfig shared by several handoffs stays a template.
        if config is None:
            self.config = HandoffConfig()
        else:
            policy = config.tool_policy
            self.config = dataclasses.replace(
                config,
                tool_policy=dataclasses.replace(policy, blocked_tools=list(policy.blocked_tools)),
            )

        # Instance-level concurrency control. Each Handoff enforces its own
        # max_concurrent instead of sharing one process-wide semaphore, so
        # different handoffs don't silently override each other's limits based
        # on execution order. The async semaphore is created lazily (and
        # recreated if bound to a stale event loop) since it binds to the
        # running loop on first use.
        self._semaphore: Optional[asyncio.Semaphore] = None
        self._semaphore_loop: Optional[asyncio.AbstractEventLoop] = None
        # Same limit for the sync paths (handoff_to() and the handoff tool).
        self._sync_semaphore: Optional[threading.Semaphore] = (
            threading.Semaphore(self.config.max_concurrent)
            if self.config.max_concurrent > 0 else None
        )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        for name in ("_sync_semaphore", "_semaphore", "_semaphore_loop"):
            state.pop(name, None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._semaphore = None
        self._semaphore_loop = None
        self._sync_semaphore = (
            threading.Semaphore(self.config.max_concurrent)
            if self.config.max_concurrent > 0 else None
        )

    def _get_semaphore(self) -> Optional[asyncio.Semaphore]:
        """Return this handoff's async semaphore, bound to the current loop.

        Returns None when concurrency limiting is disabled (max_concurrent <= 0).
        The semaphore is created lazily and recreated if the running event loop
        differs from the one it was originally bound to, so a process that calls
        asyncio.run(...) more than once doesn't crash with a "bound to a
        different event loop" RuntimeError.
        """
        if self.config.max_concurrent <= 0:
            return None
        try:
            current_loop = asyncio.get_event_loop()
        except RuntimeError:
            current_loop = None
        with self._semaphore_lock:
            if self._semaphore is None or self._semaphore_loop is not current_loop:
                self._semaphore = asyncio.Semaphore(self.config.max_concurrent)
                self._semaphore_loop = current_loop
            return self._semaphore
        
    @property
    def tool_name(self) -> str:
        """Get the tool name for this handoff."""
        if self.tool_name_override:
            return self.tool_name_override
        return self.default_tool_name()
        
    @property
    def tool_description(self) -> str:
        """Get the tool description for this handoff."""
        if self.tool_description_override:
            return self.tool_description_override
        return self.default_tool_description()
        
    def default_tool_name(self) -> str:
        """Generate default tool name based on agent name."""
        return _default_tool_name("transfer_to_", self.agent.name)
        
    def default_tool_description(self) -> str:
        """Generate default tool description based on agent role and goal."""
        agent_desc = f"Transfer task to {self.agent.name}"
        if hasattr(self.agent, 'role') and self.agent.role:
            agent_desc += f" ({self.agent.role})"
        if hasattr(self.agent, 'goal') and self.agent.goal:
            agent_desc += f" - {self.agent.goal}"
        return agent_desc
        
    def _compute_effective_tools(self, source_agent: 'Agent') -> List[Any] | None:
        """
        Compute the effective tool set for the target agent based on tool policy.
        
        Args:
            source_agent: The agent initiating the handoff
            
        Returns:
            List of tools the target agent should have access to during handoff.
            Returns None to indicate unrestricted access (for passthrough mode without blocked tools).
            Returns [] to indicate no tools allowed (for intersect mode with empty intersection).
        """
        policy = self.config.tool_policy
        
        target_tools = _handoff_tool_list(self.agent)

        def blocked(names):
            return any(name in policy.blocked_tools for name in names)

        if policy.mode == "passthrough":
            # Legacy behavior - target keeps its full tool set, minus blocked tools
            if not policy.blocked_tools:
                # No restrictions - return None so chat() uses the agent's configured tools
                return None
            # Filter out blocked tools
            return _filter_handoff_tools(target_tools, lambda names: not blocked(names))
        else:  # intersect mode (default)
            # Security by default - intersection of source and target tools
            source_tool_names = {
                names[0]
                for tool in _handoff_tool_list(source_agent)
                for names, _ in _handoff_tool_members(tool)
                if _source_permits_tool(source_agent, *names[:2])
            }
            effective_tools = _SharedTools(_filter_handoff_tools(
                target_tools,
                lambda names: names[0] in source_tool_names and not blocked(names),
            ))
            # An ``ask`` or a rule on arguments is decided at each call of the target.
            from .agent import Agent as AgentCls
            if isinstance(source_agent, AgentCls):
                from .tool_execution import _tools_shared_with
                effective_tools.shared_by = (*_tools_shared_with(source_agent), source_agent)
            
            # In intersect mode, empty list means no tools allowed - this is the security boundary
            return effective_tools
    
    @staticmethod
    def _extract_model_ref(agent: 'Agent') -> str:
        """Extract a model reference string from an agent configuration."""
        llm = getattr(agent, 'llm', None) or getattr(agent, 'model', None)
        if isinstance(llm, str):
            return llm
        if llm is not None:
            for attr in ('model', 'model_name', 'model_ref'):
                value = getattr(llm, attr, None)
                if isinstance(value, str) and value:
                    return value
        return DEFAULT_MODEL

    def _apply_seed(self, prior_messages: Optional[List[Any]]):
        """Prepend ``prior_messages`` to the target's ``chat_history``.

        Returns ``(seeded, original)`` where ``original`` is the list to restore
        on exit and ``seeded`` indicates a restore is needed. Callers MUST hold
        the per-agent seed lock around this + the chat call + ``_restore_seed``.
        """
        existing = getattr(self.agent, 'chat_history', None)
        if not isinstance(existing, list):
            return False, None
        try:
            prior = list(prior_messages or [])
        except TypeError:
            prior = []
        # Always run the call on a copy and restore the original on exit, even
        # with nothing to seed (ContextPolicy.NONE / ``as_tool()``): otherwise
        # each caller's turn was appended to the target's persistent history
        # and replayed to the next, unrelated caller (#6353).
        if prior and existing[:len(prior)] != prior:
            self.agent.chat_history = prior + existing
        else:
            self.agent.chat_history = list(existing)
        return True, existing

    def _restore_seed(self, seeded: bool, original: Optional[List[Any]]) -> None:
        """Restore the target's original ``chat_history`` after a seeded call."""
        if seeded:
            self.agent.chat_history = original

    def _refuse_waiting_target(self, source_agent: 'Agent') -> None:
        """Raise if the target waits for this handoff, which could then never start.

        This is no choice, unlike ``detect_cycles``: the target's history is locked until its
        own handoff ends.
        """
        if _is_waiting_here(_handoff_waiting_var.get().get(id(self.agent))):
            source_name = getattr(source_agent, "name", "unknown")
            raise HandoffCycleError(
                f"{self.agent.name} is waiting for this handoff, so it cannot take it. "
                "Continue without it.",
                source_agent=source_name,
                target_agent=self.agent.name,
                agent_id=source_name,
                cycle_path=_get_handoff_chain() + [self.agent.name],
            )

    @contextmanager
    def _mark_waiting(self):
        """Around the target's turn: a handoff back to it from in here is refused."""
        from .turn_lock import _place
        mark = {_place()}
        token = _handoff_waiting_var.set({**_handoff_waiting_var.get(), id(self.agent): mark})
        try:
            yield
        finally:
            mark.clear()
            _handoff_waiting_var.reset(token)

    @contextmanager
    def _seed_target_history(
        self, prior_messages: Optional[List[Any]], *, lock_timeout: Optional[float] = None
    ):
        """Temporarily seed the filtered handoff context onto the target agent.

        The configured ``context_policy``/``input_filter`` produce the messages the
        target should see; without seeding them the target only ever received the
        literal handoff prompt string and the configured policy had no effect.

        The seeding is *invocation-scoped*: the prior messages are prepended for the
        duration of this handoff and the target's original ``chat_history`` is
        restored on exit. This keeps handoff context from leaking into later
        handoffs or ordinary chats that reuse the same target agent, and stops the
        target prompt from growing across sequential handoffs.

        Because ``chat_history`` is shared mutable state on the target agent,
        concurrent handoffs to the *same* target (e.g. via ``parallel_handoffs``)
        would otherwise interleave and corrupt each other's context. The seed +
        chat call are serialized per target agent via a ``DualLock`` so each
        seeded turn stays atomic. This is the synchronous variant.
        """
        from .async_safety import _LockAcquireTimeout
        from .turn_lock import holding_turn

        lock = _get_handoff_seed_lock(self.agent)
        deadline = None if lock_timeout is None else time.monotonic() + lock_timeout
        with lock.sync(timeout=lock_timeout):
            # The target's own turn first: a chat() that is running keeps its history.
            with holding_turn(self.agent, _remaining(deadline)) as held:
                if not held:
                    raise _LockAcquireTimeout("The target's turn did not end in time")
                seeded, original = self._apply_seed(prior_messages)
                try:
                    yield
                finally:
                    self._restore_seed(seeded, original)

    @asynccontextmanager
    async def _seed_target_history_async(self, prior_messages: Optional[List[Any]]):
        """Async variant of :meth:`_seed_target_history`.

        Uses the per-target-agent lock's async side so overlapping awaited
        handoffs to the same agent serialize on the event loop instead of
        blocking it, keeping each seeded ``achat`` turn atomic.

        ``DualLock`` backs ``sync()`` and ``async_lock()`` onto one shared mutex,
        so ``async_lock()`` alone already excludes a concurrent *synchronous*
        handoff on another thread. We still take the inner ``sync()`` so the
        seed/restore reads as one explicit critical section; because
        ``async_lock()`` registers the event-loop thread as the mutex owner, that
        nested ``sync()`` is treated as re-entrant on the same thread instead of
        self-deadlocking against the mutex the async side already holds.
        """
        from .turn_lock import holding_aturn

        lock = _get_handoff_seed_lock(self.agent)
        async with lock.async_lock():
            with lock.sync():
                async with holding_aturn(self.agent):
                    seeded, original = self._apply_seed(prior_messages)
                    try:
                        yield
                    finally:
                        self._restore_seed(seeded, original)

    def _execute_with_runtime_resolution(
        self, 
        source_agent: 'Agent', 
        prompt: str, 
        effective_tools: Optional[List[Any]], 
        context: Dict[str, Any],
        prior_messages: Optional[List[Any]] = None,
    ) -> str:
        """Execute handoff through the target agent's full chat pipeline."""
        target_model_ref = self._extract_model_ref(self.agent)
        logger.debug(
            "Handoff to %s via agent.chat (model=%s, depth=%s)",
            getattr(self.agent, 'name', 'unknown'),
            target_model_ref,
            _get_handoff_depth(),
        )
        from .chat_mixin import _chat_or_raise_if_cut

        def _call():
            return self._raise_if_target_failed(
                _chat_or_raise_if_cut(self.agent, prompt, tools=effective_tools))

        return self._run_with_limits(source_agent, _call, prior_messages)

    def _call_with_history(
        self,
        call: Callable[[], Any],
        prior_messages: Optional[List[Any]],
        deadline: Optional[float],
        started: threading.Event,
        expired: Callable[[], BaseException],
        abandoned: Callable[[], bool] = lambda: False,
    ) -> Any:
        """Run ``call`` with the seeded history, whose lock this thread keeps until it returns.

        If the wait for the lock outlasts ``deadline``, or the caller has gone, ``call`` is
        not started and ``expired()`` is raised.
        """
        from .async_safety import _LockAcquireTimeout
        from .turn_lock import reports_begin

        token = _handoff_targets_var.set({**_handoff_targets_var.get(), id(self.agent): deadline})
        try:
            lock_timeout = _remaining(deadline)
            if lock_timeout == 0.0:
                raise expired()
            with ExitStack() as stack:
                try:
                    stack.enter_context(
                        self._seed_target_history(prior_messages, lock_timeout=lock_timeout)
                    )
                except _LockAcquireTimeout as exc:
                    raise expired() from exc
                with reports_begin(started, self.agent), self._mark_waiting():
                    # Look after the report: a caller that leaves now sees one or the other.
                    if _remaining(deadline) == 0.0 or abandoned():
                        started.clear()
                        raise expired()
                    return call()
        finally:
            _handoff_targets_var.reset(token)

    def _run_with_limits(
        self,
        source_agent: 'Agent',
        call: Callable[[], Any],
        prior_messages: Optional[List[Any]],
    ) -> Any:
        """Apply a shared deadline to admission, history locking and execution."""
        timeout = self.config.timeout_seconds
        if timeout != timeout:  # NaN must not silently disable the deadline.
            raise PraisonAIConfigError("Handoff timeout_seconds cannot be NaN")
        deadline = None
        if timeout and timeout > 0:
            deadline = time.monotonic() + min(timeout, threading.TIMEOUT_MAX)

        started = threading.Event()  # the target's turn has begun

        def timeout_error():
            source_name = getattr(source_agent, "name", "unknown")
            return HandoffTimeoutError(
                f"Handoff to {self.agent.name} timed out after {timeout}s",
                timeout_seconds=timeout,
                target_started=started.is_set(),
                source_agent=source_name,
                target_agent=self.agent.name,
                agent_id=source_name,
            )

        # A copied context can name a target locked by another worker.
        # Reentry is only safe on the thread that owns the target history.
        targets = _handoff_targets_var.get()
        target = id(self.agent)
        if target in targets and _get_handoff_seed_lock(self.agent)._is_owned_by_current_thread():
            outer_deadline = targets[target]
            if deadline is not None and (outer_deadline is None or deadline < outer_deadline):
                raise PraisonAIConfigError(
                    "A reentrant sync handoff cannot set an earlier deadline than its outer handoff"
                )
            if outer_deadline is not None and time.monotonic() >= outer_deadline:
                raise timeout_error()
            with self._seed_target_history(prior_messages):
                return call()

        self._refuse_waiting_target(source_agent)
        semaphore = self._sync_semaphore
        # Reject expired waits before allocating a worker thread.
        if semaphore is not None and not semaphore.acquire(timeout=_remaining(deadline)):
            raise timeout_error()

        def _limited():
            try:
                return self._call_with_history(call, prior_messages, deadline, started, timeout_error)
            finally:
                if semaphore is not None:
                    semaphore.release()

        if deadline is None:
            return _limited()

        outcome: Dict[str, Any] = {}

        def _worker():
            try:
                outcome["response"] = ctx.run(_limited)
            except BaseException as e:  # re-raised on the caller's thread
                # A stop at the deadline is the deadline; an earlier one is the target's own.
                expired = isinstance(e, InterruptedError) and _remaining(deadline) == 0.0
                outcome["error"] = timeout_error() if expired else e

        try:
            ctx = _context_until(deadline)
            worker = threading.Thread(
                target=_worker, name=f"handoff-{self.agent.name}", daemon=True
            )
            worker.start()
        except Exception:
            if semaphore is not None:
                semaphore.release()
            raise

        # A running target cannot be killed. It keeps its slot and history
        # lock until it exits; only queued work is prevented from starting.
        worker.join(_remaining(deadline))
        # An answer or an error that is there counts, even if this thread woke up late.
        if not outcome:
            raise timeout_error()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["response"]

    def _raise_if_target_failed(self, response: Any) -> Any:
        """Re-raise the target's failed turn so every caller reports failure.

        ``chat()``/``achat()`` return None and keep the cause on
        ``agent._last_error`` when the LLM call fails; treating that as a
        successful handoff hid the failure from the source agent.
        """
        if response is not None:
            return response
        err = getattr(self.agent, '_last_error', None)
        if isinstance(err, BaseException):
            raise err
        raise RuntimeError("The target turn produced no response")

    async def _execute_with_runtime_resolution_async(
        self, 
        source_agent: 'Agent', 
        prompt: str, 
        effective_tools: Optional[List[Any]], 
        context: Dict[str, Any],
        prior_messages: Optional[List[Any]] = None,
        started: Optional[threading.Event] = None,
    ) -> str:
        """Execute handoff through the target agent's full async chat pipeline.

        ``started`` is set when the target's turn begins, after the wait for its history.
        A target without an async ``achat`` runs on a thread, see :meth:`_run_chat_on_thread`.
        """
        target_model_ref = self._extract_model_ref(self.agent)
        logger.debug(
            "Async handoff to %s via agent chat (model=%s, depth=%s)",
            getattr(self.agent, 'name', 'unknown'),
            target_model_ref,
            _get_handoff_depth(),
        )
        from .chat_mixin import _achat_or_raise_if_cut
        from .turn_lock import reports_begin

        self._refuse_waiting_target(source_agent)
        started = started or threading.Event()
        async_chat = getattr(self.agent, 'achat', None)
        if not (callable(async_chat) and inspect.iscoroutinefunction(async_chat)):
            return await self._run_chat_on_thread(prompt, effective_tools, prior_messages, started)
        async with self._seed_target_history_async(prior_messages):
            with reports_begin(started, self.agent), self._mark_waiting():
                response = await _achat_or_raise_if_cut(self.agent, prompt, tools=effective_tools)
            return self._raise_if_target_failed(response)

    async def _run_chat_on_thread(
        self,
        prompt: str,
        effective_tools: Optional[List[Any]],
        prior_messages: Optional[List[Any]],
        started: threading.Event,
    ) -> Any:
        """Await ``agent.chat()`` on a worker thread, for a target without an async ``achat``.

        A cancel does not reach that thread. So the thread, not this task, holds the
        seeded history and its lock, and gives them back when the target really ends.
        """
        from .chat_mixin import _chat_or_raise_if_cut, _stop_scope
        from .tool_execution import abandoned_stop

        timeout = self.config.timeout_seconds
        deadline = time.monotonic() + min(timeout, threading.TIMEOUT_MAX) if timeout > 0 else None
        stop = abandoned_stop()

        def _call():
            return self._raise_if_target_failed(
                _chat_or_raise_if_cut(self.agent, prompt, tools=effective_tools))

        def _worker():
            try:
                return self._call_with_history(
                    _call, prior_messages, deadline, started, _HandoffDeadlineExpired, stop.is_set)
            except InterruptedError as err:
                if _remaining(deadline) == 0.0:  # stopped by the handoff's own limit
                    raise _HandoffDeadlineExpired from err
                raise

        # Handoffs of this loop queue here first, so that they do not fill the thread pool.
        async with _get_handoff_seed_lock(self.agent)._get_async_lock():
            with _stop_scope(stop):  # set only if nobody waits for the thread any more
                fut = asyncio.get_running_loop().run_in_executor(
                    None, _context_until(deadline).run, _worker)
                try:
                    return await fut
                except BaseException:
                    if not fut.done() or fut.cancelled():
                        stop.set()
                    raise

    def _trace_handoff(self, source_agent: 'Agent', context: Optional[Dict[str, Any]], reason: Optional[str] = None) -> None:
        """Record the hand-off on the replay trace (no-op when tracing is off)."""
        from ..trace.context_events import get_context_emitter
        emitter = get_context_emitter()
        if not emitter._enabled:
            return
        context = dict(context or {})
        if reason is None:
            reason = context.get("reason") or context.get("task") or context.get("prompt")
        policy = getattr(self.config, "context_policy", None)
        emitter.agent_handoff(
            getattr(source_agent, "name", None) or "agent",
            getattr(self.agent, "name", None),
            reason=emitter._preview(reason) if reason is not None else None,
            context_passed={
                "context_policy": getattr(policy, "value", policy),
                "args": context,
            },
            kind="handoff",
        )

    def _check_safety(self, source_agent: 'Agent') -> None:
        """
        Check safety constraints before handoff.
        
        Raises:
            HandoffCycleError: If cycle detected
            HandoffDepthError: If max depth exceeded
        """
        target_name = self.agent.name
        
        # Check for cycles
        if self.config.detect_cycles:
            chain = _get_handoff_chain()
            if target_name in chain:
                cycle_path = chain + [target_name]
                raise HandoffCycleError(
                    f"Handoff cycle detected: {' -> '.join(cycle_path)}",
                    source_agent=source_agent.name if hasattr(source_agent, 'name') else 'unknown',
                    target_agent=target_name,
                    agent_id=source_agent.name if hasattr(source_agent, 'name') else 'unknown',
                    cycle_path=cycle_path
                )
        
        # Check depth
        current_depth = _get_handoff_depth()
        if current_depth >= self.config.max_depth:
            raise HandoffDepthError(
                f"Max handoff depth exceeded: {current_depth + 1} > {self.config.max_depth}",
                source_agent=source_agent.name if hasattr(source_agent, 'name') else 'unknown',
                target_agent=target_name,
                agent_id=source_agent.name if hasattr(source_agent, 'name') else 'unknown',
                max_depth=self.config.max_depth,
                current_depth=current_depth + 1
            )
    
    def _prepare_context(self, source_agent: 'Agent', kwargs: Dict[str, Any]) -> HandoffInputData:
        """
        Prepare context data for handoff based on context policy.
        
        Args:
            source_agent: The source agent
            kwargs: Additional kwargs from tool call
            
        Returns:
            HandoffInputData with filtered context
        """
        messages = getattr(source_agent, 'chat_history', [])
        
        # Apply context policy
        if self.config.context_policy == ContextPolicy.NONE:
            filtered_messages = []
        elif self.config.context_policy in (ContextPolicy.LAST_N, ContextPolicy.SUMMARY):
            if self.config.preserve_system:
                system_msgs = [m for m in messages if isinstance(m, dict) and m.get('role') == 'system']
                base = [m for m in messages if not (isinstance(m, dict) and m.get('role') == 'system')]
            else:
                system_msgs, base = [], list(messages)
            if self.config.context_policy == ContextPolicy.LAST_N:
                tail = _tool_pair_safe_tail(base, self.config.max_context_messages)
            else:
                # SUMMARY: the first user message (the task goal) + last few
                # messages. An LLM summary stays opt-in via ``input_filter``.
                tail = _tool_pair_safe_tail(base, 3)
                goal = next((m for m in base if isinstance(m, dict) and m.get('role') == 'user'), None)
                if goal is not None and not any(m is goal for m in tail):
                    tail = [goal] + tail
            filtered_messages = system_msgs + tail
        else:  # FULL
            filtered_messages = messages[:]
        
        handoff_data = HandoffInputData(
            messages=filtered_messages,
            context={'source_agent': source_agent.name, **kwargs},
            source_agent=source_agent.name,
            handoff_depth=_get_handoff_depth(),
            handoff_chain=_get_handoff_chain()[:],
        )
        
        # Apply custom input filter(s) if provided
        # Supports both single filter and list of filters for chaining
        if self.input_filter:
            if isinstance(self.input_filter, list):
                for filter_fn in self.input_filter:
                    handoff_data = filter_fn(handoff_data)
            else:
                handoff_data = self.input_filter(handoff_data)
        
        return handoff_data
    
    def _execute_callback(self, callback: Optional[Callable], source_agent: 'Agent', 
                          kwargs: Dict[str, Any], result: Optional[HandoffResult] = None) -> None:
        """Execute a callback with appropriate arguments."""
        if not callback:
            return
        try:
            sig = inspect.signature(callback)
            params = list(sig.parameters.values())
            num_params = len([p for p in params if p.default == inspect.Parameter.empty 
                             and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)])
            
            if num_params == 0:
                callback()
            elif num_params == 1:
                callback(source_agent if not result else result)
            elif num_params >= 2:
                if result:
                    callback(source_agent, result)
                elif self.input_type and kwargs:
                    try:
                        input_data = self.input_type(**kwargs)
                        callback(source_agent, input_data)
                    except TypeError:
                        callback(source_agent, kwargs)
                else:
                    callback(source_agent, kwargs or {})
        except Exception as e:
            logger.error(f"Callback error: {e}")
    
    def execute_programmatic(
        self,
        source_agent: 'Agent',
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> HandoffResult:
        """
        Execute handoff programmatically (not via LLM tool call).
        
        This is the unified programmatic handoff API that replaces Agent.delegate().
        
        Args:
            source_agent: The agent initiating the handoff
            prompt: The task/prompt to pass to target agent
            context: Optional additional context
            
        Returns:
            HandoffResult with response or error
        """
        start_time = time.time()
        kwargs = context or {}
        pushed = False
        
        try:
            # Safety checks (may raise before anything is pushed for this call)
            self._check_safety(source_agent)
            
            # Track handoff chain
            _push_handoff(source_agent.name, source_agent, self.agent)
            pushed = True
            self._trace_handoff(source_agent, kwargs, reason=prompt)
            
            # Execute on_handoff callback
            self._execute_callback(self.config.on_handoff or self.on_handoff, source_agent, kwargs)
            
            # Prepare context per the configured context_policy/input_filter and
            # thread the filtered history through to the target agent.
            handoff_data = self._prepare_context(source_agent, kwargs)
            
            # Build prompt with context
            context_prefix = f"[Handoff from {source_agent.name}] "
            if kwargs:
                context_prefix += f"Context: {kwargs} "
            full_prompt = context_prefix + prompt
            
            logger.info(f"Programmatic handoff to {self.agent.name}")
            
            # Compute effective tools based on tool policy
            effective_tools = self._compute_effective_tools(source_agent)
            
            # Resolve runtime at turn-time instead of using construction-time pin
            response = self._execute_with_runtime_resolution(
                source_agent, full_prompt, effective_tools, kwargs,
                prior_messages=handoff_data.messages,
            )
            
            result = HandoffResult(
                success=True,
                response=str(response) if response else "",
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                handoff_depth=_get_handoff_depth(),
            )
            
            # Execute on_complete callback
            self._execute_callback(self.config.on_complete, source_agent, kwargs, result)
            
            # Call on_delegation hook on source agent's memory
            if (hasattr(source_agent, '_memory_instance') and 
                source_agent._memory_instance and
                hasattr(source_agent._memory_instance, 'on_delegation')):
                try:
                    source_agent._memory_instance.on_delegation(
                        task=full_prompt,
                        result=result.response or "",
                        agent_name=self.agent.name,
                        metadata={"handoff_depth": result.handoff_depth}
                    )
                except Exception as e:
                    logger.warning(f"[{source_agent.name}] Memory on_delegation hook failed: {e}")
            
            return result
            
        except (HandoffCycleError, HandoffDepthError, HandoffTimeoutError) as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            raise
        except Exception as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            logger.error(f"Handoff error: {e}")
            return result
        finally:
            if pushed:
                _pop_handoff()
    
    async def execute_async(
        self,
        source_agent: 'Agent',
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> HandoffResult:
        """
        Execute handoff asynchronously with concurrency control.
        
        Args:
            source_agent: The agent initiating the handoff
            prompt: The task/prompt to pass to target agent
            context: Optional additional context
            
        Returns:
            HandoffResult with response or error
        """
        # Per-instance semaphore, bound to the current event loop
        semaphore = self._get_semaphore()
        started = threading.Event()  # the target's turn has begun
        
        start_time = time.time()
        kwargs = context or {}
        
        async def _execute():
            pushed = False
            try:
                # Safety checks (may raise before anything is pushed for this call)
                self._check_safety(source_agent)
                _push_handoff(source_agent.name, source_agent, self.agent)
                pushed = True
                self._trace_handoff(source_agent, kwargs, reason=prompt)
                
                # Execute callback
                self._execute_callback(self.config.on_handoff or self.on_handoff, source_agent, kwargs)
                
                # Prepare context per the configured context_policy/input_filter
                # and thread the filtered history through to the target agent.
                handoff_data = self._prepare_context(source_agent, kwargs)
                
                # Build prompt
                context_prefix = f"[Handoff from {source_agent.name}] "
                if kwargs:
                    context_prefix += f"Context: {kwargs} "
                full_prompt = context_prefix + prompt
                
                logger.info(f"Async handoff to {self.agent.name}")
                
                # Compute effective tools based on tool policy
                effective_tools = self._compute_effective_tools(source_agent)
                
                # Resolve runtime at turn-time for async execution
                response = await self._execute_with_runtime_resolution_async(
                    source_agent, full_prompt, effective_tools, kwargs,
                    prior_messages=handoff_data.messages, started=started,
                )
                
                result = HandoffResult(
                    success=True,
                    response=str(response) if response else "",
                    target_agent=self.agent.name,
                    source_agent=source_agent.name,
                    duration_seconds=time.time() - start_time,
                    handoff_depth=_get_handoff_depth(),
                )
                
                # Call on_delegation hook on source agent's memory
                if (hasattr(source_agent, '_memory_instance') and 
                    source_agent._memory_instance and
                    hasattr(source_agent._memory_instance, 'on_delegation')):
                    try:
                        source_agent._memory_instance.on_delegation(
                            task=full_prompt,
                            result=result.response or "",
                            agent_name=self.agent.name,
                            metadata={"handoff_depth": result.handoff_depth}
                        )
                    except Exception as e:
                        logger.warning(f"[{source_agent.name}] Memory on_delegation hook failed: {e}")
                
                return result
            finally:
                if pushed:
                    _pop_handoff()
        
        try:
            if semaphore is not None:
                self._refuse_waiting_target(source_agent)  # not after a wait for its own slot
                async with semaphore:
                    result = await _wait_for_handoff(_execute(), self.config.timeout_seconds)
            else:
                result = await _wait_for_handoff(_execute(), self.config.timeout_seconds)
            
            self._execute_callback(self.config.on_complete, source_agent, kwargs, result)
            return result
            
        except asyncio.TimeoutError as err:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=f"Timeout after {self.config.timeout_seconds}s",
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            raise HandoffTimeoutError(
                f"Handoff to {self.agent.name} timed out after {self.config.timeout_seconds}s",
                timeout_seconds=self.config.timeout_seconds,
                target_started=isinstance(err, _HandoffDeadlineExpired) and started.is_set(),
                source_agent=source_agent.name if hasattr(source_agent, "name") else "unknown",
                target_agent=self.agent.name,
                agent_id=source_agent.name if hasattr(source_agent, "name") else "unknown"
            )
        except Exception as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            if isinstance(e, (HandoffCycleError, HandoffDepthError)):
                raise
            return result
    
    def to_tool_function(self, source_agent: 'Agent') -> Callable:
        """
        Convert this handoff to a tool function that can be called by the LLM.
        
        Args:
            source_agent: The agent that will be using this handoff
            
        Returns:
            A callable function that performs the handoff
        """
        def handoff_tool(**kwargs):
            """Execute the handoff to the target agent."""
            start_time = time.time()
            pushed = False
            
            try:
                # Safety checks (may raise before anything is pushed for this call)
                self._check_safety(source_agent)
                
                # Track handoff chain
                _push_handoff(source_agent.name, source_agent, self.agent)
                pushed = True
                self._trace_handoff(source_agent, kwargs, reason=None)
                
                # Execute on_handoff callback
                self._execute_callback(self.config.on_handoff or self.on_handoff, source_agent, kwargs)
                
                # Prepare handoff data with context policy
                handoff_data = self._prepare_context(_with_the_conversation(source_agent), kwargs)
                
                # Get the last user message or context to pass to target agent.
                # Track the index of the message chosen for ``prompt`` so exactly
                # that item is excluded from the seeded history (it may not be the
                # final list item if an assistant/tool message follows it).
                last_message = None
                selected_index = None
                for i in range(len(handoff_data.messages) - 1, -1, -1):
                    msg = handoff_data.messages[i]
                    if isinstance(msg, dict) and msg.get('role') == 'user':
                        last_message = msg.get('content', '')
                        selected_index = i
                        break
                
                if not last_message and handoff_data.messages:
                    selected_index = len(handoff_data.messages) - 1
                    last_msg = handoff_data.messages[selected_index]
                    if isinstance(last_msg, dict):
                        last_message = last_msg.get('content', '')
                    else:
                        last_message = str(last_msg)

                # Tool-style handoff (as_tool): ContextPolicy.NONE discards the
                # history, so the prompt must come from the generated ``task``/
                # ``prompt`` argument instead. Without this the sub-agent would
                # never run and the tool would report a hollow "completed". The
                # task is the sub-agent's whole instruction, so it is passed
                # verbatim rather than wrapped in a ``[Handoff from …]`` prefix.
                task_prompt = None
                if not last_message and not self.input_type:
                    task_prompt = kwargs.get('task') or kwargs.get('prompt')
                    if task_prompt:
                        last_message = str(task_prompt)

                # Prepare context information
                context_info = f"[Handoff from {source_agent.name}] "
                if kwargs and self.input_type:
                    context_info += f"Context: {kwargs} "
                
                # Execute the target agent with tool boundary enforcement
                if last_message:
                    prompt = last_message if task_prompt else context_info + last_message
                    logger.info(f"Handing off to {self.agent.name} with prompt: {prompt}")
                    
                    # Compute effective tools based on tool policy
                    effective_tools = self._compute_effective_tools(source_agent)
                    
                    # Resolve runtime at turn-time for tool function execution.
                    # The selected message is already folded into ``prompt`` above,
                    # so exclude exactly that item from the seeded history to avoid
                    # duplicating it while preserving any messages that follow it.
                    if selected_index is None:
                        prior_messages = list(handoff_data.messages)
                    else:
                        prior_messages = (
                            handoff_data.messages[:selected_index]
                            + handoff_data.messages[selected_index + 1:]
                        )
                    response = self._execute_with_runtime_resolution(
                        source_agent, prompt, effective_tools, kwargs,
                        prior_messages=prior_messages,
                    )
                    
                    result = HandoffResult(
                        success=True,
                        response=str(response) if response else "",
                        target_agent=self.agent.name,
                        source_agent=source_agent.name,
                        duration_seconds=time.time() - start_time,
                        handoff_depth=_get_handoff_depth(),
                    )
                    self._execute_callback(self.config.on_complete, source_agent, kwargs, result)
                    
                    # Call on_delegation hook on source agent's memory
                    if (hasattr(source_agent, '_memory_instance') and 
                        source_agent._memory_instance and
                        hasattr(source_agent._memory_instance, 'on_delegation')):
                        try:
                            source_agent._memory_instance.on_delegation(
                                task=prompt,
                                result=result.response or "",
                                agent_name=self.agent.name,
                                metadata={"handoff_depth": result.handoff_depth}
                            )
                        except Exception as e:
                            logger.warning(f"[{source_agent.name}] Memory on_delegation hook failed: {e}")
                    
                    return f"Handoff successful. {self.agent.name} response: {response}"
                
                return f"Handoff to {self.agent.name} completed, but no specific task was provided."
                    
            except HandoffCycleError as e:
                logger.error(f"Handoff cycle detected: {e}")
                return {"error": f"Handoff cycle detected - {e}", "handoff_failed": True}
            except HandoffDepthError as e:
                logger.error(f"Handoff depth exceeded: {e}")
                return {"error": f"Maximum handoff depth exceeded - {e}", "handoff_failed": True}
            except Exception as e:
                from .tool_execution import _stopped_inside

                logger.error(f"Error during handoff to {self.agent.name}: {str(e)}")
                result = HandoffResult(
                    success=False,
                    target_agent=self.agent.name,
                    source_agent=source_agent.name,
                    duration_seconds=time.time() - start_time,
                    error=str(e),
                )
                self._execute_callback(self.config.on_error, source_agent, kwargs, result)
                # Structured error so tool-failure handling (telemetry, hooks,
                # run status) sees a failed call rather than a success string
                failed = {"error": f"Error during handoff to {self.agent.name}: {e}", "handoff_failed": True}
                if _stopped_inside(e):
                    failed["interrupted"] = True  # its tools may have run: never retried
                return failed
            finally:
                if pushed:
                    _pop_handoff()
        
        # Set function metadata for tool definition generation
        handoff_tool.__name__ = self.tool_name
        handoff_tool.__doc__ = self.tool_description
        
        # Add input type annotations if provided
        if self.input_type and hasattr(self.input_type, '__annotations__'):
            sig_params = []
            for field_name, field_type in self.input_type.__annotations__.items():
                sig_params.append(
                    inspect.Parameter(
                        field_name,
                        inspect.Parameter.KEYWORD_ONLY,
                        annotation=field_type
                    )
                )
            handoff_tool.__signature__ = inspect.Signature(sig_params)
        elif self.config.context_policy == ContextPolicy.NONE:
            # Tool-style handoff (as_tool): no conversation context is passed, so
            # advertise an explicit ``task`` parameter the caller must fill. This
            # is what ``handoff_tool`` reads as the sub-agent's prompt above.
            handoff_tool.__signature__ = inspect.Signature([
                inspect.Parameter(
                    'task',
                    inspect.Parameter.KEYWORD_ONLY,
                    annotation=str,
                )
            ])
        
        return handoff_tool

def handoff(
    agent: 'Agent',
    tool_name_override: Optional[str] = None,
    tool_description_override: Optional[str] = None,
    on_handoff: Optional[Callable] = None,
    input_type: Optional[type] = None,
    input_filter: Optional[Callable[[HandoffInputData], HandoffInputData]] = None,
    config: Optional[HandoffConfig] = None,
    # Convenience kwargs that map to HandoffConfig
    context_policy: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    max_concurrent: Optional[int] = None,
    detect_cycles: Optional[bool] = None,
    max_depth: Optional[int] = None,
    # Tool security boundary kwargs (NEW)
    tool_policy_mode: Optional[Literal["intersect", "passthrough"]] = None,
    blocked_tools: Optional[List[str]] = None,
) -> Handoff:
    """
    Create a handoff configuration for delegating tasks to another agent.
    
    This is a convenience function that creates a Handoff instance with the
    specified configuration. It supports both the legacy API and the new
    unified HandoffConfig with tool security boundary enforcement.
    
    Args:
        agent: The target agent to hand off to
        tool_name_override: Custom tool name (defaults to transfer_to_<agent_name>)
        tool_description_override: Custom tool description
        on_handoff: Callback function executed when handoff is invoked
        input_type: Type of input expected by the handoff (for structured data)
        input_filter: Function to filter/transform input before passing to target agent
        config: HandoffConfig for advanced settings
        context_policy: Shorthand for config.context_policy ("full", "summary", "none", "last_n")
        timeout_seconds: Shorthand for config.timeout_seconds
        max_concurrent: Shorthand for config.max_concurrent
        detect_cycles: Shorthand for config.detect_cycles
        max_depth: Shorthand for config.max_depth
        tool_policy_mode: Tool boundary mode ("intersect" = secure by default, "passthrough" = legacy)
        blocked_tools: List of tool names to always block regardless of intersection
        
    Returns:
        A configured Handoff instance
        
    Example:
        ```python
        from praisonaiagents import Agent, handoff, HandoffConfig, HandoffToolPolicy
        
        billing_agent = Agent(name="Billing Agent")
        refund_agent = Agent(name="Refund Agent") 
        
        # Simple usage (secure by default - tools intersected)
        triage_agent = Agent(
            name="Triage Agent",
            handoffs=[billing_agent, handoff(refund_agent)]
        )
        
        # With tool security config
        triage_agent = Agent(
            name="Triage Agent", 
            handoffs=[
                handoff(billing_agent, 
                        tool_policy_mode="intersect",  # Only shared tools
                        blocked_tools=["execute_code", "shell_tools"]),
                handoff(refund_agent,
                        config=HandoffConfig(
                            tool_policy=HandoffToolPolicy(
                                mode="passthrough",  # Legacy behavior
                                blocked_tools=["dangerous_tool"]
                            )
                        ))
            ]
        )
        ```
    """
    # Build config from kwargs; copy a passed-in config so shorthand kwargs
    # never leak into other handoffs that share it.
    config = dataclasses.replace(config) if config is not None else HandoffConfig()
    
    # Apply convenience kwargs to config
    if context_policy is not None:
        config.context_policy = ContextPolicy(context_policy)
    if timeout_seconds is not None:
        config.timeout_seconds = timeout_seconds
    if max_concurrent is not None:
        config.max_concurrent = max_concurrent
    if detect_cycles is not None:
        config.detect_cycles = detect_cycles
    if max_depth is not None:
        config.max_depth = max_depth
    
    # Apply tool policy kwargs to config
    if tool_policy_mode is not None or blocked_tools is not None:
        # Create new tool policy with updated values
        config.tool_policy = HandoffToolPolicy(
            mode=tool_policy_mode if tool_policy_mode is not None else config.tool_policy.mode,
            blocked_tools=blocked_tools if blocked_tools is not None else config.tool_policy.blocked_tools
        )
    
    return Handoff(
        agent=agent,
        tool_name_override=tool_name_override,
        tool_description_override=tool_description_override,
        on_handoff=on_handoff,
        input_type=input_type,
        input_filter=input_filter,
        config=config,
    )

# Handoff filters - common patterns for filtering handoff data
class handoff_filters:
    """Common handoff input filters."""
    
    @staticmethod
    def remove_all_tools(data: HandoffInputData) -> HandoffInputData:
        """Remove all tool calls from the message history."""
        filtered_messages = []
        for msg in data.messages:
            if isinstance(msg, dict) and (msg.get('tool_calls') or msg.get('role') == 'tool'):
                # Skip messages with tool calls
                continue
            filtered_messages.append(msg)
        
        data.messages = filtered_messages
        return data
    
    @staticmethod
    def keep_last_n_messages(n: int) -> Callable[[HandoffInputData], HandoffInputData]:
        """Keep up to the last n messages, dropping incomplete tool exchanges."""
        def filter_func(data: HandoffInputData) -> HandoffInputData:
            data.messages = _tool_pair_safe_tail(data.messages, n)
            return data
        return filter_func
    
    @staticmethod
    def remove_system_messages(data: HandoffInputData) -> HandoffInputData:
        """Remove all system messages from the history."""
        filtered_messages = []
        for msg in data.messages:
            if (isinstance(msg, dict) and msg.get('role') != 'system') or not isinstance(msg, dict):
                filtered_messages.append(msg)
        
        data.messages = filtered_messages
        return data
    
    @staticmethod
    def compress_history(data: HandoffInputData) -> HandoffInputData:
        """Compress all messages into a single summary message.
        
        This filter concatenates all message contents into one user message,
        reducing token usage while preserving context. Useful for handoffs
        where the target agent needs context but not full conversation history.
        
        Example:
            Handoff(agent=target, input_filter=handoff_filters.compress_history)
        """
        if not data.messages:
            return data
        
        summary_parts = []
        for msg in data.messages:
            if isinstance(msg, dict):
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')
                if content:
                    summary_parts.append(f"[{role}]: {content}")
        
        if summary_parts:
            summary = "\n".join(summary_parts)
            data.messages = [{"role": "user", "content": f"Previous conversation summary:\n{summary}"}]
        else:
            data.messages = []
        
        return data

# Recommended prompt prefix for agents that use handoffs
RECOMMENDED_PROMPT_PREFIX = """You have the ability to transfer tasks to specialized agents when appropriate. 
When you determine that a task would be better handled by another agent with specific expertise, 
use the transfer tool to hand off the task. The receiving agent will have the full context of 
the conversation and will continue helping the user."""

async def parallel_handoffs(
    source: 'Agent',
    targets: List[tuple],  # [(agent, prompt), ...]
    max_concurrent: int = 5,
    config: Optional[HandoffConfig] = None,
) -> List['HandoffResult']:
    """
    Execute multiple handoffs in parallel with concurrency control.
    
    This function provides the parallel execution capabilities from SubagentDelegator
    while using the unified Handoff system.
    
    Args:
        source: Source agent performing the handoffs
        targets: List of (agent, prompt) tuples for parallel execution
        max_concurrent: Maximum concurrent handoffs (overrides config)
        config: Optional HandoffConfig for additional settings
        
    Returns:
        List of HandoffResult objects from each parallel handoff
        
    Example:
        results = await parallel_handoffs(
            source=main_agent,
            targets=[
                (research_agent, "Research topic X"),
                (analysis_agent, "Analyze data Y"),
                (summary_agent, "Summarize findings Z")
            ],
            max_concurrent=3
        )
    """
    if not hasattr(source, 'handoff_to_async'):
        raise ValueError("Source agent must support async handoffs")
    
    # Check if parallel execution is allowed by config
    if config and not config.allow_parallel:
        raise ValueError("Parallel handoffs are disabled in the provided HandoffConfig")
    
    # Use config's max_concurrent if max_concurrent wasn't explicitly set and config is provided
    if config and max_concurrent == 5:  # Check if default value
        effective_max_concurrent = config.max_concurrent
    else:
        effective_max_concurrent = max_concurrent
    
    # Create semaphore for concurrency control (0 or negative = unlimited)
    semaphore = asyncio.Semaphore(effective_max_concurrent) if effective_max_concurrent > 0 else None
    caller_marks = _active_waiting_marks()
    
    async def _run_one(agent, prompt):
        # Each gathered task shares a copied context, but a copied ContextVar
        # binding still points at the *same* parent list object. Rebind to a
        # fresh, per-task copy so sibling handoffs cannot corrupt each other's
        # cycle/depth tracking when parallel_handoffs runs inside a non-empty
        # parent handoff chain.
        _handoff_chain_var.set(list(_handoff_chain_var.get() or []))

        async def _do_handoff():
            try:
                return await source.handoff_to_async(agent, prompt, config=config)
            except Exception as e:
                logger.error(f"Parallel handoff failed to {getattr(agent, 'name', str(agent))}: {e}")
                # Return a failed HandoffResult object
                return HandoffResult(
                    success=False,
                    response="",
                    target_agent=getattr(agent, 'name', str(agent)),
                    source_agent=getattr(source, 'name', str(source)),
                    duration_seconds=0.0,
                    error=str(e),
                    handoff_depth=0
                )
        
        if semaphore:
            async with semaphore:
                with _inherit_waiting(caller_marks):
                    return await _do_handoff()
        else:
            with _inherit_waiting(caller_marks):
                return await _do_handoff()
    
    # Execute all handoffs concurrently
    from .turn_lock import awaited
    tasks = [awaited(_run_one(agent, prompt), batch=True) for agent, prompt in targets]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Convert any exceptions to failed results
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, HandoffResult):
            processed_results.append(result)
        else:
            # Handle Exception, BaseException (like CancelledError), or any other unexpected result
            agent, _prompt = targets[i]  # Prefix with _ to mark intentionally unused
            processed_results.append(HandoffResult(
                success=False,
                response="",
                target_agent=getattr(agent, 'name', str(agent)),
                source_agent=getattr(source, 'name', str(source)),
                duration_seconds=0.0,
                error=str(result),
                handoff_depth=0
            ))
    
    return processed_results


# Type variable for generic typed handoff
T = TypeVar("T", bound=BaseModel)


class TypedHandoff(Handoff, Generic[T]):
    """
    Typed handoff with schema validation using Pydantic models.
    
    This class extends the base Handoff to add type safety through Pydantic schema validation.
    The sender declares an output schema, the receiver expects that schema, and the framework
    validates the payload at the boundary, raising HandoffValidationError if validation fails.
    
    The receiving agent's prompt is constructed from validated JSON rather than raw string
    concatenation, enabling proper deserialization of structured data.
    
    Example:
        ```python
        from pydantic import BaseModel
        from praisonaiagents.agent.handoff import TypedHandoff, HandoffValidationError
        
        class ResearchResult(BaseModel):
            summary: str
            citations: list[str] 
            confidence: float
            
        # Create typed handoff
        typed_handoff = TypedHandoff(
            agent=writer_agent,
            input_schema=ResearchResult
        )
        
        # Valid payload
        result = ResearchResult(
            summary="AI research findings", 
            citations=["ref1", "ref2"], 
            confidence=0.92
        )
        response = typed_handoff.execute_programmatic(source_agent, result)
        
        # Invalid payload raises HandoffValidationError
        bad_payload = {"summary": "...", "citations": "not-a-list"}
        typed_handoff.execute_programmatic(source_agent, bad_payload)  # Raises error
        ```
    """
    
    def __init__(
        self,
        agent: 'Agent',
        input_schema: Type[T],
        tool_name_override: Optional[str] = None,
        tool_description_override: Optional[str] = None,
        on_handoff: Optional[Callable] = None,
        input_filter: Optional[Union[Callable[[HandoffInputData], HandoffInputData], List[Callable[[HandoffInputData], HandoffInputData]]]] = None,
        config: Optional[HandoffConfig] = None,
    ):
        """
        Initialize a TypedHandoff with schema validation.
        
        Args:
            agent: The target agent to hand off to
            input_schema: Pydantic model class for payload validation
            tool_name_override: Custom tool name (defaults to transfer_to_<agent_name>)
            tool_description_override: Custom tool description
            on_handoff: Callback function executed when handoff is invoked
            input_filter: Function or list of functions to filter/transform input
            config: HandoffConfig for advanced settings (context policy, timeouts, etc.)
            
        Raises:
            ImportError: If Pydantic is not available
            TypeError: If input_schema is not a Pydantic model
        """
        if not PYDANTIC_AVAILABLE:
            raise ImportError(
                "Pydantic is required for TypedHandoff. Install with: pip install pydantic"
            )
            
        if not (inspect.isclass(input_schema) and issubclass(input_schema, BaseModel)):
            raise TypeError(
                f"input_schema must be a Pydantic BaseModel class, got {type(input_schema)}"
            )
        
        super().__init__(
            agent=agent,
            tool_name_override=tool_name_override,
            tool_description_override=tool_description_override,
            on_handoff=on_handoff,
            input_type=None,  # We handle typing ourselves
            input_filter=input_filter,
            config=config,
        )
        self._input_schema = input_schema
    
    def _validate_payload(self, payload: Union[T, dict, Any]) -> T:
        """
        Validate payload against the input schema.
        
        Args:
            payload: The payload to validate - can be a Pydantic model instance,
                    dict, or any object with model_dump() method
                    
        Returns:
            Validated Pydantic model instance
            
        Raises:
            HandoffValidationError: If validation fails
        """
        try:
            if isinstance(payload, self._input_schema):
                # Already the correct type, validate by re-parsing
                validated = self._input_schema.model_validate(payload.model_dump())
            elif isinstance(payload, dict):
                # Dictionary - validate directly
                validated = self._input_schema.model_validate(payload)
            elif hasattr(payload, 'model_dump'):
                # Another Pydantic model - convert via dict
                validated = self._input_schema.model_validate(payload.model_dump())
            else:
                # Try to convert to dict first
                if hasattr(payload, '__dict__'):
                    payload_dict = payload.__dict__
                else:
                    payload_dict = dict(payload) if hasattr(payload, '__iter__') else {}
                validated = self._input_schema.model_validate(payload_dict)
                
            return validated
            
        except PydanticValidationError as exc:
            validation_errors = [
                f"{err['loc']}: {err['msg']}" for err in exc.errors()
            ] if hasattr(exc, 'errors') else [str(exc)]
            
            raise HandoffValidationError(
                f"Handoff to '{self.agent.name}' received an invalid payload: {exc}",
                source_agent="unknown",
                target_agent=self.agent.name,
                agent_id="unknown",
                validation_errors=validation_errors
            ) from exc
        except Exception as exc:
            raise HandoffValidationError(
                f"Handoff to '{self.agent.name}' failed to validate payload: {exc}",
                source_agent="unknown", 
                target_agent=self.agent.name,
                agent_id="unknown"
            ) from exc
    
    def execute_programmatic(
        self,
        source_agent: 'Agent',
        payload: Union[T, dict, str],
        context: Optional[Dict[str, Any]] = None,
    ) -> HandoffResult:
        """
        Execute typed handoff programmatically with schema validation.
        
        Args:
            source_agent: The agent initiating the handoff
            payload: The typed payload (Pydantic model instance or dict) OR
                    a string prompt (for backward compatibility)
            context: Optional additional context
            
        Returns:
            HandoffResult with response or error
            
        Raises:
            HandoffValidationError: If payload validation fails
        """
        # Handle backward compatibility: if payload is a string, treat as regular handoff
        if isinstance(payload, str):
            return super().execute_programmatic(source_agent, payload, context)
        
        start_time = time.time()
        kwargs = context or {}
        pushed = False
        
        try:
            # Safety checks (may raise before anything is pushed for this call)
            self._check_safety(source_agent)
            
            # Track handoff chain
            _push_handoff(source_agent.name, source_agent, self.agent)
            pushed = True
            self._trace_handoff(source_agent, kwargs, reason=None)
            
            # Execute on_handoff callback
            self._execute_callback(self.config.on_handoff or self.on_handoff, source_agent, kwargs)
            
            # Apply context policy / input filter; the resulting messages are
            # seeded onto the target only for the duration of its chat below.
            handoff_data = self._prepare_context(source_agent, kwargs)
            
            # Validate payload against schema
            try:
                validated_payload = self._validate_payload(payload)
            except HandoffValidationError as e:
                # Update error context with proper agent info (fixes Greptile P2 issue)
                e.source_agent = source_agent.name
                e.agent_id = source_agent.name
                e.context["source_agent"] = source_agent.name
                e.context["agent_id"] = source_agent.name
                raise
            
            # Convert validated payload to structured JSON for the prompt
            payload_json = validated_payload.model_dump_json(indent=2)
            
            # Build prompt with structured JSON instead of string concatenation
            context_prefix = f"[Handoff from {source_agent.name}] "
            if kwargs:
                context_prefix += f"Additional context: {json.dumps(kwargs, indent=2)}\n"
            
            # The key improvement: structured JSON instead of str() concatenation
            full_prompt = f"{context_prefix}Payload:\n{payload_json}"
            
            logger.info(f"Typed handoff to {self.agent.name} with validated payload")
            
            # Same path as Handoff: applies the tool policy and surfaces a
            # failed target turn as an error instead of success.
            response = self._execute_with_runtime_resolution(
                source_agent, full_prompt, self._compute_effective_tools(source_agent),
                kwargs, prior_messages=handoff_data.messages,
            )
            
            result = HandoffResult(
                success=True,
                response=str(response) if response else "",
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                handoff_depth=_get_handoff_depth(),
            )
            
            # Execute on_complete callback
            self._execute_callback(self.config.on_complete, source_agent, kwargs, result)
            
            return result
            
        except (HandoffCycleError, HandoffDepthError, HandoffTimeoutError, HandoffValidationError) as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            raise
        except Exception as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            logger.error(f"Typed handoff error: {e}")
            return result
        finally:
            if pushed:
                _pop_handoff()
    
    async def execute_async(
        self,
        source_agent: 'Agent',
        payload: Union[T, dict, str],
        context: Optional[Dict[str, Any]] = None,
    ) -> HandoffResult:
        """
        Execute typed handoff asynchronously with schema validation.
        
        Args:
            source_agent: The agent initiating the handoff
            payload: The typed payload (Pydantic model instance or dict) OR
                    a string prompt (for backward compatibility)
            context: Optional additional context
            
        Returns:
            HandoffResult with response or error
            
        Raises:
            HandoffValidationError: If payload validation fails
        """
        # Handle backward compatibility: if payload is a string, treat as regular handoff
        if isinstance(payload, str):
            return await super().execute_async(source_agent, payload, context)
        
        # Per-instance semaphore, bound to the current event loop
        semaphore = self._get_semaphore()
        started = threading.Event()  # the target's turn has begun
        
        start_time = time.time()
        kwargs = context or {}
        
        async def _execute():
            pushed = False
            try:
                # Safety checks (may raise before anything is pushed for this call)
                self._check_safety(source_agent)
                _push_handoff(source_agent.name, source_agent, self.agent)
                pushed = True
                self._trace_handoff(source_agent, kwargs, reason=None)
                
                # Execute callback
                self._execute_callback(self.config.on_handoff or self.on_handoff, source_agent, kwargs)
                
                # Apply context policy / input filter; the resulting messages are
                # seeded onto the target only for the duration of its chat below.
                handoff_data = self._prepare_context(source_agent, kwargs)
                
                # Validate payload against schema
                try:
                    validated_payload = self._validate_payload(payload)
                except HandoffValidationError as e:
                    # Update error context with proper agent info (fixes Greptile P2 issue)
                    e.source_agent = source_agent.name
                    e.agent_id = source_agent.name
                    e.context["source_agent"] = source_agent.name
                    e.context["agent_id"] = source_agent.name
                    raise
                
                # Convert to structured JSON
                payload_json = validated_payload.model_dump_json(indent=2)
                
                # Build prompt
                context_prefix = f"[Handoff from {source_agent.name}] "
                if kwargs:
                    context_prefix += f"Additional context: {json.dumps(kwargs, indent=2)}\n"
                
                full_prompt = f"{context_prefix}Payload:\n{payload_json}"
                
                logger.info(f"Async typed handoff to {self.agent.name}")
                
                response = await self._execute_with_runtime_resolution_async(
                    source_agent, full_prompt, self._compute_effective_tools(source_agent),
                    kwargs, prior_messages=handoff_data.messages, started=started,
                )
                
                return HandoffResult(
                    success=True,
                    response=str(response) if response else "",
                    target_agent=self.agent.name,
                    source_agent=source_agent.name,
                    duration_seconds=time.time() - start_time,
                    handoff_depth=_get_handoff_depth(),
                )
            finally:
                if pushed:
                    _pop_handoff()
        
        try:
            if semaphore is not None:
                async with semaphore:
                    result = await _wait_for_handoff(_execute(), self.config.timeout_seconds)
            else:
                result = await _wait_for_handoff(_execute(), self.config.timeout_seconds)
            
            self._execute_callback(self.config.on_complete, source_agent, kwargs, result)
            return result
            
        except asyncio.TimeoutError as err:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=f"Timeout after {self.config.timeout_seconds}s",
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            raise HandoffTimeoutError(
                f"Typed handoff to {self.agent.name} timed out after {self.config.timeout_seconds}s",
                timeout_seconds=self.config.timeout_seconds,
                target_started=isinstance(err, _HandoffDeadlineExpired) and started.is_set(),
                source_agent=source_agent.name,
                target_agent=self.agent.name,
                agent_id=source_agent.name
            ) from err
        except Exception as e:
            result = HandoffResult(
                success=False,
                target_agent=self.agent.name,
                source_agent=source_agent.name,
                duration_seconds=time.time() - start_time,
                error=str(e),
                handoff_depth=_get_handoff_depth(),
            )
            self._execute_callback(self.config.on_error, source_agent, kwargs, result)
            if isinstance(e, (HandoffCycleError, HandoffDepthError, HandoffValidationError)):
                raise
            return result


def prompt_with_handoff_instructions(base_prompt: str, agent: 'Agent') -> str:
    """
    Add handoff instructions to an agent's prompt.
    
    Args:
        base_prompt: The original prompt/instructions
        agent: The agent that will use handoffs
        
    Returns:
        Updated prompt with handoff instructions
    """
    if not hasattr(agent, 'handoffs') or not agent.handoffs:
        return base_prompt
    
    handoff_info = "\n\nAvailable handoff agents:\n"
    for h in agent.handoffs:
        if isinstance(h, Handoff):
            handoff_info += f"- {h.agent.name}: {h.tool_description}\n"
        else:
            # Direct agent reference - create a temporary Handoff to get the default description
            temp_handoff = Handoff(agent=h)
            handoff_info += f"- {h.name}: {temp_handoff.tool_description}\n"
    
    return RECOMMENDED_PROMPT_PREFIX + handoff_info + "\n\n" + base_prompt
