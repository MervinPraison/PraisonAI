"""
Middleware System for PraisonAI Agents.

Provides wrap_model_call and wrap_tool_call patterns for intercepting
and modifying agent behavior at model/tool call boundaries.

Zero Performance Impact:
- All middleware is optional
- Empty middleware chain is O(1) fast path
- No overhead when middleware not registered

Usage:
    from praisonaiagents.hooks import before_model, wrap_model_call, wrap_tool_call
    
    @before_model
    def add_context(request):
        request.messages.append({"role": "system", "content": "Extra"})
        return request
    
    @wrap_model_call
    def retry_on_error(request, call_next):
        for _ in range(3):
            try:
                return call_next(request)
            except Exception:
                pass
        raise RuntimeError("All retries failed")
    
    agent = Agent(name="Test", hooks=[add_context, retry_on_error])

Model hooks run around every model request, so once per round in a turn that calls
tools. ``request.messages`` is a copy: changes reach the model, not the chat history.
A streamed reply (``iter_stream`` / ``stream=True``) has already reached the caller:
there ``before_model`` still applies, ``after_model`` only observes, and
``wrap_model_call`` is skipped with a warning.

``chat()`` runs these hooks on the caller's thread; ``achat()`` runs them on a worker
thread. A hook that raises ends the turn: no request is sent again because of it. A
wrapper cannot retry past a spent budget or a cancelled turn.

They also run around the requests a turn makes for itself: self-reflection, a separate
planner model, an LLM guardrail, learning, the goal judge, panel references. The engine reads those
replies, so there a hook may change or answer the request, but not edit the reply. A hook
that answers for the model, such as a cache, should let these through: they have
``request.context.metadata["internal"]`` set. ``after_model`` gets its request's context as
``response.context``.

A reply that stops at the output limit and is continued is made of several requests, so
``after_model`` runs for each part. After a tool call, a streamed turn on the LiteLLM route
sends its next request without streaming, so there all hooks apply.
"""

import asyncio
import concurrent.futures
import inspect
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, TypeVar, Generic
from functools import wraps

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)


@dataclass
class InvocationContext:
    """Context passed through middleware chain.
    
    Contains identifiers for multi-agent safety and optional metadata.
    """
    agent_id: str
    run_id: str
    session_id: str
    tool_name: Optional[str] = None
    model_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    cancel_event: Optional[Any] = None


@dataclass
class ModelRequest:
    """Request data for model calls."""
    messages: List[Dict[str, Any]]
    model: str
    temperature: Optional[float] = 1.0
    context: Optional[InvocationContext] = None
    tools: Optional[List[Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelResponse:
    """Response data from model calls."""
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    context: Optional[InvocationContext] = None
    tool_calls: Optional[List[Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolRequest:
    """Request data for tool calls."""
    tool_name: str
    arguments: Dict[str, Any]
    context: Optional[InvocationContext] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResponse:
    """Response data from tool calls."""
    tool_name: str
    result: Any
    error: Optional[str] = None
    context: Optional[InvocationContext] = None
    extra: Dict[str, Any] = field(default_factory=dict)


# Type aliases for middleware functions
T = TypeVar('T')
BeforeModelFn = Callable[[ModelRequest], ModelRequest]
AfterModelFn = Callable[[ModelResponse], ModelResponse]
WrapModelCallFn = Callable[[ModelRequest, Callable[[ModelRequest], ModelResponse]], ModelResponse]
BeforeToolFn = Callable[[ToolRequest], ToolRequest]
AfterToolFn = Callable[[ToolResponse], ToolResponse]
WrapToolCallFn = Callable[[ToolRequest, Callable[[ToolRequest], ToolResponse]], ToolResponse]


_hook_awaitable_resolver: ContextVar[Optional[Callable]] = ContextVar(
    "_hook_awaitable_resolver", default=None,
)


def _resolve(value: Any) -> Any:
    """Return ``value``, or its result when it is awaitable.

    The before/after hooks call each hook as a plain function, so an
    ``async def`` hook hands back a coroutine. Run it to
    completion so the hook takes effect instead of the coroutine object
    replacing the request, the response or the tool result.
    """
    if inspect.isawaitable(value):
        resolver = _hook_awaitable_resolver.get()
        if resolver is not None:
            return resolver(value)
        from ..utils.async_bridge import run_coroutine_from_any_context

        return run_coroutine_from_any_context(value)
    return value


def _require(hook: Callable, value: Any) -> Any:
    """Fail on a hook that forgot to return what it was given."""
    if value is None:
        raise TypeError(f"Hook {getattr(hook, '__name__', hook)!r} returned None; "
                        "it must return the request or response that it received")
    return value


class MiddlewareChain:
    """Synchronous middleware chain executor.
    
    Composes middleware functions in registration order.
    First registered middleware wraps all subsequent ones.
    """
    
    def __init__(self, middlewares: Optional[List[Callable]] = None):
        self._middlewares = middlewares or []
    
    def execute(self, request: Any, final_handler: Callable[[Any], Any]) -> Any:
        """Execute the middleware chain with a final handler.
        
        Args:
            request: The request object to pass through
            final_handler: The actual operation to perform
            
        Returns:
            The result from the chain
        """
        if not self._middlewares:
            return final_handler(request)
        
        # Build the chain from inside out
        # Last middleware wraps final_handler
        # First middleware is outermost
        def build_chain(index: int) -> Callable[[Any], Any]:
            if index >= len(self._middlewares):
                return final_handler
            
            middleware = self._middlewares[index]
            next_handler = build_chain(index + 1)
            
            def handler(req: Any) -> Any:
                if inspect.iscoroutinefunction(middleware):
                    raise TypeError("Wrap middleware must use a synchronous continuation")
                response = middleware(req, next_handler)
                if inspect.isawaitable(response):
                    if inspect.iscoroutine(response):
                        response.close()
                    raise TypeError("Wrap middleware must use a synchronous continuation")
                return response

            return handler
        
        chain = build_chain(0)
        return chain(request)
    
    def __len__(self) -> int:
        return len(self._middlewares)


# How long the work ``run_sync_chain`` times has run: {"run": (seconds, started or None while paused)}.
work_clock: ContextVar = ContextVar("praisonai_sync_chain_clock", default=None)


@contextmanager
def work_clock_paused():
    """Keep hooks and approvals (which have their own limits) out of the chain's timeout."""
    clock = work_clock.get()
    used, since = clock["run"] if clock is not None else (0.0, None)
    if since is None:  # no clock, or already paused
        yield
        return
    used += time.monotonic() - since
    clock["run"] = (used, None)
    try:
        yield
    finally:
        clock["run"] = (used, time.monotonic())


def _keep_changes(context: Any, before: Any) -> None:
    """Set here the context variables that a chain run in ``context`` changed, as a plain call would."""
    for var, value in context.items():
        if before.get(var, before) is not value:
            var.set(value)


async def run_sync_chain(chain: Callable, pool: Any, timeout: Optional[float] = None,
                         keep_context: bool = False) -> Any:
    """Run a synchronous middleware chain around async work, from the caller's event loop.

    ``chain(submit)`` runs on a ``pool`` thread in a copy of the caller's context;
    with ``keep_context`` the context variables it sets reach the caller.
    ``submit(awaitable)`` runs the awaitable on this loop and waits for its result, as do
    ``async def`` hooks. Cancelling the caller cancels that work and refuses more.
    """
    from ..utils.async_bridge import CallerThread

    loop = asyncio.get_running_loop()
    before = copy_context()
    context = before.copy()
    pending = set()
    pending_lock = threading.Lock()
    cancelled = False

    def refuse_if_cancelled(awaitable):
        if cancelled:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise asyncio.CancelledError()

    def submit(awaitable, clock=None):
        clock = {} if clock is None else clock
        clock["run"] = (0.0, time.monotonic())

        stopped = []

        async def invoke():
            work_clock.set(clock)
            # The caller may cancel after scheduling but before this
            # coroutine's first turn on the event loop.
            refuse_if_cancelled(awaitable)
            token = _hook_awaitable_resolver.set(None)
            try:
                return await awaitable
            except (SystemExit, KeyboardInterrupt) as error:
                stopped.append(error)  # raised here, it would stop the loop before this result is set
            finally:
                _hook_awaitable_resolver.reset(token)

        with pending_lock:
            refuse_if_cancelled(awaitable)
            future = asyncio.run_coroutine_threadsafe(invoke(), loop)
            pending.add(future)
        try:
            while timeout and not future.done():
                used, since = clock["run"]  # since is None while a hook or an approval runs
                left = timeout - used if since is None else since + timeout - used - time.monotonic()
                if since is None:
                    left = max(left, 0.05)
                if left <= 0:
                    # Set before the cancel, so that the work can see that nobody waits for it.
                    clock["abandoned"] = True
                    raise concurrent.futures.TimeoutError()
                concurrent.futures.wait((future,), timeout=left)
            result = future.result()
            if stopped:
                raise stopped[0]
            return result
        except BaseException:
            future.cancel()
            raise
        finally:
            with pending_lock:
                pending.discard(future)

    def run():
        token = _hook_awaitable_resolver.set(submit)
        try:
            return chain(submit)
        finally:
            _hook_awaitable_resolver.reset(token)

    def work():
        try:
            result = context.run(run)
        except StopIteration as error:  # an asyncio future cannot carry it: the caller would wait for ever
            raise RuntimeError("a hook raised StopIteration") from error
        if keep_context and isinstance(pool, CallerThread):  # the user's own thread
            _keep_changes(context, before)
        return result

    try:
        result = await loop.run_in_executor(pool, work)
        if keep_context:
            _keep_changes(context, before)
        return result
    except asyncio.CancelledError:
        with pending_lock:
            cancelled = True
            unfinished = tuple(pending)
        for future in unfinished:
            future.cancel()
        raise


class AsyncMiddlewareChain:
    """Asynchronous middleware chain executor.
    
    Same as MiddlewareChain but for async middleware and handlers.
    """
    
    def __init__(self, middlewares: Optional[List[Callable]] = None):
        self._middlewares = middlewares or []
    
    async def execute(self, request: Any, final_handler: Callable) -> Any:
        """Execute the async middleware chain.
        
        Args:
            request: The request object to pass through
            final_handler: The actual async operation to perform
            
        Returns:
            The result from the chain
        """
        if not self._middlewares:
            return await final_handler(request)
        
        # Build the chain from inside out
        def build_chain(index: int) -> Callable:
            if index >= len(self._middlewares):
                return final_handler
            
            middleware = self._middlewares[index]
            next_handler = build_chain(index + 1)
            
            async def handler(req: Any) -> Any:
                return await middleware(req, next_handler)
            
            return handler
        
        chain = build_chain(0)
        return await chain(request)
    
    def __len__(self) -> int:
        return len(self._middlewares)


# Decorator functions for tagging middleware

def before_model(func: BeforeModelFn) -> BeforeModelFn:
    """Decorator to mark a function as a before_model hook.
    
    The function receives a ModelRequest and should return a (possibly modified) ModelRequest.
    
    Example:
        @before_model
        def add_context(request):
            request.messages.append({"role": "system", "content": "Extra"})
            return request
    """
    func._hook_type = 'before_model'
    return func


def after_model(func: AfterModelFn) -> AfterModelFn:
    """Decorator to mark a function as an after_model hook.
    
    The function receives a ModelResponse and should return a (possibly modified) ModelResponse.
    
    Example:
        @after_model
        def log_response(response):
            print(f"Model returned: {response.content[:50]}")
            return response
    """
    func._hook_type = 'after_model'
    return func


def wrap_model_call(func: WrapModelCallFn) -> WrapModelCallFn:
    """Decorator to mark a function as a wrap_model_call middleware.
    
    The function receives (request, call_next) and should call call_next(request)
    to continue the chain, or return early to short-circuit.
    
    Example:
        @wrap_model_call
        def retry_on_error(request, call_next):
            for _ in range(3):
                try:
                    return call_next(request)
                except Exception:
                    pass
            raise RuntimeError("All retries failed")
    """
    func._hook_type = 'wrap_model_call'
    return func


def before_tool(func: BeforeToolFn) -> BeforeToolFn:
    """Decorator to mark a function as a before_tool hook.
    
    The function receives a ToolRequest and should return a (possibly modified) ToolRequest.
    
    Example:
        @before_tool
        def validate_args(request):
            if 'dangerous' in request.arguments:
                raise ValueError("Dangerous argument detected")
            return request
    """
    func._hook_type = 'before_tool'
    return func


def after_tool(func: AfterToolFn) -> AfterToolFn:
    """Decorator to mark a function as an after_tool hook.
    
    The function receives a ToolResponse and should return a (possibly modified) ToolResponse.
    
    Example:
        @after_tool
        def log_result(response):
            print(f"Tool {response.tool_name} returned: {response.result}")
            return response
    """
    func._hook_type = 'after_tool'
    return func


def wrap_tool_call(func: WrapToolCallFn) -> WrapToolCallFn:
    """Decorator to mark a function as a wrap_tool_call middleware.
    
    The function receives (request, call_next) and should call call_next(request)
    to continue the chain, or return early to short-circuit.
    
    Example:
        @wrap_tool_call
        def retry_flaky_tool(request, call_next):
            last_error = None
            for _ in range(3):
                try:
                    return call_next(request)
                except Exception as e:
                    last_error = e
            raise last_error
    """
    func._hook_type = 'wrap_tool_call'
    return func


def _invoke_observer(callback: Callable[[Any], Any], arg: Any) -> None:
    """Call an observer callback, awaiting it if it returns a coroutine.

    ``HooksConfig(on_step=...)`` / ``on_tool_call=...`` accept any ``Callable``,
    so an ``async def`` is permitted. Calling it synchronously would create a
    coroutine that is never awaited (a silent no-op plus a RuntimeWarning), so a
    returned coroutine is drained here: run to completion on a fresh loop when
    none is running, otherwise scheduled on the running loop. The return value
    is always ignored — these are observers.
    """
    try:
        result = callback(arg)
        if inspect.iscoroutine(result):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                # Keep a strong reference so the task isn't GC'd mid-flight,
                # and log (rather than lose) any exception it raises.
                task = loop.create_task(result)
                _OBSERVER_TASKS.add(task)
                task.add_done_callback(_on_observer_task_done)
            else:
                asyncio.run(result)
    except Exception as e:
        # Observers must never corrupt the run.
        logger.warning("Observer %s failed: %s", getattr(callback, "__name__", callback), e)


_OBSERVER_TASKS: set = set()


def _on_observer_task_done(task: "asyncio.Task") -> None:
    _OBSERVER_TASKS.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.warning("Async observer failed: %s", task.exception())


def as_step_hook(callback: Callable[[Any], Any]) -> AfterModelFn:
    """Adapt a plain ``on_step`` callback into an ``after_model`` middleware hook.

    ``HooksConfig(on_step=...)`` advertises "called once per agent step". An
    agent step is one model call, so the callback is routed onto the existing
    ``after_model`` middleware slot: it is invoked with the :class:`ModelResponse`
    for the step and its return value is ignored (the response passes through
    unchanged, so an observer can never corrupt the run).
    """

    @after_model
    def _on_step(response: ModelResponse) -> ModelResponse:
        _invoke_observer(callback, response)
        return response

    _on_step._observes_only = True
    _on_step.__name__ = getattr(callback, "__name__", "on_step")
    return _on_step


def as_tool_call_hook(callback: Callable[[Any], Any]) -> BeforeToolFn:
    """Adapt a plain ``on_tool_call`` callback into a ``before_tool`` hook.

    ``HooksConfig(on_tool_call=...)`` is routed onto the existing ``before_tool``
    middleware slot, so it fires for every tool the agent executes (sync and
    async paths both run through :class:`MiddlewareManager`). The callback
    receives the :class:`ToolRequest`; its return value is ignored so the
    request passes through unchanged.
    """

    @before_tool
    def _on_tool_call(request: ToolRequest) -> ToolRequest:
        _invoke_observer(callback, request)
        return request

    _on_tool_call.__name__ = getattr(callback, "__name__", "on_tool_call")
    return _on_tool_call


def get_hook_type(func: Callable) -> Optional[str]:
    """Get the hook type of a decorated function."""
    return getattr(func, '_hook_type', None)


def is_middleware(func: Callable) -> bool:
    """Check if a function is a middleware (wrap_* type)."""
    hook_type = get_hook_type(func)
    return hook_type in ('wrap_model_call', 'wrap_tool_call')


def categorize_hooks(hooks: List[Callable]) -> Dict[str, List[Callable]]:
    """Categorize hooks by their type.
    
    Returns:
        Dict with keys: before_model, after_model, wrap_model_call,
                       before_tool, after_tool, wrap_tool_call
    """
    categories = {
        'before_model': [],
        'after_model': [],
        'wrap_model_call': [],
        'before_tool': [],
        'after_tool': [],
        'wrap_tool_call': [],
    }
    
    for hook in hooks or []:
        hook_type = get_hook_type(hook)
        if hook_type and hook_type in categories:
            categories[hook_type].append(hook)
    
    return categories


class MiddlewareManager:
    """Manages middleware for an agent.
    
    Provides methods to execute before/after hooks and middleware chains
    for both model and tool calls.
    """
    
    def __init__(self, hooks: Optional[List[Callable]] = None):
        self._hooks = hooks or []
        self._categorized = categorize_hooks(self._hooks)
        
        # Pre-build chains for efficiency
        self._model_chain = MiddlewareChain(self._categorized['wrap_model_call'])
        self._tool_chain = MiddlewareChain(self._categorized['wrap_tool_call'])
    
    @property
    def has_model_hooks(self) -> bool:
        """Check if any model hooks are registered."""
        return bool(
            self._categorized['before_model'] or
            self._categorized['after_model'] or
            self._categorized['wrap_model_call']
        )
    
    @property
    def has_after_model(self) -> bool:
        return bool(self._categorized['after_model'])

    @property
    def has_wrap_model_call(self) -> bool:
        return bool(self._categorized['wrap_model_call'])

    @property
    def may_change_reply(self) -> bool:
        """Whether any model hook but an ``on_step`` observer sees the reply."""
        return self.has_wrap_model_call or not all(
            getattr(hook, '_observes_only', False) for hook in self._categorized['after_model'])

    @property
    def has_tool_hooks(self) -> bool:
        """Check if any tool hooks are registered."""
        return bool(
            self._categorized['before_tool'] or
            self._categorized['after_tool'] or
            self._categorized['wrap_tool_call']
        )
    
    def run_before_model(self, request: ModelRequest) -> ModelRequest:
        """Run all before_model hooks."""
        for hook in self._categorized['before_model']:
            request = _require(hook, _resolve(hook(request)))
        return request
    
    def run_after_model(self, response: ModelResponse) -> ModelResponse:
        """Run all after_model hooks (in reverse order)."""
        for hook in reversed(self._categorized['after_model']):
            response = _require(hook, _resolve(hook(response)))
        return response
    
    def run_before_tool(self, request: ToolRequest) -> ToolRequest:
        """Run all before_tool hooks."""
        for hook in self._categorized['before_tool']:
            request = _require(hook, _resolve(hook(request)))
        return request
    
    def run_after_tool(self, response: ToolResponse) -> ToolResponse:
        """Run all after_tool hooks (in reverse order)."""
        for hook in reversed(self._categorized['after_tool']):
            result = _resolve(hook(response))
            # The tool has run: a hook that only looks leaves its result as it is.
            response = response if result is None else result
        return response
    
    def execute_model_call(
        self,
        request: ModelRequest,
        model_fn: Callable[[ModelRequest], ModelResponse],
        after_model: Optional[Callable[[ModelResponse], ModelResponse]] = None,
    ) -> ModelResponse:
        """Execute a model call with all hooks and middleware.
        
        Order:
        1. before_model hooks (in order)
        2. wrap_model_call middleware chain
        3. actual model call
        4. after_model hooks (in reverse order), or ``after_model`` in their place
        """
        # Fast path: no hooks
        if not self.has_model_hooks:
            return model_fn(request)
        
        # Run before hooks
        request = self.run_before_model(request)
        
        # Build wrapped handler that includes after hooks
        def wrapped_model_fn(req: ModelRequest) -> ModelResponse:
            response = model_fn(req)
            return (after_model or self.run_after_model)(response)
        
        # Execute through middleware chain
        return _require(wrap_model_call, self._model_chain.execute(request, wrapped_model_fn))
    
    def execute_tool_call(
        self,
        request: ToolRequest,
        tool_fn: Callable[[ToolRequest], ToolResponse]
    ) -> ToolResponse:
        """Execute a tool call with all hooks and middleware.
        
        Order:
        1. before_tool hooks (in order)
        2. wrap_tool_call middleware chain
        3. actual tool call
        4. after_tool hooks (in reverse order)
        """
        # Fast path: no hooks
        if not self.has_tool_hooks:
            return tool_fn(request)
        
        # Run before hooks
        request = self.run_before_tool(request)
        
        # Build wrapped handler that includes after hooks
        def wrapped_tool_fn(req: ToolRequest) -> ToolResponse:
            response = tool_fn(req)
            return self.run_after_tool(response)
        
        # Execute through middleware chain
        return self._tool_chain.execute(request, wrapped_tool_fn)
