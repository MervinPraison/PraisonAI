"""
Chat and LLM interaction mixin for the Agent class.

Contains all methods for chat completion, streaming, message building,
and response processing. Extracted from agent.py for maintainability.
"""

import asyncio
import contextlib
import contextvars
from functools import partial, wraps
import os
import re
import sys
import time
import json
import threading
import logging
import warnings
from praisonaiagents._logging import get_logger
from ..errors import BudgetExceededError, ToolExecutionError, is_hook_failure, mark_hook_failure
from ..llm._helpers import (
    inject_steering, notify_tool_call, release_tool_choice, split_at_tool_limit, tool_limit_message, usage_value,
    _DeferredResults, _RequestLimitCancelled, _StreamToolCalls, _capture_tool_turns,
    _put_deferred_result, _tool_turns_for_response,
)
from ..llm.model_providers import DEFAULT_MODEL, is_hosted_only_model, resolve_provider

# Lazy-cached module references: zero cost at ``from praisonaiagents import Agent`` time,
# populated once on first turn, and attribute access preserves monkeypatching on source modules.
_context_policy = None
_CompactionRoute = None
_HookEvent = None
_session_context = None
_tools_trust = None
_context_events = None


def _get_hook_event():
    global _HookEvent
    if _HookEvent is None:
        from ..hooks.types import HookEvent
        _HookEvent = HookEvent
    return _HookEvent


def _get_context_events():
    global _context_events
    if _context_events is None:
        from ..trace import context_events
        _context_events = context_events
    return _context_events


def _get_context_policy():
    global _context_policy, _CompactionRoute
    if _context_policy is None:
        from ..context import policy
        _context_policy = policy
        _CompactionRoute = policy.CompactionRoute
    return _context_policy


def _get_compaction_route():
    if _CompactionRoute is None:
        _get_context_policy()
    return _CompactionRoute


def _get_session_context_mod():
    global _session_context
    if _session_context is None:
        from ..session import context
        _session_context = context
    return _session_context


def _get_tools_trust_mod():
    global _tools_trust
    if _tools_trust is None:
        from ..tools import trust
        _tools_trust = trust
    return _tools_trust
from ..utils.turn_limit import (
    LimitedStream, acall as arun_limited, call as run_limited, request_timeout, run_deadline as _run_deadline, time_left,
    yield_bound as _yield_bound,
)
from .tool_execution import (
    MEDIA_ATTACHED_NOTE, MEDIA_DROPPED_NOTE, _active_turn_cancel, _checking_tools, _loaded_mcp_class,
    _offered_first, _permission_rules, _server_name_check,
)
from .interrupt import protect_turn
from .turn_lock import _turn, awaited, serial_aturn, serial_stream_turn, serial_turn
from .turn_model import configured_aturn, configured_stream_turn, configured_turn

# Shared lazy display helpers (cached, thread-safe; avoid circular imports)
from ._lazy_display import _get_console, _get_live, _get_display_functions

logger = get_logger(__name__)

# Sentinel returned by the bounded recovery helper when its policy does not
# apply, so callers can keep their existing error path unchanged.
_RECOVERY_NOT_APPLIED = object()
_STOPPED_TURN = object()  # in place of a reply: the turn ended without one


_turns_lock = threading.Lock()

# Per-turn loop state: ``[agent, LoopGuard | None, loop detector window]`` bound by
# ``_enter_turn``. Copied into tool worker threads with the context, so each turn has its
# own counters and overlapping turns on a shared agent never exhaust each other's limits.
_turn_loop_guard = contextvars.ContextVar("praisonai_turn_loop_guard", default=None)
# ``(agent, window)`` while an autonomous run is in a turn: its iterations share one window.
_run_loop_window = contextvars.ContextVar("praisonai_run_loop_window", default=None)

# ``(agent, text)``: what chat_with_context() retrieved for the turn it starts.
_turn_context = contextvars.ContextVar("praisonai_turn_context", default=None)


def _append_knowledge_errors_notice(context, errors) -> str:
    """Append a bounded notice of unloaded knowledge sources to retrieval context."""
    text = context or ""
    if not errors:
        return text
    names = ", ".join(str(name)[:120] for name in errors)
    note = f"[Not loaded: {names}. Say so if the answer depends on them.]"
    return f"{text}\n{note}" if text else note

# ``(agent, max_tokens)``: the agent asks a helper question for itself here (``_ask_helper_model``).
_helper_request = contextvars.ContextVar("praisonai_helper_request", default=None)

# One list per enclosing ``_record_turns`` block. Copied contexts share the lists.
_turn_counters = contextvars.ContextVar("praisonai_turn_counters", default=())


class _Turns(list):
    """The counters of each turn. ``handlers`` are the task handlers that started, which have no turn."""

    def __init__(self):
        super().__init__()
        self.handlers = []


@contextlib.contextmanager
def _record_turns():
    """Yield a list that receives the counters of each turn started in this block."""
    turns = _Turns()
    token = _turn_counters.set((*_turn_counters.get(), turns))
    try:
        yield turns
    finally:
        _turn_counters.reset(token)


record_turns = _record_turns  # public name for other PraisonAI packages (G-22); the private name stays


def _turn_error(turns, agent):
    """Why the last of ``agent``'s own ``turns`` failed, or None.

    ``agent._last_error`` may already belong to an overlapping run. A turn nested
    in another one here, such as an agent used as a tool, is not the caller's result.
    """
    turn = _last_turn(turns, agent)
    return turn and turn["error"]


turn_error = _turn_error  # public name for other PraisonAI packages (G-22); the private name stays


def _last_turn(turns, agent=None):
    """The last of ``agent``'s own ``turns`` (see ``_turn_error``), or None. No agent means any."""
    own = [t for t in turns if agent in (None, t["agent"]) and not any(t["outer"] is o for o in turns)]
    return own[-1] if own else None


def _take_tool_turns(error):
    """The tool rounds that ``error`` carries, taken once so no outer agent adds them again."""
    turns = getattr(error, "_praisonai_tool_turns", None)
    if turns is not None:
        error._praisonai_tool_turns = None
    return turns


def _emptied(turn, reply):
    """Whether ``reply`` is an answer that the guardrail of its ``turn`` emptied, not missing output."""
    return bool(turn and turn["emptied"]) and reply == ""


def _cut_by_limit(turns, agent, outcome):
    """Whether its time limit, not an answer or a cancel, ended ``agent``'s last turn.

    ``outcome`` is the reply or the error. The OpenAI-native route raises; LiteLLM
    replies with a notice. A turn that answered just in time keeps its answer,
    also one that its guardrail emptied.
    """
    turn = _last_turn(turns, agent)
    return bool(turn and turn["timed_out"]) and (
        isinstance(outcome, InterruptedError) or not (outcome or _emptied(turn, outcome))
        or turn["notice"] is not None)


def _raise_if_cut(turns, agent, reply):
    """Return ``reply``, or raise ``InterruptedError`` if a limit or a cancel cut ``agent``'s turn."""
    turn = _last_turn(turns, agent)
    notice = turn and turn["notice"]
    if notice or _cut_by_limit(turns, agent, reply):
        raise InterruptedError(notice or str(reply or "Task interrupted: timeout"))
    return reply


def _chat_or_raise_if_cut(agent, *args, _method="chat", **kwargs):
    """``agent.chat(...)``, but a turn cut by its time limit or a cancel raises on every route."""
    with _record_turns() as turns:
        return _raise_if_cut(turns, agent, getattr(agent, _method)(*args, **kwargs))


async def _achat_or_raise_if_cut(agent, *args, _method="achat", **kwargs):
    """Async twin of :func:`_chat_or_raise_if_cut`."""
    with _record_turns() as turns:
        return _raise_if_cut(turns, agent, await getattr(agent, _method)(*args, **kwargs))


# Public names for other PraisonAI packages (G-22); the private names stay.
raise_if_cut, chat_or_raise_if_cut, achat_or_raise_if_cut = (
    _raise_if_cut, _chat_or_raise_if_cut, _achat_or_raise_if_cut)


def _raise_if_failed(turns, agent, reply):
    """Return ``reply``, or raise why ``agent``'s turn has none: its model call failed or it was cut."""
    reply = _raise_if_cut(turns, agent, reply)
    from .autonomy import AutonomyResult

    # An adapter may use completion_reason for its own application data.
    reason = reply.completion_reason if isinstance(reply, AutonomyResult) else None
    if reason in ("timeout", "interrupted"):
        raise InterruptedError(reply.output)
    if reason == "error":
        raise _turn_error(turns, agent) or RuntimeError(reply.error)
    if reply is None and (error := _turn_error(turns, agent)) is not None:
        raise error
    return reply


def _chat_or_raise(agent, *args, _method="chat", **kwargs):
    """``agent.chat(...)`` for callers that report success: a failed or cut turn raises.

    ``None`` without an error, such as a turn that a hook blocked, is returned. An
    autonomous run reports such a turn as an error, so that raises.
    """
    with _record_turns() as turns:
        return _raise_if_failed(turns, agent, getattr(agent, _method)(*args, **kwargs))


async def _achat_or_raise(agent, *args, _method="achat", **kwargs):
    """Async twin of :func:`_chat_or_raise`."""
    with _record_turns() as turns:
        method = getattr(agent, _method) if isinstance(_method, str) else _method
        return _raise_if_failed(turns, agent, await method(*args, **kwargs))


# Agent whose streamed turn has already sent BEFORE_AGENT, set for the chat() fallback of that turn.
_stream_sent_before_agent = contextvars.ContextVar("praisonai_stream_sent_before_agent", default=None)
# Agent whose streamed turn already records agent_start/agent_end, set while its
# non-streaming chat() fallback runs so that turn is not recorded twice.
_stream_traced_agent = contextvars.ContextVar("praisonai_stream_traced_agent", default=None)
# The same agent, if that stream has also stored the turn's prompt and steering notes.
_stream_stored_prompt = contextvars.ContextVar("praisonai_stream_stored_prompt", default=None)
# ``(agent, error)`` of a streamed request that failed for good. The chat() fallback takes the
# error in place of its first request, so the turn sends that request once.
_failed_stream_request = contextvars.ContextVar("praisonai_failed_stream_request", default=None)


def _raise_failed_stream_request(agent):
    """Raise, once, the error that the stream before this chat() fallback got for its request."""
    turn = _active_turn_cancel.get()  # a turn that a hook started has its own entry
    error = turn[2].pop("failed_stream", None) if turn and turn[0] is agent and len(turn) > 2 else None
    if error is not None:
        raise error


# ``(agent, sink)`` for the deferred tool results of a chat() turn on the OpenAI-native route.
_turn_deferred = contextvars.ContextVar("praisonai_turn_deferred", default=None)
# Per-call ``(agent, tool_choice, seed)`` for the OpenAI-native route, bound around its
# dispatch so the call arguments reach the dispatcher without being stored on a shared
# Agent. Keyed by agent so a nested agent run from a tool does not inherit them.
_native_call_options = contextvars.ContextVar("praisonai_native_call_options", default=None)


class _NoopCM:
    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc, tb):
        return False


_NOOP_CM = _NoopCM()


class _ContextVarCM:
    __slots__ = ("_var", "_value", "_token")

    def __init__(self, var, value):
        self._var = var
        self._value = value
        self._token = None

    def __enter__(self):
        self._token = self._var.set(self._value)
        return None

    def __exit__(self, exc_type, exc, tb):
        self._var.reset(self._token)
        return False


_MISSING = object()
_AGENT_CLS = None
_AGENT_STREAM_EMITTER_PROP = None


def _get_agent_stream_emitter_info():
    """Return ``(Agent, Agent.stream_emitter)`` once ``agent.py`` is loaded."""
    global _AGENT_CLS, _AGENT_STREAM_EMITTER_PROP
    agent_cls = _AGENT_CLS
    if agent_cls is None:
        agent_mod = sys.modules.get("praisonaiagents.agent.agent")
        if agent_mod is not None:
            agent_cls = getattr(agent_mod, "Agent", None)
            _AGENT_CLS = agent_cls
    agent_prop = _AGENT_STREAM_EMITTER_PROP
    if agent_prop is None and agent_cls is not None:
        prop = agent_cls.__dict__.get("stream_emitter")
        if (
            isinstance(prop, property)
            and getattr(prop.fget, "__module__", None) == "praisonaiagents.agent.agent"
            and getattr(prop.fget, "__qualname__", None) == "Agent.stream_emitter"
            and not hasattr(prop.fget, "__wrapped__")
        ):
            agent_prop = prop
            _AGENT_STREAM_EMITTER_PROP = prop
    return agent_cls, agent_prop


def _existing_stream_emitter(agent):
    """Return an already-initialized stream emitter without triggering lazy creation."""
    getter = getattr(agent, "_get_existing_stream_emitter", None)
    if callable(getter):
        emitter = getter()
        if emitter is not None:
            return emitter
    else:
        emitter = getattr(agent, "_stream_emitter", None)
        if emitter is not None:
            return emitter
    inst_dict = getattr(agent, "__dict__", None)
    has_inst_emitter = False
    if inst_dict is not None and "stream_emitter" in inst_dict:
        emitter = inst_dict["stream_emitter"]
        if emitter is not None:
            return emitter
        has_inst_emitter = True

    cls = type(agent)
    agent_cls = _AGENT_CLS
    agent_prop = _AGENT_STREAM_EMITTER_PROP
    if agent_prop is None:
        agent_cls, agent_prop = _get_agent_stream_emitter_info()
    if (
        cls is agent_cls
        and agent_prop is not None
        and cls.__dict__.get("stream_emitter") is agent_prop
    ):
        return None

    desc = _MISSING
    for c in cls.__mro__:
        c_dict = c.__dict__
        if "stream_emitter" in c_dict:
            desc = c_dict["stream_emitter"]
            break
    if desc is _MISSING or (agent_prop is not None and desc is agent_prop):
        return None
    desc_type = type(desc)
    if hasattr(desc_type, "__get__"):
        if has_inst_emitter and not (
            hasattr(desc_type, "__set__") or hasattr(desc_type, "__delete__")
        ):
            return None
        return getattr(agent, "stream_emitter", None)
    if has_inst_emitter:
        return None
    return desc


def _emitter_is_active(emitter) -> bool:
    """True when ``emitter`` actually needs StreamEvent objects built and delivered."""
    if emitter is None:
        return False
    has_cb = getattr(emitter, "has_callbacks", None)
    if has_cb is None:
        return callable(getattr(emitter, "emit", None))
    return bool(has_cb or getattr(emitter, "_collect_metrics", False))


class _DeferredIOState:
    """Per-agent deferred session I/O coordination state (atomic across shallow copy)."""
    __slots__ = ("lock", "exec_lock", "queue", "pending", "owner")

    def __init__(self):
        from collections import deque
        self.lock = threading.Lock()
        self.exec_lock = threading.RLock()
        self.queue = deque()
        self.pending = set()
        self.owner = None


class _ReplyCounter:
    __slots__ = ("_agent", "_model")

    def __init__(self, agent, model):
        self._agent = agent
        self._model = model

    def __call__(self, response):
        agent, model = self._agent, self._model
        agent._record_model_llm_usage(
            *agent._extract_llm_usage(response, model=model), model=model
        )


def _bind_native_call_options(agent, tool_choice, seed):
    effective_tool_choice = tool_choice or getattr(agent, '_yaml_tool_choice', None)
    if effective_tool_choice is None and seed is None and _native_call_options.get() is None:
        return _NOOP_CM
    return _ContextVarCM(_native_call_options, (agent, effective_tool_choice, seed))


def _native_call_kwargs(agent):
    """Dispatcher kwargs for the ``tool_choice``/``seed`` bound to ``agent``'s current call."""
    options = _native_call_options.get()
    if options is None or options[0] is not agent:
        return {"tool_choice": getattr(agent, 'tool_choice', None)}
    _, tool_choice, seed = options
    kwargs = {"tool_choice": tool_choice or getattr(agent, 'tool_choice', None)}
    if seed is not None:
        kwargs["seed"] = seed
    return kwargs


def _agent_end_status(db_status: str) -> str:
    """``agent_end`` status for replay: completed, failed or cancelled."""
    return "failed" if db_status == "error" else db_status


async def _abackoff(agent, seconds, cancel_token):
    """Recovery wait that stops early on ``cancel_token``/interrupt; False if cancelled."""
    from .retry_utils import interruptible_sleep
    _interrupted = getattr(agent, "_is_interrupted", lambda: False)
    return await interruptible_sleep(seconds, interrupt_fn=lambda: _interrupted() or (
        cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)()))


def _uses_builtin_llm_request_limits(llm, *, asynchronous, entry="get_response"):
    """Check whether dispatch and the underlying request path honor per-request limits."""
    from ..llm.llm import LLM

    if not isinstance(llm, LLM):
        return False

    # A subclass can inherit get_response and still replace the transport.
    methods = (
        ("get_response_async", "_acompletion_with_retry", "_call_with_retry_async",
         "_call_responses_api_async", "_call_responses_api_async_impl",
         "_stream_responses_api_async", "_stream_responses_api_async_impl")
        if asynchronous
        else (entry, "_completion_with_retry", "_call_with_retry",
              "_call_responses_api", "_call_responses_api_impl",
              "_stream_responses_api", "_stream_responses_api_impl",
              "_stream_responses_api_events", "_responses_stream_events")
    )
    return all(getattr(getattr(llm, name, None), "__func__", None) is getattr(LLM, name) for name in methods)


def _check_chat_cancelled(cancel_token):
    if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
        reason = getattr(cancel_token, "reason", None) or "cancelled"
        raise InterruptedError(f"Agent chat cancelled: {reason}")


def _run_in_turn(agent, cancel_token, fn, *args, **kwargs):
    """Run a streamed turn's tool with that turn's token and deadline (a generator cannot keep them set)."""
    if cancel_token is None:
        return fn(*args, **kwargs)
    turn = _active_turn_cancel.set((agent, cancel_token))
    deadline = getattr(cancel_token, "deadline", None)
    limit = _run_deadline.set(_run_deadline.get() if deadline is None else deadline)
    try:
        return fn(*args, **kwargs)
    finally:
        _run_deadline.reset(limit)
        _active_turn_cancel.reset(turn)


def _custom_stream_in_turn(start, cancel_token):
    """Yield from the stream a custom LLM's ``start()`` returns; end with a notice once the turn must stop.

    A silent backend cannot hold the turn: a reader thread waits for it. All its steps share
    one context, so it may keep context variables set from one chunk to the next.
    """
    context, end, stream = contextvars.copy_context(), object(), None

    def step(turn):
        nonlocal stream
        _turn.set(turn)  # each step may be another one
        if stream is None:
            stream = iter(start())
        return next(stream, end)

    def read():
        try:
            while (chunk := advance()) is not end:
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                context.run(close)

    with contextlib.closing(LimitedStream(partial(_check_chat_cancelled, cancel_token), read())) as chunks:
        try:
            while True:
                # The turn waits for this step: agents it calls must see that, or they could wait for each other.
                advance = awaited(partial(context.run, step, _turn.get()))
                chunk = next(chunks, end)
                if chunk is end:
                    return
                yield chunk
        except InterruptedError:
            if not cancel_token.is_set():
                raise
            yield _stop_notice(cancel_token)


def _stop_notice(cancel_token):
    """What a custom LLM's turn answers once it was stopped, as LiteLLM's does."""
    return f"Task interrupted: {getattr(cancel_token, 'reason', None) or 'user'}"


def _ask_custom_llm(llm, llm_kwargs, cancel_token):
    """``llm.get_response()``; the wait for a backend of the user's own ends with the turn."""
    if cancel_token is None or _uses_builtin_llm_request_limits(llm, asynchronous=False):
        return llm.get_response(**llm_kwargs)  # LLM's own requests end with the turn
    try:
        return run_limited(partial(_check_chat_cancelled, cancel_token),
                           awaited(partial(llm.get_response, **llm_kwargs)))
    except InterruptedError:
        if not cancel_token.is_set():
            raise
        return _stop_notice(cancel_token)


async def _aask_custom_llm(llm, llm_kwargs, cancel_token):
    """Async twin of :func:`_ask_custom_llm`; a stopped ``get_response_async()`` is cancelled."""
    if cancel_token is None or _uses_builtin_llm_request_limits(llm, asynchronous=True):
        return await llm.get_response_async(**llm_kwargs)

    async def ask():
        return await llm.get_response_async(**llm_kwargs)

    try:
        return await arun_limited(partial(_check_chat_cancelled, cancel_token), awaited(ask()))
    except InterruptedError:
        if not cancel_token.is_set():
            raise
        return _stop_notice(cancel_token)


# Cancel token of the request being sent in this context, for ``_obey_turn``.
_sending_for = contextvars.ContextVar("praisonai_sending_for", default=None)


def _obey_turn(client):
    """Let the SDK ``client`` start no further attempt once the turn that sends it is over.

    The SDK has no public hook for this. Without it, a request left behind still
    ends by its timeout, after the SDK's own retries.
    """
    client = getattr(client, "_sdk", lambda: client)()  # the fast client sends these through the SDK's
    prepare = getattr(client, "_prepare_options", None)
    if not hasattr(type(client), "_prepare_options") or getattr(prepare, "obeys_turn", False):
        return  # a stand-in for the SDK, or done before

    def prepare_in_turn(options):
        token = _sending_for.get()
        if token is not None:
            _check_chat_cancelled(token)
            if getattr(token, "_observed", False) is True:  # an abandoned worker: its turn has returned
                raise InterruptedError("Agent chat cancelled: the turn is over")
        return prepare(options)

    prepare_in_turn.obeys_turn = True
    client._prepare_options = prepare_in_turn


def _send_natively(client, create, cancel_token, params):
    """Call ``create`` of the sync ``client``; its request, SDK retries and reads end with the turn."""
    from ..llm.openai_client import _drop_private_keys
    _drop_private_keys(params)
    if cancel_token is None:
        return create(**params)
    check = partial(_check_chat_cancelled, cancel_token)
    _obey_turn(client)
    left = time_left(cancel_token)
    if left is not None:
        params = {**params, "timeout": request_timeout(
            params.get("timeout", getattr(client, "timeout", None)), left)}
    sending = _sending_for.set(cancel_token)
    try:
        result = run_limited(check, create, **params)
    finally:
        _sending_for.reset(sending)
    return LimitedStream(check, result) if params.get("stream") else result


async def _asend_natively(create, cancel_token, params):
    """Async twin of :func:`_send_natively`; cancelling closes the connection."""
    from ..llm.openai_client import _drop_private_keys
    _drop_private_keys(params)
    if cancel_token is None:
        return await create(**params)
    check = partial(_check_chat_cancelled, cancel_token)
    result = await arun_limited(check, create(**params))
    return LimitedStream(check, result) if params.get("stream") else result


def _stopped_unanswered(cancel_token):
    """Whether the turn bound here was stopped before it had an approved answer.

    An answer kept although the turn was stopped while it was checked is a completed run.
    """
    if cancel_token is None or not cancel_token.was_cancelled():
        return False
    turn = _active_turn_cancel.get()
    return not (turn and len(turn) > 2 and turn[2]["answered"])


def _acquire_slot(limiter, cancel_token):
    """Wait for a slot of the agent's rate limiter, if it has one, but not longer than the turn."""
    if limiter is None:
        return
    if cancel_token is None:
        return limiter.acquire()
    run_limited(partial(_check_chat_cancelled, cancel_token), limiter.acquire)


async def _aacquire_slot(limiter, cancel_token, *, on_thread=False):
    """Async twin of :func:`_acquire_slot`. ``on_thread``: use the limiter's synchronous wait."""
    if limiter is None:
        return
    wait = asyncio.to_thread(limiter.acquire) if on_thread else limiter.acquire_async()
    if cancel_token is None:
        return await wait
    await arun_limited(partial(_check_chat_cancelled, cancel_token), wait)


# The agent that sends its request again after a failure, on the OpenAI client.
_retrying_agent = contextvars.ContextVar("praisonai_retrying_agent", default=None)


def _retrying(agent):
    if agent is None and _retrying_agent.get() is None:
        return _NOOP_CM
    return _ContextVarCM(_retrying_agent, agent)


def _note_stopped_turn(agent, cancel_token):
    """Keep why the turn stopped, if one of its checks saw it cancelled or out of time."""
    if getattr(cancel_token, "timed_out", False):
        agent._last_stop_reason = "timeout"
    elif getattr(cancel_token, "_observed", False):
        agent._last_stop_reason = "cancelled"


def _enter_turn(agent, cancel):
    """Mark a ``chat``/``achat`` turn in flight and bind its cancel token to this context."""
    with _turns_lock:
        agent._turns_in_flight = getattr(agent, "_turns_in_flight", 0) + 1
    outer = _active_turn_cancel.get()
    deadline = getattr(cancel, "deadline", None)
    limit = _run_deadline.set(deadline) if isinstance(deadline, (int, float)) else None
    counters = {"tools": 0, "given": (),  # tools started, and the turn's own ``tools=`` once one did
                "error": None, "timed_out": False, "emptied": False,
                "answered": False,  # an answer of the model was approved
                "notice": None,  # LiteLLM's reply for a stopped turn, once it gave one
                "agent": agent,
                "outer": outer[2] if outer and len(outer) > 2 else None}
    for turns in _turn_counters.get():
        turns.append(counters)
    slot = [agent, None, _new_loop_window(agent), []]
    return _active_turn_cancel.set((agent, cancel, counters)), _turn_loop_guard.set(slot), limit


def _exit_turn(agent, ctx_token):
    """Undo ``_enter_turn``: restore the context's cancel token and drop the in-flight count."""
    if ctx_token is None:
        return
    with _turns_lock:
        agent._turns_in_flight = max(getattr(agent, "_turns_in_flight", 1) - 1, 0)
    turn = _active_turn_cancel.get()
    if turn and len(turn) > 2:
        turn[2]["timed_out"] = bool(getattr(turn[1], "timed_out", False))
    cancel_token, guard_token, limit = ctx_token
    bound = [(_active_turn_cancel, cancel_token), (_turn_loop_guard, guard_token)]
    if limit is not None:
        bound.append((_run_deadline, limit))
    for var, token in bound:
        try:
            var.reset(token)
        except (ValueError, LookupError):
            var.set(None)


def _current_turn_loop_guard(agent):
    """Return this turn's loop guard for ``agent`` (lazily created, sharing the agent
    guard's config), or ``None`` when not inside one of ``agent``'s chat turns."""
    slot = _turn_loop_guard.get()
    if slot is None or slot[0] is not agent:
        return None
    with _turns_lock:
        if slot[1] is None:
            from ..escalation.loop_guard import LoopGuard
            slot[1] = LoopGuard(agent._loop_guard.config)
        return slot[1]


def _new_loop_window(agent):
    """The loop detector window for a new turn: ``agent``'s autonomous run's, else an empty one."""
    run = _run_loop_window.get()
    return run[1] if run is not None and run[0] is agent else []


def _current_turn_loop_window(agent):
    """This turn's loop detector window, or ``None`` when not inside one of ``agent``'s turns."""
    slot = _turn_loop_guard.get()
    return slot[2] if slot is not None and slot[0] is agent else None


def _turn_results(agent):
    """The list with the results of this turn's finished tool calls, or None outside a turn of ``agent``."""
    slot = _turn_loop_guard.get()
    return slot[3] if slot is not None and slot[0] is agent else None


def _bind_turn_loop_guard(slot):
    """Bind ``slot`` to ``_turn_loop_guard`` for one step, restoring the prior slot on exit."""
    return _ContextVarCM(_turn_loop_guard, slot)


def _loop_window_scope(agent, window):
    """Let every turn of ``agent`` started in this block share the loop detector ``window``."""
    return _ContextVarCM(_run_loop_window, (agent, window))


def _redacted(exc):
    """A provider error's text for the log; a 401 echoes part of the key."""
    from ..secrets import redact_outbound
    return redact_outbound(str(exc))


def _is_fatal_model_error(exc):
    """Invalid model / bad request: re-raise instead of returning ``None`` (#5956)."""
    from ..llm.error_classifier import _is_fatal_model_error as _fatal
    return _fatal(exc)


def _reset_loop_guard_for_turn(agent):
    """Start fresh per-turn loop-guard limits. Inside a chat turn this drops the turn's
    own guard; outside one it resets the agent-level guard. Never force-creates a guard."""
    slot = _turn_loop_guard.get()
    if slot is not None and slot[0] is agent:
        slot[1] = None
        return
    guard = getattr(agent, "_loop_guard", None)
    if guard is not None:
        guard.reset_turn()



from typing import List, Optional, Any, Dict, Union, Generator, Type, TypeVar, overload, TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic import BaseModel  # return annotations only

_OutputT = TypeVar("_OutputT", bound="BaseModel")


def _sleep_unless_cancelled(seconds: float, cancel_token: Any = None, step: float = 0.2) -> None:
    """Sleep for ``seconds``, raising ``InterruptedError`` as soon as ``cancel_token`` is set."""
    deadline = time.monotonic() + seconds
    while True:
        if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
            reason = getattr(cancel_token, "reason", None) or "cancelled during retry backoff"
            raise InterruptedError(f"Agent chat cancelled: {reason}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(step, remaining))


@contextlib.contextmanager
def _deadline_scope(seconds):
    """Bound every turn and tool started in this block to ``seconds`` from now (no-op when falsy)."""
    if not seconds:
        yield
        return
    deadline = time.monotonic() + seconds
    outer = _run_deadline.get()
    token = _run_deadline.set(deadline if outer is None else min(deadline, outer))
    try:
        yield
    finally:
        _run_deadline.reset(token)


# Stop events for turns started in this context. Orchestrators (Parallel,
# AgentTeam.astart) open a ``_stop_scope`` so abandoned branches still running
# in worker threads observe the stop at their next cancel check. A tuple so a
# nested scope still honours its enclosing ones.
_run_stops = contextvars.ContextVar("praisonai_run_stops", default=())


@contextlib.contextmanager
def _stop_scope(stop=None):
    """Bind a stop event to this block. A caller-supplied event owns its lifetime."""
    owned = stop is None
    if owned:
        stop = threading.Event()
        stop.ends_with_scope = True  # background work does not end with it: leave_turn()
    token = _run_stops.set(_run_stops.get() + (stop,))
    try:
        yield stop
    finally:
        if owned:
            stop.set()
        _run_stops.reset(token)


stop_scope = _stop_scope  # public name for other PraisonAI packages (G-22); the private name stays


def _run_is_over():
    """Whether the work around this context, not just one of its turns, was stopped or ran out of time."""
    return time_left() == 0 or any(stop.is_set() for stop in _run_stops.get())


def _start_handler(handler, context):
    """Call a task's handler and record that it started, or raise if the run is over."""
    for turns in _turn_counters.get():
        turns.handlers.append(handler)
    if _run_is_over():  # look after the record: whoever ends the run reads it after that
        raise InterruptedError("Task handler not started: the run is over")
    return handler(context)


class _TurnCancelToken:
    """Track cancellation observed by one call without shared backend state.

    An optional ``deadline`` (``time.monotonic()``) makes the token report set
    once it passes, so the existing cancel checks also stop an overrunning turn.
    """

    def __init__(
        self,
        source: Any,
        *,
        turn_id: Optional[int] = None,
        deadline: Optional[float] = None,
    ):
        self._source = source
        self._observed = False
        self._turn_id = turn_id
        outer = getattr(source, "deadline", None)
        if isinstance(outer, (int, float)):
            deadline = outer if deadline is None else min(deadline, outer)
        self.deadline = deadline
        self._stops = _run_stops.get()
        self.timed_out = False
        self._reason = None

    def _observe(self, reason, timed_out=False) -> None:
        """Keep what stopped the turn first: a cancel stays one when its time runs out too."""
        with _turns_lock:
            if not self._observed:
                self._reason, self.timed_out, self._observed = reason, timed_out, True

    def is_set(self) -> bool:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self._observe("timeout", timed_out=True)
            return True
        if any(stop.is_set() for stop in self._stops):
            reasons = (getattr(s, "reason", None) for s in self._stops if s.is_set())
            self._observe(next(filter(None, reasons), "run abandoned by caller"))
            return True
        turn_checker = getattr(self._source, "_turn_is_cancelled", None)
        if self._turn_id is not None and callable(turn_checker):
            is_set = bool(turn_checker(self._turn_id))
        else:
            is_set = bool(getattr(self._source, "is_set", lambda: False)())
        if is_set:
            self._observe(getattr(self._source, "reason", None), getattr(self._source, "timed_out", False) is True)
        return is_set

    @property
    def reason(self):
        if self._observed:
            return self._reason
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "timeout"
        return getattr(self._source, "reason", None)

    @property
    def counts_cut_request(self) -> bool:
        """Whether a request cut by the end of the turn may still be answered, to count its cost."""
        return any(getattr(stop, "counts_cut_request", False) for stop in self._stops)

    @property
    def notice(self) -> Optional[str]:
        """What LiteLLM replies for this turn once it is stopped, else None."""
        return f"Task interrupted: {self._reason or 'user'}" if self._observed else None

    def check(self) -> None:
        if self.is_set():
            raise InterruptedError(f"Operation cancelled: {self.reason or 'unknown'}")

    def was_cancelled(self) -> bool:
        return self._observed or self.is_set()

    def close(self) -> None:
        end_turn = getattr(self._source, "_end_turn", None)
        if self._turn_id is not None and callable(end_turn):
            end_turn(self._turn_id)
            self._turn_id = None

    def __getattr__(self, name: str):
        return getattr(self._source, name)


class ChatMixin:
    """Mixin providing chat methods for the Agent class."""

    # The exception behind the last turn that returned None (G-02); reset to
    # None at the start of every chat()/achat() turn.
    _last_error = None
    _warned_no_stream_reflection = False

    @staticmethod
    def _reflection_parse_kwargs(model: Any, temperature: Optional[float]) -> Dict[str, Any]:
        """Build extra kwargs for self-reflection structured-output calls."""
        if temperature is None:
            return {}
        from ..llm.model_capabilities import is_reasoning_model
        if isinstance(model, str) and is_reasoning_model(model):
            return {}
        return {'temperature': temperature}

    def _none_after_failed_turn(self, exc):
        if not self._remember_failed_turn(exc):
            return None
        try:
            data = self._on_error_input(exc)
            if data is not None:
                self._hook_runner.execute_sync(data.event_name, data)
        except Exception:
            logger.debug("ON_ERROR hook dispatch failed", exc_info=True)
        return None

    async def _anone_after_failed_turn(self, exc):
        if not self._remember_failed_turn(exc):
            return None
        try:
            data = self._on_error_input(exc)
            if data is not None:
                await self._hook_runner.execute_async(data.event_name, data)
        except Exception:
            logger.debug("ON_ERROR hook dispatch failed", exc_info=True)
        return None

    def _remember_failed_turn(self, exc):
        """Return None for a failed turn (1.x contract), but say so and keep the error.

        ``chat()``/``achat()``/``start()`` return None when the LLM call fails;
        the cause used to be visible only in a printed panel. The exception is
        kept on ``agent._last_error`` and a FutureWarning names the change, so
        callers can detect the failure today. Raising instead is a 2.0 decision.
        """
        self._call_on_error(exc)  # first: a callback that uses the agent again resets _last_error
        self._last_error = exc
        turn = _active_turn_cancel.get()
        if turn and turn[0] is self and len(turn) > 2:
            turn[2]["error"] = exc
        from ..llm.error_classifier import is_shutdown_error
        if is_shutdown_error(exc):  # cut off by Ctrl-C/exit: nobody is waiting for this turn
            return False
        # Stable text (no str(exc): request IDs/timestamps would defeat the
        # default once-per-location filter). Under ``-W error`` the warning
        # must not escape or replace the saved error: the contract is None.
        try:
            warnings.warn(
                f"Agent {getattr(self, 'name', None)!r}: the LLM call failed "
                f"({type(exc).__name__}); returning None. The exception is kept on "
                "agent._last_error. A future major release may raise instead.",
                FutureWarning,
                stacklevel=3,
            )
        except FutureWarning:
            pass
        return True

    def _call_on_error(self, exc):
        """Tell the ``on_error`` callback, if set, that a turn has failed. A fault in it is only logged.

        Called once per failed turn on every route, sync also from async code, where the turn
        returns None or raises; not per request, which may be retried. It gets an ``LLMError``
        with the error category, and the provider's error as its cause.
        """
        callback = getattr(self, "on_error", None)
        # A budget stop, a cancel or a tool's own error is no failed model call.
        if not callback or isinstance(exc, (BudgetExceededError, InterruptedError, ToolExecutionError)):
            return
        # The callback may ask the agent again: that turn must not replace what is known of this one.
        kept = {name: getattr(self, name, None) for name in ("_last_stop_reason", "_last_error")}
        try:
            from ..errors import LLMError
            from ..llm.error_classifier import classify_llm_error, is_shutdown_error
            if is_shutdown_error(exc):
                return
            error = exc
            if not isinstance(exc, LLMError) or "error_category" not in exc.context:
                model = self.llm if isinstance(self.llm, str) else "unknown"
                found = classify_llm_error(exc, provider="", model=model)
                if not isinstance(exc, LLMError):
                    error = LLMError(str(exc), model_name=model, agent_id=self.name, is_retryable=found.is_retryable)
                    error.__cause__ = exc
                error.context.update(error_category=found.error_category, user_message=found.user_message)
            callback(error)
        except Exception as hook_error:
            logger.debug(f"Error in on_error hook: {hook_error}")
        finally:
            for name, value in kept.items():
                setattr(self, name, value)

    def _on_error_input(self, exc):
        """Build the terminal event for a failed turn with ON_ERROR observers."""
        runner = getattr(self, "_hook_runner", None)
        _he = _HookEvent or _get_hook_event()
        if runner is None or not runner.registry.has_hooks(_he.ON_ERROR):
            return
        from ..hooks import OnErrorInput
        return OnErrorInput(
            session_id=getattr(self, "_session_id", "default"), cwd=os.getcwd(),
            event_name=_he.ON_ERROR, timestamp=str(time.time()),
            agent_name=getattr(self, "name", None),
            error_type=type(exc).__name__, error_message=str(exc),
            context={"stop_reason": getattr(self, "_last_stop_reason", None)},
        )

    def _before_llm_gate(self, messages, temperature=None, model=None):
        """Run BEFORE_LLM and return ``(messages, block_reason)``.

        Shared by ``_chat_completion`` and the streaming path so a hook sees
        the same payload, can rewrite the message list and can block the
        request on either path. With no registered hook it returns the input
        untouched and never creates an event loop.
        """
        data = self._before_llm_input(messages, temperature, model)
        if data is None:
            return messages, None
        return self._before_llm_outcome(data, self._hook_runner.execute_sync(data.event_name, data))

    async def _abefore_llm_gate(self, messages, temperature=None, model=None):
        """Async twin of :meth:`_before_llm_gate`."""
        data = self._before_llm_input(messages, temperature, model)
        if data is None:
            return messages, None
        return self._before_llm_outcome(data, await self._hook_runner.execute(data.event_name, data))

    def _before_llm_input(self, messages, temperature, model):
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.BEFORE_LLM):
            return None
        from ..hooks import BeforeLLMInput
        return BeforeLLMInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=_he.BEFORE_LLM,
            timestamp=str(time.time()),
            agent_name=self.name,
            messages=messages,
            model=str(model or self.llm),
            temperature=temperature,
        )

    def _before_llm_outcome(self, before_llm_input, results):
        messages = before_llm_input.messages
        if self._hook_runner.is_blocked(results):
            reason = next(
                (getattr(r.output, "reason", None) for r in results
                 if r.output and getattr(r.output, "is_denied", lambda: False)()),
                None,
            ) or "Blocked by hook"
            logger.warning(f"Agent {self.name} LLM request blocked by BEFORE_LLM hook: {reason}")
            return messages, reason
        # Adopt any in-place/message rewrite the sequential hooks produced.
        return messages, None

    def _emit_after_llm_hook(self, messages, response, start_time,
                             prompt_tokens=0, completion_tokens=0,
                             latency_ms=None, model=None, *, tokens_used=None):
        """Fire AFTER_LLM with the payload shape used by ``_chat_completion``."""
        data = self._after_llm_input(messages, response, start_time, prompt_tokens, completion_tokens,
                                     latency_ms, model, tokens_used)
        if data is not None:
            self._hook_runner.execute_sync(data.event_name, data)

    async def _aemit_after_llm_hook(self, messages, response, start_time,
                                    prompt_tokens=0, completion_tokens=0, *, model=None, tokens_used=None):
        """Async twin of :meth:`_emit_after_llm_hook`."""
        data = self._after_llm_input(messages, response, start_time, prompt_tokens, completion_tokens,
                                     None, model, tokens_used)
        if data is not None:
            await self._hook_runner.execute(data.event_name, data)

    def _after_llm_input(self, messages, response, start_time, prompt_tokens, completion_tokens,
                         latency_ms, model, tokens_used):
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.AFTER_LLM):
            return None
        from ..hooks import AfterLLMInput
        return AfterLLMInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=_he.AFTER_LLM,
            timestamp=str(time.time()),
            agent_name=self.name,
            messages=messages,
            response=str(response),
            model=(
                model if model is not None
                else (self.llm if isinstance(self.llm, str) else str(self.llm))
            ),
            tokens_used=prompt_tokens + completion_tokens if tokens_used is None else tokens_used,
            latency_ms=latency_ms if latency_ms is not None else (time.time() - start_time) * 1000,
        )

    def _refused_stream_text(self, prompt, text, start_time):
        """Send AFTER_AGENT for a stream that a BEFORE_LLM hook refused and return the text to show.

        Nothing is stored: a refused prompt stays out of the history and the memory.
        """
        tools_used = self._drain_turn_tools()
        _he = _HookEvent or _get_hook_event()
        if self._hook_runner.registry.has_hooks(_he.AFTER_AGENT):
            data = self._build_after_agent_input(prompt, text, start_time, tools_used)
            results = self._hook_runner.execute_sync(_he.AFTER_AGENT, data)
            text = self._apply_after_agent_results(text, data, results, update_history=False)
        return text

    def _finish_stream_turn(self, prompt, response_text, start_time):
        """Run the after-turn pipeline for a completed streamed turn.

        Same finaliser as chat(): AFTER_AGENT, memory persistence,
        auto-memory, auto-learning, nudge and skill review. Text already
        yielded cannot be rewritten, so an AFTER_AGENT rewrite only updates
        in-memory history and memory.
        """
        final = self._trigger_after_agent_hook(prompt, response_text, start_time)
        if final != response_text:
            logger.warning(
                f"Agent {getattr(self, 'name', '')}: AFTER_AGENT modified a streamed "
                "response; the text already yielded to the caller is unchanged."
            )

    @property
    def last_durable_run_id(self) -> Optional[str]:
        """Identifier of the most recently started durable turn, if any."""
        return getattr(self, "_last_durable_run_id", None)

    def _get_durable_run_context(self):
        execution = getattr(self, "execution", None)
        if execution is None or not getattr(execution, "durable", False):
            return None
        from .durable import get_durable_run

        return get_durable_run()

    def _turn_cancel_token(self, source: Any, *, explicit: bool):
        """Create per-turn cancellation state while consuming default requests once.

        ``ExecutionConfig.max_execution_time`` and any enclosing
        ``run_autonomous`` timeout become the token's deadline.
        """
        limit = getattr(self, "max_execution_time", None)
        begin_turn = None if explicit else getattr(source, "_begin_turn", None)
        turn_id = begin_turn() if callable(begin_turn) else None  # from here a stop reaches the turn
        cancelled = getattr(source, "is_set", None)
        if limit and getattr(self, "_using_custom_llm", False) and not (cancelled and cancelled()):
            # Loading LiteLLM takes seconds the first time: it is not the turn's time.
            with contextlib.suppress(Exception):  # the turn itself reports what is wrong
                self.llm_instance
        deadline = time.monotonic() + limit if limit else None
        outer = _run_deadline.get()
        if outer is not None:
            deadline = outer if deadline is None else min(deadline, outer)
        if source is None:
            if deadline is None and not _run_stops.get():
                return None
            return _TurnCancelToken(None, deadline=deadline)
        return _TurnCancelToken(source, turn_id=turn_id, deadline=deadline)

    @contextlib.contextmanager
    def _backend_turn(self, cancel_token):
        """A turn of a managed backend, with its cancel token. A stop during the run is this turn's."""
        self._last_stop_reason = "completed"
        cancel = cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None)
        turn_token = self._turn_cancel_token(cancel, explicit=cancel_token is not None)
        try:
            _check_chat_cancelled(turn_token)
            yield turn_token
        finally:
            if turn_token is not None:
                _note_stopped_turn(self, turn_token)
                turn_token.close()

    _notify_tool_call = staticmethod(notify_tool_call)

    def _durable_sync_tool_executor(self, execute_tool_fn):
        """Wrap tool execution only while an opt-in durable run is active."""
        context = self._get_durable_run_context()
        if context:
            execute = context.wrap_sync(execute_tool_fn)
            if execute is not None:
                execute._accepts_durable_iteration = True
            return execute
        return execute_tool_fn

    def _durable_async_tool_executor(self, execute_tool_fn):
        """Async counterpart of :meth:`_durable_sync_tool_executor`."""
        context = self._get_durable_run_context()
        if context:
            execute = context.wrap_async(execute_tool_fn)
            if execute is not None:
                execute._accepts_durable_iteration = True
            return execute
        return execute_tool_fn

    def _memory_recall_config(self) -> Any:
        """The config for turn-start recall; a store passed as ``memory=`` gets the defaults and its own user.

        A store that names no user is not recalled from: nothing tells whose records it holds.
        """
        config = getattr(self, "_memory_config", None)
        memory = getattr(self, "_memory_instance", None)
        if config is None and memory is not None and getattr(self, "memory", None) is memory:
            user_id = getattr(memory, "_default_user_id", None)
            if user_id:
                from ..config.feature_configs import MemoryConfig
                return MemoryConfig(user_id=user_id)
        return config

    def _memory_prefetch_scope(self) -> Dict[str, Any]:
        """Return explicit identity filters for a shared memory backend."""
        config = getattr(self, "_memory_config", None) or self._memory_recall_config()
        from ..memory.scope import get_memory_user_id, get_store_scope

        user_id = get_memory_user_id(config)
        scope = {"user_id": user_id} if user_id else get_store_scope(getattr(self, "_memory_instance", None))
        session_id = getattr(config, "session_id", None)
        if session_id:
            scope["session_id"] = session_id
            scope["metadata_filter"] = {**scope.get("metadata_filter", {}), "session_id": session_id}
        return scope

    @staticmethod
    def _memory_prefetch_search_queries(query: str) -> List[str]:
        """Build LIKE-friendly search terms from a natural-language user turn.

        SQLite and other substring backends match the full query string. A recall
        question such as "What is my project codename?" does not LIKE-match a
        stored turn that only mentions "ORANGE-PANDA", so we fall back to
        significant tokens when the verbatim query returns nothing (#5667).
        """
        q = (query or "").strip()
        if not q:
            return []

        seen: set[str] = set()
        ordered: List[str] = []

        def _add(term: str) -> None:
            term = term.strip()
            if not term:
                return
            key = term.casefold()
            if key not in seen:
                seen.add(key)
                ordered.append(term)

        _add(q)
        stop = frozenset(
            {
                "what", "is", "my", "the", "a", "an", "your", "please", "tell",
                "me", "how", "do", "does", "can", "you", "with", "for", "this",
                "that", "are", "was", "were", "should", "would", "could", "have",
                "has", "had", "will", "about", "from", "when", "where", "who",
                "why", "which", "reply", "only", "exactly", "once", "say",
            }
        )
        words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", q)
        significant = [w for w in words if w.casefold() not in stop and len(w) >= 3]
        if significant:
            _add(" ".join(significant))
        for word in significant:
            if len(word) >= 5 or "-" in word or word[:1].isupper():
                _add(word)
        # Cap search calls so a long pasted prompt cannot trigger many scans.
        return ordered[:5]

    @staticmethod
    def _memory_prefetch_query(prompt: Any) -> str:
        """Return the user-authored text used for turn-start memory lookup."""
        if isinstance(prompt, str):
            return prompt.strip()
        if isinstance(prompt, list):
            parts = []
            for item in prompt:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
            return "\n".join(parts).strip()
        return str(prompt).strip() if prompt is not None else ""

    @staticmethod
    def _memory_prefetch_text(item: Any) -> str:
        """Extract display text from the common memory-adapter result shapes."""
        if isinstance(item, str):
            return item.strip()
        if isinstance(item, dict):
            for key in ("memory", "text", "content", "value"):
                value = item.get(key)
                if isinstance(value, str):
                    return str(value).strip()
            nested_item = item.get("item")
            if nested_item is not None and nested_item is not item:
                return ChatMixin._memory_prefetch_text(nested_item)
        for attr in ("memory", "text", "content", "value"):
            value = getattr(item, attr, None)
            if isinstance(value, str):
                return str(value).strip()
        nested_item = getattr(item, "item", None)
        if nested_item is not None and nested_item is not item:
            return ChatMixin._memory_prefetch_text(nested_item)
        return ""

    def _format_memory_prefetch(self, results: Any, limit: int, token_budget: int) -> str:
        """Format deduplicated memory hits inside a strict estimated-token budget."""
        if not isinstance(results, (list, tuple)):
            return ""

        try:
            from ..context.tokens import estimate_tokens_heuristic
        except ImportError:  # pragma: no cover - core module is always present
            def estimate_tokens_heuristic(text: str) -> int:
                return max(1, len(text) // 4)

        lines = []
        seen = set()
        for item in results:
            text = self._memory_prefetch_text(item)
            if not text or text in seen:
                continue
            seen.add(text)
            lines.append(f"- {text}")
            if len(lines) >= limit:
                break

        if not lines or token_budget <= 0:
            return ""

        rendered = "\n".join(lines)
        if estimate_tokens_heuristic(rendered) <= token_budget:
            return rendered

        # Token estimation is monotonic for prefixes, so binary search keeps
        # the largest safe prefix and makes truncation explicit to the model.
        suffix = "…"
        low, high = 0, len(rendered)
        while low < high:
            mid = (low + high + 1) // 2
            candidate = rendered[:mid].rstrip() + suffix
            if estimate_tokens_heuristic(candidate) <= token_budget:
                low = mid
            else:
                high = mid - 1
        return (rendered[:low].rstrip() + suffix) if low else ""

    @staticmethod
    def _memory_prefetch_enabled(config: Any, memory: Any) -> bool:
        """Resolve ``MemoryConfig.prefetch`` (None = auto) for this backend."""
        if not config or memory is None:
            return False
        prefetch = getattr(config, "prefetch", False)
        if prefetch is not None:
            return bool(prefetch)
        # Auto: the full Memory class returns no system-prompt context without
        # a query, so stored facts only reach the model via prefetch (#6040).
        # If its module was never imported, the instance cannot be a Memory.
        memory_module = sys.modules.get("praisonaiagents.memory.memory")
        memory_cls = getattr(memory_module, "Memory", None)
        return memory_cls is not None and isinstance(memory, memory_cls)

    def _prefetch_memory(self, prompt: Any) -> str:
        """Best-effort synchronous turn-start retrieval."""
        if not self.use_system_prompt:
            return ""
        config = self._memory_recall_config()
        memory = getattr(self, "_memory_instance", None)
        if not self._memory_prefetch_enabled(config, memory):
            return ""

        try:
            query = self._memory_prefetch_query(prompt)
            if not query:
                return ""
            limit = max(0, int(getattr(config, "prefetch_limit", 5)))
            budget = max(0, int(getattr(config, "prefetch_token_budget", 512)))
            if not limit or not budget:
                return ""
            scope = self._memory_prefetch_scope()
            results: List[Any] = []
            for term in self._memory_prefetch_search_queries(query):
                if hasattr(memory, "search_long_term"):
                    batch = memory.search_long_term(term, limit=limit, **scope)
                elif hasattr(memory, "search"):
                    batch = memory.search(term, limit=limit, **scope)
                else:
                    return ""
                if batch:
                    results = list(batch)
                    break
            return self._format_memory_prefetch(results, limit, budget)
        except Exception as exc:
            logger.debug("Memory prefetch failed; continuing without recalled context: %s", exc)
            return ""

    def _take_turn_context(self) -> Optional[str]:
        """The text that chat_with_context() gave this turn. Only the turn it started gets it,
        not one that a hook, a guardrail or a tool starts inside it."""
        given = _turn_context.get()
        if given is None or given[0] is not self:
            return None
        _turn_context.set(None)
        return given[1]

    def _with_context_block(self, llm_prompt: Any, context: Optional[str]) -> Any:
        """Return ``llm_prompt`` plus ``context`` in the configured template. Neither is stored."""
        if not context:
            return llm_prompt
        config = self._retrieval_config
        template = (config.context_template if config is not None else "") or (
            "<retrieved_context>\n{context}\n</retrieved_context>"
        )
        try:
            block = template.format(context=context)
        except (KeyError, IndexError, ValueError):  # other braces in it, such as JSON
            block = template.replace("{context}", context)
        if not isinstance(llm_prompt, list):
            return f"{llm_prompt}\n\n{block}"
        parts = list(llm_prompt)
        for i in range(len(parts) - 1, -1, -1):
            if isinstance(parts[i], dict) and parts[i].get("type") == "text":
                parts[i] = dict(parts[i], text=f"{parts[i].get('text', '')}\n\n{block}")
                return parts
        return [*parts, {"type": "text", "text": block}]

    def _add_knowledge_context(self, prompt: Any, llm_prompt: Any, *, force: bool = False, skip: bool = False) -> Any:
        """Return ``llm_prompt`` plus the knowledge the retrieval policy asks for.

        Shared by chat(), achat() and the streams. It may ingest sources and
        search a vector store, so async callers run it in a thread. The input is
        not modified: retrieved text is for this request, not the transcript.
        """
        if not self._knowledge_sources and self.knowledge is None:
            return llm_prompt
        self._ensure_knowledge_processed()
        # Search for what the user wrote, never the repr of image parts.
        query = prompt if isinstance(prompt, str) else self._memory_prefetch_query(prompt)
        if not query.strip():  # an image alone: nothing to search for
            return llm_prompt
        config = self._retrieval_config
        # Without a config, knowledge is always searched unless skipped.
        wanted = config.should_retrieve(query, force=force, skip=skip) if config is not None else not skip
        if not wanted or not self.knowledge:
            return llm_prompt
        context, _ = self._get_knowledge_context(query, use_rag=True)
        context = _append_knowledge_errors_notice(
            context, getattr(self, "_knowledge_errors", None)
        )
        return self._with_context_block(llm_prompt, context)

    async def _aprefetch_memory(self, prompt: Any) -> str:
        """Best-effort asynchronous turn-start retrieval."""
        if not self.use_system_prompt:
            return ""
        config = self._memory_recall_config()
        memory = getattr(self, "_memory_instance", None)
        if not self._memory_prefetch_enabled(config, memory):
            return ""

        try:
            query = self._memory_prefetch_query(prompt)
            if not query:
                return ""
            limit = max(0, int(getattr(config, "prefetch_limit", 5)))
            budget = max(0, int(getattr(config, "prefetch_token_budget", 512)))
            if not limit or not budget:
                return ""
            # asearch_memory() adds the ids of the agent's own config itself.
            scope = {} if getattr(self, "_memory_config", None) else self._memory_prefetch_scope()
            results: List[Any] = []
            for term in self._memory_prefetch_search_queries(query):
                batch = await self.asearch_memory(
                    term, memory_type="long_term", limit=limit, **scope
                )
                if batch:
                    results = list(batch)
                    break
            return self._format_memory_prefetch(results, limit, budget)
        except Exception as exc:
            logger.debug("Async memory prefetch failed; continuing without recalled context: %s", exc)
            return ""

    def _resolve_max_steps(self, default: int = 10) -> int:
        """Resolve the unified multi-step tool budget shared by both loops.

        Reads ``ExecutionConfig.max_steps`` when set (single knob honoured by the
        OpenAI-native and LiteLLM tool-execution loops); otherwise falls back to
        ``max_iter`` and finally ``default`` for backward compatibility.
        """
        resolved = default
        execution = getattr(self, "execution", None)
        if execution is not None:
            resolver = getattr(execution, "resolved_max_steps", None)
            used_resolver = False
            if callable(resolver):
                try:
                    resolved = int(resolver())
                    used_resolver = True
                except Exception:
                    logger.debug("resolved_max_steps() failed; using max_steps as set", exc_info=True)
            if not used_resolver:
                max_steps = getattr(execution, "max_steps", None)
                if max_steps is not None:
                    resolved = int(max_steps)
                else:
                    max_iter = getattr(execution, "max_iter", None)
                    if max_iter is not None:
                        resolved = int(max_iter)

        durable_context = self._get_durable_run_context()
        if durable_context is not None and durable_context.replaying:
            resolved -= durable_context.completed_steps
        return max(0, resolved)

    def _resolve_max_tool_calls(self, default: int = 10) -> int:
        """Resolve the per-turn tool-call guardrail (independent of ``max_steps``)."""
        execution = getattr(self, "execution", None)
        if execution is not None:
            resolver = getattr(execution, "resolved_max_tool_calls", None)
            if callable(resolver):
                try:
                    return int(resolver())
                except Exception:
                    logger.debug("resolved_max_tool_calls() failed; using max_tool_calls_per_turn", exc_info=True)
            return int(getattr(execution, "max_tool_calls_per_turn", default))
        return default

    _EDIT_TOOL_NAMES = frozenset({"edit_file", "apply_patch"})

    def _offers_edit_tool(self, tools=None):
        """True when ``tools`` (default: the agent's tools) include a file-edit primitive."""
        for tool in (tools if tools is not None else getattr(self, "tools", None)) or ():
            if isinstance(tool, list):
                # _format_tools_for_completion flattens a nested list but keeps
                # only its function-schema dicts, so only those can offer an edit tool.
                if self._offers_edit_tool([
                    t for t in tool
                    if isinstance(t, dict) and t.get("type") == "function"
                    and isinstance(t.get("function"), dict)
                ]):
                    return True
                continue
            if isinstance(tool, str):
                name = tool
            elif isinstance(tool, dict):
                function = tool.get("function")
                name = function.get("name") if isinstance(function, dict) else tool.get("name")
            else:
                # A tool's ``name`` is what the model is sent (``@tool(name=...)``
                # keeps the function's own ``__name__``), so it wins.
                name = getattr(tool, "name", None)
                if not isinstance(name, str):
                    name = getattr(tool, "__name__", None)
            # _prune_denied_tools drops denied tools from the payload, so a
            # denied edit tool must not earn the hint either.
            if name in self._EDIT_TOOL_NAMES and self._tool_name_allowed(name):
                return True
        return False

    def _resolve_harness_base_prompt(self, tools=None):
        """Resolve the model-family harness base-prompt fragment, if any.

        Honours an explicit ``harness_base_prompt`` override on the agent when
        set; otherwise resolves lazily from the active model id. The family
        fragments are file-editing guidance, so they apply only when ``tools``
        (default: the agent's tools) include ``edit_file`` or ``apply_patch``.
        Returns an empty string when no fragment applies. Never raises: any
        resolution error collapses to no fragment.
        """
        override = getattr(self, "harness_base_prompt", None)
        if override is not None:
            return override
        if not self._offers_edit_tool(tools):
            return ""
        try:
            from ..model_harness import resolve_harness
            # self.llm may be a string model id or an LLM object; resolve the
            # string form only (unknown/object models keep the default profile).
            model = getattr(self, "llm", None)
            model_id = model if isinstance(model, str) else None
            profile = resolve_harness(model_id)
            return profile.base_prompt or ""
        except Exception:
            return ""

    def _build_system_prompt(self, tools=None, memory_prefetch_context: str = ""):
        """Build the system prompt with tool information.
        
        Args:
            tools: Optional list of tools to use (defaults to self.tools)
            
        Returns:
            str: The system prompt or None if use_system_prompt is False
        """
        if not self.use_system_prompt:
            return None
        
        # Check cache first (skip cache if memory is enabled since context is dynamic)
        if not self._memory_instance:
            tools_key = self._get_tools_cache_key(tools)
            # tools=None keys as "none" whatever self.tools holds, so key the
            # edit-hint decision too; otherwise a cached prefix would keep (or
            # miss) the hint after the agent's tools change.
            persona_key = (self.system_template, self.role, self.goal, hash(self.backstory))
            # Key on the rules/skills revisions so an explicit reload (or other
            # change) reaches the next request instead of a stale prefix. The
            # managers are resolved under the same conditions as the build
            # below, so this triggers no discovery the build would not.
            rules_mgr = (
                self.rules_manager if getattr(self, "_rules_enabled", True) else None
            )
            skill_mgr = self.skill_manager if (
                self._skills or self._skills_dirs or getattr(self, "_skills_auto_discover", False)
            ) else None
            sources_key = (
                getattr(rules_mgr, "_revision", None),
                getattr(skill_mgr, "_revision", None),
            )
            cache_key = (persona_key, tools_key, self._offers_edit_tool(tools), sources_key)

            cached_prompt = self._cache_get(self._system_prompt_cache, cache_key)
            if cached_prompt is not None:
                return self._append_system_prompt_turn_context(
                    cached_prompt, tools=tools,
                )
        else:
            cache_key = None  # Don't cache when memory is enabled
            
        system_prompt = self.system_template
        if not system_prompt:
            system_prompt = f"{self.backstory}\n\nYour Role: {self.role}"
            # Agent(instructions=...) sets backstory and goal to the same text.
            if self.goal != self.backstory:
                system_prompt += f"\n\nYour Goal: {self.goal}"

        # Prepend the model-family harness base prompt when one applies.
        # Resolution is lazy and falls back to a behaviour-preserving default
        # (no fragment) for unknown models or agents without edit tools.
        harness_prompt = self._resolve_harness_base_prompt(tools)
        if harness_prompt:
            system_prompt = f"{harness_prompt}\n\n{system_prompt}"
        
        # Add rules context when rules are enabled (default). Discovery is
        # lazy and gated: accessing self.rules_manager triggers a cheap
        # filesystem scan the first time; if no instruction file/dir is found
        # the manager is dropped, so zero-config runs incur no ongoing cost.
        if getattr(self, "_rules_enabled", True) and self.rules_manager:
            rules_context = self.get_rules_context()
            if rules_context:
                system_prompt += f"\n\n## Rules (Guidelines you must follow)\n{rules_context}"
        
        # Add memory context if memory is enabled
        if self._memory_instance:
            # Use cache-optimized context if model supports prompt caching and cache boundary is requested.
            # Ask the memory first: the capability lookup imports litellm, and its
            # answer is only used by a memory that can build a cache-optimized context.
            use_cache_boundaries = (
                hasattr(self._memory_instance, 'build_cache_optimized_context')
                and hasattr(self, '_model_supports_prompt_caching')
                and self._model_supports_prompt_caching()
            )
            if use_cache_boundaries:
                try:
                    # Get the goal/task description for context building
                    task_desc = getattr(self, 'goal', '') or 'general assistance'
                    cache_result = self._memory_instance.build_cache_optimized_context(
                        task_descr=task_desc,
                        include_cache_boundary=True
                    )
                    memory_context = cache_result.get('stable_prefix', '')
                    if memory_context:
                        system_prompt += f"\n\n## Memory (Information you remember about the user)\n{memory_context}"
                        # Note: the cache boundary marker is intentionally NOT
                        # appended to the prompt text. No provider currently
                        # consumes it as structured cache metadata, so injecting
                        # the raw sentinel would only pollute the system prompt.
                        # Display memory info to user if verbose
                        if self.verbose:
                            self._display_memory_info()
                except (AttributeError, KeyError, TypeError) as e:
                    # Fall back to standard memory context if cache optimization fails
                    memory_context = self.get_memory_context()
                    if memory_context:
                        system_prompt += f"\n\n## Memory (Information you remember about the user)\n{memory_context}"
                        # Display memory info to user if verbose
                        if self.verbose:
                            self._display_memory_info()
            else:
                # Standard memory context without cache boundaries
                memory_context = self.get_memory_context()
                if memory_context:
                    system_prompt += f"\n\n## Memory (Information you remember about the user)\n{memory_context}"
                    # Display memory info to user if verbose
                    if self.verbose:
                        self._display_memory_info()
            
            # Add learn context if learn is enabled (auto-inject when memory="learn")
            learn_context = self.get_learn_context()
            if learn_context:
                system_prompt += f"\n\n## Learned Context (Patterns and insights from past interactions)\n{learn_context}"

        if memory_prefetch_context:
            system_prompt += f"\n\n## Recalled memories\n{memory_prefetch_context}"
        
        # Add skills prompt if skills are configured
        if self._skills or self._skills_dirs or getattr(self, "_skills_auto_discover", False):
            skills_prompt = self.get_skills_prompt()
            if skills_prompt:
                system_prompt += f"\n\n## Available Skills\n{skills_prompt}"
                system_prompt += "\n\nWhen a skill is relevant to the task, read its SKILL.md file to get detailed instructions. If the skill has scripts in its scripts/ directory, you can execute them using the execute_code or run_script tool."
        
        # Cache the base system prompt BEFORE adding session context
        # Session context is per-turn and should not be cached
        if cache_key:
            self._cache_put(self._system_prompt_cache, cache_key, system_prompt)

        return self._append_system_prompt_turn_context(system_prompt, tools=tools)

    def _append_system_prompt_turn_context(self, system_prompt, tools=None):
        """Append current-turn context to either a fresh or cached base prompt."""
        
        # Add session context (platform awareness) if available - AFTER caching
        try:
            session_ctx = (_session_context or _get_session_context_mod()).get_session_context()
            
            # Format session context into prompt if origin or targets are present
            if session_ctx.origin or session_ctx.reachable_targets:
                context_parts = []
                
                # Add origin information
                if session_ctx.origin:
                    origin = session_ctx.origin
                    origin_str = f"You are replying on {origin.platform}"
                    if origin.chat_type and origin.chat_type != "unknown":
                        origin_str += f" ({origin.chat_type}"
                        if origin.display_name:
                            origin_str += f' "{origin.display_name}"'
                        origin_str += ")"
                    if origin.thread_id:
                        origin_str += f" in thread {origin.thread_id}"
                    context_parts.append(origin_str + ".")
                
                # Add reachable targets
                if session_ctx.reachable_targets:
                    target_descriptions = []
                    for target in session_ctx.reachable_targets:
                        desc = f"{target.name}"
                        if target.kind == "home":
                            desc += f" ({target.platform}, home channel)"
                        elif target.kind == "alias":
                            desc += f" ({target.platform}:{target.channel_id})"
                        target_descriptions.append(desc)
                    
                    if target_descriptions:
                        context_parts.append(
                            f"Reachable delivery targets: {', '.join(target_descriptions)}."
                        )
                
                if context_parts:
                    system_prompt += "\n\n## Session Context\n" + "\n".join(context_parts)
        except ImportError:
            # Session context module not available, continue without it
            pass
        except Exception as e:
            # Log unexpected errors but continue
            logger.debug(f"Session context injection failed: {e}", exc_info=True)
            pass
        
        # Add tool usage instructions if tools are available
        # Use provided tools or fall back to self.tools
        tools_to_use = tools if tools is not None else self.tools
        if tools_to_use:
            from ..tools.schema import _is_tool_available
            tool_names = []
            for tool in tools_to_use:
                if not _is_tool_available(tool, getattr(self, "_declared_tool", None)):
                    continue
                try:
                    if callable(tool) and hasattr(tool, '__name__'):
                        tool_names.append(tool.__name__)
                    elif isinstance(tool, dict) and isinstance(tool.get('function'), dict) and 'name' in tool['function']:
                        tool_names.append(tool['function']['name'])
                    elif isinstance(tool, str):
                        tool_names.append(tool)
                    elif hasattr(tool, "to_openai_tool"):
                        # Handle MCP tools
                        openai_tools = tool.to_openai_tool()
                        if isinstance(openai_tools, list):
                            for t in openai_tools:
                                if isinstance(t, dict) and 'function' in t and 'name' in t['function']:
                                    tool_names.append(t['function']['name'])
                        elif isinstance(openai_tools, dict) and 'function' in openai_tools:
                            tool_names.append(openai_tools['function']['name'])
                except (AttributeError, KeyError, TypeError) as e:
                    logger.warning(f"Could not extract tool name from {tool}: {e}")
                    continue
            
            # Prune permission-denied tool names so the advertised surface in the
            # system prompt matches the function schema (and execution-time rules).
            allowed = self._allowed_tool_names(tool_names)
            tool_names = [n for n in tool_names if n in allowed]

            if tool_names:
                system_prompt += f"\n\nYou have access to the following tools: {', '.join(tool_names)}. Use these tools when appropriate to help complete your tasks. Always use tools when they can help provide accurate information or perform actions."
                system_prompt += "\n\nExplain Before Acting: Before calling a tool, provide a brief one-sentence explanation of what you are about to do and why. Skip explanations only for repetitive low-level operations where narration would be noisy. When performing a batch of similar operations (e.g. searching for multiple items), explain the group once rather than narrating each call individually."
        
        # Add prompt injection protection instructions for external tool results
        try:
            trust_instructions = (_tools_trust or _get_tools_trust_mod()).get_system_prompt_addition()
            if trust_instructions:
                system_prompt += f"\n\n## Security: {trust_instructions}"
        except ImportError:
            pass  # Trust module not available, skip security instructions
        
        # Note: Caching is done BEFORE session context injection to avoid cross-user leakage
        # Append per-turn path-scoped (glob) rules last so they are never cached.
        return self._append_system_prompt_suffix(
            self._append_glob_rules_context(system_prompt)
        )

    def _append_system_prompt_suffix(self, system_prompt):
        """Append a per-invocation instruction from the environment.

        Sourced from ``PRAISONAI_APPEND_SYSTEM_PROMPT`` (set by the CLI
        ``--append-system-prompt`` flag or directly for CI). Appended at the
        very END of the assembled prompt so the stable, cacheable prefix is
        preserved (#2993). Never baked into the base-prompt cache and a no-op
        when the variable is unset/empty.
        """
        if not system_prompt:
            return system_prompt
        extra = os.environ.get("PRAISONAI_APPEND_SYSTEM_PROMPT")
        if extra and extra.strip():
            return f"{system_prompt}\n\n{extra.strip()}"
        return system_prompt

    def _append_glob_rules_context(self, system_prompt):
        """Append path-scoped (activation: glob) rules for files touched this run.

        Path-scoped rules activate dynamically: as the agent reads or edits
        files during a run, any glob rule whose pattern matches a touched path
        is injected once, deduplicated against the always/manual rules already
        present in the base prompt. This is per-turn context, so it is added
        after the (cached) base prompt and never baked into the cache.

        The whole path is gated on ``has_glob_rules()`` so workspaces without
        any glob rules incur zero cost.
        """
        if not system_prompt:
            return system_prompt
        if not (getattr(self, "_rules_enabled", True) and self.rules_manager):
            return system_prompt
        manager = self.rules_manager
        if not getattr(manager, "has_glob_rules", None) or not manager.has_glob_rules():
            return system_prompt

        file_paths = self._collect_touched_file_paths()
        if not file_paths:
            return system_prompt

        # Deduplicate against rules already emitted in the base prompt.
        already = {r.name for r in manager.get_active_rules()}
        matched = manager.get_glob_rules_for_paths(list(file_paths), exclude_names=already)
        if not matched:
            return system_prompt

        sections = []
        for rule in matched:
            text = (rule.content or "").strip()
            if not text:
                continue
            header = f"## {rule.name}: {rule.description}" if rule.description else f"## {rule.name}"
            sections.append(f"{header}\n{text}")
        if not sections:
            return system_prompt

        return (
            system_prompt
            + "\n\n## Path-Scoped Rules (apply to the files being worked on)\n"
            + "\n\n".join(sections)
        )

    def _collect_touched_file_paths(self):
        """Extract candidate file paths referenced in the current conversation.

        Scans user prompts and tool results in chat history for path-like
        tokens (containing a supported extension). This gives dynamic, per-turn
        glob activation without threading a path argument through every tool
        call site: as the agent reads/edits files, matching glob rules appear.
        """
        history = getattr(self, "chat_history", None)
        if not history:
            return set()

        pattern = getattr(self, "_glob_path_pattern", None)
        if pattern is None:
            import re as _re
            # Match bare or quoted path tokens ending in a file extension, e.g.
            # foo.py, src/main.py, "tests/test_x.py". Starting only at the first
            # character of a token reads a long token once.
            pattern = _re.compile(r"(?<![\w./\\-])[\w./\\-]+\.[A-Za-z0-9]{1,8}")
            self._glob_path_pattern = pattern

        paths = set()
        for msg in history:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, str) or not content:
                continue
            for match in pattern.findall(content):
                normalized = match.strip("'\"").replace("\\", "/")
                if "." in normalized:
                    paths.add(normalized)
        return paths

    def _build_response_format(self, schema_model):
        """Build response_format dict for native structured output.
        
        Args:
            schema_model: Pydantic model or dict schema
            
        Returns:
            Dict suitable for response_format parameter, or None if not applicable
        """
        if not schema_model:
            return None
        
        from ..llm._strict_schema import strict_schema

        def _wrap_array_in_object(schema):
            """Wrap array schema in object since OpenAI requires root type to be object."""
            if schema.get('type') == 'array':
                return {
                    'type': 'object',
                    'properties': {
                        'items': schema
                    },
                    'required': ['items'],
                    'additionalProperties': False
                }
            return schema
        
        # Handle Pydantic model
        if hasattr(schema_model, 'model_json_schema'):
            schema = strict_schema(schema_model.model_json_schema())
            schema = _wrap_array_in_object(schema)
            name = getattr(schema_model, '__name__', 'response')
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": name,
                    "schema": schema,
                    "strict": True
                }
            }
        
        # Handle dict schema (inline JSON schema from YAML)
        if isinstance(schema_model, dict):
            schema = strict_schema(schema_model)
            schema = _wrap_array_in_object(schema)
            return {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "schema": schema,
                    "strict": True
                }
            }
        
        return None

    def _raise_if_stream_replay_unsafe(self, error: BaseException, tools, tool_runs_at_start) -> None:
        """Re-raise ``error`` if falling back to non-streaming could re-run a tool or a failed hook."""
        from ..llm.error_classifier import is_replay_unsafe_chain
        if is_hook_failure(error) or self._turn_tool_count() != tool_runs_at_start:
            raise error
        if not (tools or getattr(self, "tools", None)):
            return
        if is_replay_unsafe_chain(error):
            raise error

    @staticmethod
    def _assistant_reply_text(reply):
        """Text form of a guardrail-approved reply for history/DB storage."""
        if isinstance(reply, str):
            return reply
        if reply is None:
            return ""
        if hasattr(reply, "model_dump_json"):
            return reply.model_dump_json()
        if isinstance(reply, (dict, list)):
            return json.dumps(reply, default=str)
        return str(reply)

    @staticmethod
    def _normalize_tool_turn(turn: Dict[str, Any]) -> Dict[str, Any]:
        """Return a JSON-serializable copy of an assistant tool-call or tool turn."""
        normalized = dict(turn)
        raw_calls = normalized.get("tool_calls")
        if raw_calls:
            serializable = []
            for tc in raw_calls:
                if isinstance(tc, dict):
                    serializable.append(tc)
                elif hasattr(tc, "model_dump"):
                    serializable.append(tc.model_dump())
                else:
                    fn = getattr(tc, "function", None)
                    serializable.append({
                        "id": getattr(tc, "id", None),
                        "type": getattr(tc, "type", "function"),
                        "function": fn.model_dump() if hasattr(fn, "model_dump") else (
                            fn if isinstance(fn, dict) else {
                                "name": getattr(fn, "name", ""),
                                "arguments": getattr(fn, "arguments", ""),
                            }
                        ),
                    })
            normalized["tool_calls"] = serializable
        elif normalized.get("content") == MEDIA_ATTACHED_NOTE:
            normalized["content"] = MEDIA_DROPPED_NOTE
        return normalized

    def _rollback_unanswered_prompt(self, *, stream_stored=False, cancelled=False):
        """Keep an already saved prompt so a same-text retry will not write it twice."""
        if not cancelled and stream_stored:
            return
        from .memory_mixin import _active_turn_owned
        owned = _active_turn_owned.get()
        if owned and owned[-1].get("role") == "user":
            self._remove_unanswered_prompt(owned[-1])

    def _stage_prompt(self, content, stored, prompt):
        """Make the prompt visible to handoffs now, but save it with the approved reply."""
        staging = not stored and (self._db is not None or self._session_store is not None)
        message = self._add_to_chat_history_if_not_duplicate("user", content, prompt, staging=staging)
        if message and not stored:  # a retried stream may have stored it already
            if staging:
                return partial(self._commit_assistant_reply, session_prompt=(message, time.time()))
            self._persist_message("user", content)
        return self._commit_assistant_reply

    async def _astage_prompt(self, content, prompt):
        """Keep DB callbacks in run order, including native async adapters."""
        staging = self._db is not None or self._session_store is not None
        message = self._add_to_chat_history_if_not_duplicate("user", content, prompt, staging=staging)
        if message:
            if staging:
                return partial(self._acommit_assistant_reply, session_prompt=(message, time.time()))
            await self._apersist_message("user", content)
        return self._acommit_assistant_reply

    def _commit_assistant_reply(self, reply, persist=True, tool_turns=None, deferred=None, session_prompt=None):
        """Record the *approved* assistant reply in chat history (and the DB).

        Called only after guardrail validation so a rejected answer never
        reaches history, the session store or the next turn's context.
        ``deferred`` holds the deferred tool results that came before their calls.
        The reply ``_STOPPED_TURN`` records ``tool_turns`` only.
        """
        text = self._assistant_reply_text(reply)
        if session_prompt is not None:
            prompt, staged_at = session_prompt
            outcome = self._turn_outcome()
            missing = not text.strip() and not _emptied(outcome, text)
            if not tool_turns and (outcome.get("notice") or missing):
                self._remove_unanswered_prompt(prompt)
                return
        turns = [self._normalize_tool_turn(turn) for turn in tool_turns or ()]
        self._append_to_chat_history(*turns)
        if deferred is not None:
            deferred.release()
        if reply is not _STOPPED_TURN:
            turns.append({"role": "assistant", "content": text})
            self._append_to_chat_history(turns[-1])
        if session_prompt is not None:
            # Write the approved exchange together, including a no-tool reflection reply.
            staged = {**prompt, "_staged_at": staged_at}
            self._persist_messages([staged, *turns])
            return
        if not persist:
            return
        if tool_turns:
            self._persist_messages(turns)
        else:
            self._persist_message("assistant", text)

    async def _acommit_assistant_messages(self, reply, persist, tool_turns=(), deferred=None, session_prompt=None):
        text = self._assistant_reply_text(reply)
        if session_prompt is not None:
            prompt, _ = session_prompt
            outcome = self._turn_outcome()
            missing = not text.strip() and not _emptied(outcome, text)
            if not tool_turns and (outcome.get("notice") or missing):
                self._remove_unanswered_prompt(prompt)
                return
        turns = [self._normalize_tool_turn(turn) for turn in tool_turns]
        self._append_to_chat_history(*turns)  # at once: a deferred result must not come between them
        if deferred is not None:
            deferred.release()
        if session_prompt is not None:
            ok = await self._apersist_message("user", prompt.get("content") or "")
            if not ok and not self._is_ephemeral():
                if reply is not _STOPPED_TURN:
                    self._append_to_chat_history({"role": "assistant", "content": text})
                return
        for turn in turns:
            await self._apersist_message(
                turn["role"],
                turn.get("content") or "",
                tool_calls=turn.get("tool_calls"),
                tool_call_id=turn.get("tool_call_id"),
            )
        if reply is _STOPPED_TURN:
            return
        self._append_to_chat_history({"role": "assistant", "content": text})
        if persist or session_prompt is not None:
            await self._apersist_message("assistant", text)

    async def _acommit_assistant_reply(self, reply, persist=True, tool_turns=None, session_prompt=None, deferred=None):
        """Async twin of :meth:`_commit_assistant_reply` (DB write off-loop)."""
        if tool_turns or session_prompt is not None:
            # Finish the exchange even if the caller cancels during the write.
            if (persist or session_prompt is not None) and self._db is not None and any(
                self._async_db_hook(name)
                for name in ("on_user_message", "on_assistant_message", "on_tool_message", "on_agent_message")
            ):
                commit = self._acommit_assistant_messages(
                    reply, persist, tool_turns or (), deferred, session_prompt=session_prompt
                )
            else:
                commit = asyncio.to_thread(
                    self._commit_assistant_reply, reply, persist=persist, tool_turns=tool_turns,
                    deferred=deferred, session_prompt=session_prompt,
                )
            pending = asyncio.create_task(commit)
            try:
                await asyncio.shield(pending)
            except asyncio.CancelledError:
                while not pending.done():
                    try:
                        await asyncio.shield(pending)
                    except asyncio.CancelledError:
                        continue
                pending.result()
                raise
            return
        await self._acommit_assistant_messages(reply, persist)

    def _structured_output_from_message(self, message, schema_model, response_text: str, original_text=None):
        """Resolve a Pydantic ``output_pydantic`` from an LLM message or JSON text.

        When ``original_text`` is given, ``message.parsed`` is only trusted if the
        guardrail left the response unchanged; otherwise the guardrail-approved
        text wins.
        """
        if schema_model is None:
            return response_text
        parsed = getattr(message, "parsed", None) if message is not None else None
        if parsed is not None and (original_text is None or response_text == original_text):
            if isinstance(parsed, schema_model):
                return parsed
            if hasattr(schema_model, "model_validate"):
                try:
                    return schema_model.model_validate(parsed)
                except Exception:
                    logger.debug("%s.model_validate failed on parsed output", getattr(schema_model, "__name__", schema_model), exc_info=True)
        return self._coerce_structured_output(response_text, schema_model)

    def _coerce_structured_output(self, response_text, schema_model):
        """Parse a string response into the requested Pydantic model.

        When ``output_pydantic``/``output_json`` is a Pydantic model, callers
        expect a validated instance rather than a raw string. This tolerates
        markdown code fences around the JSON payload.

        Returns the parsed model instance on success, or the original
        ``response_text`` unchanged if parsing is not possible (preserves
        backward compatibility for non-Pydantic schemas or malformed output).
        """
        if not schema_model or not isinstance(response_text, str):
            return response_text
        if not hasattr(schema_model, "model_validate_json"):
            return response_text

        candidate = response_text.strip()

        def _try_validate(payload: str):
            try:
                return schema_model.model_validate_json(payload)
            except Exception:
                logger.debug("%s.model_validate_json failed", getattr(schema_model, "__name__", schema_model), exc_info=True)
            if hasattr(schema_model, "model_validate"):
                try:
                    return schema_model.model_validate(json.loads(payload))
                except Exception:
                    logger.debug("%s.model_validate failed on decoded JSON", getattr(schema_model, "__name__", schema_model), exc_info=True)
            return None

        validated = _try_validate(candidate)
        if validated is not None:
            return validated

        # Strip a surrounding markdown code fence (```json ... ```) if present
        fenced = re.search(r"```(?:json)?(.*?)```", candidate, re.DOTALL)
        if fenced:
            validated = _try_validate(fenced.group(1).strip())
            if validated is not None:
                return validated

        # Last resort: first complete JSON object embedded in prose
        start = candidate.find("{")
        if start != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(candidate, start)
                validated = _try_validate(json.dumps(obj))
                if validated is not None:
                    return validated
            except ValueError:
                pass

        logger.warning(
            f"Agent {self.name}: output_pydantic={getattr(schema_model, '__name__', schema_model)} "
            f"was requested but the response could not be parsed into the model; "
            f"returning raw string."
        )
        return response_text

    def _supports_native_structured_output(self):
        """Check if current model supports native structured output via response_format.
        
        Auto-detects based on model capabilities using LiteLLM.
        
        Returns:
            bool: True if model supports response_format with json_schema
        """
        try:
            from ..llm.model_capabilities import supports_structured_outputs
        except ImportError:
            return False  # Module genuinely not available - acceptable

        try:
            return supports_structured_outputs(self.llm)
        except Exception as e:
            logger.warning(
                "Structured output capability check failed for agent %s (model=%r); "
                "falling back to prompt-based schema formatting. Check model capability "
                "configuration and optional provider dependencies: %s",
                getattr(self, "name", "<unknown>"),
                self.llm,
                e,
                exc_info=True,
            )
            return False

    def _read_session_view(self, session_id, **kwargs):
        """Remember where a bounded view starts when reading the built-in store."""
        from ..session.store import DefaultSessionStore

        store = self._session_store
        read = getattr(store, "get_working_history", None)
        append = getattr(store, "append_compaction_checkpoint", None)
        if (isinstance(store, DefaultSessionStore)
                and getattr(read, "__func__", None) is DefaultSessionStore.get_working_history
                and getattr(append, "__func__", None) is DefaultSessionStore.append_compaction_checkpoint):
            history, window = store._working_history_view(session_id, **kwargs)
            self._compaction_view = (session_id, window, window.checkpoint)
            return history
        return (read or store.get_chat_history)(session_id, **kwargs)

    def _load_session_history(self):
        """Persisted session history for this agent, or [] when unavailable.

        Extracted so BOTH branches of _build_messages can use it. The injection
        used to live only in the manual-message branch, so an agent configured
        with memory="history" silently dropped its persisted history whenever
        _openai_client was set -- which is the default path for OpenAI models.
        """
        if not self._history_enabled or self._session_store is None:
            return []
        if self._history_session_id == self._session_id:
            # The persisting session is already restored into chat_history by
            # _init_session_store; injecting it again would send it twice.
            return []
        try:
            # Prefer compacted working history (summary + tail) on resume when a
            # compaction checkpoint exists (Issue #2741); falls back to raw chat
            # history for backward compatibility.
            session_history = self._read_session_view(
                self._history_session_id, max_messages=self._history_limit
            )
            from .memory_mixin import _complete_exchanges
            return _complete_exchanges(session_history) if session_history else []
        except Exception as e:
            logger.debug(f"Failed to load session history: {e}")
            return []

    def _build_messages(self, prompt, temperature=1.0, output_json=None, output_pydantic=None, tools=None, use_native_format=False, restore_durable=True, memory_prefetch_context: str = ""):
        """Build messages list for chat completion.
        
        Args:
            prompt: The user prompt (str or list)
            temperature: Temperature for the chat
            output_json: Optional Pydantic model for JSON output
            output_pydantic: Optional Pydantic model for JSON output (alias)
            tools: Optional list of tools to use (defaults to self.tools)
            use_native_format: If True, skip text injection (native response_format will be used)
            
        Returns:
            Tuple of (messages list, original prompt)
        """
        messages = []
        original_prompt = None
        
        # Use openai_client's build_messages method if available
        if self._openai_client is not None:
            session_history = self._load_session_history()
            in_mem_history = self._history_with_images(self.chat_history) if self.chat_history else []
            combined_history = (session_history + in_mem_history) if session_history else in_mem_history
            messages, original_prompt = self._openai_client.build_messages(
                prompt=prompt,
                system_prompt=self._build_system_prompt(
                    tools=tools,
                    memory_prefetch_context=memory_prefetch_context,
                ),
                chat_history=combined_history,
                output_json=None if use_native_format else output_json,
                output_pydantic=None if use_native_format else output_pydantic
            )
        else:
            # Build messages manually
            system_prompt = self._build_system_prompt(
                tools=tools,
                memory_prefetch_context=memory_prefetch_context,
            )
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            
            # Inject session history if enabled (from persistent storage)
            messages.extend(self._load_session_history())
            
            # Add in-memory chat history (current conversation)
            if self.chat_history:
                messages.extend(self._history_with_images(self.chat_history))
            
            # Add user prompt
            if isinstance(prompt, list):
                messages.extend(prompt)
                original_prompt = prompt
            else:
                messages.append({"role": "user", "content": str(prompt)})
                original_prompt = str(prompt)
            
            # Add JSON format instruction if needed (only when not using native format)
            if not use_native_format and (output_json or output_pydantic):
                schema_model = output_pydantic or output_json
                # Handle Pydantic model
                if hasattr(schema_model, 'model_json_schema'):
                    import json
                    json_instruction = f"\nPlease respond with valid JSON matching this schema: {json.dumps(schema_model.model_json_schema())}"
                    messages[-1]["content"] += json_instruction
                # Handle inline dict schema (Option A from YAML)
                elif isinstance(schema_model, dict):
                    import json
                    json_instruction = f"\nPlease respond with valid JSON matching this schema: {json.dumps(schema_model)}"
                    messages[-1]["content"] += json_instruction
        
        durable_context = self._get_durable_run_context()
        if durable_context is not None and restore_durable:
            durable_context.restore_messages(messages, self.execute_tool)

        return messages, original_prompt

    def _declared_tool(self, name):
        """The tool of this Agent that ``name`` stands for, or None."""
        # Only declared tools: never globals() or __main__, which execution
        # refuses too (see ToolExecutionMixin._execute_tool_impl).
        for tool in _offered_first(self.tools, name):
            if callable(tool) and name in (self._get_tool_display_name(tool), getattr(tool, '__name__', None)):
                return tool
        return None

    def _format_tools_for_completion(self, tools=None):
        """Format tools for OpenAI completion API.
        
        Supports:
        - Pre-formatted OpenAI tools (dicts with type='function')
        - Lists of pre-formatted tools
        - Callable functions
        - String function names
        - Objects with to_openai_tool() method
        - Tool Search progressive disclosure (if enabled)
        
        Args:
            tools: List of tools in various formats or None to use self.tools.
                  Note: [] (empty list) means explicitly no tools (security boundary),
                        None means inherit from self.tools
            
        Returns:
            List of formatted tools or empty list
        """
        # Security fix: Distinguish None (inherit) vs [] (explicit deny)
        if tools is None:
            tools = self.tools
        elif isinstance(tools, list) and len(tools) == 0:
            # Explicit empty list - return immediately to enforce boundary
            return []

        # Plugin tools are copied into the Agent's local tool list at
        # construction time. Re-check ownership before advertising them so a
        # later plugin disable/unregister revokes the advertised capability.
        if getattr(self, "_plugin_tool_owners", None) and isinstance(tools, (list, tuple)):
            tools = [tool for tool in tools if self._is_plugin_tool_active(tool)]
        # Asked on every request, before the cache: a tool may become available later.
        if isinstance(tools, (list, tuple)):
            from ..tools.schema import _is_tool_available
            tools = [tool for tool in tools if _is_tool_available(tool, getattr(self, "_declared_tool", None))]
        
        if not tools:
            return []
        
        # A schema override can change the tool definition between requests.
        from ..tools.schema import _has_dynamic_tool_schema

        cache_key = cached_entry = None
        if not _has_dynamic_tool_schema(tools):
            tools_key = self._get_tools_cache_key(tools)
            tool_search_enabled = getattr(self, '_tool_search_config', None) is not None
            cache_key = f"{tools_key}:tool_search={tool_search_enabled}"
            cached_entry = self._cache_get(self._formatted_tools_cache, cache_key)
        if cached_entry is not None:
            cached_tools, cached_metadata = cached_entry
            self._tool_search_metadata = cached_metadata
            # Re-prune: permissions may have changed since the entry was cached.
            return self._prune_denied_tools(cached_tools)
            
        formatted_tools = []
        # Provider-hosted tool specs have no local callable; the provider
        # executes them after this formatter forwards the allowlisted dict.
        try:
            from ..tools.hosted import is_hosted_tool
        except ImportError:
            is_hosted_tool = lambda _tool: False

        for tool in tools:
            if isinstance(tool, dict) and is_hosted_tool(tool):
                formatted_tools.append(tool)
            # Handle pre-formatted OpenAI tools
            elif isinstance(tool, dict) and tool.get('type') == 'function':
                # Validate nested dictionary structure before accessing
                if 'function' in tool and isinstance(tool['function'], dict) and 'name' in tool['function']:
                    formatted_tools.append(tool)
                else:
                    logger.warning(f"Skipping malformed OpenAI tool: missing function or name")
            # Handle lists of tools
            elif isinstance(tool, list):
                for subtool in tool:
                    if isinstance(subtool, dict) and is_hosted_tool(subtool):
                        formatted_tools.append(subtool)
                    elif isinstance(subtool, dict) and subtool.get('type') == 'function':
                        # Validate nested dictionary structure before accessing
                        if 'function' in subtool and isinstance(subtool['function'], dict) and 'name' in subtool['function']:
                            formatted_tools.append(subtool)
                        else:
                            logger.warning(f"Skipping malformed OpenAI tool in list: missing function or name")
            # Handle string tool names
            elif isinstance(tool, str):
                tool_def = self._generate_tool_definition(tool)
                if tool_def:
                    formatted_tools.append(tool_def)
                else:
                    logger.warning(f"Could not generate definition for tool: {tool}")
            # Handle objects with to_openai_tool method (MCP tools)
            elif hasattr(tool, "to_openai_tool"):
                openai_tools = tool.to_openai_tool()
                # MCP tools can return either a single tool or a list of tools
                if isinstance(openai_tools, list):
                    formatted_tools.extend(openai_tools)
                elif openai_tools is not None:
                    if isinstance(getattr(tool, "__original_name__", None), str):
                        # One tool of a server with a prefix: offered as it is in the server's own list
                        openai_tools = {
                            **openai_tools, "function": {**openai_tools["function"], "name": tool.__name__}}
                    formatted_tools.append(openai_tools)
            # Handle foreign tool objects; a BaseTool describes itself (callable branch below)
            elif getattr(tool, "name", None) and hasattr(tool, "run") and not hasattr(tool, "get_schema"):
                tool_def = self._generate_tool_definition(tool.name)
                if tool_def:
                    formatted_tools.append(tool_def)
                else:
                    logger.warning(
                        "Could not generate definition for tool: %s", tool.name
                    )
            # Handle callable functions
            elif callable(tool):
                fname = getattr(tool, "name", None) or getattr(tool, "__name__", None)
                if not fname:
                    logger.warning("Tool %r not recognized (no name)", tool)
                    continue
                # Use the passed callable to match the turn's dispatch order.
                # An agent tool with the same name can have a different schema.
                from ..tools.schema import build_tool_definition
                tool_def = build_tool_definition(tool, fname)
                if tool_def:
                    formatted_tools.append(tool_def)
                else:
                    logger.warning(f"Could not generate definition for tool: {fname}")
            else:
                logger.warning(f"Tool {tool} not recognized")

        from ..tools.schema import first_of_each_name
        formatted_tools = first_of_each_name(formatted_tools, self)

        # Validate JSON serialization before returning
        if formatted_tools:
            try:
                json.dumps(formatted_tools)  # Validate serialization
            except (TypeError, ValueError) as e:
                logger.error(f"Tools are not JSON serializable: {e}")
                return []
        
        # Apply tool search assembly if enabled (after formatting, before caching)
        if hasattr(self, '_tool_search_config') and self._tool_search_config is not None:
            try:
                from ..tools.tool_search import assemble_tool_defs
                # Get context length from LLM config if available
                context_length = getattr(self, '_context_window_size', None)
                
                # Assemble tools with bridge mode check
                assembled_tools, metadata = assemble_tool_defs(
                    tool_defs=formatted_tools,
                    config=self._tool_search_config,
                    context_length=context_length
                )
                
                # Store metadata for bridge tool dispatch
                self._tool_search_metadata = metadata
                formatted_tools = assembled_tools
                
            except ImportError:
                # Tool search module not available, continue with original tools
                logger.warning("Tool search requested but tool_search module not available")
        
        # Strip __praisonai_deferrable__ from provider-facing tool payloads
        # Keep the marker only for internal tool classification
        cleaned_tools = []
        for tool in formatted_tools:
            if isinstance(tool, dict) and "__praisonai_deferrable__" in tool:
                tool_copy = tool.copy()
                tool_copy.pop("__praisonai_deferrable__", None)
                cleaned_tools.append(tool_copy)
            else:
                cleaned_tools.append(tool)
        
        # Sort tools deterministically for cache stability
        def sort_formatted_tools(tools_list):
            """Sort already-formatted tool schemas by function name."""
            def sort_key(tool):
                if isinstance(tool, dict) and tool.get('type') == 'function':
                    return str(tool.get('function', {}).get('name') or '')
                return ''
            return sorted(tools_list, key=sort_key)
        
        cleaned_tools = sort_formatted_tools(cleaned_tools)

        # Cache the unpruned tools with LRU eviction, including tool search
        # metadata, so a later change to the deny/allow sets takes effect.
        if cache_key is not None:
            self._cache_put(
                self._formatted_tools_cache,
                cache_key,
                (cleaned_tools, getattr(self, "_tool_search_metadata", None)),
            )
        # Prune permission-denied tools from the advertised set so the model is
        # only ever offered tools it can actually call. Mirrors the execution-time
        # enforcement in tool_execution.py (_perm_deny / _perm_allow). No-op when
        # no deny set and no allow set are configured (backward compatible).
        return self._prune_denied_tools(cleaned_tools)

    def _build_before_tool_definitions_input(self, formatted_tools):
        """Build the BEFORE_TOOL_DEFINITIONS hook input.

        A deep copy of ``formatted_tools`` is used so that in-place hook
        mutations never leak back into ``_format_tools_for_completion``'s cache
        and corrupt subsequent requests.
        """
        import copy
        from ..hooks import HookEvent, BeforeToolDefinitionsInput
        return BeforeToolDefinitionsInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=HookEvent.BEFORE_TOOL_DEFINITIONS,
            timestamp=str(time.time()),
            agent_name=self.name,
            model=self.llm if isinstance(self.llm, str) else str(self.llm),
            tool_definitions=copy.deepcopy(formatted_tools),
        )

    def _apply_before_tool_definitions_hook(self, formatted_tools):
        """Fire the BEFORE_TOOL_DEFINITIONS hook so hooks/plugins can inspect or
        rewrite the advertised tool definitions before they reach the LLM.

        Mirrors how BEFORE_LLM lets a hook mutate its payload in place. No-op
        (returns the input unchanged) when no hook runner or no tools exist.
        Returns the possibly-mutated list of tool definitions. Synchronous
        path; use ``_aapply_before_tool_definitions_hook`` in async contexts.
        """
        _runner = getattr(self, '_hook_runner', None)
        _he = _HookEvent or _get_hook_event()
        if (not formatted_tools or _runner is None
                or not _runner.registry.has_hooks(_he.BEFORE_TOOL_DEFINITIONS)):
            return formatted_tools
        try:
            _inp = self._build_before_tool_definitions_input(formatted_tools)
            _results = self._hook_runner.execute_sync(_he.BEFORE_TOOL_DEFINITIONS, _inp)
            # Fail closed on a blocking hook/plugin: a POLICY/GUARDRAIL that
            # denies the advertised tool surface must actually withhold it,
            # not just rewrite it. Dropping every definition keeps the model
            # from being offered a tool a guardrail refused.
            if self._hook_runner.is_blocked(_results):
                _reason = next(
                    (getattr(r.output, "reason", None) for r in _results
                     if r.output and getattr(r.output, "is_denied", lambda: False)()),
                    None,
                ) or "Blocked by hook"
                logger.warning(
                    f"[before-tool-definitions] tool definitions blocked by hook: {_reason}"
                )
                return []
            # Adopt mutations, mirroring how BEFORE_LLM adopts its payload.
            return _inp.tool_definitions
        except Exception as _e:
            logger.debug(f"[before-tool-definitions] hook skipped: {_e}")
            return formatted_tools

    async def _aapply_before_tool_definitions_hook(self, formatted_tools):
        """Async variant of ``_apply_before_tool_definitions_hook``.

        ``execute_sync`` raises inside a running event loop, so the async chat
        path must await the hook runner directly to actually run the hook.
        """
        _runner = getattr(self, '_hook_runner', None)
        _he = _HookEvent or _get_hook_event()
        if (not formatted_tools or _runner is None
                or not _runner.registry.has_hooks(_he.BEFORE_TOOL_DEFINITIONS)):
            return formatted_tools
        try:
            _inp = self._build_before_tool_definitions_input(formatted_tools)
            _results = await self._hook_runner.execute(_he.BEFORE_TOOL_DEFINITIONS, _inp)
            # Fail closed on a blocking hook/plugin (see sync variant).
            if self._hook_runner.is_blocked(_results):
                _reason = next(
                    (getattr(r.output, "reason", None) for r in _results
                     if r.output and getattr(r.output, "is_denied", lambda: False)()),
                    None,
                ) or "Blocked by hook"
                logger.warning(
                    f"[before-tool-definitions] tool definitions blocked by hook: {_reason}"
                )
                return []
            return _inp.tool_definitions
        except Exception as _e:
            logger.debug(f"[before-tool-definitions] async hook skipped: {_e}")
            return formatted_tools

    def _prune_denied_tools(self, formatted_tools):
        """Remove tools whose permission resolves to ``deny`` from the payload.

        The advertised tool surface is shaped by the agent's effective
        permission tier (resolved at ``__init__`` into ``_perm_deny`` /
        ``_perm_allow``) so the model is never offered a tool it cannot call.
        ``ask``/``allow`` tools stay advertised — approval still happens at
        execution time (defence in depth). This is a no-op when no ``deny`` set
        and no ``allow`` set are configured, preserving backward compatibility.

        Args:
            formatted_tools: List of OpenAI-schema tool definitions.

        Returns:
            The filtered list (a new list only when something is pruned).
        """
        if not formatted_tools:
            return formatted_tools

        perm_deny = getattr(self, "_perm_deny", None)
        perm_allow = getattr(self, "_perm_allow", None)
        manager = getattr(self, "_permission_manager", None)

        # Fast path: no permission shaping configured -> advertise everything.
        if not perm_deny and perm_allow is None and manager is None:
            return formatted_tools

        def _tool_id(tool):
            if isinstance(tool, dict) and tool.get("type") == "function":
                return str(tool.get("function", {}).get("name") or "")
            return ""

        allowed = self._allowed_tool_names(filter(None, map(_tool_id, formatted_tools)))
        pruned = []
        for tool in formatted_tools:
            name = _tool_id(tool)
            if not name:
                # Keep unrecognized schemas as-is; cannot evaluate permission.
                pruned.append(tool)
                continue
            if name not in allowed:
                logger.debug("Pruning permission-denied tool from payload: %s", name)
                continue
            pruned.append(tool)
        return pruned

    def _permitted_llm_tools(self, tools):
        """``tools`` for a request through ``llm_instance``, without denied ones.

        That route formats tools in the LLM class, which does not know the agent's
        permissions. The rest are passed on as given: for Ollama that class checks
        a call's arguments against the function itself.
        """
        if not tools or not (
            getattr(self, "_perm_deny", None)
            or getattr(self, "_perm_allow", None) is not None
            or getattr(self, "_permission_manager", None) is not None
        ):
            return tools
        permitted = []
        for tool in tools if isinstance(tools, (list, tuple)) else [tools]:
            if hasattr(tool, "to_openai_tool") and not callable(tool):
                tool = tool.to_openai_tool()  # an MCP server stands for several tools
            if isinstance(tool, (dict, list)):
                permitted.extend(self._prune_denied_tools(tool if isinstance(tool, list) else [tool]))
            elif self._tool_name_allowed(tool if isinstance(tool, str) else self._get_tool_display_name(tool)):
                permitted.append(tool)
        return permitted

    def _allowed_tool_names(self, names):
        """The set of ``names`` that :meth:`_tool_name_allowed` accepts.

        The agent's tools are listed once: a server can bring hundreds of names.
        """
        if _loaded_mcp_class() is None:
            return {name for name in names if self._tool_name_allowed(name)}
        by_name, allowed = {}, set()
        for _, tool in self._iter_active_named_tools():
            by_name.setdefault(getattr(tool, "__name__", None), []).append(tool)
        for name in names:
            with _checking_tools(self, by_name.get(name, ())):
                if self._tool_name_allowed(name):
                    allowed.add(name)
        return allowed

    def _definitions_for_hook(self, tools):
        """``tools`` as definitions when a BEFORE_TOOL_DEFINITIONS hook reads them, else None."""
        runner = getattr(self, "_hook_runner", None)
        _he = _HookEvent or _get_hook_event()
        if not tools or runner is None or not runner.registry.has_hooks(_he.BEFORE_TOOL_DEFINITIONS):
            return None
        formatter = getattr(self.llm_instance, "_format_tools_for_litellm", self._format_tools_for_completion)
        return formatter(tools if isinstance(tools, (list, tuple)) else [tools])

    def _tools_for_llm_instance(self, tools):
        """The tools of a turn through ``llm_instance``: permitted, then shaped by the hooks.

        Tools that a hook left as they were are passed on as given, for the
        reason that ``_permitted_llm_tools`` names.
        """
        tools = self._permitted_llm_tools(tools)
        definitions = self._definitions_for_hook(tools)
        shaped = self._apply_before_tool_definitions_hook(definitions)
        return tools if shaped == definitions else shaped

    async def _atools_for_llm_instance(self, tools):
        """Async variant of ``_tools_for_llm_instance``."""
        tools = self._permitted_llm_tools(tools)
        definitions = self._definitions_for_hook(tools)
        shaped = await self._aapply_before_tool_definitions_hook(definitions)
        return tools if shaped == definitions else shaped

    def _tool_name_allowed(self, name):
        """Return ``True`` if ``name`` is callable under the agent's permissions.

        Mirrors the execution-time enforcement in ``tool_execution.py``
        (``_perm_deny`` / ``_perm_allow``): a tool is denied if it is in the
        deny set (unless a rule of the user allows some of its calls) or, when an
        allow set is configured, absent from it.
        ``ask``/``allow`` tools remain callable (approval happens at execution
        time). No-op (always allowed) when no permission shaping is configured.
        """
        if not name:
            return True
        perm_deny = getattr(self, "_perm_deny", None)
        perm_allow = getattr(self, "_perm_allow", None)
        if perm_deny and self._denied_by_tier(name, None, every_call=True):
            return False
        if perm_allow is not None and name not in perm_allow:
            return False
        # Consult the pattern-based PermissionManager (rules loaded from
        # .praisonai/permissions/, YAML or Python). A tool whose effective
        # decision is a hard ``deny`` is hidden from the schema; ``ask``/
        # ``allow`` stay visible (approval still happens at execution time).
        # No-op when no manager is attached, preserving backward compatibility.
        manager = getattr(self, "_permission_manager", None)
        if manager is not None:
            try:
                agent = getattr(self, "name", None)
                if manager.is_denied(name, agent) or _server_name_check(
                        self, name, lambda own: _permission_rules(self).is_denied(own, agent)):
                    return False
            except Exception as e:  # noqa: BLE001
                logger.debug("permission manager is_denied failed for %s: %s", name, e)
        return True

    def _build_multimodal_prompt(
        self, 
        prompt: str, 
        attachments: Optional[List[str]] = None
    ) -> Union[str, List[Dict[str, Any]]]:
        """
        Build a multimodal prompt from text and attachments.
        
        This is a DRY helper used by chat/achat/run/arun/start/astart.
        ``chat_history`` holds the text. Images are kept beside it for the next requests
        (``PRAISONAI_HISTORY_IMAGES``), other attachments are for this turn only.
        
        Routing lives in ``praisonaiagents.agent.attachments``. The contract is
        that an attachment is **never dropped silently**: a bad path raises
        :class:`~praisonaiagents.agent.attachments.AttachmentError`, and a file
        the target model cannot ingest is logged as a warning *and* replaced
        with a visible marker part (or a locally extracted text form) so both
        the caller and the model know what happened.
        
        Args:
            prompt: Text query (ALWAYS stored in chat_history)
            attachments: Image/document/audio paths, URLs, or content-part
                dicts for this turn (never written to a stored session)
            
        Returns:
            Either a string (no attachments) or multimodal message list
        
        Raises:
            AttachmentError: for a path that does not exist or cannot be read,
                or an attachment that is not a path/URL/content-part dict.
        """
        if not attachments:
            return prompt

        from .attachments import build_attachment_parts, resolve_attachment_model_name

        model_name = resolve_attachment_model_name(self)

        # Build multimodal content list
        content = [{"type": "text", "text": prompt}]
        for attachment in attachments:
            content.extend(build_attachment_parts(attachment, model_name))

        return content

    def _apply_prompt_templates(self, prompt):
        """Format the current model input without changing the transcript."""
        prompt_template = self.prompt_template
        response_template = self.response_template or self._output_template
        if not prompt_template and not response_template:
            return prompt

        def render_input(text):
            if not prompt_template:
                return text
            if "{input}" in prompt_template:
                return prompt_template.replace("{input}", text)
            return f"{prompt_template}\n\n{text}"

        suffix = (
            f"\n\nIMPORTANT: Format your response according to this template:\n{response_template}"
            if response_template else ""
        )
        if isinstance(prompt, str):
            return render_input(prompt) + suffix
        if isinstance(prompt, list):
            text_parts = [
                index for index, part in enumerate(prompt)
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            if not text_parts:
                return [*prompt, {"type": "text", "text": render_input("") + suffix}]
            result = list(prompt)
            first, last = text_parts[0], text_parts[-1]
            result[first] = dict(result[first], text=render_input(result[first]["text"]))
            if suffix:
                result[last] = dict(result[last], text=result[last]["text"] + suffix)
            return result
        return prompt

    def _extract_llm_response_content(self, response, *, record_stop_reason=True) -> Optional[str]:
        """Return assistant message text, or a tool-call summary.

        A well-formed response that simply carries no content -- a content filter,
        a refusal, or ``finish_reason="length"`` with zero output tokens -- yields
        the empty string.  ``str(response)`` is reserved for responses this method
        could not parse at all, where the repr is a diagnostic rather than an
        answer; returning it for a merely empty message put the raw SDK object's
        repr in front of the user and into ``chat_history``.
        """
        if not response:
            return None
        try:
            if hasattr(response, "choices") and response.choices:
                choice = response.choices[0]
                msg = getattr(choice, "message", None)
                if msg is not None:
                    content = getattr(msg, "content", None)
                    if content:
                        return content
                    tool_calls = getattr(msg, "tool_calls", None) or []
                    if tool_calls:
                        names = [getattr(tc.function, "name", "?") for tc in tool_calls]
                        return f"[tool_calls: {', '.join(names)}]"
                    # Parsed cleanly; the model returned no content.  A refusal
                    # (safety) is carried in ``message.refusal`` independently of
                    # ``finish_reason`` -- surface it so an empty answer isn't silent.
                    finish_reason = getattr(choice, "finish_reason", None)
                    refusal = getattr(msg, "refusal", None)
                    if record_stop_reason and (refusal or finish_reason not in (None, "stop")):
                        logger.warning(
                            f"Agent {self.name}: model returned no content "
                            f"(finish_reason={finish_reason!r}, refused={bool(refusal)})"
                        )
                        # Record a distinct terminal reason so the empty answer is
                        # actionable end-to-end (RunOutcome / CLI exit / --output
                        # json) instead of a silent "completed" with empty text.
                        from .run_outcome import classify_finish_reason
                        stop_reason = classify_finish_reason(finish_reason, refusal)
                        if stop_reason is not None:
                            self._last_stop_reason = stop_reason
                    return ""
        except (AttributeError, IndexError, TypeError) as e:
            logger.warning(
                f"Failed to extract LLM response content (falling back to str): {e}"
            )
            # Fallback to str(response) is still fine, but now it's visible
        return str(response)

    def _get_compaction_policy(self):
        """
        Get the active compaction policy for this agent.
        
        Shared logic used by both sync and async context budget computation.
        """
        # Get execution config and policy
        _execution_cfg = getattr(self, 'execution', None)
        
        if _execution_cfg:
            compaction_setting = getattr(_execution_cfg, 'context_compaction', True)
            if compaction_setting is False:
                # Explicitly disabled 
                return None
            elif compaction_setting is True:
                # Use default policy
                return (_context_policy or _get_context_policy()).get_default_policy()
            else:
                # Custom policy provided
                return compaction_setting
        else:
            # No execution config - use safe default
            return (_context_policy or _get_context_policy()).get_default_policy()

    def _compute_context_budget_core(self, messages, tools=None, system_prompt=None):
        """
        Core context budget computation logic shared by sync and async versions.
        
        Returns:
            tuple: (policy, budget_result) or (None, None) if compaction disabled
        """
        # Get policy (None means disabled)
        policy = self._get_compaction_policy()
        if policy is None:
            return None, None
        
        # Get model name for context window lookup
        model_name = self.llm if isinstance(self.llm, str) else DEFAULT_MODEL
        
        # Compute budget using the policy
        budget_result = policy.compute_context_budget(
            messages=messages,
            model=model_name,
            tools=tools,
            system_prompt=system_prompt
        )
        
        # Log budget analysis if enabled
        if getattr(self, '_verbose_context', False):
            logger.info(
                f"[context-budget] {self.name}: {budget_result.current_tokens} tokens, "
                f"{budget_result.utilization:.1%} utilization, route: {budget_result.route.value}"
            )
        
        return policy, budget_result

    def _active_compaction_cancel_token(self):
        """Return the active turn's cancel token, falling back to interrupt_controller."""
        turn = _active_turn_cancel.get()
        if turn is not None and turn[0] is self and turn[1] is not None:
            return turn[1]
        return getattr(self, "interrupt_controller", None)

    def _reset_cached_compactors(self) -> None:
        """Cancel and clear per-agent cached compactors (e.g. on clear_history)."""
        for slot in ("_budget_compactor", "_explicit_compactor"):
            compactor = getattr(self, slot, None)
            if compactor is not None:
                cancel = getattr(compactor, "cancel_precompute", None)
                if cancel is not None:
                    cancel()
            self.__dict__.pop(slot, None)
            self.__dict__.pop(f"{slot}_key", None)

    def _proactive_compaction_config(self):
        """Return the opted-in proactive compaction setting, or None when disabled."""
        execution_cfg = getattr(self, "execution", None)
        setting = (
            getattr(execution_cfg, "proactive_compaction", False)
            if execution_cfg is not None
            else False
        )
        return setting if setting else None

    def _get_or_create_compactor(
        self,
        *,
        max_tokens: int,
        target_tokens: Optional[int] = None,
        preserve_recent: Optional[int] = None,
        strategy: Any = None,
        llm_summarize_fn: Any = None,
        slot: str = "_agent_compactor",
    ):
        """Create a compactor; reuse across turns only when proactive compaction is opted in."""
        from ..compaction import ContextCompactor
        from ..compaction.strategy import CompactionStrategy

        resolved_strategy = strategy if strategy is not None else CompactionStrategy.TRUNCATE
        ctor_kwargs: Dict[str, Any] = {"max_tokens": max_tokens}
        if target_tokens is not None:
            ctor_kwargs["target_tokens"] = target_tokens
        if preserve_recent is not None:
            ctor_kwargs["preserve_recent"] = preserve_recent
        if strategy is not None:
            ctor_kwargs["strategy"] = resolved_strategy
        if llm_summarize_fn is not None or slot == "_explicit_compactor":
            ctor_kwargs["llm_summarize_fn"] = llm_summarize_fn

        proactive_cfg = self._proactive_compaction_config()
        if proactive_cfg is None:
            # Default (opt-in off): drop any stale cached compactor and return a
            # fresh instance, preserving baseline behavior with zero shared state.
            old = self.__dict__.pop(slot, None)
            self.__dict__.pop(f"{slot}_key", None)
            if old is not None:
                cancel = getattr(old, "cancel_precompute", None)
                if cancel is not None:
                    cancel()
            return ContextCompactor(**ctor_kwargs)

        strategy_val = (
            resolved_strategy.value
            if isinstance(resolved_strategy, CompactionStrategy)
            else str(resolved_strategy)
        )
        proactive_key = (
            True
            if proactive_cfg is True
            else (
                getattr(proactive_cfg, "precompute_lead_pct", None),
                getattr(proactive_cfg, "prompt_cache_ttl_seconds", None),
                getattr(proactive_cfg, "cache_margin_seconds", None),
                getattr(proactive_cfg, "max_precompute_failures", None),
            )
        )
        key = (
            ContextCompactor,
            max_tokens,
            target_tokens,
            preserve_recent,
            strategy_val,
            llm_summarize_fn is not None,
            proactive_key,
        )
        cache_attr = f"{slot}_key"
        compactor = getattr(self, slot, None)
        if compactor is None or getattr(self, cache_attr, None) != key:
            if compactor is not None:
                cancel = getattr(compactor, "cancel_precompute", None)
                if cancel is not None:
                    cancel()
            compactor = ContextCompactor(**ctor_kwargs)
            cfg = getattr(compactor, "config", None)
            if cfg is not None:
                cfg.proactive_precompute = True
                if proactive_cfg is not True:
                    for attr in (
                        "precompute_lead_pct",
                        "prompt_cache_ttl_seconds",
                        "cache_margin_seconds",
                        "max_precompute_failures",
                    ):
                        if hasattr(proactive_cfg, attr):
                            setattr(cfg, attr, getattr(proactive_cfg, attr))
                # Never carry iterative summary state across turns on a cached
                # compactor: callers like BotSessionManager swap or replace
                # chat_history directly between users/sessions.
                cfg.enable_iterative_summary = False
            if hasattr(compactor, "_previous_summary"):
                compactor._previous_summary = None
            if hasattr(compactor, "_previous_summary_global_idx"):
                compactor._previous_summary_global_idx = 0
            setattr(self, slot, compactor)
            setattr(self, cache_attr, key)
        elif llm_summarize_fn is not None:
            compactor.llm_summarize_fn = llm_summarize_fn
        return compactor

    def _maybe_precompute_for_budget(self, messages, budget_result, policy) -> None:
        """Schedule off-critical-path summary precomputation when opted in and approaching trigger_at."""
        if self._proactive_compaction_config() is None:
            return
        from ..compaction.strategy import CompactionStrategy as LegacyStrategy

        strategy = LegacyStrategy.from_policy_value(policy.strategy.value)
        if strategy not in (LegacyStrategy.SUMMARIZE, LegacyStrategy.LLM_SUMMARIZE):
            return
        effective_trigger = budget_result.details.get("effective_trigger", policy.trigger_at)
        _execution_cfg = getattr(self, 'execution', None)
        max_tokens = getattr(_execution_cfg, 'max_context_tokens', None) if _execution_cfg else None
        if max_tokens is None:
            max_tokens = int(budget_result.available_tokens * 0.9)
        compactor = self._get_or_create_compactor(
            max_tokens=max_tokens,
            target_tokens=int(max_tokens * policy.target_utilization),
            preserve_recent=policy.preserve_last_n_turns,
            strategy=strategy,
            slot="_budget_compactor",
        )
        cfg = getattr(compactor, "config", None)
        if cfg is None or not getattr(cfg, "proactive_precompute", False):
            return
        lead_trigger = effective_trigger * (1.0 - cfg.precompute_lead_pct)
        if budget_result.utilization >= lead_trigger and hasattr(compactor, "precompute"):
            compactor.precompute(
                messages,
                cancel_token=self._active_compaction_cancel_token(),
                force=True,
            )

    def _compute_context_budget_and_route(self, messages, tools=None, system_prompt=None):
        """
        Compute context budget and determine proactive route BEFORE LLM call.
        
        Replaces the old opt-in reactive approach with proactive budget checking.
        
        Returns:
            tuple: (route, compacted_messages) where route is from CompactionRoute enum
        """
        # Use shared core logic
        policy, budget_result = self._compute_context_budget_core(messages, tools, system_prompt)
        _route_enum = _CompactionRoute or _get_compaction_route()
        
        # If compaction disabled, return unchanged
        if policy is None:
            return _route_enum.FITS, messages
        
        # Handle the routing decision
        if budget_result.route == _route_enum.FITS:
            if budget_result.utilization >= 0.5:
                self._maybe_precompute_for_budget(messages, budget_result, policy)
            return _route_enum.FITS, messages

        from ..compaction.strategy import CompactionStrategy as LegacyStrategy
        
        # Need some form of compaction - get max tokens for compactor
        _execution_cfg = getattr(self, 'execution', None)
        max_tokens = getattr(_execution_cfg, 'max_context_tokens', None) if _execution_cfg else None
        if max_tokens is None:
            # Use 90% of available tokens as max to leave room for output
            max_tokens = int(budget_result.available_tokens * 0.9)
        
        # Reuse compactor with policy-driven settings so precomputed summaries swap in
        compactor = self._get_or_create_compactor(
            max_tokens=max_tokens,
            target_tokens=int(max_tokens * policy.target_utilization),
            preserve_recent=policy.preserve_last_n_turns,
            strategy=LegacyStrategy.from_policy_value(policy.strategy.value),
            slot="_budget_compactor",
        )
        
        # Apply compaction based on route
        if budget_result.route == _route_enum.COMPACT_NEEDED:
            return self._apply_compaction(messages, compactor, policy)
        elif budget_result.route == _route_enum.TRUNCATE_TOOLS:
            return self._apply_tool_truncation(messages, compactor, policy)
        elif budget_result.route == _route_enum.COMPACT_THEN_TRUNCATE:
            # First try compaction
            route, compacted_messages = self._apply_compaction(messages, compactor, policy)
            # If still over budget, also truncate tools
            if compactor.needs_compaction(compacted_messages):
                return self._apply_tool_truncation(compacted_messages, compactor, policy)
            return route, compacted_messages
        
        return _route_enum.FITS, messages

    def _compaction_hook_payload(self, messages):
        """Window snapshot for BEFORE_COMPACTION. Never raises."""
        from ..context.budgeter import compaction_context_payload
        from ..context.tokens import estimate_messages_tokens

        msgs = list(messages or [])
        try:
            tokens = estimate_messages_tokens(msgs)
        except Exception:
            logger.debug("compaction payload token estimate failed", exc_info=True)
            tokens = 0
        llm = getattr(self, "llm", None)
        if isinstance(llm, str):
            model = llm
        else:
            model = getattr(llm, "model", None) if llm is not None else None
        from ..hooks.types import HookInput
        return HookInput(
            session_id=str(getattr(self, "_session_id", None) or ""),
            cwd=os.getcwd(),
            event_name="before_compaction",
            timestamp=str(time.time()),
            agent_name=getattr(self, "name", None),
            extra=compaction_context_payload(tokens, model, len(msgs)),
        )

    def _after_compaction_hook_payload(self, result):
        """Expose compaction results through the common hook input contract."""
        from ..compaction.result import CompactionHookInput
        return CompactionHookInput(
            result,
            session_id=str(getattr(self, "_session_id", None) or ""),
            cwd=os.getcwd(),
            timestamp=str(time.time()),
            agent_name=getattr(self, "name", None),
        )

    def _apply_compaction(self, messages, compactor, policy):
        """Apply standard context compaction."""
        from ..compaction.strategy import CompactionStrategy as LegacyStrategy
        from ..hooks import HookEvent as _HookEvent
        import logging
        
        # Map policy strategy to compactor strategy (single source of truth)
        compactor.strategy = LegacyStrategy.from_policy_value(policy.strategy.value)
        
        # Execute hooks
        try:
            self._hook_runner.execute_sync(
                _HookEvent.BEFORE_COMPACTION, self._compaction_hook_payload(messages)
            )
        except Exception as e:
            logger.warning(f"BEFORE_COMPACTION hook failed: {e}")
            if getattr(self, '_strict_hooks', False):
                raise

        self._run_pre_compaction_memory_flush(messages, compactor)
        
        # Perform compaction (protected: interrupt busy-mode queues instead)
        captured = getattr(self, "_compaction_view", None)
        with protect_turn(getattr(self, 'interrupt_controller', None)):
            compacted_msgs, result = compactor.compact(messages)
        
        logger.info(
            f"[proactive-compaction] {self.name}: {result.original_tokens}→{result.compacted_tokens} tokens "
            f"({result.messages_removed} messages removed, strategy: {policy.strategy.value})"
        )

        # Issue #2741: Persist the compaction summary back into the bound
        # session so `--continue`/resume reconstructs the compacted context
        # instead of replaying the raw transcript. Guarded so it only fires
        # when a session store + session_id are bound and a summary exists.
        self._persist_compaction_checkpoint(result, messages, compacted_msgs, captured, compactor)
        
        try:
            self._hook_runner.execute_sync(_HookEvent.AFTER_COMPACTION, self._after_compaction_hook_payload(result))
        except Exception as e:
            logger.warning(f"AFTER_COMPACTION hook failed: {e}")
            if getattr(self, '_strict_hooks', False):
                raise
        
        from ..context.policy import CompactionRoute
        return CompactionRoute.COMPACT_NEEDED, compacted_msgs

    def _persist_compaction_checkpoint(self, result, messages=None, compacted=None, captured=None, compactor=None) -> None:
        """Persist a compaction summary into the bound session (Issue #2741).

        No-op unless a JSON session store and session_id are bound and the
        compaction produced a non-empty summary. Keeps resume cheap without
        bloating the agent flow or requiring new params.
        """
        import logging
        store = getattr(self, "_session_store", None)
        # Issue #2741: write to the same key the resume read path uses
        # (_history_session_id), falling back to _session_id. These are usually
        # identical, but can diverge when both session_id= and
        # MemoryConfig(session_id=...) are supplied with different values.
        session_id = getattr(self, "_history_session_id", None) or getattr(
            self, "_session_id", None
        )
        is_ephemeral = getattr(self, "_is_ephemeral", None)
        if store is None or session_id is None or (is_ephemeral and is_ephemeral()):
            return
        summary = getattr(result, "summary", "") or ""
        if not summary.strip():
            return
        if not hasattr(store, "append_compaction_checkpoint"):
            return
        try:
            from ..session.store import CompactionCheckpoint, DefaultSessionStore

            append = store.append_compaction_checkpoint
            usage = dict(
                tokens_before=getattr(result, "original_tokens", 0) or 0,
                tokens_after=getattr(result, "compacted_tokens", 0) or 0,
            )
            if (messages is not None and isinstance(store, DefaultSessionStore)
                    and getattr(append, "__func__", None) is DefaultSessionStore.append_compaction_checkpoint):
                if captured is None or captured[0] != session_id:
                    return
                summary_index = next(
                    (i for i in range(len(compacted) - 1, -1, -1)
                     if compacted[i].get("role") == "system" and compacted[i].get("content") == summary),
                    None,
                )
                # A retained recap can be reported as the summary after truncation.
                if summary_index is None or any(compacted[summary_index] is msg for msg in messages):
                    return
                # Both summarizing strategies retain a suffix, extending it if
                # necessary to keep a tool call with its results. System prompts
                # and the summary itself are outside that boundary.
                turns = [i for i, msg in enumerate(messages) if msg.get("role") != "system"]
                kept = sum(msg.get("role") != "system" for msg in compacted)
                if kept >= len(turns):
                    return
                summarized = messages[:turns[-kept]] if kept else messages
                checkpoint = CompactionCheckpoint(summary=summary, **usage)
                _, view, expected = captured

                def summary_fits(combined, prior):
                    # The token count already includes the recent turns and each
                    # summary separately. Adjust for replacing them with one.
                    tokens = (result.compacted_tokens + compactor.estimate_tokens(combined)
                              - compactor.estimate_tokens(summary) - compactor.estimate_tokens(prior))
                    return tokens <= compactor.max_tokens

                if store._write_compaction_checkpoint(
                    session_id, checkpoint, summarized, view, expected,
                    summary_fits=summary_fits if compactor is not None else None,
                ):
                    if self._compaction_view is captured:
                        self._compaction_view = (session_id, view, checkpoint)
                    if checkpoint.summary != summary:
                        # Reuse the same recap if this path replaces its in-memory history.
                        compacted[summary_index] = checkpoint.as_message()
                        for older in (expected, view.checkpoint):
                            if older and older.as_message() in compacted:
                                compacted.remove(older.as_message())
                                break
            else:
                append(session_id, summary, **usage)
        except Exception as e:
            logger.debug(f"Failed to persist compaction checkpoint: {e}")

    def _run_pre_compaction_memory_flush(self, messages, compactor):
        """Offer the messages that may be dropped to the memory, then run the default-off flush."""
        try:
            execution = getattr(self, "execution", None)
            setting = getattr(execution, "pre_compaction_memory_flush", False)
            older_slice = compactor.preview_older_slice(messages)
            from ..compaction.memory_flush import run_pre_compaction_flush_sync, tell_memory_sync

            tell_memory_sync(self, older_slice)
            return run_pre_compaction_flush_sync(self, older_slice, setting)
        except Exception as exc:
            logger.warning(
                "Pre-compaction memory flush failed; continuing compaction: %s",
                exc,
            )
            return None

    async def _arun_pre_compaction_memory_flush(self, messages, compactor):
        """Async version of ``_run_pre_compaction_memory_flush``."""
        try:
            execution = getattr(self, "execution", None)
            setting = getattr(execution, "pre_compaction_memory_flush", False)
            older_slice = compactor.preview_older_slice(messages)
            from ..compaction.memory_flush import run_pre_compaction_flush, tell_memory

            await tell_memory(self, older_slice)
            return await run_pre_compaction_flush(self, older_slice, setting)
        except Exception as exc:
            logger.warning(
                "Async pre-compaction memory flush failed; continuing compaction: %s",
                exc,
            )
            return None

    def _apply_tool_truncation(self, messages, compactor, policy, log_tag="tool-truncation"):
        """Apply targeted tool output truncation."""
        from ..context.policy import CompactionRoute
        import logging
        
        # Create a copy to avoid modifying original
        truncated_msgs = []
        
        for msg in messages:
            if msg.get("role") == "tool" or msg.get("tool_call_id"):
                content = msg.get("content", "")
                if isinstance(content, str) and len(content) > 1000:
                    # Truncate large tool outputs
                    truncated_msg = msg.copy()
                    head = content[:300]
                    tail = content[-200:] if len(content) > 500 else ""
                    truncated_msg["content"] = f"{head}\n...[truncated {len(content):,} chars for context budget]...\n{tail}"
                    truncated_msgs.append(truncated_msg)
                    continue
            
            truncated_msgs.append(msg)
        
        original_tokens = compactor.count_total_tokens(messages)
        new_tokens = compactor.count_total_tokens(truncated_msgs)
        
        logger.info(
            f"[{log_tag}] {self.name}: {original_tokens}→{new_tokens} tokens "
            f"(truncated large tool outputs)"
        )
        
        return CompactionRoute.TRUNCATE_TOOLS, truncated_msgs

    async def _compute_context_budget_and_route_async(self, messages, tools=None, system_prompt=None):
        """Async version of _compute_context_budget_and_route."""
        # Use shared core logic (synchronous part)
        policy, budget_result = self._compute_context_budget_core(messages, tools, system_prompt)
        _route_enum = _CompactionRoute or _get_compaction_route()
        
        # If compaction disabled, return unchanged
        if policy is None:
            return _route_enum.FITS, messages
        
        # Handle the routing decision
        if budget_result.route == _route_enum.FITS:
            if budget_result.utilization >= 0.5:
                self._maybe_precompute_for_budget(messages, budget_result, policy)
            return _route_enum.FITS, messages

        from ..compaction.strategy import CompactionStrategy as LegacyStrategy
        
        # Need some form of compaction - get max tokens for compactor
        _execution_cfg = getattr(self, 'execution', None)
        max_tokens = getattr(_execution_cfg, 'max_context_tokens', None) if _execution_cfg else None
        if max_tokens is None:
            # Use 90% of available tokens as max to leave room for output
            max_tokens = int(budget_result.available_tokens * 0.9)
        
        # Reuse compactor with policy-driven settings so precomputed summaries swap in
        compactor = self._get_or_create_compactor(
            max_tokens=max_tokens,
            target_tokens=int(max_tokens * policy.target_utilization),
            preserve_recent=policy.preserve_last_n_turns,
            strategy=LegacyStrategy.from_policy_value(policy.strategy.value),
            slot="_budget_compactor",
        )
        
        # Apply compaction based on route
        if budget_result.route == _route_enum.COMPACT_NEEDED:
            return await self._apply_compaction_async(messages, compactor, policy)
        elif budget_result.route == _route_enum.TRUNCATE_TOOLS:
            return await self._apply_tool_truncation_async(messages, compactor, policy)
        elif budget_result.route == _route_enum.COMPACT_THEN_TRUNCATE:
            # First try compaction
            route, compacted_messages = await self._apply_compaction_async(messages, compactor, policy)
            # If still over budget, also truncate tools
            if compactor.needs_compaction(compacted_messages):
                return await self._apply_tool_truncation_async(compacted_messages, compactor, policy)
            return route, compacted_messages
        
        return _route_enum.FITS, messages

    async def _apply_compaction_async(self, messages, compactor, policy):
        """Async version of _apply_compaction."""
        import asyncio
        from ..compaction.strategy import CompactionStrategy as LegacyStrategy
        from ..hooks import HookEvent as _HookEvent
        import logging
        
        # Map policy strategy to compactor strategy (single source of truth)
        compactor.strategy = LegacyStrategy.from_policy_value(policy.strategy.value)
        
        # Execute hooks
        try:
            await self._hook_runner.execute(
                _HookEvent.BEFORE_COMPACTION, self._compaction_hook_payload(messages)
            )
        except Exception as e:
            logger.warning(f"BEFORE_COMPACTION hook failed: {e}")
            if getattr(self, '_strict_hooks', False):
                raise

        await self._arun_pre_compaction_memory_flush(messages, compactor)
        
        # Perform compaction (protected: interrupt busy-mode queues instead)
        captured = getattr(self, "_compaction_view", None)
        with protect_turn(getattr(self, 'interrupt_controller', None)):
            compacted_msgs, result = compactor.compact(messages)
        
        logger.info(
            f"[proactive-compaction-async] {self.name}: {result.original_tokens}→{result.compacted_tokens} tokens "
            f"({result.messages_removed} messages removed, strategy: {policy.strategy.value})"
        )

        # Issue #2741/#3062: persist the summary so async resume is cheap too,
        # matching the sync proactive-compaction path above. No-op unless a
        # session store + session_id are bound and a summary was produced.
        # append_compaction_checkpoint() does a locked read/modify/write to
        # disk, so offload it to a worker thread to avoid stalling the event
        # loop (streaming, tool calls, other agents) during the file I/O.
        try:
            await asyncio.to_thread(
                self._persist_compaction_checkpoint, result, messages, compacted_msgs, captured, compactor,
            )
        except Exception as e:
            logger.debug(f"Failed to persist compaction checkpoint (async): {e}")

        try:
            await self._hook_runner.execute(_HookEvent.AFTER_COMPACTION, self._after_compaction_hook_payload(result))
        except Exception as e:
            logger.warning(f"AFTER_COMPACTION hook failed: {e}")
            if getattr(self, '_strict_hooks', False):
                raise
        
        from ..context.policy import CompactionRoute
        return CompactionRoute.COMPACT_NEEDED, compacted_msgs

    async def _apply_tool_truncation_async(self, messages, compactor, policy):
        """Async wrapper around _apply_tool_truncation (no awaitable work involved)."""
        return self._apply_tool_truncation(messages, compactor, policy, log_tag="tool-truncation-async")

    def _get_next_fallback_model(self, fallback_index):
        """Get the next fallback model from the chain, if available.
        
        Args:
            fallback_index: Current index in the fallback chain (0-based)
            
        Returns:
            str or None: Next model name if available, None otherwise
        """
        if not hasattr(self, 'fallback_models') or not self.fallback_models:
            return None
        if fallback_index >= len(self.fallback_models):
            return None
        return self.fallback_models[fallback_index]

    def _resolve_switched_llm_params(self, target_model, params=None):
        """Build init params for switching or falling back to ``target_model``.

        Non-credential options (metrics, max_iter, retries, ...) are preserved.
        Connection settings (``base_url``, ``api_key``, ``auth``) are inherited
        only when ``target_model`` shares the primary model's provider prefix,
        preventing cross-provider credential leakage.
        """
        resolved = dict(params or getattr(self, '_llm_init_params', None) or {})
        primary = str(resolved.get('model') or getattr(self, 'llm', '') or '')
        target = str(target_model or '')
        # Bare names (no "provider/" prefix) share the configured server.
        prefix = lambda name: name.split('/', 1)[0] if '/' in name else ''
        if prefix(primary) != prefix(target):
            for key in ('base_url', 'api_key', 'auth'):
                resolved.pop(key, None)
        elif not prefix(target):
            if 'base_url' not in resolved and getattr(self, '_openai_base_url', None) is not None:
                resolved['base_url'] = self._openai_base_url
            if 'api_key' not in resolved and getattr(self, '_openai_api_key', None) is not None:
                resolved['api_key'] = self._openai_api_key
        resolved['model'] = target_model
        return resolved

    def _build_fallback_dispatcher(self, model):
        """Build a throwaway dispatcher bound to a fallback ``model``.

        The async fallback path passes the result to
        ``_execute_unified_achat_completion(..., _dispatcher=...)`` for a single
        retry so it NEVER mutates the shared ``self.llm`` /
        ``self._unified_dispatcher``. Concurrent async turns on the same Agent
        therefore keep dispatching on the original model with correct cost /
        observability attribution — closing the ordinary-turn fallback race.
        Returns ``None`` for custom-LLM agents (the custom client owns its own
        model), which keeps that path on the shared dispatcher as before.
        """
        from ..llm import create_llm_dispatcher
        if self._using_custom_llm and hasattr(self, 'llm_instance'):
            return None
        if isinstance(model, str) and "/" in model:
            from ..llm.provider_registry import resolve_adapted_llm_provider
            adapted = resolve_adapted_llm_provider(
                model, self._resolve_switched_llm_params(model)
            )
            if adapted is not None:
                return create_llm_dispatcher(llm_instance=adapted, model=model)
        if not hasattr(self, '_openai_client') or self._openai_client is None:
            from ..llm import get_openai_client
            self._openai_client = get_openai_client(api_key=getattr(self, 'api_key', None))
        return create_llm_dispatcher(openai_client=self._openai_client, model=model)

    def _fallback_llm_for(self, model, params=None):
        """Build a throwaway LLM bound to fallback ``model`` for the custom-LLM path.

        Never assigned to ``self.llm_instance``, so concurrent turns keep the
        primary model. A fallback entry that is already a model object is used
        as-is. Option params (metrics, max_iter, retries, ...) are inherited;
        connection settings (base_url, api_key, auth) only when the fallback
        targets the same provider prefix as the primary.
        """
        if not isinstance(model, str):
            return model
        params = self._resolve_switched_llm_params(model, params)
        if '/' in model:
            from ..llm.provider_registry import resolve_adapted_llm_provider
            adapted = resolve_adapted_llm_provider(model, params)
            if adapted is not None:
                return adapted
        from ..llm.llm import LLM
        return LLM(**params)

    def _classify_custom_llm_fallback(self, error, failed_model, fallback_index):
        """Return ``(next_model, category)`` if ``error`` warrants a model fallback."""
        next_model, category = self._next_model_for(error, failed_model, fallback_index)
        if next_model is not None:
            logger.info(f"[{self.name}] {failed_model} unavailable — falling back to {next_model}")
        return next_model, category

    def _next_model_for(self, error, failed_model, fallback_index):
        """``(next_model, category)`` for ``error``, or ``(None, None)``. Asks only, switches nothing."""
        next_model = self._get_next_fallback_model(fallback_index)
        if next_model is None:
            return None, None
        from ..llm.error_classifier import classify_llm_error
        model_name = str(failed_model)
        provider = model_name.split('/', 1)[0] if '/' in model_name else "openai"
        classification = classify_llm_error(error, provider=provider, model=model_name)
        if not classification.should_fallback_model:
            return None, None
        return next_model, classification.error_category

    def _next_model_binding(self, llm, model, fallback_index, can_restart):
        """Let ``llm`` skip its long retry waits while another model can take the request over.

        ``can_restart()`` is false once a tool has run or text was shown. From then on
        the Agent does not switch models, and the ordinary retries are all there is.
        """
        from ..llm.llm import _bind_next_model
        return _bind_next_model(
            llm, lambda error: can_restart() and self._next_model_for(error, model, fallback_index)[0] is not None)

    @staticmethod
    def _track_tool_runs(llm_kwargs):
        """Return ``(llm_kwargs, ran)``; ``ran`` becomes non-empty once a tool executes.

        A fallback replays the whole turn from the original messages, so it is
        only safe while no tool has run (otherwise side effects would repeat).
        """
        import functools
        import inspect
        ran = []
        fn = llm_kwargs.get('execute_tool_fn')
        if fn is None:
            return llm_kwargs, ran
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def tracked(*args, **kwargs):
                ran.append(True)
                return await fn(*args, **kwargs)
        else:
            @functools.wraps(fn)
            def tracked(*args, **kwargs):
                ran.append(True)
                return fn(*args, **kwargs)
        return {**llm_kwargs, 'execute_tool_fn': tracked}, ran

    def _history_with_images(self, history):
        """``history`` for a request, with the images that were sent in earlier turns."""
        if not isinstance(history, list):
            history = list(history)
        if all(type(message) is dict for message in history):
            return history
        from .attachments import resolve_attachment_model_name, with_history_images
        return with_history_images(history, resolve_attachment_model_name(self))

    def _history_before_turn(self, history, content):
        """``history`` without the copy of this turn's user message stored before the call.

        ``LLM._build_messages`` appends ``prompt`` after ``chat_history``, so
        forwarding the stored copy as well sends the prompt twice. Only a
        trailing match is dropped: messages a durable replay restored after
        the turn keep their order.
        """
        if history:
            last = history[-1]
            if isinstance(last, dict) and last.get("role") == "user" and last.get("content") == content:
                history = history[:-1]
        return self._history_with_images(history or [])

    def _custom_llm_hook_messages(self, llm_kwargs):
        """The custom-LLM request as the message list BEFORE_LLM / AFTER_LLM hooks see."""
        messages = []
        if llm_kwargs.get('system_prompt'):
            messages.append({"role": "system", "content": llm_kwargs['system_prompt']})
        messages.extend(llm_kwargs.get('chat_history') or [])
        messages.append({"role": "user", "content": llm_kwargs.get('prompt')})
        return messages

    def _budget_custom_llm_request(self, llm_kwargs):
        """Fit the custom-LLM request, prompt included, into the context window (``context=``).

        The model object appends ``prompt`` to ``chat_history``, so the possibly
        shortened prompt is split off again. Nothing happens with ``context=False``.
        """
        if not self.context_manager:
            return
        system_prompt = llm_kwargs.get('system_prompt')
        request = self._custom_llm_hook_messages(llm_kwargs)
        history, _ = self._apply_context_management(
            request[1:] if system_prompt else request, system_prompt, llm_kwargs.get('tools'),
        )
        if history and history[-1].get("role") == "user":
            llm_kwargs['prompt'] = history[-1]["content"]
            history = history[:-1]
        llm_kwargs['chat_history'] = history

    def _custom_llm_before_input(self, llm_kwargs):
        """BEFORE_LLM input for the custom-LLM path, or ``None`` when no hook is registered."""
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.BEFORE_LLM):
            return None
        from ..hooks import BeforeLLMInput
        return BeforeLLMInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=_he.BEFORE_LLM,
            timestamp=str(time.time()),
            agent_name=self.name,
            messages=self._custom_llm_hook_messages(llm_kwargs),
            model=self.llm if isinstance(self.llm, str) else str(self.llm),
            temperature=llm_kwargs.get('temperature'),
        )

    def _adopt_custom_llm_before(self, llm_kwargs, before, results):
        """Apply BEFORE_LLM ``results`` like ``_chat_completion``: return ``(llm_kwargs, block_message)``."""
        if self._hook_runner.is_blocked(results):
            reason = next(
                (getattr(r.output, "reason", None) for r in results
                 if r.output and getattr(r.output, "is_denied", lambda: False)()),
                None,
            ) or "Blocked by hook"
            logger.warning(f"Agent {self.name} LLM request blocked by BEFORE_LLM hook: {reason}")
            return llm_kwargs, f"[LLM request blocked by hook: {reason}]"
        messages = list(before.messages or [])
        if messages and messages != self._custom_llm_hook_messages(llm_kwargs):
            # A hook rewrote the messages (e.g. PII redactor): map them back.
            system = None
            if isinstance(messages[0], dict) and messages[0].get("role") == "system":
                system = messages.pop(0).get("content")
            last = messages.pop() if messages else {}
            if not isinstance(last, dict) or last.get("role") != "user":
                # ``LLM.get_response`` always sends the prompt as a user turn; fail closed
                # rather than silently re-role a rewritten assistant/tool message.
                logger.warning(f"Agent {self.name} BEFORE_LLM rewrite must end with a user message")
                return llm_kwargs, "[LLM request blocked by hook: rewritten messages must end with a user message]"
            llm_kwargs = {**llm_kwargs, 'system_prompt': system, 'chat_history': messages,
                          'prompt': last.get("content")}
        return llm_kwargs, None

    def _custom_llm_after_input(self, llm_kwargs, response, tally, start_time):
        """AFTER_LLM input for the custom-LLM path, or ``None`` when no hook is registered."""
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.AFTER_LLM):
            return None
        from ..hooks import AfterLLMInput
        return AfterLLMInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=_he.AFTER_LLM,
            timestamp=str(time.time()),
            agent_name=self.name,
            messages=self._custom_llm_hook_messages(llm_kwargs),
            response=str(response),
            model=self.llm if isinstance(self.llm, str) else str(self.llm),
            tokens_used=sum(tally),
            latency_ms=(time.time() - start_time) * 1000,
        )

    def _custom_llm_get_response(self, llm_kwargs):
        """Call the custom LLM, firing BEFORE_LLM / AFTER_LLM like ``_chat_completion``."""
        _he = _HookEvent or _get_hook_event()
        before = self._custom_llm_before_input(llm_kwargs)
        if before is not None:
            results = self._hook_runner.execute_sync(_he.BEFORE_LLM, before)
            llm_kwargs, blocked = self._adopt_custom_llm_before(llm_kwargs, before, results)
            if blocked:
                return blocked
        start_time, tally = time.time(), []
        response = self._custom_llm_dispatch(llm_kwargs, tally)
        after = self._custom_llm_after_input(llm_kwargs, response, tally, start_time)
        if after is not None:
            with _capture_tool_turns(enabled=False):
                self._hook_runner.execute_sync(_he.AFTER_LLM, after)
        return response

    async def _custom_llm_get_response_async(self, llm_kwargs):
        """Async twin of :meth:`_custom_llm_get_response`."""
        _he = _HookEvent or _get_hook_event()
        before = self._custom_llm_before_input(llm_kwargs)
        if before is not None:
            results = await self._hook_runner.execute(_he.BEFORE_LLM, before)
            llm_kwargs, blocked = self._adopt_custom_llm_before(llm_kwargs, before, results)
            if blocked:
                return blocked
        start_time, tally = time.time(), []
        response = await self._custom_llm_dispatch_async(llm_kwargs, tally)
        after = self._custom_llm_after_input(llm_kwargs, response, tally, start_time)
        if after is not None:
            with _capture_tool_turns(enabled=False):
                await self._hook_runner.execute(_he.AFTER_LLM, after)
        return response

    def _custom_llm_get_response_with_recovery(self, llm_kwargs):
        """Custom-LLM entry point with the bounded final recovery tier.

        ``_custom_llm_dispatch`` already walks ``fallback_models``.  Once that
        chain raises, this wrapper can park and re-enter the same custom-LLM
        call a bounded number of times for a transient transport failure.  With
        recovery off it is a direct passthrough.
        """
        state = self._new_recovery_state()
        if state is None:
            return self._custom_llm_get_response(llm_kwargs)
        call_kwargs = dict(llm_kwargs)
        call_kwargs["stream_callback"] = self._track_recovery_stream(
            call_kwargs.get("stream_callback"), state
        )
        # LLM.get_response only invokes the callback when emit_events is on;
        # otherwise a visible LiteLLM stream would leave answer_streamed false.
        call_kwargs["emit_events"] = True
        try:
            return self._custom_llm_get_response(dict(call_kwargs))
        except Exception as error:
            recovered = self._bounded_transient_recovery(
                error,
                state,
                retry_call=lambda: self._custom_llm_get_response(dict(call_kwargs)),
                fallback_index=len(getattr(self, "fallback_models", None) or ()),
                cancel_token=call_kwargs.get("cancel_token"),
            )
            if recovered is not _RECOVERY_NOT_APPLIED:
                return recovered
            raise

    async def _custom_llm_get_response_with_recovery_async(self, llm_kwargs):
        """Async twin of :meth:`_custom_llm_get_response_with_recovery`."""
        state = self._new_recovery_state()
        if state is None:
            return await self._custom_llm_get_response_async(llm_kwargs)
        call_kwargs = dict(llm_kwargs)
        call_kwargs["stream_callback"] = self._track_recovery_stream(
            call_kwargs.get("stream_callback"), state
        )
        call_kwargs["emit_events"] = True
        try:
            return await self._custom_llm_get_response_async(dict(call_kwargs))
        except Exception as error:
            recovered = await self._abounded_transient_recovery(
                error,
                state,
                retry_call=lambda: self._custom_llm_get_response_async(dict(call_kwargs)),
                fallback_index=len(getattr(self, "fallback_models", None) or ()),
                cancel_token=call_kwargs.get("cancel_token"),
            )
            if recovered is not _RECOVERY_NOT_APPLIED:
                return recovered
            raise

    def _custom_llm_reflection(self, llm_kwargs, answer):
        """Yield the requests of the reflection rounds and return the final answer.

        A generator, so chat() and achat() share the rounds: it is sent the reply
        to each request, or None when it brought no complete answer, and then keeps
        the answer it has. ``internal`` marks a request whose reply the engine reads.
        """
        if not self.self_reflect or llm_kwargs.get("output_json") or llm_kwargs.get("output_pydantic"):
            return answer
        if not self._custom_llm_reply_complete(answer):
            return answer
        from ..main import ReflectionOutput

        history = list(llm_kwargs.get("chat_history") or [])
        asked = llm_kwargs["prompt"]
        reflecting = {**llm_kwargs, "tools": None, "execute_tool_fn": None, "stream": False,
                      "verbose": False, "internal": True}
        for key in ("tool_choice", "steering_drain", "stream_callback"):
            reflecting.pop(key, None)
        for count in range(self.max_reflect):
            history += [{"role": "user", "content": asked}, {"role": "assistant", "content": answer}]
            asked = f"""Reflect on your previous response.
{self.reflect_prompt or "Identify any flaws, improvements, or actions."}
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'."""
            verdict = yield {**reflecting, "prompt": asked, "chat_history": list(history)}
            try:
                output = ReflectionOutput(**json.loads(self.clean_json_output(verdict or "")))
            except (TypeError, ValueError):
                logger.warning("Agent %s: got no usable reflection; keeping the answer.", self.name)
                return answer
            if self.verbose:
                _get_display_functions()['display_self_reflection'](f"Agent {self.name} self reflection: reflection='{output.reflection}' satisfactory='{output.satisfactory}'", console=self.console)
            if count >= self.max_reflect - 1 or (output.satisfactory == "yes" and count >= self.min_reflect - 1):
                return answer
            history += [{"role": "user", "content": asked}, {"role": "assistant", "content": verdict}]
            asked = "Now regenerate your response using the reflection you made"
            improved = yield {**llm_kwargs, "prompt": asked, "chat_history": list(history)}
            if not improved:
                return answer
            answer = improved
        return answer

    def _custom_llm_reply_complete(self, reply):
        """Whether ``reply`` is a finished answer, not a refusal, a cut or a hook's block notice."""
        return (isinstance(reply, str) and bool(reply.strip())
                and not reply.startswith("[LLM request blocked by hook")
                and getattr(self.llm_instance, "_last_stop_reason", "completed") == "completed")

    def _custom_llm_reflect_reply(self, reply):
        """``reply`` to a reflection request, or None if it is not complete.

        The turn keeps the stop reason of the answer it already has.
        """
        if self._custom_llm_reply_complete(reply):
            return reply
        if hasattr(self.llm_instance, "_last_stop_reason"):
            self.llm_instance._last_stop_reason = self._last_stop_reason = "completed"
        return None

    def _custom_llm_reflect(self, llm_kwargs, answer):
        """Reflect on ``answer`` and return the improved one."""
        rounds, reply = self._custom_llm_reflection(llm_kwargs, answer), None
        while True:
            try:
                request = rounds.send(reply)
            except StopIteration as done:
                return done.value
            try:
                reply = self._custom_llm_reflect_reply(self._custom_llm_get_response_with_recovery(request))
            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                raise
            except Exception as error:
                logger.warning("Agent %s: a reflection request failed: %s", self.name, error)
                reply = self._custom_llm_reflect_reply(None)

    async def _custom_llm_reflect_async(self, llm_kwargs, answer):
        """Async twin of :meth:`_custom_llm_reflect`."""
        rounds, reply = self._custom_llm_reflection(llm_kwargs, answer), None
        while True:
            try:
                request = rounds.send(reply)
            except StopIteration as done:
                return done.value
            try:
                reply = self._custom_llm_reflect_reply(
                    await self._custom_llm_get_response_with_recovery_async(request))
            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                raise
            except Exception as error:
                logger.warning("Agent %s: a reflection request failed: %s", self.name, error)
                reply = self._custom_llm_reflect_reply(None)

    def _custom_llm_dispatch(self, llm_kwargs, tally=None):
        """Call ``llm_instance.get_response`` walking ``fallback_models`` on outage."""
        from ..llm._model_middleware import adopt
        from ..llm.llm import _bind_agent_request_limiter

        llm, index, current = self.llm_instance, 0, self.llm
        _em = _existing_stream_emitter(self)
        stream_cb = _em.emit if _em is not None else None
        llm_kwargs, tools_ran = self._track_tool_runs(llm_kwargs)
        internal = llm_kwargs.pop("internal", False)
        if internal and self._reflection_config and self._reflection_config.llm:
            current = self._reflection_config.llm
            llm = self._fallback_llm_for(current)
        limiter = self._rate_limiter
        cancel_token = llm_kwargs.get("cancel_token")
        while True:
            try:
                _raise_failed_stream_request(self)
                request_limiter = (
                    limiter if limiter is not None and _uses_builtin_llm_request_limits(llm, asynchronous=False) else None
                )
                with self._next_model_binding(llm, current, index, lambda: not tools_ran), \
                        self._llm_usage_sink(llm, tally, suppress_display=True), _bind_agent_request_limiter(llm, request_limiter, cancel_token), \
                        adopt(llm, llm) if internal else contextlib.nullcontext():
                    if request_limiter is None:
                        _acquire_slot(limiter, cancel_token)
                    return _ask_custom_llm(llm, llm_kwargs, cancel_token)
            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                raise
            except Exception as e:
                if tools_ran:
                    raise
                next_model, category = self._classify_custom_llm_fallback(e, current, index)
                if next_model is None:
                    raise
                self._emit_model_fallback(current, next_model, category, index, stream_cb)
                llm, index, current = self._fallback_llm_for(next_model), index + 1, next_model

    async def _custom_llm_dispatch_async(self, llm_kwargs, tally=None):
        """Async twin of :meth:`_custom_llm_dispatch`."""
        from ..llm._model_middleware import adopt
        from ..llm.llm import _bind_agent_request_limiter

        llm, index, current = self.llm_instance, 0, self.llm
        emitter = _existing_stream_emitter(self)
        stream_cb = emitter.emit if emitter is not None else None
        llm_kwargs, tools_ran = self._track_tool_runs(llm_kwargs)
        heard = {"answer_streamed": False}
        if llm_kwargs.get("stream") and emitter is not None and (
                emitter.has_callbacks or emitter.get_metrics() is not None):
            cb = llm_kwargs.get("stream_callback")
            if emitter.has_callbacks or cb is not None:
                cb = self._track_recovery_stream(cb, heard)
            else:
                cb = emitter.emit
            llm_kwargs = {**llm_kwargs, "emit_events": True, "stream_callback": cb}
        internal = llm_kwargs.pop("internal", False)
        if internal and self._reflection_config and self._reflection_config.llm:
            current = self._reflection_config.llm
            llm = self._fallback_llm_for(current)
        limiter = self._rate_limiter
        cancel_token = llm_kwargs.get("cancel_token")
        while True:
            try:
                request_limiter = (
                    limiter if limiter is not None and _uses_builtin_llm_request_limits(llm, asynchronous=True) else None
                )
                with self._next_model_binding(llm, current, index,
                                              lambda: not (tools_ran or heard["answer_streamed"])), \
                        self._llm_usage_sink(llm, tally, suppress_display=True), _bind_agent_request_limiter(llm, request_limiter, cancel_token), \
                        adopt(llm, llm) if internal else contextlib.nullcontext():
                    if request_limiter is None:
                        await _aacquire_slot(limiter, cancel_token)
                    return await _aask_custom_llm(llm, llm_kwargs, cancel_token)
            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                raise
            except Exception as e:
                if tools_ran or heard["answer_streamed"]:  # a restart would repeat either
                    raise
                next_model, category = self._classify_custom_llm_fallback(e, current, index)
                if next_model is None:
                    raise
                await self._aemit_model_fallback(current, next_model, category, index, stream_cb)
                llm, index, current = self._fallback_llm_for(next_model), index + 1, next_model

    def _get_model_fallback_lock(self):
        """Lazily create the per-instance lock guarding model-fallback swaps.

        Async fallback now runs against a per-call throwaway dispatcher
        (``_build_fallback_dispatcher``), so it does not mutate shared state and
        ordinary async turns can never observe the fallback model. The sync
        fallback path still recurses through the full ``_chat_completion``
        wrapper (which reads ``self.llm`` for BEFORE_LLM hook attribution and
        budget), so it temporarily overrides ``self.llm`` /
        ``self._unified_dispatcher`` for a single retry. This dual (sync/async)
        lock serialises that mutate/restore window; normal, non-fallback turns
        never acquire it and stay fully concurrent. Created on demand so no
        extra state is added for agents without ``fallback_models``.
        """
        lock = getattr(self, '_model_fallback_lock', None)
        if lock is None:
            from .async_safety import DualLock
            lock = DualLock()
            self._model_fallback_lock = lock
        return lock

    def _emit_model_fallback(self, from_model, to_model, reason_category, fallback_index,
                             stream_callback=None):
        """Surface a mid-turn model fallback as an observable state transition.

        Fired at the exact point the recovery loop swaps the primary model for
        the next entry in ``fallback_models``. Emits a ``MODEL_FALLBACK`` hook
        (so plugins/gateways can react — notice, alert, metrics) and, when a
        stream callback is active, a ``StreamEventType.MODEL_FALLBACK`` event so
        the streaming/draft layer can mark the switch. Only the failure class is
        exposed; provider internals stay redacted. Fully guarded and a cheap
        no-op when nothing is subscribed — preserving today's behaviour plus the
        existing log line (Issue #3820).
        """
        try:
            from ..hooks.types import HookEvent

            runner = getattr(self, '_hook_runner', None)
            if runner is not None and runner.registry.has_hooks(HookEvent.MODEL_FALLBACK):
                runner.execute_sync(
                    HookEvent.MODEL_FALLBACK,
                    self._build_model_fallback_input(
                        from_model, to_model, reason_category, fallback_index, HookEvent
                    ),
                )
        except Exception:  # observability must never break the fallback path
            logger.debug("MODEL_FALLBACK hook failed", exc_info=True)

        self._emit_model_fallback_stream(
            from_model, to_model, reason_category, fallback_index, stream_callback
        )

    async def _aemit_model_fallback(self, from_model, to_model, reason_category, fallback_index,
                                    stream_callback=None):
        """Async variant of :meth:`_emit_model_fallback` for the async recovery path.

        Awaits the hook runner in the active event loop (``execute_sync`` would
        raise inside a running loop, silently dropping ``MODEL_FALLBACK`` hooks).
        Same guarantees: cheap no-op when nothing is subscribed and never raises
        into the fallback path.
        """
        try:
            from ..hooks.types import HookEvent

            runner = getattr(self, '_hook_runner', None)
            if runner is not None and runner.registry.has_hooks(HookEvent.MODEL_FALLBACK):
                await runner.execute(
                    HookEvent.MODEL_FALLBACK,
                    self._build_model_fallback_input(
                        from_model, to_model, reason_category, fallback_index, HookEvent
                    ),
                )
        except Exception:  # observability must never break the fallback path
            logger.debug("MODEL_FALLBACK hook failed", exc_info=True)

        self._emit_model_fallback_stream(
            from_model, to_model, reason_category, fallback_index, stream_callback
        )

    def _build_model_fallback_input(self, from_model, to_model, reason_category,
                                    fallback_index, HookEvent):
        """Build the typed ``ModelFallbackInput`` (only the failure class is exposed)."""
        from ..hooks.events import ModelFallbackInput

        return ModelFallbackInput(
            session_id=getattr(self, '_session_id', 'default'),
            cwd=os.getcwd(),
            event_name=HookEvent.MODEL_FALLBACK.value,
            timestamp=str(time.time()),
            agent_name=getattr(self, 'name', None),
            from_model=str(from_model),
            to_model=str(to_model),
            reason_category=str(reason_category or ""),
            fallback_index=fallback_index,
        )

    def _emit_model_fallback_stream(self, from_model, to_model, reason_category,
                                    fallback_index, stream_callback):
        """Emit the ``StreamEventType.MODEL_FALLBACK`` event when a callback is active."""
        if stream_callback is None:
            return
        try:
            from ..streaming.events import StreamEvent, StreamEventType

            stream_callback(StreamEvent(
                type=StreamEventType.MODEL_FALLBACK,
                metadata={
                    "from_model": str(from_model),
                    "to_model": str(to_model),
                    "reason_category": str(reason_category or ""),
                    "fallback_index": fallback_index,
                },
                agent_id=getattr(self, 'name', None),
                session_id=getattr(self, '_session_id', None),
                run_id=getattr(self, '_current_run_id', None),
            ))
        except Exception:
            logger.debug("MODEL_FALLBACK stream event failed", exc_info=True)

    def _shrink_after_context_overflow(self, messages, model_name):
        """Shrink ``messages`` after the provider rejected them as too long.

        Uses the configured ContextManager when present; otherwise falls back
        to ``ContextCompactor.shrink_to_fit`` so agents without ``context=``
        still recover. Each call targets at most half the current estimate, so
        bounded retries shrink progressively even when the estimate was wrong.
        """
        from ..context.budgeter import get_model_limit
        from ..compaction import ContextCompactor
        compactor = ContextCompactor()
        target = min(
            int(get_model_limit(model_name) * 0.7),  # 70% of limit for safety
            compactor.count_total_tokens(messages) // 2,
        )
        # Remember the size so later turns shrink before sending instead of
        # re-uploading the rejected request every turn (chat_history is kept).
        self.__dict__.setdefault("_overflow_ceilings", {})[model_name] = target
        if self.context_manager:
            return self.context_manager.emergency_truncate(messages, target)
        return compactor.shrink_to_fit(messages, target)

    def _fit_overflow_ceiling(self, messages, tools):
        """Shrink to the size remembered from an earlier overflow, if over it."""
        model_name = self.llm if isinstance(self.llm, str) else "unknown"
        ceiling = self.__dict__.get("_overflow_ceilings", {}).get(model_name)
        if not ceiling or not isinstance(messages, list) or not self._can_restart_after_overflow(tools):
            return messages
        from ..compaction import ContextCompactor
        compactor = ContextCompactor()
        if compactor.count_total_tokens(messages) <= ceiling:
            return messages
        if self.context_manager:
            return self.context_manager.emergency_truncate(messages, ceiling)
        return compactor.shrink_to_fit(messages, ceiling)

    def _can_restart_after_overflow(self, tools, tool_runs_at_start=None) -> bool:
        """Whether an overflow may restart the whole turn with shrunk messages.

        The restart replays the turn from its outer messages, so it is refused
        once a tool has run since ``tool_runs_at_start`` (a ContextManager does
        not make that replay safe), and without a ContextManager it is limited
        to tool-free turns. LiteLLM tool turns recover inside the request loop
        instead (``LLM._shrink_on_context_overflow``).
        """
        if tool_runs_at_start is not None and self._turn_tool_count() != tool_runs_at_start:
            return False
        return bool(self.context_manager) or not (tools or self.tools)

    def _max_retry_depth(self) -> int:
        """Maximum LLM retry depth honoured by the recovery loop.

        Reads ``max_retries`` from the agent's configured ``RetryBackoffConfig``
        (``self._retry_config``) when present, so retry behaviour follows the
        user-configured policy end to end instead of a hardcoded limit. Falls
        back to ``2`` to preserve the previous default when no retry config is
        set.
        """
        retry_config = getattr(self, '_retry_config', None)
        max_retries = getattr(retry_config, 'max_retries', None)
        if isinstance(max_retries, int) and max_retries >= 0:
            return max_retries
        return 2

    def _retry_delay(self, exc, classification, retry_depth):
        """The sync path's one retry layer (P-2/G-12): seconds to wait before
        retrying ``exc``, or None.

        The same rule as the async ``RetryBackoffConfig`` loop: an error the
        classifier marks retryable, and no other recovery handled, is retried
        ``retry.max_retries`` times with the configured jittered backoff, raised
        to a server ``Retry-After``. ``retry=False`` turns retries off.
        """
        cfg = getattr(self, '_retry_config', None)
        # A context overflow is only fixed by compression: resending the same
        # messages fails the same way, so it is not retried here.
        if (cfg is None or not classification.is_retryable or classification.should_compress_context
                or retry_depth >= cfg.max_retries):
            return None
        return self._policy_backoff(exc, retry_depth)

    def _policy_backoff(self, exc, retry_depth):
        """Seconds the ``retry=`` policy waits before a retry, raised to the server's ``Retry-After``."""
        from .retry_utils import jittered_backoff
        from ..llm.error_classifier import extract_retry_after
        cfg = self._retry_config
        delay = jittered_backoff(retry_depth, base_delay=cfg.base_delay, max_delay=cfg.max_delay,
                                 jitter_ratio=cfg.jitter_ratio)
        return max(delay, extract_retry_after(exc, cap_seconds=cfg.max_delay) or 0.0)

    def _retry_hook_input(self, exc, retry_depth, delay, operation, max_retries=None):
        """``ON_RETRY`` hook input for a retry chosen by ``_retry_delay``, or by an LLM with ``max_retries``."""
        from ..hooks import HookEvent, OnRetryInput
        return OnRetryInput(
            session_id=getattr(self, '_session_id', 'default'), cwd=os.getcwd(),
            event_name=HookEvent.ON_RETRY, timestamp=str(time.time()), agent_name=self.name,
            retry_count=retry_depth + 1,
            max_retries=self._retry_config.max_retries if max_retries is None else max_retries,
            error_message=str(exc), operation=operation, delay_seconds=delay, attempt=retry_depth,
        )

    def _notify_llm_retry(self, error, attempt, delay, max_retries=None):
        """Fire ``ON_RETRY`` for a model request. A custom LLM that retries itself passes its ``max_retries``."""
        from ..hooks import HookEvent
        self._hook_runner.execute_sync(
            HookEvent.ON_RETRY, self._retry_hook_input(error, attempt, delay, "llm_request", max_retries))

    async def _anotify_llm_retry(self, error, attempt, delay, max_retries=None):
        """Async twin of :meth:`_notify_llm_retry`."""
        from ..hooks import HookEvent
        await self._hook_runner.execute_async(
            HookEvent.ON_RETRY, self._retry_hook_input(error, attempt, delay, "llm_request", max_retries))

    def _explicit_retries(self):
        """``max_retries`` of the ``retry=`` the user set; None when none was set (or just ``True``)."""
        return getattr(self, "_llm_option_kwargs", {}).get("max_retries")

    def _native_endpoint_retries(self):
        """Use the configured budget on explicit native endpoints and zero on any native route with retries off."""
        if getattr(self, "_using_custom_llm", False):
            return None
        retries = self._explicit_retries()
        # retry=False also covers the default and environment-only routes.
        return retries if retries == 0 or getattr(self, "_openai_base_url", None) else None

    def _followup_delay(self, error, attempt):
        if getattr(self, "_using_custom_llm", False) or isinstance(error, InterruptedError):
            return None
        from ..llm.error_classifier import classify_llm_error
        classification = classify_llm_error(error, provider="openai", model=self.llm, retry_depth=attempt)
        return self._retry_delay(error, classification, attempt)

    async def _wait_for_followup(self, error, attempt, cancel_token):
        delay = self._followup_delay(error, attempt)
        if delay is None:
            return False
        await self._anotify_llm_retry(error, attempt, delay)
        await self._aemit_retry_stream_event(attempt=attempt + 1, max_attempts=self._retry_config.max_retries + 1,
                                             delay=delay, reason=str(error))
        if not await _abackoff(self, delay, cancel_token):
            _check_chat_cancelled(cancel_token)
            raise InterruptedError("Cancelled during tool follow-up backoff") from error
        _check_chat_cancelled(cancel_token)
        return True

    def _endpoint_not_found_hint(self, error) -> str:
        """Say what to check when an explicit ``base_url=`` answers 404 on the built-in client.

        Without litellm, ``base_url=`` goes straight to the OpenAI-compatible
        path, so a server root such as ``http://localhost:11434`` (no ``/v1``)
        returns 404, where the litellm route would have used a provider adapter.
        """
        if (getattr(error, "status_code", None) != 404
                or not getattr(self, "_openai_base_url", None) or self._using_custom_llm):
            return ""
        return (" (Check that the model is available and base_url includes the API path, "
                "usually /v1. For provider adapters such as Ollama, install praisonaiagents[llm].)")

    def _prevent_endpoint_tool_replay(self, initial_count, error):
        """After a tool runs, retry only the next request, never the whole turn."""
        if initial_count is None or self._turn_tool_count() == initial_count:
            return
        self._fail_without_restart(error)

    def _fail_without_restart(self, error):
        """Report ``error`` as final: a restart would repeat a tool or text that a listener already has."""
        from ..errors import LLMError
        from ..llm.error_classifier import classify_llm_error
        classification = classify_llm_error(error, provider="openai", model=self.llm)
        failure = LLMError(
            str(error) + self._endpoint_not_found_hint(error),
            model_name=self.llm, agent_id=self.name, is_retryable=False,
            context={
                "session_id": getattr(self, "_session_id", "unknown"),
                "error_category": classification.error_category,
                "user_message": classification.user_message,
            },
        )
        raise failure from error

    def _set_last_stop_reason(self, reason):
        self._last_stop_reason = reason

    def _reply_counter(self, model):
        """Record one paid reply of ``model`` on the native route."""
        return _ReplyCounter(self, model)

    def _loop_usage_kwargs(self, *, sync_rate_limit=False, model=None):
        """OpenAI-client route: agent hooks for the tool loop (usage F-07, stop reason, retries, limiter, steering).

        The loop makes one billed request per tool round; the agent records the
        final response itself, so the loop reports only the calls before it.
        The litellm route records every call through ``_llm_usage_sink``.
        """
        if getattr(self, "_using_custom_llm", False):
            return {}
        model = model or self.llm
        usage_agent = (self.display_name, getattr(self, "_approval_scope_id", None))
        reply_counter = _ReplyCounter(self, model)
        kwargs = {"usage_callback": reply_counter, "_followup_backoff": self._wait_for_followup,
                  "_usage_agent": usage_agent,
                  "_on_stop_reason": self._set_last_stop_reason}
        if _retrying_agent.get() is self:
            kwargs["_single_try"] = True
        if getattr(self, "_message_steering", None) is not None:
            kwargs["steering_drain"] = self._drain_steering_messages

        def unused(response):
            self._openai_client._track_token_usage(response, model, *usage_agent)
            reply_counter(response)

        # Planning can bind a middleware factory on a research agent without its own manager.
        model_middleware = self._model_middleware(model=model, unused=unused)
        if model_middleware is not None:
            kwargs["_model_middleware"] = model_middleware
        # The native loop accounts for each OpenAI request, including fallbacks.
        rate_limiter = getattr(self, "_rate_limiter", None)
        if rate_limiter is not None:
            kwargs["rate_limiter"] = rate_limiter
            if sync_rate_limit:
                kwargs["_use_sync_rate_limiter"] = True
        return kwargs

    def _record_steering(self, notes):
        """Keep steering notes sent with a streamed request in the history and the store."""
        for note in notes:
            self._append_to_chat_history(note)
            self._persist_message("user", note["content"])

    @staticmethod
    def _prompt_with_steering(prompt, notes):
        """Fold steering notes into the prompt; in a list, into the first text part: the history keeps that one."""
        if not notes:
            return prompt
        text = "\n\n".join(note["content"] for note in notes)
        if not isinstance(prompt, list):
            return f"{prompt}\n\n{text}"
        for i, part in enumerate(prompt):
            if part.get("type") == "text":
                return [*prompt[:i], {**part, "text": f"{part['text']}\n\n{text}"}, *prompt[i + 1:]]
        return [*prompt, {"type": "text", "text": text}]

    def _notify_llm(self, event, **metrics):
        """Fire the ``llm_start``/``llm_end`` display callback for one streamed request."""
        _get_display_functions()['execute_sync_callback'](event, model=self.llm, agent_name=self.name, **metrics)

    def _extract_llm_usage(self, response, model=None):
        """Return ``(prompt_tokens, completion_tokens, cost_usd)`` for one LLM response priced as ``model``."""
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        if not usage:
            return 0, 0, 0.0
        # Chat Completions names, then the Responses API names.
        prompt_tokens = usage_value(usage, "prompt_tokens") or usage_value(usage, "input_tokens")
        completion_tokens = usage_value(usage, "completion_tokens") or usage_value(usage, "output_tokens")
        # Calculate cost using litellm (if available) or fallback pricing
        cost_usd = self._calculate_llm_cost(prompt_tokens, completion_tokens, response=response, model=model)
        return prompt_tokens, completion_tokens, cost_usd

    def _charge_to(self, owner):
        """Count the replies of this helper agent in ``owner``'s totals, and stop it at ``owner``'s budget."""
        self._record_model_llm_usage = owner._record_model_llm_usage
        self._budget_cost = owner._budget_cost
        self._max_budget, self._on_budget_exceeded = owner._max_budget, owner._on_budget_exceeded

    def _record_llm_usage(self, prompt_tokens, completion_tokens, cost_usd):
        """Add one LLM call to the agent's cost/token totals and enforce ``max_budget``.

        The single accounting point for every path: the OpenAI-native
        completions call it directly and the custom-LLM (``provider/model``)
        tool loop reaches it through the LLM usage sink, once per call.
        """
        # Thread-safe cost tracking (Gap 1a fix)
        with self._cost_lock:
            self._total_cost += cost_usd
            self._total_tokens_in += prompt_tokens
            self._total_tokens_out += completion_tokens
            self._llm_call_count += 1
            budget_exceeded = self._max_budget and self._total_cost >= self._max_budget
            current_cost = self._total_cost

        # Debit real usage so a ``tokens_per_minute`` limiter delays the next request.
        limiter = getattr(self, "_rate_limiter", None)
        if limiter is not None and hasattr(limiter, "record_tokens"):
            limiter.record_tokens((prompt_tokens or 0) + (completion_tokens or 0))

        if budget_exceeded:
            if self._on_budget_exceeded == "stop":
                raise BudgetExceededError(
                    f"Agent '{self.name}' exceeded budget: ${current_cost:.4f} >= ${self._max_budget:.4f}",
                    budget_type="cost",
                    limit=self._max_budget,
                    used=current_cost,
                    agent_id=self.name
                )
            elif self._on_budget_exceeded == "warn":
                logger.warning(
                    f"[budget] {self.name}: ${current_cost:.4f} exceeded "
                    f"${self._max_budget:.4f} budget"
                )
            elif callable(self._on_budget_exceeded):
                self._on_budget_exceeded(current_cost, self._max_budget)

    def _record_model_llm_usage(self, prompt_tokens, completion_tokens, cost_usd, *, model=None):
        """Preserve model identity for accounting extensions and charge the agent once."""
        self._record_llm_usage(prompt_tokens, completion_tokens, cost_usd)

    def _undo_turn_over_budget(self, *, rollback=True, stream_stored=False):
        """End a turn stopped by ``max_budget``: mark ``"error"`` and roll back any unanswered prompt."""
        self._last_stop_reason = "error"
        if rollback:
            self._rollback_unanswered_prompt(stream_stored=stream_stored)

    def _budget_cost(self):
        with self._cost_lock:
            return self._total_cost

    def _budget_spent(self):
        """Whether ``max_budget`` refuses every further request of this agent."""
        return bool(self._max_budget) and self._on_budget_exceeded == "stop" and self._budget_cost() >= self._max_budget

    def _check_budget_before_request(self, messages, *, model=None, max_tokens=None):
        """Raise BudgetExceededError when the next request would pass ``max_budget`` (``"stop"`` mode).

        The minimum cost of the request is estimated from its input and from
        ``max_tokens`` (default: the agent's own), so the limit is not passed
        by a whole model call. ``model``: the model asked, if not the agent's.
        """
        if not self._max_budget or self._on_budget_exceeded != "stop":
            return
        if max_tokens is None:
            max_tokens = getattr(self, "max_tokens", None)
        if model is None or model == self.llm:
            estimate = self._estimate_min_call_cost(messages, max_tokens)
        else:
            estimate = self._estimate_model_min_call_cost(messages, max_tokens, model=model)
        current_cost = self._budget_cost()
        if current_cost + estimate >= self._max_budget:
            raise BudgetExceededError(
                f"Agent '{self.name}' would exceed budget before call: "
                f"${current_cost:.4f} + est ${estimate:.4f} >= ${self._max_budget:.4f}",
                budget_type="cost",
                limit=self._max_budget,
                used=current_cost,
                agent_id=self.name
            )

    @contextlib.contextmanager
    def _llm_usage_sink(self, llm=None, tally=None, *, suppress_display=False):
        """Bind ``_llm_turn_binding`` to this block."""
        with self._llm_turn_binding(llm, tally, suppress_display=suppress_display)():
            yield

    def _llm_turn_binding(self, llm=None, tally=None, live=False, *, suppress_display=False):
        """Return a context manager factory for one turn; a stream enters it once per step.

        It routes every call ``llm`` (default: the custom LLM) makes in the block into ``_record_llm_usage``.

        Each call's total tokens are also appended to ``tally`` when given. The
        agent's model middleware is bound to the same calls (``live``: streamed).
        Refuses to start when ``max_budget`` is already spent (``"stop"`` mode),
        so retrying after ``BudgetExceededError`` sends no further paid request.
        """
        if self._budget_spent():
            current_cost = self._budget_cost()
            raise BudgetExceededError(
                f"Agent '{self.name}' exceeded budget: ${current_cost:.4f} >= ${self._max_budget:.4f}",
                budget_type="cost",
                limit=self._max_budget,
                used=current_cost,
                agent_id=self.name
            )
        from ..llm.llm import (
            LLM, _bind_agent_display_llm, _bind_deferred_tool_history,
            _retry_hook_sink, _stop_reason_sink, _usage_sink,
        )
        from ..utils.cost_utils import _lookup_model_pricing

        llm = llm if llm is not None else self.llm_instance

        def record(response, priced_model=None, asked=llm):
            turn = _active_turn_cancel.get()
            if turn and len(turn) > 2 and turn[0] is self:  # another turn may be using ``llm`` too
                turn[2]["token_metrics"] = getattr(llm, "last_token_metrics", None)
            model = getattr(asked, "model", None) or self.llm
            prompt_tokens, completion_tokens, cost = self._extract_llm_usage(response, model=model)
            # Response labels can be gateway aliases. Retain the dispatched
            # model estimate, and consider only known alternative prices.
            if (isinstance(priced_model, str) and priced_model.strip()
                    and priced_model != model and _lookup_model_pricing(priced_model) is not None):
                _, _, alternate_cost = self._extract_llm_usage(response, model=priced_model)
                cost = max(cost, alternate_cost)
            if tally is not None:
                tally.append(prompt_tokens + completion_tokens)
            self._record_model_llm_usage(prompt_tokens, completion_tokens, cost, model=model)
        from ..llm._model_middleware import bind as bind_middleware
        fallback = None if llm is self.llm_instance else getattr(llm, "model", None)
        middleware = self._model_middleware(live=live, model=fallback)
        if middleware is not None and not isinstance(llm, LLM):
            logger.warning(
                f"Agent {self.name}: model hooks do not run, because {type(llm).__name__} makes its "
                "own requests. Subclass praisonaiagents.llm.LLM to have them run.")

        @contextlib.contextmanager
        def bind():
            token = _usage_sink.set((llm, record))
            retry_token = _retry_hook_sink.set((llm, self._notify_llm_retry, self._anotify_llm_retry,
                                                self._policy_backoff if self._explicit_retries() else None))
            stops = _stop_reason_sink.set((llm, partial(setattr, self, "_last_stop_reason")))
            try:
                with (
                    bind_middleware(llm, middleware),
                    _bind_deferred_tool_history(llm, self._deferred_result_sink()),
                    _bind_agent_display_llm(llm if suppress_display else None),
                ):
                    yield
            finally:
                _stop_reason_sink.reset(stops)
                _retry_hook_sink.reset(retry_token)
                _usage_sink.reset(token)
        return bind

    def _new_recovery_state(self):
        """Per-turn state shared by the retry, fallback and recovery layers.

        ``None`` when the final recovery tier is off, keeping the default path
        allocation-free and unchanged.  The dict carries the primary model (so
        recovery can re-walk the whole chain), a global cycle counter (so nested
        retry layers share one budget) and the no-partial-output guard.
        """
        cfg = getattr(self, "_retry_config", None)
        if cfg is None or getattr(cfg, "recovery_cycles", 0) <= 0:
            return None
        return {
            "answer_streamed": False,
            "recovery_cycle": 0,
            "primary_model": self.llm,
            "answering_model": self.llm,
            "tool_runs": self._turn_tool_count(),
        }

    def _remember_recovery_usage(self, state, result):
        """Keep the provider's usage before middleware rewrites the response.

        A rewritten response is returned as text, so the outer frame cannot
        recover token/cost data from it.  Price the reading as the model that
        actually answered: by the time this runs again after recovery,
        ``self.llm`` may already be restored to the last fallback.
        """
        if state is None:
            return
        usage = self._extract_llm_usage(result, model=state.get("answering_model"))
        if usage != (0, 0, 0.0) or "provider_usage" not in state:
            state["provider_usage"] = usage

    def _track_recovery_stream(self, stream_callback, state):
        """Wrap ``stream_callback`` to remember whether answer text or tool-call deltas escaped.

        Recovery must never replay a turn after a partial answer or tool-call
        delta reached a consumer.  ``FIRST_TOKEN``/``DELTA_TEXT`` without the
        reasoning flag and ``DELTA_TOOL_CALL`` are the events that count;
        status events (RETRY, MODEL_FALLBACK, REQUEST_START) do not.
        """
        if state is None:
            return stream_callback
        from ..streaming.events import StreamEventType

        base = stream_callback
        if base is None:
            _em = _existing_stream_emitter(self)
            base = getattr(_em, "emit", None) if _em is not None else None

        def _record(event):
            try:
                if (
                    (
                        event.type in (StreamEventType.FIRST_TOKEN, StreamEventType.DELTA_TEXT)
                        and not getattr(event, "is_reasoning", False)
                        and event.content
                    )
                    or event.type == StreamEventType.DELTA_TOOL_CALL
                ):
                    state["answer_streamed"] = True
            except Exception:  # observability must never break the stream
                logger.debug("Failed to track streamed answer text", exc_info=True)

        if base is None:
            return _record

        import inspect

        if inspect.iscoroutinefunction(base):
            async def tracked_async(event):
                _record(event)
                return await base(event)
            return tracked_async

        def tracked(event):
            _record(event)
            return base(event)

        return tracked

    @staticmethod
    def _is_transient_transport_error(error):
        """True for retryable provider transport/5xx failures only.

        Rate limits, auth, validation, content-policy and budget errors are
        deliberately excluded: parking a turn cannot fix them, and retrying a
        client error can duplicate a paid request.
        """
        from ..errors import BudgetExceededError, LLMError, ToolExecutionError
        from ..llm.error_classifier import ErrorCategory, classify_error

        if isinstance(error, (BudgetExceededError, ToolExecutionError, InterruptedError, asyncio.CancelledError)):
            return False
        if isinstance(error, LLMError):
            if not error.is_retryable:
                return False
            context_category = (getattr(error, "context", None) or {}).get("error_category")
            if context_category in ("overloaded", "transient"):
                return True
            # Direct LLMErrors from custom providers/tests may not carry the
            # structured category; classify their message/type as a fallback.
            return classify_error(error) is ErrorCategory.TRANSIENT
        return classify_error(error) is ErrorCategory.TRANSIENT

    def _recovery_delay(self, cycle, error):
        """Return the next wait, or None when Retry-After exceeds the budget."""
        from ..llm.error_classifier import extract_retry_after
        from .retry_utils import jittered_backoff

        cfg = self._retry_config
        schedule = tuple(getattr(cfg, "recovery_backoff", ()) or (15.0,))
        base = schedule[min(cycle, len(schedule) - 1)]
        # An out-of-budget hint must stop recovery rather than be shortened,
        # which would retry before the provider allows another attempt.
        retry_after = extract_retry_after(
            getattr(error, "__cause__", None) or error,
            cap_seconds=float("inf"),
        ) or 0.0
        if retry_after > cfg.recovery_max_wait:
            return None
        delay = jittered_backoff(
            0,
            base_delay=base,
            max_delay=cfg.recovery_max_wait,
            jitter_ratio=cfg.jitter_ratio,
        )
        return max(min(delay, cfg.recovery_max_wait), retry_after)

    def _recovery_hook_input(self, error, cycle, delay):
        """``ON_RETRY`` payload for one recovery park cycle."""
        from ..hooks import HookEvent, OnRetryInput

        cfg = self._retry_config
        return OnRetryInput(
            session_id=getattr(self, "_session_id", "default"),
            cwd=os.getcwd(),
            event_name=HookEvent.ON_RETRY,
            timestamp=str(time.time()),
            agent_name=self.name,
            retry_count=cycle,
            max_retries=cfg.recovery_cycles,
            error_message=str(error),
            operation="recovery",
            delay_seconds=delay,
            attempt=cycle - 1,
        )

    def _bounded_transient_recovery(
        self, error, state, *, retry_call, fallback_index, cancel_token=None
    ):
        """Park and re-enter a transiently failed turn a bounded number of times.

        Returns the successful result, ``_RECOVERY_NOT_APPLIED`` when the policy
        does not apply, and raises the latest error once cycles are spent or a
        non-transient/partial-output failure appears.  Nested retry layers share
        ``state["recovery_cycle"]``, so the total number of parks is capped by
        ``RetryBackoffConfig.recovery_cycles``.
        """
        cfg = getattr(self, "_retry_config", None)
        cycles = getattr(cfg, "recovery_cycles", 0) if cfg is not None else 0
        fallbacks = getattr(self, "fallback_models", None) or ()
        if (
            state is None
            or cycles <= 0
            or fallback_index < len(fallbacks)
            or state["answer_streamed"]
            or state.get("tool_runs") != self._turn_tool_count()
            or not self._is_transient_transport_error(error)
        ):
            return _RECOVERY_NOT_APPLIED

        current = error
        while state["recovery_cycle"] < cycles:
            cycle = state["recovery_cycle"] + 1
            delay = self._recovery_delay(cycle - 1, current)
            if delay is None:
                raise current
            logger.info(
                "[%s] Transient provider outage: recovery cycle %s/%s in %.1fs",
                self.name, cycle, cycles, delay,
            )
            from ..hooks import HookEvent
            self._hook_runner.execute_sync(
                HookEvent.ON_RETRY, self._recovery_hook_input(current, cycle, delay)
            )
            self._emit_retry_stream_event(
                attempt=cycle,
                max_attempts=cycles,
                delay=delay,
                reason="provider_outage",
            )
            _sleep_unless_cancelled(
                delay,
                cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None),
            )
            state["recovery_cycle"] = cycle
            try:
                return retry_call()
            except (InterruptedError, BudgetExceededError, ToolExecutionError):
                raise
            except Exception as exc:
                current = exc
                if (
                    state["answer_streamed"]
                    or state.get("tool_runs") != self._turn_tool_count()
                    or not self._is_transient_transport_error(exc)
                ):
                    raise
        raise current

    async def _abounded_transient_recovery(
        self, error, state, *, retry_call, fallback_index, cancel_token=None
    ):
        """Async twin of :meth:`_bounded_transient_recovery`."""
        cfg = getattr(self, "_retry_config", None)
        cycles = getattr(cfg, "recovery_cycles", 0) if cfg is not None else 0
        fallbacks = getattr(self, "fallback_models", None) or ()
        if (
            state is None
            or cycles <= 0
            or fallback_index < len(fallbacks)
            or state["answer_streamed"]
            or state.get("tool_runs") != self._turn_tool_count()
            or not self._is_transient_transport_error(error)
        ):
            return _RECOVERY_NOT_APPLIED

        from .retry_utils import interruptible_sleep
        from ..hooks import HookEvent

        current = error
        while state["recovery_cycle"] < cycles:
            cycle = state["recovery_cycle"] + 1
            delay = self._recovery_delay(cycle - 1, current)
            if delay is None:
                raise current
            logger.info(
                "[%s] Transient provider outage: recovery cycle %s/%s in %.1fs",
                self.name, cycle, cycles, delay,
            )
            await self._hook_runner.execute_async(
                HookEvent.ON_RETRY, self._recovery_hook_input(current, cycle, delay)
            )
            await self._aemit_retry_stream_event(
                attempt=cycle,
                max_attempts=cycles,
                delay=delay,
                reason="provider_outage",
            )
            interrupt_fn = getattr(self, "_is_interrupted", lambda: False)
            if not await interruptible_sleep(
                delay,
                interrupt_fn=lambda: interrupt_fn() or (
                    cancel_token is not None
                    and getattr(cancel_token, "is_set", lambda: False)()
                ),
            ):
                _check_chat_cancelled(cancel_token)
                raise InterruptedError("Agent interrupted during recovery backoff")
            state["recovery_cycle"] = cycle
            try:
                return await retry_call()
            except (InterruptedError, BudgetExceededError, ToolExecutionError):
                raise
            except Exception as exc:
                current = exc
                if (
                    state["answer_streamed"]
                    or state.get("tool_runs") != self._turn_tool_count()
                    or not self._is_transient_transport_error(exc)
                ):
                    raise
        raise current

    def _reenter_turn_after_outage(
        self, messages, temperature, tools, stream, reasoning_steps, task_name,
        task_description, task_id, response_format, cancel_token, recovery_state,
        skip_accounting=False,
    ):
        """Re-run the whole turn from its primary model after all fallbacks failed.

        ``skip_accounting`` leaves usage and AFTER_LLM to the outer frame so a
        nested recovery attempt is counted once, with the outer (possibly
        middleware-rewritten) response.
        """
        primary_model = recovery_state.get("primary_model", self.llm)
        with self._get_model_fallback_lock().sync():
            original_llm = self.llm
            original_dispatcher = getattr(self, "_unified_dispatcher", None)
            try:
                self.llm = primary_model
                if recovery_state is not None:
                    recovery_state["answering_model"] = primary_model
                self._unified_dispatcher = None
                return self._chat_completion(
                    messages, temperature, tools, stream, reasoning_steps,
                    task_name, task_description, task_id, response_format,
                    _retry_depth=0,
                    _fallback_index=0,
                    cancel_token=cancel_token,
                    _recovery_state=recovery_state,
                    _skip_accounting=skip_accounting,
                )
            finally:
                self.llm = original_llm
                self._unified_dispatcher = original_dispatcher

    def _chat_completion(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, _retry_depth=0, _fallback_index=0, cancel_token=None, _recovery_state=None, _skip_accounting=False):
        if _recovery_state is None:
            _recovery_state = self._new_recovery_state()
        start_time = time.time()
        _tool_runs_at_start = self._turn_tool_count()

        # Reset the agent-level finish-reason classification at the start of each
        # OpenAI-native turn so a provider block/refusal recorded on a previous
        # run (see ``_extract_llm_response_content``) never leaks into this one.
        # The LiteLLM path resets its own backend flag independently.
        self._last_stop_reason = "completed"
        messages = self._fit_overflow_ceiling(messages, tools)

        # --- Proactive Context Budget Management (default-on) ---
        # Analyzes token budget BEFORE LLM call and applies appropriate strategy
        try:
            route, compacted_messages = self._compute_context_budget_and_route(
                messages=messages, 
                tools=tools,
                system_prompt=None  # Already included in messages from _build_messages()
            )
            # Update messages in-place so callers see the changes
            if compacted_messages is not messages:
                messages[:] = compacted_messages
        except Exception as _ce:
            # Fallback to original messages if proactive handling fails
            if getattr(self, '_strict_hooks', False):
                raise
            logger.debug(f"[proactive-context] fallback to original messages: {_ce}")
        
        # --- Context compaction (opt-in via ExecutionConfig.context_compaction) ---
        # Compacts message history before sending to LLM. Zero overhead when disabled.
        self._apply_context_compaction(messages, _HookEvent or _get_hook_event())

        # Trigger BEFORE_LLM hook (shared with the streaming path).
        messages, _block_reason = self._before_llm_gate(messages, temperature)
        if _block_reason is not None:
            return f"[LLM request blocked by hook: {_block_reason}]"

        # Pre-call budget guard (zero overhead when _max_budget is None).
        self._check_budget_before_request(messages)

        logger.debug("%s sending messages to LLM: %s", self.name, messages)
        
        # Emit LLM request trace event (zero overhead when not set)
        _trace_emitter = (_context_events or _get_context_events()).get_context_emitter()
        _trace_emitter.llm_request(
            self.name,
            messages_count=len(messages),
            tokens_used=0,  # Estimated before call
            model=self.llm if isinstance(self.llm, str) else None,
            messages=messages,  # Include full messages for context replay
        )

        # Use the new _format_tools_for_completion helper method
        formatted_tools = self._format_tools_for_completion(tools)
        # Let hooks/plugins inspect or rewrite advertised tool definitions
        formatted_tools = self._apply_before_tool_definitions_hook(formatted_tools)

        run_completion = self._chat_completion_with_retry
        custom_usage = None
        if self._using_custom_llm:
            from ..llm.llm import _bind_agent_request_limiter

            custom_usage = []
            llm = self.llm_instance
            limiter = self._rate_limiter
            request_limiter = limiter if limiter is not None and _uses_builtin_llm_request_limits(
                llm, asynchronous=False
            ) else None
            if stream is not False:
                self._emit_stream_unavailable()
                stream = False

            def run_completion(**kwargs):
                with self._llm_usage_sink(llm, custom_usage, suppress_display=True), _bind_agent_request_limiter(
                    llm, request_limiter, cancel_token
                ):
                    if request_limiter is None:
                        _acquire_slot(limiter, cancel_token)
                    return self._chat_completion_with_retry(**kwargs)

        # Smart fallback for streaming: try streaming first, fall back to non-streaming if unsupported
        streaming_response = request_error = None
        if stream is None or stream is True:
            # Auto-detect (stream=None) and explicit stream=True both attempt streaming
            # first; sync adapters raise "Streaming is not supported", which must not
            # surface as chat(stream=True) -> None (#5737).
            try:
                # First attempt: try with streaming enabled for better user experience
                stream_emitter = _existing_stream_emitter(self)
                stream_callback = stream_emitter.emit if stream_emitter is not None else None
                streaming_response = run_completion(
                    cancel_token=cancel_token,
                    messages=messages,
                    temperature=temperature,
                    tools=formatted_tools,
                    stream=True,  # Try streaming first
                    reasoning_steps=reasoning_steps,
                    task_name=task_name,
                    task_description=task_description,
                    task_id=task_id,
                    response_format=response_format,
                    stream_callback=stream_callback,
                    emit_events=True,
                    _fallback_index=_fallback_index,
                    _recovery_state=_recovery_state,
                    _outer_accounting=True,
                )
                # The streaming client logs a failed request and returns None.
                if streaming_response is None and self._turn_tool_count() != _tool_runs_at_start:
                    raise RuntimeError("The model call returned no response; the log has the cause.")
            except ValueError as e:
                if "Streaming is not supported" in str(e):
                    # Fallback: retry with non-streaming for sync adapters
                    logger.debug(f"{self.name}: Streaming not supported by adapter, falling back to non-streaming")
                    self._emit_stream_unavailable()
                    stream = False  # Set for the main execution below
                else:
                    raise  # Re-raise if it's a different ValueError
            except (ToolExecutionError, InterruptedError, BudgetExceededError):
                # A tool failed during the streaming attempt. Re-raise so it is
                # not relabelled as an LLM error and so the tool is not executed
                # a second time by the non-streaming fallback below. A spent
                # budget pays for no fallback either.
                raise
            except Exception as e:
                from ..errors import LLMError
                # Don't retry if it's an LLMError that has exhausted retries
                if isinstance(e, LLMError):
                    raise  # Re-raise LLMErrors immediately to avoid double retry
                # Never replay a tool turn after a post-dispatch failure (#3860)
                self._prevent_endpoint_tool_replay(_tool_runs_at_start, e)
                self._raise_if_stream_replay_unsafe(e, formatted_tools, _tool_runs_at_start)
                # The attempt already ended in a request without streaming: the retry layer below decides.
                request_error, stream = e, False
        
        # If stream was explicitly set or fallback occurred, use the specified/fallback value
        try:
            # NEW: Unified protocol dispatch path (Issue #1304, #1362)
            # UNIFIED: Single protocol-driven dispatch path (fixes DRY violation)
            # All LLM providers now go through unified dispatcher for consistency and maintainability
            stream_emitter = _existing_stream_emitter(self)
            stream_callback = stream_emitter.emit if stream_emitter is not None else None
            _raise_failed_stream_request(self)
            if request_error is not None:
                raise request_error
            if streaming_response is not None:
                final_response = streaming_response
            else:
                try:
                    final_response = run_completion(
                        cancel_token=cancel_token,
                        messages=messages,
                        temperature=temperature,
                        tools=formatted_tools,
                        stream=stream,
                        reasoning_steps=reasoning_steps,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id,
                        response_format=response_format,
                        stream_callback=stream_callback,
                        emit_events=True,
                        _fallback_index=_fallback_index,
                        _recovery_state=_recovery_state,
                        _outer_accounting=True,
                    )
                except ValueError as e:
                    # Explicit stream=True against a sync adapter that cannot
                    # stream must not bubble up as None (see issue #5737). Fall
                    # back to non-streaming so chat() still returns text, the
                    # same way the stream=None auto-detect path above does.
                    if stream and "Streaming is not supported" in str(e):
                        logger.debug(f"{self.name}: Streaming not supported by adapter, falling back to non-streaming")
                        self._emit_stream_unavailable()
                        final_response = run_completion(
                            cancel_token=cancel_token,
                            messages=messages,
                            temperature=temperature,
                            tools=formatted_tools,
                            stream=False,
                            reasoning_steps=reasoning_steps,
                            task_name=task_name,
                            task_description=task_description,
                            task_id=task_id,
                            response_format=response_format,
                            stream_callback=stream_callback,
                            emit_events=True,
                            _fallback_index=_fallback_index,
                            _recovery_state=_recovery_state,
                            _outer_accounting=True,
                        )
                    else:
                        raise

            if not _skip_accounting:
                # The outer recovery frame owns successful response tracing,
                # accounting and AFTER_LLM for the final returned answer.
                _duration_ms = (time.time() - start_time) * 1000
                _provider_usage = None
                _answer_model = None
                if _recovery_state is not None:
                    _provider_usage = _recovery_state.pop("provider_usage", None)
                    _answer_model = _recovery_state.get("answering_model")
                if _provider_usage is not None:
                    _prompt_tokens, _completion_tokens, _cost_usd = _provider_usage
                else:
                    _prompt_tokens, _completion_tokens, _cost_usd = self._extract_llm_usage(
                        final_response, model=_answer_model
                    )

                _trace_emitter.llm_response(
                    self.name,
                    duration_ms=_duration_ms,
                    response_content=self._extract_llm_response_content(final_response),
                    prompt_tokens=_prompt_tokens,
                    completion_tokens=_completion_tokens,
                    cost_usd=_cost_usd,
                )
                if not custom_usage and final_response is not None:  # None: no reply was paid for
                    self._record_model_llm_usage(
                        _prompt_tokens, _completion_tokens, _cost_usd, model=_answer_model or self.llm
                    )
                hook_usage = {"tokens_used": sum(custom_usage)} if custom_usage else {}
                self._emit_after_llm_hook(
                    messages, final_response, start_time, _prompt_tokens, _completion_tokens,
                    model=_answer_model, **hook_usage,
                )

            return final_response

        except (BudgetExceededError, InterruptedError):
            raise
        except ToolExecutionError:
            raise
        except Exception as e:
            from ..errors import LLMError
            
            # Emit LLM response trace event on error
            _duration_ms = (time.time() - start_time) * 1000
            _trace_emitter.llm_response(
                self.name,
                duration_ms=_duration_ms,
                finish_reason="error",
                response_content=str(e),  # Include error for context replay
            )
            
            # Use structured error classification for all error types (replaces legacy heuristic checks)
            from ..llm.error_classifier import _model_fallback_attempt, classify_llm_error
            
            model_name = self.llm if isinstance(self.llm, str) else "unknown"
            session_id = getattr(self, '_session_id', 'unknown')
            
            # Determine provider from model name or use default
            provider = "openai"  # Default assumption
            if "claude" in model_name.lower() or "anthropic" in model_name.lower():
                provider = "anthropic"
            elif "azure" in model_name.lower():
                provider = "azure"
            
            # Get token counts for context-aware classification
            prompt_tokens = 0
            context_length = 0
            try:
                from ..context.tokens import estimate_messages_tokens
                prompt_tokens = estimate_messages_tokens(messages)
                context_length = prompt_tokens
            except Exception:
                logger.debug("Token estimation failed; reporting the error without token counts", exc_info=True)
            
            # Classify error with structured recovery hints
            classification = classify_llm_error(
                e,
                provider=provider,
                model=model_name,
                prompt_tokens=prompt_tokens,
                context_length=context_length,
                retry_depth=_retry_depth,
            )
            
            self._prevent_endpoint_tool_replay(_tool_runs_at_start, e)
            # Execute recovery actions based on classification
            if classification.should_compress_context and self._can_restart_after_overflow(tools, _tool_runs_at_start):
                try:
                    truncated_messages = self._shrink_after_context_overflow(messages, model_name)
                    logger.info(f"[{self.name}] {classification.user_message}")
                except InterruptedError:
                    raise
                except Exception as compression_error:
                    logger.error(f"[{self.name}] Context compression failed: {compression_error}")
                else:
                    # Retry with compressed context (recursive call, bounded by configured policy)
                    if _retry_depth < self._max_retry_depth():
                        return self._chat_completion(
                            truncated_messages, temperature, tools, stream, 
                            reasoning_steps, task_name, task_description, task_id, response_format, 
                            _retry_depth=_retry_depth + 1,
                            _fallback_index=_fallback_index,
                            cancel_token=cancel_token,
                            _recovery_state=_recovery_state,
                            _skip_accounting=_skip_accounting,
                        )
            
            if classification.should_rotate_credential:
                # TODO: Implement credential rotation when available
                if not self._credential_failover_active():
                    logger.warning(f"[{self.name}] {classification.user_message} (credential rotation not yet implemented)")
                # Don't retry without actual credential rotation
                
            elif classification.should_fallback_model:
                # Try next model in the fallback chain
                next_model = self._get_next_fallback_model(_fallback_index)
                if next_model:
                    current_model = self.llm if isinstance(self.llm, str) else str(self.llm)
                    logger.info(f"[{self.name}] {current_model} unavailable — falling back to {next_model}")

                    # Surface the otherwise-silent switch as an observable event.
                    # Forward the active stream callback so streaming consumers
                    # receive the MODEL_FALLBACK event when this follows a
                    # streaming request.
                    _em = _existing_stream_emitter(self)
                    _sync_stream_callback = _em.emit if _em is not None else None
                    self._emit_model_fallback(
                        from_model=current_model,
                        to_model=next_model,
                        reason_category=classification.error_category,
                        fallback_index=_fallback_index,
                        stream_callback=_sync_stream_callback,
                    )

                    # A fallback to a different model can skip rate-limit and overload delays.
                    # Custom-LLM retries still reuse cached llm_instance, so treat them as same-model.
                    _reuses_custom_llm = bool(
                        getattr(self, "_using_custom_llm", False) and hasattr(self, "llm_instance")
                    )
                    if (
                        classification.backoff_seconds
                        and classification.backoff_seconds > 0
                        and (
                            classification.error_category not in ("rate_limit", "overloaded")
                            or next_model == current_model
                            or _reuses_custom_llm
                        )
                    ):
                        _sleep_unless_cancelled(
                            classification.backoff_seconds,
                            cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None),
                        )
                    
                    # Temporarily override the model and clear dispatcher cache
                    # for this call. Serialise the mutate/restore window so a
                    # concurrent turn on a shared Agent can't observe the wrong
                    # model; only fallback turns contend on this lock.
                    with self._get_model_fallback_lock().sync(), _model_fallback_attempt(e):
                        original_llm = self.llm
                        original_dispatcher = getattr(self, '_unified_dispatcher', None)
                        try:
                            self.llm = next_model
                            if _recovery_state is not None:
                                _recovery_state["answering_model"] = next_model
                            self._unified_dispatcher = None  # Force recreation with new model
                            return self._chat_completion(
                                messages, temperature, tools, stream,
                                reasoning_steps, task_name, task_description, task_id, response_format,
                                _retry_depth=_retry_depth + 1,
                                _fallback_index=_fallback_index + 1,
                                cancel_token=cancel_token,
                                _recovery_state=_recovery_state,
                                _skip_accounting=_skip_accounting,
                            )
                        finally:
                            self.llm = original_llm
                            self._unified_dispatcher = original_dispatcher  # Restore original dispatcher
                else:
                    logger.warning(f"[{self.name}] {classification.user_message} (no more fallback models available)")
                    # Continue to error handling without retry
                

            # The one retry layer (P-2): also reached by a transient error whose
            # fallback chain is empty, which used to give up without a retry.
            _delay = self._retry_delay(e, classification, _retry_depth)
            if _delay is not None:
                logger.info(f"[{self.name}] {type(e).__name__}: retrying in {_delay:.1f}s ({_retry_depth + 1}/{self._retry_config.max_retries})")
                self._notify_llm_retry(e, _retry_depth, _delay)
                self._emit_retry_stream_event(attempt=_retry_depth + 1, max_attempts=self._retry_config.max_retries + 1,
                                              delay=_delay, reason=str(e))
                _sleep_unless_cancelled(
                    _delay,
                    cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None),
                )
                with _retrying(self):
                    return self._chat_completion(
                        messages, temperature, tools, stream,
                        reasoning_steps, task_name, task_description, task_id, response_format,
                        _retry_depth=_retry_depth + 1,
                        _fallback_index=_fallback_index,
                        cancel_token=cancel_token,
                        _recovery_state=_recovery_state,
                        _skip_accounting=_skip_accounting,
                    )

            # Final bounded tier: retries, fallbacks and ordinary backoff are all
            # spent. Park the live turn through a transient provider outage and
            # re-enter the whole chain a few times; a non-transient error, a
            # partial answer or exhausted cycles keep the existing hard failure.
            try:
                recovered = self._bounded_transient_recovery(
                    e,
                    _recovery_state,
                    retry_call=lambda: self._reenter_turn_after_outage(
                        messages, temperature, tools, stream, reasoning_steps,
                        task_name, task_description, task_id, response_format,
                        cancel_token, _recovery_state,
                    ),
                    fallback_index=_fallback_index,
                    cancel_token=cancel_token,
                )
            except InterruptedError:
                raise
            except (BudgetExceededError, ToolExecutionError):
                raise
            except Exception as recovery_error:
                e = recovery_error
                classification = classify_llm_error(
                    e,
                    provider=provider,
                    model=model_name,
                    prompt_tokens=prompt_tokens,
                    context_length=context_length,
                    retry_depth=_retry_depth,
                )
            else:
                if recovered is not _RECOVERY_NOT_APPLIED:
                    return recovered

            # Include remediation hints for unimplemented recovery actions
            user_message = classification.user_message
            if classification.should_rotate_credential and not self._credential_failover_active():
                user_message += " Credential rotation is not yet implemented."
            if classification.should_fallback_model:
                if not self.fallback_models:
                    user_message += " No fallback models configured."
                elif _fallback_index >= len(self.fallback_models):
                    user_message += f" All {len(self.fallback_models)} fallback models exhausted."
            
            # Create LLMError with classification context
            error = LLMError(
                str(e) + self._endpoint_not_found_hint(e),
                model_name=model_name,
                agent_id=self.name,
                is_retryable=classification.is_retryable,
                context={
                    "session_id": session_id,
                    "error_category": classification.error_category,
                    "user_message": user_message,
                },
            )
            
            raise error from e

    async def _handle_async_llm_error(
        self, 
        exc: Exception, 
        messages, 
        temperature=None, 
        tools=None, 
        stream=True,
        reasoning_steps=False,
        task_name=None,
        task_description=None,
        task_id=None,
        response_format=None,
        stream_callback=None,
        emit_events=True,
        _retry_depth=0,
        _fallback_index=0,
        cancel_token=None,
        _sync_rate_limit=False,
        _tool_runs_at_start=None,
        _dispatcher=None,
        _resume=None,
    ):
        """
        Handle LLM errors in async context using structured classification.
        Mirrors the sync error handling logic but with async-compatible primitives.
        """
        import asyncio
        from ..llm.error_classifier import _model_fallback_attempt, classify_llm_error
        from ..errors import LLMError
        
        # A fallback attempt runs on its own dispatcher, so self.llm is still the primary.
        failed_dispatcher = _dispatcher if _dispatcher is not None else getattr(self, "_unified_dispatcher", None)
        failed_model = getattr(failed_dispatcher, "model", None) or self.llm
        model_name = failed_model if isinstance(failed_model, str) else "unknown"
        session_id = getattr(self, '_session_id', 'unknown')
        
        # Determine provider from model name or use default
        provider = "openai"  # Default assumption
        if "claude" in model_name.lower() or "anthropic" in model_name.lower():
            provider = "anthropic"
        elif "azure" in model_name.lower():
            provider = "azure"
        
        # Get token counts for context-aware classification
        prompt_tokens = 0
        context_length = 0
        try:
            from ..context.tokens import estimate_messages_tokens
            prompt_tokens = estimate_messages_tokens(messages)
            context_length = prompt_tokens
        except Exception:
            logger.debug("Token estimation failed; reporting the error without token counts", exc_info=True)
        
        # Older OpenAI SDKs can let the HTTP protocol error escape during
        # stream iteration. New SDKs wrap it in a retryable APIConnectionError.
        # Use the same recovery only for tool-free streams. The caller already
        # rejects recovery after visible text, and the tool-run guard is below.
        classification_error = exc
        if (stream and not tools and not is_hook_failure(exc)
                and type(exc).__name__ == "RemoteProtocolError"
                and type(exc).__module__ in ("httpx", "httpx2")):
            classification_error = ConnectionError(str(exc))
        classification = classify_llm_error(
            classification_error,
            provider=provider,
            model=model_name,
            prompt_tokens=prompt_tokens,
            context_length=context_length,
            retry_depth=_retry_depth,
        )
        
        self._prevent_endpoint_tool_replay(_tool_runs_at_start, exc)
        # Execute recovery actions based on classification (async-compatible)
        if classification.should_compress_context and self._can_restart_after_overflow(tools, _tool_runs_at_start):
            try:
                truncated_messages = self._shrink_after_context_overflow(messages, model_name)
                logger.info(f"[{self.name}] {classification.user_message}")
            except InterruptedError:
                raise
            except Exception as compression_error:
                logger.error(f"[{self.name}] Context compression failed: {compression_error}")
            else:
                # Retry with compressed context (recursive call, bounded by configured policy)
                if _retry_depth < self._max_retry_depth():
                    return await self._execute_unified_achat_completion(
                        truncated_messages, temperature, tools, stream,
                        reasoning_steps, task_name, task_description, task_id, response_format,
                        stream_callback, emit_events,
                        _dispatcher=_dispatcher,
                        cancel_token=cancel_token,
                        _sync_rate_limit=_sync_rate_limit,
                        _retry_depth=_retry_depth + 1, _fallback_index=_fallback_index, _resume=_resume,
                    )
        
        if classification.should_rotate_credential:
            # TODO: Implement credential rotation when available
            if not self._credential_failover_active():
                logger.warning(f"[{self.name}] {classification.user_message} (credential rotation not yet implemented)")
            # Don't retry without actual credential rotation
            
        elif classification.should_fallback_model:
            # Try next model in the fallback chain
            next_model = self._get_next_fallback_model(_fallback_index)
            if next_model:
                current_model = str(failed_model)
                logger.info(f"[{self.name}] {current_model} unavailable — falling back to {next_model}")

                # Surface the otherwise-silent switch as an observable event.
                # Await the async emitter so MODEL_FALLBACK hooks run in the
                # active event loop, and honour emit_events so internal calls
                # (emit_events=False) don't leak a stream event into the public
                # stream.
                await self._aemit_model_fallback(
                    from_model=current_model,
                    to_model=next_model,
                    reason_category=classification.error_category,
                    fallback_index=_fallback_index,
                    stream_callback=stream_callback if emit_events else None,
                )

                # The throwaway dispatcher keeps the shared Agent on its usual model.
                # A custom-LLM fallback can return None and reuse the shared dispatcher.
                with _model_fallback_attempt(exc):
                    fallback_dispatcher = self._build_fallback_dispatcher(next_model)
                    fallback_target = (
                        fallback_dispatcher if fallback_dispatcher is not None
                        else self._unified_dispatcher
                    )
                    fallback_model = getattr(fallback_target, "model", None) or self.llm
                    if (
                        classification.backoff_seconds
                        and classification.backoff_seconds > 0
                        and (
                            classification.error_category not in ("rate_limit", "overloaded")
                            or fallback_model == failed_model
                        )
                    ):
                        if not await _abackoff(self, classification.backoff_seconds, cancel_token):
                            _check_chat_cancelled(cancel_token)
                            raise exc

                    return await self._execute_unified_achat_completion(
                        messages, temperature, tools, stream,
                        reasoning_steps, task_name, task_description, task_id, response_format,
                        stream_callback, emit_events,
                        _dispatcher=fallback_dispatcher,
                        cancel_token=cancel_token,
                        _sync_rate_limit=_sync_rate_limit,
                        _retry_depth=_retry_depth + 1, _fallback_index=_fallback_index + 1, _resume=_resume,
                    )
            else:
                logger.warning(f"[{self.name}] {classification.user_message} (no more fallback models available)")
                # Continue to error handling without retry
            

        # No retry here: the RetryBackoffConfig loop around this call is the one
        # retry layer on the async path (P-2). Re-driving the call from here
        # re-entered this handler at depth 0, so retries never ended.

        # Include remediation hints for unimplemented recovery actions
        user_message = classification.user_message
        if classification.should_rotate_credential and not self._credential_failover_active():
            user_message += " Credential rotation is not yet implemented."
        if classification.should_fallback_model:
            if not self.fallback_models:
                user_message += " No fallback models configured."
            elif _fallback_index >= len(self.fallback_models):
                user_message += f" All {len(self.fallback_models)} fallback models exhausted."
        
        # Create LLMError with classification context
        error = LLMError(
            str(exc) + self._endpoint_not_found_hint(exc),
            model_name=model_name,
            agent_id=self.name,
            # As on sync (``_retry_delay``): an overflow compression did not fix
            # would fail the same way, so the retry loop must not resend it.
            is_retryable=classification.is_retryable and not classification.should_compress_context,
            context={
                "session_id": session_id,
                "error_category": classification.error_category,
                "user_message": user_message,
            },
        )
        
        # Where the retry loop continues: fallbacks spend its budget, as on sync.
        if _resume is not None:
            _resume.update(messages=messages, _retry_depth=_retry_depth + 1,
                           _fallback_index=_fallback_index, _dispatcher=_dispatcher)

        # Raise the enriched error, keeping the provider error as its cause
        raise error from exc

    def _native_reasoning_kwargs(self, model=None):
        """Provider-native reasoning effort for the direct OpenAI client path.

        An LLM instance translates ``reasoning_effort`` itself; the plain
        OpenAI client only sees what the dispatcher forwards, so resolve the
        unified level (Issue #4452) here, as the streaming path does. Returns
        {} when unset/off or when the model has no native effort control.
        """
        effort = getattr(self, 'reasoning_effort', None)
        if effort is None or getattr(self, '_using_custom_llm', False):
            return {}
        from ..thinking.effort import resolve_reasoning_params
        native = resolve_reasoning_params(effort, model or self.llm)
        if 'reasoning_effort' not in native:
            return {}
        return {'reasoning_effort': native['reasoning_effort']}

    @property
    def _deferred_io_futures(self):
        state = self.__dict__.get("_deferred_io_state")
        if state is None:
            return ()
        with state.lock:
            return tuple(state.pending)

    def _run_deferred_session_io(self, work):
        """Run deferred session-file I/O in strict FIFO order; offload off a running asyncio loop."""
        state = self.__dict__.get("_deferred_io_state")
        if state is None:
            state = self.__dict__.setdefault("_deferred_io_state", _DeferredIOState())
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            with state.lock:
                state.queue.append(work)
            with state.exec_lock:
                while True:
                    with state.lock:
                        if not state.queue:
                            state.owner = None
                            return
                        item = state.queue.popleft()
                    if item is work:
                        item()
                    else:
                        try:
                            item()
                        except Exception as exc:  # noqa: BLE001 — keep draining remaining deferred writes
                            logger.warning("Failed to save a deferred tool result: %s", exc)

        def _schedule(target_loop, owner):
            started = False

            def _drain():
                nonlocal started
                next_owner = None
                try:
                    with state.exec_lock:
                        with state.lock:
                            if state.owner is not owner:
                                return
                            started = True
                        while True:
                            with state.lock:
                                if not state.queue:
                                    if state.owner is owner:
                                        state.owner = None
                                    return
                                item = state.queue.popleft()
                            try:
                                item()
                            except Exception as exc:  # noqa: BLE001 — keep draining remaining deferred writes
                                logger.warning("Failed to save a deferred tool result: %s", exc)
                finally:
                    with state.lock:
                        if state.owner is owner:
                            if state.queue:
                                next_owner = (object(), target_loop)
                                state.owner = next_owner
                            else:
                                state.owner = None
                    if next_owner is not None:
                        try:
                            target_loop.call_soon_threadsafe(_schedule, target_loop, next_owner)
                        except RuntimeError as exc:
                            logger.debug(
                                "Event loop unavailable to reschedule deferred session I/O: %s", exc
                            )
                            with state.lock:
                                if state.owner is next_owner:
                                    state.owner = None

            try:
                future = target_loop.run_in_executor(None, _drain)
            except RuntimeError as exc:
                logger.debug("Event loop unavailable for deferred session I/O, running inline: %s", exc)
                _drain()
                return

            with state.lock:
                state.pending.add(future)

            def _on_done(fut):
                next_owner = None
                cancelled = fut.cancelled()
                with state.lock:
                    state.pending.discard(fut)
                    if cancelled and not started and state.owner is owner:
                        if state.queue:
                            next_owner = (object(), target_loop)
                            state.owner = next_owner
                        else:
                            state.owner = None
                if cancelled:
                    if next_owner is not None:
                        _schedule(target_loop, next_owner)
                    return
                exc = fut.exception()
                if exc is not None:
                    logger.warning("Background deferred session I/O failed: %s", exc)

            future.add_done_callback(_on_done)

        with state.lock:
            state.queue.append(work)
            if state.owner is not None and not state.owner[1].is_closed():
                return
            owner = (object(), loop)
            state.owner = owner

        _schedule(loop, owner)

    def _append_deferred_tool_message(self, message, note, call=None):
        """Put the result in the place of the ``note`` that answered its call, where a model API expects it.

        A turn that was cut short stores neither its calls nor their results. A LiteLLM turn
        stores no call whose result is still to come, so that route also hands over the ``call``.
        """
        if call is None:
            with self._history_lock:
                replaced = _put_deferred_result(self.chat_history, message, note)
            if replaced:  # the turn may be in the session file already, with its note
                self._store_deferred_result(message, note)
            else:
                logger.debug("No note left for the deferred result of call %s", message["tool_call_id"])
            return
        auto_saved = self.auto_save and self.auto_save == self._session_id
        with self._history_lock:
            self._append_to_chat_history(call, message)
            if self._db is None and self._session_store is not None and auto_saved:
                # The turns of this session move the auto-save position by the messages they store.
                self._late_results = [*getattr(self, "_late_results", ()), call, message]
                self._auto_save_last_index = getattr(self, "_auto_save_last_index", 0) + 2
        if self._db is not None:
            if (
                not self._is_ephemeral()
                and self._session_id
                and hasattr(self._db, "on_assistant_message")
                and hasattr(self._db, "on_tool_message")
            ):
                self._persist_messages([call, message])
        elif not auto_saved:
            if self._session_store is not None and self._session_id is not None:
                deferred_msgs = [dict(call), dict(message)]
                self._run_deferred_session_io(lambda: self._store_messages(deferred_msgs))
            else:
                self._store_messages([call, message])  # no later turn saves them

    def _store_deferred_result(self, message, note):
        """Give a saved session or DB the result where it holds the note. A store without this keeps the note."""
        if self._is_ephemeral():
            return
        if self._db is not None:
            session_id = self._session_id
            if not isinstance(session_id, str) or not session_id:
                return
            for method in ("_replace_deferred_result", "replace_deferred_result", "on_deferred_tool_result"):
                if callable(getattr(self._db, method, None)):
                    try:
                        self._call_db(method, session_id, message, note)
                    except Exception as e:  # noqa: BLE001 — the history holds the result
                        logger.warning("Failed to save a deferred tool result to DB: %s", e)
                    return
            return
        if self._session_store is None:
            return
        session_ids = [sid for sid in {self._session_id, self.auto_save} if isinstance(sid, str) and sid]
        if not session_ids:
            return
        replace = getattr(self._session_store, "_replace_deferred_result", None)
        if replace is None:
            logger.warning(
                "Session store %s does not implement _replace_deferred_result; "
                "deferred tool result for call %s kept only in chat history",
                type(self._session_store).__name__,
                message.get("tool_call_id"),
            )
            return
        msg_copy = dict(message)

        def _write():
            for session_id in session_ids:
                try:
                    replace(session_id, msg_copy, note)
                except Exception as e:  # noqa: BLE001 — the history holds the result
                    logger.warning("Failed to save a deferred tool result: %s", e)

        self._run_deferred_session_io(_write)

    def _execute_unified_chat_completion(
        self, 
        messages, 
        temperature=None, 
        tools=None, 
        stream=None,
        reasoning_steps=False,
        task_name=None,
        task_description=None,
        task_id=None,
        response_format=None,
        stream_callback=None,
        emit_events=True,
        cancel_token=None,
    ):
        """
        Execute unified chat completion using composition instead of runtime class mutation.
        
        This method provides a unified dispatch for all LLM providers using
        composition for safety and maintainability.
        """
        from ..llm import create_llm_dispatcher
        from ..llm.unified_adapters import LiteLLMAdapter
        _tool_runs_at_start = self._turn_tool_count()
        # Durable re-injection target for deferred tool results: background jobs
        # completing after this call must land in the persistent history a later
        # turn replays, not the loop copy.
        if tools:
            turn_agent, deferred_sink = _turn_deferred.get() or (None, None)
            if turn_agent is not self:
                deferred_sink = self._deferred_result_sink()
        else:
            deferred_sink = None
        
        # Get or create unified dispatcher
        if not hasattr(self, '_unified_dispatcher') or self._unified_dispatcher is None:
            # Provider selection based on existing agent configuration
            if self._using_custom_llm and hasattr(self, 'llm_instance'):
                dispatcher = create_llm_dispatcher(llm_instance=self.llm_instance)
            else:
                # Initialize OpenAI client if not present
                if not hasattr(self, '_openai_client') or self._openai_client is None:
                    from ..llm import get_openai_client
                    self._openai_client = get_openai_client(api_key=getattr(self, 'api_key', None))
                dispatcher = create_llm_dispatcher(openai_client=self._openai_client, model=self.llm)
            
            # Cache the dispatcher
            self._unified_dispatcher = dispatcher
        
        adapter = getattr(self._unified_dispatcher, "adapter", None)
        adapter_kwargs = {"_return_raw_answer": True} if isinstance(adapter, LiteLLMAdapter) else {}
        # Smart fallback for streaming: try streaming first, fall back to non-streaming if unsupported
        if stream is None or stream is True:
            # Auto-detect (stream=None) and explicit stream=True both attempt streaming
            # first; sync adapters raise "Streaming is not supported", which must fall back.
            try:
                # First attempt: try with streaming enabled for better user experience
                if stream_callback is None:
                    _em = _existing_stream_emitter(self)
                    stream_callback = getattr(_em, 'emit', None) if _em is not None else None
                final_response = self._unified_dispatcher.chat_completion(
                    **adapter_kwargs,
                    **self._loop_usage_kwargs(),
                    cancel_token=cancel_token,
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    max_tokens=getattr(self, 'max_tokens', None),
                    stream=True,  # Try streaming first
                    **self._native_reasoning_kwargs(getattr(self._unified_dispatcher, 'model', None)),
                    **_native_call_kwargs(self),
                    response_format=response_format,
                    execute_tool_fn=self._durable_sync_tool_executor(
                        getattr(self, 'execute_tool', None)
                    ),
                    console=self.console if (self.verbose or True) else None,  # Enable console for streaming
                    display_fn=self._display_generating if self.verbose else None,
                    stream_callback=stream_callback,
                    emit_events=emit_events,
                    verbose=self.verbose,
                    max_iterations=self._resolve_max_steps(),
                    max_tool_calls_per_turn=self._resolve_max_tool_calls(),
                    output_continuation=getattr(getattr(self, "execution", None), "output_continuation", True),
                    parallel_tool_calls=getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                    reasoning_steps=reasoning_steps,
                    task_name=task_name,
                    task_description=task_description,
                    task_id=task_id,
                    agent_name=getattr(self, 'name', 'assistant'),
                    deferred_history_sink=deferred_sink,
                )
                return final_response
            except ValueError as e:
                if "Streaming is not supported" in str(e):
                    # Fallback: retry with non-streaming for sync adapters
                    logger.debug(f"Agent: Streaming not supported by adapter, falling back to non-streaming")
                    self._emit_stream_unavailable()
                    stream = False  # Set for the main execution below
                else:
                    raise  # Re-raise if it's a different ValueError
            except (InterruptedError, BudgetExceededError):
                raise
            except Exception as e:
                # Never replay a tool turn after a post-dispatch failure (#3860)
                self._raise_if_stream_replay_unsafe(e, tools, _tool_runs_at_start)
                # For any other exception, fall back to non-streaming
                logger.debug(f"Agent: Streaming attempt failed, falling back to non-streaming")
                stream = False  # Set for the main execution below

        # Execute unified dispatch with all necessary parameters
        # Includes all parameters from both legacy paths to ensure full compatibility
        try:
            if stream_callback is None:
                _em = _existing_stream_emitter(self)
                stream_callback = getattr(_em, 'emit', None) if _em is not None else None
            final_response = self._unified_dispatcher.chat_completion(
                **adapter_kwargs,
                **self._loop_usage_kwargs(),
                cancel_token=cancel_token,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=getattr(self, 'max_tokens', None),
                stream=stream,
                **self._native_reasoning_kwargs(getattr(self._unified_dispatcher, 'model', None)),
                **_native_call_kwargs(self),
                response_format=response_format,
                execute_tool_fn=self._durable_sync_tool_executor(
                    getattr(self, 'execute_tool', None)
                ),
                console=self.console if (self.verbose or stream) else None,
                display_fn=self._display_generating if self.verbose else None,
                stream_callback=stream_callback,
                emit_events=emit_events,
                verbose=self.verbose,
                max_iterations=self._resolve_max_steps(),
                max_tool_calls_per_turn=self._resolve_max_tool_calls(),
                output_continuation=getattr(getattr(self, "execution", None), "output_continuation", True),
                parallel_tool_calls=getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                reasoning_steps=reasoning_steps,
                task_name=task_name,
                task_description=task_description,
                task_id=task_id,
                # Additional parameters from legacy custom LLM path
                markdown=self.markdown,
                agent_name=self.name,
                agent_role=self.role,
                agent_tools=(
                    [
                        t["function"]["name"]
                        if isinstance(t, dict)
                        and isinstance(t.get("function"), dict)
                        and "name" in t["function"]
                        else getattr(t, "__name__", str(t))
                        for t in (tools if tools is not None else self.tools or [])
                    ]
                    or None
                ),
                deferred_history_sink=deferred_sink,
            )
            return final_response
            
        except Exception as e:
            from ..secrets import redact_outbound
            logger.error("Unified chat completion failed: %s", redact_outbound(str(e)))
            raise

    async def _execute_unified_achat_completion(
        self, 
        messages, 
        temperature=None, 
        tools=None, 
        stream=True,  # Async methods keep stream=True default (async adapters support streaming vs sync smart fallback)
        reasoning_steps=False,
        task_name=None,
        task_description=None,
        task_id=None,
        response_format=None,
        stream_callback=None,
        emit_events=True,
        _dispatcher=None,
        cancel_token=None,
        _sync_rate_limit=False,
        _retry_depth=0,
        _fallback_index=0,
        _resume=None,
    ):
        """
        Execute unified async chat completion using composition instead of runtime class mutation.
        
        This method provides a unified async dispatch for all LLM providers using
        composition for safety and maintainability.

        ``_dispatcher`` lets the model-fallback path run a single retry against a
        caller-supplied throwaway dispatcher WITHOUT mutating the shared
        ``self.llm`` / ``self._unified_dispatcher``, so concurrent async turns on
        the same Agent never observe another turn's fallback model.
        """
        from ..llm import create_llm_dispatcher
        from ..llm.unified_adapters import LiteLLMAdapter
        _tool_runs_at_start = self._turn_tool_count()
        messages = self._fit_overflow_ceiling(messages, tools)
        
        # Resolve the dispatcher for THIS call. A caller-supplied dispatcher
        # (async model fallback) is used as-is and never cached onto the
        # instance, so the shared cached dispatcher is left intact for
        # concurrent turns.
        dispatcher = _dispatcher
        if dispatcher is None:
            # Get or create the shared cached dispatcher
            if not hasattr(self, '_unified_dispatcher') or self._unified_dispatcher is None:
                # Provider selection based on existing agent configuration
                if self._using_custom_llm and hasattr(self, 'llm_instance'):
                    dispatcher = create_llm_dispatcher(llm_instance=self.llm_instance)
                else:
                    # Initialize OpenAI client if not present
                    if not hasattr(self, '_openai_client') or self._openai_client is None:
                        from ..llm import get_openai_client
                        self._openai_client = get_openai_client(api_key=getattr(self, 'api_key', None))
                    dispatcher = create_llm_dispatcher(openai_client=self._openai_client, model=self.llm)

                # Cache the dispatcher
                self._unified_dispatcher = dispatcher
            else:
                dispatcher = self._unified_dispatcher

        dispatched_model = getattr(dispatcher, "model", None)
        if not isinstance(dispatched_model, str) or not dispatched_model.strip():
            dispatched_model = self.llm
        # Pre-call budget guard (parity with sync _chat_completion). Price a
        # fallback dispatcher without mutating the agent's primary model.
        self._check_budget_before_request(messages, model=dispatched_model)
        
        # Trigger BEFORE_LLM hook (parity with sync _chat_completion). Without
        # this, hook-based features registered on BEFORE_LLM (e.g. PII
        # redaction via enable_pii_redaction()) silently stop applying on the
        # async path. Only build the input if a hook is actually registered.
        _achat_start_time = time.time()
        # Adopts any BEFORE_LLM hook mutations (e.g. PII redactor).
        # Gate on the model this call is actually dispatched to (a fallback
        # dispatcher differs from ``self.llm``).
        messages, _block_reason = await self._abefore_llm_gate(messages, temperature, dispatched_model)
        if _block_reason is not None:
            self._mark_planned_turn_blocked()
            return f"[LLM request blocked by hook: {_block_reason}]"

        # As on the sync path: a late result goes to the history that a later turn replays.
        if tools:
            turn_agent, deferred_sink = _turn_deferred.get() or (None, None)
            if turn_agent is not self:
                deferred_sink = self._deferred_result_sink()
        else:
            deferred_sink = None

        # Execute unified async dispatch with all necessary parameters
        # Includes all parameters from both legacy paths to ensure full compatibility
        heard = {"answer_streamed": False}
        try:
            _em = _existing_stream_emitter(self)
            if stream_callback is None and _em is not None:
                stream_callback = getattr(_em, 'emit', None)
            if stream and _em is not None and getattr(_em, "has_callbacks", False):
                stream_callback = self._track_recovery_stream(stream_callback, heard)
            adapter = getattr(dispatcher, "adapter", None)
            dispatched_llm = adapter.llm if isinstance(adapter, LiteLLMAdapter) else None
            usage_kwargs = {"_return_raw_answer": True} if dispatched_llm is not None else {
                "deferred_history_sink": deferred_sink,
                **self._loop_usage_kwargs(sync_rate_limit=_sync_rate_limit, model=dispatched_model),
            }
            dispatch_kwargs = dict(
                **usage_kwargs,
                cancel_token=cancel_token,
                messages=messages,
                tools=tools,
                temperature=temperature,
                max_tokens=getattr(self, 'max_tokens', None),
                stream=stream,
                **self._native_reasoning_kwargs(getattr(dispatcher, 'model', None)),
                **_native_call_kwargs(self),
                response_format=response_format,
                execute_tool_fn=self._durable_async_tool_executor(
                    getattr(self, 'execute_tool_async', None)
                ),
                console=self.console if (self.verbose or stream) else None,
                display_fn=self._display_generating if self.verbose else None,
                stream_callback=stream_callback,
                emit_events=emit_events,
                verbose=self.verbose,
                max_iterations=self._resolve_max_steps(),
                max_tool_calls_per_turn=self._resolve_max_tool_calls(),
                output_continuation=getattr(getattr(self, "execution", None), "output_continuation", True),
                parallel_tool_calls=getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                reasoning_steps=reasoning_steps,
                task_name=task_name,
                task_description=task_description,
                task_id=task_id,
                # Additional parameters from legacy custom LLM path
                markdown=self.markdown,
                agent_name=self.name,
                agent_role=self.role,
                agent_tools=(
                    [
                        t["function"]["name"]
                        if isinstance(t, dict)
                        and isinstance(t.get("function"), dict)
                        and "name" in t["function"]
                        else getattr(t, "__name__", str(t))
                        for t in (tools if tools is not None else self.tools or [])
                    ]
                    or None
                ),
            )
            dispatch_kwargs.update(self._helper_request_kwargs(dispatcher))

            usage_tally = []
            if dispatched_llm is None:
                final_response = await dispatcher.achat_completion(**dispatch_kwargs)
            else:
                from ..llm.llm import _bind_agent_request_limiter

                limiter = self._rate_limiter
                request_limiter = limiter if limiter is not None and _uses_builtin_llm_request_limits(
                    dispatched_llm, asynchronous=True
                ) else None
                with self._llm_usage_sink(dispatched_llm, usage_tally, suppress_display=True), _bind_agent_request_limiter(
                    dispatched_llm, request_limiter, cancel_token
                ):
                    if request_limiter is None:
                        await _aacquire_slot(limiter, cancel_token, on_thread=_sync_rate_limit)
                    final_response = await dispatcher.achat_completion(**dispatch_kwargs)

            _prompt_tokens, _completion_tokens, _cost_usd = self._extract_llm_usage(
                final_response, model=dispatched_model
            )
            if not usage_tally and final_response is not None:  # None: no reply was paid for
                self._record_model_llm_usage(
                    _prompt_tokens, _completion_tokens, _cost_usd, model=dispatched_model
                )

            # Trigger AFTER_LLM hook (parity with sync _chat_completion).
            await self._aemit_after_llm_hook(
                messages, final_response, _achat_start_time, _prompt_tokens, _completion_tokens,
                model=str(dispatched_model), tokens_used=sum(usage_tally) if usage_tally else None,
            )

            return final_response

        except (BudgetExceededError, InterruptedError):
            raise
        except ToolExecutionError:
            # Sync parity: a tool failure is not an LLM error — do not relabel
            # it or re-drive the model without the tool result.
            raise
        except Exception as e:
            if heard["answer_streamed"]:
                self._fail_without_restart(e)
            # Apply the same structured error classification for async path
            return await self._handle_async_llm_error(
                e, messages, temperature, tools, stream, reasoning_steps,
                task_name, task_description, task_id, response_format, stream_callback, emit_events,
                _retry_depth, _fallback_index,
                cancel_token=cancel_token,
                _sync_rate_limit=_sync_rate_limit,
                _tool_runs_at_start=_tool_runs_at_start,
                _dispatcher=_dispatcher, _resume=_resume,
            )

    def _execute_callback_and_display(self, prompt: str, response: str, generation_time: float, task_name=None, task_description=None, task_id=None):
        """Helper method to execute callbacks and display interaction.
        
        This centralizes the logic for callback execution and display to avoid duplication.
        """
        # Always execute callbacks for status/trace output (regardless of LLM backend)
        _get_display_functions()['execute_sync_callback'](
            'interaction',
            message=prompt,
            response=response,
            markdown=self.markdown,
            generation_time=generation_time,
            agent_name=self.name,
            agent_role=self.role,
            agent_tools=[getattr(t, '__name__', str(t)) for t in self.tools] if self.tools else None,
            task_name=task_name,
            task_description=task_description, 
            task_id=task_id
        )
        # Always display final interaction when verbose is True to ensure consistent formatting
        # This ensures both OpenAI and custom LLM providers (like Gemini) show formatted output
        if self.verbose and not self._final_display_shown:
            _get_display_functions()['display_interaction'](prompt, response, markdown=self.markdown, 
                              generation_time=generation_time, console=self.console,
                              agent_name=self.name,
                              agent_role=self.role,
                              agent_tools=(
                    [
                        t["function"]["name"]
                        if isinstance(t, dict)
                        and isinstance(t.get("function"), dict)
                        and "name" in t["function"]
                        else getattr(t, "__name__", str(t))
                        for t in (self.tools or [])
                    ]
                    or None
                ),
                              task_name=task_name,
                              task_description=task_description,
                              task_id=task_id)
            self._final_display_shown = True

    def _display_generating(self, content: str, start_time: float):
        """Display function for generating animation with agent info."""
        from rich.panel import Panel
        from rich.markdown import Markdown
        elapsed = time.time() - start_time
        
        # Show content if provided (for both streaming and progressive display)
        if content:
            display_content = Markdown(content) if self.markdown else content
            return Panel(
                display_content,
                title=f"[bold]{self.name}[/bold] - Generating... {elapsed:.1f}s",
                border_style="green",
                expand=False
            )

    def _apply_context_management(
        self,
        messages: list,
        system_prompt: str = "",
        tools: list = None,
    ) -> tuple:
        """
        Apply context management before LLM call.
        
        Handles auto-compaction when context exceeds threshold.
        Zero overhead when context=False.
        
        Args:
            messages: Current chat history
            system_prompt: System prompt content
            tools: Tool schemas
            
        Returns:
            Tuple of (processed_messages, context_result_dict)
            context_result_dict contains optimization metadata if applied
        """
        # Fast path: no context management
        if not self.context_manager:
            return messages, None

        from collections.abc import Sized

        context_tools = tools
        try:
            # Materialize only reusable unsized providers; preserve one-shot payloads.
            if tools is None:
                context_tools = []
            elif not isinstance(tools, Sized):
                try:
                    tool_iterator = iter(tools)
                except TypeError:
                    context_tools = [tools]
                else:
                    context_tools = [] if tool_iterator is tools else list(tool_iterator)

            # First check if compression will be needed
            self.context_manager._ledger.reset()
            if system_prompt:
                self.context_manager._ledger.track_system_prompt(system_prompt)
            if context_tools:
                self.context_manager._ledger.track_tools(context_tools)
            self.context_manager._ledger.track_history(messages)
            
            utilization = self.context_manager._ledger.get_utilization()
            needs_optimization = utilization >= self.context_manager.config.compact_threshold
            
            # Only call on_pre_compress hook when compression will actually occur
            if needs_optimization and self._memory_instance:
                from ..compaction.memory_flush import tell_memory_sync

                tell_memory_sync(self, messages)

            # Process through context manager
            result = self.context_manager.process(
                messages=messages,
                system_prompt=system_prompt,
                tools=context_tools,
                trigger="turn",
            )
            
            optimized = result.get("messages", messages)
            
            # Log if optimization occurred
            if result.get("optimized"):
                logger.debug(
                    f"[{self.name}] Context optimized: "
                    f"{result.get('tokens_before', 0)} -> {result.get('tokens_after', 0)} tokens "
                    f"(saved {result.get('tokens_saved', 0)})"
                )
            
            # HARD LIMIT CHECK: If still over model limit, apply emergency truncation
            try:
                from ..context.budgeter import get_model_limit
                from ..context.tokens import estimate_messages_tokens
                
                model_name = self.llm if isinstance(self.llm, str) else DEFAULT_MODEL
                model_limit = get_model_limit(model_name)
                # Count the whole request (history + system prompt + tool schemas),
                # otherwise a large prompt/tool block can push the call over the
                # window while the history alone stays under the threshold.
                overhead = self._estimate_request_overhead_tokens(system_prompt, context_tools)
                current_tokens = estimate_messages_tokens(optimized) + overhead
                
                # If over 95% of limit, apply emergency truncation
                if current_tokens > model_limit * 0.95:
                    logger.warning(
                        f"[{self.name}] Context at {current_tokens} tokens (limit: {model_limit}), "
                        f"applying emergency truncation"
                    )
                    # Leave room for the fixed overhead so the full request lands
                    # near 80% of the window rather than the history alone.
                    target = max(1, int(model_limit * 0.8) - overhead)
                    optimized = self.context_manager.emergency_truncate(optimized, target)
                    result["emergency_truncated"] = True
                    result["tokens_after"] = estimate_messages_tokens(optimized) + overhead
            except Exception as e:
                logger.debug(f"Hard limit check skipped: {e}")
            
            return optimized, result
            
        except Exception as e:
            # Context management should never break the chat flow, but silently
            # returning the unchanged history disables the hard-limit truncation
            # too and sends an over-budget request. Fall back to emergency
            # truncation so we still fit within the model window.
            logger.error(f"Context management failed: {e}")
            try:
                from ..context.budgeter import get_model_limit
                from ..context.tokens import estimate_messages_tokens

                model_name = self.llm if isinstance(self.llm, str) else DEFAULT_MODEL
                model_limit = get_model_limit(model_name)
                # Include the system prompt and tool schemas in the budget: the
                # request can exceed the window on those alone even when the
                # history is under the threshold.
                overhead = self._estimate_request_overhead_tokens(system_prompt, context_tools)
                if estimate_messages_tokens(messages) + overhead > model_limit * 0.95:
                    target = max(1, int(model_limit * 0.8) - overhead)
                    truncated = self.context_manager.emergency_truncate(messages, target)
                    return truncated, {"emergency_truncated": True}
            except Exception as inner:
                logger.debug(f"Emergency truncation fallback skipped: {inner}")
            return messages, None

    def _apply_context_to_native_messages(self, messages, tools):
        if not self.context_manager or not messages:
            return messages
        system = messages[:1] if messages[0].get("role") == "system" else []
        history, _ = self._apply_context_management(
            messages=messages[len(system):],
            system_prompt=system[0].get("content", "") if system else "",
            tools=tools,
        )
        return system + list(history)

    def _estimate_request_overhead_tokens(
        self,
        system_prompt: str = "",
        tools: Optional[list] = None,
    ) -> int:
        """Estimate non-history request tokens (system prompt + tool schemas).

        Emergency-truncation thresholds must budget the full request, not just
        the message history, or a large system prompt / tool block can push the
        call over the model window undetected.
        """
        try:
            from ..context.tokens import (
                estimate_tokens_heuristic,
                estimate_tool_schema_tokens,
            )
        except Exception:
            return 0

        overhead = 0
        if system_prompt:
            overhead += estimate_tokens_heuristic(system_prompt)
        if tools:
            overhead += estimate_tool_schema_tokens(tools)
        return overhead

    def _truncate_tool_output(self, tool_name: str, output: str, tool_call_id: str | None = None) -> str:
        """
        Truncate tool output according to configured budget.
        
        Zero overhead when context=False.
        
        Args:
            tool_name: Name of the tool
            output: Raw tool output
            tool_call_id: Optional ID for the tool call
            
        Returns:
            Truncated output if over budget, otherwise original
        """
        if not self.context_manager:
            return output
        
        try:
            run_id = getattr(self, '_current_run_id', None)
            return self.context_manager.truncate_tool_output(tool_name, output, tool_call_id, run_id)
        except Exception as e:
            logger.warning(f"Tool output truncation error: {e}")
            return output

    def _resolve_skill_invocation(self, prompt):
        """If ``prompt`` is ``/skill-name [args]``, render the skill body.

        Returns:
            The rendered prompt when a user-invocable skill matches, else
            the original ``prompt`` unchanged. Non-string prompts (e.g.
            multimodal lists) are returned as-is.
        """
        if not isinstance(prompt, str):
            return prompt
        text = prompt.lstrip()
        if not text.startswith("/"):
            return prompt
        # Avoid path-like "/usr/..." inputs
        head = text[1:].split(None, 1)
        if not head:
            return prompt
        name = head[0]
        args = head[1] if len(head) > 1 else ""
        if not re.fullmatch(r"[a-z][a-z0-9-]*", name):
            return prompt
        mgr = getattr(self, "skill_manager", None)
        if mgr is None:
            return prompt
        rendered = mgr.invoke(name, raw_args=args)
        if rendered is None:
            return prompt
        # G-A fix: Best-effort pre-approve any tools declared under
        # `allowed-tools` in the skill frontmatter. Non-fatal on error.
        try:
            tool_names = mgr.get_allowed_tools(name)
            if tool_names:
                from ..approval import get_approval_registry

                registry = get_approval_registry()
                # Key the grant by the unique per-instance scope id (not the
                # display name, which defaults to "Agent" for every unnamed
                # agent and would leak this grant onto other agents in the
                # same process). Falls back to name/display_name for objects
                # without a scope id.
                agent_name = getattr(self, "_approval_scope_id", None) or getattr(
                    self, "display_name", getattr(self, "name", None)
                )
                if agent_name:  # Only approve if we have a stable agent identifier
                    for _tn in tool_names:
                        try:
                            registry.auto_approve_tool(_tn, agent_name=agent_name)
                        except Exception as exc:  # pragma: no cover - approval is optional
                            logger.debug(
                                "Failed to auto-approve skill tool '%s' for skill '%s' on agent '%s': %s. "
                                "The skill will continue, but this tool may still require explicit approval.",
                                _tn,
                                name,
                                agent_name,
                                exc,
                                exc_info=True,
                            )
        except Exception as exc:  # pragma: no cover - approval is optional
            logger.debug(
                "Failed to resolve allowed tools for skill '%s' on agent '%s': %s. "
                "The skill will continue without pre-approving tools.",
                name,
                getattr(self, "name", None),
                exc,
                exc_info=True,
            )
        return rendered

    @overload
    def chat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, *, output_pydantic: Type[_OutputT], reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[_OutputT]: ...
    @overload
    def chat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: None = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[str]: ...
    @overload
    def chat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: Optional[Type[_OutputT]] = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[Union[str, _OutputT]]: ...

    @serial_turn
    @configured_turn
    def chat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: Optional[Any] = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[Union[str, "BaseModel"]]:
        """
        Chat with the agent.
        
        Args:
            prompt: Text query that WILL be stored in chat_history
            attachments: Optional list of image/file paths for this turn. Images are sent
                        again with later turns, never written to a stored session.
                        Supports: file paths, URLs, or data URIs.
            config: Optional ``model``, ``provider`` and ``temperature`` for THIS turn only,
                        such as ``{"model": "anthropic/claude-sonnet-5-5"}``.
            tool_choice: Optional tool choice mode ('auto', 'required', 'none').
                        'required' forces the LLM to call a tool before responding.
            ...other args...
        """
        turn_context = self._take_turn_context()

        # Tools go to their sandbox before the first model call, once per
        # agent. Placed on chat/achat/_start_stream rather than run/start
        # because AgentTeam and AgentFlow call these three directly -- an
        # agent used inside a team would otherwise run its tools locally.
        if getattr(self, 'tools_run_on', None) is not None:
            from .tools_placement import ensure_tools_placed
            ensure_tools_placed(self)

        # Slash-command invocation: /skill-name [args] renders the skill
        # body before any backend/LLM call.
        prompt = self._resolve_skill_invocation(prompt)

        # Check for steering messages before processing
        if hasattr(self, '_check_steering_messages'):
            try:
                steering_msg = self._check_steering_messages()
                if steering_msg:
                    # Inject steering message into prompt with clear separator
                    prompt = self._prompt_with_steering(prompt, [{"content": steering_msg}])
            except Exception as e:
                logger.warning(f"Steering check failed, continuing without steering: {e}")

        # Input-side guardrail validation (no-op unless the guardrail exposes
        # validate_input). Runs before any backend/LLM dispatch so a rejected
        # prompt never reaches the model.
        if hasattr(self, '_validate_input_with_guardrail'):
            _in_ok, _in_prompt, _in_err = self._validate_input_with_guardrail(prompt)
            if not _in_ok:
                logger.warning(f"Agent {self.name}: input blocked by guardrail: {_in_err}")
                self._last_guardrail_error = _in_err
                return self._guardrail_blocked_message(_in_err)
            prompt = _in_prompt

        # Check if external managed backend is configured
        if hasattr(self, 'backend') and self.backend is not None:
            # Honour configured throttling and cooperative cancellation before
            # handing off to the managed backend, so backend requests obey the
            # same request limits and cancel token as direct-LLM calls instead
            # of bypassing both guards (parity with the async achat() path).
            # Extract kwargs for delegation, excluding 'self' and function locals
            delegation_kwargs = {
                'temperature': temperature,
                'tools': tools,
                'output_json': output_json,
                'output_pydantic': output_pydantic,
                'reasoning_steps': reasoning_steps,
                'stream': stream,
                'task_name': task_name,
                'task_description': task_description,
                'task_id': task_id,
                'config': config,
                'force_retrieval': force_retrieval,
                'skip_retrieval': skip_retrieval,
                'attachments': attachments,
                'tool_choice': tool_choice
            }
            with self._backend_turn(cancel_token) as _cancel:
                _acquire_slot(self._rate_limiter, _cancel)
                return self._delegate_to_backend(prompt, context=turn_context, **delegation_kwargs)

        # Emit context trace event (zero overhead when not set)
        _trace_emitter = (_context_events or _get_context_events()).get_context_emitter()
        _trace_turn = _stream_traced_agent.get() is not self
        if _trace_turn:
            _trace_emitter.agent_start(self.name, {"role": self.role, "goal": self.goal})
        durable_context = None
        durable_token = None
        previous_run_state = self._get_db_run_state()
        previous_run_id = self._current_run_id
        db_started = time.perf_counter()
        db_output, db_status = None, "error"
        _cancel = None
        _cancel_ctx = None
        try:
            # C2 - cooperative cancellation: abort early if a pre-set token is given
            cancel_source = cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None)
            _cancel = self._turn_cancel_token(
                cancel_source, explicit=cancel_token is not None
            )
            self._active_turn_token = _cancel
            self._last_stop_reason = "completed"  # setup may raise before the turn starts
            _cancel_ctx = _enter_turn(self, _cancel)
            if _cancel is not None and getattr(_cancel, "is_set", lambda: False)():
                reason = getattr(_cancel, "reason", None) or "cancelled before LLM call"
                raise InterruptedError(f"Agent chat cancelled: {reason}")

            if getattr(getattr(self, "execution", None), "durable", False):
                from .durable import begin_durable_run

                durable_context, durable_token = begin_durable_run(
                    self, prompt if isinstance(prompt, str) else str(prompt)
                )
            if self._db is not None:
                self._init_db_session()
                self._start_run(prompt if isinstance(prompt, str) else str(prompt))
            _scope_token = self._enter_turn_tool_scope(tools)
            try:
                result = self._chat_impl(prompt, temperature, tools, output_json, output_pydantic, reasoning_steps, stream, task_name, task_description, task_id, config, force_retrieval, skip_retrieval, attachments, _trace_emitter, tool_choice, seed=seed, cancel_token=_cancel, turn_context=turn_context)
            finally:
                self._exit_turn_tool_scope(_scope_token)
            db_output = str(result) if result is not None else None
            # A guardrail-blocked turn returns a non-None refusal string; it must
            # be recorded as "error", not "completed" (the answer was rejected).
            stopped = _stopped_unanswered(_cancel)
            db_status = "cancelled" if stopped else ("error" if result is None else "completed")
            if durable_context is not None:
                outcome = "cancelled" if stopped else ("failed" if result is None else "succeeded")
                durable_context.finalize(outcome)
                self.execution.resume_run_id = None
            return result
        except ToolExecutionError as exc:
            self._record_raised_turn()
            if durable_context is not None and not exc.is_retryable:
                durable_context.finalize("failed")
                self.execution.resume_run_id = None
            raise
        except InterruptedError:
            db_status = "cancelled"
            if durable_context is not None:
                durable_context.finalize("cancelled")
                self.execution.resume_run_id = None
            raise
        except Exception as exc:
            self._record_raised_turn()
            self._call_on_error(exc)  # raised to the caller instead of returning None
            raise
        finally:
            try:
                if self._current_run_id is not None and self._current_run_id != previous_run_id:
                    self._end_run(db_output, db_status, {"duration_ms": (time.perf_counter() - db_started) * 1000})
            finally:
                self._restore_db_run_state(previous_run_state)
            if durable_context is not None:
                from .durable import end_durable_run

                end_durable_run(durable_token)
                durable_context.close()
            try:
                if _trace_turn:
                    _trace_emitter.agent_end(self.name, {"status": _agent_end_status(db_status)})
            finally:
                if getattr(self, "_active_turn_token", None) is _cancel:
                    self._active_turn_token = None
                _exit_turn(self, _cancel_ctx)
                if _cancel is not None:
                    _note_stopped_turn(self, _cancel)
                    _cancel.close()

    def _record_raised_turn(self):
        """A turn that ends by raising stopped with an error, unless something else already stopped it."""
        if getattr(self, "_last_stop_reason", "completed") == "completed":
            self._last_stop_reason = "error"

    def _chat_impl(self, prompt, temperature, tools, output_json, output_pydantic, reasoning_steps, stream, task_name, task_description, task_id, config, force_retrieval, skip_retrieval, attachments, _trace_emitter, tool_choice=None, seed=None, cancel_token=None, turn_context=None):
        """Internal chat implementation (extracted for trace wrapping)."""
        # The stream this turn replaces may have stored the prompt already; a turn
        # started inside this one still stores its own.
        prompt_stored = _stream_stored_prompt.get() is self
        _stream_stored_prompt.set(None)
        failed, turn = _failed_stream_request.get(), _active_turn_cancel.get()
        if failed is not None and failed[0] is self:
            _failed_stream_request.set(None)
            turn[2]["failed_stream"] = failed[1]
        # Reset the per-turn tool buffer so the self-improve review policy only
        # sees tools used in this turn (not during a nested skill-review turn).
        self._reset_turn_tools()
        # Per-turn loop-guard limits (time/count/no-progress) must not accumulate
        # across turns of a long-lived agent.
        _reset_loop_guard_for_turn(self)
        self._last_stop_reason = "completed"
        self._last_error = None
        cli_backend = getattr(self, "_cli_backend", None)
        if cli_backend is not None:
            _acquire_slot(self._rate_limiter, cancel_token)
        
        # Initialize DB session on first chat (lazy)
        self._init_db_session()
        
        # Initialize session store for JSON-based persistence (lazy)
        # This enables automatic session persistence when session_id is provided
        self._init_session_store()

        # Trigger BEFORE_AGENT hook (the helper only builds input if a hook is registered)
        if _stream_sent_before_agent.get() is self:  # sent by the stream that this turn replaces
            _stream_sent_before_agent.set(None)  # a turn started inside this one sends its own
        else:
            allowed, prompt = self._prepare_before_agent_prompt(prompt, tools)
            if not allowed:
                return None

        if cli_backend is not None:
            from ..utils.async_bridge import run_coroutine_from_any_context
            # The CLI backend enforces its configured execution timeout.
            return run_coroutine_from_any_context(
                self._chat_via_cli_backend(
                    prompt, attachments=attachments, cancel_token=cancel_token,
                    output_pydantic=output_pydantic, context=turn_context,
                ), timeout=None,
            )

        llm_prompt = self._build_multimodal_prompt(prompt, attachments) if attachments else prompt

        # Track execution via telemetry
        if hasattr(self, '_telemetry') and self._telemetry:
            self._telemetry.track_agent_execution(self.name, success=True)

        # Reset the final display flag for each new conversation
        self._final_display_shown = False
        
        # Log all parameter values when in debug mode
        if logger.isEnabledFor(logging.DEBUG):
            param_info = {
                "prompt": str(prompt)[:100] + "..." if isinstance(prompt, str) and len(str(prompt)) > 100 else str(prompt),
                "temperature": temperature,
                "tools": [t.__name__ if hasattr(t, "__name__") else str(t) for t in tools] if tools else None,
                "output_json": str(output_json.__class__.__name__) if output_json else None,
                "output_pydantic": str(output_pydantic.__class__.__name__) if output_pydantic else None,
                "reasoning_steps": reasoning_steps,
                "agent_name": self.name,
                "agent_role": self.role,
                "agent_goal": self.goal
            }
            logger.debug(f"Agent.chat parameters: {json.dumps(param_info, indent=2, default=str)}")
        
        start_time = time.time()
        reasoning_steps = reasoning_steps or self.reasoning_steps
        # Use agent's stream setting if not explicitly provided
        if stream is None:
            stream = self.stream

        # Query long-term memory exactly once for this turn. The default-off
        # guard returns before touching the backend.
        memory_prefetch_context = self._prefetch_memory(prompt)
        
        if turn_context is not None:  # the caller searched already
            llm_prompt = self._with_context_block(llm_prompt, turn_context)
        else:
            llm_prompt = self._add_knowledge_context(
                prompt, llm_prompt, force=force_retrieval, skip=skip_retrieval,
            )
        model_prompt = self._apply_prompt_templates(llm_prompt)
        if self._using_custom_llm:
            # Track messages THIS turn appends so a failure rolls back only our
            # own messages, never a concurrent turn's (see memory_mixin).
            _turn_token = self._begin_turn_tracking()
            try:
                # Special handling for MCP tools when using provider/model format
                # Security fix: Distinguish None (inherit) vs [] (explicit deny)
                if tools is None:
                    # None means inherit agent's configured tools
                    tool_param = self.tools
                elif isinstance(tools, list) and len(tools) == 0:
                    # Empty list means explicitly deny all tools (security boundary)
                    tool_param = []
                else:
                    tool_param = tools
                
                # Convert MCP tool objects to OpenAI format if needed
                if tool_param is not None:
                    from .tool_execution import _loaded_mcp_class
                    MCP = _loaded_mcp_class()
                    if MCP is not None and isinstance(tool_param, MCP) and hasattr(tool_param, 'to_openai_tool'):
                        # Single MCP instance
                        logger.debug("Converting single MCP tool to OpenAI format")
                        openai_tool = tool_param.to_openai_tool()
                        if openai_tool:
                            # Handle both single tool and list of tools
                            if isinstance(openai_tool, list):
                                tool_param = openai_tool
                            else:
                                tool_param = [openai_tool]
                            logger.debug(f"Converted MCP tool: {tool_param}")
                    elif isinstance(tool_param, (list, tuple)):
                        # List that may contain MCP instances - convert each MCP to OpenAI format
                        converted_tools = []
                        for t in tool_param:
                            if MCP is not None and isinstance(t, MCP) and hasattr(t, 'to_openai_tool'):
                                logger.debug("Converting MCP instance in list to OpenAI format")
                                openai_tools = t.to_openai_tool()
                                if isinstance(openai_tools, list):
                                    converted_tools.extend(openai_tools)
                                elif openai_tools:
                                    converted_tools.append(openai_tools)
                            else:
                                # Keep non-MCP tools as-is
                                converted_tools.append(t)
                        tool_param = converted_tools
                        logger.debug(f"Converted {len(converted_tools)} tools from list")
                tool_param = self._tools_for_llm_instance(tool_param)
                
                # Store chat history length for potential rollback
                chat_history_length = len(self.chat_history)
                
                # Normalize prompt content for consistent chat history storage
                normalized_content = prompt
                if isinstance(prompt, list):
                    # Extract text from multimodal prompts
                    normalized_content = next((item["text"] for item in prompt if item.get("type") == "text"), "")
                
                commit_reply = self._stage_prompt(normalized_content, prompt_stored, llm_prompt)
                
                try:
                    # --- Proactive Context Budget Management (sync custom LLM path) ---
                    system_prompt_for_llm = self._build_system_prompt(
                        tools, memory_prefetch_context=memory_prefetch_context
                    )
                    
                    # Apply proactive context budget analysis before any other processing
                    try:
                        route, compacted_history = self._compute_context_budget_and_route(
                            messages=self.chat_history,
                            tools=tool_param,
                            system_prompt=None  # Already included in messages from _build_messages()
                        )
                        # Use compacted history for further processing
                        working_history = compacted_history
                    except Exception as _ce:
                        # Fallback to original chat history if proactive handling fails
                        if getattr(self, '_strict_hooks', False):
                            raise
                        logger.debug(f"[proactive-context-sync] fallback to original history: {_ce}")
                        working_history = self.chat_history

                    # Compact the request now and replace shared history only
                    # after this turn succeeds.
                    pending_compaction = None
                    if working_history is self.chat_history:
                        from ..hooks import HookEvent as _HE
                        history_snapshot = list(working_history)
                        fallback_history = list(history_snapshot)
                        if self._apply_context_compaction(fallback_history, _HE):
                            if getattr(self, "_compaction_view", None) is None:
                                pending_compaction = (fallback_history, history_snapshot)
                            working_history = fallback_history
                    
                    durable_context = self._get_durable_run_context()
                    if durable_context is not None:
                        working_history = durable_context.restore_messages(
                            list(working_history), self.execute_tool
                        )
                    
                    # Pass everything to LLM class
                    # Build LLM call kwargs
                    llm_kwargs = dict(
                        prompt=model_prompt,
                        system_prompt=system_prompt_for_llm,
                        chat_history=self._history_before_turn(working_history, normalized_content),
                        temperature=temperature,
                        tools=tool_param,
                        output_json=output_json,
                        output_pydantic=output_pydantic,
                        verbose=self.verbose,
                        markdown=self.markdown,
                        reflection=self.self_reflect,
                        max_reflect=self.max_reflect,
                        min_reflect=self.min_reflect,
                        console=self.console,
                        agent_name=self.name,
                        agent_role=self.role,
                        agent_tools=[t.__name__ if hasattr(t, '__name__') else str(t) for t in (tools if tools is not None else self.tools)],
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id,
                        execute_tool_fn=self._durable_sync_tool_executor(
                            self.execute_tool
                        ),
                        parallel_tool_calls=getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                        max_iterations=self._resolve_max_steps(),
                        output_continuation=getattr(getattr(self, "execution", None), "output_continuation", True),
                        max_tool_calls_per_turn=self._resolve_max_tool_calls(),
                        reasoning_steps=reasoning_steps,
                        stream=stream
                    )
                    
                    # Pass tool_choice if specified (auto, required, none)
                    # Also check for YAML-configured tool_choice on the agent
                    effective_tool_choice = tool_choice or getattr(self, '_yaml_tool_choice', None)
                    if effective_tool_choice:
                        llm_kwargs['tool_choice'] = effective_tool_choice

                    # C1 - per-call seed overrides llm_instance.seed for determinism
                    if seed is not None:
                        llm_kwargs['seed'] = seed

                    # C2 - last-chance cancel check before handing to the LLM
                    _check_chat_cancelled(cancel_token)

                    # G2 - thread cancel token into the LLM tool loop so /stop halts
                    # mid-flight runs between tool iterations on every provider
                    if cancel_token is not None:
                        llm_kwargs['cancel_token'] = cancel_token

                    # G2 - thread steering drain so pending steering messages are
                    # injected between tool iterations of an in-flight run
                    if hasattr(self, '_drain_steering_messages') and getattr(self, '_message_steering', None) is not None:
                        llm_kwargs['steering_drain'] = self._drain_steering_messages

                    self._budget_custom_llm_request(llm_kwargs)

                    with _capture_tool_turns(enabled=durable_context is None) as captured:
                        response_text = self._custom_llm_get_response_with_recovery(llm_kwargs)
                    tool_turns = _tool_turns_for_response(captured, response_text) if durable_context is None else None
                    response_text = self._custom_llm_reflect(llm_kwargs, response_text)

                    # Log completion time if in debug mode
                    if logger.isEnabledFor(logging.DEBUG):
                        total_time = time.time() - start_time
                        logger.debug(f"Agent.chat completed in {total_time:.2f} seconds")

                    # Apply guardrail validation for custom LLM response
                    try:
                        validated_response = self._apply_guardrail_with_retry(
                            response_text, prompt, temperature, tools, task_name,
                            task_description, task_id, cancel_token=cancel_token,
                            messages=self._custom_llm_hook_messages(llm_kwargs), tool_turns=tool_turns,
                        )
                        # Commit only the approved reply (never the rejected one).
                        commit_reply(validated_response, tool_turns=tool_turns)
                        # Coerce into the requested Pydantic model so callers
                        # get a validated instance, not a raw JSON string.
                        # Only output_pydantic changes the return type; output_json
                        # must stay a string for backward-compatible downstream
                        # JSON parsing (task parsing, workflow results).
                        if output_pydantic:
                            validated_response = self._coerce_structured_output(
                                validated_response, output_pydantic
                            )
                        # Execute callback and display after validation
                        self._execute_callback_and_display(prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                        reply = self._trigger_after_agent_hook(prompt, validated_response, start_time)
                        if pending_compaction is not None and getattr(self, "_compaction_view", None) is None:
                            compacted, snapshot = pending_compaction
                            self._replace_chat_history(
                                compacted, previous_history=snapshot, require_current_prefix=True
                            )
                        return reply
                    except Exception as e:
                        logger.error(f"Agent {self.name}: Guardrail validation failed for custom LLM: {e}")
                        # Rollback chat history on guardrail failure
                        self._rollback_chat_history_to(chat_history_length)
                        return self._guardrail_blocked_message(e)
                except (ToolExecutionError, BudgetExceededError):
                    raise
                except Exception as e:
                    self._last_stop_reason = "error"
                    # Rollback chat history if LLM call fails
                    self._rollback_chat_history_to(chat_history_length)
                    _get_display_functions()['display_error'](f"Error in LLM chat: {e}")
                    if _is_fatal_model_error(e):
                        raise
                    return self._none_after_failed_turn(e)
            except (ToolExecutionError, BudgetExceededError) as e:
                stopped_turns = _take_tool_turns(e)
                if stopped_turns:
                    commit_reply(_STOPPED_TURN, tool_turns=stopped_turns)
                if isinstance(e, BudgetExceededError):
                    self._undo_turn_over_budget(stream_stored=prompt_stored)
                else:
                    self._rollback_unanswered_prompt(stream_stored=prompt_stored)
                raise
            except Exception as e:
                self._last_stop_reason = "error"
                _get_display_functions()['display_error'](f"Error in LLM chat: {e}")
                if _is_fatal_model_error(e):
                    raise
                return self._none_after_failed_turn(e)
            finally:
                self._end_turn_tracking(_turn_token)
        else:
            # Determine if we should use native structured output
            schema_model = output_pydantic or output_json
            use_native_format = False
            response_format = None
            
            if schema_model and self._supports_native_structured_output():
                # Model supports native structured output - build response_format
                response_format = self._build_response_format(schema_model)
                if response_format:
                    use_native_format = True
                    logger.debug(f"Agent {self.name} using native structured output with response_format")
            
            # Use the new _build_messages helper method
            messages, original_prompt = self._build_messages(
                model_prompt, temperature, output_json, output_pydantic,
                tools=tools,
                use_native_format=use_native_format,
                memory_prefetch_context=memory_prefetch_context,
            )
            if model_prompt is not prompt:
                original_prompt = prompt
            

            # Track messages THIS turn appends so a failure rolls back only our
            # own messages, never a concurrent turn's (see memory_mixin). The
            # default (OpenAI) path used to skip this, so its positional rollback
            # ``del chat_history[n:]`` erased a concurrent turn's interleaved
            # messages and corrupted the shared transcript.
            _turn_token = self._begin_turn_tracking()
            # The turn's tool calls are stored with its reply; their deferred results come after them.
            if self.tools if tools is None else tools:
                _add_result = self._deferred_result_sink()
                _deferred = _DeferredResults(_add_result)
                _deferred.hold()
                _deferred_token = _turn_deferred.set((self, _deferred))
            else:
                _deferred = _deferred_token = None

            # Store chat history length for potential rollback
            chat_history_length = len(self.chat_history)

            # Wrap entire turn in try/finally so per-turn tracking is always
            # ended (the finally reads the ownership list during rollback).
            try:
                # Normalize original_prompt for consistent chat history storage
                normalized_content = original_prompt
                if isinstance(original_prompt, list):
                    # Extract text from multimodal prompts
                    normalized_content = next((item["text"] for item in original_prompt if item.get("type") == "text"), "")

                commit_reply = self._stage_prompt(normalized_content, prompt_stored, llm_prompt)

                reflection_count = 0
                start_time = time.time()

                messages = self._apply_context_to_native_messages(messages, tools)

                while True:
                    try:
                        if self.verbose:
                            # Handle both string and list prompts for instruction display
                            display_text = prompt
                            if isinstance(prompt, list):
                                # Extract text content from multimodal prompt
                                display_text = next((item["text"] for item in prompt if item["type"] == "text"), "")
                            
                            if display_text and str(display_text).strip():
                                # Pass agent information to display_instruction
                                agent_tools = [t.__name__ if hasattr(t, '__name__') else str(t) for t in self.tools]
                                _get_display_functions()['display_instruction'](
                                    f"Agent {self.name} is processing prompt: {display_text}", 
                                    console=self.console,
                                    agent_name=self.name,
                                    agent_role=self.role,
                                    agent_tools=agent_tools
                                )

                        # G2 - thread the cancel token into the OpenAI-native tool
                        # loop too. OpenAIClient.{a,}chat_completion_with_tools already
                        # implements the between-iteration checks; without this hop they
                        # are never armed, so /stop reports success while the remaining
                        # tool calls keep executing.
                        with _capture_tool_turns() as captured, _bind_native_call_options(self, tool_choice, seed):
                            response = self._chat_completion(messages, temperature=temperature, tools=tools, reasoning_steps=reasoning_steps, stream=stream, task_name=task_name, task_description=task_description, task_id=task_id, response_format=response_format, cancel_token=cancel_token)
                        if not response:
                            # Rollback chat history on response failure
                            self._rollback_chat_history_to(chat_history_length)
                            return None
                        tool_turns = _tool_turns_for_response(captured, response)

                        # Handle None content or string response (e.g. rewritten/short-circuited by model middleware)
                        if isinstance(response, str):
                            message = None
                            content = response
                        else:
                            message = response.choices[0].message
                            content = message.content
                        response_text = content if content and content.strip() else ""
                        if output_pydantic and not response_text and message is not None:
                            parsed_only = getattr(message, "parsed", None)
                            if parsed_only is not None:
                                if hasattr(parsed_only, "model_dump_json"):
                                    response_text = parsed_only.model_dump_json()
                                elif isinstance(parsed_only, (dict, list)):
                                    response_text = json.dumps(parsed_only)
                                else:
                                    response_text = str(parsed_only)

                        # Handle output_json or output_pydantic if specified
                        if output_json or output_pydantic:
                            # Apply guardrail validation even for JSON output; the
                            # reply is committed to history/DB only once approved.
                            try:
                                validated_response = self._apply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, response_format=response_format, tool_turns=tool_turns)
                                commit_reply(validated_response, tool_turns=tool_turns, deferred=_deferred)
                                # Coerce into the requested Pydantic model so callers
                                # get a validated instance, not a raw JSON string.
                                # output_json intentionally stays a string (backward compat).
                                if output_pydantic:
                                    validated_response = self._structured_output_from_message(
                                        message, output_pydantic, validated_response, response_text
                                    )
                                # Execute callback after validation
                                self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                return self._trigger_after_agent_hook(original_prompt, validated_response, start_time)
                            except Exception as e:
                                logger.error(f"Agent {self.name}: Guardrail validation failed for JSON output: {e}")
                                # Rollback chat history on guardrail failure
                                self._rollback_chat_history_to(chat_history_length)
                                return self._guardrail_blocked_message(e)

                        if not self.self_reflect:
                            # The assistant reply is committed to history/DB only
                            # after guardrail validation (below).
                            if self.verbose:
                                logger.debug(f"Agent {self.name} final response: {response_text}")
                            # Return only reasoning content if reasoning_steps is True
                            if reasoning_steps and message is not None and hasattr(message, 'reasoning_content') and message.reasoning_content:
                                # Apply guardrail to reasoning content
                                try:
                                    validated_reasoning = self._apply_guardrail_with_retry(message.reasoning_content, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, tool_turns=tool_turns)
                                    # Commit the approved text, not the unchecked answer.
                                    commit_reply(validated_reasoning, tool_turns=tool_turns, deferred=_deferred)
                                    # Execute callback after validation
                                    self._execute_callback_and_display(original_prompt, validated_reasoning, time.time() - start_time, task_name, task_description, task_id)
                                    return self._trigger_after_agent_hook(original_prompt, validated_reasoning, start_time)
                                except Exception as e:
                                    logger.error(f"Agent {self.name}: Guardrail validation failed for reasoning content: {e}")
                                    # Rollback chat history on guardrail failure.
                                    # The public chat()/achat() finalizer records the
                                    # blocked turn as "error" (see _guardrail_blocked_message),
                                    # so the run keeps its output and duration_ms.
                                    self._rollback_chat_history_to(chat_history_length)
                                    return self._guardrail_blocked_message(e)
                            # Apply guardrail to regular response
                            try:
                                validated_response = self._apply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, response_format=response_format, tool_turns=tool_turns)
                                commit_reply(validated_response, tool_turns=tool_turns, deferred=_deferred)
                                # Execute callback after validation
                                self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                return self._trigger_after_agent_hook(original_prompt, validated_response, start_time)
                            except Exception as e:
                                logger.error(f"Agent {self.name}: Guardrail validation failed: {e}")
                                # Rollback chat history on guardrail failure
                                self._rollback_chat_history_to(chat_history_length)
                                return self._guardrail_blocked_message(e)

                        reflection_prompt = f"""
Reflect on your previous response: '{response_text}'.
{self.reflect_prompt if self.reflect_prompt else "Identify any flaws, improvements, or actions."}
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'.
                        """
                        logger.debug(f"{self.name} reflection attempt {reflection_count+1}, sending prompt: {reflection_prompt}")
                        messages.append({"role": "user", "content": reflection_prompt})

                        try:
                            # Check if we're using a custom LLM (like Gemini)
                            if self._using_custom_llm or self._openai_client is None:
                                # For custom LLMs, we need to handle reflection differently
                                # Use non-streaming to get complete JSON response
                                reflection_response = self._chat_completion(messages, temperature=temperature, tools=None, stream=False, reasoning_steps=False, task_name=task_name, task_description=task_description, task_id=task_id, cancel_token=cancel_token)
                                
                                if isinstance(reflection_response, str):
                                    reflection_content = reflection_response
                                elif reflection_response and reflection_response.choices:
                                    reflection_content = reflection_response.choices[0].message.content
                                else:
                                    raise Exception("No response from reflection request")
                                reflection_text = reflection_content.strip() if reflection_content else ""
                                
                                # Clean the JSON output
                                cleaned_json = self.clean_json_output(reflection_text)
                                
                                # Parse the JSON manually
                                reflection_data = json.loads(cleaned_json)
                                
                                reflection_output = _get_display_functions()['ReflectionOutput'](**reflection_data)
                            else:
                                # Use OpenAI's structured output for OpenAI models
                                reflection_output = self._reflect_natively(messages, temperature)

                            if self.verbose:
                                _get_display_functions()['display_self_reflection'](f"Agent {self.name} self reflection (using {self.reflect_llm if self.reflect_llm else self.llm}): reflection='{reflection_output.reflection}' satisfactory='{reflection_output.satisfactory}'", console=self.console)

                            messages.append({"role": "assistant", "content": f"Self Reflection: {reflection_output.reflection} Satisfactory?: {reflection_output.satisfactory}"})

                            # Only consider satisfactory after minimum reflections
                            if reflection_output.satisfactory == "yes" and reflection_count >= self.min_reflect - 1:
                                if self.verbose:
                                    _get_display_functions()['display_self_reflection']("Agent marked the response as satisfactory after meeting minimum reflections", console=self.console)
                                # Apply guardrail validation after satisfactory reflection
                                try:
                                    validated_response = self._apply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, tool_turns=tool_turns)
                                    commit_reply(validated_response, persist=bool(tool_turns), tool_turns=tool_turns, deferred=_deferred)
                                    # Execute callback after validation
                                    self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                    return self._trigger_after_agent_hook(original_prompt, validated_response, start_time)
                                except Exception as e:
                                    logger.error(f"Agent {self.name}: Guardrail validation failed after reflection: {e}")
                                    # Rollback chat history on guardrail failure
                                    self._rollback_chat_history_to(chat_history_length)
                                    return self._guardrail_blocked_message(e)

                            # Check if we've hit max reflections
                            if reflection_count >= self.max_reflect - 1:
                                if self.verbose:
                                    _get_display_functions()['display_self_reflection']("Maximum reflection count reached, returning current response", console=self.console)
                                # Apply guardrail validation after max reflections
                                try:
                                    validated_response = self._apply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, tool_turns=tool_turns)
                                    commit_reply(validated_response, persist=bool(tool_turns), tool_turns=tool_turns, deferred=_deferred)
                                    # Execute callback after validation
                                    self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                    return self._trigger_after_agent_hook(original_prompt, validated_response, start_time)
                                except Exception as e:
                                    logger.error(f"Agent {self.name}: Guardrail validation failed after max reflections: {e}")
                                    # Rollback chat history on guardrail failure
                                    self._rollback_chat_history_to(chat_history_length)
                                    return self._guardrail_blocked_message(e)
                            
                            # If not satisfactory and not at max reflections, continue with regeneration
                            logger.debug(f"{self.name} reflection count {reflection_count + 1}, continuing reflection process")
                            messages.append({"role": "user", "content": "Now regenerate your response using the reflection you made"})
                            reflection_count += 1
                            continue  # The request at the top of the loop writes the new answer

                        except (BudgetExceededError, InterruptedError):
                            self._rollback_chat_history_to(chat_history_length)
                            raise
                        except Exception as e:
                                _get_display_functions()['display_error'](f"Error in parsing self-reflection json {e}. Retrying", console=self.console)
                                logger.error("Reflection parsing failed.", exc_info=True)
                                messages.append({"role": "assistant", "content": "Self Reflection failed."})
                                reflection_count = self.max_reflect if is_hook_failure(e) else reflection_count + 1
                                if reflection_count >= self.max_reflect:
                                    # Bound the retry, as the async path does. Without this
                                    # a persistently unparseable reflection (e.g. a
                                    # structured-output refusal, where message.parsed is
                                    # None) loops forever, two LLM calls at a time.
                                    if self.verbose:
                                        _get_display_functions()['display_self_reflection']("Maximum reflection count reached after repeated parse errors, returning current response", console=self.console)
                                    try:
                                        validated_response = self._apply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, cancel_token=cancel_token, messages=messages, tool_turns=tool_turns)
                                        commit_reply(validated_response, persist=bool(tool_turns), tool_turns=tool_turns, deferred=_deferred)
                                        self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                        return self._trigger_after_agent_hook(original_prompt, validated_response, start_time)
                                    except BudgetExceededError:
                                        raise
                                    except Exception as guard_e:
                                        logger.error(f"Agent {self.name}: Guardrail validation failed after reflection error: {guard_e}")
                                        self._rollback_chat_history_to(chat_history_length)
                                        return self._guardrail_blocked_message(guard_e)
                                continue  # Continue even after error to try again
                    except Exception:
                        # Catch any exception from the inner try block and re-raise to outer handler
                        raise
            except InterruptedError:
                self._rollback_chat_history_to(chat_history_length)
                raise
            except (ToolExecutionError, BudgetExceededError) as e:
                stopped_turns = _take_tool_turns(e)
                if stopped_turns:
                    commit_reply(_STOPPED_TURN, tool_turns=stopped_turns, deferred=_deferred)
                # Parity with the custom-LLM and async paths: a budget stop must
                # reach the caller, not turn into a ``None`` reply.
                if isinstance(e, BudgetExceededError):
                    self._undo_turn_over_budget(stream_stored=prompt_stored)
                else:
                    self._rollback_unanswered_prompt(stream_stored=prompt_stored)
                raise
            except Exception as e:
                self._last_stop_reason = "error"
                # Catch any exceptions that escape the while loop
                _get_display_functions()['display_error'](f"Unexpected error in chat: {e}", console=self.console)
                # Rollback chat history
                self._rollback_chat_history_to(chat_history_length)
                if _is_fatal_model_error(e):
                    raise
                return self._none_after_failed_turn(e)
            finally:
                # End per-turn tracking after any rollback has run (rollback
                # reads the ownership list, so this must come last).
                self._end_turn_tracking(_turn_token)
                if _deferred is not None:
                    _turn_deferred.reset(_deferred_token)
                    _deferred.release()

    def clean_json_output(self, output: str) -> str:
        """Clean JSON output while preserving the legacy agent method."""
        from ..main import clean_triple_backticks

        return clean_triple_backticks(output)

    @overload
    async def achat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, *, output_pydantic: Type[_OutputT], reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[_OutputT]: ...
    @overload
    async def achat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: None = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[str]: ...
    @overload
    async def achat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: Optional[Type[_OutputT]] = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[Union[str, _OutputT]]: ...

    @serial_aturn
    @configured_aturn
    async def achat(self, prompt: str, temperature: Optional[float] = None, tools: Optional[List[Any]] = None, output_json: Optional[Any] = None, output_pydantic: Optional[Any] = None, reasoning_steps: bool = False, stream: Optional[bool] = None, task_name: Optional[str] = None, task_description: Optional[str] = None, task_id: Optional[str] = None, config: Optional[Dict[str, Any]] = None, force_retrieval: bool = False, skip_retrieval: bool = False, attachments: Optional[List[str]] = None, tool_choice: Optional[str] = None, seed: Optional[int] = None, cancel_token: Optional[Any] = None) -> Optional[Union[str, "BaseModel"]]:
        """Async version of chat method with self-reflection support.
        
        Args:
            prompt: Text query that WILL be stored in chat_history
            attachments: Optional list of image/file paths for this turn. Images are sent
                        again with later turns, never written to a stored session.
        """
        # Tools go to their sandbox before the first model call, once per
        # agent. Placed on chat/achat/_start_stream rather than run/start
        # because AgentTeam and AgentFlow call these three directly -- an
        # agent used inside a team would otherwise run its tools locally.
        if getattr(self, 'tools_run_on', None) is not None:
            from .tools_placement import ensure_tools_placed
            ensure_tools_placed(self)

        # Slash-command invocation: /skill-name [args] renders the skill body.
        prompt = self._resolve_skill_invocation(prompt)

        # Check for steering messages before processing
        if hasattr(self, '_check_steering_messages'):
            try:
                steering_msg = self._check_steering_messages()
                if steering_msg:
                    # Inject steering message into prompt with clear separator
                    prompt = self._prompt_with_steering(prompt, [{"content": steering_msg}])
            except Exception as e:
                logger.warning(f"Steering check failed, continuing without steering: {e}")

        allowed, prompt = await self._aprepare_guarded_prompt(prompt)
        if not allowed:
            return prompt

        # Check if external managed backend is configured (async parity with the
        # sync chat() path). Without this the configured backend is silently
        # ignored on the async path and execution falls through to direct-LLM.
        if hasattr(self, 'backend') and self.backend is not None:
            # Honour configured throttling and cooperative cancellation before
            # handing off to the managed backend, so backend requests obey the
            # same request limits and cancel token as direct-LLM calls instead
            # of bypassing both guards.
            delegation_kwargs = {
                'temperature': temperature,
                'tools': tools,
                'output_json': output_json,
                'output_pydantic': output_pydantic,
                'reasoning_steps': reasoning_steps,
                'stream': stream,
                'task_name': task_name,
                'task_description': task_description,
                'task_id': task_id,
                'config': config,
                'force_retrieval': force_retrieval,
                'skip_retrieval': skip_retrieval,
                'attachments': attachments,
                'tool_choice': tool_choice,
            }
            with self._backend_turn(cancel_token) as _cancel:
                await _aacquire_slot(self._rate_limiter, _cancel)
                return await self._adelegate_to_backend(prompt, **delegation_kwargs)

        # Emit context trace event (zero overhead when not set)
        _trace_emitter = (_context_events or _get_context_events()).get_context_emitter()
        _trace_emitter.agent_start(self.name, {"role": self.role, "goal": self.goal})
        durable_context = None
        durable_token = None
        previous_run_state = self._get_db_run_state()
        previous_run_id = self._current_run_id
        db_started = time.perf_counter()
        db_output, db_status = None, "error"
        cancel_source = cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None)
        _cancel = self._turn_cancel_token(
            cancel_source, explicit=cancel_token is not None
        )
        self._active_turn_token = _cancel
        self._last_stop_reason = "completed"  # setup may raise before the turn starts
        _cancel_ctx = _enter_turn(self, _cancel)
        try:
            if _cancel is not None and _cancel.is_set():
                reason = _cancel.reason or "cancelled before LLM call"
                raise InterruptedError(f"Agent chat cancelled: {reason}")
            if getattr(getattr(self, "execution", None), "durable", False):
                from .durable import abegin_durable_run

                durable_context, durable_token = await abegin_durable_run(
                    self, prompt if isinstance(prompt, str) else str(prompt)
                )
            if self._db is not None:
                await self._ainit_db_session()
                await self._astart_run(prompt if isinstance(prompt, str) else str(prompt))
            elif not self._session_store_initialized:
                # Parity with sync chat(): restore/persist the JSON session
                # store (blocking file I/O, so off the event loop).
                await asyncio.to_thread(self._init_session_store)
            _scope_token = self._enter_turn_tool_scope(tools)
            try:
                result = await self._achat_impl(
                    prompt=prompt, temperature=temperature, tools=tools,
                    output_json=output_json, output_pydantic=output_pydantic,
                    reasoning_steps=reasoning_steps, stream=stream,
                    task_name=task_name, task_description=task_description, task_id=task_id,
                    config=config, force_retrieval=force_retrieval, skip_retrieval=skip_retrieval,
                    attachments=attachments, _trace_emitter=_trace_emitter, tool_choice=tool_choice,
                    seed=seed, cancel_token=_cancel
                )
            finally:
                self._exit_turn_tool_scope(_scope_token)
            db_output = str(result) if result is not None else None
            # A guardrail-blocked turn returns a non-None refusal string; record
            # it as "error", not "completed" (see sync chat()).
            stopped = _stopped_unanswered(_cancel)
            db_status = "cancelled" if stopped else ("error" if result is None else "completed")
            if durable_context is not None:
                outcome = "cancelled" if stopped else ("failed" if result is None else "succeeded")
                await durable_context.afinalize(outcome)
                self.execution.resume_run_id = None
            return result
        except ToolExecutionError as exc:
            self._record_raised_turn()
            if durable_context is not None and not exc.is_retryable:
                await durable_context.afinalize("failed")
                self.execution.resume_run_id = None
            raise
        except (InterruptedError, asyncio.CancelledError):
            db_status = "cancelled"
            if self._last_stop_reason == "completed":  # cancelled before the turn had a reason
                self._last_stop_reason = "cancelled"
            if durable_context is not None:
                await durable_context.afinalize("cancelled")
                self.execution.resume_run_id = None
            raise
        except Exception as exc:
            self._record_raised_turn()
            self._call_on_error(exc)  # raised to the caller instead of returning None
            raise
        finally:
            try:
                if self._current_run_id is not None and self._current_run_id != previous_run_id:
                    await self._aend_run(db_output, db_status, {"duration_ms": (time.perf_counter() - db_started) * 1000})
            finally:
                self._restore_db_run_state(previous_run_state)
                try:
                    if durable_context is not None:
                        from .durable import end_durable_run

                        end_durable_run(durable_token)
                        await durable_context.aclose()
                finally:
                    try:
                        _trace_emitter.agent_end(self.name, {"status": _agent_end_status(db_status)})
                    finally:
                        if getattr(self, "_active_turn_token", None) is _cancel:
                            self._active_turn_token = None
                        _exit_turn(self, _cancel_ctx)
                        if _cancel is not None:
                            _note_stopped_turn(self, _cancel)
                            _cancel.close()

    async def _aprepare_guarded_prompt(self, prompt):
        """Apply input validation before dispatch, offloading blocking guards."""
        if not hasattr(self, "_validate_input_with_guardrail"):
            return True, prompt
        guard = self._guardrail_fn
        if (
            guard is None
            or not hasattr(guard, "validate_input")
            or getattr(guard, "_praison_output_only", False)
        ):
            allowed, guarded_prompt, error = self._validate_input_with_guardrail(prompt)
        else:
            allowed, guarded_prompt, error = await asyncio.to_thread(
                self._validate_input_with_guardrail, prompt
            )
        if allowed:
            return True, guarded_prompt
        logger.warning("Agent %s: input blocked by guardrail: %s", self.name, error)
        self._last_guardrail_error = error
        return False, self._guardrail_blocked_message(error)

    def _before_agent_input(self, prompt, tools=None):
        """Build the BEFORE_AGENT hook input shared by every chat path."""
        from ..hooks import BeforeAgentInput, HookEvent

        effective_tools = self.tools if tools is None else tools
        return BeforeAgentInput(
            session_id=getattr(self, "_session_id", "default"),
            cwd=os.getcwd(),
            event_name=HookEvent.BEFORE_AGENT,
            timestamp=str(time.time()),
            agent_name=self.name,
            prompt=prompt if isinstance(prompt, str) else str(prompt),
            conversation_history=self.chat_history,
            tools_available=[tool.__name__ if hasattr(tool, "__name__") else str(tool) for tool in effective_tools],
        )

    def _apply_before_agent_results(self, results, prompt):
        """Return ``(allowed, prompt)`` after applying BEFORE_AGENT hook results."""
        if self._hook_runner.is_blocked(results):
            logger.warning("Agent %s execution blocked by BEFORE_AGENT hook", self.name)
            return False, prompt
        for result in results:
            if result.output and result.output.modified_input and "prompt" in result.output.modified_input:
                prompt = result.output.modified_input["prompt"]
        return True, prompt

    def _prepare_before_agent_prompt(self, prompt, tools=None):
        """Sync counterpart of ``_aprepare_before_agent_prompt``."""
        allowed, prompt, _ = self._prepare_before_agent_prompt_with_reason(prompt, tools)
        return allowed, prompt

    def _prepare_before_agent_prompt_with_reason(self, prompt, tools=None):
        """Prepare the sync prompt and retain the first denial reason for observers."""
        # Load skills before tools are snapshotted for this turn.
        if getattr(self, "_skills_pending", None) and self._skills_pending():
            self._ensure_skills_ready()
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.BEFORE_AGENT):
            return True, prompt, None
        results = self._hook_runner.execute_sync(
            _he.BEFORE_AGENT, self._before_agent_input(prompt, tools)
        )
        allowed, prompt = self._apply_before_agent_results(results, prompt)
        reason = None if allowed else self._hook_runner.get_blocking_reason(results)
        return allowed, prompt, reason

    async def _aprepare_before_agent_prompt(self, prompt, tools=None):
        # Load skills (disk discovery) off-loop before tools are snapshotted.
        if getattr(self, "_skills_pending", None) and self._skills_pending():
            await asyncio.to_thread(self._ensure_skills_ready)
        _he = _HookEvent or _get_hook_event()
        if not self._hook_runner.registry.has_hooks(_he.BEFORE_AGENT):
            return True, prompt
        results = await self._hook_runner.execute(
            _he.BEFORE_AGENT, self._before_agent_input(prompt, tools)
        )
        return self._apply_before_agent_results(results, prompt)

    async def _achat_impl(self, prompt, temperature, tools, output_json, output_pydantic, reasoning_steps, stream, task_name, task_description, task_id, config, force_retrieval, skip_retrieval, attachments, _trace_emitter, tool_choice=None, seed=None, cancel_token=None):
        """Internal async chat implementation (extracted for trace wrapping)."""
        # Clear any stale per-turn ownership list from a prior turn on this task
        # so this turn's rollback attribution starts clean (see memory_mixin).
        self._clear_turn_tracking()
        # Reset the per-turn tool buffer so the self-improve review policy only
        # sees tools used in this turn (not during a nested skill-review turn).
        self._reset_turn_tools()
        # Per-turn loop-guard limits (time/count/no-progress) must not accumulate
        # across turns of a long-lived agent.
        _reset_loop_guard_for_turn(self)
        self._last_stop_reason = "completed"
        self._last_error = None
        cli_backend = getattr(self, "_cli_backend", None)
        if cli_backend is not None or (
            not self._using_custom_llm and not getattr(self, "_use_unified_llm_dispatch", True)
        ):
            await _aacquire_slot(self._rate_limiter, cancel_token)
        # C2 - cooperative cancellation: abort early if a pre-set token is given
        _cancel = cancel_token if cancel_token is not None else getattr(self, "interrupt_controller", None)
        if _cancel is not None and getattr(_cancel, "is_set", lambda: False)():
            reason = getattr(_cancel, "reason", None) or "cancelled before LLM call"
            raise InterruptedError(f"Agent chat cancelled: {reason}")
        
        # Use agent's stream setting if not explicitly provided
        if stream is None:
            stream = self.stream
        allowed, prompt = await self._aprepare_before_agent_prompt(prompt, tools)
        if not allowed:
            return None

        if cli_backend is not None:
            return await self._chat_via_cli_backend(
                prompt, attachments=attachments, cancel_token=_cancel,
                output_pydantic=output_pydantic,
            )

        # Resolve attachments off-loop once. Keep them out of persisted history.
        llm_prompt = (
            await asyncio.to_thread(self._build_multimodal_prompt, prompt, attachments)
            if attachments else prompt
        )
        
        # Track execution via telemetry
        if hasattr(self, '_telemetry') and self._telemetry:
            self._telemetry.track_agent_execution(self.name, success=True)
            
        # Reset the final display flag for each new conversation
        self._final_display_shown = False
        
        # Log all parameter values when in debug mode
        if logger.isEnabledFor(logging.DEBUG):
            param_info = {
                "prompt": str(prompt)[:100] + "..." if isinstance(prompt, str) and len(str(prompt)) > 100 else str(prompt),
                "temperature": temperature,
                "tools": [t.__name__ if hasattr(t, "__name__") else str(t) for t in tools] if tools else None,
                "output_json": str(output_json.__class__.__name__) if output_json else None,
                "output_pydantic": str(output_pydantic.__class__.__name__) if output_pydantic else None,
                "reasoning_steps": reasoning_steps,
                "agent_name": self.name,
                "agent_role": self.role,
                "agent_goal": self.goal
            }
            logger.debug(f"Agent.achat parameters: {json.dumps(param_info, indent=2, default=str)}")
        
        start_time = time.time()
        reasoning_steps = reasoning_steps or self.reasoning_steps
        chat_history_length = _deferred = None

        # Async adapters are awaited (sync adapters are offloaded by
        # AsyncMemoryMixin), so turn-start retrieval never blocks the loop.
        memory_prefetch_context = await self._aprefetch_memory(prompt)
        if self._knowledge_sources or self.knowledge is not None:
            # Ingestion, embedding and vector-store I/O stay off the event loop.
            # A failed search raises, as in chat(): it is not a failed model call.
            llm_prompt = await asyncio.to_thread(
                self._add_knowledge_context, prompt, llm_prompt,
                force=force_retrieval, skip=skip_retrieval,
            )
        try:
            # Default to self.tools if tools argument is None
            if tools is None:
                tools = self.tools

            model_prompt = self._apply_prompt_templates(llm_prompt)
            if self._using_custom_llm:
                # Store chat history length for potential rollback
                chat_history_length = len(self.chat_history)
                # Track messages THIS turn appends so a failure rolls back only our
                # own messages, never a concurrent turn's (see memory_mixin). Each
                # achat() turn runs in its own task/context; _begin_turn_tracking()
                # sets a fresh list, so sequential turns cannot leak into each other.
                self._begin_turn_tracking()
                
                # Normalize prompt content for consistent chat history storage
                normalized_content = prompt
                if isinstance(prompt, list):
                    # Extract text from multimodal prompts
                    normalized_content = next((item["text"] for item in prompt if item.get("type") == "text"), "")
                
                commit_reply = await self._astage_prompt(normalized_content, llm_prompt)

                # --- Proactive Context Budget Management (async custom LLM path) ---
                from ..context.policy import CompactionRoute, CompactionStrategy

                history = self.chat_history
                history_snapshot = list(history)
                source_view = getattr(self, "_compaction_view", None)
                saved_view = None
                try:
                    if source_view is not None:
                        policy = self._get_compaction_policy()
                        if getattr(policy, "strategy", None) != CompactionStrategy.SUMMARISE:
                            source_view = None
                    route, compacted_history = await self._compute_context_budget_and_route_async(
                        messages=history_snapshot,
                        tools=tools,
                        system_prompt=None  # Already included in messages from _build_messages()
                    )
                    # Keep compacted history local until success - don't mutate shared state yet
                    effective_history = history if compacted_history is history_snapshot else compacted_history
                    if source_view is not None and route is CompactionRoute.COMPACT_NEEDED:
                        current_view = self._compaction_view
                        if (current_view is not source_view and current_view[1] is source_view[1]
                                and current_view[2].as_message() in compacted_history):
                            saved_view = current_view
                except Exception as _ce:
                    if getattr(self, '_strict_hooks', False):
                        raise
                    logger.debug(f"[proactive-context-async] fallback: {_ce}")
                    effective_history = self.chat_history
                    
                # The fallback mutates history in place. Run it only when
                # proactive handling did not already build the model's context.
                if effective_history is self.chat_history:
                    from ..hooks import HookEvent as _HE
                    fallback_history = list(effective_history) if source_view is not None else effective_history
                    if await self._apply_context_compaction_async(fallback_history, _HE):
                        effective_history = fallback_history

                # Durable replay can extend unchanged history without covering a new prefix.
                needs_checkpoint = source_view is not None and effective_history is not self.chat_history
                durable_context = self._get_durable_run_context()
                replayed_turns = None
                if durable_context is not None:
                    if needs_checkpoint and saved_view is None and durable_context.replaying:
                        # Restore against the raw source to avoid re-adding an existing pair.
                        raw_history = list(self.chat_history)
                        raw_length = len(raw_history)
                        restored = await durable_context.arestore_messages(raw_history, self.execute_tool)
                        replayed_turns = restored[raw_length:]
                        effective_history = effective_history + replayed_turns
                    else:
                        effective_history = await durable_context.arestore_messages(
                            list(effective_history), self.execute_tool
                        )

                try:
                    if getattr(self, "_memory_instance", None):
                        _custom_system_prompt = await asyncio.to_thread(
                            self._build_system_prompt,
                            tools,
                            memory_prefetch_context=memory_prefetch_context,
                        )
                    else:
                        _custom_system_prompt = self._build_system_prompt(
                            tools,
                            memory_prefetch_context=memory_prefetch_context,
                        )
                    # C1 - per-call seed forwarding (async path)
                    llm_kwargs = {
                        'prompt': model_prompt,
                        'system_prompt': _custom_system_prompt,
                        'chat_history': self._history_before_turn(effective_history, normalized_content),
                        'temperature': temperature,
                        'tools': await self._atools_for_llm_instance(tools),
                        'output_json': output_json,
                        'output_pydantic': output_pydantic,
                        'verbose': self.verbose,
                        'markdown': self.markdown,
                        'reflection': self.self_reflect,
                        'max_reflect': self.max_reflect,
                        'min_reflect': self.min_reflect,
                        'console': self.console,
                        'agent_name': self.name,
                        'agent_role': self.role,
                        'agent_tools': [t.__name__ if hasattr(t, '__name__') else str(t) for t in (tools if tools is not None else self.tools)],
                        'task_name': task_name,
                        'task_description': task_description,
                        'task_id': task_id,
                        'execute_tool_fn': self._durable_async_tool_executor(
                            self.execute_tool_async
                        ),
                        'parallel_tool_calls': getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                        'max_iterations': self._resolve_max_steps(),
                        'output_continuation': getattr(getattr(self, "execution", None), "output_continuation", True),
                        'max_tool_calls_per_turn': self._resolve_max_tool_calls(),
                        'reasoning_steps': reasoning_steps,
                        'stream': stream
                    }
                    
                    effective_tool_choice = tool_choice or getattr(self, '_yaml_tool_choice', None)
                    if effective_tool_choice:
                        llm_kwargs['tool_choice'] = effective_tool_choice

                    # C1 - per-call seed overrides llm_instance.seed for determinism  
                    if seed is not None:
                        llm_kwargs['seed'] = seed
                    
                    # C2 - last-chance cancel check before handing to the LLM
                    _check_chat_cancelled(_cancel)

                    # G2 - thread cancel token into the LLM tool loop so /stop halts
                    # mid-flight runs between tool iterations on every provider
                    if _cancel is not None:
                        llm_kwargs['cancel_token'] = _cancel

                    # G2 - thread steering drain so pending steering messages are
                    # injected between tool iterations of an in-flight run
                    if hasattr(self, '_drain_steering_messages') and getattr(self, '_message_steering', None) is not None:
                        llm_kwargs['steering_drain'] = self._drain_steering_messages

                    if self.context_manager:
                        await asyncio.to_thread(self._budget_custom_llm_request, llm_kwargs)

                    with _capture_tool_turns(enabled=durable_context is None) as captured:
                        response_text = await self._custom_llm_get_response_with_recovery_async(llm_kwargs)
                    tool_turns = _tool_turns_for_response(captured, response_text) if durable_context is None else None
                    response_text = await self._custom_llm_reflect_async(llm_kwargs, response_text)

                    # Retain native session turns after a declined checkpoint so
                    # a later compaction can still summarize the whole prefix.
                    if effective_history is not self.chat_history and (
                        not needs_checkpoint or (saved_view is not None and self._compaction_view is saved_view)
                    ):
                        self._replace_chat_history(effective_history, previous_history=history_snapshot)

                    if logger.isEnabledFor(logging.DEBUG):
                        total_time = time.time() - start_time
                        logger.debug(f"Agent.achat completed in {total_time:.2f} seconds")
                    
                    # Apply guardrail validation for custom LLM response
                    try:
                        validated_response = await self._aapply_guardrail_with_retry(
                            response_text, prompt, temperature, tools, task_name,
                            task_description, task_id,
                            messages=self._custom_llm_hook_messages(llm_kwargs), tool_turns=tool_turns,
                        )
                        # Commit + persist only the approved reply (matches sync chat()).
                        await commit_reply(validated_response, tool_turns=replayed_turns or tool_turns)
                        # Coerce into the requested Pydantic model so callers
                        # get a validated instance, not a raw JSON string.
                        # output_json intentionally stays a string (backward compat).
                        if output_pydantic:
                            validated_response = self._coerce_structured_output(validated_response, output_pydantic)
                        # Execute callback after validation
                        self._execute_callback_and_display(normalized_content, validated_response, time.time() - start_time, task_name, task_description, task_id)
                        return await self._atrigger_after_agent_hook(prompt, validated_response, start_time)
                    except Exception as e:
                        logger.error(f"Agent {self.name}: Guardrail validation failed for custom LLM: {e}")
                        # Rollback chat history on guardrail failure
                        self._rollback_chat_history_to(chat_history_length)
                        return self._guardrail_blocked_message(e)
                except (ToolExecutionError, BudgetExceededError):
                    raise
                except Exception as e:
                    self._last_stop_reason = "error"
                    # Rollback chat history if LLM call fails
                    self._rollback_chat_history_to(chat_history_length)
                    _get_display_functions()['display_error'](f"Error in LLM chat: {e}")
                    if logger.isEnabledFor(logging.DEBUG):
                        total_time = time.time() - start_time
                        logger.debug(f"Agent.achat failed in {total_time:.2f} seconds: {str(e)}")
                    if _is_fatal_model_error(e):
                        raise
                    return await self._anone_after_failed_turn(e)

            # For OpenAI client
            # Use the new _build_messages helper method; offload when memory is
            # active so synchronous memory/embedding lookups do not stall the loop.
            if getattr(self, "_memory_instance", None):
                messages, original_prompt = await asyncio.to_thread(
                    self._build_messages,
                    model_prompt,
                    temperature,
                    output_json,
                    output_pydantic,
                    tools=tools,
                    restore_durable=False,
                    memory_prefetch_context=memory_prefetch_context,
                )
            else:
                messages, original_prompt = self._build_messages(
                    model_prompt,
                    temperature,
                    output_json,
                    output_pydantic,
                    tools=tools,
                    restore_durable=False,
                    memory_prefetch_context=memory_prefetch_context,
                )
            if model_prompt is not prompt:
                original_prompt = prompt
            durable_context = self._get_durable_run_context()
            if durable_context is not None:
                messages = await durable_context.arestore_messages(messages, self.execute_tool)
            
            # Track messages THIS turn appends so a failure rolls back only our
            # own messages, never a concurrent turn's (see memory_mixin). The
            # default (OpenAI) path used to skip this, so its positional rollback
            # ``del chat_history[n:]`` erased a concurrent turn's interleaved
            # messages. Each achat() turn runs in its own task/context and
            # _clear_turn_tracking() ran at the top of this turn, so this list is
            # cleaned up when the next turn on this task starts.
            self._begin_turn_tracking()
            # As in chat(): late results come after the calls that this turn stores with its reply.
            if tools:
                _add_result = self._deferred_result_sink()
                _deferred = _DeferredResults(_add_result)
                _deferred.hold()
                _deferred_token = _turn_deferred.set((self, _deferred))
            else:
                _deferred = _deferred_token = None

            # Store chat history length for potential rollback
            chat_history_length = len(self.chat_history)
            
            # Normalize original_prompt for consistent chat history storage
            normalized_content = original_prompt
            if isinstance(original_prompt, list):
                # Extract text from multimodal prompts
                normalized_content = next((item["text"] for item in original_prompt if item.get("type") == "text"), "")
            
            _staged_commit = await self._astage_prompt(normalized_content, llm_prompt)
            commit_reply = partial(_staged_commit, deferred=_deferred) if _deferred is not None else _staged_commit

            # --- Proactive Context Budget Management (async standard OpenAI path) ---
            try:
                route, compacted_messages = await self._compute_context_budget_and_route_async(
                    messages=messages,
                    tools=tools,
                    system_prompt=None  # Already included in messages from _build_messages()
                )
                if compacted_messages is not messages:
                    messages[:] = compacted_messages
            except Exception as _ce2:
                if getattr(self, '_strict_hooks', False):
                    raise
                logger.debug(f"[proactive-context-async-standard] fallback: {_ce2}")
                
            # --- Context compaction (async standard OpenAI path) ---
            await self._apply_context_compaction_async(messages, _HookEvent or _get_hook_event())
            if self.context_manager:
                messages = await asyncio.to_thread(
                    self._apply_context_to_native_messages, messages, tools,
                )

            reflection_count = 0
            start_time = time.time()

            while True:
                try:
                    if self.verbose:
                        display_text = prompt
                        if isinstance(prompt, list):
                            display_text = next((item["text"] for item in prompt if item["type"] == "text"), "")
                        
                        if display_text and str(display_text).strip():
                            agent_tools = [t.__name__ if hasattr(t, '__name__') else str(t) for t in self.tools]
                            await _get_display_functions()['adisplay_instruction'](
                                f"Agent {self.name} is processing prompt: {display_text}",
                                console=self.console,
                                agent_name=self.name,
                                agent_role=self.role,
                                agent_tools=agent_tools
                            )

                    # Use the new _format_tools_for_completion helper method
                    formatted_tools = self._format_tools_for_completion(tools)
                    # Let hooks/plugins inspect or rewrite advertised tool definitions
                    formatted_tools = await self._aapply_before_tool_definitions_hook(formatted_tools)
                    
                    # NEW: Unified protocol dispatch path (Issue #1304) - Async version
                    # Enable unified dispatch by default for DRY and feature parity (sync/async consistent)
                    if getattr(self, '_use_unified_llm_dispatch', True):
                        # Build response_format for native structured output (parity with sync path)
                        schema_model = output_pydantic or output_json
                        response_format = None
                        if schema_model and self._supports_native_structured_output():
                            response_format = self._build_response_format(schema_model)
                        
                        # Use composition instead of runtime class mutation for safety
                        with _capture_tool_turns() as captured, _bind_native_call_options(self, tool_choice, seed):
                            response = await self._achat_completion_with_retry(
                                messages=messages,
                                temperature=temperature,
                                tools=formatted_tools,
                                stream=stream,
                                reasoning_steps=reasoning_steps,
                                task_name=task_name,
                                task_description=task_description,
                                task_id=task_id,
                                response_format=response_format,
                                cancel_token=_cancel,
                            )
                        
                        # The streaming client logs a failed request and returns None.
                        if response is None and not (_cancel is not None and getattr(_cancel, "is_set", lambda: False)()):
                            from ..errors import LLMError
                            raise LLMError("The model call returned no response; the log has the cause.",
                                           model_name=self.llm, agent_id=self.name, is_retryable=None)  # not known
                        # Process response - mirror sync _chat_impl behavior (lines ~1544-1602)
                        if not response:
                            # Rollback chat history on response failure
                            self._rollback_chat_history_to(chat_history_length)
                            return None
                        tool_turns = _tool_turns_for_response(captured, response)

                        # Extract response content using the same method as sync
                        response_text = self._extract_llm_response_content(response)
                        if isinstance(response_text, str) and not response_text.strip():
                            response_text = ""

                        # Handle output_json or output_pydantic if specified
                        if output_json or output_pydantic:
                            # Apply guardrail validation even for JSON output; the
                            # reply is committed to history/DB only once approved.
                            try:
                                validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, response_format=response_format, tool_turns=tool_turns)
                                await commit_reply(validated_response, tool_turns=tool_turns)
                                # Coerce into the requested Pydantic model so callers
                                # get a validated instance, not a raw JSON string.
                                # output_json intentionally stays a string (backward compat).
                                if output_pydantic:
                                    validated_response = self._coerce_structured_output(validated_response, output_pydantic)
                                # Execute callback after validation
                                self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                            except Exception as e:
                                logger.error(f"Agent {self.name}: Guardrail validation failed for JSON output: {e}")
                                # Rollback chat history on guardrail failure
                                self._rollback_chat_history_to(chat_history_length)
                                return self._guardrail_blocked_message(e)

                        # For regular responses (no self-reflection)
                        if not self.self_reflect:
                            # The assistant reply is committed to history/DB only
                            # after guardrail validation (below).
                            if self.verbose:
                                logger.debug(f"Agent {self.name} final response: {response_text}")
                            # Return only reasoning content if reasoning_steps is True
                            if reasoning_steps and hasattr(response, 'choices') and response.choices and hasattr(response.choices[0].message, 'reasoning_content') and response.choices[0].message.reasoning_content:
                                # Apply guardrail to reasoning content
                                try:
                                    validated_reasoning = await self._aapply_guardrail_with_retry(response.choices[0].message.reasoning_content, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, tool_turns=tool_turns)
                                    # Commit the approved text, not the unchecked answer.
                                    await commit_reply(validated_reasoning, tool_turns=tool_turns)
                                    # Execute callback after validation
                                    self._execute_callback_and_display(original_prompt, validated_reasoning, time.time() - start_time, task_name, task_description, task_id)
                                    return await self._atrigger_after_agent_hook(original_prompt, validated_reasoning, start_time)
                                except Exception as e:
                                    logger.error(f"Agent {self.name}: Guardrail validation failed for reasoning content: {e}")
                                    # Rollback chat history on guardrail failure
                                    self._rollback_chat_history_to(chat_history_length)
                                    return self._guardrail_blocked_message(e)
                            else:
                                # Apply guardrail to regular response content
                                try:
                                    validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, response_format=response_format, tool_turns=tool_turns)
                                    await commit_reply(validated_response, tool_turns=tool_turns)
                                    # Execute callback after validation
                                    self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                    return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                                except Exception as e:
                                    logger.error(f"Agent {self.name}: Guardrail validation failed: {e}")
                                    # Rollback chat history on guardrail failure
                                    self._rollback_chat_history_to(chat_history_length)
                                    return self._guardrail_blocked_message(e)
                        
                        # If self-reflection is enabled, implement reflection logic
                        if self.self_reflect:
                            # Implement async self-reflection similar to sync path
                            def answer_to_reflect_on():
                                return [
                                    {"role": "assistant", "content": response_text},
                                    {"role": "user", "content": f"""
Reflect on your previous response: '{response_text}'.
{self.reflect_prompt if self.reflect_prompt else "Identify any flaws, improvements, or actions."}
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'.
                            """},
                                ]

                            reflection_messages = messages + answer_to_reflect_on()
                            
                            reflection_count = 0
                            
                            while True:
                                try:
                                    # Check if OpenAI client is available for self-reflection
                                    if self._openai_client is None:
                                        # For custom LLMs, self-reflection with structured output is not supported
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection'](f"Agent {self.name}: Self-reflection with structured output is not supported for custom LLM providers. Skipping reflection.", console=self.console)
                                        # Return the original response without reflection
                                        try:
                                            validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, tool_turns=tool_turns)
                                            await commit_reply(validated_response, tool_turns=tool_turns)
                                            # Execute callback after validation
                                            self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                            return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                                        except Exception as e:
                                            logger.error(f"Agent {self.name}: Guardrail validation failed: {e}")
                                            # Rollback chat history on guardrail failure
                                            self._rollback_chat_history_to(chat_history_length)
                                            return self._guardrail_blocked_message(e)
                                    
                                    reflection_output = await self._areflect_natively(reflection_messages, temperature)
                                    
                                    if self.verbose:
                                        _get_display_functions()['display_self_reflection'](f"Agent {self.name} self reflection (using {self.reflect_llm if self.reflect_llm else self.llm}): reflection='{reflection_output.reflection}' satisfactory='{reflection_output.satisfactory}'", console=self.console)
                                    
                                    # Only consider satisfactory after minimum reflections
                                    if reflection_output.satisfactory == "yes" and reflection_count >= self.min_reflect - 1:
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection']("Agent marked the response as satisfactory after meeting minimum reflections", console=self.console)
                                        # Add to chat history and return
                                        try:
                                            validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, tool_turns=tool_turns)
                                            await commit_reply(validated_response, tool_turns=tool_turns)
                                            # Execute callback after validation
                                            self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                            return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                                        except Exception as e:
                                            logger.error(f"Agent {self.name}: Guardrail validation failed after reflection: {e}")
                                            # Rollback chat history on guardrail failure
                                            self._rollback_chat_history_to(chat_history_length)
                                            return self._guardrail_blocked_message(e)
                                    
                                    # Check if we've hit max reflections
                                    if reflection_count >= self.max_reflect - 1:
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection']("Maximum reflection count reached, returning current response", console=self.console)
                                        # Add to chat history and return
                                        try:
                                            validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, tool_turns=tool_turns)
                                            await commit_reply(validated_response, tool_turns=tool_turns)
                                            # Execute callback after validation
                                            self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                            return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                                        except Exception as e:
                                            logger.error(f"Agent {self.name}: Guardrail validation failed after max reflections: {e}")
                                            # Rollback chat history on guardrail failure
                                            self._rollback_chat_history_to(chat_history_length)
                                            return self._guardrail_blocked_message(e)
                                    
                                    # Regenerate response based on reflection
                                    regenerate_messages = reflection_messages + [
                                        {"role": "assistant", "content": f"Self Reflection: {reflection_output.reflection} Satisfactory?: {reflection_output.satisfactory}"},
                                        {"role": "user", "content": "Now regenerate your response using the reflection you made"}
                                    ]
                                    
                                    new_response = await self._achat_completion_with_retry(
                                        messages=regenerate_messages,
                                        temperature=temperature,
                                        tools=formatted_tools,
                                        stream=stream,
                                        reasoning_steps=reasoning_steps,
                                        task_name=task_name,
                                        task_description=task_description,
                                        task_id=task_id,
                                        response_format=response_format,
                                        cancel_token=_cancel,
                                    )
                                    
                                    if new_response:
                                        new_response_text = self._extract_llm_response_content(new_response)
                                        if isinstance(new_response_text, str):
                                            response_text = new_response_text if new_response_text.strip() else ""
                                        # The next round reflects on the new response
                                        reflection_messages = regenerate_messages + answer_to_reflect_on()
                                    
                                    reflection_count += 1
                                    
                                except (BudgetExceededError, InterruptedError):
                                    raise
                                except Exception as e:
                                    if self.verbose:
                                        _get_display_functions()['display_error'](f"Error in parsing self-reflection json {e}. Retrying", console=self.console)
                                    logger.error("Reflection parsing failed.", exc_info=True)
                                    reflection_count = self.max_reflect if is_hook_failure(e) else reflection_count + 1
                                    if reflection_count >= self.max_reflect:
                                        # Return original response after max reflection attempts
                                        try:
                                            validated_response = await self._aapply_guardrail_with_retry(response_text, original_prompt, temperature, tools, task_name, task_description, task_id, messages=messages, tool_turns=tool_turns)
                                            await commit_reply(validated_response, tool_turns=tool_turns)
                                            # Execute callback after validation
                                            self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                                            return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                                        except BudgetExceededError:
                                            raise
                                        except Exception as guard_e:
                                            logger.error(f"Agent {self.name}: Guardrail validation failed after reflection error: {guard_e}")
                                            # Rollback chat history on guardrail failure
                                            self._rollback_chat_history_to(chat_history_length)
                                            return self._guardrail_blocked_message(guard_e)
                                    continue
                        
                        # This should never be reached due to the returns above
                        # But adding as safety fallback
                        logger.warning(f"Agent {self.name}: Unexpected code path reached in unified dispatch")
                        return None
                    else:
                        # LEGACY: Check if OpenAI client is available
                        if self._openai_client is None:
                            error_msg = "OpenAI client is not initialized. Please provide OPENAI_API_KEY or use a custom LLM provider."
                            _get_display_functions()['display_error'](error_msg)
                            return None

                        response_format = None
                        tool_turns = []
                        if tools:
                            effective_tool_choice = tool_choice or getattr(self, '_yaml_tool_choice', None)
                            tool_call_kwargs = dict(
                                model=self.llm,
                                messages=messages,
                                tools=formatted_tools,
                            )
                            if temperature is not None:
                                tool_call_kwargs['temperature'] = temperature
                            if effective_tool_choice:
                                tool_call_kwargs['tool_choice'] = effective_tool_choice
                            response = await self._anative_request(
                                **tool_call_kwargs
                            )
                            response_text = await self._achat_completion(
                                response, tools, messages=messages, tool_turns=tool_turns,
                            )
                            if response_text is None:
                                self._rollback_unanswered_prompt()
                                self._execute_callback_and_display(
                                    original_prompt, None, time.time() - start_time, task_name, task_description, task_id,
                                )
                                return await self._atrigger_after_agent_hook(original_prompt, None, start_time)
                        elif output_json or output_pydantic:
                            response_format = {"type": "json_object"}
                            _json_kwargs = {}
                            if temperature is not None:
                                _json_kwargs['temperature'] = temperature
                            response = await self._anative_request(
                                model=self.llm,
                                messages=messages,
                                response_format=response_format,
                                **_json_kwargs
                            )
                            response_text = response.choices[0].message.content
                        else:
                            _plain_kwargs = {}
                            if temperature is not None:
                                _plain_kwargs['temperature'] = temperature
                            response = await self._anative_request(
                                model=self.llm,
                                messages=messages,
                                **_plain_kwargs
                            )
                        
                            response_text = response.choices[0].message.content

                        if not tools and not response_format and self.self_reflect:
                            reflection_count = 0
                            
                            while True:
                                reflection_prompt = f"""
Reflect on your previous response: '{response_text}'.
{self.reflect_prompt if self.reflect_prompt else "Identify any flaws, improvements, or actions."}
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'.
                                """
                                
                                # Add reflection prompt to messages
                                reflection_messages = messages + [
                                    {"role": "assistant", "content": response_text},
                                    {"role": "user", "content": reflection_prompt}
                                ]
                                
                                try:
                                    # Check if OpenAI client is available for self-reflection
                                    if self._openai_client is None:
                                        # For custom LLMs, self-reflection with structured output is not supported
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection'](f"Agent {self.name}: Self-reflection with structured output is not supported for custom LLM providers. Skipping reflection.", console=self.console)
                                        # Return the original response without reflection
                                        await commit_reply(response_text)
                                        if logger.isEnabledFor(logging.DEBUG):
                                            total_time = time.time() - start_time
                                            logger.debug(f"Agent.achat completed in {total_time:.2f} seconds")
                                        return await self._atrigger_after_agent_hook(original_prompt, response_text, start_time)
                                    
                                    reflection_output = await self._areflect_natively(reflection_messages, temperature)
                                    
                                    if self.verbose:
                                        _get_display_functions()['display_self_reflection'](f"Agent {self.name} self reflection (using {self.reflect_llm if self.reflect_llm else self.llm}): reflection='{reflection_output.reflection}' satisfactory='{reflection_output.satisfactory}'", console=self.console)
                                    
                                    # Only consider satisfactory after minimum reflections
                                    if reflection_output.satisfactory == "yes" and reflection_count >= self.min_reflect - 1:
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection']("Agent marked the response as satisfactory after meeting minimum reflections", console=self.console)
                                        break
                                    
                                    # Check if we've hit max reflections
                                    if reflection_count >= self.max_reflect - 1:
                                        if self.verbose:
                                            _get_display_functions()['display_self_reflection']("Maximum reflection count reached, returning current response", console=self.console)
                                        break
                                    
                                    # Regenerate response based on reflection
                                    regenerate_messages = reflection_messages + [
                                        {"role": "assistant", "content": f"Self Reflection: {reflection_output.reflection} Satisfactory?: {reflection_output.satisfactory}"},
                                        {"role": "user", "content": "Now regenerate your response using the reflection you made"}
                                    ]
                                    
                                    _regen_kwargs = {}
                                    if temperature is not None:
                                        _regen_kwargs['temperature'] = temperature
                                    new_response = await self._anative_request(
                                        model=self.llm,
                                        messages=regenerate_messages,
                                        **_regen_kwargs
                                    )
                                    self._record_model_llm_usage(
                                        *self._extract_llm_usage(new_response, model=self.llm), model=self.llm
                                    )
                                    response_text = new_response.choices[0].message.content
                                    reflection_count += 1
                                    
                                except (BudgetExceededError, InterruptedError):
                                    raise
                                except Exception as e:
                                    if self.verbose:
                                        _get_display_functions()['display_error'](f"Error in parsing self-reflection json {e}. Retrying", console=self.console)
                                    logger.error("Reflection parsing failed.", exc_info=True)
                                    reflection_count = self.max_reflect if is_hook_failure(e) else reflection_count + 1
                                    if reflection_count >= self.max_reflect:
                                        break
                                    continue
                        
                        if logger.isEnabledFor(logging.DEBUG):
                            total_time = time.time() - start_time
                            logger.debug(f"Agent.achat completed in {total_time:.2f} seconds")
                        
                        # Apply guardrail validation for OpenAI client response
                        try:
                            validated_response = await self._aapply_guardrail_with_retry(
                                response_text, original_prompt, temperature, tools, task_name,
                                task_description, task_id, messages=messages,
                                response_format=response_format, tool_turns=tool_turns,
                            )
                            if response_format and output_pydantic:
                                validated_response = self._coerce_structured_output(validated_response, output_pydantic)
                            await commit_reply(validated_response, tool_turns=tool_turns)
                            # Execute callback after validation
                            self._execute_callback_and_display(original_prompt, validated_response, time.time() - start_time, task_name, task_description, task_id)
                            return await self._atrigger_after_agent_hook(original_prompt, validated_response, start_time)
                        except Exception as e:
                            logger.error(f"Agent {self.name}: Guardrail validation failed for OpenAI client: {e}")
                            # Rollback chat history on guardrail failure
                            self._rollback_chat_history_to(chat_history_length)
                            return self._guardrail_blocked_message(e)
                except (ToolExecutionError, InterruptedError, BudgetExceededError):
                    raise
                except Exception as e:
                    self._last_stop_reason = "error"
                    _get_display_functions()['display_error'](f"Error in chat completion: {e}")
                    if logger.isEnabledFor(logging.DEBUG):
                        total_time = time.time() - start_time
                        logger.debug(f"Agent.achat failed in {total_time:.2f} seconds: {str(e)}")
                    # Rollback chat history so a failed async turn does not leave
                    # a dangling, unanswered user message (mirrors the sync path
                    # and achat()'s own guardrail handler).
                    self._rollback_chat_history_to(chat_history_length)
                    if _is_fatal_model_error(e):
                        raise
                    return await self._anone_after_failed_turn(e)
        except (InterruptedError, _RequestLimitCancelled):
            if chat_history_length is not None:
                self._rollback_chat_history_to(chat_history_length)
            raise
        except (asyncio.CancelledError, ToolExecutionError) as exc:
            stopped_turns = _take_tool_turns(exc)
            if stopped_turns:
                await commit_reply(_STOPPED_TURN, tool_turns=stopped_turns)
            if chat_history_length is not None:
                self._rollback_unanswered_prompt(cancelled=isinstance(exc, asyncio.CancelledError))
            raise
        except BudgetExceededError as exc:
            # Raised on every route, as chat() does.
            stopped_turns = _take_tool_turns(exc)
            if stopped_turns:
                await commit_reply(_STOPPED_TURN, tool_turns=stopped_turns)
            self._undo_turn_over_budget(rollback=chat_history_length is not None)
            raise
        except Exception as e:
            self._last_stop_reason = "error"
            _get_display_functions()['display_error'](f"Error in achat: {e}")
            if logger.isEnabledFor(logging.DEBUG):
                total_time = time.time() - start_time
                logger.debug(f"Agent.achat failed in {total_time:.2f} seconds: {str(e)}")
            # Rollback chat history so a failed async turn does not leave a
            # dangling, unanswered user message (mirrors the sync path).
            if chat_history_length is not None:
                self._rollback_chat_history_to(chat_history_length)
            # As in chat(), a budget stop reaches the caller, not a ``None`` reply.
            if _is_fatal_model_error(e):
                raise
            return await self._anone_after_failed_turn(e)
        finally:
            # Unregister this turn's ownership list from the process-wide
            # live-turn registry once the turn finishes (success or failure).
            # The sync path does this in _end_turn_tracking's finally; the async
            # path previously relied only on the *next* turn's
            # _clear_turn_tracking(), so a terminal achat/arun/astart left its
            # completed ownership globally registered and a later ephemeral()
            # cleanup treated its committed messages as still live. Rollback in
            # the except blocks above already read ownership before this runs.
            self._clear_turn_tracking()
            if _deferred is not None:
                _turn_deferred.reset(_deferred_token)
                _deferred.release()

    async def _achat_completion(self, response, tools, reasoning_steps=False, messages=None, *, tool_turns=None):
        """Async version of _chat_completion method.

        ``messages`` is the conversation that produced ``response``; it is kept in
        the follow-up request so the final answer still sees the user's question.
        """
        try:
            message = response.choices[0].message
            if not hasattr(message, 'tool_calls') or not message.tool_calls:
                return message.content

            from ..llm.openai_client import parse_tool_arguments
            results = []
            for tool_call in message.tool_calls:
                try:
                    function_name = tool_call.function.name
                    # Parse JSON arguments safely. A parse failure is NOT {}: a
                    # truncated/malformed argument string must not silently run
                    # the tool with defaults and be reported as success. Surface
                    # a retryable tool-error to the model instead (mirrors
                    # llm.py's _tool_arguments_parse_failed handling).
                    from .tool_execution import (
                        _TOOL_ARGUMENTS_PARSE_FAILED,
                        tool_arguments_parse_failed,
                        tool_parse_error_message,
                    )
                    try:
                        arguments = parse_tool_arguments(tool_call.function.arguments) if tool_call.function.arguments else {}
                    except (json.JSONDecodeError, TypeError) as json_error:
                        # TypeError: a custom client can hand back a non-text
                        # argument value, which json.loads rejects. Treat it the
                        # same as malformed JSON (mirrors llm.py's parser).
                        logger.error(f"Failed to parse tool arguments as JSON: {json_error}")
                        arguments = _TOOL_ARGUMENTS_PARSE_FAILED
                    if tool_arguments_parse_failed(arguments):
                        # Report the failure to streaming observers before skipping
                        # execution, so a malformed call is never silently dropped
                        # (mirrors the sync streaming path).
                        self._notify_tool_call(
                            function_name,
                            {},
                            None,
                            elapsed_time=0.0,
                            success=False,
                            agent_name=self.name,
                        )
                        error = tool_parse_error_message(function_name, getattr(tool_call, "id", None))
                        results.append((tool_call, error["content"]))
                        continue

                    # Find the matching tool by comparing every supported identifier:
                    # __name__ (plain callables), .name (BaseTool instances like
                    # BrowserBaseTool, or aliased FunctionTools), or the class name.
                    # Compare all candidates (not short-circuit) so an aliased .name
                    # that differs from __name__ still resolves and BaseTool
                    # subclasses without __name__ do not crash dispatch.
                    tool = next(
                        (t for t in tools if function_name in (
                            getattr(t, "__name__", None),
                            getattr(t, "name", None),
                            type(t).__name__,
                        )),
                        None,
                    )
                    if not tool:
                        _get_display_functions()['display_error'](f"Tool {function_name} not found")
                        continue

                    # Route through safety pipeline instead of direct execution.
                    # BEFORE_TOOL/AFTER_TOOL hooks (blocking, arg mutation and
                    # after-context aggregation) are fired once, guarded, inside
                    # execute_tool_async — no inline duplicate dispatch here.
                    # Pass the tools list to honor task-scoped tools
                    result = await self.execute_tool_async(
                        function_name,
                        arguments,
                        tool_call_id=getattr(tool_call, "id", None),
                        tools_override=tools,
                    )

                    if result is None:
                        # ``None`` marks a failed call below; this one succeeded.
                        from ..tools.result_encoding import EMPTY_TOOL_RESULT
                        result = EMPTY_TOOL_RESULT
                    results.append((tool_call, str(result)))
                except Exception as e:
                    _get_display_functions()['display_error'](f"Error executing tool {function_name}: {e}")

            # If we have results, format them into a response
            if results:
                # Preserve call IDs for guardrail retries and resume. The legacy
                # follow-up itself still consumes the combined text.
                if tool_turns is not None:
                    linked = [(call, text) for call, text in results if getattr(call, "id", None)]
                    if linked:
                        tool_turns.append({
                            "role": "assistant", "content": getattr(message, "content", None) or "",
                            "tool_calls": [call for call, _ in linked],
                        })
                        tool_turns.extend(
                            {"role": "tool", "tool_call_id": call.id, "content": text}
                            for call, text in linked
                        )
                formatted_results = "\n".join(text for _, text in results)
                if formatted_results:
                    if messages:
                        follow_up_messages = list(messages)
                    else:
                        follow_up_messages = [{"role": "system", "content": self.system_prompt}]
                    follow_up_messages.extend([
                        {"role": "assistant", "content": "Here are the tool results:"},
                        {"role": "user", "content": formatted_results + "\nPlease process these results and provide a final response."}
                    ])
                    try:
                        final_response = await self._anative_request(
                            model=self.llm,
                            messages=follow_up_messages,
                            temperature=1.0,
                            stream=True
                        )
                        full_response_text = ""
                        reasoning_content = ""
                        chunks = []
                        start_time = time.time()
                        
                        # Process stream without display_generating since streaming is active
                        async for chunk in final_response:
                            chunks.append(chunk)
                            if not chunk.choices:
                                # e.g. Azure content-filter annotation chunks
                                continue
                            if chunk.choices[0].delta.content:
                                full_response_text += chunk.choices[0].delta.content
                            
                            if reasoning_steps and hasattr(chunk.choices[0].delta, "reasoning_content"):
                                rc = chunk.choices[0].delta.reasoning_content
                                if rc:
                                    reasoning_content += rc

                        if not full_response_text.strip() and not reasoning_content.strip():
                            # No answer text (only annotation, contentless or
                            # whitespace-only chunks): fall back to the tool results via the
                            # except below.
                            raise ValueError("follow-up stream returned no answer text")
                        
                        console = self.console  # None unless verbose
                        if console is not None:
                            console.print()
                        
                        from .agent import _get_llm_functions
                        final_response = _get_llm_functions()['process_stream_chunks'](chunks)
                        # Return only reasoning content if reasoning_steps is True
                        if reasoning_steps and hasattr(final_response.choices[0].message, 'reasoning_content') and final_response.choices[0].message.reasoning_content:
                            return final_response.choices[0].message.reasoning_content
                        return final_response.choices[0].message.content if final_response else full_response_text

                    except InterruptedError:
                        raise
                    except Exception as e:
                        if is_hook_failure(e):
                            raise
                        _get_display_functions()['display_error'](f"Error in final chat completion: {e}")
                        return formatted_results
                return formatted_results
            return None
        except InterruptedError:
            raise
        except Exception as e:
            if is_hook_failure(e):
                raise
            _get_display_functions()['display_error'](f"Error in _achat_completion: {e}")
            return None

    def iter_stream(self, prompt: str, **kwargs):
        """Stream agent response as an iterator of chunks.
        
        App-friendly streaming. Yields response chunks without terminal display.
        Use this for building custom UIs or processing streams programmatically.
        
        Args:
            prompt: The input prompt to process
            **kwargs: Additional arguments:
                - display (bool): Show terminal output. Default: False
                - output (str): Output preset override
                
        Yields:
            str: Response chunks as they are generated
            
        Example:
            ```python
            agent = Agent(instructions="You are helpful")
            
            # Process stream programmatically
            full_response = ""
            for chunk in agent.iter_stream("Tell me a story"):
                full_response += chunk
                # Custom processing here
            
            # Or collect all at once
            response = "".join(agent.iter_stream("Hello"))
            ```
        """
        # Load history context
        self._load_history_context()
        
        # Force streaming, no display by default (app-friendly)
        kwargs['stream'] = True

        # Use the internal streaming generator (guardrail-bypass warning is
        # emitted inside _start_stream so it covers start(stream=True) too).
        # ``yield from``: closing this generator ends the turn at once, also while
        # the caller keeps a reference to it (a ``for`` leaves that to its deletion).
        yield from self._start_stream(prompt, **kwargs)
        
        # Auto-save session if enabled
        self._auto_save_session()

    @serial_stream_turn
    def _start_stream(self, prompt: str, **kwargs) -> Generator[str, None, None]:
        """Own the durable context for the complete streaming generator."""
        # A stream is a turn too: give it its own loop guard (as chat/achat get
        # via _enter_turn) so overlapping streams on a shared agent neither
        # exhaust nor inherit each other's per-turn limits. Bind it per step via
        # _yield_bound rather than holding it across yield so paused/interleaved
        # streams in the same context keep their own per-turn tool results.
        guard_slot = [self, None, _new_loop_window(self), []]
        # Record the streamed turn like chat()/achat() do, so a live replay can
        # show the agent running while its words stream (no-op when tracing is off).
        _trace_emitter = (_context_events or _get_context_events()).get_context_emitter()
        status = "completed"
        if _trace_emitter._enabled:
            _trace_emitter.agent_start(self.name, {"role": self.role, "goal": self.goal})
        # Cancellation and time limit, resolved once for the whole turn before its first
        # wait (explicit token first, then the interrupt controller, as chat() does).
        cancel = kwargs.get("cancel_token")
        kwargs["cancel_token"] = turn_token = self._turn_cancel_token(
            cancel if cancel is not None else getattr(self, "interrupt_controller", None),
            explicit=cancel is not None)
        try:
            # _start_stream_turn returns "failed" when a guardrail or hook blocks the turn
            # and "cancelled" when a cancel or time limit cut it, matching chat().
            status = (yield from _yield_bound(
                partial(_bind_turn_loop_guard, guard_slot),
                self._start_stream_turn(prompt, **kwargs),
            )) or status
            if status == "failed" and self._last_stop_reason == "completed":
                self._last_stop_reason = "error"
        except (GeneratorExit, InterruptedError):
            status = "cancelled"
            raise
        except BaseException:
            status = "failed"
            # The turn body may raise before it sets the field (or be replaced).
            if getattr(self, "_last_stop_reason", "completed") == "completed":
                self._last_stop_reason = "error"
            raise
        finally:
            if _trace_emitter._enabled:
                _trace_emitter.agent_end(self.name, {"status": status})
            if turn_token is not None:
                _note_stopped_turn(self, turn_token)
                turn_token.close()

    def _llm_takes_stream_slots(self):
        """Whether the LLM takes a rate-limit slot before each request of a stream, as it does in chat()."""
        return self._using_custom_llm and _uses_builtin_llm_request_limits(
            self.llm_instance, asynchronous=False, entry="get_response_stream")

    def _emit_stream_refusal_hooks(self, prompt, response, start_time, reason):
        """Emit ON_ERROR and AFTER_AGENT observers for a refused streamed turn."""
        self._last_stop_reason = "error"
        runner = getattr(self, "_hook_runner", None)
        if runner is None:
            return
        _he = _HookEvent or _get_hook_event()
        has_error = runner.registry.has_hooks(_he.ON_ERROR)
        has_after = (
            not getattr(self, "_in_skill_review", False)
            and runner.registry.has_hooks(_he.AFTER_AGENT)
        )
        refusal_error = self._last_error
        guardrail_error = self._last_guardrail_error
        for event, registered in ((_he.ON_ERROR, has_error), (_he.AFTER_AGENT, has_after)):
            if not registered:
                continue
            try:
                if event is _he.ON_ERROR:
                    from ..plugins.plugin import GuardrailBlocked
                    data = self._on_error_input(GuardrailBlocked(reason))
                else:
                    data = self._build_after_agent_input(prompt, response, start_time, tools_used=[])
                if data is not None:
                    runner.execute_sync(event, data)
            except Exception:
                logger.debug("%s hook dispatch failed", event.name, exc_info=True)
            finally:
                # A nested turn must not replace the outer refusal's outcome.
                self._last_stop_reason = "error"
                self._last_error = refusal_error
                self._last_guardrail_error = guardrail_error

    @configured_stream_turn
    def _start_stream_turn(self, prompt: str, **kwargs) -> Generator[str, None, Optional[str]]:
        self._last_stop_reason = "completed"
        self._last_error = None
        _turn_started = time.time()
        # Tools go to their sandbox before the first model call, once per
        # agent. Placed on chat/achat/_start_stream rather than run/start
        # because AgentTeam and AgentFlow call these three directly -- an
        # agent used inside a team would otherwise run its tools locally.
        if getattr(self, 'tools_run_on', None) is not None:
            from .tools_placement import ensure_tools_placed
            ensure_tools_placed(self)

        # Input-side guardrail runs BEFORE begin_durable_run so a rejected prompt
        # never opens (and therefore never finalizes) a durable run -- exact
        # parity with chat()/achat(), which validate input before begin_durable_run
        # and return early. Doing it here (not in _start_stream_impl) keeps a
        # blocked stream from being recorded as a "succeeded" durable run.
        if hasattr(self, '_validate_input_with_guardrail'):
            _in_ok, _in_prompt, _in_err = self._validate_input_with_guardrail(prompt)
            if not _in_ok:
                logger.warning(f"Agent {getattr(self, 'name', '')}: input blocked by guardrail: {_in_err}")
                self._last_guardrail_error = _in_err
                blocked_msg = self._guardrail_blocked_message(_in_err)
                self._emit_stream_refusal_hooks(prompt, blocked_msg, _turn_started, str(_in_err) if _in_err else blocked_msg)
                yield blocked_msg
                return "failed"
            prompt = _in_prompt

        # Same pre-turn checks as chat()/achat(): a streamed turn must not
        # bypass a configured rate limit or a blocking BEFORE_AGENT hook.
        if not self._llm_takes_stream_slots():
            _acquire_slot(getattr(self, '_rate_limiter', None), kwargs.get('cancel_token'))
        allowed, prompt, reason = self._prepare_before_agent_prompt_with_reason(prompt, kwargs.get("tools"))
        if not allowed:
            self._emit_stream_refusal_hooks(
                prompt, "", _turn_started, reason or "Execution blocked by BEFORE_AGENT hook",
            )
            return "failed"

        durable_context = None
        try:
            stream = self._start_stream_impl(prompt, **kwargs)
            if getattr(getattr(self, "execution", None), "durable", False):
                from .durable import begin_durable_run, bind_durable_run, end_durable_run

                durable_context, durable_token = begin_durable_run(self, prompt)
                if durable_context is not None:
                    end_durable_run(durable_token)
                    stream = _yield_bound(partial(bind_durable_run, durable_context), stream)
            try:
                status = yield from stream
            except Exception as exc:
                # The fallback request is a chat() turn, which has told on_error itself.
                self._record_raised_turn()
                if not getattr(exc, "_praisonai_stream_fallback_exhausted", False):
                    self._call_on_error(exc)
                raise
            if durable_context is not None:
                durable_context.finalize(status or "succeeded")
                self.execution.resume_run_id = None
            return status
        except ToolExecutionError as exc:
            if durable_context is not None and not exc.is_retryable:
                durable_context.finalize("failed")
                self.execution.resume_run_id = None
            raise
        except (GeneratorExit, InterruptedError):
            if durable_context is not None:
                durable_context.finalize("cancelled")
                self.execution.resume_run_id = None
            raise
        finally:
            if durable_context is not None:
                durable_context.close()

    def _start_stream_impl(self, prompt: str, **kwargs) -> Generator[str, None, Optional[str]]:
        """Stream generator for real-time response chunks."""
        # Warn if an output guardrail is configured: token-level streaming
        # yields chunks before a full response exists to validate, so the
        # guardrail cannot be applied without breaking the streaming contract.
        # This lives here (the single common streaming path) so both
        # iter_stream() and start(stream=True) surface the bypass loudly.
        if getattr(self, 'guardrail', None) is not None:
            logger.warning(
                f"Agent {getattr(self, 'name', '')}: output guardrail is not "
                "applied to streamed responses (iter_stream / stream=True). "
                "Use chat() for guardrail-validated output."
            )
        if self.self_reflect and not self._warned_no_stream_reflection:
            # The text has reached the caller before a round could judge it.
            self._warned_no_stream_reflection = True
            logger.warning(
                f"Agent {self.display_name}: reflection is not applied to streamed responses "
                "(iter_stream / stream=True). Use chat() or achat() for a reflected answer."
            )
        # Input-side guardrail validation is performed by _start_stream (before
        # begin_durable_run), so the prompt reaching this generator is already
        # validated/transformed. Kept out of this impl so a blocked prompt never
        # opens a durable run that would then finalize as "succeeded".
        # The turn's token comes from _start_stream. One that is already set stops
        # the turn before any request (F-09).
        _stream_cancel_token = kwargs.get('cancel_token')
        if _stream_cancel_token is not None and _stream_cancel_token.is_set():
            _note_stopped_turn(self, _stream_cancel_token)
            reason = getattr(_stream_cancel_token, "reason", None) or "cancelled before LLM call"
            raise InterruptedError(f"Agent stream cancelled: {reason}")
        # As in chat(): None means the agent's tools, an empty list no tools.
        tools = kwargs.get('tools')
        tool_param = self.tools if tools is None else tools
        # Once the caller sees text or a local tool starts, replay is unsafe.
        _yielded_text = False
        _tools_ran = False

        def _run_stream_tool(executor, *args, **tool_kwargs):
            """Run one tool of this stream, looking it up in this turn's tools as chat() does."""
            nonlocal _tools_ran
            _tools_ran = True
            scope_token = self._enter_turn_tool_scope(tools)
            try:
                return _run_in_turn(self, _stream_cancel_token, executor, *args, **tool_kwargs)
            finally:
                self._exit_turn_tool_scope(scope_token)

        durable_context = self._get_durable_run_context()

        def _restore_stream_history(messages):
            if durable_context is None:
                return messages
            scope_token = self._enter_turn_tool_scope(tools)
            try:
                return durable_context.restore_messages(list(messages), self.execute_tool)
            finally:
                self._exit_turn_tool_scope(scope_token)

        _round_open = False  # a round's calls have run without all their replies stored
        _own_prompt = None  # the user message this stream added to the history
        _prompt_stored = False  # that message is also in the session store
        _no_replay = False
        _steering_notes = []  # taken from the queue; a fallback request needs them again
        _tool_choice = kwargs.get('tool_choice') or getattr(self, '_yaml_tool_choice', None)
        # Final text of a completed stream; the after-turn pipeline runs once,
        # outside the try below, so its failure never triggers the fallback.
        _turn_started = time.time()
        _finished_text = None
        original_verbose = self.verbose
        try:
            # Reset the final display flag for each new conversation
            self._final_display_shown = False
            
            # Temporarily disable verbose mode to prevent console output conflicts during streaming
            self.verbose = False
            # Initialize persistence so streamed turns reach the session store
            # incrementally (Issue #5407). chat()/achat() do this already; the
            # streaming path previously skipped it, so an interrupted stream
            # persisted nothing at all.
            self._init_db_session()
            self._init_session_store()
            memory_prefetch_context = self._prefetch_memory(prompt)

            # Ephemeral attachments (images / data URIs) are folded into a
            # multimodal prompt so streaming turns reach vision models too,
            # matching chat()/achat(). Only the text is stored in history.
            attachments = kwargs.get('attachments')
            actual_prompt = self._add_knowledge_context(
                prompt,
                self._build_multimodal_prompt(prompt, attachments) if attachments else prompt,
                force=kwargs.get('force_retrieval', False),
                skip=kwargs.get('skip_retrieval', False),
            )

            # For custom LLM path, use the new get_response_stream generator
            if self._using_custom_llm:
                # Convert MCP tools if needed
                if tool_param is not None:
                    from .tool_execution import _loaded_mcp_class
                    MCP = _loaded_mcp_class()
                    if MCP is not None and isinstance(tool_param, MCP) and hasattr(tool_param, 'to_openai_tool'):
                        openai_tool = tool_param.to_openai_tool()
                        if openai_tool:
                            if isinstance(openai_tool, list):
                                tool_param = openai_tool
                            else:
                                tool_param = [openai_tool]
                
                _own_prompt = None  # the history entry this stream added
                # Normalize prompt content for chat history
                normalized_content = prompt
                if isinstance(prompt, list):
                    normalized_content = next((item["text"] for item in prompt if item.get("type") == "text"), "")
                
                try:
                    # Use the new streaming generator from LLM class
                    response_content = ""
                    # Compact before sending, exactly as the OpenAI-client
                    # branch below does. #4729 added compaction to that branch
                    # only, so a configured ContextManager -- auto-enabled
                    # whenever tools are present -- was still skipped for every
                    # agent routed through the custom-LLM path. The trigger is
                    # the routing flag, not the vendor: llm="openai/gpt-4o-mini"
                    # takes this branch too. Zero overhead when context=False.
                    stream_system_prompt = self._build_system_prompt(
                        tool_param,
                        memory_prefetch_context=memory_prefetch_context,
                    )
                    stream_history = _restore_stream_history(self.chat_history)
                    stream_sampling_kwargs = {}
                    if _tool_choice:
                        stream_sampling_kwargs['tool_choice'] = _tool_choice
                    if kwargs.get('max_tokens') is not None:
                        stream_sampling_kwargs['max_tokens'] = kwargs['max_tokens']
                    if kwargs.get('top_p') is not None:
                        stream_sampling_kwargs['top_p'] = kwargs['top_p']
                    # reasoning_effort travelled the same route as max_tokens
                    # and top_p -- collected by the caller, forwarded into
                    # start(), and then dropped, because this enumeration never
                    # listed it. llm.py already consumes it from here.
                    _stream_effort = kwargs.get(
                        'reasoning_effort', getattr(self, 'reasoning_effort', None))
                    if _stream_effort is not None:
                        stream_sampling_kwargs['reasoning_effort'] = _stream_effort
                    # Forward the cancellation token so a Stop/interrupt during
                    # the streamed tool phase short-circuits pending tool calls
                    # (Issue #5073). Reuses the token resolved once at the top
                    # of this turn.
                    if _stream_cancel_token is not None:
                        stream_sampling_kwargs['cancel_token'] = _stream_cancel_token
                    tool_executor = self._durable_sync_tool_executor(self.execute_tool)

                    @wraps(tool_executor)
                    def execute_stream_tool(*args, **tool_kwargs):
                        return _run_stream_tool(tool_executor, *args, **tool_kwargs)

                    from ..hooks import HookEvent as _HookEvent
                    stream_tools = self._tools_for_llm_instance(tool_param)

                    # Build the request once so BEFORE_LLM can inspect or
                    # rewrite exactly what get_response_stream() will send.
                    stream_llm_kwargs = {
                        'prompt': self._apply_prompt_templates(actual_prompt),
                        'system_prompt': stream_system_prompt,
                        'chat_history': list(self._history_before_turn(stream_history, normalized_content)),
                        'temperature': kwargs.get('temperature', 1.0),
                        'tools': stream_tools,
                        'output_json': kwargs.get('output_json'),
                        'output_pydantic': kwargs.get('output_pydantic'),
                        'verbose': False,  # Keep verbose false for streaming
                        'markdown': self.markdown,
                        'agent_name': self.name,
                        'agent_role': self.role,
                        'agent_tools': [t.__name__ if hasattr(t, '__name__') else str(t) for t in (tool_param or [])],
                        'task_name': kwargs.get('task_name'),
                        'task_description': kwargs.get('task_description'),
                        'task_id': kwargs.get('task_id'),
                        'execute_tool_fn': execute_stream_tool,
                        'parallel_tool_calls': getattr(getattr(self, "execution", None), "parallel_tool_calls", False),
                        'max_iterations': self._resolve_max_steps(),
                        'max_tool_calls_per_turn': self._resolve_max_tool_calls(),
                    }
                    if getattr(self, '_message_steering', None) is not None:
                        def drain_steering():
                            notes = self._drain_steering_messages()
                            inject_steering(_steering_notes, lambda: notes)
                            return notes
                        stream_llm_kwargs['steering_drain'] = drain_steering
                    stream_llm_kwargs.update(stream_sampling_kwargs)
                    _custom_llm_started = time.time()
                    _custom_llm_tally = []
                    _before_llm_input = self._custom_llm_before_input(stream_llm_kwargs)
                    if _before_llm_input is not None:
                        _before_llm_results = self._hook_runner.execute_sync(
                            _HookEvent.BEFORE_LLM, _before_llm_input
                        )
                        stream_llm_kwargs, _blocked = self._adopt_custom_llm_before(
                            stream_llm_kwargs, _before_llm_input, _before_llm_results
                        )
                        if _blocked:
                            yield self._refused_stream_text(prompt, _blocked, _turn_started)
                            return "failed"

                    if self.context_manager:
                        # Budget the accepted request before storing the original user turn.
                        request_history = [
                            *stream_llm_kwargs["chat_history"],
                            {"role": "user", "content": stream_llm_kwargs["prompt"]},
                        ]
                        compacted, _ = self._apply_context_management(
                            messages=request_history,
                            system_prompt=stream_llm_kwargs["system_prompt"] or "",
                            tools=stream_tools,
                        )
                        if compacted and compacted[-1].get("role") == "user":
                            stream_llm_kwargs["prompt"] = compacted[-1]["content"]
                            compacted = compacted[:-1]
                        stream_llm_kwargs["chat_history"] = list(compacted)

                    self._check_budget_before_request(
                        self._custom_llm_hook_messages(stream_llm_kwargs),
                        max_tokens=kwargs.get('max_tokens'),
                    )

                    _own_prompt = self._add_to_chat_history_if_not_duplicate(
                        "user", normalized_content, actual_prompt)
                    if _own_prompt is not None:
                        # Pair partial streamed output with its accepted prompt on resume.
                        _prompt_stored = self._persist_message("user", normalized_content)

                    # Keep this stream's tool records local even when generators interleave.
                    from ..llm.llm import LLM
                    tool_turns = []
                    if durable_context is None and isinstance(self.llm_instance, LLM):
                        stream_llm_kwargs["_tool_turns"] = tool_turns
                    if isinstance(self.llm_instance, LLM):
                        stream_llm_kwargs["output_continuation"] = getattr(
                            getattr(self, "execution", None), "output_continuation", True)

                    # Every model call this stream makes (the streamed one and
                    # any tool follow-ups) is recorded on the agent (F-08).
                    from ..llm.llm import LLM, _bind_agent_request_limiter
                    _bind_turn = self._llm_turn_binding(
                        self.llm_instance, _custom_llm_tally, live=True, suppress_display=True
                    )
                    _limiter = getattr(self, "_rate_limiter", None) if self._llm_takes_stream_slots() else None

                    @contextlib.contextmanager
                    def _bind_step():
                        with _bind_turn(), _bind_agent_request_limiter(
                                self.llm_instance, _limiter, _stream_cancel_token), self._next_model_binding(
                                self.llm_instance, self.llm, 0, lambda: not (_tools_ran or _yielded_text)):
                            yield

                    _start_custom = partial(self.llm_instance.get_response_stream, **stream_llm_kwargs)
                    if (_stream_cancel_token is None
                            or getattr(_start_custom.func, "__func__", None) is LLM.get_response_stream):
                        _custom_chunks = iter(_start_custom())  # LLM's own requests end with the turn
                    else:
                        _custom_chunks = _custom_stream_in_turn(_start_custom, _stream_cancel_token)
                    with contextlib.closing(_yield_bound(_bind_step, _custom_chunks)) as chunks:
                        for chunk in chunks:
                            if (response_content and chunk.startswith("Task interrupted: ")
                                    and _stream_cancel_token is not None and _stream_cancel_token.is_set()):
                                chunk = "\n\n" + chunk  # a notice, not the end of the cut sentence
                            response_content += chunk
                            # Flush the growing partial turn so an interrupt mid
                            # stream retains it in the store (Issue #5407, debounced).
                            self._persist_assistant_delta(response_content)
                            if chunk:
                                _yielded_text = True
                            yield chunk

                    _after_llm_input = self._custom_llm_after_input(
                        stream_llm_kwargs, response_content, _custom_llm_tally,
                        _custom_llm_started,
                    )
                    if _after_llm_input is not None:
                        self._hook_runner.execute_sync(_HookEvent.AFTER_LLM, _after_llm_input)
                    if tool_turns and response_content:
                        self._discard_partial_assistant_turn()
                        self._commit_assistant_reply(response_content, tool_turns=tool_turns)
                    else:
                        if response_content:
                            self._append_to_chat_history({"role": "assistant", "content": response_content})
                        else:  # no reply: leave no unanswered user message, as chat()
                            self._remove_unanswered_prompt(_own_prompt)
                        self._finalize_assistant_turn(response_content)
                    _finished_text = response_content

                except GeneratorExit:
                    # Consumer stopped iterating (e.g. Ctrl-C). Keep whatever
                    # was produced so --continue can recover it (Issue #5407).
                    self._persist_assistant_delta(response_content, force=True)
                    raise
                except ToolExecutionError as e:
                    stopped_turns = _take_tool_turns(e)
                    if stopped_turns:
                        self._discard_partial_assistant_turn()
                        self._commit_assistant_reply(_STOPPED_TURN, tool_turns=stopped_turns)
                    else:
                        self._remove_unanswered_prompt(_own_prompt)
                    raise
                except InterruptedError:
                    # A cancel is not a streaming failure: no error log.
                    self._remove_unanswered_prompt(_own_prompt)
                    raise
                except Exception as e:
                    # LLM keeps its tool messages to itself, so even after a tool
                    # ran only the unanswered user message is left here.
                    self._remove_unanswered_prompt(_own_prompt)
                    if _prompt_stored and not (_tools_ran or _yielded_text):
                        # The fallback sends the notes with the prompt, which it does not store again.
                        for note in _steering_notes:
                            self._persist_message("user", note["content"])
                    logger.error("Custom LLM streaming error: %s", _redacted(e))
                    raise
                    
            else:
                # For OpenAI-style models, implement proper streaming without display
                # Build messages using the helper method
                model_prompt = self._apply_prompt_templates(actual_prompt)
                schema_model = kwargs.get('output_pydantic') or kwargs.get('output_json')
                response_format = None  # as in chat()
                if schema_model and self._supports_native_structured_output():
                    response_format = self._build_response_format(schema_model)
                messages, original_prompt = self._build_messages(model_prompt, kwargs.get('temperature', 1.0),
                                                               kwargs.get('output_json'), kwargs.get('output_pydantic'),
                                                               tools=tool_param,
                                                               use_native_format=bool(response_format),
                                                               restore_durable=False,
                                                               memory_prefetch_context=memory_prefetch_context)
                messages = _restore_stream_history(messages)
                if model_prompt is not prompt:
                    original_prompt = prompt
                
                messages = self._apply_context_to_native_messages(messages, tool_param)
                _steering_drain = self._drain_steering_messages
                with self._preflight_steering() as steering_drain:
                    _steering_notes = inject_steering(messages, steering_drain)

                    # The same gate applies rewrites and refusals on every route.
                    messages, _before_llm_block = self._before_llm_gate(
                        messages, kwargs.get('temperature', 1.0)
                    )
                    if _before_llm_block is None:
                        # Check the rewritten payload before storing the prompt.
                        self._check_budget_before_request(messages, max_tokens=kwargs.get('max_tokens'))
                if _before_llm_block is not None:
                    self._record_steering(_steering_notes)  # the next turn sends them
                    yield self._refused_stream_text(
                        prompt, f"[LLM request blocked by hook: {_before_llm_block}]", _turn_started)
                    return "failed"

                # Normalize original_prompt for consistent chat history storage
                normalized_content = original_prompt
                if isinstance(original_prompt, list):
                    normalized_content = next((item["text"] for item in original_prompt if item.get("type") == "text"), "")
                
                # Prevent duplicate messages in chat history
                _own_prompt = self._add_to_chat_history_if_not_duplicate(
                    "user", normalized_content, actual_prompt)
                if _own_prompt is not None:
                    # Persist the user turn so a recovered partial assistant turn
                    # is paired with its prompt on resume (Issue #5407).
                    _prompt_stored = self._persist_message("user", normalized_content)
                else:
                    _prompt_stored = True  # the unanswered turn before this one stored it
                self._record_steering(_steering_notes)
                # The history entries of this stream alone: another turn may add its own meanwhile.
                _own_messages = [m for m in (_own_prompt, *_steering_notes) if m is not None]

                def _record_own(message):
                    self._append_to_chat_history(message)
                    _own_messages.append(message)

                _deferred = None

                # (emitter, start) of an llm_request with no llm_response yet,
                # so a failed stream still closes its trace pair (F-11).
                _open_llm_call = None
                provider_stream = None
                try:
                    # Check if OpenAI client is available
                    if self._openai_client is None:
                        raise ValueError("OpenAI client is not initialized. Please provide OPENAI_API_KEY or use a custom LLM provider.")
                    
                    # Format tools for OpenAI and let hooks/plugins inspect
                    # or rewrite the advertised definitions, exactly as the
                    # non-streaming path does.
                    formatted_tools = self._format_tools_for_completion(tool_param)
                    formatted_tools = self._apply_before_tool_definitions_hook(formatted_tools)
                    
                    # Create streaming completion directly without display function
                    completion_args = {
                        "model": self.llm,
                        "messages": messages,
                        "temperature": kwargs.get('temperature', 1.0),
                        "stream": True,
                        # The usage chunk (no choices) is the only token count a
                        # stream gets; copied into followup_args below (F-08).
                        "stream_options": {"include_usage": True},
                    }
                    if kwargs.get('max_tokens') is not None:
                        completion_args["max_tokens"] = kwargs['max_tokens']
                    if kwargs.get('top_p') is not None:
                        completion_args["top_p"] = kwargs['top_p']
                    # Native reasoning control. resolve_reasoning_params returns
                    # {} for "off", for an unset level, and for a model with no
                    # reasoning knob, so the default stays a no-op; a reasoning
                    # model gets reasoning_effort and Anthropic/Gemini get their
                    # thinking budget. completion_args is copied into
                    # followup_args below, so tool follow-ups inherit it.
                    _effort = kwargs.get(
                        'reasoning_effort', getattr(self, 'reasoning_effort', None))
                    if _effort is not None:
                        try:
                            from ..thinking.effort import resolve_reasoning_params
                            _reasoning = resolve_reasoning_params(_effort, self.llm)
                            for _key, _value in _reasoning.items():
                                # ``reasoning_effort`` is a native OpenAI SDK
                                # keyword; anything else (e.g. an extended-thinking
                                # ``thinking`` budget for an Anthropic/Gemini-named
                                # model reached over an OpenAI-compatible endpoint)
                                # is a provider-specific body field the OpenAI SDK
                                # rejects as a top-level kwarg, so route it through
                                # ``extra_body`` instead of raising TypeError.
                                if _key == "reasoning_effort":
                                    completion_args[_key] = _value
                                else:
                                    completion_args.setdefault(
                                        "extra_body", {})[_key] = _value
                        except ImportError:
                            pass
                    if response_format:
                        completion_args["response_format"] = response_format
                    if formatted_tools:
                        completion_args["tools"] = formatted_tools
                    if _tool_choice or getattr(self, 'tool_choice', None):
                        completion_args["tool_choice"] = _tool_choice or self.tool_choice

                    from ..llm.openai_client import (
                        _completion_to_stream_chunk, _normalize_chat_params, check_stream_end, parse_tool_arguments)
                    completion_args = _normalize_chat_params(completion_args)
                    _model_middleware = self._model_middleware(live=True, unused=self._reply_counter(self.llm))
                    request_args = completion_args
                    if _model_middleware is not None:
                        request_args = _normalize_chat_params(_model_middleware.prepare(completion_args))
                        _check_chat_cancelled(_stream_cancel_token)  # a hook may cancel the turn

                    from .run_outcome import classify_finish_reason
                    from ..llm._continuation import OutputContinuation, continue_cut_stream, is_structured
                    _continuation = OutputContinuation(
                        False if kwargs.get('output_json') or kwargs.get('output_pydantic')
                        or is_structured(completion_args.get('response_format'))
                        else getattr(getattr(self, "execution", None), "output_continuation", True))
                    _continuation.client = self._openai_client

                    def _close_quietly(stream):
                        try:
                            getattr(stream, "close", lambda: None)()
                        except Exception:
                            logger.debug("Failed to close native provider stream", exc_info=True)

                    def _new_part():
                        nonlocal _finish, _last
                        _finish = _last = None  # each part reports its own end

                    def _continue_with(sent_args, record_usage, on_budget_error=None):
                        """Return the function that asks for the rest of a cut answer."""
                        def send(stream_messages):
                            if record_usage() is False:  # billed on its own; False: over budget
                                return None
                            _check_chat_cancelled(_stream_cancel_token)
                            more_messages, blocked = self._before_llm_gate(
                                stream_messages, sent_args.get('temperature'))
                            if blocked is not None:
                                return None
                            try:
                                _cont_max_tokens = sent_args.get('max_tokens')
                                if _cont_max_tokens is None:
                                    _cont_max_tokens = sent_args.get('max_completion_tokens')
                                self._check_budget_before_request(
                                    more_messages, max_tokens=_cont_max_tokens)
                            except BudgetExceededError as exc:
                                if on_budget_error is not None:
                                    on_budget_error(exc)
                                    return None
                                raise
                            more_args = dict(sent_args, messages=more_messages)
                            if _model_middleware is not None:
                                more_args = _model_middleware.prepare(more_args)
                            _acquire_slot(getattr(self, "_rate_limiter", None), _stream_cancel_token)
                            client = self._openai_client.sync_client
                            more_args = _normalize_chat_params(more_args)
                            call = partial(_send_natively, client, client.chat.completions.create, _stream_cancel_token)
                            try:
                                try:
                                    more = call(_continuation.prepare(more_args, stream_messages))
                                except Exception as exc:
                                    _check_chat_cancelled(_stream_cancel_token)
                                    if not _continuation.retry_with_prompt(exc, more_args, stream_messages):
                                        raise
                                    _acquire_slot(getattr(self, "_rate_limiter", None), _stream_cancel_token)
                                    more = call(more_args)
                            except Exception as error:  # noqa: BLE001
                                _check_chat_cancelled(_stream_cancel_token)
                                # What was shown stays, reported as cut at the length limit.
                                logger.warning("Could not continue the cut answer: %s", error)
                                return None
                            _new_part()
                            return more if _model_middleware is None else _model_middleware.tee(more)
                        return send

                    def _record_stop(finish_chunk):
                        """Keep why a final answer ended, as chat() does."""
                        reason = finish_chunk is not None and classify_finish_reason(
                            finish_chunk.choices[0].finish_reason)
                        if reason and getattr(self, "_last_stop_reason", "completed") == "completed":
                            self._last_stop_reason = reason
                    
                    # Resolve stream emitter once before the loop so silent streams
                    # avoid allocating StreamEventEmitter or per-chunk StreamEvent objects.
                    import time as time_module
                    from ..llm._fast_views import FastView as _FastView
                    _stream_emitter = _existing_stream_emitter(self)
                    _emit_stream = _emitter_is_active(_stream_emitter)
                    StreamEvent = StreamEventType = None
                    if _emit_stream:
                        from ..streaming.events import StreamEvent, StreamEventType
                    from .memory_mixin import MemoryMixin as _MemoryMixin
                    _persist_fn = getattr(self, "_persist_assistant_delta", None)
                    _persist_overridden = (
                        _persist_fn is not None
                        and getattr(_persist_fn, "__func__", None) is not _MemoryMixin._persist_assistant_delta
                    )
                    _store = getattr(self, "_session_store", None)
                    _can_persist_delta = _persist_overridden or (
                        _store is not None
                        and getattr(self, "_session_id", None) is not None
                        and getattr(_store, "upsert_partial_assistant_message", None) is not None
                        and not self._is_ephemeral()
                    )

                    # Emit REQUEST_START event
                    request_start_perf = time_module.perf_counter()
                    if _emit_stream:
                        _stream_emitter.emit(StreamEvent(
                            type=StreamEventType.REQUEST_START,
                            timestamp=request_start_perf,
                            metadata={"model": self.llm, "message_count": len(messages)}
                        ))
                    
                    # Trace parity with the non-streaming path (F-11): one
                    # llm_request / llm_response pair per streamed model call.
                    _stream_trace = (_context_events or _get_context_events()).get_context_emitter()
                    _stream_trace.llm_request(
                        self.name, messages_count=len(messages), tokens_used=0,
                        model=self.llm if isinstance(self.llm, str) else None, messages=messages,
                    )
                    _open_llm_call = (_stream_trace, request_start_perf)
                    self._notify_llm('llm_start')
                    # Local setup errors can still fall back before this first request.
                    _no_replay = self._native_endpoint_retries() == 0
                    _client = self._openai_client.sync_client
                    try:
                        provider_stream = _send_natively(
                            _client, _client.chat.completions.create, _stream_cancel_token, request_args)
                    except Exception as request_error:
                        request_error._praisonai_request_failed = "stream"  # for stream_request_is_final()
                        raise
                    if _model_middleware is not None:
                        provider_stream = _model_middleware.tee(provider_stream)
                    
                    # Emit HEADERS_RECEIVED event
                    if _emit_stream:
                        _stream_emitter.emit(StreamEvent(
                            type=StreamEventType.HEADERS_RECEIVED,
                            timestamp=time_module.perf_counter()
                        ))
                    
                    # Stream the response chunks without display
                    response_parts = []
                    response_reasoning = []
                    stream_tool_calls = _StreamToolCalls()
                    first_token_emitted = False
                    last_content_time = None
                    # Track the text of the phase currently streaming so a
                    # GeneratorExit (consumer Ctrl-C) recovers *that* phase's
                    # answer. Before tools this is response_parts; after tools it
                    # becomes the post-tool follow-up answer. Without this the
                    # interrupt handler would force a stale (usually empty)
                    # pre-tool response_text over the real answer (Issue #5407).
                    active_stream = {"parts": response_parts, "text": "", "after_tools": False}
                    
                    _stream_usage = None
                    # Only what check_stream_end needs: keeping every chunk of a long
                    # answer costs memory and garbage collections.
                    _finish = _last = None
                    _part_usage = [0, 0, 0.0]  # tokens and cost of the parts before the last one
                    _part_budget_error = None

                    def _record_part():
                        nonlocal _stream_usage, _part_budget_error
                        if _stream_usage is None:
                            return
                        used, _stream_usage = self._extract_llm_usage(_stream_usage), None
                        for position, amount in enumerate(used):
                            _part_usage[position] += amount or 0
                        try:
                            self._record_model_llm_usage(*used, model=self.llm)
                        except BudgetExceededError as exc:
                            _part_budget_error = exc  # raised after the end events
                            return False

                    def _set_part_budget_error(exc):
                        nonlocal _part_budget_error
                        _part_budget_error = exc

                    _wrapped_continuation = _continuation.remaining > 0
                    if _wrapped_continuation:
                        provider_stream = continue_cut_stream(
                            provider_stream, completion_args["messages"], _continuation,
                            _continue_with(completion_args, _record_part, _set_part_budget_error), _close_quietly)
                    # A typed answer is the text of the last round only: hold each round's
                    # text until it is known that no tool call follows it.
                    _hold_text = bool(schema_model and completion_args.get("tools"))
                    try:
                        for chunk in provider_stream:
                            _last = chunk
                            if getattr(chunk, "usage", None):
                                _stream_usage = chunk
                            # Azure opens with a content-filter chunk and usage
                            # chunks carry no choices; skip them, as the follow-up
                            # loop below does (F-10).
                            choices = chunk.choices
                            if not choices:
                                continue
                            choice0 = choices[0]
                            if getattr(choice0, "finish_reason", None):
                                _finish = chunk
                            delta = choice0.delta
                            reasoning = (
                                delta._raw.get("reasoning_content")
                                if isinstance(delta, _FastView)
                                else getattr(delta, "reasoning_content", None)
                            )
                            if isinstance(reasoning, str) and reasoning:
                                response_reasoning.append(reasoning)
                                if _emit_stream:
                                    _stream_emitter.emit(StreamEvent(
                                        type=StreamEventType.DELTA_TEXT,
                                        timestamp=time_module.perf_counter(),
                                        content=reasoning,
                                        is_reasoning=True,
                                    ))
                            
                            # Ignore empty opening deltas when tracking emitted text.
                            chunk_content = delta.content
                            if chunk_content:
                                response_parts.append(chunk_content)
                                if _emit_stream:
                                    last_content_time = time_module.perf_counter()
                                    # Emit FIRST_TOKEN on first content
                                    if not first_token_emitted:
                                        _stream_emitter.emit(StreamEvent(
                                            type=StreamEventType.FIRST_TOKEN,
                                            timestamp=last_content_time,
                                            content=chunk_content
                                        ))
                                        first_token_emitted = True
                                    else:
                                        # Emit DELTA_TEXT for subsequent tokens
                                        _stream_emitter.emit(StreamEvent(
                                            type=StreamEventType.DELTA_TEXT,
                                            timestamp=last_content_time,
                                            content=chunk_content
                                        ))
                                
                                # Flush the growing partial turn so an interrupt
                                # mid stream retains it in the store (Issue #5407,
                                # debounced).
                                if _can_persist_delta:
                                    if _persist_overridden or time_module.monotonic() - getattr(self, "_partial_persist_last", 0.0) >= 0.2:
                                        self._persist_assistant_delta("".join(response_parts))
                                if not _hold_text:
                                    _yielded_text = True
                                    yield chunk_content
                            
                            # Handle tool calls (accumulate but don't yield as chunks)
                            tool_calls = getattr(delta, 'tool_calls', None)
                            if tool_calls:
                                for tool_call_delta in tool_calls:
                                    stream_tool_calls.add(tool_call_delta)
                    finally:
                        if not _wrapped_continuation:
                            _close_quietly(provider_stream)
                            provider_stream = None
                    
                    response_text = "".join(response_parts)
                    active_stream["text"] = response_text
                    active_stream["parts"] = None
                    check_stream_end([c for c in (_finish, _last) if c is not None], self._openai_client)
                    _stream_prompt_tokens = _stream_completion_tokens = 0
                    _stream_cost = None
                    _stream_budget_error = _part_budget_error
                    if _stream_usage is not None:  # one billed call (F-08)
                        _stream_prompt_tokens, _stream_completion_tokens, _stream_cost = (
                            self._extract_llm_usage(_stream_usage)
                        )
                        try:
                            self._record_model_llm_usage(
                                _stream_prompt_tokens, _stream_completion_tokens, _stream_cost, model=self.llm
                            )
                        except BudgetExceededError as exc:
                            _stream_budget_error = exc
                    _stream_prompt_tokens += _part_usage[0]
                    _stream_completion_tokens += _part_usage[1]
                    if _part_usage[0] or _part_usage[1]:
                        _stream_cost = (_stream_cost or 0) + _part_usage[2]
                    # Emit LAST_TOKEN and STREAM_END events after streaming loop
                    if _emit_stream:
                        if last_content_time:
                            _stream_emitter.emit(StreamEvent(
                                type=StreamEventType.LAST_TOKEN,
                                timestamp=last_content_time
                            ))
                        _stream_emitter.emit(StreamEvent(
                            type=StreamEventType.STREAM_END,
                            timestamp=time_module.perf_counter(),
                            metadata={"response_length": len(response_text)}
                        ))
                    _stream_trace.llm_response(
                        self.name,
                        duration_ms=(time_module.perf_counter() - request_start_perf) * 1000,
                        response_content=response_text,
                        prompt_tokens=_stream_prompt_tokens,
                        completion_tokens=_stream_completion_tokens,
                        cost_usd=_stream_cost or 0.0,
                    )
                    _open_llm_call = None
                    self._notify_llm(
                        'llm_end', tokens_in=_stream_prompt_tokens, tokens_out=_stream_completion_tokens,
                        cost=_stream_cost, usage=getattr(_stream_usage, "usage", None),
                        latency_ms=(time_module.perf_counter() - request_start_perf) * 1000,
                    )
                    self._emit_after_llm_hook(
                        messages, response_text, request_start_perf,
                        _stream_prompt_tokens, _stream_completion_tokens,
                        latency_ms=(time_module.perf_counter() - request_start_perf) * 1000,
                    )
                    
                    if _stream_budget_error is not None:
                        raise _stream_budget_error
                    # Handle any tool calls that were accumulated
                    tool_calls_data = stream_tool_calls.complete()
                    if _hold_text and response_text and not tool_calls_data:
                        _yielded_text = True
                        yield response_text
                    if tool_calls_data:
                        # Track the raw wire messages sent to the model across tool
                        # rounds separately from `_own_messages` / `chat_history`, so
                        # multimodal follow-ups reach the model on the wire without
                        # storing base64 blobs or un-normalized notes in chat_history.
                        _stream_tool_messages = []
                        # Run tool rounds until the model answers without calling a
                        # tool, bounded by the same step budget as chat() (Issue #6748).
                        _max_tool_rounds = self._resolve_max_steps()
                        _tool_round = 0
                        _max_tool_calls = self._resolve_max_tool_calls()
                        _tool_call_count = 0
                        _calls_skipped = False

                        while True:
                            _tool_round += 1
                            # Stored once the round is complete: a tool may run another turn of this
                            # agent, and a call without its reply is not a valid history.
                            _round_messages = []
                            _round_wire_messages = []

                            def _add_to_round(msg, wire_msg=None):
                                _round_messages.append(msg)
                                _round_wire_messages.append(msg if wire_msg is None else wire_msg)

                            def _store_round(held):
                                for _m, _note in held:
                                    if _put_deferred_result(_round_messages, _m, _note):
                                        if not self._is_ephemeral():
                                            self._store_deferred_result(_m, _note)  # the session has the note
                                    else:
                                        self._deferred_result_sink()(_m, _note)
                                _own_messages.extend(_round_messages)
                                _stream_tool_messages.extend(_round_wire_messages)
                                self._append_to_chat_history(*_round_messages)
                            # Drop any partial record for this turn before writing
                            # the authoritative tool-call assistant turn below so the
                            # store never keeps a stale partial (Issue #5407).
                            self._discard_partial_assistant_turn()
                            # From here the post-tool answer is the recoverable
                            # phase; reset the interrupt tracker so a Ctrl-C during
                            # the follow-up persists that answer, not the pre-tool
                            # text we just discarded (Issue #5407).
                            active_stream["after_tools"] = True
                            active_stream["text"] = ""
                            active_stream["parts"] = None
                            # Add assistant message with tool calls to the round
                            _continuation.finish_tool_turn()
                            assistant_message = {"role": "assistant", "content": response_text}
                            if response_reasoning:
                                assistant_message["reasoning_content"] = "".join(response_reasoning)
                            if tool_calls_data:
                                assistant_message["tool_calls"] = [
                                    {
                                        "id": tc['id'],
                                        "type": "function", 
                                        "function": tc['function']
                                    } for tc in tool_calls_data if tc['id']
                                ]
                            _round_open = True
                            if _deferred is None:
                                _deferred = _DeferredResults(self._deferred_result_sink())
                            _deferred.hold({tc['id'] for tc in tool_calls_data})
                            _add_to_round(assistant_message)
                            # Persist the assistant tool-call turn so resume replays
                            # it (Issue #3089).
                            self._persist_message(
                                "assistant",
                                response_text,
                                tool_calls=assistant_message.get("tool_calls"),
                            )

                            # Execute tool calls and add results to chat history.
                            # Media-bearing follow-up messages are deferred until all
                            # tool replies for this turn are appended, keeping the
                            # tool replies consecutive (provider contract).
                            _deferred_media_followups = []
                            # Same per-turn cap as chat(): calls over it only get a reply.
                            _run_calls, _over_limit = split_at_tool_limit(
                                tool_calls_data, _max_tool_calls, _tool_call_count)
                            _tool_call_count += len(_run_calls)
                            for tool_call in _run_calls:
                                if tool_call['id'] and tool_call['function']['name']:
                                    try:
                                        # Parse JSON arguments safely. A parse failure
                                        # is NOT {}: a truncated/malformed argument
                                        # string must not silently run the tool with
                                        # defaults and report success. Surface a
                                        # retryable tool-error to the model instead.
                                        from .tool_execution import (
                                            _TOOL_ARGUMENTS_PARSE_FAILED,
                                            tool_arguments_parse_failed,
                                            tool_parse_error_message,
                                        )
                                        try:
                                            parsed_args = parse_tool_arguments(tool_call['function']['arguments']) if tool_call['function']['arguments'] else {}
                                        except (json.JSONDecodeError, TypeError) as json_error:
                                            # TypeError: a non-text argument value also
                                            # cannot be parsed; treat it as malformed.
                                            logger.error(f"Failed to parse tool arguments as JSON: {json_error}")
                                            parsed_args = _TOOL_ARGUMENTS_PARSE_FAILED
                                        if tool_arguments_parse_failed(parsed_args):
                                            self._notify_tool_call(
                                                tool_call['function']['name'],
                                                {},
                                                None,
                                                elapsed_time=0.0,
                                                success=False,
                                                agent_name=self.name,
                                            )
                                            _err_msg = tool_parse_error_message(
                                                tool_call['function']['name'],
                                                tool_call['id'],
                                            )
                                            _add_to_round(_err_msg)
                                            self._persist_message(
                                                "tool",
                                                _err_msg["content"],
                                                tool_call_id=tool_call['id'],
                                            )
                                            continue

                                        executor = self._durable_sync_tool_executor(
                                            self.execute_tool
                                        )
                                        iteration_kwargs = (
                                            {"_durable_iteration_index": _tool_round - 1}
                                            if getattr(
                                                executor,
                                                "_accepts_durable_iteration",
                                                False,
                                            )
                                            else {}
                                        )
                                        _check_chat_cancelled(_stream_cancel_token)
                                        _tool_started = time_module.perf_counter()
                                        try:
                                            tool_result = _run_stream_tool(
                                                executor,
                                                tool_call['function']['name'],
                                                parsed_args,
                                                tool_call_id=tool_call.get('id'),
                                                **iteration_kwargs,
                                            )
                                        except Exception as _exec_error:
                                            # Streaming UIs only learn about tool
                                            # activity through this callback; report
                                            # the failure before re-raising.
                                            self._notify_tool_call(
                                                tool_call['function']['name'],
                                                parsed_args,
                                                {"error": str(_exec_error) or type(_exec_error).__name__},
                                                elapsed_time=time_module.perf_counter() - _tool_started,
                                                success=False,
                                                agent_name=self.name,
                                            )
                                            raise
                                        # A deferred result is registered and the
                                        # model gets its note, as on the
                                        # non-streaming path (F-13). Route same-round
                                        # updates through ``_deferred`` -> ``_store_round``
                                        # so both ``_round_messages`` and the persisted
                                        # session store replace the placeholder note.
                                        from ..llm.openai_client import _handle_native_deferred_result
                                        tool_result = _handle_native_deferred_result(
                                            tool_result, (), tool_call.get('id'),
                                            tool_call['function']['name'],
                                            history_sink=_deferred,
                                        )
                                        # Parity with the non-streaming path, which
                                        # fires 'tool_call' after every tool run.
                                        self._notify_tool_call(
                                            tool_call['function']['name'],
                                            parsed_args,
                                            tool_result,
                                            elapsed_time=time_module.perf_counter() - _tool_started,
                                            success=True,
                                            agent_name=self.name,
                                        )
                                        # Add tool result to chat history (multimodal-aware)
                                        from .tool_execution import build_tool_result_message_pair
                                        _pair = build_tool_result_message_pair(
                                            tool_result, tool_call['id'],
                                            function_name=tool_call['function']['name'], model=self.llm,
                                        )
                                        if _pair:
                                            _tool_msg, _followup_msg = _pair
                                            _hist_tool_msg = self._normalize_tool_turn(_tool_msg)
                                            _add_to_round(_hist_tool_msg, wire_msg=_tool_msg)
                                            # The session keeps the reply's text, not the media, as chat() does.
                                            tool_content = _hist_tool_msg["content"]
                                            if _followup_msg:
                                                _deferred_media_followups.append(_followup_msg)
                                        else:
                                            from ..tools.result_encoding import serialize_tool_result
                                            tool_content = serialize_tool_result(tool_result)
                                            _add_to_round({
                                                "role": "tool",
                                                "tool_call_id": tool_call['id'],
                                                "content": tool_content
                                            })
                                        # Persist the tool-result turn (Issue #3089).
                                        self._persist_message(
                                            "tool",
                                            tool_content,
                                            tool_call_id=tool_call['id'],
                                        )
                                    except ToolExecutionError:
                                        raise
                                    except Exception as tool_error:
                                        logger.error(f"Tool execution error in streaming: {tool_error}")
                                        # Add error result to chat history
                                        _add_to_round({
                                            "role": "tool", 
                                            "tool_call_id": tool_call['id'],
                                            "content": f"Error: {str(tool_error)}"
                                        })
                                        self._persist_message(
                                            "tool",
                                            f"Error: {str(tool_error)}",
                                            tool_call_id=tool_call['id'],
                                        )

                            for tool_call in _over_limit:
                                _calls_skipped = True
                                _limit_msg = tool_limit_message(
                                    tool_call['function']['name'], tool_call['id'], _max_tool_calls)
                                _add_to_round(_limit_msg)
                                self._persist_message("tool", _limit_msg["content"], tool_call_id=tool_call['id'])

                            # Flush deferred media follow-ups to wire messages only
                            # (not chat_history) after all tool replies.
                            _round_wire_messages.extend(_deferred_media_followups)

                            _deferred.release(_store_round)
                            _round_open = False
                            self._last_stop_reason = "completed"  # not that of a turn a tool ran meanwhile

                            # Ask the model for the answer now that the tools have
                            # run. Without this the generator ends here: the tool
                            # results sit in chat history, nothing is yielded, and
                            # the caller receives an empty stream with no error --
                            # indistinguishable from a model that had nothing to
                            # say. The non-streaming path already does this round
                            # trip, so the two disagreed about whether an answer
                            # existed at all.
                            #
                            # Reuse the original `messages` (system prompt, output
                            # constraints, memory context and the user turn) rather
                            # than `_own_messages`, which omits the system turn
                            # and would let the follow-up ignore the agent role and
                            # output format. Append only the tool turns produced by
                            # this stream, not what another turn added meanwhile.
                            if _stream_cancel_token is not None and _stream_cancel_token.is_set():
                                reason = getattr(_stream_cancel_token, "reason", None) or "cancelled during tools"
                                raise InterruptedError(f"Agent stream cancelled: {reason}")
                            followup_args = dict(completion_args)
                            release_tool_choice(followup_args)
                            followup_args['messages'] = (
                                list(messages) + _stream_tool_messages
                            )
                            _notes = inject_steering(followup_args['messages'], _steering_drain)
                            self._record_steering(_notes)
                            _own_messages.extend(_notes)
                            _stream_tool_messages.extend(_notes)
                            followup_args['stream'] = True
                            # A tool follow-up is another streamed request, so
                            # it goes through the same BEFORE_LLM gate: a deny
                            # stops before dispatch and a rewrite is adopted.
                            followup_args['messages'], _followup_block = self._before_llm_gate(
                                followup_args['messages'], followup_args.get('temperature')
                            )
                            if _followup_block is not None:
                                refusal = self._refused_stream_text(
                                    prompt, f"[LLM request blocked by hook: {_followup_block}]", _turn_started)
                                yield "\n\n" + refusal if _yielded_text else refusal
                                return "failed"
                            if _tool_call_count >= _max_tool_calls and 'tools' in followup_args:
                                followup_args['tool_choice'] = "none"  # budget spent: answer now
                            # Keep the tools so the model can take further steps, as
                            # chat() does; drop them only on the last allowed round
                            # so the turn ends with an answer (Issue #6748).
                            if _tool_round >= _max_tool_rounds:
                                followup_args.pop('tools', None)
                                followup_args.pop('tool_choice', None)
                                followup_args.pop('parallel_tool_calls', None)
                            _unprepared = followup_args  # a continuation passes the middleware itself
                            if _model_middleware is not None:
                                followup_args = _model_middleware.prepare(followup_args)
                            followup_args = _normalize_chat_params(followup_args)

                            # Re-check emitter in case a tool registered callbacks.
                            _stream_emitter = _existing_stream_emitter(self)
                            _emit_stream = _emitter_is_active(_stream_emitter)
                            if _emit_stream and StreamEvent is None:
                                from ..streaming.events import StreamEvent, StreamEventType

                            # Bracket the follow-up with stream events so consumers
                            # see request/terminal telemetry for the answer too --
                            # the STREAM_END above referred only to the tool-call
                            # round, before any answer existed.
                            if _emit_stream:
                                _stream_emitter.emit(StreamEvent(
                                    type=StreamEventType.REQUEST_START,
                                    timestamp=time_module.perf_counter(),
                                    metadata={
                                        "model": self.llm,
                                        "message_count": len(followup_args['messages']),
                                        "phase": "post_tool_answer",
                                    }
                                ))

                            followup_parts = []
                            active_stream["parts"] = followup_parts
                            active_stream["text"] = ""
                            followup_reasoning = []
                            followup_last_content_time = None
                            _followup_started = time_module.perf_counter()
                            _stream_trace.llm_request(
                                self.name, messages_count=len(followup_args['messages']), tokens_used=0,
                                model=self.llm if isinstance(self.llm, str) else None,
                                messages=followup_args['messages'],
                            )
                            _open_llm_call = (_stream_trace, _followup_started)
                            self._notify_llm('llm_start')
                            _followup_usage = None
                            _next_stream_calls = _StreamToolCalls()
                            # Retry only creation, never the tool or a partial stream.
                            attempt = 0
                            while True:
                                _check_chat_cancelled(_stream_cancel_token)
                                _acquire_slot(getattr(self, "_rate_limiter", None), _stream_cancel_token)
                                try:
                                    _client = self._openai_client.sync_client
                                    provider_stream = _send_natively(
                                        _client, _client.chat.completions.create, _stream_cancel_token, followup_args)
                                    break
                                except Exception as exc:
                                    from ..llm.error_classifier import _unverified_stream_fallback_params
                                    plain = followup_args.get('stream') and _unverified_stream_fallback_params(
                                        exc, logger, self.llm, self, followup_args)
                                    if plain:  # repeat this request without streaming; the tools ran
                                        delay, followup_args = 0, plain
                                    else:
                                        delay = self._followup_delay(exc, attempt) if self._native_endpoint_retries() else None
                                    if delay is None:
                                        raise
                                    _sleep_unless_cancelled(delay, _stream_cancel_token)
                                    attempt += 1
                            if not followup_args.get('stream'):
                                provider_stream = iter([_completion_to_stream_chunk(provider_stream)])
                            if _model_middleware is not None:
                                provider_stream = _model_middleware.tee(provider_stream)
                            _finish = _last = _refusal = None
                            _followup_part_budget_error = None
                            _followup_part_usage = [0, 0, 0.0]  # the parts before the last one

                            def _record_followup_part():
                                nonlocal _followup_usage, _followup_part_budget_error
                                if _followup_usage is None:
                                    return
                                used, _followup_usage = self._extract_llm_usage(_followup_usage), None
                                for position, amount in enumerate(used):
                                    _followup_part_usage[position] += amount or 0
                                try:
                                    self._record_model_llm_usage(*used, model=self.llm)
                                except BudgetExceededError as exc:
                                    _followup_part_budget_error = exc  # raised after the end events
                                    return False

                            def _set_followup_budget_error(exc):
                                nonlocal _followup_part_budget_error
                                _followup_part_budget_error = exc

                            _wrapped_followup = _continuation.remaining > 0
                            if _wrapped_followup:
                                provider_stream = continue_cut_stream(
                                    provider_stream, _unprepared["messages"], _continuation,
                                    _continue_with(_unprepared, _record_followup_part, _set_followup_budget_error),
                                    _close_quietly)
                            try:
                                for followup_chunk in provider_stream:
                                    _last = followup_chunk
                                    if getattr(followup_chunk, "usage", None):
                                        _followup_usage = followup_chunk
                                    _fchoices = followup_chunk.choices
                                    if not _fchoices:
                                        continue
                                    _fchoice0 = _fchoices[0]
                                    if getattr(_fchoice0, "finish_reason", None):
                                        _finish = followup_chunk
                                    _fdelta = _fchoice0.delta
                                    _refusal = _refusal or getattr(_fdelta, "refusal", None)
                                    reasoning = (
                                        _fdelta._raw.get("reasoning_content")
                                        if isinstance(_fdelta, _FastView)
                                        else getattr(_fdelta, "reasoning_content", None)
                                    )
                                    if isinstance(reasoning, str) and reasoning:
                                        followup_reasoning.append(reasoning)
                                        if _emit_stream:
                                            _stream_emitter.emit(StreamEvent(
                                                type=StreamEventType.DELTA_TEXT,
                                                timestamp=time_module.perf_counter(),
                                                content=reasoning,
                                                is_reasoning=True,
                                            ))
                                    _ftool_calls = getattr(_fdelta, 'tool_calls', None)
                                    if _ftool_calls:
                                        for _tcd in _ftool_calls:
                                            _next_stream_calls.add(_tcd)
                                    piece = _fdelta.content
                                    if piece:
                                        followup_parts.append(piece)
                                        if _emit_stream:
                                            event_type = (
                                                StreamEventType.FIRST_TOKEN
                                                if followup_last_content_time is None
                                                else StreamEventType.DELTA_TEXT
                                            )
                                            followup_last_content_time = time_module.perf_counter()
                                            _stream_emitter.emit(StreamEvent(
                                                type=event_type,
                                                timestamp=followup_last_content_time,
                                                content=piece,
                                            ))
                                        # Flush the post-tool answer incrementally too so
                                        # an interrupt during the follow-up keeps it
                                        # (Issue #5407, debounced).
                                        if _can_persist_delta:
                                            if _persist_overridden or time_module.monotonic() - getattr(self, "_partial_persist_last", 0.0) >= 0.2:
                                                self._persist_assistant_delta("".join(followup_parts))
                                        if not _hold_text:
                                            _yielded_text = True
                                            yield piece
                            finally:
                                if not _wrapped_followup:
                                    _close_quietly(provider_stream)
                                    provider_stream = None
                            followup_text = "".join(followup_parts)
                            active_stream["text"] = followup_text
                            active_stream["parts"] = None
                            check_stream_end([c for c in (_finish, _last) if c is not None], self._openai_client)
                            _notice = ""
                            from .run_outcome import classify_finish_reason
                            if not followup_text and _tool_round >= _max_tool_rounds and not classify_finish_reason(
                                    _finish and _finish.choices[0].finish_reason, _refusal):
                                # Steps spent and still no answer: say so, as chat() does.
                                from ..llm.llm import LLM
                                _notice = LLM.STEP_LIMIT_FALLBACK_MESSAGE
                                if _emit_stream:
                                    followup_last_content_time = time_module.perf_counter()
                                    _stream_emitter.emit(StreamEvent(
                                        type=StreamEventType.FIRST_TOKEN,
                                        timestamp=followup_last_content_time,
                                        content=_notice,
                                    ))
                            _followup_prompt_tokens = _followup_completion_tokens = 0
                            _followup_cost = None
                            _followup_budget_error = _followup_part_budget_error
                            if _followup_usage is not None:  # the follow-up is billed too (F-08)
                                _followup_prompt_tokens, _followup_completion_tokens, _followup_cost = (
                                    self._extract_llm_usage(_followup_usage)
                                )
                                try:
                                    self._record_model_llm_usage(
                                        _followup_prompt_tokens, _followup_completion_tokens, _followup_cost, model=self.llm
                                    )
                                except BudgetExceededError as exc:
                                    _followup_budget_error = exc
                            _followup_prompt_tokens += _followup_part_usage[0]
                            _followup_completion_tokens += _followup_part_usage[1]
                            if _followup_part_usage[0] or _followup_part_usage[1]:
                                _followup_cost = (_followup_cost or 0) + _followup_part_usage[2]
                            if _emit_stream:
                                if followup_last_content_time:
                                    _stream_emitter.emit(StreamEvent(
                                        type=StreamEventType.LAST_TOKEN,
                                        timestamp=followup_last_content_time
                                    ))
                                _stream_emitter.emit(StreamEvent(
                                    type=StreamEventType.STREAM_END,
                                    timestamp=time_module.perf_counter(),
                                    metadata={"response_length": len(followup_text or _notice)}
                                ))
                            _stream_trace.llm_response(
                                self.name,
                                duration_ms=(time_module.perf_counter() - _followup_started) * 1000,
                                response_content=followup_text,
                                prompt_tokens=_followup_prompt_tokens,
                                completion_tokens=_followup_completion_tokens,
                                cost_usd=_followup_cost or 0.0,
                            )
                            _open_llm_call = None
                            self._notify_llm(
                                'llm_end', tokens_in=_followup_prompt_tokens, tokens_out=_followup_completion_tokens,
                                cost=_followup_cost, usage=getattr(_followup_usage, "usage", None),
                                latency_ms=(time_module.perf_counter() - _followup_started) * 1000,
                            )
                            self._emit_after_llm_hook(
                                followup_args['messages'], followup_text, _followup_started,
                                _followup_prompt_tokens, _followup_completion_tokens,
                                latency_ms=(time_module.perf_counter() - _followup_started) * 1000,
                            )
                            if _followup_budget_error is not None:
                                raise _followup_budget_error
                            _next_tool_calls = _next_stream_calls.complete()
                            if _next_tool_calls and _tool_round < _max_tool_rounds:
                                # Another round of tools: run them and ask again.
                                # Past the budget the calls are ignored even if a
                                # server returns them without tools offered.
                                tool_calls_data = _next_tool_calls
                                response_text = followup_text
                                response_reasoning = followup_reasoning
                                continue
                            if _hold_text and followup_text:
                                _yielded_text = True
                                yield followup_text
                            if _notice:
                                followup_text = active_stream["text"] = _notice
                                _yielded_text = True
                                yield followup_text
                            if followup_text:
                                if _calls_skipped or _tool_round >= _max_tool_rounds:
                                    self._last_stop_reason = "max_steps"
                                _record_stop(_finish)
                                _record_own(
                                    {"role": "assistant", "content": followup_text}
                                )
                                # Finalize the post-tool answer so resume sees a
                                # completed turn, not a dangling partial (Issue
                                # #5407).
                                self._finalize_assistant_turn(followup_text)
                                _finished_text = followup_text
                            else:
                                # Tools ran and the model then said nothing. Simply
                                # returning here is indistinguishable from a model
                                # that had nothing to say, and that is exactly how
                                # this reached users: the generator ended having
                                # yielded not one character, and the caller could
                                # only report "no output" for a turn whose tools
                                # had all succeeded. Fail loudly instead.
                                raise RuntimeError(
                                    "the model called {} tool(s) and then returned "
                                    "no answer".format(len(tool_calls_data)))
                            break
                    else:
                        _record_stop(_finish)
                        # Add complete response to chat history (text-only response)
                        if response_text:
                            _record_own({"role": "assistant", "content": response_text})
                        else:
                            self._remove_from_chat_history(_own_messages)
                        # Finalize the streamed turn in the store (Issue #5407).
                        self._finalize_assistant_turn(response_text)
                        _finished_text = response_text

                except GeneratorExit:
                    # Consumer stopped iterating (e.g. Ctrl-C). Keep whatever
                    # the *current* phase produced so --continue can recover it.
                    # After a tool round the recoverable text is the post-tool
                    # follow-up answer, not the pre-tool response_text that was
                    # already discarded (Issue #5407).
                    _active_parts = active_stream["parts"]
                    _partial_text = (
                        "".join(_active_parts)
                        if _active_parts is not None
                        else active_stream["text"]
                    )
                    self._persist_assistant_delta(_partial_text, force=True)
                    raise
                except ToolExecutionError as e:
                    if _round_open:
                        from ..llm._helpers import _answer_open_calls
                        _results = len(_round_messages)
                        _answer_open_calls(e, _round_messages)
                        for _m in _round_messages[_results:]:
                            self._persist_message("tool", _m["content"], tool_call_id=_m["tool_call_id"])
                        if _deferred is not None:
                            _deferred.release(_store_round)
                    elif not _tools_ran:
                        self._remove_from_chat_history(_own_messages)
                    raise
                except (InterruptedError, BudgetExceededError):
                    # A cancel or a budget stop is not a streaming failure: no fallback request.
                    self._remove_from_chat_history(_own_messages)
                    raise
                except Exception as e:
                    if _open_llm_call is not None:
                        _trace, _started = _open_llm_call
                        _open_llm_call = None
                        _trace.llm_response(
                            self.name,
                            duration_ms=(time_module.perf_counter() - _started) * 1000,
                            finish_reason="error",
                            response_content=str(e),
                        )
                    logger.error("OpenAI streaming error: %s", _redacted(e))
                    if not _tools_ran:
                        self._remove_from_chat_history(_own_messages)
                    from ..llm.error_classifier import _is_billing_error
                    # Without credit the same request fails again: end the turn, here and in the outer handler.
                    _no_replay = _no_replay or _is_billing_error(e)
                    if _tools_ran or _yielded_text or _no_replay or is_hook_failure(e):
                        raise
                    # Fall back to simulated streaming (preserving newlines/indentation)
                    response = self._stream_fallback_chat(
                        self._prompt_with_steering(prompt, _steering_notes), kwargs, e, _prompt_stored)
                    if response:
                        tokens = re.findall(r'\S+\s*|\s+', self._assistant_reply_text(response))
                        chunk_size = max(1, len(tokens) // 20)
                        for i in range(0, len(tokens), chunk_size):
                            yield "".join(tokens[i:i + chunk_size])
                except BaseException:
                    # Ctrl-C or an exit inside a tool. The open round is not in the history
                    # yet; finished rounds stay, and a prompt nothing answered goes.
                    if _round_open and _tool_round == 1:
                        self._remove_from_chat_history(_own_messages)
                    raise
                finally:
                    if _deferred is not None:
                        _deferred.release()
                    close_stream = getattr(provider_stream, "close", None)
                    if callable(close_stream):
                        try:
                            close_stream()
                        except Exception:
                            logger.debug("Failed to close native provider stream", exc_info=True)
            
        except (ToolExecutionError, InterruptedError, BudgetExceededError) as e:
            # Callers must not replay the turn.
            e._praisonai_tools_ran = _tools_ran or getattr(e, "_praisonai_tools_ran", False)
            raise
        except Exception as e:
            self.verbose = original_verbose
            e._praisonai_tools_ran = _tools_ran or getattr(e, "_praisonai_tools_ran", False)
            if e._praisonai_tools_ran or _yielded_text:
                # Preserve the provider exception after a committed stream.
                hint = self._endpoint_not_found_hint(e)
                if hint:
                    if hasattr(e, "add_note"):
                        e.add_note(hint.strip())
                    else:
                        logger.warning("%s", hint.strip())
                raise
            if getattr(e, '_praisonai_stream_fallback_exhausted', False):
                raise
            # The LLM has asked without streaming too, so chat() helps only with what it adds.
            if getattr(e, '_praisonai_retries_spent', False) and not (
                    self._get_next_fallback_model(0) or getattr(self._retry_config, 'recovery_cycles', 0)):
                _no_replay = True
            if _no_replay or is_hook_failure(e):
                # Match chat's failed-turn contract without another request.
                self._last_stop_reason = "error"
                if _is_fatal_model_error(e):
                    from ..errors import LLMError
                    if isinstance(e, LLMError):
                        raise
                    raise LLMError(str(e) + self._endpoint_not_found_hint(e),
                                   model_name=self.llm, agent_id=self.name, is_retryable=False) from e
                self._none_after_failed_turn(e)
                return "failed"
            # Graceful fallback to non-streaming if streaming fails
            logger.warning("Streaming failed, falling back to regular response: %s", _redacted(e))
            response = self._stream_fallback_chat(
                self._prompt_with_steering(prompt, _steering_notes), kwargs, e, _prompt_stored)
            if response:
                yield self._assistant_reply_text(response)
        finally:
            self.verbose = original_verbose
            _note_stopped_turn(self, _stream_cancel_token)
        # The fallback path above goes through chat(), which runs its own
        # after-turn pipeline; only a completed stream sets _finished_text.
        if _finished_text is not None:
            scope_token = self._enter_turn_tool_scope(tools)
            try:
                self._finish_stream_turn(prompt, _finished_text, _turn_started)
            finally:
                self._exit_turn_tool_scope(scope_token)
        if getattr(_stream_cancel_token, "_observed", False):
            return "cancelled"  # recorded as chat() records it, though a notice ended the stream

    def _chat_uses_other_endpoint(self, has_tools: bool) -> bool:
        """Whether chat() sends to the Responses API what the stream sent to Chat Completions."""
        try:
            if self._using_custom_llm:
                return has_tools and self.llm_instance._should_use_responses_api({})
            return self._openai_client._use_responses_api(self.llm)
        except Exception:  # noqa: BLE001 - an own LLM or client object: assume that it differs
            return True

    def _stream_fallback_chat(self, prompt: str, kwargs: Dict[str, Any], streaming_error: BaseException,
                              prompt_stored: bool = False) -> Optional[str]:
        """Run the non-streaming ``chat()`` after a streaming attempt failed.

        ``start(stream=True)`` hands ``_start_stream_impl`` the caller's raw
        kwargs with ``stream=True`` already set. Forwarding them to ``chat()``
        unchanged broke the fallback in two ways (#4719): ``stream=True``
        reached the sync adapter, which refuses to stream; and any sampling
        knob ``chat()`` does not declare (``max_tokens``, ``top_p``...) raised
        ``TypeError`` before a request was made. The desktop passes
        ``max_tokens`` on every turn, so its fallback never worked.

        This builds the call from the subset of kwargs ``chat()`` actually
        accepts (introspected, so subclass overrides are honoured), forces
        ``stream=False``, and -- if the fallback fails as well -- raises that
        failure chained ``from`` the original streaming exception so the real
        cause is not lost.
        """
        import inspect

        # Replay-safety gate (#3860): reissuing chat() after a streaming failure
        # is still a provider replay. When the turn exposes tools and the
        # streaming failure is replay-unsafe (a post-dispatch read timeout /
        # connection reset, possibly wrapped by the LLM path as the cause of a
        # generic error), a tool call may already have run server-side, so the
        # turn must not be re-issued. Surface the original failure instead. A
        # tool-less turn (or a pre-dispatch failure) keeps falling back.
        request_tools = kwargs.get('tools')
        side_effecting = bool(request_tools if request_tools is not None else getattr(self, 'tools', None))
        if side_effecting:
            try:
                from praisonaiagents.llm.error_classifier import is_replay_unsafe_chain
            except Exception:  # noqa: BLE001 - never let classification break fallback
                is_replay_unsafe_chain = None
            if is_replay_unsafe_chain is not None and is_replay_unsafe_chain(streaming_error):
                logger.warning(
                    "Not falling back to non-streaming chat() on a tool turn: the "
                    "streaming failure is replay-unsafe (post-dispatch); surfacing "
                    "the original error to avoid re-executing the turn."
                )
                raise streaming_error

        try:
            parameters = inspect.signature(self.chat).parameters
        except (TypeError, ValueError):
            parameters = {}
        accepts_var_kwargs = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
        )
        accepted = {
            name for name, p in parameters.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        accepted.discard('prompt')

        fallback_kwargs = {
            key: value for key, value in kwargs.items()
            if accepts_var_kwargs or key in accepted
        }
        dropped = sorted(set(kwargs) - set(fallback_kwargs))
        if dropped:
            logger.debug(
                f"Streaming fallback: dropping kwargs chat() does not accept: {dropped}"
            )
        # The fallback is, by definition, the non-streaming path.
        if accepts_var_kwargs or 'stream' in accepted:
            fallback_kwargs['stream'] = False
        else:
            fallback_kwargs.pop('stream', None)

        # The streamed turn already records agent_start/agent_end; keep chat()
        # from recording the same turn a second time.
        durable_context = self._get_durable_run_context()
        if durable_context is not None:
            durable_context.prepare_stream_fallback()
        _sent = _stream_sent_before_agent.set(self)
        _traced = _stream_traced_agent.set(self)
        _stored = _stream_stored_prompt.set(self if prompt_stored else None)
        from ..llm.error_classifier import stream_request_is_final
        _failed = _failed_stream_request.set(
            (self, streaming_error)
            if stream_request_is_final(streaming_error, other_endpoint=self._chat_uses_other_endpoint(side_effecting))
            else None)
        try:
            return self.chat(prompt, **fallback_kwargs)
        except Exception as fallback_error:
            logger.error(
                f"Streaming failed ({streaming_error!r}) and the non-streaming "
                f"fallback also failed ({fallback_error!r})"
            )
            try:
                fallback_error._praisonai_stream_fallback_exhausted = True
                fallback_error._praisonai_tools_ran = True  # chat() may have run some
            except Exception:
                logger.debug("Could not mark the stream fallback error as exhausted", exc_info=True)
            if fallback_error is streaming_error:
                raise
            raise fallback_error from streaming_error
        finally:
            _failed_stream_request.reset(_failed)
            _stream_traced_agent.reset(_traced)
            _stream_stored_prompt.reset(_stored)
            _stream_sent_before_agent.reset(_sent)

    def _helper_model(self, model=None):
        """The model for a helper request: ``model``, the configured ``small_model`` or this agent's own."""
        if not isinstance(self.llm, str):
            return None
        if model is None:
            try:
                from ..config.loader import get_small_model
                model = get_small_model(primary_model=self.llm)
            except Exception:
                logger.debug("Small-model lookup failed; using %s", self.llm, exc_info=True)
        return model or self.llm

    def _fit_helper_input(self, text, frame, max_tokens):
        """``text`` cut to what the helper model can read beside ``frame`` and its answer, or None."""
        from ..context.budgeter import resolved_model_limit
        from ..context.manager import _fit_user_message
        from ..context.tokens import estimate_message_tokens, estimate_messages_tokens
        # Unknown model names use a conservative window.
        limit = resolved_model_limit(self._helper_model() or "") or 8192
        room = limit - max_tokens - estimate_messages_tokens([{"role": "user", "content": frame}])
        message = {"role": "user", "content": text}
        if estimate_message_tokens(message) > room:
            message = _fit_user_message(message, room)
        return message and message["content"]

    def _helper_dispatcher(self, model=None):
        """The dispatcher for a helper request to ``model``, or None to ask this agent's own model.

        Like a fallback model, it is asked at this agent's endpoint with its key, unless
        its ``provider/`` prefix names another provider.
        """
        model = self._helper_model(model)
        if model is None:
            return None
        bare = model.removeprefix("openai/")
        if bare == self.llm.removeprefix("openai/"):
            return None
        if "/" in bare or self._using_custom_llm:
            from ..llm import create_llm_dispatcher
            if "/" not in bare and self.llm.startswith("openai/"):
                bare = f"openai/{bare}"  # one server, so one prefix: _fallback_llm_for keeps the endpoint
            return create_llm_dispatcher(llm_instance=self._fallback_llm_for(bare))
        return self._build_fallback_dispatcher(bare)

    def _ask_helper_model(self, prompt, *, model=None, max_tokens=None, response_format=None):
        """Ask one question for the agent itself, such as a summary, and return the text.

        Uses this agent's route, endpoint, key, rate limit, hooks, cost count and budget. The
        question stays out of the chat history. ``model``: see :meth:`_helper_model`.
        Raises when there is no answer.
        """
        from ..utils.async_bridge import run_coroutine_from_any_context
        stop_reason = getattr(self, "_last_stop_reason", None)
        token = _helper_request.set((self, max_tokens))
        try:
            return run_coroutine_from_any_context(
                self._aask_model(
                    prompt,
                    dispatcher=self._helper_dispatcher(model),
                    sync_rate_limit=True,
                    response_format=response_format,
                )
            )
        finally:
            _helper_request.reset(token)
            self._last_stop_reason = stop_reason  # the turn's own

    def _helper_request_kwargs(self, dispatcher):
        """What a helper request sends differently from a turn: its own limit, and no stored copy at OpenAI."""
        helper = _helper_request.get()
        if helper is None or helper[0] is not self:
            return {}
        options = {} if helper[1] is None else {"max_tokens": helper[1]}
        client = getattr(getattr(dispatcher, "adapter", None), "client", None)
        if client is not None and not getattr(client, "base_url", None):
            options["store"] = False
        return options

    async def _aask_model(self, prompt, *, dispatcher=None, sync_rate_limit=False, response_format=None):
        """One request without tools and events, outside of the chat history."""
        turn = _active_turn_cancel.get()
        cancel_token = turn[1] if turn is not None and turn[0] is self else None
        response = await self._execute_unified_achat_completion(
            messages=[{"role": "user", "content": prompt}],
            cancel_token=cancel_token,
            temperature=0.3,
            tools=None,
            stream=False,
            response_format=response_format,
            emit_events=False,
            _sync_rate_limit=sync_rate_limit,
            _dispatcher=dispatcher,
        )
        _check_chat_cancelled(cancel_token)
        text = str(self._extract_llm_response_content(response) or "").strip()
        if not text:
            raise ValueError("The model returned an empty answer")
        return text

    def _create_llm_summarize_function(self, *, sync_rate_limit=False):
        """
        Create an async LLM summarization function for context compaction.
        
        Returns a callable that takes a prompt and returns an LLM response.
        """
        async def llm_summarize_async(prompt: str) -> str:
            """Call the agent's LLM to summarize text."""
            try:
                return await self._aask_model(prompt, sync_rate_limit=sync_rate_limit)
            except Exception as e:
                logger.warning(f"LLM summarization call failed: {e}")
                raise
        
        return llm_summarize_async

    def _resolve_compaction_max_tokens(self, execution_cfg):
        """
        Resolve the compaction trigger budget.

        An explicit ``ExecutionConfig.max_context_tokens`` always wins. When it
        is unset, size the trigger to the active model's context window (reusing
        the model-aware ``budgeter`` the in-loop path already uses) instead of a
        flat default, so large-context models are not compacted prematurely.
        Falls back to a static default only for the offline / unknown-model case.
        """
        _explicit = getattr(execution_cfg, 'max_context_tokens', None)
        if _explicit:
            return _explicit
        try:
            from ..context.budgeter import get_model_limit, get_output_reserve
            model_name = self.llm if isinstance(self.llm, str) else DEFAULT_MODEL
            limit = get_model_limit(model_name)
            reserve = get_output_reserve(model_name)
            return max(1, int(limit * 0.8) - reserve)
        except Exception:
            return 8000

    def _apply_context_compaction(self, messages, hook_event_class):
        """
        Apply context compaction to messages if enabled (sync version).
        
        Args:
            messages: List of messages to potentially compact
            hook_event_class: Hook event class to use for before/after hooks
            
        Returns:
            bool: True if compaction was applied, False otherwise
        """
        _execution_cfg = getattr(self, 'execution', None)
        if not (_execution_cfg and getattr(_execution_cfg, 'context_compaction', False)):
            return False
            
        try:
            from ..compaction.strategy import CompactionStrategy
            
            _max_tok = self._resolve_compaction_max_tokens(_execution_cfg)
            _strategy = getattr(_execution_cfg, 'compaction_strategy', None) or CompactionStrategy.TRUNCATE
            
            # Create LLM summarization function if strategy is LLM_SUMMARIZE
            _llm_fn = None
            if _strategy == CompactionStrategy.LLM_SUMMARIZE:
                try:
                    _llm_fn = self._create_llm_summarize_function(sync_rate_limit=True)
                except Exception as e:
                    logger.warning(f"Failed to create LLM summarize function: {e}")
            
            _compactor = self._get_or_create_compactor(
                max_tokens=_max_tok,
                strategy=_strategy,
                llm_summarize_fn=_llm_fn,
                slot="_explicit_compactor",
            )
            
            if not _compactor.needs_compaction(messages):
                if self._proactive_compaction_config() is not None:
                    should_pre = getattr(_compactor, "should_precompute", None)
                    if should_pre is not None and should_pre(messages):
                        _compactor.precompute(
                            messages,
                            cancel_token=self._active_compaction_cancel_token(),
                        )
                return False
                
            # Execute BEFORE_COMPACTION hook
            try:
                self._hook_runner.execute_sync(
                    hook_event_class.BEFORE_COMPACTION, self._compaction_hook_payload(messages)
                )
            except Exception as e:
                logger.warning(f"BEFORE_COMPACTION hook failed: {e}")
                if getattr(self, '_strict_hooks', False):
                    raise

            self._run_pre_compaction_memory_flush(messages, _compactor)
            
            # Perform compaction
            with protect_turn(getattr(self, 'interrupt_controller', None)):
                if _strategy == CompactionStrategy.LLM_SUMMARIZE and _llm_fn:
                    # Drive the async summariser through the shared bridge so it runs
                    # correctly whether or not a loop is already running (FastAPI /
                    # Jupyter / a bot handler). The previous code caught bare
                    # RuntimeError from ``asyncio.run`` ("event loop already
                    # running") and silently downgraded LLM summarisation to naive
                    # truncation whenever a loop was live; the bridge removes that
                    # spurious fallback so the real summariser always runs. Provider
                    # errors inside the summariser remain best-effort (see
                    # ``_llm_summarize_async``, which falls back to a naive summary on
                    # failure) — compaction never hard-fails the turn.
                    from ..utils.async_bridge import run_coroutine_from_any_context
                    compacted_msgs, _cr = run_coroutine_from_any_context(
                        _compactor.compact_async(messages)
                    )
                else:
                    compacted_msgs, _cr = _compactor.compact(messages)
            
            messages[:] = compacted_msgs  # in-place update so callers see the change
            logger.info(
                f"[compaction] {self.name}: {_cr.original_tokens}→{_cr.compacted_tokens} tokens "
                f"({_cr.messages_removed} messages removed, strategy={_cr.strategy_used.value})"
            )
            
            # Execute AFTER_COMPACTION hook  
            try:
                self._hook_runner.execute_sync(hook_event_class.AFTER_COMPACTION, self._after_compaction_hook_payload(_cr))
            except Exception as e:
                logger.warning(f"AFTER_COMPACTION hook failed: {e}")
                if getattr(self, '_strict_hooks', False):
                    raise
                    
            return True
            
        except Exception as _ce:
            if getattr(self, '_strict_hooks', False):
                raise
            logger.debug(f"[compaction] skipped (non-fatal): {_ce}")
            return False

    async def _apply_context_compaction_async(self, messages, hook_event_class):
        """
        Apply context compaction to messages if enabled (async version).
        
        Args:
            messages: List of messages to potentially compact
            hook_event_class: Hook event class to use for before/after hooks
            
        Returns:
            bool: True if compaction was applied, False otherwise
        """
        _execution_cfg = getattr(self, 'execution', None)
        if not (_execution_cfg and getattr(_execution_cfg, 'context_compaction', False)):
            return False
            
        try:
            from ..compaction.strategy import CompactionStrategy
            
            _max_tok = self._resolve_compaction_max_tokens(_execution_cfg)
            _strategy = getattr(_execution_cfg, 'compaction_strategy', None) or CompactionStrategy.TRUNCATE
            
            # Create LLM summarization function if strategy is LLM_SUMMARIZE
            _llm_fn = None
            _proactive_enabled = self._proactive_compaction_config() is not None
            if _strategy == CompactionStrategy.LLM_SUMMARIZE:
                try:
                    _llm_fn = (
                        self._create_llm_summarize_function(sync_rate_limit=True)
                        if _proactive_enabled
                        else self._create_llm_summarize_function()
                    )
                except Exception as e:
                    logger.warning(f"Failed to create LLM summarize function: {e}")
            
            _compactor = self._get_or_create_compactor(
                max_tokens=_max_tok,
                strategy=_strategy,
                llm_summarize_fn=_llm_fn,
                slot="_explicit_compactor",
            )
            
            if not _compactor.needs_compaction(messages):
                if self._proactive_compaction_config() is not None:
                    should_pre = getattr(_compactor, "should_precompute", None)
                    if should_pre is not None and should_pre(messages):
                        _compactor.precompute(
                            messages,
                            cancel_token=self._active_compaction_cancel_token(),
                        )
                return False
                
            # Execute BEFORE_COMPACTION hook
            try:
                await self._hook_runner.execute(
                    hook_event_class.BEFORE_COMPACTION, self._compaction_hook_payload(messages)
                )
            except Exception as e:
                logger.warning(f"BEFORE_COMPACTION hook failed: {e}")
                if getattr(self, '_strict_hooks', False):
                    raise

            await self._arun_pre_compaction_memory_flush(messages, _compactor)
            
            # Perform compaction (use async version when available)
            with protect_turn(getattr(self, 'interrupt_controller', None)):
                if _strategy == CompactionStrategy.LLM_SUMMARIZE and _llm_fn:
                    compacted_msgs, _cr = await _compactor.compact_async(messages)
                else:
                    compacted_msgs, _cr = _compactor.compact(messages)
            
            # If messages is the same object as chat_history, replace chat history
            # Otherwise, update the passed messages list in-place
            if messages is self.chat_history:
                self._replace_chat_history(compacted_msgs)
            else:
                messages[:] = compacted_msgs
            logger.info(
                f"[compaction] {self.name}: {_cr.original_tokens}→{_cr.compacted_tokens} tokens "
                f"({_cr.messages_removed} messages removed, strategy={_cr.strategy_used.value})"
            )
            
            # Execute AFTER_COMPACTION hook  
            try:
                await self._hook_runner.execute(hook_event_class.AFTER_COMPACTION, self._after_compaction_hook_payload(_cr))
            except Exception as e:
                logger.warning(f"AFTER_COMPACTION hook failed: {e}")
                if getattr(self, '_strict_hooks', False):
                    raise
                    
            return True
            
        except Exception as _ce:
            if getattr(self, '_strict_hooks', False):
                raise
            logger.debug(f"[compaction] skipped (non-fatal): {_ce}")
            return False

    def _emit_stream_unavailable(self):
        """Tell stream consumers this turn falls back to one whole answer (X-04).

        Emitted where a sync adapter refuses to stream; a no-op when nothing is
        listening, and never raises into the fallback.
        """
        emitter = _existing_stream_emitter(self)
        if emitter is None or not getattr(emitter, 'has_callbacks', False):
            return
        try:
            from ..streaming.events import StreamEvent, StreamEventType
            emitter.emit(StreamEvent(
                type=StreamEventType.STREAM_UNAVAILABLE,
                content="Streaming is not supported here; the answer arrives in one piece.",
                agent_id=getattr(self, 'name', None),
            ))
        except Exception as _e:
            logger.debug(f"Failed to emit STREAM_UNAVAILABLE stream event: {_e}")

    def _emit_retry_stream_event(self, *, attempt, max_attempts, delay, reason):
        """Emit a ``StreamEventType.RETRY`` event during backoff.

        Lets consumers (e.g. the CLI stream-json bridge) render a live
        "retrying in Ns (attempt k/N)" status instead of appearing hung.
        Guarded by ``has_callbacks`` so it stays zero-overhead when nothing is
        listening, and never raises into the retry loop.
        """
        emitter = _existing_stream_emitter(self)
        if emitter is None or not getattr(emitter, 'has_callbacks', False):
            return
        try:
            from ..streaming.events import StreamEvent, StreamEventType
            emitter.emit(self._build_retry_stream_event(
                StreamEvent, StreamEventType,
                attempt=attempt, max_attempts=max_attempts, delay=delay, reason=reason,
            ))
        except Exception as _re:
            logger.debug(f"Failed to emit RETRY stream event: {_re}")

    async def _aemit_retry_stream_event(self, *, attempt, max_attempts, delay, reason):
        """Async counterpart of ``_emit_retry_stream_event``.

        Uses ``emit_async`` so consumers registered via the public
        ``add_async_callback()`` API also receive RETRY events; ``emit`` alone
        only visits synchronous callbacks. Same zero-overhead guard and
        never-raise contract as the sync path.
        """
        emitter = _existing_stream_emitter(self)
        if emitter is None or not getattr(emitter, 'has_callbacks', False):
            return
        try:
            from ..streaming.events import StreamEvent, StreamEventType
            event = self._build_retry_stream_event(
                StreamEvent, StreamEventType,
                attempt=attempt, max_attempts=max_attempts, delay=delay, reason=reason,
            )
            emit_async = getattr(emitter, 'emit_async', None)
            if emit_async is not None:
                await emit_async(event)
            else:
                emitter.emit(event)
        except Exception as _re:
            logger.debug(f"Failed to emit RETRY stream event: {_re}")

    def _build_retry_stream_event(self, StreamEvent, StreamEventType, *, attempt, max_attempts, delay, reason):
        """Construct the RETRY ``StreamEvent`` shared by the sync/async emitters."""
        return StreamEvent(
            type=StreamEventType.RETRY,
            metadata={
                "attempt": attempt,
                "max_attempts": max_attempts,
                "delay": delay,
                "reason": reason,
            },
            agent_id=getattr(self, 'name', None),
        )

    def _get_model_middleware_manager(self):
        """Return a MiddlewareManager if user model-call hooks are registered.

        Companion to ``_get_tool_middleware_manager`` for the model-call side of
        the ``hooks/middleware.py`` surface (``before_model``/``after_model``/
        ``wrap_model_call``). Reuses the same lazily-built manager and returns
        ``None`` when no model hooks are present, preserving the zero-overhead
        fast path.
        """
        hooks = getattr(self, '_hooks', None)
        shared = self._registry_model_hooks()
        if shared:  # last, so that they see what this agent's own hooks add
            from ..hooks import MiddlewareManager
            return MiddlewareManager([*(hooks or []), *shared])
        if not hooks:
            return None
        manager = getattr(self, '_middleware_manager', None)
        if manager is None:
            from ..hooks import MiddlewareManager
            manager = MiddlewareManager(hooks)
            self._middleware_manager = manager
        return manager if manager.has_model_hooks else None

    def _registry_model_hooks(self):
        """The ``every_request`` twins of registered BEFORE_LLM hooks, e.g. ``enable_pii_redaction()``.

        BEFORE_LLM runs once per chat() turn; these ``before_model`` functions run for each request.
        """
        registry = getattr(getattr(self, '_hook_runner', None), 'registry', None)
        if registry is None:
            return ()
        _he = _HookEvent or _get_hook_event()
        if not registry.has_hooks(_he.BEFORE_LLM):
            return ()
        funcs = [getattr(hook, 'func', None) for hook in registry.get_hooks(_he.BEFORE_LLM)]
        return [func.every_request for func in funcs if hasattr(func, 'every_request')]

    def _model_middleware(self, **options):
        """This turn's model hooks for the request loops, or ``None`` without any."""
        manager = self._get_model_middleware_manager()
        if manager is None:
            return None
        from ..llm._model_middleware import ModelMiddleware
        middleware = ModelMiddleware(self, manager, **options)
        helper = _helper_request.get()
        return middleware.for_helper(middleware.model) if helper and helper[0] is self else middleware

    @contextlib.contextmanager
    def _bind_model_middleware(self):
        """Apply this agent's model hooks and usage count to a helper that picks its own model."""
        from ..llm._model_middleware import bind, count_helpers
        with count_helpers(self._count_helper_reply), bind(None, self._model_middleware()) as middleware:
            yield middleware

    def _count_helper_reply(self, response, model):
        """Count a helper's paid reply. One that spends the budget is still used: the next request is refused."""
        with contextlib.suppress(BudgetExceededError):
            self._reply_counter(model)(response)

    async def _anative_request(self, **params):
        """A Chat Completions request made outside the tool loop, through the model hooks."""
        create = self._openai_client.async_client.chat.completions.create
        token = self._turn_token()
        middleware = self._model_middleware(unused=self._reply_counter(params["model"]))

        async def send(**sent):
            return await _asend_natively(create, token, sent)
        return await (send(**params) if middleware is None else middleware.acompletion(send, **params))

    def _turn_token(self):
        """The cancel token of this agent's turn running in this context, if it has one."""
        turn = _active_turn_cancel.get()
        return turn[1] if turn and turn[0] is self else None

    def _reflection_request(self, messages, temperature):
        model = self.reflect_llm or self.llm
        middleware = self._model_middleware()
        return middleware and middleware.for_helper(model), dict(
            model=model, messages=messages, response_format=_get_display_functions()['ReflectionOutput'],
            **self._reflection_parse_kwargs(model, temperature))

    def _count_reflection(self, response, model):
        # A paid call like any other: count it toward cost_summary / max_budget.
        usage = self._extract_llm_usage(response, model=model)
        self._record_model_llm_usage(*usage, model=model)
        return response

    @staticmethod
    def _reflection_output(response):
        message = response.choices[0].message
        if hasattr(message, "parsed"):
            return message.parsed
        # A model hook answered instead of the client, which parses its replies.
        return _get_display_functions()['ReflectionOutput'].model_validate_json(message.content)

    @staticmethod
    def _blocked_reflection(reason):
        error = RuntimeError(f"LLM request blocked by hook: {reason}")
        mark_hook_failure(error)  # asking again would be blocked again
        return error

    def _reflect_natively(self, messages, temperature):
        """Ask the reflection model for a structured verdict, with the hooks of any model call."""
        middleware, params = self._reflection_request(messages, temperature)
        model, start_time = params["model"], time.time()
        params["messages"], blocked = self._before_llm_gate(messages, temperature, model)
        if blocked is not None:
            raise self._blocked_reflection(blocked)

        client, token = self._openai_client.sync_client, self._turn_token()

        def send(**sent):
            _acquire_slot(self._rate_limiter, token)
            return self._count_reflection(
                _send_natively(client, client.beta.chat.completions.parse, token, sent), model)
        response = send(**params) if middleware is None else middleware.completion(send, **params)
        self._emit_after_llm_hook(params["messages"], response, start_time,
                                  *self._extract_llm_usage(response, model=model)[:2], model=model)
        return self._reflection_output(response)

    async def _areflect_natively(self, messages, temperature):
        """Async twin of :meth:`_reflect_natively`."""
        middleware, params = self._reflection_request(messages, temperature)
        model, start_time = params["model"], time.time()
        params["messages"], blocked = await self._abefore_llm_gate(messages, temperature, model)
        if blocked is not None:
            raise self._blocked_reflection(blocked)

        parse, token = self._openai_client.async_client.beta.chat.completions.parse, self._turn_token()

        async def send(**sent):
            await _aacquire_slot(self._rate_limiter, token)
            return self._count_reflection(await _asend_natively(parse, token, sent), model)
        response = await (send(**params) if middleware is None else middleware.acompletion(send, **params))
        await self._aemit_after_llm_hook(params["messages"], response, start_time,
                                         *self._extract_llm_usage(response, model=model)[:2], model=model)
        return self._reflection_output(response)

    def _judge_model(self):
        """What a text guardrail asks: this agent's own LLM, or its model by way of :meth:`_ask_judge`."""
        llm = self.llm_instance or self.llm
        if not isinstance(llm, str):
            return llm
        # An internal request goes to the auxiliary ``small_model`` when one is configured.
        try:
            from ..config.loader import get_small_model
            small = get_small_model(primary_model=llm, fallback=llm)
        except Exception:
            logger.debug("Small-model lookup for the guardrail failed; using %s", llm, exc_info=True)
            small = None
        return partial(self._ask_judge, small if small != llm else None)

    def _ask_judge(self, small_model, prompt):
        """Ask ``small_model``, or this agent's current model, with this agent's endpoint and key."""
        from ..llm._model_middleware import adopt, send
        model = small_model or self.llm
        # A container's default model, set after this agent was built, may need an LLM.
        llm = None if small_model else self.llm_instance
        settings = None if llm is not None else self._judge_llm_settings(small_model)
        if settings:
            from ..llm import LLM
            llm = LLM(**settings)
        if llm is not None:
            with adopt(llm):
                return llm.get_response(prompt, temperature=0.1, verbose=False)
        # ``create_completion`` picks the Responses API or Chat Completions, as for a turn.
        client, token = self._openai_client, self._turn_token()

        def ask(**sent):
            reply = _send_natively(client.sync_client, client.create_completion, token, sent)
            self._count_helper_reply(reply, model)
            return reply

        response = send(
            ask, model=model, messages=[{"role": "user", "content": prompt}],
            temperature=self._reflection_parse_kwargs(model, 0.1).get("temperature"))
        return response.choices[0].message.content or ""

    def _judge_llm_settings(self, small_model):
        """Settings of the LLM a guardrail asks, or ``None`` to ask this agent's built-in client."""
        by_name = {"model": small_model or self.llm}
        if any(getattr(self, name, None) is not None for name in ("backend", "_cli_backend", "_runtime_config")):
            return by_name  # its turns run elsewhere, so the client may have no key
        if small_model is None:
            return None
        client = self._openai_client
        if client is None:
            return by_name
        # A small model goes where LiteLLM routes its name. The client takes the names LiteLLM
        # does not know: those of a compatible server.
        from ..llm.model_capabilities import litellm_provider
        from ..llm.openai_client import _is_openai_url
        known, family = litellm_provider(small_model), resolve_provider(small_model)
        if known == "openai":
            return {**by_name, "api_key": client.api_key}
        if known or (family not in (None, "openai") and (
                "/" in small_model or is_hosted_only_model(small_model) or _is_openai_url(client.base_url))):
            return by_name
        return None

    def _chat_completion_with_retry(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, stream_callback=None, emit_events=True, cancel_token=None, _fallback_index=0, _recovery_state=None, _outer_accounting=False):
        """
        Wrapper for _execute_unified_chat_completion that adds jittered exponential backoff retry logic.
        
        This method wraps the unified chat completion call and adds retry capability for 
        transient failures like rate limits, network errors, and service outages.
        """
        result = self._chat_completion_with_retry_core(
            messages, temperature, tools, stream, reasoning_steps,
            task_name, task_description, task_id, response_format,
            stream_callback=stream_callback, emit_events=emit_events,
            cancel_token=cancel_token, _fallback_index=_fallback_index,
            _recovery_state=_recovery_state, _outer_accounting=_outer_accounting,
        )
        self._remember_recovery_usage(_recovery_state, result)
        return result

    def _chat_completion_with_retry_core(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, stream_callback=None, emit_events=True, cancel_token=None, _fallback_index=0, _recovery_state=None, _outer_accounting=False):
        """Retry/backoff core for chat completion (middleware-agnostic)."""
        retry_config = getattr(self, '_retry_config', None)
        if _recovery_state is None:
            _recovery_state = self._new_recovery_state()
        if not retry_config:
            return self._execute_unified_chat_completion(messages, temperature, tools, stream, reasoning_steps, 
                                       task_name, task_description, task_id, response_format,
                                       stream_callback=stream_callback, emit_events=emit_events,
                                       cancel_token=cancel_token)

        stream_callback = self._track_recovery_stream(stream_callback, _recovery_state)
        
        max_attempts = retry_config.max_retries + 1
        
        for attempt in range(max_attempts):
            try:
                # Call the underlying unified chat completion directly to avoid infinite recursion
                return self._execute_unified_chat_completion(messages, temperature, tools, stream, reasoning_steps, 
                                           task_name, task_description, task_id, response_format,
                                           stream_callback=stream_callback, emit_events=emit_events,
                                           cancel_token=cancel_token)
            
            except Exception as e:
                from ..errors import LLMError
                
                # Only retry LLMErrors that are marked as retryable
                if not isinstance(e, LLMError) or not e.is_retryable:
                    raise  # Re-raise non-retryable errors immediately
                
                # If this is the last attempt, try the bounded final recovery
                # tier (off unless RetryBackoffConfig.recovery_cycles > 0) before
                # re-raising exactly as before.
                if attempt >= max_attempts - 1:
                    recovered = self._bounded_transient_recovery(
                        e,
                        _recovery_state,
                        retry_call=lambda: self._reenter_turn_after_outage(
                            messages, temperature, tools, stream, reasoning_steps,
                            task_name, task_description, task_id, response_format,
                            cancel_token, _recovery_state,
                            skip_accounting=_outer_accounting,
                        ),
                        fallback_index=_fallback_index,
                        cancel_token=cancel_token,
                    )
                    if recovered is not _RECOVERY_NOT_APPLIED:
                        return recovered
                    raise
                
                # Never sooner than the server asked (Retry-After), as on the async path.
                delay = self._policy_backoff(e.__cause__ or e, attempt)
                self._notify_llm_retry(e, attempt, delay)
                
                # Surface the retry as a first-class stream event so CLI/UI
                # consumers can show a live "retrying in Ns" status instead of
                # appearing hung. Guarded so it is zero-overhead when nothing
                # is listening.
                self._emit_retry_stream_event(
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    delay=delay,
                    reason=str(e),
                )
                
                # Log retry attempt (buffered to avoid spam during transient failures)
                logger.debug(f"[{self.name}] Retry {attempt + 1}/{max_attempts} after {delay:.1f}s: {str(e)[:100]}")
                
                # Sleep with interrupt awareness - make interruption terminal
                interrupt_fn = getattr(self, '_is_interrupted', lambda: False)
                sleep_start = time.time()
                while time.time() - sleep_start < delay:
                    if interrupt_fn() or (cancel_token is not None
                                          and getattr(cancel_token, "is_set", lambda: False)()):
                        # Interruption is terminal - stop retrying
                        raise InterruptedError("Agent chat cancelled: " + (
                            getattr(cancel_token, "reason", None) or "interrupted during retry backoff"))
                    time.sleep(min(0.2, delay - (time.time() - sleep_start)))
        
        # This should never be reached, but just in case
        raise RuntimeError("Retry loop completed without returning or raising an exception")

    async def _achat_completion_with_retry(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, stream_callback=None, emit_events=True, cancel_token=None, _recovery_state=None):
        """Async model call with retry, recorded as ``llm_request``/``llm_response`` like the sync path.

        ``Agent.astart``/``achat`` recorded no model calls before this, so a replay
        of an async run showed the agent but never what it asked the model.
        """
        _trace_emitter = (_context_events or _get_context_events()).get_context_emitter()
        if _recovery_state is None:
            _recovery_state = self._new_recovery_state()
        call = self._achat_completion_with_retry_dispatch(
            messages, temperature, tools, stream, reasoning_steps, task_name,
            task_description, task_id, response_format,
            stream_callback=stream_callback, emit_events=emit_events,
            cancel_token=cancel_token, _recovery_state=_recovery_state,
        )
        if not _trace_emitter._enabled:  # zero overhead when tracing is off
            return await call
        _trace_emitter.llm_request(
            self.name,
            messages_count=len(messages),
            tokens_used=0,
            model=self.llm if isinstance(self.llm, str) else None,
            messages=messages,
        )
        started = time.time()
        try:
            response = await call
        except Exception as e:
            _trace_emitter.llm_response(
                self.name,
                duration_ms=(time.time() - started) * 1000,
                finish_reason="error",
                response_content=str(e),
            )
            raise
        prompt_tokens = completion_tokens = 0
        cost_usd = 0.0
        usage = getattr(response, "usage", None)
        if usage:
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            cost_usd = self._calculate_llm_cost(prompt_tokens, completion_tokens, response=response)
        _trace_emitter.llm_response(
            self.name,
            duration_ms=(time.time() - started) * 1000,
            response_content=self._extract_llm_response_content(response),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
        )
        return response

    async def _achat_completion_with_retry_dispatch(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, stream_callback=None, emit_events=True, cancel_token=None, _recovery_state=None):
        """
        Async wrapper for _execute_unified_achat_completion that adds jittered exponential backoff retry logic.
        
        This method wraps the async chat completion call and adds retry capability for 
        transient failures like rate limits, network errors, and service outages.
        """
        return await self._achat_completion_with_retry_core(
            messages, temperature, tools, stream, reasoning_steps,
            task_name, task_description, task_id, response_format,
            stream_callback=stream_callback, emit_events=emit_events,
            cancel_token=cancel_token, _recovery_state=_recovery_state,
        )

    async def _achat_completion_with_retry_core(self, messages, temperature=None, tools=None, stream=None, reasoning_steps=False, task_name=None, task_description=None, task_id=None, response_format=None, stream_callback=None, emit_events=True, cancel_token=None, _recovery_state=None):
        """Async retry/backoff core for chat completion (middleware-agnostic)."""
        # Reset the agent-level finish-reason classification at the start of each
        # async OpenAI-native turn, mirroring the sync ``_chat_completion`` reset,
        # so a provider block/refusal recorded on a previous run (see
        # ``_extract_llm_response_content``) never leaks into this one. The LiteLLM
        # path resets its own backend flag independently.
        self._last_stop_reason = "completed"

        retry_config = getattr(self, '_retry_config', None)
        if _recovery_state is None:
            _recovery_state = self._new_recovery_state()
        if not retry_config:
            return await self._execute_unified_achat_completion(
                messages, temperature, tools, stream, reasoning_steps, 
                task_name, task_description, task_id, response_format,
                stream_callback=stream_callback, emit_events=emit_events,
                cancel_token=cancel_token,
            )

        stream_callback = self._track_recovery_stream(stream_callback, _recovery_state)
        from .retry_utils import interruptible_sleep
        max_attempts = retry_config.max_retries + 1
        
        resume = {}  # filled in by _handle_async_llm_error
        for attempt in range(max_attempts):
            try:
                # Call the underlying unified chat completion directly to avoid infinite recursion
                with _retrying(self if attempt else None):
                    return await self._execute_unified_achat_completion(
                        messages, temperature, tools, stream, reasoning_steps,
                        task_name, task_description, task_id, response_format,
                        stream_callback=stream_callback, emit_events=emit_events,
                        cancel_token=cancel_token, _resume=resume, **resume,
                    )
            
            except Exception as e:
                from ..errors import LLMError
                
                # Only retry LLMErrors that are marked as retryable
                if not isinstance(e, LLMError) or not e.is_retryable:
                    raise  # Re-raise non-retryable errors immediately
                
                # If this is the last attempt, try the bounded final recovery
                # tier before re-raising exactly as before. The first attempt walks
                # fallback_models and later ones stay on the last model, so
                # reaching here means retries and fallbacks are both spent.
                messages = resume.pop("messages", messages)
                attempt = max(attempt, resume.get("_retry_depth", 0) - 1)
                if attempt >= max_attempts - 1:
                    recovered = await self._abounded_transient_recovery(
                        e,
                        _recovery_state,
                        retry_call=lambda: self._execute_unified_achat_completion(
                            messages, temperature, tools, stream, reasoning_steps,
                            task_name, task_description, task_id, response_format,
                            stream_callback=stream_callback,
                            emit_events=emit_events,
                            cancel_token=cancel_token,
                        ),
                        fallback_index=len(getattr(self, "fallback_models", None) or ()),
                        cancel_token=cancel_token,
                    )
                    if recovered is not _RECOVERY_NOT_APPLIED:
                        return recovered
                    raise
                
                # Never sooner than the server asked (Retry-After), as on the sync path.
                delay = self._policy_backoff(e.__cause__ or e, attempt)
                await self._hook_runner.execute_async(
                    (_HookEvent or _get_hook_event()).ON_RETRY, self._retry_hook_input(e, attempt, delay, "async_llm_request"))
                
                # Surface a streaming RETRY event (see sync path for rationale).
                # Use the async emitter so async-only consumers registered via
                # add_async_callback() also receive the event.
                await self._aemit_retry_stream_event(
                    attempt=attempt + 1,
                    max_attempts=max_attempts,
                    delay=delay,
                    reason=str(e),
                )
                
                # Log retry attempt
                logger.debug(f"[{self.name}] Async retry {attempt + 1}/{max_attempts} after {delay:.1f}s: {str(e)[:100]}")
                
                # Async sleep with interrupt awareness using the helper
                _is_interrupted = getattr(self, '_is_interrupted', lambda: False)
                _tok = cancel_token

                def interrupt_fn():
                    return _is_interrupted() or (
                        _tok is not None and getattr(_tok, "is_set", lambda: False)()
                    )
                if not await interruptible_sleep(delay, interrupt_fn=interrupt_fn):
                    raise InterruptedError("Agent chat cancelled: " + (
                        getattr(cancel_token, "reason", None) or "interrupted during retry backoff"))
        
        # This should never be reached, but just in case
        raise RuntimeError("Async retry loop completed without returning or raising an exception")
