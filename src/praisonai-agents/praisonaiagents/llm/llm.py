import logging
from praisonaiagents._logging import get_logger
import os
import copy
import contextvars
import warnings
import re
import inspect
import asyncio
import threading
from contextlib import contextmanager, nullcontext
from functools import partial, wraps
from io import StringIO
from dataclasses import dataclass
from urllib.parse import urlsplit
from typing import Any, Dict, List, Optional, Union, Literal, Callable, TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from rich.console import Console
    from rich.live import Live
    

def _unless_blank(text):
    """The answer as the model wrote it; "" when there is nothing but spaces."""
    return text if text and text.strip() else ""


class FailoverManagerProtocol(Protocol):
    """Protocol for failover manager implementations."""
    def get_next_profile(self) -> Optional["AuthProfile"]: ...
    def mark_failure(self, profile: "AuthProfile", error: str, is_rate_limit: bool = False) -> None: ...
    def mark_success(self, profile: "AuthProfile") -> None: ...
from pydantic import BaseModel
import time
import json
from ..errors import AgentErrorKind, BudgetExceededError, FailoverDecision, IdleTimeoutBreaker, PraisonAIError, ToolExecutionError
from ..model_harness.guard import check_model_request
# Gap 2: Tool call execution imports
from ..tools.call_executor import (
    ToolCall, ToolCapacityError, ToolResult, ToolTimeoutError,
    _durable_iteration_kwargs, _run_with_timeout, create_tool_call_executor, run_single_tool_call,
)
from ..tools.schema import _offered_name, _refused_by_openai, build_tool_definition
from ._helpers import (
    _answer_open_calls, _capture_tool_turns, _captured_tool_turns, _tool_turns_for_response,
    chat_tool_choice, inject_steering, notify_tool_call, release_tool_choice,
    responses_tool_choice, split_at_tool_limit, tool_parse_error_message, usage_detail, usage_value,
)
from .error_classifier import is_hook_failure
from .openai_client import _drop_private_keys, _field, parse_tool_arguments, response_failed
from ._model_middleware import around_completion, around_responses, around_responses_build

logger = get_logger(__name__)


# Sentinel returned as the "arguments" value when a tool call's argument string
# cannot be parsed (e.g. truncated by max_tokens or a dropped connection).
# It is distinct from {} ("no arguments"): {} would silently execute the tool
# with the WRONG arguments and report success. Callers must detect this sentinel
# and surface a tool-error so the model can re-emit the call instead.
_TOOL_ARGUMENTS_PARSE_FAILED = object()

# Bounded shrink-and-retry steps after a provider context-overflow rejection.
_CONTEXT_OVERFLOW_SHRINK_STEPS = 3


# ---------------------------------------------------------------------------
# Replay llm_request / llm_response for the LiteLLM path. The agent's
# OpenAI-client path records its own pair around the whole dispatch (which can
# reach this class through the LiteLLM adapter); ``_llm_call_open`` makes sure
# that call is not counted twice. A no-op returning None when tracing is off.
# ---------------------------------------------------------------------------

def _replay_llm_begin(llm: Any, params: Dict[str, Any]):
    from ..trace.context_events import get_context_emitter
    emitter = get_context_emitter()
    if not emitter._enabled or emitter._llm_call_open():
        return None
    agent = getattr(llm, "current_agent_name", None) or emitter._current_agent()
    model = params.get("model") or getattr(llm, "model", None)
    # Chat Completions sends ``messages``; the Responses API sends ``input``.
    messages = params.get("messages", params.get("input"))
    # Copy: the caller keeps appending turns to (and shrinking) the live list.
    messages = list(_drop_private_keys({"messages": messages})["messages"]) if isinstance(messages, list) else None
    emitter._emit(emitter._llm_request_event(
        agent, len(messages) if messages else 0, 0, model=model, messages=messages,
    ))
    return {"emitter": emitter, "agent": agent, "model": model,
            "started": time.perf_counter(), "content": [], "usage": None, "finish": None}


def _replay_usage_tokens(usage: Any) -> tuple:
    if not usage:
        return 0, 0
    get = usage.get if isinstance(usage, dict) else (lambda k, d=None: getattr(usage, k, d))
    # Chat Completions names, then the Responses API names.
    prompt = get("prompt_tokens", None) or get("input_tokens", 0)
    completion = get("completion_tokens", None) or get("output_tokens", 0)
    return int(prompt or 0), int(completion or 0)


def _replay_observe(span: Dict[str, Any], response: Any, chunk: bool) -> None:
    """Collect content / finish reason / usage from a response or a stream chunk."""
    try:
        get = response.get if isinstance(response, dict) else (lambda k, d=None: getattr(response, k, d))
        usage = get("usage", None)
        if usage:
            span["usage"] = usage
        # The model that actually served the call (a failover profile may
        # differ from the requested one), so name and price match it.
        served = get("model", None)
        if isinstance(served, str) and served:
            span["model"] = served
        choices = get("choices", None) or []
        if not choices:
            return
        first = choices[0]
        fget = first.get if isinstance(first, dict) else (lambda k, d=None: getattr(first, k, d))
        if fget("finish_reason", None):
            span["finish"] = fget("finish_reason", None)
        body = fget("delta" if chunk else "message", None)
        if body is not None:
            content = body.get("content") if isinstance(body, dict) else getattr(body, "content", None)
            if isinstance(content, str) and content:
                span["content"].append(content)
    except Exception:
        # Tracing must never break a model call.
        logger.debug("Replay tracing could not read a model response", exc_info=True)


def _replay_llm_end(span: Optional[Dict[str, Any]], error: Optional[BaseException] = None) -> None:
    if span is None or span.get("done"):
        return
    span["done"] = True
    emitter = span["emitter"]
    prompt_tokens, completion_tokens = _replay_usage_tokens(span.get("usage"))
    cost = 0.0
    if prompt_tokens or completion_tokens:
        try:
            import litellm
            prompt_cost, completion_cost = litellm.cost_per_token(
                model=span["model"], prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
            cost = float(prompt_cost or 0) + float(completion_cost or 0)
        except Exception:
            cost = 0.0  # Unknown price: leave it unknown rather than guess.
    emitter._emit(emitter._llm_response_event(
        span["agent"],
        duration_ms=(time.perf_counter() - span["started"]) * 1000,
        finish_reason="error" if error is not None else span.get("finish"),
        response_content=str(error) if error is not None else "".join(span["content"]),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_usd=cost,
        model=span["model"],
    ))


def _replay_stream_result(span: Dict[str, Any], result: Any) -> None:
    """Finish a span from a streamed Responses API ``(text, tools, final)`` tuple."""
    try:
        text, final = result[0], result[2] if len(result) > 2 else None
        if isinstance(text, str) and text:
            span["content"].append(text)
        if final is not None:
            span["usage"] = getattr(final, "usage", None)
    except Exception:
        logger.debug("Replay tracing could not read a stream result", exc_info=True)
    _replay_llm_end(span)


def _answered(response: Any, params: Dict[str, Any]) -> Any:
    """``response``, unless LiteLLM gave up on the request: with ``drop_params`` it repeats
    one refused with status 422 once, and then returns None instead of raising."""
    if response is None:
        import httpx
        import litellm
        raise litellm.UnprocessableEntityError(
            f"The provider refused the {'stream' if params.get('stream') else 'request'} with status 422. "
            "LiteLLM does not pass on its message.", model=params.get("model"), llm_provider=None,
            response=httpx.Response(422, request=httpx.Request("POST", "http://litellm")))
    return response


class _ReplayStream:
    """Pass-through for a LiteLLM stream that records ``llm_response`` when it ends."""

    __slots__ = ("_stream", "_iter", "_span")

    def __init__(self, stream: Any, span: Dict[str, Any]) -> None:
        self._stream = stream
        self._iter = None
        self._span = span

    def __iter__(self):
        return self

    def __next__(self):
        if self._iter is None:
            self._iter = iter(self._stream)
        try:
            chunk = next(self._iter)
        except StopIteration:
            _replay_llm_end(self._span)
            raise
        except BaseException as exc:
            _replay_llm_end(self._span, exc)
            raise
        _replay_observe(self._span, chunk, chunk=True)
        return chunk

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._iter is None:
            self._iter = self._stream.__aiter__()
        try:
            chunk = await self._iter.__anext__()
        except StopAsyncIteration:
            _replay_llm_end(self._span)
            raise
        except BaseException as exc:
            _replay_llm_end(self._span, exc)
            raise
        _replay_observe(self._span, chunk, chunk=True)
        return chunk

    def close(self):
        _replay_llm_end(self._span)
        close = getattr(self._stream, "close", None)
        if callable(close):
            return close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _has_reply(chunk: Any) -> bool:
    choices = getattr(chunk, "choices", None)
    delta = getattr(choices[0], "delta", None) if choices else None
    return bool(getattr(delta, "content", None) or getattr(delta, "tool_calls", None))


def _check_was_stream(stream: Any, replied: bool) -> None:
    """Raise when a finished LiteLLM stream was never one, e.g. an error body with status 200.

    LiteLLM then makes up an empty "stop" chunk but records no finish_reason and no chunks.
    An empty Gemini reply has no finish_reason there either, but does have chunks.
    """
    if (not replied and getattr(stream, "received_finish_reason", "") is None
            and not getattr(stream, "chunks", None)):
        raise LLMResponseError("The model server sent no stream events.")


class _AsyncUsageStream:
    """Keep the provider stream closable while observing its usage chunks."""

    def __init__(self, stream, llm):
        self._stream = stream
        self._llm = llm
        self._iter = None
        self._usage_chunk = None
        self._closed = self._replied = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._closed:
            raise StopAsyncIteration
        try:
            if self._iter is None:
                self._iter = self._stream.__aiter__()
            chunk = await self._iter.__anext__()
        except StopAsyncIteration:
            self._closed = True
            usage_chunk, self._usage_chunk = self._usage_chunk, None
            if usage_chunk is not None:
                self._llm._track_token_usage(usage_chunk, self._llm._response_model_for_tracking(usage_chunk))
            _check_was_stream(self._stream, self._replied)
            raise
        except BaseException:
            self._closed = True
            self._usage_chunk = None
            raise
        if self._closed:  # aclose() ran while the provider read was pending
            raise StopAsyncIteration
        if getattr(chunk, "usage", None):
            self._usage_chunk = chunk
        self._replied = self._replied or _has_reply(chunk)
        return chunk

    async def aclose(self):
        self._closed = True
        self._usage_chunk = None
        close = getattr(self._stream, "aclose", None)
        if callable(close):
            await close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


# Default per-request timeout (seconds) when ``timeout`` is not passed. Without
# it litellm falls back to its 6000s ceiling, so a provider that accepts the
# connection but never answers blocks the turn for ~100 minutes per attempt.
# 600s matches the OpenAI SDK default used by the bare-model-name path and is
# a read-gap bound for streams. Pass ``timeout=None`` (or 0) to opt out.
_DEFAULT_LLM_TIMEOUT_S = 600
_TIMEOUT_UNSET = object()


# ``litellm.success_callback``/``_async_success_callback``/``callbacks`` are
# process-global lists shared by every LLM instance. Guard the read-modify-write
# in ``_setup_event_tracking`` so concurrent instances don't corrupt them.
_EVENT_TRACKING_LOCK = threading.Lock()

# Serializes the one-time LiteLLM setup in ``LLM._ensure_configured`` so two
# first instances cannot reset the global callback lists in turn.
_CONFIGURE_LOCK = threading.Lock()


def _message_reasoning(message):
    """Reasoning text of a completion message.

    LiteLLM keeps ``reasoning_content`` on the message itself; older versions
    put it in ``provider_specific_fields``.
    """
    return _field(message, "reasoning_content") or _field(
        _field(message, "provider_specific_fields"), "reasoning_content")


class _ReasonedCalls(list):
    """Tool calls of a streamed reply, with the reasoning text that the model wrote before them."""
    reasoning = ""


def _needs_reasoning(model) -> bool:
    """DeepSeek refuses a tool turn that comes back without the reasoning it wrote."""
    return "deepseek" in str(model).lower()


def _reasoning_key(model, message, calls=None):
    """The reasoning of a tool turn, as a private key of its assistant message.

    ``LLM._completion_with_stream_usage`` sends it back. Nothing is kept from a model that does not need it.
    """
    if not _needs_reasoning(model):
        return {}
    calls = _field(message, "tool_calls") if calls is None else calls
    text = getattr(calls, "reasoning", None) or _message_reasoning(message)
    return {"_reasoning_content": text} if text and isinstance(text, str) else {}


def _stage_tool_turns(turns, messages, start, skipped_ids):
    if turns is None or not messages[start].get("tool_calls"):
        return
    results = [msg for msg in messages[start + 1:] if msg.get("role") == "tool"
               and msg.get("tool_call_id") and msg["tool_call_id"] not in skipped_ids]
    skipped_ids.clear()
    completed = {msg["tool_call_id"] for msg in results}
    calls = [call for call in messages[start]["tool_calls"] if call.get("id") in completed]
    if calls and len(calls) == len(results):
        # Only the approved final reply owns the text, including streamed preambles.
        turns.append({**messages[start], "content": "", "tool_calls": calls})
        turns.extend(results)


# Claude models that think within a token budget. Newer ones think adaptively.
_BUDGET_THINKING_CLAUDE = re.compile(r"claude-(?:3|(?:opus|sonnet|haiku)-4(?![-.][7-9]))")


def _bind_tool_turns(response, turns):
    captured = _captured_tool_turns.get()
    if captured is not None:
        captured.append((response, turns))


def _steering_capture(steering_drain, tool_turns):
    """Return ``(captured_notes, inject)`` so drained steering notes are kept for retries and history."""
    captured = _captured_tool_turns.get()
    steering_notes = (
        [] if (captured is None or steering_drain is None)
        else captured.steering.setdefault(steering_drain, [])
    )

    def _inject(msgs) -> List[Dict[str, Any]]:
        notes = inject_steering(msgs, steering_drain)
        if notes:
            steering_notes.extend(notes)
            if tool_turns is not None:
                tool_turns.extend(notes)
        return notes

    return steering_notes, _inject


def _request_stop_reason(method):
    """Keep nested response calls from replacing their caller's outcome."""
    if inspect.iscoroutinefunction(method):
        @wraps(method)
        async def async_call(self, *args, **kwargs):
            with self._stop_reason_scope():
                return await method(self, *args, **kwargs)
        return async_call

    @wraps(method)
    def sync_call(self, *args, **kwargs):
        with self._stop_reason_scope():
            return method(self, *args, **kwargs)
    return sync_call


class _TextToolStreamBuffer:
    """Buffer streamed text while a text-encoded tool call may be forming.

    Shared by ``get_response(stream=True)`` and ``get_response_async(stream=True)``.
    Passes text through immediately when hiding is disabled or once native
    ``tool_calls`` appear; otherwise holds any suffix that may start a text tool
    call until either it proves harmless or stream end runs ``recover_fn``.
    """

    def __init__(self, enabled: bool, *, json_answer: bool = False):
        self.enabled = bool(enabled)
        self.json_answer = bool(json_answer)
        self.waiting = ""
        self.sent_any = False
        self.emitted_text = ""

    def feed(self, content: Optional[str], *, has_native_tool_calls: bool = False) -> str:
        """Accept a content delta and return the safe prefix ready to emit."""
        if not content:
            if self.waiting and has_native_tool_calls:
                text, self.waiting = self.waiting, ""
                self.sent_any = True
                self.emitted_text += text
                return text
            return ""
        if not self.enabled:
            self.sent_any = True
            self.emitted_text += content
            return content
        self.waiting += content
        if has_native_tool_calls:
            ready = len(self.waiting)
        elif not self.json_answer and not self.sent_any and self.waiting.lstrip()[:1] in ("{", "["):
            ready = 0
        else:
            from .adapters import _possible_call_at
            ready = _possible_call_at(self.waiting)
        if not ready:
            return ""
        text, self.waiting = self.waiting[:ready], self.waiting[ready:]
        self.sent_any = True
        self.emitted_text += text
        return text

    def flush(
        self,
        response_text: str,
        *,
        has_native_tool_calls: bool = False,
        recover_fn: Optional[Callable[[], Any]] = None,
    ) -> str:
        """Flush any remaining safe prose at stream end."""
        if not self.waiting:
            return ""
        waiting = self.waiting
        self.waiting = ""
        if not has_native_tool_calls and recover_fn is not None and recover_fn():
            from .adapters import _text_without_tool_calls
            sent = response_text[:-len(waiting)].lstrip()
            kept = _text_without_tool_calls(response_text)
            waiting = kept[len(sent):] if kept.startswith(sent) else ""
        if waiting:
            self.sent_any = True
            self.emitted_text += waiting
        return waiting


class _ChatStreamEvents:
    """The stream events of one Chat Completions reply, as the plain OpenAI client sends them."""

    def __init__(self, callback, model):
        """``callback`` is None when nobody listens; every method is a no-op then."""
        self._callback, self._model = callback, model
        self.answer_sent = False
        self.tool_call_sent = False

    def _send(self, kind, **fields):
        if self._callback is not None:
            from ..streaming.events import StreamEvent, StreamEventType
            self._callback(StreamEvent(type=StreamEventType[kind], timestamp=time.perf_counter(), **fields))

    def start(self):
        self._send("REQUEST_START", metadata={"model": self._model, "provider": "litellm"})

    def text(self, content):
        """Send answer text (FIRST_TOKEN on first piece, DELTA_TEXT thereafter)."""
        if self._callback is not None and content:
            self._send("DELTA_TEXT" if self.answer_sent else "FIRST_TOKEN", content=content)
            self.answer_sent = True

    def delta(self, delta, *, content_override=None):
        """Send what one chunk brought: reasoning, answer text and pieces of tool calls."""
        if self._callback is None:
            return
        reasoning = getattr(delta, "reasoning_content", None)
        if reasoning:
            self._send("DELTA_TEXT", content=reasoning, is_reasoning=True)
        content = delta.content if content_override is None else content_override
        if content:
            self.text(content)
        for call in getattr(delta, "tool_calls", None) or ():
            self._send("DELTA_TOOL_CALL", tool_call={
                "index": call.index, "id": call.id,
                "name": call.function.name, "arguments": call.function.arguments})
            self.tool_call_sent = True

    @property
    def answer_heard(self) -> bool:
        """True when answer text or tool-call deltas reached a real stream listener (not a metrics-only emitter)."""
        return (self.answer_sent or self.tool_call_sent) and getattr(
            getattr(self._callback, "__self__", None), "has_callbacks", True
        )

    def end(self):
        if self.answer_sent:
            self._send("LAST_TOKEN")
        self._send("STREAM_END")


def _format_tool_error(error: Exception) -> str:
    """Format a raised tool exception for the model (keeps ``KeyError``'s class name)."""
    message = str(error)
    if not message.strip():
        return type(error).__name__
    if isinstance(error, KeyError):  # str() is only the quoted key
        return f"KeyError: {message}"
    return message


def _ollama_tool_result_is_successful(tool_result: Any) -> bool:
    """Return whether a raw Ollama callback result is safe to chain.

    The sync executor exposes failures as ``ToolResult.error`` while direct
    callbacks use an ``{"error": ...}`` payload.  Keep the guard at every
    recording call site so custom provider adapters cannot accidentally turn a
    failed first call into a value for a dependent call.
    """
    if getattr(tool_result, "error", None) is not None:
        return False
    from .adapters import tool_result_error

    return tool_result_error(tool_result) is None


async def _dispatch_async_tool(
    execute_tool_fn: Callable,
    function_name: str,
    arguments: Dict[str, Any],
    tool_call_id: Optional[str],
    iteration_index: int,
    timeout_ms: Optional[int] = None,
    skipped_ids: Optional[set] = None,
) -> Any:
    """Run sync or async tool callbacks without blocking the event loop.

    A call that got no result in time adds its id to ``skipped_ids``.
    """
    call_kwargs = {
        "tool_call_id": tool_call_id,
        **_durable_iteration_kwargs(execute_tool_fn, iteration_index),
    }
    def invoke():
        return execute_tool_fn(function_name, arguments, **call_kwargs)

    is_async = inspect.iscoroutinefunction(execute_tool_fn)
    if not timeout_ms or timeout_ms <= 0:
        result = invoke() if is_async else await asyncio.to_thread(invoke)
        return await result if inspect.isawaitable(result) else result

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_ms / 1000
    abandoned = threading.Event()

    def discard_result(task):
        if not task.cancelled() and task.exception() is None:
            result = task.result()
            if inspect.iscoroutine(result):
                result.close()

    def remaining_for_dispatch():
        remaining = deadline - loop.time()
        if abandoned.is_set() or remaining <= 0:
            raise ToolTimeoutError("tool deadline abandoned before dispatch")
        return remaining

    def invoke_if_active():
        remaining_for_dispatch()
        return invoke()

    def invoke_sync():
        return _run_with_timeout(invoke_if_active, remaining_for_dispatch())

    async def resolve():
        if is_async:
            result = invoke_if_active()
        else:
            worker = asyncio.create_task(asyncio.to_thread(invoke_sync))
            try:
                result = await asyncio.shield(worker)
            except asyncio.CancelledError:
                # Drain a running callback that may still return a coroutine.
                worker.add_done_callback(discard_result)
                raise
        return await result if inspect.isawaitable(result) else result

    task = asyncio.create_task(resolve())
    try:
        done, _ = await asyncio.wait({task}, timeout=max(0, deadline - loop.time()))
        if not done:
            raise ToolTimeoutError("tool timed out")
        return task.result()
    except (ToolTimeoutError, ToolCapacityError) as error:
        if skipped_ids is not None:
            skipped_ids.add(tool_call_id)
        if isinstance(error, ToolCapacityError):
            return {"error": "capacity", "tool": function_name}
        return {"error": "timeout", "timeout_ms": timeout_ms, "tool": function_name}
    finally:
        if not task.done():
            abandoned.set()
            task.add_done_callback(discard_result)
            task.cancel()
# Display functions - lazy loaded to avoid importing rich at startup
# These are only needed when output=verbose
_display_module = None
_rich_console = None
_rich_live = None

def _get_display_functions():
    """Lazy load display functions from main module."""
    global _display_module
    if _display_module is None:
        from ..main import (
            display_error,
            display_tool_call,
            display_instruction,
            display_generating,
            display_self_reflection,
            ReflectionOutput,
            execute_sync_callback,
        )
        _display_module = {
            'display_error': display_error,
            'display_tool_call': display_tool_call,
            'display_instruction': display_instruction,
            'display_interaction': _display_interaction,
            'display_generating': display_generating,
            'display_self_reflection': display_self_reflection,
            'ReflectionOutput': ReflectionOutput,
            'execute_sync_callback': execute_sync_callback,
        }
    return _display_module

def _get_console():
    """Lazy load rich.console.Console."""
    global _rich_console
    if _rich_console is None:
        from rich.console import Console
        _rich_console = Console
    return _rich_console

def _get_live():
    """Lazy load rich.live.Live."""
    global _rich_live
    if _rich_live is None:
        from rich.live import Live
        _rich_live = Live
    return _rich_live

# Import token tracking
try:
    from ..telemetry.token_collector import TokenMetrics, get_token_collector
except ImportError:
    TokenMetrics = None
    get_token_collector = None

# Logging is already configured in _logging.py via __init__.py

# TODO: Include in-build tool calling in LLM class
# NOTE: The custom-LLM path (Agent.chat → get_response) and OpenAI path
# (Agent.chat → _chat_completion) are separate code paths, not duplicate
# API calls per request. This is a DRY/maintenance concern, not a billing issue.
from ..tools.hosted import is_hosted_tool  # noqa: E402

# ``(llm, callback)`` bound by the owning Agent for one custom-LLM turn. Every
# tracked call made by that ``llm`` reports its response to ``callback`` so the
# Agent's cost/token counters and ``max_budget`` cover the whole tool loop.
_usage_sink = contextvars.ContextVar("praisonai_llm_usage_sink", default=None)
# (llm, callable(reason)) of the Agent whose turn runs in this context: agents may share an LLM.
_stop_reason_sink = contextvars.ContextVar("praisonai_llm_stop_reason_sink", default=None)
_outer_stop_reason_sink = contextvars.ContextVar("praisonai_llm_outer_stop_reason_sink", default=None)
_agent_request_limiter = contextvars.ContextVar("praisonai_llm_agent_request_limiter", default=None)
# The LLM instance answering for an Agent that will display the approved reply
# itself, and the LLM currently rendering a display_interaction call.
_agent_display_llm = contextvars.ContextVar("praisonai_llm_agent_display_llm", default=None)
_active_display_llm = contextvars.ContextVar("praisonai_llm_active_display_llm", default=None)
_deferred_history_sink = contextvars.ContextVar("praisonai_llm_deferred_history_sink", default=None)
# ``(llm, takes_over)`` bound by the owning Agent for one request. ``takes_over(error)`` is true
# while the Agent would hand the request to its next fallback model for this error.
_next_model = contextvars.ContextVar("praisonai_llm_next_model", default=None)


@contextmanager
def _bind_next_model(llm, takes_over):
    """Tell ``llm`` that the Agent has another model for some errors, so long waits are not needed."""
    token = _next_model.set((llm, takes_over))
    try:
        yield
    finally:
        _next_model.reset(token)
# ``(llm, notify, anotify, backoff)``: the owning Agent's ``ON_RETRY`` hooks and the waits of its ``retry=``.
_retry_hook_sink = contextvars.ContextVar("praisonai_llm_retry_hook_sink", default=None)
# The LLM whose next request is sent only once: its retries are already used up.
_single_try = contextvars.ContextVar("praisonai_llm_single_try", default=None)


@contextmanager
def _share_usage_sink(llm, owner):
    """Report the calls of ``llm``, a helper of ``owner``, to the Agent bound to ``owner``, if any."""
    sink = _usage_sink.get()
    if sink is None or sink[0] is not owner:
        yield
        return
    token = _usage_sink.set((llm, partial(sink[1], asked=llm)))
    try:
        yield
    finally:
        _usage_sink.reset(token)


@contextmanager
def _bind_deferred_tool_history(llm, append):
    """Route this model attempt's deferred results through its transcript callback."""
    token = _deferred_history_sink.set((llm, append))
    try:
        yield
    finally:
        _deferred_history_sink.reset(token)


@contextmanager
def _bind_agent_request_limiter(llm, limiter, cancel_token=None):
    """Bind an Agent's limiter for one dispatch on a possibly shared LLM."""
    token = _agent_request_limiter.set((llm, limiter, cancel_token))
    try:
        yield
    finally:
        _agent_request_limiter.reset(token)


@contextmanager
def _bind_agent_display_llm(llm):
    """Mark ``llm`` as answering for an Agent that will display the approved reply itself."""
    token = _agent_display_llm.set(llm)
    try:
        yield
    finally:
        _agent_display_llm.reset(token)


@contextmanager
def _bind_active_display_llm(llm):
    """Record which LLM instance is currently executing a response method."""
    token = _active_display_llm.set(llm)
    try:
        yield
    finally:
        _active_display_llm.reset(token)


def _display_interaction(message, response, *, console=None, **options):
    """Show a question and its answer, unless an agent asked: it shows both itself, once the answer is approved."""
    from ..main import display_interaction
    asked_by = _agent_display_llm.get()
    # A tool can use an LLM object of its own inside the agent's request. That one still shows its answers.
    by_agent = asked_by is not None and _active_display_llm.get() is asked_by
    display_interaction(message, response, console=console, _answer_follows=by_agent, **options)


class _AnyToken:
    """Several cancel tokens as one: set once any of them is."""

    def __init__(self, *tokens):
        self._tokens = tokens
        limits = [d for d in (getattr(t, "deadline", None) for t in tokens) if isinstance(d, (int, float))]
        self.deadline = min(limits, default=None)

    def _first_set(self):
        return next((t for t in self._tokens if getattr(t, "is_set", lambda: False)()), None)

    def is_set(self):
        return self._first_set() is not None

    @property
    def reason(self):
        return getattr(self._first_set(), "reason", None)


def _obey_passed_token(method):
    """Let a call obey the ``cancel_token`` passed to it, and that of the Agent turn it runs in, if any."""
    def binding(self, token):
        bound = self._bound_cancel_token()
        if token is None or token is bound:
            return nullcontext
        return partial(_bind_agent_request_limiter, self, self._additional_request_limiter(),
                       token if bound is None else _AnyToken(bound, token))

    if inspect.isgeneratorfunction(method):
        @wraps(method)
        def call(self, *args, **kwargs):
            bind, chunks = binding(self, kwargs.get("cancel_token")), method(self, *args, **kwargs)
            if bind is not nullcontext:
                from ..utils.turn_limit import yield_bound
                chunks = yield_bound(bind, chunks)
            yield from chunks
    elif inspect.iscoroutinefunction(method):
        @wraps(method)
        async def call(self, *args, **kwargs):
            with binding(self, kwargs.get("cancel_token"))(), _bind_active_display_llm(self):
                return await method(self, *args, **kwargs)
    else:
        @wraps(method)
        def call(self, *args, **kwargs):
            with binding(self, kwargs.get("cancel_token"))(), _bind_active_display_llm(self):
                return method(self, *args, **kwargs)
    return call


class _AgentRequestCancelled(InterruptedError, PraisonAIError):
    """An Agent turn stopped while waiting to submit a provider request."""


def _sdk_retry_delay(error, attempt) -> Optional[float]:
    """Seconds the OpenAI SDK would wait before it retries an answered request, or None.

    None too when the server names the wait: the general policy honours that one.
    """
    from .error_classifier import _is_billing_error, extract_retry_after
    for _ in range(8):  # LiteLLM wraps the SDK's error
        if error is None or type(error).__module__.split(".")[0] == "openai":
            break
        error = error.__cause__ or error.__context__
    status = getattr(error, "status_code", None)
    if not isinstance(status, int) or extract_retry_after(error) is not None or _is_billing_error(error):
        return None
    verdict = (getattr(getattr(error, "response", None), "headers", None) or {}).get("x-should-retry")
    retry = verdict == "true" if verdict in ("true", "false") else status in (408, 409, 429) or status >= 500
    return 0.5 * 2 ** attempt if retry else None


class _ResponsesEndpointMissing(InterruptedError, PraisonAIError):
    """A custom base_url has no /responses route: send this turn to Chat Completions.

    An ``InterruptedError``, so that model middleware may not retry or answer in its place.
    """


class LLMResponseError(Exception):
    """Raised when the LLM tool-calling loop fails and cannot produce a response.

    This ensures a mid-loop failure surfaces as a distinguishable exception to
    the caller instead of being silently swallowed and returned as an empty
    string.
    """
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)


class LLMContextLengthExceededException(Exception):
    """Raised when LLM context length is exceeded"""
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)

    def _is_context_limit_error(self, error_message: str) -> bool:
        """Check if error is related to context length"""
        context_limit_phrases = [
            "maximum context length",
            "context window is too long",
            "context length exceeded",
            "context_length_exceeded"
        ]
        return any(phrase in error_message.lower() for phrase in context_limit_phrases)

@dataclass
class TokenUsage:
    """
    Token usage information from LLM response.
    
    This class provides structured access to token consumption data
    returned by language models, enabling cost tracking and observability.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    audio_input_tokens: int = 0
    audio_output_tokens: int = 0
    
    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary format."""
        return {
            'prompt_tokens': self.prompt_tokens,
            'completion_tokens': self.completion_tokens,
            'total_tokens': self.total_tokens,
            'cached_tokens': self.cached_tokens,
            'reasoning_tokens': self.reasoning_tokens,
            'audio_input_tokens': self.audio_input_tokens,
            'audio_output_tokens': self.audio_output_tokens,
        }

# error_classifier category -> (text-derived kinds that may refine it, default kind).
_CATEGORY_KINDS = {
    "rate_limit": ({"rate_limit", "billing"}, "rate_limit"),
    "auth": ({"auth", "auth_permanent"}, "auth"),
    "context_limit": ({"context_overflow"}, "context_overflow"),
    "invalid_request": (
        {"context_overflow", "model_not_found", "auth", "auth_permanent", "billing", "format_error"},
        "format_error",
    ),
    "transient": ({"overloaded", "idle_timeout"}, "overloaded"),
    "permanent": ({"billing"}, "billing"),
}

class LLM:
    """
    Easy to use wrapper for language models. Supports multiple providers like OpenAI, 
    Anthropic, and others through LiteLLM.
    """
    
    # Class-level flag for one-time logging configuration
    _logging_configured = False

    # Current agent name for per-call token/cost attribution is stored in a
    # PER-INSTANCE ContextVar (see __init__: self._current_agent_name_var).
    #
    # ContextVar, not a plain attribute: a single LLM instance can back two
    # different Agents (Agent(llm=<shared LLM>) is supported), and
    # PraisonAIAgents.arun_all_tasks dispatches tasks concurrently via
    # asyncio.gather on one thread. With a plain attribute, task A sets
    # "Researcher", awaits the network call, task B sets "Writer" on the SAME
    # object, and when A's response returns it reads "Writer" -- A's tokens get
    # attributed to B. A ContextVar is copied per task at gather/create_task
    # time, so each concurrently-gathered coroutine keeps its own value across
    # the await (same reasoning as _tools_scope_depths in agents/agents.py).
    #
    # Per-instance (not class-level): two distinct LLM instances -- including an
    # original and its clone -- must keep independent attribution state within
    # the same context, otherwise the last writer's agent name leaks across LLMs.

    
    # Class-level cache for LiteLLM module (avoids repeated import overhead)
    _litellm_module = None
    
    # Class-level flag for LiteLLM global settings (set once)
    _litellm_configured = False
    
    # Default window sizes for different models (75% of actual to be safe)
    MODEL_WINDOWS = {
        # OpenAI
        "gpt-6-luna": 750000,             # 1,000,000 actual
        "gpt-6": 300000,                  # 400,000 actual
        "gpt-4": 6144,                    # 8,192 actual
        "gpt-4o": 96000,                       # 128,000 actual
        "gpt-4o-mini": 96000,            # 128,000 actual
        "gpt-4-turbo": 96000,            # 128,000 actual
        "o1-preview": 96000,             # 128,000 actual
        "o1-mini": 96000,                # 128,000 actual
        
        # Anthropic
        "claude-3-5-sonnet": 12288,       # 16,384 actual
        "claude-3-sonnet": 12288,         # 16,384 actual
        "claude-3-opus": 96000,           # 128,000 actual
        "claude-3-haiku": 96000,          # 128,000 actual
        
        # Gemini
        "gemini-2.0-flash": 786432,       # 1,048,576 actual
        "gemini-1.5-pro": 1572864,        # 2,097,152 actual
        "gemini-1.5-flash": 786432,       # 1,048,576 actual
        "gemini-1.5-flash-8b": 786432,    # 1,048,576 actual
        
        # Deepseek
        "deepseek-chat": 96000,           # 128,000 actual
        
        # Groq
        "gemma2-9b-it": 6144,            # 8,192 actual
        "gemma-7b-it": 6144,             # 8,192 actual
        "llama3-70b-8192": 6144,         # 8,192 actual
        "llama3-8b-8192": 6144,          # 8,192 actual
        "mixtral-8x7b-32768": 24576,     # 32,768 actual
        "llama-3.3-70b-versatile": 96000, # 128,000 actual
        "llama-3.3-70b-instruct": 96000,  # 128,000 actual
        
        # Other llama models
        "llama-3.1-70b-versatile": 98304, # 131,072 actual
        "llama-3.1-8b-instant": 98304,    # 131,072 actual
        "llama-3.2-1b-preview": 6144,     # 8,192 actual
        "llama-3.2-3b-preview": 6144,     # 8,192 actual
        "llama-3.2-11b-text-preview": 6144,  # 8,192 actual
        "llama-3.2-90b-text-preview": 6144   # 8,192 actual
    }

    # Ollama-specific prompt constants
    OLLAMA_TOOL_USAGE_PROMPT = "Please analyze the request and use the available tools to help answer the question. Start by identifying what information you need."
    OLLAMA_FINAL_ANSWER_PROMPT = "Based on the tool results above, please provide the final answer to the original question."

    # Step-limit finalisation constants (used when the tool loop hits max_iter)
    STEP_LIMIT_WRAP_UP_PROMPT = (
        "You have reached the step limit for this task. Do not call any tools. "
        "Provide a final answer that summarises what you accomplished, what "
        "remains unfinished, and any suggested next steps, using the tool "
        "results already gathered."
    )
    STEP_LIMIT_FALLBACK_MESSAGE = "Reached the step limit before finishing this task."

    # Stalled-tool-loop finalisation: used when a provider re-emits an
    # identical tool call with no prose, so the loop cannot make progress.
    TOOL_LOOP_STALL_PROMPT = (
        "The tools have already been called and their results are above. "
        "Do not call any tools. Answer the original question now using "
        "those results."
    )
    
    # Force tool usage prompt template (used when model ignores tools)
    FORCE_TOOL_USAGE_PROMPT = """You MUST use one of the available tools to answer this question.
Do NOT provide a direct answer. Respond ONLY with a tool call.

Available tools: {tool_names}

Respond with a JSON object in this format:
{{"name": "tool_name", "arguments": {{"arg1": value1, "arg2": value2}}}}"""

    # Tool call repair prompt template (used when tool call is malformed)
    TOOL_CALL_REPAIR_PROMPT = """Your previous tool call was malformed: {error}

Please try again. Available tools:
{tool_schemas}

Respond with ONLY a valid JSON tool call in this format:
{{"name": "tool_name", "arguments": {{"arg1": value1, "arg2": value2}}}}"""
    
    # Ollama iteration threshold for summary generation
    OLLAMA_SUMMARY_ITERATION_THRESHOLD = 1

    @classmethod
    def _configure_logging(cls, *, keep_callbacks: bool = False):
        """Configure logging settings once for all LLM instances."""
        # First, configure litellm via the centralized logging module
        from .._logging import configure_litellm
        configure_litellm()
        
        try:
            import litellm
            # Disable telemetry
            litellm.telemetry = False
            
            # Set litellm options globally
            litellm.set_verbose = False
            if not keep_callbacks:
                # Preserve externally-set callbacks (e.g., from observability providers)
                _existing_callbacks = getattr(litellm, 'callbacks', []) or []
                _existing_success = getattr(litellm, 'success_callback', []) or []
                _obs_callbacks = [c for c in _existing_callbacks if isinstance(c, str) and c in (
                    'langsmith', 'langfuse', 'datadog', 'opik', 'braintrust', 'mlflow', 'langwatch',
                )]
                _obs_success = [c for c in _existing_success if isinstance(c, str) and c in (
                    'langsmith', 'langfuse', 'datadog', 'opik', 'braintrust', 'mlflow', 'langwatch',
                )]
                litellm.success_callback = _obs_success
                litellm._async_success_callback = []
                litellm.callbacks = _obs_callbacks

            # Suppress all litellm debug info
            litellm.suppress_debug_info = True
            if hasattr(litellm, '_logging'):
                litellm._logging._disable_debugging()
            
            # Always suppress litellm's internal debug messages
            get_logger("litellm.utils").setLevel(logging.WARNING)
            get_logger("litellm.main").setLevel(logging.WARNING)
            get_logger("litellm.litellm_logging").setLevel(logging.WARNING)
            get_logger("litellm.transformation").setLevel(logging.WARNING)
            
            # Allow httpx logging when LOGLEVEL=debug, otherwise suppress it
            loglevel = os.environ.get('LOGLEVEL', 'INFO').upper()
            if loglevel == 'DEBUG':
                get_logger("litellm.llms.custom_httpx.http_handler").setLevel(logging.INFO)
            else:
                get_logger("litellm.llms.custom_httpx.http_handler").setLevel(logging.WARNING)
            
            # Keep asyncio at WARNING unless explicitly in high debug mode
            get_logger("asyncio").setLevel(logging.WARNING)
            get_logger("selector_events").setLevel(logging.WARNING)
            
            # Enable error dropping for cleaner output
            litellm.drop_params = True
            # Enable parameter modification for providers like Anthropic
            litellm.modify_params = True
            
            if hasattr(litellm, '_logging'):
                litellm._logging._disable_debugging()
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            
            cls._logging_configured = True
            
        except ImportError:
            # If litellm not installed, we'll handle it in __init__
            pass

    @staticmethod
    def _ensure_configured(*, keep_callbacks: bool = False) -> None:
        """Run first-use LiteLLM setup, optionally keeping application callbacks."""
        if LLM._logging_configured:
            return
        with _CONFIGURE_LOCK:
            if not LLM._logging_configured:
                LLM._configure_logging(keep_callbacks=keep_callbacks)

    def _should_log_config(self, verbose=None):
        """Cheap predicate for whether debug config logging is enabled.

        Lets callers skip building large debug-only argument dicts (including
        ``str(kwargs)``) on the common non-debug path.

        Args:
            verbose: Optional per-call verbose value; falls back to ``self.verbose``.
        """
        if verbose is None:
            verbose = self.verbose if hasattr(self, 'verbose') else False
        return get_logger().getEffectiveLevel() == logging.DEBUG or (not isinstance(verbose, bool) and verbose >= 10)

    def _log_llm_config(self, method_name: str, **config):
        """Centralized debug logging for LLM configuration and parameters.
        
        Args:
            method_name: The name of the method calling this logger (e.g., '__init__', 'get_response')
            **config: Configuration parameters to log
        """
        # Check for debug logging - either global debug level OR explicit verbose mode
        verbose = config.get('verbose', self.verbose if hasattr(self, 'verbose') else False)
        should_log = self._should_log_config(verbose)
        
        if should_log:
            # Mask sensitive information
            safe_config = config.copy()
            if 'api_key' in safe_config:
                safe_config['api_key'] = "***" if safe_config['api_key'] is not None else None
            if 'extra_settings' in safe_config and isinstance(safe_config['extra_settings'], dict):
                safe_config['extra_settings'] = {k: v for k, v in safe_config['extra_settings'].items() if k not in ["api_key"]}
            
            # Handle special formatting for certain fields
            if 'prompt' in safe_config:
                prompt = safe_config['prompt']
                # Convert to string first for consistent logging behavior
                prompt_str = str(prompt) if not isinstance(prompt, str) else prompt
                if len(prompt_str) > 100:
                    safe_config['prompt'] = prompt_str[:100] + "..."
                else:
                    safe_config['prompt'] = prompt_str
            if 'system_prompt' in safe_config:
                sp = safe_config['system_prompt']
                if sp and isinstance(sp, str) and len(sp) > 100:
                    safe_config['system_prompt'] = sp[:100] + "..."
            if 'chat_history' in safe_config:
                ch = safe_config['chat_history']
                safe_config['chat_history'] = f"[{len(ch)} messages]" if ch else None
            if 'tools' in safe_config:
                tools = safe_config['tools']
                # Check if tools is iterable before processing
                if tools and isinstance(tools, (list, tuple)):
                    safe_config['tools'] = [t.__name__ if hasattr(t, "__name__") else str(t) for t in tools]
                elif tools and callable(tools):
                    safe_config['tools'] = tools.__name__ if hasattr(tools, "__name__") else str(tools)
                else:
                    safe_config['tools'] = None
            if 'output_json' in safe_config:
                oj = safe_config['output_json']
                safe_config['output_json'] = str(oj.__class__.__name__) if oj else None
            if 'output_pydantic' in safe_config:
                op = safe_config['output_pydantic']
                safe_config['output_pydantic'] = str(op.__class__.__name__) if op else None
            
            # Log based on method name - check more specific conditions first
            if method_name == '__init__':
                logger.debug(f"LLM instance initialized with: {json.dumps(safe_config, indent=2, default=str)}")
            elif "parameters" in method_name:
                logger.debug(f"{method_name}: {json.dumps(safe_config, indent=2, default=str)}")
            elif "_async" in method_name:
                logger.debug(f"LLM async instance configuration: {json.dumps(safe_config, indent=2, default=str)}")
            else:
                logger.debug(f"{method_name} configuration: {json.dumps(safe_config, indent=2, default=str)}")

    def __init__(
        self,
        model: str,
        timeout: Optional[int] = _TIMEOUT_UNSET,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        n: Optional[int] = None,
        max_tokens: Optional[int] = None,
        presence_penalty: Optional[float] = None,
        frequency_penalty: Optional[float] = None,
        logit_bias: Optional[Dict[int, float]] = None,
        response_format: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        logprobs: Optional[bool] = None,
        top_logprobs: Optional[int] = None,
        api_version: Optional[str] = None,
        stop_phrases: Optional[Union[str, List[str]]] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        events: List[Any] = [],
        web_search: Optional[Union[bool, Dict[str, Any]]] = None,
        web_fetch: Optional[Union[bool, Dict[str, Any]]] = None,
        prompt_caching: Optional[Union[bool, Literal["1h"]]] = None,
        claude_memory: Optional[Union[bool, Any]] = None,
        failover_manager: Optional[FailoverManagerProtocol] = None,
        auth: Optional[str] = None,           # NEW: "claude-code", "codex", "gemini-cli", "qwen-cli"
        max_iter: Optional[int] = None,       # NEW: maximum iterations for tool calling loops
        server_side_conversation: bool = False,
        **extra_settings
    ):
        # Configure logging only once at the class level
        LLM._ensure_configured()

        # Use cached LiteLLM module or import once (avoids repeated import overhead)
        if LLM._litellm_module is None:
            try:
                import litellm
                LLM._litellm_module = litellm
            except ImportError:
                raise ImportError(
                    "LiteLLM is required but not installed. "
                    "Please install with: pip install 'praisonaiagents[llm]'"
                )

        self.model = model
        self._stream_usage_by_model: Dict[tuple[str, Optional[str]], bool] = {}
        self.timeout = _DEFAULT_LLM_TIMEOUT_S if timeout is _TIMEOUT_UNSET else timeout
        self.temperature = temperature
        self.top_p = top_p
        self.n = n
        self.max_tokens = max_tokens
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.logit_bias = logit_bias
        self.response_format = response_format
        self.seed = seed
        self.logprobs = logprobs
        self.top_logprobs = top_logprobs
        self.api_version = api_version
        self.stop_phrases = stop_phrases
        self.api_key = api_key
        self.base_url = base_url
        self.events = events
        self.extra_settings = extra_settings
        self.server_side_conversation = server_side_conversation
        self._responses_continuation = None
        self.web_search = web_search
        self.web_fetch = web_fetch
        self.prompt_caching = prompt_caching
        self.claude_memory = claude_memory
        self._claude_memory_tool = None  # Lazy initialized
        self._console = None  # Lazy load console when needed
        self.max_iter = max_iter or 20  # Default to 20 to match ExecutionConfig default
        # Structured stop reason for the last tool-execution loop:
        # "completed" | "max_steps" | "error". Lets callers distinguish a finished
        # task from one truncated by the step budget (see ExecutionConfig.max_steps).
        self._last_stop_reason_var = contextvars.ContextVar("last_stop_reason", default=None)
        self._stop_reason_active_var = contextvars.ContextVar("stop_reason_active", default=None)
        self._last_stop_reason_fallback = (None, "completed")
        self._idle_timeout_breaker = IdleTimeoutBreaker()  # Circuit breaker for idle timeouts
        # Optional Agent-supplied thread-safe append for deferred re-injection.
        # When an Agent owns this LLM it wires its own locked, bounded history
        # append here so a background-resolved defer(...) result replays on a
        # follow-up turn. The LLM layer itself is stateless w.r.t. conversation
        # history (it has no readers of its own list), so no list is kept here.
        # Left None for standalone LLM usage.
        self._agent_history_append = None
        self.verbose = extra_settings.get('verbose', True)
        self.markdown = extra_settings.get('markdown', True)
        self.self_reflect = extra_settings.get('self_reflect', False)
        self.max_reflect = extra_settings.get('max_reflect', 3)
        self.min_reflect = extra_settings.get('min_reflect', 1)
        self.reasoning_steps = extra_settings.get('reasoning_steps', False)
        # Unified, provider-portable reasoning-effort control (Issue #4452).
        # Accepts a graded level (off|minimal|low|medium|high) or a legacy
        # ``thinking_budget`` int; both normalise to one internal value that is
        # translated to each provider's native parameter in
        # ``_build_completion_params``. ``None``/``off`` is a zero-overhead no-op.
        self.reasoning_effort = extra_settings.get(
            'reasoning_effort', extra_settings.get('thinking_budget')
        )
        self.metrics = extra_settings.get('metrics', False)
        # Auto-detect XML tool format for known models, or allow manual override
        self.xml_tool_format = extra_settings.get('xml_tool_format', 'auto')
        # In-loop context management (clear-then-compact between tool iterations).
        # Enabled by default but a true no-op below threshold (cheap token count only).
        self._in_loop_compaction = extra_settings.get('in_loop_compaction', True)
        self._clear_threshold_pct = extra_settings.get('clear_threshold_pct', 0.5)
        self._compact_threshold_pct = extra_settings.get('compact_threshold_pct', 0.8)
        self._keep_recent_tool_results = extra_settings.get('keep_recent_tool_results', 6)
        self._loop_compactor = None  # Lazily created on first in-loop management call
        self._loop_compactor_model = None  # Model the cached compactor was built for
        self._loop_managed_tokens = {}  # Per-conversation token count after the last in-loop clear/compact pass
        
        # Tool calling reliability settings (for weak models like Ollama)
        # These are auto-configured for Ollama providers if not explicitly set
        self._max_tool_repairs_explicit = 'max_tool_repairs' in extra_settings
        self._force_tool_usage_explicit = 'force_tool_usage' in extra_settings
        self.max_tool_repairs = extra_settings.get('max_tool_repairs', 0)  # Will be set to 2 for Ollama if not explicit
        self.force_tool_usage = extra_settings.get('force_tool_usage', 'never')  # Will be set to 'auto' for Ollama if not explicit
        # Optional per-tool timeout (ms). When set, a hung tool is abandoned and
        # surfaced as a typed timeout result instead of blocking the turn.
        # Opt-in via extra_settings (no new required param); defaults to None
        # for zero regression.
        self.tool_timeout_ms = extra_settings.get('tool_timeout_ms', None)
        
        # Initialize provider adapter for dispatch logic
        self._provider_adapter = self._initialize_provider_adapter()
        
        # Apply provider-specific defaults after adapter is initialized
        self._apply_provider_defaults()
        
        # Token tracking
        self.last_token_metrics: Optional[TokenMetrics] = None
        self.session_token_metrics: Optional[TokenMetrics] = None
        # Agent attribution is task-local: a single LLM instance is often shared
        # by several concurrently-running agents (gateway channels, asyncio.gather),
        # so a plain attribute would let one agent's set_current_agent() clobber
        # another's mid-await and misattribute token spend (issues #5052/#3933).
        # A ContextVar keeps each task's value isolated; the ``current_agent_name``
        # property below preserves the historical attribute-style read/write API.
        self._current_agent_name_var: contextvars.ContextVar[Optional[str]] = (
            contextvars.ContextVar("praison_llm_current_agent_name", default=None)
        )
        self._current_agent_id_var: contextvars.ContextVar[Optional[str]] = (
            contextvars.ContextVar("current_agent_id", default=None)
        )

        # Rate limiting and retry settings
        self._rate_limiter = extra_settings.get('rate_limiter', None)
        self._max_retries = extra_settings.get('max_retries', 3)
        self._max_retries_explicit = 'max_retries' in extra_settings
        # Fixed delay applies only when explicitly configured; otherwise use jitter.
        self._retry_delay = extra_settings.get('retry_delay', 60)
        self._retry_delay_explicit = 'retry_delay' in extra_settings
        # Seconds to keep retrying a request that never left the host (DNS
        # failure, no route) without using max_retries (#6636). 0 disables.
        self._network_retry_budget = extra_settings.get('network_retry_budget', 300)

        # Subscription auth
        self._auth_provider_id = auth
        self._cached_subscription_creds = None  # SubscriptionCredentials | None
        
        # Failover management
        self._failover_manager = failover_manager
        self._current_profile = None  # Track current auth profile for failover
        if self._failover_manager:
            # What a profile without its own model, address or key uses.
            self._shared_route = {"model": self._resolve_openai_compatible_model(), "api_key": self.api_key,
                                  "base_url": self.base_url, "api_base": self.base_url}
            self._current_profile = self._next_profile()
            if self._current_profile:
                # Apply the initial profile's values to the instance attributes
                # (backward compatible with the documented llm.api_key/model
                # surface). Later failover rotations are per-call only and do
                # not mutate these attributes (issue #3613 gap 2).
                profile = self._current_profile
                if profile.model and self._other_provider(self._shared_route["model"], profile.model):
                    self.api_key = self.base_url = None
                if profile.api_key:
                    self.api_key = profile.api_key
                if profile.base_url:
                    self.base_url = profile.base_url
                if profile.model and profile.model != self.model:
                    logger.info(f"Failover: using profile model {profile.model}")
                    self.model = profile.model

        # Cache for formatted tools and messages
        self._formatted_tools_cache = {}
        self._max_cache_size = 100
        
        # Configure LiteLLM global settings only once (avoids repeated setup cost)
        if not LLM._litellm_configured:
            litellm = LLM._litellm_module
            litellm.drop_params = True
            litellm.modify_params = True
            LLM._litellm_configured = True
        self._setup_event_tracking(events)
        
        # Log all initialization parameters when in debug mode or verbose >= 10
        self._log_llm_config(
            '__init__',
            model=self.model,
            timeout=self.timeout,
            temperature=self.temperature,
            top_p=self.top_p,
            n=self.n,
            max_tokens=self.max_tokens,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            logit_bias=self.logit_bias,
            response_format=self.response_format,
            seed=self.seed,
            logprobs=self.logprobs,
            top_logprobs=self.top_logprobs,
            api_version=self.api_version,
            stop_phrases=self.stop_phrases,
            api_key=self.api_key,
            base_url=self.base_url,
            verbose=self.verbose,
            markdown=self.markdown,
            reflection=self.self_reflect,
            max_reflect=self.max_reflect,
            min_reflect=self.min_reflect,
            reasoning_steps=self.reasoning_steps,
            extra_settings=self.extra_settings
        )
    
    @property
    def console(self):
        """Lazily initialize Rich Console only when needed."""
        if self._console is None:
            from rich.console import Console
            self._console = _get_console()()
        return self._console

    def _detect_provider(self) -> str:
        """
        Detect provider from model name.
        
        Consolidates all provider detection logic into a single method
        that replaces scattered _is_X_provider() calls.
        
        Returns:
            Provider name (e.g., "ollama", "anthropic", "gemini", "openai")
        """
        if not self.model:
            return "default"
        
        model_lower = self.model.lower()
        
        # Parse route prefix for explicit provider routing
        provider_prefix = model_lower.split("/", 1)[0] if "/" in model_lower else None
        
        # Explicit provider prefixes take priority.
        # "ollama_chat" is litellm's recommended prefix for Ollama tool calling
        # and must not be treated as a different provider than "ollama".
        if provider_prefix in {"ollama", "ollama_chat"}:
            return "ollama"
        # Local servers that speak real OpenAI over HTTP. They keep the standard
        # tool-message shape (unlike Ollama) but serve locally-hosted weights
        # that benefit from a tool-call repair budget. "huggingface" is
        # deliberately absent: that prefix is the hosted Inference API.
        if provider_prefix in {"lm_studio", "lmstudio", "vllm", "hosted_vllm",
                               "llamacpp", "llama_cpp"}:
            return "local"
        if provider_prefix in {"anthropic", "claude"}:
            return "anthropic"
        if provider_prefix in {"gemini", "google"} and "gemini" in model_lower:
            return "gemini"

        # A custom/plugin provider registered via ``add_provider_adapter`` or
        # the ``praisonai.providers`` entry-point group, addressed explicitly as
        # ``myprovider/model``, must route to its own adapter rather than silently
        # falling through to "openai". Lazy + failure-tolerant: discovery never
        # breaks detection, and built-ins are handled above so this only ever
        # matches a genuinely custom prefix.
        if provider_prefix:
            try:
                from .adapters import _provider_adapters, load_provider_entry_points
                if provider_prefix not in _provider_adapters:
                    load_provider_entry_points()
                if provider_prefix in _provider_adapters:
                    return provider_prefix
            except Exception:  # noqa: BLE001 - detection must never raise
                logger.debug("Provider adapter discovery failed for %r", provider_prefix, exc_info=True)

        # Use existing robust Ollama detection logic first
        if self._is_ollama_provider():
            return "ollama"
        
        # Check for direct model name patterns (not substrings)
        if model_lower.startswith("claude"):
            return "anthropic"
        
        if model_lower.startswith("gemini") or model_lower.startswith("google/gemini"):
            return "gemini"
        
        # NOTE: the base_url hint that used to live here checked exactly the
        # same three URLs for exactly the same two patterns as
        # _is_ollama_provider() above, so it was an unguarded duplicate -- and
        # it re-captured hosted models that _is_ollama_provider() had just
        # correctly declined. Detection now happens once, in one place.

        # Substring fallback for routed models whose provider is not the first
        # path segment (e.g. bedrock/anthropic.claude-*, vertex_ai/claude-*,
        # openrouter/anthropic/*, vertex_ai/gemini-*). Mirrors the substring
        # fallback in get_provider_adapter so these get the correct adapter
        # (and its streaming guard) instead of falling through to "openai".
        if "claude" in model_lower or "anthropic" in model_lower:
            return "anthropic"
        if "gemini" in model_lower:
            return "gemini"
        
        # Default fallback
        return "openai"
    
    def _initialize_provider_adapter(self):
        """Initialize provider adapter based on detected provider."""
        provider = self._detect_provider()
        
        # Import here to avoid circular imports
        from .adapters import get_provider_adapter
        adapter = get_provider_adapter(provider)
        
        logger.debug(f"[ADAPTER] Initialized {provider} adapter: {adapter.__class__.__name__}")
        return adapter
    
    def _apply_provider_defaults(self):
        """Apply provider-specific defaults via adapter pattern."""
        if hasattr(self, '_provider_adapter') and self._provider_adapter:
            defaults = self._provider_adapter.get_default_settings()
            if defaults:
                # Apply defaults only if not explicitly set by user
                if not self._max_tool_repairs_explicit and 'max_tool_repairs' in defaults:
                    self.max_tool_repairs = defaults['max_tool_repairs']
                if not self._force_tool_usage_explicit and 'force_tool_usage' in defaults:
                    self.force_tool_usage = defaults['force_tool_usage']
                
                if defaults:  # Only log if there were actual defaults
                    logger.debug(f"[PROVIDER_DEFAULTS] Applied {self._provider_adapter.__class__.__name__} defaults: {defaults}")

    def _is_ollama_provider(self) -> bool:
        """Detect if this is an Ollama provider regardless of naming convention"""
        if not self.model:
            return False
        
        # An explicit Ollama route prefix -- the user speaking, always wins.
        # "ollama_chat/" is litellm's recommended prefix for Ollama tool calling
        # and resolves to provider "ollama" in _detect_provider, so omitting it
        # here made this predicate disagree with the adapter that gets selected.
        if self.model.startswith(("ollama/", "ollama_chat/")):
            return True

        # A base_url says WHERE the server is, not WHAT it serves. Only let it
        # imply Ollama for a model that could plausibly be running locally.
        # Without this, the README's own local-model recipe
        # (OPENAI_BASE_URL=http://localhost:11434/v1) gave gpt-4o and
        # claude-* the Ollama adapter: tool results downgraded to
        # natural-language user turns, streaming-with-tools disabled, and
        # forced-tool prompts injected into a conversation that never needed
        # them.
        from .model_providers import is_hosted_only_model
        if is_hosted_only_model(self.model):
            return False

        # Check base_url if provided
        if self.base_url and "ollama" in self.base_url.lower():
            return True
            
        # Check environment variables for Ollama base URL
        base_url = os.getenv("OPENAI_BASE_URL", "")
        api_base = os.getenv("OPENAI_API_BASE", "")
        
        # Common Ollama endpoints (including custom ports)
        if any(url and ("ollama" in url.lower() or ":11434" in url) 
               for url in [base_url, api_base, self.base_url or ""]):
            return True
        
        return False

    def _is_local_openai_provider(self) -> bool:
        """Detect local OpenAI-compatible servers (LM Studio, vLLM, llama.cpp).

        These speak the standard OpenAI protocol, so well-formed tool calls
        arrive as ``message.tool_calls``. But after a tool-call *repair* prompt
        the model is asked to reply with a bare JSON tool call as text content;
        like Ollama, that text must be reconstructed into a dispatchable tool
        call rather than returned as the final answer.
        """
        return self._detect_provider() == "local"

    def _recover_text_tool_calls(self, response_text: Optional[str], formatted_tools) -> Optional[List[Dict[str, Any]]]:
        """The tool calls that a model wrote into its answer instead of the ``tool_calls`` field.

        The adapter knows the forms that local engines use. After that, any
        ``<tool_call>`` block counts that stands outside fenced code (an example
        is never executed) and names an advertised tool. A plain JSON answer is
        never taken for a call.
        """
        if not isinstance(response_text, str) or not response_text or not formatted_tools:
            return None
        from .adapters import _recover_tool_call_tags

        adapter = getattr(self, "_provider_adapter", None)
        calls = (adapter and adapter.recover_tool_calls_from_text(response_text, formatted_tools)
                 or _recover_tool_call_tags(response_text, formatted_tools))
        if calls:
            logger.debug(f"Recovered tool calls from response text: {calls}")
        return calls

    def _parse_retry_delay(self, error_message: Union[Exception, str]) -> Optional[float]:
        """Parse retry delay from a rate limit error.

        Args:
            error_message: The provider exception (preferred, so the structured
                ``Retry-After`` response header is honoured) or its message

        Returns:
            Provider delay in seconds, explicit fixed delay, or None if unspecified
        """
        # Max delay cap to prevent unbounded sleep (5 minutes default)
        max_delay = 300
        if self._rate_limiter is not None and hasattr(self._rate_limiter, 'max_retry_delay'):
            max_delay = self._rate_limiter.max_retry_delay

        from .error_classifier import extract_retry_after

        error = error_message if isinstance(error_message, BaseException) else Exception(error_message)
        delay = extract_retry_after(error, cap_seconds=max_delay)
        if delay is None and self._retry_delay_explicit:
            return self._retry_delay
        return delay

    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Check if an exception is a rate limit error.

        Args:
            error: The exception to check

        Returns:
            True if this is a rate limit (429) error
        """
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()

        # Check for common rate limit indicators. This helper has no production
        # callers (the runtime retry path uses classify_error_kind() /
        # resolve_failover_decision()); it exists only for tests and is kept in
        # step with error_classifier.classify_error() via
        # test_rate_limit_backward_compat. The two silently diverged when that
        # classifier learned 'quota exceeded' (Gemini's phrasing for a
        # per-minute limit) and this list did not.
        from .error_classifier import _status_in_text
        if re.search(_status_in_text(429), f"{error_type} {error_str}"):
            return True
        indicators = [
            'rate limit',
            'ratelimit',
            'too many request',
            'resource_exhausted',
            'quota exceeded',
            'tokens per minute',
        ]

        return any(indicator in error_str or indicator in error_type for indicator in indicators)

    def classify_error_kind(self, error: Exception) -> AgentErrorKind:
        """
        Classify error into typed AgentErrorKind instead of freeform strings.

        The HTTP status code / exception type (via ``error_classifier``) is
        authoritative; message text only refines the kind within that category,
        so e.g. a 400 whose body happens to contain "500" is never retried as
        an overload.

        Args:
            error: Exception to classify

        Returns:
            AgentErrorKind: Typed error classification
        """
        text_kind = self._classify_error_kind_from_text(error)
        from .error_classifier import _classify_by_type_and_code, _extract_status_code
        category = _classify_by_type_and_code(error)
        if category is None:
            return text_kind
        allowed, default = _CATEGORY_KINDS[category.value]
        if text_kind in allowed:
            return text_kind
        # A 404 from a completion endpoint means the model/deployment is missing.
        if _extract_status_code(error) == 404 or type(error).__name__ == "NotFoundError":
            return "model_not_found"
        if default == "overloaded" and "timeout" in type(error).__name__.lower():
            return "idle_timeout"
        return default

    def _classify_error_kind_from_text(self, error: Exception) -> AgentErrorKind:
        """Message-substring fallback used when no status code / type is known."""
        from .error_classifier import _status_in_text
        error_str = str(error).lower()
        error_type = type(error).__name__.lower()
        
        # Check for permanent auth errors first (non-retryable)
        if any(indicator in error_str for indicator in [
            "invalid api key", "api key not found", "invalid_api_key",
            "incorrect api key", "authentication_error",
            "oauth access token has been revoked", "token has been revoked",
            "oauth session expired", "could not be refreshed",
        ]):
            return "auth_permanent"
        
        # Retryable authentication errors
        if any(indicator in error_str for indicator in [
            "unauthorized", "api key", "authentication failed",
            "openai_error",
        ]):
            return "auth"
        
        # Billing/quota issues (must be checked before generic 429/rate-limit)
        if any(indicator in error_str for indicator in [
            "insufficient quota", "quota exceeded", "billing", "credit balance", "insufficient credit",
            "payment required", "subscription required", "subscription expired",
            "plan limit"
        ]):
            return "billing"
        
        # Rate limiting 
        if any(indicator in error_str for indicator in [
            "rate limit", "ratelimit", "too many request", "resource_exhausted",
            "usage limit",
        ]) or re.search(_status_in_text(429), f"{error_str} {getattr(error, 'status_code', '')}"):
            return "rate_limit"
        
        # Context length exceeded
        if any(indicator in error_str for indicator in [
            "maximum context length", "context window is too long", 
            "context length exceeded", "context_length_exceeded",
            "input too long", "prompt too long", "prompt is too long",
            "contextwindowexceeded",
        ]) or "contextwindowexceeded" in error_type:
            return "context_overflow"
        
        # Model not found/available
        if any(indicator in error_str for indicator in [
            "model not found", "model_not_found", "unknown model",
            "invalid model", "model does not exist", "model not available"
        ]):
            return "model_not_found"
        
        # Format errors (checked before empty_response so "malformed response"
        # and "*parse error*" are classified as format rather than empty output)
        if any(indicator in error_str for indicator in [
            "validation error", "invalid format", "parse error", "parsing error",
            "malformed", "invalid json", "schema error", "decode error"
        ]):
            return "format_error"
        
        # Empty or missing response content
        if any(indicator in error_str for indicator in [
            "empty response", "no response", "no content", "blank output",
            "null response", "invalid response format",
            "json decode error", "unexpected end of json"
        ]):
            return "empty_response"
        
        # Service overloaded
        if any(indicator in error_str for indicator in [
            "overloaded", "service unavailable", "temporarily unavailable",
            "server overloaded", "server busy", "try again later",
        ]) or re.search(_status_in_text(500, 502, 503), error_str):
            return "overloaded"
        
        # Timeout (potential idle timeout)
        if any(indicator in error_str for indicator in [
            "timeout", "timed out", "connection timeout", "read timeout",
            "request timeout", "deadline exceeded"
        ]):
            return "idle_timeout"
        
        # Default fallback
        return "unknown"
    
    def _is_post_dispatch_failure(self, error: Exception) -> bool:
        """Whether a transient error occurred after the request was dispatched.

        A post-dispatch failure (read timeout, connection reset mid-response)
        means the provider may already have processed the request — replaying it
        is unsafe on a side-effecting turn. A pre-dispatch failure (connect
        timeout, connection refused, DNS/TLS failure) provably never reached the
        provider and is always safe to replay.
        """
        try:
            from .error_classifier import is_replay_unsafe
            return is_replay_unsafe(error)
        except Exception:  # noqa: BLE001 - classification must never break retry
            return False

    def _warn_connection_refused(self) -> None:
        """Name the endpoint that refused the connection and how to start it."""
        model = str(self.model or "")
        url = self.base_url or ("http://localhost:11434" if model.startswith("ollama") else None)
        if url and "@" in url:  # never log credentials embedded in the URL
            from urllib.parse import urlsplit
            parts = urlsplit(url)
            url = parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]).geturl()
        start = "run `ollama serve`" if model.startswith("ollama") or ":11434" in (url or "") else "start the server"
        logger.warning(
            f"Could not connect to {url or 'the model endpoint'} for {model!r}: connection refused. "
            f"Is the server running? To fix it, {start}, or point base_url at the right address."
        )

    def resolve_failover_decision(self, error: Exception, attempt_state: dict) -> FailoverDecision:
        """
        Resolve failover decision based on error kind and attempt state.
        
        Separates classification (error kind) from action (what to do),
        making the policy independently testable and overridable.
        
        Args:
            error: Exception that occurred
            attempt_state: Dict with attempt info like {"attempt": 1, "max_retries": 3}
            
        Returns:
            FailoverDecision: Action to take with reasoning
        """
        error_kind = self.classify_error_kind(error)
        attempt = attempt_state.get("attempt", 1)
        max_retries = attempt_state.get("max_retries", self._max_retries)
        
        # A rejected key or exhausted billing belongs to one credential: with auth
        # profiles rotate; _handle_retry_exception surfaces it when none is left.
        if error_kind in ("auth_permanent", "billing") and self._failover_manager and attempt <= max_retries:
            return FailoverDecision(action="rotate_profile", reason=error_kind, backoff_ms=0, is_retryable=True)

        # The process is shutting down (e.g. Ctrl-C mid-call) or the code is
        # wrong (e.g. a TypeError): every retry fails the same way.
        from .error_classifier import is_programming_error, is_shutdown_error, is_unverified_stream_error
        retry_is_futile = (is_shutdown_error(error) or is_programming_error(error)
                           or is_unverified_stream_error(error) or attempt_state.get("stream_refused"))

        # Non-retryable errors (includes billing errors)
        if retry_is_futile or error_kind in ["auth_permanent", "model_not_found", "format_error", "billing"]:
            return FailoverDecision(
                action="surface_error",
                reason=error_kind,
                is_retryable=False
            )
        
        # Nothing is listening: retrying the same endpoint only delays the
        # error (X-07, as on the OpenAI-client path). Say where and what to run.
        from .error_classifier import _is_connection_refused
        if _is_connection_refused(error):
            # Another auth profile may point at a server that is up: rotate to it.
            if self._failover_manager and attempt <= max_retries:
                return FailoverDecision(action="rotate_profile", reason=error_kind, backoff_ms=0, is_retryable=True)
            self._warn_connection_refused()
            return FailoverDecision(action="surface_error", reason=error_kind, is_retryable=False)

        # Exceeded retry limit
        if attempt > max_retries:
            return FailoverDecision(
                action="surface_error", 
                reason=error_kind,
                is_retryable=False
            )

        # Replay-safety gate (applies to ALL retryable error kinds).
        # A transient failure that happened AFTER the request was dispatched
        # (read timeout, connection reset mid-response, incomplete/chunked read,
        # remote protocol error) may already have produced output server-side and
        # already run any side-effecting tool calls in that turn. Blindly
        # replaying it can double-execute the turn (double billing, re-run of a
        # side-effecting tool). These post-dispatch signals are not all captured
        # by classify_error_kind (e.g. a bare "connection reset" falls through to
        # "unknown"), so the gate is evaluated here — before any retry branch —
        # rather than inside a single error-kind branch. Only block when the turn
        # is side-effecting (exposes tools); a tool-less turn is safe to replay.
        if attempt_state.get("side_effecting") and self._is_post_dispatch_failure(error):
            return FailoverDecision(
                action="surface_error",
                reason="provider_outcome_unknown",
                is_retryable=False
            )

        # Rate limiting - extract retry delay
        if error_kind == "rate_limit":
            backoff = self._parse_retry_delay(error)
            if backoff is None:
                from .error_classifier import ErrorCategory, get_retry_delay
                backoff = get_retry_delay(ErrorCategory.RATE_LIMIT, attempt)
            return FailoverDecision(
                action="retry",
                reason=error_kind, 
                backoff_ms=int(backoff * 1000),
                is_retryable=True
            )
        
        # Auth errors - try profile rotation if available, else surface.
        # Without a failover manager there is no alternate credential to try,
        # so blind retry cannot succeed — surface the auth failure immediately.
        if error_kind == "auth":
            if self._failover_manager:
                return FailoverDecision(
                    action="rotate_profile",
                    reason=error_kind,
                    backoff_ms=1000,  # Brief delay before trying new profile
                    is_retryable=True
                )
            return FailoverDecision(
                action="surface_error",
                reason=error_kind,
                is_retryable=False
            )
        
        # Overloaded/timeout - retry with exponential backoff
        # (Post-dispatch replay-safety is already handled by the gate above.)
        if error_kind in ["overloaded", "idle_timeout"]:
            # For idle timeouts, check circuit breaker
            if error_kind == "idle_timeout":
                breaker_hit = self._idle_timeout_breaker.record_idle_timeout()
                if breaker_hit:
                    return FailoverDecision(
                        action="surface_error",
                        reason="idle_timeout", 
                        is_retryable=False
                    )
            
            backoff = min(2000 * (2 ** (attempt - 1)), 30000)  # 2s, 4s, 8s, ... cap at 30s
            return FailoverDecision(
                action="retry",
                reason=error_kind,
                backoff_ms=backoff,
                is_retryable=True
            )
        
        # Context overflow - non-retryable without intervention
        if error_kind == "context_overflow":
            return FailoverDecision(
                action="surface_error",
                reason=error_kind,
                is_retryable=False
            )
        
        # Unknown/other errors - limited retry with short backoff
        backoff = 1000 * attempt  # Linear backoff: 1s, 2s, 3s
        return FailoverDecision(
            action="retry" if attempt <= 2 else "surface_error",
            reason=error_kind,
            backoff_ms=backoff,
            is_retryable=attempt <= 2
        )

    def _switch_to_profile(self, profile: "AuthProfile") -> None:
        """Switch to a new auth profile for failover.

        The profile's credentials are threaded through the per-call kwargs of
        the retry loop instead of being written onto the shared instance. The
        old behaviour mutated ``self.api_key``/``self.base_url``/``self.model``
        on a shared ``LLM`` (issue #3613 gap 2), so concurrent requests on one
        instance could silently cross-talk credentials and model after a
        failover rotation. Keeping the instance attributes on the initial
        profile preserves single-profile behaviour and the documented
        ``llm.api_key``/``llm.model`` surface.

        Args:
            profile: AuthProfile to switch to
        """
        # NOTE: profile values are applied to the per-call kwargs by
        # _handle_retry_exception when it rotates. This method is kept as a
        # no-op placeholder so any out-of-tree callers that invoke it directly
        # keep working; it intentionally no longer mutates shared state.
        if profile is None:
            return

    def _response_model_for_tracking(self, response: Any) -> str:
        """Model to attribute token usage to for a completed call.

        Prefers the model carried on the response itself, which reflects the
        provider/profile that actually served the request. This is race-free
        under concurrency (unlike reading the shared ``self._current_profile``)
        and stays correct after a failover rotation. Falls back to
        ``self.model`` when the response does not expose a model.
        """
        model = None
        if isinstance(response, dict):
            model = response.get("model")
        else:
            model = getattr(response, "model", None)
        return model or self.model

    def _select_active_profile(self, kwargs: dict, profile: Optional["AuthProfile"] = None):
        """Pick the profile a fresh call should start on, honoring rotation.

        Defaults to the construction-time ``self._current_profile`` so existing
        behaviour and multi-agent safety are unchanged (the shared instance
        state is never mutated). Only when the manager is configured with
        ``rotate_on_success`` do we re-select via ``get_next_profile()`` so a
        long-lived, shared ``LLM`` actually spreads successful traffic across
        the equal-priority tier instead of pinning its first profile forever.
        The chosen profile travels in per-call kwargs, never on ``self``.
        A follow-up of a refused request passes the ``profile`` it was sent with.
        """
        if profile is not None:
            return profile, kwargs if profile == self._current_profile else self._apply_profile_to_kwargs(profile, kwargs)
        profile = self._current_profile
        manager = self._failover_manager
        if manager is None:
            return profile, kwargs
        rotate = getattr(getattr(manager, "config", None), "rotate_on_success", False)
        if not rotate:
            return profile, kwargs
        try:
            rotated = self._next_profile()
        except Exception:  # pragma: no cover - defensive
            return profile, kwargs
        if rotated and rotated != profile:
            profile = rotated
            kwargs = self._apply_profile_to_kwargs(rotated, kwargs)
        return profile, kwargs

    @staticmethod
    def _other_provider(model: Any, new_model: Any) -> bool:
        """True when the two models name different providers; an unknown bare name counts as OpenAI-compatible."""
        from .model_providers import resolve_provider, to_litellm_nvidia_nim
        first, second = (resolve_provider(to_litellm_nvidia_nim(name) or str(name or "")) or "openai"
                         for name in (model, new_model))
        return first != second

    def _serves_shared_model(self, profile: "AuthProfile") -> bool:
        """False when ``profile`` is for another provider than the model it would be used with.

        Only a profile with no model and no address (its own, shared or from the
        environment) is judged: there the model alone decides where its key goes.
        """
        if profile.model or profile.base_url or self._shared_route["base_url"] or not profile.api_key:
            return True
        provider = str(profile.provider or "openai").lower()
        import litellm
        # "openai" is also what a profile gets that names no provider.
        if provider == "openai" or provider not in litellm.provider_list:
            return True
        try:
            serving = litellm.get_llm_provider(self._shared_route["model"])[1]
        except Exception:
            return True  # litellm does not know the model either
        if serving == "openai" and (os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")):
            return True
        return serving == provider

    def _next_profile(self) -> Optional["AuthProfile"]:
        """The manager's next profile that can serve this model, or None."""
        profile = self._failover_manager.get_next_profile()
        if profile is None or self._serves_shared_model(profile):
            return profile
        logger.warning(
            "Failover profile %r is not used for %s: it is for %s and names no model; set model= or base_url= on it",
            profile.name, self._shared_route["model"], profile.provider)
        try:
            # Not marked as failed: another agent with this manager may be able to use it.
            return self._failover_manager.get_next_profile(usable=self._serves_shared_model)
        except TypeError:  # a manager of the caller's own that cannot choose
            return None

    def _leave_profile(self, profile: "AuthProfile", kwargs: dict) -> None:
        """Put the shared values back where ``kwargs`` holds what ``profile`` set for itself."""
        from .model_providers import to_litellm_nvidia_nim
        own_model = profile.model and kwargs.get("model") in (
            profile.model, f"openai/{profile.model}", to_litellm_nvidia_nim(profile.model))
        own_key = profile.api_key
        if own_model:
            if not own_key and str(kwargs["model"]).startswith("nvidia_nim/"):
                # The key that _apply_nvidia_nim_credentials gave the request.
                own_key = os.getenv("NVIDIA_NIM_API_KEY") or os.getenv("NVIDIA_API_KEY") or "not-used"
            kwargs["model"] = self._shared_route["model"]
        for key, own in (("base_url", profile.base_url), ("api_base", profile.base_url), ("api_key", own_key)):
            if (own and kwargs.get(key) == own) or (own_model and key not in kwargs):
                # None, not a missing key: this request goes to the default address.
                kwargs[key] = self._shared_route[key]

    def _apply_profile_to_kwargs(self, profile: "AuthProfile", kwargs: dict,
                                 previous: Optional["AuthProfile"] = None) -> dict:
        """Return a new kwargs dict with profile overrides applied.

        Never mutates ``self``: the active profile is a per-call concern, so
        its credentials travel in the request kwargs only. Callers that pass
        an explicit per-call override (e.g. ``api_key=``) keep it; profile
        values fill in the gaps. What ``previous`` (by default the initial
        profile) set for itself does not pass on to ``profile``.
        """
        from .model_providers import require_local_server_address, to_litellm_nvidia_nim
        kwargs = dict(kwargs)
        previous = previous or self._current_profile
        model_before = kwargs.get("model")
        if previous and previous is not profile:
            self._leave_profile(previous, kwargs)
        if profile.model:
            # Params were already built, so route nvidia/ ids to NIM here too.
            new_model = to_litellm_nvidia_nim(profile.model) or profile.model
            if self._other_provider(kwargs.get("model"), new_model):
                # A key or endpoint carried over to another provider is the
                # wrong vendor's; the profile's own values are re-applied below.
                # What the caller gave for the provider just left stays with it.
                left = not self._other_provider(model_before, new_model)
                for key in ("api_key", "base_url", "api_base"):
                    if not left or kwargs.get(key) == self._shared_route[key]:
                        kwargs.pop(key, None)
            kwargs["model"] = new_model
        if profile.api_key:
            kwargs["api_key"] = profile.api_key
        if profile.base_url:
            kwargs["base_url"] = profile.base_url
            if "input" in kwargs:  # litellm.responses() routes on api_base
                kwargs["api_base"] = profile.base_url
        self._apply_nvidia_nim_credentials(kwargs)
        require_local_server_address(kwargs)
        return kwargs

    def _resolve_subscription_creds(self):
        """Lazy resolve + cache subscription credentials, checking expiration."""
        if not self._auth_provider_id:
            return None
        
        # Check if cached credentials are expired
        if (self._cached_subscription_creds and 
            self._cached_subscription_creds.expires_at_ms and
            self._cached_subscription_creds.expires_at_ms <= int(time.time() * 1000)):
            self._cached_subscription_creds = None
            
        if self._cached_subscription_creds is None:
            from ..auth import resolve_subscription_credentials
            self._cached_subscription_creds = resolve_subscription_credentials(
                self._auth_provider_id,
            )
        return self._cached_subscription_creds

    def _refresh_subscription_creds(self):
        """Force refresh of subscription credentials."""
        if not self._auth_provider_id:
            return None
        from ..auth.subscription.registry import get_subscription_provider
        provider = get_subscription_provider(self._auth_provider_id)
        if provider is None:
            return None
        self._cached_subscription_creds = provider.refresh()
        return self._cached_subscription_creds

    def _should_attempt_auth_refresh(self, e, attempt):
        """Whether an auth-credential refresh should be attempted this attempt.

        Side-effect-free predicate shared by the sync and async retry loops so
        the async loop can decide to offload the blocking refresh to a thread.

        Uses the pure ``classify_error_kind`` classifier directly rather than
        ``resolve_failover_decision``: the latter mutates state (e.g. the idle
        timeout circuit breaker) and is also called by ``_handle_retry_exception``
        for the same exception, which would double-count those mutations.
        """
        if not (self._auth_provider_id and attempt == 0):
            return False
        # Shared OAuth stores (Claude Code Keychain) must not be refreshed here:
        # rotation invalidates tokens for other CLI consumers without persisting back.
        if self._auth_provider_id == "claude-code":
            return False
        return self.classify_error_kind(e) == "auth"

    def _try_refresh_subscription_creds(self):
        """Attempt a credential refresh, keeping failures non-fatal.

        Wraps `_refresh_subscription_creds` so refresh errors never abort the
        retry/failover flow. Returns the refreshed credentials or ``None``. This
        is the blocking (network) step; the async loop runs it off the event
        loop via ``asyncio.to_thread``.
        """
        try:
            logger.info("Authentication error detected - attempting credential refresh")
            return self._refresh_subscription_creds()
        except Exception as refresh_error:  # noqa: BLE001 - refresh failures must stay non-fatal so retry/failover can continue
            logger.warning(
                "Failed to refresh subscription credentials for auth provider %r (%s). "
                "Verify the provider login/configuration and retry or re-authenticate.",
                self._auth_provider_id,
                type(refresh_error).__name__,
            )
            return None

    def _handle_retry_exception(self, e, attempt, kwargs, refreshed_creds=None, active_profile=None):
        """Decide retry vs raise from a failover decision. No sleep/await.

        Shared decision logic used by both the sync (`_call_with_retry`) and
        async (`_call_with_retry_async`) retry loops. Performs failover
        bookkeeping (profile rotation, legacy failover kwargs update) but never
        sleeps or awaits, so it is identical for both paths.

        The blocking credential refresh itself is performed by the caller: the
        sync loop calls `_try_refresh_subscription_creds()` inline, while the
        async loop offloads it to a thread via ``asyncio.to_thread`` so it never
        blocks the event loop. The already-refreshed credentials (if any) are
        passed in via ``refreshed_creds``.

        The active failover profile is a *per-call* value threaded in via
        ``active_profile`` and returned back in the result tuple. It is never
        read from or written to ``self._current_profile`` here, so concurrent
        requests sharing one ``LLM`` instance cannot corrupt each other's
        failover bookkeeping or cost attribution (issue #3613 gap 2).

        Args:
            e: The exception raised by the wrapped call.
            attempt: Zero-based attempt index for the current iteration.
            kwargs: Keyword arguments for the wrapped call (may be updated).
            refreshed_creds: Credentials already refreshed by the caller (off
                the event loop for async), or ``None`` if no refresh was done.
            active_profile: The profile this call is currently using, or
                ``None``. Defaults to the initial profile for backward compat.

        Returns:
            Tuple of (should_raise, category, retry_delay, error_str, kwargs,
            active_profile):
                should_raise: Whether the caller should re-raise immediately.
                category: The error category/reason from the decision.
                retry_delay: Seconds to wait before the next attempt.
                error_str: String form of the exception.
                kwargs: The (possibly updated) keyword arguments.
                active_profile: The (possibly rotated) profile for the next
                    attempt.
        """
        if active_profile is None:
            active_profile = self._current_profile
        # A turn is "side-effecting" when it exposes tools the model may call:
        # a post-dispatch failure on such a turn could have already run a
        # side-effecting tool, so it must not be silently replayed. A turn with
        # no tools (pure completion) has no external side effects, so replaying a
        # post-dispatch failure is safe (at most re-bills the completion, which
        # the provider already dedupes far less than a double tool action).
        # With a retry policy the loop also makes the repeats of the SDK, which
        # never had this limit: without them one timeout would end the turn.
        side_effecting = bool(kwargs.get("tools")) and not self._retries_for_sdk(kwargs)

        from .error_classifier import _refuses_to_stream
        # Use new typed failover decision instead of old classification
        decision = self.resolve_failover_decision(
            e,
            {
                "attempt": attempt + 1,
                "max_retries": self._max_retries,
                "side_effecting": side_effecting,
                "stream_refused": _refuses_to_stream(e, kwargs),
            },
        )

        error_str = str(e)

        # Map decision to old variables for compatibility with existing logic
        category = decision.reason
        can_retry = decision.is_retryable
        retry_delay = decision.backoff_ms / 1000.0  # Convert ms to seconds
        hooks = self._retry_hooks()
        if hooks is not None and hooks[2] and decision.action == "retry" and not self._retry_delay_explicit:
            retry_delay = hooks[2](e, attempt)  # as retry= says; a switch of profile below does not wait

        # Apply refreshed subscription credentials (refresh I/O is done by the
        # caller so the async loop can offload it off the event loop).
        refreshed_auth = False
        if category == "auth" and self._auth_provider_id and attempt == 0 and refreshed_creds:
            # Rebuild parameters (don't clear cache), then re-apply the refreshed
            # credentials *after* the rebuild. _build_completion_params merges the
            # incoming kwargs last, so the failed attempt's stale api_key/base_url
            # would otherwise overwrite the freshly refreshed credentials.
            kwargs = self._build_completion_params(**kwargs)
            kwargs["api_key"] = refreshed_creds.api_key
            if refreshed_creds.base_url:
                kwargs["base_url"] = refreshed_creds.base_url
            if refreshed_creds.headers:
                extra_headers = dict(kwargs.get("extra_headers") or {})
                extra_headers.update(refreshed_creds.headers)
                kwargs["extra_headers"] = extra_headers
            # Retry immediately with refreshed credentials
            can_retry = True
            retry_delay = 0.0
            refreshed_auth = True
            logger.info("Subscription credentials refreshed, retrying...")

        # A successful credential refresh fully resolves the auth error: retry
        # immediately with fresh credentials and skip profile rotation so we
        # neither mark the current profile failed nor overwrite the new creds.
        if refreshed_auth:
            return False, category, retry_delay, error_str, kwargs, active_profile

        # Handle different failover decision actions. Rotation is a per-call
        # concern: the active profile is a local threaded in/out of this method,
        # never self._current_profile, so concurrent calls on one shared LLM
        # cannot mark each other's profiles failed/healthy (issue #3613 gap 2).
        if decision.action == "rotate_profile" and self._failover_manager:
            if active_profile:
                is_rate_limit = (category == "rate_limit")
                self._failover_manager.mark_failure(
                    active_profile, error_str, is_rate_limit=is_rate_limit
                )
            next_profile = self._next_profile()
            if next_profile and next_profile != active_profile:
                # Thread the active profile through the per-call kwargs so the
                # shared instance state is never mutated (issue #3613 gap 2).
                kwargs = self._apply_profile_to_kwargs(next_profile, kwargs, active_profile)
                active_profile = next_profile
                logger.info(f"Failover: switched to profile '{next_profile.name}'")
            else:
                # No alternate profile available - retrying would just hit the
                # same failing profile, so surface the error instead.
                can_retry = False
        # Legacy failover for compatibility (when decision is retry but failover is configured)
        elif self._failover_manager and active_profile and decision.action == "retry":
            is_rate_limit = (category == "rate_limit")
            self._failover_manager.mark_failure(
                active_profile, error_str, is_rate_limit=is_rate_limit
            )
            next_profile = self._next_profile()
            if next_profile and next_profile != active_profile:
                # Thread the active profile through the per-call kwargs so the
                # shared instance state is never mutated (issue #3613 gap 2).
                kwargs = self._apply_profile_to_kwargs(next_profile, kwargs, active_profile)
                active_profile = next_profile
                # Enable retry for profile switch even if originally non-retryable
                can_retry = True
                retry_delay = 0.0
                logger.info(f"Failover: switched to profile '{next_profile.name}'")

        if "messages" in kwargs:
            # The SDK inside LiteLLM made its quick retries on the first try. Each later
            # try is one request, so the two budgets add up instead of multiplying.
            kwargs = {**kwargs, "max_retries": 0}
        should_raise = decision.action == "surface_error" or not can_retry
        if not should_raise and not self._failover_manager and self._has_next_model(e):
            # The Agent has another model for this error. Try once more, soon, then let it switch.
            should_raise = attempt >= 1
            retry_delay = min(retry_delay, 1.0)
        return should_raise, category, retry_delay, error_str, kwargs, active_profile

    def _has_next_model(self, error) -> bool:
        """True when the owning Agent has another model ready to take over for ``error``."""
        binding = _next_model.get()
        return bool(binding is not None and binding[0] is self and binding[1](error))

    def _unreachable_retry_delay(self, error, state: Dict[str, float]) -> Optional[float]:
        """Wait before retrying a request that never reached a server, or None.

        Such a request ran nowhere, so it gets its own time budget
        (``network_retry_budget``, 2s doubling to 30s gaps) instead of using
        ``max_retries`` (#6636). None means: handle it with the general policy.
        With auth profiles or a fallback model configured, switching is preferred.
        """
        if not self._network_retry_budget or self._failover_manager:
            return None
        from .error_classifier import _is_unreachable
        if not _is_unreachable(error) or self._has_next_model(error):
            return None
        now = time.monotonic()
        deadline = state.setdefault("deadline", now + self._network_retry_budget)
        if now >= deadline:
            return None
        state["n"] = state.get("n", 0) + 1
        return min(2.0 * 2 ** (state["n"] - 1), 30.0, deadline - now)

    def _retries_for_sdk(self, params):
        """Whether the retry loop makes the configured retries, and the SDK inside LiteLLM none on top."""
        return self._max_retries_explicit and "max_retries" in params

    def _note_spent_retries(self, error, attempt):
        """Mark an error that outlasted the retries, so that the fallbacks of a stream do not start new ones."""
        from .error_classifier import ErrorCategory, classify_error
        category = classify_error(error)
        if category is ErrorCategory.CONTEXT_LIMIT:
            return  # chat() can still shorten the prompt
        if attempt or (self._max_retries == 0 and category in (ErrorCategory.RATE_LIMIT, ErrorCategory.TRANSIENT)):
            error._praisonai_retries_spent = True

    def _retry_hooks(self):
        """``(notify, anotify, backoff)`` of the owning Agent, when a retry policy was set explicitly."""
        sink = _retry_hook_sink.get()
        return sink[1:] if sink is not None and sink[0] is self and self._max_retries_explicit else None

    def _additional_request_limiter(self):
        binding = _agent_request_limiter.get()
        if binding is not None and binding[0] is self and binding[1] is not self._rate_limiter:
            return binding[1]
        return None

    def _bound_cancel_token(self):
        """The cancel token of the agent turn this LLM is serving, if it has one."""
        binding = _agent_request_limiter.get()
        return binding[2] if binding is not None and binding[0] is self else None

    def _check_bound_request_cancelled(self):
        cancel_token = self._bound_cancel_token()
        if cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)():
            raise _AgentRequestCancelled(getattr(cancel_token, "reason", None) or "user")

    def _in_turn(self, func, *args, **kwargs):
        """Run a blocking step, but stop waiting for it when the turn must stop."""
        if self._bound_cancel_token() is None:
            return func(*args, **kwargs)
        from ..utils.turn_limit import call
        return call(self._check_bound_request_cancelled, func, *args, **kwargs)

    def _sleep_in_turn(self, seconds):
        """Sleep before a retry, but wake when the turn must stop."""
        if self._bound_cancel_token() is None:
            return time.sleep(seconds)
        from ..utils.turn_limit import sleep
        return sleep(self._check_bound_request_cancelled, seconds)

    async def _ain_turn(self, awaitable):
        """Async twin of :meth:`_in_turn`; a stopped step is cancelled."""
        if self._bound_cancel_token() is None:
            return await awaitable
        from ..utils.turn_limit import acall
        return await acall(self._check_bound_request_cancelled, awaitable)

    @staticmethod
    def _take_retries(params):
        """Turn the SDK's quick retries off in ``params``; return how many to make here instead."""
        if "messages" not in params:
            return 0
        configured, params["max_retries"] = params.get("max_retries"), 0
        return 2 if configured is None else configured

    def _count_late_reply(self, reply):
        self._track_token_usage(reply, self._response_model_for_tracking(reply))

    def _send_in_turn(self, func, *args, **params):
        """Send one provider request that ends with the turn, reads of a stream included."""
        token = self._bound_cancel_token()
        if token is None:
            return _answered(func(*args, **params), params)
        from ..utils.turn_limit import LimitedStream, request_timeout, time_left
        # An abandoned worker must not outlive the turn, nor let the SDK retry after it:
        # its quick retries are made here instead. litellm.responses() has none.
        left = time_left(token)
        if left is not None:
            params["timeout"] = request_timeout(params.get("timeout"), left)
        retries = self._take_retries(params)
        for attempt in range(retries + 1):
            try:
                result = _answered(self._in_turn(func, *args, **params), params)
                break
            except Exception as error:
                delay = _sdk_retry_delay(error, attempt) if attempt < retries else None
                if delay is None:
                    raise
            self._sleep_in_turn(delay)
        return LimitedStream(self._check_bound_request_cancelled, result) if params.get("stream") else result

    async def _asend_in_turn(self, func, *args, **params):
        """Async twin of :meth:`_send_in_turn`; cancelling closes the connection."""
        token = self._bound_cancel_token()
        if token is None:
            return _answered(await func(*args, **params), params)
        from ..utils.turn_limit import aopen

        async def send():
            return _answered(await func(*args, **params), params)

        late = self._count_late_reply if getattr(token, "counts_cut_request", False) is True else None
        # A request that may outlive the turn is not sent again by the SDK then, but here.
        retries = self._take_retries(params) if late else 0
        for attempt in range(retries + 1):
            try:
                return await aopen(self._check_bound_request_cancelled, send(), params.get("stream"), late)
            except Exception as error:
                delay = _sdk_retry_delay(error, attempt) if attempt < retries else None
                if delay is None:
                    raise
            await self._ain_turn(asyncio.sleep(delay))

    def _acquire_responses_request_limits(self):
        for limiter in (self._additional_request_limiter(), self._rate_limiter):
            if limiter is not None:
                self._in_turn(limiter.acquire)
                self._check_bound_request_cancelled()

    async def _acquire_responses_request_limits_async(self):
        for limiter in (self._additional_request_limiter(), self._rate_limiter):
            if limiter is not None:
                await self._ain_turn(limiter.acquire_async())
                self._check_bound_request_cancelled()

    def _call_with_retry(self, func, *args, _state=None, **kwargs):
        """Call a function with automatic retry on rate limit errors and failover support.

        Args:
            func: The function to call (e.g., litellm.completion)
            *args: Positional arguments for the function
            _state: Dict whose ``profile`` names the auth profile to start with, and
                is updated to the one of each attempt
            **kwargs: Keyword arguments for the function

        Returns:
            The result of the function call

        Raises:
            The original exception if max retries exceeded
        """
        last_error = None
        # Track the failover profile per call (never self._current_profile) so
        # concurrent calls on one shared LLM cannot corrupt each other's
        # failover bookkeeping (issue #3613 gap 2). When rotate_on_success is
        # configured, pick the next profile in the tier so a shared instance
        # actually rotates instead of pinning its construction-time profile.
        _state = {} if _state is None else _state
        active_profile, kwargs = self._select_active_profile(kwargs, _state.get("profile"))
        single = _single_try.get() is self
        if single or self._retries_for_sdk(kwargs):
            kwargs["max_retries"] = 0

        network_state: Dict[str, float] = {}
        attempt = self._max_retries if single else 0
        agent_limiter = self._additional_request_limiter()
        while attempt <= self._max_retries:
            if agent_limiter is not None:
                self._in_turn(agent_limiter.acquire)
                self._check_bound_request_cancelled()
            try:
                # Apply rate limiter before the call if configured
                if self._rate_limiter is not None:
                    self._in_turn(self._rate_limiter.acquire)
                    self._check_bound_request_cancelled()

                _state["profile"] = active_profile
                result = self._send_in_turn(func, *args, **kwargs)
                
                # Mark success if failover is configured
                if self._failover_manager and active_profile:
                    self._failover_manager.mark_success(active_profile)
                
                # Reset idle timeout circuit breaker on success
                self._idle_timeout_breaker.reset()
                    
                return result

            except (_AgentRequestCancelled, _ResponsesEndpointMissing):
                raise
            except Exception as e:
                last_error = e
                e._praisonai_request_failed = "stream" if kwargs.get("stream") else "plain"  # for stream_request_is_final()

                # Never reached a server: own time budget, not max_retries (#6636).
                network_delay = self._unreachable_retry_delay(e, network_state)
                if network_delay is not None:
                    logger.warning(
                        f"network unreachable ({str(e)[:120]}), retrying in {network_delay:.1f}s..."
                    )
                    # max_attempts=None: this path is time-budgeted, not counted.
                    try:
                        from ..main import execute_sync_callback
                        execute_sync_callback('retry',
                            attempt=int(network_state["n"]),
                            max_attempts=None,
                            error=str(e)[:200],
                            retry_in_seconds=network_delay
                        )
                    except ImportError:
                        pass
                    self._sleep_in_turn(network_delay)
                    continue

                # Blocking credential refresh runs inline in the sync path.
                refreshed_creds = None
                if self._should_attempt_auth_refresh(e, attempt):
                    refreshed_creds = self._try_refresh_subscription_creds()

                should_raise, category, retry_delay, error_str, kwargs, active_profile = (
                    self._handle_retry_exception(
                        e, attempt, kwargs,
                        refreshed_creds=refreshed_creds,
                        active_profile=active_profile,
                    )
                )

                if should_raise:
                    self._note_spent_retries(e, attempt)
                    raise

                if attempt < self._max_retries:
                    logger.warning(
                        f"{category} error hit (attempt {attempt + 1}/{self._max_retries + 1}), "
                        f"waiting {retry_delay:.1f}s before retry..."
                    )

                    # P5: Emit retry callback for CLI visibility
                    try:
                        from ..main import execute_sync_callback
                        execute_sync_callback('retry',
                            attempt=attempt + 1,
                            max_attempts=self._max_retries + 1,
                            error=error_str[:200],
                            retry_in_seconds=retry_delay
                        )
                    except ImportError:
                        pass

                    hooks = self._retry_hooks()
                    if hooks is not None:
                        hooks[0](e, attempt, retry_delay, self._max_retries)
                    if self._rate_limiter is not None:
                        self._in_turn(self._rate_limiter.wait_for_retry, retry_delay)
                    else:
                        self._sleep_in_turn(retry_delay)
                    attempt += 1
                else:
                    logger.error(f"Rate limit exceeded after {self._max_retries + 1} attempts")
                    raise

        raise last_error

    async def _call_with_retry_async(self, func, *args, _state=None, **kwargs):
        """Async version of _call_with_retry with failover support.

        Args:
            func: The async function to call
            *args: Positional arguments for the function
            _state: Dict whose ``profile`` names the auth profile to start with, and
                is updated to the one of each attempt
            **kwargs: Keyword arguments for the function

        Returns:
            The result of the function call

        Raises:
            The original exception if max retries exceeded
        """
        last_error = None
        # Track the failover profile per call (never self._current_profile) so
        # concurrent coroutines on one shared LLM cannot corrupt each other's
        # failover bookkeeping (issue #3613 gap 2). When rotate_on_success is
        # configured, pick the next profile in the tier so a shared instance
        # actually rotates instead of pinning its construction-time profile.
        _state = {} if _state is None else _state
        active_profile, kwargs = self._select_active_profile(kwargs, _state.get("profile"))
        if self._retries_for_sdk(kwargs):
            kwargs["max_retries"] = 0

        network_state: Dict[str, float] = {}
        attempt = 0
        agent_limiter = self._additional_request_limiter()
        while attempt <= self._max_retries:
            if agent_limiter is not None:
                await self._ain_turn(agent_limiter.acquire_async())
                self._check_bound_request_cancelled()
            try:
                # Apply rate limiter before the call if configured
                if self._rate_limiter is not None:
                    await self._ain_turn(self._rate_limiter.acquire_async())
                    self._check_bound_request_cancelled()

                _state["profile"] = active_profile
                result = await self._asend_in_turn(func, *args, **kwargs)
                
                # Mark success if failover is configured
                if self._failover_manager and active_profile:
                    self._failover_manager.mark_success(active_profile)
                
                # Reset idle timeout circuit breaker on success
                self._idle_timeout_breaker.reset()
                    
                return result

            except (_AgentRequestCancelled, _ResponsesEndpointMissing):
                raise
            except Exception as e:
                last_error = e

                # Never reached a server: own time budget, not max_retries (#6636).
                network_delay = self._unreachable_retry_delay(e, network_state)
                if network_delay is not None:
                    logger.warning(
                        f"network unreachable ({str(e)[:120]}), retrying in {network_delay:.1f}s..."
                    )
                    # max_attempts=None: this path is time-budgeted, not counted.
                    try:
                        from ..main import execute_callback
                        await execute_callback('retry',
                            attempt=int(network_state["n"]),
                            max_attempts=None,
                            error=str(e)[:200],
                            retry_in_seconds=network_delay
                        )
                    except ImportError:
                        pass
                    await self._ain_turn(asyncio.sleep(network_delay))
                    continue

                # Offload the blocking credential refresh to a thread so it
                # never blocks the event loop in the async path.
                refreshed_creds = None
                if self._should_attempt_auth_refresh(e, attempt):
                    refreshed_creds = await asyncio.to_thread(
                        self._try_refresh_subscription_creds
                    )

                should_raise, category, retry_delay, error_str, kwargs, active_profile = (
                    self._handle_retry_exception(
                        e, attempt, kwargs,
                        refreshed_creds=refreshed_creds,
                        active_profile=active_profile,
                    )
                )

                if should_raise:
                    raise

                if attempt < self._max_retries:
                    logger.warning(
                        f"{category} error hit (attempt {attempt + 1}/{self._max_retries + 1}), "
                        f"waiting {retry_delay:.1f}s before retry..."
                    )

                    # P5: Emit retry callback for CLI visibility.
                    # Use the async dispatcher so a sync callback runs in a
                    # thread executor (never blocking the event loop) and any
                    # async-registered 'retry' callback is also awaited.
                    try:
                        from ..main import execute_callback
                        await execute_callback('retry',
                            attempt=attempt + 1,
                            max_attempts=self._max_retries + 1,
                            error=error_str[:200],
                            retry_in_seconds=retry_delay
                        )
                    except ImportError:
                        pass

                    hooks = self._retry_hooks()
                    if hooks is not None:
                        await hooks[1](e, attempt, retry_delay, self._max_retries)
                    if self._rate_limiter is not None:
                        await self._ain_turn(self._rate_limiter.wait_for_retry_async(retry_delay))
                    else:
                        await self._ain_turn(asyncio.sleep(retry_delay))
                    attempt += 1
                else:
                    logger.error(f"Rate limit exceeded after {self._max_retries + 1} attempts")
                    raise

        raise last_error

    def _shrink_on_context_overflow(self, error, completion_params, step) -> bool:
        """Shrink the request after a provider context-overflow rejection.

        Reactive recovery for when proactive compaction was disabled or its
        estimate was wrong: halves the estimated prompt size per step (dropping
        old turns, then trimming oversized tool results) and updates
        ``completion_params["messages"]`` in place so the rest of the turn
        keeps the smaller context. Returns True when a retry is worthwhile;
        False leaves the caller to raise the original error, as before.
        """
        if step >= _CONTEXT_OVERFLOW_SHRINK_STEPS:
            return False
        messages = completion_params.get("messages")
        if not isinstance(messages, list) or self.classify_error_kind(error) != "context_overflow":
            return False
        try:
            from ..compaction import ContextCompactor
            compactor = ContextCompactor()
            before = compactor.count_total_tokens(messages)
            shrunk = compactor.shrink_to_fit(messages, before // 2)
            after = compactor.count_total_tokens(shrunk)
        except Exception as shrink_error:
            logger.debug(f"Context overflow recovery skipped: {shrink_error}")
            return False
        if after >= before:
            return False
        logger.warning(
            f"Context window exceeded for {self.model}; shrank prompt "
            f"{before}→{after} tokens and retrying "
            f"({step + 1}/{_CONTEXT_OVERFLOW_SHRINK_STEPS})"
        )
        messages[:] = shrunk
        return True

    def _tool_limit_params(self, messages, temperature, tools, kwargs, responses):
        prompt = {"role": "user", "content":
                  "The tool call limit has been reached. Give your final answer using the tool results above."}
        extra = {k: v for k, v in kwargs.items() if k not in ("reasoning_steps", "tool_choice", "tools")}
        if responses:
            return self._build_responses_params(
                messages + [prompt], tools=tools, temperature=temperature, tool_choice="none", **extra)
        # Retain function schemas for the transcript. LiteLLM's Ollama
        # transport ignores tool_choice, so withhold schemas there.
        tools = [tool for tool in tools or [] if tool.get("type") == "function"]
        params = self._build_completion_params(
            messages=messages + [prompt], temperature=temperature, stream=False, **extra)
        # The completion builder can inject provider-hosted tools.
        for key in ("tools", "tool_choice", "mcp_servers", "web_search_options"):
            params.pop(key, None)
        if tools and not self._is_ollama_provider():
            params.update(tools=tools, tool_choice="none")
        return params

    def _tool_limit_result(self, results, limit, response=None, responses=False):
        if response is not None:
            if responses:
                answer = self._extract_from_responses_output(response)[0]
            else:
                answer = response["choices"][0]["message"].get("content")
            if isinstance(answer, str) and answer.strip():
                return answer, response
        notice = (f"Tool call limit reached ({limit} calls). Task may be too complex "
                  "or there may be a broken tool causing repeated calls.")
        if results:
            notice += "\n\nTool results gathered so far:\n" + "\n---\n".join(map(str, results))[-8000:]
        return notice, None

    def _answer_after_tool_limit(self, messages, limit, results, temperature, tools, kwargs, *, responses=False, agent_name=None):
        if results:
            try:
                params = self._tool_limit_params(messages, temperature, tools, kwargs, responses)
                self._notify_llm_start(agent_name)
                response = (self._call_responses_api if responses else self._completion_with_retry)(**params)
                if responses:  # the only one of the four calls that does not record its own usage
                    self._track_token_usage(response, self.model)
                return self._tool_limit_result(results, limit, response, responses)
            except (BudgetExceededError, _AgentRequestCancelled):
                raise
            except Exception as error:
                logger.warning("Final answer after the tool call limit failed: %s", error)
        return self._tool_limit_result(results, limit)

    async def _aanswer_after_tool_limit(self, messages, limit, results, temperature, tools, kwargs, *, responses=False, agent_name=None):
        if results:
            try:
                params = self._tool_limit_params(messages, temperature, tools, kwargs, responses)
                self._notify_llm_start(agent_name)
                complete = self._call_responses_api_async if responses else self._acompletion_with_retry
                return self._tool_limit_result(results, limit, await complete(**params), responses)
            except (BudgetExceededError, _AgentRequestCancelled):
                raise
            except Exception as error:
                logger.warning("Final answer after the tool call limit failed: %s", error)
        return self._tool_limit_result(results, limit)

    def _notify_llm_start(self, agent_name):
        """Fire the ``llm_start`` display callback. A retried or replayed request counts once."""
        _get_display_functions()['execute_sync_callback']('llm_start', model=self.model, agent_name=agent_name)

    @staticmethod
    def _emit_tool_limit_answer(answer, emit_events, stream_callback):
        if emit_events and stream_callback is not None:
            from ..streaming.events import StreamEvent, StreamEventType
            stream_callback(StreamEvent(
                type=StreamEventType.DELTA_TEXT, timestamp=time.perf_counter(), content=answer,
            ))

    @around_completion
    def _completion_with_retry(self, **completion_params):
        """Execute litellm.completion with automatic retry on rate limit errors.
        
        This is a convenience wrapper that combines _call_with_retry with litellm.completion.
        Use this for non-streaming completion calls that should have retry support.
        
        Args:
            **completion_params: Parameters to pass to litellm.completion
            
        Returns:
            The completion response from litellm

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        # Last gate before the network. A ScriptedModel overrides this method
        # entirely, so scripted turns never reach (or trip) the guard.
        check_model_request(self.model, "litellm.completion")
        import litellm
        complete = partial(self._completion_with_stream_usage, litellm.completion)
        _replay = _replay_llm_begin(self, completion_params)
        try:
            for step in range(_CONTEXT_OVERFLOW_SHRINK_STEPS + 1):
                try:
                    response = self._call_with_retry(complete, **completion_params)
                    break
                except Exception as e:
                    from .error_classifier import _unverified_stream_fallback_params
                    fb = _unverified_stream_fallback_params(e, logger, completion_params.get("model", self.model), self, completion_params) if completion_params.get("stream") else None
                    if fb is not None:
                        from .openai_client import _completion_to_stream_chunk
                        response = iter([_completion_to_stream_chunk(self._call_with_retry(complete, **fb))])
                        break
                    if not self._shrink_on_context_overflow(e, completion_params, step):
                        raise
        except BaseException as exc:
            _replay_llm_end(_replay, exc)
            raise
        if not completion_params.get("stream"):
            self._track_token_usage(response, self._response_model_for_tracking(response))
            if _replay is not None:
                _replay_observe(_replay, response, chunk=False)
                _replay_llm_end(_replay)
        else:
            response = self._track_stream_usage(response)
            if _replay is not None:
                response = _ReplayStream(response, _replay)
        return response

    def _completion_with_stream_usage(self, complete, /, **params):
        """Request usage for the model selected for this attempt, after failover.

        The engine's marks leave the messages here, not in ``_build_completion_params``:
        the overflow recovery shrinks the caller's own list, and marks what it cut.
        """
        if (params.get("stream") and "stream_options" not in params
                and self._stream_usage_supported(params.get("model", self.model), params.get("custom_llm_provider"))):
            params["stream_options"] = {"include_usage": True}
        # With tools, DeepSeek refuses an earlier answer without its reasoning. Other providers refuse
        # the field. A space stands for reasoning that was not kept, as LiteLLM does it.
        if params.get("tools") and _needs_reasoning(params.get("model", self.model)):
            params["messages"] = [
                {**m, "reasoning_content": m.get("_reasoning_content") or m.get("reasoning_content") or " "}
                if isinstance(m, dict) and m.get("role") == "assistant" else m
                for m in params.get("messages") or ()]
        return complete(**_drop_private_keys(params))

    def _stream_usage_supported(self, model: str, provider: Optional[str]) -> bool:
        """Whether LiteLLM sends ``stream_options`` for this model and provider."""
        key = (model, provider)
        supported = self._stream_usage_by_model.get(key)
        if supported is None:
            try:
                import litellm
                options = {"custom_llm_provider": provider} if provider else {}
                supported = "stream_options" in (litellm.get_supported_openai_params(model=model, **options) or [])
            except Exception:  # noqa: BLE001 - unknown model: do not send it
                supported = False
            self._stream_usage_by_model[key] = supported
        return supported

    def _track_stream_usage(self, stream):
        """Yield the stream's chunks, then track the last usage seen (F-08)."""
        usage_chunk = None
        replied = False
        try:
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage_chunk = chunk
                replied = replied or _has_reply(chunk)
                yield chunk
            _check_was_stream(stream, replied)
        except BaseException:
            # A read failure or GeneratorExit leaves the provider unconsumed.
            self._close_sync_stream(stream)
            raise
        if usage_chunk is not None:
            self._track_token_usage(usage_chunk, self._response_model_for_tracking(usage_chunk))

    @around_completion
    async def _acompletion_with_retry(self, **completion_params):
        """Execute litellm.acompletion with automatic retry on rate limit errors.
        
        This is a convenience wrapper that combines _call_with_retry_async with litellm.acompletion.
        Use this for non-streaming async completion calls that should have retry support.
        
        Args:
            **completion_params: Parameters to pass to litellm.acompletion
            
        Returns:
            The completion response from litellm

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(self.model, "litellm.acompletion")
        import litellm
        complete = partial(self._completion_with_stream_usage, litellm.acompletion)
        _replay = _replay_llm_begin(self, completion_params)
        try:
            for step in range(_CONTEXT_OVERFLOW_SHRINK_STEPS + 1):
                try:
                    response = await self._call_with_retry_async(
                        complete,
                        **completion_params,
                    )
                    break
                except Exception as e:
                    from .error_classifier import _unverified_stream_fallback_params
                    fb = _unverified_stream_fallback_params(e, logger, completion_params.get("model", self.model), self, completion_params) if completion_params.get("stream") else None
                    if fb is not None:
                        from .openai_client import _async_single_chunk
                        response = _async_single_chunk(await self._call_with_retry_async(complete, **fb))
                        break
                    if not self._shrink_on_context_overflow(e, completion_params, step):
                        raise
        except BaseException as exc:
            _replay_llm_end(_replay, exc)
            raise
        if not completion_params.get("stream"):
            self._track_token_usage(response, self._response_model_for_tracking(response))
            if _replay is not None:
                _replay_observe(_replay, response, chunk=False)
                _replay_llm_end(_replay)
        else:
            response = _AsyncUsageStream(response, self)
            if _replay is not None:
                response = _ReplayStream(response, _replay)
        return response

    def _supports_web_search(self) -> bool:
        """
        Check if the current model supports native web search via LiteLLM.

        Native web search allows the model to search the web in real-time
        without requiring external tools like DuckDuckGo.

        Returns:
            bool: True if the model supports native web search, False otherwise
        """
        from .model_capabilities import supports_web_search
        return supports_web_search(self.model)

    def _supports_web_fetch(self) -> bool:
        """
        Check if the current model supports web fetch via LiteLLM.
        
        Web fetch allows the model to retrieve full content from specific URLs
        (web pages and PDF documents). Currently only supported by Anthropic Claude models.
        
        Returns:
            bool: True if the model supports web fetch, False otherwise
        """
        from .model_capabilities import supports_web_fetch
        return supports_web_fetch(self.model)

    def _supports_prompt_caching(self) -> bool:
        """
        Check if the current model supports prompt caching.
        
        Uses provider adapter to eliminate scattered provider logic.
        
        Returns:
            bool: True if the model supports prompt caching, False otherwise
        """
        if hasattr(self, '_provider_adapter') and self._provider_adapter:
            adapter_support = self._provider_adapter.supports_prompt_caching()
            if adapter_support:
                return True
            # If adapter says False and is not the default, trust the adapter
            if self._provider_adapter.__class__.__name__ != 'DefaultAdapter':
                return False
        
        # Fallback to model capabilities for DefaultAdapter or uninitialized
        from .model_capabilities import supports_prompt_caching
        return supports_prompt_caching(self.model)

    def _get_claude_memory_tool(self):
        """
        Get or initialize the Claude Memory Tool instance.
        
        Returns:
            ClaudeMemoryTool instance if claude_memory is enabled, None otherwise
        """
        if not self.claude_memory:
            return None
        
        if self._claude_memory_tool is None:
            if isinstance(self.claude_memory, bool):
                # Only the default implementation needs this dependency.
                from ..tools.claude_memory_tool import ClaudeMemoryTool

                self._claude_memory_tool = ClaudeMemoryTool()
            else:
                # Use provided memory tool instance
                self._claude_memory_tool = self.claude_memory
        
        return self._claude_memory_tool

    def _supports_claude_memory(self) -> bool:
        """
        Check if the current model supports Claude Memory Tool.
        
        Claude Memory Tool is only supported by Anthropic Claude models.
        
        Returns:
            bool: True if the model supports Claude Memory Tool
        """
        if not self.claude_memory:
            return False
        
        return self._is_anthropic_model()

    def _is_memory_tool_call(self, function_name: str) -> bool:
        """
        Check if a tool call is for the Claude Memory Tool.
        
        Args:
            function_name: Name of the function being called
            
        Returns:
            bool: True if this is a memory tool call
        """
        return function_name == "memory" and self._supports_claude_memory()

    def _generate_ollama_tool_summary(self, tool_results: List[Any], response_text: str) -> Optional[str]:
        """
        Generate a summary from tool results for Ollama to prevent infinite loops.
        
        This prevents infinite loops where Ollama provides an empty response after a
        tool call, expecting the user to prompt for a summary.

        Args:
            tool_results: The list of results from tool execution.
            response_text: The text response from the LLM.

        Returns:
            A summary string if conditions are met, otherwise None.
        """
        # Constant for minimal response length check
        OLLAMA_MIN_RESPONSE_LENGTH = 10
        
        # Only generate summary for Ollama with tool results
        if not (self._is_ollama_provider() and tool_results):
            return None

        # For Ollama, always generate summary when we have tool results
        # This prevents infinite loops caused by empty/minimal responses
            
        from .adapters import tool_result_error

        # Filter out error results and collect error messages
        valid_results = []
        error_messages = []
        for result in tool_results:
            error = tool_result_error(result)
            if error is not None:
                error_messages.append(error)
            else:
                valid_results.append(result)
        
        # If no valid results but we have errors, return a friendly error message
        if not valid_results and error_messages:
            return "I'm sorry, but I wasn't able to complete the search. The service encountered some issues. Please try again later or try a different search query."
        
        # If no valid results at all, return None to let the loop continue
        if not valid_results:
            return None
        
        # Generate a natural summary based on the tool results
        if len(valid_results) == 1:
            # Single tool result - create natural response
            result = valid_results[0]
            # For simple numeric results, create a more natural response
            if isinstance(result, (int, float)):
                return f"The result is {result}."
            # For search results (list of dicts with title/url/snippet), format nicely
            elif isinstance(result, list) and len(result) > 0 and isinstance(result[0], dict):
                first_item = result[0]
                # Check if this looks like search results
                if 'title' in first_item or 'url' in first_item or 'snippet' in first_item:
                    return self._format_search_results_summary(result)
            return str(result)
        else:
            # Multiple tool results - create coherent summary
            summary_parts = []
            
            for result in valid_results:
                result_str = str(result)
                # Clean up the result string
                result_str = result_str.strip()
                
                # If result is just a number, keep it simple
                if isinstance(result, (int, float)):
                    # Don't add extra context, let the LLM's response provide that
                    pass
                # Ensure string results end with proper punctuation
                elif result_str and not result_str[-1] in '.!?':
                    result_str += '.'
                    
                summary_parts.append(result_str)
            
            # Join the parts naturally
            return " ".join(summary_parts)
    
    def _format_search_results_summary(self, results: List[Dict]) -> str:
        """Format search results into a natural language summary."""
        if not results:
            return "No search results found."
        
        lines = ["Here's what I found:\n"]
        for i, item in enumerate(results[:5], 1):  # Limit to 5 results
            title = item.get('title', 'Untitled')
            url = item.get('url', '')
            snippet = item.get('snippet', item.get('content', ''))
            
            lines.append(f"**{i}. {title}**")
            if snippet:
                # Truncate long snippets
                if len(snippet) > 200:
                    snippet = snippet[:200] + "..."
                lines.append(f"   {snippet}")
            if url:
                lines.append(f"   Link: {url}")
            lines.append("")  # Empty line between results
        
        return "\n".join(lines).strip()

    def _format_ollama_tool_result_message(self, function_name: str, tool_result: Any) -> Dict[str, Any]:
        """
        Format tool result message for Ollama provider.

        Delegates to the protocol-driven ``OllamaAdapter.format_tool_result_message``
        so this provider-specific formatting lives in the adapter layer (single
        source of truth). Reuses the already-constructed ``_provider_adapter`` when
        it is the Ollama adapter, otherwise instantiates one (these call sites are
        guarded by ``_is_ollama_provider()``, so Ollama formatting is always used).
        """
        from .adapters import OllamaAdapter
        adapter = getattr(self, '_provider_adapter', None)
        if not isinstance(adapter, OllamaAdapter):
            adapter = OllamaAdapter()
        return adapter.format_tool_result_message(function_name, tool_result)

    def _ollama_correlation_id(self) -> str:
        """Return the active trace/session id for Ollama chaining diagnostics."""
        try:
            from ..trace.context_events import get_context_emitter

            session_id = getattr(get_context_emitter(), "_session_id", None)
            if session_id:
                return str(session_id)
        except Exception:
            logger.debug("Could not read the trace session id for Ollama correlation", exc_info=True)
        # A stable per-LLM fallback still lets interleaved debug logs be grouped.
        return f"llm:{id(self):x}"

    def _resolve_ollama_chained_args(
        self,
        arguments: Dict[str, Any],
        tool_result_mapping: Dict[str, Any],
        function_name: Optional[str] = None,
        tools: Optional[List] = None,
    ) -> Dict[str, Any]:
        """Delegate Ollama function-name substitution to the provider adapter.

        When ``function_name``/``tools`` are supplied, a parameter the target
        tool declares as string-accepting is left untouched even if its literal
        value happens to match an earlier tool's name (e.g. ``city="get_weather"``).
        Otherwise a legitimate string argument would be silently overwritten with
        an unrelated prior result. The substitution only ever targets values the
        model meant as result references, never declared string inputs.
        """
        adapter = getattr(self, "_provider_adapter", None)
        if adapter is not None:
            try:
                resolved = adapter.resolve_chained_arguments(
                    arguments,
                    tool_result_mapping,
                    correlation_id=self._ollama_correlation_id(),
                )
            except (AttributeError, TypeError):
                # Keep compatibility with lightweight test/custom adapters.
                resolver = getattr(adapter, "resolve_chained_arguments", None)
                if resolver is not None:
                    resolved = resolver(arguments, tool_result_mapping)
                else:
                    resolved = None
            if resolved is not None:
                return self._preserve_declared_string_args(
                    arguments, resolved, tool_result_mapping, function_name, tools
                )
        from .adapters import resolve_ollama_chained_arguments

        resolved = resolve_ollama_chained_arguments(
            arguments,
            tool_result_mapping,
            correlation_id=self._ollama_correlation_id(),
        )
        return self._preserve_declared_string_args(
            arguments, resolved, tool_result_mapping, function_name, tools
        )

    def _preserve_declared_string_args(
        self,
        original: Dict[str, Any],
        resolved: Dict[str, Any],
        tool_result_mapping: Dict[str, Any],
        function_name: Optional[str],
        tools: Optional[List],
    ) -> Dict[str, Any]:
        """Undo result-reference substitution for declared string parameters.

        Only acts when schema info is available and a value was actually changed
        by the resolver. A no-op for callers that pass no tools (backward
        compatible with every existing call site).
        """
        if not function_name or not tools or resolved is original:
            return resolved
        for arg_name, orig_value in original.items():
            if not (isinstance(orig_value, str) and orig_value in tool_result_mapping):
                continue
            if resolved.get(arg_name) is orig_value:
                continue  # resolver left it alone already
            if self._param_accepts_string(function_name, arg_name, tools):
                resolved[arg_name] = orig_value
        return resolved

    def _record_ollama_tool_result(
        self,
        tool_result_mapping: Dict[str, Any],
        function_name: str,
        tool_result: Any,
    ) -> None:
        """Delegate exact Ollama result recording to the provider adapter."""
        adapter = getattr(self, "_provider_adapter", None)
        if adapter is not None:
            try:
                adapter.record_tool_result(
                    tool_result_mapping, function_name, tool_result
                )
                return
            except AttributeError:
                # Lightweight custom adapters may not implement this optional
                # hook; retain the module-level fallback below.
                pass
        from .adapters import record_ollama_tool_result

        record_ollama_tool_result(tool_result_mapping, function_name, tool_result)

    def _try_append_multimodal_tool_result(
        self,
        messages: List[Dict[str, Any]],
        tool_result: Any,
        tool_call_id: str,
        function_name: Optional[str] = None,
        deferred_followups: Optional[List[Dict[str, Any]]] = None,
    ) -> bool:
        """Append a multimodal tool result if the result carries media.

        The ``tool`` reply is appended in-place so all tool replies for the
        assistant turn stay consecutive (provider contract). The media-bearing
        ``user`` follow-up message is collected into ``deferred_followups`` for
        the caller to flush *after* the whole tool_calls batch is processed; if
        no collector is supplied it is appended directly (single-call paths).

        Returns True if the result was multimodal (caller should skip its
        default text-only tool message), False otherwise (no regression).
        """
        from ..agent.tool_execution import try_append_multimodal_tool_result
        return try_append_multimodal_tool_result(
            messages, tool_result, tool_call_id, function_name, deferred_followups, model=self.model
        )

    def _get_tool_names_for_prompt(self, formatted_tools: Optional[List]) -> str:
        """Extract tool names from formatted tools for prompts."""
        if not formatted_tools:
            return "None"
        names = []
        for tool in formatted_tools:
            if isinstance(tool, dict) and 'function' in tool:
                names.append(tool['function'].get('name', 'unknown'))
        return ', '.join(names) if names else "None"

    def _get_tool_schemas_for_prompt(self, formatted_tools: Optional[List]) -> str:
        """Generate compact tool schemas for repair prompts."""
        if not formatted_tools:
            return "None"
        schemas = []
        for tool in formatted_tools:
            if isinstance(tool, dict) and 'function' in tool:
                func = tool['function']
                name = func.get('name', 'unknown')
                params = func.get('parameters', {})
                required = params.get('required', [])
                props = params.get('properties', {})
                param_strs = []
                for pname, pinfo in props.items():
                    ptype = pinfo.get('type', 'any')
                    req = '*' if pname in required else ''
                    param_strs.append(f"{pname}{req}: {ptype}")
                schemas.append(f"- {name}({', '.join(param_strs)})")
        return '\n'.join(schemas) if schemas else "None"

    def _should_force_tool_usage(self, response_text: str, tool_calls: Optional[List], formatted_tools: Optional[List], iteration_count: int) -> bool:
        """
        Determine if we should force tool usage based on settings and context.
        
        Returns True if:
        - force_tool_usage == 'always' and tools exist and no tool_calls
        - force_tool_usage == 'auto' and is Ollama and first iteration and tools exist and no tool_calls
        """
        if not formatted_tools:
            return False
        if tool_calls:
            return False

        force_tool_usage = getattr(self, 'force_tool_usage', 'never')
        if force_tool_usage == 'never':
            return False
        elif force_tool_usage == 'always':
            return True
        elif force_tool_usage == 'auto':
            # Auto mode: only for Ollama on first iteration when model ignores tools
            return self._is_ollama_provider() and iteration_count == 0
        return False

    def _force_tool_usage_message(self, response_text: str, tool_calls: Optional[List], formatted_tools: Optional[List], iteration_count: int) -> Optional[str]:
        """Return the force-tool-usage nudge, or None when no nudge is due.

        Shared by both the sync and async tool loops so a `force_tool_usage`
        setting an agent accepted is honoured identically whether it calls or
        awaits. Returns the user-message content string (containing the tool
        names) when the model ignored the tools, else None. Whatever the
        setting, a first Ollama reply with neither text nor a tool call gets
        OLLAMA_TOOL_USAGE_PROMPT; a call without text is a normal reply.
        """
        if self._should_force_tool_usage(response_text, tool_calls, formatted_tools, iteration_count):
            tool_names = self._get_tool_names_for_prompt(formatted_tools)
            return self.FORCE_TOOL_USAGE_PROMPT.format(tool_names=tool_names)
        if (formatted_tools and not tool_calls and iteration_count == 0
                and not (response_text or "").strip() and self._is_ollama_provider()):
            return self.OLLAMA_TOOL_USAGE_PROMPT
        return None

    def _tool_repair_message(self, tool_calls: Optional[List], formatted_tools: Optional[List]) -> Optional[str]:
        """Return a repair nudge for malformed tool calls, or None.

        Charges the `max_tool_repairs` budget once per repair attempt (via
        `_current_repair_count`). Returns None when the budget is spent or the
        tool calls validate cleanly. Shared by the sync and async loops.
        """
        max_tool_repairs = getattr(self, 'max_tool_repairs', 0)
        if not tool_calls or max_tool_repairs <= 0:
            return None
        repair_attempt_count = getattr(self, '_current_repair_count', 0)
        if repair_attempt_count >= max_tool_repairs:
            return None
        validation_errors = []
        for tc in tool_calls:
            error = self._validate_tool_call(tc, formatted_tools)
            if error:
                validation_errors.append(error)
        if not validation_errors:
            return None
        error_msg = "; ".join(validation_errors)
        tool_schemas = self._get_tool_schemas_for_prompt(formatted_tools)
        self._current_repair_count = repair_attempt_count + 1
        return self.TOOL_CALL_REPAIR_PROMPT.format(error=error_msg, tool_schemas=tool_schemas)

    @staticmethod
    def _param_accepts_string(tool_name: str, param: str, formatted_tools: Optional[List]) -> bool:
        """True if the named parameter's declared schema accepts a string.

        Used to narrow `tool_result_mapping` substitution: a declared string
        parameter must keep the value the model sent, even when that value
        happens to match a prior tool's name. Recognises plain `type`,
        list-typed `type` unions, and `anyOf` unions. Never raises on a
        malformed schema - an unreadable schema simply returns False.
        """
        try:
            if not formatted_tools:
                return False
            for tool in formatted_tools:
                if not isinstance(tool, dict):
                    continue
                func = tool.get('function')
                if not isinstance(func, dict) or func.get('name') != tool_name:
                    continue
                props = func.get('parameters', {}).get('properties', {})
                schema = props.get(param)
                if not isinstance(schema, dict):
                    return False
                ptype = schema.get('type')
                if ptype == 'string':
                    return True
                if isinstance(ptype, list) and 'string' in ptype:
                    return True
                any_of = schema.get('anyOf')
                if isinstance(any_of, list):
                    for member in any_of:
                        if isinstance(member, dict) and member.get('type') == 'string':
                            return True
                return False
            return False
        except Exception:
            return False

    def _validate_tool_call(self, tool_call: Dict, formatted_tools: Optional[List]) -> Optional[str]:
        """
        Validate a tool call against available tools.
        
        Returns:
            Error message string if invalid, None if valid
        """
        if not formatted_tools:
            return None
        
        try:
            func_info = tool_call.get('function', {})
            tool_name = func_info.get('name', '')
            arguments_str = func_info.get('arguments', '{}')
            
            # Check if tool name exists
            available_names = [t['function']['name'] for t in formatted_tools if isinstance(t, dict) and 'function' in t]
            if tool_name not in available_names:
                return f"Unknown tool '{tool_name}'. Available: {', '.join(available_names)}"
            
            # Try to parse arguments
            try:
                arguments = parse_tool_arguments(arguments_str) if isinstance(arguments_str, str) else (arguments_str or {})
            except json.JSONDecodeError as e:
                return f"Invalid arguments JSON: {str(e)}"
            
            # Find the tool schema and validate required args
            for tool in formatted_tools:
                if isinstance(tool, dict) and tool.get('function', {}).get('name') == tool_name:
                    params = tool['function'].get('parameters', {})
                    required = params.get('required', [])
                    missing = [r for r in required if r not in arguments]
                    if missing:
                        return f"Missing required arguments for '{tool_name}': {', '.join(missing)}"
                    break
            
            return None  # Valid
        except Exception as e:
            return f"Validation error: {str(e)}"

    def _process_stream_delta(self, delta, response_text: str, tool_calls: List[Dict], formatted_tools: Optional[List] = None) -> tuple:
        """
        Process a streaming delta chunk to extract content and tool calls.
        
        Args:
            delta: The delta object from a streaming chunk
            response_text: The accumulated response text so far
            tool_calls: The accumulated tool calls list so far
            formatted_tools: Optional list of formatted tools for tool call support check
            
        Returns:
            tuple: (updated_response_text, updated_tool_calls)
        """
        # Process content
        if delta.content:
            response_text += delta.content
        
        reasoning = getattr(delta, "reasoning_content", None)
        if formatted_tools and reasoning and isinstance(reasoning, str):
            if not isinstance(tool_calls, _ReasonedCalls):
                # The routes of ``_process_tool_calls_from_stream`` belong to the list by its id.
                routes = getattr(self, "_stream_index_route", None) or {}
                old_id, tool_calls = id(tool_calls), _ReasonedCalls(tool_calls)
                routes[id(tool_calls)] = routes.pop(old_id, {})
            tool_calls.reasoning += reasoning

        # Capture tool calls from streaming chunks if provider supports it
        if formatted_tools and self._supports_streaming_tools() and hasattr(delta, 'tool_calls') and delta.tool_calls:
            self._process_tool_calls_from_stream(delta, tool_calls)
        
        return response_text, tool_calls

    def _parse_tool_call_arguments(self, tool_call: Dict, is_ollama: bool = False) -> tuple:
        """
        Safely parse tool call arguments with proper error handling
        
        Returns:
            tuple: (function_name, arguments, tool_call_id)
        """
        try:
            if is_ollama:
                # Special handling for Ollama provider which may have different structure
                if "function" in tool_call and isinstance(tool_call["function"], dict):
                    function_name = tool_call["function"]["name"]
                    arguments = parse_tool_arguments(tool_call["function"]["arguments"])
                else:
                    # Try alternative format that Ollama might return
                    function_name = tool_call.get("name", "unknown_function")
                    arguments_str = tool_call.get("arguments", "{}")
                    arguments = parse_tool_arguments(arguments_str) if arguments_str else {}
                tool_call_id = tool_call.get("id", f"tool_{id(tool_call)}")
            else:
                # Standard format for other providers with error handling
                function_name = tool_call["function"]["name"]
                arguments_str = tool_call["function"]["arguments"]
                arguments = parse_tool_arguments(arguments_str) if arguments_str else {}
                tool_call_id = tool_call["id"]
                
        except (KeyError, json.JSONDecodeError, TypeError) as e:
            logger.error(f"Error parsing tool call arguments: {e}")
            function_name = (
                tool_call.get("function", {}).get("name")
                if isinstance(tool_call.get("function"), dict)
                else None
            ) or tool_call.get("name", "unknown_function")
            # A parse failure is NOT "no arguments". Returning {} here would run
            # the tool with the wrong arguments and report success. Signal the
            # failure so callers surface a tool-error instead of dispatching.
            arguments = _TOOL_ARGUMENTS_PARSE_FAILED
            tool_call_id = tool_call.get("id", f"tool_{id(tool_call)}")
            
        return function_name, arguments, tool_call_id

    def _validate_and_filter_ollama_arguments(self, function_name: str, arguments: Dict[str, Any], available_tools: List) -> Dict[str, Any]:
        """
        Validate and filter tool call arguments for Ollama provider.
        
        Ollama sometimes generates tool calls with mixed parameters where arguments
        from different functions are combined. This method validates arguments against
        the actual function signature and removes invalid parameters.
        
        Args:
            function_name: Name of the function to call
            arguments: Arguments provided in the tool call
            available_tools: List of available tool functions
            
        Returns:
            Filtered arguments dictionary with only valid parameters
        """
        if not available_tools:
            logger.debug(f"[OLLAMA_FIX] No available tools provided for validation")
            return arguments
            
        # Find the target function
        target_function = None
        # The tool offered as function_name first: a renamed one keeps the ``__name__`` of its function.
        for tool in sorted(available_tools, key=lambda t: _offered_name(t) != function_name):
            if isinstance(tool, dict):  # definitions that a hook rewrote
                definition = tool.get("function") or {}
                accepted = (definition.get("parameters") or {}).get("properties")
                extras = (definition.get("parameters") or {}).get("additionalProperties", False)
                if definition.get("name") == function_name and accepted and extras is False:
                    return {name: value for name, value in arguments.items() if name in accepted}
                continue
            if function_name in (getattr(tool, 'name', None), getattr(tool, '__name__', None)):
                target = getattr(tool, '_signature_target', None)
                target_function = target() if target else tool
                break
                
        if not target_function:
            logger.debug(f"[OLLAMA_FIX] Function {function_name} not found in available tools")
            return arguments
            
        try:
            # Get function signature
            sig = inspect.signature(target_function)
            valid_params = set(sig.parameters.keys())
            takes_any = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
            bound = getattr(target_function, "_bound_arguments", ())  # kept, so that the tool refuses them
            
            # Filter arguments to only include valid parameters
            filtered_args = {}
            invalid_params = []
            
            for param_name, param_value in arguments.items():
                if param_name in valid_params:
                    # Cast parameter value to the expected type
                    param = sig.parameters[param_name]
                    if param.annotation != inspect.Parameter.empty:
                        try:
                            if param.annotation == int and isinstance(param_value, str):
                                filtered_args[param_name] = int(param_value)
                            elif param.annotation == float and isinstance(param_value, str):
                                filtered_args[param_name] = float(param_value)
                            elif param.annotation == bool and isinstance(param_value, str):
                                filtered_args[param_name] = param_value.lower() in ('true', '1', 'yes')
                            else:
                                filtered_args[param_name] = param_value
                        except (ValueError, TypeError):
                            filtered_args[param_name] = param_value
                    else:
                        filtered_args[param_name] = param_value
                elif takes_any or param_name in bound:
                    filtered_args[param_name] = param_value
                else:
                    invalid_params.append(param_name)
                    
            if invalid_params:
                logger.debug(f"[OLLAMA_FIX] Function {function_name} received invalid parameters: {invalid_params}")
                logger.debug(f"[OLLAMA_FIX] Valid parameters for {function_name}: {list(valid_params)}")
                logger.debug(f"[OLLAMA_FIX] Original arguments: {arguments}")
                logger.debug(f"[OLLAMA_FIX] Filtered arguments: {filtered_args}")
                
            return filtered_args

        except Exception as e:
            logger.debug(f"[OLLAMA_FIX] Error validating arguments for {function_name}: {e}")
            return arguments

    def _filter_ollama_dispatch_arguments(
        self, function_name: str, arguments: Dict[str, Any], available_tools: List
    ) -> Dict[str, Any]:
        """Re-validate arguments after same-turn result substitution.

        The streaming fallback resolves dependent arguments immediately before
        each sequential dispatch. Keep this wrapper separate so the source has
        one obvious pre-dispatch filter per streaming/fallback phase while the
        post-substitution pass still enforces the target signature.
        """
        return self._validate_and_filter_ollama_arguments(
            function_name, arguments, available_tools
        )

    def _handle_ollama_sequential_logic(self, iteration_count: int, accumulated_tool_results: List[Any], 
                                      response_text: str, messages: List[Dict]) -> tuple:
        """
        Handle Ollama sequential tool execution logic to prevent premature tool summary generation.
        
        This method implements the two-step process:
        1. After reaching threshold with tool results, add explicit final answer prompt
        2. Only generate tool summary if LLM still doesn't respond after explicit prompt
        
        Args:
            iteration_count: Current iteration count
            accumulated_tool_results: List of tool results from all iterations
            response_text: Current LLM response text
            messages: Message history list to potentially modify
            
        Returns:
            tuple: (should_break, final_response_text, iteration_count)
                - should_break: Whether to break the iteration loop
                - final_response_text: Text to use as final response (None if continuing)
                - iteration_count: Updated iteration count
        """
        # Use provider adapter to determine if tool summarization should occur
        # Adapter should always be initialized, but provide safe fallback
        if hasattr(self, '_provider_adapter') and self._provider_adapter:
            should_summarize = self._provider_adapter.should_summarize_tools(iteration_count)
        else:
            # Conservative fallback without provider detection
            should_summarize = iteration_count >= self.max_iter  # Use configurable max_iter
            
        if not should_summarize:
            return False, None, iteration_count
            
        # If we should summarize: if we have meaningful tool results, generate summary immediately
        # Don't wait for more iterations as some providers tend to repeat tool calls
        if accumulated_tool_results and should_summarize:
            # Generate summary from tool results
            tool_summary = self._generate_ollama_tool_summary(accumulated_tool_results, response_text)
            if tool_summary:
                return True, tool_summary, iteration_count
                
        return False, None, iteration_count

    def _failed_with_turn(self, result):
        """Whether a tool reports an error once its turn is over: it was left behind or never started."""
        if not (isinstance(result, dict) and result.get("error")):
            return False
        token = self._bound_cancel_token()
        return token is not None and getattr(token, "is_set", lambda: False)()

    def _track_tool_result(self, skipped_ids, tool_result):
        if (getattr(tool_result, "_cut_short", False)
                or getattr(tool_result, "error_kind", None) in ("cancelled", "capacity", "timeout")):
            skipped_ids.add(tool_result.tool_call_id)
        elif getattr(tool_result, "deferred", None) is not None:
            skipped_ids.add(tool_result.tool_call_id)
            self._register_deferred_if_any(tool_result)

    def _keep_tool_turns(self, error, turns, messages, skipped_ids):
        """Hand the tool rounds of a turn to the agent with the tool error that ends it."""
        finished = getattr(error, "_praisonai_finished_calls", None) or ()
        error._praisonai_finished_calls = None  # an outer agent has calls of its own
        if turns is None:
            return
        for result in finished:  # of the batch that the error cut
            self._track_tool_result(skipped_ids, result)
            if not self._try_append_multimodal_tool_result(
                    messages, result.result, result.tool_call_id, result.function_name, []):
                messages.append(self._create_tool_message(
                    result.function_name, result.result, result.tool_call_id, result.is_ollama))
        start = _answer_open_calls(error, messages, skipped_ids)
        if start is not None:
            _stage_tool_turns(turns, messages, start, skipped_ids)
        error._praisonai_tool_turns = turns

    def _register_deferred_if_any(self, tool_result: Any) -> None:
        """Register a deferred tool result so its eventual value is not lost.

        Closes the deferred loop (Issue #3716): when a tool returns
        ``defer(handle_id=...)`` the run loop already surfaces the note (carried
        in ``tool_result.result``); here we also register the handle on the
        global :class:`DeferredResolver` so a later ``resolve_deferred(handle_id,
        value)`` (fired on background completion) hands the result, with its call,
        to the history of the Agent.

        No-op for non-deferred results, preserving existing behaviour. A gateway
        that wants to deliver the result to an external channel can register its
        own resolver for the same handle first — this only registers when the
        handle is not already pending, so it never overrides that.
        """
        deferred = getattr(tool_result, "deferred", None)
        if deferred is None:
            return
        try:
            from ..tools.call_executor import get_deferred_resolver
            resolver = get_deferred_resolver()
            tool_call_id = tool_result.tool_call_id
            function_name = tool_result.function_name
            # As registered: the tool may still change the dictionary it was given.
            arguments = json.dumps(tool_result.arguments, default=str)
            history_append = getattr(self, "_agent_history_append", None)
            staged = _deferred_history_sink.get()
            if staged is not None and staged[0] is self:
                history_append = staged[1]

            def _reinject(handle_id: str, value: Any, session_id: Optional[str]) -> None:
                # Best-effort: this closure is invoked from a background worker
                # thread. When driven by an Agent, follow-up turns replay the
                # Agent's own locked, bounded history (passed as a parameter into
                # _build_messages) via the thread-safe callback wired here. For
                # standalone LLM usage no history is kept, so this is a no-op —
                # the LLM layer is stateless w.r.t. conversation history.
                message = {
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": deferred.late_message(function_name, value),
                }
                if history_append is not None:
                    # The stored turn leaves out a call that has no result yet: hand it over too.
                    history_append(message, deferred.note, {"role": "assistant", "content": "", "tool_calls": [{
                        "id": tool_call_id, "type": "function", "function": {
                            "name": function_name, "arguments": arguments}}]})

            # Atomic: only register when not already pending, so a gateway that
            # registered its own resolver for this handle first is never
            # overridden and concurrent turns cannot clobber each other.
            resolver.register_if_absent(deferred.handle_id, _reinject)
        except Exception as e:  # noqa: BLE001 — registration must never break the turn
            logger.debug("Deferred registration skipped (non-fatal): %s", e)

    def _unwrap_deferred_result(
        self, skipped_ids, result: Any, function_name: str, tool_call_id: Optional[str], arguments: Dict,
    ) -> Any:
        """Register a ``defer(...)`` value returned by a direct tool call and
        return its note, as the executor-based loop does. Loops that call the
        tool function directly (async, sync Chat Completions) otherwise lost
        the handle and sent the model ``str(DeferredToolResult)``. Any other
        value passes through unchanged.
        """
        if type(result).__name__ != "DeferredToolResult":  # no import on the hot path
            if self._failed_with_turn(result):
                skipped_ids.add(tool_call_id)
            return result
        from types import SimpleNamespace
        self._track_tool_result(skipped_ids, SimpleNamespace(
            deferred=result, tool_call_id=tool_call_id, function_name=function_name, arguments=arguments))
        return result.note

    def _finalise_on_limit(self, messages: List[Dict], response_text: str,
                           temperature: float = 0.2,
                           wrap_up_prompt: Optional[str] = None,
                           agent_name: Optional[str] = None, **kwargs) -> str:
        """
        Force a final tools-disabled answer when the tool-calling loop hits max_iter.

        Instead of returning a canned placeholder, this performs exactly one extra
        LLM call with tools disabled (tool_choice="none") and a short wrap-up nudge,
        asking the model to summarise what it accomplished, what remains unfinished,
        and any next steps using the accumulated tool results already in context.

        Falls back to the prior placeholder text if the extra call fails, so behaviour
        never regresses.

        Args:
            messages: Current message history (already contains tool results).
            response_text: Any text emitted on the final turn (used as fallback).
            temperature: Sampling temperature for the wrap-up call.

        Returns:
            The synthesised final answer, or a safe fallback string.
        """
        wrap_up = {"role": "user",
                   "content": wrap_up_prompt or self.STEP_LIMIT_WRAP_UP_PROMPT}
        try:
            safe_kwargs = {k: v for k, v in kwargs.items() if k not in ('reasoning_steps', 'tool_choice')}
            final_params = self._build_completion_params(
                messages=messages + [wrap_up],
                temperature=temperature,
                stream=False,
                tool_choice="none",
                **safe_kwargs
            )
            # Ensure no tools are advertised even if the builder injects
            # runtime tools (e.g. web_fetch, Claude memory); tool_choice="none"
            # with tools present is invalid/undesirable for the wrap-up call.
            # Drop the now-meaningless tool_choice too, as some providers reject
            # tool_choice when no tools are supplied.
            final_params.pop("tools", None)
            final_params.pop("tool_choice", None)
            # Route through the retry wrapper so this bounded final call gets the
            # same rate-limit/failover resilience as every other completion.
            self._notify_llm_start(agent_name)
            resp = self._completion_with_retry(**final_params)
            summary = resp["choices"][0]["message"].get("content")
            if summary and summary.strip():
                return summary
        except (BudgetExceededError, _AgentRequestCancelled):
            raise
        except Exception as e:
            logger.warning(f"Step-limit finalisation call failed, using fallback: {e}")

        if response_text and response_text.strip():
            return response_text
        return self.STEP_LIMIT_FALLBACK_MESSAGE

    async def _finalise_on_limit_async(self, messages: List[Dict], response_text: str,
                                       temperature: float = 0.2,
                                       agent_name: Optional[str] = None, **kwargs) -> str:
        """Async counterpart of :meth:`_finalise_on_limit`."""
        wrap_up = {"role": "user", "content": self.STEP_LIMIT_WRAP_UP_PROMPT}
        try:
            safe_kwargs = {k: v for k, v in kwargs.items() if k not in ('reasoning_steps', 'tool_choice')}
            final_params = self._build_completion_params(
                messages=messages + [wrap_up],
                temperature=temperature,
                stream=False,
                tool_choice="none",
                **safe_kwargs
            )
            # Ensure no tools are advertised even if the builder injects
            # runtime tools (e.g. web_fetch, Claude memory); tool_choice="none"
            # with tools present is invalid/undesirable for the wrap-up call.
            # Drop the now-meaningless tool_choice too, as some providers reject
            # tool_choice when no tools are supplied.
            final_params.pop("tools", None)
            final_params.pop("tool_choice", None)
            # Route through the retry wrapper so this bounded final call gets the
            # same rate-limit/failover resilience as every other completion.
            self._notify_llm_start(agent_name)
            resp = await self._acompletion_with_retry(**final_params)
            summary = resp["choices"][0]["message"].get("content")
            if summary and summary.strip():
                return summary
        except (BudgetExceededError, _AgentRequestCancelled):
            raise
        except Exception as e:
            logger.warning(f"Step-limit finalisation call failed, using fallback: {e}")

        if response_text and response_text.strip():
            return response_text
        return self.STEP_LIMIT_FALLBACK_MESSAGE

    def _needs_system_message_skip(self) -> bool:
        """Check if this model requires skipping system messages"""
        if not self.model:
            return False
        
        # Only skip for specific legacy o1 models that don't support system messages
        legacy_o1_models = [
            "o1-preview",           # 2024-09-12 version
            "o1-mini",              # 2024-09-12 version  
            "o1-mini-2024-09-12"    # Explicit dated version
        ]
        
        return self.model in legacy_o1_models
    
    def _supports_streaming_tools(self) -> bool:
        """
        Check if the current provider supports streaming with tools.
        
        Uses provider adapter to eliminate scattered provider logic.
        
        Returns:
            bool: True if provider supports streaming with tools, False otherwise
        """
        if not self.model:
            return False
        
        # Use provider adapter for streaming with tools support
        if hasattr(self, '_provider_adapter') and self._provider_adapter:
            return self._provider_adapter.supports_streaming_with_tools()
        
        # Fallback to conservative default if adapter not initialized
        return False
    
    def _explicit_cache_breakpoints(self) -> bool:
        """Whether this provider needs explicit ``cache_control`` breakpoints.

        Anthropic requires manual ``cache_control`` markers on the request
        prefix. OpenAI/Gemini use automatic prefix caching, so no explicit
        markers are emitted (keeping the prefix byte-stable is enough).
        """
        return bool(
            self.prompt_caching
            and self._supports_prompt_caching()
            and self._is_anthropic_model()
        )

    def _automatic_cache_control(self, prompt, chat_history, tools) -> Optional[dict]:
        """Use one-hour breakpoints when the caller leaves placement to the SDK."""
        if not self._explicit_cache_breakpoints():
            return None
        if self.prompt_caching != "1h":
            return {"type": "ephemeral"}
        # Existing markers own the request's ordering and four-breakpoint budget.
        if self._count_cache_markers(chat_history or ()) or self._count_cache_markers([{"content": prompt}]):
            return None
        for tool in tools or ():
            if isinstance(tool, dict):
                function = tool.get("function")
                if "cache_control" in tool or (isinstance(function, dict) and "cache_control" in function):
                    return None
        return {"type": "ephemeral", "ttl": "1h"}

    @staticmethod
    def _make_cached_system_message(system_prompt: str, cache_control: Optional[dict] = None) -> dict:
        """Build a system message carrying an ephemeral cache breakpoint."""
        cc = dict(cache_control) if cache_control is not None else {"type": "ephemeral"}
        return {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": cc,
                }
            ],
        }

    @staticmethod
    def _mark_message_cache_control(message: dict, cache_control: Optional[dict] = None) -> bool:
        """Attach an ephemeral ``cache_control`` marker to a chat message.

        Converts string content into Anthropic's content-array form. Returns
        ``True`` if a marker was applied, ``False`` if the message shape is
        unsupported (already marked or non-text content).
        """
        cc = dict(cache_control) if cache_control is not None else {"type": "ephemeral"}
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [
                {
                    "type": "text",
                    "text": content,
                    "cache_control": cc,
                }
            ]
            return True
        if isinstance(content, list):
            for block in reversed(content):
                if isinstance(block, dict) and block.get("type") == "text":
                    if "cache_control" in block:
                        # Already marked: no new breakpoint was applied.
                        return False
                    block["cache_control"] = cc
                    return True
        return False

    @staticmethod
    def _count_cache_markers(messages: list) -> int:
        """Count existing ``cache_control`` markers across message content."""
        count = 0
        for message in messages:
            if not isinstance(message, dict):
                continue
            if "cache_control" in message:
                count += 1
            content = message.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "cache_control" in block:
                        count += 1
        return count

    def _request_history(self, chat_history, options):
        """Return the earlier turns to send with a request.

        LiteLLM turns a Claude thinking budget off when a past tool call has no
        thinking block, so such a request leaves the past tool exchanges out.
        A guardrail retry keeps those of its own turn: the answer is rewritten
        from them, and without thinking, like every request after a tool call.
        """
        if not chat_history or not _BUDGET_THINKING_CLAUDE.search(self.model or ""):
            return chat_history
        thinking = options.get("thinking") or self.extra_settings.get("thinking")
        if not thinking:
            from ..thinking.effort import resolve_reasoning_params
            effort = options.get("reasoning_effort", self.reasoning_effort)
            thinking = resolve_reasoning_params(effort, self.model).get("thinking")
        if (thinking or {}).get("type") != "enabled":
            return chat_history
        replayed = getattr(_captured_tool_turns.get(), "replayed", ())
        past = {call.get("id") for msg in chat_history for call in msg.get("tool_calls") or ()}
        past -= {msg.get("tool_call_id") for msg in replayed}
        return [msg for msg in chat_history
                if past.isdisjoint(call.get("id") for call in msg.get("tool_calls") or ())
                and (msg.get("role") != "tool" or msg.get("tool_call_id") not in past)]

    def _mark_history_prefix(
        self, messages: list, history_start: int, cache_control: dict, preserve_recent: int = 2
    ) -> None:
        """Mark the end of the stable history prefix with a cache breakpoint.

        Leaves the most recent ``preserve_recent`` messages (the volatile tail)
        uncached and places a single breakpoint on the last stable message.
        Respects the provider 4-breakpoint budget by counting markers already
        present (e.g. the system block, or markers in caller-supplied history)
        before adding a new one. To avoid mutating caller-owned history dicts,
        the boundary message is copied before marking.
        """
        history_len = len(messages) - history_start
        if history_len <= preserve_recent:
            return
        boundary_index = len(messages) - preserve_recent - 1
        # A stored tool call has no text to carry the marker.
        while boundary_index > history_start and not messages[boundary_index].get("content"):
            boundary_index -= 1
        if boundary_index <= history_start - 1:
            return
        # Respect the provider 4-breakpoint budget, accounting for any markers
        # already present in the system block or caller-supplied history.
        if self._count_cache_markers(messages) >= 4:
            return
        # Copy the boundary message so marking does not mutate the caller's
        # history, which may be reused for OpenAI/Gemini (which reject
        # Anthropic cache metadata).
        boundary = copy.deepcopy(messages[boundary_index])
        if self._mark_message_cache_control(boundary, cache_control):
            messages[boundary_index] = boundary

    def _build_messages(self, prompt, system_prompt=None, chat_history=None, output_json=None, output_pydantic=None, tools=None):
        """Build messages list for LLM completion. Works for both sync and async.
        
        Args:
            prompt: The user prompt (str or list)
            system_prompt: Optional system prompt
            chat_history: Optional list of previous messages
            output_json: Optional Pydantic model for JSON output
            output_pydantic: Optional Pydantic model for JSON output (alias)
            tools: Optional list of tools available
            
        Returns:
            tuple: (messages list, original prompt)
        """
        messages = []
        cache_control = self._automatic_cache_control(prompt, chat_history, tools) if system_prompt or chat_history else None

        # Check if this is a Gemini model that supports native structured outputs
        is_gemini_with_structured_output = False
        if output_json or output_pydantic:
            from .model_capabilities import supports_structured_outputs
            is_gemini_with_structured_output = (
                self._is_gemini_model() and
                supports_structured_outputs(self.model)
            )
        
        # Handle system prompt
        if system_prompt:
            # Only append JSON schema for non-Gemini models or Gemini models without structured output support
            if (output_json or output_pydantic) and not is_gemini_with_structured_output:
                schema_model = output_json or output_pydantic
                if schema_model:
                    # Handle Pydantic model
                    if hasattr(schema_model, 'model_json_schema'):
                        system_prompt += f"\nReturn ONLY a JSON object that matches this Pydantic model: {json.dumps(schema_model.model_json_schema())}"
                    # Handle inline dict schema (Option A from YAML)
                    elif isinstance(schema_model, dict):
                        system_prompt += f"\nReturn ONLY a JSON object that matches this schema: {json.dumps(schema_model)}"
            
            # Skip system messages for legacy o1 models as they don't support them
            if not self._needs_system_message_skip():
                # Apply prompt caching for Anthropic models if enabled
                if cache_control is not None:
                    # Anthropic requires cache_control in content array format
                    messages.append(self._make_cached_system_message(system_prompt, cache_control))
                else:
                    messages.append({"role": "system", "content": system_prompt})
        
        # Add chat history if provided
        if chat_history:
            history_start = len(messages)
            messages.extend(chat_history)
            # Place a cache breakpoint at the end of the stable history prefix
            # (all but the most recent messages), keeping the request prefix
            # byte-stable across turns so cached reads are reused.
            if cache_control is not None:
                self._mark_history_prefix(messages, history_start, cache_control)
        
        # Handle prompt modifications for JSON output
        original_prompt = prompt
        if (output_json or output_pydantic) and not is_gemini_with_structured_output:
            # Only modify prompt for non-Gemini models
            if isinstance(prompt, str):
                prompt = prompt + "\nReturn ONLY a valid JSON object. No other text or explanation."
            elif isinstance(prompt, list):
                # Copy the list and each part dict so the caller's prompt is not modified
                prompt = [dict(item) if isinstance(item, dict) else item for item in prompt]
                for item in prompt:
                    if isinstance(item, dict) and item.get("type") == "text":
                        item["text"] = item["text"] + "\nReturn ONLY a valid JSON object. No other text or explanation."
                        break
        
        # Add prompt to messages
        if isinstance(prompt, list):
            messages.append({"role": "user", "content": prompt})
        else:
            messages.append({"role": "user", "content": prompt})
        
        return messages, original_prompt

    def _fix_array_schemas(self, schema: Dict) -> Dict:
        """
        Recursively fix array schemas by adding missing 'items' attribute.

        Thin wrapper around the shared ``fix_array_schemas`` helper, kept for
        backward compatibility with any external subclassing.

        Args:
            schema: The schema dictionary to fix

        Returns:
            dict: The fixed schema
        """
        from .schema_utils import fix_array_schemas
        return fix_array_schemas(schema)

    def _normalize_tool_definition(
        self, tool_def: Any, *, label: Optional[Any] = None, fix_arrays: bool = True
    ) -> Optional[Dict]:
        """Validate a function tool definition against ``_refused_by_openai``
        and normalise array parameter schemas without mutating the input.
        """
        function = tool_def.get("function") if isinstance(tool_def, dict) else None
        problem = _refused_by_openai(function)
        if problem:
            name = label if label is not None else (
                function.get("name") if isinstance(function, dict) else None
            )
            logger.warning("Tool %r is not offered to the model: %s.", name, problem)
            return None
        if (
            fix_arrays
            and isinstance(tool_def, dict)
            and isinstance(function, dict)
            and isinstance(function.get("parameters"), dict)
        ):
            tool_def = tool_def.copy()
            tool_def["function"] = function.copy()
            tool_def["function"]["parameters"] = self._fix_array_schemas(
                function["parameters"]
            )
        return tool_def

    def _get_tools_cache_key(self, tools):
        """Generate a content-based cache key for a tools list."""
        from ..tools.schema import tools_cache_key
        return tools_cache_key(tools)

    def _format_tools_for_litellm(self, tools: Optional[List[Any]]) -> Optional[List[Dict]]:
        """Format tools for LiteLLM - handles all tool formats.
        
        Supports:
        - Pre-formatted OpenAI tools (dicts with type='function')
        - Lists of pre-formatted tools
        - Callable functions
        - String function names
        - MCP servers
        - Gemini internal tools ({"googleSearch": {}}, {"urlContext": {}}, {"codeExecution": {}})
        
        Args:
            tools: List of tools in various formats
            
        Returns:
            List of formatted tools or None
        """
        if not tools:
            return None

        # An MCP server in the list stands for all its tools. Expand it before the
        # cache lookup, so the key follows its tools and not the server object.
        tools = [
            tool.to_openai_tool() if hasattr(tool, "to_openai_tool") and not callable(tool) else tool
            for tool in tools
        ]
        
        from ..tools.registry import get_registry
        from ..tools.schema import _has_dynamic_tool_schema, _is_tool_available

        # Asked on every request, before the cache: a tool may become available later.
        tools = [tool for tool in tools if _is_tool_available(tool, get_registry().get)]
        if not tools:
            return None
        tools_key = None if _has_dynamic_tool_schema(tools) else self._get_tools_cache_key(tools)
        if tools_key is not None and tools_key in self._formatted_tools_cache:
            # LRU: re-insert so the entry becomes most-recently-used.
            # A concurrent eviction of the same key just falls through to a miss.
            try:
                cached = self._formatted_tools_cache.pop(tools_key)
                self._formatted_tools_cache[tools_key] = cached
                return cached
            except KeyError:
                pass
            
        formatted_tools = []
        for tool in tools:
            # Check if the tool is already in OpenAI format (e.g. from MCP.to_openai_tool())
            # Provider-hosted tools (web search, code interpreter, file search,
            # hosted MCP) have no local callable: the provider runs them, so
            # they carry no 'function' block and fell through to the "malformed"
            # branch below -- the tool vanished from the request and the model
            # simply never had it. Forward them untouched, allowlisted by type
            # so a genuinely malformed tool is still reported.
            if isinstance(tool, dict) and is_hosted_tool(tool):
                logger.debug(f"Forwarding provider-hosted tool: {tool.get('type')}")
                formatted_tools.append(tool)
            elif isinstance(tool, dict) and 'type' in tool and tool['type'] == 'function':
                # Validate nested dictionary structure before accessing
                if 'function' in tool and isinstance(tool['function'], dict) and 'name' in tool['function']:
                    logger.debug(f"Using pre-formatted OpenAI tool: {tool['function']['name']}")
                    fixed_tool = self._normalize_tool_definition(tool)
                    if fixed_tool is not None:
                        formatted_tools.append(fixed_tool)
                else:
                    logger.debug("Skipping malformed OpenAI tool: missing function or name")
            # Handle lists of tools (e.g. from MCP.to_openai_tool())
            elif isinstance(tool, list):
                for subtool in tool:
                    if isinstance(subtool, dict) and is_hosted_tool(subtool):
                        logger.debug(f"Forwarding provider-hosted tool from list: {subtool.get('type')}")
                        formatted_tools.append(subtool)
                    elif isinstance(subtool, dict) and 'type' in subtool and subtool['type'] == 'function':
                        # Validate nested dictionary structure before accessing
                        if 'function' in subtool and isinstance(subtool['function'], dict) and 'name' in subtool['function']:
                            logger.debug(f"Using pre-formatted OpenAI tool from list: {subtool['function']['name']}")
                            fixed_tool = self._normalize_tool_definition(subtool)
                            if fixed_tool is not None:
                                formatted_tools.append(fixed_tool)
                        else:
                            logger.debug("Skipping malformed OpenAI tool in list: missing function or name")
            elif callable(tool):
                tool_def = self._generate_tool_definition(tool)
                if tool_def:
                    formatted_tools.append(tool_def)
            elif isinstance(tool, str):
                tool_def = self._generate_tool_definition(tool)
                if tool_def:
                    formatted_tools.append(tool_def)
            # Handle Gemini internal tools (e.g., {"googleSearch": {}}, {"urlContext": {}}, {"codeExecution": {}})
            elif isinstance(tool, dict) and len(tool) == 1:
                tool_name = next(iter(tool.keys()))
                from .model_capabilities import GEMINI_INTERNAL_TOOLS
                if tool_name in GEMINI_INTERNAL_TOOLS:
                    logger.debug(f"Using Gemini internal tool: {tool_name}")
                    formatted_tools.append(tool)
                else:
                    logger.debug(f"Skipping unknown tool: {tool_name}")
            else:
                logger.debug(f"Skipping tool of unsupported type: {type(tool)}")

        # Our own markers, such as __praisonai_deferrable__, are not for the provider.
        from ..tools.schema import first_of_each_name
        formatted_tools = [
            {key: value for key, value in tool.items() if not str(key).startswith("__praisonai_")}
            for tool in first_of_each_name(formatted_tools, self)
        ]

        # Validate JSON serialization before returning
        if formatted_tools:
            try:
                import json
                json.dumps(formatted_tools)  # Validate serialization
            except (TypeError, ValueError) as e:
                logger.error(f"Tools are not JSON serializable: {e}")
                return None
        
        # Let the provider adapter rewrite anything its server cannot parse.
        # Ollama 400s the entire request on a union-typed parameter, which is
        # what an Optional[str] tool argument produces; hosted providers get
        # the schema untouched.
        if formatted_tools:
            try:
                adapter = getattr(self, '_provider_adapter', None)
                if adapter is not None:
                    formatted_tools = adapter.format_tools(formatted_tools)
            except Exception as e:  # noqa: BLE001 -- never break tool formatting
                logger.debug(f"Adapter tool formatting skipped: {e}")

        # Cache the formatted tools
        result = formatted_tools if formatted_tools else None
        if tools_key is not None:
            self._formatted_tools_cache[tools_key] = result
            while len(self._formatted_tools_cache) > self._max_cache_size:
                try:
                    del self._formatted_tools_cache[next(iter(self._formatted_tools_cache))]
                except (KeyError, StopIteration, RuntimeError):
                    break
        return result

    def _resolve_context_window(self) -> int:
        """
        Resolve the model's real context window via the budgeter's MODEL_LIMITS.

        Falls back to 8000 tokens when the model is unknown.
        """
        try:
            from ..context.budgeter import get_model_limit
            return get_model_limit(self.model or "")
        except Exception:
            return 8000

    #: Share of the context window the conversation must grow by, since the
    #: last in-loop clear pass, before another clear pass rewrites the prefix.
    _LOOP_CLEAR_RESERVE_PCT = 0.1

    @staticmethod
    def _loop_conversation_key(messages: list) -> int:
        """Identify a conversation by its first two messages (system + task)."""
        return hash(repr([(m.get("role"), m.get("content")) for m in messages[:2] if isinstance(m, dict)]))

    def _cancel_loop_precompute(self) -> None:
        """Cancel any in-flight in-loop compaction precompute cleanly."""
        compactor = getattr(self, "_loop_compactor", None)
        if compactor is not None:
            compactor.cancel_precompute()

    def _manage_context_in_loop(self, messages: list, cancel_token: Any = None) -> list:
        """
        Clear-then-compact between tool iterations. No-op when under threshold.

        Two-tier, in-loop context management with proactive background
        precomputation and prompt-cache awareness:
        1. Look-ahead precompute (lead margin below compact threshold): build
           the summary off the critical path without mutating ``messages``.
        2. Clear pass (low threshold): replace old re-fetchable ``tool`` results
           with a short placeholder, keeping assistant ``tool_calls`` intact,
           deferred while a tracked prompt cache is still fresh.
        3. Summarise pass (high threshold): swap in a ready precomputed summary
           with zero stall (or fall back synchronously), deferring past the soft
           threshold while a fresh prompt cache still has headroom.

        The token count is computed with an accurate tokeniser when available,
        so this is a cheap no-op for short runs and never thrashes a cached
        prefix unnecessarily.
        """
        if not getattr(self, "_in_loop_compaction", True):
            return messages
        if not messages:
            return messages

        try:
            from ..compaction import ContextCompactor, CompactionConfig
            from ..compaction.strategy import CompactionStrategy

            budget = self._resolve_context_window()
            compactor = getattr(self, "_loop_compactor", None)
            # Rebuild the compactor when it is missing or the active model changed
            # (e.g. auth/model failover) so budgets and the tokenizer model stay
            # aligned with the current provider window.
            if compactor is None or getattr(self, "_loop_compactor_model", None) != self.model:
                if compactor is not None:
                    compactor.cancel_precompute()
                clear_pct = getattr(self, "_clear_threshold_pct", 0.5)
                compact_pct = getattr(self, "_compact_threshold_pct", 0.8)
                config = CompactionConfig(
                    max_tokens=int(budget * compact_pct),
                    target_tokens=int(budget * 0.6),
                    model=self.model,
                    in_loop_compaction=True,
                    clear_threshold_pct=clear_pct,
                    compact_threshold_pct=compact_pct,
                    keep_recent_tool_results=getattr(self, "_keep_recent_tool_results", 6),
                )
                compactor = ContextCompactor(
                    config=config,
                    strategy=CompactionStrategy.SUMMARIZE,
                )
                last_cache_at = getattr(self, "_last_prompt_cache_at", None)
                if last_cache_at is not None:
                    compactor.note_cache_activity(now=last_cache_at)
                self._loop_compactor = compactor
                self._loop_compactor_model = self.model
                self._loop_managed_tokens = {}

            clear_at = int(budget * compactor.config.clear_threshold_pct)
            compact_at = int(budget * compactor.config.compact_threshold_pct)
            lead_at = compactor.lead_threshold_tokens()
            raw_hard = min(
                int(budget * 0.95),
                int(budget * (compactor.config.compact_threshold_pct + compactor.config.precompute_lead_pct)),
            )
            # Keep input + configured output cap within the context window so
            # cache deferral cannot push Responses/Completions past the ceiling.
            output_cap = getattr(self, "max_tokens", None)
            if isinstance(output_cap, int) and output_cap > 0:
                hard_compact_at = min(raw_hard, max(0, budget - output_cap))
            else:
                hard_compact_at = raw_hard

            conv_key = self._loop_conversation_key(messages)
            conv_var = getattr(self, "_active_loop_conv_key_var", None)
            if conv_var is None:
                conv_var = self._active_loop_conv_key_var = contextvars.ContextVar(
                    "praison_llm_loop_conv_key", default=None
                )
            conv_var.set(conv_key)

            cache_map = getattr(self, "_loop_cache_activity", None)
            if not isinstance(cache_map, dict):
                cache_map = self._loop_cache_activity = {}
            cache_scope = (conv_key, self.model)
            scoped_cache_at = cache_map.get(cache_scope)
            if scoped_cache_at is not None:
                compactor.note_cache_activity(now=scoped_cache_at)
            elif cache_map:
                # Other conversations on this shared LLM recorded cache activity,
                # but this conversation has none — do not inherit theirs.
                compactor.clear_cache_activity()

            tokens = compactor.count_total_tokens(messages)
            cache_fresh = compactor.is_prompt_cache_fresh()
            remaining_ttl = compactor.remaining_cache_lifetime()

            # Look-ahead: start building the summary off the critical path
            # without modifying messages (so the live prompt cache stays warm).
            if tokens >= lead_at:
                compactor.precompute(messages, cancel_token=cancel_token)

            managed = getattr(self, "_loop_managed_tokens", None)
            if not isinstance(managed, dict):
                managed = self._loop_managed_tokens = {}

            # Cache-aware proactive swap: inside the lead zone, if a tracked
            # prompt cache is expiring and a precomputed summary is ready, swap
            # at the cache boundary so the next turn builds a fresh cache.
            if (
                lead_at <= tokens < compact_at
                and remaining_ttl is not None
                and not cache_fresh
                and compactor.has_ready_precomputed(messages, proactive=True)
            ):
                messages, _ = compactor.compact(messages, proactive=True)
                cache_map.pop(cache_scope, None)
                if len(managed) >= 64:
                    managed.clear()
                managed[self._loop_conversation_key(messages)] = compactor.count_total_tokens(messages)
                return messages

            if tokens < clear_at:
                return messages

            # Hysteresis: every pass rewrites the message prefix and so busts the
            # provider prompt cache. Below the summarise threshold, avoid
            # invalidating a fresh prompt cache and wait until the context has
            # grown by a reserve band since the last pass.
            last = managed.get(conv_key)
            reserve = int(budget * self._LOOP_CLEAR_RESERVE_PCT)
            if tokens < compact_at:
                if cache_fresh:
                    return messages
                if last is not None and last <= tokens < last + reserve:
                    return messages
                cleared = compactor.clear_tool_results(
                    messages,
                    keep_recent=compactor.config.keep_recent_tool_results,
                )
                if cleared != messages:
                    compactor.clear_cache_activity()
                    cache_map.pop(cache_scope, None)
                messages = cleared
                if len(managed) >= 64:
                    managed.clear()
                managed[self._loop_conversation_key(messages)] = compactor.count_total_tokens(messages)
                return messages

            # Above soft compact_at: if a fresh prompt cache is still usable and
            # we have headroom before hard_compact_at, hold off rewriting the
            # prefix while the precomputed summary waits ready in memory.
            if cache_fresh and tokens < hard_compact_at:
                return messages

            # Tier 1: clear re-fetchable tool results
            cleared = compactor.clear_tool_results(
                messages,
                keep_recent=compactor.config.keep_recent_tool_results,
            )

            # Tier 2: summarise dialogue when still above the high threshold.
            # Prefer swapping a ready precomputed summary directly on the
            # pre-cleared transcript so Tier 1 prefix rewrites do not cause a
            # spurious boundary mismatch.
            if compactor.count_total_tokens(cleared) >= compact_at:
                if compactor.has_ready_precomputed(messages):
                    messages, _ = compactor.compact(messages)
                else:
                    messages, _ = compactor.compact(cleared)
                cache_map.pop(cache_scope, None)
            else:
                if cleared != messages:
                    compactor.clear_cache_activity()
                    cache_map.pop(cache_scope, None)
                messages = cleared

            if len(managed) >= 64:  # bound memory for long-lived shared LLMs
                managed.clear()
            managed[self._loop_conversation_key(messages)] = compactor.count_total_tokens(messages)
            return messages
        except Exception as e:
            logger.debug(f"In-loop context management skipped: {e}")
            return messages

    @_request_stop_reason
    @_obey_passed_token
    def get_response(
        self,
        prompt: Union[str, List[Dict]],
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Any]] = None,
        output_json: Optional[BaseModel] = None,
        output_pydantic: Optional[BaseModel] = None,
        verbose: bool = True,
        markdown: bool = True,
        self_reflect: bool = False,
        max_reflect: int = 3,
        min_reflect: int = 1,
        console: Optional['Console'] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        agent_tools: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        task_description: Optional[str] = None,
        task_id: Optional[str] = None,
        execute_tool_fn: Optional[Callable] = None,
        parallel_tool_calls: bool = False,  # Gap 2: Enable parallel tool execution
        max_tool_calls_per_turn: int = 10,  # Loop guardrails
        stream: bool = True,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        return_token_usage: bool = False,
        **kwargs
    ) -> Union[str, tuple[str, TokenUsage]]:
        """Enhanced get_response with all OpenAI-like features"""
        logger.debug(f"Getting response from {self.model}")
        
        # G2: Cooperative cancellation - honour InterruptController between tool iterations
        # so /stop (and cancellation generally) halts mid-flight runs on every provider.
        cancel_token = kwargs.pop("cancel_token", None)
        # Mid-run steering: optional callable() -> list[str] draining pending
        # steering notes so they can be injected as user messages between iterations.
        steering_drain = kwargs.pop("steering_drain", None)
        # Bounded auto-continuation on output-token truncation (True/False/int cap).
        output_continuation = kwargs.pop("output_continuation", True)

        def _is_cancelled() -> bool:
            return cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)()

        def _cancel_reason() -> str:
            return getattr(cancel_token, "reason", None) or "user"

        tool_turns = [] if _captured_tool_turns.get() is not None else None
        _steering_notes, _inject_steering = _steering_capture(steering_drain, tool_turns)

        # Variable to store final response for token usage extraction
        _final_llm_response = None
        skipped_ids = set()

        # Helper closure to return appropriate format based on return_token_usage
        def _prepare_return_value(text: str) -> Union[str, tuple]:
            _bind_tool_turns(text, tool_turns)
            if not return_token_usage:
                return text
            token_usage = self._extract_token_usage(_final_llm_response) if _final_llm_response else None
            if token_usage is None:
                token_usage = TokenUsage()
            return text, token_usage

        # Log all self values when in debug mode (skip building dicts otherwise)
        if self._should_log_config(self.verbose):
            self._log_llm_config(
                'LLM instance',
                model=self.model,
                timeout=self.timeout,
                temperature=self.temperature,
                top_p=self.top_p,
                n=self.n,
                max_tokens=self.max_tokens,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
                logit_bias=self.logit_bias,
                response_format=self.response_format,
                seed=self.seed,
                logprobs=self.logprobs,
                top_logprobs=self.top_logprobs,
                api_version=self.api_version,
                stop_phrases=self.stop_phrases,
                api_key=self.api_key,
                base_url=self.base_url,
                verbose=self.verbose,
                markdown=self.markdown,
                reflection=self.self_reflect,
                max_reflect=self.max_reflect,
                min_reflect=self.min_reflect,
                reasoning_steps=self.reasoning_steps
            )

        # Log the parameter values passed to get_response (skip str(kwargs) otherwise)
        if self._should_log_config(verbose):
            self._log_llm_config(
                'get_response parameters',
                prompt=prompt,
                system_prompt=system_prompt,
                chat_history=chat_history,
                temperature=temperature,
                tools=tools,
                output_json=output_json,
                output_pydantic=output_pydantic,
                verbose=verbose,
                markdown=markdown,
                reflection=self_reflect,
                max_reflect=max_reflect,
                min_reflect=min_reflect,
                agent_name=agent_name,
                agent_role=agent_role,
                agent_tools=agent_tools,
                kwargs=str(kwargs)
            )
        messages = []  # for an error before they are built
        try:
            import litellm
            # This below **kwargs** is passed to .completion() directly. so reasoning_steps has to be popped. OR find alternate best way of handling this.
            reasoning_steps = kwargs.pop('reasoning_steps', self.reasoning_steps) 
            # Disable litellm debug messages
            litellm.set_verbose = False
            
            # Setup StreamEvent emission if enabled
            _emit = emit_events and stream_callback is not None
            if _emit:
                from ..streaming.events import StreamEvent, StreamEventType
                _first_token_emitted = False
                _last_content_time = None
                _request_start_perf = time.perf_counter()
                stream_callback(StreamEvent(
                    type=StreamEventType.REQUEST_START,
                    timestamp=_request_start_perf,
                    metadata={"model": self.model, "provider": "litellm"}
                ))
            
            # Format tools if provided
            formatted_tools = self._format_tools_for_litellm(tools)
            
            # Build messages list using shared helper
            messages, original_prompt = self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt,
                chat_history=self._request_history(chat_history, kwargs),
                output_json=output_json,
                output_pydantic=output_pydantic,
                tools=formatted_tools,
            )
            if _steering_notes:
                messages.extend(_steering_notes)
                if tool_turns is not None:
                    tool_turns.extend(_steering_notes)

            start_time = time.time()
            reflection_count = 0
            callback_executed = False  # Track if callback has been executed for this interaction
            interaction_displayed = False  # Track if interaction has been displayed

            # Display initial instruction once
            if verbose:
                display_text = prompt
                if isinstance(prompt, list):
                    display_text = next((item["text"] for item in prompt if item["type"] == "text"), "")
                
                if display_text and str(display_text).strip():
                    _get_display_functions()['display_instruction'](
                        f"Agent {agent_name} is processing prompt: {display_text}",
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools
                    )

            # Sequential tool calling loop - similar to agent.py
            max_iterations = kwargs.pop("max_iterations", self.max_iter)
            iteration_count = 0
            tool_call_count = 0  # Track total tool calls for guardrails
            final_response_text = ""
            response_text = ""  # Initialize to prevent UnboundLocalError on API errors
            stored_reasoning_content = None  # Store reasoning content from tool execution
            accumulated_tool_results = []  # Store all tool results across iterations
            # Structured stop reason so callers can distinguish completion from
            # truncation (unified with the OpenAI-native path). "completed" default.
            self._last_stop_reason = "completed"
            from ._continuation import OutputContinuation, is_structured
            # Schema-enforced output cannot be continued as a text suffix.
            _continuation = OutputContinuation(
                False if (
                    output_json or output_pydantic
                    or is_structured(kwargs.get("response_format") or getattr(self, "response_format", None))
                ) else output_continuation
            )
            responses_missing = False  # this turn's server answered 404/405 on /responses

            while iteration_count < max_iterations:
                # Continue only when *this* response hit the length limit, not on a
                # sticky truncation left by an earlier (e.g. repaired) tool call.
                _stop_before = self._last_stop_reason
                # G2: Check for cancellation at the top of each tool iteration so a
                # /stop request promptly halts a mid-flight run on every provider.
                if _is_cancelled():
                    self._cancel_loop_precompute()
                    reason = _cancel_reason()
                    logger.debug(f"LLM tool loop cancelled: {reason}")
                    return _prepare_return_value(f"Task interrupted: {reason}")
                # G2: Mid-run steering - drain any pending steering notes and inject
                # them as user messages so the model sees them on its next step.
                _inject_steering(messages)
                # In-loop context management: clear re-fetchable tool results at a
                # low threshold, summarise at a higher one. No-op below threshold.
                messages = self._manage_context_in_loop(messages, cancel_token=cancel_token)
                try:
                    # Get response from LiteLLM
                    current_time = time.time()
                    
                    # Trigger LLM callback for subsequent iterations (after tool calls)
                    # Initial callback is in agent._chat_completion, so this triggers for all loop iterations
                    self._notify_llm_start(agent_name)

                    # ── Responses API path ──────────────────────────────────
                    # OpenAI models use the Responses API which returns text
                    # and tool calls as separate output items — no content:null.
                    if not responses_missing and self._should_use_responses_api(kwargs):
                        # A refusal belongs to one provider response. If that
                        # response also requested tools, classify the follow-up
                        # independently without clearing stronger loop outcomes.
                        if iteration_count > 0 and self._last_stop_reason == "refused":
                            self._last_stop_reason = "completed"
                        responses_params = self._build_responses_params(
                            messages=messages,
                            tools=formatted_tools,
                            temperature=temperature,
                            output_json=output_json,
                            output_pydantic=output_pydantic,
                            **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'},
                        )

                        if stream:
                            response_text, tool_calls, stream_response = self._stream_responses_api(
                                responses_params,
                                verbose=verbose,
                                stream_callback=stream_callback,
                                emit_events=emit_events,
                                current_time=current_time,
                            )
                            # Streamed calls still incur real token cost; track
                            # usage from the final response.completed event so
                            # the public collector isn't silently zeroed.
                            if stream_response is not None:
                                self._track_token_usage(stream_response, self.model)
                                _final_llm_response = stream_response  # for return_token_usage
                                if self.metrics and getattr(stream_response, 'usage', None):
                                    usage = stream_response.usage
                                    tokens_in = getattr(usage, 'input_tokens', 0) or 0
                                    tokens_out = getattr(usage, 'output_tokens', 0) or 0
                                    llm_latency_ms = (time.time() - current_time) * 1000
                                    _get_display_functions()['execute_sync_callback'](
                                        'llm_end', model=self.model,
                                        tokens_in=tokens_in, tokens_out=tokens_out,
                                        cost=None, latency_ms=llm_latency_ms,
                                        usage=usage,
                                    )
                        else:
                            resp = self._call_responses_api(**responses_params)
                            response_text, tool_calls, _reasoning = self._extract_from_responses_output(resp)
                            _final_llm_response = resp  # for return_token_usage

                            # Usage accounting is independent from metrics display.
                            # Quiet/default agents must still update the public
                            # token collector after a paid model call.
                            self._track_token_usage(resp, self.model)

                            if self.metrics and hasattr(resp, 'usage') and resp.usage:
                                usage = resp.usage
                                tokens_in = getattr(usage, 'input_tokens', 0) or 0
                                tokens_out = getattr(usage, 'output_tokens', 0) or 0
                                # Emit llm_end with metrics
                                llm_latency_ms = (time.time() - current_time) * 1000
                                _get_display_functions()['execute_sync_callback'](
                                    'llm_end', model=self.model,
                                    tokens_in=tokens_in, tokens_out=tokens_out,
                                    cost=None, latency_ms=llm_latency_ms,
                                    usage=usage,
                                )

                            # Emit reasoning if present
                            if _emit and _reasoning:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=time.perf_counter(),
                                    content=_reasoning, is_reasoning=True,
                                ))
                            # Emit text content as stream event
                            if _emit and response_text:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=time.perf_counter(),
                                    content=response_text, is_reasoning=False,
                                ))

                        # Build a Chat-Completions-compatible final_response
                        # so all downstream code (display, callbacks) works unchanged
                        final_response = {
                            "choices": [{
                                "message": {
                                    "content": response_text,
                                    "tool_calls": tool_calls,
                                }
                            }]
                        }

                        # Display / callback handling (same as Chat Completions path)
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](
                                original_prompt, response_text,
                                _intermediate=bool(tool_calls),
                                markdown=markdown,
                                generation_time=time.time() - current_time,
                                console=self.console,
                                agent_name=agent_name, agent_role=agent_role,
                                agent_tools=agent_tools, task_name=task_name,
                                task_description=task_description, task_id=task_id,
                            )
                            interaction_displayed = not bool(tool_calls)
                            callback_executed = True
                        elif not callback_executed:
                            _get_display_functions()['execute_sync_callback'](
                                'interaction',
                                message=original_prompt, response=response_text,
                                markdown=markdown,
                                generation_time=time.time() - current_time,
                                agent_name=agent_name, agent_role=agent_role,
                                agent_tools=agent_tools, task_name=task_name,
                                task_description=task_description, task_id=task_id,
                            )
                            callback_executed = True

                        # Emit llm_content for intermediate narrative display
                        if response_text and response_text.strip():
                            _get_display_functions()['execute_sync_callback'](
                                'llm_content',
                                content=response_text.strip(),
                                agent_name=agent_name,
                            )

                        # ── Handle tool calls ───────────────────────────────
                        if tool_calls and execute_tool_fn:
                            self._release_tool_choice(kwargs)
                            # G2: Second cancel check immediately before dispatching
                            # tools so a /stop mid-iteration skips running them.
                            if _is_cancelled():
                                reason = _cancel_reason()
                                logger.debug(f"LLM tool loop cancelled before tool dispatch: {reason}")
                                return _prepare_return_value(f"Task interrupted: {reason}")
                            # Same per-turn cap as the chat-completions loop, applied
                            # before recording the assistant turn so every declared
                            # tool_call_id gets exactly one tool reply.
                            if tool_call_count >= max_tool_calls_per_turn:
                                logger.warning(f"Tool call limit reached ({max_tool_calls_per_turn}). Stopping to prevent infinite loop.")
                                self._last_stop_reason = "max_steps"
                                if not (final_response_text and final_response_text.strip()):
                                    final_response_text, final_response = self._answer_after_tool_limit(
                                        messages, max_tool_calls_per_turn, accumulated_tool_results, temperature, formatted_tools,
                                        dict(kwargs, output_json=output_json, output_pydantic=output_pydantic), agent_name=agent_name, responses=True)
                                    _final_llm_response = final_response or _final_llm_response
                                    self._emit_tool_limit_answer(
                                        final_response_text, emit_events, stream_callback)
                                break
                            if tool_call_count + len(tool_calls) > max_tool_calls_per_turn:
                                tool_calls = tool_calls[:max_tool_calls_per_turn - tool_call_count]
                                logger.warning(f"Limiting batch to {len(tool_calls)} tool calls to stay within limit of {max_tool_calls_per_turn}.")
                            tool_call_count += len(tool_calls)
                            round_start = len(messages)
                            serializable_tool_calls = self._serialize_tool_calls(tool_calls)
                            messages.append({
                                "role": "assistant",
                                "content": response_text,
                                "tool_calls": serializable_tool_calls,
                            })

                            # Execute tool calls using ToolCallExecutor (Gap 2: parallel or sequential)
                            is_ollama = self._is_ollama_provider()
                            tool_calls_batch = []
                            parse_error_messages = []
                            
                            # Prepare batch of ToolCall objects
                            for tool_call in tool_calls:
                                function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call, is_ollama=is_ollama)
                                if self._tool_arguments_parse_failed(arguments):
                                    skipped_ids.add(tool_call_id)
                                    # Do NOT dispatch with {}: surface a retryable error.
                                    parse_error_messages.append(
                                        self._tool_parse_error_message(function_name, tool_call_id)
                                    )
                                    continue
                                tool_calls_batch.append(ToolCall(
                                    function_name=function_name,
                                    arguments=arguments,
                                    tool_call_id=tool_call_id,
                                    is_ollama=is_ollama,
                                    iteration_index=iteration_count,
                                ))
                            
                            # Create appropriate executor based on parallel_tool_calls setting
                            executor = create_tool_call_executor(parallel=parallel_tool_calls)
                            
                            # Execute batch (forward optional per-tool timeout)
                            tool_results_batch = executor.execute_batch(
                                tool_calls_batch, execute_tool_fn,
                                timeout_ms=self.tool_timeout_ms,
                                cancel_token=cancel_token,
                            )
                            
                            tool_results = []
                            _deferred_media_followups: List[Dict[str, Any]] = []
                            for tool_call_obj, tool_result_obj in zip(tool_calls_batch, tool_results_batch):
                                self._track_tool_result(skipped_ids, tool_result_obj)
                                if tool_result_obj.error is not None:
                                    # Report the failure back to the model instead of
                                    # aborting the whole run (safe-by-default, matching
                                    # the async path in execution_mixin.py).
                                    logger.warning(f"Tool '{tool_result_obj.function_name}' failed: {tool_result_obj.error}")
                                    tool_result = {"error": _format_tool_error(tool_result_obj.error)}
                                else:
                                    tool_result = tool_result_obj.result
                                tool_results.append(tool_result)
                                accumulated_tool_results.append(tool_result)

                                logger.debug("[RESPONSES_API] Executed tool %s with result: %s", tool_result_obj.function_name, tool_result)

                                if verbose:
                                    display_message = f"Agent {agent_name} called function '{tool_call_obj.function_name}' with arguments: {tool_call_obj.arguments}\n"
                                    display_message += f"Function returned: {tool_result}" if tool_result is not None else "Function returned no output"
                                    _get_display_functions()['display_tool_call'](display_message, console=self.console, notify=False)

                                notify_tool_call(
                                    tool_call_obj.function_name, tool_call_obj.arguments, tool_result, agent_name=agent_name)

                                # A picture goes to the model as a picture, anything
                                # else as a standard tool message.
                                if not self._try_append_multimodal_tool_result(
                                    messages, tool_result, tool_result_obj.tool_call_id,
                                    function_name=tool_result_obj.function_name,
                                    deferred_followups=_deferred_media_followups,
                                ):
                                    messages.append(self._create_tool_message(
                                        tool_result_obj.function_name, tool_result,
                                        tool_result_obj.tool_call_id, is_ollama=False))

                            # Report any unparseable tool-call arguments so the
                            # model can re-emit them (never dispatched with {}).
                            for _err_msg in parse_error_messages:
                                messages.append(_err_msg)
                            # Pictures only after every tool reply of this round.
                            messages.extend(_deferred_media_followups)
                            _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                            # Safety: break after max_iter iterations
                            if iteration_count + 1 >= max_iterations:
                                self._last_stop_reason = "max_steps"
                                _inject_steering(messages)
                                final_response_text = self._finalise_on_limit(
                                    messages, response_text, temperature=temperature, agent_name=agent_name,
                                    **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'}
                                )
                                break

                            iteration_count += 1
                            response_text = ""
                            continue
                        else:
                            # No tool calls — we have a final answer
                            if _continuation.take(messages, response_text, self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated"):
                                self._last_stop_reason = "completed"
                                response_text = ""
                                continue
                            response_text = _continuation.stitch(response_text)
                            final_response_text = _unless_blank(response_text)
                            break

                    # ── Chat Completions path (unchanged) ───────────────────
                    # If reasoning_steps is True, do a single non-streaming call
                    if reasoning_steps:
                        resp = self._completion_with_retry(
                            **self._build_completion_params(
                                messages=messages,
                                temperature=temperature,
                                stream=False,  # force non-streaming
                                tools=formatted_tools,
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                            )
                        )
                        message = self._first_choice_message(resp)
                        reasoning_content = _message_reasoning(message)
                        response_text = _field(message, "content") or ""
                        final_response = resp
                        _final_llm_response = resp  # Store for token usage extraction
                        
                        # Emit StreamEvent for reasoning content if callback provided
                        if _emit and reasoning_content:
                            stream_callback(StreamEvent(
                                type=StreamEventType.DELTA_TEXT,
                                timestamp=time.perf_counter(),
                                content=reasoning_content,
                                is_reasoning=True
                            ))
                        # Emit StreamEvent for response content if callback provided
                        if _emit and response_text:
                            stream_callback(StreamEvent(
                                type=StreamEventType.DELTA_TEXT,
                                timestamp=time.perf_counter(),
                                content=response_text,
                                is_reasoning=False
                            ))
                        
                        # Trigger llm_end callback with metrics for debug output
                        llm_latency_ms = (time.time() - current_time) * 1000
                        
                        # Extract usage - handle both dict and ModelResponse object
                        tokens_in = 0
                        tokens_out = 0
                        if isinstance(final_response, dict):
                            usage = final_response.get("usage") or {}
                            tokens_in = usage.get("prompt_tokens", 0) or 0
                            tokens_out = usage.get("completion_tokens", 0) or 0
                        else:
                            # ModelResponse object
                            usage = getattr(final_response, 'usage', None)
                            if usage:
                                tokens_in = getattr(usage, 'prompt_tokens', 0) or 0
                                tokens_out = getattr(usage, 'completion_tokens', 0) or 0
                        
                        # Calculate cost using centralized module (lazy litellm import)
                        llm_cost = None
                        try:
                            from ._cost import calculate_cost
                            llm_cost = calculate_cost(final_response, model=self.model)
                        except Exception:
                            logger.debug("Cost calculation failed for %s; reporting no cost", self.model, exc_info=True)
                        
                        _get_display_functions()['execute_sync_callback'](
                            'llm_end',
                            model=self.model,
                            tokens_in=tokens_in,
                            tokens_out=tokens_out,
                            cost=llm_cost,
                            latency_ms=llm_latency_ms,
                            usage=usage,
                        )
                        
                        # Execute callbacks and display based on verbose setting
                        generation_time_val = time.time() - current_time
                        
                        # Optionally display reasoning if present
                        has_tool_calls = bool(_field(message, "tool_calls"))
                        if verbose and reasoning_content and not interaction_displayed:
                            _get_display_functions()['display_interaction'](
                                original_prompt,
                                f"Answer:\n{response_text}" if response_text else f"Reasoning:\n{reasoning_content}",
                                **({
                                    "_display_prefix": f"Reasoning:\n{reasoning_content}",
                                    "_callback_response": response_text,
                                    **({"_intermediate": True} if has_tool_calls else {}),
                                } if response_text else {"_intermediate": True}),
                                markdown=markdown,
                                generation_time=generation_time_val,
                                console=self.console,
                                agent_name=agent_name,
                                agent_role=agent_role,
                                agent_tools=agent_tools,
                                task_name=task_name,
                                task_description=task_description,
                                task_id=task_id
                            )
                            interaction_displayed = bool(response_text) and not has_tool_calls  # else the reply after the tools shows it
                            callback_executed = True
                        elif verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](
                                original_prompt,
                                response_text,
                                _intermediate=has_tool_calls,
                                markdown=markdown,
                                generation_time=generation_time_val,
                                console=self.console,
                                agent_name=agent_name,
                                agent_role=agent_role,
                                agent_tools=agent_tools,
                                task_name=task_name,
                                task_description=task_description,
                                task_id=task_id
                            )
                            interaction_displayed = not has_tool_calls
                            callback_executed = True
                        elif not callback_executed:
                            # Only execute callback if display_interaction hasn't been called (which would trigger callbacks internally)
                            _get_display_functions()['execute_sync_callback'](
                                'interaction',
                                message=original_prompt,
                                response=response_text,
                                markdown=markdown,
                                generation_time=generation_time_val,
                                agent_name=agent_name,
                                agent_role=agent_role,
                                agent_tools=agent_tools,
                                task_name=task_name,
                                task_description=task_description,
                                task_id=task_id
                            )
                            callback_executed = True
                    
                    # Otherwise do the existing streaming approach
                    else:
                        # Some adapters say that their provider cannot stream a reply that may
                        # call a tool. Then no display mode may stream: the call would be lost.
                        can_stream = not formatted_tools or self._supports_streaming_tools()
                        use_streaming = stream and can_stream

                        # Track whether fallback was successful to avoid duplicate API calls
                        fallback_completed = False
                        
                        if use_streaming:
                            # Streaming approach (with or without tools)
                            tool_calls = []
                            response_text = ""
                            streaming_success = False
                            _hide_text_tools = bool(formatted_tools and execute_tool_fn)
                            _json_answer = bool(output_json or output_pydantic)

                            def _emit_stream_text(text_piece: str) -> None:
                                nonlocal _first_token_emitted, _last_content_time
                                if _emit and text_piece:
                                    now = time.perf_counter()
                                    stream_callback(StreamEvent(
                                        type=(
                                            StreamEventType.FIRST_TOKEN
                                            if not _first_token_emitted
                                            else StreamEventType.DELTA_TEXT
                                        ),
                                        timestamp=now,
                                        content=text_piece,
                                    ))
                                    _first_token_emitted = True
                                    _last_content_time = now

                            # Wrap streaming with error handling for LiteLLM JSON parsing errors
                            try:
                                _text_buf = _TextToolStreamBuffer(_hide_text_tools, json_answer=_json_answer)
                                if verbose:
                                    # Verbose streaming: show display_generating during streaming
                                    with _get_live()(_get_display_functions()['display_generating']("", current_time), console=self.console, refresh_per_second=4) as live:
                                        for chunk in self._completion_with_retry(
                                            **self._build_completion_params(
                                                messages=messages,
                                                tools=formatted_tools,
                                                temperature=temperature,
                                                stream=True,
                                                output_json=output_json,
                                                output_pydantic=output_pydantic,
                                                **kwargs
                                            )
                                        ):
                                            self._record_stream_finish(chunk)
                                            if chunk and chunk.choices and chunk.choices[0].delta:
                                                delta = chunk.choices[0].delta
                                                response_text, tool_calls = self._process_stream_delta(
                                                    delta, response_text, tool_calls, formatted_tools
                                                )
                                                ready = _text_buf.feed(
                                                    getattr(delta, "content", None),
                                                    has_native_tool_calls=bool(tool_calls),
                                                )
                                                if ready:
                                                    _emit_stream_text(ready)
                                                    live.update(_get_display_functions()['display_generating'](_text_buf.emitted_text, current_time))
                                        tail = _text_buf.flush(
                                            response_text,
                                            has_native_tool_calls=bool(tool_calls),
                                            recover_fn=lambda: self._recover_text_tool_calls(response_text, formatted_tools),
                                        )
                                        if tail:
                                            _emit_stream_text(tail)
                                            live.update(_get_display_functions()['display_generating'](_text_buf.emitted_text, current_time))
                                else:
                                    # Non-verbose streaming: no display_generating during streaming
                                    for chunk in self._completion_with_retry(
                                        **self._build_completion_params(
                                            messages=messages,
                                            tools=formatted_tools,
                                            temperature=temperature,
                                            stream=True,
                                            output_json=output_json,
                                            output_pydantic=output_pydantic,
                                            **kwargs
                                        )
                                    ):
                                        self._record_stream_finish(chunk)
                                        if chunk and chunk.choices and chunk.choices[0].delta:
                                            delta = chunk.choices[0].delta
                                            response_text, tool_calls = self._process_stream_delta(
                                                delta, response_text, tool_calls, formatted_tools
                                            )
                                            ready = _text_buf.feed(
                                                getattr(delta, "content", None),
                                                has_native_tool_calls=bool(tool_calls),
                                            )
                                            if ready:
                                                _emit_stream_text(ready)
                                    tail = _text_buf.flush(
                                        response_text,
                                        has_native_tool_calls=bool(tool_calls),
                                        recover_fn=lambda: self._recover_text_tool_calls(response_text, formatted_tools),
                                    )
                                    if tail:
                                        _emit_stream_text(tail)
                                streaming_success = True
                            except Exception as streaming_error:
                                # Handle streaming errors with recovery logic
                                if self._is_streaming_error_recoverable(streaming_error):
                                    if verbose:
                                        logger.warning(f"Streaming error (recoverable): {streaming_error}")
                                        logger.warning("Falling back to non-streaming mode")
                                    # Immediately perform non-streaming fallback with actual API call
                                    try:
                                        if verbose:
                                            # When verbose=True, always use streaming for better UX
                                            with _get_live()(_get_display_functions()['display_generating']("", current_time), console=self.console, refresh_per_second=4, transient=True) as live:
                                                response_text = ""
                                                tool_calls = []
                                                _fb_buf = _TextToolStreamBuffer(_hide_text_tools, json_answer=_json_answer)
                                                # Use streaming when verbose for progressive display
                                                for chunk in self._completion_with_retry(
                                                    **self._build_completion_params(
                                                        messages=messages,
                                                        tools=formatted_tools,
                                                        temperature=temperature,
                                                        stream=True,  # Always stream when verbose=True
                                                        output_json=output_json,
                                                        output_pydantic=output_pydantic,
                                                        **kwargs
                                                    )
                                                ):
                                                    self._record_stream_finish(chunk)
                                                    if chunk and chunk.choices and chunk.choices[0].delta:
                                                        delta = chunk.choices[0].delta
                                                        response_text, tool_calls = self._process_stream_delta(
                                                            delta, response_text, tool_calls, formatted_tools
                                                        )
                                                        ready = _fb_buf.feed(
                                                            getattr(delta, "content", None),
                                                            has_native_tool_calls=bool(tool_calls),
                                                        )
                                                        if ready:
                                                            live.update(_get_display_functions()['display_generating'](_fb_buf.emitted_text, current_time))
                                                tail = _fb_buf.flush(
                                                    response_text,
                                                    has_native_tool_calls=bool(tool_calls),
                                                    recover_fn=lambda: self._recover_text_tool_calls(response_text, formatted_tools),
                                                )
                                                if tail:
                                                    live.update(_get_display_functions()['display_generating'](_fb_buf.emitted_text, current_time))
                                            
                                            # Clear the live display after completion
                                            self.console.print()
                                            
                                            # Create final response structure
                                            final_response = {
                                                "choices": [{
                                                    "message": {
                                                        "content": response_text,
                                                        "tool_calls": tool_calls if tool_calls else None
                                                    }
                                                }]
                                            }
                                        else:
                                            # For non-streaming + non-verbose: no display_generating (per user requirements)
                                            final_response = self._completion_with_retry(
                                                **self._build_completion_params(
                                                    messages=messages,
                                                    tools=formatted_tools,
                                                    temperature=temperature,
                                                    stream=False,
                                                    output_json=output_json,
                                                    output_pydantic=output_pydantic,
                                                    **kwargs
                                                )
                                            )
                                            _final_llm_response = final_response  # Store for token usage extraction
                                            # Handle None content from Gemini
                                            response_content = _field(self._first_choice_message(final_response), "content")
                                            response_text = response_content if response_content is not None else ""
                                            
                                        
                                        # Execute callbacks and display based on verbose setting
                                        if verbose and not interaction_displayed:
                                            # Display the complete response at once (this will trigger callbacks internally)
                                            _get_display_functions()['display_interaction'](
                                                original_prompt,
                                                response_text,
                                                markdown=markdown,
                                                generation_time=time.time() - current_time,
                                                console=self.console,
                                                agent_name=agent_name,
                                                agent_role=agent_role,
                                                agent_tools=agent_tools,
                                                task_name=task_name,
                                                task_description=task_description,
                                                task_id=task_id
                                            )
                                            interaction_displayed = True
                                            callback_executed = True
                                        elif not callback_executed:
                                            # Only execute callback if display_interaction hasn't been called
                                            _get_display_functions()['execute_sync_callback'](
                                                'interaction',
                                                message=original_prompt,
                                                response=response_text,
                                                markdown=markdown,
                                                generation_time=time.time() - current_time,
                                                agent_name=agent_name,
                                                agent_role=agent_role,
                                                agent_tools=agent_tools,
                                                task_name=task_name,
                                                task_description=task_description,
                                                task_id=task_id
                                            )
                                            callback_executed = True
                                        
                                        # Mark that fallback completed successfully
                                        fallback_completed = True
                                        streaming_success = False

                                    except (BudgetExceededError, _AgentRequestCancelled):
                                        raise
                                    except Exception as fallback_error:
                                        # If non-streaming also fails, create a graceful fallback with partial streaming data
                                        logger.warning(f"Non-streaming fallback also failed: {fallback_error}")
                                        logger.warning("Using partial streaming response data")
                                        response_text = response_text or ""
                                        # Create a mock response with whatever partial data we have
                                        final_response = {
                                            "choices": [{
                                                "message": {
                                                    "content": response_text,
                                                    "tool_calls": tool_calls if tool_calls else None
                                                }
                                            }]
                                        }
                                        fallback_completed = True
                                        streaming_success = False
                                else:
                                    # For non-recoverable errors, re-raise immediately
                                    logger.error(f"Non-recoverable streaming error: {streaming_error}")
                                    raise streaming_error
                            
                            if streaming_success:
                                # A continuation seam keeps even a part that is only spaces.
                                if not (self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated") and not _continuation.text:
                                    response_text = _unless_blank(response_text)
                                
                                # Execute callbacks after streaming completes (only if not verbose, since verbose will call display_interaction later)
                                if not verbose and not callback_executed:
                                    _get_display_functions()['execute_sync_callback'](
                                        'interaction',
                                        message=original_prompt,
                                        response=response_text,
                                        markdown=markdown,
                                        generation_time=time.time() - current_time,
                                        agent_name=agent_name,
                                        agent_role=agent_role,
                                        agent_tools=agent_tools,
                                        task_name=task_name,
                                        task_description=task_description,
                                        task_id=task_id
                                    )
                                    callback_executed = True

                                # Create a mock final_response with the captured data
                                final_response = {
                                    "choices": [{
                                        "message": {
                                            "content": response_text,
                                            "tool_calls": tool_calls if tool_calls else None
                                        }
                                    }]
                                }
                        
                        # Only execute non-streaming if we haven't used streaming AND fallback hasn't completed
                        if not use_streaming and not fallback_completed:
                            # Non-streaming approach (when tools require it, streaming is disabled, or streaming fallback)
                            if verbose and can_stream:
                                # When verbose=True, use streaming for better UX
                                with _get_live()(_get_display_functions()['display_generating']("", current_time), console=self.console, refresh_per_second=4, transient=True) as live:
                                    response_text = ""
                                    tool_calls = []
                                    _live_buf = _TextToolStreamBuffer(
                                        bool(formatted_tools and execute_tool_fn),
                                        json_answer=bool(output_json or output_pydantic),
                                    )
                                    # Use streaming when verbose for progressive display
                                    for chunk in self._completion_with_retry(
                                        **self._build_completion_params(
                                            messages=messages,
                                            tools=formatted_tools,
                                            temperature=temperature,
                                            stream=True,  # Always stream when verbose=True
                                            output_json=output_json,
                                            output_pydantic=output_pydantic,
                                            **kwargs
                                        )
                                    ):
                                        self._record_stream_finish(chunk)
                                        if chunk and chunk.choices and chunk.choices[0].delta:
                                            delta = chunk.choices[0].delta
                                            response_text, tool_calls = self._process_stream_delta(
                                                delta, response_text, tool_calls, formatted_tools
                                            )
                                            ready = _live_buf.feed(
                                                getattr(delta, "content", None),
                                                has_native_tool_calls=bool(tool_calls),
                                            )
                                            if ready:
                                                live.update(_get_display_functions()['display_generating'](_live_buf.emitted_text, current_time))
                                    tail = _live_buf.flush(
                                        response_text,
                                        has_native_tool_calls=bool(tool_calls),
                                        recover_fn=lambda: self._recover_text_tool_calls(response_text, formatted_tools),
                                    )
                                    if tail:
                                        live.update(_get_display_functions()['display_generating'](_live_buf.emitted_text, current_time))
                                
                                # Clear the live display after completion
                                self.console.print()
                                
                                # Create final response structure
                                final_response = {
                                    "choices": [{
                                        "message": {
                                            "content": response_text,
                                            "tool_calls": tool_calls if tool_calls else None
                                        }
                                    }]
                                }
                            else:
                                # Not verbose, or the provider cannot stream with tools
                                # When editor output is enabled, use silent streaming
                                # to capture intermediate text (OpenAI returns content:null
                                # on tool-call turns in non-streaming mode, but streaming
                                # delivers text tokens before tool call tokens).
                                _use_silent_stream = False
                                try:
                                    from ..output.editor import is_editor_output_enabled
                                    _use_silent_stream = can_stream and is_editor_output_enabled()
                                except Exception:
                                    logger.debug("Could not check editor output mode; streaming normally", exc_info=True)

                                if _use_silent_stream:
                                    # Silent streaming: no display, just accumulate
                                    response_text = ""
                                    tool_calls = []
                                    for chunk in self._completion_with_retry(
                                        **self._build_completion_params(
                                            messages=messages,
                                            tools=formatted_tools,
                                            temperature=temperature,
                                            stream=True,
                                            output_json=output_json,
                                            output_pydantic=output_pydantic,
                                            **kwargs
                                        )
                                    ):
                                        self._record_stream_finish(chunk)
                                        if chunk and chunk.choices and chunk.choices[0].delta:
                                            delta = chunk.choices[0].delta
                                            response_text, tool_calls = self._process_stream_delta(
                                                delta, response_text, tool_calls, formatted_tools
                                            )
                                    final_response = {
                                        "choices": [{
                                            "message": {
                                                "content": response_text,
                                                "tool_calls": tool_calls if tool_calls else None
                                            }
                                        }]
                                    }
                                else:
                                    # Standard non-streaming path
                                    final_response = self._completion_with_retry(
                                        **self._build_completion_params(
                                            messages=messages,
                                            tools=formatted_tools,
                                            temperature=temperature,
                                            stream=False,
                                            output_json=output_json,
                                            output_pydantic=output_pydantic,
                                            **kwargs
                                        )
                                    )
                                    _final_llm_response = final_response  # Store for token usage extraction
                                # Handle None content from Gemini
                                response_content = _field(self._first_choice_message(final_response), "content")
                                response_text = response_content if response_content is not None else ""
                                
                            
                            # Execute callbacks and display based on verbose setting
                            has_tool_calls = bool(_field(self._first_choice_message(final_response), "tool_calls"))
                            if verbose and not interaction_displayed:
                                # Display the complete response at once (this will trigger callbacks internally)
                                _get_display_functions()['display_interaction'](
                                    original_prompt,
                                    response_text,
                                    _intermediate=has_tool_calls,
                                    markdown=markdown,
                                    generation_time=time.time() - current_time,
                                    console=self.console,
                                    agent_name=agent_name,
                                    agent_role=agent_role,
                                    agent_tools=agent_tools,
                                    task_name=task_name,
                                    task_description=task_description,
                                    task_id=task_id
                                )
                                interaction_displayed = not has_tool_calls
                                callback_executed = True
                            elif not callback_executed:
                                # Only execute callback if display_interaction hasn't been called
                                _get_display_functions()['execute_sync_callback'](
                                    'interaction',
                                    message=original_prompt,
                                    response=response_text,
                                    markdown=markdown,
                                    generation_time=time.time() - current_time,
                                    agent_name=agent_name,
                                    agent_role=agent_role,
                                    agent_tools=agent_tools,
                                    task_name=task_name,
                                    task_description=task_description,
                                    task_id=task_id
                                )
                                callback_executed = True
                    
                    tool_calls = _field(self._first_choice_message(final_response), "tool_calls")
                    tool_calls = tool_calls or self._recover_text_tool_calls(response_text, formatted_tools)

                    # Force tool usage logic: if model ignores tools but should use them
                    _force = self._force_tool_usage_message(response_text, tool_calls, formatted_tools, iteration_count)
                    if _force is not None:
                        logger.debug(f"[OLLAMA_RELIABILITY] Force tool usage triggered. Adding prompt for tools: {self._get_tool_names_for_prompt(formatted_tools)}")
                        messages.append({
                            "role": "user",
                            "content": _force
                        })
                        iteration_count += 1
                        continue
                    
                    # Tool call repair logic: validate and repair malformed tool calls
                    _repair = self._tool_repair_message(tool_calls, formatted_tools)
                    if _repair is not None:
                        logger.debug(f"[OLLAMA_RELIABILITY] Tool call repair attempt {self._current_repair_count}/{self.max_tool_repairs}")
                        messages.append({
                            "role": "user",
                            "content": _repair
                        })
                        iteration_count += 1
                        tool_calls = None  # Clear invalid tool calls
                        continue
                    
                    # Reset repair count on successful tool call
                    self._current_repair_count = 0
                    
                    # Emit intermediate LLM narrative for display
                    # This fires for ALL responses with text, not just tool-call turns.
                    # Competitors (Gemini CLI, Codex, OpenCode) display this inline.
                    if response_text and response_text.strip():
                        _get_display_functions()['execute_sync_callback'](
                            'llm_content',
                            content=response_text.strip(),
                            agent_name=agent_name,
                        )

                    # Handle tool calls - Sequential tool calling logic
                    if tool_calls and execute_tool_fn:
                        self._release_tool_choice(kwargs)
                        # G2: Second cancel check immediately before dispatching
                        # tools so a /stop mid-iteration skips running them.
                        if _is_cancelled():
                            reason = _cancel_reason()
                            logger.debug(f"LLM tool loop cancelled before tool dispatch: {reason}")
                            return _prepare_return_value(f"Task interrupted: {reason}")
                        # Apply the cap BEFORE recording the assistant turn so every
                        # declared tool_call_id gets exactly one tool reply.
                        # Guardrail: Check tool call limit to prevent infinite loops
                        # Allow execution if we haven't reached the limit yet, but limit the batch size
                        if tool_call_count >= max_tool_calls_per_turn:
                            logger.warning(f"Tool call limit reached ({max_tool_calls_per_turn}). Stopping to prevent infinite loop.")
                            self._last_stop_reason = "max_steps"
                            if not (final_response_text and final_response_text.strip()):
                                final_response_text, final_response = self._answer_after_tool_limit(
                                    messages, max_tool_calls_per_turn, accumulated_tool_results, temperature, formatted_tools,
                                    dict(kwargs, output_json=output_json, output_pydantic=output_pydantic), agent_name=agent_name)
                                _final_llm_response = final_response or _final_llm_response
                                self._emit_tool_limit_answer(
                                    final_response_text, emit_events, stream_callback)
                            break
                        elif tool_call_count + len(tool_calls) > max_tool_calls_per_turn:
                            # Limit the batch to stay within the total limit
                            remaining_calls = max_tool_calls_per_turn - tool_call_count
                            tool_calls = tool_calls[:remaining_calls]
                            logger.warning(f"Limiting batch to {remaining_calls} tool calls to stay within limit of {max_tool_calls_per_turn}.")
                        
                        # Convert tool_calls to a serializable format for all providers
                        round_start = len(messages)
                        serializable_tool_calls = self._serialize_tool_calls(tool_calls)
                        # Check if this is Ollama provider
                        if self._is_ollama_provider():
                            # For Ollama, only include role and content
                            messages.append({
                                "role": "assistant",
                                "content": response_text
                            })
                        else:
                            # For other providers, include tool_calls
                            messages.append({
                                "role": "assistant",
                                "content": response_text,
                                "tool_calls": serializable_tool_calls,
                                **_reasoning_key(self.model, final_response["choices"][0]["message"]),
                            })
                        
                        should_continue = False
                        tool_results = []  # Store current iteration tool results
                        tool_result_mapping = {}  # Store function results by name for Ollama chaining
                        
                        # Collect media-bearing follow-up messages so they are
                        # flushed only AFTER every tool reply for this assistant
                        # turn, keeping all tool replies consecutive (provider contract).
                        _deferred_media_followups: List[Dict[str, Any]] = []
                        # Preserve keyword-only tool_call_id and the sync error payload.
                        def dispatch_tool(name, args, call_id, **kwargs):
                            try:
                                return execute_tool_fn(name, args, tool_call_id=call_id, **kwargs)
                            except ToolExecutionError:
                                raise
                            except Exception as error:
                                logger.warning(f"Tool '{name}' failed: {error}")
                                return {"error": _format_tool_error(error)}

                        if getattr(execute_tool_fn, "_accepts_durable_iteration", False):
                            dispatch_tool._accepts_durable_iteration = True

                        # Ollama can reference an earlier result in the same batch.
                        parallel_results = {}
                        tool_timeout_ms = getattr(self, "tool_timeout_ms", None)
                        if parallel_tool_calls and not self._is_ollama_provider():
                            batch = []
                            batch_indices = []
                            for index, call in enumerate(tool_calls):
                                name, args, call_id = self._extract_tool_call_info(call, False)
                                if self._tool_arguments_parse_failed(args):
                                    continue
                                batch.append(ToolCall(name, args, call_id, iteration_index=iteration_count))
                                batch_indices.append(index)
                            results = create_tool_call_executor(parallel=True).execute_batch(
                                batch, dispatch_tool, timeout_ms=tool_timeout_ms,
                                cancel_token=cancel_token,
                            )
                            parallel_results = dict(zip(batch_indices, results))

                        for index, tool_call in enumerate(tool_calls):
                            # Handle both object and dict access patterns
                            is_ollama = self._is_ollama_provider()
                            function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call, is_ollama)

                            if self._tool_arguments_parse_failed(arguments):
                                skipped_ids.add(tool_call_id)
                                # Do NOT dispatch with {}: surface a retryable error.
                                messages.append(self._tool_parse_error_message(function_name, tool_call_id))
                                continue

                            # First resolve any reference to a previous tool
                            # result, then filter unknown argument keys.
                            if is_ollama:
                                arguments = self._resolve_ollama_chained_args(
                                    arguments, tool_result_mapping, function_name, tools
                                )
                            # Validate and filter arguments for Ollama provider
                            if is_ollama and tools:
                                arguments = self._validate_and_filter_ollama_arguments(function_name, arguments, tools)

                            logger.debug(f"[TOOL_EXEC_DEBUG] About to execute tool {function_name} with args: {arguments}")
                            # A ToolExecutionError (a tool that raised, or a terminal
                            # framework decision such as a loop-guard HALT) ends the
                            # turn, same as the async path in execution_mixin.py.
                            # Any other unexpected failure here is reported back to
                            # the model instead of aborting the whole run.
                            try:
                                if index in parallel_results:
                                    self._track_tool_result(skipped_ids, parallel_results[index])
                                    tool_result = parallel_results[index].result
                                elif tool_timeout_ms and tool_timeout_ms > 0:
                                    executed = run_single_tool_call(
                                        ToolCall(function_name, arguments, tool_call_id,
                                                 is_ollama, iteration_count),
                                        dispatch_tool, timeout_ms=tool_timeout_ms,
                                        cancel_token=cancel_token,
                                    )
                                    self._track_tool_result(skipped_ids, executed)
                                    tool_result = executed.result
                                else:
                                    tool_result = self._unwrap_deferred_result(skipped_ids, execute_tool_fn(
                                        function_name,
                                        arguments,
                                        tool_call_id=tool_call_id,
                                        **_durable_iteration_kwargs(
                                            execute_tool_fn, iteration_count
                                        ),
                                    ), function_name, tool_call_id, arguments)
                            except ToolExecutionError:
                                raise
                            except Exception as tool_error:
                                logger.warning(f"Tool '{function_name}' failed: {tool_error}")
                                tool_result = self._unwrap_deferred_result(
                                    skipped_ids, {"error": _format_tool_error(tool_error)}, function_name, tool_call_id, arguments)
                            tool_call_count += 1  # Increment tool call counter for guardrails
                            logger.debug("[TOOL_EXEC_DEBUG] Tool execution result: %s (call #%s)", tool_result, tool_call_count)
                            tool_results.append(tool_result)  # Store the result
                            accumulated_tool_results.append(tool_result)  # Accumulate across iterations
                            
                            # For Ollama, store the result for potential chaining
                            if is_ollama and _ollama_tool_result_is_successful(tool_result):
                                self._record_ollama_tool_result(
                                    tool_result_mapping, function_name, tool_result
                                )

                            if verbose:
                                display_message = f"Agent {agent_name} called function '{function_name}' with arguments: {arguments}\n"
                                if tool_result is not None:
                                    display_message += f"Function returned: {tool_result}"
                                    logger.debug(f"[TOOL_EXEC_DEBUG] Display message with result: {display_message}")
                                else:
                                    display_message += "Function returned no output"
                                    logger.debug("[TOOL_EXEC_DEBUG] Tool returned no output")
                                
                                logger.debug(f"[TOOL_EXEC_DEBUG] About to display tool call with message: {display_message}")
                                _get_display_functions()['display_tool_call'](display_message, console=self.console, notify=False)
                            
                            # Always trigger callback for status output (even when verbose=False)
                            notify_tool_call(function_name, arguments, tool_result, agent_name=agent_name)
                                
                            # Check for multimodal tool results FIRST (including Ollama VLMs)
                            if self._try_append_multimodal_tool_result(
                                messages, tool_result, tool_call_id,
                                function_name=function_name,
                                deferred_followups=_deferred_media_followups,
                            ):
                                # Multimodal result (image/file) emitted as model-visible parts
                                pass
                            elif self._is_ollama_provider():
                                # For Ollama, use user role and format as natural language
                                messages.append(self._format_ollama_tool_result_message(function_name, tool_result))
                            else:
                                # For other providers, use tool role with tool_call_id
                                messages.append(self._create_tool_message(
                                    function_name, tool_result, tool_call_id, is_ollama=False))

                            # Check if we should continue (for tools like sequential thinking)
                            # This mimics the logic from agent.py lines 1004-1007
                            if function_name == "sequentialthinking" and arguments.get("nextThoughtNeeded", False):
                                should_continue = True

                        # Flush deferred media follow-ups after all tool replies
                        # for this turn have been appended (provider contract).
                        if _deferred_media_followups:
                            messages.extend(_deferred_media_followups)
                        _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                        # Continuations must still reach the budget finalizer on the last step.
                        if should_continue and iteration_count + 1 < max_iterations:
                            iteration_count += 1
                            continue

                        # For most providers (including Gemini), we need to continue the loop
                        # to get a final response that incorporates the tool results
                        # Only break if the response explicitly indicates completion
                        if response_text and len(response_text.strip()) > 50 and "final answer" in response_text.lower():
                            # LLM provided an explicit final answer, don't continue
                            final_response_text = _unless_blank(response_text)
                            break
                        
                        
                        # Special handling for Ollama to prevent infinite loops
                        # Only generate summary after multiple iterations to allow sequential execution
                        should_break, tool_summary_text, iteration_count = self._handle_ollama_sequential_logic(
                            iteration_count, accumulated_tool_results, response_text, messages
                        )
                        if should_break:
                            final_response_text = tool_summary_text
                            # Reset interaction_displayed to ensure final summary is shown
                            interaction_displayed = False
                            break
                        
                        # Safety check: prevent infinite loops for any provider
                        if iteration_count + 1 >= max_iterations:
                            self._last_stop_reason = "max_steps"
                            _inject_steering(messages)
                            final_response_text = self._finalise_on_limit(
                                messages, response_text, temperature=temperature, agent_name=agent_name,
                                **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'}
                            )
                            break
                        
                        # Otherwise, continue the loop to get final response with tool results
                        iteration_count += 1
                        # Clear response_text so we don't accidentally use the initial response
                        response_text = ""
                        continue
                    else:
                        # No tool calls, we're done with this iteration
                        
                        # Special early stopping logic for Ollama when tool results are available
                        # Ollama often provides empty responses after successful tool execution
                        if self._provider_adapter.handle_empty_response_with_tools({
                            'iteration_count': iteration_count,
                            'accumulated_tool_results': accumulated_tool_results,
                            'response_text': response_text or '',
                        }):
                            # Generate coherent response from tool results
                            tool_summary = self._generate_ollama_tool_summary(accumulated_tool_results, response_text)
                            if tool_summary:
                                final_response_text = tool_summary
                                # Reset interaction_displayed to ensure final summary is shown
                                interaction_displayed = False
                                break
                        
                        if _continuation.take(messages, response_text, self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated"):
                            self._last_stop_reason = "completed"
                            response_text = ""
                            continue
                        response_text = _continuation.stitch(response_text)
                        final_response_text = _unless_blank(response_text)
                        break
                        
                except _ResponsesEndpointMissing:
                    responses_missing = True  # repeat this step on Chat Completions
                except (LLMResponseError, ToolExecutionError, BudgetExceededError, _AgentRequestCancelled):
                    raise
                except Exception as e:
                    from .error_classifier import is_shutdown_error
                    (logger.debug if is_shutdown_error(e) else logger.error)(
                        f"Error in LLM iteration {iteration_count}: {e}")
                    # Don't swallow the failure and return an empty string as if
                    # the call succeeded. Re-raise as a distinguishable exception
                    # so the caller (e.g. Agent.chat) can surface the real error.
                    raise LLMResponseError(
                        f"LLM tool-calling loop failed at iteration {iteration_count}: {e}"
                    ) from e
                    
            # End of while loop - return final response
            if final_response_text:
                # Display the final response if verbose mode is enabled
                if verbose and not interaction_displayed:
                    generation_time_val = time.time() - start_time
                    _get_display_functions()['display_interaction'](
                        original_prompt,
                        final_response_text,
                        markdown=markdown,
                        generation_time=generation_time_val,
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                    interaction_displayed = True
                    callback_executed = True
                elif not callback_executed:
                    # Execute callback if not already done
                    _get_display_functions()['execute_sync_callback'](
                        'interaction',
                        message=original_prompt,
                        response=final_response_text,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                    callback_executed = True
                return _prepare_return_value(final_response_text)
            
            # No tool calls were made in this iteration, return the response
            generation_time_val = time.time() - start_time
            response_content = f"Reasoning:\n{stored_reasoning_content}\n\nAnswer:\n{response_text}" if stored_reasoning_content else response_text
            
            if verbose and not interaction_displayed:
                # If we have stored reasoning content from tool execution, display it
                if stored_reasoning_content:
                    _get_display_functions()['display_interaction'](
                        original_prompt,
                        f"Reasoning:\n{stored_reasoning_content}\n\nAnswer:\n{response_text}",
                        markdown=markdown,
                        generation_time=generation_time_val,
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                else:
                    _get_display_functions()['display_interaction'](
                        original_prompt,
                        response_text,
                        markdown=markdown,
                        generation_time=generation_time_val,
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                interaction_displayed = True
                callback_executed = True
            elif not callback_executed:
                # Only execute callback if display_interaction hasn't been called
                _get_display_functions()['execute_sync_callback'](
                    'interaction',
                    message=original_prompt,
                    response=response_content,
                    markdown=markdown,
                    generation_time=generation_time_val,
                    agent_name=agent_name,
                    agent_role=agent_role,
                    agent_tools=agent_tools,
                    task_name=task_name,
                    task_description=task_description,
                    task_id=task_id
                )
                callback_executed = True
            
            response_text = _unless_blank(response_text)
            
            # Return reasoning content if reasoning_steps is True and we have it
            if reasoning_steps and stored_reasoning_content:
                _bind_tool_turns(stored_reasoning_content, tool_turns)
                return stored_reasoning_content
            
            # Handle output formatting
            if output_json or output_pydantic:
                if verbose and not interaction_displayed:
                    _get_display_functions()['display_interaction'](original_prompt, response_text, markdown=markdown,
                                     generation_time=time.time() - start_time, console=self.console,
                                     agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                     task_name=task_name, task_description=task_description, task_id=task_id)
                    interaction_displayed = True
                    callback_executed = True
                elif not callback_executed:
                    # Only execute callback if display_interaction hasn't been called
                    _get_display_functions()['execute_sync_callback'](
                        'interaction',
                        message=original_prompt,
                        response=response_text,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                    callback_executed = True
                return _prepare_return_value(response_text)

            if not self_reflect:
                if verbose and not interaction_displayed:
                    _get_display_functions()['display_interaction'](original_prompt, response_text, markdown=markdown,
                                     generation_time=time.time() - start_time, console=self.console,
                                     agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                     task_name=task_name, task_description=task_description, task_id=task_id)
                    interaction_displayed = True
                    callback_executed = True
                elif not callback_executed:
                    # Only execute callback if display_interaction hasn't been called
                    _get_display_functions()['execute_sync_callback'](
                        'interaction',
                        message=original_prompt,
                        response=response_text,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                    callback_executed = True
                
                # Return reasoning content if reasoning_steps is True
                if reasoning_steps and stored_reasoning_content:
                    return _prepare_return_value(stored_reasoning_content)
                return _prepare_return_value(response_text)

            # Handle self-reflection loop
            while reflection_count < max_reflect:
                # Handle self-reflection
                reflection_prompt = f"""
Reflect on your previous response: '{response_text}'.
Identify any flaws, improvements, or actions.
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'.
                """
                
                reflection_messages = messages + [
                    {"role": "assistant", "content": response_text},
                    {"role": "user", "content": reflection_prompt}
                ]

                # If reasoning_steps is True, do a single non-streaming call to capture reasoning
                if reasoning_steps:
                    reflection_resp = self._completion_with_retry(
                        **self._build_completion_params(
                            messages=reflection_messages,
                            temperature=temperature,
                            stream=False,  # Force non-streaming
                            response_format={"type": "json_object"},
                            output_json=output_json,
                            output_pydantic=output_pydantic,
                            **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                        )
                    )
                    # Grab reflection text and optional reasoning
                    reasoning_content = _message_reasoning(reflection_resp["choices"][0]["message"])
                    reflection_text = reflection_resp["choices"][0]["message"]["content"]

                    # Optionally display reasoning if present
                    if verbose and reasoning_content:
                        _get_display_functions()['display_interaction'](
                            "Reflection reasoning:",
                            f"Reflection result:\n{reflection_text}",
                            _display_prefix=reasoning_content,
                            _intermediate=True,
                            markdown=markdown,
                            generation_time=time.time() - start_time,
                            console=self.console,
                            agent_name=agent_name,
                            agent_role=agent_role,
                            agent_tools=agent_tools,
                            task_name=task_name,
                            task_description=task_description,
                            task_id=task_id
                        )
                    elif verbose:
                        _get_display_functions()['display_interaction'](
                            "Self-reflection (non-streaming):",
                            reflection_text,
                            _intermediate=True,
                            markdown=markdown,
                            generation_time=time.time() - start_time,
                            console=self.console,
                            agent_name=agent_name,
                            agent_role=agent_role,
                            agent_tools=agent_tools,
                            task_name=task_name,
                            task_description=task_description,
                            task_id=task_id
                        )
                else:
                    # Existing streaming approach
                    if verbose:
                        with _get_live()(_get_display_functions()['display_generating']("", start_time), console=self.console, refresh_per_second=4) as live:
                            reflection_text = ""
                            for chunk in self._completion_with_retry(
                                **self._build_completion_params(
                                    messages=reflection_messages,
                                    temperature=temperature,
                                    stream=stream,
                                    response_format={"type": "json_object"},
                                    output_json=output_json,
                                    output_pydantic=output_pydantic,
                                    **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                                )
                            ):
                                if chunk and chunk.choices and chunk.choices[0].delta.content:
                                    content = chunk.choices[0].delta.content
                                    reflection_text += content
                                    live.update(_get_display_functions()['display_generating'](reflection_text, start_time))
                    else:
                        reflection_text = ""
                        for chunk in self._completion_with_retry(
                            **self._build_completion_params(
                                messages=reflection_messages,
                                temperature=temperature,
                                stream=stream,
                                response_format={"type": "json_object"},
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                            )
                        ):
                            if chunk and chunk.choices and chunk.choices[0].delta.content:
                                reflection_text += chunk.choices[0].delta.content

                try:
                    reflection_data = json.loads(reflection_text)
                    satisfactory = reflection_data.get("satisfactory", "no").lower() == "yes"

                    if verbose:
                        _get_display_functions()['display_self_reflection'](
                            f"Agent {agent_name} self reflection: reflection='{reflection_data['reflection']}' satisfactory='{reflection_data['satisfactory']}'",
                            console=self.console
                        )

                    if satisfactory and reflection_count >= min_reflect - 1:
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                             generation_time=time.time() - start_time, console=self.console,
                                             agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                             task_name=task_name, task_description=task_description, task_id=task_id)
                            interaction_displayed = True
                        return _prepare_return_value(response_text)

                    if reflection_count >= max_reflect - 1:
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                             generation_time=time.time() - start_time, console=self.console,
                                             agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                             task_name=task_name, task_description=task_description, task_id=task_id)
                            interaction_displayed = True
                        return _prepare_return_value(response_text)

                    reflection_count += 1
                    messages.extend([
                        {"role": "assistant", "content": response_text},
                        {"role": "user", "content": reflection_prompt},
                        {"role": "assistant", "content": reflection_text},
                        {"role": "user", "content": "Now regenerate your response using the reflection you made"}
                    ])
                    
                    # Get new response after reflection
                    if verbose:
                        with _get_live()(_get_display_functions()['display_generating']("", time.time()), console=self.console, refresh_per_second=4) as live:
                            response_text = ""
                            for chunk in self._completion_with_retry(
                                **self._build_completion_params(
                                    messages=messages,
                                    temperature=temperature,
                                    stream=True,
                                    tools=formatted_tools,
                                    output_json=output_json,
                                    output_pydantic=output_pydantic,
                                    **kwargs
                                )
                            ):
                                if chunk and chunk.choices and chunk.choices[0].delta.content:
                                    content = chunk.choices[0].delta.content
                                    response_text += content
                                    live.update(_get_display_functions()['display_generating'](response_text, time.time()))
                    else:
                        response_text = ""
                        for chunk in self._completion_with_retry(
                            **self._build_completion_params(
                                messages=messages,
                                temperature=temperature,
                                stream=True,
                                tools=formatted_tools,
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **kwargs
                            )
                        ):
                            if chunk and chunk.choices and chunk.choices[0].delta.content:
                                response_text += chunk.choices[0].delta.content
                    
                    response_text = _unless_blank(response_text)
                    continue

                except json.JSONDecodeError:
                    reflection_count += 1
                    if reflection_count >= max_reflect:
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                             generation_time=time.time() - start_time, console=self.console,
                                             agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                             task_name=task_name, task_description=task_description, task_id=task_id)
                            interaction_displayed = True
                        return _prepare_return_value(response_text)
                    continue
                except (BudgetExceededError, _AgentRequestCancelled):
                    raise
                except Exception as e:
                    _get_display_functions()['display_error'](f"Error in LLM response: {str(e)}")
                    return None
            
            # If we've exhausted reflection attempts
            if verbose and not interaction_displayed:
                _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                 generation_time=time.time() - start_time, console=self.console,
                                 task_name=task_name, task_description=task_description, task_id=task_id)
                interaction_displayed = True
            return _prepare_return_value(response_text)

        except _AgentRequestCancelled as cancelled:
            return _prepare_return_value(f"Task interrupted: {cancelled}")
        except Exception as error:
            if isinstance(error, ToolExecutionError):
                self._keep_tool_turns(error, tool_turns, messages, skipped_ids)
            _get_display_functions()['display_error'](f"Error in get_response: {str(error)}")
            raise

        # Log completion time if in debug mode
        if get_logger().getEffectiveLevel() == logging.DEBUG:
            total_time = time.time() - start_time
            logger.debug(f"get_response completed in {total_time:.2f} seconds")

    def _prepare_prompt(self, prompt, system_prompt=None, chat_history=None):
        """The prompt a streamed turn sends; called once, when the stream is first read. A subclass may add to it."""
        return prompt

    def _check_bound_budget(self, messages, max_tokens=None):
        """Check the owning Agent's pre-request budget estimate before a continuation."""
        sink = _usage_sink.get()
        if sink is None or sink[0] is not self:
            return
        from ..agent.chat_mixin import _turn_loop_guard
        slot = _turn_loop_guard.get()
        agent = slot[0] if slot else None
        check = getattr(agent, "_check_budget_before_request", None)
        if check is not None:
            model = None if self is getattr(agent, "llm_instance", None) else self.model
            check(messages, model=model, max_tokens=max_tokens)

    def _stream_reply(self, stream, formatted_tools, on_text, on_finish, verbose=False, hide_calls=None, typed=False):
        """Yield the text of one streamed reply as it arrives; return ``(text, tool_calls)``.

        ``on_text()`` is called before each piece of text goes out: after it, a failure must not
        lead to a second request. ``on_finish(chunk)`` gets each chunk that carries a finish reason.
        ``hide_calls(text)`` tells where a tool call written as text may start: the rest waits for
        the end, and the call itself is not yielded. With ``typed`` the whole text waits, and is
        not yielded when the reply calls a tool: only the last reply is the typed answer.
        """
        response_text, tool_calls, consecutive_errors, max_errors = "", [], 0, 3
        waiting = ""
        try:
            for chunk in stream:
                try:
                    if chunk and chunk.choices and getattr(chunk.choices[0], "finish_reason", None):
                        on_finish(chunk)
                    if chunk and chunk.choices and chunk.choices[0].delta:
                        delta = chunk.choices[0].delta
                        response_text, tool_calls = self._process_stream_delta(
                            delta, response_text, tool_calls, formatted_tools)
                        if delta.content:
                            waiting += delta.content
                            ready = (0 if typed else len(waiting) if hide_calls is None or tool_calls
                                     else hide_calls(waiting))
                            if ready:
                                on_text()
                                text, waiting = waiting[:ready], waiting[ready:]
                                yield text
                    consecutive_errors = 0
                except Exception as chunk_error:
                    consecutive_errors += 1
                    if verbose:
                        logger.warning(f"Chunk processing error ({consecutive_errors}/{max_errors}): {chunk_error}")
                    if not self._is_streaming_error_recoverable(chunk_error):
                        logger.error(f"Non-recoverable streaming error: {chunk_error}")
                        raise
                    # Skip a malformed chunk, but not a whole stream of them.
                    if consecutive_errors >= max_errors:
                        logger.warning(f"Too many consecutive streaming errors ({consecutive_errors}), falling back to non-streaming mode")
                        raise Exception(f"Streaming failed with {consecutive_errors} consecutive errors") from chunk_error
        except (BudgetExceededError, _AgentRequestCancelled):
            raise
        except Exception as iterator_error:
            # LiteLLM can fail to parse a chunk while the stream is being read.
            if self._is_streaming_error_recoverable(iterator_error):
                if verbose:
                    logger.warning(f"Stream iterator error detected (recoverable): {iterator_error}")
                raise Exception("Stream iteration failed with recoverable error, falling back to non-streaming") from iterator_error
            logger.error(f"Non-recoverable stream iterator error: {iterator_error}")
            raise
        finally:
            self._close_sync_stream(stream)
        if typed and (tool_calls or self._recover_text_tool_calls(response_text, formatted_tools)):
            waiting = ""
        if waiting:
            if not tool_calls and self._recover_text_tool_calls(response_text, formatted_tools):
                from .adapters import _text_without_tool_calls
                sent, kept = response_text[:-len(waiting)].lstrip(), _text_without_tool_calls(response_text)
                waiting = kept[len(sent):] if kept.startswith(sent) else ""
            if waiting:
                on_text()
                yield waiting
        return response_text, tool_calls

    @_obey_passed_token
    def get_response_stream(
        self,
        prompt: Union[str, List[Dict]],
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Any]] = None,
        output_json: Optional[BaseModel] = None,
        output_pydantic: Optional[BaseModel] = None,
        verbose: bool = False,  # Default to non-verbose for streaming
        markdown: bool = True,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        agent_tools: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        task_description: Optional[str] = None,
        task_id: Optional[str] = None,
        execute_tool_fn: Optional[Callable] = None,
        parallel_tool_calls: bool = False,  # Gap 2: Enable parallel tool execution
        max_tool_calls_per_turn: int = 10,  # Loop guardrails
        **kwargs
    ):
        """Generator that yields real-time response chunks from the LLM.
        
        This method provides true streaming by yielding content chunks as they
        are received from the underlying LLM, enabling real-time display of
        responses without waiting for the complete response.
        
        Args:
            prompt: The prompt to send to the LLM
            system_prompt: Optional system prompt
            chat_history: Optional chat history
            temperature: Sampling temperature
            tools: Optional list of tools for function calling
            output_json: Optional JSON schema for structured output
            output_pydantic: Optional Pydantic model for structured output
            verbose: Whether to enable verbose logging (default False for streaming)
            markdown: Whether to enable markdown processing
            agent_name: Optional agent name for logging
            agent_role: Optional agent role for logging
            agent_tools: Optional list of agent tools for logging
            task_name: Optional task name for logging
            task_description: Optional task description for logging
            task_id: Optional task ID for logging
            execute_tool_fn: Optional function for executing tools
            parallel_tool_calls: If True, execute batched LLM tool calls in parallel (default False)
            **kwargs: Additional parameters
            
        Yields:
            str: Individual content chunks as they are received from the LLM
            
        Raises:
            Exception: If streaming fails or LLM call encounters an error
        """
        if (tools and getattr(self, "web_search", None) and self._should_use_responses_api(kwargs)
                and self._supports_web_search()):
            # With tools this stream uses Chat Completions, where these models have no
            # web search. get_response() runs the tool loop over the Responses API.
            stream_turns = kwargs.pop("_tool_turns", None)
            kwargs.pop("emit_events", None)
            caller_callback = kwargs.pop("stream_callback", None)
            said = []  # also what the model writes before a tool call

            def collect(event):
                if caller_callback is not None:
                    caller_callback(event)
                if event.type.value == "delta_text" and event.content and not event.is_reasoning:
                    said.append(event.content)

            with _capture_tool_turns(enabled=stream_turns is not None) as captured:
                answer = self.get_response(
                    prompt, system_prompt=system_prompt, chat_history=chat_history, temperature=temperature,
                    tools=tools, output_json=output_json, output_pydantic=output_pydantic, verbose=verbose,
                    markdown=markdown, agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                    task_name=task_name, task_description=task_description, task_id=task_id,
                    execute_tool_fn=execute_tool_fn, parallel_tool_calls=parallel_tool_calls,
                    max_tool_calls_per_turn=max_tool_calls_per_turn, stream=False,
                    stream_callback=collect, emit_events=True, **kwargs)
            if stream_turns is not None:
                stream_turns.extend(_tool_turns_for_response(captured, answer))
            spoken = "".join(said)
            if answer and answer.strip() not in spoken:
                spoken += answer  # one that no event carried, e.g. at the step limit
            if spoken:
                yield spoken
            return

        # Extract the optional cancel token before building completion params
        # so it is forwarded to the tool batch executor (not leaked to litellm).
        cancel_token = kwargs.pop("cancel_token", None)
        tool_turns = kwargs.pop("_tool_turns", None)
        skipped_ids = set()
        steering_drain = kwargs.pop("steering_drain", None)
        _steering_notes, _inject_steering = _steering_capture(steering_drain, tool_turns)
        max_iterations = kwargs.pop("max_iterations", getattr(self, "max_iter", 20))
        output_continuation = kwargs.pop("output_continuation", True)
        self._last_stop_reason = "completed"  # not the previous turn's
        from ._continuation import OutputContinuation, continue_cut_stream, is_cut, is_structured
        from .error_classifier import _extract_status_code, is_replay_unsafe_chain
        _continuation = OutputContinuation(
            False if output_json or output_pydantic or is_structured(
                kwargs.get("response_format") or getattr(self, "response_format", None))
            else output_continuation)

        def _stream_is_cancelled() -> bool:
            return cancel_token is not None and getattr(
                cancel_token, "is_set", lambda: False)()

        def _stream_cancel_reason() -> str:
            return getattr(cancel_token, "reason", None) or "user"

        def _answer_at_cap(results):
            if _stream_is_cancelled():
                return f"Task interrupted: {_stream_cancel_reason()}"
            try:
                answer, _ = self._answer_after_tool_limit(
                    messages, max_tool_calls_per_turn, results, temperature, formatted_tools,
                    dict(kwargs, output_json=output_json, output_pydantic=output_pydantic), agent_name=agent_name)
            except _AgentRequestCancelled as cancelled:
                return f"Task interrupted: {cancelled}"
            self._last_stop_reason = "max_steps"
            return answer

        messages = []  # for an error before they are built
        try:
            import litellm
            
            prompt = self._prepare_prompt(prompt, system_prompt, chat_history)
            formatted_tools = self._format_tools_for_litellm(tools)
            # Build messages using existing logic
            messages, original_prompt = self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt,
                chat_history=self._request_history(chat_history, kwargs),
                output_json=output_json,
                output_pydantic=output_pydantic,
                tools=formatted_tools,
            )
            
            # Determine if we should use streaming based on tool support
            use_streaming = True
            if formatted_tools and not self._supports_streaming_tools():
                # Provider doesn't support streaming with tools, fall back to non-streaming
                use_streaming = False
                
            if _steering_notes:
                messages.extend(_steering_notes)
                if tool_turns is not None:
                    tool_turns.extend(_steering_notes)
            _inject_steering(messages)
            self._notify_llm_start(agent_name)
            single = False
            if use_streaming:
                # Real-time streaming approach with tool call support
                stream_committed = False

                def _commit_stream():
                    nonlocal stream_committed
                    stream_committed = True

                try:
                    ollama_tool_result_mapping: Dict[str, Any] = {}

                    # Responses API models stream over the Responses API, as
                    # get_response() does (F-05). Tool turns keep the Chat
                    # Completions stream below, which runs the tool loop.
                    if self._should_use_responses_api(kwargs) and not formatted_tools:
                        while True:
                            if _continuation.text:
                                self._check_bound_budget(
                                    messages,
                                    max_tokens=kwargs.get("max_tokens", getattr(self, "max_tokens", None)),
                                )
                            responses_params = self._build_responses_params(
                                messages=messages,
                                temperature=temperature,
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'},
                            )
                            _part_shown = []

                            def _on_text():
                                _part_shown.append(True)
                                _commit_stream()

                            try:
                                _responses_text, _, _responses_final = yield from self._stream_responses_api_events(
                                    responses_params, verbose=verbose, on_text_delta=_on_text)
                            except _ResponsesEndpointMissing:
                                break  # no text was sent: use the Chat Completions stream below
                            except (BudgetExceededError, InterruptedError):
                                raise
                            except Exception as e:
                                # A stream lost midway is not a cut answer, as on the other routes.
                                if not _continuation.text or _part_shown:
                                    raise
                                logger.warning("Could not continue the cut answer: %s", e)
                                self._last_stop_reason = "length_truncated"
                                _responses_text, _responses_final = "", None
                            if _responses_final is not None:
                                self._track_token_usage(_responses_final, self.model)
                            if _continuation.take(
                                    messages, _responses_text, self._last_stop_reason == "length_truncated"):
                                self._last_stop_reason = "completed"
                                continue
                            _responses_text = _continuation.stitch(_responses_text)
                            if _responses_text and _responses_text.strip():
                                _get_display_functions()['execute_sync_callback'](
                                    'llm_content', content=_responses_text.strip(), agent_name=agent_name)
                            return
                    
                    def _open_stream(stream_messages, stream=True):
                        return self._completion_with_retry(
                            **self._build_completion_params(
                                messages=stream_messages,
                                tools=formatted_tools,
                                temperature=temperature,
                                stream=stream,
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **kwargs
                            )
                        )

                    def _continue_stream(stream_messages):
                        nonlocal _finish_chunk
                        self._check_bound_budget(
                            stream_messages,
                            max_tokens=kwargs.get("max_tokens", getattr(self, "max_tokens", None)),
                        )
                        try:
                            next_part = _open_stream(stream_messages)
                        except (BudgetExceededError, InterruptedError):
                            raise
                        except Exception as e:  # the first part has been shown: keep it
                            logger.warning("Could not continue the cut answer: %s", e)
                            return None
                        prev_finish = _finish_chunk
                        _finish_chunk = None  # each part reports its own end

                        def _read_part():
                            nonlocal _finish_chunk
                            try:
                                for chunk in next_part:
                                    yield chunk
                            except (BudgetExceededError, InterruptedError):
                                raise
                            except Exception as e:  # partial text already shown: keep it
                                logger.warning("Could not continue the cut answer: %s", e)
                                _continuation.remaining = 0
                                if _finish_chunk is None:
                                    _finish_chunk = prev_finish
                            finally:
                                self._close_sync_stream(next_part)

                        return _read_part()

                    def _note_finish(chunk):
                        nonlocal _finish_chunk
                        _finish_chunk = chunk

                    from .adapters import _possible_call_at, _text_without_tool_calls
                    json_answer = output_json or output_pydantic

                    def _make_hide_calls(sent_flag):
                        if not (formatted_tools and execute_tool_fn):
                            return None

                        def _hide_calls(text):
                            # A reply that is JSON as a whole can be a call too, unless JSON was asked for.
                            if not json_answer and not sent_flag() and text.lstrip()[:1] in ("{", "["):
                                return 0
                            return _possible_call_at(text)

                        return _hide_calls

                    _typed = bool((output_json or output_pydantic) and formatted_tools and execute_tool_fn)

                    def _calls_in_text(text):
                        return execute_tool_fn and self._recover_text_tool_calls(text, formatted_tools)

                    _finish_chunk = None
                    stream_iterator = continue_cut_stream(
                        _open_stream(messages), messages, _continuation, _continue_stream, self._close_sync_stream,
                        _calls_in_text)

                    response_text, tool_calls = yield from self._stream_reply(
                        stream_iterator, formatted_tools, _commit_stream, _note_finish, verbose,
                        hide_calls=_make_hide_calls(lambda: stream_committed), typed=_typed)
                    if not tool_calls:  # a tool round is not the end of the turn
                        self._record_stream_finish(_finish_chunk)

                    # Emit intermediate LLM narrative for display
                    # (parity with non-streaming path above)
                    if response_text and response_text.strip():
                        _get_display_functions()['execute_sync_callback'](
                            'llm_content',
                            content=response_text.strip(),
                            agent_name=agent_name,
                        )

                    # After streaming completes, handle tool calls if present
                    tool_calls = tool_calls or self._recover_text_tool_calls(response_text, formatted_tools)
                    if tool_calls and execute_tool_fn:
                        self._release_tool_choice(kwargs)
                        # Guardrail: Check tool call limit to prevent infinite loops
                        if max_tool_calls_per_turn <= 0:
                            logger.warning(f"Tool call limit reached ({max_tool_calls_per_turn}). Stopping to prevent infinite loop.")
                            yield _answer_at_cap([])
                            return
                        reasoning = _reasoning_key(self.model, None, tool_calls)
                        tool_calls, _ = split_at_tool_limit(tool_calls, max_tool_calls_per_turn, 0)
                        
                        # Add assistant message with tool calls to conversation
                        round_start = len(messages)
                        if self._is_ollama_provider():
                            messages.append({
                                "role": "assistant",
                                "content": response_text
                            })
                        else:
                            serializable_tool_calls = self._serialize_tool_calls(tool_calls)
                            messages.append({
                                "role": "assistant",
                                "content": response_text,
                                "tool_calls": serializable_tool_calls,
                                **reasoning,
                            })
                        
                        # Execute tool calls using ToolCallExecutor (Gap 2: parallel or sequential)
                        is_ollama = self._is_ollama_provider()
                        last_tool_call_fingerprint = self._tool_call_fingerprint(tool_calls, is_ollama)
                        last_prose = response_text
                        last_round_invalid_tool = self._has_invalid_stream_tool_call(
                            tool_calls, formatted_tools, is_ollama
                        )
                        tool_calls_batch = []
                        parse_error_messages = []
                        
                        # Prepare batch of ToolCall objects
                        for tool_call in tool_calls:
                            function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call, is_ollama)
                            if self._tool_arguments_parse_failed(arguments):
                                skipped_ids.add(tool_call_id)
                                # Do NOT dispatch with {}: surface a retryable error.
                                parse_error_messages.append(
                                    self._tool_parse_error_message(function_name, tool_call_id)
                                )
                                continue
                            # Resolve any same-turn result reference first.
                            if is_ollama:
                                arguments = self._resolve_ollama_chained_args(
                                    arguments, ollama_tool_result_mapping, function_name, tools
                                )
                            # Validate and filter before dispatch. Nothing has
                            # been yielded yet, so streaming consumers remain
                            # framed even when a weak model emits extra keys.
                            if is_ollama and tools:
                                arguments = self._validate_and_filter_ollama_arguments(
                                    function_name, arguments, tools)
                            tool_calls_batch.append(ToolCall(
                                function_name=function_name,
                                arguments=arguments, 
                                tool_call_id=tool_call_id,
                                is_ollama=is_ollama,
                                iteration_index=0,
                            ))
                        
                        # Create appropriate executor based on parallel_tool_calls setting
                        executor = create_tool_call_executor(parallel=parallel_tool_calls)
                        
                        # Execute batch and add results to conversation
                        # (forward optional per-tool timeout)
                        # ``time`` is re-imported locally further down this
                        # function, which makes the module-level name unbound
                        # here; use a distinct alias.
                        from time import perf_counter as _perf_counter
                        _batch_started = _perf_counter()
                        if tool_calls_batch or parse_error_messages:
                            _commit_stream()
                        if is_ollama and not parallel_tool_calls:
                            # Ollama models commonly emit a later call whose
                            # argument is the name of an earlier call. Execute
                            # these calls one at a time so each result can be
                            # resolved before the next dispatch.
                            tool_results = []
                            for _tool_call in tool_calls_batch:
                                _tool_call.arguments = self._resolve_ollama_chained_args(
                                    _tool_call.arguments, ollama_tool_result_mapping,
                                    _tool_call.function_name, tools
                                )
                                # The batch-preparation filter above has
                                # already removed unknown keys. Re-validate
                                # after substitution so dependent values follow
                                # the same signature contract as other paths.
                                _tool_call.arguments = self._filter_ollama_dispatch_arguments(
                                    _tool_call.function_name,
                                    _tool_call.arguments,
                                    tools,
                                )
                                _result = executor.execute_batch(
                                    [_tool_call], execute_tool_fn,
                                    timeout_ms=self.tool_timeout_ms,
                                    cancel_token=cancel_token,
                                )
                                tool_results.extend(_result)
                                if _result and _result[0].error is None:
                                    self._record_ollama_tool_result(
                                        ollama_tool_result_mapping,
                                        _tool_call.function_name,
                                        _result[0].result,
                                    )
                        else:
                            tool_results = executor.execute_batch(
                                tool_calls_batch, execute_tool_fn,
                                timeout_ms=self.tool_timeout_ms,
                                cancel_token=cancel_token,
                            )
                            if is_ollama:
                                for _tool_call, _result in zip(
                                    tool_calls_batch, tool_results
                                ):
                                    if _result.error is None:
                                        self._record_ollama_tool_result(
                                            ollama_tool_result_mapping,
                                            _tool_call.function_name,
                                            _result.result,
                                        )
                        _batch_elapsed = _perf_counter() - _batch_started
                        
                        _deferred_media_followups: List[Dict[str, Any]] = []
                        for tool_result in tool_results:
                            # Register any deferred handle so its eventual
                            # background result is re-injected, not lost.
                            self._track_tool_result(skipped_ids, tool_result)
                            # Fire the 'tool_call' display callback exactly as
                            # the non-streaming loop does, so streaming UIs
                            # see tool activity (Issue #4716).
                            notify_tool_call(
                                tool_result.function_name, tool_result.arguments, tool_result.result, agent_name=agent_name,
                                success=tool_result.error is None,
                                # Only the batch is timed; per-tool timing
                                # is not available from the executor.
                                elapsed_time=_batch_elapsed if len(tool_results) == 1 else None,
                            )
                            if tool_result.error is None and self._try_append_multimodal_tool_result(
                                messages,
                                tool_result.result,
                                tool_result.tool_call_id,
                                function_name=tool_result.function_name,
                                deferred_followups=_deferred_media_followups,
                            ):
                                # Multimodal result (image/file) emitted as model-visible parts
                                pass
                            else:
                                tool_message = self._create_tool_message(
                                    tool_result.function_name,
                                    tool_result.result,
                                    tool_result.tool_call_id,
                                    tool_result.is_ollama,
                                )
                                messages.append(tool_message)

                        # Report any unparseable tool-call arguments so the
                        # model can re-emit them (never dispatched with {}).
                        for _err_msg in parse_error_messages:
                            messages.append(_err_msg)

                        # Flush deferred media follow-ups after all tool replies
                        # for this turn have been appended (provider contract).
                        if _deferred_media_followups:
                            messages.extend(_deferred_media_followups)
                        _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                        # A cancellation may arrive while the tool batch is
                        # running.  The executor returns promptly with
                        # cancellation results, but must not trigger another
                        # model request for a turn the caller has already
                        # stopped (Issue #5073).
                        if _stream_is_cancelled():
                            self._cancel_loop_precompute()
                            reason = _stream_cancel_reason()
                            logger.debug(
                                "Streaming LLM cancelled before follow-up: %s",
                                reason,
                            )
                            yield f"Task interrupted: {reason}"
                            return
                         
                        # Trim the conversation before the follow-up request so
                        # the stream loop bounds its context like the sync and
                        # async loops do (each tool turn appends an assistant
                        # message plus one tool reply per call).
                        messages = self._manage_context_in_loop(messages, cancel_token=cancel_token)

                        # Continue conversation after tool execution. The model
                        # may answer the follow-up with *another* tool call (any
                        # multi-step task): the previous single-shot follow-up
                        # only read `content`, so that second call was silently
                        # dropped, nothing was executed, and nothing was yielded.
                        # Loop the follow-up, executing any further tool calls,
                        # until the model returns plain content -- matching the
                        # sync/async non-streaming loops. Each follow-up is
                        # streamed like the first request, with the same schema.
                        _hide_calls = _make_hide_calls(lambda: bool(follow_sent))

                        try:
                            follow_up_iterations = 0
                            # The guardrail must bound the *total* tools executed
                            # across every follow-up batch, not each batch alone;
                            # otherwise several sub-limit batches together run more
                            # (repeated side-effecting) calls than configured. Seed
                            # with the first streamed batch already executed above.
                            total_tool_calls_executed = len(tool_calls)
                            while True:
                                follow_up_iterations += 1
                                if _stream_is_cancelled():
                                    self._cancel_loop_precompute()
                                    yield f"Task interrupted: {_stream_cancel_reason()}"
                                    return
                                if _inject_steering(messages):
                                    last_tool_call_fingerprint = last_prose = None
                                # The streamed request already ran one round.
                                if follow_up_iterations >= max_iterations:
                                    logger.warning(
                                        f"Tool round limit reached ({max_iterations}) on the streaming path.")
                                    self._last_stop_reason = "max_steps"
                                    yield self._finalise_on_limit(
                                        messages, "", temperature=temperature, agent_name=agent_name, **kwargs)
                                    break
                                self._last_stop_reason = "completed"  # not that of a turn a tool ran meanwhile
                                self._notify_llm_start(agent_name)

                                _finish_chunk, follow_message, follow_sent = None, None, []
                                try:
                                    follow_content, follow_tool_calls = yield from self._stream_reply(
                                        continue_cut_stream(
                                            _open_stream(messages), messages, _continuation, _continue_stream,
                                            self._close_sync_stream, _calls_in_text),
                                        formatted_tools, lambda: follow_sent.append(True), _note_finish, verbose,
                                        hide_calls=_hide_calls, typed=_typed)
                                except (BudgetExceededError, _AgentRequestCancelled):
                                    raise
                                except Exception as stream_error:
                                    # A reply lost before any of its text went out is asked for once
                                    # more, without streaming. A failed request has had its retries, but
                                    # after a 400 or 422 the server may only refuse the stream -- except
                                    # when the preceding round had an undeclared/invalid tool call, where
                                    # replaying the same history without streaming sends an extra wasted
                                    # request that fails the same way.
                                    if (follow_sent or is_hook_failure(stream_error)
                                            or (getattr(stream_error, "_praisonai_request_failed", None)
                                                and not (not last_round_invalid_tool
                                                         and stream_error._praisonai_request_failed == "stream"
                                                         and _extract_status_code(stream_error) in (400, 422)))
                                            or is_replay_unsafe_chain(stream_error)):
                                        raise
                                    logger.warning(
                                        "Reading the streamed follow-up failed, asking again without streaming: %s",
                                        stream_error)
                                    follow_up_response = _open_stream(messages, stream=False)
                                    if not (follow_up_response and follow_up_response.choices):
                                        raise LLMResponseError("The model server returned no choices.") from stream_error
                                    follow_message = follow_up_response.choices[0].message
                                    follow_content = getattr(follow_message, "content", None)
                                    follow_tool_calls = getattr(follow_message, "tool_calls", None)
                                    _finish_chunk = follow_up_response
                                    if follow_content:
                                        prose = follow_content
                                        if not follow_tool_calls and self._recover_text_tool_calls(
                                                follow_content, formatted_tools):
                                            prose = "" if _typed else _text_without_tool_calls(follow_content)
                                        if prose and not (_typed and follow_tool_calls):
                                            yield prose
                                if execute_tool_fn and not follow_tool_calls:
                                    follow_tool_calls = self._recover_text_tool_calls(follow_content, formatted_tools)

                                # Terminal turn: no further tool calls. Its text
                                # went out while it arrived.
                                if not (follow_tool_calls and execute_tool_fn):
                                    if follow_message is not None and _continuation.take(
                                        messages, follow_content, is_cut(_finish_chunk)
                                    ):
                                        self._check_bound_budget(
                                            messages,
                                            max_tokens=kwargs.get("max_tokens", getattr(self, "max_tokens", None)),
                                        )
                                        continue
                                    self._record_stream_finish(_finish_chunk)
                                    break

                                follow_invalid_tool = self._has_invalid_stream_tool_call(
                                    follow_tool_calls, formatted_tools, is_ollama
                                )
                                fingerprint = self._tool_call_fingerprint(follow_tool_calls, is_ollama)
                                if (follow_invalid_tool
                                        and (not follow_content or follow_content == last_prose)
                                        and fingerprint == last_tool_call_fingerprint):
                                    logger.warning(
                                        "Provider repeated the same invalid tool call with no answer at "
                                        f"streaming follow-up iteration {follow_up_iterations}; finalising "
                                        "with tools disabled.")
                                    final_text = self._finalise_on_limit(
                                        messages, "", temperature=temperature,
                                        wrap_up_prompt=self.TOOL_LOOP_STALL_PROMPT, agent_name=agent_name,
                                        output_json=output_json, output_pydantic=output_pydantic,
                                        **kwargs)
                                    if (final_text and final_text.strip()
                                            and final_text != self.STEP_LIMIT_FALLBACK_MESSAGE):
                                        yield final_text
                                    else:
                                        raise LLMResponseError(
                                            f"Provider produced no answer after {total_tool_calls_executed} "
                                            "tool call(s) on the streaming path (repeated tool call).")
                                    break
                                last_tool_call_fingerprint = fingerprint
                                last_prose = follow_content

                                if total_tool_calls_executed >= max_tool_calls_per_turn:
                                    logger.warning(
                                        f"Tool call limit reached ({max_tool_calls_per_turn}). "
                                        "Stopping to prevent infinite loop.")
                                    yield _answer_at_cap([result.result for result in tool_results])
                                    break
                                reasoning = _reasoning_key(self.model, follow_message, follow_tool_calls)
                                follow_tool_calls, dropped_tool_calls = split_at_tool_limit(
                                    follow_tool_calls, max_tool_calls_per_turn, total_tool_calls_executed)
                                last_round_invalid_tool = (
                                    self._has_invalid_stream_tool_call(
                                        follow_tool_calls, formatted_tools, is_ollama
                                    )
                                    if dropped_tool_calls else follow_invalid_tool
                                )
                                total_tool_calls_executed += len(follow_tool_calls)

                                # Record the assistant turn, then execute the new
                                # tool calls with the same executor path as the
                                # first turn.
                                round_start = len(messages)
                                if is_ollama:
                                    messages.append({"role": "assistant", "content": follow_content or ""})
                                else:
                                    messages.append({
                                        "role": "assistant",
                                        "content": follow_content or "",
                                        "tool_calls": self._serialize_tool_calls(follow_tool_calls),
                                        **reasoning,
                                    })

                                follow_batch = []
                                follow_parse_errors = []
                                for tool_call in follow_tool_calls:
                                    function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call, is_ollama)
                                    if self._tool_arguments_parse_failed(arguments):
                                        skipped_ids.add(tool_call_id)
                                        follow_parse_errors.append(
                                            self._tool_parse_error_message(function_name, tool_call_id))
                                        continue
                                    if is_ollama:
                                        arguments = self._resolve_ollama_chained_args(
                                            arguments, ollama_tool_result_mapping, function_name, tools)
                                    if is_ollama and tools:
                                        arguments = self._validate_and_filter_ollama_arguments(
                                            function_name, arguments, tools)
                                    follow_batch.append(ToolCall(
                                        function_name=function_name,
                                        arguments=arguments,
                                        tool_call_id=tool_call_id,
                                        is_ollama=is_ollama,
                                        iteration_index=0,
                                    ))

                                _follow_deferred_media: List[Dict[str, Any]] = []
                                _batch_started = _perf_counter()
                                if is_ollama and not parallel_tool_calls:
                                    # Mirror the first streamed batch: an Ollama
                                    # follow-up batch can also contain a call whose
                                    # argument names an earlier call in the *same*
                                    # batch. Execute one at a time so each result is
                                    # recorded before the next call's args are
                                    # resolved; otherwise the dependent call runs
                                    # with an unresolved placeholder.
                                    follow_results = []
                                    for _tool_call in follow_batch:
                                        _tool_call.arguments = self._resolve_ollama_chained_args(
                                            _tool_call.arguments, ollama_tool_result_mapping,
                                            _tool_call.function_name, tools,
                                        )
                                        _tool_call.arguments = self._filter_ollama_dispatch_arguments(
                                            _tool_call.function_name,
                                            _tool_call.arguments,
                                            tools,
                                        )
                                        _result = executor.execute_batch(
                                            [_tool_call], execute_tool_fn,
                                            timeout_ms=self.tool_timeout_ms,
                                            cancel_token=cancel_token,
                                        )
                                        follow_results.extend(_result)
                                        if _result and _result[0].error is None:
                                            self._record_ollama_tool_result(
                                                ollama_tool_result_mapping,
                                                _tool_call.function_name,
                                                _result[0].result,
                                            )
                                    for tool_result in follow_results:
                                        self._track_tool_result(skipped_ids, tool_result)
                                        if tool_result.error is None and self._try_append_multimodal_tool_result(
                                            messages,
                                            tool_result.result,
                                            tool_result.tool_call_id,
                                            function_name=tool_result.function_name,
                                            deferred_followups=_follow_deferred_media,
                                        ):
                                            pass
                                        else:
                                            messages.append(self._create_tool_message(
                                                tool_result.function_name,
                                                tool_result.result,
                                                tool_result.tool_call_id,
                                                tool_result.is_ollama,
                                            ))
                                else:
                                    follow_results = executor.execute_batch(
                                        follow_batch, execute_tool_fn,
                                        timeout_ms=self.tool_timeout_ms,
                                        cancel_token=cancel_token,
                                    )
                                    for tool_result in follow_results:
                                        self._track_tool_result(skipped_ids, tool_result)
                                        if is_ollama and tool_result.error is None:
                                            self._record_ollama_tool_result(
                                                ollama_tool_result_mapping,
                                                tool_result.function_name,
                                                tool_result.result,
                                            )
                                        if tool_result.error is None and self._try_append_multimodal_tool_result(
                                            messages,
                                            tool_result.result,
                                            tool_result.tool_call_id,
                                            function_name=tool_result.function_name,
                                            deferred_followups=_follow_deferred_media,
                                        ):
                                            pass
                                        else:
                                            messages.append(self._create_tool_message(
                                                tool_result.function_name,
                                                tool_result.result,
                                                tool_result.tool_call_id,
                                                tool_result.is_ollama,
                                            ))
                                _batch_elapsed = _perf_counter() - _batch_started
                                for tool_result in follow_results:
                                    notify_tool_call(
                                        tool_result.function_name, tool_result.arguments, tool_result.result, agent_name=agent_name,
                                        success=tool_result.error is None,
                                        elapsed_time=_batch_elapsed if len(follow_results) == 1 else None,
                                    )
                                tool_results.extend(follow_results)
                                for _err_msg in follow_parse_errors:
                                    messages.append(_err_msg)
                                if _follow_deferred_media:
                                    messages.extend(_follow_deferred_media)
                                _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                                messages = self._manage_context_in_loop(messages, cancel_token=cancel_token)
                        except (BudgetExceededError, _AgentRequestCancelled):
                            raise
                        except Exception as e:
                            # Raise, as documented and as the native stream does:
                            # error text would pass for the model's answer.
                            _commit_stream()  # a tool turn is never replayed
                            try:
                                e._praisonai_tools_ran = True
                            except (AttributeError, TypeError):
                                logger.debug("Could not mark follow-up error as post-tool", exc_info=True)
                            logger.error(
                                "Follow-up response failed after retries (model=%s): %s",
                                getattr(self, 'model', 'unknown'), e
                            )
                            raise
                            
                except (BudgetExceededError, _AgentRequestCancelled):
                    raise
                except Exception as e:
                    if stream_committed or is_hook_failure(e) or isinstance(e, _AgentRequestCancelled):
                        # The caller received text, a local tool may have run, a hook failed, or
                        # the turn was cancelled.
                        raise
                    from .error_classifier import stream_request_is_final
                    if stream_request_is_final(
                            e, other_endpoint=not formatted_tools and self._should_use_responses_api(kwargs)):
                        raise
                    error_msg = str(e).lower()
                    
                    # Provide more specific error messages based on the error type
                    if any(keyword in error_msg for keyword in ['json', 'expecting property name', 'parse', 'decode']):
                        logger.warning(f"Streaming failed due to JSON parsing errors (likely malformed chunks from provider): {e}")
                    elif 'connection' in error_msg or 'timeout' in error_msg:
                        logger.warning(f"Streaming failed due to connection issues: {e}")
                    else:
                        logger.error(f"Streaming failed with unexpected error: {e}")

                    # Replay-safety gate (#3860): switching response mode is still
                    # a provider replay. The retry driver already surfaces a
                    # post-dispatch failure (read timeout, connection reset
                    # mid-response) on a side-effecting turn rather than replaying
                    # it — a tool call may already have run server-side. Reissuing
                    # the same request with stream=False here would silently bypass
                    # that decision. The streaming path re-raises wrapping the
                    # cause (raise Exception(...) from read_timeout), so inspect
                    # the whole chain. Only block when the turn exposes tools; a
                    # pure text turn (or a pre-dispatch failure) stays falling back.
                    side_effecting = bool(formatted_tools) or execute_tool_fn is not None
                    if side_effecting and is_replay_unsafe_chain(e):
                        logger.warning(
                            "Not falling back to non-streaming on a tool turn: the "
                            "streaming failure is replay-unsafe (post-dispatch); "
                            "surfacing the original error to avoid re-executing the turn."
                        )
                        raise
                    
                    # After the retries, ask only once more, or not at all with retries off.
                    single = getattr(e, "_praisonai_retries_spent", False)
                    if single and self._max_retries == 0:
                        raise

                    # Fall back to non-streaming if streaming fails
                    use_streaming = False
            
            if not use_streaming:
                # Fall back to non-streaming. This branch is taken whenever the
                # provider cannot stream WITH tools -- Anthropic, Gemini and
                # Ollama all report False from _supports_streaming_tools() --
                # and also whenever the streaming attempt above failed.
                #
                # It used to read message.content and nothing else. The request
                # carried `tools`, so the model answered with tool_calls and an
                # empty content, and every one of those calls was dropped: the
                # tool never ran, nothing was yielded, and no warning was
                # raised. A turn that needed a tool produced an empty stream.
                #
                # Run the tool loop here too, bounded by max_iter the same way
                # the non-streaming path is.
                try:
                    is_ollama = self._is_ollama_provider()
                    fallback_iterations = 0
                    tool_call_count = 0
                    last_tool_call_fingerprint = None
                    last_prose = None
                    stall_reason = None
                    tool_results = []
                    while fallback_iterations < max_iterations:
                        fallback_iterations += 1
                        if fallback_iterations > 1:
                            if _stream_is_cancelled():
                                self._cancel_loop_precompute()
                                yield f"Task interrupted: {_stream_cancel_reason()}"
                                return
                            if _inject_steering(messages):
                                last_tool_call_fingerprint = last_prose = None  # the user asked for more
                            self._last_stop_reason = "completed"  # not that of a turn a tool ran meanwhile
                            self._notify_llm_start(agent_name)
                        messages = self._manage_context_in_loop(messages, cancel_token=cancel_token)
                        # Chaining references are scoped to one assistant turn;
                        # do not let a later turn reuse an earlier result.
                        ollama_tool_result_mapping = {}
                        once = _single_try.set(self if single else None)
                        single = False
                        try:
                            response = self._completion_with_retry(
                                **self._build_completion_params(
                                    messages=messages,
                                    tools=formatted_tools,
                                    temperature=temperature,
                                    stream=False,
                                    output_json=output_json,
                                    output_pydantic=output_pydantic,
                                    **kwargs
                                )
                            )
                        finally:
                            _single_try.reset(once)

                        if not (response and response.choices):
                            raise LLMResponseError("The model server returned no choices.")

                        message = response.choices[0].message
                        content = getattr(message, "content", None)
                        tool_calls = getattr(message, "tool_calls", None)
                        prose = content
                        if execute_tool_fn and not tool_calls:
                            tool_calls = self._recover_text_tool_calls(content, formatted_tools)
                            if tool_calls:
                                from .adapters import _text_without_tool_calls
                                prose = _text_without_tool_calls(content)

                        # An empty first reply is asked again, as get_response()
                        # does.
                        if execute_tool_fn and fallback_iterations == 1 and not (content or "").strip():
                            _force = self._force_tool_usage_message(
                                content, tool_calls, formatted_tools, 0)
                            if _force is not None:
                                messages.append({"role": "user", "content": _force})
                                continue

                        if not tool_calls or not execute_tool_fn:
                            # Nothing to dispatch: emit whatever prose we have.
                            if content:
                                yield content
                                if _continuation.take(messages, content, is_cut(response)):
                                    self._check_bound_budget(
                                        messages,
                                        max_tokens=kwargs.get("max_tokens", getattr(self, "max_tokens", None)),
                                    )
                                    continue
                                self._record_finish_reason(response)
                            elif tool_call_count:
                                # Tools ran, but the provider ended the turn
                                # without writing an answer.
                                stall_reason = "empty final answer"
                            break

                        # A provider that re-emits the identical tool call with
                        # no prose, or with the same words, is not making
                        # progress: those results are already in `messages`, so
                        # running the tool again cannot add information. Stop
                        # before dispatching.
                        fingerprint = self._tool_call_fingerprint(tool_calls, is_ollama)
                        if ((not prose or prose == last_prose) and tool_call_count
                                and fingerprint == last_tool_call_fingerprint):
                            logger.warning(
                                "Provider repeated the same tool call with no answer at "
                                f"fallback iteration {fallback_iterations}; finalising "
                                "with tools disabled.")
                            stall_reason = "repeated tool call"
                            break
                        last_tool_call_fingerprint = fingerprint
                        last_prose = prose
                        self._release_tool_choice(kwargs)

                        # Any prose the model emitted alongside the calls is
                        # still part of the answer -- yield it before the cap
                        # check so it is not lost when the limit is reached.
                        if prose:
                            yield prose

                        # Enforce the same per-turn guardrail the streaming and
                        # non-streaming loops apply (before recording the assistant turn, so no
                        # declared tool_call_id is left without a reply), so the fallback cannot run
                        # tools past the caller's configured limit.
                        if tool_call_count >= max_tool_calls_per_turn:
                            logger.warning(
                                f"Tool call limit reached ({max_tool_calls_per_turn}). "
                                "Stopping to prevent infinite loop.")
                            yield _answer_at_cap(tool_results)
                            return
                        if tool_call_count + len(tool_calls) > max_tool_calls_per_turn:
                            remaining_calls = max_tool_calls_per_turn - tool_call_count
                            tool_calls = tool_calls[:remaining_calls]
                            logger.warning(
                                f"Limiting batch to {remaining_calls} tool calls to stay "
                                f"within limit of {max_tool_calls_per_turn}.")

                        # Record the assistant turn before the tool replies, so
                        # the follow-up request is a valid conversation.
                        round_start = len(messages)
                        if is_ollama:
                            messages.append({"role": "assistant", "content": content or ""})
                        else:
                            messages.append({
                                "role": "assistant",
                                "content": content or "",
                                "tool_calls": self._serialize_tool_calls(tool_calls),
                                **_reasoning_key(self.model, message),
                            })

                        # A durable run finds a finished call by its id, and some of these
                        # providers use the same id again in the next round.
                        durable = getattr(execute_tool_fn, "_accepts_durable_iteration", False)
                        # A caller's own function may take the name and arguments only.
                        try:
                            parameters = inspect.signature(execute_tool_fn).parameters.values()
                            takes_call_id = any(p.name == "tool_call_id" or p.kind == p.VAR_KEYWORD
                                                for p in parameters)
                        except (TypeError, ValueError):
                            takes_call_id = False

                        def dispatch_tool(function_name, arguments, call_id):
                            try:
                                return execute_tool_fn(
                                    function_name, arguments,
                                    **({"tool_call_id": None if durable else call_id} if takes_call_id else {}))
                            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                                raise  # ends the turn, as in the other tool loops
                            except Exception as tool_error:  # noqa: BLE001
                                logger.warning(f"Tool '{function_name}' failed: {tool_error}")
                                return {"error": _format_tool_error(tool_error)}

                        tool_timeout_ms = getattr(self, "tool_timeout_ms", None)
                        _fallback_deferred_media: List[Dict[str, Any]] = []
                        for tool_call in tool_calls:
                            tool_call_count += 1
                            function_name, arguments, tool_call_id = (
                                self._extract_tool_call_info(tool_call, is_ollama))
                            if self._tool_arguments_parse_failed(arguments):
                                skipped_ids.add(tool_call_id)
                                messages.append(
                                    self._tool_parse_error_message(function_name, tool_call_id))
                                continue
                            # Validate and filter arguments for Ollama provider.
                            # Pre-dispatch, so this is streaming-safe: nothing has
                            # been yielded that would need retracting. Weak local
                            # models routinely emit arguments belonging to a
                            # different function, and dispatching those calls the
                            # user's tool with parameters it never declared.
                            if is_ollama and tools:
                                arguments = self._resolve_ollama_chained_args(
                                    arguments, ollama_tool_result_mapping, function_name, tools
                                )
                                arguments = self._validate_and_filter_ollama_arguments(
                                    function_name, arguments, tools)
                            executed = run_single_tool_call(
                                ToolCall(function_name, arguments, tool_call_id, is_ollama),
                                dispatch_tool, timeout_ms=tool_timeout_ms,
                                cancel_token=cancel_token,
                            )
                            # Registers a deferred result, so a later resolve() is not lost.
                            self._track_tool_result(skipped_ids, executed)
                            tool_result = executed.result
                            if is_ollama and _ollama_tool_result_is_successful(tool_result):
                                self._record_ollama_tool_result(
                                    ollama_tool_result_mapping,
                                    function_name,
                                    tool_result,
                                )
                            notify_tool_call(function_name, arguments, tool_result, agent_name=agent_name)
                            tool_results.append(tool_result)
                            if self._try_append_multimodal_tool_result(
                                messages,
                                tool_result,
                                tool_call_id,
                                function_name=function_name,
                                deferred_followups=_fallback_deferred_media,
                            ):
                                pass
                            else:
                                messages.append(self._create_tool_message(
                                    function_name, tool_result, tool_call_id, is_ollama))
                        if _fallback_deferred_media:
                            messages.extend(_fallback_deferred_media)
                        _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)
                        # Loop: ask again now the results are in the messages.
                    else:
                        logger.warning(
                            f"Iteration limit reached ({max_iterations}) on the "
                            "non-streaming fallback.")
                        stall_reason = "iteration limit"
                        self._last_stop_reason = "max_steps"

                    # The loop ended without the provider ever writing an answer,
                    # but every tool result is in `messages`. Ask once more with
                    # tools disabled: the provider cannot emit another tool call,
                    # so it has to answer. This is the same bounded finalisation
                    # get_response and get_response_async already perform -- the
                    # stream path was the only one that skipped it.
                    if stall_reason and tool_call_count:
                        _inject_steering(messages)
                        final_text = self._finalise_on_limit(
                            messages, "", temperature=temperature,
                            wrap_up_prompt=self.TOOL_LOOP_STALL_PROMPT, agent_name=agent_name,
                            **kwargs)
                        if (final_text and final_text.strip()
                                and final_text != self.STEP_LIMIT_FALLBACK_MESSAGE):
                            yield final_text
                        else:
                            raise LLMResponseError(
                                f"Provider produced no answer after {tool_call_count} "
                                f"tool call(s) on the streaming path ({stall_reason}).")

                except Exception as e:
                    logger.error(f"Non-streaming fallback failed: {e}")
                    raise
                    
        except _AgentRequestCancelled as cancelled:
            yield f"Task interrupted: {cancelled}"
        except Exception as e:
            if isinstance(e, ToolExecutionError):
                self._keep_tool_turns(e, tool_turns, messages, skipped_ids)
            logger.error(f"Error in get_response_stream: {e}")
            raise

    def _is_gemini_model(self, model: Optional[str] = None) -> bool:
        """Check if the model is a Gemini model."""
        model = self.model if model is None else model
        if not model:
            return False
        return any(prefix in model.lower() for prefix in ['gemini', 'gemini/', 'google/gemini'])
    
    def _is_anthropic_model(self) -> bool:
        """Check if the model is an Anthropic Claude model."""
        if not self.model:
            return False
        return any(prefix in self.model.lower() for prefix in ['claude', 'anthropic/', 'anthropic/claude'])
    
    def _is_streaming_error_recoverable(self, error: Exception) -> bool:
        """Check if a streaming error is recoverable (e.g., malformed chunk vs connection error)."""
        if is_hook_failure(error):
            return False
        error_msg = str(error).lower()
        
        # JSON parsing errors are often recoverable (skip malformed chunk and continue)
        json_error_keywords = ['json', 'expecting property name', 'parse', 'decode', 'invalid json']
        if any(keyword in error_msg for keyword in json_error_keywords):
            return True
            
        # Connection errors might be temporary but are less recoverable in streaming context
        connection_error_keywords = ['connection', 'timeout', 'network', 'http']
        if any(keyword in error_msg for keyword in connection_error_keywords):
            return False
            
        # Other errors are generally not recoverable
        return False

    @_request_stop_reason
    @_obey_passed_token
    async def get_response_async(
        self,
        prompt: Union[str, List[Dict]],
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        tools: Optional[List[Any]] = None,
        output_json: Optional[BaseModel] = None,
        output_pydantic: Optional[BaseModel] = None,
        verbose: bool = True,
        markdown: bool = True,
        self_reflect: bool = False,
        max_reflect: int = 3,
        min_reflect: int = 1,
        console: Optional['Console'] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        agent_tools: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        task_description: Optional[str] = None,
        task_id: Optional[str] = None,
        execute_tool_fn: Optional[Callable] = None,
        max_tool_calls_per_turn: int = 10,  # Loop guardrails
        stream: bool = True,
        parallel_tool_calls: bool = False,
        return_token_usage: bool = False,
        **kwargs
    ) -> Union[str, tuple[str, TokenUsage]]:
        """Async version of get_response with identical functionality."""
        dispatch_async = _dispatch_async_tool
        tool_timeout_ms = getattr(self, "tool_timeout_ms", None)
        skipped_ids = set()
        if tool_timeout_ms and tool_timeout_ms > 0:
            dispatch_async = partial(dispatch_async, timeout_ms=tool_timeout_ms, skipped_ids=skipped_ids)

        async def _dispatch_tool(fn, args, tc_id, iteration_index):
            try:
                result = await dispatch_async(execute_tool_fn, fn, args, tc_id, iteration_index)
            except (ToolExecutionError, BudgetExceededError, InterruptedError):
                raise
            except Exception as error:
                # As in get_response(): the model hears of the failure, the turn goes on.
                logger.warning(f"Tool '{fn}' failed: {error}")
                return {"error": _format_tool_error(error)}
            # Judged as each tool ends: a parallel sibling may outlast the turn.
            return self._unwrap_deferred_result(skipped_ids, result, fn, tc_id, args)

        # G2: Cooperative cancellation - honour InterruptController between tool iterations
        # so /stop (and cancellation generally) halts mid-flight runs on every provider.
        cancel_token = kwargs.pop("cancel_token", None)
        # Mid-run steering: optional callable() -> list[str] draining pending
        # steering notes so they can be injected as user messages between iterations.
        steering_drain = kwargs.pop("steering_drain", None)
        # Bounded auto-continuation on output-token truncation (True/False/int cap).
        output_continuation = kwargs.pop("output_continuation", True)

        def _is_cancelled() -> bool:
            return cancel_token is not None and getattr(cancel_token, "is_set", lambda: False)()

        def _cancel_reason() -> str:
            return getattr(cancel_token, "reason", None) or "user"

        tool_turns = [] if _captured_tool_turns.get() is not None else None
        _steering_notes, _inject_steering = _steering_capture(steering_drain, tool_turns)

        def _note_finished(error, dispatch_specs, results):
            # _keep_tool_turns() gives these results to the agent.
            error._praisonai_finished_calls = [
                ToolResult(fn, args, result, tc_id, is_ollama=False)
                for (fn, args, tc_id), result in zip(dispatch_specs, results)
                if not isinstance(result, BaseException)
            ]

        async def _dispatch_tool_batch(dispatch_specs, iteration_index):
            """Run a batch of (function_name, arguments, tool_call_id) dispatches.

            When ``parallel_tool_calls`` is set, the independent tool coroutines
            are awaited concurrently via ``asyncio.gather`` (mirroring the sync
            path's ``create_tool_call_executor(parallel=True)``); otherwise they
            run one-at-a-time. Results are always returned in the original call
            order so the existing message-building loop stays unchanged.
            """
            if parallel_tool_calls and len(dispatch_specs) > 1:
                from ..agent.turn_lock import awaited
                # return_exceptions=True so a single failing tool does not cancel
                # its still-in-flight siblings and orphan their coroutines (the
                # exact leak class this PR fixes). We then re-raise the first
                # error after every sibling has settled, preserving the
                # sequential path's fail-fast propagation semantics.
                results = await asyncio.gather(*(
                    awaited(_dispatch_tool(*spec, iteration_index), batch=True) for spec in dispatch_specs
                ), return_exceptions=True)
                for item in results:
                    if isinstance(item, BaseException):
                        _note_finished(item, dispatch_specs, results)
                        raise item
                return results
            results = []
            try:
                for spec in dispatch_specs:
                    results.append(await _dispatch_tool(*spec, iteration_index))
            except ToolExecutionError as error:
                _note_finished(error, dispatch_specs, results)
                raise
            return results

        messages = []  # for an error before they are built
        try:
            import litellm
            logger.debug(f"Getting async response from {self.model}")
            # Log all self values when in debug mode (skip building dicts otherwise)
            if self._should_log_config(self.verbose):
                self._log_llm_config(
                    'get_response_async',
                    model=self.model,
                    timeout=self.timeout,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    n=self.n,
                    max_tokens=self.max_tokens,
                    presence_penalty=self.presence_penalty,
                    frequency_penalty=self.frequency_penalty,
                    logit_bias=self.logit_bias,
                    response_format=self.response_format,
                    seed=self.seed,
                    logprobs=self.logprobs,
                    top_logprobs=self.top_logprobs,
                    api_version=self.api_version,
                    stop_phrases=self.stop_phrases,
                    api_key=self.api_key,
                    base_url=self.base_url,
                    verbose=self.verbose,
                    markdown=self.markdown,
                    reflection=self.self_reflect,
                    max_reflect=self.max_reflect,
                    min_reflect=self.min_reflect,
                    reasoning_steps=self.reasoning_steps
                )

            # Log the parameter values passed to get_response_async (skip str(kwargs) otherwise)
            if self._should_log_config(verbose):
                self._log_llm_config(
                    'get_response_async parameters',
                    prompt=prompt,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    temperature=temperature,
                    tools=tools,
                    output_json=output_json,
                    output_pydantic=output_pydantic,
                    verbose=verbose,
                    markdown=markdown,
                    reflection=self_reflect,
                    max_reflect=max_reflect,
                    min_reflect=min_reflect,
                    agent_name=agent_name,
                    agent_role=agent_role,
                    agent_tools=agent_tools,
                    kwargs=str(kwargs)
                )
            reasoning_steps = kwargs.pop('reasoning_steps', self.reasoning_steps)
            litellm.set_verbose = False

            formatted_tools = self._format_tools_for_litellm(tools)
            # Build messages list using shared helper
            messages, original_prompt = self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt,
                chat_history=self._request_history(chat_history, kwargs),
                output_json=output_json,
                output_pydantic=output_pydantic,
                tools=formatted_tools,
            )
            if _steering_notes:
                messages.extend(_steering_notes)
                if tool_turns is not None:
                    tool_turns.extend(_steering_notes)

            start_time = time.time()
            reflection_count = 0
            callback_executed = False  # Track if callback has been executed for this interaction
            interaction_displayed = False  # Track if interaction has been displayed

            # Initialize variables for iteration loop
            max_iterations = kwargs.pop("max_iterations", self.max_iter)
            iteration_count = 0
            tool_call_count = 0  # Track total tool calls for guardrails
            final_response_text = ""
            # Track the final raw LLM response so return_token_usage can extract
            # usage, mirroring the sync get_response path.
            _final_llm_response = None

            def _prepare_return_value(text: str) -> Union[str, tuple]:
                _bind_tool_turns(text, tool_turns)
                if not return_token_usage:
                    return text
                token_usage = (
                    self._extract_token_usage(_final_llm_response)
                    if _final_llm_response else None
                )
                if token_usage is None:
                    token_usage = TokenUsage()
                return text, token_usage
            stored_reasoning_content = None  # Store reasoning content from tool execution
            accumulated_tool_results = []  # Store all tool results across iterations
            # Structured stop reason (unified with the OpenAI-native path).
            self._last_stop_reason = "completed"
            from ._continuation import OutputContinuation, is_structured
            # Schema-enforced output cannot be continued as a text suffix.
            _continuation = OutputContinuation(
                False if (
                    output_json or output_pydantic
                    or is_structured(kwargs.get("response_format") or getattr(self, "response_format", None))
                ) else output_continuation
            )
            responses_missing = False  # this turn's server answered 404/405 on /responses

            while iteration_count < max_iterations:
                # Continue only when *this* response hit the length limit, not on a
                # sticky truncation left by an earlier (e.g. repaired) tool call.
                _stop_before = self._last_stop_reason
                # G2: Check for cancellation at the top of each tool iteration so a
                # /stop request promptly halts a mid-flight run on every provider.
                if _is_cancelled():
                    self._cancel_loop_precompute()
                    reason = _cancel_reason()
                    logger.debug(f"Async LLM tool loop cancelled: {reason}")
                    return _prepare_return_value(f"Task interrupted: {reason}")
                # G2: Mid-run steering - drain any pending steering notes and inject
                # them as user messages so the model sees them on its next step.
                _inject_steering(messages)
                # In-loop context management: clear re-fetchable tool results at a
                # low threshold, summarise at a higher one. No-op below threshold.
                messages = self._manage_context_in_loop(messages, cancel_token=cancel_token)
                self._notify_llm_start(agent_name)
                response_text = ""
                reasoning_content = None
                tool_calls = []
                # Chaining references are scoped to one assistant turn;
                # do not let a later turn reuse an earlier result.
                ollama_tool_result_mapping: Dict[str, Any] = {}
                
                # ── Responses API path (async) ──────────────────────────
                if not responses_missing and self._should_use_responses_api(kwargs):
                    if iteration_count > 0 and self._last_stop_reason == "refused":
                        self._last_stop_reason = "completed"
                    responses_params = self._build_responses_params(
                        messages=messages,
                        tools=formatted_tools,
                        temperature=temperature,
                        output_json=output_json,
                        output_pydantic=output_pydantic,
                        **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'},
                    )
                    current_time = time.time()

                    try:
                        if stream:
                            response_text, tool_calls, stream_response = await self._stream_responses_api_async(
                                responses_params,
                                stream_callback=kwargs.get('stream_callback'),
                                emit_events=kwargs.get('emit_events', False),
                            )
                            # Streamed calls still incur real token cost; track
                            # usage from the final response.completed event.
                            if stream_response is not None:
                                self._track_token_usage(stream_response, self.model)
                                _final_llm_response = stream_response
                        else:
                            resp = await self._call_responses_api_async(**responses_params)
                            response_text, tool_calls, _reasoning = self._extract_from_responses_output(resp)
                            _final_llm_response = resp
                    except _ResponsesEndpointMissing:
                        responses_missing = True  # repeat this step on Chat Completions
                        continue

                    # Build Chat-Completions-compatible final_response
                    final_response = {
                        "choices": [{
                            "message": {
                                "content": response_text,
                                "tool_calls": tool_calls,
                            }
                        }]
                    }

                    # Display / callback handling
                    if verbose and not interaction_displayed:
                        _get_display_functions()['display_interaction'](
                            original_prompt, response_text,
                            _intermediate=bool(tool_calls),
                            markdown=markdown,
                            generation_time=time.time() - current_time,
                            console=self.console,
                            agent_name=agent_name, agent_role=agent_role,
                            agent_tools=agent_tools, task_name=task_name,
                            task_description=task_description, task_id=task_id,
                        )
                        interaction_displayed = not bool(tool_calls)
                        callback_executed = True

                    # Emit llm_content for narrative display
                    if response_text and response_text.strip():
                        _get_display_functions()['execute_sync_callback'](
                            'llm_content',
                            content=response_text.strip(),
                            agent_name=agent_name,
                        )

                    # ── Handle tool calls ────────────────────────────
                    if tool_calls and execute_tool_fn:
                        self._release_tool_choice(kwargs)
                        # G2: Second cancel check immediately before dispatching
                        # tools so a /stop mid-iteration skips running them.
                        if _is_cancelled():
                            reason = _cancel_reason()
                            logger.debug(f"Async LLM tool loop cancelled before tool dispatch: {reason}")
                            return _prepare_return_value(f"Task interrupted: {reason}")
                        # Apply the cap BEFORE recording the assistant turn so every
                        # declared tool_call_id gets exactly one tool reply.
                        # Guardrail: Check tool call limit to prevent infinite loops
                        # Allow execution if we haven't reached the limit yet, but limit the batch size
                        if tool_call_count >= max_tool_calls_per_turn:
                            logger.warning(f"Tool call limit reached ({max_tool_calls_per_turn}). Stopping to prevent infinite loop.")
                            self._last_stop_reason = "max_steps"
                            if not (final_response_text and final_response_text.strip()):
                                final_response_text, final_response = await self._aanswer_after_tool_limit(
                                    messages, max_tool_calls_per_turn, accumulated_tool_results, temperature, formatted_tools,
                                    dict(kwargs, output_json=output_json, output_pydantic=output_pydantic), agent_name=agent_name, responses=True)
                                _final_llm_response = final_response or _final_llm_response
                                self._emit_tool_limit_answer(
                                    final_response_text, kwargs.get("emit_events"), kwargs.get("stream_callback"))
                            break
                        elif tool_call_count + len(tool_calls) > max_tool_calls_per_turn:
                            # Limit the batch to stay within the total limit
                            remaining_calls = max_tool_calls_per_turn - tool_call_count
                            tool_calls = tool_calls[:remaining_calls]
                            logger.warning(f"Limiting batch to {remaining_calls} tool calls to stay within limit of {max_tool_calls_per_turn}.")
                        
                        round_start = len(messages)
                        serializable_tool_calls = self._serialize_tool_calls(tool_calls)
                        messages.append({
                            "role": "assistant",
                            "content": response_text,
                            "tool_calls": serializable_tool_calls,
                        })

                        # Pre-resolve each tool call, then dispatch the valid ones
                        # as a batch (concurrently when parallel_tool_calls is set).
                        _parsed_calls = []
                        _dispatch_specs = []
                        for tool_call in tool_calls:
                            function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call)
                            if self._tool_arguments_parse_failed(arguments):
                                skipped_ids.add(tool_call_id)
                                # Do NOT dispatch with {}: surface a retryable error.
                                messages.append(self._tool_parse_error_message(function_name, tool_call_id))
                                continue
                            logger.debug(f"[RESPONSES_API_ASYNC] Executing tool {function_name}")
                            _parsed_calls.append((function_name, arguments, tool_call_id))
                            _dispatch_specs.append((function_name, arguments, tool_call_id))
                        _batch_results = await _dispatch_tool_batch(_dispatch_specs, iteration_count)
                        _deferred_media_followups: List[Dict[str, Any]] = []
                        for (function_name, arguments, tool_call_id), tool_result in zip(_parsed_calls, _batch_results):
                            tool_call_count += 1  # Increment tool call counter for guardrails
                            accumulated_tool_results.append(tool_result)

                            if verbose:
                                display_message = f"Agent {agent_name} called function '{function_name}' with arguments: {arguments}\n"
                                display_message += f"Function returned: {tool_result}" if tool_result is not None else "Function returned no output"
                                _get_display_functions()['display_tool_call'](display_message, console=self.console, notify=False)
                            notify_tool_call(function_name, arguments, tool_result, agent_name=agent_name)

                            # A picture goes to the model as a picture, anything
                            # else as a standard tool message.
                            if not self._try_append_multimodal_tool_result(
                                messages, tool_result, tool_call_id,
                                function_name=function_name,
                                deferred_followups=_deferred_media_followups,
                            ):
                                messages.append(self._create_tool_message(
                                    function_name, tool_result, tool_call_id, is_ollama=False))
                        # Pictures only after every tool reply of this round.
                        messages.extend(_deferred_media_followups)
                        _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                        if iteration_count + 1 >= max_iterations:
                            self._last_stop_reason = "max_steps"
                            _inject_steering(messages)
                            final_response_text = await self._finalise_on_limit_async(
                                messages, response_text, temperature=temperature, agent_name=agent_name,
                                **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'}
                            )
                            break

                        iteration_count += 1
                        continue
                    else:
                        if _continuation.take(messages, response_text, self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated"):
                            self._last_stop_reason = "completed"
                            response_text = ""
                            continue
                        response_text = _continuation.stitch(response_text)
                        final_response_text = _unless_blank(response_text)
                        break

                # ── Chat Completions path ───────────────────────────
                else:
                    # Determine if we should use streaming based on tool support.
                    # reasoning_steps needs the whole reply, as in get_response.
                    use_streaming = stream and not reasoning_steps
                    if formatted_tools and not self._supports_streaming_tools():
                        # Provider doesn't support streaming with tools, use non-streaming
                        use_streaming = False
                    # Also disable if provider adapter explicitly disables streaming entirely
                    if use_streaming and hasattr(self, '_provider_adapter') and self._provider_adapter:
                        if not self._provider_adapter.supports_streaming():
                            use_streaming = False
                    
                    broken_stream = None  # the events of a stream that is asked again whole
                    if use_streaming:
                        # Streaming approach (with or without tools)
                        tool_calls = []
                        events = _ChatStreamEvents(
                            kwargs.get("stream_callback") if kwargs.get("emit_events") else None, self.model)
                        events.start()
                        _text_buf = _TextToolStreamBuffer(
                            bool(formatted_tools and execute_tool_fn),
                            json_answer=bool(output_json or output_pydantic),
                        )
                        try:
                            async for chunk in await self._acompletion_with_retry(
                                **self._build_completion_params(
                                    messages=messages,
                                    temperature=temperature,
                                    stream=True,
                                    tools=formatted_tools,
                                    output_json=output_json,
                                    output_pydantic=output_pydantic,
                                    **kwargs
                                )
                            ):
                                self._record_stream_finish(chunk)
                                if chunk and chunk.choices and chunk.choices[0].delta:
                                    delta = chunk.choices[0].delta
                                    response_text, tool_calls = self._process_stream_delta(
                                        delta, response_text, tool_calls, formatted_tools
                                    )
                                    ready = _text_buf.feed(
                                        getattr(delta, "content", None),
                                        has_native_tool_calls=bool(tool_calls),
                                    )
                                    events.delta(delta, content_override=ready)
                                    if verbose and ready:
                                        print("\033[K", end="\r")
                                        print(f"Generating... {time.time() - start_time:.1f}s", end="\r")
                            tail = _text_buf.flush(
                                response_text,
                                has_native_tool_calls=bool(tool_calls),
                                recover_fn=lambda: self._recover_text_tool_calls(response_text, formatted_tools),
                            )
                            if tail:
                                events.text(tail)
                                if verbose:
                                    print("\033[K", end="\r")
                                    print(f"Generating... {time.time() - start_time:.1f}s", end="\r")
                            events.end()
                        except (BudgetExceededError, InterruptedError):
                            raise
                        except Exception as streaming_error:
                            # As get_response(): ask once more without streaming when a chunk
                            # cannot be read. Not after a listener got text or tool-call deltas,
                            # they would come twice or conflict with the retried call.
                            if events.answer_heard or not self._is_streaming_error_recoverable(streaming_error):
                                raise
                            logger.warning(f"The stream broke, asking again without streaming: {streaming_error}")
                            use_streaming = False
                            broken_stream = events
                            # The broken reply's finish reason says nothing about its replacement.
                            self._last_stop_reason = _stop_before

                    if use_streaming:
                        reasoning = _reasoning_key(self.model, None, tool_calls)
                        # A continuation seam keeps even a part that is only spaces.
                        if not (self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated") and not _continuation.text:
                            response_text = _unless_blank(response_text)

                        # We already have tool_calls from streaming if supported
                        # No need for a second API call!
                    else:
                        # Non-streaming approach (when tools require it or streaming is disabled)
                        tool_response = await self._acompletion_with_retry(
                            **self._build_completion_params(
                                messages=messages,
                                temperature=temperature,
                                stream=False,
                                tools=formatted_tools,
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                            )
                        )
                        _final_llm_response = tool_response
                        # Handle None content from Gemini
                        _tool_msg = self._first_choice_message(tool_response)
                        response_content = _field(_tool_msg, "content")
                        response_text = response_content if response_content is not None else ""
                        tool_calls = _field(_tool_msg, "tool_calls") or []
                        reasoning_content = _message_reasoning(_tool_msg) if reasoning_steps else None
                        reasoning = _reasoning_key(self.model, _tool_msg, tool_calls)
                        if broken_stream is not None:
                            # The listener heard the request start: give it the answer and the end.
                            from types import SimpleNamespace
                            broken_stream.delta(SimpleNamespace(
                                content=response_content, reasoning_content=None, tool_calls=None))
                            broken_stream.end()

                        # Debug logging for Gemini responses
                        if self._is_gemini_model():
                            logger.debug(f"Gemini response content: {response_content} -> {response_text}")
                            logger.debug(f"Gemini tool calls: {tool_calls}")
                        
                        has_tool_calls = bool(tool_calls)
                        if verbose and not interaction_displayed:
                            # Display the complete response at once
                            _get_display_functions()['display_interaction'](
                                original_prompt,
                                f"Answer:\n{response_text}" if reasoning_content and response_text
                                else response_text or (f"Reasoning:\n{reasoning_content}" if reasoning_content else ""),
                                **({
                                    "_display_prefix": f"Reasoning:\n{reasoning_content}",
                                    "_callback_response": response_text,
                                    **({"_intermediate": True} if has_tool_calls else {}),
                                } if reasoning_content and response_text else (
                                    {"_intermediate": True} if (reasoning_content or has_tool_calls) else {}
                                )),
                                markdown=markdown,
                                generation_time=time.time() - start_time,
                                console=self.console,
                                agent_name=agent_name,
                                agent_role=agent_role,
                                agent_tools=agent_tools,
                                task_name=task_name,
                                task_description=task_description,
                                task_id=task_id
                            )
                            interaction_displayed = bool(response_text or not reasoning_content) and not has_tool_calls

                    tool_calls = tool_calls or self._recover_text_tool_calls(response_text, formatted_tools)

                    # Force tool usage / repair: applied AFTER both the streaming
                    # and non-streaming branches converge so a streaming-with-tools
                    # provider still honours the policy the sync path applies. Both
                    # lived inline in get_response only, so `max_tool_repairs` and
                    # `force_tool_usage` were accepted from the caller -- and set by
                    # OllamaAdapter for every Ollama LLM -- then silently ignored the
                    # moment the agent was awaited.
                    _force = self._force_tool_usage_message(response_text, tool_calls, formatted_tools, iteration_count)
                    if _force is not None:
                        logger.debug(f"[OLLAMA_RELIABILITY] Force tool usage triggered (async). Adding prompt for tools: {self._get_tool_names_for_prompt(formatted_tools)}")
                        messages.append({
                            "role": "user",
                            "content": _force
                        })
                        iteration_count += 1
                        continue

                    _repair = self._tool_repair_message(tool_calls, formatted_tools)
                    if _repair is not None:
                        logger.debug(f"[OLLAMA_RELIABILITY] Tool call repair attempt (async) {self._current_repair_count}/{self.max_tool_repairs}")
                        messages.append({
                            "role": "user",
                            "content": _repair
                        })
                        iteration_count += 1
                        tool_calls = None  # Clear invalid tool calls
                        continue
                    self._current_repair_count = 0

                # Now handle tools if we have them (either from streaming or non-streaming)
                if tools and execute_tool_fn and tool_calls:
                    self._release_tool_choice(kwargs)
                    # G2: Second cancel check immediately before dispatching
                    # tools so a /stop mid-iteration skips running them.
                    if _is_cancelled():
                        reason = _cancel_reason()
                        logger.debug(f"Async LLM tool loop cancelled before tool dispatch: {reason}")
                        return _prepare_return_value(f"Task interrupted: {reason}")
                    # Apply the cap BEFORE recording the assistant turn so every
                    # declared tool_call_id gets exactly one tool reply.
                    # Guardrail: Check tool call limit to prevent infinite loops
                    # Allow execution if we haven't reached the limit yet, but limit the batch size
                    if tool_call_count >= max_tool_calls_per_turn:
                        logger.warning(f"Tool call limit reached ({max_tool_calls_per_turn}). Stopping to prevent infinite loop.")
                        self._last_stop_reason = "max_steps"
                        if not (final_response_text and final_response_text.strip()):
                            final_response_text, final_response = await self._aanswer_after_tool_limit(
                                messages, max_tool_calls_per_turn, accumulated_tool_results, temperature, formatted_tools,
                                dict(kwargs, output_json=output_json, output_pydantic=output_pydantic), agent_name=agent_name)
                            _final_llm_response = final_response or _final_llm_response
                            self._emit_tool_limit_answer(
                                final_response_text, kwargs.get("emit_events"), kwargs.get("stream_callback"))
                        break
                    elif tool_call_count + len(tool_calls) > max_tool_calls_per_turn:
                        # Limit the batch to stay within the total limit
                        remaining_calls = max_tool_calls_per_turn - tool_call_count
                        tool_calls = tool_calls[:remaining_calls]
                        logger.warning(f"Limiting batch to {remaining_calls} tool calls to stay within limit of {max_tool_calls_per_turn}.")
                    
                    # Convert tool_calls to a serializable format for all providers
                    round_start = len(messages)
                    serializable_tool_calls = self._serialize_tool_calls(tool_calls)
                    # Check if it's Ollama provider
                    if self._is_ollama_provider():
                        # For Ollama, only include role and content
                        messages.append({
                            "role": "assistant",
                            "content": response_text
                        })
                    else:
                        # For other providers, include tool_calls
                        messages.append({
                            "role": "assistant",
                            "content": response_text,
                            "tool_calls": serializable_tool_calls,
                            **reasoning,
                        })
                    
                    tool_results = []  # Store current iteration tool results
                    # Collect media-bearing follow-up messages so they are
                    # flushed only AFTER every tool reply for this assistant
                    # turn, keeping all tool replies consecutive (provider contract).
                    _deferred_media_followups: List[Dict[str, Any]] = []
                    # First pass: parse/validate every call and record a plan so
                    # the valid dispatches can be batched (concurrently when
                    # parallel_tool_calls is set) while preserving call order.
                    _call_plan = []  # ('error', msg) | ('call', fn, args, tc_id)
                    _dispatch_specs = []
                    _batch_results = []
                    for tool_call in tool_calls:
                        # Handle both object and dict access patterns
                        is_ollama = self._is_ollama_provider()
                        function_name, arguments, tool_call_id = self._extract_tool_call_info(tool_call, is_ollama)

                        if self._tool_arguments_parse_failed(arguments):
                            skipped_ids.add(tool_call_id)
                            # Do NOT dispatch with {}: surface a retryable error.
                            _call_plan.append(('error', self._tool_parse_error_message(function_name, tool_call_id)))
                            continue

                        # Validate and filter arguments for Ollama provider.
                        # In the sequential Ollama path, defer resolution and
                        # validation until immediately before dispatch; this
                        # lets a later call consume an earlier result from the
                        # same assistant turn.
                        if is_ollama and tools:
                            if parallel_tool_calls:
                                arguments = self._resolve_ollama_chained_args(
                                    arguments, ollama_tool_result_mapping, function_name, tools
                                )
                                arguments = self._validate_and_filter_ollama_arguments(
                                    function_name, arguments, tools
                                )

                        if is_ollama and not parallel_tool_calls:
                            arguments = self._resolve_ollama_chained_args(
                                arguments, ollama_tool_result_mapping, function_name, tools
                            )
                            if tools:
                                arguments = self._validate_and_filter_ollama_arguments(
                                    function_name, arguments, tools
                                )

                        _call_plan.append(('call', function_name, arguments, tool_call_id))
                        if is_ollama and not parallel_tool_calls:
                            _batch_results.append(await _dispatch_tool(
                                function_name, arguments, tool_call_id, iteration_count))
                            if _ollama_tool_result_is_successful(_batch_results[-1]):
                                self._record_ollama_tool_result(
                                    ollama_tool_result_mapping, function_name,
                                    _batch_results[-1],
                                )
                        else:
                            _dispatch_specs.append((function_name, arguments, tool_call_id))

                    if not (is_ollama and not parallel_tool_calls):
                        _batch_results = await _dispatch_tool_batch(
                            _dispatch_specs, iteration_count
                        )
                    _result_iter = iter(_batch_results)
                    for _plan in _call_plan:
                        if _plan[0] == 'error':
                            messages.append(_plan[1])
                            continue
                        _, function_name, arguments, tool_call_id = _plan
                        tool_result = next(_result_iter)
                        tool_call_count += 1  # Increment tool call counter for guardrails
                        tool_results.append(tool_result)  # Store the result
                        accumulated_tool_results.append(tool_result)  # Accumulate across iterations

                        if is_ollama and _ollama_tool_result_is_successful(tool_result):
                            self._record_ollama_tool_result(
                                ollama_tool_result_mapping, function_name, tool_result
                            )

                        if verbose:
                            display_message = f"Agent {agent_name} called function '{function_name}' with arguments: {arguments}\n"
                            if tool_result is not None:
                                display_message += f"Function returned: {tool_result}"
                            else:
                                display_message += "Function returned no output"
                            _get_display_functions()['display_tool_call'](display_message, console=self.console, notify=False)
                        notify_tool_call(function_name, arguments, tool_result, agent_name=agent_name)
                        # Check for multimodal tool results FIRST (including Ollama VLMs)
                        if self._try_append_multimodal_tool_result(
                            messages, tool_result, tool_call_id,
                            function_name=function_name,
                            deferred_followups=_deferred_media_followups,
                        ):
                            # Multimodal result (image/file) emitted as model-visible parts
                            pass
                        elif self._is_ollama_provider():
                            # For Ollama, use user role and format as natural language
                            messages.append(self._format_ollama_tool_result_message(function_name, tool_result))
                        else:
                            # For other providers, use tool role with tool_call_id
                            messages.append(self._create_tool_message(
                                function_name, tool_result, tool_call_id, is_ollama=False))

                    # Flush deferred media follow-ups after all tool replies
                    # for this turn have been appended (provider contract).
                    if _deferred_media_followups:
                        messages.extend(_deferred_media_followups)
                    _stage_tool_turns(tool_turns, messages, round_start, skipped_ids)

                    # For Ollama, add explicit prompt if we need a final answer
                    if self._is_ollama_provider() and iteration_count > 0:
                        # Add an explicit prompt for Ollama to generate the final answer
                        messages.append({
                            "role": "user", 
                            "content": self.OLLAMA_FINAL_ANSWER_PROMPT
                        })
                    
                    # A tool may have cancelled the turn: stop before the
                    # next model call, as the sync loop does (F-14).
                    if _is_cancelled():
                        reason = _cancel_reason()
                        logger.debug(f"Async LLM tool loop cancelled after tool dispatch: {reason}")
                        return _prepare_return_value(f"Task interrupted: {reason}")

                    # Special handling for Ollama to prevent infinite loops
                    # Only generate summary after multiple iterations to allow sequential execution
                    should_break, tool_summary_text, iteration_count = self._handle_ollama_sequential_logic(
                        iteration_count, accumulated_tool_results, response_text, messages
                    )
                    if should_break:
                        final_response_text = tool_summary_text
                        # Reset interaction_displayed to ensure final summary is shown
                        interaction_displayed = False
                        break

                    # Safety check: prevent infinite loops for any provider
                    if iteration_count + 1 >= max_iterations:
                        self._last_stop_reason = "max_steps"
                        _inject_steering(messages)
                        final_response_text = await self._finalise_on_limit_async(
                            messages, response_text, temperature=temperature, agent_name=agent_name,
                            **{k: v for k, v in kwargs.items() if k != 'reasoning_steps'}
                        )
                        break

                    # Continue the loop so the next iteration makes the
                    # single post-tool model call, as the sync loop does.
                    iteration_count += 1
                    response_text = ""
                    continue
                else:
                    # No tool calls, we're done with this iteration
                    
                    # Special early stopping logic for Ollama when tool results are available
                    # Ollama often provides empty responses after successful tool execution
                    if self._provider_adapter.handle_empty_response_with_tools({
                        'iteration_count': iteration_count,
                        'accumulated_tool_results': accumulated_tool_results,
                        'response_text': response_text or '',
                    }):
                        # Generate coherent response from tool results
                        tool_summary = self._generate_ollama_tool_summary(accumulated_tool_results, response_text)
                        if tool_summary:
                            final_response_text = tool_summary
                            # Reset interaction_displayed to ensure final summary is shown
                            interaction_displayed = False
                            break
                    
                    if _continuation.take(messages, response_text, self._last_stop_reason == "length_truncated" and _stop_before != "length_truncated"):
                        self._last_stop_reason = "completed"
                        response_text = ""
                        continue
                    response_text = _continuation.stitch(response_text)
                    # If we've executed tools in previous iterations, this response contains the final answer
                    if iteration_count > 0 and not final_response_text:
                        final_response_text = _unless_blank(response_text)
                    break

            # Preserve tool-loop finalization for structured output and reflection.
            response_text = _unless_blank(final_response_text) or _unless_blank(response_text)

            # Handle output formatting
            if output_json or output_pydantic:
                if verbose and not interaction_displayed:
                    _get_display_functions()['display_interaction'](original_prompt, response_text, markdown=markdown,
                                     generation_time=time.time() - start_time, console=self.console,
                                     agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                     task_name=task_name, task_description=task_description, task_id=task_id)
                    interaction_displayed = True
                return _prepare_return_value(response_text)

            if not self_reflect:
                display_text = response_text  # the tool loop's answer, "" when only spaces
                
                # Display with stored reasoning content if available
                if verbose and not interaction_displayed:
                    if stored_reasoning_content:
                        _get_display_functions()['display_interaction'](
                            original_prompt,
                            f"Reasoning:\n{stored_reasoning_content}\n\nAnswer:\n{display_text}",
                            markdown=markdown,
                            generation_time=time.time() - start_time,
                            console=self.console,
                            agent_name=agent_name,
                            agent_role=agent_role,
                            agent_tools=agent_tools,
                            task_name=task_name,
                            task_description=task_description,
                            task_id=task_id
                        )
                    else:
                        _get_display_functions()['display_interaction'](original_prompt, display_text, markdown=markdown,
                                         generation_time=time.time() - start_time, console=self.console,
                                         agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                         task_name=task_name, task_description=task_description, task_id=task_id)
                    interaction_displayed = True
                
                # Return reasoning content if reasoning_steps is True and we have it
                if reasoning_steps and stored_reasoning_content:
                    return _prepare_return_value(stored_reasoning_content)
                return _prepare_return_value(display_text)

            # Handle self-reflection
            reflection_prompt = f"""
Reflect on your previous response: '{response_text}'.
Identify any flaws, improvements, or actions.
Provide a "satisfactory" status ('yes' or 'no').
Output MUST be JSON with 'reflection' and 'satisfactory'.
            """
            
            reflection_messages = messages + [
                {"role": "assistant", "content": response_text},
                {"role": "user", "content": reflection_prompt}
            ]

            # If reasoning_steps is True, do a single non-streaming call to capture reasoning
            if reasoning_steps:
                reflection_resp = await self._acompletion_with_retry(
                    **self._build_completion_params(
                        messages=reflection_messages,
                        temperature=temperature,
                        stream=False,  # Force non-streaming
                        response_format={"type": "json_object"},
                        output_json=output_json,
                        output_pydantic=output_pydantic,
                        **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                    )
                )
                # Grab reflection text and optional reasoning
                reasoning_content = _message_reasoning(reflection_resp["choices"][0]["message"])
                reflection_text = reflection_resp["choices"][0]["message"]["content"]

                # Optionally display reasoning if present
                if verbose and reasoning_content:
                    _get_display_functions()['display_interaction'](
                        "Reflection reasoning:",
                        f"Reflection result:\n{reflection_text}",
                        _display_prefix=reasoning_content,
                        _intermediate=True,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
                elif verbose:
                    _get_display_functions()['display_interaction'](
                        "Self-reflection (non-streaming):",
                        reflection_text,
                        _intermediate=True,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        console=self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
            else:
                # Existing streaming approach
                if verbose:
                    with _get_live()(_get_display_functions()['display_generating']("", start_time), console=self.console, refresh_per_second=4) as live:
                        reflection_text = ""
                        async for chunk in await self._acompletion_with_retry(
                            **self._build_completion_params(
                                messages=reflection_messages,
                                temperature=temperature,
                                stream=stream,
                                response_format={"type": "json_object"},
                                output_json=output_json,
                                output_pydantic=output_pydantic,
                                **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                            )
                        ):
                            if chunk and chunk.choices and chunk.choices[0].delta.content:
                                content = chunk.choices[0].delta.content
                                reflection_text += content
                                live.update(_get_display_functions()['display_generating'](reflection_text, start_time))
                else:
                    reflection_text = ""
                    async for chunk in await self._acompletion_with_retry(
                        **self._build_completion_params(
                            messages=reflection_messages,
                            temperature=temperature,
                            stream=stream,
                            response_format={"type": "json_object"},
                            output_json=output_json,
                            output_pydantic=output_pydantic,
                            **{k:v for k,v in kwargs.items() if k != 'reasoning_steps'}
                        )
                    ):
                        if chunk and chunk.choices and chunk.choices[0].delta.content:
                            reflection_text += chunk.choices[0].delta.content

            while True:  # Add loop for reflection handling
                try:
                    reflection_data = json.loads(reflection_text)
                    satisfactory = reflection_data.get("satisfactory", "no").lower() == "yes"

                    if verbose:
                        _get_display_functions()['display_self_reflection'](
                            f"Agent {agent_name} self reflection: reflection='{reflection_data['reflection']}' satisfactory='{reflection_data['satisfactory']}'",
                            console=self.console
                        )

                    if satisfactory and reflection_count >= min_reflect - 1:
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                             generation_time=time.time() - start_time, console=self.console,
                                             agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                             task_name=task_name, task_description=task_description, task_id=task_id)
                            interaction_displayed = True
                        return _prepare_return_value(response_text)

                    if reflection_count >= max_reflect - 1:
                        if verbose and not interaction_displayed:
                            _get_display_functions()['display_interaction'](prompt, response_text, markdown=markdown,
                                             generation_time=time.time() - start_time, console=self.console,
                                             agent_name=agent_name, agent_role=agent_role, agent_tools=agent_tools,
                                             task_name=task_name, task_description=task_description, task_id=task_id)
                            interaction_displayed = True
                        return _prepare_return_value(response_text)

                    reflection_count += 1
                    messages.extend([
                        {"role": "assistant", "content": response_text},
                        {"role": "user", "content": reflection_prompt},
                        {"role": "assistant", "content": reflection_text},
                        {"role": "user", "content": "Now regenerate your response using the reflection you made"}
                    ])
                    continue  # Now properly in a loop

                except json.JSONDecodeError:
                    reflection_count += 1
                    if reflection_count >= max_reflect:
                        return _prepare_return_value(response_text)
                    continue  # Now properly in a loop
            
        except _AgentRequestCancelled as cancelled:
            return _prepare_return_value(f"Task interrupted: {cancelled}")
        except Exception as error:
            if isinstance(error, ToolExecutionError):
                self._keep_tool_turns(error, tool_turns, messages, skipped_ids)
            if LLMContextLengthExceededException(str(error))._is_context_limit_error(str(error)):
                raise LLMContextLengthExceededException(str(error))
            _get_display_functions()['display_error'](f"Error in get_response_async: {str(error)}")
            raise
            
        # Log completion time if in debug mode
        if get_logger().getEffectiveLevel() == logging.DEBUG:
            total_time = time.time() - start_time
            logger.debug(f"get_response_async completed in {total_time:.2f} seconds")

    def can_use_tools(self) -> bool:
        """Check if this model can use tool functions"""
        try:
            import litellm
            allowed_params = litellm.get_supported_openai_params(model=self.model)
            return "response_format" in allowed_params
        except ImportError:
            raise ImportError(
                "LiteLLM is required but not installed. "
                "Please install it with: pip install 'praisonaiagents[llm]'"
            )
        except Exception as e:
            # Model capability check failed - assume not supported
            logger.debug(f"Model capability check failed for {self.model}: {e}")
            return False

    def can_use_stop_words(self) -> bool:
        """Check if this model supports stop words"""
        try:
            import litellm
            allowed_params = litellm.get_supported_openai_params(model=self.model)
            return "stop" in allowed_params
        except ImportError:
            raise ImportError(
                "LiteLLM is required but not installed. "
                "Please install it with: pip install 'praisonaiagents[llm]'"
            )
        except Exception as e:
            # Model capability check failed - assume not supported
            logger.debug(f"Model capability check failed for {self.model}: {e}")
            return False

    def get_context_size(self) -> int:
        """Get safe input size limit for this model"""
        for model_prefix, size in self.MODEL_WINDOWS.items():
            if self.model.startswith(model_prefix):
                return size
        return 4000  # Safe default

    def _setup_event_tracking(self, events: List[Any]) -> None:
        """Setup callback functions for tracking model usage.

        ``litellm.success_callback``, ``litellm._async_success_callback`` and
        ``litellm.callbacks`` are process-global lists shared by every LLM
        instance. Overwriting (or type-based stripping of) them wipes callbacks
        registered by other concurrent agents — or by the application itself via
        litellm's documented ``litellm.success_callback.append(...)`` extension
        point. So we merge into each list instead: only the callbacks *this*
        instance previously registered are removed, and unrelated instances'
        callbacks are never touched. An empty ``events`` list is a no-op. The
        whole read-modify-write is guarded by a module-level lock so concurrent
        instances can't corrupt the shared lists.
        """
        if not events:
            return

        try:
            import litellm
        except ImportError:
            raise ImportError(
                "LiteLLM is required but not installed. "
                "Please install it with: pip install 'praisonaiagents[llm]'"
            )

        with _EVENT_TRACKING_LOCK:
            # Only remove the success callbacks *this* instance registered on a
            # prior call — never strip by type, which would delete another
            # instance's or the application's own callbacks of the same class
            # (e.g. an app-registered ``litellm.success_callback.append(...)``).
            for cb in getattr(self, "_registered_success_callbacks", []):
                if cb in litellm.success_callback:
                    litellm.success_callback.remove(cb)
            for cb in getattr(self, "_registered_async_success_callbacks", []):
                if cb in litellm._async_success_callback:
                    litellm._async_success_callback.remove(cb)
            for event in events:
                if event not in litellm.success_callback:
                    litellm.success_callback.append(event)
                if event not in litellm._async_success_callback:
                    litellm._async_success_callback.append(event)
            self._registered_success_callbacks = list(events)
            self._registered_async_success_callbacks = list(events)

            # Merge into the global list rather than replacing it. Only remove the
            # callbacks this instance registered on a prior call, then append the
            # current ones, preserving other instances' callbacks.
            if litellm.callbacks is None:
                litellm.callbacks = []
            for cb in getattr(self, "_registered_callbacks", []):
                if cb in litellm.callbacks:
                    litellm.callbacks.remove(cb)
            for event in events:
                if event not in litellm.callbacks:
                    litellm.callbacks.append(event)
            self._registered_callbacks = list(events)

    def _track_token_usage(self, response: Any, model: str) -> Optional[TokenMetrics]:
        """Extract and track token usage from LLM response."""
        try:
            return self._collect_token_metrics(response, model)
        finally:
            # Outside the collector's error swallowing so the Agent's budget
            # check can raise BudgetExceededError and stop the tool loop.
            sink = _usage_sink.get()
            if sink is not None and sink[0] is self:
                sink[1](response, model)

    def _collect_token_metrics(self, response: Any, model: str) -> Optional[TokenMetrics]:
        if not TokenMetrics or not get_token_collector:
            return None

        try:
            if isinstance(response, dict):
                usage = response.get("usage", {})
            else:
                usage = getattr(response, "usage", None)
            if not usage:
                return None

            def _usage_value(*names: str) -> int:
                return usage_value(usage, *names)

            def _detail_value(detail_names: tuple, name: str) -> int:
                return usage_detail(usage, detail_names, name)

            # Extract token counts
            metrics = TokenMetrics(
                input_tokens=_usage_value("prompt_tokens", "input_tokens"),
                output_tokens=_usage_value("completion_tokens", "output_tokens"),
                cached_tokens=_usage_value("cached_tokens", "cache_read_input_tokens") or _detail_value(
                    ("prompt_tokens_details", "input_tokens_details"),
                    "cached_tokens",
                ),
                reasoning_tokens=_usage_value("reasoning_tokens") or _detail_value(
                    ("completion_tokens_details", "output_tokens_details"),
                    "reasoning_tokens",
                ),
                audio_input_tokens=_usage_value("audio_input_tokens") or _detail_value(
                    ("prompt_tokens_details", "input_tokens_details"),
                    "audio_tokens",
                ),
                audio_output_tokens=_usage_value("audio_output_tokens") or _detail_value(
                    ("completion_tokens_details", "output_tokens_details"),
                    "audio_tokens",
                ),
            )
            
            # Store metrics
            self.last_token_metrics = metrics
            if metrics.cached_tokens > 0 or _usage_value("cache_creation_input_tokens") > 0:
                _cache_now = time.monotonic()
                _conv_var = getattr(self, "_active_loop_conv_key_var", None)
                _conv_key = _conv_var.get() if _conv_var is not None else None
                if _conv_key is not None:
                    _cache_map = getattr(self, "_loop_cache_activity", None)
                    if not isinstance(_cache_map, dict):
                        _cache_map = self._loop_cache_activity = {}
                    if len(_cache_map) >= 64:
                        _cache_map.clear()
                    _cache_map[(_conv_key, self.model)] = _cache_now
                else:
                    self._last_prompt_cache_at = _cache_now
                    _loop_compactor = getattr(self, "_loop_compactor", None)
                    if _loop_compactor is not None:
                        _loop_compactor.note_cache_activity(now=_cache_now)
            
            # Update session metrics
            if not self.session_token_metrics:
                self.session_token_metrics = TokenMetrics()
            self.session_token_metrics = self.session_token_metrics + metrics
            
            # Track in global collector
            # Extract provider from model string (e.g., 'openai' from 'openai/gpt-4o-mini')
            provider = model.split('/')[0] if '/' in model else 'litellm'
            get_token_collector().track_tokens(
                model=model,
                agent=self.current_agent_name,
                metrics=metrics,
                metadata={
                    "provider": provider,
                    "stream": False
                },
                agent_id=self.current_agent_id,
            )
            
            return metrics
            
        except Exception as e:
            if self.verbose:
                logger.warning(f"Failed to track token usage: {e}")
            return None
    
    def _first_choice_message(self, response: Any) -> Any:
        """Read a completion, preserving recognized provider terminal outcomes."""
        stop_reason = self._record_finish_reason(response)
        choices = _field(response, "choices")
        if not choices and stop_reason is None:
            raise LLMResponseError("The model server returned no choices.")
        message = _field(choices[0], "message") if choices else None
        if message is None and stop_reason is None:
            raise LLMResponseError("The model server returned a choice without a message.")
        return message

    def _record_finish_reason(self, response: Union[Dict[str, Any], Any]) -> Optional[str]:
        """Classify the provider ``finish_reason``/refusal and record it.

        Sets ``self._last_stop_reason`` to a distinct provider block/refusal/
        truncation reason (``content_filtered | refused | length_truncated``)
        when the last completion was blocked, so a blocked/refused/truncated turn
        is surfaced as an explicit terminal reason instead of a silent empty
        ``completed``. A known Responses incomplete reason also replaces an
        earlier refusal delta so tool continuation cannot clear that outcome.
        Other prior terminal reasons, including ``max_steps``, remain sticky. Absent or
        unrecognised finish reasons are a no-op — zero overhead on success.
        """
        try:
            choices = _field(response, "choices") or []
            if choices:
                choice = choices[0]
                finish_reason = _field(choice, "finish_reason")
                msg = _field(choice, "message")
                refusal = _field(msg, "refusal")
                if not refusal:
                    # LiteLLM can keep the provider's refusal in this mapping.
                    refusal = _field(_field(msg, "provider_specific_fields"), "refusal")
            else:
                from .openai_client import OpenAIClient
                finish_reason = OpenAIClient._responses_incomplete_finish_reason(response)
                refusal = OpenAIClient._extract_responses_refusal(response)
            if finish_reason is None and not refusal:
                return None
            from ..agent.run_outcome import classify_finish_reason
            responses_incomplete = not choices and finish_reason is not None
            reason = classify_finish_reason(finish_reason, None if responses_incomplete else refusal)
            if reason is not None and (
                self._last_stop_reason == "completed"
                or (responses_incomplete and self._last_stop_reason == "refused")
            ):
                self._last_stop_reason = reason
            return reason
        except Exception:
            # Never let outcome classification break the response path.
            return None

    def _record_stream_finish(self, chunk: Any) -> None:
        """Record a streamed chunk's ``finish_reason`` (e.g. ``length``) if present."""
        if chunk and getattr(chunk, "choices", None) and getattr(chunk.choices[0], "finish_reason", None):
            self._record_finish_reason(chunk)

    def _extract_token_usage(self, response: Union[Dict[str, Any], Any]) -> Optional[TokenUsage]:
        """Extract token usage from LiteLLM response for public API."""
        try:
            usage = None
            
            # Handle both dict and ModelResponse object formats
            if isinstance(response, dict):
                usage = response.get("usage", {})
            else:
                # ModelResponse object
                usage = getattr(response, 'usage', None)
            
            if not usage:
                return None

            # Read a value under any of the given names, supporting both dict and
            # object usage. The Responses API reports input_tokens/output_tokens
            # instead of prompt_tokens/completion_tokens, so accept both spellings
            # (mirroring _track_token_usage) to avoid returning zero counts.
            def _usage_value(*names: str) -> int:
                return usage_value(usage, *names)

            return TokenUsage(
                prompt_tokens=_usage_value("prompt_tokens", "input_tokens"),
                completion_tokens=_usage_value("completion_tokens", "output_tokens"),
                total_tokens=_usage_value("total_tokens"),
                cached_tokens=_usage_value("cached_tokens") or usage_detail(
                    usage, ("prompt_tokens_details", "input_tokens_details"), "cached_tokens"
                ),
                reasoning_tokens=_usage_value("reasoning_tokens") or usage_detail(
                    usage, ("completion_tokens_details", "output_tokens_details"), "reasoning_tokens"
                ),
                audio_input_tokens=_usage_value("audio_input_tokens"),
                audio_output_tokens=_usage_value("audio_output_tokens"),
            )
                
        except Exception as e:
            if self.verbose:
                logger.warning(f"Failed to extract token usage: {e}")
            return None
    
    @staticmethod
    def _stop_reason_context():
        """Identify the calling thread and, when present, asyncio task."""
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        return threading.get_ident(), id(task) if task is not None else None

    @contextmanager
    def _stop_reason_scope(self):
        """Restore an active parent's binding when a nested call returns.

        A call that ends normally reports its reason again: a tool may have run
        another turn of the same agent, which reported its own meanwhile.
        """
        owner = self._stop_reason_context()
        active = getattr(self, "_stop_reason_active_var", None)
        if active is None:
            active = contextvars.ContextVar("stop_reason_active", default=None)
            self._stop_reason_active_var = active
        nested = active.get() == owner
        active_token = active.set(owner)
        reason = getattr(self, "_last_stop_reason_var", None)
        if reason is None:
            reason = contextvars.ContextVar("last_stop_reason", default=None)
            self._last_stop_reason_var = reason
        reason_token = reason.set((owner, "completed"))
        sink = _stop_reason_sink.get()
        own_call = nested and _outer_stop_reason_sink.get() is sink  # not another agent's turn
        sink_token = _outer_stop_reason_sink.set(sink)
        try:
            yield
            if not own_call:
                self._report_stop_reason(reason.get()[1])
        finally:
            _outer_stop_reason_sink.reset(sink_token)
            result = reason.get()
            reason.reset(reason_token)
            active.reset(active_token)
            if nested:
                self._last_stop_reason_fallback = reason.get()
                if own_call:
                    self._report_stop_reason(reason.get()[1])
            else:
                reason.set(result)
                self._last_stop_reason_fallback = result

    @property
    def _last_stop_reason(self) -> str:
        """Terminal outcome in the calling task or thread.

        Concurrent request callers retain their own reason. A synchronous
        observer after asyncio.run on the same thread reads the latest async
        result, rather than a stale reason left in its outer context.
        """
        var = getattr(self, "_last_stop_reason_var", None)
        binding = var.get() if var is not None else None
        owner = self._stop_reason_context()
        latest_owner, latest_reason = getattr(
            self, "_last_stop_reason_fallback", (None, "completed")
        )
        if binding is None or binding[0] != owner:
            return latest_reason
        active = getattr(self, "_stop_reason_active_var", None)
        if active is not None and active.get() == owner:
            return binding[1]
        if (
            owner[1] is None and latest_owner is not None
            and latest_owner[0] == owner[0] and latest_owner[1] is not None
        ):
            return latest_reason
        return binding[1]

    @_last_stop_reason.setter
    def _last_stop_reason(self, reason: str) -> None:
        """Record an outcome without changing concurrent callers' bindings."""
        var = getattr(self, "_last_stop_reason_var", None)
        if var is None:
            var = contextvars.ContextVar("last_stop_reason", default=None)
            self._last_stop_reason_var = var
        binding = (self._stop_reason_context(), reason)
        var.set(binding)
        self._last_stop_reason_fallback = binding
        self._report_stop_reason(reason)

    def _report_stop_reason(self, reason: str) -> None:
        """Tell the Agent whose turn this LLM serves, if any, why it stopped."""
        sink = _stop_reason_sink.get()
        if sink is not None and sink[0] is self:
            sink[1](reason)

    @property
    def current_agent_name(self) -> Optional[str]:
        """Task-local name of the agent currently driving this LLM.

        Backed by a per-instance ContextVar so concurrent agents sharing one
        LLM instance each read/write their own value instead of racing on a
        shared attribute (issues #5052/#3933).
        """
        var = getattr(self, "_current_agent_name_var", None)
        if var is None:
            return None
        return var.get()

    @current_agent_name.setter
    def current_agent_name(self, agent_name: Optional[str]) -> None:
        var = getattr(self, "_current_agent_name_var", None)
        if var is None:
            var = contextvars.ContextVar(
                "current_agent_name", default=None
            )
            self._current_agent_name_var = var
        var.set(agent_name)

    @property
    def current_agent_id(self) -> Optional[str]:
        """Stable per-agent identity for token aggregation (issue #5052)."""
        var = getattr(self, "_current_agent_id_var", None)
        if var is None:
            return None
        return var.get()

    @current_agent_id.setter
    def current_agent_id(self, agent_id: Optional[str]) -> None:
        var = getattr(self, "_current_agent_id_var", None)
        if var is None:
            var = contextvars.ContextVar("current_agent_id", default=None)
            self._current_agent_id_var = var
        var.set(agent_id)

    def set_current_agent(
        self,
        agent_name: Optional[str],
        agent_id: Optional[str] = None,
    ) -> None:
        """Set task-local agent attribution for token tracking."""
        self.current_agent_name = agent_name
        self.current_agent_id = agent_id

    def __deepcopy__(self, memo):
        """Deep-copy the LLM with fresh attribution and outcome ContextVars.

        ``contextvars.ContextVar`` has no ``__deepcopy__``/``__reduce__`` and is
        not copyable/pickleable, so ``Agent.__deepcopy__`` (which recursively
        copies ``_llm_instance`` per gateway channel, issue #5052) would raise
        ``TypeError: cannot pickle ContextVar``. Every other attribute is copied
        normally, brand-new ContextVars start the clone's attribution clean, and
        direct thread locks on LLM subclasses get fresh locks. The configured
        built-in rate limiter remains shared so copies use the same quota.
        """
        limiter = getattr(self, "_rate_limiter", None)
        if limiter is not None:
            from .rate_limiter import RateLimiter

            if type(limiter) is RateLimiter:
                memo.setdefault(id(limiter), limiter)

        cls = self.__class__
        clone = cls.__new__(cls)
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key == "_responses_continuation":
                clone.__dict__[key] = None
                continue
            if key == "_current_agent_name_var":
                clone.__dict__[key] = contextvars.ContextVar(
                    "praison_llm_current_agent_name", default=None
                )
                continue
            if key == "_last_stop_reason_var":
                clone.__dict__[key] = contextvars.ContextVar(
                    "last_stop_reason", default=None
                )
                continue
            if key == "_stop_reason_active_var":
                clone.__dict__[key] = contextvars.ContextVar(
                    "stop_reason_active", default=None
                )
                continue
            if key == "_last_stop_reason_fallback":
                clone.__dict__[key] = (None, "completed")
                continue
            if key == "_current_agent_id_var":
                clone.__dict__[key] = contextvars.ContextVar(
                    "current_agent_id", default=None
                )
                continue
            if key == "_active_loop_conv_key_var":
                clone.__dict__[key] = contextvars.ContextVar(
                    "praison_llm_loop_conv_key", default=None
                )
                continue
            if key in ("_loop_compactor", "_loop_compactor_model", "_last_prompt_cache_at"):
                clone.__dict__[key] = None
                continue
            if key in ("_loop_managed_tokens", "_loop_cache_activity"):
                clone.__dict__[key] = {}
                continue
            if type(value) is type(threading.RLock()):
                clone.__dict__[key] = threading.RLock()
                continue
            if type(value) is type(threading.Lock()):
                clone.__dict__[key] = threading.Lock()
                continue
            clone.__dict__[key] = copy.deepcopy(value, memo)
        return clone

    def _resolve_openai_compatible_model(self) -> str:
        """Route a bare model name through the OpenAI-compatible client.

        When a custom ``base_url`` is set but the model has no ``provider/``
        prefix (e.g. ``deepseek-v4-flash`` against an OpenAI-compatible host),
        LiteLLM cannot infer a provider and raises "LLM Provider NOT provided".
        Prefixing ``openai/`` makes LiteLLM use its OpenAI Chat Completions
        client against the supplied ``base_url``. Anthropic/Gemini/Ollama models
        are left untouched so their native adapters still apply.

        The effective base_url is either the instance ``base_url`` or one
        injected by a subscription auth provider (e.g. qwen-cli/codex resolve a
        Chat-Completions host at request time). Both paths need routing so a
        bare model under subscription auth does not reach LiteLLM unprefixed.
        """
        model = self.model
        if not isinstance(model, str):
            return model
        # llama.cpp's llama-server speaks OpenAI, but litellm knows no
        # "llama_cpp/" provider -- it raised "LLM Provider NOT provided" and
        # then retried four times before returning None. We accept the prefix
        # because it names a real local engine, so we must also make it
        # routable: strip it and let the OpenAI client handle the base_url.
        for _local_prefix in ("llama_cpp/", "llamacpp/"):
            if model.startswith(_local_prefix):
                return f"openai/{model[len(_local_prefix):]}"
        # NVIDIA NIM ids start with "nvidia/", which litellm does not know;
        # its route is "nvidia_nim/".
        from .model_providers import to_litellm_nvidia_nim
        nim_model = to_litellm_nvidia_nim(model)
        if nim_model:
            return nim_model
        if "/" in model:
            return model
        effective_base_url = self.base_url
        if not effective_base_url:
            creds = self._resolve_subscription_creds()
            if creds and getattr(creds, "base_url", None):
                effective_base_url = creds.base_url
        if not effective_base_url:
            # LiteLLM's OpenAI client reads the address from the environment itself, also
            # an Ollama one. Only a name that LiteLLM cannot place needs the prefix to get there.
            from .openai_client import _env_base_url
            if not _env_base_url() or self._litellm_knows(model):
                return model
            return f"openai/{model}" if self._detect_provider() in ("openai", "ollama") else model
        if self._detect_provider() != "openai":
            return model
        return f"openai/{model}"

    @staticmethod
    def _litellm_knows(model: str) -> bool:
        import litellm
        try:
            litellm.get_llm_provider(model)
        except litellm.BadRequestError:
            return False
        return True

    @staticmethod
    def _crosses_nim_boundary(old_model: Any, new_model: Any) -> bool:
        """True when a model switch moves onto or off the NVIDIA NIM route."""
        return str(old_model or "").startswith("nvidia_nim/") != str(new_model or "").startswith("nvidia_nim/")

    @staticmethod
    def _apply_nvidia_nim_credentials(params: Dict[str, Any]) -> None:
        """Give an ``nvidia_nim/`` request an NVIDIA key, never the OpenAI one.

        litellm reads only NVIDIA_NIM_API_KEY; when that is missing the OpenAI
        SDK falls back to OPENAI_API_KEY and sends it to NVIDIA. Precedence:
        explicit api_key, NVIDIA_NIM_API_KEY, NVIDIA_API_KEY, then a placeholder
        for a local NIM (which accepts any non-empty key).
        """
        if params.get("api_key") or not str(params.get("model", "")).startswith("nvidia_nim/"):
            return
        key = os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("NVIDIA_API_KEY")
        if key:
            params["api_key"] = key
            return
        base = params.get("base_url") or params.get("api_base") or os.environ.get("NVIDIA_NIM_API_BASE")
        if base and "integrate.api.nvidia.com" not in base:
            params["api_key"] = "not-used"
            return
        raise ValueError(
            "NVIDIA_API_KEY is not set — get one at build.nvidia.com, "
            "or pass base_url= for a local NIM"
        )

    def _guard_format_with_tools(self, params: Dict[str, Any]) -> None:
        """Refuse a combination that makes the model fabricate.

        On Ollama a JSON grammar makes the tool-call tag unemittable, so the
        model cannot call the tool and instead invents a confident answer,
        returned with HTTP 200 and no warning. Measured: the same request
        without the grammar calls the tool correctly; with it the model
        returned an invented temperature having never run the tool.

        Raising is what this package's own quirk table prescribes -- a
        fabricated answer that looks right is worse than an error.
        """
        adapter = getattr(self, '_provider_adapter', None)
        if adapter is None or not getattr(adapter, 'format_and_tools_conflict', False):
            return
        if params.get("tools") and params.get("response_format"):
            raise ValueError(
                "This local provider cannot honour a structured-output schema and "
                "tools in the same request: the JSON grammar makes the tool call "
                "unemittable, so the model silently fabricates an answer instead "
                "of calling your tool. Send tools without output_json/output_pydantic, "
                "or drop the tools for this call."
            )

    def _build_completion_params(self, **override_params) -> Dict[str, Any]:
        """Build parameters for litellm completion calls with all necessary config"""
        params = {
            "model": self._resolve_openai_compatible_model(),
        }
        
        # Add optional parameters if they exist
        if self.base_url:
            params["base_url"] = self.base_url
        if self.api_key:
            params["api_key"] = self.api_key
        if self.api_version:
            params["api_version"] = self.api_version
        if self.timeout:
            params["timeout"] = self.timeout
        if self.max_tokens:
            # Set max_tokens here; for reasoning models this is normalized to
            # max_completion_tokens after per-call override_params are merged.
            params["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.presence_penalty is not None:
            params["presence_penalty"] = self.presence_penalty
        if self.frequency_penalty is not None:
            params["frequency_penalty"] = self.frequency_penalty
        if self.logit_bias:
            params["logit_bias"] = self.logit_bias
        if self.response_format:
            params["response_format"] = self.response_format
        if self.seed is not None:
            params["seed"] = self.seed
        if self.logprobs is not None:
            params["logprobs"] = self.logprobs
        if self.top_logprobs is not None:
            params["top_logprobs"] = self.top_logprobs
        if self.stop_phrases:
            params["stop"] = self.stop_phrases
        
        # Add extra settings for provider-specific parameters (e.g., num_ctx for Ollama)
        if self.extra_settings:
            # Filter out internal parameters that shouldn't be passed to the API
            filtered_extra_settings = {k: v for k, v in self.extra_settings.items() if k not in ('metrics', 'network_retry_budget', 'rate_limiter')}
            params.update(filtered_extra_settings)
        
        # Inject subscription credentials if auth provider is set
        creds = self._resolve_subscription_creds()
        if creds:
            # Use litellm's native OAuth detection (auto-detects sk-ant-oat-* and switches to Bearer)
            params["api_key"] = creds.api_key
            if creds.base_url:
                params["base_url"] = creds.base_url
            if creds.headers:
                extra_headers = dict(params.get("extra_headers") or {})
                extra_headers.update(creds.headers)
                params["extra_headers"] = extra_headers
        
        # Override with any provided parameters
        base_model = params.get("model")
        params.update(override_params)
        if self._responses_fallback_marked(self._responses_target_url(override_params)):
            self._rename_responses_options(params)
            # Stay on the same server: completion() lets base_url win, responses() api_base.
            if override_params.get("api_base"):
                params["base_url"] = override_params["api_base"]

        # A per-call or failover-profile model override bypasses
        # _resolve_openai_compatible_model, so route nvidia/ ids here too.
        from .model_providers import require_local_server_address, to_litellm_nvidia_nim
        nim_model = to_litellm_nvidia_nim(params.get("model"))
        if nim_model:
            params["model"] = nim_model
        if self._crosses_nim_boundary(base_model, params.get("model")):
            # The instance key and endpoint belong to the other vendor; let the
            # target's own apply. Per-call values are still honoured.
            for key in ("api_key", "base_url", "api_base"):
                if key not in override_params:
                    params.pop(key, None)
        self._apply_nvidia_nim_credentials(params)
        require_local_server_address(params)

        # Resolve temperature from the instance when the caller did not specify
        # one. Public entry points now default temperature to None so a value
        # configured via Agent(llm={'temperature': ...}) actually reaches the
        # request instead of being silently overridden by a hardcoded 1.0.
        if params.get("temperature") is None:
            if self.temperature is not None:
                params["temperature"] = self.temperature
            else:
                params.pop("temperature", None)
        
        # Handle structured output parameters
        output_json = override_params.get('output_json')
        output_pydantic = override_params.get('output_pydantic')
        
        # Always remove internal PraisonAI parameters that are not native litellm parameters
        # These are used internally by PraisonAI but should not be passed to the LLM API
        internal_params = [
            'output_json', 'output_pydantic',  # Structured output handling
            'reflection', 'self_reflect', 'max_reflect', 'min_reflect', 'reflect_llm',  # Self-reflection
            'verbose', 'markdown',  # Display options
            'agent_name', 'agent_role', 'agent_tools',  # Agent metadata
            'task_name', 'task_description', 'task_id',  # Task metadata
            'execute_tool_fn', 'stream_callback', 'emit_events', 'deferred_history_sink',  # Callbacks
            'console',  # Rich console
            'max_tool_calls_per_turn', 'parallel_tool_calls',  # Tool execution settings
            'in_loop_compaction', 'clear_threshold_pct', 'compact_threshold_pct',  # In-loop context management
            'keep_recent_tool_results',  # In-loop context management
            'reasoning_effort', 'thinking_budget',  # Reasoning-effort (translated below, Issue #4452)
        ]
        for param in internal_params:
            params.pop(param, None)

        # Translate the unified reasoning-effort level to the target provider's
        # native request parameter (Issue #4452): OpenAI/xAI reasoning models get
        # ``reasoning_effort``, Anthropic/Gemini get an extended-thinking budget,
        # and models with no reasoning control are left untouched. A per-call
        # override wins over the instance-level setting; ``off``/unset is a no-op.
        effort = override_params.get('reasoning_effort', self.reasoning_effort)
        if effort is not None:
            from ..thinking.effort import resolve_reasoning_params
            reasoning_params = resolve_reasoning_params(effort, params['model'])
            # Don't clobber an explicit native param the caller already set,
            # whether top-level or nested in extra_body.
            extra_body = params.get('extra_body') or {}
            for key, value in reasoning_params.items():
                if key not in extra_body:
                    params.setdefault(key, value)

        # Reasoning models (o1/o3/gpt-5.x/gpt-6.x) require max_completion_tokens and
        # reject the legacy max_tokens parameter plus several sampling params.
        # Normalize here (after override_params merge) so per-call overrides
        # like max_tokens/temperature cannot reintroduce rejected params.
        from .model_capabilities import is_gpt6_luna_model, is_gpt6_model, is_reasoning_model
        effective_model = params.get('model') or self.model or ''
        is_luna = is_gpt6_luna_model(effective_model)
        if is_luna:
            extra_body = params.get('extra_body') or {}
            current_effort = params.get('reasoning_effort', extra_body.get('reasoning_effort'))
            has_non_default_sampling = (
                ('temperature' in params and params['temperature'] != 1.0)
                or ('top_p' in params and params['top_p'] is not None and params['top_p'] != 1.0)
                or bool(params.get('logprobs'))
            )
            if (params.get('tools') or has_non_default_sampling) and (
                current_effort is None or current_effort == 'none'
            ):
                params['reasoning_effort'] = 'none'
        if is_reasoning_model(effective_model):
            # Map max_tokens -> max_completion_tokens unless the caller already
            # provided max_completion_tokens explicitly (which takes precedence).
            if 'max_tokens' in params:
                params.setdefault('max_completion_tokens', params['max_tokens'])
                params.pop('max_tokens', None)
            keep_sampling = (
                {'temperature', 'top_p', 'logprobs', 'top_logprobs'}
                if (is_luna and params.get('reasoning_effort') == 'none')
                else ()
            )
            for param in ('temperature', 'top_p', 'presence_penalty',
                          'frequency_penalty', 'logit_bias', 'logprobs', 'top_logprobs'):
                if param not in keep_sampling:
                    params.pop(param, None)
        if 'reasoning_effort' in params and is_gpt6_model(effective_model):
            allowed = list(params.get('allowed_openai_params') or [])
            if 'reasoning_effort' not in allowed:
                allowed.append('reasoning_effort')
            params['allowed_openai_params'] = allowed

        if output_json or output_pydantic:
            from .model_capabilities import supports_structured_outputs
            schema_model = output_json or output_pydantic
            
            # Check if model supports structured outputs
            if supports_structured_outputs(params['model']):
                # Check if this is a Gemini model (uses different params)
                if self._is_gemini_model(params['model']):
                    schema = schema_model.model_json_schema() if hasattr(schema_model, 'model_json_schema') else schema_model
                    if isinstance(schema, dict):
                        # Gemini uses response_mime_type and response_schema
                        params['response_mime_type'] = 'application/json'
                        params['response_schema'] = schema
                        logger.debug(f"Using Gemini native structured output with schema: {json.dumps(schema, indent=2)}")
                else:
                    # OpenAI and other models use response_format
                    from ._strict_schema import strict_schema
                    # Handle Pydantic model
                    if schema_model and hasattr(schema_model, 'model_json_schema'):
                        schema = strict_schema(schema_model.model_json_schema(), close_maps=False)
                        # Use json_schema format for strict validation
                        params['response_format'] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": getattr(schema_model, '__name__', 'response'),
                                "schema": schema,
                                "strict": True
                            }
                        }
                        logger.debug(f"Using OpenAI structured output with schema: {json.dumps(schema, indent=2)}")
                    # Handle dict schema (inline JSON schema from YAML)
                    elif isinstance(schema_model, dict):
                        # Inline JSON schema - wrap in response_format
                        params['response_format'] = {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "structured_output",
                                "schema": strict_schema(schema_model, close_maps=False),
                                "strict": True
                            }
                        }
                        logger.debug(f"Using inline JSON schema: {json.dumps(schema_model, indent=2)}")
        
        # Add tool_choice="auto" when tools are provided (unless already specified)
        # This encourages the model to use tools when appropriate
        if 'tools' in params and params['tools'] and 'tool_choice' not in params:
            try:
                import litellm
                # Check if model supports function calling before setting tool_choice.
                # litellm's map has no NIM chat entries, so NIM is opted in explicitly.
                if (str(params['model']).startswith('nvidia_nim/')
                        or litellm.supports_function_calling(model=self.model)):
                    params['tool_choice'] = 'auto'
                    logger.debug(f"Set tool_choice='auto' for model {self.model}")
            except Exception as e:
                # If check fails, still set tool_choice to encourage tool usage
                logger.debug(f"Could not verify function calling support: {e}. Setting tool_choice='auto' anyway.")
                params['tool_choice'] = 'auto'
        
        # Add web_search_options if web_search is enabled and model supports it
        if self.web_search and self._supports_web_search():
            if isinstance(self.web_search, dict):
                # Use custom web_search_options provided by user
                params['web_search_options'] = self.web_search
            else:
                # Use default web_search_options
                params['web_search_options'] = {"search_context_size": "medium"}
            logger.debug(f"Web search enabled with options: {params['web_search_options']}")
            
            # Some web search models (like gpt-4o-search-preview) don't support certain parameters
            # Remove incompatible parameters to avoid BadRequestError
            incompatible_params = ['temperature', 'top_p', 'presence_penalty', 'frequency_penalty', 'logit_bias']
            for param in incompatible_params:
                if param in params:
                    del params[param]
                    logger.debug(f"Removed incompatible parameter '{param}' for web search model")
        
        # Add web_fetch tool if web_fetch is enabled and model supports it
        # Web fetch is passed as a tool (unlike web_search which uses web_search_options)
        if self.web_fetch and self._supports_web_fetch():
            # Build the web_fetch tool definition
            web_fetch_tool = {
                "type": "web_fetch_20250910",
                "name": "web_fetch",
            }
            
            # Add optional parameters from web_fetch dict if provided
            if isinstance(self.web_fetch, dict):
                if 'max_uses' in self.web_fetch:
                    web_fetch_tool['max_uses'] = self.web_fetch['max_uses']
                if 'allowed_domains' in self.web_fetch:
                    web_fetch_tool['allowed_domains'] = self.web_fetch['allowed_domains']
                if 'blocked_domains' in self.web_fetch:
                    web_fetch_tool['blocked_domains'] = self.web_fetch['blocked_domains']
                if 'citations' in self.web_fetch:
                    web_fetch_tool['citations'] = self.web_fetch['citations']
                if 'max_content_tokens' in self.web_fetch:
                    web_fetch_tool['max_content_tokens'] = self.web_fetch['max_content_tokens']
            else:
                # Default max_uses if web_fetch=True
                web_fetch_tool['max_uses'] = 5
            
            # Add web_fetch tool to existing tools or create tools list
            params['tools'] = list(params.get('tools') or []) + [web_fetch_tool]
            
            logger.debug(f"Web fetch enabled with tool: {web_fetch_tool}")
        
        # Add Claude Memory Tool if enabled and model supports it
        if self._supports_claude_memory():
            memory_tool = self._get_claude_memory_tool()
            if memory_tool:
                # Add the memory tool definition
                memory_tool_def = memory_tool.get_tool_definition()
                
                # Add memory tool to existing tools or create tools list
                params['tools'] = list(params.get('tools') or []) + [memory_tool_def]
                
                # Add the beta header for Anthropic
                beta_header = memory_tool.get_beta_header()
                extra_headers = dict(params.get('extra_headers') or {})
                extra_headers['anthropic-beta'] = beta_header
                params['extra_headers'] = extra_headers
                
                logger.debug(f"Claude memory tool enabled with beta header: {beta_header}")

        from ..tools.schema import _settle_tool_choice
        _settle_tool_choice(params)

        # Map hosted MCP tools to Anthropic mcp_servers + mcp_toolset + beta header
        model_lower = str(params.get("model") or self.model or "").lower()
        if params.get("tools") and ("claude" in model_lower or "anthropic/" in model_lower):
            from ..tools.hosted import ANTHROPIC_MCP_BETA_HEADER, hosted_mcp_to_anthropic
            remaining_tools, mcp_servers = [], list(params.get("mcp_servers") or [])
            has_hosted_mcp = False
            for tool in params["tools"]:
                if isinstance(tool, dict) and tool.get("type") == "mcp" and is_hosted_tool(tool):
                    mapped = hosted_mcp_to_anthropic(tool)
                    mcp_servers.append(mapped["mcp_server"])
                    remaining_tools.append(mapped["mcp_toolset"])
                    has_hosted_mcp = True
                else:
                    remaining_tools.append(tool)
            if has_hosted_mcp:
                params["mcp_servers"], params["tools"] = mcp_servers, remaining_tools
                extra_headers = dict(params.get("extra_headers") or {})
                betas = [b.strip() for b in str(extra_headers.get("anthropic-beta", "")).split(",") if b.strip()]
                if ANTHROPIC_MCP_BETA_HEADER not in betas:
                    betas.append(ANTHROPIC_MCP_BETA_HEADER)
                extra_headers["anthropic-beta"] = ",".join(betas)
                params["extra_headers"] = extra_headers

        if not params.get("tools"):
            params.pop("tool_choice", None)  # providers reject it without tools
        elif "tool_choice" in params:
            params["tool_choice"] = chat_tool_choice(params["tool_choice"])
        self._guard_format_with_tools(params)
        return params

    # ── Responses API support ───────────────────────────────────────────
    # These methods add a Responses API call path alongside the existing
    # Chat Completions path.  Model detection gates which path is used.

    # Custom endpoints (vLLM, LM Studio, a gateway) found to have no /responses.
    _responses_unsupported_bases: frozenset = frozenset()

    def _should_use_responses_api(self, overrides: Dict[str, Any]) -> bool:
        """Whether this request's model and server take the Responses route."""
        return self._supports_responses_api() and not self._responses_fallback_marked(
            self._responses_target_url(overrides))

    def _responses_target_url(self, params: Dict[str, Any]) -> Optional[str]:
        """Base URL a Responses call with ``params`` is sent to; None is OpenAI's own."""
        return (params.get("api_base") or params.get("base_url", getattr(self, "base_url", None))
                or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE"))

    @staticmethod
    def _responses_endpoint_key(url: Optional[str]) -> str:
        """Scheme, host, port and path of ``url``: no credentials or query string."""
        parsed = urlsplit(str(url or ""))
        if not parsed.hostname:
            return ""
        port = parsed.port or {"http": 80, "https": 443}.get(parsed.scheme)
        return f"{parsed.scheme}://{parsed.hostname}:{port}{parsed.path.rstrip('/')}"

    def _responses_fallback_marked(self, url: Optional[str]) -> bool:
        marked = self._responses_unsupported_bases
        return bool(marked) and self._responses_endpoint_key(url) in marked

    def _mark_responses_fallback(self, url: Optional[str]) -> None:
        key = self._responses_endpoint_key(url)
        self._responses_unsupported_bases |= {key}
        logger.info("%s has no Responses API; using Chat Completions from now on", key)

    def _custom_responses_missing(self, error: BaseException, params: Dict[str, Any]) -> bool:
        """True for a 404/405 that means a custom server has no /responses route.

        On OpenAI and Azure hosts it is a real model error. An expired
        ``previous_response_id`` is a 404 from a server that has the route, and
        Chat Completions cannot load the turns behind an id the caller passed.
        """
        if params.get("previous_response_id"):
            return False
        from .error_classifier import _extract_status_code
        from .model_capabilities import is_openai_hosted_url
        url = str(self._responses_target_url(params) or "")
        if not urlsplit(url).hostname or is_openai_hosted_url(url):
            return False
        status, seen = None, []
        current: Optional[BaseException] = error
        while current is not None and current not in seen:
            seen.append(current)
            if "previous_response_not_found" in f"{current} {getattr(current, 'code', '')} {getattr(current, 'body', '')}":
                return False
            if status in (None, 400):  # LiteLLM can wrap a 405 in a 400
                status = _extract_status_code(current)
            current = current.__cause__ or current.__context__
        return status in (404, 405)

    def _release_tool_choice(self, kwargs: Dict[str, Any]) -> None:
        release_tool_choice(kwargs, (getattr(self, "extra_settings", None) or {}).get("tool_choice"))

    @staticmethod
    def _rename_responses_options(params: Dict[str, Any]) -> None:
        """Give the options a caller spelled the Responses way their Chat Completions names."""
        limit, text = params.pop("max_output_tokens", None), params.pop("text", None)
        if limit is not None:
            params["max_tokens"] = limit
        if isinstance(text, dict) and text.get("format"):
            spec = dict(text["format"])
            kind = spec.pop("type", None)
            params["response_format"] = {"type": kind, kind: spec} if kind == "json_schema" else {"type": kind}

    def _raise_if_responses_missing(self, error: Exception, params: Dict[str, Any], request: Any = None) -> None:
        """Remember a server without /responses and send the caller to Chat Completions.

        A server that only refused the stored conversation of ``request`` has the route.
        """
        if (request is None or request.refusal(error) is None) and self._custom_responses_missing(error, params):
            self._mark_responses_fallback(self._responses_target_url(params))
            raise _ResponsesEndpointMissing("this base_url has no /responses route") from error

    def _supports_responses_api(self) -> bool:
        """
        Check if the current model supports the OpenAI Responses API.

        Returns True for OpenAI models that support the Responses API
        (gpt-4o, gpt-4-turbo, o1, o3, chatgpt-4o, etc.).
        Returns False for Anthropic, Gemini, Ollama, local, and all other models.
        """
        if not self.model:
            return False
        model_lower = self.model.lower()

        # Exclude non-OpenAI providers that happen to use similar model names
        if self._is_ollama_provider():
            return False
        if self._is_gemini_model():
            return False
        if self._is_anthropic_model():
            return False
        # OpenAI's search models (gpt-5-search-api) answer only on Chat Completions.
        if "-search-" in model_lower:
            return False

        # Explicit prefix check for OpenAI & Azure OpenAI
        # Note: Azure models often start with the deployment name, but LiteLLM
        # normalises them to "azure/<model>" – the prefixes below handle both.
        _openai_prefixes = (
            "gpt-4o", "gpt-4-turbo", "gpt-4.1", "gpt-4.5",
            "gpt-5", "gpt-6",
            "o1", "o3", "o4",
            "chatgpt-4o",
            "azure/gpt-4o", "azure/gpt-4-turbo", "azure/gpt-4.1",
            "azure/gpt-5", "azure/gpt-6",
            "azure/o1", "azure/o3", "azure/o4",
        )
        # Match on prefix (gpt-4o, gpt-4o-mini, gpt-4o-2024-08-06, etc.)
        for prefix in _openai_prefixes:
            if model_lower.startswith(prefix):
                return True

        # Any model routed through openai/ prefix
        if model_lower.startswith("openai/"):
            remainder = model_lower[len("openai/"):]
            for prefix in _openai_prefixes:
                if remainder.startswith(prefix):
                    return True

        return False

    @around_responses_build
    def _build_responses_params(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Build parameters for ``litellm.responses()`` from the Chat Completions-
        style message list that PraisonAI already constructs.

        Mapping:
          - system message  → ``instructions``
          - remaining messages  → ``input`` (list of role/content items)
          - tools → ``tools`` (Responses API uses same function schema)
          - temperature, max_tokens, etc. → direct pass-through
        """
        params: Dict[str, Any] = {"model": self._resolve_openai_compatible_model()}

        # ── Extract system instructions ─────────────────────────────────
        instructions = None
        input_items: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role", "")
            if role in ("system", "developer"):
                # Accumulate system / developer messages as instructions.
                # Normalise Chat Completions-style text-part content into a
                # plain string before combining so we never mutate the
                # caller-owned list nor send raw parts as instructions.
                from .openai_client import OpenAIClient
                content = OpenAIClient._normalise_instruction_content(
                    msg.get("content", "")
                )
                if instructions is None:
                    instructions = content
                else:
                    instructions = instructions + "\n" + content
            else:
                # user / assistant / tool messages become input items
                # Special handling for Chat Completions→Responses API format:
                if role == "assistant" and msg.get("tool_calls"):
                    # Assistant message with tool_calls → emit text (if any)
                    # then emit function_call items for each tool call
                    content = msg.get("content")
                    if isinstance(content, list):
                        from .openai_client import OpenAIClient
                        converted = OpenAIClient._build_responses_content(content, role="assistant")
                        if converted:
                            input_items.append({"role": "assistant", "content": converted})
                    elif content and content.strip():
                        input_items.append({"role": "assistant", "content": content})
                    for tc in msg["tool_calls"]:
                        fn = tc.get("function", tc) if isinstance(tc, dict) else getattr(tc, "function", tc)
                        fn_name = fn.get("name", "") if isinstance(fn, dict) else getattr(fn, "name", "")
                        fn_args = fn.get("arguments", "{}") if isinstance(fn, dict) else getattr(fn, "arguments", "{}")
                        tc_id = tc.get("id", "") if isinstance(tc, dict) else getattr(tc, "id", "")
                        # Skip items with empty name — API rejects them
                        if not fn_name:
                            continue
                        input_items.append({
                            "type": "function_call",
                            "call_id": tc_id,
                            "name": fn_name,
                            "arguments": fn_args if isinstance(fn_args, str) else json.dumps(fn_args),
                        })
                elif role == "tool":
                    # Tool result → function_call_output
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": msg.get("tool_call_id", ""),
                        "output": msg.get("content", ""),
                    })
                else:
                    # Translate Chat Completions multimodal content parts
                    # (type=text / image_url) into Responses API parts
                    # (input_text / input_image); local image paths become
                    # data URLs. Plain-string content is passed through.
                    from .openai_client import OpenAIClient
                    # Do not forward persisted metadata/provider extensions as
                    # Responses message properties.
                    item = {"role": role}
                    item["content"] = OpenAIClient._build_responses_content(
                        msg.get("content", ""), role=role
                    )
                    input_items.append(item)

        if instructions:
            params["instructions"] = instructions
        params["input"] = input_items
        extra_settings = getattr(self, "extra_settings", None) or {}
        if "store" in extra_settings:
            params["store"] = extra_settings["store"]

        # ── Tools ───────────────────────────────────────────────────────
        # Chat Completions asks for web search with web_search_options; here it
        # is a hosted tool. A web search tool the caller passed stays the only one.
        web_search = getattr(self, "web_search", None)
        if web_search and self._supports_web_search() and not any(
            isinstance(t, dict) and str(t.get("type", "")).startswith("web_search")
            for t in tools or []
        ):
            search = {"type": "web_search"}
            if isinstance(web_search, dict):
                search.update(web_search)
                location = search.get("user_location")
                if isinstance(location, dict) and isinstance(location.get("approximate"), dict):
                    search["user_location"] = {"type": "approximate", **location["approximate"]}
            tools = [*(tools or []), search]
        if tools:
            # Responses API tool format differs from Chat Completions:
            #   Chat Completions: {"type": "function", "function": {"name": ..., "parameters": ...}}
            #   Responses API:    {"type": "function", "name": ..., "parameters": ...}
            # Transform Chat Completions format → Responses API format
            responses_tools = []
            for tool in tools:
                if isinstance(tool, dict) and "function" in tool:
                    fn = tool["function"]
                    responses_tool = {
                        "type": "function",
                        "name": fn.get("name", ""),
                    }
                    if "description" in fn:
                        responses_tool["description"] = fn["description"]
                    if "parameters" in fn:
                        responses_tool["parameters"] = fn["parameters"]
                    if fn.get("strict") is not None:
                        responses_tool["strict"] = fn["strict"]
                    responses_tools.append(responses_tool)
                elif isinstance(tool, dict) and tool.get("type") == "mcp":
                    from ..tools.hosted import hosted_mcp_to_openai
                    responses_tools.append(hosted_mcp_to_openai(tool))
                else:
                    # Already in Responses API format or unknown — pass through
                    responses_tools.append(tool)
            params["tools"] = responses_tools
            if "tool_choice" not in kwargs:
                params["tool_choice"] = extra_settings.get("tool_choice") or "auto"

        # ── Scalar params ───────────────────────────────────────────────
        if temperature is None:
            temperature = self.temperature
        if temperature is not None:
            params["temperature"] = temperature
        max_output_tokens = kwargs.get("max_output_tokens")
        if max_output_tokens is None:
            max_output_tokens = kwargs.get("max_completion_tokens")
        if max_output_tokens is None:
            max_output_tokens = kwargs.get("max_tokens")
        if max_output_tokens is None and self.max_tokens:
            max_output_tokens = self.max_tokens
        if max_output_tokens is not None:
            params["max_output_tokens"] = max_output_tokens
        if self.top_p is not None:
            params["top_p"] = self.top_p
        if self.base_url:
            params["base_url"] = self.base_url
        if self.api_key:
            params["api_key"] = self.api_key
        api_version = getattr(self, "api_version", None)
        if api_version:
            params["api_version"] = api_version
        if self.timeout:
            params["timeout"] = self.timeout

        # ── Subscription credentials ────────────────────────────────────
        # Mirror _build_completion_params: without this the Responses API
        # transport silently ignores auth= and bills the plain API key.
        creds = self._resolve_subscription_creds()
        if creds:
            params["api_key"] = creds.api_key
            if creds.base_url:
                params["base_url"] = creds.base_url
            if creds.headers:
                extra_headers = dict(params.get("extra_headers") or {})
                extra_headers.update(creds.headers)
                params["extra_headers"] = extra_headers

        # ── Structured output ───────────────────────────────────────────
        output_json = kwargs.pop("output_json", None)
        output_pydantic = kwargs.pop("output_pydantic", None)
        response_format = kwargs.pop("response_format", None)
        if response_format is None:
            response_format = getattr(self, "response_format", None)
        schema_model = output_json or output_pydantic
        if schema_model:
            from .model_capabilities import supports_structured_outputs
            request_model = kwargs.get('model') if kwargs.get('model') is not None else params['model']
            if supports_structured_outputs(request_model):
                schema = schema_model.model_json_schema() if hasattr(schema_model, 'model_json_schema') else schema_model
                if isinstance(schema, dict):
                    from ._strict_schema import strict_schema
                    params['text'] = {
                        "format": {
                            "type": "json_schema",
                            "name": getattr(schema_model, '__name__', 'structured_output' if isinstance(schema_model, dict) else 'response'),
                            "schema": strict_schema(schema, close_maps=False),
                            "strict": True,
                        }
                    }
        elif response_format and "text" not in kwargs:
            from .openai_client import OpenAIClient
            text_format = OpenAIClient._responses_text_format(response_format)
            if text_format:
                params["text"] = {"format": text_format}

        # ── Pass through remaining kwargs (stream, etc.) ────────────────
        # Filter out internal PraisonAI params that are not Responses API params
        _internal = {
            'output_json', 'output_pydantic',
            'max_tokens', 'max_completion_tokens', 'response_format',
            'reflection', 'self_reflect', 'max_reflect', 'min_reflect', 'reflect_llm',
            'verbose', 'markdown',
            'agent_name', 'agent_role', 'agent_tools',
            'task_name', 'task_description', 'task_id',
            'execute_tool_fn', 'stream_callback', 'emit_events',
            'console', 'reasoning_steps',
            'reasoning_effort', 'thinking_budget',  # translated below
        }
        for k, v in kwargs.items():
            if k not in _internal and v is not None:
                params[k] = v
        # litellm.responses() routes on api_base and ignores base_url, which
        # sent base_url= requests (and their key) to api.openai.com. Mirror the
        # final base_url (after per-call overrides); an explicit api_base wins.
        if params.get("base_url") and kwargs.get("api_base") is None:
            params["api_base"] = params["base_url"]
        from .model_providers import require_local_server_address
        require_local_server_address(params)

        # ── Reasoning effort ────────────────────────────────────────────
        # Translate the unified level (Issue #4452) like
        # _build_completion_params does, but in the Responses API shape
        # ``reasoning: {"effort": ...}``. A per-call value wins over the
        # instance setting; an explicit ``reasoning`` object is kept as is.
        effort = kwargs.get('reasoning_effort', getattr(self, 'reasoning_effort', None))
        if effort is not None and 'reasoning' not in params:
            from ..thinking.effort import resolve_reasoning_params
            native = resolve_reasoning_params(effort, params['model'])
            if 'reasoning_effort' in native:
                params['reasoning'] = {'effort': native['reasoning_effort']}

        # Match Chat Completions after merging overrides: reasoning models
        # must not regain unsupported sampling parameters through either path.
        from .model_capabilities import is_reasoning_model, luna_responses_sampling
        if is_reasoning_model(params["model"]):
            keep_sampling = luna_responses_sampling(params)
            for param in ('temperature', 'top_p', 'presence_penalty',
                          'frequency_penalty', 'logit_bias'):
                if param not in keep_sampling:
                    params.pop(param, None)

        if "tool_choice" in params:
            params["tool_choice"] = responses_tool_choice(params["tool_choice"])
        from ..tools.schema import _settle_tool_choice
        _settle_tool_choice(params)
        return params

    def _prepare_responses_continuation(self, params: Dict[str, Any]) -> Any:
        if not getattr(self, "server_side_conversation", False):
            return None
        if self._responses_continuation is None:
            from ._responses_continuation import ResponsesContinuation
            self._responses_continuation = ResponsesContinuation()
        from ..trace.context_events import get_context_emitter
        scope = (self.current_agent_id, get_context_emitter()._session_id)
        return self._responses_continuation.prepare(params, scope)

    def _as_responses_input(self, message: Dict[str, Any]) -> List[Any]:
        """``message`` as Responses input items. Nothing is sent, so the address does not matter."""
        return self._build_responses_params([message], api_base="unused")["input"]

    def _remember_responses_continuation(self, request, response, text, calls) -> None:
        if request is not None:
            message = {"role": "assistant", "content": text, "tool_calls": calls}
            output = self._as_responses_input(message)
            request.complete(response, output)

    @around_responses
    def _call_responses_api(self, **params) -> Any:
        """``litellm.responses()`` with retry, recorded on the replay trace."""
        span = _replay_llm_begin(self, params)
        if span is None:
            return self._call_responses_api_impl(**params)
        try:
            response = self._call_responses_api_impl(**params)
        except BaseException as exc:
            _replay_llm_end(span, exc)
            raise
        self._replay_observe_responses(span, response)
        _replay_llm_end(span)
        return response

    def _replay_observe_responses(self, span: Dict[str, Any], response: Any) -> None:
        """Usage and text of a Responses API result, for the replay trace."""
        try:
            span["usage"] = getattr(response, "usage", None) or (
                response.get("usage") if isinstance(response, dict) else None
            )
            text = self._extract_from_responses_output(response)[0]
            if isinstance(text, str) and text:
                span["content"].append(text)
        except Exception:
            # Tracing must never break a model call.
            logger.debug("Replay tracing could not read a Responses API result", exc_info=True)

    def _call_responses_api_impl(self, *, _state: Optional[Dict[str, Any]] = None, **params) -> Any:
        """
        Call ``litellm.responses()`` synchronously with retry support.
        Returns a ``ResponsesAPIResponse`` object.

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(self.model, "litellm.responses")
        import litellm

        def call_responses(**provider_params):
            try:
                request = self._prepare_responses_continuation(provider_params)
                if request is None:
                    return litellm.responses(**provider_params)
                # The outer retry driver already acquired permits for the first
                # submission. Continuation fallback sends a second request.
                response = request.call(litellm.responses, before_fallback=self._acquire_responses_request_limits)
                text, calls, _reasoning = self._extract_from_responses_output(response)
                message = {"role": "assistant", "content": text, "tool_calls": calls}
                output = self._as_responses_input(message)
                request.complete(response, output)
                return response
            except Exception as exc:
                self._raise_if_responses_missing(exc, provider_params)
                raise

        return self._call_with_retry(call_responses, _state=_state, **params)

    @around_responses
    async def _call_responses_api_async(self, **params) -> Any:
        """``litellm.aresponses()`` with retry, recorded on the replay trace."""
        span = _replay_llm_begin(self, params)
        if span is None:
            return await self._call_responses_api_async_impl(**params)
        try:
            response = await self._call_responses_api_async_impl(**params)
        except BaseException as exc:
            _replay_llm_end(span, exc)
            raise
        self._replay_observe_responses(span, response)
        _replay_llm_end(span)
        return response

    async def _call_responses_api_async_impl(
        self, *, _track_usage: bool = True, _state: Optional[Dict[str, Any]] = None, **params
    ) -> Any:
        """
        Call ``litellm.aresponses()`` asynchronously with retry support.
        Returns a ``ResponsesAPIResponse`` object.

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(self.model, "litellm.aresponses")
        import litellm

        async def call_responses(**provider_params):
            try:
                request = self._prepare_responses_continuation(provider_params)
                if request is None:
                    return await litellm.aresponses(**provider_params)
                response = await request.acall(
                    litellm.aresponses, before_fallback=self._acquire_responses_request_limits_async
                )
                text, calls, _reasoning = self._extract_from_responses_output(response)
                message = {"role": "assistant", "content": text, "tool_calls": calls}
                output = self._as_responses_input(message)
                request.complete(response, output)
                return response
            except Exception as exc:
                self._raise_if_responses_missing(exc, provider_params)
                raise

        response = await self._call_with_retry_async(call_responses, _state=_state, **params)
        if _track_usage:
            self._track_token_usage(response, self._response_model_for_tracking(response))
        return response

    def _raise_responses_failure(self, error) -> None:
        """Surface a failed Responses request without accepting partial output."""
        nested_error = error.get("error") if isinstance(error, dict) else getattr(error, "error", None)
        error = nested_error or error
        code = error.get("code") if isinstance(error, dict) else getattr(error, "code", None)
        message = error.get("message") if isinstance(error, dict) else getattr(error, "message", None)
        if self._last_stop_reason == "completed":
            self._last_stop_reason = "error"
        label = f"Responses API failed ({code})" if code else "Responses API failed"
        raise LLMResponseError(f"{label}: {message or 'Provider returned a failed response.'}")

    def _check_streamed_response(self, response, streamed) -> None:
        """Raise for a failed final response; one still marked in progress is fine if output was streamed."""
        status = _field(response, "status")
        if status in ("failed", "cancelled") or (not streamed and response_failed(response)):
            self._raise_responses_failure(_field(response, "error"))

    def _extract_from_responses_output(self, response) -> tuple:
        """
        Parse a ``ResponsesAPIResponse`` into the same (text, tool_calls,
        reasoning_content) tuple that the Chat Completions path produces.

        The Responses API returns an ``output`` list where:
          - items with type="message" contain text in content[].text
          - items with type="function_call" contain tool call info
        Unlike Chat Completions, text and tool calls are *always* separate
        items, so ``content`` is never null when text is present.
        """
        if response_failed(response):
            error = response.get("error") if isinstance(response, dict) else getattr(response, "error", None)
            self._raise_responses_failure(error)
        self._record_finish_reason(response)
        response_text = ""
        tool_calls: List[Dict[str, Any]] = []
        reasoning_content = None

        output_items = (response.get('output') if isinstance(response, dict) else getattr(response, 'output', None)) or []
        for item in output_items:
            # Handle both dict and object access
            if isinstance(item, dict):
                item_type = item.get("type", "")
            else:
                item_type = getattr(item, "type", "")

            if item_type == "message":
                # Extract text from content blocks
                if isinstance(item, dict):
                    content_list = item.get("content", [])
                else:
                    content_list = getattr(item, "content", [])
                for content_block in content_list or []:  # null from some servers
                    if isinstance(content_block, dict):
                        block_type = content_block.get("type", "")
                        block_text = content_block.get("text", "") or ""
                    else:
                        block_type = getattr(content_block, "type", "")
                        block_text = getattr(content_block, "text", "") or ""

                    if block_type == "output_text":
                        response_text += block_text
                    elif block_type == "reasoning":
                        reasoning_content = (reasoning_content or "") + block_text

            elif item_type == "function_call":
                # Extract tool call information
                if isinstance(item, dict):
                    call_id = item.get("call_id", item.get("id", f"tool_{len(tool_calls)}"))
                    fn_name = item.get("name", "")
                    fn_args = item.get("arguments", "{}")
                else:
                    call_id = getattr(item, "call_id", None) or getattr(item, "id", f"tool_{len(tool_calls)}")
                    fn_name = getattr(item, "name", "")
                    fn_args = getattr(item, "arguments", "{}")

                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": fn_args if isinstance(fn_args, str) else json.dumps(fn_args),
                    }
                })

            elif item_type == "reasoning":
                # Some models return top-level reasoning items
                if isinstance(item, dict):
                    reasoning_text = item.get("summary", "") or item.get("text", "")
                else:
                    reasoning_text = getattr(item, "summary", "") or getattr(item, "text", "")
                if reasoning_text:
                    reasoning_content = (reasoning_content or "") + str(reasoning_text)

        return response_text, tool_calls if tool_calls else None, reasoning_content

    @staticmethod
    def _close_sync_stream(stream) -> None:
        """Close a stream or its LiteLLM transport without masking its error."""
        try:
            close = getattr(stream, "close", None)
            if not callable(close):
                close = getattr(getattr(stream, "response", None), "close", None)
            if not callable(close):
                close = getattr(getattr(stream, "completion_stream", None), "close", None)
            if callable(close):
                close()
        except Exception:
            logger.debug("Synchronous stream cleanup failed", exc_info=True)

    @staticmethod
    async def _aclose_responses_stream(stream) -> None:
        """Await transport cleanup on completion, failure or cancellation."""
        try:
            target = stream
            close = getattr(target, "aclose", None) or getattr(target, "close", None)
            if not callable(close):
                target = getattr(stream, "response", None)
                close = getattr(target, "aclose", None) or getattr(target, "close", None)
            if callable(close):
                result = close()
                if inspect.isawaitable(result):
                    await result
        except Exception:
            logger.debug("Responses stream cleanup failed", exc_info=True)

    @around_responses
    def _stream_responses_api(self, params: Dict[str, Any], *args: Any, **kwargs: Any) -> tuple:
        """Streamed ``litellm.responses()``, recorded on the replay trace."""
        span = _replay_llm_begin(self, params)
        if span is None:
            return self._stream_responses_api_impl(params, *args, **kwargs)
        try:
            result = self._stream_responses_api_impl(params, *args, **kwargs)
        except BaseException as exc:
            _replay_llm_end(span, exc)
            raise
        _replay_stream_result(span, result)
        return result

    def _stream_responses_api_impl(
        self,
        params: Dict[str, Any],
        verbose: bool = True,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        current_time: Optional[float] = None,
    ) -> tuple:
        """Stream a Responses API call and return ``(text, tool_calls, final_response)``."""
        events = self._responses_stream_events(
            params, verbose=verbose, stream_callback=stream_callback,
            emit_events=emit_events, current_time=current_time)
        while True:
            try:
                next(events)
            except StopIteration as done:
                return done.value

    @around_responses
    def _stream_responses_api_events(self, params: Dict[str, Any], **kwargs: Any):
        """Generator form of :meth:`_stream_responses_api`: yields text deltas as
        they arrive and returns the same tuple; recorded on the replay trace."""
        span = _replay_llm_begin(self, params)
        try:
            result = yield from self._responses_stream_events(params, **kwargs)
        except BaseException as exc:
            if span is not None:
                _replay_llm_end(span, exc)
            raise
        if span is not None:
            _replay_stream_result(span, result)
        return result

    def _emit_responses_fallback(self, resp, stream_callback, _emit):
        text, tool_calls, reasoning = self._extract_from_responses_output(resp)
        if _emit:
            from ..streaming.events import StreamEvent, StreamEventType
            if reasoning:
                stream_callback(StreamEvent(type=StreamEventType.DELTA_TEXT, timestamp=time.perf_counter(), content=reasoning, is_reasoning=True))
            if text:
                stream_callback(StreamEvent(type=StreamEventType.DELTA_TEXT, timestamp=time.perf_counter(), content=text, is_reasoning=False))
        return text, tool_calls, resp

    def _apply_responses_stream_event(
        self,
        event: Any,
        state: Dict[str, Any],
        stream_callback: Optional[Callable],
        emit: bool,
    ) -> str:
        """Apply one Responses stream event to ``state`` for the sync and async paths.

        ``state`` holds a ``text`` buffer, ``tools`` (``{output_index: {id, name, arguments}}``)
        ``final`` and ``ended``. Returns the output-text delta the caller should surface, or "".
        """
        def field(obj, name, default=None):
            return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)

        def emit_text(text, is_reasoning):
            if emit and text:
                from ..streaming.events import StreamEvent, StreamEventType
                stream_callback(StreamEvent(
                    type=StreamEventType.DELTA_TEXT,
                    timestamp=time.perf_counter(),
                    content=text,
                    is_reasoning=is_reasoning,
                ))

        evt_type = field(event, "type", "")

        if evt_type == "response.failed":
            self._raise_responses_failure(field(field(event, "response"), "error"))
        if evt_type == "error":
            self._raise_responses_failure(event)

        # ── Completed — capture the final response for usage accounting ──
        if evt_type in ("response.completed", "response.incomplete"):
            state["ended"], state["final"] = True, field(event, "response")
            self._check_streamed_response(state["final"], state["text"].tell() or state["tools"])
            self._record_finish_reason(state["final"])

        if evt_type == "response.refusal.delta":
            state["ended"] = True  # a refusal is the whole answer
            refusal = field(event, "delta", "")
            self._record_finish_reason({"choices": [{"message": {"refusal": refusal}}]})

        pending = state["tools"]
        if evt_type == "response.output_text.delta":
            delta_text = field(event, "delta", "")
            state["text"].write(delta_text)
            emit_text(delta_text, False)
            return delta_text or ""

        if evt_type == "response.reasoning_summary_text.delta":
            emit_text(field(event, "delta", ""), True)

        elif evt_type == "response.function_call_arguments.delta":
            idx = field(event, "output_index", 0)
            delta_args = field(event, "delta", "")
            if idx not in pending:
                pending[idx] = {"id": field(event, "item_id", f"tool_{idx}"), "name": "", "arguments": ""}
            pending[idx]["arguments"] += delta_args

        # ── Output item done — finalise tool call metadata ──────
        elif evt_type == "response.output_item.done":
            if isinstance(event, dict):
                item = event.get("item", {})
            else:
                item = getattr(event, "item", None) or {}
            idx = field(event, "output_index", 0)

            if field(item, "type", "") == "function_call":
                if isinstance(item, dict):
                    call_id = item.get("call_id", item.get("id", f"tool_{idx}"))
                else:
                    call_id = getattr(item, "call_id", None) or getattr(item, "id", f"tool_{idx}")
                fn_name = field(item, "name", "")
                fn_args = field(item, "arguments", "")

                if idx in pending:
                    pending[idx]["id"] = call_id
                    pending[idx]["name"] = fn_name
                    # Prefer the accumulated delta args if available, else use final
                    if not pending[idx]["arguments"]:
                        pending[idx]["arguments"] = fn_args
                else:
                    pending[idx] = {"id": call_id, "name": fn_name, "arguments": fn_args}
        return ""

    @staticmethod
    def _responses_pending_to_tool_calls(pending_tools: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Build the tool_calls list in output_index order."""
        return [
            {
                "id": pending_tools[idx]["id"],
                "type": "function",
                "function": {
                    "name": pending_tools[idx]["name"],
                    "arguments": pending_tools[idx]["arguments"],
                },
            }
            for idx in sorted(pending_tools.keys())
        ]

    def _responses_stream_events(
        self,
        params: Dict[str, Any],
        verbose: bool = True,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        current_time: Optional[float] = None,
        on_text_delta: Optional[Callable[[], None]] = None,
    ):
        """
        Stream a Responses API call, accumulating text and tool calls, and yield
        each text delta as it arrives (a generator; its return value is the tuple).

        Returns the same (response_text, tool_calls) tuple as the Chat
        Completions streaming path.  Emits StreamEvents when configured.

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(self.model, "litellm.responses")
        import litellm

        params["stream"] = True
        # tools accumulator: {output_index: {"id":..., "name":..., "arguments":...}}
        state: Dict[str, Any] = {"text": StringIO(), "tools": {}, "final": None, "ended": False, "sent": params}
        _emit = emit_events and stream_callback is not None

        def send(**provider_params):
            state["sent"] = provider_params if request is None else request.without_continuation(provider_params)
            try:
                return litellm.responses(**provider_params)
            except Exception as exc:
                self._raise_if_responses_missing(exc, state["sent"], request)
                raise

        # Repeats a request that got no reply, as for one that does not stream.
        submit = partial(self._call_with_retry, send, _state=state)
        request = self._prepare_responses_continuation(params)
        response_stream = None
        try:
            response_stream = request.stream(submit, self._close_sync_stream) if request is not None else submit(**params)
            for event in response_stream:
                delta_text = self._apply_responses_stream_event(event, state, stream_callback, _emit)
                if delta_text:
                    if on_text_delta is not None:
                        on_text_delta()
                    yield delta_text

        except _ResponsesEndpointMissing:
            raise  # stream creation already classified the missing route
        except Exception as exc:
            from .error_classifier import _unverified_stream_fallback_params
            if not state["text"].tell():
                self._raise_if_responses_missing(exc, state["sent"], request)
            fb = None if state["text"].tell() else _unverified_stream_fallback_params(
                exc, logger, state["sent"].get("model", self.model), self, state["sent"])
            if fb is None:
                raise
            text, calls, resp = self._emit_responses_fallback(self._call_responses_api_impl(_state=state, **fb), stream_callback, _emit)
            if text:
                if on_text_delta is not None:
                    on_text_delta()
                yield text
            return text, calls, resp
        finally:
            if response_stream is not None:
                self._close_sync_stream(response_stream)

        if not state["ended"]:
            self._last_stop_reason = "error"
            raise LLMResponseError("The model stream was cut before it finished; the answer is incomplete.")
        tool_calls = self._responses_pending_to_tool_calls(state["tools"])
        response_text = state["text"].getvalue()
        self._remember_responses_continuation(request, state["final"], response_text, tool_calls)
        return response_text, tool_calls if tool_calls else None, state["final"]

    @around_responses
    async def _stream_responses_api_async(self, params: Dict[str, Any], *args: Any, **kwargs: Any) -> tuple:
        """Async streamed ``litellm.aresponses()``, recorded on the replay trace."""
        span = _replay_llm_begin(self, params)
        if span is None:
            return await self._stream_responses_api_async_impl(params, *args, **kwargs)
        try:
            result = await self._stream_responses_api_async_impl(params, *args, **kwargs)
        except BaseException as exc:
            _replay_llm_end(span, exc)
            raise
        _replay_stream_result(span, result)
        return result

    async def _stream_responses_api_async_impl(
        self,
        params: Dict[str, Any],
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
    ) -> tuple:
        """
        Async streaming for Responses API.
        Returns (response_text, tool_calls).

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(self.model, "litellm.aresponses")
        import litellm

        params["stream"] = True
        state: Dict[str, Any] = {"text": StringIO(), "tools": {}, "final": None, "ended": False, "sent": params}
        _emit = emit_events and stream_callback is not None

        async def send(**provider_params):
            state["sent"] = provider_params if request is None else request.without_continuation(provider_params)
            try:
                return await litellm.aresponses(**provider_params)
            except Exception as exc:
                self._raise_if_responses_missing(exc, state["sent"], request)
                raise

        submit = partial(self._call_with_retry_async, send, _state=state)
        request = self._prepare_responses_continuation(params)
        response_stream = None
        try:
            response_stream = request.astream(submit, self._aclose_responses_stream) if request is not None else await submit(**params)
            async for event in response_stream:
                self._apply_responses_stream_event(event, state, stream_callback, _emit)

        except _ResponsesEndpointMissing:
            raise  # stream creation already classified the missing route
        except Exception as exc:
            from .error_classifier import _unverified_stream_fallback_params
            if not state["text"].tell():
                self._raise_if_responses_missing(exc, state["sent"], request)
            fb = None if state["text"].tell() else _unverified_stream_fallback_params(
                exc, logger, state["sent"].get("model", self.model), self, state["sent"])
            if fb is None:
                raise
            return self._emit_responses_fallback(
                await self._call_responses_api_async_impl(_track_usage=False, _state=state, **fb),
                stream_callback,
                _emit,
            )
        finally:
            if response_stream is not None:
                await self._aclose_responses_stream(response_stream)

        if not state["ended"]:
            self._last_stop_reason = "error"
            raise LLMResponseError("The model stream was cut before it finished; the answer is incomplete.")
        tool_calls = self._responses_pending_to_tool_calls(state["tools"])
        response_text = state["text"].getvalue()
        self._remember_responses_continuation(request, state["final"], response_text, tool_calls)
        return response_text, tool_calls if tool_calls else None, state["final"]

    def _process_streaming_chunk(self, chunk) -> Optional[str]:
        """Extract content from a streaming chunk"""
        if chunk and chunk.choices and chunk.choices[0].delta.content:
            return chunk.choices[0].delta.content
        return None

    def _process_tool_calls_from_stream(self, delta, tool_calls: List[Dict]) -> List[Dict]:
        """Process tool calls from streaming delta chunks.

        Accumulates tool-call fragments across chunks, keyed by the provider's
        ``index``. Three hardening points over the naive version:

        - A first-seen ``index`` larger than the current list is grown with
          placeholder slots instead of indexing past the end (previously an
          ``IndexError``).
        - A ``name``/``id`` that only arrives in a later chunk is filled in
          rather than ignored (the ``id`` is otherwise never updated).
        - When a *different* non-empty ``id`` reuses an already-populated index
          (some providers reuse ``index=0`` for distinct parallel calls), a new
          slot is started instead of concatenating two calls' arguments into one
          invalid-JSON blob. Once an index has been re-pointed to that new slot,
          later *id-less* argument chunks carrying the same index are routed to
          the new slot too (via ``_stream_index_route``) rather than reopening
          the first call and corrupting its JSON.
        """
        # Per-accumulation routing: maps a provider ``index`` to the latest
        # appended slot when that index has been reused for a new call. Reset
        # whenever a fresh (empty) ``tool_calls`` list begins a new stream so the
        # map never leaks across turns.
        route_key = id(tool_calls)
        index_route = getattr(self, "_stream_index_route", None)
        if index_route is None or not isinstance(index_route, dict):
            index_route = {}
            self._stream_index_route = index_route
        if not tool_calls:
            index_route.pop(route_key, None)
        routes: Dict[int, int] = index_route.setdefault(route_key, {})

        for tc in getattr(delta, "tool_calls", None) or []:
            idx = getattr(tc, "index", None)
            if idx is None:
                idx = len(tool_calls)
            while len(tool_calls) <= idx:
                tool_calls.append({
                    "id": None,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
            # Honour an earlier re-point for this index so continuation chunks
            # land on the new call rather than the original slot.
            slot_idx = routes.get(idx, idx)
            if slot_idx >= len(tool_calls):
                slot_idx = idx
            slot = tool_calls[slot_idx]

            tc_id = getattr(tc, "id", None)
            # A different, non-empty id at an already-identified slot means the
            # provider is reusing the index for a new parallel call: start a new
            # slot so arguments are not merged across calls.
            if tc_id and slot["id"] and tc_id != slot["id"]:
                slot = {
                    "id": None,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
                tool_calls.append(slot)
                routes[idx] = len(tool_calls) - 1
            if tc_id and not slot["id"]:
                slot["id"] = tc_id

            fn = getattr(tc, "function", None)
            if fn is not None:
                if getattr(fn, "name", None):
                    slot["function"]["name"] = fn.name
                if getattr(fn, "arguments", None):
                    slot["function"]["arguments"] += fn.arguments
        return tool_calls

    def _create_tool_message(self, function_name: str, result: Any,
                             tool_call_id: Optional[str], is_ollama: bool = False) -> Dict[str, Any]:
        """Build the message that carries a tool's result back to the model.

        get_response_stream called this from its streaming tool loop and it was
        never defined, so the first tool result raised AttributeError. The
        broad `except Exception` around that loop swallowed it, set
        use_streaming = False, and dropped through to the non-streaming branch
        -- which discarded the tool calls too. The net effect was that tool
        calling appeared to do nothing on every streaming turn, with the real
        cause visible only as a logged warning.

        Two unit tests exercised this loop by assigning `_create_tool_message`
        onto the instance themselves, so they passed against a method
        production never had.

        Mirrors the formatting the non-streaming loop uses, including Ollama's
        natural-language variant.
        """
        if is_ollama:
            return self._format_ollama_tool_result_message(function_name, result)
        adapter = getattr(self, '_provider_adapter', None)
        if adapter is None:
            from .adapters import DefaultAdapter
            adapter = DefaultAdapter()
        return adapter.format_tool_result_message(function_name, result, tool_call_id)

    def _serialize_tool_calls(self, tool_calls) -> List[Dict]:
        """Convert tool calls to a serializable format for all providers."""
        serializable_tool_calls = []
        for tc in tool_calls:
            if isinstance(tc, dict):
                serializable_tool_calls.append(tc)  # Already a dict
            else:
                # Convert object to dict
                serializable_tool_calls.append({
                    "id": tc.id,
                    "type": getattr(tc, 'type', "function"),
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                })
        return serializable_tool_calls

    def _tool_call_fingerprint(self, tool_calls, is_ollama: bool = False) -> tuple:
        """Stable identity for a batch of tool calls, ignoring provider call ids.

        Two consecutive batches with the same fingerprint and no prose between
        them mean the provider is repeating itself, not making progress. Call
        ids are excluded deliberately: Ollama mints a fresh one every turn, so
        an id-sensitive comparison would never match.
        """
        fingerprint = []
        for tool_call in tool_calls:
            function_name, arguments, _ = self._extract_tool_call_info(
                tool_call, is_ollama)
            if self._tool_arguments_parse_failed(arguments):
                if isinstance(tool_call, dict):
                    fn = tool_call.get("function")
                    if isinstance(fn, dict) and "arguments" in fn:
                        raw_args = fn.get("arguments")
                    else:
                        raw_args = tool_call.get("arguments")
                else:
                    raw_args = getattr(
                        getattr(tool_call, "function", None), "arguments", None
                    )
                rendered = (
                    _TOOL_ARGUMENTS_PARSE_FAILED,
                    raw_args if isinstance(raw_args, str) else repr(raw_args),
                )
            else:
                try:
                    rendered = json.dumps(arguments, sort_keys=True, default=str)
                except (TypeError, ValueError):
                    rendered = str(arguments)
            fingerprint.append((function_name, rendered))
        return tuple(fingerprint)

    def _has_invalid_stream_tool_call(
        self,
        tool_calls: Optional[List],
        formatted_tools: Optional[List],
        is_ollama: bool = False,
    ) -> bool:
        """True when any call names a tool not declared in ``formatted_tools`` or has unparseable args."""
        if not tool_calls:
            return False
        declared = {
            tool["function"]["name"]
            for tool in (formatted_tools or ())
            if isinstance(tool, dict)
            and isinstance(tool.get("function"), dict)
            and tool["function"].get("name")
        }
        has_named_declarations = bool(declared) or not formatted_tools
        for tool_call in tool_calls:
            function_name, arguments, _ = self._extract_tool_call_info(tool_call, is_ollama)
            if self._tool_arguments_parse_failed(arguments):
                return True
            if has_named_declarations and function_name not in declared:
                return True
        return False

    def _extract_tool_call_info(self, tool_call, is_ollama: bool = False) -> tuple:
        """Extract function name, arguments, and tool_call_id from a tool call.
        
        Handles both dict and object formats for tool calls.
        """
        if isinstance(tool_call, dict):
            return self._parse_tool_call_arguments(tool_call, is_ollama)
        else:
            # Handle object-style tool calls
            try:
                function_name = tool_call.function.name
                arguments = parse_tool_arguments(tool_call.function.arguments) if tool_call.function.arguments else {}
                tool_call_id = tool_call.id
            except (json.JSONDecodeError, AttributeError, TypeError) as e:
                logger.error(f"Error parsing object-style tool call: {e}")
                function_name = getattr(getattr(tool_call, 'function', None), 'name', None) or "unknown_function"
                # See _parse_tool_call_arguments: a parse failure is not {}.
                arguments = _TOOL_ARGUMENTS_PARSE_FAILED
                tool_call_id = getattr(tool_call, 'id', None) or f"tool_{id(tool_call)}"
            return function_name, arguments, tool_call_id

    @staticmethod
    def _tool_arguments_parse_failed(arguments) -> bool:
        """True when tool-call arguments could not be parsed (vs. legitimately empty)."""
        return arguments is _TOOL_ARGUMENTS_PARSE_FAILED

    _tool_parse_error_message = staticmethod(tool_parse_error_message)

    # Response without tool calls
    def response(
        self,
        prompt: Union[str, List[Dict]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        stream: bool = True,
        verbose: bool = True,
        markdown: bool = True,
        console: Optional['Console'] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        agent_tools: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        task_description: Optional[str] = None,
        task_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """Simple function to get model response without tool calls or complex features"""
        try:
            import litellm
            import logging
            logger = get_logger(__name__)
            
            litellm.set_verbose = False
            start_time = time.time()
            
            logger.debug("Using synchronous response function")
            
            # Log all self values when in debug mode
            self._log_llm_config(
                'Response method',
                model=self.model,
                timeout=self.timeout,
                temperature=temperature,
                top_p=self.top_p,
                n=self.n,
                max_tokens=self.max_tokens,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
                stream=stream,
                verbose=verbose,
                markdown=markdown,
                kwargs=str(kwargs)
            )
            
            # Build messages list using shared helper (simplified version without JSON output)
            messages, _ = self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt
            )

            # Get response from LiteLLM
            response_text = ""
            completion_params = self._build_completion_params(
                messages=messages,
                temperature=temperature,
                stream=stream,
                **kwargs
            )
            
            if stream:
                with _get_live()(_get_display_functions()['display_generating']("", start_time), console=console or self.console, refresh_per_second=4) as live:
                    for chunk in self._completion_with_retry(**completion_params):
                        content = self._process_streaming_chunk(chunk)
                        if content:
                            response_text += content
                            live.update(_get_display_functions()['display_generating'](response_text, start_time))
            else:
                # Use retry wrapper for non-streaming calls
                response = self._completion_with_retry(**completion_params)
                response_text = response.choices[0].message.content.strip() if response.choices[0].message.content else ""

            if verbose:
                with _bind_active_display_llm(self):
                    _get_display_functions()['display_interaction'](
                        prompt if isinstance(prompt, str) else prompt[0].get("text", ""),
                        response_text,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        console=console or self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
            
            return response_text.strip() if response_text else ""

        except Exception as error:
            if verbose:
                _get_display_functions()['display_error'](f"Error in response: {str(error)}")
            raise

    # Async version of response function. Response without tool calls
    async def aresponse(
        self,
        prompt: Union[str, List[Dict]],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        stream: bool = True,
        verbose: bool = True,
        markdown: bool = True,
        console: Optional['Console'] = None,
        agent_name: Optional[str] = None,
        agent_role: Optional[str] = None,
        agent_tools: Optional[List[str]] = None,
        task_name: Optional[str] = None,
        task_description: Optional[str] = None,
        task_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """Async version of response function"""
        try:
            import litellm
            import logging
            logger = get_logger(__name__)
            
            litellm.set_verbose = False
            start_time = time.time()
            
            logger.debug("Using asynchronous response function")
            

            # Log all self values when in debug mode
            self._log_llm_config(
                'Async response method',
                model=self.model,
                timeout=self.timeout,
                temperature=temperature,
                top_p=self.top_p,
                n=self.n,
                max_tokens=self.max_tokens,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
                stream=stream,
                verbose=verbose,
                markdown=markdown,
                kwargs=str(kwargs)
            )
            
            # Build messages list using shared helper (simplified version without JSON output)
            messages, _ = self._build_messages(
                prompt=prompt,
                system_prompt=system_prompt
            )

            # Get response from LiteLLM
            response_text = ""
            completion_params = self._build_completion_params(
                messages=messages,
                temperature=temperature,
                stream=stream,
                **kwargs
            )
            
            if stream:
                with _get_live()(_get_display_functions()['display_generating']("", start_time), console=console or self.console, refresh_per_second=4) as live:
                    async for chunk in await self._acompletion_with_retry(**completion_params):
                        content = self._process_streaming_chunk(chunk)
                        if content:
                            response_text += content
                            live.update(_get_display_functions()['display_generating'](response_text, start_time))
            else:
                # Use retry wrapper for non-streaming async calls
                response = await self._acompletion_with_retry(**completion_params)
                response_text = response.choices[0].message.content.strip() if response.choices[0].message.content else ""

            if verbose:
                with _bind_active_display_llm(self):
                    _get_display_functions()['display_interaction'](
                        prompt if isinstance(prompt, str) else prompt[0].get("text", ""),
                        response_text,
                        markdown=markdown,
                        generation_time=time.time() - start_time,
                        console=console or self.console,
                        agent_name=agent_name,
                        agent_role=agent_role,
                        agent_tools=agent_tools,
                        task_name=task_name,
                        task_description=task_description,
                        task_id=task_id
                    )
            
            return response_text.strip() if response_text else ""

        except Exception as error:
            if verbose:
                _get_display_functions()['display_error'](f"Error in response_async: {str(error)}")
            raise

    def _generate_tool_definition(self, function_or_name) -> Optional[Dict]:
        """Generate a tool definition from a function or function name."""
        if callable(function_or_name):
            # Function object passed directly
            func = function_or_name
            # If it's a BaseTool/FunctionTool instance, honour its declared schema
            # (respects @tool name= override and excludes Injected[T] params) instead
            # of re-deriving from the raw wrapped function's signature.
            if not inspect.isclass(func) and hasattr(func, 'get_schema'):
                tool_def = self._normalize_tool_definition(
                    func.get_schema(), label=getattr(func, "name", None)
                )
                logger.debug(f"Generated tool definition from get_schema(): {tool_def}")
                return tool_def
            function_name = func.__name__
            logger.debug(f"Generating tool definition for callable: {function_name}")
        else:
            # Function name string passed
            function_name = function_or_name
            logger.debug(f"Attempting to generate tool definition for: {function_name}")
            
            # First try to get from the tool registry (preferred method)
            try:
                from ..tools.registry import get_registry
                registry = get_registry()
                tool = registry.get(function_name)
                if tool:
                    logger.debug(f"Found tool in registry: {function_name}")
                    # If it's a BaseTool, get its schema
                    if not inspect.isclass(tool) and hasattr(tool, 'get_schema'):
                        return self._normalize_tool_definition(
                            tool.get_schema(), label=getattr(tool, "name", function_name)
                        )
                    # If it's a callable, use it as func
                    if callable(tool):
                        func = tool
                    else:
                        logger.debug(f"Tool {function_name} in registry is not callable")
                        return None
                else:
                    # Registry only, like OpenAIClient._generate_tool_definition_from_name:
                    # never globals() or __main__, which tool execution refuses too.
                    logger.debug(f"Tool {function_name} not found in registry")
                    return None
            except ImportError:
                logger.debug("Tool registry not available")
                return None

        # Delegate signature introspection + schema generation to the shared
        # core helper so all layers produce identical, provider-safe schemas
        # (including array 'items' normalisation via fix_array_schemas).
        tool_def = self._normalize_tool_definition(
            build_tool_definition(func, function_name),
            label=function_name,
            fix_arrays=False,
        )
        logger.debug(f"Generated tool definition: {tool_def}")
        return tool_def
