"""Run an agent's model middleware around each model request, on every chat path.

A tool turn makes one request per round, and each passes through ``before_model``,
``wrap_model_call`` and ``after_model``. Hooks get copies of the messages: a rewrite
changes what is sent, not the conversation, and is applied afresh each round.
The LiteLLM entry points find the turn's middleware in ``_bound``; the native loops
receive it as an argument.
"""

import concurrent.futures
import copy
import inspect
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import partial, wraps
from types import SimpleNamespace
from typing import Any

from .._logging import get_logger
from ..errors import BudgetExceededError
from .error_classifier import mark_hook_failure
from .openai_client import _completion_to_stream_chunk, _field as _get, process_stream_chunks

logger = get_logger(__name__)

_bound: "ContextVar[Any]" = ContextVar("praisonai_model_middleware", default=None)  # (llm, middleware)
_depth: "ContextVar[int]" = ContextVar("praisonai_model_hook_depth", default=0)
_helper_counter: "ContextVar[Any]" = ContextVar("praisonai_helper_usage", default=None)  # count(reply, model)
_REQUEST = "_middleware_request"


@contextmanager
def bind(llm, middleware):
    """Run the requests ``llm`` makes in this block through ``middleware``.

    An agent binds ``None`` around a helper that picks its own model (guardrail,
    learning, goal judge); the helper passes that on with ``adopt``.
    """
    token = _bound.set((llm, middleware))
    try:
        yield middleware
    finally:
        _bound.reset(token)


@contextmanager
def count_helpers(counter):
    """Report each paid reply of a helper that ``adopt`` binds in this block to ``counter(reply, model)``."""
    token = _helper_counter.set(counter)
    try:
        yield
    finally:
        _helper_counter.reset(token)


@contextmanager
def adopt(llm, owner=None):
    """Bind ``llm`` to the middleware bound to ``owner``, if any; without an owner, also to the usage counter."""
    middleware = _for(owner)
    counter = _helper_counter.get() if owner is None and hasattr(llm, "_track_token_usage") else None
    with bind(llm, middleware and middleware.for_helper(getattr(llm, "model", None))) as bound:
        if counter is None:
            yield bound
            return
        from .llm import _usage_sink
        # ``asked``: a panel names the reference that wrote the reply, so it is priced as that model.
        token = _usage_sink.set((llm, lambda reply, model=None, asked=llm: counter(
            reply, getattr(asked, "model", None) or model)))
        try:
            yield bound
        finally:
            _usage_sink.reset(token)


def send(request, **params):
    """Make a helper's direct Chat Completions ``request`` through the hooks bound to ``None``."""
    middleware = _for(None)
    if middleware is None:
        return request(**params)
    return middleware.for_helper(params["model"]).completion(request, **params)


def run_sync_turn(coro, middleware):
    """Run a synchronous turn's request loop, keeping its model hooks on this thread."""
    from ..utils.async_bridge import CallerThread, run_coroutine_on_thread_loop
    if middleware is None:
        return run_coroutine_on_thread_loop(coro, timeout=None)
    middleware.caller = CallerThread()
    return middleware.caller.run_turn(coro)


def _ends_turn(error):
    """Budget spent, turn cancelled or process stopping: no hook may retry past these."""
    return (isinstance(error, (BudgetExceededError, InterruptedError, concurrent.futures.CancelledError))
            or not isinstance(error, Exception))


@contextmanager
def _hooks(failures):
    """Run hooks: mark what they raise, so that no layer pays for the request again.

    Requests a hook makes itself, even with the agent's own model, do not pass through hooks.
    """
    try:
        with bind(None, None):
            yield
    except Exception as error:
        mark_hook_failure(error)
        failures.append(error)
        raise


def _copied(part):
    """A copy of a part of a request, which hooks may edit at any depth."""
    if isinstance(part, dict):
        return {name: _copied(value) for name, value in part.items()}
    if isinstance(part, list):
        return [_copied(value) for value in part]
    return copy.deepcopy(part) if hasattr(part, "model_dump") else part  # an SDK's tool call


def _put(obj, name, value):
    obj.__setitem__(name, value) if isinstance(obj, dict) else setattr(obj, name, value)


def _charge(raw, other):
    """Give ``raw``, already reported, the usage of ``other``, the paid reply not reported yet."""
    if hasattr(raw, "chunks"):
        raw.chunks = None  # they carry the old usage
    paid, other = (reply[2] if isinstance(reply, tuple) else reply for reply in (raw, other))
    if paid is not None:
        _put(paid, "usage", None if other is None else _get(other, "usage"))


class _Made(SimpleNamespace):
    """A reply no provider sent, readable like LiteLLM's: by attribute or by key."""
    __getitem__ = SimpleNamespace.__getattribute__

    def get(self, name, default=None):
        return getattr(self, name, default)


class _Chat:
    """Read, rewrite or make the text of a Chat Completions reply."""

    @staticmethod
    def read(raw):
        choices = _get(raw, "choices")
        content = _get(_get(choices[0], "message"), "content") if choices else None
        return content if isinstance(content, str) else ""

    @staticmethod
    def write(raw, text):
        _put(_get(_get(raw, "choices")[0], "message"), "content", text)
        if hasattr(raw, "chunks"):
            raw.chunks = None
        return raw

    @staticmethod
    def make(reply):
        message = _Made(role="assistant", content=reply.content, tool_calls=reply.tool_calls)
        return _Made(id=None, model=reply.model, usage=None,
                     choices=[_Made(index=0, message=message, finish_reason="stop")])


class _Responses:
    """The same for a Responses API result."""

    @staticmethod
    def _blocks(raw):
        return [block for item in _get(raw, "output") or [] if _get(item, "type") == "message"
                for block in _get(item, "content") or [] if _get(block, "type") == "output_text"]

    @classmethod
    def read(cls, raw):
        return "".join(_get(block, "text") or "" for block in cls._blocks(raw))

    @classmethod
    def write(cls, raw, text):
        blocks = cls._blocks(raw) or [{"type": "output_text"}]
        if not cls._blocks(raw):
            _put(raw, "output", [*(_get(raw, "output") or []), {"type": "message", "content": blocks}])
        for i, block in enumerate(blocks):
            _put(block, "text", "" if i else text)
        return raw

    @classmethod
    def make(cls, reply):
        calls = [dict(_get(call, "function"), type="function_call", call_id=_get(call, "id"))
                 for call in reply.tool_calls or []]
        return cls.write({"status": "completed", "model": reply.model, "output": calls}, reply.content)


# The same for a consumed Responses API stream: ``(text, tool_calls, final_response)``.
_ResponsesStream = SimpleNamespace(
    read=lambda raw: raw[0] or "", write=lambda raw, text: (text, *raw[1:]),
    make=lambda reply: (reply.content, reply.tool_calls, None))


class ModelMiddleware:
    """The model hooks of one agent turn.

    ``live``: text reaches the caller as it arrives (``iter_stream``), so a reply can be
    observed but not changed. ``caller``: the thread waiting for a synchronous turn
    (``run_sync_turn``), where its hooks run. ``unused``: reports a paid reply that the
    request loop will not see.
    """

    helper = False
    caller = None
    context = None  # of the last request prepared, for a reply that is only observed

    def __init__(self, agent, manager, *, live=False, model=None, unused=None):
        self.agent, self.manager, self.live = agent, manager, live
        self.model = str(model or getattr(agent, "llm", "") or "")
        self.unused = unused
        self.failures = []  # what the hooks raised, shared with ``for_helper``
        if live and manager.has_wrap_model_call:
            logger.warning(
                f"Agent {agent.name}: wrap_model_call middleware is not applied to streamed "
                "responses (iter_stream / stream=True). Use chat() or achat() to run it.")

    def for_helper(self, model):
        """The same hooks for a request whose reply the engine reads itself (a verdict, JSON).

        A hook may rewrite or answer the request, but its edits to the text of a real
        reply, meant for answers, would garble these.
        """
        twin = copy.copy(self)
        twin.model, twin.helper = str(model or self.model), True
        return twin

    def _request(self, params):
        from ..hooks import InvocationContext, ModelRequest

        messages = _copied(list(params["messages"]))
        for message in messages:
            if isinstance(message, dict) and message.get("content", "") is None:
                message["content"] = ""  # a tool call without text; restored by ``_sent``
        return ModelRequest(
            messages=messages, model=self.model,
            temperature=params.get("temperature"), tools=_copied(params.get("tools")),
            context=InvocationContext(
                agent_id=self.agent.name, run_id=getattr(self.agent, "_current_run_id", "unknown"),
                session_id=getattr(self.agent, "_session_id", None) or "default", model_name=self.model,
                metadata={"internal": True} if self.helper else {}))

    @staticmethod
    def _sent(params, request):
        changed = {name: value for name in ("temperature", "tools")
                   if (value := getattr(request, name)) is not None}
        messages = [{**m, "content": None} if isinstance(m, dict) and m.get("tool_calls") and m.get("content") == ""
                    else m for m in request.messages]
        return {**params, "messages": messages, **changed}

    def _reply(self, raw, shape, context):
        from ..hooks import ModelResponse
        text = shape.read(raw)
        return ModelResponse(content=text, model=self.model, context=context, extra={"raw": raw, "_text": text})

    def prepare(self, params):
        """The request as ``before_model`` leaves it."""
        with _hooks(self.failures):
            request = self._request(params)
            context = request.context  # a hook may change the request itself
            sent = self.manager.run_before_model(request)
            self.context = sent.context or context
            return self._sent(params, sent)

    def _settle(self, response, last, shape):
        """The provider-shaped reply for what the hooks returned; ``last`` is the last real one."""
        from ..hooks import ModelResponse
        if isinstance(response, str):
            response = ModelResponse(content=response, model=self.model)
        if not isinstance(response, ModelResponse):
            return response
        # A hook may answer with a new ModelResponse: keep the tool calls and usage of the
        # reply it saw. With no reply at all it skipped the request.
        extra = response.extra if "raw" in response.extra else last.extra if last else {}
        raw = extra.get("raw")
        if extra and response.content == extra["_text"]:
            return raw
        if raw is not None and self.helper:
            logger.info("A model hook's change to the reply of an internal request (%s) is not applied.", self.model)
            return raw
        if raw is None:
            return shape.make(response)
        if shape is _Chat and not extra["_text"]:
            # Record a refusal or an empty answer now: the new text hides it.
            self.agent._extract_llm_response_content(raw)
        return shape.write(raw, response.content or "")

    def run(self, params, send, shape=_Chat, unused=None):
        """Send ``params`` through every hook; ``send`` returns the provider's reply.

        ``unused`` is told of each paid reply that is not returned, and may raise when that
        spends the budget.
        """
        last = failed = failed_after = None
        context, reported = None, []
        unused = unused or self.unused

        def drop_last():
            nonlocal last
            reply, last = last, None
            if reply is not None and unused is not None:
                reported.append(reply.extra["raw"])
                unused(reply.extra["raw"])

        def call(request):
            nonlocal last, failed
            if failed_after is not None:
                raise failed_after
            if failed is not None and _ends_turn(failed):
                raise failed
            try:
                drop_last()  # a wrapper asks again
                raw = send(self._sent(params, request))
            except BaseException as error:
                failed = error
                raise
            last, failed = self._reply(raw, shape, request.context or context), None
            return last

        def after(response):
            nonlocal failed_after
            try:
                return self.manager.run_after_model(response)
            except Exception as error:
                failed_after = error  # no wrapper may pay for this request again
                raise
        try:
            with bind(None, None):  # a hook's own requests do not pass through hooks
                first = self._request(params)
                context = first.context
                response = self.manager.execute_model_call(first, call, after)
            if failed_after is not None:  # a wrapper may not answer in its place
                raise failed_after
        except Exception as error:
            if failed is None:  # not the provider's error, nor a hook's report of it
                mark_hook_failure(error)
                self.failures.append(error)
                with suppress(BudgetExceededError):  # the hook's error ends the turn already
                    drop_last()
            raise
        except BaseException:  # cancelled after a paid reply
            with suppress(BudgetExceededError):
                drop_last()
            raise
        finally:
            if failed is not None and _ends_turn(failed):
                raise failed
        raw = getattr(response, "extra", {}).get("raw")
        if any(raw is reply for reply in reported):
            # The wrapper chose an earlier reply, and the request loop reports what it gets.
            _charge(raw, last and last.extra["raw"])
        return self._settle(response, last, shape)

    async def _on_worker(self, chain):
        from ..agent.tool_execution import _loop_tool_pool
        from ..hooks.middleware import run_sync_chain

        # A chain holds its thread, and its hook may await another agent's turn on this
        # loop: each nesting level has its own pool, as tool middleware does.
        depth = _depth.get()

        def nested(submit):
            token = _depth.set(depth + 1)
            try:
                return chain(submit)
            finally:
                _depth.reset(token)
        return await run_sync_chain(
            nested, self.caller or _loop_tool_pool(f"model{depth or ''}"), keep_context=True)

    async def arun(self, params, send, shape=_Chat, unused=None):
        return await self._on_worker(lambda submit: self.run(params, lambda sent: submit(send(sent)), shape, unused))

    def observe(self, raw, shape=_Chat, unused=None):
        """Show ``after_model`` a reply the caller already has."""
        reply, unused = self._reply(raw, shape, self.context), unused or self.unused
        try:
            with _hooks(self.failures):
                response = self.manager.run_after_model(reply)
        except BaseException:  # a cancel too: the reply is paid for
            if raw is not None and unused is not None:
                with suppress(BudgetExceededError):  # the hook's error ends the turn already
                    unused(raw)
            raise
        if getattr(response, "content", response) != reply.extra["_text"]:
            logger.warning(
                f"Agent {self.agent.name}: an after_model change is not applied to streamed "
                "responses (iter_stream / stream=True). Use chat() or achat() to rewrite replies.")

    def tee(self, stream):
        """Yield ``stream`` as it arrives, then observe the whole reply."""
        from .llm import LLM
        chunks = []
        try:
            for chunk in stream:
                chunks.append(chunk)
                yield chunk
        finally:
            LLM._close_sync_stream(stream)
        self.observe(process_stream_chunks(chunks))

    async def _atee(self, stream):
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
            yield chunk
        await self._on_worker(lambda submit: self.observe(process_stream_chunks(chunks)))

    def completion(self, send, **params):
        """A Chat Completions call, whose reply is an iterator of chunks with ``stream=True``."""
        if not params.get("stream"):
            return self.run(params, lambda sent: send(**sent))
        if self.live or not self.manager.may_change_reply:
            stream = send(**self.prepare(params))
            return self.tee(stream) if self.manager.has_after_model else stream
        # These hooks need the whole reply first, so its chunks arrive together.

        def collect(sent):
            chunks = list(send(**sent))
            raw = process_stream_chunks(chunks)
            if raw is not None:
                raw.chunks = chunks
            return raw
        raw = self.run(params, collect)
        return iter(getattr(raw, "chunks", None) or ([] if raw is None else [_completion_to_stream_chunk(raw)]))

    async def acompletion(self, send, **params):
        if not params.get("stream"):
            return await self.arun(params, lambda sent: send(**sent))
        if not self.manager.may_change_reply:
            stream = await send(**await self._on_worker(lambda submit: self.prepare(params)))
            return self._atee(stream) if self.manager.has_after_model else stream

        async def collect(sent):
            return [chunk async for chunk in await send(**sent)]

        async def replay(chunks):
            for chunk in chunks:
                yield chunk
        return replay(await self._on_worker(
            lambda submit: self.completion(lambda **sent: submit(collect(sent)), **params)))


def _for(llm):
    bound = _bound.get()
    return bound[1] if bound is not None and bound[0] is llm else None


def around_completion(method):
    """Decorate a sync or async ``_completion_with_retry``."""
    run = ModelMiddleware.acompletion if inspect.iscoroutinefunction(method) else ModelMiddleware.completion

    @wraps(method)
    def call(self, **params):
        middleware = _for(self)
        if middleware is None:
            return method(self, **params)

        def send(**sent):
            self._check_bound_request_cancelled()  # a hook may cancel the turn
            return method(self, **sent)
        return run(middleware, send, **params)
    return call


def around_responses_build(method):
    """Keep the chat request with the params built from it: hooks see its messages."""
    @wraps(method)
    def build(self, messages, tools=None, temperature=None, **kwargs):
        params = method(self, messages, tools=tools, temperature=temperature, **kwargs)
        if _for(self) is not None:
            params[_REQUEST] = dict(kwargs, messages=messages, tools=tools, temperature=temperature)
        return params
    return build


def around_responses(method):
    """Decorate a Responses API call taking ``**params``, or ``params, *args`` to stream."""
    streams = inspect.getfullargspec(method).varkw != "params"
    shape = _ResponsesStream if streams else _Responses
    is_async = inspect.iscoroutinefunction(method)
    run = ModelMiddleware.arun if is_async else ModelMiddleware.run

    @wraps(method)
    def call(self, *args, **params):
        middleware = _for(self)
        if middleware is None:
            return method(self, *args, **params)
        request = (args[0] if streams else params).pop(_REQUEST)
        stop_reason = self._last_stop_reason

        def send(sent):
            self._check_bound_request_cancelled()
            self._last_stop_reason = stop_reason  # drop that of an attempt a wrapper discarded
            built = self._build_responses_params(**sent)
            built.pop(_REQUEST, None)
            return method(self, built, *args[1:], **params) if streams else method(self, **built)

        def unused(raw):
            if streams or not is_async:  # the other async calls count their own replies
                self._track_token_usage(raw[2] if streams else raw, self.model)

        def live():
            result = yield from send(middleware.prepare(request))
            middleware.observe(result, shape, unused)
            return result
        return live() if inspect.isgeneratorfunction(method) else run(middleware, request, send, shape, unused)
    return call
