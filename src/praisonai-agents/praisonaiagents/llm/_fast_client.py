"""Opt-in fast path for OpenAI chat completions (``PRAISONAI_NATIVE=1``).

With the flag set, ``OpenAIClient.sync_client``/``async_client`` return a
:class:`FastOpenAIClient` over the registered :class:`LLMTransportProtocol`
(the built-in ``_fast_transport`` unless another one is registered).
Eligible non-streaming ``chat.completions.create`` calls go through the
transport; every other call goes to a real openai client built on first use.
The flag and the registered transport are re-read on every call.
Eligibility is decided before any byte is sent, and a request the transport
started is never re-sent through the SDK. Errors, retry rules and printed
responses come from the installed openai SDK, imported only when needed.

Differences a caller can see when the flag is on:

* Responses are ``FastView`` objects. Attribute access, ``str``/``repr``,
  ``model_dump``, ``==``, copy and pickle match the SDK's ``ChatCompletion``,
  but ``isinstance(resp, ChatCompletion)`` is False.
* Requests carry ``User-Agent: praisonaiagents`` and no ``X-Stainless-*`` headers.
"""

import asyncio
import contextvars
import json
import logging
import math
import os
import threading
import time

from .._logging import get_logger
from ..utils.async_bridge import _sync_caller_alone
from ._fast_views import FastView, parse_completion, to_sdk
from .protocols import LLMTransportError

logger = get_logger(__name__)

_DEFAULT = object()
_transport = _DEFAULT  # the built-in transport, loaded the first time the flag is on

# Body fields every supported openai SDK (1.68.2 .. 3.x) accepts for chat.completions.create.
_CHAT_FIELDS = frozenset((
    "audio", "frequency_penalty", "function_call", "functions", "logit_bias", "logprobs",
    "max_completion_tokens", "max_tokens", "messages", "metadata", "modalities", "model", "n",
    "parallel_tool_calls", "prediction", "presence_penalty", "reasoning_effort", "response_format",
    "seed", "service_tier", "stop", "store", "stream", "stream_options", "temperature",
    "tool_choice", "tools", "top_logprobs", "top_p", "user", "web_search_options"))
# OPENAI_* variables this path honours (or the SDK ignores); any other one set means "use the SDK".
_OPENAI_ENV = frozenset(("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MAX_RETRIES",
                         "OPENAI_TIMEOUT", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_MODEL_NAME"))
_SDK_ONLY_ENV = frozenset(("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"))
_HTTPX_ERRORS = {"connect": "ConnectError", "connect_timeout": "ConnectTimeout", "read_timeout": "ReadTimeout",
                 "write_timeout": "WriteTimeout", "pool_timeout": "PoolTimeout", "read": "ReadError",
                 "write": "WriteError", "protocol": "RemoteProtocolError"}
_SDK_DEFAULT_MAX_RETRIES = 2
_SDK_DEFAULT_TIMEOUT = (5.0, 600.0)  # openai's Timeout(600, connect=5), per phase


_transport_lock = threading.Lock()


def register_llm_transport(transport):
    """Install the transport used when ``PRAISONAI_NATIVE=1`` (``None`` removes it)."""
    global _transport
    with _transport_lock:
        _transport = transport


def native_flag_on(value=None):
    """Whether ``PRAISONAI_NATIVE`` (or ``value``) turns the fast path on: 1, true, yes or on."""
    raw = os.environ.get("PRAISONAI_NATIVE", "") if value is None else value
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_llm_transport():
    """The registered transport when ``PRAISONAI_NATIVE`` is on, else ``None``."""
    global _transport
    if not native_flag_on():
        return None
    with _transport_lock:  # a registration made meanwhile is never overwritten by the default
        if _transport is _DEFAULT:
            _transport = _load_default_transport()
        return _transport


def _load_default_transport():
    """The built-in transport, or ``None`` (one warning) when it cannot load."""
    try:
        import importlib.util
        if importlib.util.find_spec("aiohttp") is None:
            raise ImportError("aiohttp is not installed")
        from ._fast_transport import FastTransport
        return FastTransport()
    except Exception as e:  # noqa: BLE001 - any failure means "use the SDK"
        logger.warning("PRAISONAI_NATIVE is set but the fast LLM transport could not load (%s); "
                       "using the openai SDK.", e)
        return None


class _Retry:
    __slots__ = ("delay",)

    def __init__(self, delay):
        self.delay = delay


class _Ineligible(Exception):
    """This call must go to the openai SDK; nothing has been sent."""


# Methods a test or an instrumentation library may wrap to see or fake the SDK's requests.
_PATCH_POINTS = (("openai", "OpenAI", "__init__"), ("openai", "AsyncOpenAI", "__init__"),
                 ("openai.resources.chat.completions", "Completions", "create"),
                 ("openai.resources.chat.completions", "AsyncCompletions", "create"),
                 ("openai._base_client", "SyncAPIClient", "request"),
                 ("openai._base_client", "AsyncAPIClient", "request"),
                 ("httpx", "Client", "send"), ("httpx", "AsyncClient", "send"),
                 ("httpx2", "Client", "send"), ("httpx2", "AsyncClient", "send"))


def _sdk_patched():
    """True when the SDK's client, create or send methods were replaced or wrapped (keep its route).

    Every layer of a ``functools.wraps`` chain must be a plain function defined in
    that package, so mocks, wrapt proxies and decorators added by tests or
    instrumentation libraries all count.
    """
    import sys
    import types
    for module_name, class_name, attr in _PATCH_POINTS:
        cls = getattr(sys.modules.get(module_name), class_name, None)
        if cls is None:
            continue
        home = os.path.dirname(getattr(sys.modules.get(module_name.split(".")[0]), "__file__", None) or "")
        layer, depth = getattr(cls, attr, None), 0
        while layer is not None and depth < 32:  # outermost wrapper first
            depth += 1
            if type(layer) is not types.FunctionType or not home \
                    or not layer.__code__.co_filename.startswith(home + os.sep):
                return True
            layer = getattr(layer, "__wrapped__", None)
    return False


def _env_reason(transport):
    honours_env = hasattr(transport, "env_reason")  # it reads proxy/CA variables itself
    for name in os.environ:
        upper = name.upper()
        if (upper.startswith("OPENAI_") and upper not in _OPENAI_ENV) or (upper in _SDK_ONLY_ENV and not honours_env):
            return name
    for name in ("openai", "httpx", "httpx2"):
        if logging.getLogger(name).isEnabledFor(logging.INFO):  # the SDK logs each request there
            return f"{name} logging"
    return None


def _wire(value):
    """``value`` as plain JSON (views become their JSON); raise ``_Ineligible`` otherwise."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
    elif isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _wire(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        return [_wire(v) for v in value]
    elif isinstance(value, FastView):
        value._tree.flush()  # in-place list edits (e.g. tool_calls.clear()) must be sent
        return _wire(value._raw)
    raise _Ineligible(type(value).__name__)


# As httpx builds a request URL: a space or non-ASCII letter in the path or query
# is percent-encoded, while "%xx" escapes and the reserved characters are kept.
_PATH_SAFE = "/%!$&'()*+,;=:@~"


def _escape_url(url):
    from urllib.parse import quote, urlsplit, urlunsplit
    p = urlsplit(url)
    return urlunsplit((p.scheme, p.netloc, quote(p.path, safe=_PATH_SAFE),
                       quote(p.query, safe=_PATH_SAFE + "?"), p.fragment))


class _SdkErrors:
    """The installed SDK's retry rules and errors, via its private helpers when present.

    If a later openai release drops one of them, the same behaviour comes from
    the SDK's public error classes and documented retry rules instead (one warning).
    """

    def __init__(self):
        import openai
        from openai import _base_client
        self.openai = openai
        self.hx = getattr(_base_client, "httpx2", None) or getattr(_base_client, "httpx", None)
        try:
            from openai._models import FinalRequestOptions
            helper = openai.OpenAI(api_key="unused", base_url="http://localhost/v1")
            self._private = (helper._should_retry, helper._calculate_retry_timeout,
                             helper._make_status_error_from_response, FinalRequestOptions.construct)
            helper.close()  # only its methods are used; none of them sends
        except (ImportError, AttributeError, TypeError) as e:
            logger.warning("PRAISONAI_NATIVE: openai %s changed internals the fast path reads (%s); "
                           "using its public error classes and standard retry rules.",
                           getattr(openai, "__version__", "?"), e)
            self._private = None
        if self.hx is None:
            import importlib
            import importlib.util
            self.hx = importlib.import_module("httpx2" if importlib.util.find_spec("httpx2") else "httpx")

    def should_retry(self, response):
        if self._private:
            return self._private[0](response)
        flag = response.headers.get("x-should-retry")
        if flag in ("true", "false"):
            return flag == "true"
        return response.status_code in (408, 409, 429) or response.status_code >= 500

    def delay(self, remaining, max_retries, headers):
        if self._private:
            opts = self._private[3](method="post", url="/chat/completions", max_retries=max_retries)
            return self._private[1](remaining, opts, headers)
        import random
        for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
            value = (headers or {}).get(name)
            try:
                wait = float(value) * scale
            except (TypeError, ValueError):
                wait = _http_date_wait(value) if name == "retry-after" else None
            if wait is not None and 0 < wait <= 60:
                return wait
        return min(0.5 * 2.0 ** (max_retries - remaining), 8.0) * (1 - 0.25 * random.random())

    def status_error(self, response):
        if self._private:
            return self._private[2](response)
        body = response.text.strip()
        try:
            body = json.loads(body)
        except ValueError:
            pass
        err = body.get("error", body) if isinstance(body, dict) else body
        message = err.get("message") if isinstance(err, dict) else None
        message = f"Error code: {response.status_code}" + (f" - {message}" if isinstance(message, str) and message else "")
        name = _PUBLIC_ERRORS.get(response.status_code) \
            or ("InternalServerError" if response.status_code >= 500 else "APIStatusError")
        return getattr(self.openai, name)(message, response=response, body=err)


def _http_date_wait(value):
    """Seconds until an HTTP-date ``Retry-After``, or ``None``."""
    import email.utils
    try:
        return email.utils.parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


_PUBLIC_ERRORS = {400: "BadRequestError", 401: "AuthenticationError", 403: "PermissionDeniedError",
                  404: "NotFoundError", 409: "ConflictError", 422: "UnprocessableEntityError",
                  429: "RateLimitError"}


def _sdk_tools():
    """The :class:`_SdkErrors` for the installed SDK (error path only)."""
    global _SDK_TOOLS
    if _SDK_TOOLS is None:
        _SDK_TOOLS = _SdkErrors()
    return _SDK_TOOLS


_SDK_TOOLS = None
_sleep = time.sleep  # tests replace this, not time.sleep for the whole process


class _Completions:
    def __init__(self, owner):
        self._owner = owner

    def create(self, **kwargs):
        return self._owner._create(kwargs)

    def __getattr__(self, name):
        return getattr(self._owner._sdk().chat.completions, name)


class _Chat:
    def __init__(self, owner):
        self._owner = owner
        self.completions = _Completions(owner)

    def __getattr__(self, name):
        return getattr(self._owner._sdk().chat, name)


# Options the SDK stores unchanged; base_url and timeout come back normalised, so they read from it.
_LOCAL_TYPES = {"api_key": str, "max_retries": int}


def _option(name):
    """A client option: read from the SDK client (exact types); assignment reaches both routes."""
    def get(self):
        with self._sdk_lock:
            client, value = self._sdk_client, self._options[name]
        if client is None and name in _LOCAL_TYPES and type(value) is _LOCAL_TYPES[name]:
            return value  # same value and type the SDK client would give; no need to build it
        return getattr(self._sdk() if client is None else client, name)

    def set(self, value):
        with self._sdk_lock:
            self._options[name] = value
            self._assigned[name] = value
            client = self._sdk_client
        if client is not None:
            setattr(client, name, value)
    return property(get, set)


def _timeout_pair(value):
    """``(connect, read)`` for a timeout the transport takes (a number or ``None``), else ``_Ineligible``."""
    if value is _DEFAULT:
        return _SDK_DEFAULT_TIMEOUT
    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise _Ineligible("timeout type")
    return value, value


class _FastClientBase:
    """What :class:`FastOpenAIClient` and :class:`AsyncFastOpenAIClient` share."""

    api_key, base_url, timeout, max_retries = (_option(n) for n in ("api_key", "base_url", "timeout", "max_retries"))

    def __init__(self, api_key, base_url, max_retries, timeout, sdk_factory):
        self._sdk_factory = sdk_factory
        self._options = {"api_key": api_key, "base_url": base_url,
                         "max_retries": _SDK_DEFAULT_MAX_RETRIES if max_retries is None else max_retries,
                         "timeout": _DEFAULT if timeout is None else timeout}
        self._assigned = {}  # options set after construction; applied to the SDK client too
        self._sdk_client = None
        self._closed = False
        self._sdk_lock = threading.Lock()
        self.chat = _Chat(self)

    def _sdk(self):
        with self._sdk_lock:
            if self._sdk_client is None:
                logger.debug("Fast LLM path: building the openai SDK client")
                client = self._sdk_factory()
                for name, value in self._assigned.items():
                    setattr(client, name, value)
                if self._closed and not isinstance(self, AsyncFastOpenAIClient):
                    client.close()  # used after close(): fail as a closed SDK client does
                self._sdk_client = client
            return self._sdk_client

    def __getattr__(self, name):
        if name.startswith("_") or (name == "aclose" and self._sdk_client is None):
            raise AttributeError(name)  # AsyncOpenAI has no aclose; don't build one to find out
        if self._closed and self._sdk_client is None and isinstance(self, AsyncFastOpenAIClient):
            # closed before any SDK client existed: one built now would be open (close() is async)
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        return getattr(self._sdk(), name)

    def is_closed(self):
        """True after :meth:`close`, as on the SDK client."""
        return self._closed or (self._sdk_client is not None and self._sdk_client.is_closed())

    def _prepare(self, kwargs):
        """``(transport, request)`` to send, or raise ``_Ineligible`` (nothing sent yet)."""
        transport = get_llm_transport()  # re-read: the flag or the registration may have changed
        if transport is None or self._closed:
            raise _Ineligible("flag off or no transport" if transport is None else "client closed")
        if kwargs.get("stream") or not {"model", "messages"} <= kwargs.keys():
            raise _Ineligible("stream or missing args")
        options = dict(self._options)
        body = dict(kwargs)
        timeout = _timeout_pair(body.pop("timeout") if "timeout" in body else options["timeout"])
        if not body.keys() <= _CHAT_FIELDS:
            raise _Ineligible("unknown kwarg")
        api_key, base, max_retries = options["api_key"], options["base_url"] or "https://api.openai.com/v1", \
            options["max_retries"]
        if not isinstance(api_key, str) or not isinstance(base, str) \
                or not base.startswith(("http://", "https://")) or "?" in base or "#" in base:
            raise _Ineligible("client options")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise _Ineligible("max_retries")  # the SDK rejects or reads it its own way
        url = _escape_url((base if base.endswith("/") else base + "/") + "chat/completions")
        reason = _env_reason(transport) or (_sdk_patched() and "patched openai SDK") \
            or (hasattr(transport, "env_reason") and transport.env_reason(url))
        if reason:
            raise _Ineligible(reason)
        data = json.dumps(_wire(body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                   "Accept": "application/json"}
        for env, header in (("OPENAI_ORG_ID", "OpenAI-Organization"), ("OPENAI_PROJECT_ID", "OpenAI-Project")):
            if os.environ.get(env):
                headers[header] = os.environ[env]
        return transport, (url, headers, data, timeout, max_retries)

    @staticmethod
    def _step(attempt, url, max_retries, outcome):
        """The result, or a ``_Retry`` with the SDK's wait; raises the SDK's error."""
        remaining = max_retries - attempt
        if not isinstance(outcome, tuple):
            tools = _sdk_tools()
            hx, openai = tools.hx, tools.openai
            request = hx.Request("POST", url)
            if not isinstance(outcome, LLMTransportError):  # a transport bug: report it, never re-send
                raise openai.APIConnectionError(request=request) from outcome
            if remaining > 0 and getattr(outcome, "retryable", True):
                return _Retry(tools.delay(remaining, max_retries, None))
            cause = getattr(hx, _HTTPX_ERRORS.get(outcome.kind, "ConnectError"))(str(outcome))
            cause.__cause__ = outcome.__cause__ or outcome
            err_cls = openai.APITimeoutError if outcome.kind.endswith("_timeout") else openai.APIConnectionError
            raise err_cls(request=request) from cause
        status, headers, body = outcome
        if 200 <= status < 300:
            return _parse(headers, body)
        tools = _sdk_tools()
        hx = tools.hx
        response = hx.Response(status, headers=list(headers.items()) if isinstance(headers, dict) else list(headers),
                               content=body, request=hx.Request("POST", url))
        if remaining > 0 and tools.should_retry(response):
            return _Retry(tools.delay(remaining, max_retries, response.headers))
        raise tools.status_error(response) from None


class FastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.OpenAI``; see the module docstring."""

    def close(self):
        """Close like the SDK client: later calls fail as they would on a closed SDK client.

        The shared transport stays open for other clients.
        """
        with self._sdk_lock:  # an SDK client built concurrently sees the flag and closes itself
            self._closed = True
            client = self._sdk_client
        if client is not None:
            return client.close()
        return None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def _create(self, kwargs):
        try:
            transport, (url, headers, data, timeout, max_retries) = self._prepare(kwargs)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            return self._sdk().chat.completions.create(**to_sdk(kwargs))
        for attempt in range(max_retries + 1):
            try:
                outcome = transport.send("POST", url, headers, data, timeout)
            except Exception as err:  # noqa: BLE001 - mapped to the SDK's error by _step
                outcome = err
            result = self._step(attempt, url, max_retries, outcome)
            if not isinstance(result, _Retry):
                return result
            _sleep(result.delay)
            if self._closed:  # closed during the wait: no new attempt, as a closed SDK client
                raise RuntimeError("Cannot send a request, as the client has been closed.")


class AsyncFastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.AsyncOpenAI``."""

    def close(self):
        """Async twin of :meth:`FastOpenAIClient.close`; returns a coroutine, as ``AsyncOpenAI.close()`` does."""
        with self._sdk_lock:
            self._closed = True
            client = self._sdk_client
        if client is not None:
            return client.close()
        return asyncio.sleep(0)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        await self.close()

    async def _create(self, kwargs):
        try:
            transport, (url, headers, data, timeout, max_retries) = self._prepare(kwargs)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            client = self._sdk()
            if self._closed and not client.is_closed():
                await client.close()  # used after close(): fail as a closed SDK client does
            return await client.chat.completions.create(**to_sdk(kwargs))
        # A sync agent.start() runs this on its own thread loop. For one call alone there, a
        # transport that allows it runs the blocking send() in a thread instead of loading its
        # async stack (aiohttp); the loop stays free, so Ctrl-C and deadlines still land.
        # Only with a finite timeout: it is per socket operation, so it stops a dead server
        # from holding a cancelled call's thread forever, but a server that keeps sending
        # slowly can still hold it. The throttle below stops such threads piling up.
        threaded = getattr(transport, "send_in_thread", False) is True and all(
            t is not None and math.isfinite(t) for t in timeout)
        if threaded and not _thread_send_ok():
            if _sync_caller_alone():  # only the throttle stopped it: worth saying
                logger.debug("LLM call takes the async path: an abandoned threaded send "
                             "is still running")
            threaded = False
        for attempt in range(max_retries + 1):
            try:
                if threaded and (attempt == 0 or _thread_send_ok()):
                    try:
                        outcome = await _in_thread(transport.send, "POST", url, headers, data, timeout)
                    except _NoThread:  # no thread to be had: the async path still works
                        threaded = False
                        outcome = await transport.asend("POST", url, headers, data, timeout)
                else:
                    outcome = await transport.asend("POST", url, headers, data, timeout)
            except Exception as err:  # noqa: BLE001 - mapped to the SDK's error by _step
                outcome = err
            result = self._step(attempt, url, max_retries, outcome)
            if not isinstance(result, _Retry):
                return result
            await asyncio.sleep(result.delay)
            if self._closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")


# Threaded sends whose caller gave up but whose request still runs. While any exist, new
# calls in this process take the async path, so repeated cancellations can't pile up
# threads and sockets. Each one ends when its request ends or a socket operation times
# out (the timeout is per operation, not a total deadline).
_abandoned_sends = set()
_abandoned_lock = threading.Lock()


def _reset_after_fork():
    """A forked child has none of the parent's threads, and the lock may have been held."""
    global _abandoned_lock
    _abandoned_lock = threading.Lock()
    _abandoned_sends.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def _thread_send_ok():
    """True when a lone sync caller owns the loop and no abandoned threaded send still runs."""
    return _sync_caller_alone() and not _abandoned_sends


async def _in_thread(fn, *args):
    """``await fn(*args)`` run on a daemon thread, in a copy of the caller's context: unlike
    the loop's executor, a call still running when the caller is cancelled never delays
    interpreter exit. A call cancelled before the thread starts it is skipped; one already
    running is not stopped: it runs until it ends or a socket operation times out, and its
    outcome is dropped."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    ctx = contextvars.copy_context()
    token = object()
    gone = threading.Event()
    finished = []  # set under the lock once the thread is done, so a late cancel adds nothing

    def on_done(fut):
        if fut.cancelled():
            gone.set()
            with _abandoned_lock:
                if not finished:
                    _abandoned_sends.add(token)

    future.add_done_callback(on_done)

    def settle(ok, value):
        if future.done():  # the caller was cancelled meanwhile
            logger.debug("LLM call finished after its caller gave up; result dropped")
            return
        if not ok and isinstance(value, StopIteration):  # a future refuses StopIteration
            value = RuntimeError(f"transport send() raised StopIteration: {value!r}")
        (future.set_result if ok else future.set_exception)(value)

    def work():
        try:
            # future.cancelled() from this thread is a best-effort read (safe under the GIL)
            if gone.is_set() or future.cancelled():  # cancelled before sending: don't send
                return
            try:
                outcome = (True, ctx.run(fn, *args))
            except BaseException as err:  # noqa: BLE001 - handed to the awaiting caller
                outcome = (False, err)
            try:
                loop.call_soon_threadsafe(settle, *outcome)
            except RuntimeError:  # the loop closed while the call ran; nobody is waiting
                logger.debug("LLM call finished after its event loop closed; result dropped")
        finally:
            with _abandoned_lock:
                finished.append(True)
                _abandoned_sends.discard(token)

    try:
        threading.Thread(target=work, name="praisonai-llm-send", daemon=True).start()
    except RuntimeError as err:  # "can't start new thread": nothing was sent
        future.remove_done_callback(on_done)
        raise _NoThread(str(err)) from err
    return await future


class _NoThread(RuntimeError):
    """No thread could be started for a threaded send; nothing was sent."""


def _parse(headers, body):
    """What the SDK returns for a 2xx body: a ChatCompletion (a view when one fits), or the text."""
    items = headers.items() if isinstance(headers, dict) else headers
    content_type, *params = next((v for k, v in items if k.lower() == "content-type"), "*").split(";")
    if content_type.strip().endswith("json"):
        return parse_completion(json.loads(body))  # invalid JSON raises, as in the SDK
    try:
        return parse_completion(json.loads(body))
    except ValueError:
        charset = next((p.split("=", 1)[1].strip().strip('"') for p in map(str.strip, params)
                        if p.lower().startswith("charset=")), "utf-8")
        try:
            return body.decode(charset, "replace")  # the SDK returns response.text
        except LookupError:
            return body.decode("utf-8", "replace")
