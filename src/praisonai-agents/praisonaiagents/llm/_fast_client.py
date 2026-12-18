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
"""

import asyncio
import json
import logging
import math
import os
import threading
import time

from .._logging import get_logger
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


def register_llm_transport(transport):
    """Install the transport used when ``PRAISONAI_NATIVE=1`` (``None`` removes it)."""
    global _transport
    _transport = transport


def get_llm_transport():
    """The registered transport when ``PRAISONAI_NATIVE`` is on, else ``None``."""
    global _transport
    if os.environ.get("PRAISONAI_NATIVE", "").strip().lower() not in ("1", "true", "yes", "on"):
        return None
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
        return _wire(value._raw)
    raise _Ineligible(type(value).__name__)


def _sdk_tools():
    """``(helper client, httpx module, FinalRequestOptions)`` from the installed SDK (error path only)."""
    import openai
    from openai import _base_client
    from openai._models import FinalRequestOptions
    global _SDK_TOOLS
    if _SDK_TOOLS is None:
        hx = getattr(_base_client, "httpx2", None) or _base_client.httpx
        _SDK_TOOLS = (openai.OpenAI(api_key="unused", base_url="http://localhost/v1"), hx, FinalRequestOptions)
    return _SDK_TOOLS


_SDK_TOOLS = None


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


def _option(name):
    """A client option: read from the SDK client (exact types); assignment reaches both routes."""
    def get(self):
        return getattr(self._sdk(), name)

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
        return getattr(self._sdk(), name)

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
        url = (base if base.endswith("/") else base + "/") + "chat/completions"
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
            helper, hx, options = _sdk_tools()
            import openai
            request = hx.Request("POST", url)
            if not isinstance(outcome, LLMTransportError):  # a transport bug: report it, never re-send
                raise openai.APIConnectionError(request=request) from outcome
            opts = options.construct(method="post", url="/chat/completions", max_retries=max_retries)
            if remaining > 0:
                return _Retry(helper._calculate_retry_timeout(remaining, opts, None))
            cause = getattr(hx, _HTTPX_ERRORS.get(outcome.kind, "ConnectError"))(str(outcome))
            cause.__cause__ = outcome.__cause__ or outcome
            err_cls = openai.APITimeoutError if outcome.kind.endswith("_timeout") else openai.APIConnectionError
            raise err_cls(request=request) from cause
        status, headers, body = outcome
        if 200 <= status < 300:
            return _parse(headers, body)
        helper, hx, options = _sdk_tools()
        response = hx.Response(status, headers=list(headers.items()) if isinstance(headers, dict) else list(headers),
                               content=body, request=hx.Request("POST", url))
        if remaining > 0 and helper._should_retry(response):
            opts = options.construct(method="post", url="/chat/completions", max_retries=max_retries)
            return _Retry(helper._calculate_retry_timeout(remaining, opts, response.headers))
        raise helper._make_status_error_from_response(response) from None


class FastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.OpenAI``; see the module docstring."""

    def close(self):
        """Close like the SDK client: later calls fail as they would on a closed SDK client.

        The shared transport stays open for other clients.
        """
        self._closed = True
        if self._sdk_client is not None:
            return self._sdk_client.close()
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
            time.sleep(result.delay)


class AsyncFastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.AsyncOpenAI``."""

    def close(self):
        """Async twin of :meth:`FastOpenAIClient.close`; returns a coroutine, as ``AsyncOpenAI.close()`` does."""
        self._closed = True
        if self._sdk_client is not None:
            return self._sdk_client.close()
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
        for attempt in range(max_retries + 1):
            try:
                outcome = await transport.asend("POST", url, headers, data, timeout)
            except Exception as err:  # noqa: BLE001 - mapped to the SDK's error by _step
                outcome = err
            result = self._step(attempt, url, max_retries, outcome)
            if not isinstance(result, _Retry):
                return result
            await asyncio.sleep(result.delay)


def _parse(headers, body):
    """What the SDK returns for a 2xx body: a ChatCompletion (a view when one fits), or the text."""
    items = headers.items() if isinstance(headers, dict) else headers
    content_type = next((v for k, v in items if k.lower() == "content-type"), "*").split(";")[0]
    if content_type.endswith("json"):
        return parse_completion(json.loads(body))  # invalid JSON raises, as in the SDK
    try:
        return parse_completion(json.loads(body))
    except ValueError:
        return body.decode("utf-8", "replace")
