"""Opt-in fast path for OpenAI chat completions (``PRAISONAI_NATIVE=1``).

With the flag set, ``OpenAIClient.sync_client``/``async_client`` return a
:class:`FastOpenAIClient` over the registered :class:`LLMTransportProtocol`
(the built-in ``_fast_transport`` unless another one is registered).
Eligible non-streaming ``chat.completions.create`` calls go through the
transport; every other call goes to a real openai client built on first use.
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
from ._fast_views import FastView, build_sdk_object, to_sdk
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


def _sdk_patched():
    """True when a test has replaced the SDK's client or create methods (keep its route)."""
    import sys
    openai, chat = sys.modules.get("openai"), sys.modules.get("openai.resources.chat.completions")
    found = [getattr(c, "__init__", None) for c in (getattr(openai, "OpenAI", None),
                                                     getattr(openai, "AsyncOpenAI", None)) if c]
    found += [getattr(c, "create", None) for c in (getattr(chat, "Completions", None),
                                                    getattr(chat, "AsyncCompletions", None)) if c]
    return any(not (getattr(f, "__module__", None) or "").startswith("openai") for f in found)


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


class FastOpenAIClient:
    """Stands in for ``openai.OpenAI``; see the module docstring."""

    def __init__(self, transport, api_key, base_url, max_retries, timeout, sdk_factory):
        self._transport, self._api_key, self._sdk_factory = transport, api_key, sdk_factory
        self._base_url = base_url
        self._max_retries = _SDK_DEFAULT_MAX_RETRIES if max_retries is None else max_retries
        self._timeout = _SDK_DEFAULT_TIMEOUT if timeout is None else (timeout, timeout)
        self._sdk_client = None
        self._sdk_lock = threading.Lock()
        self.chat = _Chat(self)

    def _sdk(self):
        with self._sdk_lock:
            if self._sdk_client is None:
                self._sdk_client = self._sdk_factory()
            return self._sdk_client

    def __getattr__(self, name):
        if name.startswith("_") or (name == "aclose" and self._sdk_client is None):
            raise AttributeError(name)  # AsyncOpenAI has no aclose; don't build one to find out
        return getattr(self._sdk(), name)

    def close(self):
        if self._sdk_client is not None:
            return self._sdk_client.close()
        return None

    def _prepare(self, kwargs):
        """The request to send, or raise ``_Ineligible`` (nothing sent yet)."""
        if kwargs.get("stream") or not {"model", "messages"} <= kwargs.keys():
            raise _Ineligible("stream or missing args")
        body = dict(kwargs)
        timeout = self._timeout
        if "timeout" in body:
            per_call = body.pop("timeout")
            if per_call is not None and (isinstance(per_call, bool) or not isinstance(per_call, (int, float))):
                raise _Ineligible("timeout type")
            timeout = (per_call, per_call)
        if not body.keys() <= _CHAT_FIELDS:
            raise _Ineligible("unknown kwarg")
        base = self._base_url or "https://api.openai.com/v1"
        if not isinstance(self._api_key, str) or not isinstance(base, str) \
                or not base.startswith(("http://", "https://")) or "?" in base or "#" in base:
            raise _Ineligible("client options")
        url = (base if base.endswith("/") else base + "/") + "chat/completions"
        reason = _env_reason(self._transport) or (_sdk_patched() and "patched openai SDK") \
            or (hasattr(self._transport, "env_reason") and self._transport.env_reason(url))
        if reason:
            raise _Ineligible(reason)
        data = json.dumps(_wire(body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json",
                   "Accept": "application/json"}
        for env, header in (("OPENAI_ORG_ID", "OpenAI-Organization"), ("OPENAI_PROJECT_ID", "OpenAI-Project")):
            if os.environ.get(env):
                headers[header] = os.environ[env]
        return url, headers, data, timeout

    def _step(self, attempt, url, outcome):
        """The result, or a ``_Retry`` with the SDK's wait; raises the SDK's error."""
        remaining = self._max_retries - attempt
        if not isinstance(outcome, tuple):
            helper, hx, options = _sdk_tools()
            opts = options.construct(method="post", url="/chat/completions", max_retries=self._max_retries)
            if remaining > 0:
                return _Retry(helper._calculate_retry_timeout(remaining, opts, None))
            import openai
            cause = getattr(hx, _HTTPX_ERRORS.get(outcome.kind, "ConnectError"))(str(outcome))
            cause.__cause__ = outcome.__cause__ or outcome
            request = hx.Request("POST", url)
            err_cls = openai.APITimeoutError if outcome.kind.endswith("_timeout") else openai.APIConnectionError
            raise err_cls(request=request) from cause
        status, headers, body = outcome
        if 200 <= status < 300:
            return _parse(body)
        helper, hx, options = _sdk_tools()
        response = hx.Response(status, headers=list(headers.items()) if isinstance(headers, dict) else list(headers),
                               content=body, request=hx.Request("POST", url))
        if remaining > 0 and helper._should_retry(response):
            opts = options.construct(method="post", url="/chat/completions", max_retries=self._max_retries)
            return _Retry(helper._calculate_retry_timeout(remaining, opts, response.headers))
        raise helper._make_status_error_from_response(response) from None

    def _create(self, kwargs):
        try:
            url, headers, data, timeout = self._prepare(kwargs)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            return self._sdk().chat.completions.create(**to_sdk(kwargs))
        for attempt in range(self._max_retries + 1):
            try:
                outcome = self._transport.send("POST", url, headers, data, timeout)
            except LLMTransportError as err:
                outcome = err
            result = self._step(attempt, url, outcome)
            if not isinstance(result, _Retry):
                return result
            time.sleep(result.delay)


class AsyncFastOpenAIClient(FastOpenAIClient):
    """Stands in for ``openai.AsyncOpenAI``."""

    def close(self):
        if self._sdk_client is not None:
            return self._sdk_client.close()
        return asyncio.sleep(0)  # AsyncOpenAI.close() is a coroutine too

    async def _create(self, kwargs):
        try:
            url, headers, data, timeout = self._prepare(kwargs)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            return await self._sdk().chat.completions.create(**to_sdk(kwargs))
        for attempt in range(self._max_retries + 1):
            try:
                outcome = await self._transport.asend("POST", url, headers, data, timeout)
            except LLMTransportError as err:
                outcome = err
            result = self._step(attempt, url, outcome)
            if not isinstance(result, _Retry):
                return result
            await asyncio.sleep(result.delay)


def _parse(body):
    """What the SDK returns for a 2xx body: a ChatCompletion (here a view), or the text."""
    try:
        data = json.loads(body)
    except ValueError:
        return body.decode("utf-8", "replace")
    return FastView(data) if isinstance(data, dict) else build_sdk_object(data)
