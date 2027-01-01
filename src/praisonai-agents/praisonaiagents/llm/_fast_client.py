"""Fast path for OpenAI chat completions and responses (``PRAISONAI_NATIVE=0`` turns it off).

Unless it is turned off, ``OpenAIClient.sync_client``/``async_client`` return a
:class:`FastOpenAIClient` over the registered :class:`LLMTransportProtocol`
(the built-in ``_fast_transport`` unless another one is registered).
Eligible ``chat.completions.create`` and ``responses.create`` calls
(streaming and non-streaming) go through the transport; every other call goes to a real openai client built on first use.
The flag and the registered transport are re-read on every call.
Eligibility is decided before any byte is sent, and a request the transport
started is never re-sent through the SDK. Errors, retry rules and printed
responses come from the installed openai SDK, imported only when needed.

Differences a caller can see from the SDK:

* Responses are ``FastView`` objects. Attribute access, ``str``/``repr``,
  ``model_dump``, ``==``, copy and pickle match the SDK's ``ChatCompletion`` or
  ``Response``, but ``isinstance(resp, ChatCompletion)`` is False. A view sent back through
  ``with_options()``, ``with_raw_response`` or another openai client must be dumped first
  (``item.model_dump()``): the SDK only serialises its own objects.
* Requests carry ``User-Agent: praisonaiagents`` and no ``X-Stainless-*`` headers.
"""

import asyncio
import functools
import inspect
import json
import logging
import math
import operator
import os
import threading
import time

from .._logging import get_logger
from ..utils.turn_limit import left_behind
from ._fast_views import FastView, parse_chunk, parse_completion, parse_response, parse_response_event, to_sdk
from .error_classifier import _is_billing_response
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
# The same for responses.create.
_RESPONSES_FIELDS = frozenset((
    "include", "input", "instructions", "max_output_tokens", "metadata", "model", "parallel_tool_calls",
    "previous_response_id", "reasoning", "store", "stream", "temperature", "text", "tool_choice", "tools",
    "top_p", "truncation", "user"))
# OPENAI_* variables this path honours (or the SDK ignores); any other one set means "use the SDK".
_OPENAI_ENV = frozenset(("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MAX_RETRIES",
                         "OPENAI_TIMEOUT", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_MODEL_NAME"))
_SDK_ONLY_ENV = frozenset(("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"))
_HTTPX_ERRORS = {"connect": "ConnectError", "connect_timeout": "ConnectTimeout", "read_timeout": "ReadTimeout",
                 "write_timeout": "WriteTimeout", "pool_timeout": "PoolTimeout", "read": "ReadError",
                 "write": "WriteError", "protocol": "RemoteProtocolError"}
_DEFAULT_BASE_URL = "https://api.openai.com/v1"  # as in the SDK, when no base URL is set
_SDK_DEFAULT_MAX_RETRIES = 2
_SDK_DEFAULT_TIMEOUT = (5.0, 600.0)  # openai's Timeout(600, connect=5), per phase


_transport_lock = threading.Lock()


def _renew_lock_after_fork():
    """The thread that held the lock at the fork does not exist in the child."""
    global _transport_lock
    _transport_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_lock_after_fork)


def register_llm_transport(transport):
    """Install the transport of the fast path (``None`` removes it)."""
    global _transport
    with _transport_lock:
        _transport = transport


def native_flag_on(value=None):
    """Whether the fast path is on: ``PRAISONAI_NATIVE`` (or ``value``) is unset, empty, 1, true, yes or on."""
    raw = os.environ.get("PRAISONAI_NATIVE", "") if value is None else value
    return raw.strip().lower() in ("", "1", "true", "yes", "on")


def get_llm_transport():
    """The registered transport, or ``None`` when ``PRAISONAI_NATIVE`` turns the fast path off."""
    global _transport
    if not native_flag_on():
        return None
    with _transport_lock:  # a registration made meanwhile is never overwritten by the default
        if _transport is _DEFAULT:
            _transport = _load_default_transport()
        return _transport


def _load_default_transport():
    """The built-in transport, or ``None`` when it cannot load (a warning if the user asked for it)."""
    try:
        import importlib.util
        if importlib.util.find_spec("aiohttp") is None:
            raise ImportError("aiohttp is not installed")
        from ._fast_transport import FastTransport
        return FastTransport()
    except Exception as e:  # noqa: BLE001 - any failure means "use the SDK"
        asked = os.environ.get("PRAISONAI_NATIVE", "").strip()
        logger.log(logging.WARNING if asked else logging.DEBUG,
                   "The fast LLM transport could not load (%s); using the openai SDK.", e)
        return None


class _Retry:
    __slots__ = ("delay",)

    def __init__(self, delay):
        self.delay = delay


class _Ineligible(Exception):
    """This call must go to the openai SDK; nothing has been sent."""


# The classes an SDK request passes through, by module. Every method they define or
# inherit is checked, so a new endpoint only needs its resource class added here.
_PATCH_POINTS = {
    "openai": ("OpenAI", "AsyncOpenAI"),
    "openai.resources.chat.completions": ("Completions", "AsyncCompletions"),
    "openai.resources.responses.responses": ("Responses", "AsyncResponses"),
    "openai._streaming": ("Stream", "AsyncStream"),
    "openai._base_client": ("SyncHttpxClientWrapper", "AsyncHttpxClientWrapper"),
    **dict.fromkeys(("httpx", "httpx2"), ("Client", "AsyncClient", "HTTPTransport", "AsyncHTTPTransport")),
    **dict.fromkeys(("httpcore", "httpcore2"), (
        "ConnectionPool", "AsyncConnectionPool", "HTTPConnection", "AsyncHTTPConnection",
        "HTTP11Connection", "AsyncHTTP11Connection", "HTTPProxy", "AsyncHTTPProxy")),
}
# Files of standard decorators the SDK and its http client use on their own methods.
_NEUTRAL_FILES = ("contextlib.py", "typing_extensions.py", "warnings.py")
# Where the types of ordinary class attributes come from; a SimpleNamespace or mock is not one.
_PLAIN_TYPES = frozenset(("builtins", "typing", "_abc", "openai", "httpx", "httpx2", "httpcore", "httpcore2"))
# Loaders outside the standard library that do not patch the SDK (beartype.claw replaces the
# loader of every package but only changes registered ones; PyInstaller loads frozen apps).
_PLAIN_LOADERS = frozenset(("beartype", "pyimod02_importers", "pyimod03_importers"))
_unpatched = ((), {})  # the classes last found unpatched, and what each and its bases held (see _unchanged)
_probed = ((), False)  # sys.meta_path when last asked, and whether it hooks the SDK's import


def _import_hooked():
    """Whether an import hook waits for the SDK to load, as ddtrace and New Relic set up to patch it then."""
    global _probed
    import sys
    sdk = ("openai", "httpx", "httpx2", "httpcore", "httpcore2")
    # wrapt and New Relic also hook submodules, which cannot be located without importing openai
    for registry, attr in (("wrapt.importer", "_post_import_hooks"), ("newrelic.api.import_hook", "_import_hooks")):
        pending = getattr(sys.modules.get(registry), attr, None) or ()
        if any(name.partition(".")[0] in sdk and name not in sys.modules for name in tuple(pending)):
            return True
    finders, hooked = _probed
    if not _same(sys.meta_path, finders):
        finders = tuple(sys.meta_path)
        hooked = any(_hooked_loader(name) for name in sdk if name not in sys.modules)
        _probed = (finders, hooked)
    return hooked


def _hooked_loader(name):
    """Whether module ``name`` would be loaded by a third-party loader; locates it without importing."""
    import sys
    from importlib.util import find_spec
    try:
        spec = find_spec(name)
    except Exception:  # noqa: BLE001 - a finder that blocks it: the SDK could not load it either
        return False
    package = type(spec.loader).__module__.partition(".")[0] if spec else "builtins"
    return package not in sys.stdlib_module_names and package not in _PLAIN_LOADERS


def _sdk_patched(resource="openai.resources.chat.completions"):
    """True when the SDK or its http client was replaced, wrapped or mocked (keep its route).

    Runs per request and imports nothing: a module that is not loaded can only
    have a patch waiting in an import hook. Classes already found unpatched only
    have their attributes and code compared with those seen then, so patches
    applied or removed later are noticed. ``resource`` is the SDK module whose
    ``create`` the call would use.
    """
    global _unpatched
    import sys
    # openai loads its resources lazily, so a hook can still wait for one once openai is loaded
    if resource not in sys.modules and _import_hooked():
        return True  # the SDK route loads it; from then on its classes are checked
    roots = []
    for module_name, class_names in _PATCH_POINTS.items():
        module = sys.modules.get(module_name)
        if module is not None:
            if getattr(getattr(module, "__spec__", None), "_initializing", False):
                return True  # another thread is importing it: a hook may not have patched it yet
            roots += [getattr(module, name, None) for name in class_names]
    if not roots:
        return False
    last_roots, known = _unpatched
    if _same(roots, last_roots) and all(_unchanged(cls, seen) for cls, seen in known.items()):
        return False
    checked = {}
    for root in roots:
        if root is None:
            continue
        if not issubclass(type(root), type):  # a mock or a factory in place of the class
            return True
        for cls in root.__mro__[:-1]:
            if cls in checked:
                continue
            seen = known.get(cls)
            if seen is None or not _unchanged(cls, seen):
                attributes, functions = tuple(cls.__dict__.values()), {}
                if _foreign_class(cls, attributes, functions):
                    _unpatched = ((), {**known, **checked})  # spare the rest a new look
                    return True
                seen = attributes, tuple(functions), tuple(functions.values()), cls.__mro__
            checked[cls] = seen
    _unpatched = (roots, checked)
    return False


def _same(values, seen):
    """Whether both hold the same objects; not ``==``, which a wrapt proxy answers for what it wraps."""
    return len(values) == len(seen) and all(map(operator.is_, values, seen))


_code = operator.attrgetter("__code__")


def _unchanged(cls, seen):
    """Whether ``cls`` has the bases and attributes seen, and their functions still run the code seen then."""
    attributes, functions, codes, mro = seen
    # assigning __bases__ builds a new __mro__
    return cls.__mro__ is mro and _same(cls.__dict__.values(), attributes) and all(map(operator.is_, map(_code, functions), codes))


def _foreign_class(cls, attributes, functions):
    """Whether ``cls`` or anything callable in it comes from outside the SDK and its http client.

    Adds each function it looks at to ``functions``, with its code.
    """
    import functools
    import sys
    package = cls.__module__.partition(".")[0]
    if package not in _PATCH_POINTS:
        return package not in sys.stdlib_module_names and package != "typing_extensions"
    homes = tuple(os.path.dirname(file) + os.sep for name in _PATCH_POINTS if "." not in name
                  for file in [getattr(sys.modules.get(name), "__file__", None)] if file)
    for value in attributes:
        kind = type(value)  # not isinstance: proxies and mocks report the class they stand for
        if kind in (staticmethod, classmethod):
            parts = (value.__func__,)
        elif kind is property:
            parts = (value.fget, value.fset, value.fdel)
        elif kind is functools.cached_property:
            parts = (value.func,)
        elif issubclass(kind, type):
            home = value.__module__.partition(".")[0]
            if home not in _PATCH_POINTS and home not in _PLAIN_TYPES:
                return True  # a class put in place of a method
            parts = ()
        elif callable(value) or kind.__module__.partition(".")[0] not in _PLAIN_TYPES:
            parts = (value,)
        else:
            parts = ()
        if any(part is not None and _foreign_function(part, homes, functions) for part in parts):
            return True
    return False


def _foreign_function(layer, homes, functions):
    """Whether any layer of a ``functools.wraps`` chain is not a plain function from ``homes``."""
    import sys
    import types
    for _ in range(32):  # outermost wrapper first
        if type(layer) is not types.FunctionType:
            return True
        code = functions[layer] = layer.__code__
        file = code.co_filename
        if code.co_name == "inner" and os.path.basename(file) == "contextlib.py":
            return True  # a context manager used as a decorator; the SDK has none
        if not file.startswith(homes) and os.path.basename(file) not in _NEUTRAL_FILES:
            # a frozen app has relative file names: ask which module the function runs in instead,
            # and that the code is that module's (assigning __code__ keeps the function's module)
            name = layer.__globals__.get("__name__") or ""
            own = name.replace(".", "/")
            if name.partition(".")[0] not in _PATCH_POINTS \
                    or not file.replace(os.sep, "/").endswith((f"{own}.py", f"{own}/__init__.py")) \
                    or getattr(sys.modules.get(name), "__dict__", None) is not layer.__globals__:
                return True
        layer = getattr(layer, "__wrapped__", None)
        if layer is None:
            return False
    return True


_env_reason_cache = (None, None, None)  # (frozenset(os.environ._data.keys()), reason_honouring, reason_sdk_only)


def _scan_env_reasons(names):
    reason_honouring = None
    reason_not_honouring = None
    for name in names:
        upper = name.upper()
        if upper.startswith("OPENAI_") and upper not in _OPENAI_ENV:
            if reason_honouring is None:
                reason_honouring = name
            if reason_not_honouring is None:
                reason_not_honouring = name
            break
        if upper in _SDK_ONLY_ENV and reason_not_honouring is None:
            reason_not_honouring = name
    return reason_honouring, reason_not_honouring


def _env_reason(transport):
    global _env_reason_cache
    honours_env = hasattr(transport, "env_reason")  # it reads proxy/CA variables itself
    raw = getattr(os.environ, "_data", None) if isinstance(os.environ, os._Environ) else None
    if raw is not None:
        raw_keys, reason_honouring, reason_not_honouring = _env_reason_cache
        if raw_keys is None or raw.keys() != raw_keys:
            snapshot = tuple(raw)
            raw_keys = frozenset(snapshot)
            reason_honouring, reason_not_honouring = _scan_env_reasons(
                map(os.environ.decodekey, snapshot)
            )
            _env_reason_cache = (raw_keys, reason_honouring, reason_not_honouring)
        reason = reason_honouring if honours_env else reason_not_honouring
    else:
        reason_honouring, reason_not_honouring = _scan_env_reasons(os.environ)
        reason = reason_honouring if honours_env else reason_not_honouring
    if reason is not None:
        return reason
    for name in ("openai", "httpx", "httpx2"):
        if logging.getLogger(name).isEnabledFor(logging.INFO):  # the SDK logs each request there
            return f"{name} logging"
    return None


def _wire(value):
    """``value`` as plain JSON (views become their JSON); raise ``_Ineligible`` otherwise.

    Copy-on-write: plain ``dict``/``list`` trees are validated in place and returned
    unchanged unless a nested ``FastView`` or ``tuple`` requires replacement.
    """
    t = type(value)
    if value is None or t is str or t is int or t is bool:
        return value
    if t is dict:
        out = None
        for k, v in value.items():
            if type(k) is not str and not isinstance(k, str):
                raise _Ineligible("dict")
            v2 = _wire(v)
            if out is not None:
                out[k] = v2
            elif v2 is not v:
                out = dict(value)
                out[k] = v2
        return value if out is None else out
    if t is list:
        out = None
        for i, v in enumerate(value):
            v2 = _wire(v)
            if out is not None:
                out[i] = v2
            elif v2 is not v:
                out = list(value)
                out[i] = v2
        return value if out is None else out
    if t is float:
        if math.isfinite(value):
            return value
        raise _Ineligible("float")
    if t is tuple:
        return [_wire(v) for v in value]
    if isinstance(value, FastView):
        value._flush()  # in-place list edits (e.g. tool_calls.clear()) must be sent
        return _wire(value._raw)
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
    elif isinstance(value, dict):
        if all(isinstance(k, str) for k in value):
            return {k: _wire(v) for k, v in value.items()}
    elif isinstance(value, (list, tuple)):
        return [_wire(v) for v in value]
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
        if _is_billing_response(response):  # same rule as the SDK clients' response hooks
            return False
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


class _Endpoint:
    """One ``create`` call this path can send."""

    __slots__ = ("path", "fields", "required", "parse", "parse_event", "sdk_resource", "sdk_module")

    def __init__(self, path, fields, required, parse, parse_event, sdk_resource, sdk_module):
        self.path = path
        self.fields = fields
        self.required = frozenset(required)
        self.parse = parse  # decoded JSON -> what the SDK's create returns
        self.parse_event = parse_event  # decoded SSE JSON -> what the SDK's stream yields
        self.sdk_resource = sdk_resource  # SDK client -> the resource holding ``create``
        self.sdk_module = sdk_module  # the module that defines that resource; a key of _PATCH_POINTS


_CHAT = _Endpoint("chat/completions", _CHAT_FIELDS, ("model", "messages"), parse_completion, parse_chunk,
                  lambda client: client.chat.completions, "openai.resources.chat.completions")
_RESPONSES = _Endpoint("responses", _RESPONSES_FIELDS, ("model", "input"), parse_response, parse_response_event,
                       lambda client: client.responses, "openai.resources.responses.responses")


class _Resource:
    """``client.chat.completions`` or ``client.responses``: ``create`` here, the rest on the SDK's."""

    def __init__(self, owner, endpoint):
        self._owner = owner
        self._endpoint = endpoint

    def create(self, **kwargs):
        return self._owner._create(kwargs, self._endpoint)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = getattr(self._endpoint.sdk_resource(self._owner._open_sdk()), name)
        if not inspect.ismethod(value):
            return value

        @functools.wraps(value)
        def call(*args, **kwargs):  # parse(), stream(), ...: the SDK cannot serialise a view
            return value(*to_sdk(args), **to_sdk(kwargs))
        return call


class _Chat:
    def __init__(self, owner):
        self._owner = owner
        self.completions = _Resource(owner, _CHAT)

    def __getattr__(self, name):
        return getattr(self._owner._open_sdk().chat, name)


# Options the SDK stores unchanged; base_url and timeout come back normalised, so they read from it.
_SCOPE_FIELDS = (
    ("organization", "OPENAI_ORG_ID", "OpenAI-Organization"),
    ("project", "OPENAI_PROJECT_ID", "OpenAI-Project"),
)
_LOCAL_TYPES = {
    "api_key": (str,), "max_retries": (int,),
    "organization": (str, type(None)), "project": (str, type(None)),
}


def _option(name):
    """A client option: read from the SDK client (exact types); assignment reaches both routes."""
    def get(self):
        with self._sdk_lock:
            client, value = self._sdk_client, self._options[name]
        if client is None and type(value) in _LOCAL_TYPES.get(name, ()):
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
    organization = _option("organization")
    project = _option("project")

    def __init__(self, api_key, base_url, max_retries, timeout, sdk_factory):
        self._sdk_factory = sdk_factory
        self._options = {"api_key": api_key, "base_url": base_url,
                         "max_retries": _SDK_DEFAULT_MAX_RETRIES if max_retries is None else max_retries,
                         "timeout": _DEFAULT if timeout is None else timeout}
        self._options.update((name, os.environ.get(env)) for name, env, _ in _SCOPE_FIELDS)
        self._assigned = {}  # options set after construction; applied to the SDK client too
        self._sdk_client = None
        self._closed = False
        self._sdk_lock = threading.Lock()
        self.chat = _Chat(self)
        self.responses = _Resource(self, _RESPONSES)

    def _sdk(self):
        with self._sdk_lock:
            if self._sdk_client is None:
                logger.debug("Fast LLM path: building the openai SDK client")
                client = self._sdk_factory()
                options = {name: self._options[name] for name, _, _ in _SCOPE_FIELDS}
                options.update(self._assigned)
                for name, value in options.items():
                    setattr(client, name, value)
                if self._closed and not isinstance(self, AsyncFastOpenAIClient):
                    client.close()  # used after close(): fail as a closed SDK client does
                self._sdk_client = client
            return self._sdk_client

    def _open_sdk(self):
        """The SDK client for anything this path does not do itself; after close() it must not send."""
        client = self._sdk_client
        if self._closed and isinstance(self, AsyncFastOpenAIClient) and (client is None or not client.is_closed()):
            # closed before any SDK client existed: one built since would be open (close() is async)
            raise RuntimeError("Cannot send a request, as the client has been closed.")
        return self._sdk()

    def __getattr__(self, name):
        if name.startswith("_") or (name == "aclose" and self._sdk_client is None):
            raise AttributeError(name)  # AsyncOpenAI has no aclose; don't build one to find out
        return getattr(self._open_sdk(), name)

    def without_retries(self):
        """A copy that sends each request once, for a caller that does its own waiting."""
        single = type(self)(None, None, 0, None, lambda: self._sdk().with_options(max_retries=0))
        single._options = {**self._options, "max_retries": 0}
        return single

    def is_closed(self):
        """True after :meth:`close`, as on the SDK client."""
        return self._closed or (self._sdk_client is not None and self._sdk_client.is_closed())

    def _prepare(self, kwargs, endpoint):
        """``(transport, request)`` to send, or raise ``_Ineligible`` (nothing sent yet)."""
        transport = get_llm_transport()  # re-read: the flag or the registration may have changed
        if transport is None or self._closed:
            raise _Ineligible("flag off or no transport" if transport is None else "client closed")
        if not endpoint.required <= kwargs.keys():
            raise _Ineligible("missing args")
        stream = kwargs.get("stream")
        if stream and not hasattr(transport, self._opens_stream):
            raise _Ineligible("stream")
        options = dict(self._options)
        body = dict(kwargs)
        timeout = _timeout_pair(body.pop("timeout") if "timeout" in body else options["timeout"])
        if not body.keys() <= endpoint.fields:
            raise _Ineligible("unknown kwarg")
        api_key, base, max_retries = options["api_key"], options["base_url"] or _DEFAULT_BASE_URL, \
            options["max_retries"]
        if not isinstance(api_key, str) or not isinstance(base, str) \
                or not base.startswith(("http://", "https://")) or "?" in base or "#" in base:
            raise _Ineligible("client options")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise _Ineligible("max_retries")  # the SDK rejects or reads it its own way
        url = _escape_url((base if base.endswith("/") else base + "/") + endpoint.path)
        reason = _env_reason(transport) or (_sdk_patched(endpoint.sdk_module) and "patched openai SDK") \
            or (hasattr(transport, "env_reason") and transport.env_reason(url))
        if reason:
            raise _Ineligible(reason)
        data = json.dumps(_wire(body), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                   "Accept": "application/json"}
        for name, _, header in _SCOPE_FIELDS:
            value = options[name]
            if value is not None:
                if not isinstance(value, str):
                    raise _Ineligible(f"{name} type")
                headers[header] = value
        return transport, (url, headers, data, timeout, max_retries)

    @staticmethod
    def _step(attempt, url, max_retries, outcome, endpoint):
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
            if not isinstance(body, (bytes, bytearray)):
                return body  # a stream, already wrapped
            result = _parse(headers, body, endpoint.parse)
            if isinstance(result, FastView) or hasattr(type(result), "model_fields"):  # not plain JSON or text
                result._request_id = _header(headers, "x-request-id")  # as the SDK does
            return result
        tools = _sdk_tools()
        hx = tools.hx
        response = hx.Response(status, headers=list(headers.items()) if isinstance(headers, dict) else list(headers),
                               content=body, request=hx.Request("POST", url))
        if remaining > 0 and tools.should_retry(response):
            return _Retry(tools.delay(remaining, max_retries, response.headers))
        raise tools.status_error(response) from None


def _sync_outcome(url, answer, parse_event=parse_chunk):
    """A streamed answer as ``_step`` takes it: the stream for a 2xx, else the whole error body."""
    status, headers, body = answer
    if 200 <= status < 300:
        from ._fast_stream import FastStream
        return status, headers, FastStream(url, status, headers, body, parse=parse_event)
    parts = []
    try:
        while True:
            part = body.read_chunk()
            if not part:
                return status, headers, b"".join(parts)
            parts.append(part)
    finally:
        body.close()


async def _async_outcome(url, answer, parse_event=parse_chunk):
    status, headers, body = answer
    if 200 <= status < 300:
        from ._fast_stream import AsyncFastStream
        return status, headers, AsyncFastStream(url, status, headers, body, parse=parse_event)
    parts = []
    try:
        while True:
            part = await body.read_chunk()
            if not part:
                return status, headers, b"".join(parts)
            parts.append(part)
    finally:
        body.close()


class FastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.OpenAI``; see the module docstring."""

    _opens_stream = "open_stream"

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

    def _create(self, kwargs, endpoint):
        try:
            transport, (url, headers, data, timeout, max_retries) = self._prepare(kwargs, endpoint)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            return endpoint.sdk_resource(self._sdk()).create(**to_sdk(kwargs))
        stream = kwargs.get("stream")
        for attempt in range(max_retries + 1):
            try:
                if stream:
                    outcome = _sync_outcome(url, transport.open_stream("POST", url, headers, data, timeout),
                                            endpoint.parse_event)
                else:
                    outcome = transport.send("POST", url, headers, data, timeout)
            except Exception as err:  # noqa: BLE001 - mapped to the SDK's error by _step
                outcome = err
            result = self._step(attempt, url, max_retries, outcome, endpoint)
            if not isinstance(result, _Retry):
                return result
            _sleep(result.delay)
            if self._closed:  # closed during the wait: no new attempt, as a closed SDK client
                raise RuntimeError("Cannot send a request, as the client has been closed.")


class AsyncFastOpenAIClient(_FastClientBase):
    """Stands in for ``openai.AsyncOpenAI``."""

    _opens_stream = "aopen_stream"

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

    async def _create(self, kwargs, endpoint):
        try:
            transport, (url, headers, data, timeout, max_retries) = self._prepare(kwargs, endpoint)
        except _Ineligible as why:
            logger.debug("Fast LLM path not used: %s", why)
            client = self._sdk()
            if self._closed and not client.is_closed():
                await client.close()  # used after close(): fail as a closed SDK client does
            return await endpoint.sdk_resource(client).create(**to_sdk(kwargs))
        stream = kwargs.get("stream")
        for attempt in range(max_retries + 1):
            try:
                if stream:
                    outcome = await _async_outcome(
                        url, await transport.aopen_stream("POST", url, headers, data, timeout),
                        endpoint.parse_event)
                else:
                    outcome = await transport.asend("POST", url, headers, data, timeout)
            except Exception as err:  # noqa: BLE001 - mapped to the SDK's error by _step
                outcome = err
            result = self._step(attempt, url, max_retries, outcome, endpoint)
            if not isinstance(result, _Retry):
                return result
            await asyncio.sleep(result.delay)
            if left_behind():
                raise InterruptedError("The turn that sent this request is over")
            if self._closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")


def _header(headers, name, default=None):
    items = headers.items() if isinstance(headers, dict) else headers
    return next((v for k, v in items if k.lower() == name), default)


def _parse(headers, body, parse=parse_completion):
    """What the SDK returns for a 2xx body: its object (a view when one fits), or the text."""
    content_type, *params = _header(headers, "content-type", "*").split(";")
    if content_type.strip().endswith("json"):
        return parse(json.loads(body))  # invalid JSON raises, as in the SDK
    try:
        return parse(json.loads(body))
    except ValueError:
        charset = next((p.split("=", 1)[1].strip().strip('"') for p in map(str.strip, params)
                        if p.lower().startswith("charset=")), "utf-8")
        try:
            return body.decode(charset, "replace")  # the SDK returns response.text
        except LookupError:
            return body.decode("utf-8", "replace")
