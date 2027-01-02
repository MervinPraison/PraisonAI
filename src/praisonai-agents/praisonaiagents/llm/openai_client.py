"""
OpenAI Client Module

This module provides a unified interface for OpenAI API interactions,
supporting both synchronous and asynchronous operations.
"""

import os
import sys as _sys
import base64
import mimetypes
import re
from praisonaiagents._logging import get_logger
from ._helpers import (
    _RequestLimitCancelled, _StreamToolCalls, _answer_open_calls, _captured_tool_turns,
    chat_tool_choice, inject_steering, release_tool_choice, responses_tool_choice, split_at_tool_limit, tool_limit_message,
    usage_detail, usage_value,
)
import time
import json
import asyncio
import threading
from typing import Any, Dict, List, Optional, Union, AsyncIterator, Iterator, Callable, Tuple, TYPE_CHECKING
from dataclasses import dataclass, fields, is_dataclass
from types import SimpleNamespace
import inspect
import weakref
from contextlib import suppress
from functools import partial, wraps
from urllib.parse import urlsplit
from pathlib import Path

import praisonaiagents.llm._cost as _cost
import praisonaiagents.main as _main
import praisonaiagents.telemetry.token_collector as _token_collector
from .._lazy import LazyModule as _LazyModule, create_lazy_getattr as _create_lazy_getattr
from ..agent.run_outcome import classify_finish_reason as _classify_finish_reason
from ..errors import BudgetExceededError, ToolExecutionError
from ..secrets import redact_outbound
from ..model_harness.guard import check_model_request
from ..tools.call_executor import _durable_iteration_kwargs
from ._continuation import OutputContinuation as _OutputContinuation, is_structured as _is_structured
from .error_classifier import _is_billing_response, is_hook_failure
from .model_providers import DEFAULT_MODEL

logger = get_logger(__name__)

_DEFAULT_EXECUTE_SYNC_CALLBACK = _main.execute_sync_callback
_JSON_PRIMITIVES = (str, int, float, bool, type(None))
_AWAITED_FN = None
_COPY_CTX_FN = None


def _has_sync_callback(display_type: str) -> bool:
    """Return True if a sync callback is registered for *display_type* (or patched)."""
    if _main.execute_sync_callback is not _DEFAULT_EXECUTE_SYNC_CALLBACK:
        return True
    return display_type in _main.sync_display_callbacks


def _is_ready_openai_schema(obj: Any, depth: int = 0) -> bool:
    """Return True if *obj* is pure JSON-serializable data needing no array schema fixes."""
    if depth > 32:
        return False
    t = type(obj)
    if t in _JSON_PRIMITIVES:
        return True
    if t is dict:
        if obj.get("type") == "array" and "items" not in obj:
            return False
        next_depth = depth + 1
        for k, v in obj.items():
            if type(k) is not str:
                return False
            if type(v) in _JSON_PRIMITIVES:
                continue
            if not _is_ready_openai_schema(v, next_depth):
                return False
        return True
    if t is list:
        next_depth = depth + 1
        for item in obj:
            if type(item) in _JSON_PRIMITIVES:
                continue
            if not _is_ready_openai_schema(item, next_depth):
                return False
        return True
    return False

# pydantic loads on first use: a plain text task never needs it, and it is a
# large share of that task's first answer.
if TYPE_CHECKING:
    import pydantic as _pydantic
    from pydantic import BaseModel, ConfigDict
else:  # Hidden from type checkers: a visible __getattr__ makes them accept any name.
    _pydantic = _LazyModule("pydantic")
    __getattr__ = _create_lazy_getattr({
        'BaseModel': ('pydantic', 'BaseModel'),
        'ConfigDict': ('pydantic', 'ConfigDict'),
    }, __name__, lock=False)


def _loaded_base_model():
    """``BaseModel`` for isinstance/issubclass, or ``()`` (matches nothing) while
    pydantic is not loaded: no value can be a model before then."""
    return getattr(_sys.modules.get("pydantic.main"), "BaseModel", ())


def _responses_error_should_fallback(error: Exception) -> bool:
    """Return False when Chat Completions cannot recover from a Responses error.

    Authentication failures (401/403, invalid API key) fail the same way on
    both OpenAI APIs. Falling back only doubles the error and hides the cause.
    An account without credit is refused on both as well. Compatibility and
    availability failures may still fall back, and so may a valid key whose
    permissions leave out this endpoint: they are set per endpoint, so Chat
    Completions can still be allowed.
    """
    from .error_classifier import _extract_status_code, _is_billing_error, _is_missing_scope_error

    if _is_billing_error(error):
        return False
    if _is_missing_scope_error(error):
        return True
    status_code = _extract_status_code(error)
    if status_code in (401, 403) or getattr(error, "code", None) == "invalid_api_key":
        return False
    if status_code not in (None, 400):
        return True

    # A 400 may carry an explicit provider credential error. Isolated digits
    # in a request ID or other diagnostic text do not describe an HTTP status.
    message = str(error)
    if status_code is None and re.match(
        r"(?:Error code:\s*|HTTP(?: status)?\s+)(?:401|403)\b", message, re.IGNORECASE
    ):
        return False
    return not re.search(
        r"\b(?:invalid_api_key|(?:invalid|incorrect) api key|authentication failed|unauthorized)\b",
        message,
        re.IGNORECASE,
    )


# Models that OpenAI serves on the Responses API alone: the "pro" and codex ones.
_RESPONSES_ONLY_MODEL = re.compile(r"(?:^|/)(?:o\d+-pro|gpt-[\d.]+-pro|[\w.-]*codex)(?![a-z])")

# Graceful "wrap-up" instruction injected when the step budget is nearly
# exhausted, so the model produces a coherent final answer instead of being
# hard-cut. Shared by both tool-execution loops for consistent behaviour.
_MAX_STEPS_WRAPUP_PROMPT = (
    "You are approaching the maximum number of tool-use steps for this task. "
    "Stop calling tools now and provide your best final answer, summarising the "
    "work completed so far and clearly noting anything left incomplete."
)


def _handle_native_deferred_result(
    tool_result: Any,
    messages: List[Dict],
    tool_call_id: Optional[str],
    function_name: str,
    history_sink: Optional[Union[List[Dict], Callable[[Dict, str], None]]] = None,
) -> Any:
    """Register a directly-returned ``DeferredToolResult`` on the native path.

    Parity with the LiteLLM loop (``llm.py:_register_deferred_if_any``): a tool
    may return a ``DeferredToolResult`` to signal "started; will resolve later".
    On the native OpenAI-SDK loop the value was previously stringified and the
    handle lost, so the eventual background result was never re-injected. Here
    we register the handle on the shared resolver so a later
    ``resolve_deferred(handle_id, value)`` delivers the result, and surface the
    ``note`` to the model now.

    The result takes the place of the note in the loop's ``messages``, so later
    requests of this turn carry it. The history sink also gets it, for the
    caller's transcript. Without a sink, ``messages`` gets a tool message when
    it holds no note for the call.

    Returns the value to record for this turn (the deferred ``note`` string when
    deferred, or the result if it is there already, otherwise the unchanged
    ``tool_result``). Never raises.
    """
    from ..tools.call_executor import DeferredToolResult
    if not isinstance(tool_result, DeferredToolResult):
        return tool_result
    # The result is found by its note, so a tool that gives None gets the default text.
    note = DeferredToolResult.note if tool_result.note is None else tool_result.note
    try:
        from ..tools.call_executor import get_deferred_resolver
        from ._helpers import _put_deferred_result
        resolver = get_deferred_resolver()
        early, registered, lock = [], False, threading.Lock()

        def _reinject(handle_id: str, value: Any, session_id: Optional[str]) -> None:
            message = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": tool_result.late_message(function_name, value),
            }
            if callable(history_sink):
                history_sink(message, note)
            elif history_sink is not None:
                history_sink.append(message)
            with lock:
                if not registered:
                    early.append(message["content"])
                    return
            if not _put_deferred_result(messages, message, note) and history_sink is None:
                messages.append(message)

        resolver.register_if_absent(tool_result.handle_id, _reinject)
        with lock:
            registered = True
        if early:
            return early[0]
    except Exception as e:  # noqa: BLE001 — registration must never break the turn
        logger.debug("Native deferred registration skipped (non-fatal): %s", e)
    return note

_BOTH_BASE_URLS_WARNED = False


def _env_base_url():
    """The OpenAI base URL from the environment, or None (X-02).

    ``OPENAI_BASE_URL`` (the openai SDK's name) first, then the legacy
    ``OPENAI_API_BASE``. When both are set and differ, warns once naming both.
    """
    global _BOTH_BASE_URLS_WARNED
    official, legacy = os.environ.get("OPENAI_BASE_URL"), os.environ.get("OPENAI_API_BASE")
    if official and legacy and official != legacy and not _BOTH_BASE_URLS_WARNED:
        _BOTH_BASE_URLS_WARNED = True
        logger.warning(
            "Both OPENAI_BASE_URL=%s and OPENAI_API_BASE=%s are set; using OPENAI_BASE_URL. "
            "Unset OPENAI_API_BASE (the legacy name) to silence this.", official, legacy)
    return official or legacy


def _is_openai_url(base_url: Any) -> bool:
    """True for OpenAI's own servers, also when no base URL is set."""
    host = urlsplit(str(base_url)).hostname or "" if base_url else "api.openai.com"
    return host == "api.openai.com" or host.endswith(".api.openai.com")



def _live_update(live, display_fn, text, start_time):
    """Rebuild the streaming panel at most every 100 ms (R-01).

    Each rebuild parses the whole answer so far as Markdown, so rebuilding on
    every chunk made a long answer quadratic (2,000 chunks: 2-5 s vs 0.13 s
    for the raw stream); the Live display redraws about ten times a second
    anyway. The panel is transient, and the final answer is printed after it.
    """
    now = time.perf_counter()
    last = getattr(live, "_praison_last_update", None)  # perf_counter's zero is undefined
    if last is None or now - last >= 0.1:
        live._praison_last_update = now
        live.update(display_fn(text, start_time))

# Lazy imports for optional dependencies
_openai_module = None
_rich_console = None
_rich_live = None

def _get_openai():
    """Lazy import openai module."""
    global _openai_module
    if _openai_module is None:
        try:
            import openai as _openai
            _openai_module = _openai
        except ImportError:
            raise ImportError(
                "openai is required for OpenAI client. "
                "Install with: pip install openai"
            )
    return _openai_module

def _get_openai_classes():
    """Get OpenAI and AsyncOpenAI classes lazily."""
    openai = _get_openai()
    return openai.OpenAI, openai.AsyncOpenAI


_SDK_CLASS_GETTERS = (_get_openai, _get_openai_classes)


def _native_flag():
    """True unless PRAISONAI_NATIVE turns the fast path off."""
    from ._fast_client import native_flag_on
    return native_flag_on()


def _fast_or_sdk(settings, build, is_async):
    """The fast client, or ``build()`` with PRAISONAI_NATIVE=0 or without a transport."""
    if not _native_flag():
        return build()
    from . import _fast_client
    transport = _fast_client.get_llm_transport()
    if transport is None or (_get_openai, _get_openai_classes) != _SDK_CLASS_GETTERS:
        return build()  # flag off, no transport, or a test replaced the SDK classes
    cls = _fast_client.AsyncFastOpenAIClient if is_async else _fast_client.FastOpenAIClient
    return cls(settings["api_key"], settings["base_url"], settings.get("max_retries"), settings.get("timeout"), build)


_live_clients = weakref.WeakSet()


def _renew_client_locks_after_fork():
    """The thread that held a lock at the fork does not exist in the child, so nothing would release it."""
    global _global_client_lock
    _global_client_lock = threading.Lock()
    for client in (OpenAIClient, *_live_clients):
        client._async_client_lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_renew_client_locks_after_fork)


def _clients_of(loop):
    """The async clients ``loop`` keeps: ``{OpenAIClient: (client, its settings, closer)}``.

    They are kept on the loop because a client's open sockets refer to their loop: a table
    here would keep the loop of every ended thread, and its sockets, for ever.
    """
    try:
        return loop._praisonai_async_clients
    except AttributeError:
        clients = weakref.WeakKeyDictionary()
        with suppress(AttributeError):  # a loop that takes no attributes: only the last client is kept
            loop._praisonai_async_clients = clients
        return clients


def _keep_on_running_loop(owner, loop, client, settings):
    """Keep ``client`` for ``owner`` on the running ``loop``, which closes it when it shuts down."""
    from ..utils.async_bridge import close_with_loop
    clients, owner_ref = _clients_of(loop), weakref.ref(owner)

    async def close():
        kept = owner_ref()
        if kept is not None:
            with kept._async_client_lock:  # not held while the client closes
                if clients.get(kept, (None,))[0] is client:
                    del clients[kept]
                if kept._async_client is client:
                    kept._async_client = kept._async_client_loop = None
                    kept._async_built = (None, None)
        with suppress(Exception):
            await client.close()

    clients[owner] = (client, settings, close_with_loop(close))
    owner.__dict__.setdefault("_async_loops", weakref.WeakSet()).add(loop)


from ..agent.tool_execution import (
    _content_part_to_data_uri,
    _coerce_parts,
    try_append_multimodal_tool_result as _try_append_multimodal_tool_result,
)

def _dump_media_result(value: Any, content: list) -> Any:
    """Dump a whole model or dataclass, with its binary images as data URIs."""
    if not isinstance(value, _loaded_base_model()):
        result = {field.name: getattr(value, field.name) for field in fields(value)
                  if hasattr(value, field.name)}
        return {**result, "content": [_json_media_part(p) for p in content]}
    if not any(_is_binary_image(p) for p in content):
        return value.model_dump(mode="json")
    model_type = type(value)
    if "content" not in model_type.model_fields and not model_type.__pydantic_decorators__.model_serializers:
        if value.model_extra and "content" in value.model_extra:
            value = value.model_copy(update={"content": [_json_media_part(p) for p in content]})
        return value.model_dump(mode="json")
    return _dump_media_model(value)


def _encode_media_result(value: Any) -> Any:
    """A top-level model or dataclass whose ``content`` list holds media."""
    from ..tools.result_encoding import encode_leaf, hides_fields, own_text
    content = value.content
    if not hides_fields(value):
        return _dump_media_result(value, content)
    text = own_text(value, top=True)
    if text is not None:
        shown = {"text": text}
    elif isinstance(value, _loaded_base_model()):
        shown = encode_leaf(value.model_copy(update={"content": []}))
    else:
        shown = encode_leaf(value)
    # ``content`` is the media channel: sent even when hidden from repr.
    data = _dump_media_result(value, content)
    if not isinstance(shown, dict) or not isinstance(data, dict):
        return shown
    key = _media_content_key(type(value), data)
    shown.pop("content", None)
    if key in data:
        shown[key] = [_json_media_part(p) for p in content] if hides_fields(content) else data[key]
    return shown


def _contains_image_parts(parts: Any) -> bool:
    return isinstance(parts, (list, tuple)) and any(
        isinstance(part, dict) and part.get("type") in ("image", "image_url")
        for part in parts
    )


def _media_content_key(model_type: type, serialized: dict) -> str:
    if issubclass(model_type, _loaded_base_model()) and model_type.model_config.get("serialize_by_alias"):
        field = model_type.model_fields.get("content")
        if field is not None and field.serialization_alias and field.serialization_alias in serialized:
            alias = field.serialization_alias
            # Custom serializers can return both keys. Keep the configured
            # alias unless only the canonical field carries the image.
            if (
                model_type.__pydantic_decorators__.model_serializers
                and _contains_image_parts(serialized.get("content"))
                and not _contains_image_parts(serialized[alias])
            ):
                return "content"
            return alias
    return "content"


def _dump_media_model(value: '_pydantic.BaseModel') -> Any:
    from pydantic_core import core_schema

    model_type = type(value)
    content_field = model_type.model_fields.get("content")
    media_keys = {"content"}
    if content_field is not None and model_type.model_config.get("serialize_by_alias"):
        alias = content_field.serialization_alias
        if alias:
            media_keys.add(alias)

    def encode_images(parts):
        if isinstance(parts, (list, tuple)):
            return [_json_media_part(part) for part in parts]
        return parts

    def encode_extra_content(candidate):
        if isinstance(candidate, _loaded_base_model()) and candidate.model_extra and "content" in candidate.model_extra:
            return candidate.model_copy(update={"content": encode_images(candidate.model_extra["content"])})
        return candidate

    # Adapt content before JSON encoding, including when a model serializer
    # supplies its own result instead of delegating to the field serializer.
    class MediaResult(model_type):
        @classmethod
        def __get_pydantic_core_schema__(cls, source, handler):
            schema = handler(source)
            model_serializer = schema.get("serialization", {})
            render_model = model_serializer.get("function")
            if render_model is not None:
                def serialize_model(*args):
                    if content_field is None and model_serializer["type"] == "function-wrap":
                        instance, delegate, *rest = args
                        # Adapt only the handler input so the custom serializer sees its original bytes.

                        def encode_handler_input(candidate, *tail):
                            return delegate(encode_extra_content(candidate), *tail)

                        args = (instance, encode_handler_input, *rest)
                    result = render_model(*args)
                    if isinstance(result, dict):
                        return {key: encode_images(part) if key in media_keys else part
                                for key, part in result.items()}
                    return result

                schema["serialization"] = {**model_serializer, "function": serialize_model}
            if content_field is None:
                return schema

            model = schema["schema"]
            while "schema" in model and model["type"] != "model-fields":
                model = model["schema"]
            field = model["fields"]["content"]["schema"]
            serializer = field.get("serialization", {})
            original = serializer.get("function")
            if original is not None:
                # Custom serializers see the raw bytes and choose the final order.
                def serialize(*args):
                    if serializer["type"] == "function-wrap":
                        # The delegate encodes bytes before the wrapper returns.
                        # Keep raw input available to the wrapper itself.
                        args = list(args)
                        index = -2 if serializer.get("info_arg") else -1
                        delegate = args[index]
                        args[index] = lambda parts, *rest: delegate(encode_images(parts), *rest)
                    return encode_images(original(*args))

                field["serialization"] = {**serializer, "function": serialize}
            else:
                field["serialization"] = core_schema.wrap_serializer_function_ser_schema(
                    lambda parts, render: render(encode_images(parts)), when_used="json"
                )
            return schema

    # Match model_dump() on Pydantic versions that predate serialize_by_alias.
    by_alias = None if "serialize_by_alias" in _pydantic.ConfigDict.__annotations__ else False
    return MediaResult.__pydantic_serializer__.to_python(value, mode="json", by_alias=by_alias)


def _is_binary_image(part):
    return (isinstance(part, dict) and part.get("type") == "image"
            and isinstance(part.get("data"), (bytes, bytearray)))


def _json_media_part(part):
    if not _is_binary_image(part):
        return part
    image = _content_part_to_data_uri(_coerce_parts([part])[0])
    return {**part, "data": image["image_url"]["url"] if image else None}


def _has_multimodal_tool_content(value: Any) -> bool:
    """Return True when a tool result carries structured multimodal parts."""
    if value is None:
        return False
    if getattr(value, "is_multimodal", False):
        return True
    content = getattr(value, "content", None)
    if isinstance(content, list) and content:
        return any(
            isinstance(p, dict) and p.get("type") in ("image", "image_url", "file", "resource")
            for p in content
        )
    return False


def _serialize_tool_result(value: Any) -> str:
    # Only the top-level result gets a separate media follow-up.
    if ((isinstance(value, _loaded_base_model()) or (is_dataclass(value) and not isinstance(value, type)))
            and isinstance(getattr(value, "content", None), list) and _has_multimodal_tool_content(value)):
        value = _encode_media_result(value)
    from ..tools.result_encoding import dump_tool_json
    # Raises when JSON cannot hold the value: the loops then keep the original
    # for its media parts and send the serializer's ``{"result": ...}`` text.
    return dump_tool_json(value)

def _with_media_metadata(value: Any, serialized: str) -> Any:
    """Keep sibling fields and non-media entries alongside recognized parts."""
    if not (is_dataclass(value) or isinstance(value, _loaded_base_model())):
        return value
    content = getattr(value, "content", None)
    if not isinstance(content, list) or not content:
        return value
    metadata = json.loads(serialized)
    if not isinstance(metadata, dict):
        return None
    key = _media_content_key(type(value), metadata)
    parts = metadata.pop(key, None)
    if not isinstance(parts, list):
        return None
    # The media formatter skips unrecognized entries once it finds an image and
    # renders file/resource entries as a name/MIME placeholder only.
    remaining = [part for part in parts
                 if not any(p["type"] in ("text", "image", "image_url") for p in _coerce_parts([part]))]
    if remaining:
        metadata[key] = remaining
    if not metadata:
        return SimpleNamespace(content=parts)
    return SimpleNamespace(content=[{"type": "text", "text": _serialize_tool_result(metadata)}, *parts])


def _get_rich_console():
    """Lazy import rich Console."""
    global _rich_console
    if _rich_console is None:
        from rich.console import Console
        _rich_console = Console
    return _rich_console

def _get_rich_live():
    """Lazy import rich Live."""
    global _rich_live
    if _rich_live is None:
        from rich.live import Live
        _rich_live = Live
    return _rich_live

# Import display_tool_call for callback support (lazy import to avoid circular imports)
_display_tool_call = None
def _get_display_tool_call():
    global _display_tool_call
    if _display_tool_call is None:
        from ..main import display_tool_call
        _display_tool_call = display_tool_call
    return _display_tool_call

# Sampling params reasoning models reject (same set as ``llm.py``).
_REASONING_UNSUPPORTED_PARAMS = (
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias",
    "logprobs", "top_logprobs",
)
_LUNA_NONE_EFFORT_ALLOWED_PARAMS = frozenset({"temperature", "top_p", "logprobs", "top_logprobs"})

def _drop_private_keys(params: Dict[str, Any]) -> Dict[str, Any]:
    """Send messages without the engine's own ``_`` keys (``_summarized``), which strict providers refuse.

    The caller's messages keep them: only ``params`` gets a new list, and only when there is such a key.
    """
    messages = params.get("messages") or ()
    if any(key.startswith("_") for m in messages if isinstance(m, dict) for key in m):
        params["messages"] = [{k: v for k, v in m.items() if not k.startswith("_")} if isinstance(m, dict) else m
                              for m in messages]
    return params


def _normalize_chat_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Make Chat Completions params acceptable to reasoning models (#5909).

    An unset ``temperature``/``max_tokens`` is omitted rather than sent as
    JSON ``null``, which reasoning models reject, and so are ``tools`` and
    ``tool_choice`` for a request without tools; an explicit ``max_tokens``
    becomes ``max_completion_tokens`` for them and unsupported sampling
    params are dropped (mirrors ``llm.py``, #6128).
    """
    _drop_private_keys(params)
    for key in ("temperature", "max_tokens"):
        if key in params and params[key] is None:
            del params[key]
    if not params.get("tools"):
        params.pop("tools", None)
        params.pop("tool_choice", None)
    elif params.get("tool_choice", "") is None:
        del params["tool_choice"]
    elif "tool_choice" in params:
        params["tool_choice"] = chat_tool_choice(params["tool_choice"])
    model = params.get("model") or ""
    has_reasoning_params = any(
        key in params for key in ("max_tokens",) + _REASONING_UNSUPPORTED_PARAMS
    )
    if has_reasoning_params or bool(params.get("tools")) or "reasoning_effort" in params:
        from .model_capabilities import (
            _normalize_gpt6_reasoning_effort,
            is_gpt6_luna_model,
            is_reasoning_model,
        )
        effort = params.get("reasoning_effort")
        if isinstance(effort, str):
            effort = _normalize_gpt6_reasoning_effort(effort, model)
            if effort is None:
                params.pop("reasoning_effort")
            else:
                params["reasoning_effort"] = effort
        if is_gpt6_luna_model(model):
            has_non_default_sampling = (
                ("temperature" in params and params["temperature"] != 1.0)
                or ("top_p" in params and params["top_p"] is not None and params["top_p"] != 1.0)
                or bool(params.get("logprobs"))
                or params.get("top_logprobs") is not None
            )
            if (bool(params.get("tools")) or has_non_default_sampling) and (
                effort is None or effort == "none"
            ):
                params["reasoning_effort"] = "none"
            if "max_tokens" in params:
                params.setdefault("max_completion_tokens", params.pop("max_tokens"))
            keep = _LUNA_NONE_EFFORT_ALLOWED_PARAMS if params.get("reasoning_effort") == "none" else ()
            for key in _REASONING_UNSUPPORTED_PARAMS:
                if key not in keep:
                    params.pop(key, None)
        elif has_reasoning_params and is_reasoning_model(model):
            if "max_tokens" in params:
                params.setdefault("max_completion_tokens", params.pop("max_tokens"))
            for key in _REASONING_UNSUPPORTED_PARAMS:
                params.pop(key, None)
    if "tool_choice" in params:
        from ..tools.schema import _settle_tool_choice
        _settle_tool_choice(params)
    return params

# Constants
LOCAL_SERVER_API_KEY_PLACEHOLDER = "not-needed"

# Data Classes for OpenAI Response Structure
@dataclass
class ChatCompletionMessage:
    content: str
    role: str = "assistant"
    refusal: Optional[str] = None
    audio: Optional[str] = None
    function_call: Optional[dict] = None
    tool_calls: Optional[List] = None
    reasoning_content: Optional[str] = None

@dataclass
class Choice:
    finish_reason: Optional[str]
    index: int
    message: ChatCompletionMessage
    logprobs: Optional[dict] = None

@dataclass
class CompletionTokensDetails:
    accepted_prediction_tokens: Optional[int] = None
    audio_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    rejected_prediction_tokens: Optional[int] = None

@dataclass
class PromptTokensDetails:
    audio_tokens: Optional[int] = None
    cached_tokens: int = 0

@dataclass
class CompletionUsage:
    completion_tokens: int = 0
    prompt_tokens: int = 0
    total_tokens: int = 0
    completion_tokens_details: Optional[CompletionTokensDetails] = None
    prompt_tokens_details: Optional[PromptTokensDetails] = None
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    cost: Optional[float] = None

@dataclass
class ChatCompletion:
    id: str
    choices: List[Choice]
    created: int
    model: str
    object: str = "chat.completion"
    system_fingerprint: Optional[str] = None
    service_tier: Optional[str] = None
    usage: Optional[CompletionUsage] = None

@dataclass
class ToolCall:
    """Tool call representation compatible with OpenAI format"""
    id: str
    type: str
    function: Dict[str, Any]

def parse_tool_arguments(raw: Any) -> Dict[str, Any]:
    """Decode a tool call's JSON arguments. JSON that is not an object raises, as broken JSON does.

    Empty or null arguments (a parameterless call) decode to ``{}``.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    arguments = json.loads(raw)
    if not isinstance(arguments, dict):
        raise TypeError(f"tool arguments must be a JSON object, got {type(arguments).__name__}")
    return arguments


def _extract_tool_call_name_and_args(tool_call):
    """Parse a tool call's function name and JSON arguments.

    Handles both the ToolCall dataclass and OpenAI-SDK objects. Returns a
    tuple of (name, args, tool_call_id, err); err is None on success and the
    caught exception otherwise. Callers keep their own failure handling.
    """
    tool_call_id = tool_call.id if hasattr(tool_call, 'id') else tool_call.get('id')
    function_name = None
    try:
        if isinstance(tool_call, ToolCall):
            function_name = tool_call.function["name"]
            raw_arguments = tool_call.function["arguments"]
        else:
            function_name = tool_call.function.name
            raw_arguments = tool_call.function.arguments
        return function_name, parse_tool_arguments(raw_arguments), tool_call_id, None
    except (json.JSONDecodeError, KeyError, AttributeError, TypeError) as e:
        return function_name, None, tool_call_id, e

def _delta_reasoning(chunk):
    """The reasoning text (``reasoning_content``) of a stream chunk, or None.

    Usage-only chunks have no choices, so this never indexes an empty list.
    """
    choices = getattr(chunk, "choices", None)
    if not choices:
        return None
    delta = getattr(choices[0], "delta", None)
    return getattr(delta, "reasoning_content", None) or None


class _StreamReader:
    """Collects the chunks of one streamed reply and turns each into stream events.

    It knows nothing about the display or async: the caller sends the events.
    ``reasoning_first`` is the event order of one chunk without a display;
    with one it is text, tool calls, reasoning, and ``text`` and ``reasoning``
    are collected for it. ``request_started`` switches the TTFT debug line on.
    """

    def __init__(self, emit: bool, *, reasoning_first: bool, request_started: Optional[float] = None):
        self.chunks: List[Any] = []
        self.text = self.reasoning = ""
        self.new_text = self.new_reasoning = None  # of the last chunk
        self.last_content_time: Optional[float] = None
        self._emit = emit
        self._reasoning_first = reasoning_first
        self._request_started = request_started
        if emit:
            from ..streaming.events import StreamEvent, StreamEventType
            self._event, self._type = StreamEvent, StreamEventType

    def add(self, chunk) -> List["StreamEvent"]:
        """Store one chunk and return its events, an empty list when ``emit`` is off."""
        self.chunks.append(chunk)
        choices = getattr(chunk, "choices", None)
        delta = getattr(choices[0], "delta", None) if choices else None
        content = self.new_text = getattr(delta, "content", None) or None
        reasoning = self.new_reasoning = _delta_reasoning(chunk)
        first = self.last_content_time is None
        if content:
            self.last_content_time = time.perf_counter()
            if first and self._request_started is not None:
                ttft_ms = (self.last_content_time - self._request_started) * 1000
                logger.debug(f"TTFT (Time To First Token): {ttft_ms:.0f}ms")
        if not self._reasoning_first:
            self.text += content or ""
            self.reasoning += reasoning or ""
        if not self._emit:
            return []

        events, thought = [], []
        if content:
            events.append(self._event(
                type=self._type.FIRST_TOKEN if first else self._type.DELTA_TEXT,
                timestamp=self.last_content_time, content=content))
        for tc in getattr(delta, "tool_calls", None) or []:
            events.append(self._event(
                type=self._type.DELTA_TOOL_CALL,
                timestamp=time.perf_counter(),
                tool_call={
                    "index": tc.index,
                    "id": getattr(tc, 'id', None),
                    "name": getattr(tc.function, 'name', None) if tc.function else None,
                    "arguments": getattr(tc.function, 'arguments', None) if tc.function else None
                }))
        if reasoning:
            thought.append(self._event(
                type=self._type.DELTA_TEXT, timestamp=time.perf_counter(),
                content=reasoning, is_reasoning=True))
        return thought + events if self._reasoning_first else events + thought

    def finish(self) -> List["StreamEvent"]:
        """LAST_TOKEN, if there was text, and STREAM_END with the chunk count."""
        if not self._emit:
            return []
        last = [self._event(type=self._type.LAST_TOKEN, timestamp=self.last_content_time)
                ] if self.last_content_time else []
        return last + [self._event(type=self._type.STREAM_END, timestamp=time.perf_counter(),
                                   metadata={"chunk_count": len(self.chunks)})]


def _show_chunk(live, display_fn, reader: _StreamReader, reasoning_steps: bool, start_time: float) -> None:
    """Update the live display with what the reader's last chunk added."""
    if reader.new_text:
        _live_update(live, display_fn, reader.text, start_time)
    if reasoning_steps and reader.new_reasoning:
        _live_update(live, display_fn, f"{reader.text}\n[Reasoning: {reader.reasoning}]", start_time)


def _tool_call_message(message, tool_calls):
    assistant = {"role": "assistant", "content": message.content, "tool_calls": tool_calls}
    # Some thinking-mode providers require the previous reasoning when
    # continuing the same turn with tool results.
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        assistant["reasoning_content"] = reasoning
    return assistant


# Same bound as ParallelToolCallExecutor's default worker count.
_NATIVE_PARALLEL_TOOL_WORKERS = 5


class _PaidReplies:
    """Reports each paid reply of a tool loop once, except the one the loop returns.

    The caller accounts for the reply it gets back (F-07), so a reply is held
    until the loop asks for another one or fails.
    """

    def __init__(self, report: Optional[Callable]):
        self.report, self._held = report, None

    def hold(self, reply: Any) -> None:
        self._held = reply

    def settle(self) -> None:
        reply, self._held = self._held, None
        if reply is not None and self.report is not None:
            self.report(reply)


def _settles_paid_replies(loop):
    """Pass ``usage_callback`` to a tool loop as ``_paid`` and settle it when the loop fails."""
    @wraps(loop)
    async def run(self, *args, usage_callback=None, **kwargs):
        paid = _PaidReplies(usage_callback)
        try:
            return await loop(self, *args, _paid=paid, **kwargs)
        except BaseException as error:  # a cancelled task too: the reply is paid for
            try:
                paid.settle()
            except Exception as usage_error:  # e.g. the budget is spent; the failure stays the outcome
                raise error from (error.__cause__ or usage_error)
            raise
    return run


def _native_batch_parallel_ok(parallel: bool, specs) -> bool:
    """Whether a batch of parsed ``(name, args, tool_call_id)`` may run concurrently.

    Opt-in via ``ExecutionConfig.parallel_tool_calls``; a single call, or any
    pair touching overlapping write paths, stays sequential (same guard as
    ``ParallelToolCallExecutor``).
    """
    if not parallel or len(specs) < 2:
        return False
    if any(not isinstance(args, dict) for _, args, _ in specs):
        return False
    from ..tools.call_executor import ToolCall as _BatchCall
    from ..tools.path_overlap import has_write_conflicts
    return not has_write_conflicts([
        _BatchCall(function_name=name, arguments=args, tool_call_id=tcid)
        for name, args, tcid in specs
    ])


def _completion_to_stream_chunk(response: Any) -> Any:
    """Wrap a non-streaming completion response as a single streaming chunk."""
    from types import SimpleNamespace
    g = lambda o, k, d=None: o.get(k, d) if isinstance(o, dict) else getattr(o, k, d)
    choices = [
        SimpleNamespace(
            index=g(ch, "index", i), finish_reason=g(ch, "finish_reason"),
            delta=SimpleNamespace(
                content=g(msg, "content"), refusal=g(msg, "refusal"), reasoning_content=g(msg, "reasoning_content"),
                tool_calls=[
                    SimpleNamespace(index=j, id=g(tc, "id"), type=g(tc, "type", "function"),
                                    function=SimpleNamespace(name=g(g(tc, "function"), "name", ""), arguments=g(g(tc, "function"), "arguments", "")))
                    for j, tc in enumerate(g(msg, "tool_calls") or [])
                ] or None,
            ),
        )
        for i, ch in enumerate(g(response, "choices") or []) if (msg := g(ch, "message")) is not None
    ]
    return SimpleNamespace(id=g(response, "id"), created=g(response, "created"), model=g(response, "model"),
                           system_fingerprint=g(response, "system_fingerprint"), choices=choices, usage=g(response, "usage"))


def _end_retries_with_turn(client: Any) -> None:
    """Let the async SDK ``client`` start no further attempt for a turn that is over.

    The fast client sees to that itself. The SDK has no public hook for it.
    """
    client = getattr(client, "_sdk", lambda: client)()
    prepare = getattr(client, "_prepare_options", None)
    if not hasattr(type(client), "_prepare_options") or getattr(prepare, "ends_with_turn", False):
        return  # a stand-in for the SDK, or done before

    async def prepare_in_turn(options):
        from ..utils.turn_limit import left_behind
        if left_behind():
            raise InterruptedError("The turn that sent this request is over")
        return await prepare(options)

    prepare_in_turn.ends_with_turn = True
    client._prepare_options = prepare_in_turn


def _create_once(client: Any, responses: bool, once: bool = True) -> Callable:
    """The ``create`` of ``client`` without the client's own quick retries, unless ``once`` is false.

    A client of another class, or one whose ``create`` was replaced (by a
    tracer), is used as it is: a copy would lose the replacement.
    """
    create = (client.responses if responses else client.chat.completions).create
    if not once or getattr(client, "max_retries", 0) == 0:
        return create
    if hasattr(type(client), "without_retries"):  # the fast client
        single = client.without_retries()
    elif type(client).__module__.partition(".")[0] == "openai":
        single = client.with_options(max_retries=0)
    else:
        return create
    once_create = (single.responses if responses else single.chat.completions).create
    same = type(once_create) is type(create) and getattr(once_create, "__func__", None) is getattr(create, "__func__", None)
    return once_create if same else create


async def _async_single_chunk(response: Any):
    yield _completion_to_stream_chunk(response)


def _is_token_cancelled(cancel_token: Any) -> bool:
    if cancel_token is None:
        return False
    is_set = getattr(cancel_token, "is_set", None)
    return bool(is_set()) if is_set is not None else False


def _record_stop_reason(client: Any, reason: str, on_stop_reason: Optional[Callable]) -> str:
    client._last_stop_reason = reason
    if on_stop_reason is not None:
        on_stop_reason(reason)
    return reason


def _raise_if_token_cancelled(client: Any, cancel_token: Any, on_stop_reason: Optional[Callable]) -> None:
    if _is_token_cancelled(cancel_token):
        _record_stop_reason(client, "cancelled", on_stop_reason)
        reason = getattr(cancel_token, "reason", None) or "cancelled"
        raise InterruptedError(f"OpenAI request cancelled: {reason}")


def _make_in_turn(client: Any, cancel_token: Any, model: str, agent_name: Optional[str], paid: Any, on_stop_reason: Optional[Callable]) -> Callable:
    def _raise_if_cancelled() -> None:
        _raise_if_token_cancelled(client, cancel_token, on_stop_reason)

    def _count_late_reply(reply):
        client._track_token_usage(reply, model, agent_name)
        if paid.report is not None:
            paid.report(reply)

    def _in_turn(create):
        # End the request, and each read of its stream, with the turn.
        from ..utils.turn_limit import aopen

        async def send(**params):
            late = None
            if getattr(cancel_token, "counts_cut_request", False) is True:
                late = _count_late_reply
                _end_retries_with_turn(client.async_client)
            return await aopen(_raise_if_cancelled, create(**params), params.get("stream"), late)
        return send

    return _in_turn


def _make_before_request(rate_limiter: Any, use_sync_rate_limiter: bool, client: Any, cancel_token: Any, on_stop_reason: Optional[Callable]) -> Callable:
    # Synchronous Agent calls run on per-thread event loops. Keep
    # shared limiters on their thread-safe synchronous acquisition.
    acquire_async = None if use_sync_rate_limiter else getattr(
        rate_limiter, "acquire_async", None
    )

    def _raise_if_cancelled() -> None:
        _raise_if_token_cancelled(client, cancel_token, on_stop_reason)

    def _stop_waiting() -> None:
        # For another thread: only the loop sets the stop reason.
        if _is_token_cancelled(cancel_token):
            raise InterruptedError("cancelled")

    async def _before_request() -> None:
        if not _is_token_cancelled(cancel_token):
            try:
                if cancel_token is None:
                    await (asyncio.to_thread(rate_limiter.acquire) if acquire_async is None
                           else acquire_async())
                else:
                    from ..utils.turn_limit import acall, call
                    # call(): a loop that closes waits for its pool, not for this limiter.
                    await acall(_raise_if_cancelled, acquire_async() if acquire_async else
                                asyncio.to_thread(call, _stop_waiting, rate_limiter.acquire))
            except asyncio.CancelledError as cancelled:
                raise _RequestLimitCancelled(*cancelled.args)
        _raise_if_cancelled()

    return _before_request


def _make_wrap_followup(client, followup_backoff, cancel_token, in_turn, before_request, continuation, messages):
    def _wrap_followup(create, responses=None):
        # Only retry opening the request. Never replay tools or a partial stream.
        # ``responses``: the error and parameters of a Responses request that failed
        # just before. A model that Chat Completions does not serve waits for that one.
        async def send(**params):
            attempt, request, stream, on_responses = 0, create, params.get("stream"), False
            while True:
                try:
                    req = continuation.prepare(params, messages)
                    result = await (in_turn(request) if in_turn is not None else request)(**req)
                    break
                except Exception as exc:
                    if continuation.retry_with_prompt(exc, params, messages):
                        if before_request is not None:
                            await before_request()
                        continue
                    if not followup_backoff:
                        raise
                    from .error_classifier import _refuses_to_stream
                    if _refuses_to_stream(exc, params):
                        raise  # do not wait after a 501: the caller asks again without streaming
                    error = exc
                    if responses and not on_responses:
                        from .error_classifier import ErrorCategory, classify_error, is_unverified_stream_error
                        if classify_error(exc) is ErrorCategory.INVALID_REQUEST and not is_unverified_stream_error(exc):
                            error = responses[0]
                    if not await followup_backoff(error, attempt, cancel_token):
                        raise error if attempt else exc
                    if error is not exc:
                        on_responses, params = True, {k: v for k, v in responses[1].items() if k != "stream"}
                    if before_request is not None:
                        await before_request()
                    # The SDK made its quick retries on the first try. Each later try is
                    # one request, so the two budgets add up instead of multiplying.
                    request = _create_once(client.async_client, on_responses)
                    attempt += 1
            if not on_responses:
                return result
            result = client._responses_to_chat_completion(result)
            return _async_single_chunk(result) if stream else result
        return send

    return _wrap_followup


def _extract_turn_messages(messages: List[Dict[str, Any]], initial_len: int, steering_notes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not steering_notes:
        return [
            message for message in messages[initial_len:]
            if message.get("tool_calls") or message.get("role") == "tool"
        ]
    return [
        message for message in messages[initial_len:]
        if message.get("tool_calls") or message.get("role") == "tool"
        or any(message is note for note in steering_notes)
    ]


def _attach_tool_turns(error: Exception, captured: Any, messages: List[Dict[str, Any]], initial_len: int, steering_notes: List[Dict[str, Any]]) -> Exception:
    """Hand the tool rounds of this turn to the agent with the error that ends it."""
    if captured is not None:
        _answer_open_calls(error, messages)
        error._praisonai_tool_turns = _extract_turn_messages(messages, initial_len, steering_notes)
    return error


async def _arun_tool_call(execute_tool_fn: Callable, name: str, args: Any, tcid: Optional[str], iteration: int):
    # Execute the tool (async) - pass tool_call_id for event correlation.
    # Capture failures and report them back to the model instead of
    # aborting the whole run (safe-by-default, matching the streaming
    # path chat_completion_with_tools_stream).
    _kw = _durable_iteration_kwargs(execute_tool_fn, iteration)
    _t0 = time.perf_counter()
    try:
        if asyncio.iscoroutinefunction(execute_tool_fn):
            _res = await execute_tool_fn(name, args, tool_call_id=tcid, **_kw)
        else:
            # Run sync function in executor (preserve ContextVars e.g. SessionContext).
            # Keep worker-thread isolation even on dedicated sync-turn event loops so
            # sync tools that call asyncio.run(), block on I/O, or mutate ContextVars
            # remain safe with cancellation, timeouts, and turn_lock.
            global _AWAITED_FN, _COPY_CTX_FN
            if _AWAITED_FN is None:
                from ..agent.turn_lock import awaited as _awaited
                from ..trace.context_events import copy_context_to_callable as _copy_ctx
                _AWAITED_FN = _awaited
                _COPY_CTX_FN = _copy_ctx
            _res = await asyncio.get_running_loop().run_in_executor(
                None,
                _COPY_CTX_FN(_AWAITED_FN(
                    lambda: execute_tool_fn(name, args, tool_call_id=tcid, **_kw)
                )),
            )
        return _res, time.perf_counter() - _t0, True
    except ToolExecutionError:
        raise
    except Exception as tool_error:
        logger.warning(f"Tool '{name}' failed: {tool_error}")
        return {"error": str(tool_error) or type(tool_error).__name__}, time.perf_counter() - _t0, False


async def _run_parallel_tool_calls(execute_tool_fn: Callable, specs: List[Any], iteration: int):
    _sem = asyncio.Semaphore(_NATIVE_PARALLEL_TOOL_WORKERS)

    async def _bounded(spec):
        # Hold ToolExecutionError so every sibling finishes and
        # its (deferred) result is registered before re-raising.
        async with _sem:
            try:
                return await _arun_tool_call(execute_tool_fn, *spec, iteration)
            except ToolExecutionError as exc:
                return exc

    from ..agent.turn_lock import awaited
    return iter(await asyncio.gather(*(awaited(_bounded(s), batch=True) for s in specs)))


def check_stream_end(chunks: List[Any], client: Any) -> None:
    """Raise ``LLMResponseError`` for a chat stream that was cut or sent no events.

    A finish_reason, or a last chunk with usage or without choices, ends a stream.
    OpenAI always sends one. Some compatible servers never do, so there a missing
    one only warns.
    """
    from .llm import LLMResponseError
    if not chunks:
        raise LLMResponseError("The model server sent no stream events; it may have sent an error or web page instead.")
    if getattr(chunks[-1], "usage", None) or not getattr(chunks[-1], "choices", None) or any(
            getattr(chunk.choices[0], "finish_reason", None) for chunk in chunks if getattr(chunk, "choices", None)):
        return
    if _is_openai_url(getattr(client, "base_url", "unknown")):
        raise LLMResponseError("The model stream was cut before it finished; the answer is incomplete.")
    logger.warning("The model stream ended without a finish_reason; the answer may be incomplete.")


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def response_failed(response: Any) -> bool:
    """True when a Responses API result holds no usable answer.

    Some gateways leave a finished result marked in_progress: its output decides.
    """
    status, items = _field(response, "status"), _field(response, "output") or []
    if status not in ("queued", "in_progress"):
        return status in ("failed", "cancelled")
    answers = [item for item in items if _field(item, "type") == "function_call"
               or (_field(item, "type") == "message" and _field(item, "content"))]
    return not answers or any(_field(item, "status") in ("in_progress", "incomplete") for item in answers)


def _unwrap_limited_stream(obj: Any) -> Any:
    """Unwrap ``LimitedStream`` wrappers to inspect or handle the underlying object."""
    while type(obj).__name__ == "LimitedStream" and hasattr(obj, "_stream"):
        obj = obj._stream
    return obj


def _is_responses_stream(obj: Any, *, is_async: bool = False) -> bool:
    """True when ``obj`` is an event stream from ``responses.create(stream=True)``.

    Distinguishes real streams (SDK ``Stream``/``AsyncStream``, ``FastStream``/
    ``AsyncFastStream``, generators, event lists) from plain non-streaming
    Response objects (dicts, Pydantic ``Response`` models which define
    ``__iter__``, ``ResponseView``, ``SimpleNamespace``, or ``MagicMock`` stubs),
    including when wrapped in ``LimitedStream``.
    """
    inner = _unwrap_limited_stream(obj)
    if inner is None or isinstance(inner, (dict, str, bytes, bytearray)):
        return False
    if hasattr(inner, "output") or hasattr(inner, "status"):
        return False
    return hasattr(inner, "__aiter__") if is_async else hasattr(inner, "__iter__")


class _ResponsesStreamAccumulator:
    """Shared SSE event accumulator for sync and async Responses API streaming."""

    def __init__(self) -> None:
        self.full_response_text: str = ""
        self.reasoning_content: str = ""
        self.refusal_text: str = ""
        self.pending_tool_calls: Dict[int, Dict[str, str]] = {}
        self.completed_tool_call_indices: set = set()
        self.completed_response: Any = None
        self.failed_response: Any = None
        self.first_token_emitted: bool = False
        self.last_content_time: Optional[float] = None
        self.ttft_logged: bool = False
        self.event_count: int = 0

    def apply_event(
        self,
        event: Any,
        *,
        request_start_perf: float,
        event_cls: Optional[Tuple[Any, Any]] = None,
    ) -> Tuple[List[Any], Optional[str]]:
        """Process one Responses SSE event; return ``(stream_events, live_kind)``."""
        evt_type = _field(event, "type") or ""
        self.event_count += 1
        emitted: List[Any] = []
        live_kind: Optional[str] = None

        if evt_type == "response.failed":
            self.failed_response = _field(event, "response") or {
                "status": "failed",
                "error": _field(event, "error"),
                "output": None,
            }
            return emitted, None

        if evt_type == "error":
            err = _field(event, "error") or event
            self.failed_response = {"status": "failed", "error": err, "output": None}
            return emitted, None

        if evt_type in ("response.completed", "response.incomplete"):
            self.completed_response = _field(event, "response")
            return emitted, None

        if evt_type == "response.output_text.delta":
            delta = _field(event, "delta") or ""
            if delta:
                self.full_response_text += delta
                now = time.perf_counter()
                self.last_content_time = now
                if not self.ttft_logged:
                    logger.debug(f"TTFT (Time To First Token): {(now - request_start_perf) * 1000:.0f}ms")
                    self.ttft_logged = True
                if event_cls is not None:
                    StreamEvent, StreamEventType = event_cls
                    if not self.first_token_emitted:
                        emitted.append(StreamEvent(
                            type=StreamEventType.FIRST_TOKEN,
                            timestamp=now,
                            content=delta,
                        ))
                        self.first_token_emitted = True
                    else:
                        emitted.append(StreamEvent(
                            type=StreamEventType.DELTA_TEXT,
                            timestamp=now,
                            content=delta,
                        ))
                else:
                    self.first_token_emitted = True
                live_kind = "text"
            return emitted, live_kind

        if evt_type == "response.reasoning_summary_text.delta":
            rc = _field(event, "delta") or ""
            if rc:
                self.reasoning_content += rc
                if event_cls is not None:
                    StreamEvent, StreamEventType = event_cls
                    emitted.append(StreamEvent(
                        type=StreamEventType.DELTA_TEXT,
                        timestamp=time.perf_counter(),
                        content=rc,
                        is_reasoning=True,
                    ))
                live_kind = "reasoning"
            return emitted, live_kind

        if evt_type == "response.refusal.delta":
            ref = _field(event, "delta") or ""
            if ref:
                self.refusal_text += ref
            return emitted, None

        if evt_type == "response.output_item.added":
            item = _field(event, "item")
            if _field(item, "type") == "function_call":
                idx = _field(event, "output_index")
                idx = 0 if idx is None else idx
                call_id = _field(item, "call_id") or _field(item, "id") or f"tool_{idx}"
                fn_name = _field(item, "name") or ""
                fn_args = _field(item, "arguments") or ""
                self.pending_tool_calls[idx] = {
                    "id": call_id,
                    "name": fn_name,
                    "arguments": fn_args,
                }
                if event_cls is not None:
                    StreamEvent, StreamEventType = event_cls
                    emitted.append(StreamEvent(
                        type=StreamEventType.DELTA_TOOL_CALL,
                        timestamp=time.perf_counter(),
                        tool_call={
                            "index": idx,
                            "id": call_id,
                            "name": fn_name or None,
                            "arguments": fn_args or None,
                        },
                    ))
            return emitted, None

        if evt_type == "response.function_call_arguments.delta":
            idx = _field(event, "output_index")
            idx = 0 if idx is None else idx
            delta_args = _field(event, "delta") or ""
            entry = self.pending_tool_calls.setdefault(
                idx,
                {"id": _field(event, "item_id") or f"tool_{idx}", "name": "", "arguments": ""},
            )
            entry["arguments"] += delta_args
            if event_cls is not None:
                StreamEvent, StreamEventType = event_cls
                emitted.append(StreamEvent(
                    type=StreamEventType.DELTA_TOOL_CALL,
                    timestamp=time.perf_counter(),
                    tool_call={
                        "index": idx,
                        "id": entry["id"],
                        "name": entry["name"] or None,
                        "arguments": delta_args,
                    },
                ))
            return emitted, None

        if evt_type == "response.output_item.done":
            item = _field(event, "item")
            if _field(item, "type") == "function_call":
                idx = _field(event, "output_index")
                idx = 0 if idx is None else idx
                call_id = _field(item, "call_id") or _field(item, "id") or f"tool_{idx}"
                fn_name = _field(item, "name") or ""
                fn_args = _field(item, "arguments") or ""
                entry = self.pending_tool_calls.get(idx)
                if entry is not None:
                    entry["id"] = call_id
                    entry["name"] = fn_name
                    if not entry["arguments"]:
                        entry["arguments"] = fn_args
                else:
                    self.pending_tool_calls[idx] = {
                        "id": call_id,
                        "name": fn_name,
                        "arguments": fn_args,
                    }
                self.completed_tool_call_indices.add(idx)
            return emitted, None

        return emitted, None

    def build_completion(self, client: "OpenAIClient", model: str) -> "ChatCompletion":
        """Build the final ``ChatCompletion`` from the accumulated stream state."""
        from .llm import LLMResponseError

        if self.failed_response is not None:
            return client._responses_to_chat_completion(self.failed_response)
        if self.completed_response is not None:
            final = client._responses_to_chat_completion(self.completed_response)
        else:
            if self.event_count == 0:
                raise LLMResponseError(
                    "The model server sent no stream events; it may have sent an error or web page instead."
                )
            incomplete_tool_calls = set(self.pending_tool_calls) - self.completed_tool_call_indices
            if _is_openai_url(getattr(client, "base_url", "unknown")) or incomplete_tool_calls:
                raise LLMResponseError("The model stream was cut before it finished; the answer is incomplete.")
            output_items: List[Dict[str, Any]] = []
            if self.full_response_text or self.refusal_text:
                content_blocks: List[Dict[str, Any]] = []
                if self.full_response_text:
                    content_blocks.append({"type": "output_text", "text": self.full_response_text})
                if self.refusal_text:
                    content_blocks.append({"type": "refusal", "refusal": self.refusal_text})
                output_items.append({"type": "message", "role": "assistant", "content": content_blocks})
            for idx in sorted(self.pending_tool_calls):
                tc = self.pending_tool_calls[idx]
                output_items.append({
                    "type": "function_call",
                    "call_id": tc["id"],
                    "name": tc["name"],
                    "arguments": tc["arguments"] or "{}",
                })
            if not output_items:
                raise LLMResponseError("The model stream was cut before it finished; the answer is incomplete.")
            logger.warning("The model stream ended without response.completed; the answer may be incomplete.")
            final = client._responses_to_chat_completion({
                "id": "resp_stream",
                "model": model,
                "status": "completed",
                "output": output_items,
            })

        if self.reasoning_content and final.choices and final.choices[0].message is not None:
            if not final.choices[0].message.reasoning_content:
                final.choices[0].message.reasoning_content = self.reasoning_content
        return final


def process_stream_chunks(chunks):
    """Process streaming chunks into combined response"""
    if not chunks:
        return None
    
    try:
        first_chunk = chunks[0]
        
        # Basic metadata
        id = getattr(first_chunk, "id", None) 
        created = getattr(first_chunk, "created", None)
        model = getattr(first_chunk, "model", None)
        system_fingerprint = getattr(first_chunk, "system_fingerprint", None)
        
        # Track usage
        completion_tokens = 0
        prompt_tokens = 0
        cached_tokens = 0
        reasoning_tokens = 0
        reported_cost = None
        
        content_list = []
        reasoning_list = []
        refusal_list = []
        stream_tool_calls = _StreamToolCalls()
        finish_reason = None

        # First pass: Get initial tool call data
        for chunk in chunks:
            # Capture token usage from the final usage-only chunk. With
            # stream_options={"include_usage": True} the provider sends a
            # trailing chunk carrying `usage` and an empty `choices` list, so
            # this must run before the `choices` guard below skips it.
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                completion_tokens = getattr(chunk_usage, "completion_tokens", 0) or completion_tokens
                prompt_tokens = getattr(chunk_usage, "prompt_tokens", 0) or prompt_tokens
                details = getattr(chunk_usage, "prompt_tokens_details", None)
                cached_tokens = getattr(details, "cached_tokens", 0) or cached_tokens
                completion_details = getattr(chunk_usage, "completion_tokens_details", None)
                reasoning_tokens = getattr(completion_details, "reasoning_tokens", 0) or reasoning_tokens
                chunk_cost = getattr(chunk_usage, "cost", None)
                if isinstance(chunk_cost, (int, float)):
                    reported_cost = chunk_cost

            if not hasattr(chunk, "choices") or not chunk.choices:
                continue
            
            choice0 = chunk.choices[0]
            if getattr(choice0, "finish_reason", None):
                finish_reason = choice0.finish_reason

            delta = getattr(choice0, "delta", None)
            if not delta:
                continue

            # Handle content, refusal and reasoning. A safety refusal arrives
            # on delta.refusal with content left null (including the synthetic
            # chunk from a non-streaming completion).
            if hasattr(delta, "content") and delta.content:
                content_list.append(delta.content)
            refusal_delta = getattr(delta, "refusal", None)
            if refusal_delta:
                refusal_list.append(refusal_delta)
            if hasattr(delta, "reasoning_content") and delta.reasoning_content:
                reasoning_list.append(delta.reasoning_content)
            
            for tool_call_delta in (getattr(delta, "tool_calls", None) or []):
                stream_tool_calls.add(tool_call_delta)

        tool_calls = stream_tool_calls.complete()

        combined_content = "".join(content_list) if content_list else ""
        combined_reasoning = "".join(reasoning_list) if reasoning_list else None
        combined_refusal = "".join(refusal_list) if refusal_list else None

        # Create ToolCall objects
        processed_tool_calls = []
        if tool_calls:
            try:
                for tc in tool_calls:
                    tool_call = ToolCall(
                        id=tc["id"],
                        type=tc["type"],
                        function={
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"]
                        }
                    )
                    processed_tool_calls.append(tool_call)
            except Exception as e:
                print(f"Error processing tool call: {e}")

        message = ChatCompletionMessage(
            content=combined_content,
            role="assistant",
            refusal=combined_refusal,
            reasoning_content=combined_reasoning,
            tool_calls=processed_tool_calls if processed_tool_calls else None
        )
        
        choice = Choice(
            finish_reason=finish_reason or ("tool_calls" if processed_tool_calls else None),
            index=0,
            message=message
        )

        usage = CompletionUsage(
            completion_tokens=completion_tokens,
            prompt_tokens=prompt_tokens,
            total_tokens=completion_tokens + prompt_tokens,
            completion_tokens_details=CompletionTokensDetails(reasoning_tokens=reasoning_tokens),
            prompt_tokens_details=PromptTokensDetails(cached_tokens=cached_tokens),
            cost=reported_cost,
        )
        
        return ChatCompletion(
            id=id,
            choices=[choice],
            created=created,
            model=model,
            system_fingerprint=system_fingerprint,
            usage=usage
        )
        
    except Exception as e:
        print(f"Error processing chunks: {e}")
        return None

def _env_timeout() -> Optional[float]:
    """Return the OPENAI_TIMEOUT env var as seconds, or None when unset/invalid."""
    value = os.environ.get("OPENAI_TIMEOUT")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _no_retry_without_credit(response):
    """Response hook: the SDK sends every 429 again, also one that says the account has no credit."""
    if response.status_code >= 400:  # a good answer may be a stream: do not read it here
        response.read()
        if _is_billing_response(response):
            response.headers["x-should-retry"] = "false"


async def _ano_retry_without_credit(response):
    """Async twin of :func:`_no_retry_without_credit`."""
    if response.status_code >= 400:
        await response.aread()
        if _is_billing_response(response):
            response.headers["x-should-retry"] = "false"


class OpenAIClient:
    """
    Unified OpenAI client wrapper for sync/async operations.
    
    This class encapsulates all OpenAI-specific logic, providing a clean
    interface for chat completions, streaming, and structured outputs.
    """

    # The last client made here and the settings it was built with. A client that was put in
    # from outside is another object: it is used as it is, whatever changes.
    _sync_built = _async_built = (None, None)
    _async_client_lock = threading.RLock()  # for an object built without ``__init__``, as some tests do

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, max_retries: Optional[int] = None):
        """
        Initialize the OpenAI client with proper API key handling.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            base_url: Custom base URL for API endpoints (defaults to OPENAI_BASE_URL, then the legacy OPENAI_API_BASE)
            max_retries: Number of automatic retries for transient errors (rate limits,
                network blips) performed by the underlying OpenAI SDK, which honours
                ``Retry-After`` and applies exponential backoff. Defaults to the
                ``OPENAI_MAX_RETRIES`` env var when set, otherwise the SDK default
                (transparent, no behaviour change).
        """
        # Use provided values or fall back to environment variables
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or _env_base_url()
        self._prefill_base_url = os.getenv("PRAISONAI_PREFILL_BASE_URL", "").strip().rstrip("/")

        # Resolve retry configuration: explicit arg wins, else OPENAI_MAX_RETRIES env var.
        if max_retries is None:
            _env_retries = os.environ.get("OPENAI_MAX_RETRIES")
            if _env_retries is not None:
                try:
                    max_retries = int(_env_retries)
                except (TypeError, ValueError):
                    max_retries = None
        self.max_retries = max_retries
        # Per-request timeout (seconds) from OPENAI_TIMEOUT; unset keeps the SDK default (600s).
        self.timeout = _env_timeout()
        
        # For local servers like LM Studio, allow minimal API key
        if self.base_url and not self.api_key:
            self.api_key = LOCAL_SERVER_API_KEY_PLACEHOLDER
        elif not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY environment variable is required for the default OpenAI service. "
                "If you are targeting a local server (e.g., LM Studio), ensure OPENAI_BASE_URL is set "
                f"(e.g., 'http://localhost:1234/v1') and you can use a placeholder API key by setting OPENAI_API_KEY='{LOCAL_SERVER_API_KEY_PLACEHOLDER}'"
            )
        
        # Initialize clients lazily
        self._sync_client = None
        self._async_client = None
        # Event loop the cached async client is bound to. A cached AsyncOpenAI
        # keeps an httpx transport tied to the loop that first used it; reusing
        # it from a different/closed loop raises "Event loop is closed", so each
        # loop keeps its own client (``_clients_of``) and this is the last used.
        self._async_client_loop = None
        # Guards both clients and the loop-change swap of the async one so concurrent
        # sync callers (each on its own ``asyncio.run`` loop) cannot observe a
        # half-swapped client or a transient ``None``. Reentrant: a finaliser may call close().
        self._async_client_lock = threading.RLock()
        _live_clients.add(self)
        
        # Set up logging
        self.logger = get_logger(__name__)
        
        # Initialize console lazily
        self._console = None
        
        # Cache for formatted tools and fixed schemas
        self._formatted_tools_cache = {}
        self._fixed_schema_cache = {}
        self._max_cache_size = 100

        # Token usage from the most recent completion (Issue #3933). Populated
        # regardless of any display/metrics flag so headless callers and CLI
        # envelopes can read real spend after a successful run.
        self.last_token_metrics = None
    
    @property
    def console(self):
        """Lazily initialize Rich Console only when needed."""
        if self._console is None:
            Console = _get_rich_console()
            self._console = Console()
        return self._console
    
    def __copy__(self):
        twin = object.__new__(type(self))
        twin.__dict__.update(self.__dict__)
        _live_clients.add(twin)  # it has the same lock, which must be renewed in it too
        return twin

    def _client_settings(self):
        """What an openai client is built with; a client built with other values is not used again."""
        settings = {k: getattr(self, k, None) for k in ("api_key", "base_url", "max_retries", "timeout")}
        return {k: v for k, v in settings.items() if v is not None or k in ("api_key", "base_url")}

    @property
    def sync_client(self):
        """Get the synchronous OpenAI client (lazy initialization).

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
                Every request this class makes goes through this property, so
                guarding it here covers the whole OpenAI-native path.
        """
        check_model_request(getattr(self, "model", None), "openai.chat.completions")
        settings = self._client_settings()
        with self._async_client_lock:
            client, (built, built_with) = self._sync_client, self._sync_built
            if client is None or (client is built and built_with != settings):
                def build():
                    OpenAI, _ = _get_openai_classes()
                    client = OpenAI(**settings)
                    # Not through http_client=: the SDK's own client closes its connections when freed.
                    hooks = getattr(getattr(client, "_client", None), "event_hooks", None)
                    if isinstance(hooks, dict):
                        hooks.setdefault("response", []).append(_no_retry_without_credit)
                    return client
                client = _fast_or_sdk(settings, build, is_async=False)
                self._sync_client, self._sync_built = client, (client, settings)
            elif client is not built:
                self._sync_built = (None, None)  # replaced from outside: do not keep the old one alive
            return client
    
    @property
    def async_client(self):
        """Get the asynchronous OpenAI client (lazy initialization).

        Raises:
            ModelRequestBlocked: If a test suite turned real model requests off
                via ``praisonaiagents.model_harness.allow_model_requests(False)``.
        """
        check_model_request(getattr(self, "model", None), "openai.chat.completions")
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        settings = self._client_settings()
        # Serialise the swap so concurrent sync callers (each on their
        # own ``asyncio.run`` loop) cannot observe a transient ``None`` or a
        # half-swapped client.
        with self._async_client_lock:
            client, bound = self._async_client, self._async_client_loop
            built, built_with = self._async_built
            current = built_with == settings
            # Only clients we built here are loop-bound; an externally injected
            # client (e.g. a stubbed transport in tests) is left untouched.
            if client is not None and (
                client is not built or (current and running_loop in (None, bound))
            ):
                if client is not built:
                    self._async_built = (None, None)
                return client
            if running_loop is None or client is None or bound is not None or not current:
                # This loop's own client, so we never call into a transport whose
                # loop is gone and threads that take turns do not rebuild it.
                kept = _clients_of(running_loop).get(self) if running_loop is not None else None
                client = kept[0] if kept and kept[1] == settings else None
            else:
                # Built with no running loop (e.g. sync-path construction): it
                # belongs to the first loop that actually uses it.
                _keep_on_running_loop(self, running_loop, client, settings)
            if client is None:
                # Use the plain default httpx client rather than openai's
                # internal wrapper: the wrapper's ``__del__`` schedules
                # ``aclose()`` on whichever loop is running at GC time. When a
                # stale client (bound to a closed ``asyncio.run`` loop) is
                # dropped, that is the *new* loop, so the orphan task
                # fails with "Event loop is closed" and is logged as
                # "Task exception was never retrieved".
                def build():
                    _, AsyncOpenAI = _get_openai_classes()
                    from openai import DefaultAsyncHttpxClient
                    return AsyncOpenAI(**settings, http_client=DefaultAsyncHttpxClient(
                        event_hooks={"response": [_ano_retry_without_credit]}))
                client = _fast_or_sdk(settings, build, is_async=True)
                if running_loop is not None:
                    _keep_on_running_loop(self, running_loop, client, settings)
            self._async_client, self._async_client_loop = client, running_loop
            self._async_built = client, settings
            # A local reference taken under the lock, so a concurrent close()
            # on another thread cannot turn the caller's result into None.
        return client
    
    def build_messages(
        self, 
        prompt: Union[str, List[Dict]], 
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict]] = None,
        output_json: Optional['_pydantic.BaseModel'] = None,
        output_pydantic: Optional['_pydantic.BaseModel'] = None
    ) -> Tuple[List[Dict], Union[str, List[Dict]]]:
        """
        Build messages list for OpenAI completion.
        
        Args:
            prompt: The user prompt (str or list)
            system_prompt: Optional system prompt
            chat_history: Optional list of previous messages
            output_json: Optional Pydantic model for JSON output
            output_pydantic: Optional Pydantic model for JSON output (alias)
            
        Returns:
            tuple: (messages list, original prompt)
        """
        messages = []
        
        # Handle system prompt
        if system_prompt:
            # Append JSON schema if needed
            if output_json:
                # Handle Pydantic model
                if hasattr(output_json, 'model_json_schema'):
                    system_prompt += f"\nReturn ONLY a JSON object that matches this Pydantic model: {json.dumps(output_json.model_json_schema())}"
                # Handle inline dict schema (Option A from YAML)
                elif isinstance(output_json, dict):
                    system_prompt += f"\nReturn ONLY a JSON object that matches this schema: {json.dumps(output_json)}"
            elif output_pydantic:
                # Handle Pydantic model
                if hasattr(output_pydantic, 'model_json_schema'):
                    system_prompt += f"\nReturn ONLY a JSON object that matches this Pydantic model: {json.dumps(output_pydantic.model_json_schema())}"
                # Handle inline dict schema
                elif isinstance(output_pydantic, dict):
                    system_prompt += f"\nReturn ONLY a JSON object that matches this schema: {json.dumps(output_pydantic)}"
            
            messages.append({"role": "system", "content": system_prompt})
        
        # Add chat history if provided
        if chat_history:
            messages.extend(chat_history)
        
        # Handle prompt modifications for JSON output
        original_prompt = prompt
        if output_json or output_pydantic:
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
    
    def _get_tools_cache_key(self, tools: List[Any]) -> str:
        """Generate a content-based cache key for tools."""
        from ..tools.schema import tools_cache_key
        return tools_cache_key(tools)
    
    def format_tools(self, tools: Optional[List[Any]]) -> Optional[List[Dict]]:
        """
        Format tools for OpenAI API.
        
        Supports:
        - Pre-formatted OpenAI tools (dicts with type='function')
        - Lists of pre-formatted tools
        - Callable functions
        - String function names
        - MCP tools
        - Gemini internal tools ({"googleSearch": {}}, {"urlContext": {}}, {"codeExecution": {}})
        
        Args:
            tools: List of tools in various formats
            
        Returns:
            List of formatted tools or None
        """
        if not tools:
            return None

        # Fast path: when tools is already a list of valid, array-normalized
        # OpenAI function dicts (the common case when Agent._format_tools_for_completion
        # hands pre-formatted schemas to OpenAIClient), return shallow copies directly
        # without json.dumps(sort_keys=True) + sha1 cache-key hashing.
        if isinstance(tools, list):
            all_ready = True
            for tool in tools:
                if (
                    type(tool) is not dict
                    or tool.get("type") != "function"
                    or type(fn := tool.get("function")) is not dict
                    or "name" not in fn
                    or not _is_ready_openai_schema(tool)
                ):
                    all_ready = False
                    break
            if all_ready:
                return [tool.copy() for tool in tools]
        
        from ..tools.schema import _has_dynamic_tool_schema

        cache_key = None if _has_dynamic_tool_schema(tools) else self._get_tools_cache_key(tools)
        if cache_key is not None and cache_key in self._formatted_tools_cache:
            # LRU: re-insert so the entry becomes most-recently-used.
            # A concurrent eviction of the same key just falls through to a miss.
            try:
                cached = self._formatted_tools_cache.pop(cache_key)
                self._formatted_tools_cache[cache_key] = cached
                return cached
            except KeyError:
                pass
            
        from ..tools.hosted import is_hosted_tool
        formatted_tools = []
        for tool in tools:
            # Provider-hosted tools (web search, code interpreter, file search,
            # hosted MCP) have no local callable: the provider runs them, so
            # they carry no 'function' block. Forward them untouched, allowlisted
            # by type so a genuinely malformed tool is still dropped.
            if isinstance(tool, dict) and is_hosted_tool(tool):
                logger.debug(f"Forwarding provider-hosted tool: {tool.get('type')}")
                formatted_tools.append(tool)
            # Check if the tool is already in OpenAI format
            elif isinstance(tool, dict) and 'type' in tool and tool['type'] == 'function':
                if 'function' in tool and isinstance(tool['function'], dict) and 'name' in tool['function']:
                    logger.debug(f"Using pre-formatted OpenAI tool: {tool['function']['name']}")
                    # Fix array schemas in the tool parameters
                    fixed_tool = tool.copy()
                    if 'parameters' in fixed_tool['function']:
                        fixed_tool['function']['parameters'] = self._fix_array_schemas(fixed_tool['function']['parameters'])
                    formatted_tools.append(fixed_tool)
                else:
                    logger.debug("Skipping malformed OpenAI tool: missing function or name")
            # Handle lists of tools
            elif isinstance(tool, list):
                for subtool in tool:
                    if isinstance(subtool, dict) and is_hosted_tool(subtool):
                        logger.debug(f"Forwarding provider-hosted tool from list: {subtool.get('type')}")
                        formatted_tools.append(subtool)
                    elif isinstance(subtool, dict) and 'type' in subtool and subtool['type'] == 'function':
                        if 'function' in subtool and isinstance(subtool['function'], dict) and 'name' in subtool['function']:
                            logger.debug(f"Using pre-formatted OpenAI tool from list: {subtool['function']['name']}")
                            # Fix array schemas in the tool parameters
                            fixed_tool = subtool.copy()
                            if 'parameters' in fixed_tool['function']:
                                fixed_tool['function']['parameters'] = self._fix_array_schemas(fixed_tool['function']['parameters'])
                            formatted_tools.append(fixed_tool)
                        else:
                            logger.debug("Skipping malformed OpenAI tool in list: missing function or name")
            elif callable(tool):
                tool_def = self._generate_tool_definition(tool)
                if tool_def:
                    formatted_tools.append(tool_def)
            elif isinstance(tool, str):
                tool_def = self._generate_tool_definition_from_name(tool)
                if tool_def:
                    formatted_tools.append(tool_def)
            # Handle Gemini internal tools (e.g., {"googleSearch": {}}, {"urlContext": {}}, {"codeExecution": {}})
            elif isinstance(tool, dict) and len(tool) == 1:
                tool_name = next(iter(tool.keys()))
                gemini_internal_tools = {'googleSearch', 'urlContext', 'codeExecution'}
                if tool_name in gemini_internal_tools:
                    logger.debug(f"Using Gemini internal tool: {tool_name}")
                    formatted_tools.append(tool)
                else:
                    logger.debug(f"Skipping unknown tool: {tool_name}")
            else:
                logger.debug(f"Skipping tool of unsupported type: {type(tool)}")
                
        # Validate JSON serialization before returning
        if formatted_tools:
            try:
                json.dumps(formatted_tools)  # Validate serialization
            except (TypeError, ValueError) as e:
                logger.error(f"Tools are not JSON serializable: {e}")
                return None
        
        # Cache the result
        result = formatted_tools if formatted_tools else None
        if cache_key is not None and result is not None:
            self._formatted_tools_cache[cache_key] = result
            while len(self._formatted_tools_cache) > self._max_cache_size:
                try:
                    del self._formatted_tools_cache[next(iter(self._formatted_tools_cache))]
                except (KeyError, StopIteration, RuntimeError):
                    break
                
        return result
    
    # ─── Responses API helpers ──────────────────────────────────────────────
    
    @staticmethod
    def _supports_responses_api(model: str) -> bool:
        """
        Returns True for OpenAI models that support the Responses API.
        Mirrors LLM._supports_responses_api but works as a static method
        on a plain model string.
        """
        if not model:
            return False
        model_lower = model.lower()

        # Exclude non-OpenAI providers
        _non_openai = (
            "ollama/", "ollama_chat/", "gemini/", "vertex_ai/",
            "anthropic/", "claude", "deepseek/",
        )
        for prefix in _non_openai:
            if model_lower.startswith(prefix):
                return False
        # Search models answer only on Chat Completions.
        if "-search-" in model_lower:
            return False

        _openai_prefixes = (
            "gpt-4o", "gpt-4-turbo", "gpt-4.1", "gpt-4.5",
            "gpt-5", "gpt-6",
            "o1", "o3", "o4",
            "chatgpt-4o",
            "azure/gpt-4o", "azure/gpt-4-turbo", "azure/gpt-4.1",
            "azure/gpt-5", "azure/gpt-6",
            "azure/o1", "azure/o3", "azure/o4",
        )
        for prefix in _openai_prefixes:
            if model_lower.startswith(prefix):
                return True

        # openai/ prefix
        if model_lower.startswith("openai/"):
            remainder = model_lower[len("openai/"):]
            for prefix in _openai_prefixes:
                if remainder.startswith(prefix):
                    return True

        return False

    def _use_responses_api(self, model: str) -> bool:
        """
        Returns True if Responses API should be used for this call.
        Only returns True when:
        1. The model supports Responses API (OpenAI model)
        2. The server is OpenAI's own, or the model answers on no other API
           (a custom server without /responses is then asked on Chat Completions)
        3. The openai SDK has the 'responses' attribute
        """
        if not _is_openai_url(self.base_url) and not _RESPONSES_ONLY_MODEL.search(str(model).lower()):
            return False
        if not self._supports_responses_api(model):
            return False
        try:
            responses = getattr(self.sync_client, "responses", None)
            return responses is not None and callable(
                getattr(responses, "create", None)
            )
        except Exception:
            return False

    def _build_responses_input(
        self,
        messages: List[Dict[str, Any]],
        model: str,
        temperature: float = 1.0,
        tools: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Transform Chat Completions-style messages and tools into
        Responses API parameters.

        Mapping:
          - system message  → ``instructions``
          - remaining msgs  → ``input`` (list of role/content items)
          - tools are flattened from Chat Completions nested format
        """
        params: Dict[str, Any] = {"model": model}

        # ── Extract system instructions ──────────────────────────────────
        instructions = None
        input_items: List[Dict[str, Any]] = []
        # Track call_ids emitted as function_call items so function_call_output
        # items without a matching call stay out of the payload — orphaned
        # outputs make the Responses API reject the request with a 400
        # "No tool call found for function call output with call_id ...".
        emitted_call_ids: set = set()
        for msg in messages:
            role = msg.get("role", "")
            if role in ("system", "developer"):
                content = self._normalise_instruction_content(msg.get("content", ""))
                if instructions is None:
                    instructions = content
                else:
                    instructions = instructions + "\n" + content
            else:
                # Handle Chat Completions → Responses API format transforms
                if role == "assistant" and msg.get("tool_calls"):
                    content = msg.get("content")
                    if isinstance(content, list):
                        converted = self._build_responses_content(content, role="assistant")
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
                        if tc_id:
                            emitted_call_ids.add(tc_id)
                        input_items.append({
                            "type": "function_call",
                            "call_id": tc_id,
                            "name": fn_name,
                            "arguments": fn_args if isinstance(fn_args, str) else json.dumps(fn_args),
                        })
                elif role == "tool":
                    call_id = msg.get("tool_call_id", "")
                    # Drop orphan outputs whose call_id has no matching
                    # function_call in this payload; the Responses API 400s on
                    # them and forces an unnecessary Chat Completions fallback.
                    if not call_id or call_id not in emitted_call_ids:
                        continue
                    input_items.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": msg.get("content", ""),
                    })
                else:
                    # Persisted history may carry local metadata/provider fields.
                    # Responses message items accept role/content, not that record.
                    item = {"role": role}
                    item["content"] = self._build_responses_content(
                        msg.get("content", ""), role=role
                    )
                    input_items.append(item)

        if instructions:
            params["instructions"] = instructions
        params["input"] = input_items

        # ── Transform tools to Responses API format ──────────────────────
        if tools:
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
                    responses_tools.append(tool)
            params["tools"] = responses_tools
            params["tool_choice"] = responses_tool_choice(kwargs.pop("tool_choice", None)) or "auto"
            from ..tools.schema import _settle_tool_choice
            _settle_tool_choice(params)

        # ── Scalar params ────────────────────────────────────────────────
        store = kwargs.get("store")
        if store is not None:
            params["store"] = store

        if temperature is not None:
            params["temperature"] = temperature

        top_p = kwargs.get("top_p")
        if top_p is not None:
            params["top_p"] = top_p

        max_output_tokens = kwargs.get("max_output_tokens")
        if max_output_tokens is None:
            max_output_tokens = kwargs.get("max_completion_tokens")
        if max_output_tokens is None:
            max_output_tokens = kwargs.get("max_tokens")
        if max_output_tokens is not None:
            params["max_output_tokens"] = max_output_tokens

        # Chat Completions takes ``reasoning_effort``; the Responses API takes
        # the same level as ``reasoning: {"effort": ...}``.
        reasoning_effort = kwargs.get("reasoning_effort")
        if isinstance(reasoning_effort, str):
            from .model_capabilities import _normalize_gpt6_reasoning_effort

            reasoning_effort = _normalize_gpt6_reasoning_effort(reasoning_effort, model)
        if reasoning_effort:
            params["reasoning"] = {"effort": reasoning_effort}

        # Reasoning models reject sampling params (#6128), but for Luna with its reasoning off.
        from .model_capabilities import is_reasoning_model, luna_responses_sampling
        if is_reasoning_model(model):
            keep_sampling = luna_responses_sampling(params)
            for param in ("temperature", "top_p"):
                if param not in keep_sampling:
                    params.pop(param, None)

        # Chat Completions takes ``response_format``; the Responses API takes it
        # as ``text: {"format": ...}`` with the json_schema fields one level up.
        # Dropping it left output_pydantic with no schema: the prompt omits the
        # schema text when native structured output is in use (N-7).
        text_format = self._responses_text_format(kwargs.get("response_format"))
        if text_format:
            params["text"] = {"format": text_format}

        return params

    @staticmethod
    def _responses_text_format(response_format: Any) -> Optional[Dict[str, Any]]:
        """Map a Chat Completions ``response_format`` to a Responses ``text.format``."""
        if not isinstance(response_format, dict):
            return None
        kind = response_format.get("type")
        if kind == "json_schema":
            spec = response_format.get("json_schema") or {}
            fmt = {"type": "json_schema", "name": spec.get("name") or "response",
                   "schema": spec.get("schema") or {}}
            if "strict" in spec:
                fmt["strict"] = spec["strict"]
            if spec.get("description"):
                fmt["description"] = spec["description"]
            return fmt
        if kind in ("json_object", "text"):
            return {"type": kind}
        return None

    @staticmethod
    def _normalise_responses_image_url(image_url: Any) -> str:
        """Return an API-fetchable URL, encoding local image files as data URLs."""
        if isinstance(image_url, dict):
            image_url = image_url.get("url", "")
        if not isinstance(image_url, str) or not image_url:
            raise ValueError("Image content must include a non-empty URL or local path")
        if image_url.startswith(("http://", "https://", "data:")):
            return image_url

        image_path = Path(image_url).expanduser()
        if not image_path.is_file():
            raise FileNotFoundError(
                f"Local image file does not exist: {image_path}"
            )
        mime_type = mimetypes.guess_type(image_path.name)[0]
        if not mime_type or not mime_type.startswith("image/"):
            raise ValueError(f"Unsupported local image type: {image_path}")
        encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
        return f"data:{mime_type};base64,{encoded}"

    @staticmethod
    def _normalise_instruction_content(content: Any) -> str:
        """Normalise system/developer content into a plain instruction string.

        Accepts a plain string or a Chat Completions-style list of text parts
        (``[{"type": "text", "text": "..."}]`` or ``input_text``) and returns
        the concatenated text. Non-text parts are rejected explicitly rather
        than silently discarded. The caller-owned content is never mutated.
        """
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts: List[str] = []
            for part in content:
                if (
                    isinstance(part, dict)
                    and part.get("type") in ("text", "input_text")
                    and isinstance(part.get("text"), str)
                ):
                    texts.append(part["text"])
                else:
                    raise ValueError(
                        "Unsupported system/developer instruction: "
                        "System/developer instructions must contain text parts; "
                        f"unsupported content part: {part!r}. Only plain strings "
                        "or text parts ({'type': 'text', 'text': ...}) are supported."
                    )
            return "\n".join(texts)
        raise ValueError(
            "Unsupported system/developer instruction: "
            "System/developer instructions must be text or a list of text parts; "
            f"unsupported content: {content!r}"
        )

    @classmethod
    def _build_responses_content(cls, content: Any, role: str = "user") -> Any:
        """Translate Chat Completions content parts to Responses API parts.

        Text in an assistant message is ``output_text``; the Responses API
        rejects ``input_text`` there.
        """
        if not isinstance(content, list):
            return content

        text_type = "output_text" if role == "assistant" else "input_text"

        responses_content: List[Any] = []
        for part in content:
            if not isinstance(part, dict):
                responses_content.append(part)
                continue
            part_type = part.get("type")
            if part_type == "text":
                responses_content.append({
                    "type": text_type,
                    "text": part.get("text", ""),
                })
            elif part_type == "image_url":
                image_item = {
                    "type": "input_image",
                    "image_url": cls._normalise_responses_image_url(
                        part.get("image_url")
                    ),
                }
                image_value = part.get("image_url")
                if isinstance(image_value, dict) and image_value.get("detail"):
                    image_item["detail"] = image_value["detail"]
                responses_content.append(image_item)
            elif part_type == "input_image":
                item = dict(part)
                item["image_url"] = cls._normalise_responses_image_url(
                    part.get("image_url")
                )
                responses_content.append(item)
            elif part_type == "file":
                # Chat Completions ``{"type": "file", "file": {...}}`` (used for
                # PDF attachments) becomes a Responses API ``input_file`` part.
                # Passing it through untranslated would be rejected by the API.
                file_spec = part.get("file")
                if not isinstance(file_spec, dict):
                    responses_content.append(part)
                    continue
                file_item: Dict[str, Any] = {"type": "input_file"}
                for src, dst in (
                    ("filename", "filename"),
                    ("file_data", "file_data"),
                    ("file_id", "file_id"),
                    ("file_url", "file_url"),
                ):
                    if file_spec.get(src):
                        file_item[dst] = file_spec[src]
                responses_content.append(file_item)
            else:
                responses_content.append(part)
        return responses_content

    @staticmethod
    def _responses_incomplete_finish_reason(response) -> Optional[str]:
        """Map known incomplete reasons to existing Chat Completions outcomes."""
        status = response.get("status") if isinstance(response, dict) else getattr(response, "status", None)
        if status != "incomplete":
            return None
        details = response.get("incomplete_details") if isinstance(response, dict) else getattr(response, "incomplete_details", None)
        reason = details.get("reason") if isinstance(details, dict) else getattr(details, "reason", None)
        return {"max_output_tokens": "length", "content_filter": "content_filter"}.get(reason)

    @staticmethod
    def _extract_responses_refusal(response) -> Optional[str]:
        """Preserve refusal explanations separately from ordinary output text."""
        output = response.get("output", []) if isinstance(response, dict) else getattr(response, "output", [])
        refusals = []
        for item in output or []:
            item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
            if item_type != "message":
                continue
            content = item.get("content", []) if isinstance(item, dict) else getattr(item, "content", [])
            for block in content or []:
                block_type = block.get("type") if isinstance(block, dict) else getattr(block, "type", None)
                if block_type == "refusal":
                    refusal = block.get("refusal") if isinstance(block, dict) else getattr(block, "refusal", None)
                    if isinstance(refusal, str) and refusal:
                        refusals.append(refusal)
        return "".join(refusals) or None

    def _responses_to_chat_completion(self, response) -> ChatCompletion:
        """
        Wrap a Responses API response into a ChatCompletion dataclass
        so that all downstream code (tool loop, display, callbacks)
        works without modification.
        """
        output_items = _field(response, "output")
        # No output at all: an error body, HTML or other non-response sent with status 200.
        if response_failed(response) or output_items is None:
            from .llm import LLMResponseError
            error = _field(response, "error")
            code = _field(error, "code")
            message = _field(error, "message") or f"Provider returned a {_field(response, 'status') or 'malformed'} response."
            label = f"Responses API failed ({code})" if code else "Responses API failed"
            raise LLMResponseError(f"{label}: {message}")
        response_text = ""
        tool_calls_list: List[ToolCall] = []

        for item in output_items:
            item_type = getattr(item, "type", "") if not isinstance(item, dict) else item.get("type", "")

            if item_type == "message":
                content_list = getattr(item, "content", []) if not isinstance(item, dict) else item.get("content", [])
                for content_block in content_list:
                    if isinstance(content_block, dict):
                        block_type = content_block.get("type", "")
                        block_text = content_block.get("text", "") or ""
                    else:
                        block_type = getattr(content_block, "type", "")
                        block_text = getattr(content_block, "text", "") or ""
                    if block_type == "output_text":
                        response_text += block_text

            elif item_type == "function_call":
                if isinstance(item, dict):
                    call_id = item.get("call_id", item.get("id", f"tool_{len(tool_calls_list)}"))
                    fn_name = item.get("name", "")
                    fn_args = item.get("arguments", "{}")
                else:
                    call_id = getattr(item, "call_id", None) or getattr(item, "id", f"tool_{len(tool_calls_list)}")
                    fn_name = getattr(item, "name", "")
                    fn_args = getattr(item, "arguments", "{}")
                tool_calls_list.append(ToolCall(
                    id=call_id,
                    type="function",
                    function={
                        "name": fn_name,
                        "arguments": fn_args if isinstance(fn_args, str) else json.dumps(fn_args),
                    }
                ))

        # Build usage
        raw_usage = response.get('usage') if isinstance(response, dict) else getattr(response, 'usage', None)
        usage = None
        if raw_usage:
            def usage_value(name, source=raw_usage):
                return source.get(name, 0) if isinstance(source, dict) else getattr(source, name, 0)

            # Responses API reports cached and reasoning tokens under
            # input_tokens_details / output_tokens_details; carry them over to
            # the Chat Completions fields so token tracking does not drop them.
            input_details = usage_value('input_tokens_details')
            output_details = usage_value('output_tokens_details')
            usage = CompletionUsage(
                prompt_tokens=usage_value('input_tokens'),
                completion_tokens=usage_value('output_tokens'),
                total_tokens=usage_value('total_tokens'),
                prompt_tokens_details=PromptTokensDetails(
                    cached_tokens=usage_value('cached_tokens', input_details) or 0,
                ) if input_details else None,
                completion_tokens_details=CompletionTokensDetails(
                    reasoning_tokens=usage_value('reasoning_tokens', output_details),
                ) if output_details else None,
            )

        message = ChatCompletionMessage(
            content=response_text if response_text else None,
            role="assistant",
            refusal=self._extract_responses_refusal(response),
            tool_calls=tool_calls_list if tool_calls_list else None,
        )
        choice = Choice(
            finish_reason=self._responses_incomplete_finish_reason(response) or ("tool_calls" if tool_calls_list else "stop"),
            index=0,
            message=message,
        )
        return ChatCompletion(
            id=getattr(response, 'id', 'resp_unknown'),
            choices=[choice],
            created=int(time.time()),
            model=getattr(response, 'model', ''),
            usage=usage,
        )

    def _generate_tool_definition(self, func: Callable) -> Optional[Dict]:
        """Generate a tool definition from a callable function.

        Delegates to the shared core helper so tool schemas are identical across
        the agent, LLM and OpenAI-client layers (including array 'items'
        normalisation required by strict providers).
        """
        try:
            from ..tools.schema import build_tool_definition
            return build_tool_definition(func)
        except Exception as e:
            logger.error(f"Error generating tool definition: {e}")
            return None
    
    def _generate_tool_definition_from_name(self, function_name: str) -> Optional[Dict]:
        """Generate a tool definition from a function name via the shared tool registry.

        Mirrors ``LLM._generate_tool_definition`` (llm.py) so a string tool name
        resolves identically on the OpenAI-native path as on the LiteLLM path,
        instead of being silently dropped.
        """
        try:
            from ..tools.registry import get_registry
            registry = get_registry()
            # Use the registry's effective definition so dynamic schema overrides
            # are applied and the advertised function name matches the registry
            # key (alias-safe), then normalise array schemas for strict providers.
            tool_def = registry.get_tool_definition(function_name)
            if tool_def is None:
                logger.debug(
                    f"Tool '{function_name}' not found or unavailable in registry"
                )
                return None
            if (
                isinstance(tool_def, dict)
                and isinstance(tool_def.get("function"), dict)
                and isinstance(tool_def["function"].get("parameters"), dict)
            ):
                tool_def = tool_def.copy()
                tool_def["function"] = tool_def["function"].copy()
                tool_def["function"]["parameters"] = self._fix_array_schemas(
                    tool_def["function"]["parameters"]
                )
            return tool_def
        except Exception:
            # Keep the tool loop resilient (a single bad tool must not break the
            # whole request), but preserve the traceback for diagnosis.
            logger.error(
                f"Error generating tool definition from name '{function_name}'",
                exc_info=True,
            )
            return None
    
    def _stream_or_fallback(self, fn: Callable, params: Dict[str, Any], model: str, wrap: bool = True):
        try:
            return fn(**params)
        except Exception as e:
            from .error_classifier import _unverified_stream_fallback_params
            fb = _unverified_stream_fallback_params(e, self.logger, model, self, params)
            if fb is None:
                raise
            resp = fn(**fb)
            return [_completion_to_stream_chunk(resp)] if wrap else resp

    async def _astream_or_fallback(
        self,
        fn: Callable,
        params: Dict[str, Any],
        model: str,
        wrap: bool = True,
        before_request: Optional[Callable] = None,
    ):
        if before_request is not None:
            await before_request()
        try:
            return await fn(**params)
        except Exception as e:
            from .error_classifier import _unverified_stream_fallback_params
            fb = _unverified_stream_fallback_params(e, self.logger, model, self, params)
            if fb is None:
                raise
            if before_request is not None:
                await before_request()
            resp = await fn(**fb)
            return _async_single_chunk(resp) if wrap else resp

    def process_stream_response(
        self,
        messages: List[Dict],
        model: str,
        temperature: float = 1.0,
        tools: Optional[List[Dict]] = None,
        start_time: Optional[float] = None,
        console: Optional[Any] = None,
        display_fn: Optional[Callable] = None,
        reasoning_steps: bool = False,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        **kwargs
    ) -> Optional[ChatCompletion]:
        """
        Process streaming response and return final response.
        
        Args:
            messages: List of messages for the conversation
            model: Model to use
            temperature: Temperature for generation
            tools: Optional formatted tools
            start_time: Start time for timing display
            console: Console for output
            display_fn: Display function for live updates
            reasoning_steps: Whether to show reasoning steps
            stream_callback: Optional callback for StreamEvent emission
            emit_events: Whether to emit StreamEvents (requires stream_callback)
            **kwargs: Additional parameters for the API
            
        Returns:
            ChatCompletion object or None if error
        """
        raw = None
        # Lazy import StreamEvent types only when needed
        _emit = emit_events and stream_callback is not None
        if _emit:
            from ..streaming.events import StreamEvent, StreamEventType
        
        try:
            # Default start time and console if not provided
            if start_time is None:
                start_time = time.time()
            if console is None:
                console = self.console
            
            # Emit REQUEST_START event
            request_start_perf = time.perf_counter()
            if _emit:
                stream_callback(StreamEvent(
                    type=StreamEventType.REQUEST_START,
                    timestamp=request_start_perf,
                    metadata={"model": model, "message_count": len(messages)}
                ))
            
            # ── Responses API path ───────────────────────────────────────
            if self._use_responses_api(model):
                responses_stream_opened = False
                try:
                    resp_params = self._build_responses_input(
                        messages, model, temperature, tools, **kwargs
                    )
                    resp_params["stream"] = True
                    raw = self._stream_or_fallback(self.sync_client.responses.create, resp_params, model, wrap=False)
                    if _is_responses_stream(raw, is_async=False):
                        responses_stream_opened = True
                        if _emit:
                            stream_callback(StreamEvent(
                                type=StreamEventType.HEADERS_RECEIVED,
                                timestamp=time.perf_counter(),
                            ))
                        acc = _ResponsesStreamAccumulator()
                        stream_obj = raw
                        event_cls = (StreamEvent, StreamEventType) if _emit else None

                        def _consume_sync(live=None):
                            nonlocal raw
                            for evt in stream_obj:
                                emitted, live_kind = acc.apply_event(
                                    evt,
                                    request_start_perf=request_start_perf,
                                    event_cls=event_cls,
                                )
                                for sev in emitted:
                                    stream_callback(sev)
                                if live is not None and live_kind:
                                    if live_kind == "text":
                                        _live_update(live, display_fn, acc.full_response_text, start_time)
                                    elif live_kind == "reasoning" and reasoning_steps:
                                        _live_update(
                                            live,
                                            display_fn,
                                            f"{acc.full_response_text}\n[Reasoning: {acc.reasoning_content}]",
                                            start_time,
                                        )
                                if acc.failed_response is not None:
                                    raw = acc.failed_response
                                    break

                        try:
                            if display_fn:
                                Live = _get_rich_live()
                                with Live(
                                    display_fn("", start_time),
                                    console=console,
                                    refresh_per_second=10,
                                    transient=True,
                                    vertical_overflow="ellipsis",
                                    auto_refresh=True,
                                ) as live:
                                    _consume_sync(live)
                                console.print()
                            else:
                                _consume_sync()
                        finally:
                            close_fn = getattr(stream_obj, "close", None)
                            if callable(close_fn):
                                close_fn()

                        if acc.failed_response is not None:
                            raw = acc.failed_response
                        elif acc.completed_response is not None:
                            raw = acc.completed_response
                        else:
                            raw = {"status": "failed", "output": None}
                        final_response = acc.build_completion(self, model)
                        if not final_response.choices or final_response.choices[0].message is None:
                            raise ValueError("LLM returned empty or filtered response")
                        response_text = final_response.choices[0].message.content or ""
                        if display_fn and not acc.full_response_text and response_text:
                            from rich.markdown import Markdown
                            console.print(Markdown(response_text))
                        if _emit:
                            now = time.perf_counter()
                            if not acc.first_token_emitted and response_text:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.FIRST_TOKEN,
                                    timestamp=now,
                                    content=response_text,
                                ))
                                acc.last_content_time = now
                            if acc.last_content_time is not None:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.LAST_TOKEN,
                                    timestamp=acc.last_content_time,
                                ))
                            stream_callback(StreamEvent(
                                type=StreamEventType.STREAM_END,
                                timestamp=time.perf_counter(),
                                metadata={"responses_api": True, "event_count": acc.event_count},
                            ))
                        return final_response

                    raw = _unwrap_limited_stream(raw)
                    final_response = self._responses_to_chat_completion(raw)
                    
                    # Display the response text if display_fn provided
                    if not final_response.choices or final_response.choices[0].message is None:
                        raise ValueError("LLM returned empty or filtered response")
                    response_text = final_response.choices[0].message.content or ""
                    if display_fn and response_text:
                        from rich.markdown import Markdown
                        console.print(Markdown(response_text))
                    
                    # Emit stream events for compatibility
                    if _emit:
                        now = time.perf_counter()
                        if response_text:
                            stream_callback(StreamEvent(
                                type=StreamEventType.FIRST_TOKEN,
                                timestamp=now, content=response_text
                            ))
                            stream_callback(StreamEvent(
                                type=StreamEventType.LAST_TOKEN,
                                timestamp=now
                            ))
                        stream_callback(StreamEvent(
                            type=StreamEventType.STREAM_END,
                            timestamp=now, metadata={"responses_api": True}
                        ))
                    
                    return final_response
                except (FileNotFoundError, ValueError):
                    raise
                except Exception as e:
                    if responses_stream_opened or response_failed(raw) or not _responses_error_should_fallback(e):
                        raise
                    self.logger.warning(f"Responses API streaming failed, falling back: {redact_outbound(str(e))}")
                    # Fall through to Chat Completions streaming
            
            # ── Chat Completions streaming path ─────────────────────────
            # Request the trailing usage-only chunk for every streamed call so
            # process_stream_chunks records real token usage even when stream
            # events are not being emitted. Respect a caller-supplied
            # stream_options so we never clobber an explicit choice.
            stream_options = kwargs.pop("stream_options", {"include_usage": True})
            # Create the response stream
            response_stream = self._stream_or_fallback(self.sync_client.chat.completions.create, _normalize_chat_params(dict(
                model=model,
                messages=messages,
                temperature=temperature,
                tools=tools if tools else None,
                stream=True,
                stream_options=stream_options,
                **kwargs
            )), model)
            
            # Emit HEADERS_RECEIVED event (stream object created means headers received)
            if _emit:
                stream_callback(StreamEvent(
                    type=StreamEventType.HEADERS_RECEIVED,
                    timestamp=time.perf_counter()
                ))
            
            full_response_text = ""
            reasoning_content = ""
            chunks = []
            first_token_emitted = False
            last_content_time = None
            ttft_logged = False
            
            # If display function provided, use Live display
            if display_fn:
                Live = _get_rich_live()
                with Live(
                    display_fn("", start_time),
                    console=console,
                    refresh_per_second=10,  # Increased for more responsive streaming
                    transient=True,
                    vertical_overflow="ellipsis",
                    auto_refresh=True
                ) as live:
                    for chunk in response_stream:
                        chunks.append(chunk)
                        
                        # Check for content delta
                        if chunk.choices and chunk.choices[0].delta.content:
                            content = chunk.choices[0].delta.content
                            full_response_text += content
                            last_content_time = time.perf_counter()
                            
                            # Log TTFT on first token
                            if not ttft_logged:
                                ttft_ms = (last_content_time - request_start_perf) * 1000
                                logger.debug(f"TTFT (Time To First Token): {ttft_ms:.0f}ms")
                                ttft_logged = True
                            
                            # Emit FIRST_TOKEN on first content
                            if _emit and not first_token_emitted:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.FIRST_TOKEN,
                                    timestamp=last_content_time,
                                    content=content
                                ))
                                first_token_emitted = True
                            elif _emit:
                                # Emit DELTA_TEXT for subsequent tokens
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=last_content_time,
                                    content=content
                                ))
                            
                            _live_update(live, display_fn, full_response_text, start_time)
                        
                        # Handle tool calls streaming
                        if _emit and chunk.choices and hasattr(chunk.choices[0].delta, 'tool_calls') and chunk.choices[0].delta.tool_calls:
                            for tc in chunk.choices[0].delta.tool_calls:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TOOL_CALL,
                                    timestamp=time.perf_counter(),
                                    tool_call={
                                        "index": tc.index,
                                        "id": getattr(tc, 'id', None),
                                        "name": getattr(tc.function, 'name', None) if tc.function else None,
                                        "arguments": getattr(tc.function, 'arguments', None) if tc.function else None
                                    }
                                ))
                        
                        # Reasoning deltas are always emitted as StreamEvents
                        # (is_reasoning=True, as on the LiteLLM path); the live
                        # display shows them only with reasoning_steps.
                        rc = _delta_reasoning(chunk)
                        if rc:
                            if _emit:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=time.perf_counter(),
                                    content=rc,
                                    is_reasoning=True
                                ))
                            if reasoning_steps:
                                reasoning_content += rc
                                _live_update(live, display_fn, f"{full_response_text}\n[Reasoning: {reasoning_content}]", start_time)
                
                # Clear the last generating display with a blank line
                console.print()
            else:
                # Just collect chunks without display, but still emit events
                for chunk in response_stream:
                    chunks.append(chunk)

                    rc = _delta_reasoning(chunk) if _emit else None
                    if rc:
                        stream_callback(StreamEvent(
                            type=StreamEventType.DELTA_TEXT,
                            timestamp=time.perf_counter(),
                            content=rc,
                            is_reasoning=True
                        ))
                    
                    if chunk.choices and chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        last_content_time = time.perf_counter()
                        
                        # Log TTFT on first token
                        if not ttft_logged:
                            ttft_ms = (last_content_time - request_start_perf) * 1000
                            logger.debug(f"TTFT (Time To First Token): {ttft_ms:.0f}ms")
                            ttft_logged = True
                        
                        if _emit and not first_token_emitted:
                            stream_callback(StreamEvent(
                                type=StreamEventType.FIRST_TOKEN,
                                timestamp=last_content_time,
                                content=content
                            ))
                            first_token_emitted = True
                        elif _emit:
                            # Emit DELTA_TEXT for subsequent tokens
                            stream_callback(StreamEvent(
                                type=StreamEventType.DELTA_TEXT,
                                timestamp=last_content_time,
                                content=content
                            ))
                    
                    # Handle tool calls streaming
                    if _emit and chunk.choices and hasattr(chunk.choices[0].delta, 'tool_calls') and chunk.choices[0].delta.tool_calls:
                        for tc in chunk.choices[0].delta.tool_calls:
                            stream_callback(StreamEvent(
                                type=StreamEventType.DELTA_TOOL_CALL,
                                timestamp=time.perf_counter(),
                                tool_call={
                                    "index": tc.index,
                                    "id": getattr(tc, 'id', None),
                                    "name": getattr(tc.function, 'name', None) if tc.function else None,
                                    "arguments": getattr(tc.function, 'arguments', None) if tc.function else None
                                }
                            ))
            
            check_stream_end(chunks, self)
            # Emit LAST_TOKEN and STREAM_END events
            if _emit:
                if last_content_time:
                    stream_callback(StreamEvent(
                        type=StreamEventType.LAST_TOKEN,
                        timestamp=last_content_time
                    ))
                stream_callback(StreamEvent(
                    type=StreamEventType.STREAM_END,
                    timestamp=time.perf_counter(),
                    metadata={"chunk_count": len(chunks)}
                ))
            
            final_response = process_stream_chunks(chunks)
            return final_response
            
        except Exception as e:
            from .error_classifier import _is_billing_error, _is_fatal_model_error
            from .llm import LLMResponseError
            if (isinstance(e, LLMResponseError) or response_failed(raw)
                    or _is_fatal_model_error(e) or _is_billing_error(e)):
                raise
            self.logger.error(f"Error in stream processing: {redact_outbound(str(e))}")
            return None
    
    async def process_stream_response_async(
        self,
        messages: List[Dict],
        model: str,
        temperature: float = 1.0,
        tools: Optional[List[Dict]] = None,
        start_time: Optional[float] = None,
        console: Optional[Any] = None,
        display_fn: Optional[Callable] = None,
        reasoning_steps: bool = False,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        **kwargs
    ) -> Optional[ChatCompletion]:
        """
        Async version of process_stream_response.
        
        Args:
            messages: List of messages for the conversation
            model: Model to use
            temperature: Temperature for generation
            tools: Optional formatted tools
            start_time: Start time for timing display
            console: Console for output
            display_fn: Display function for live updates
            reasoning_steps: Whether to show reasoning steps
            stream_callback: Optional callback for StreamEvent emission (can be sync or async)
            emit_events: Whether to emit StreamEvents (requires stream_callback)
            **kwargs: Additional parameters for the API
            
        Returns:
            ChatCompletion object or None if error
        """
        # The agent retries and falls back itself: it needs the error, not None.
        raise_errors = kwargs.pop("_raise_errors", False)
        before_request = kwargs.pop("_before_request", None)
        in_turn = kwargs.pop("_in_turn", None)
        wrap_create = kwargs.pop("_wrap_create", None)
        single_try = kwargs.pop("_single_try", False)
        raw = resp_params = responses_failure = None
        # Lazy import StreamEvent types only when needed
        _emit = emit_events and stream_callback is not None
        if _emit:
            from ..streaming.events import StreamEvent, StreamEventType
        
        try:
            # Default start time and console if not provided
            if start_time is None:
                start_time = time.time()
            if console is None:
                console = self.console
            
            # Emit REQUEST_START event
            request_start_perf = time.perf_counter()
            if _emit:
                event = StreamEvent(
                    type=StreamEventType.REQUEST_START,
                    timestamp=request_start_perf,
                    metadata={"model": model, "message_count": len(messages)}
                )
                if asyncio.iscoroutinefunction(stream_callback):
                    await stream_callback(event)
                else:
                    stream_callback(event)
            
            # ── Responses API path ───────────────────────────────────────
            if self._use_responses_api(model):
                responses_stream_opened = False
                try:
                    resp_params = self._build_responses_input(
                        messages, model, temperature, tools, **kwargs
                    )
                    resp_params["stream"] = True
                    create_fn = _create_once(self.async_client, True, once=single_try)
                    if in_turn is not None:
                        create_fn = in_turn(create_fn)
                    raw = await self._astream_or_fallback(
                        create_fn,
                        resp_params,
                        model,
                        wrap=False,
                        before_request=before_request,
                    )

                    async def _emit_event(evt):
                        if asyncio.iscoroutinefunction(stream_callback):
                            await stream_callback(evt)
                        else:
                            stream_callback(evt)

                    if _is_responses_stream(raw, is_async=True):
                        responses_stream_opened = True
                        if _emit:
                            await _emit_event(StreamEvent(
                                type=StreamEventType.HEADERS_RECEIVED,
                                timestamp=time.perf_counter(),
                            ))
                        acc = _ResponsesStreamAccumulator()
                        stream_obj = raw
                        event_cls = (StreamEvent, StreamEventType) if _emit else None

                        async def _consume_async(live=None):
                            nonlocal raw
                            async for evt in stream_obj:
                                emitted, live_kind = acc.apply_event(
                                    evt,
                                    request_start_perf=request_start_perf,
                                    event_cls=event_cls,
                                )
                                for sev in emitted:
                                    await _emit_event(sev)
                                if live is not None and live_kind:
                                    if live_kind == "text":
                                        _live_update(live, display_fn, acc.full_response_text, start_time)
                                    elif live_kind == "reasoning" and reasoning_steps:
                                        _live_update(
                                            live,
                                            display_fn,
                                            f"{acc.full_response_text}\n[Reasoning: {acc.reasoning_content}]",
                                            start_time,
                                        )
                                if acc.failed_response is not None:
                                    raw = acc.failed_response
                                    break

                        try:
                            if display_fn:
                                Live = _get_rich_live()
                                with Live(
                                    display_fn("", start_time),
                                    console=console,
                                    refresh_per_second=10,
                                    transient=True,
                                    vertical_overflow="ellipsis",
                                    auto_refresh=True,
                                ) as live:
                                    await _consume_async(live)
                                console.print()
                            else:
                                await _consume_async()
                        finally:
                            close_fn = getattr(stream_obj, "close", None) or getattr(stream_obj, "aclose", None)
                            if callable(close_fn):
                                closed = close_fn()
                                if inspect.isawaitable(closed):
                                    await closed

                        if acc.failed_response is not None:
                            raw = acc.failed_response
                        elif acc.completed_response is not None:
                            raw = acc.completed_response
                        else:
                            raw = {"status": "failed", "output": None}
                        final_response = acc.build_completion(self, model)
                        if not final_response.choices or final_response.choices[0].message is None:
                            raise ValueError("LLM returned empty or filtered response")
                        response_text = final_response.choices[0].message.content or ""
                        if display_fn and not acc.full_response_text and response_text:
                            from rich.markdown import Markdown
                            console.print(Markdown(response_text))
                        if _emit:
                            now = time.perf_counter()
                            if not acc.first_token_emitted and response_text:
                                await _emit_event(StreamEvent(
                                    type=StreamEventType.FIRST_TOKEN,
                                    timestamp=now,
                                    content=response_text,
                                ))
                                acc.last_content_time = now
                            if acc.last_content_time is not None:
                                await _emit_event(StreamEvent(
                                    type=StreamEventType.LAST_TOKEN,
                                    timestamp=acc.last_content_time,
                                ))
                            await _emit_event(StreamEvent(
                                type=StreamEventType.STREAM_END,
                                timestamp=time.perf_counter(),
                                metadata={"responses_api": True, "event_count": acc.event_count},
                            ))
                        return final_response

                    raw = _unwrap_limited_stream(raw)
                    final_response = self._responses_to_chat_completion(raw)
                    
                    # Display the response text if display_fn provided
                    if not final_response.choices or final_response.choices[0].message is None:
                        raise ValueError("LLM returned empty or filtered response")
                    response_text = final_response.choices[0].message.content or ""
                    if display_fn and response_text:
                        from rich.markdown import Markdown
                        console.print(Markdown(response_text))
                    
                    # Emit stream events for compatibility
                    if _emit:
                        now = time.perf_counter()
                        if response_text:
                            await _emit_event(StreamEvent(
                                type=StreamEventType.FIRST_TOKEN,
                                timestamp=now, content=response_text
                            ))
                            await _emit_event(StreamEvent(
                                type=StreamEventType.LAST_TOKEN,
                                timestamp=now
                            ))
                        await _emit_event(StreamEvent(
                            type=StreamEventType.STREAM_END,
                            timestamp=now, metadata={"responses_api": True}
                        ))
                    
                    return final_response
                except (FileNotFoundError, InterruptedError, ValueError):
                    raise
                except Exception as e:
                    if responses_stream_opened or response_failed(raw) or not _responses_error_should_fallback(e):
                        raise
                    self.logger.warning(f"Responses API async streaming failed, falling back: {redact_outbound(str(e))}")
                    responses_failure = resp_params and (
                        e, {k: v for k, v in resp_params.items() if k != "stream"}
                    )
                    # Fall through to Chat Completions streaming
            
            # ── Chat Completions streaming path ─────────────────────────
            # Request the trailing usage-only chunk for every streamed call so
            # process_stream_chunks records real token usage even when stream
            # events are not being emitted. Respect a caller-supplied
            # stream_options so we never clobber an explicit choice.
            stream_options = kwargs.pop("stream_options", {"include_usage": True})
            # Create the response stream
            create_fn = _create_once(self.async_client, False, once=single_try)
            if wrap_create is not None:
                create_fn = wrap_create(create_fn, responses_failure)
            elif in_turn is not None:
                create_fn = in_turn(create_fn)
            response_stream = await self._astream_or_fallback(
                create_fn,
                _normalize_chat_params(dict(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    tools=tools if tools else None,
                    stream=True,
                    stream_options=stream_options,
                    **kwargs
                )),
                model,
                before_request=before_request,
            )
            
            # Emit HEADERS_RECEIVED event
            if _emit:
                event = StreamEvent(
                    type=StreamEventType.HEADERS_RECEIVED,
                    timestamp=time.perf_counter()
                )
                if asyncio.iscoroutinefunction(stream_callback):
                    await stream_callback(event)
                else:
                    stream_callback(event)
            
            full_response_text = ""
            reasoning_content = ""
            chunks = []
            first_token_emitted = False
            last_content_time = None
            
            async def emit_event(event: 'StreamEvent'):
                if asyncio.iscoroutinefunction(stream_callback):
                    await stream_callback(event)
                else:
                    stream_callback(event)
            
            # If display function provided, use Live display
            if display_fn:
                Live = _get_rich_live()
                with Live(
                    display_fn("", start_time),
                    console=console,
                    refresh_per_second=10,
                    transient=True,
                    vertical_overflow="ellipsis",
                    auto_refresh=True
                ) as live:
                    async for chunk in response_stream:
                        chunks.append(chunk)
                        
                        if chunk.choices and chunk.choices[0].delta.content:
                            content = chunk.choices[0].delta.content
                            full_response_text += content
                            last_content_time = time.perf_counter()
                            
                            if _emit and not first_token_emitted:
                                await emit_event(StreamEvent(
                                    type=StreamEventType.FIRST_TOKEN,
                                    timestamp=last_content_time,
                                    content=content
                                ))
                                first_token_emitted = True
                            elif _emit:
                                await emit_event(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=last_content_time,
                                    content=content
                                ))
                            
                            _live_update(live, display_fn, full_response_text, start_time)
                        
                        # Handle tool calls streaming
                        if _emit and chunk.choices and hasattr(chunk.choices[0].delta, 'tool_calls') and chunk.choices[0].delta.tool_calls:
                            for tc in chunk.choices[0].delta.tool_calls:
                                await emit_event(StreamEvent(
                                    type=StreamEventType.DELTA_TOOL_CALL,
                                    timestamp=time.perf_counter(),
                                    tool_call={
                                        "index": tc.index,
                                        "id": getattr(tc, 'id', None),
                                        "name": getattr(tc.function, 'name', None) if tc.function else None,
                                        "arguments": getattr(tc.function, 'arguments', None) if tc.function else None
                                    }
                                ))
                        
                        # Reasoning deltas are always emitted as StreamEvents
                        # (is_reasoning=True, as on the LiteLLM path); the live
                        # display shows them only with reasoning_steps.
                        rc = _delta_reasoning(chunk)
                        if rc:
                            if _emit:
                                await emit_event(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=time.perf_counter(),
                                    content=rc,
                                    is_reasoning=True
                                ))
                            if reasoning_steps:
                                reasoning_content += rc
                                _live_update(live, display_fn, f"{full_response_text}\n[Reasoning: {reasoning_content}]", start_time)
                
                # Clear the last generating display with a blank line
                console.print()
            else:
                # Just collect chunks without display
                async for chunk in response_stream:
                    chunks.append(chunk)

                    rc = _delta_reasoning(chunk) if _emit else None
                    if rc:
                        await emit_event(StreamEvent(
                            type=StreamEventType.DELTA_TEXT,
                            timestamp=time.perf_counter(),
                            content=rc,
                            is_reasoning=True
                        ))
                    
                    if _emit and chunk.choices and chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        last_content_time = time.perf_counter()
                        
                        if not first_token_emitted:
                            await emit_event(StreamEvent(
                                type=StreamEventType.FIRST_TOKEN,
                                timestamp=last_content_time,
                                content=content
                            ))
                            first_token_emitted = True
                        else:
                            await emit_event(StreamEvent(
                                type=StreamEventType.DELTA_TEXT,
                                timestamp=last_content_time,
                                content=content
                            ))
                    
                    if _emit and chunk.choices and hasattr(chunk.choices[0].delta, 'tool_calls') and chunk.choices[0].delta.tool_calls:
                        for tc in chunk.choices[0].delta.tool_calls:
                            await emit_event(StreamEvent(
                                type=StreamEventType.DELTA_TOOL_CALL,
                                timestamp=time.perf_counter(),
                                tool_call={
                                    "index": tc.index,
                                    "id": getattr(tc, 'id', None),
                                    "name": getattr(tc.function, 'name', None) if tc.function else None,
                                    "arguments": getattr(tc.function, 'arguments', None) if tc.function else None
                                }
                            ))
            
            check_stream_end(chunks, self)
            # Emit LAST_TOKEN and STREAM_END events
            if _emit:
                if last_content_time:
                    await emit_event(StreamEvent(
                        type=StreamEventType.LAST_TOKEN,
                        timestamp=last_content_time
                    ))
                await emit_event(StreamEvent(
                    type=StreamEventType.STREAM_END,
                    timestamp=time.perf_counter(),
                    metadata={"chunk_count": len(chunks)}
                ))
            
            final_response = process_stream_chunks(chunks)
            return final_response
            
        except InterruptedError:
            raise
        except Exception as e:
            from .error_classifier import _is_billing_error, _is_fatal_model_error
            from .llm import LLMResponseError
            if (raise_errors or isinstance(e, LLMResponseError) or response_failed(raw)
                    or _is_fatal_model_error(e) or _is_billing_error(e)):
                raise
            self.logger.error(f"Error in async stream processing: {redact_outbound(str(e))}")
            return None

    def _track_token_usage(self, response: Any, model: str, agent_name: Optional[str] = None,
                           agent_id: Optional[str] = None) -> None:
        """Record token usage from a response into the global collector.

        Usage accounting is independent from any metrics/verbose display flag:
        a quiet default agent must still populate the public token collector
        after a paid model call (Issue #3933). This is a cheap dict/attr read
        plus a collector add — the expensive HTTP call is already paid.
        """
        try:
            usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
            if not usage:
                # No usage on this response (e.g. assembled stream chunks): clear
                # any stale per-call metrics so envelopes never report a prior
                # completion's spend as this call's usage.
                self.last_token_metrics = None
                return

            metrics = _token_collector.TokenMetrics(
                input_tokens=usage_value(usage, "prompt_tokens", "input_tokens"),
                output_tokens=usage_value(usage, "completion_tokens", "output_tokens"),
                cached_tokens=usage_value(usage, "cached_tokens") or usage_detail(
                    usage, ("prompt_tokens_details", "input_tokens_details"), "cached_tokens"
                ),
                reasoning_tokens=usage_value(usage, "reasoning_tokens") or usage_detail(
                    usage, ("completion_tokens_details", "output_tokens_details"), "reasoning_tokens"
                ),
                audio_input_tokens=usage_value(usage, "audio_input_tokens") or usage_detail(
                    usage, ("prompt_tokens_details", "input_tokens_details"), "audio_tokens"
                ),
                audio_output_tokens=usage_value(usage, "audio_output_tokens") or usage_detail(
                    usage, ("completion_tokens_details", "output_tokens_details"), "audio_tokens"
                ),
            )
            if metrics.total_tokens == 0:
                self.last_token_metrics = None
                return
            self.last_token_metrics = metrics
            _token_collector.get_token_collector().track_tokens(
                model=model,
                agent=agent_name,
                metrics=metrics,
                metadata={"provider": "openai", "stream": False},
                agent_id=agent_id,
            )
        except Exception:
            logger.debug("Token usage tracking failed for model %s", model, exc_info=True)

    def create_completion(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs
    ) -> Union[Any, Iterator[Any]]:
        """
        Create a chat completion using the synchronous client.
        
        Args:
            messages: List of message dictionaries
            model: Model to use for completion
            temperature: Sampling temperature
            stream: Whether to stream the response
            tools: List of tools/functions available
            tool_choice: Tool selection preference
            **kwargs: Additional parameters to pass to the API
            
        Returns:
            ChatCompletion object or stream iterator
        """
        # ── Responses API path (non-streaming only) ────────────────────
        if not stream and self._use_responses_api(model):
            raw = None
            try:
                resp_params = self._build_responses_input(
                    messages, model, temperature, tools,
                    tool_choice=tool_choice, **kwargs
                )
                raw = self.sync_client.responses.create(**resp_params)
                return self._responses_to_chat_completion(raw)
            except (FileNotFoundError, ValueError):
                raise
            except Exception as e:
                if response_failed(raw):
                    raise
                if not _responses_error_should_fallback(e):
                    self.logger.error(
                        "Responses API request refused: %s",
                        redact_outbound(str(e)),
                    )
                    raise
                self.logger.warning("Responses API failed, falling back to Chat Completions: %s", redact_outbound(str(e)))
                # Fall through to Chat Completions

        # ── Chat Completions path ─────────────────────────────────────
        params = {
            "model": model,
            "messages": messages,
            "stream": stream,
            **kwargs
        }
        # Omit temperature when unset so the provider default applies rather
        # than sending an explicit None.
        if temperature is not None:
            params["temperature"] = temperature
        
        # Add tools if provided
        if tools:
            params["tools"] = tools
            if tool_choice is not None:
                params["tool_choice"] = tool_choice
        
        try:
            return self.sync_client.chat.completions.create(**_normalize_chat_params(params))
        except Exception as e:
            self.logger.error("Error creating completion: %s", redact_outbound(str(e)))
            raise
    
    async def acreate_completion(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
        **kwargs
    ) -> Union[Any, AsyncIterator[Any]]:
        """
        Create a chat completion using the asynchronous client.
        
        Args:
            messages: List of message dictionaries
            model: Model to use for completion
            temperature: Sampling temperature
            stream: Whether to stream the response
            tools: List of tools/functions available
            tool_choice: Tool selection preference
            **kwargs: Additional parameters to pass to the API
            
        Returns:
            ChatCompletion object or async stream iterator
        """
        before_request = kwargs.pop("_before_request", None)
        in_turn = kwargs.pop("_in_turn", None)
        wrap_create = kwargs.pop("_wrap_create", None)
        single_try = kwargs.pop("_single_try", False)
        raw = resp_params = responses_failure = None
        # ── Responses API path (non-streaming only) ────────────────────
        if not stream and self._use_responses_api(model):
            try:
                resp_params = self._build_responses_input(
                    messages, model, temperature, tools,
                    tool_choice=tool_choice, **kwargs
                )
                if before_request is not None:
                    await before_request()
                create_fn = _create_once(self.async_client, True, once=single_try)
                if in_turn is not None:
                    create_fn = in_turn(create_fn)
                raw = await create_fn(**resp_params)
                return self._responses_to_chat_completion(raw)
            except (FileNotFoundError, InterruptedError, ValueError):
                raise
            except Exception as e:
                if response_failed(raw):
                    raise
                if not _responses_error_should_fallback(e):
                    self.logger.error(
                        "Responses API request refused: %s",
                        redact_outbound(str(e)),
                    )
                    raise
                self.logger.warning("Responses API failed, falling back to Chat Completions: %s", redact_outbound(str(e)))
                responses_failure = resp_params and (e, resp_params)
                # Fall through to Chat Completions

        # ── Chat Completions path ─────────────────────────────────────
        params = {
            "model": model,
            "messages": messages,
            "stream": stream,
            **kwargs
        }
        # Omit temperature when unset so the provider default applies rather
        # than sending an explicit None.
        if temperature is not None:
            params["temperature"] = temperature
        
        # Add tools if provided
        if tools:
            params["tools"] = tools
            if tool_choice is not None:
                params["tool_choice"] = tool_choice
        
        try:
            if before_request is not None:
                await before_request()
            create_fn = _create_once(self.async_client, False, once=single_try)
            if wrap_create is not None:
                create_fn = wrap_create(create_fn, responses_failure)
            elif in_turn is not None:
                create_fn = in_turn(create_fn)
            return await create_fn(**_normalize_chat_params(params))
        except InterruptedError:
            raise
        except Exception as e:
            self.logger.error("Error creating async completion: %s", redact_outbound(str(e)))
            raise
    
    def chat_completion_with_tools(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        tools: Optional[List[Any]] = None,
        execute_tool_fn: Optional[Callable] = None,
        stream: bool = True,
        console: Optional[Any] = None,
        display_fn: Optional[Callable] = None,
        reasoning_steps: bool = False,
        verbose: bool = True,
        max_iterations: int = 10,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        agent_name: Optional[str] = None,
        **kwargs
    ) -> Optional[ChatCompletion]:
        """Create a chat completion with tool support.

        Runs :meth:`achat_completion_with_tools` (one implementation of the tool
        loop, G-16) and waits for it, so the sync and async entry points behave
        the same. Sync ``execute_tool_fn`` and ``stream_callback`` are fine: the
        async loop runs sync tools in a worker thread with the caller's context.
        Arguments and return value are unchanged.
        """
        from ._model_middleware import run_sync_turn

        return run_sync_turn(
            self.achat_completion_with_tools(
                messages, model=model, temperature=temperature, tools=tools,
                execute_tool_fn=execute_tool_fn, stream=stream, console=console,
                display_fn=display_fn, reasoning_steps=reasoning_steps, verbose=verbose,
                max_iterations=max_iterations, stream_callback=stream_callback,
                emit_events=emit_events, agent_name=agent_name, **kwargs,
            ),
            kwargs.get("_model_middleware"),
        )
    
    @_settles_paid_replies
    async def achat_completion_with_tools(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        tools: Optional[List[Any]] = None,
        execute_tool_fn: Optional[Callable] = None,
        stream: bool = True,
        console: Optional[Any] = None,
        display_fn: Optional[Callable] = None,
        reasoning_steps: bool = False,
        verbose: bool = True,
        max_iterations: int = 10,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        agent_name: Optional[str] = None,
        **kwargs
    ) -> Optional[ChatCompletion]:
        """
        Async version of chat_completion_with_tools.
        
        Args:
            messages: List of message dictionaries
            model: Model to use
            temperature: Temperature for generation
            tools: List of tools (can be callables, dicts, or strings)
            execute_tool_fn: Async function to execute tools
            stream: Whether to stream responses
            console: Console for output
            display_fn: Display function for streaming
            reasoning_steps: Whether to show reasoning
            verbose: Whether to show verbose output
            max_iterations: Maximum tool calling iterations. When they are spent, one
                more request without tools asks for the answer.
            stream_callback: Optional callback for StreamEvent emission (can be sync or async)
            emit_events: Whether to emit StreamEvents (requires stream_callback)
            **kwargs: Additional API parameters
            
        Returns:
            Final ChatCompletion response or None if error
        """
        start_time = time.time()

        # G2: Cooperative cancellation + mid-run steering, mirroring the LiteLLM
        # path so /stop and live steering work on the OpenAI-native loop too.
        cancel_token = kwargs.pop("cancel_token", None)
        # An agent turn stopped between requests ends as one stopped during a request
        # does. Direct callers get the last response back and read ``_last_stop_reason``.
        raise_when_cancelled = kwargs.pop("raise_when_cancelled", False)
        steering_drain = kwargs.pop("steering_drain", None)
        # Bounded auto-continuation on output-token truncation (True/False/int cap).
        output_continuation = kwargs.pop("output_continuation", True)
        # Durable sink for deferred tool re-injection (see sync counterpart).
        deferred_history_sink = kwargs.pop("deferred_history_sink", None)
        # Opt-in concurrent execution of a batch of tool calls
        # (ExecutionConfig.parallel_tool_calls); a loop setting, not an API param.
        parallel_tool_calls = bool(kwargs.pop("parallel_tool_calls", False))
        # Per-turn tool-call budget (ExecutionConfig.max_tool_calls_per_turn);
        # None keeps the previous unbounded behaviour for direct callers.
        max_tool_calls_per_turn = kwargs.pop("max_tool_calls_per_turn", None)
        tool_call_count = 0
        paid = kwargs.pop("_paid")
        # Display name and id: keeps the usage of same-named agents apart.
        usage_agent = kwargs.pop("_usage_agent", None) or (agent_name, None)
        rate_limiter = kwargs.pop("rate_limiter", None)
        use_sync_rate_limiter = kwargs.pop("_use_sync_rate_limiter", False)
        followup_backoff = kwargs.pop("_followup_backoff", None)
        # Agents share this client, so each gets its own loop's stop reason reported.
        on_stop_reason = kwargs.pop("_on_stop_reason", None)
        stop_reason = "completed"

        # Agent(hooks=[...]) model middleware runs around each request of the loop.
        model_middleware = kwargs.pop("_model_middleware", None)
        stream_request, create_request = self.process_stream_response_async, self.acreate_completion

        # The verbose display streams even when the caller requested a regular
        # response. Keep its options out of the non-streaming fallback.
        if not stream:
            stream_options = kwargs.pop("stream_options", {"include_usage": True})

        in_turn = None
        if cancel_token is not None:
            in_turn = _make_in_turn(self, cancel_token, model, agent_name, paid, on_stop_reason)
            kwargs["_in_turn"] = in_turn

        before_request = None
        if rate_limiter is not None:
            before_request = _make_before_request(
                rate_limiter, use_sync_rate_limiter, self, cancel_token, on_stop_reason
            )
            kwargs["_before_request"] = before_request

        wrap_followup = None

        if model_middleware is not None:
            stream_request = partial(model_middleware.acompletion, stream_request)
            create_request = partial(model_middleware.acompletion, create_request)

        # Work on a local copy so the tool-loop mutations (assistant/tool
        # turns and the graceful wrap-up control message) never leak back into
        # the caller's conversation history and pollute subsequent turns.
        messages = list(messages)
        initial_len = len(messages)
        # Notes stay in the captured transcript with the tool turns. They have left
        # the queue, so when the agent sends a failed turn again, they come from there.
        captured = _captured_tool_turns.get()
        _steering_notes = [] if captured is None else captured.steering.setdefault(steering_drain, [])
        if _steering_notes:
            messages.extend(_steering_notes)
        
        # Format tools for OpenAI API
        formatted_tools = self.format_tools(tools)
        
        # Continue tool execution loop until no more tool calls are needed
        iteration_count = 0
        # Structured stop reason (unified with the sync/LiteLLM paths).
        stop_reason = _record_stop_reason(self, "completed", on_stop_reason)
        _wrapup_injected = False
        _answer_only = False
        # Schema-enforced output cannot be continued as a text suffix.
        _continuation = _OutputContinuation(False if _is_structured(kwargs.get("response_format")) else output_continuation)
        _continuation.client = self
        # Ensure a defined return value even if cancellation breaks the loop
        # before any model call is made.
        final_response = None
        
        while iteration_count < max_iterations:
            # G2: Check for cancellation at the top of each tool iteration.
            if cancel_token is not None and _is_token_cancelled(cancel_token):
                stop_reason = _record_stop_reason(self, "cancelled", on_stop_reason)
                if raise_when_cancelled:
                    _raise_if_token_cancelled(self, cancel_token, on_stop_reason)
                if _continuation.text and final_response is not None:
                    # Return every truncated piece gathered so far, not just the last.
                    final_response.choices[0].message.content = _continuation.text
                break
            # Charge the previous round before the next request: a spent budget
            # ends the turn here, and a limiter counts its tokens first.
            try:
                paid.settle()
            except Exception as exc:
                raise _attach_tool_turns(exc, captured, messages, initial_len, _steering_notes)

            # G2: Mid-run steering - inject pending steering notes before next call.
            if steering_drain is not None:
                _steering_notes += inject_steering(messages, steering_drain)
            # Trigger LLM callback for status/trace output (mirrors the sync
            # tool-loop at chat_completion_with_tools so async runs emit the same
            # llm_start/llm_end lifecycle events consumed by trace/status output).
            if _has_sync_callback('llm_start'):
                _main.execute_sync_callback('llm_start', model=model, agent_name=agent_name)
            # Per-iteration start so latency_ms measures THIS model request, not
            # the cumulative time since the method began (each tool-loop step is
            # a separate billed call).
            iteration_start_time = time.time()
            # Graceful wrap-up on the final permitted step.
            if not _wrapup_injected and max_iterations > 1 and iteration_count == max_iterations - 1:
                messages.append({
                    "role": "user",
                    "content": _MAX_STEPS_WRAPUP_PROMPT,
                })
                _wrapup_injected = True

            if stream:
                # Process as streaming response with formatted tools
                final_response = await stream_request(
                    messages=messages,
                    model=model,
                    temperature=temperature,
                    tools=formatted_tools,
                    start_time=start_time,
                    console=console,
                    display_fn=display_fn,
                    reasoning_steps=reasoning_steps,
                    stream_callback=stream_callback,
                    emit_events=emit_events,
                    **({"_raise_errors": True} if followup_backoff or _continuation.prefix else {}),
                    **kwargs,
                )
            else:
                # Process as regular non-streaming response
                if display_fn and console:
                    # When verbose (display_fn provided), use streaming for better UX
                    response_stream = None
                    try:
                        Live = _get_rich_live()
                        with Live(display_fn("", start_time), console=console, refresh_per_second=4, transient=True) as live:
                            response_stream = await create_request(
                                messages=messages,
                                model=model,
                                temperature=temperature,
                                tools=formatted_tools,
                                stream=True,  # Always stream when verbose/display_fn
                                stream_options=stream_options,
                                **kwargs
                            )
                            
                            full_response_text = ""
                            chunks = []
                            
                            # Process streaming response. The usage chunk and Azure's
                            # prompt_filter_results chunk have an empty choices list.
                            async for chunk in response_stream:
                                chunks.append(chunk)
                                if chunk.choices and chunk.choices[0].delta.content:
                                    full_response_text += chunk.choices[0].delta.content
                                    _live_update(live, display_fn, full_response_text, start_time)
                            
                            check_stream_end(chunks, self)
                            # Process final response from chunks
                            final_response = process_stream_chunks(chunks)
                        
                        # Clear the last generating display with a blank line
                        console.print()
                    except InterruptedError:
                        raise
                    except Exception as e:
                        # The agent retries a failed request itself. Fall back only for a
                        # display fault, a broken stream or a server that rejects streaming.
                        if is_hook_failure(e) or isinstance(e, BudgetExceededError) or (
                                followup_backoff and response_stream is None and isinstance(e, _get_openai().APIError)
                                and getattr(e, "status_code", None) not in (400, 404, 405, 406, 415, 422, 501)):
                            raise
                        self.logger.error(f"Error in Live display for async non-streaming: {redact_outbound(str(e))}")
                        # Fallback to regular completion without display
                        final_response = await create_request(
                            messages=messages,
                            model=model,
                            temperature=temperature,
                            tools=formatted_tools,
                            stream=False,
                            **kwargs
                        )
                else:
                    final_response = await create_request(
                        messages=messages,
                        model=model,
                        temperature=temperature,
                        tools=formatted_tools,
                        stream=False,
                        **kwargs
                    )
            
            if not final_response:
                # Pair the llm_start emitted above with an llm_end even on the
                # failure path so traces/status telemetry never carry an
                # unmatched lifecycle event when a provider returns nothing.
                if _has_sync_callback('llm_end'):
                    _main.execute_sync_callback(
                        'llm_end',
                        model=model,
                        tokens_in=0,
                        tokens_out=0,
                        cost=None,
                        latency_ms=(time.time() - iteration_start_time) * 1000
                    )
                return None

            # Record usage for THIS billed completion. Every tool-loop iteration
            # is a separate paid call, so accounting must happen per iteration —
            # not once after the loop — or intermediate completions are dropped
            # from session totals and by_model/by_agent rollups (Issue #3933).
            self._track_token_usage(final_response, model, *usage_agent)
            paid.hold(final_response)

            # Trigger llm_end callback with cost/latency metrics — mirrors the
            # sync tool-loop so async agents also emit LLM spans and cost figures
            # for --trace/status output (otherwise async cost tracking goes dark).
            if _has_sync_callback('llm_end'):
                llm_latency_ms = (time.time() - iteration_start_time) * 1000
                usage = getattr(final_response, 'usage', None)
                tokens_in = getattr(usage, 'prompt_tokens', 0) if usage else 0
                tokens_out = getattr(usage, 'completion_tokens', 0) if usage else 0
                cost = None
                try:
                    cost = _cost.calculate_cost(final_response, model=model)
                except Exception as e:
                    # Cost calculation is optional - log for debugging
                    logger.debug(f"Cost calculation failed: {e}")
                _main.execute_sync_callback(
                    'llm_end',
                    model=model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    cost=cost,
                    latency_ms=llm_latency_ms,
                    usage=usage,
                )

            # Check for tool calls
            if not final_response.choices or final_response.choices[0].message is None:
                raise ValueError("LLM returned empty or filtered response")
            tool_calls = getattr(final_response.choices[0].message, 'tool_calls', None)

            # Emit llm_content for intermediate narrative display
            # (gpt-4.1+ models produce text alongside tool calls)
            response_content = getattr(final_response.choices[0].message, 'content', None)
            if response_content and response_content.strip() and tool_calls and _has_sync_callback('llm_content'):
                try:
                    _main.execute_sync_callback(
                        'llm_content',
                        content=response_content.strip(),
                        agent_name=None,
                    )
                except Exception as e:
                    # Narrative display is optional - log for debugging
                    logger.debug(f"Narrative display failed: {e}")
            
            if tool_calls and execute_tool_fn and not _answer_only:
                # G2: Second cancel check before dispatching tools so a /stop
                # mid-iteration skips running them.
                if cancel_token is not None and _is_token_cancelled(cancel_token):
                    stop_reason = _record_stop_reason(self, "cancelled", on_stop_reason)
                    if raise_when_cancelled:
                        _raise_if_token_cancelled(self, cancel_token, on_stop_reason)
                    break
                _continuation.finish_tool_turn(messages, final_response.choices[0].message)
                # Convert ToolCall dataclass objects to dict for JSON serialization
                serializable_tool_calls = []
                for tc in tool_calls:
                    if isinstance(tc, ToolCall):
                        # Convert dataclass to dict
                        serializable_tool_calls.append({
                            "id": tc.id,
                            "type": tc.type,
                            "function": tc.function
                        })
                    else:
                        # Already an OpenAI object, keep as is
                        serializable_tool_calls.append(tc)
                
                messages.append(_tool_call_message(final_response.choices[0].message, serializable_tool_calls))
                
                # Collect media-bearing follow-ups to flush after all tool
                # replies for this turn (keeps tool replies consecutive).
                _deferred_media_followups = []
                # Handle both ToolCall dataclass and OpenAI object.
                # Guard the parse itself so malformed/truncated argument
                # JSON is reported back to the model instead of aborting
                # the whole run (matches chat_completion_with_tools_stream).
                _parsed = [(tc, *_extract_tool_call_name_and_args(tc)) for tc in tool_calls]
                # Same per-turn cap as the LiteLLM loop. Calls over the budget are
                # not run but still get a tool reply, so no tool_call_id is orphaned.
                _parsed, _over_budget = split_at_tool_limit(_parsed, max_tool_calls_per_turn, tool_call_count)
                if _over_budget:
                    stop_reason = _record_stop_reason(self, "max_steps", on_stop_reason)
                tool_call_count += len(_parsed)
                _specs = [(n, a, t) for _, n, a, t, e in _parsed if e is None]

                if _native_batch_parallel_ok(parallel_tool_calls, _specs):
                    _results = await _run_parallel_tool_calls(execute_tool_fn, _specs, iteration_count)
                else:
                    # Sequential: run each call in the loop below so it registers
                    # any deferred result before the next one starts.
                    _results = None
                _batch_error = None

                for tool_call, function_name, arguments, _tool_call_id, err in _parsed:
                    if err is not None:
                        logger.warning(f"Failed to parse tool call arguments: {err}")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": _tool_call_id,
                            "content": json.dumps({"error": f"Invalid arguments JSON: {err}"}),
                        })
                        continue
                    
                    # Always trigger callback for tool call tracking (even when verbose=False)
                    display_tool_call_fn = _get_display_tool_call()
                    try:
                        _raw_outcome = (
                            next(_results) if _results is not None
                            else await _arun_tool_call(execute_tool_fn, function_name, arguments, _tool_call_id, iteration_count)
                        )
                    except ToolExecutionError as exc:
                        raise _attach_tool_turns(exc, captured, messages, initial_len, _steering_notes)
                    if isinstance(_raw_outcome, ToolExecutionError):
                        _batch_error = _batch_error or _raw_outcome
                        continue
                    if isinstance(_raw_outcome, BaseException):
                        logger.warning(f"Tool '{function_name}' failed: {_raw_outcome}")
                        tool_result, _tool_elapsed, _tool_success = (
                            {"error": str(_raw_outcome)},
                            0.0,
                            False,
                        )
                    else:
                        tool_result, _tool_elapsed, _tool_success = _raw_outcome
                    if (
                        _tool_success
                        and isinstance(tool_result, dict)
                        and tool_result.get("error")
                    ):
                        _tool_success = False

                    # Parity with the LiteLLM loop: register a deferred handle so
                    # its eventual background value is re-injected, not lost.
                    tool_result = _handle_native_deferred_result(
                        tool_result, messages, _tool_call_id, function_name,
                        history_sink=deferred_history_sink,
                    )
                    _serialized_ok = True
                    try:
                        results_str = (
                            _serialize_tool_result(tool_result)
                            if tool_result is not None else "Function returned an empty output"
                        )
                    except (TypeError, ValueError, RecursionError):
                        _serialized_ok = False
                        if not _has_multimodal_tool_content(tool_result):
                            tool_result = {"result": str(tool_result)}
                            results_str = _serialize_tool_result(tool_result)
                        else:
                            results_str = _serialize_tool_result({"result": str(tool_result)})
                    
                    # Trigger single structured callback with result, timing, and status
                    _output_preview = f"{results_str[:200]}{'...' if len(results_str) > 200 else ''}"
                    display_tool_call_fn(
                        f"Function {function_name} returned: {_output_preview}",
                        console=console if verbose else None,
                        tool_name=function_name,
                        tool_input=arguments if isinstance(arguments, dict) else None,
                        tool_output=_output_preview,
                        elapsed_time=_tool_elapsed,
                        success=_tool_success,
                        agent_name=agent_name,
                    )
                    
                    _tc_id = tool_call.id if hasattr(tool_call, 'id') else tool_call['id']
                    _tool_result_for_mm = (
                        _with_media_metadata(tool_result, results_str)
                        if _serialized_ok
                        else tool_result
                    )
                    if not _try_append_multimodal_tool_result(
                        messages, _tool_result_for_mm, _tc_id,
                        function_name=function_name,
                        deferred_followups=_deferred_media_followups, model=model,
                    ):
                        messages.append({
                            "role": "tool",
                            "tool_call_id": _tc_id,
                            "content": results_str
                        })

                for _, _skipped_name, _, _skipped_id, _ in _over_budget:
                    messages.append(tool_limit_message(_skipped_name, _skipped_id, max_tool_calls_per_turn))

                if _batch_error is not None:
                    raise _attach_tool_turns(_batch_error, captured, messages, initial_len, _steering_notes)
                if _deferred_media_followups:
                    messages.extend(_deferred_media_followups)

                # Continue the loop to allow more tool calls
                # The model will see tool results and can make additional tool calls
                release_tool_choice(kwargs)
                if max_tool_calls_per_turn is not None and tool_call_count >= int(max_tool_calls_per_turn):
                    # Budget spent: ask the model to answer from the results so far.
                    kwargs["tool_choice"] = "none"

                # The SDK gives up after about 1.5 s, so the agent waits on after it.
                kwargs.pop("_single_try", None)
                if followup_backoff:
                    if wrap_followup is None:
                        wrap_followup = _make_wrap_followup(
                            self, followup_backoff, cancel_token, in_turn, before_request, _continuation, messages
                        )
                    kwargs["_wrap_create"] = wrap_followup
                stop_reason = _record_stop_reason(self, stop_reason, on_stop_reason)  # not that of a turn a tool ran meanwhile
                iteration_count += 1
                if iteration_count >= max_iterations:
                    stop_reason = _record_stop_reason(self, "max_steps", on_stop_reason)
                    # The model has not seen these results: ask once more for an
                    # answer, without tools (as LLM._finalise_on_limit does).
                    _answer_only = True
                    max_iterations += 1
                    kwargs["tool_choice"] = "none"
            else:
                # No tool calls, we're done -- unless the output-token limit cut
                # the answer off, in which case ask the model to continue (bounded).
                _choice = final_response.choices[0]
                _truncated = _classify_finish_reason(getattr(_choice, "finish_reason", None)) == "length_truncated"
                prefill = _truncated and _choice.finish_reason == "length" and not tool_calls
                prefill = prefill and not self._use_responses_api(model)
                if _continuation.take(messages, _choice.message.content, _truncated, prefill=prefill):
                    kwargs.pop("_single_try", None)
                    if followup_backoff or _continuation.prefix:
                        if wrap_followup is None:
                            wrap_followup = _make_wrap_followup(
                                self, followup_backoff, cancel_token, in_turn, before_request, _continuation, messages
                            )
                        kwargs["_wrap_create"] = wrap_followup
                    continue
                if _continuation.text:
                    _choice.message.content = _continuation.stitch(_choice.message.content)
                if _truncated and _choice.message.content and stop_reason == "completed":
                    stop_reason = _record_stop_reason(self, "length_truncated", on_stop_reason)
                if _answer_only:
                    _choice.message.tool_calls = None  # a server may call tools it was not offered
                    if not _choice.message.content and _classify_finish_reason(
                            getattr(_choice, "finish_reason", None), getattr(_choice.message, "refusal", None)) is None:
                        from .llm import LLM
                        _choice.message.content = LLM.STEP_LIMIT_FALLBACK_MESSAGE
                break

        # Usage is recorded per iteration inside the loop above so every billed
        # completion (including intermediate tool-call rounds) is accounted for.
        captured = _captured_tool_turns.get()
        if captured is not None and final_response is not None:
            captured.append((final_response, _extract_turn_messages(messages, initial_len, _steering_notes)))
        return final_response
        
    def chat_completion_with_tools_stream(
        self,
        messages: List[Dict[str, Any]],
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        tools: Optional[List[Any]] = None,
        execute_tool_fn: Optional[Callable] = None,
        reasoning_steps: bool = False,
        verbose: bool = True,
        max_iterations: int = 10,
        stream_callback: Optional[Callable] = None,
        emit_events: bool = False,
        **kwargs
    ):
        """
        Create a streaming chat completion with tool support.
        
        This method yields chunks of the response as they are generated,
        enabling real-time streaming to the user.
        
        Args:
            messages: List of message dictionaries
            model: Model to use
            temperature: Temperature for generation
            tools: List of tools (can be callables, dicts, or strings)
            execute_tool_fn: Function to execute tools
            reasoning_steps: Whether to show reasoning
            verbose: Whether to show verbose output
            max_iterations: Maximum tool calling iterations
            stream_callback: Optional callback for StreamEvent emission
            emit_events: Whether to emit StreamEvents via callback
            **kwargs: Additional API parameters
            
        Yields:
            String chunks of the response as they are generated
        """
        # Durable sink for deferred tool re-injection (see sync counterpart).
        deferred_history_sink = kwargs.pop("deferred_history_sink", None)
        # Format tools for OpenAI API
        formatted_tools = self.format_tools(tools)
        
        # Setup StreamEvent emission if enabled
        _emit = emit_events and stream_callback is not None
        if _emit:
            from ..streaming.events import StreamEvent, StreamEventType
            stream_callback(StreamEvent(
                type=StreamEventType.REQUEST_START,
                timestamp=time.perf_counter(),
                metadata={"model": model, "provider": "openai"}
            ))
        
        # Continue tool execution loop until no more tool calls are needed
        iteration_count = 0
        _first_token_emitted = False
        
        while iteration_count < max_iterations:
            try:
                # Create streaming response
                response_stream = self._stream_or_fallback(self.sync_client.chat.completions.create, _normalize_chat_params(dict(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    tools=formatted_tools if formatted_tools else None,
                    stream=True,
                    **kwargs
                )), model)
                
                full_response_text = ""
                reasoning_content = ""
                chunks = []
                
                # Stream the response chunk by chunk
                for chunk in response_stream:
                    chunks.append(chunk)
                    if chunk.choices and chunk.choices[0].delta.content:
                        content = chunk.choices[0].delta.content
                        full_response_text += content
                        yield content
                        # Emit StreamEvent for text delta
                        if _emit:
                            if not _first_token_emitted:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.FIRST_TOKEN,
                                    timestamp=time.perf_counter()
                                ))
                                _first_token_emitted = True
                            stream_callback(StreamEvent(
                                type=StreamEventType.DELTA_TEXT,
                                timestamp=time.perf_counter(),
                                content=content,
                                is_reasoning=False
                            ))
                    
                    # Handle reasoning content if enabled
                    if reasoning_steps and chunk.choices and hasattr(chunk.choices[0].delta, "reasoning_content"):
                        rc = chunk.choices[0].delta.reasoning_content
                        if rc:
                            reasoning_content += rc
                            yield f"[Reasoning: {rc}]"
                            # Emit StreamEvent for reasoning content
                            if _emit:
                                stream_callback(StreamEvent(
                                    type=StreamEventType.DELTA_TEXT,
                                    timestamp=time.perf_counter(),
                                    content=rc,
                                    is_reasoning=True
                                ))
                
                check_stream_end(chunks, self)
                # Process the complete response to check for tool calls
                final_response = process_stream_chunks(chunks)
                
                if not final_response:
                    return
                
                # Check for tool calls
                if not final_response.choices or final_response.choices[0].message is None:
                    raise ValueError("LLM returned empty or filtered response")
                tool_calls = getattr(final_response.choices[0].message, 'tool_calls', None)
                
                if tool_calls and execute_tool_fn:
                    # Convert ToolCall dataclass objects to dict for JSON serialization
                    serializable_tool_calls = []
                    for tc in tool_calls:
                        if isinstance(tc, ToolCall):
                            # Convert dataclass to dict
                            serializable_tool_calls.append({
                                "id": tc.id,
                                "type": tc.type,
                                "function": tc.function
                            })
                        else:
                            # Already an OpenAI object, keep as is
                            serializable_tool_calls.append(tc)
                    
                    messages.append(_tool_call_message(final_response.choices[0].message, serializable_tool_calls))
                    
                    # Collect media-bearing follow-ups to flush after all tool
                    # replies for this turn (keeps tool replies consecutive).
                    _deferred_media_followups = []
                    for tool_call in tool_calls:
                        # Handle both ToolCall dataclass and OpenAI object
                        function_name, arguments, _, err = _extract_tool_call_name_and_args(tool_call)
                        if err is not None:
                            # The model gets bad arguments back; other errors propagate.
                            if not isinstance(err, (json.JSONDecodeError, TypeError)):
                                raise err
                            messages.append({
                                "role": "tool", "tool_call_id": _field(tool_call, "id"),
                                "content": json.dumps({"error": f"Invalid arguments JSON: {err}"}),
                            })
                            if verbose:
                                yield f"\n[Error parsing arguments for {function_name if function_name is not None else 'unknown function'}: {str(err)}]"
                            continue
                        
                        # Always trigger callback for tool call tracking (even when verbose=False)
                        display_tool_call_fn = _get_display_tool_call()
                        
                        if verbose:
                            yield f"\n[Calling function: {function_name}]"
                        
                        # Execute the tool with error handling (pass tool_call_id for event correlation)
                        _tool_call_id = tool_call.id if hasattr(tool_call, 'id') else tool_call.get('id')
                        _tool_t0 = time.perf_counter()
                        _tool_success = True
                        try:
                            tool_result = execute_tool_fn(
                                function_name,
                                arguments,
                                tool_call_id=_tool_call_id,
                                **_durable_iteration_kwargs(
                                    execute_tool_fn, iteration_count
                                ),
                            )
                            # Parity with the LiteLLM loop: register a deferred
                            # handle so its eventual value is re-injected.
                            tool_result = _handle_native_deferred_result(
                                tool_result, messages, _tool_call_id, function_name,
                                history_sink=deferred_history_sink,
                            )
                        except ToolExecutionError:
                            raise
                        except Exception as e:
                            _tool_success = False
                            tool_result = {"error": str(e) or type(e).__name__}
                            if verbose:
                                yield f"\n[Function error: {str(e)}]"
                        _tool_elapsed = time.perf_counter() - _tool_t0
                        if (
                            _tool_success
                            and isinstance(tool_result, dict)
                            and tool_result.get("error")
                        ):
                            _tool_success = False
                        # Serialize the result separately from execution so a tool
                        # that SUCCEEDS but returns a non-JSON-serializable value
                        # (such as bytes or a custom object) is not
                        # misreported as an execution error -- parity with the
                        # sync/async non-streaming loops' (TypeError, ValueError)
                        # fallback.
                        _serialized_ok = True
                        try:
                            results_str = (
                                _serialize_tool_result(tool_result)
                                if tool_result is not None else "Function returned an empty output"
                            )
                        except (TypeError, ValueError, RecursionError):
                            _serialized_ok = False
                            if not _has_multimodal_tool_content(tool_result):
                                tool_result = {"result": str(tool_result)}
                                results_str = _serialize_tool_result(tool_result)
                            else:
                                results_str = _serialize_tool_result({"result": str(tool_result)})
                        
                        # Trigger single structured callback with result, timing, and status
                        _output_preview = f"{results_str[:200]}{'...' if len(results_str) > 200 else ''}"
                        display_tool_call_fn(
                            f"Function {function_name} returned: {_output_preview}",
                            console=None,
                            tool_name=function_name,
                            tool_input=arguments if isinstance(arguments, dict) else None,
                            tool_output=_output_preview,
                            elapsed_time=_tool_elapsed,
                            success=_tool_success,
                        )
                        
                        if verbose:
                            yield f"\n[Function result: {results_str}]"
                        
                        _tc_id = tool_call.id if hasattr(tool_call, 'id') else tool_call['id']
                        _tool_result_for_mm = (
                            _with_media_metadata(tool_result, results_str)
                            if _serialized_ok
                            else tool_result
                        )
                        if not _try_append_multimodal_tool_result(
                            messages, _tool_result_for_mm, _tc_id,
                            function_name=function_name,
                            deferred_followups=_deferred_media_followups, model=model,
                        ):
                            messages.append({
                                "role": "tool",
                                "tool_call_id": _tc_id,
                                "content": results_str
                            })

                    if _deferred_media_followups:
                        messages.extend(_deferred_media_followups)
                    
                    # Continue the loop to allow more tool calls
                    release_tool_choice(kwargs)
                    iteration_count += 1
                else:
                    # No tool calls, we're done
                    break
                    
            except ToolExecutionError:
                raise
            except Exception as e:
                # Error text would pass for the model's answer.
                logger.error("Tool stream failed: %s", redact_outbound(str(e)))
                raise
    
    def parse_structured_output(
        self,
        messages: List[Dict[str, Any]],
        response_format: '_pydantic.BaseModel',
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        **kwargs
    ) -> Any:
        """
        Parse structured output using the beta.chat.completions.parse API.
        
        Args:
            messages: List of message dictionaries
            response_format: Pydantic model for response validation
            model: Model to use for completion
            temperature: Sampling temperature
            **kwargs: Additional parameters to pass to the API
            
        Returns:
            Parsed response according to the response_format
        """
        try:
            params = _normalize_chat_params({
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
                **kwargs,
            })
            response = self.sync_client.beta.chat.completions.parse(**params)
            return response.choices[0].message.parsed
        except Exception as e:
            self.logger.error(f"Error parsing structured output: {e}")
            raise
    
    async def aparse_structured_output(
        self,
        messages: List[Dict[str, Any]],
        response_format: '_pydantic.BaseModel',
        model: str = DEFAULT_MODEL,
        temperature: float = 1.0,
        **kwargs
    ) -> Any:
        """
        Parse structured output using the async beta.chat.completions.parse API.
        
        Args:
            messages: List of message dictionaries
            response_format: Pydantic model for response validation
            model: Model to use for completion
            temperature: Sampling temperature
            **kwargs: Additional parameters to pass to the API
            
        Returns:
            Parsed response according to the response_format
        """
        try:
            params = _normalize_chat_params({
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "response_format": response_format,
                **kwargs,
            })
            response = await self.async_client.beta.chat.completions.parse(**params)
            return response.choices[0].message.parsed
        except Exception as e:
            self.logger.error(f"Error parsing async structured output: {e}")
            raise
    
    def close(self):
        """Let go of the OpenAI clients. A later request, such as another agent's, builds new ones.

        A client made here is not closed but dropped: a request that another thread or loop still
        sends with it can end, and its connections close when Python frees it. A synchronous
        client that was put in from outside is closed, and stays in place.
        """
        client = self._release_sync_client()
        if client and hasattr(client, 'close'):
            client.close()
        # AsyncOpenAI.close() is a coroutine and cannot be awaited here; calling
        # it only produced a never-awaited coroutine. Drop the clients of every
        # loop so none is reused after close (use ``aclose()`` for async teardown).
        self._drop_async_clients()

    def _release_sync_client(self):
        """Drop the sync client if it was made here; one put in from outside is returned, to close it."""
        with self._async_client_lock:
            client, (built, _), self._sync_built = self._sync_client, self._sync_built, (None, None)
            if client is not built:
                return client
            self._sync_client = None

    def _drop_async_clients(self):
        with self._async_client_lock:
            self._async_client = self._async_client_loop = None
            self._async_built = (None, None)
            for loop in list(self.__dict__.pop("_async_loops", ())):
                _clients_of(loop).pop(self, None)

    async def aclose(self):
        """Asynchronously close the OpenAI clients.

        The running loop's async client is closed now; the others are treated as in
        :meth:`close`. As with ``AsyncOpenAI.close()``, a request that another task still runs
        on this loop's client fails: when others may be using it, call :meth:`close`, which
        lets that request end.
        """
        client = self._release_sync_client()
        if client and hasattr(client, 'close'):
            await asyncio.to_thread(client.close)
        running_loop = asyncio.get_running_loop()
        with self._async_client_lock:  # not held while the client closes
            client, bound = self._async_client, self._async_client_loop
            if client is None or (client is self._async_built[0] and bound not in (None, running_loop)):
                client = _clients_of(running_loop).get(self, (None,))[0]
            self._drop_async_clients()
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if close is not None:  # a client put in from outside may have neither
            closing = close()
            if inspect.isawaitable(closing):
                await closing

# Global client instance (similar to main.py pattern)
_global_client = None
_global_client_params = None
_global_client_lock = threading.Lock()

def get_openai_client(api_key: Optional[str] = None, base_url: Optional[str] = None, max_retries: Optional[int] = None) -> OpenAIClient:
    """
    Get or create a global OpenAI client instance.
    
    Args:
        api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        base_url: Custom base URL for API endpoints
        max_retries: Optional number of SDK-level automatic retries for transient
            errors (honours ``Retry-After`` and applies backoff). Defaults to the
            ``OPENAI_MAX_RETRIES`` env var when unset, otherwise the SDK default.
        
    Returns:
        OpenAIClient instance
    """
    global _global_client, _global_client_params
    
    # Normalize parameters for comparison, mirroring OpenAIClient.__init__ so that
    # an explicit argument matching the env-var fallback reuses the cached client.
    normalized_api_key = api_key or os.environ.get("OPENAI_API_KEY")
    normalized_base_url = base_url or _env_base_url()
    normalized_max_retries = max_retries
    if normalized_max_retries is None:
        _env_retries = os.environ.get("OPENAI_MAX_RETRIES")
        if _env_retries is not None:
            try:
                normalized_max_retries = int(_env_retries)
            except (TypeError, ValueError):
                normalized_max_retries = None
    current_params = (normalized_api_key, normalized_base_url, normalized_max_retries, _env_timeout(),
                      _native_flag())
    
    # Thread-safe client creation
    with _global_client_lock:
        # Only create new client if parameters changed or first time
        if _global_client is None or _global_client_params != current_params:
            _global_client = OpenAIClient(api_key=api_key, base_url=base_url, max_retries=max_retries)
            _global_client_params = current_params
        return _global_client


# Preserve wildcard exports while loading Pydantic on explicit use.
__all__ = [name for name in globals() if not name.startswith("_")] + ["BaseModel", "ConfigDict"]
