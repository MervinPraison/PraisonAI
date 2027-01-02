"""Lightweight, thread-safe Tier 1 LLM provider registry.

Allows custom LLM providers to be registered in core ``praisonaiagents`` (and
mirrored from Tier 3 ``praisonai.llm.registry``) so ``Agent`` can resolve
``"provider/model"`` strings without Tier 1 ever importing ``praisonai``.

Stdlib-only at import time to keep package startup fast.
"""

import asyncio
import inspect
import json
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union

ProviderClass = Type[Any]
ProviderFactory = Callable[[str, Optional[Dict[str, Any]]], Any]
ProviderType = Union[ProviderClass, ProviderFactory]

_lock = threading.RLock()
_providers: Dict[str, ProviderType] = {}
_aliases: Dict[str, str] = {}


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Provider name must be a non-empty string.")
    return name.strip().lower()


def register_llm_provider(
    name: str,
    provider: ProviderType,
    *,
    override: bool = False,
    aliases: Optional[Sequence[str]] = None,
) -> None:
    """Register a custom LLM provider class or factory under ``name``.

    Args:
        name: Provider prefix (case-insensitive), e.g. ``"cloudflare"``.
        provider: Class or factory called as ``provider(model_id, config)``.
        override: If True, replace an existing registration with the same name.
        aliases: Optional alternate prefixes resolving to ``name``.
    """
    key = _normalize_name(name)
    norm_aliases = [_normalize_name(a) for a in (aliases or ())]

    with _lock:
        if not override:
            if key in _providers or key in _aliases:
                raise ValueError(
                    f"Provider '{name}' is already registered. "
                    "Use override=True to replace it."
                )
            for alias_raw, alias_key in zip(aliases or (), norm_aliases):
                if alias_key in _providers or alias_key in _aliases:
                    raise ValueError(
                        f"Alias '{alias_raw}' is already registered. "
                        "Use override=True to replace it."
                    )
        else:
            _unregister_unlocked(key)
            for alias_key in norm_aliases:
                _unregister_unlocked(alias_key)

        _providers[key] = provider
        for alias_key in norm_aliases:
            if alias_key != key:
                _aliases[alias_key] = key


def _unregister_unlocked(key: str) -> bool:
    if key in _aliases:
        del _aliases[key]
        return True
    if key in _providers:
        del _providers[key]
        stale = [alias for alias, target in _aliases.items() if target == key]
        for alias in stale:
            del _aliases[alias]
        return True
    return False


def unregister_llm_provider(name: str) -> bool:
    """Unregister a provider (or alias) by name. Returns True if removed."""
    key = _normalize_name(name)
    with _lock:
        return _unregister_unlocked(key)


def get_llm_provider(name: str) -> Optional[ProviderType]:
    """Return the registered provider class/factory for ``name``, or None."""
    if not isinstance(name, str) or not name.strip():
        return None
    key = name.strip().lower()
    with _lock:
        canonical = _aliases.get(key, key)
        return _providers.get(canonical)


def has_llm_provider(name: str) -> bool:
    """Return True if ``name`` (or alias) is registered."""
    return get_llm_provider(name) is not None


def list_llm_providers() -> List[str]:
    """Return canonical names of all registered providers."""
    with _lock:
        return list(_providers.keys())


def resolve_llm_provider(
    model_name: str,
    config: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    """Instantiate a registered provider matching ``"provider/model"``, or None.

    Returns ``None`` if ``model_name`` has no ``"/"`` prefix or if no provider
    is registered under that prefix. Instantiation happens outside the registry
    lock so provider constructors cannot deadlock.
    """
    if not isinstance(model_name, str) or "/" not in model_name:
        return None
    provider_name, model_id = model_name.split("/", 1)
    factory = get_llm_provider(provider_name)
    if factory is None:
        return None
    return factory(model_id, config)


def clear_llm_providers() -> None:
    """Clear all registered LLM providers and aliases."""
    with _lock:
        _providers.clear()
        _aliases.clear()


_reset_provider_registry = clear_llm_providers


def _extract_response_text(response: Any) -> str:
    """Extract assistant text from a string or OpenAI/LiteLLM-shaped response."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if choices:
        first = choices[0]
        msg = first.get("message") if isinstance(first, dict) else getattr(first, "message", None)
        if msg is not None:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if content is not None:
                return str(content)
    return str(response)


def _build_chat_messages(
    prompt: Any,
    system_prompt: Optional[str],
    chat_history: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": prompt})
    return messages


def _format_context_prefix(
    system_prompt: Optional[str],
    chat_history: Optional[List[Dict[str, Any]]],
) -> List[str]:
    parts: List[str] = []
    if system_prompt:
        parts.append(f"System: {system_prompt}")
    if chat_history:
        for msg in chat_history:
            role = str(msg.get("role", "user")).capitalize()
            content = msg.get("content") or ""
            if content:
                parts.append(f"{role}: {content}")
    return parts


def _format_generate_input(
    prompt: Any,
    system_prompt: Optional[str],
    chat_history: Optional[List[Dict[str, Any]]],
) -> Any:
    if not system_prompt and not chat_history:
        return prompt
    parts = _format_context_prefix(system_prompt, chat_history)
    if isinstance(prompt, list):
        if not parts:
            return list(prompt)
        return [{"type": "text", "text": "\n\n".join(parts)}, *prompt]
    if not isinstance(prompt, str):
        return prompt
    parts.append(f"User: {prompt}")
    return "\n\n".join(parts)


def _bind_generate_prompt(
    params: Any,
    value: Any,
    call_kwargs: Dict[str, Any],
    *,
    reserved: tuple = ("system_prompt", "chat_history", "messages"),
) -> tuple:
    first = next(iter(params.items()), None)
    if first is not None:
        first_name, first_param = first
        if first_name not in call_kwargs and first_param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return (value,), call_kwargs
    if "prompt" in params and params["prompt"].kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        call_kwargs["prompt"] = value
        return (), call_kwargs
    req_kw = [
        name
        for name, p in params.items()
        if name not in reserved
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and p.default is inspect.Parameter.empty
    ]
    if len(req_kw) == 1:
        call_kwargs[req_kw[0]] = value
        return (), call_kwargs
    return (value,), call_kwargs


def _prepare_generate_call(
    fn: Callable[..., Any],
    prompt: Any,
    system_prompt: Optional[str],
    chat_history: Optional[List[Dict[str, Any]]],
) -> tuple:
    """Build ``(args, kwargs)`` for ``generate`` / ``generate_async`` preserving
    ``system_prompt`` and ``chat_history`` without passing unexpected kwargs."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return (_format_generate_input(prompt, system_prompt, chat_history),), {}

    has_messages = "messages" in params
    has_system = "system_prompt" in params
    has_history = "chat_history" in params
    if has_messages and not has_system and not has_history:
        messages = _build_chat_messages(prompt, system_prompt, chat_history)
        call_kwargs: Dict[str, Any] = {"messages": messages}
        req_pos = [
            p
            for name, p in params.items()
            if name != "messages"
            and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
        ]
        if req_pos:
            first_name = next(iter(params), None)
            if first_name != "messages":
                return (prompt,), call_kwargs
            if req_pos[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
                call_kwargs[req_pos[0].name] = prompt
                return (), call_kwargs
            return (prompt,), call_kwargs
        req_kw = [
            name
            for name, p in params.items()
            if name != "messages"
            and p.kind is inspect.Parameter.KEYWORD_ONLY
            and p.default is inspect.Parameter.empty
        ]
        if len(req_kw) == 1:
            call_kwargs[req_kw[0]] = prompt
        return (), call_kwargs
    if has_system or has_history:
        call_kwargs = {}
        if has_system:
            call_kwargs["system_prompt"] = system_prompt
        if has_history:
            call_kwargs["chat_history"] = chat_history
        formatted = (
            _format_generate_input(
                prompt,
                None if has_system else system_prompt,
                None if has_history else chat_history,
            )
            if (system_prompt and not has_system) or (chat_history and not has_history)
            else prompt
        )
        return _bind_generate_prompt(params, formatted, call_kwargs)
    return _bind_generate_prompt(
        params, _format_generate_input(prompt, system_prompt, chat_history), {}
    )


_OPENAI_COMPLETION_PASSTHROUGH = (
    "temperature",
    "max_tokens",
    "top_p",
    "stop",
    "seed",
    "tool_choice",
    "response_format",
    "frequency_penalty",
    "presence_penalty",
    "parallel_tool_calls",
)


def _format_openai_tools(tools: Any) -> Optional[List[Dict[str, Any]]]:
    if not tools:
        return None
    formatted: List[Dict[str, Any]] = []
    build_tool_definition = None

    def _collect(item: Any) -> None:
        nonlocal build_tool_definition
        if item is None:
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                _collect(sub)
            return
        if not inspect.isclass(item) and callable(getattr(item, "to_openai_tool", None)):
            converted = item.to_openai_tool()
            if converted is not None and converted is not item:
                _collect(converted)
                return
        if isinstance(item, dict):
            if item.get("type") == "function" and isinstance(item.get("function"), dict):
                formatted.append(item)
            elif "name" in item:
                formatted.append({"type": "function", "function": item})
            return
        if build_tool_definition is None:
            from ..tools.schema import build_tool_definition as _build
            build_tool_definition = _build
        defn = build_tool_definition(item)
        if isinstance(defn, dict):
            formatted.append(defn)

    for tool in tools:
        _collect(tool)
    return formatted or None


def _extract_openai_call_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    call_kwargs: Dict[str, Any] = {}
    for key in _OPENAI_COMPLETION_PASSTHROUGH:
        val = kwargs.get(key)
        if val is not None:
            call_kwargs[key] = val
    tools = _format_openai_tools(kwargs.get("tools"))
    if tools:
        call_kwargs["tools"] = tools
    return call_kwargs


def _extract_choice_message(response: Any) -> Any:
    if response is None:
        return None
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if not choices:
        return None
    first = choices[0]
    return first.get("message") if isinstance(first, dict) else getattr(first, "message", None)


def _normalize_tool_calls(tool_calls: Any) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for idx, tc in enumerate(tool_calls or ()):
        if isinstance(tc, dict):
            tc_id = tc.get("id") or f"call_{idx}"
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            arguments = fn.get("arguments", "{}")
        else:
            tc_id = getattr(tc, "id", None) or f"call_{idx}"
            fn = getattr(tc, "function", None)
            name = getattr(fn, "name", "") if fn is not None else ""
            arguments = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        normalized.append({
            "id": tc_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        })
    return normalized


def _parse_tool_args(raw_args: str) -> tuple:
    """Parse JSON tool arguments, returning ``(args_dict, error_message)``."""
    if not raw_args:
        return {}, None
    try:
        parsed = json.loads(raw_args)
    except (ValueError, TypeError) as err:
        return None, str(err)
    return (parsed if isinstance(parsed, dict) else {"value": parsed}), None


def _serialize_tool_output(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result)
    except (TypeError, ValueError):
        return str(result)


class _RegisteredProviderAdapter:
    """Thin adapter exposing ``get_response`` / ``get_response_async`` for Agent."""

    def __init__(self, target: Any, model_name: str, *, mode: str, provider: Any = None):
        self._target = target
        self._mode = mode  # "response" | "openai_client" | "generate"
        self.provider = provider if provider is not None else target
        self.model = model_name
        self._model_id = (
            getattr(self.provider, "model_id", None)
            or (model_name.split("/", 1)[1] if "/" in model_name else model_name)
        )

    def get_response(
        self,
        prompt: Any = "",
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Any:
        if self._mode == "response":
            sync_fn = getattr(self._target, "get_response", None)
            if callable(sync_fn):
                return sync_fn(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    **kwargs,
                )
            async_fn = getattr(self._target, "get_response_async", None)
            if callable(async_fn):
                from ..utils.async_bridge import run_coroutine_from_any_context
                return run_coroutine_from_any_context(
                    async_fn(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        chat_history=chat_history,
                        **kwargs,
                    )
                )
        elif self._mode == "openai_client":
            messages = _build_chat_messages(prompt, system_prompt, chat_history)
            call_kwargs = _extract_openai_call_kwargs(kwargs)
            execute_tool_fn = kwargs.get("execute_tool_fn")
            max_iter = max(1, int(kwargs.get("max_iterations") or kwargs.get("max_iter") or 10))
            result = None
            for _ in range(max_iter):
                result = self._target.chat.completions.create(
                    model=self._model_id,
                    messages=messages,
                    **call_kwargs,
                )
                if inspect.isawaitable(result):
                    from ..utils.async_bridge import run_coroutine_from_any_context
                    result = run_coroutine_from_any_context(result)
                msg = _extract_choice_message(result)
                raw_tcs = (
                    msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
                ) if msg is not None else None
                if not raw_tcs or not callable(execute_tool_fn):
                    return _extract_response_text(result)
                tool_calls = _normalize_tool_calls(raw_tcs)
                content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
                messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    args, parse_err = _parse_tool_args(tc["function"]["arguments"])
                    if parse_err is not None:
                        content_str = json.dumps(
                            {"error": f"Invalid JSON arguments for tool '{name}': {parse_err}"}
                        )
                    else:
                        try:
                            tool_out = execute_tool_fn(name, args)
                            if inspect.isawaitable(tool_out):
                                from ..utils.async_bridge import run_coroutine_from_any_context
                                tool_out = run_coroutine_from_any_context(tool_out)
                            content_str = _serialize_tool_output(tool_out)
                        except Exception as exc:
                            content_str = json.dumps({"error": str(exc)})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": name,
                        "content": content_str,
                    })
            final_kwargs = {
                k: v
                for k, v in call_kwargs.items()
                if k not in ("tools", "tool_choice", "parallel_tool_calls")
            }
            final_result = self._target.chat.completions.create(
                model=self._model_id,
                messages=messages,
                **final_kwargs,
            )
            if inspect.isawaitable(final_result):
                from ..utils.async_bridge import run_coroutine_from_any_context
                final_result = run_coroutine_from_any_context(final_result)
            return _extract_response_text(final_result)
        elif self._mode == "generate":
            gen_fn = getattr(self._target, "generate", None)
            if callable(gen_fn):
                args, call_kwargs = _prepare_generate_call(gen_fn, prompt, system_prompt, chat_history)
                return _extract_response_text(gen_fn(*args, **call_kwargs))
            agen_fn = getattr(self._target, "generate_async", None)
            if callable(agen_fn):
                from ..utils.async_bridge import run_coroutine_from_any_context
                args, call_kwargs = _prepare_generate_call(agen_fn, prompt, system_prompt, chat_history)
                return _extract_response_text(run_coroutine_from_any_context(agen_fn(*args, **call_kwargs)))
        raise AttributeError(
            f"Registered provider {type(self.provider).__name__!r} has no callable response method."
        )

    async def get_response_async(
        self,
        prompt: Any = "",
        system_prompt: Optional[str] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> Any:
        if self._mode == "response":
            async_fn = getattr(self._target, "get_response_async", None)
            if callable(async_fn):
                return await async_fn(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    **kwargs,
                )
            sync_fn = getattr(self._target, "get_response", None)
            if callable(sync_fn):
                return await asyncio.to_thread(
                    sync_fn,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    chat_history=chat_history,
                    **kwargs,
                )
        elif self._mode == "openai_client":
            messages = _build_chat_messages(prompt, system_prompt, chat_history)
            call_kwargs = _extract_openai_call_kwargs(kwargs)
            execute_tool_fn = kwargs.get("execute_tool_fn")
            max_iter = max(1, int(kwargs.get("max_iterations") or kwargs.get("max_iter") or 10))
            create = self._target.chat.completions.create
            result = None
            for _ in range(max_iter):
                if inspect.iscoroutinefunction(create):
                    result = await create(model=self._model_id, messages=messages, **call_kwargs)
                else:
                    result = await asyncio.to_thread(
                        create, model=self._model_id, messages=messages, **call_kwargs
                    )
                    if inspect.isawaitable(result):
                        result = await result
                msg = _extract_choice_message(result)
                raw_tcs = (
                    msg.get("tool_calls") if isinstance(msg, dict) else getattr(msg, "tool_calls", None)
                ) if msg is not None else None
                if not raw_tcs or not callable(execute_tool_fn):
                    return _extract_response_text(result)
                tool_calls = _normalize_tool_calls(raw_tcs)
                content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
                messages.append({"role": "assistant", "content": content or "", "tool_calls": tool_calls})
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    args, parse_err = _parse_tool_args(tc["function"]["arguments"])
                    if parse_err is not None:
                        content_str = json.dumps(
                            {"error": f"Invalid JSON arguments for tool '{name}': {parse_err}"}
                        )
                    else:
                        try:
                            if inspect.iscoroutinefunction(execute_tool_fn):
                                tool_out = await execute_tool_fn(name, args)
                            else:
                                tool_out = await asyncio.to_thread(execute_tool_fn, name, args)
                                if inspect.isawaitable(tool_out):
                                    tool_out = await tool_out
                            content_str = _serialize_tool_output(tool_out)
                        except Exception as exc:
                            content_str = json.dumps({"error": str(exc)})
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": name,
                        "content": content_str,
                    })
            final_kwargs = {
                k: v
                for k, v in call_kwargs.items()
                if k not in ("tools", "tool_choice", "parallel_tool_calls")
            }
            if inspect.iscoroutinefunction(create):
                final_result = await create(
                    model=self._model_id, messages=messages, **final_kwargs
                )
            else:
                final_result = await asyncio.to_thread(
                    create, model=self._model_id, messages=messages, **final_kwargs
                )
                if inspect.isawaitable(final_result):
                    final_result = await final_result
            return _extract_response_text(final_result)
        elif self._mode == "generate":
            agen_fn = getattr(self._target, "generate_async", None)
            if callable(agen_fn):
                args, call_kwargs = _prepare_generate_call(agen_fn, prompt, system_prompt, chat_history)
                return _extract_response_text(await agen_fn(*args, **call_kwargs))
            gen_fn = getattr(self._target, "generate", None)
            if callable(gen_fn):
                args, call_kwargs = _prepare_generate_call(gen_fn, prompt, system_prompt, chat_history)
                return _extract_response_text(await asyncio.to_thread(gen_fn, *args, **call_kwargs))
        raise AttributeError(
            f"Registered provider {type(self.provider).__name__!r} has no callable async response method."
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def _adapt_target(target: Any, model_name: str, provider: Any) -> Optional[Any]:
    has_sync = callable(getattr(target, "get_response", None))
    has_async = callable(getattr(target, "get_response_async", None))
    if has_sync and has_async:
        if not hasattr(target, "model"):
            try:
                setattr(target, "model", model_name)
            except (AttributeError, TypeError):
                return _RegisteredProviderAdapter(target, model_name, mode="response", provider=provider)
        return target
    if has_sync or has_async:
        return _RegisteredProviderAdapter(target, model_name, mode="response", provider=provider)

    chat_api = getattr(target, "chat", None)
    completions = getattr(chat_api, "completions", None) if chat_api is not None else None
    if completions is not None and callable(getattr(completions, "create", None)):
        return _RegisteredProviderAdapter(target, model_name, mode="openai_client", provider=provider)

    if callable(getattr(target, "generate", None)) or callable(getattr(target, "generate_async", None)):
        return _RegisteredProviderAdapter(target, model_name, mode="generate", provider=provider)

    return None


def adapt_registered_provider(provider: Any, model_name: str) -> Optional[Any]:
    """Adapt a resolved custom provider instance for ``Agent._ensure_llm_instance``.

    Supports providers exposing ``get_response``/``get_response_async``,
    ``get_client()``, or ``generate``/``generate_async``. Returns ``None`` when
    the provider exposes none of these surfaces.
    """
    if provider is None:
        return None
    adapted = _adapt_target(provider, model_name, provider)
    if adapted is not None:
        return adapted
    get_client = getattr(provider, "get_client", None)
    if callable(get_client):
        client = get_client()
        if client is not None:
            return _adapt_target(client, model_name, provider)
    return None


_INTERNAL_AGENT_LLM_KEYS = (
    "model",
    "failover_manager",
    "metrics",
    "max_iter",
    "web_search",
    "web_fetch",
    "prompt_caching",
    "claude_memory",
)


def resolve_adapted_llm_provider(
    model_name: Any,
    params: Optional[Dict[str, Any]] = None,
) -> Optional[Any]:
    """Resolve and adapt a registered ``"provider/model"`` for Agent call sites.

    Shared by ``Agent._ensure_llm_instance``, ``Agent._fallback_llm_for``, and
    ``Agent.switch_model`` so registered providers work uniformly on initial
    construction, per-turn overrides/fallbacks, and runtime model switches.
    """
    if not isinstance(model_name, str) or "/" not in model_name:
        return None
    provider_config = (
        {
            k: v
            for k, v in (params or {}).items()
            if k not in _INTERNAL_AGENT_LLM_KEYS and v is not None
        }
        or None
    )
    registered = resolve_llm_provider(model_name, provider_config)
    if registered is None:
        return None
    return adapt_registered_provider(registered, model_name)
