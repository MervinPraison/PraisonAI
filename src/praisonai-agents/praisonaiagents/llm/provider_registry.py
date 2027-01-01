"""Lightweight, thread-safe Tier 1 LLM provider registry.

Allows custom LLM providers to be registered in core ``praisonaiagents`` (and
mirrored from Tier 3 ``praisonai.llm.registry``) so ``Agent`` can resolve
``"provider/model"`` strings without Tier 1 ever importing ``praisonai``.

Stdlib-only at import time to keep package startup fast.
"""

import asyncio
import inspect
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
            result = self._target.chat.completions.create(
                model=self._model_id,
                messages=messages,
            )
            if inspect.isawaitable(result):
                from ..utils.async_bridge import run_coroutine_from_any_context
                result = run_coroutine_from_any_context(result)
            return _extract_response_text(result)
        elif self._mode == "generate":
            gen_fn = getattr(self._target, "generate", None)
            if callable(gen_fn):
                return _extract_response_text(gen_fn(prompt))
            agen_fn = getattr(self._target, "generate_async", None)
            if callable(agen_fn):
                from ..utils.async_bridge import run_coroutine_from_any_context
                return _extract_response_text(run_coroutine_from_any_context(agen_fn(prompt)))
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
            create = self._target.chat.completions.create
            if inspect.iscoroutinefunction(create):
                result = await create(model=self._model_id, messages=messages)
            else:
                result = await asyncio.to_thread(create, model=self._model_id, messages=messages)
                if inspect.isawaitable(result):
                    result = await result
            return _extract_response_text(result)
        elif self._mode == "generate":
            agen_fn = getattr(self._target, "generate_async", None)
            if callable(agen_fn):
                return _extract_response_text(await agen_fn(prompt))
            gen_fn = getattr(self._target, "generate", None)
            if callable(gen_fn):
                return _extract_response_text(await asyncio.to_thread(gen_fn, prompt))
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
