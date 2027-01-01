"""Model-name → provider-id resolution.

Maps a bare model name (e.g. ``claude-sonnet-4-6``, ``llama-3.1-70b``) to its
canonical provider id (``anthropic``, ``groq``, ...). This is the single source
of truth for provider inference so callers no longer hand-code a 3-branch
``if/elif`` that silently ignores every other vendor.

Third parties add a vendor by publishing an entry point under the
``praisonaiagents.model_providers`` group. Each entry point loads a callable
``(model_name_lowercased: str) -> bool``; the entry-point *name* is the provider
id returned on a match. Registered matchers take precedence over the built-ins,
so a plugin can also override built-in detection.
"""

from __future__ import annotations

import os
from threading import RLock
from typing import Callable, Dict, Optional, Tuple

# Built-in model-name → provider matchers. Kept intentionally small and data
# driven; extend via the entry-point group rather than editing callers.
_BUILTINS: Dict[str, Callable[[str], bool]] = {
    # ``claude`` is matched as a substring so cloud-vendored forms
    # (``us.anthropic.claude-3-5-sonnet``, ``anthropic.claude-...``) still
    # resolve, preserving the pre-refactor behaviour that keyed off
    # ``'claude' in model``.
    "anthropic": lambda m: "claude" in m,
    "openai": lambda m: m.startswith(("gpt-", "o1-", "o3-", "o4-", "chatgpt-")),
    "google": lambda m: m.startswith(("gemini-", "gemma-")),
    "groq": lambda m: m.startswith(("llama-", "mixtral-", "gemma2-")) and "groq" in m,
    "cohere": lambda m: m.startswith(("command-", "c4ai-")),
    "mistral": lambda m: m.startswith(("mistral-", "codestral-", "open-mistral-", "open-mixtral-")),
    "ollama": lambda m: m.startswith("ollama/"),
    "deepseek": lambda m: m.startswith("deepseek-"),
    "xai": lambda m: m.startswith("grok-"),
    "perplexity": lambda m: m.startswith(("pplx-", "sonar-")),
}


# Substring predicates from the caller chain that predates this module, in its
# original order, and applied only after every provider-specific matcher
# (built-in or entry point) has declined. They keep the aliases that chain
# accepted resolving: ``custom-gpt-4o`` -> ``openai``, ``my-anthropic-proxy`` ->
# ``anthropic``, ``google-vertex-gemini`` -> ``google``, ``llama-3.1-70b`` ->
# ``meta``. A name a real provider matcher recognises (``gemini-openai-bridge``)
# still wins, so this tail cannot override routing for a known vendor.
_LEGACY_FAMILY_MATCHERS: Tuple[Tuple[str, Callable[[str], bool]], ...] = (
    ("anthropic", lambda m: "anthropic" in m),
    ("openai", lambda m: "gpt" in m or "openai" in m),
    ("google", lambda m: "gemini" in m or "google" in m),
    ("meta", lambda m: "llama" in m),
)


# Closed-weights model families that no local runtime can serve. Used to stop a
# local ``base_url`` (an OpenAI-compatible proxy on :11434, say) from being read
# as "this is an Ollama model".
#
# Open-weights families are deliberately ABSENT -- gemma, llama, mistral, qwen,
# deepseek and phi are all routinely served by Ollama, so they must stay
# eligible for URL-based local detection. That is why this is a separate, much
# narrower predicate than ``resolve_provider``: the latter maps ``gemma-`` to
# "google" and ``mistral-`` to "mistral", which is correct for provider routing
# and wrong for deciding whether a model could be running locally.
HOSTED_ONLY_PREFIXES = ("gpt-", "o1-", "o3-", "o4-", "chatgpt-", "claude", "gemini-")


def is_hosted_only_model(model_name: str) -> bool:
    """True if ``model_name`` names a closed-weights model no local server hosts.

    Every route segment is tested, so single-prefix (``openai/gpt-4o``), nested
    (``openrouter/openai/gpt-4o``, ``openrouter/anthropic/claude-*``) and
    vendor-qualified (``bedrock/anthropic.claude-*``, ``us.anthropic.claude-*``)
    forms all resolve to the hosted family they name -- mirroring the substring
    fallback that ``_detect_provider`` uses for the same routed models. An
    open-weights model reached over the OpenAI-compatible route
    (``openai/qwen3:0.6b``) is not hosted-only and keeps its local treatment,
    because the prefixes tested are themselves closed-weights families no local
    runtime serves.
    """
    if not model_name:
        return False
    lower = model_name.lower()
    # Split on both route ("/") and vendor-qualifier (".") boundaries so a
    # family name anywhere in the path is seen: bedrock/anthropic.claude-3 ->
    # ["bedrock", "anthropic", "claude-3"].
    for segment in lower.replace(".", "/").split("/"):
        if segment.startswith(HOSTED_ONLY_PREFIXES):
            return True
    return False


# Canonical default OpenAI model across core SDK entry points (Agent,
# OpenAIClient, UnifiedLLMDispatcher, and internal auxiliary calls).
DEFAULT_MODEL = "gpt-6-luna"

# The small helper model used for internal auxiliary calls -- memory quality
# scoring, context compaction, session titling, workflow routing. Historically
# about a dozen sites resolved this from OPENAI_MODEL_NAME while about twenty
# more hardcoded the same string, so half of them could not be pointed anywhere
# else. That, not the endpoint, is what blocks running fully locally: litellm and
# the openai SDK both honour OPENAI_BASE_URL, so those sites do reach a local
# server -- and then ask it for a model no local server serves.
DEFAULT_AUXILIARY_MODEL = DEFAULT_MODEL


def default_auxiliary_model(explicit: Optional[str] = None) -> str:
    """Resolve the model to use for an internal auxiliary LLM call.

    Precedence: an explicit argument, then PRAISONAI_AUXILIARY_MODEL, then
    OPENAI_MODEL_NAME, then DEFAULT_AUXILIARY_MODEL.

    PRAISONAI_AUXILIARY_MODEL exists because a local setup often wants a
    *smaller* model for helper calls than for the agent itself -- pointing
    OPENAI_MODEL_NAME at a 70B local model should not make every internal
    summarisation call use it.
    """
    if explicit:
        return explicit
    import os
    for var in ("PRAISONAI_AUXILIARY_MODEL", "OPENAI_MODEL_NAME"):
        value = (os.environ.get(var) or "").strip()
        if value:
            return value
    return DEFAULT_AUXILIARY_MODEL


# NVIDIA NIM (build.nvidia.com / local NIM containers). NIM catalog ids already
# start with ``nvidia/`` but litellm's provider prefix is ``nvidia_nim/``, so
# ``nvidia/<model>`` is rewritten. Short aliases map to catalog slugs verified
# against ``GET https://integrate.api.nvidia.com/v1/models`` on 2026-10-15.
NVIDIA_NIM_ALIASES = {
    "nemotron-super": "nemotron-3-super-120b-a12b",
    "nemotron-nano": "nemotron-nano-3-30b-a3b",
    "nemotron-ultra": "nemotron-3-ultra-550b-a55b",
}


def require_local_server_address(params: dict) -> None:
    """Raise when a request for a self-hosted server does not say where it runs.

    litellm sends such a request to api.openai.com. The address counts wherever
    litellm looks for it: the call, its settings or the environment.
    """
    model = str(params.get("model") or "")
    provider = model.split("/", 1)[0]
    if provider not in ("hosted_vllm", "lm_studio") or params.get("base_url") or params.get("api_base"):
        return
    import litellm
    _, routed_to, _, address = litellm.get_llm_provider(model=model)
    # A LiteLLM proxy that is on for every model serves this one too.
    if routed_to != provider or address or litellm.api_base:
        return
    if provider == "lm_studio" and (os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")):
        return
    raise ValueError(
        f"{model} runs on your own server, but no address is set. "
        f"Pass base_url= or set {provider.upper()}_API_BASE."
    )


def to_litellm_nvidia_nim(model: str) -> Optional[str]:
    """Map a user-facing ``nvidia/...`` id to litellm's ``nvidia_nim/...`` route.

    ``nvidia/<x>`` -> ``nvidia_nim/nvidia/<x>`` (aliases expanded) and
    ``nvidia/<publisher>/<x>`` -> ``nvidia_nim/<publisher>/<x>``. Anything else,
    including an already-routed ``nvidia_nim/...``, returns None.
    """
    if not isinstance(model, str) or not model.lower().startswith("nvidia/"):
        return None
    rest = model[len("nvidia/"):]
    if not rest:
        return None
    if "/" in rest:
        return f"nvidia_nim/{rest}"
    rest = NVIDIA_NIM_ALIASES.get(rest.lower(), rest)
    return f"nvidia_nim/nvidia/{rest}"


_entry_points_cache: Optional[tuple] = None
_entry_points_lock = RLock()
_discovering_entry_points = False


def _reset_entry_point_discovery_after_fork() -> None:
    """Leave inherited metadata usable without waiting on a vanished thread."""
    global _entry_points_lock, _discovering_entry_points
    _entry_points_lock = RLock()
    _discovering_entry_points = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_entry_point_discovery_after_fork)


def _discover_entry_points() -> Optional[tuple]:
    """Scan provider metadata without loading plugins, or return None on failure."""
    try:
        from importlib.metadata import entry_points

        try:
            return tuple(entry_points(group="praisonaiagents.model_providers"))
        except TypeError:
            # Older metadata implementations return a mapping without the group kwarg.
            return tuple(entry_points().get("praisonaiagents.model_providers", ()))
    except Exception:
        return None


def _provider_entry_points() -> tuple:
    """Reuse successful metadata discovery and retry a failed scan on the next call."""
    global _entry_points_cache, _discovering_entry_points
    if _entry_points_cache is not None:
        return _entry_points_cache
    with _entry_points_lock:
        if _discovering_entry_points:
            # A custom metadata finder can re-enter provider resolution on this thread.
            return ()
        if _entry_points_cache is None:
            _discovering_entry_points = True
            try:
                _entry_points_cache = _discover_entry_points()
            finally:
                _discovering_entry_points = False
        return _entry_points_cache or ()


def _entry_point_matchers():
    """Yield (provider_id, matcher) pairs only as the resolver needs them."""
    for ep in _provider_entry_points():
        try:
            matcher = ep.load()
        except Exception:
            continue
        yield ep.name, matcher


def resolve_provider(model_name: str) -> Optional[str]:
    """Return the canonical provider id for ``model_name``, or None.

    Precedence:
      1. Explicit litellm-style prefix wins (``openai/gpt-4o`` -> ``openai``).
      2. Entry-point registered matchers (third-party vendors / overrides).
      3. Built-in matchers.
    """
    if not model_name:
        return None

    # 1. Explicit provider prefix.
    if "/" in model_name:
        return model_name.split("/", 1)[0].lower()

    lower = model_name.lower()

    # 2. Third-party / override matchers.
    for provider, matcher in _entry_point_matchers():
        try:
            if matcher(lower):
                return provider
        except Exception:
            continue

    # 3. Built-ins.
    for provider, matcher in _BUILTINS.items():
        if matcher(lower):
            return provider

    return None


# Providers whose bare hosted family names OpenAI never serves -> LiteLLM prefix.
_OWN_PROVIDER_PREFIX = {"anthropic": "anthropic/", "google": "gemini/"}


def own_provider_model_name(model):
    """``claude-...`` -> ``anthropic/claude-...``, ``gemini-...`` -> ``gemini/gemini-...``.

    For an agent without ``base_url=``: such a bare name would otherwise be sent
    to OpenAI. Everything else is returned unchanged, also when
    ``OPENAI_BASE_URL`` (or ``OPENAI_API_BASE``) names another server, because
    OpenAI-compatible gateways take bare Claude and Gemini names.
    """
    if not isinstance(model, str) or "/" in model or "@" in model:
        return model
    lower = model.lower()
    # Narrow to bare hosted Claude/Gemini names before consulting resolve_provider
    # (which also matches Bedrock/proxy forms like ``us.anthropic.claude-...`` and
    # open-weights ``gemma-...``) and avoid entry-point discovery on default OpenAI names.
    if not lower.startswith(("claude-", "gemini-")):
        return model
    prefix = _OWN_PROVIDER_PREFIX.get(resolve_provider(model))
    if not prefix:
        return model
    from .openai_client import _env_base_url, _is_openai_url
    return prefix + model if _is_openai_url(_env_base_url()) else model


def is_direct_openai_model(model: Optional[str]) -> bool:
    """True for a bare OpenAI model name served directly by ``OpenAIClient``."""
    return (
        isinstance(model, str)
        and bool(model)
        and "/" not in model
        and resolve_provider(model) == "openai"
    )


def names_own_route(settings) -> bool:
    """True when LLM settings name an endpoint, sign-in or provider of their own."""
    return any(settings.get(key) for key in ('auth', 'base_url', 'api_base', 'provider', 'custom_llm_provider'))


def qualify_model_for_route(model, *, base_url=None, auth=None, settings=None):
    """Qualify a bare model name with its provider unless an own route is given.

    When ``base_url``, ``auth``, or ``settings`` (via :func:`names_own_route`)
    names an endpoint, sign-in, or provider of its own, ``model`` is returned
    as given; otherwise delegates to :func:`own_provider_model_name`.
    """
    if base_url or auth or (settings and names_own_route(settings)):
        return model
    return own_provider_model_name(model)


def _resolve_agent_provider(model_name: str) -> Optional[str]:
    """Resolve Agent runtime keys, preserving its explicit prefixes and aliases."""
    if "/" in model_name:
        return model_name.split("/", 1)[0]

    provider = resolve_provider(model_name)
    if provider is not None:
        return provider

    lower = model_name.lower()
    for provider, matcher in _LEGACY_FAMILY_MATCHERS:
        if matcher(lower):
            return provider

    return None
