"""
Model catalogue for discovering and validating LLM models.

Provides model metadata, capabilities, and validation with litellm integration
and graceful fallback when litellm is not available.
"""

import os
import re
import json
import time
import difflib
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

from praisonai_code import __version__


@dataclass
class ModelInfo:
    """Model metadata and capabilities."""
    id: str
    provider: str
    description: Optional[str] = None
    max_context: Optional[int] = None
    max_output: Optional[int] = None
    input_cost: Optional[float] = None  # Cost per 1K input tokens
    output_cost: Optional[float] = None  # Cost per 1K output tokens
    supports_tools: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    supports_streaming: bool = True
    notes: Optional[str] = None
    mode: Optional[str] = None  # litellm endpoint mode, e.g. "chat", "responses"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


# Fallback models when litellm is not available
FALLBACK_MODELS = [
    # OpenAI
    ModelInfo(
        id="gpt-6.2-sol",
        provider="openai",
        description="Most capable GPT-6 flagship model, multimodal",
        max_context=400000,
        max_output=128000,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
    ModelInfo(
        id="gpt-6.1-terra",
        provider="openai",
        description="Balanced GPT-6 model for general and coding tasks",
        max_context=400000,
        max_output=128000,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
    ModelInfo(
        id="gpt-6-luna",
        provider="openai",
        description="Fast, affordable GPT-6 model for everyday tasks",
        max_context=400000,
        max_output=128000,
        supports_tools=True,
        supports_vision=True,
    ),

    # Anthropic
    ModelInfo(
        id="claude-sonnet-5-5",
        provider="anthropic",
        description="Balanced high-capability Claude 5.5 model",
        max_context=200000,
        max_output=64000,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
    ModelInfo(
        id="claude-haiku-4-5-20251001",
        provider="anthropic",
        description="Fast and affordable Claude model",
        max_context=200000,
        max_output=64000,
        supports_tools=True,
        supports_vision=True,
    ),
    ModelInfo(
        id="claude-opus-5-5",
        provider="anthropic",
        description="Most capable Claude model for complex tasks",
        max_context=200000,
        max_output=64000,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),

    # Google
    ModelInfo(
        id="gemini-3.8-flash",
        provider="google",
        description="Fast, capable multimodal Gemini model",
        max_context=1048576,
        max_output=65536,
        supports_tools=True,
        supports_vision=True,
        supports_reasoning=True,
    ),
    ModelInfo(
        id="gemini-3.5-flash-lite",
        provider="google",
        description="Lightweight, low-cost multimodal Gemini model",
        max_context=1048576,
        max_output=65536,
        supports_tools=True,
        supports_vision=True,
    ),
    
    # Groq
    ModelInfo(
        id="llama-3.3-70b-versatile",
        provider="groq",
        description="Latest Llama model, very fast",
        max_context=128000,
        max_output=32768,
        supports_tools=True,
    ),
    ModelInfo(
        id="mixtral-8x7b-32768",
        provider="groq",
        description="Fast MoE model",
        max_context=32768,
        max_output=32768,
        supports_tools=True,
    ),
    
    # Ollama (local)
    ModelInfo(
        id="llama3.2",
        provider="ollama",
        description="Local Llama model",
        max_context=128000,
        supports_tools=True,
        notes="Requires Ollama running locally",
    ),
]


# Provider id -> URL where a user can create/find an API key. Used by
# onboarding (`praisonai setup`, `praisonai auth login`) to print a one-line
# "Get your key" hint before prompting for a masked key. Kept small and static;
# providers absent here simply get no hint (never an error).
PROVIDER_KEY_URLS = {
    "openai": "https://platform.openai.com/api-keys",
    "anthropic": "https://console.anthropic.com/settings/keys",
    "google": "https://aistudio.google.com/app/apikey",
    "gemini": "https://aistudio.google.com/app/apikey",
    "groq": "https://console.groq.com/keys",
    "openrouter": "https://openrouter.ai/keys",
    "mistral": "https://console.mistral.ai/api-keys",
    "deepseek": "https://platform.deepseek.com/api_keys",
    "xai": "https://console.x.ai",
    "cohere": "https://dashboard.cohere.com/api-keys",
    "together": "https://api.together.ai/settings/api-keys",
    "perplexity": "https://www.perplexity.ai/settings/api",
    "ollama": "https://ollama.com/download",
}


def key_url_for_provider(provider: str) -> Optional[str]:
    """Return the key-creation URL for a provider, or ``None`` if unknown."""
    if not provider:
        return None
    return PROVIDER_KEY_URLS.get(provider.lower())


# Single data catalogue mapping provider id -> credential env-var(s), a
# representative default model, and the model-id prefix the runtime expects.
# This is the one source of truth for first-run credential auto-detection and
# default-model inference; adding a provider needs a row here, not code changes
# spread across credentials.py / env.py / the setup wizard.
#
# The head of this dict (openai..ollama) preserves the historical ordered
# preference so existing zero-config behaviour is unchanged; providers below it
# are purely additive and backward compatible.
#
# Each row is (env_vars, default_model, prefix):
#   env_vars       - tuple of environment variables that unlock the provider
#   default_model  - representative model used when this provider is the first
#                    detected credential (already provider-prefixed where the
#                    runtime needs it, e.g. ``mistral/mistral-large-latest``)
#   prefix         - model-id prefix that maps a model back to this provider
#                    (empty for OpenAI, whose models are bare, e.g. ``gpt-4o``)
PROVIDER_ENV_CATALOGUE: Dict[str, tuple] = {
    "openai":     (("OPENAI_API_KEY",),               "gpt-6-luna",                           ""),
    "anthropic":  (("ANTHROPIC_API_KEY",),            "anthropic/claude-sonnet-5-5",          "anthropic/"),
    "gemini":     (("GEMINI_API_KEY",),               "gemini/gemini-3.8-flash",              "gemini/"),
    "google":     (("GOOGLE_API_KEY",),               "google/gemini-3.8-flash",              "google/"),
    "groq":       (("GROQ_API_KEY",),                 "groq/llama-3.3-70b-versatile",         "groq/"),
    "cohere":     (("COHERE_API_KEY",),               "cohere/command-r",                     "cohere/"),
    "openrouter": (("OPENROUTER_API_KEY",),           "openrouter/openai/gpt-6-luna",         "openrouter/"),
    "ollama":     (("OLLAMA_HOST",),                  "ollama/llama3.2",                      "ollama/"),
    "mistral":    (("MISTRAL_API_KEY",),              "mistral/mistral-large-latest",         "mistral/"),
    "deepseek":   (("DEEPSEEK_API_KEY",),             "deepseek/deepseek-chat",               "deepseek/"),
    "xai":        (("XAI_API_KEY",),                  "xai/grok-2-latest",                    "xai/"),
    "together":   (("TOGETHER_API_KEY", "TOGETHERAI_API_KEY"), "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo", "together_ai/"),
    "perplexity": (("PERPLEXITYAI_API_KEY",),         "perplexity/sonar",                     "perplexity/"),
    "fireworks":  (("FIREWORKS_API_KEY", "FIREWORKS_AI_API_KEY"), "fireworks_ai/accounts/fireworks/models/llama-v3p3-70b-instruct", "fireworks_ai/"),
}


def discovered_providers() -> List[str]:
    """Return provider ids registered in core beyond the static catalogue.

    Unions providers registered in Python via ``add_provider_adapter`` and
    those published under the ``praisonai.providers`` entry-point group, minus
    the built-in core adapters (``default``/``local``/``claude``/… — not
    user-facing provider ids) and anything already in
    :data:`PROVIDER_ENV_CATALOGUE`. Lazy and failure-tolerant: if core is
    unavailable the CLI simply sees the static catalogue, exactly as before.
    """
    try:
        from praisonaiagents.llm.adapters import list_provider_adapters
    except Exception:
        return []
    builtin = {"default", "local", "ollama", "anthropic", "claude", "gemini"}
    found: List[str] = []
    try:
        for name in list_provider_adapters():
            pid = (name or "").strip().lower()
            if pid and pid not in builtin and pid not in PROVIDER_ENV_CATALOGUE:
                if pid not in found:
                    found.append(pid)
    except Exception:
        return []
    return found


def provider_env_vars() -> tuple:
    """Return every credential env-var declared in the catalogue (deduped).

    Includes the conventional ``<PROVIDER>_API_KEY`` for each discovered
    (Python-registered or entry-point) provider so first-run credential
    auto-detection recognises a key set for a plugin provider, not just the
    static catalogue.
    """
    seen: list = []
    for env_vars, _model, _prefix in PROVIDER_ENV_CATALOGUE.values():
        for var in env_vars:
            if var not in seen:
                seen.append(var)
    for pid in discovered_providers():
        var = f"{pid.upper()}_API_KEY"
        if var not in seen:
            seen.append(var)
    return tuple(seen)


def provider_for_model(model: str) -> Optional[str]:
    """Return the catalogue provider id whose prefix matches ``model``.

    Falls back to ``"openai"`` for bare OpenAI-style ids (``gpt-*``/``o1``/…)
    and ``None`` when no provider can be inferred.
    """
    if not model:
        return None
    m = model.lower()
    # Longest prefix first so e.g. ``gemini/`` wins over an empty OpenAI prefix.
    for provider, (_env, _default, prefix) in sorted(
        PROVIDER_ENV_CATALOGUE.items(), key=lambda kv: len(kv[1][2]), reverse=True
    ):
        if prefix and m.startswith(prefix):
            return provider
    # An explicitly-prefixed discovered (Python-registered / entry-point)
    # provider — ``myprovider/model`` — resolves to its id BEFORE the bare-name
    # fallbacks below. Otherwise a custom prefix that merely starts with a
    # built-in name (``gptlike/…``, ``geminity/…``) would be misattributed to
    # OpenAI/Gemini and have the wrong credential env-var checked.
    if "/" in m:
        prefix = m.split("/", 1)[0]
        if prefix in discovered_providers():
            return prefix
    if m.startswith("claude"):
        return "anthropic"
    if m.startswith("gemini"):
        return "gemini"
    if m.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    return None


def env_vars_for_provider(provider: str) -> tuple:
    """Return the credential env-var(s) for a provider id, or ``()``.

    Falls back to the conventional ``<PROVIDER>_API_KEY`` for discovered
    providers so a plugin provider gets a credential env-var hint and key
    validation like a built-in, without a catalogue edit.
    """
    if not provider:
        return ()
    row = PROVIDER_ENV_CATALOGUE.get(provider.lower())
    if row:
        return row[0]
    if provider.lower() in discovered_providers():
        return (f"{provider.upper()}_API_KEY",)
    return ()


def _default_cache_dir() -> Path:
    """Return the canonical cache directory for the model catalogue.

    Routes through the wrapper's path helpers so the catalogue cache lives under
    the canonical ``~/.praisonai/cache`` home (honouring ``PRAISONAI_HOME`` /
    ``XDG``) rather than the historical ``~/.praison/cache``. Falls back to the
    canonical literal if the helper is unavailable (standalone install).
    """
    try:
        from praisonai_code.cli.configuration.paths import get_cache_dir

        return get_cache_dir()
    except Exception:
        return Path.home() / ".praisonai" / "cache"


# Substrings that mark a clearly weaker / cheaper representative we should
# de-prioritise when choosing a capable zero-config default. Matched on the
# bare model id so e.g. ``gpt-6-luna`` ranks below ``gpt-6.2-sol``.
_WEAK_MODEL_MARKERS = ("mini", "nano", "small", "lite", "luna", "haiku", "flash", "3.5-turbo")

# Retired or retiring model families de-prioritised below active models so
# stale litellm caches never rank retiring models above current flagships.
_DEPRECATED_MODEL_PREFIXES = (
    "gpt-4o", "gpt-4.1", "gpt-3.5", "gpt-5-mini", "gpt-5-nano",
    "o1-", "o3-", "claude-3-", "claude-sonnet-4-", "gemini-1.5-", "gemini-2.0-",
)
_DEPRECATED_MODEL_EXACT = frozenset({"gpt-5", "o1", "o3"})

# Substrings that mark a model that is *not* a general chat/completion model
# (embeddings, rerankers, speech, image, moderation, …). These must never be
# chosen as a zero-config chat default — picking e.g. ``cohere/embed-v4.0``
# would make the user's first request fail. Matched as substrings on the id.
_NON_CHAT_MARKERS = (
    "embed", "embedding", "rerank", "parse", "whisper", "tts", "stt",
    "speech", "audio", "transcribe", "dall-e", "stable-diffusion", "image",
    "moderation", "guard", "vision-encoder", "clip",
)

# Substrings that mark an unstable / non-canonical id — preview/beta/experimental
# builds, dated snapshots, and meta "auto" routers. A zero-config default should
# be a *stable* flagship, so these sort below an otherwise-equal stable id
# rather than being excluded outright (a provider may only expose such ids).
_UNSTABLE_MODEL_MARKERS = (
    "preview", "experimental", "-exp", "beta", "alpha", "/auto", "auto-",
    "-auto", "snapshot", "nightly", "draft",
)
# Dated snapshot suffixes such as ``-2025-08-07`` or ``-20241022``.
_DATED_SNAPSHOT_RE = re.compile(r"-\d{4}-?\d{2}-?\d{2}$")


def _is_chat_model(model: "ModelInfo") -> bool:
    """Return ``True`` unless the id clearly denotes a non-chat model.

    Keeps embeddings/rerankers/speech/image/moderation models out of the
    zero-config chat-default ranking so selection never lands on a model the
    runtime cannot actually chat with.
    """
    mid = (model.id or "").lower()
    return not any(marker in mid for marker in _NON_CHAT_MARKERS)


def _is_deprecated_model(model_id: str) -> bool:
    """Return ``True`` if ``model_id`` matches a retired or retiring model."""
    bare = (model_id or "").lower().rsplit("/", 1)[-1]
    base = _DATED_SNAPSHOT_RE.sub("", bare)
    return base in _DEPRECATED_MODEL_EXACT or bare.startswith(_DEPRECATED_MODEL_PREFIXES)


def _rank_score(model: "ModelInfo") -> tuple:
    """Capability score for ranking (higher sorts first).

    Prefers tool-use (essential for agentic/coding work), de-prioritises
    retired/retiring models, unstable preview/experimental/dated ids, and
    clearly weaker ``-mini``/nano/luna class ids, then a large context window,
    so the out-of-the-box default is a *stable, capable* flagship rather than
    a retiring model, the cheapest tier, or a preview build.
    """
    mid = (model.id or "").lower()
    is_deprecated = _is_deprecated_model(mid)
    is_weak = any(marker in mid for marker in _WEAK_MODEL_MARKERS)
    is_unstable = (
        any(marker in mid for marker in _UNSTABLE_MODEL_MARKERS)
        or bool(_DATED_SNAPSHOT_RE.search(mid))
    )
    return (
        1 if model.supports_tools else 0,
        0 if is_deprecated else 1,
        0 if is_unstable else 1,
        0 if is_weak else 1,
        model.max_context or 0,
        1 if model.supports_reasoning else 0,
        1 if model.supports_vision else 0,
    )


def _litellm_version() -> Optional[str]:
    """Return the installed litellm version without importing it (that takes seconds)."""
    try:
        from importlib.metadata import version

        return version("litellm")
    except Exception:
        return None


class ModelCatalogue:
    """
    Model catalogue with litellm integration and caching.
    """
    
    def __init__(self, cache_dir: Optional[Path] = None, cache_ttl: int = 3600):
        """
        Initialize model catalogue.
        
        Args:
            cache_dir: Directory for caching model data
            cache_ttl: Cache TTL in seconds (default: 1 hour)
        """
        self.cache_dir = cache_dir or _default_cache_dir()
        self.cache_file = self.cache_dir / "models.json"
        self.cache_ttl = cache_ttl
        self._models: Optional[List[ModelInfo]] = None
    
    def _load_from_litellm(self) -> Optional[List[ModelInfo]]:
        """
        Load model information from litellm if available.
        
        Returns:
            List of ModelInfo objects or None if litellm not available
        """
        try:
            import litellm
            
            models = []
            
            # Get model cost data (includes context limits and pricing)
            cost_data = {}
            if hasattr(litellm, 'model_cost') and litellm.model_cost:
                cost_data = litellm.model_cost
            
            # Process known models from litellm
            # model_list is a list attribute, not a callable
            model_ids = getattr(litellm, 'model_list', [])
            for model_id in model_ids:
                # Determine provider from model ID
                provider = "unknown"
                if model_id.startswith(("gpt-", "o1", "text-", "davinci", "curie", "babbage", "ada")):
                    provider = "openai"
                elif model_id.startswith(("claude-", "anthropic/")):
                    provider = "anthropic"
                elif model_id.startswith(("gemini-", "google/", "palm-")):
                    provider = "google"
                elif model_id.startswith("groq/"):
                    provider = "groq"
                elif model_id.startswith("ollama/"):
                    provider = "ollama"
                elif model_id.startswith("cohere/"):
                    provider = "cohere"
                elif "/" in model_id:
                    provider = model_id.split("/")[0]
                
                # Get cost and context info
                info = cost_data.get(model_id, {})
                
                # Determine capabilities: prefer litellm metadata when present,
                # falling back to name heuristics for entries without flags.
                raw_tools = info.get("supports_function_calling")
                if raw_tools is not None:
                    supports_tools = bool(raw_tools)
                else:
                    supports_tools = not any(x in model_id for x in ["o1", "embedding", "whisper", "tts", "dall-e"])

                raw_vision = info.get("supports_vision")
                if raw_vision is not None:
                    supports_vision = bool(raw_vision)
                else:
                    supports_vision = any(
                        x in model_id
                        for x in [
                            "vision", "gpt-6", "gpt-5", "gpt-4o",
                            "gemini", "claude-3", "claude-sonnet-4", "claude-sonnet-5", "claude-opus-5",
                        ]
                    )

                raw_reasoning = info.get("supports_reasoning")
                if raw_reasoning is not None:
                    supports_reasoning = bool(raw_reasoning)
                else:
                    supports_reasoning = any(
                        x in model_id
                        for x in [
                            "o1", "o3", "o4", "gpt-6", "gpt-5", "gpt-4o",
                            "claude-3-5", "claude-sonnet-4", "claude-sonnet-5", "claude-opus-5",
                            "gemini-2", "gemini-3",
                        ]
                    )
                
                models.append(ModelInfo(
                    id=model_id,
                    provider=provider,
                    max_context=info.get("max_tokens") or info.get("max_input_tokens"),
                    max_output=info.get("max_output_tokens"),
                    input_cost=info.get("input_cost_per_token") * 1000 if info.get("input_cost_per_token") is not None else None,
                    output_cost=info.get("output_cost_per_token") * 1000 if info.get("output_cost_per_token") is not None else None,
                    supports_tools=supports_tools,
                    supports_vision=supports_vision,
                    supports_reasoning=supports_reasoning,
                    mode=info.get("mode"),
                ))
            
            # Merge with fallback models to ensure completeness
            model_ids = {m.id for m in models}
            for fallback in FALLBACK_MODELS:
                if fallback.id not in model_ids:
                    models.append(fallback)
            
            return models
            
        except ImportError:
            # litellm not available
            return None
        except Exception:
            # Error loading from litellm, fall back
            return None
    
    def _load_from_cache(self, allow_expired: bool = False) -> Optional[List[ModelInfo]]:
        """
        Load models from cache if valid.
        
        Args:
            allow_expired: Also accept a cache older than the TTL when the
                installed litellm and praisonai-code are the ones that wrote it.
        
        Returns:
            List of ModelInfo objects or None if cache invalid/missing
        """
        if not self.cache_file.exists():
            return None
        
        try:
            # Check cache age
            cache_age = time.time() - self.cache_file.stat().st_mtime
            expired = cache_age > self.cache_ttl
            if expired and not allow_expired:
                return None
            
            # Load cache
            with open(self.cache_file, 'r') as f:
                data = json.load(f)
            
            if expired:
                written_by = data.get("litellm_version")
                if not written_by or written_by != _litellm_version():
                    return None
                # The cache also holds this package's own FALLBACK_MODELS.
                if data.get("praisonai_code_version") != __version__:
                    return None
            
            models = []
            for item in data.get("models", []):
                models.append(ModelInfo(**item))
            
            return models or None
            
        except Exception:
            return None
    
    def _save_to_cache(self, models: List[ModelInfo]) -> bool:
        """Save models to cache. Returns ``True`` on a successful write.

        The file is swapped in whole, so another process never reads half of it.
        """
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            
            data = {
                "timestamp": time.time(),
                "litellm_version": _litellm_version(),
                "praisonai_code_version": __version__,
                "models": [m.to_dict() for m in models],
            }
            
            tmp = self.cache_dir / f"models.{uuid.uuid4().hex}.tmp"
            try:
                with open(tmp, 'w') as f:
                    json.dump(data, f, indent=2)
                os.replace(tmp, self.cache_file)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return True
                
        except Exception:
            # Ignore cache write errors
            return False
    
    def _get_models(self, allow_expired: bool = False) -> List[ModelInfo]:
        """
        Get models from cache, litellm, or fallback.
        
        Args:
            allow_expired: Take an expired cache from the installed litellm
                rather than import litellm to rebuild it.
        
        Returns:
            List of available models
        """
        if self._models is not None:
            return self._models
        
        # Try cache first
        models = self._load_from_cache(allow_expired)
        if models and allow_expired:
            # Not kept on the instance: a later list or check needs a fresh one.
            return models
        
        # Try litellm if cache miss
        if models is None:
            models = self._load_from_litellm()
            
            # Save to cache if loaded from litellm
            if models:
                self._save_to_cache(models)
        
        # Fall back to static list
        if models is None:
            models = FALLBACK_MODELS
        
        self._models = models
        return models
    
    def list_models(
        self,
        provider: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        List available models.
        
        Args:
            provider: Filter by provider name
            search: Filter by model ID pattern
            
        Returns:
            List of model dictionaries
        """
        models = self._get_models()
        
        # Apply filters
        if provider:
            models = [m for m in models if m.provider.lower() == provider.lower()]
        
        if search:
            search_lower = search.lower()
            models = [m for m in models if search_lower in m.id.lower()]
        
        return [m.to_dict() for m in models]

    def rank_models(
        self, provider: Optional[str] = None, *, allow_expired: bool = False
    ) -> List[ModelInfo]:
        """Return catalogued models ordered best-first for an agentic default.

        Ranking is capability-weighted (tool-use, context size, reasoning,
        vision) with unstable preview/experimental ids and weaker
        ``-mini``/nano-class ids de-prioritised, and non-chat models
        (embeddings/rerankers/speech/…) excluded so the default is always a
        usable chat model. When ``provider`` is given, only that provider's
        models are considered. ``allow_expired`` ranks an expired cache instead
        of importing litellm to refresh it.
        """
        models = self._get_models(allow_expired)
        if provider:
            # ``litellm`` labels Gemini models under the ``google`` provider
            # while the credential catalogue uses ``gemini`` (and vice-versa);
            # treat the two as aliases so a ``GEMINI_API_KEY``-only run still
            # ranks Gemini models instead of falling back to the fixed default.
            wanted = {provider.lower()}
            if "gemini" in wanted or "google" in wanted:
                wanted |= {"gemini", "google"}
            models = [m for m in models if (m.provider or "").lower() in wanted]
        # A litellm non-chat ``mode`` is authoritative: never fall back to such
        # models, so ``best_available`` returns ``None`` and callers use their
        # fixed fallback instead of an uncallable (e.g. Responses-only) model.
        models = [m for m in models if not m.mode or m.mode == "chat"]
        chat_models = [m for m in models if _is_chat_model(m)]
        if chat_models:
            models = chat_models
        return sorted(models, key=_rank_score, reverse=True)

    def best_available(self, provider: str) -> Optional[str]:
        """Return the best-ranked model id for ``provider``, or ``None``.

        Used to replace a fixed, often-weak per-provider representative with the
        most *capable* model reachable from the present credential, using the
        capability metadata the catalogue already loads.

        Runs before the first answer, so an expired cache from the installed
        litellm is used as it is, since rebuilding it takes seconds. Models that
        litellm publishes online in between are picked up at the next upgrade, or
        when the model list or a name check refreshes the cache.
        """
        ranked = self.rank_models(provider=provider, allow_expired=True)
        if not ranked:
            return None
        # Many models can share the top score, and litellm lists them in a random
        # order. Prefer the provider's fixed default, so the pick is not a lottery.
        fixed = PROVIDER_ENV_CATALOGUE.get(provider.lower(), ((), "", ""))[1]
        top = _rank_score(ranked[0])
        for model in ranked:
            if _rank_score(model) != top:
                break
            if model.id.rsplit("/", 1)[-1] == fixed.rsplit("/", 1)[-1]:
                return model.id
        return ranked[0].id

    def refresh(self) -> Dict[str, Any]:
        """Rebuild the capability catalogue cache from litellm on demand.

        Bypasses the TTL so a newly released flagship model is recognised
        without waiting an hour or bumping the installed litellm version.

        Returns a result dict ``{"cached": bool, "models": [...]}`` so callers
        can report accurately: ``cached`` is ``True`` only when litellm data was
        loaded *and* written to disk. When litellm is unavailable (or loading
        fails) the static fallback table is returned with ``cached`` ``False``
        and the on-disk cache is left untouched, so the CLI never claims a
        successful cache write that did not happen.
        """
        self._models = None
        models = self._load_from_litellm()
        cached = False
        if models:
            cached = self._save_to_cache(models)
        else:
            models = list(FALLBACK_MODELS)
        self._models = models
        return {"cached": cached, "models": [m.to_dict() for m in models]}

    def list_providers(self) -> List[str]:
        """
        List distinct provider ids known to the catalogue, sorted.

        Backs the catalogue-driven provider picker in onboarding so the set of
        selectable providers tracks the model catalogue rather than a hardcoded
        menu.
        """
        seen = []
        for model in self._get_models():
            provider = (model.provider or "").strip().lower()
            if provider and provider not in seen:
                seen.append(provider)
        # Fold in providers registered in Python / via the
        # ``praisonai.providers`` entry-point group so a plugin provider is
        # first-class in the setup/auth pickers, not just LiteLLM-known ones.
        for provider in discovered_providers():
            if provider not in seen:
                seen.append(provider)
        return sorted(seen)

    def describe_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information for a model.
        
        Args:
            model_id: Model ID to describe
            
        Returns:
            Model info dictionary or None if not found
        """
        models = self._get_models()
        
        # Find exact match first
        for model in models:
            if model.id == model_id:
                return model.to_dict()
        
        # Try case-insensitive match
        model_id_lower = model_id.lower()
        for model in models:
            if model.id.lower() == model_id_lower:
                return model.to_dict()
        
        # Try provider-qualified IDs (e.g. "groq/llama-3.3-70b-versatile")
        # against bare IDs stored in the fallback catalogue.
        if "/" in model_id_lower:
            requested_provider, requested_bare = model_id_lower.split("/", 1)
            for model in models:
                if (
                    model.provider.lower() == requested_provider
                    and model.id.lower() == requested_bare
                ):
                    return model.to_dict()
        
        return None
    
    def is_valid_model(self, model_id: str) -> bool:
        """
        Check if a model ID is valid.
        
        Args:
            model_id: Model ID to validate
            
        Returns:
            True if valid, False otherwise
        """
        return self.describe_model(model_id) is not None
    
    def get_suggestions(self, model_id: str, max_suggestions: int = 5) -> List[str]:
        """
        Get model ID suggestions for a potentially misspelled ID.
        
        Args:
            model_id: Model ID that might be misspelled
            max_suggestions: Maximum number of suggestions
            
        Returns:
            List of suggested model IDs
        """
        models = self._get_models()
        all_ids = [m.id for m in models]
        
        # Use difflib to find close matches
        suggestions = difflib.get_close_matches(
            model_id,
            all_ids,
            n=max_suggestions,
            cutoff=0.6
        )
        
        return suggestions
    
    def validate_model(self, model_id: str) -> str:
        """
        Validate a model ID and return the normalized ID.
        
        Args:
            model_id: Model ID to validate
            
        Returns:
            Normalized model ID
            
        Raises:
            ValueError: If model ID is invalid with suggestions
        """
        # Check if valid (single lookup); return the correctly cased ID
        info = self.describe_model(model_id)
        if info:
            return info["id"]
        
        # Invalid - provide suggestions
        suggestions = self.get_suggestions(model_id)
        
        if suggestions:
            suggestion_text = "Did you mean: " + ", ".join(suggestions[:3])
            raise ValueError(f"Unknown model '{model_id}'. {suggestion_text}")
        else:
            raise ValueError(f"Unknown model '{model_id}'")