"""
LLM endpoint environment variable resolver.

Provides a single source of truth for resolving LLM endpoint configuration
from environment variables, ensuring consistent precedence across all components.
"""

import os
from dataclasses import dataclass
from typing import Optional, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from praisonai_code.cli.configuration.resolver import ResolvedConfig


@dataclass(frozen=True)
class LLMEndpoint:
    """LLM endpoint configuration resolved from environment variables."""
    model: str
    base_url: str
    api_key: Optional[str]


# Map well-known model prefixes to their (env-var, default base_url).
_PROVIDER_MAP = {
    "anthropic/":  ("ANTHROPIC_API_KEY",  "https://api.anthropic.com/v1"),
    "google/":     ("GOOGLE_API_KEY",     "https://generativelanguage.googleapis.com/v1beta"),
    "gemini/":     ("GEMINI_API_KEY",     "https://generativelanguage.googleapis.com/v1beta"),
    "groq/":       ("GROQ_API_KEY",       "https://api.groq.com/openai/v1"),
    "cohere/":     ("COHERE_API_KEY",     "https://api.cohere.ai/v1"),
    "openrouter/": ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "ollama/":     ("OLLAMA_API_KEY",     "http://localhost:11434/v1"),
}

# Documented, single precedence list. Add new providers here only.
_MODEL_VARS = ("MODEL_NAME", "OPENAI_MODEL_NAME")
_BASE_URL_VARS = ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OLLAMA_API_BASE")
# Single source of truth for the terminal fallback model, used only when no
# explicit model, recency, env override, or provider credential is available.
# CLI entry points must route through resolve_default_model() rather than
# re-declaring this literal. Kept as a zero-import constant (matching
# praisonaiagents.llm.model_providers.DEFAULT_MODEL) so importing env.py
# does not eagerly load praisonaiagents and violate CLI lazy-import invariants.
DEFAULT_FALLBACK_MODEL = "gpt-6-luna"
_DEFAULT_MODEL = DEFAULT_FALLBACK_MODEL
_DEFAULT_BASE = "https://api.openai.com/v1"
_DEFAULT_KEY_VAR = "OPENAI_API_KEY"

# Map a provider key env-var to the stored-credential provider name(s) used
# by the fallback lookup, so a resolved model only pulls its own provider's key.
_KEY_VAR_TO_FALLBACK_PROVIDERS = {
    "OPENAI_API_KEY": ("openai",),
    "ANTHROPIC_API_KEY": ("anthropic",),
    "GOOGLE_API_KEY": ("google", "gemini"),
    "GEMINI_API_KEY": ("gemini", "google"),
    "GROQ_API_KEY": ("groq",),
    "COHERE_API_KEY": ("cohere",),
    "OPENROUTER_API_KEY": ("openrouter",),
}
_ALL_FALLBACK_PROVIDERS = (
    "openai", "anthropic", "google", "gemini", "groq", "cohere", "openrouter",
)

# Ordered list of (credential env-var, provider-appropriate default model),
# derived from the single PROVIDER_ENV_CATALOGUE so first-run detection covers
# any catalogued provider (Mistral, DeepSeek, xAI, …) rather than a hardcoded
# head. The catalogue's ordering keeps the historical 8-provider preference at
# the front, so existing zero-config behaviour is unchanged and new providers
# are purely additive. Falls back to the historical literal list if the
# catalogue import is unavailable for any reason.
def _build_provider_defaults() -> tuple:
    try:
        from praisonai_code.llm.catalogue import PROVIDER_ENV_CATALOGUE

        rows: list = []
        for _provider, (env_vars, model, _prefix) in PROVIDER_ENV_CATALOGUE.items():
            for var in env_vars:
                rows.append((var, model))
        return tuple(rows)
    except Exception:
        return (
            ("OPENAI_API_KEY", DEFAULT_FALLBACK_MODEL),
            ("ANTHROPIC_API_KEY", "anthropic/claude-sonnet-5-5"),
            ("GEMINI_API_KEY", "gemini/gemini-3.8-flash"),
            ("GOOGLE_API_KEY", "google/gemini-3.8-flash"),
            ("GROQ_API_KEY", "groq/openai/gpt-oss-120b"),
            ("COHERE_API_KEY", "cohere/command-a-03-2025"),
            ("OPENROUTER_API_KEY", f"openrouter/openai/{DEFAULT_FALLBACK_MODEL}"),
            ("OLLAMA_HOST", "ollama/llama3.2"),
        )


_PROVIDER_DEFAULTS = _build_provider_defaults()


def _first_configured_provider() -> tuple[str, str] | None:
    return next(
        ((key_var, model) for key_var, model in _PROVIDER_DEFAULTS if os.environ.get(key_var)),
        None,
    )


def _load_model_catalogue():
    """Load model catalogue for optional validation."""
    try:
        from praisonai_code.llm.catalogue import ModelCatalogue

        return ModelCatalogue()
    except Exception:
        return None


def _best_available_for_key(key_var: str, representative: str) -> str:
    """Return the best-ranked model for the provider behind ``key_var``.

    Ranks the provider's catalogued models by capability (tool-use, context,
    …) so a zero-config run lands on a *capable* default instead of the fixed,
    often-weak representative. The ranked bare id is re-prefixed to match the
    runtime routing of the representative (e.g. ``anthropic/<id>``). Returns the
    original ``representative`` unchanged if ranking yields nothing or errors,
    so behaviour degrades to today's fixed default rather than failing.
    """
    try:
        from praisonai_code.llm.catalogue import (
            ModelCatalogue,
            provider_for_model,
        )

        provider = provider_for_model(representative)
        if not provider:
            return representative
        best = ModelCatalogue().best_available(provider)
        if not best:
            return representative
        # Preserve the representative's provider prefix so runtime routing is
        # unchanged; the catalogue stores bare ids (e.g. ``gpt-4o``), while the
        # representative may be prefixed (e.g. ``anthropic/claude-...``).
        prefix = representative[: -len(representative.split("/", 1)[-1])]
        if prefix and not best.startswith(prefix):
            return prefix + best.split("/", 1)[-1]
        return best
    except Exception:
        return representative


def default_model_for_available_provider(
    *, validate: bool = False
) -> str:
    """
    Choose a default model that matches an available provider credential.

    Inspects the same credential environment variables that ``is_configured``
    knows about and returns a provider-appropriate default model. For the first
    provider whose credential is present, the best-ranked (most capable) model
    is chosen over the fixed representative. When no supported provider
    credential is present, falls back to ``_DEFAULT_MODEL``.
    """
    catalogue = _load_model_catalogue() if validate else None

    configured = _first_configured_provider()
    if configured is None:
        return _DEFAULT_MODEL
    model = _best_available_for_key(*configured)
    if catalogue is not None:
        bare = model.split("/", 1)[-1]
        try:
            catalogue.validate_model(bare)
        except Exception:
            pass
    return model


def has_provider_credential() -> bool:
    """Return ``True`` if any known cloud provider credential is in the env.

    Uses the same credential env-vars that :func:`default_model_for_available_provider`
    inspects, so callers can cheaply tell whether a hosted provider is available
    before deciding to fall back to a locally-detected model. ``OLLAMA_HOST`` is
    intentionally excluded here — a local host being set is not a *cloud* key and
    is handled by the local-detection path.
    """
    for key_var, _model in _PROVIDER_DEFAULTS:
        if key_var == "OLLAMA_HOST":
            continue
        if os.environ.get(key_var):
            return True
    # A discovered (Python-registered / entry-point) provider's conventional
    # ``<PROVIDER>_API_KEY`` also counts as a cloud credential, so a first run
    # configured only with a plugin provider's key is not misreported as keyless
    # and pushed to the local/OpenAI fallback.
    try:
        from praisonai_code.llm.catalogue import discovered_providers

        for pid in discovered_providers():
            if os.environ.get(f"{pid.upper()}_API_KEY"):
                return True
    except Exception:
        pass
    return False


def _first_set(*names: str) -> Optional[str]:
    """Return the first environment variable that is set and non-empty."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _provider_from_model(model: str) -> tuple[str, str | None]:
    """Get provider-specific API key environment variable and base URL for a model."""
    normalized = model.lower()
    if normalized.startswith("claude"):
        return "ANTHROPIC_API_KEY", "https://api.anthropic.com/v1"
    if normalized.startswith("gemini"):
        return "GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta"
    for prefix, (key_var, default_base) in _PROVIDER_MAP.items():
        if normalized.startswith(prefix):
            return key_var, default_base
    # Catalogue-driven fallback: a catalogued provider (Mistral, DeepSeek, xAI,
    # …) supplies its own API-key env-var; base_url stays ``None`` so litellm's
    # provider routing derives the endpoint from the model prefix.
    try:
        from praisonai_code.llm.catalogue import (
            provider_for_model,
            env_vars_for_provider,
        )

        provider = provider_for_model(model)
        if provider:
            vars_ = env_vars_for_provider(provider)
            if vars_:
                # Prefer whichever alias the user actually set so providers with
                # multiple env-var spellings (e.g. TOGETHER_API_KEY /
                # TOGETHERAI_API_KEY, FIREWORKS_API_KEY / FIREWORKS_AI_API_KEY)
                # still resolve a key; otherwise the canonical first var.
                key_var = next(
                    (var for var in vars_ if os.environ.get(var)), vars_[0]
                )
                return key_var, None
    except Exception:
        pass
    return _DEFAULT_KEY_VAR, None


def resolve_llm_endpoint(
    *,
    default_base: str = _DEFAULT_BASE,
    fallback_lookup: Optional[Callable[[str], Optional[dict]]] = None,
    resolved_config: Optional["ResolvedConfig"] = None,
    validate_model: bool = False,
    model_override: Optional[str] = None,
) -> LLMEndpoint:
    """Resolve an endpoint for an explicitly supplied model or the configured model."""
    explicit_model = model_override or _first_set(*_MODEL_VARS)

    explicit_or_config_model = False
    if explicit_model:
        model = explicit_model
        explicit_or_config_model = True
    elif resolved_config and resolved_config.agent.model:
        model = resolved_config.agent.model
        explicit_or_config_model = True
    else:
        model = default_model_for_available_provider(validate=validate_model)

    catalogue = _load_model_catalogue() if validate_model else None
    if validate_model and catalogue is not None:
        try:
            model = catalogue.validate_model(model)
        except ValueError:
            raise

    key_var, provider_base = _provider_from_model(model)

    env_base = _first_set(*_BASE_URL_VARS)
    if env_base:
        base_url = env_base
    elif resolved_config and resolved_config.agent.base_url:
        base_url = resolved_config.agent.base_url
    else:
        base_url = provider_base or default_base

    api_key = os.environ.get(key_var) or (
        os.environ.get("OPENAI_API_KEY") if key_var == "OPENAI_API_KEY" else None
    )

    fallback_model = None
    fallback_base = None
    if not api_key and fallback_lookup:
        try:
            if explicit_or_config_model:
                providers = _KEY_VAR_TO_FALLBACK_PROVIDERS.get(key_var, ("openai",))
            else:
                providers = _ALL_FALLBACK_PROVIDERS
            for provider in providers:
                cred = fallback_lookup(provider)
                if cred and cred.get("api_key"):
                    api_key = cred["api_key"]
                    fallback_model = None if model_override else cred.get("model")
                    fallback_base = cred.get("base_url")
                    if validate_model and fallback_model and catalogue:
                        try:
                            fallback_model = catalogue.validate_model(fallback_model)
                        except ValueError:
                            api_key = None
                            fallback_model = None
                            fallback_base = None
                            continue
                    break
        except Exception:
            pass
    elif api_key and fallback_lookup:
        # The provider key was already in the environment (e.g. injected by
        # inject_credentials_into_env), so the stored credential's own model
        # and base_url were never consulted. Recover the saved endpoint
        # metadata so a stored credential's custom model/base_url is honoured
        # instead of the hard-coded provider default.
        #
        # For an *inferred* default model we may adopt the stored model; for an
        # *explicit/config* model we only recover the stored base_url (never
        # override the user-requested model). Env/config base_url still wins.
        config_base = bool(resolved_config and resolved_config.agent.base_url)
        try:
            for provider in _KEY_VAR_TO_FALLBACK_PROVIDERS.get(key_var, ()):
                cred = fallback_lookup(provider)
                if not cred:
                    continue
                cred_model = cred.get("model")
                if (
                    not explicit_or_config_model
                    and cred_model
                    and not (env_base or config_base)
                ):
                    if validate_model and catalogue:
                        try:
                            cred_model = catalogue.validate_model(cred_model)
                        except ValueError:
                            cred_model = None
                    fallback_model = cred_model or fallback_model
                if not env_base and not config_base and cred.get("base_url"):
                    fallback_base = cred["base_url"]
                if fallback_model or fallback_base:
                    break
        except Exception:
            pass

    return LLMEndpoint(
        model=fallback_model or model,
        base_url=fallback_base or base_url,
        api_key=api_key,
    )
