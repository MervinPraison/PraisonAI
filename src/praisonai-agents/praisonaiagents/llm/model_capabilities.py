"""
Model capabilities configuration for different LLM providers.

This module uses LiteLLM's helper functions as the primary source for model capability detection.
LiteLLM is maintained by many contributors and is more accurate and up-to-date.

When LiteLLM is not installed (lean provider-native installs), each ``supports_*`` helper
falls back to a small, conservative static heuristic instead of silently returning ``False``,
so capability gating stays usable without pulling in the optional ``litellm`` dependency.
The fallbacks are pattern-based only (no network, no new dependency); LiteLLM remains
authoritative whenever it is installed.

LiteLLM Helper Functions:
- litellm.supports_web_search(model=) - Check web search support
- litellm.supports_function_calling(model=) - Check function calling support
- litellm.supports_parallel_function_calling(model=) - Check parallel function calling
- litellm.supports_response_schema(model=) - Check JSON schema/structured outputs support
- litellm.utils.supports_prompt_caching(model=) - Check prompt caching support
- litellm.get_supported_openai_params(model=) - Get all supported params

Sources:
- https://docs.litellm.ai/docs/completion/web_search
- https://docs.litellm.ai/docs/completion/json_mode
- https://docs.litellm.ai/docs/completion/function_call
- https://docs.litellm.ai/docs/completion/prompt_caching
"""

import logging
from functools import lru_cache
from urllib.parse import urlsplit

from ._litellm_loader import get_litellm as _get_litellm

logger = logging.getLogger(__name__)


def _base_model_name(model_name: str) -> str:
    """Strip a leading ``provider/`` prefix and lowercase for pattern matching."""
    name = model_name.lower()
    if "/" in name:
        name = name.split("/", 1)[1]
    return name


def _coerce_output_token_limit(value) -> int | None:
    """Return a positive integer output ceiling, or ``None`` when invalid."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        coerced = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    # ``int`` truncates fractional metadata (for example, ``8192.5``), which
    # would turn an invalid ceiling into an apparently authoritative limit.
    # Keep numeric strings such as ``"8192"`` compatible with LiteLLM's
    # metadata while rejecting non-integral numeric values before conversion.
    if not isinstance(value, str):
        try:
            if value != coerced:
                return None
        except Exception:
            return None
    return coerced if coerced > 0 else None


def _fallback_supports_structured_outputs(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable.

    Keeps capability gating correct for lean (litellm-free) installs instead of
    silently returning False. Deliberately conservative and pattern-based; no
    network, no new dependency.
    """
    name = _base_model_name(model_name)
    return any(
        p in name
        for p in ("gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "o1", "o3", "o4", "gemini", "claude-3", "claude-sonnet", "claude-opus", "claude-haiku")
    )


def _fallback_supports_function_calling(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable."""
    name = _base_model_name(model_name)
    if any(x in name for x in ("embedding", "whisper", "tts", "dall-e")):
        return False
    return any(
        p in name
        for p in ("gpt-4", "gpt-5", "gpt-6", "gpt-3.5", "o1", "o3", "o4", "gemini", "claude", "llama-3", "mistral", "mixtral", "grok")
    )


def _fallback_supports_parallel_function_calling(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable.

    Deliberately narrower than :func:`_fallback_supports_function_calling`:
    parallel tool calls are a stricter capability than serial function calling,
    so this only reports ``True`` for provider families known to support issuing
    multiple tool calls in a single turn. Models that support only serial tool
    calls conservatively return ``False``.
    """
    if not _fallback_supports_function_calling(model_name):
        return False
    name = _base_model_name(model_name)
    return any(
        p in name
        for p in ("gpt-4", "gpt-5", "gpt-6", "gpt-3.5", "o1", "o3", "o4", "gemini", "claude")
    )


def _fallback_supports_web_search(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable.

    Note: Anthropic Claude models are intentionally excluded here — they use
    ``web_fetch`` (see :func:`supports_web_fetch`), not native ``web_search``,
    mirroring litellm's own reporting.
    """
    name = _base_model_name(model_name)
    if "perplexity" in name or name.startswith("sonar"):
        return True
    if "search" in name:  # e.g. gpt-4o-search-preview
        return True
    return any(p in name for p in ("gemini-2", "grok-3"))


def _fallback_supports_prompt_caching(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable."""
    name = _base_model_name(model_name)
    return any(p in name for p in ("claude-3", "claude-sonnet", "claude-opus", "claude-haiku", "gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "deepseek"))


def _fallback_supports_vision(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable."""
    name = _base_model_name(model_name)
    return any(
        p in name
        for p in (
            "gpt-4o", "gpt-4.1", "gpt-4-turbo", "gpt-4-vision", "gpt-5", "gpt-6",
            "o1", "o3", "o4", "claude-3", "claude-sonnet", "claude-opus",
            "claude-haiku", "gemini", "llava", "pixtral", "grok-2", "grok-4",
            "qwen-vl", "qwen2-vl", "internvl", "vision",
        )
    )


def _fallback_supports_pdf_input(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable.

    Narrower than vision: a model may read images and still reject a raw PDF
    document part. Kept to the families that accept PDFs natively today
    (Anthropic Claude 3.5+/4, OpenAI gpt-4o/4.1/5/6 file inputs, Gemini).
    """
    name = _base_model_name(model_name)
    return any(
        p in name
        for p in (
            "claude-3-5", "claude-3-7", "claude-sonnet", "claude-opus",
            "claude-haiku", "gpt-4o", "gpt-4.1", "gpt-5", "gpt-6", "gemini",
        )
    )


def _fallback_supports_audio_input(model_name: str) -> bool:
    """Static heuristic used only when litellm is unavailable.

    Very narrow on purpose: most chat models reject an ``input_audio`` part
    outright, so guessing ``True`` would trade a silent drop for a hard API
    error. Only the explicitly audio-capable families are reported.
    """
    name = _base_model_name(model_name)
    if "audio" in name:  # gpt-4o-audio-preview, gpt-audio, ...
        return True
    return any(p in name for p in ("gemini-1.5", "gemini-2", "gemini-3", "qwen-audio"))


@lru_cache(maxsize=256)
def supports_structured_outputs(model_name: str) -> bool:
    """
    Check if a model supports structured outputs (JSON schema).
    
    Uses LiteLLM's supports_response_schema() as the primary check.
    
    Args:
        model_name: The name of the model to check
        
    Returns:
        bool: True if the model supports structured outputs, False otherwise
    """
    if not model_name:
        return False
    
    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            # litellm genuinely unavailable: use conservative static heuristic.
            return _fallback_supports_structured_outputs(model_name)
        # Use LiteLLM's built-in check - most accurate and up-to-date
        if hasattr(litellm, 'supports_response_schema'):
            return litellm.supports_response_schema(model=model_name)
    except Exception:
        logger.debug("supports_structured_outputs(%r): litellm lookup failed", model_name, exc_info=True)

    # litellm is installed but the helper is missing or raised: keep litellm
    # authoritative (return False) rather than overriding it with the heuristic.
    if litellm is not None:
        return False
    return _fallback_supports_structured_outputs(model_name)


@lru_cache(maxsize=256)
def supports_function_calling(model_name: str) -> bool:
    """
    Check if a model supports function calling.
    
    Uses LiteLLM's supports_function_calling() as the primary check.
    
    Args:
        model_name: The name of the model to check
        
    Returns:
        bool: True if the model supports function calling, False otherwise
    """
    if not model_name:
        return False
    
    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_function_calling(model_name)
        # Use LiteLLM's built-in check - most accurate and up-to-date
        if hasattr(litellm, 'supports_function_calling'):
            return litellm.supports_function_calling(model=model_name)
    except Exception:
        logger.debug("supports_function_calling(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_function_calling(model_name)


@lru_cache(maxsize=256)
def supports_parallel_function_calling(model_name: str) -> bool:
    """
    Check if a model supports parallel function calling.
    
    Uses LiteLLM's supports_parallel_function_calling() as the primary check.
    
    Args:
        model_name: The name of the model to check
        
    Returns:
        bool: True if the model supports parallel function calling, False otherwise
    """
    if not model_name:
        return False
    
    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_parallel_function_calling(model_name)
        # Use LiteLLM's built-in check - most accurate and up-to-date
        if hasattr(litellm, 'supports_parallel_function_calling'):
            return litellm.supports_parallel_function_calling(model=model_name)
    except Exception:
        logger.debug("supports_parallel_function_calling(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_parallel_function_calling(model_name)


def supports_streaming_with_tools(model_name: str) -> bool:
    """
    Check if a model supports streaming when tools are provided.
    
    Args:
        model_name: The name of the model to check
        
    Returns:
        bool: True if the model supports streaming with tools, False otherwise
    """
    # Models that support function calling generally support streaming with tools
    return supports_function_calling(model_name)


# Supported Gemini internal tools
GEMINI_INTERNAL_TOOLS = {'googleSearch', 'urlContext', 'codeExecution'}


def is_openai_hosted_url(url: str) -> bool:
    """True for OpenAI's and Azure's own hosts, where hosted tools such as web search exist."""
    host = urlsplit(str(url or "")).hostname
    return bool(host) and f".{host}".endswith(
        (".api.openai.com", ".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com"))


@lru_cache(maxsize=256)
def supports_web_search(model_name: str) -> bool:
    """
    Check if a model supports native web search via LiteLLM.
    
    Uses LiteLLM's supports_web_search() as the primary check.
    
    Native web search allows the model to search the web in real-time
    without requiring external tools like DuckDuckGo.
    
    Supported providers:
    - OpenAI (gpt-4o-search-preview, gpt-4o-mini-search-preview)
    - xAI (grok-3)
    - Anthropic (claude-3-5-sonnet-latest, claude-sonnet-4, etc.)
    - Google/Vertex AI (gemini-2.0-flash, gemini-2.5-*, etc.)
    - Perplexity (all models)
    
    Args:
        model_name: The name of the model to check (with or without provider prefix)
        
    Returns:
        bool: True if the model supports native web search, False otherwise
    """
    if not model_name:
        return False
    
    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_web_search(model_name)
        # Use LiteLLM's built-in check - most accurate and up-to-date
        if hasattr(litellm, 'supports_web_search'):
            return litellm.supports_web_search(model=model_name)
    except Exception:
        logger.debug("supports_web_search(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_web_search(model_name)


@lru_cache(maxsize=256)
def supports_prompt_caching(model_name: str) -> bool:
    """
    Check if a model supports prompt caching via LiteLLM.
    
    Uses LiteLLM's supports_prompt_caching() as the primary check.
    
    Prompt caching allows caching parts of prompts to reduce costs and latency
    on subsequent requests with similar prompts.
    
    Supported providers:
    - OpenAI (openai/) - Automatic caching for prompts ≥1024 tokens
    - Anthropic (anthropic/) - Manual caching with cache_control
    - Bedrock (bedrock/) - All models that support prompt caching
    - Deepseek (deepseek/) - Works like OpenAI
    
    Args:
        model_name: The name of the model to check (with or without provider prefix)
        
    Returns:
        bool: True if the model supports prompt caching, False otherwise
    """
    if not model_name:
        return False
    
    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_prompt_caching(model_name)
        if hasattr(litellm, 'utils') and hasattr(litellm.utils, 'supports_prompt_caching'):
            return litellm.utils.supports_prompt_caching(model=model_name)
    except Exception:
        logger.debug("supports_prompt_caching(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_prompt_caching(model_name)


@lru_cache(maxsize=256)
def supports_vision(model_name: str) -> bool:
    """Check if a model can accept image parts.

    Uses LiteLLM's ``supports_vision()`` as the primary check, falling back to
    a static heuristic when litellm is not installed.
    """
    if not model_name:
        return False

    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_vision(model_name)
        if hasattr(litellm, "supports_vision"):
            return litellm.supports_vision(model=model_name)
    except Exception:
        logger.debug("supports_vision(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_vision(model_name)


@lru_cache(maxsize=256)
def supports_pdf_input(model_name: str) -> bool:
    """Check if a model can accept a PDF document part natively.

    Uses LiteLLM's ``supports_pdf_input()`` (top level or ``litellm.utils``)
    as the primary check, falling back to a static heuristic when litellm is
    not installed. Callers that get ``False`` must degrade *visibly* (e.g.
    extract the PDF's text) rather than dropping the attachment.
    """
    if not model_name:
        return False

    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_pdf_input(model_name)
        fn = getattr(litellm, "supports_pdf_input", None)
        if fn is None and hasattr(litellm, "utils"):
            fn = getattr(litellm.utils, "supports_pdf_input", None)
        if fn is not None:
            return fn(model=model_name)
    except Exception:
        logger.debug("supports_pdf_input(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_pdf_input(model_name)


@lru_cache(maxsize=256)
def supports_audio_input(model_name: str) -> bool:
    """Check if a model can accept an ``input_audio`` part.

    Uses LiteLLM's ``supports_audio_input()`` as the primary check, falling
    back to a static heuristic when litellm is not installed.
    """
    if not model_name:
        return False

    litellm = None
    try:
        litellm = _get_litellm()
        if litellm is None:
            return _fallback_supports_audio_input(model_name)
        fn = getattr(litellm, "supports_audio_input", None)
        if fn is None and hasattr(litellm, "utils"):
            fn = getattr(litellm.utils, "supports_audio_input", None)
        if fn is not None:
            return fn(model=model_name)
    except Exception:
        logger.debug("supports_audio_input(%r): litellm lookup failed", model_name, exc_info=True)

    if litellm is not None:
        return False
    return _fallback_supports_audio_input(model_name)


# Models that support web fetch via LiteLLM (Anthropic only)
# Web fetch retrieves full content from specific URLs (web pages and PDFs)
# Source: https://docs.litellm.ai/docs/completion/web_fetch
# Note: LiteLLM doesn't have a supports_web_fetch() helper yet, so we maintain a static list
MODELS_SUPPORTING_WEB_FETCH = {
    # Anthropic Claude models with web fetch support
    "claude-opus-4-1-20250805",
    "claude-opus-4-1",
    "claude-opus-4-20250514",
    "claude-opus-4",
    "claude-sonnet-4-20250514",
    "claude-sonnet-4",
    "claude-3-7-sonnet-20250219",
    "claude-3-7-sonnet-latest",
    "claude-3-5-sonnet-latest",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-latest",
    "claude-3-5-haiku-20241022",
}


@lru_cache(maxsize=256)
def supports_web_fetch(model_name: str) -> bool:
    """
    Check if a model supports web fetch via LiteLLM.
    
    Web fetch allows the model to retrieve full content from specific URLs
    (web pages and PDF documents). Currently only supported by Anthropic Claude models.
    
    Note: LiteLLM doesn't have a supports_web_fetch() helper yet, so we use a static list
    with auto-detection for Claude 4+ models.
    
    Args:
        model_name: The name of the model to check (with or without provider prefix)
        
    Returns:
        bool: True if the model supports web fetch, False otherwise
    """
    if not model_name:
        return False
    
    # Strip provider prefixes
    model_without_provider = model_name
    for prefix in ['anthropic/', 'bedrock/', 'vertex_ai/']:
        if model_name.startswith(prefix):
            model_without_provider = model_name[len(prefix):]
            break
    
    # Check our static list
    if model_without_provider in MODELS_SUPPORTING_WEB_FETCH:
        return True
    
    # Check base model name (without version suffix)
    base_model = model_without_provider.split('-2024-')[0].split('-2025-')[0]
    if base_model in MODELS_SUPPORTING_WEB_FETCH:
        return True
    
    # Auto-support for Claude 4+ models (Anthropic only)
    model_lower = model_without_provider.lower()
    if 'claude' in model_lower:
        import re
        # Match patterns like claude-4, claude-5, claude-sonnet-4, claude-opus-4, etc.
        version_match = re.search(r'claude-(?:sonnet-|opus-|haiku-)?(\d+)', model_lower)
        if version_match:
            version = int(version_match.group(1))
            if version >= 4:  # Claude 4 and later
                return True
    
    return False


def is_gpt6_luna_model(model_name: str) -> bool:
    """Check if a model is a GPT-6 Luna variant (with or without provider prefix)."""
    if not model_name or not isinstance(model_name, str):
        return False
    model = model_name.split("/")[-1].lower()
    return model == "gpt-6-luna" or model.startswith("gpt-6-luna-")


@lru_cache(maxsize=None)
def _warn_luna_sampling(model_name: str, has_effort: bool = True) -> None:
    """Say once per model that a reasoning setting leaves the sampling options out."""
    reason = (
        "another effort is set"
        if has_effort
        else "reasoning is set without effort 'none'"
    )
    logger.warning(
        "%s takes temperature and top_p only with reasoning effort 'none'; "
        "they are left out because %s.", model_name, reason,
    )


def luna_responses_sampling(params: dict) -> tuple:
    """Sampling options that a Responses request for GPT-6 Luna keeps.

    Luna takes them only with its reasoning off. A chosen temperature or top_p
    turns it off in ``params``, as on Chat Completions, unless reasoning is set.
    """
    names = ("temperature", "top_p")
    model = params.get("model") or ""
    if not is_gpt6_luna_model(model) or all(params.get(name) in (None, 1.0) for name in names):
        return ()
    reasoning = params.get("reasoning")
    if reasoning is None:
        params["reasoning"] = {"effort": "none"}
        logger.debug(
            "%s: setting reasoning effort to 'none' because %s is set.",
            model,
            ", ".join(name for name in names if params.get(name) not in (None, 1.0)),
        )
        return names
    if isinstance(reasoning, dict) and reasoning.get("effort") == "none":
        return names
    has_effort = isinstance(reasoning, dict) and bool(reasoning.get("effort"))
    _warn_luna_sampling(model, has_effort)
    return ()


def is_gpt6_model(model_name: str) -> bool:
    """Check if a model belongs to the GPT-6 family (with or without provider prefix).

    Matches ``gpt-6``, ``gpt-6-luna``, ``gpt-6.1-terra``, ``gpt-6.2-sol``,
    ``gpt-6.2-astra``, and dated snapshots (e.g. ``gpt-6.2-sol-2026-11-01``).
    Family membership does not imply support for the same reasoning effort
    levels or tool-calling endpoints.
    """
    if not model_name or not isinstance(model_name, str):
        return False
    model = model_name.split("/")[-1].lower()
    return model == "gpt-6" or model.startswith(("gpt-6-", "gpt-6."))


def _normalize_gpt6_reasoning_effort(effort: str, model_name: str) -> str | None:
    """Translate explicit GPT-6 aliases for Chat Completions and Responses."""
    level = effort.strip().lower()
    if level not in ("off", "minimal") or not is_gpt6_model(model_name):
        return effort
    if level == "minimal":
        return "low"

    model = model_name.rsplit("/", 1)[-1].lower()
    if is_gpt6_luna_model(model) or model == "gpt-6.1-terra":
        return "none"

    logger.debug(
        "Leaving reasoning effort unset for %s because off is unsupported or undocumented", model
    )
    return None


@lru_cache(maxsize=256)
def is_reasoning_model(model_name: str) -> bool:
    """
    Check if a model is a reasoning model (OpenAI o1/o3/gpt-5.x/gpt-6.x class).

    Reasoning models require ``max_completion_tokens`` instead of ``max_tokens``
    and reject several sampling params (temperature, top_p, etc.).

    Matches o1/o3/o4/gpt-5/gpt-6 by name, then trusts LiteLLM's
    ``supports_reasoning()`` only for providers whose reasoning models reject
    sampling params. Hybrid-thinking models (Claude, Gemini, Mistral, ...) also
    report ``supports_reasoning`` but accept temperature/top_p, so they are
    not reasoning models here.

    Args:
        model_name: The name of the model to check (with or without provider prefix)

    Returns:
        bool: True if the model is a reasoning model, False otherwise
    """
    if not model_name:
        return False

    model = model_name.split('/')[-1].lower()
    if model.startswith(('o1', 'o3', 'o4', 'gpt-5', 'gpt-6')):
        return True
    if model.startswith(('gpt-4', 'gpt-3.5')):
        # None reason; importing litellm to confirm it takes seconds. That import
        # also loaded the project's .env before the first request.
        from ..config.project_env import load_env_beside_litellm
        load_env_beside_litellm()
        return False

    try:
        litellm = _get_litellm()
        if litellm is not None and hasattr(litellm, 'supports_reasoning'):
            if litellm.supports_reasoning(model=model_name):
                provider = litellm.get_llm_provider(model=model_name)[1]
                return provider in _SAMPLING_STRICT_REASONING_PROVIDERS
    except Exception:
        logger.debug("is_reasoning_model(%r): litellm lookup failed", model_name, exc_info=True)
    return False


# Providers whose LiteLLM "reasoning" models reject sampling params.
_SAMPLING_STRICT_REASONING_PROVIDERS = frozenset(
    {"openai", "azure", "azure_ai", "text-completion-openai", "xai"}
)


def litellm_provider(model_name: str):
    """The provider LiteLLM sends ``model_name`` to, or ``None`` for a name it does not know."""
    try:
        from .._logging import configure_litellm
        configure_litellm()  # else it prints a hint for each unknown name
        return _get_litellm().get_llm_provider(model=model_name)[1]
    except Exception:  # an unknown name, or no LiteLLM
        return None


@lru_cache(maxsize=256)
def cannot_read_images(model_name: str) -> bool:
    """True only for a model that is known to read no images, such as o3-mini.

    ``supports_vision()`` is also False for a model that LiteLLM does not know.
    The names come first: the built-in OpenAI client should not load LiteLLM.
    """
    if not model_name:
        return False
    if any(p in _base_model_name(model_name) for p in ("o1-mini", "o1-preview", "o3-mini")):
        return True
    if _fallback_supports_vision(model_name):
        return False
    try:
        from .._logging import configure_litellm
        configure_litellm()  # else it prints a hint for each unknown name
        return _get_litellm().get_model_info(model=model_name).get("supports_vision") is False
    except Exception:  # an unknown name, or no LiteLLM
        return False


@lru_cache(maxsize=256)
def max_output_tokens(model_name: str):
    """Best-effort maximum *output* tokens for a model, or ``None`` if unknown.

    Reuses the same LiteLLM ``get_model_info`` lookup already relied on for
    input/context budgeting (``context/budgeter.py``), so the output budget can
    be derived from — and clamped to — the resolved model's real ceiling.

    Lazy and dependency-free: returns ``None`` when litellm is unavailable or
    the model is unknown, letting callers keep their existing constant default.

    Args:
        model_name: The name of the model to check (with or without provider prefix)

    Returns:
        Optional[int]: The model's maximum output tokens, or None if unknown.
    """
    if not model_name:
        return None

    litellm = None
    try:
        litellm = _get_litellm()
    except Exception:
        litellm = None
    if litellm is None:
        return None

    # Only ``max_output_tokens`` is a true output ceiling. The generic
    # ``max_tokens`` field is treated as a context-window limit elsewhere in
    # this codebase (see ``context/budgeter.py``), so substituting it here would
    # return an inflated ceiling and leave an over-limit request unclamped —
    # exactly the 400 this accessor exists to prevent. When output-specific
    # metadata is absent we return ``None`` and let the caller fall back.

    # Primary: litellm's get_model_info (handles provider inference).
    if hasattr(litellm, "get_model_info"):
        try:
            info = litellm.get_model_info(model=model_name)
            if info:
                out = _coerce_output_token_limit(info.get("max_output_tokens"))
                if out is not None:
                    return out
        except Exception:
            logger.debug("max_output_tokens(%r): litellm lookup failed", model_name, exc_info=True)

    # Fallback: the model_cost registry the context budgeter reads directly,
    # which resolves several names get_model_info raises on (e.g. bare
    # Anthropic ids). Mirrors context/budgeter.py's _litellm_model_info.
    try:
        model_cost = getattr(litellm, "model_cost", None)
        if model_cost:
            model_lower = model_name.lower()
            info = model_cost.get(model_lower)
            if info is None and "/" in model_name:
                info = model_cost.get(model_name.split("/")[-1].lower())
            if info:
                return _coerce_output_token_limit(info.get("max_output_tokens"))
    except Exception:
        logger.debug("max_output_tokens(%r): litellm lookup failed", model_name, exc_info=True)

    return None


def is_gemini_internal_tool(tool) -> bool:
    """
    Check if a tool is a Gemini internal tool and should be included in formatted tools.
    
    Gemini internal tools are single-key dictionaries with specific tool names.
    Examples: {"googleSearch": {}}, {"urlContext": {}}, {"codeExecution": {}}
    
    Args:
        tool: The tool to check
        
    Returns:
        bool: True if the tool is a recognized Gemini internal tool, False otherwise
    """
    if isinstance(tool, dict) and len(tool) == 1:
        tool_name = next(iter(tool.keys()))
        return tool_name in GEMINI_INTERNAL_TOOLS
    return False
