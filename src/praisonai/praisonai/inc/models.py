# praisonai/inc/models.py
# PERFORMANCE OPTIMIZED: Removed all LangChain imports
# Uses direct OpenAI SDK for fast startup (~600ms vs ~3200ms with langchain_openai)
import os
import hashlib
import logging
import threading
from collections import OrderedDict
from urllib.parse import urlparse
import importlib.util
from typing import Any

logger = logging.getLogger(__name__)

# Constants
LOCAL_SERVER_API_KEY_PLACEHOLDER = "not-needed"

# Process-wide cache of resolved SDK clients keyed by
# ``(model, base_url, api_key_fingerprint)`` so agents in the same crew — and
# across runs in a long-lived ``praisonai serve`` worker — share one client and
# its httpx connection pool / TLS context instead of allocating a fresh one per
# agent build. Bounded LRU.
#
# NOTE: an evicted client is deliberately NOT ``close()``d. Framework adapters
# (see ``framework_adapters/base.py``) hand the client straight to CrewAI/etc.,
# which retain it as the agent's ``llm`` for the whole run. Closing on eviction
# would shut a transport still in use once a long-lived worker resolves more
# than ``_CLIENT_CACHE_MAX`` distinct model/endpoint/credential combinations
# (Greptile P1). We simply drop our reference; the client's httpx pool is
# released by GC once the last external holder goes away.
_CLIENT_CACHE: "OrderedDict[tuple, Any]" = OrderedDict()
_CLIENT_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE_MAX = 64


def _client_cache_key(model, api_key, base_url):
    """Fingerprint the credentials so raw keys never sit in the cache key."""
    fingerprint = ""
    if api_key:
        h = hashlib.blake2b(digest_size=12)
        h.update(api_key.encode())
        fingerprint = h.hexdigest()
    return (model, base_url or "", fingerprint)


def _close_client(client):
    """Best-effort close of an SDK client that was never handed to a caller.

    Only used for the race-loser client in :meth:`PraisonAIModel.get_model`
    (a duplicate built concurrently and immediately discarded). Evicted cache
    entries are NOT closed — see the ``_CLIENT_CACHE`` note above.
    """
    close = getattr(client, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # pragma: no cover - defensive
            logger.debug("Failed to close evicted SDK client", exc_info=True)

# Provider prefixes handled directly by the built-in ladder in this module.
# Any prefix NOT in this set is delegated to praisonai.llm.registry so that
# user-registered providers (register_llm_provider(...)) take effect here.
_BUILTIN_MODEL_PREFIXES = frozenset(
    {"openai", "groq", "cohere", "ollama", "anthropic", "google", "openrouter"}
)

def _is_module_available(module_name: str) -> bool:
    """Safely check if a module spec is importable.

    Guards against missing parent packages (e.g. `google.generativeai`
    when the `google` namespace is absent) so test collection in a
    base install does not fail.
    """
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, AttributeError, ValueError):
        return False

# Use find_spec for fast availability checks (no actual import)
# This avoids the ~3200ms langchain_openai import at module load
OPENAI_AVAILABLE = _is_module_available("openai")
GOOGLE_GENAI_AVAILABLE = _is_module_available("google.generativeai")
ANTHROPIC_AVAILABLE = _is_module_available("anthropic")
COHERE_AVAILABLE = _is_module_available("cohere")

# Lazy import helpers for provider SDKs
def _get_openai_client():
    """Lazy import OpenAI client."""
    from openai import OpenAI
    return OpenAI

def _get_google_genai():
    """Lazy import Google Generative AI."""
    import google.generativeai as genai
    return genai

def _get_anthropic_client():
    """Lazy import Anthropic client."""
    from anthropic import Anthropic
    return Anthropic

def _get_cohere_client():
    """Lazy import Cohere client."""
    import cohere
    return cohere

class PraisonAIModel:
    def __init__(self, model=None, api_key_var=None, base_url=None, api_key=None):
        """
        Initializes the PraisonAIModel with the provided parameters or environment variables.

        Args:
            model (str, optional): The name of the OpenAI model. Defaults to None.
            api_key_var (str, optional): The environment variable name for the API key. Defaults to None.
            base_url (str, optional): The base URL for the OpenAI API. Defaults to None.
            api_key (str, optional): The explicit API key to use. Takes precedence over environment variables. Defaults to None.
        """
        self.model =  model or os.getenv("OPENAI_MODEL_NAME", "gpt-6-luna")
        if self.model.startswith("openai/"):
            self.api_key_var = "OPENAI_API_KEY"
            self.base_url = base_url or "https://api.openai.com/v1"
            self.model_name = self.model.replace("openai/", "")
        elif self.model.startswith("groq/"):
            self.api_key_var = "GROQ_API_KEY"
            self.base_url = base_url or "https://api.groq.com/openai/v1"
            self.model_name = self.model.replace("groq/", "")
        elif self.model.startswith("cohere/"):
            self.api_key_var = "COHERE_API_KEY"
            self.base_url = ""
            self.model_name = self.model.replace("cohere/", "")
        elif self.model.startswith("ollama/"):
            self.api_key_var = "OLLAMA_API_KEY"
            self.base_url = base_url or "http://localhost:11434/v1"
            self.model_name = self.model.replace("ollama/", "")
        elif self.model.startswith("anthropic/"):
            self.api_key_var = "ANTHROPIC_API_KEY"
            self.base_url = ""
            self.model_name = self.model.replace("anthropic/", "")
        elif self.model.startswith("google/"):
            self.api_key_var = "GOOGLE_API_KEY"
            self.base_url = ""
            self.model_name = self.model.replace("google/", "")
        elif self.model.startswith("openrouter/"):
            self.api_key_var = "OPENROUTER_API_KEY"
            self.base_url = base_url or "https://openrouter.ai/api/v1"
            self.model_name = self.model.replace("openrouter/", "")
        elif self._is_registered_provider() and not (
            base_url or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
        ):
            # A registered provider with no endpoint configured owns its own
            # credential chain: do not hand it OpenAI's key and api.openai.com.
            # Explicit api_key / api_key_var are still passed on.
            self.api_key_var = api_key_var
            self.base_url = ""
            self.model_name = self.model
            self.api_key = api_key or (os.environ.get(api_key_var) if api_key_var else None)
            logger.debug("Initialized PraisonAIModel for registered provider model %s", self.model)
            return
        else:
            custom_base = base_url or os.environ.get("OPENAI_API_BASE") or os.environ.get("OPENAI_BASE_URL")
            # OpenAI model ids never contain "/". An unknown "provider/model"
            # with no custom endpoint would be sent to api.openai.com and 404;
            # fail loudly instead. Custom endpoints (gateways, vLLM, proxies)
            # legitimately use slashed ids, so they pass through unchanged.
            if "/" in self.model and not custom_base and not self._is_registered_provider():
                raise ValueError(
                    f"Unknown LLM provider prefix {self.model.split('/', 1)[0]!r} in model "
                    f"{self.model!r}. Use one of {sorted(_BUILTIN_MODEL_PREFIXES)}, set "
                    f"base_url/OPENAI_API_BASE for an OpenAI-compatible endpoint, or "
                    f"register it via praisonai.llm.register_llm_provider()."
                )
            self.api_key_var = api_key_var or "OPENAI_API_KEY"
            self.base_url = custom_base or "https://api.openai.com/v1"
            self.model_name = self.model
        logger.debug(f"Initialized PraisonAIModel with model {self.model_name}, api_key_var {self.api_key_var}, and base_url {self.base_url}")

        # Get API key from environment
        self.api_key = api_key or os.environ.get(self.api_key_var)
        
        # For local servers, allow placeholder API key if base_url is set to non-OpenAI endpoint
        if not self.api_key and self.base_url:
            parsed_url = urlparse(self.base_url)
            is_local = (parsed_url.hostname in ["localhost", "127.0.0.1"] or 
                       "api.openai.com" not in self.base_url)
            if is_local:
                self.api_key = LOCAL_SERVER_API_KEY_PLACEHOLDER

        # A user-registered provider (llm.registry) owns its own credential
        # resolution, so defer the OpenAI-key requirement to it.
        if not self.api_key and self._is_registered_provider():
            return

        if not self.api_key:
            raise ValueError(
                f"{self.api_key_var} environment variable is required for the default OpenAI service. "
                f"For local servers, set {self.api_key_var}='{LOCAL_SERVER_API_KEY_PLACEHOLDER}' and OPENAI_API_BASE to your local endpoint."
            )


    def _is_registered_provider(self):
        """Return True if the model's provider prefix is a user-registered one.

        A non-built-in prefix (e.g. "bedrock/") that has been registered via
        ``register_llm_provider`` should be resolved through the registry rather
        than the built-in ladder. Never raises.
        """
        if "/" not in self.model:
            return False
        provider_id = self.model.split("/", 1)[0].lower()
        if provider_id in _BUILTIN_MODEL_PREFIXES:
            return False
        try:
            from praisonai.llm import has_llm_provider
            return bool(has_llm_provider(provider_id))
        except Exception:  # pragma: no cover - defensive
            return False

    def _resolve_registered_provider(self):
        """Resolve a user-registered LLM provider from ``praisonai.llm.registry``.

        Consults the extension point advertised in ``llm/registry.py`` so that
        ``register_llm_provider("bedrock", BedrockProvider)`` becomes visible to
        every framework adapter that goes through ``PraisonAIModel``. Only
        providers NOT covered by the built-in ladder below are resolved here;
        built-ins keep their existing fast, direct-SDK behaviour. Returns the
        resolved provider instance, or ``None`` when the prefix is not a
        registered provider (so the built-in ladder runs). If the prefix IS a
        registered provider but its construction fails, the error is propagated
        rather than masked behind the uncredentialed built-in OpenAI path.
        """
        if not self._is_registered_provider():
            return None
        try:
            from praisonai.llm import create_llm_provider
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug(
                "Registry import for %r failed (%s); "
                "falling back to built-in resolution.", self.model, exc
            )
            return None
        # Only pass credentials that were actually resolved. Injecting
        # ``api_key: None``/``base_url: ""`` would let a provider treat a
        # present-but-empty key as an explicit credential and skip its own
        # environment/credential chain (Greptile P2).
        config = {}
        if self.api_key:
            config["api_key"] = self.api_key
        if self.base_url:
            config["base_url"] = self.base_url
        # The provider is registered, so a construction failure is a real error
        # for the user's chosen provider — surface it rather than silently
        # continuing into the uncredentialed built-in OpenAI ladder, which would
        # otherwise mask the cause behind a misleading auth error (Greptile P1).
        return create_llm_provider(self.model, config=config or None)

    def get_model(self):
        """
        Returns an instance of the native SDK client with the configured parameters.
        
        PERFORMANCE: Uses direct SDK clients instead of LangChain wrappers.
        This saves ~2600ms on import (OpenAI SDK ~600ms vs langchain_openai ~3200ms).

        Returns:
            Client: An instance of the native SDK client (OpenAI, Anthropic, etc.)
        """
        # Extension point: honour user-registered providers (llm.registry) before
        # the built-in ladder so custom providers (e.g. "bedrock/...") take effect.
        # Registered providers own their own client lifecycle, so never cache them.
        registered = self._resolve_registered_provider()
        if registered is not None:
            get_client = getattr(registered, "get_client", None)
            if callable(get_client):
                return get_client()
            return registered

        key = _client_cache_key(self.model, self.api_key, self.base_url)
        with _CLIENT_CACHE_LOCK:
            client = _CLIENT_CACHE.get(key)
            if client is not None:
                _CLIENT_CACHE.move_to_end(key)
                return client

        client = self._build_client()

        with _CLIENT_CACHE_LOCK:
            existing = _CLIENT_CACHE.get(key)
            if existing is not None:
                # Another thread won the race; discard our client and reuse theirs.
                _CLIENT_CACHE.move_to_end(key)
                _close_client(client)
                return existing
            _CLIENT_CACHE[key] = client
            _CLIENT_CACHE.move_to_end(key)
            while len(_CLIENT_CACHE) > _CLIENT_CACHE_MAX:
                # Drop the LRU reference only; do NOT close it. An active agent
                # may still hold this exact client as its llm (Greptile P1).
                _CLIENT_CACHE.popitem(last=False)
        return client

    def _build_client(self):
        """Construct a fresh native SDK client for this model's provider."""
        if self.model.startswith("google/"):
            if GOOGLE_GENAI_AVAILABLE:
                genai = _get_google_genai()
                genai.configure(api_key=self.api_key)
                return genai.GenerativeModel(self.model_name)
            else:
                raise ImportError(
                    "Required package 'google-generativeai' not found. "
                    "Please install with 'pip install google-generativeai'"
                )
        elif self.model.startswith("cohere/"):
            if COHERE_AVAILABLE:
                cohere = _get_cohere_client()
                return cohere.Client(api_key=self.api_key)
            else:
                raise ImportError(
                    "Required package 'cohere' not found. "
                    "Please install with 'pip install cohere'"
                )
        elif self.model.startswith("anthropic/"):
            if ANTHROPIC_AVAILABLE:
                Anthropic = _get_anthropic_client()
                return Anthropic(api_key=self.api_key)
            else:
                raise ImportError(
                    "Required package 'anthropic' not found. "
                    "Please install with 'pip install anthropic'"
                )
        elif OPENAI_AVAILABLE:
            OpenAI = _get_openai_client()
            return OpenAI(api_key=self.api_key, base_url=self.base_url)
        else:
            raise ImportError(
                "Required package 'openai' not found. "
                "Please install with 'pip install openai'"
            )
