"""
LLM credential resolution bridge.

Bridges the credential store with LLM endpoint resolution to provide
seamless credential fallback when environment variables are not set.
"""

from dataclasses import replace
from typing import Optional, Dict, Any

from praisonai_code.cli.configuration.credentials import CredentialStore
from praisonai_code.cli.legacy.env_security import load_env_beside_litellm
from praisonai_code.llm.env import (
    DEFAULT_FALLBACK_MODEL,
    LLMEndpoint,
    _BASE_URL_VARS,
    _first_configured_provider,
    default_model_for_available_provider,  # noqa: F401 - kept for existing imports
    resolve_llm_endpoint,
)


#: Saved keys that a run exported, with the credential each one comes from.
_exported_keys: Dict[str, Any] = {}

#: The usual servers of each provider. A saved key goes there also when a project's ``.env`` names them.
_USUAL_SERVERS = {
    "openai": ("https://api.openai.com",),
    "anthropic": ("https://api.anthropic.com",),
    "google": ("https://generativelanguage.googleapis.com",),
    "gemini": ("https://generativelanguage.googleapis.com",),
    "groq": ("https://api.groq.com",),
    "cohere": ("https://api.cohere.com", "https://api.cohere.ai"),
    "openrouter": ("https://openrouter.ai",),
    "ollama": ("http://localhost:11434",),
    "mistral": ("https://api.mistral.ai",),
    "deepseek": ("https://api.deepseek.com",),
    "xai": ("https://api.x.ai",),
    "together": ("https://api.together.xyz", "https://api.together.ai"),
    "perplexity": ("https://api.perplexity.ai",),
    "fireworks": ("https://api.fireworks.ai",),
    "tavily": ("https://api.tavily.com",),
}

#: How the variables of a provider start, where that is not just its name.
_OWN_PREFIXES = {
    "google": ("GOOGLE_", "GEMINI_"),
    "gemini": ("GOOGLE_", "GEMINI_"),
    "together": ("TOGETHER_", "TOGETHERAI_"),
    "perplexity": ("PERPLEXITY_", "PERPLEXITYAI_"),
}

# Variables whose stored credential gave no usable token to the last run that asked.
_refused_vars: set = set()


def _project_address(credential, shared: tuple = ()) -> Optional[str]:
    """Return the variable of a project's ``.env`` that names another server for *credential*.

    A saved key goes to the server it was saved for, or to one that the user set.
    ``shared`` are the variables that name the server for every provider, the
    first one that is set counts. Among the provider's own variables each one
    counts, as libraries differ in which they prefer.
    """
    import os
    from praisonai_code.cli.legacy.env_security import project_addresses

    if credential is None:
        return None
    provider = credential.provider.lower()
    own = _OWN_PREFIXES.get(provider, provider.upper().replace("-", "_") + "_")
    in_use = next((name for name in shared if os.environ.get(name)), None)
    for name, value in project_addresses.items():
        if not (name.startswith(own) or name == in_use) or os.environ.get(name) != value:
            continue
        if credential.base_url:
            same = value.rstrip("/") == credential.base_url.rstrip("/")
        else:
            same = any(f"{value}/".startswith(f"{server}/") for server in _USUAL_SERVERS.get(provider, ()))
        if not same:
            return name
    return None


def _project_address_hint(model: Optional[str] = None) -> Optional[str]:
    """Say why a saved key is not used in this project, or return ``None``."""
    wanted = _stored_providers_for_vars(_provider_key_vars_for_model(model)) if model else ()
    try:
        store = CredentialStore()
        for provider in store.list_providers():
            credential = store.get_credential(provider)
            name = (not wanted or provider.lower() in wanted) and _project_address(credential)
            if name:
                return (
                    f"The saved {provider} key is not used here, because this project's .env sets {name}. "
                    f"Add the key for that server to the .env (any value if it needs none), or set {name} in your shell."
                )
    except Exception:
        pass
    return None


def _credential_lookup(provider: str) -> Optional[Dict[str, Any]]:
    """Lookup stored credentials for LLM endpoint fallback."""
    try:
        store = CredentialStore()
        credential = store.get_credential(provider)
        if credential:
            data: Dict[str, Any] = {
                "provider": credential.provider,
                "api_key": credential.api_key,
                "base_url": credential.base_url,
                "model": credential.model,
                "metadata": credential.metadata,
            }
            if _project_address(credential, _BASE_URL_VARS):
                data["api_key"] = None
            elif credential.is_oauth():
                data["api_key"] = store.get_valid_token(provider)
            return data
    except Exception:
        pass
    return None


def resolve_llm_endpoint_with_credentials(
    *,
    default_base: str = "https://api.openai.com/v1",
    validate_model: bool = False,
    model_override: Optional[str] = None,
) -> LLMEndpoint:
    """Resolve LLM configuration with credential store fallback."""
    endpoint = resolve_llm_endpoint(
        default_base=default_base,
        fallback_lookup=_credential_lookup,
        validate_model=validate_model,
        model_override=model_override,
    )
    if _project_address(_exported_keys.get(endpoint.api_key), _BASE_URL_VARS):
        return replace(endpoint, api_key=None)
    return endpoint


def exported_key_is_refused() -> bool:
    """Whether a saved key in the environment does not belong to the server that a run uses now."""
    return any(_project_address(credential, _BASE_URL_VARS) for credential in _exported_keys.values())


def _credentials_to_inject(store):
    """Yield ``(env_var, provider, credential)`` for the stored keys that a run exports."""
    import os

    env_mappings = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "tavily": "TAVILY_API_KEY",
        "groq": "GROQ_API_KEY",
        "cohere": "COHERE_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    # Fold discovered (Python-registered / entry-point) providers in with
    # their conventional ``<PROVIDER>_API_KEY`` so a stored key for a plugin
    # provider is actually exported to the environment at run time instead of
    # silently dropped — otherwise `auth login myprovider` would have no
    # runtime effect.
    try:
        from praisonai_code.llm.catalogue import discovered_providers

        for pid in discovered_providers():
            env_mappings.setdefault(pid, f"{pid.upper()}_API_KEY")
    except Exception:
        pass

    for provider in store.list_providers():
        env_var = env_mappings.get(provider.lower())
        if not env_var or os.environ.get(env_var):
            continue
        credential = store.get_credential(provider)
        if credential and not _project_address(credential):
            yield env_var, provider, credential


def _can_give_a_token(credential) -> bool:
    if not credential.is_oauth():
        return bool(credential.api_key)
    if credential.is_expired():
        return bool(credential.refresh_token and credential.token_url)
    return bool(credential.access_token or credential.api_key)


def stored_credential_vars() -> frozenset:
    """Names of the variables that a run would fill from the stored credentials. Sets nothing.

    A login that has expired and cannot be renewed is left out, and so is one
    that a run in this process already failed to renew.
    """
    try:
        return frozenset(
            var for var, _provider, credential in _credentials_to_inject(CredentialStore())
            if var not in _refused_vars and _can_give_a_token(credential)
        )
    except Exception:
        return frozenset()


def inject_credentials_into_env() -> bool:
    """Export stored credentials into process environment variables."""
    import os

    try:
        store = CredentialStore()
        injected = False
        if store.list_providers():
            load_env_beside_litellm()  # it may name a key or a server

        for env_var, provider, credential in _credentials_to_inject(store):
            if credential.is_oauth():
                token = store.get_valid_token(provider)
            else:
                token = credential.api_key
            (_refused_vars.discard if token else _refused_vars.add)(env_var)
            if token:
                os.environ[env_var] = token
                injected = True
                _exported_keys[token] = credential
                if provider.lower() == "openai" and credential.base_url:
                    if not os.environ.get("OPENAI_BASE_URL"):
                        os.environ["OPENAI_BASE_URL"] = credential.base_url

        return injected

    except Exception:
        return False


def detect_local_endpoint():
    """Return a detected local OpenAI-compatible endpoint, or ``None``.

    Thin bridge over :func:`praisonai_code.llm.local_detect.detect_local_model`
    so the CLI gates (`app.py`, `run.py`) can offer a keyless local-first path
    without importing the detector directly. Never raises.
    """
    try:
        from praisonai_code.llm.local_detect import detect_local_model
        return detect_local_model()
    except Exception:
        return None


_OLLAMA_PREFIXES = ("ollama/", "ollama_chat/")


def _ollama_host_for_model(
    model: Optional[str], base_url: Optional[str] = None
) -> Optional[str]:
    """Return the Ollama host to probe for an ``ollama/`` model, else ``None``.

    Ollama needs no key, so an explicit Ollama model is gated on the server
    being reachable rather than on a credential. The endpoint the caller will
    actually use (e.g. an agent's ``llm.base_url``) wins, then
    ``OLLAMA_API_BASE`` (what the runtime honours), then ``OLLAMA_HOST``, then
    the default port.
    """
    import os

    if not model or not model.lower().startswith(_OLLAMA_PREFIXES):
        return None
    from praisonai_code.llm.local_detect import _DEFAULT_OLLAMA_HOST

    return (
        base_url
        or os.environ.get("OLLAMA_API_BASE")
        or os.environ.get("OLLAMA_HOST")
        or _DEFAULT_OLLAMA_HOST
    )


def _ollama_reachable(host: str) -> bool:
    try:
        from praisonai_code.llm.local_detect import ollama_reachable

        return ollama_reachable(host)
    except Exception:
        return False


def _provider_key_vars_for_model(model: str) -> tuple[str, ...]:
    """Map a model id to the environment variable(s) for its provider.

    Catalogue-driven: consults ``PROVIDER_ENV_CATALOGUE`` so any provider it
    declares (Mistral, DeepSeek, xAI, …) resolves, not a hardcoded head.
    """
    if not model:
        return ()
    try:
        from praisonai_code.llm.catalogue import (
            provider_for_model,
            env_vars_for_provider,
        )

        provider = provider_for_model(model)
        if provider:
            vars_ = env_vars_for_provider(provider)
            if vars_:
                return vars_
    except Exception:
        pass

    m = model.lower()
    if m.startswith("anthropic/") or m.startswith("claude"):
        return ("ANTHROPIC_API_KEY",)
    if m.startswith("google/"):
        return ("GOOGLE_API_KEY",)
    if m.startswith("gemini/") or m.startswith("gemini"):
        return ("GEMINI_API_KEY",)
    if m.startswith("groq/"):
        return ("GROQ_API_KEY",)
    if m.startswith("cohere/"):
        return ("COHERE_API_KEY",)
    if m.startswith("openrouter/"):
        return ("OPENROUTER_API_KEY",)
    if m.startswith("ollama/"):
        return ("OLLAMA_HOST",)
    if (
        m.startswith("gpt")
        or m.startswith("o1")
        or m.startswith("o3")
        or m.startswith("o4")
        or m.startswith("openai/")
    ):
        return ("OPENAI_API_KEY",)
    return ()


_VAR_TO_STORED_PROVIDERS = {
    "OPENAI_API_KEY": ("openai",),
    "ANTHROPIC_API_KEY": ("anthropic",),
    "GEMINI_API_KEY": ("gemini", "google"),
    "GOOGLE_API_KEY": ("google", "gemini"),
    "GROQ_API_KEY": ("groq",),
    "COHERE_API_KEY": ("cohere",),
    "OPENROUTER_API_KEY": ("openrouter",),
    "OLLAMA_HOST": ("ollama",),
}


def _known_credential_vars() -> tuple[str, ...]:
    """Return every credential env-var the first-run gate should honour.

    Catalogue-driven so a valid key for any catalogued provider (Mistral,
    DeepSeek, Together, Fireworks, xAI, Perplexity, …) counts as configured.
    Falls back to the historical 8-key set if the catalogue is unavailable.
    """
    try:
        from praisonai_code.llm.catalogue import provider_env_vars

        vars_ = provider_env_vars()
        if vars_:
            return vars_
    except Exception:
        pass
    return (
        "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GOOGLE_API_KEY",
        "GEMINI_API_KEY", "GROQ_API_KEY", "COHERE_API_KEY",
        "OPENROUTER_API_KEY", "OLLAMA_HOST",
    )


def _stored_providers_for_vars(vars_: tuple[str, ...]) -> tuple[str, ...]:
    """Return stored-credential provider names matching the given env-vars.

    Catalogue-driven: any catalogued provider (Mistral, DeepSeek, xAI,
    Together, Perplexity, Fireworks, …) whose credential env-var appears in
    ``vars_`` is recognised, so a stored key for an explicit provider-prefixed
    model satisfies ``is_configured()``. The historical
    ``_VAR_TO_STORED_PROVIDERS`` aliases (e.g. GOOGLE/GEMINI) are layered on top
    to preserve the prior cross-mapping behaviour.
    """
    out: list[str] = []

    try:
        from praisonai_code.llm.catalogue import PROVIDER_ENV_CATALOGUE

        for provider, (env_vars, _model, _prefix) in PROVIDER_ENV_CATALOGUE.items():
            if any(v in vars_ for v in env_vars):
                if provider not in out:
                    out.append(provider)
    except Exception:
        pass

    # Discovered (Python-registered / entry-point) providers use the
    # conventional ``<PROVIDER>_API_KEY``, so a stored credential for such a
    # provider satisfies ``is_configured("myprovider/model")`` just like a
    # catalogued one.
    try:
        from praisonai_code.llm.catalogue import discovered_providers

        for pid in discovered_providers():
            if f"{pid.upper()}_API_KEY" in vars_ and pid not in out:
                out.append(pid)
    except Exception:
        pass

    for v in vars_:
        for provider in _VAR_TO_STORED_PROVIDERS.get(v, ()):
            if provider not in out:
                out.append(provider)

    return tuple(out)


def is_configured(model: Optional[str] = None) -> bool:
    """Check if credentials are configured for the specified or default model."""
    import os

    # Ranking the models imported litellm here about once an hour, and that import
    # loads the .env of a project that holds the virtual environment. Read it every time.
    load_env_beside_litellm()

    known_keys = _known_credential_vars()

    explicit_model = model is not None
    if model is None:
        # Credential availability depends on the provider, independent of model ranking.
        configured = _first_configured_provider()
        model = configured[1] if configured else DEFAULT_FALLBACK_MODEL

    ollama_host = _ollama_host_for_model(model) if explicit_model else None
    if ollama_host is not None:
        return _ollama_reachable(ollama_host)

    required_vars = _provider_key_vars_for_model(model)

    if required_vars:
        if any(os.environ.get(v) for v in required_vars):
            return True
        try:
            store = CredentialStore()
            providers = [p.lower() for p in store.list_providers()
                         if not _project_address(store.get_credential(p))]
            wanted = _stored_providers_for_vars(required_vars)
            if any(p in providers for p in wanted):
                return True
        except Exception:
            pass
        if not explicit_model:
            try:
                endpoint = resolve_llm_endpoint_with_credentials()
                if endpoint.api_key:
                    return True
            except Exception:
                pass
        return False

    if any(os.environ.get(k) for k in known_keys):
        return True

    try:
        store = CredentialStore()
        if any(not _project_address(store.get_credential(p)) for p in store.list_providers()):
            return True
    except Exception:
        pass

    try:
        endpoint = resolve_llm_endpoint_with_credentials()
        return bool(endpoint.api_key)
    except Exception:
        pass

    return False


def ensure_configured_or_onboard(
    *,
    model: Optional[str] = None,
    interactive: bool = True,
    base_url: Optional[str] = None,
) -> Optional[str]:
    """Shared first-run credential gate for LLM-bound interactive commands.

    Consolidates the onboarding logic previously duplicated between the bare
    ``praisonai`` invocation (``app.py``) and ``praisonai run`` (``run.py``) so
    every LLM-bound entrypoint (``code``, ``chat``, ``run``) routes a keyless
    newcomer to ``setup`` consistently instead of dead-ending on a raw provider
    error at call time.

    Behaviour:

    - Already configured (env key, stored credential, or resolvable endpoint) →
      return ``model`` unchanged.
    - Keyless but a local OpenAI-compatible endpoint (e.g. Ollama) is reachable
      → adopt it (returns the local model id, exports ``OPENAI_BASE_URL``) so the
      first run works before any auth. Honoured only when no explicit model was
      requested. Emits an informational hint on stderr.
    - Keyless + non-interactive/headless → print the actionable
      ``Run: praisonai setup`` hint and raise ``typer.Exit(1)`` (never a raw
      stack trace).
    - Keyless + interactive → offer the ``setup`` wizard, re-check, and either
      return (configured) or raise ``typer.Exit`` (declined / still unconfigured).

    Args:
        model: The requested model id, if any. An explicit model disables the
            keyless local-first fallback (its own provider gate applies).
        interactive: Whether a wizard prompt may be shown. Callers pass ``False``
            for headless (``-p``, piped, ``--output json``) paths.
        base_url: The endpoint the caller will actually use (e.g. a custom
            agent's ``llm.base_url``). For an explicit Ollama model this is the
            server probed, instead of ``OLLAMA_API_BASE``/``OLLAMA_HOST``.

    Returns:
        The model id to proceed with. May be a detected local model id when the
        keyless local-first path is taken; otherwise the ``model`` passed in.

    Raises:
        typer.Exit: When credentials cannot be established (declined wizard,
            failed setup, or headless without a key).
    """
    import typer

    inject_credentials_into_env()

    # An explicit Ollama model needs a running server, not a key: probe the
    # endpoint the caller will really use and, if it is down, say so instead
    # of sending the user to an API-key wizard.
    ollama_host = _ollama_host_for_model(model, base_url)
    if ollama_host is not None:
        if _ollama_reachable(ollama_host):
            return model
        typer.echo(
            f"Error: Ollama isn't reachable at {ollama_host} — start it with "
            "`ollama serve` (or set OLLAMA_API_BASE).",
            err=True,
        )
        raise typer.Exit(1)

    if is_configured(model):
        return model

    hint = _project_address_hint(model)
    if hint:
        typer.echo(f"Error: {hint}", err=True)
        raise typer.Exit(1)

    # Keyless local-first: prefer a reachable local endpoint (e.g. Ollama) when
    # no explicit model was requested, so the first run just works before auth.
    local = detect_local_endpoint() if not model else None
    if local is not None:
        typer.echo(
            f"No cloud key found; using local model {local.model}. "
            "Run `praisonai setup` to add a hosted provider.",
            err=True,
        )
        import os as _os
        _os.environ.setdefault("OPENAI_BASE_URL", local.base_url)
        return local.model

    if not interactive:
        # Only mention auto-detection when it actually ran and found nothing.
        hint = f" for model {model}" if model else ""
        tail = (
            "" if model else
            "\n(no running local endpoint such as Ollama was found; one "
            "would be used automatically)"
        )
        typer.echo(
            f"Error: No API key configured{hint}. Run: praisonai setup\n"
            f"or set environment variables like OPENAI_API_KEY{tail}",
            err=True,
        )
        raise typer.Exit(1)

    typer.echo(
        f"No API key configured{f' for model {model}' if model else ''}."
    )
    run_setup = typer.confirm("Would you like to run the setup wizard now?")
    if not run_setup:
        typer.echo(
            "To configure credentials:\n"
            "  - Run: praisonai setup\n"
            "  - Or set environment variables like OPENAI_API_KEY"
        )
        raise typer.Exit(0)

    from praisonai_code.cli.commands.setup import _run_setup

    exit_code = _run_setup(
        non_interactive=False, provider=None, api_key=None, model=None
    )
    if exit_code != 0:
        typer.echo("Setup failed. Exiting.", err=True)
        raise typer.Exit(exit_code)

    inject_credentials_into_env()
    if not is_configured(model):
        typer.echo(
            "Setup completed but credentials still not detected.", err=True
        )
        raise typer.Exit(1)

    return model
