"""Runtime model switching for bot/gateway sessions (Issue #7486).

``/model`` used to store a bare model name and ``chat()`` copied it onto
``agent.llm`` for one turn. A real ``Agent`` caches the outbound client the
first time a turn runs, so re-assigning the name alone left the old client
(and therefore the old model/provider) serving every later turn, and the
override lived only in a process-local dict.

This module owns the small, self-contained pieces that complete the runtime
tier:

* :class:`ModelOverride` — model plus the optional non-secret connection
  parts (``provider``, ``base_url``) a switch may change together.
* :func:`parse_model_override_args` — ``/model <name> [--provider p]
  [--base-url url]`` parsing shared by every channel adapter
  (``_parse_model_args`` also reports ``--once``).
* :func:`capture_agent_config` / :func:`configured_agent_view` — an unchanged
  snapshot of the agent's configured model/connection settings, so a switch
  built while another turn has temporarily swapped the shared agent still
  starts from the original configuration.
* :func:`needs_new_client` / :func:`build_client` — decide whether the
  session's client must be rebuilt and build it from the *agent's* own
  credentials/options, so a warm shared agent is never mutated permanently.
* :func:`swap_agent_client` / :func:`swap_agent_model` — install the switch
  for one turn and return a zero-arg restore callable. Restoring is what keeps
  one user's model/provider from leaking into another user on a shared agent.

Secrets are never part of the override: an API key is re-resolved from the
agent/environment each time, so nothing secret is persisted. When a switch
names an endpoint that is not the configured one (and the caller was not
trusted to approve it), the existing provider credential is not attached to
that address.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import logging
import shlex
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

#: Session-store metadata key holding the persisted (non-secret) override.
MODEL_OVERRIDE_METADATA_KEY = "bot_model_override"

#: Placeholder used for user-supplied endpoints that must not receive the
#: operator's real provider key. It satisfies OpenAI-compatible clients that
#: require a non-empty key without ever exposing a secret.
_NON_SECRET_API_KEY = "not-needed"

logger = logging.getLogger(__name__)


class ModelSwitchError(ValueError):
    """The requested runtime model switch cannot be applied."""


def _is_local_host(host: str) -> bool:
    host = (host or "").lower()
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def _validate_base_url(url: str) -> str:
    """Validate an endpoint URL without echoing credentials in errors."""
    try:
        parts = urlsplit(url)
        # Accessing ``port`` validates an invalid port (e.g. ``:wrong``) that
        # urlsplit itself leaves alone.
        _ = parts.port
        host = parts.hostname
    except ValueError as exc:
        raise ModelSwitchError(
            "The endpoint URL is invalid (check the scheme, host, and port)."
        ) from exc
    if parts.scheme.lower() not in ("http", "https") or not host:
        raise ModelSwitchError(
            "The endpoint URL must be an http(s) URL with a host."
        )
    if parts.query or parts.fragment:
        raise ModelSwitchError(
            "Endpoint URLs with query parameters or fragments are not supported."
        )
    if parts.scheme.lower() == "http" and not _is_local_host(host):
        raise ModelSwitchError(
            "Endpoint URL must use HTTPS (plain HTTP is allowed only for local addresses)."
        )
    return url


@dataclasses.dataclass(frozen=True)
class ModelOverride:
    """A runtime model switch: the model plus optional connection parts."""

    model: str
    provider: str | None = None
    base_url: str | None = None
    #: Set only when a trusted operator explicitly approved an endpoint that
    #: differs from the configured one. Persisted so an approved switch keeps
    #: its established credential routing across restarts; never a secret.
    allow_existing_credentials: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ModelSwitchError("A model name is required (e.g. /model gpt-6-luna).")
        if self.provider is not None:
            if not isinstance(self.provider, str):
                raise ModelSwitchError("The provider must be a string.")
            object.__setattr__(self, "provider", self.provider.strip().lower() or None)
        if self.base_url is not None:
            if not isinstance(self.base_url, str):
                raise ModelSwitchError("The endpoint URL must be a string.")
            base_url = self.base_url.strip()
            if base_url:
                object.__setattr__(self, "base_url", _validate_base_url(base_url))
            else:
                object.__setattr__(self, "base_url", None)
        object.__setattr__(
            self, "allow_existing_credentials", bool(self.allow_existing_credentials)
        )

    @property
    def api_model(self) -> str:
        """The name sent to an OpenAI-compatible endpoint (prefix stripped)."""
        model = self.model.strip()
        lower = model.lower()
        for prefix in (self.provider, "openai"):
            if prefix and lower.startswith(f"{prefix}/"):
                return model.split("/", 1)[1]
        return model

    @property
    def runtime_model(self) -> str:
        """The litellm-style model string used by the custom (``LLM``) path."""
        if self.provider:
            return f"{self.provider}/{self.api_model}"
        return self.model.strip()

    @property
    def provider_id(self) -> str | None:
        """Explicit provider, else the provider inferred from the model name."""
        return self.provider or _resolve_provider(self.model)

    def fingerprint(self) -> tuple[str, str, str | None, str | None, bool]:
        return (
            self.api_model,
            self.runtime_model,
            self.provider,
            self.base_url,
            self.allow_existing_credentials,
        )

    @property
    def display_base_url(self) -> str | None:
        """Credential-free endpoint suitable for chat replies."""
        return _redacted_base_url(self.base_url) if self.base_url else None

    def to_metadata(self) -> dict[str, Any]:
        """Non-secret parts persisted on the session record."""
        payload: dict[str, Any] = {"model": self.model.strip()}
        if self.provider:
            payload["provider"] = self.provider
        if self.base_url:
            payload["base_url"] = _redacted_base_url(self.base_url)
        if self.allow_existing_credentials:
            # Persist operator approval for endpoint-less provider switches too
            # so shared-session authorization survives a restart.
            payload["allow_existing_credentials"] = True
        return payload

    @classmethod
    def from_metadata(cls, payload: Any) -> ModelOverride | None:
        if not isinstance(payload, dict):
            return None
        model = payload.get("model")
        if not isinstance(model, str) or not model.strip():
            return None
        provider = payload.get("provider")
        base_url = payload.get("base_url")
        try:
            return cls(
                model=model,
                provider=(
                    provider
                    if isinstance(provider, str) and provider.strip()
                    else None
                ),
                base_url=(
                    base_url
                    if isinstance(base_url, str) and base_url.strip()
                    else None
                ),
                allow_existing_credentials=(
                    payload.get("allow_existing_credentials") is True
                ),
            )
        except ModelSwitchError:
            # A corrupt persisted endpoint must not crash every later turn.
            return None


def _redacted_base_url(url: str) -> str:
    """Strip ``user:pass@`` from a URL before it is persisted.

    A ``base_url`` may carry credentials; those are secrets and must never
    reach the transcript store. The full URL still drives this process. If the
    authority cannot be parsed safely this raises instead of returning the
    original credential-bearing value.
    """
    if "@" not in url:
        return url
    try:
        parts = urlsplit(url)
        username = parts.username
        password = parts.password
        port = parts.port
        if not username and not password:
            return url
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"{host}:{port}" if port else host
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError as exc:
        raise ModelSwitchError(
            "The endpoint URL is invalid and cannot be stored safely."
        ) from exc


def coerce_override(value: Any) -> ModelOverride | None:
    """Accept a ``ModelOverride`` or the legacy bare model string."""
    if value is None:
        return None
    if isinstance(value, ModelOverride):
        return value
    if isinstance(value, str):
        return ModelOverride(model=value)
    raise ModelSwitchError(f"Unsupported model override: {value!r}")


def _resolve_provider(model_name: str | None) -> str | None:
    """Canonical provider id for a model name (explicit prefix wins)."""
    if not isinstance(model_name, str) or not model_name:
        return None
    try:
        from praisonaiagents.llm.model_providers import resolve_provider

        resolved = resolve_provider(model_name)
    except Exception:  # noqa: BLE001 - very old core / broken plugin
        resolved = (
            model_name.split("/", 1)[0].lower() if "/" in model_name else None
        )
    return resolved.lower() if isinstance(resolved, str) and resolved else None


def parse_model_override_args(raw: Any) -> tuple[str | None, str | None, str | None]:
    """Split a ``/model`` argument string into ``(model, provider, base_url)``.

    Accepts ``--provider <p>`` / ``--provider=<p>`` and ``--base-url <url>`` /
    ``--base-url=<url>`` in any position. Returns ``(None, None, None)`` for an
    empty argument (the "report current model" form) and raises
    :class:`ModelSwitchError` for an unknown flag so a typo is visible instead
    of silently becoming a model name. ``--once`` is accepted but not reported
    here; ``/model`` itself reads it through :func:`_parse_model_args`.
    """
    model, provider, base_url, _once = _parse_model_args(raw)
    return model, provider, base_url


def _parse_model_args(raw: Any) -> tuple[str | None, str | None, str | None, bool]:
    """Split a ``/model`` argument into ``(model, provider, base_url, once)``."""
    if raw is None:
        return None, None, None, False
    text = str(raw).strip()
    if not text:
        return None, None, None, False
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ModelSwitchError(f"Could not parse /model arguments: {exc}") from exc

    model = None
    provider = None
    base_url = None
    once = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "--once":
            once = True
        elif token.startswith("--provider="):
            provider = token.split("=", 1)[1]
        elif token == "--provider":
            index += 1
            if index >= len(tokens):
                raise ModelSwitchError("--provider needs a provider name.")
            provider = tokens[index]
        elif token.startswith(("--base-url=", "--base_url=")):
            base_url = token.split("=", 1)[1]
        elif token in ("--base-url", "--base_url"):
            index += 1
            if index >= len(tokens):
                raise ModelSwitchError("--base-url needs a URL.")
            base_url = tokens[index]
        elif token.startswith("-"):
            raise ModelSwitchError(f"Unknown option {token!r} for /model.")
        elif model is None:
            model = token
        else:
            raise ModelSwitchError(
                f"Only one model name is accepted (/model {model} {token})."
            )
        index += 1

    if model is None:
        raise ModelSwitchError("A model name is required (e.g. /model gpt-6-luna).")
    return model, provider or None, base_url or None, once


# ---------------------------------------------------------------------------
# Unchanged snapshot of the agent's configured LLM settings
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class AgentConfigSnapshot:
    """The agent's original (non-turn) LLM configuration."""

    model: str | None
    base_url: str | None
    api_key: str | None
    auth: str | None
    init_params: dict[str, Any] | None
    option_kwargs: dict[str, Any]
    using_custom_llm: bool
    live_instance: Any
    openai_client: Any

    def fingerprint(self) -> tuple[Any, ...]:
        init_items = None
        if isinstance(self.init_params, dict):
            init_items = tuple(sorted(
                (str(k), repr(v)) for k, v in self.init_params.items()
            ))
        return (
            self.model,
            self.base_url,
            self.api_key,
            self.auth,
            init_items,
            tuple(sorted((str(k), repr(v)) for k, v in self.option_kwargs.items())),
            self.using_custom_llm,
            id(self.live_instance) if self.live_instance is not None else None,
            id(self.openai_client) if self.openai_client is not None else None,
        )


def _first_nonempty(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
    return None


def capture_agent_config(agent: Any) -> AgentConfigSnapshot:
    """Capture an unchanged copy of the agent's configured model/connection."""
    init_raw = getattr(agent, "_llm_init_params", None)
    init_params = dict(init_raw) if isinstance(init_raw, dict) else None
    options_raw = getattr(agent, "_llm_option_kwargs", None)
    option_kwargs = dict(options_raw) if isinstance(options_raw, dict) else {}
    live = getattr(agent, "_llm_instance", None)
    openai_client = getattr(agent, "_Agent__openai_client", None)

    model = _first_nonempty(
        (init_params or {}).get("model"),
        getattr(agent, "llm", None),
        getattr(live, "model", None),
    )
    base_url = _first_nonempty(
        (init_params or {}).get("base_url"),
        getattr(agent, "_openai_base_url", None),
        getattr(agent, "base_url", None),
        getattr(live, "base_url", None),
        getattr(openai_client, "base_url", None),
    )
    api_key = _first_nonempty(
        (init_params or {}).get("api_key"),
        getattr(agent, "_openai_api_key", None),
        getattr(agent, "api_key", None),
        getattr(live, "api_key", None),
        getattr(openai_client, "api_key", None),
    )
    auth = _first_nonempty(
        (init_params or {}).get("auth"),
        getattr(agent, "auth", None),
        getattr(live, "_auth_provider_id", None),
    )
    using_custom = bool(
        getattr(agent, "_using_custom_llm", False)
        or init_params is not None
        or live is not None
    )
    return AgentConfigSnapshot(
        model=model,
        base_url=base_url,
        api_key=api_key,
        auth=auth,
        init_params=init_params,
        option_kwargs=option_kwargs,
        using_custom_llm=using_custom,
        live_instance=live,
        openai_client=openai_client,
    )


class _ConfiguredAgentView:
    """Agent-shaped view backed by an :class:`AgentConfigSnapshot`.

    Builders (and tests that monkeypatch them) keep reading the same attribute
    names they would from a real agent, but never observe another turn's
    temporary swap on the shared instance.
    """

    def __init__(self, agent: Any, snapshot: AgentConfigSnapshot) -> None:
        self._agent = agent
        self._snapshot = snapshot
        self._snapshot_key = snapshot.fingerprint()
        self.llm = snapshot.model if snapshot.model is not None else getattr(agent, "llm", None)
        self.base_url = snapshot.base_url
        self.api_key = snapshot.api_key
        self._openai_base_url = snapshot.base_url
        self._openai_api_key = snapshot.api_key
        self.auth = snapshot.auth
        self._llm_init_params = (
            dict(snapshot.init_params) if snapshot.init_params is not None else None
        )
        self._llm_option_kwargs = dict(snapshot.option_kwargs)
        self._using_custom_llm = snapshot.using_custom_llm
        self._llm_instance = snapshot.live_instance
        setattr(self, "_Agent__openai_client", snapshot.openai_client)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._agent, name)


def configured_agent_view(
    agent: Any, snapshot: AgentConfigSnapshot | None = None
) -> _ConfiguredAgentView:
    """Return an agent-shaped view of *snapshot* (capturing one if omitted)."""
    if snapshot is None:
        snapshot = capture_agent_config(agent)
    return _ConfiguredAgentView(agent, snapshot)


# ---------------------------------------------------------------------------
# Effective connection settings / endpoint credential policy
# ---------------------------------------------------------------------------


def _agent_base_url(agent: Any) -> str | None:
    return _first_nonempty(
        getattr(agent, "_openai_base_url", None),
        getattr(agent, "base_url", None),
    )


def _agent_api_key(agent: Any) -> str | None:
    return _first_nonempty(
        getattr(agent, "_openai_api_key", None),
        getattr(agent, "api_key", None),
    )


def _agent_auth(agent: Any) -> str | None:
    init = getattr(agent, "_llm_init_params", None)
    return _first_nonempty(
        init.get("auth") if isinstance(init, dict) else None,
        getattr(agent, "auth", None),
    )


def _configured_provider(agent: Any) -> str | None:
    provider = _resolve_provider(getattr(agent, "llm", None))
    if provider:
        return provider
    init = getattr(agent, "_llm_init_params", None)
    if isinstance(init, dict):
        explicit = init.get("provider")
        if isinstance(explicit, str) and explicit:
            return explicit.lower()
    return None


def _normalized_origin(url: str) -> tuple[str, str, int | None] | None:
    try:
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        host = (parts.hostname or "").lower()
        port = parts.port
    except ValueError:
        return None
    if not scheme or not host:
        return None
    if port is None:
        if scheme == "https":
            port = 443
        elif scheme == "http":
            port = 80
    return scheme, host, port


def _same_origin(left: str, right: str) -> bool:
    left_origin = _normalized_origin(left)
    right_origin = _normalized_origin(right)
    return left_origin is not None and left_origin == right_origin


def _may_use_agent_credentials(agent: Any, override: ModelOverride) -> bool:
    """Whether the configured provider credential may go to this endpoint.

    A switch that keeps the configured endpoint (or explicitly uses the same
    origin) keeps its credentials. A new endpoint only receives them when a
    trusted operator approved it; other switches use a non-secret placeholder
    so a regular bot user cannot redirect the operator's key to their server.
    """
    if not override.base_url:
        return True
    if override.allow_existing_credentials:
        return True
    configured = _agent_base_url(agent)
    return bool(configured and _same_origin(configured, override.base_url))


def override_allowed_in_shared_session(agent: Any, override: ModelOverride) -> bool:
    """Whether *override* may receive a shared (per_chat) transcript.

    Model-only switches on the configured provider/connection stay on the
    approved destination. A different provider or unapproved endpoint would
    send the group's shared history somewhere else, so it is refused for
    shared sessions unless a trusted operator explicitly approved the endpoint.
    """
    if override.allow_existing_credentials:
        return True
    if not _same_provider(agent, override):
        return False
    if not override.base_url:
        return True
    configured = _agent_base_url(agent)
    return bool(configured and _same_origin(configured, override.base_url))


def _custom_runtime_model(agent: Any, override: ModelOverride) -> str:
    """litellm model name for the custom path, keeping the agent's provider.

    A bare name (``llama3``) on an agent already serving another provider must
    stay on that provider; litellm would otherwise route it to OpenAI.
    """
    if override.provider is None and _resolve_provider(override.model) is None:
        current = _configured_provider(agent)
        if current and current != "openai":
            return f"{current}/{override.api_model}"
    return override.runtime_model


def _same_provider(agent: Any, override: ModelOverride) -> bool:
    configured = _configured_provider(agent)
    explicit_target = override.provider
    if explicit_target:
        target = explicit_target
    else:
        target = _resolve_provider(override.model)
    if target is None:
        # A bare model (no provider prefix) stays on the configured provider.
        return explicit_target is None
    if configured is None:
        return False
    return configured == target


def _new_llm(agent: Any, override: ModelOverride) -> Any:
    """Build the custom (litellm-backed) client for a provider switch."""
    from praisonaiagents.llm import LLM

    init_raw = getattr(agent, "_llm_init_params", None)
    init = dict(init_raw) if isinstance(init_raw, dict) else {}
    option_raw = getattr(agent, "_llm_option_kwargs", None)
    option_kwargs = dict(option_raw) if isinstance(option_raw, dict) else {}

    same_provider = _same_provider(agent, override)
    if same_provider:
        base_url = (
            override.base_url
            or _first_nonempty(init.get("base_url"))
            or _agent_base_url(agent)
        )
        api_key = _first_nonempty(init.get("api_key")) or _agent_api_key(agent)
        auth = _agent_auth(agent)
    else:
        # A different provider resolves its own endpoint/key; carrying the
        # original provider's endpoint or key over would send its credential
        # to the wrong vendor.
        base_url = override.base_url
        api_key = None
        auth = None
    if override.base_url and not _may_use_agent_credentials(agent, override):
        # Never attach the operator's key (nor let LLM fall back to an env key)
        # for an endpoint the user just supplied.
        api_key = _NON_SECRET_API_KEY

    # Preserve options/execution settings from the configured client/init;
    # connection fields are replaced only from the override below.
    options: dict[str, Any] = dict(option_kwargs)
    for key, value in init.items():
        if key in ("model", "base_url", "api_key", "auth"):
            continue
        options[key] = value

    if auth and override.base_url:
        # Subscription auth resolves its own vendor endpoint and replaces a
        # custom base_url at request time, so pretending the proxy took effect
        # would be wrong. Reject the combination instead of reporting success.
        raise ModelSwitchError(
            f"Cannot combine subscription auth ({auth}) with a custom "
            "--base-url; use an API key or omit the endpoint."
        )
    if auth is not None:
        options["auth"] = auth

    return LLM(
        model=_custom_runtime_model(agent, override),
        base_url=base_url,
        api_key=api_key,
        **options,
    )


def _new_openai_client(agent: Any, override: ModelOverride) -> Any:
    """Build an OpenAI-compatible client for ``base_url``/model switches.

    Built directly (not through the process-wide ``get_openai_client`` cache)
    so one session's endpoint never repoints another session's client. The
    configured connection/retry settings are preserved; only fields named by
    the switch change.
    """
    from praisonaiagents.llm import OpenAIClient

    init_raw = getattr(agent, "_llm_init_params", None)
    init = dict(init_raw) if isinstance(init_raw, dict) else {}
    option_raw = getattr(agent, "_llm_option_kwargs", None)
    option_kwargs = dict(option_raw) if isinstance(option_raw, dict) else {}

    if _same_provider(agent, override):
        base_url = (
            override.base_url
            or _first_nonempty(init.get("base_url"))
            or _agent_base_url(agent)
        )
        api_key = _first_nonempty(init.get("api_key")) or _agent_api_key(agent)
    else:
        base_url = override.base_url
        api_key = None
    if override.base_url and not _may_use_agent_credentials(agent, override):
        api_key = _NON_SECRET_API_KEY

    max_retries = init.get("max_retries")
    if max_retries is None:
        max_retries = option_kwargs.get("max_retries")
    if max_retries is None:
        live_client = getattr(agent, "_Agent__openai_client", None)
        if live_client is not None:
            max_retries = getattr(live_client, "max_retries", None)

    return OpenAIClient(
        base_url=base_url,
        api_key=api_key,
        max_retries=max_retries,
    )


def needs_new_client(agent: Any, override: ModelOverride) -> bool:
    """True when a bare model-string swap cannot deliver the requested switch.

    A model-only switch on a plain OpenAI agent is served by invalidating the
    cached dispatcher (see :func:`swap_agent_model`); anything that changes the
    provider/endpoint — or an agent whose client is already materialised or
    configured through a custom/provider route — needs a freshly built client.
    """
    if override.base_url:
        return True
    current_provider = _configured_provider(agent)
    if override.provider and override.provider != current_provider:
        return True
    target_provider = _resolve_provider(override.model)
    if target_provider and current_provider and target_provider != current_provider:
        return True
    if _agent_auth(agent):
        return True
    if current_provider not in (None, "", "openai"):
        return True
    if getattr(agent, "_llm_instance", None) is not None:
        return True
    return bool(getattr(agent, "_llm_init_params", None))


def client_kind(agent: Any, override: ModelOverride) -> str:
    """``"openai"`` for an OpenAI-compatible client, ``"custom"`` for ``LLM``.

    The provider decides the client family; a supplied ``base_url`` is then
    applied to that provider's client instead of forcing OpenAI chat
    completions (e.g. ``--provider anthropic --base-url ...`` stays Anthropic).
    """
    provider = override.provider_id
    if provider is None:
        provider = _configured_provider(agent)
    if provider not in (None, "", "openai"):
        return "custom"
    if _agent_auth(agent):
        return "custom"
    if (
        getattr(agent, "_llm_instance", None) is not None
        or getattr(agent, "_llm_init_params", None)
        or getattr(agent, "_using_custom_llm", False)
    ):
        return "custom"
    return "openai"


def build_client(agent: Any, override: ModelOverride) -> tuple[str, Any]:
    """Build the client for *override*, reusing the agent's own credentials."""
    kind = client_kind(agent, override)
    try:
        client = (
            _new_openai_client(agent, override)
            if kind == "openai"
            else _new_llm(agent, override)
        )
    except ModelSwitchError:
        raise
    except Exception as exc:  # surfaced to the user as a failed switch
        raise ModelSwitchError(
            f"Cannot switch to {override.runtime_model}: {exc}"
        ) from exc
    return kind, client


def _install(agent: Any, override: ModelOverride, kind: str, client: Any) -> None:
    if kind == "openai":
        # The Agent's lazy ``_openai_client`` property reads the name-mangled
        # slot, so writing it here rebinds the endpoint for this turn only.
        agent._Agent__openai_client = client
        agent._llm_instance = None
        agent._using_custom_llm = False
        # A leftover custom-LLM descriptor would make ``llm_instance`` build
        # the old provider's client mid-turn; restore re-installs it.
        agent._llm_init_params = None
        agent.llm = override.api_model
    else:
        agent._llm_instance = client
        agent._using_custom_llm = True
        agent.llm = override.runtime_model
    # Drop a dispatcher bound to the previous client/model so the next
    # ``_execute_unified_chat`` rebuilds it against this switch.
    agent._unified_dispatcher = None
    wire = getattr(agent, "_wire_deferred_history_callback", None)
    if callable(wire):
        try:
            wire()
        except Exception:  # best-effort wiring
            logger.debug("Could not wire deferred-history callback", exc_info=True)


def _snapshot(agent: Any, name: str) -> tuple[bool, Any]:
    """Remember whether *name* existed, so restore can delete what it added."""
    return (True, getattr(agent, name)) if hasattr(agent, name) else (False, None)


def _restore_attr(agent: Any, name: str, snapshot: tuple[bool, Any]) -> None:
    existed, value = snapshot
    try:
        if existed:
            setattr(agent, name, value)
        elif hasattr(agent, name):
            delattr(agent, name)
    except Exception:  # restore must never fail a turn
        logger.debug("Could not restore agent attribute %s", name, exc_info=True)


def swap_agent_client(
    agent: Any,
    override: ModelOverride,
    kind: str,
    client: Any,
) -> Callable[[], None]:
    """Install a rebuilt client for one turn; return the restore callable."""
    saved_llm = getattr(agent, "llm", None)
    saved = {
        "_llm_instance": _snapshot(agent, "_llm_instance"),
        "_using_custom_llm": _snapshot(agent, "_using_custom_llm"),
        "_unified_dispatcher": _snapshot(agent, "_unified_dispatcher"),
        "_Agent__openai_client": _snapshot(agent, "_Agent__openai_client"),
        "_llm_init_params": _snapshot(agent, "_llm_init_params"),
    }

    _install(agent, override, kind, client)

    def restore() -> None:
        try:
            agent.llm = saved_llm
        except Exception:  # restore must never fail a turn
            logger.debug("Could not restore agent model", exc_info=True)
        for name, snapshot in saved.items():
            _restore_attr(agent, name, snapshot)

    return restore


def swap_agent_model(agent: Any, override: ModelOverride) -> Callable[[], None]:
    """Model-only swap on a plain OpenAI agent; restore afterwards.

    Setting the name and dropping the cached dispatcher is the same contract
    core ``Agent.switch_model`` uses: the next turn rebuilds its client against
    the new name while the rest of the agent (endpoint, key, retries) stays.
    """
    saved_llm = getattr(agent, "llm", None)
    saved_dispatcher = _snapshot(agent, "_unified_dispatcher")
    agent.llm = override.api_model
    agent._unified_dispatcher = None

    def restore() -> None:
        try:
            agent.llm = saved_llm
        except Exception:  # restore must never fail a turn
            logger.debug("Could not restore agent model", exc_info=True)
        _restore_attr(agent, "_unified_dispatcher", saved_dispatcher)

    return restore
