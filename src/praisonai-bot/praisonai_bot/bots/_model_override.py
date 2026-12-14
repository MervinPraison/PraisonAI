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
  [--base-url url]`` parsing shared by every channel adapter.
* :func:`needs_new_client` / :func:`build_client` — decide whether the
  session's client must be rebuilt and build it from the *agent's* own
  credentials, so a warm shared agent is never mutated permanently.
* :func:`swap_agent_client` / :func:`swap_agent_model` — install the switch
  for one turn and return a zero-arg restore callable. Restoring is what keeps
  one user's model/provider from leaking into another user on a shared agent.

Secrets are never part of the override: an API key is re-resolved from the
agent/environment each time, so nothing secret is persisted.
"""

from __future__ import annotations

import dataclasses
import logging
import shlex
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

#: Session-store metadata key holding the persisted (non-secret) override.
MODEL_OVERRIDE_METADATA_KEY = "bot_model_override"

logger = logging.getLogger(__name__)


class ModelSwitchError(ValueError):
    """The requested runtime model switch cannot be applied."""


@dataclasses.dataclass(frozen=True)
class ModelOverride:
    """A runtime model switch: the model plus optional connection parts."""

    model: str
    provider: str | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ModelSwitchError("A model name is required (e.g. /model gpt-4o).")
        if self.provider is not None:
            object.__setattr__(self, "provider", self.provider.strip().lower() or None)
        if self.base_url is not None:
            object.__setattr__(self, "base_url", self.base_url.strip() or None)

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

    def fingerprint(self) -> tuple[str, str | None, str | None]:
        return (self.api_model, self.provider, self.base_url)

    def to_metadata(self) -> dict[str, str]:
        """Non-secret parts persisted on the session record."""
        payload = {"model": self.model.strip()}
        if self.provider:
            payload["provider"] = self.provider
        if self.base_url:
            payload["base_url"] = _redacted_base_url(self.base_url)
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
        return cls(
            model=model,
            provider=provider if isinstance(provider, str) and provider.strip() else None,
            base_url=base_url if isinstance(base_url, str) and base_url.strip() else None,
        )


def _redacted_base_url(url: str) -> str:
    """Strip ``user:pass@`` from a URL before it is persisted.

    A ``base_url`` may carry credentials; those are secrets and must never
    reach the transcript store. The full URL still drives this process.
    """
    if "@" not in url:
        return url
    try:
        parts = urlsplit(url)
        if not parts.username and not parts.password:
            return url
        netloc = parts.hostname or ""
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return url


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
    of silently becoming a model name.
    """
    if raw is None:
        return None, None, None
    text = str(raw).strip()
    if not text:
        return None, None, None
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ModelSwitchError(f"Could not parse /model arguments: {exc}") from exc

    model = None
    provider = None
    base_url = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("--provider="):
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
        raise ModelSwitchError("A model name is required (e.g. /model gpt-4o).")
    return model, provider or None, base_url or None


def _agent_base_url(agent: Any) -> str | None:
    return getattr(agent, "_openai_base_url", None) or getattr(agent, "base_url", None)


def _agent_api_key(agent: Any) -> str | None:
    return getattr(agent, "_openai_api_key", None) or getattr(agent, "api_key", None)


def _custom_runtime_model(agent: Any, override: ModelOverride) -> str:
    """litellm model name for the custom path, keeping the agent's provider.

    A bare name (``llama3``) on an agent already serving another provider must
    stay on that provider; litellm would otherwise route it to OpenAI.
    """
    if override.provider is None and _resolve_provider(override.model) is None:
        current = _resolve_provider(getattr(agent, "llm", None))
        if current and current != "openai":
            return f"{current}/{override.api_model}"
    return override.runtime_model


def _new_llm(agent: Any, override: ModelOverride) -> Any:
    """Build the custom (litellm-backed) client for a provider switch."""
    from praisonaiagents.llm import LLM

    kwargs = dict(getattr(agent, "_llm_option_kwargs", None) or {})
    return LLM(
        model=_custom_runtime_model(agent, override),
        base_url=override.base_url or _agent_base_url(agent),
        api_key=_agent_api_key(agent),
        **kwargs,
    )


def _new_openai_client(agent: Any, override: ModelOverride) -> Any:
    """Build an OpenAI-compatible client for ``base_url``/model switches.

    Built directly (not through the process-wide ``get_openai_client`` cache)
    so one session's endpoint never repoints another session's client.
    """
    from praisonaiagents.llm import OpenAIClient

    return OpenAIClient(
        base_url=override.base_url or _agent_base_url(agent),
        api_key=_agent_api_key(agent),
    )


def needs_new_client(agent: Any, override: ModelOverride) -> bool:
    """True when a bare model-string swap cannot deliver the requested switch.

    A model-only switch on a plain OpenAI agent is served by invalidating the
    cached dispatcher (see :func:`swap_agent_model`); anything that changes the
    provider/endpoint — or an agent whose client is already materialised —
    needs a freshly built client.
    """
    if override.base_url:
        return True
    current = agent.llm if isinstance(getattr(agent, "llm", None), str) else None
    current_provider = _resolve_provider(current)
    if override.provider and override.provider != current_provider:
        return True
    target_provider = _resolve_provider(override.model)
    if target_provider and current_provider and target_provider != current_provider:
        return True
    if getattr(agent, "_llm_instance", None) is not None:
        return True
    return bool(getattr(agent, "_llm_init_params", None))


def client_kind(agent: Any, override: ModelOverride) -> str:
    """``"openai"`` for an OpenAI-compatible client, ``"custom"`` for ``LLM``."""
    if override.base_url:
        return "openai"
    provider = override.provider_id
    if provider is None:
        current = agent.llm if isinstance(getattr(agent, "llm", None), str) else None
        provider = _resolve_provider(current)
    if provider in (None, "", "openai"):
        if getattr(agent, "_llm_instance", None) is not None or getattr(
            agent, "_llm_init_params", None
        ):
            return "custom"
        return "openai"
    return "custom"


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
    else:
        agent._llm_instance = client
        agent._using_custom_llm = True
    agent.llm = override.api_model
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
