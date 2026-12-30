"""Shared AutoGen-style ``config_list`` builder."""

from __future__ import annotations

from typing import Any


def build_config_list(
    *, include_api_type: bool = True, model_override: str | None = None,
) -> list[dict[str, Any]]:
    """Build an AutoGen-style ``config_list`` from the resolved endpoint.

    Uses the credential-store aware resolver so a stored credential's own
    ``model``/``base_url`` (e.g. a saved OpenRouter endpoint) is honoured
    after ``inject_credentials_into_env`` exports only the API key. Falls
    back to the env-only resolver if the credential bridge is unavailable.
    ``model_override`` selects the model before resolving its endpoint. With
    no override, the configured model and credential precedence are unchanged.
    """
    overrides = {"model_override": model_override} if model_override else {}
    api_key = None
    try:
        from praisonai_code.llm.credentials import (
            exported_key_is_refused,
            resolve_llm_endpoint_with_credentials,
        )

        ep = resolve_llm_endpoint_with_credentials(**overrides)
        if not ep.api_key and exported_key_is_refused():
            api_key = "not-needed"  # without a key, clients take the one in the environment
    except Exception:
        from praisonai_code.llm.env import resolve_llm_endpoint

        ep = resolve_llm_endpoint(**overrides)

    entry: dict[str, Any] = {
        "model": ep.model,
        "base_url": ep.base_url,
        "api_key": ep.api_key or api_key,
    }
    if include_api_type:
        entry["api_type"] = "openai"
    return [entry]
