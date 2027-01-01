"""
External Managed Agent Backends Integration (legacy compatibility module).

The canonical hosted implementation now lives in :mod:`hosted_agent`
(:class:`HostedAgent` / :class:`HostedAgentConfig`). ``AnthropicManagedAgent``
is kept here as a thin deprecated subclass of :class:`HostedAgent`, and
``ManagedConfig`` aliases :class:`HostedAgentConfig`.
"""

import logging
import os
import warnings
from typing import Any, Callable, Dict, List, Optional

from ._tool_aliases import TOOL_ALIAS_MAP
from .hosted_agent import (
    DeploymentManager,
    HostedAgent,
    HostedAgentConfig,
    ManagedSandboxRequired,
    NetworkingConfig,
    NetworkingType,
    PackagesConfig,
    VaultManager,
)

logger = logging.getLogger(__name__)

# Backward-compatible config alias (same class object as HostedAgentConfig)
ManagedConfig = HostedAgentConfig


class AnthropicManagedAgent(HostedAgent):
    """Deprecated subclass of :class:`HostedAgent` for Anthropic's managed runtime.

    Use ``HostedAgent(provider="anthropic", ...)`` instead.
    """

    def __new__(
        cls,
        provider: str = "anthropic",
        api_key: Optional[str] = None,
        config: Optional[Any] = None,
        *args,
        **kwargs,
    ):
        warnings.warn(
            "AnthropicManagedAgent is deprecated; use HostedAgent(provider='anthropic', ...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return super().__new__(cls, provider=provider, config=config, api_key=api_key, **kwargs)

    def __init__(
        self,
        provider: str = "anthropic",
        api_key: Optional[str] = None,
        config: Optional[Any] = None,
        timeout: int = 600,
        instructions: str = "You are a helpful coding assistant.",
        on_tool_confirmation: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_custom_tool: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ):
        self._init_hosted_agent(
            provider=provider,
            api_key=api_key,
            config=config,
            timeout=timeout,
            instructions=instructions,
            on_tool_confirmation=on_tool_confirmation,
            on_custom_tool=on_custom_tool,
        )


def map_managed_tools(managed_tools: List[str]) -> List[str]:
    """Map managed agent tool names to PraisonAI tool names."""
    return [TOOL_ALIAS_MAP.get(tool, tool) for tool in managed_tools]


# ---------------------------------------------------------------------------
# Factory — ManagedAgent routes to the right backend by provider
# ---------------------------------------------------------------------------
def ManagedAgent(
    provider: Optional[str] = None,
    **kwargs,
):
    """Deprecated factory. Use HostedAgent or LocalAgent explicitly.
    
    DEPRECATION NOTICE: This factory conflates hosted-runtime vs LLM-routing.
    
    New canonical usage:
    - For hosted runtimes: HostedAgent(provider="anthropic", ...)  
    - For local loops: LocalAgent(config=LocalAgentConfig(model="gpt-6-luna"), ...)
    
    Legacy behavior (deprecated):
    - provider="anthropic" → HostedAgent(provider="anthropic", ...)
    - provider in {"openai","gemini","ollama","local"} → LocalAgent(...)
      (DeprecationWarning: "use LocalAgent directly; put LLM name in model=")
    - provider in {"e2b","modal","flyio","daytona","docker","tenki"} → emits a
      DeprecationWarning and delegates to LocalManagedAgent(compute=<provider>).
      (It does NOT raise; prefer LocalAgent(compute="...") directly.)
    
    Returns:
        An instance satisfying ``ManagedBackendProtocol``. Compute-provider
        names ({"e2b","modal","flyio","daytona","docker","tenki"}) do NOT
        raise — they emit a ``DeprecationWarning`` and delegate to
        ``LocalManagedAgent(compute=<provider>)``.
    """
    # Track if provider was auto-detected to avoid spurious deprecation warnings
    auto_detected = provider is None
    if auto_detected:
        # Auto-detect
        if os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY"):
            provider = "anthropic"
        else:
            provider = "local"

    # Hosted runtime provider
    if provider == "anthropic":
        return AnthropicManagedAgent(provider=provider, **kwargs)
    
    # Compute provider names - maintain backward compatibility by passing to LocalManagedAgent
    elif provider in {"e2b", "modal", "flyio", "daytona", "docker", "tenki"}:
        warnings.warn(
            f"ManagedAgent(provider='{provider}') for compute providers is deprecated. "
            f"Use LocalAgent(tools_run_on='{provider}', config=LocalAgentConfig(...)) instead.",
            DeprecationWarning,
            stacklevel=2
        )
        from .managed_local import LocalManagedAgent
        return LocalManagedAgent(provider="local", compute=provider, **kwargs)
    
    # LLM routing hints (deprecated usage) - only warn if explicitly passed by user
    elif provider in {"openai", "gemini", "ollama", "local"}:
        if not auto_detected:
            warnings.warn(
                f"ManagedAgent(provider='{provider}') is deprecated. "
                f"Use LocalAgent directly with model= instead: "
                f"LocalAgent(config=LocalAgentConfig(model='gpt-6-luna'))",
                DeprecationWarning,
                stacklevel=2
            )
        from .managed_local import LocalManagedAgent
        return LocalManagedAgent(provider=provider, **kwargs)

    # Anything else registered as a managed backend (including
    # ``praisonai.managed_backends`` entry-point plugins) resolves exactly as
    # ``HostedAgent(provider=...)`` does, so the legacy alias never diverges.
    from .backend_registry import get_backend_registry
    if get_backend_registry().has(provider):
        from .hosted_agent import HostedAgent
        return HostedAgent(provider=provider, **kwargs)

    # Unknown provider
    raise ValueError(
        f"Unknown provider '{provider}'. "
        f"Supported: 'anthropic' for hosted runtime, "
        f"or use LocalAgent(config=LocalAgentConfig(model='your-model')) for local execution."
    )


# ── Backward-compatible aliases ──
ManagedAgentIntegration = ManagedAgent
ManagedBackendConfig = ManagedConfig