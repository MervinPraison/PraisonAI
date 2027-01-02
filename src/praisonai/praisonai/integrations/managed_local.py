"""
Local Managed Agent Backend (legacy compatibility module).

The canonical implementation now lives in :mod:`local_agent`
(:class:`LocalAgent` / :class:`LocalAgentConfig`). ``LocalManagedAgent`` is
kept here as a thin deprecated subclass of :class:`LocalAgent`, and
``LocalManagedConfig`` aliases :class:`LocalAgentConfig`.
"""

import logging
import subprocess  # noqa: F401 - patched as managed_local.subprocess
import warnings
from typing import Any, Callable, Dict, Optional

# Names this module had before the implementation moved to local_agent.
from ._managed_base import ManagedBackendBase, caller_loop  # noqa: F401
from ._tool_aliases import TOOL_ALIAS_MAP  # noqa: F401
from .local_agent import (
    LocalAgent,
    LocalAgentConfig,
    _ANSWER_SECONDS,
    _DEFAULT_SYSTEM,
    _DEFAULT_TOOLS,
    _ENV_NAME_RE,
    _JSON_TYPE_MAP,
    _PIP_SPECIFIER_RE,
    _build_custom_tool_fn,
    _confirmation_hooks,
    _translate_anthropic_tools,
)

logger = logging.getLogger(__name__)

# Backward-compatible config alias (same class object as LocalAgentConfig)
LocalManagedConfig = LocalAgentConfig


class LocalManagedAgent(LocalAgent):
    """Deprecated subclass of :class:`LocalAgent`.

    Use ``LocalAgent(config=LocalAgentConfig(...))`` instead.
    """

    def __init__(
        self,
        provider: str = "local",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        config: Optional[Any] = None,
        timeout: int = 300,
        instructions: str = _DEFAULT_SYSTEM,
        on_tool_confirmation: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_custom_tool: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
        compute: Optional[Any] = None,
        tools_run_on: Optional[Any] = None,
        session_store: Optional[Any] = None,
        db: Optional[Any] = None,
    ):
        warnings.warn(
            "LocalManagedAgent is deprecated; use LocalAgent instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._init_local_agent(
            provider=provider,
            api_key=api_key,
            api_base=api_base,
            config=config,
            timeout=timeout,
            instructions=instructions,
            on_tool_confirmation=on_tool_confirmation,
            on_custom_tool=on_custom_tool,
            compute=compute,
            tools_run_on=tools_run_on,
            session_store=session_store,
            db=db,
        )


# ── Backward compatibility aliases ──
SandboxedAgent = LocalManagedAgent
SandboxedAgentConfig = LocalManagedConfig
