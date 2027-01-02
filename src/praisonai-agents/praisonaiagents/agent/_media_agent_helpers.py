"""Helpers shared by AudioAgent, OCRAgent, VisionAgent and EmbeddingAgent (G-30).

The agents had identical copies of these methods; they now inherit
this one. Each agent still sets ``_console``, ``_litellm``, ``llm``,
``api_key`` and ``base_url`` in its own ``__init__``.
"""

import logging
from typing import Any, Dict, Optional, Union

from praisonaiagents._logging import get_logger


class _MediaAgentHelpers:
    """Lazy console and LiteLLM, config option, log levels and call parameters."""

    # What the agent does, for the error when LiteLLM is missing.
    _litellm_purpose: str

    @staticmethod
    def _resolve_config(value: Any, config_class: type) -> Any:
        """A config instance as given, a dict as its fields, anything else as the defaults."""
        if isinstance(value, config_class):
            return value
        return config_class(**value) if isinstance(value, dict) else config_class()

    @property
    def litellm(self):
        """Lazy load litellm module when needed."""
        if self._litellm is None:
            try:
                import litellm
                litellm.telemetry = False
                self._litellm = litellm
            except ImportError:
                raise ImportError(
                    f"litellm is required for {self._litellm_purpose}. "
                    "Please install with: pip install litellm"
                )
        return self._litellm

    @property
    def console(self):
        """Lazily initialize Rich Console."""
        if self._console is None:
            from rich.console import Console
            self._console = Console()
        return self._console

    def _configure_logging(self, verbose: Union[bool, int]) -> None:
        """Configure logging levels."""
        if isinstance(verbose, int) and verbose >= 10:
            get_logger("litellm").setLevel(logging.DEBUG)
        else:
            get_logger("litellm").setLevel(logging.WARNING)
            get_logger("httpx").setLevel(logging.WARNING)

    def _get_model_params(self, model: Optional[str] = None) -> Dict[str, Any]:
        """Build parameters for LiteLLM calls."""
        params = {"model": model or self.llm}
        if self.api_key:
            params["api_key"] = self.api_key
        if self.base_url:
            params["api_base"] = self.base_url
        return params
