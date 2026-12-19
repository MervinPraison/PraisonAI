"""Optional, per-turn checks on visible model text before delivery."""

from dataclasses import dataclass

from .._logging import get_logger
from ..errors import OutputDegenerateError

logger = get_logger(__name__)


@dataclass(frozen=True)
class OutputGuardConfig:
    """Opt in via ExecutionConfig.output_guard. Lengths count Unicode characters."""

    enabled: bool = True
    max_whitespace_run: int = 1024
    repeat_window_chars: int = 2048
    repeat_threshold: int = 8

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("enabled must be a boolean")
        for name in ("max_whitespace_run", "repeat_window_chars", "repeat_threshold"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 2 <= self.repeat_threshold <= self.repeat_window_chars:
            raise ValueError("repeat_threshold must be between 2 and repeat_window_chars")


class OutputGuard:
    """A fresh instance belongs to one response, never to the shared agent."""

    def __init__(self, config: OutputGuardConfig, *, agent_id: str = "unknown"):
        self.agent_id = agent_id
        self.config = config
        self._width = config.repeat_window_chars // config.repeat_threshold
        self._tail = ""
        self._matches = {}
        self._whitespace = 0

    def feed(self, text: str) -> None:
        """Reject the first offending character, independent of transport chunking."""
        if not self.config.enabled:
            return
        for char in text:
            self._whitespace = self._whitespace + 1 if char.isspace() else 0
            if self._whitespace > self.config.max_whitespace_run:
                raise OutputDegenerateError(
                    "excessive whitespace", agent_id=self.agent_id, error_category="format_error"
                )

            # For a period p, (threshold - 1) * p consecutive matches to the
            # character p places back prove threshold adjacent copies. Pure
            # whitespace has its own limit. Never rescan the accumulated answer.
            matches = {}
            for period, previous in enumerate(reversed(self._tail), 1):
                if previous == char:
                    count = self._matches.get(period, 0) + 1
                    required = (self.config.repeat_threshold - 1) * period
                    if count >= required and self._whitespace < period:
                        raise OutputDegenerateError(
                            "repetitive model output", agent_id=self.agent_id, error_category="format_error"
                        )
                    matches[period] = count
            self._matches = matches
            self._tail = (self._tail + char)[-self._width:]

    def checked(self, stream):
        """Close a custom provider immediately on failure, even if it is still referenced."""
        try:
            for chunk in stream:
                self.feed(chunk)
                yield chunk
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("Failed to close custom provider stream", exc_info=True)
