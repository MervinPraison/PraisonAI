"""
Centralized logging configuration for PraisonAI Agents.
This module consolidates all logging configuration in one place to avoid duplication.
"""

import os
import sys
import logging
import traceback
from typing import Any, Dict, List, Optional, Union

# ========================================================================
# ENVIRONMENT CONFIGURATION
# ========================================================================
def _configure_environment():
    """Set environment variables to suppress debug messages at the source."""
    env_vars = {
        # LiteLLM configuration
        "LITELLM_TELEMETRY": "False",
        "LITELLM_DROP_PARAMS": "True",
        "LITELLM_LOG": "ERROR",
        "LITELLM_DEBUG": "False",
        "LITELLM_SUPPRESS_DEBUG_INFO": "True",
        "LITELLM_VERBOSE": "False",
        "LITELLM_SET_VERBOSE": "False",
        # HTTPX configuration
        "HTTPX_DISABLE_WARNINGS": "True",
        "HTTPX_LOG_LEVEL": "ERROR",
        # Pydantic configuration
        "PYDANTIC_WARNINGS_ENABLED": "False",
    }
    
    # Use setdefault so a value the host exported before launch is preserved
    # (and not leaked/overwritten into subprocesses spawned afterwards).
    for key, value in env_vars.items():
        os.environ.setdefault(key, value)


# ========================================================================
# LOGGER CONFIGURATION
# ========================================================================
def _get_all_noisy_loggers() -> List[str]:
    """Get list of all loggers that should be suppressed."""
    return [
        # LiteLLM and variants
        "litellm", "LiteLLM", "LiteLLM Router", "LiteLLM Proxy",
        # HTTP libraries
        "httpx", "httpx._trace", "httpx._client",
        "httpcore", "httpcore._trace",
        # OpenAI
        "openai._base_client", "openai._client",
        # Markdown
        "markdown_it", "rich.markdown",
        # System
        # NOTE: "asyncio" is intentionally NOT suppressed here — it is the host
        # application's own logger, not a PraisonAI dependency's. Forcing it to
        # CRITICAL hides unrelated host errors (e.g. "Task exception was never
        # retrieved").
        "selector_events", "pydantic",
        "praisonaiagents.telemetry.telemetry",
    ]


def _host_configured_logging() -> bool:
    """True when the host application already installed root handlers."""
    return bool(logging.getLogger().handlers)


def _configure_loggers():
    """Configure all loggers based on LOGLEVEL environment variable.

    Skipped when the host already configured logging, so importing the SDK
    never silences the host's own httpx/openai/pydantic logs.
    """
    if _host_configured_logging():
        return
    loglevel = os.environ.get('LOGLEVEL', 'WARNING').upper()
    
    # When DEBUG or INFO is set, allow some HTTP logging for API endpoints
    if loglevel in ('DEBUG', 'INFO'):
        allowed_debug_loggers = {"httpx", "httpx._client", "openai._client"}
        
        for logger_name in _get_all_noisy_loggers():
            if logger_name not in allowed_debug_loggers:
                logger = logging.getLogger(logger_name)
                logger.setLevel(logging.CRITICAL)
                logger.handlers = []
                logger.propagate = False
        
        # Ensure allowed loggers are at INFO level to show API calls
        for logger_name in allowed_debug_loggers:
            logger = logging.getLogger(logger_name)
            logger.setLevel(logging.INFO)
    else:
        # Quiet noisy dependency loggers without silencing them for the host
        # (R-06): WARNING only where nothing set a level yet, and keep them
        # propagating so an application that configures logging later still
        # sees their warnings and errors.
        for logger_name in _get_all_noisy_loggers():
            logger = logging.getLogger(logger_name)
            if logger.level == logging.NOTSET:
                logger.setLevel(logging.WARNING)


# ========================================================================
# LITELLM CONFIGURATION
# ========================================================================
_litellm_configured = False

def _guard_litellm_stream_finalizer(litellm):
    """Keep litellm's stream finalizer from crashing Python 3.11 and older.

    There, garbage collection can run inside ``ContextVar.set()``. A finalizer that
    sets a context variable then frees the map in use: a segmentation fault. litellm's
    does so even with its correlation logging off, when it has nothing to restore.
    """
    if sys.version_info >= (3, 12):
        return
    try:
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        original = CustomStreamWrapper.__del__
    except (ImportError, AttributeError):
        return

    def __del__(self):
        if getattr(litellm, "request_correlation_in_logs", True):
            original(self)

    CustomStreamWrapper.__del__ = __del__


def configure_litellm():
    """Configure litellm after it's imported.
    
    This function should be called lazily when litellm is actually used,
    not at module import time, to avoid importing litellm unnecessarily.
    """
    global _litellm_configured
    if _litellm_configured:
        return
    
    try:
        import litellm
        litellm.telemetry = False
        litellm.drop_params = True
        litellm.suppress_debug_info = True
        
        if hasattr(litellm, '_logging_obj'):
            litellm._logging_obj.setLevel(logging.CRITICAL)
        
        if hasattr(litellm, 'set_verbose'):
            litellm.set_verbose = False
        
        _guard_litellm_stream_finalizer(litellm)
        _litellm_configured = True
            
    except (ImportError, AttributeError):
        pass


# Alias for backward compatibility
_configure_litellm = configure_litellm


# ========================================================================
# ROOT LOGGER CONFIGURATION
# ========================================================================
def configure_root_logger():
    """Configure the root logger with optional RichHandler.
    
    Uses standard StreamHandler by default for performance.
    RichHandler is only used when LOGLEVEL=DEBUG for better debugging experience.
    Does nothing if the host application already configured the root logger,
    or when ``LOGLEVEL`` is not set explicitly.
    """
    if _host_configured_logging():
        return
    if 'LOGLEVEL' not in os.environ:
        # A library must not install root handlers by default: that turns the
        # host's later logging.basicConfig() into a no-op. Without handlers,
        # WARNING+ records still reach stderr via logging.lastResort.
        return

    loglevel = os.environ.get('LOGLEVEL', 'WARNING').upper()
    
    # Only use RichHandler for DEBUG level to avoid importing rich at startup
    # This significantly improves import time for silent/normal operation
    if loglevel == 'DEBUG':
        from rich.logging import RichHandler
        handlers = [RichHandler(rich_tracebacks=True)]
    else:
        handlers = [logging.StreamHandler()]
    
    logging.basicConfig(
        level=getattr(logging, loglevel, logging.WARNING),
        format="%(asctime)s %(filename)s:%(lineno)d %(levelname)s %(message)s",
        datefmt="[%X]",
        handlers=handlers,
    )


# ========================================================================
# INITIALIZATION
# ========================================================================
def initialize_logging():
    """Initialize all logging configuration.
    
    Note: litellm configuration is NOT done here to avoid importing litellm
    at package import time. Call configure_litellm() when litellm is needed.
    """
    # NOTE: env defaults (_configure_environment) are applied lazily by the
    # llm package, not here, so import does not leak env into subprocesses.
    _configure_loggers()
    # NOTE: _configure_litellm() is NOT called here to avoid importing litellm
    # It will be called lazily when LLM class is instantiated


# ========================================================================
# STRUCTURED LOGGING SUPPORT
# ========================================================================
class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging in production environments."""

    _STANDARD_FIELDS: frozenset = frozenset({
        "timestamp", "level", "logger", "message",
        "module", "function", "line", "exc_info", "stack_info",
    })

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as structured JSON."""
        log_data: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Include exception info if present
        if record.exc_text:
            log_data["exc_info"] = record.exc_text
        elif record.exc_info:
            log_data["exc_info"] = self.formatException(record.exc_info)
        if record.stack_info:
            log_data["stack_info"] = self.formatStack(record.stack_info)

        # Merge extra fields without overwriting standard log fields
        if hasattr(record, 'extra_data'):
            extra = {k: v for k, v in record.extra_data.items() if k not in self._STANDARD_FIELDS}
            log_data.update(extra)

        # Deferred: json is only needed for opt-in structured logging
        import json

        return json.dumps(log_data)


def configure_structured_logging():
    """Configure structured JSON logging for production environments.
    
    Call this function to enable structured logging across all PraisonAI modules.
    Useful for log aggregation systems like ELK, Splunk, or CloudWatch.
    
    Example:
        import os
        from praisonaiagents._logging import configure_structured_logging
        
        # Enable structured logging
        os.environ['PRAISONAI_STRUCTURED_LOGS'] = 'true'
        configure_structured_logging()
    """
    if os.environ.get('PRAISONAI_STRUCTURED_LOGS', '').lower() == 'true':
        structured_formatter = StructuredFormatter()
        root = logging.getLogger()
        # Explicit opt-in: install a root handler if none exists (the SDK no
        # longer installs one on import unless LOGLEVEL is set).
        if not root.handlers:
            root.addHandler(logging.StreamHandler())
        # Reconfigure the root logger handler so propagating loggers get JSON output
        for handler in root.handlers:
            handler.setFormatter(structured_formatter)
        # Also reconfigure any praisonaiagents loggers that have their own handlers
        for logger_name in logging.Logger.manager.loggerDict:
            if logger_name.startswith('praisonaiagents.'):
                child_logger = logging.getLogger(logger_name)
                for handler in child_logger.handlers:
                    handler.setFormatter(structured_formatter)


# ========================================================================
# CONSISTENT LOGGER NAMING
# ========================================================================
class _ExtraDataAdapter(logging.LoggerAdapter):
    """LoggerAdapter that injects extra_data into every log record."""

    def process(self, msg: str, kwargs: Dict[str, Any]) -> tuple:
        kwargs.setdefault('extra', {})
        kwargs['extra']['extra_data'] = self.extra
        return msg, kwargs


def _masked_exc_info(exc_info: tuple) -> Optional[tuple]:
    """The same exception with masked messages, chained errors included, or None.

    The stand-ins carry a message and a traceback only, no other attributes.
    """
    from .secrets import redact_outbound

    copies: Dict[int, BaseException] = {}

    def copy(error: Optional[BaseException]) -> Optional[BaseException]:
        if error is None or id(error) in copies:
            return copies.get(id(error))
        message = redact_outbound(str(error))
        masked = copies[id(error)] = type(error).__new__(type(error), message)
        masked.args = (message,)
        masked.__cause__, masked.__context__ = copy(error.__cause__), copy(error.__context__)
        masked.__suppress_context__ = error.__suppress_context__
        return masked.with_traceback(error.__traceback__)

    kind, error, tb = exc_info
    try:
        masked = (kind, copy(error), tb)
        write = logging.Formatter().formatException
        return masked if write(masked) == redact_outbound(write(exc_info)) else None
    except Exception:  # a type that cannot be built from a message alone
        return None


def _redact_record(record: logging.LogRecord) -> bool:
    """Logger filter that masks credentials in a record; it never drops one.

    Provider and tool errors can echo an API key. Records without a credential
    pass through untouched.
    """
    try:
        from .secrets import redact_outbound

        message = record.getMessage()
        masked = redact_outbound(message)
        if masked != message:
            record.msg, record.args = masked, ()
        if record.exc_info and record.exc_info[0] is not None:
            # The exception texts, chained ones included, without stack frames.
            errors = "".join(traceback.format_exception(*record.exc_info, limit=0))
            if redact_outbound(errors) != errors:
                # Formatters print the cached text rather than exc_info.
                text = logging.Formatter().formatException(record.exc_info)
                record.exc_info, record.exc_text = _masked_exc_info(record.exc_info), redact_outbound(text)
    except Exception:
        return True  # a malformed record is reported by its handler, as usual
    return True


def get_logger(
    name: Optional[str] = None,
    *,
    extra_data: Optional[Dict[str, Any]] = None,
) -> Union[logging.Logger, logging.LoggerAdapter]:
    """Get a logger with consistent naming convention for PraisonAI modules.
    
    This function ensures all loggers follow the 'praisonaiagents.<module>' pattern,
    masks credentials in what they log, and provides optional structured logging support.
    
    Args:
        name: Logger name. If None, uses the calling module's __name__.
              If it doesn't start with 'praisonaiagents.', the prefix is added.
        extra_data: Optional dict of extra data to include in all log records.
        
    Returns:
        Logger instance with consistent naming and optional structured data.
        
    Example:
        # In any module file:
        from praisonaiagents._logging import get_logger
        logger = get_logger(__name__)
        
        # Or with automatic detection:
        logger = get_logger()
        
        # With extra structured data:
        logger = get_logger(extra_data={"agent_id": "assistant", "session": "123"})
    """
    # Auto-detect module name if not provided
    if name is None:
        import inspect

        frame = inspect.currentframe()
        try:
            caller_frame = frame.f_back
            name = caller_frame.f_globals.get('__name__', 'unknown')
        finally:
            del caller_frame  # avoid reference cycle / frame leak
            del frame

    # Ensure consistent naming convention
    if not name.startswith('praisonaiagents.'):
        if name == '__main__':
            name = 'praisonaiagents.main'
        elif name == 'praisonai' or name.startswith('praisonai.'):
            # Handle cases like 'praisonai.something' -> 'praisonaiagents.something'
            name = 'praisonaiagents' + name[len('praisonai'):]
        else:
            # Add prefix for non-praisonai modules
            name = f'praisonaiagents.{name}'

    base_logger = logging.getLogger(name)
    base_logger.addFilter(_redact_record)

    # Wrap with adapter when extra structured data is requested
    if extra_data:
        return _ExtraDataAdapter(base_logger, extra_data)

    return base_logger


# ========================================================================
# BACKWARD COMPATIBILITY ALIASES
# ========================================================================
# These maintain compatibility with existing code
getLogger = get_logger  # Snake case alias
get_praisonai_logger = get_logger  # Descriptive alias


# Auto-initialize on import (but NOT litellm)
initialize_logging()