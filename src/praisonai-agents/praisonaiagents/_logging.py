"""
Centralized logging configuration for PraisonAI Agents.
This module consolidates all logging configuration in one place to avoid duplication.
"""

import builtins
import os
import re
import sys
import linecache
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


# What the patterns of ``redact_outbound`` need, in lower case. Most messages have none of it.
_NAME_WORDS = ("pass", "pwd", "secret", "token", "author", "key")
_SHAPE_WORDS = ("://", "sk-", "akia", "ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_", "tvly-", "xai-", "gsk_", "hf_",
                "aiza", "xox", "bearer", "eyj", "private key")


def _mask(text: str) -> str:
    from .secrets import redact_outbound, redact_secrets

    folded = text.casefold()  # also reads the letters that ``re.IGNORECASE`` takes for k and s
    assignments = (":" in text or "=" in text) and any(word in folded for word in _NAME_WORDS)
    if not assignments and not any(word in folded for word in _SHAPE_WORDS):
        return redact_secrets(text)
    return redact_outbound(text, assignments=assignments)


def _mask_values(value: Any, key: Any = None) -> Any:
    """A copy of ``value`` with its strings masked as they would be in a message."""
    if isinstance(value, dict):
        return {k: _mask_values(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [_mask_values(item, key) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if not isinstance(value, str):
        return value
    masked = _mask(value)
    if key is not None:  # the key can say what the value is: ``"password": "..."``
        import json

        pair = json.dumps({str(key): masked}, ensure_ascii=False)
        if _mask(pair) != pair:
            return "[REDACTED]"
    return masked


def _error_tree(error: Optional[BaseException], hidden: bool = True) -> List[BaseException]:
    """The error with all its causes, contexts and group members, each once.

    ``hidden=False`` leaves out a context that ``raise ... from`` hides.
    """
    found: Dict[int, BaseException] = {}
    todo = [error]
    while todo:
        item = todo.pop()
        if isinstance(item, BaseException) and id(item) not in found:
            found[id(item)] = item
            members = getattr(item, "exceptions", None)
            todo += [item.__cause__, item.__context__ if hidden or not item.__suppress_context__ else None,
                     *(members if isinstance(members, (list, tuple)) else ())]
    return list(found.values())


def _as_text(value: Any) -> str:
    try:
        return str(value)
    except Exception:  # a traceback shows a fixed text for it
        return ""


def _own_text(error: BaseException) -> str:
    """The texts of one error, without the errors it is linked to."""
    notes = getattr(error, "__notes__", ())
    lines = [f"{type(error).__module__}.{type(error).__qualname__}: {_as_text(error)}",
             *map(_as_text, notes if isinstance(notes, (list, tuple)) else [notes])]
    if isinstance(error, SyntaxError):  # printed with the line it is about
        lines += [str(error.filename or ""), str(error.text or "")]  # raises if it cannot be read
    return "\n".join(lines)


def _error_text(error: Optional[BaseException], hidden: bool = True) -> str:
    """The texts of the whole error tree, without stack frames.

    A formatted traceback leaves out some members of a large or deep group. The
    ``traceback`` functions also read all errors below the given one, so each
    error is read here directly: the time grows linearly with the tree.
    """
    return "\n".join(map(_own_text, _error_tree(error, hidden)))


def _key_places(exc_info: tuple) -> set:
    """The places (file, line) in the tracebacks whose source lines hold a key.

    A handler that formats the error itself reads those lines from disk, Rich with 3 lines around.
    """
    from .secrets import redact_outbound

    places = {
        (frame.filename, frame.lineno, getattr(frame, "end_lineno", None) or frame.lineno)
        for tb in {exc_info[2], *(item.__traceback__ for item in _error_tree(exc_info[1]))}
        for frame in traceback.extract_tb(tb) if frame.lineno
    }
    found = set()
    for name, first, last in places:
        lines = "".join(linecache.getlines(name)[max(first - 4, 0):last + 3])
        if redact_outbound(lines) != lines:
            found.add((name, first))
    return found


def _without_places(tb: Any, places: set) -> tuple:
    """The traceback without its frames at ``places``, and a note for each of them.

    The given traceback stays as it is.
    """
    frames, notes = [], {}
    while places and tb is not None:
        frames.append(tb)
        tb = tb.tb_next
    for item in reversed(frames):
        code = item.tb_frame.f_code
        if (code.co_filename, item.tb_lineno) in places:
            notes[_mask(f'File "{code.co_filename}", line {item.tb_lineno}, in {code.co_name}: not shown')] = None
        else:
            tb = type(item)(tb, item.tb_frame, item.tb_lasti, item.tb_lineno)
    return tb, list(notes)


def _plain(value: Any) -> bool:
    """Whether the value is made of texts, numbers, lists and dicts only."""
    import json

    try:
        json.dumps(value)
        return True
    except Exception:
        return False


def _masked_exc_info(exc_info: tuple, places: set) -> Optional[tuple]:
    """The same exception with masked messages, chained errors included, or None.

    The stand-ins carry a message and a traceback only, and their plain attributes
    if no visible message is masked. They leave out hidden contexts, and name the frames at
    ``places`` in a note only.
    """
    from .secrets import redact_outbound

    copies: Dict[int, BaseException] = {}

    def copy(error: Optional[BaseException]) -> Optional[BaseException]:
        if error is None or id(error) in copies:
            return copies.get(id(error))
        kind, text, args, attributes = type(error), _own_text(error), (_mask(_as_text(error)),), {}
        base = next(c for c in kind.__mro__ if getattr(builtins, c.__name__, None) is c)
        if base.__name__.endswith("ExceptionGroup"):
            args = (_mask(error.message), [copy(member) for member in error.exceptions])
        elif (clean or kind.__str__ is base.__str__ and _mask(text) == text) and _plain(base.__reduce__(error)[1]):
            args = _mask_values(base.__reduce__(error)[1])
        if clean:  # a type can build its text from its attributes
            attributes = {k: _mask_values(v, k) for k, v in vars(error).items() if _plain(v)}
        masked = copies[id(error)] = kind.__new__(kind, *args)
        base.__init__(masked, *args)
        vars(masked).update(attributes)
        masked.__cause__ = copy(error.__cause__)
        masked.__context__ = None if error.__suppress_context__ else copy(error.__context__)
        masked.__suppress_context__ = error.__suppress_context__
        if _own_text(masked) != _mask(text):
            raise ValueError("the copy has another text")
        frames, left_out = _without_places(error.__traceback__, places)
        if left_out:
            masked.__notes__ = [*getattr(masked, "__notes__", ()), *left_out]
        return masked.with_traceback(frames)

    kind, error, tb = exc_info
    try:
        visible = _error_text(error, hidden=False)
        clean = _mask(visible) == visible
        masked = (kind, copy(error), _without_places(tb, places)[0])
        # Source lines of the frames stay readable, except for a key in them.
        text = logging.Formatter().formatException(masked)
        return masked if redact_outbound(text) == text else None
    except Exception:  # a type that cannot be built from a message alone
        return None


def _redact_exception(record: logging.LogRecord) -> None:
    from .secrets import redact_outbound

    masked_info, places = None, set()
    try:
        errors, places = _error_text(record.exc_info[1]), _key_places(record.exc_info)
        in_errors = _mask(errors) != errors
        if not in_errors and not places:
            return
        masked_info = _masked_exc_info(record.exc_info, places)
    except Exception:  # an error whose attributes cannot be read
        in_errors = True
    try:
        if masked_info and not places:
            text = logging.Formatter().formatException(masked_info)
        else:  # this text also has the frames that the copy leaves out
            text = logging.Formatter().formatException(record.exc_info)
            mask, margin = _mask if in_errors else redact_outbound, r"(?m)^ *\| "
            joined, text = mask(re.sub(margin, "", text)), mask(text)
            # The margin of a group cuts a value of many lines.
            if "+---------------- 1 ----" in text and re.sub(margin, "", text) != joined:
                text = joined
    except Exception:
        text = f"{getattr(record.exc_info[0], '__name__', 'Error')}: <unreadable>"
    # Formatters print the cached text rather than exc_info.
    record.exc_info, record.exc_text = masked_info, text


def _redact_record(record: logging.LogRecord) -> bool:
    """Logger filter that masks credentials in a record; it never drops one.

    Provider and tool errors can echo an API key. Records without a credential
    pass through untouched.
    """
    try:
        from .secrets import redact_outbound
    except ImportError:  # Python is shutting down
        return True
    try:
        message = record.getMessage()
        masked = _mask(message)
        if masked != message:
            record.msg, record.args = masked, ()
    except Exception:
        pass  # a malformed record is reported by its handler, as usual
    if isinstance(record.exc_info, tuple) and len(record.exc_info) == 3 and record.exc_info[0] is not None:
        _redact_exception(record)
    try:
        if record.stack_info:
            record.stack_info = redact_outbound(record.stack_info)
        extra = getattr(record, "extra_data", None)
        if extra:
            masked_extra = _mask_values(extra)
            if masked_extra != extra:  # the logger's own dict stays as it is
                record.extra_data = masked_extra
    except Exception:
        record.extra_data = {"extra_data": "<unreadable>"}
    return True


# The Python packages under src/ in this repository.
_PACKAGES = frozenset({
    "praisonai", "praisonaiagents", "praisonai_bot", "praisonai_browser", "praisonai_code",
    "praisonai_deploy", "praisonai_mcp", "praisonai_sandbox", "praisonai_train",
})


def _mask_package_records() -> None:
    """Give every logger of this project's packages the :func:`_redact_record` filter.

    Those packages create loggers with ``logging.getLogger(__name__)``. A filter
    on a package's top logger does not see its children's records, and a handler
    there would turn off Python's default output of warnings. So the filter is
    added when a logger makes a record. The factory that was there before makes
    all records, and loggers of the host application are not touched.
    """
    previous = logging.getLogRecordFactory()
    if getattr(previous, "_masks_praisonai", False):
        return

    def factory(name, *args, **kwargs):
        # praisonaiagents.secrets logs from the masking itself.
        if isinstance(name, str) and name.partition(".")[0] in _PACKAGES and name != "praisonaiagents.secrets":
            known = logging.Logger.manager.loggerDict.get(name)
            if isinstance(known, logging.Logger):
                known.addFilter(_redact_record)  # adds it once
        return previous(name, *args, **kwargs)

    factory._masks_praisonai = True
    logging.setLogRecordFactory(factory)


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
_mask_package_records()
