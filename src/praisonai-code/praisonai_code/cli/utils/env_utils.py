"""
Environment variable utilities for PraisonAI CLI.

Provides shared helpers for environment variable substitution
and loading .env files.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Optional, TypeVar

# Env var the core PluginManager reads to skip external-plugin discovery for a
# single process (set by the CLI ``--pure`` / ``--no-plugins`` flag).
NO_PLUGINS_ENV = "PRAISONAI_NO_PLUGINS"


@contextlib.contextmanager
def scoped_no_plugins(pure: bool) -> Iterator[None]:
    """Scope ``PRAISONAI_NO_PLUGINS`` to the enclosed block.

    The core ``PluginManager`` reads ``PRAISONAI_NO_PLUGINS`` lazily at discovery
    time, so the ``--pure`` / ``--no-plugins`` flag only needs the var set for
    the duration of the run. Setting it globally with no restore would leak the
    suppression into a *later* in-process invocation (embedded/notebook/test
    reuse) that did not ask for it — breaking the per-run contract. This restores
    the prior value (or removes the var) on exit so suppression never persists.

    A transparent no-op when ``pure`` is falsey, so callers can wrap
    unconditionally.
    """
    if not pure:
        yield
        return

    _prev = os.environ.get(NO_PLUGINS_ENV)
    os.environ[NO_PLUGINS_ENV] = "1"
    try:
        yield
    finally:
        if _prev is None:
            os.environ.pop(NO_PLUGINS_ENV, None)
        else:
            os.environ[NO_PLUGINS_ENV] = _prev


_F = TypeVar("_F", bound=Callable[..., Any])


def scopes_no_plugins(func: _F) -> _F:
    """Decorate a Typer callback so a truthy ``pure`` kwarg scopes suppression.

    Reads the ``pure`` parameter the wrapped command receives and runs the whole
    invocation under :func:`scoped_no_plugins`, so ``PRAISONAI_NO_PLUGINS`` is
    always restored on return and never leaks into a later in-process command.
    ``functools.wraps`` preserves the original signature so Typer still sees the
    real option set.
    """

    @functools.wraps(func)
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        with scoped_no_plugins(bool(kwargs.get("pure"))):
            return func(*args, **kwargs)

    return _wrapper  # type: ignore[return-value]


def substitute_env_vars(value: Any) -> Any:
    """Substitute ${VAR} references with environment variable values.
    
    This is the canonical implementation for environment variable substitution
    used throughout PraisonAI configuration loading.
    
    Args:
        value: Value to substitute. Can be string, dict, list, or any type.
        
    Returns:
        Value with environment variables substituted.
        
    Examples:
        >>> os.environ['TOKEN'] = 'secret123'
        >>> substitute_env_vars('${TOKEN}')
        'secret123'
        >>> substitute_env_vars({'token': '${TOKEN}'})
        {'token': 'secret123'}
    """
    if isinstance(value, str):
        # Replace ${VAR} with os.environ.get(VAR, original)
        return re.sub(
            r'\$\{([^}]+)\}',
            lambda m: os.environ.get(m.group(1), m.group(0)),
            value
        )
    elif isinstance(value, dict):
        return {k: substitute_env_vars(v) for k, v in value.items()}
    elif isinstance(value, list):
        return [substitute_env_vars(item) for item in value]
    return value


# Single combined pattern: legacy ${VAR} plus {env:VAR} / {env:VAR:-default}
# and {file:./path} include directives. Resolving all directives in ONE pass
# is a security requirement: it prevents an expanded ${VAR} value from itself
# being re-interpreted as a {file:...} directive (chained-injection).
_INTERPOLATION_PATTERN = re.compile(r'\$\{([^}]+)\}|\{(env|file):([^}]+)\}')


def _resolve_directive(kind: str, arg: str, base_dir: Optional[Path]) -> str:
    """Resolve a single {env:...} or {file:...} directive to its string value."""
    if kind == "env":
        # Support {env:VAR} and {env:VAR:-default} (shell-style fallback).
        if ":-" in arg:
            name, default = arg.split(":-", 1)
            return os.environ.get(name.strip(), default)
        name = arg.strip()
        # No default supplied: preserve the directive (like ${VAR}) so a missing
        # var stays visible for debugging rather than silently becoming "".
        return os.environ.get(name, "{env:" + arg + "}")

    # kind == "file": read the referenced file's contents (trailing newline
    # stripped), resolved relative to base_dir when the path is not absolute.
    #
    # SECURITY: file reads are confined to base_dir. Absolute paths,
    # home-relative (~) paths and traversal (../) that escape base_dir are
    # refused so a discovered/untrusted config cannot exfiltrate arbitrary
    # local files (e.g. ~/.ssh/id_rsa, /etc/passwd) into config values.
    raw_path = arg.strip()
    original = "{file:" + arg + "}"
    if base_dir is None:
        # Without a trusted root we cannot bound the read; refuse.
        return original
    expanded = os.path.expanduser(raw_path)
    candidate = Path(expanded)
    if candidate.is_absolute():
        # Absolute paths bypass base_dir confinement; refuse.
        return original
    try:
        root = base_dir.resolve()
        resolved = (root / candidate).resolve()
        # Confinement check: resolved path must live within base_dir.
        resolved.relative_to(root)
    except (OSError, ValueError):
        return original
    try:
        return resolved.read_text().rstrip("\n")
    except OSError:
        # Leave the directive untouched when the file cannot be read so the
        # failure is visible rather than silently blanking a value.
        return original


def _resolve_match(match: "re.Match[str]", base_dir: Optional[Path]) -> str:
    """Resolve one regex match for either ${VAR} or {env:}/{file:} directives."""
    if match.group(1) is not None:
        # Legacy ${VAR}: preserve original placeholder when unset.
        name = match.group(1)
        return os.environ.get(name, match.group(0))
    return _resolve_directive(match.group(2), match.group(3), base_dir)


# Entries that YAML aliases may expand to before a repeated value is shared.
_MAX_EXPANDED = 100_000


def interpolate(value: Any, base_dir: Optional[Path] = None, _memo: Optional[Dict[Any, Any]] = None) -> Any:
    """Interpolate ``${VAR}``, ``{env:VAR}`` and ``{file:./path}`` in a value.

    Applied uniformly across config/YAML surfaces so secrets and reused prompt
    text can live outside tracked config files. Recurses into dicts and lists;
    a node that contains itself does so in the result too.

    Args:
        value: Value to interpolate (string, dict, list, or any type).
        base_dir: Directory that ``{file:...}`` relative paths resolve against
            (typically the directory of the config file being loaded).

    Returns:
        Value with all supported directives resolved. Each YAML alias gets its own
        copy of a dict or list, so changing one leaves the others as they are. Only
        aliases that would expand to over ``_MAX_EXPANDED`` entries stay shared.

    Examples:
        >>> os.environ['TOKEN'] = 'secret123'
        >>> interpolate('{env:TOKEN}')
        'secret123'
        >>> interpolate('${TOKEN}')
        'secret123'
    """
    # Results by id of the original dict or list, and by text for strings; None
    # holds the number of entries made so far.
    memo = {None: 0} if _memo is None else _memo
    if isinstance(value, str):
        if value in memo:  # the same text reads a file once
            return memo[value]
        # Single pass over ${VAR}, {env:}, {file:} — an expanded value is never
        # re-scanned, preventing chained {file:}/{env:} directive injection.
        end = value.rfind("}") + 1  # no directive can end after the last "}"
        memo[value] = _INTERPOLATION_PATTERN.sub(
            lambda m: _resolve_match(m, base_dir),
            value[:end],
        ) + value[end:]
        return memo[value]
    if not isinstance(value, (dict, list)):
        return value
    if id(value) in memo:
        return memo[id(value)]
    memo[None] += len(value) + 1
    out = memo[id(value)] = {} if isinstance(value, dict) else []  # stored first: it may contain itself
    if isinstance(value, dict):
        out.update((k, interpolate(v, base_dir, memo)) for k, v in value.items())
    else:
        out.extend(interpolate(item, base_dir, memo) for item in value)
    if memo[None] <= _MAX_EXPANDED:
        del memo[id(value)]  # the next alias gets its own copy
    return out


def load_env_file(env_path: Optional[Path] = None, override: bool = False) -> Dict[str, str]:
    """Load environment variables from a .env file.
    
    Args:
        env_path: Path to .env file. Defaults to ~/.praisonai/.env
        override: If True, override existing environment variables
        
    Returns:
        Dictionary of loaded environment variables
    """
    if env_path is None:
        env_path = Path(os.environ.get("PRAISONAI_ENV_FILE") 
                       or (Path.home() / ".praisonai" / ".env"))
    
    loaded: Dict[str, str] = {}
    
    if not env_path.exists():
        return loaded
    
    try:
        for raw_line in env_path.read_text().splitlines():
            line = raw_line.strip()
            
            # Skip comments and empty lines
            if not line or line.startswith("#"):
                continue
                
            # Parse KEY=VALUE
            if "=" not in line:
                continue
                
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            
            # Remove quotes if present
            if value.startswith('"') and value.endswith('"'):
                value = value[1:-1]
            elif value.startswith("'") and value.endswith("'"):
                value = value[1:-1]
            
            if not key:
                continue
            
            # Only set if override=True or not already in environment
            if override or key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
                
    except OSError:
        # Silently fail if can't read file
        pass
    
    return loaded


def resolve_env_var(value: str) -> str:
    """Resolve a single environment variable reference.
    
    Args:
        value: String that may contain ${VAR} reference
        
    Returns:
        Resolved value
        
    Raises:
        ValueError: If environment variable is not set
    """
    if value.startswith("${") and value.endswith("}"):
        env_key = value[2:-1]
        resolved = os.environ.get(env_key)
        if not resolved:
            raise ValueError(
                f"Environment variable '{env_key}' not set. "
                f"Set it with: export {env_key}=your_value"
            )
        return resolved
    return value