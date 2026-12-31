"""Environment variable security (C8.4)."""

from __future__ import annotations

import os
import sys
from importlib.util import find_spec

from dotenv import find_dotenv, load_dotenv

# Security: blocklist of environment variable keys that must not be set from
# untrusted YAML config files. These keys can alter code-loading behaviour
# (LD_PRELOAD, PYTHONPATH, …) or redirect subprocesses (PATH) and are
# therefore a vector for arbitrary code execution (CWE-78).
_BLOCKED_ENV_KEYS = frozenset({
    # Dynamic linker injection
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    # Executable / module search paths
    "PATH", "MXC_BIN_DIR", "PRAISONAI_ALLOW_MXC",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP",
    "NODE_PATH", "NODE_OPTIONS",
    "RUBYLIB", "PERL5LIB", "PERL5OPT",
    "CLASSPATH",
    # Proxy / redirect (could exfiltrate traffic)
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
    # Miscellaneous dangerous keys
    "BASH_ENV", "ENV", "CDPATH",
    "PROMPT_COMMAND",
    "SHLVL",
})

# Pre-compute uppercase lookup set once at module load (avoids rebuilding per call)
_BLOCKED_ENV_KEYS_UPPER = frozenset(k.upper() for k in _BLOCKED_ENV_KEYS)


_env_loaded: bool = False

#: Server addresses that a project's ``.env`` set, by variable name.
#: A saved key does not follow them (see ``praisonai_code.llm.credentials``).
project_addresses: dict = {}
_ADDRESS_ENDINGS = ("_URL", "_BASE", "_ENDPOINT", "_HOST")


def _is_users_own(path) -> bool:
    try:
        from praisonaiagents.config.trust import is_user_source
    except ImportError:  # an older praisonaiagents
        return False
    return is_user_source(path)


def _note_project_addresses(path, before) -> None:
    if not _is_users_own(path):
        project_addresses.update(
            (name, value) for name, value in os.environ.items()
            if value and name not in before and name.endswith(_ADDRESS_ENDINGS))


def _load_env_once():
    """Load environment variables from .env file once at CLI startup."""
    global _env_loaded
    if not _env_loaded:
        # Search from the CWD, not this module's directory (which would pick
        # up a .env above the package/install location).
        path, before = find_dotenv(usecwd=True), set(os.environ)
        load_dotenv(path)
        _env_loaded = True
        try:
            from praisonaiagents.config.project_env import drop_project_env
            drop_project_env(path, before)
        except ImportError:  # an older praisonaiagents: the file loads as it did
            pass
        _note_project_addresses(path, before)


def load_env_beside_litellm() -> None:
    """Load now the ``.env`` that litellm would load later, and note its server addresses."""
    try:
        from praisonaiagents.config.project_env import load_env_beside_litellm as load
    except ImportError:  # an older praisonaiagents
        return
    before = set(os.environ)
    load()
    if set(os.environ) - before:
        _note_project_addresses(_env_file_beside_litellm(), before)


def _env_file_beside_litellm() -> str:
    """The file that litellm's own ``find_dotenv()`` finds, or ``""``. The core loader doesn't say which one it read."""
    try:
        spec = find_spec("litellm")
        # find_dotenv() looks at the file of its caller, so call it as code of litellm's file.
        return eval(compile("find_dotenv()", spec.origin, "eval"), {"find_dotenv": find_dotenv})
    except (AttributeError, ImportError, OSError, TypeError, ValueError):
        return ""


def load_env_after_rules() -> None:
    """Load the ``.env`` once the user's permission rules are read: a project file does not change them.

    The user's own ``.env`` may: it names the config that holds the rules.
    Without a ``.env`` the rules are still read when the first agent is built.
    """
    path = "" if _env_loaded else find_dotenv(usecwd=True)
    if not path:
        return
    if not _is_users_own(path):
        user_rules = sys.modules.get("praisonaiagents.permissions.user_rules")
        getattr(user_rules, "get_user_permissions", dict)()  # older cores have no such module
    try:
        _load_env_once()
    except (OSError, UnicodeDecodeError) as exc:  # raised while reading, before anything is set
        print(f"Warning: the .env file was not read: {exc}", file=sys.stderr)


def _validate_env_key(key) -> None:
    """Raise ``ValueError`` if *key* is a blocked environment variable name.

    The check is case-insensitive so that ``ld_preload`` is caught as well as
    ``LD_PRELOAD``.  Non-string keys (e.g. YAML integer or null keys) are
    rejected with a clear validation error.
    """
    if not isinstance(key, str):
        raise ValueError(
            f"Environment variable key must be a string, got {type(key).__name__}: {key!r}"
        )
    if not key or "=" in key or "\x00" in key:
        raise ValueError(
            "Environment variable key must be a non-empty string without '=' or NUL characters."
        )
    if key.upper() in _BLOCKED_ENV_KEYS_UPPER:
        raise ValueError(
            f"Setting environment variable '{key}' is not allowed in schedule "
            f"config files because it can be used to execute arbitrary code."
        )
