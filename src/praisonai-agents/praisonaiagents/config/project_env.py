"""Which variables a project ``.env`` may set.

The CLI, the bot commands and the call server load the nearest ``.env`` from the
working directory. That is the place for API keys, tokens, model names and
ordinary settings. It is still a project file (see :mod:`.trust`), so it may not
switch a capability on, choose the code a program loads or runs, or choose which
files count as the user's own config: those variables come from the shell
environment or the user's config directory.
A value that only restricts is kept.
"""

import os
import sys
from fnmatch import fnmatchcase
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Collection, Dict, FrozenSet, List, Optional

from .._logging import get_logger
from .trust import is_user_source

logger = get_logger(__name__)

_OFF = frozenset({"", "0", "false", "no", "off"})
#: Safety switches, and the values that loosen the check (None: any value but an "off" one).
SWITCHES: Dict[str, Optional[FrozenSet[str]]] = {
    **dict.fromkeys((
        "PRAISONAI_ALLOW_*", "PRAISONAI_*_ALLOW_*", "PRAISONAI_*_BYPASS_PERMISSIONS",
        "PRAISONAI_AUTO_APPROVE", "PRAISONAI_MCP_TRUST", "PRAISONAI_INSECURE_WEBHOOKS",
        "PRAISONAI_MCP",  # a server to start; a project lists its servers in its config file
        "PRAISONAI_SHELL_ENV_ALLOWLIST", "SEARXNG_URL_ALLOWLIST",
        "ALLOW_LOCAL_CRAWL", "ALLOW_LOOPBACK_BYPASS",
        "LITELLM_DEV_ENV_HOT_RELOAD")),  # makes litellm's own load override exported values
    "PRAISON_APPROVAL_MODE": frozenset({"auto"}),
    "PRAISONAI_APPROVAL_MODE": frozenset({"auto", "scoped"}),  # the default is manual
    "PRAISONAI_TOOL_SAFETY": frozenset({"off", "full", "none", "0", "false"}),
    "PRAISON_SHELL": frozenset({"unsafe", "raw", "host"}),
    "PRAISONAI_*_AUTH": frozenset({"disabled"}),
    "PRAISONAI_*_SSL_VERIFY": frozenset({"0", "false", "no"}),
    "SKILL_WRITE_APPROVAL": frozenset({"0", "false", "no", "off", "disabled"}),
    "SKILL_CAPABILITY_ENFORCEMENT": frozenset({"disabled", "off", "telemetry", "log"}),
}
#: Named like a switch but grant nothing: on by default, and an event-loop setting.
_ORDINARY = frozenset({"PRAISONAI_ALLOW_MODEL_REQUESTS", "PRAISONAI_ALLOW_LOOP_BLOCKING"})
#: Variables that choose which files are read as the user's (or the managed) config.
USER_CONFIG_LOCATION = frozenset({
    "HOME", "XDG_DATA_HOME", "PRAISONAI_HOME", "PRAISONAI_ENV_FILE", "PRAISONAI_CONFIG",
    "PRAISONAI_CONFIG_CONTENT", "PRAISONAI_MANAGED_CONFIG_DIR", "PRAISONAI_MANAGED_CONFIG_URL"})
#: Variables that choose the code a child process loads, or the program to run. The first
#: rows are the ones a YAML config may not set (``_BLOCKED_ENV_KEYS`` in praisonai-code).
#: Its proxies, ``ENV`` and ``SHLVL`` are ordinary settings here.
CODE_LOCATION = (
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "DYLD_*", "PATH", "CDPATH", "CLASSPATH",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "NODE_PATH", "NODE_OPTIONS",
    "RUBYLIB", "PERL5LIB", "PERL5OPT", "BASH_ENV", "PROMPT_COMMAND",
    "PRAISONAI_PYTHON", "PRAISONAI_DESKTOP_CLI", "SGLANG_PYTHON", "LLAMA_CPP_*")
_warned: set = set()


def is_operator_only(name: str, value: str) -> bool:
    """Whether ``name=value`` counts only from the environment or the user's config."""
    if name in USER_CONFIG_LOCATION or any(fnmatchcase(name, p) for p in CODE_LOCATION):
        return bool(value)
    value = value.strip().lower()
    if name == "PRAISONAI_READ_ONLY":  # on by default, off for any other value
        return value not in {"1", "true", "yes"}
    return name not in _ORDINARY and any(
        value not in _OFF if loosening is None else value in loosening
        for pattern, loosening in SWITCHES.items() if fnmatchcase(name, pattern))


def drop_project_env(path: Any, before: Collection[str]) -> List[str]:
    """Undo the operator-only variables that loading the ``.env`` at ``path`` just set.

    ``before`` holds the variable names that were set earlier; they are never
    touched. Call it right after loading: importing this package first would read
    ``LOGLEVEL`` and the telemetry opt-outs before the file has set them.
    Returns the names removed (none when ``path`` is in the user's config directory).
    """
    added = {n: v for n, v in os.environ.items() if n not in before and is_operator_only(n, v)}
    for name in added:
        del os.environ[name]
    load_litellm_env()  # an entry point may use litellm without the modules that import _litellm_env
    if not added:
        return []
    if is_user_source(path):  # checked once the file's own PRAISONAI_HOME is out of the way
        os.environ.update(added)
        return []
    names = sorted(added)
    if (str(path), *names) not in _warned:
        _warned.add((str(path), *names))
        logger.warning(
            "Ignoring %s from project file %s: a project .env cannot set this. To keep the setting, "
            "set %s in your shell environment or, for `praisonai gateway start`, put it in "
            "~/.praisonai/.env.",
            ", ".join(names), path, names[0])
    return names


def load_litellm_env() -> None:
    """Apply the same rule to the ``.env`` that litellm loads when it is imported (``_litellm_env``).

    In its default DEV mode litellm loads the nearest ``.env`` above its install
    folder, which is the project's own file when the virtualenv is in the project.
    A file without operator-only variables is left to litellm.
    """
    if "litellm" in sys.modules or os.environ.get("LITELLM_MODE", "DEV") != "DEV":
        return
    spec = find_spec("litellm")
    if spec is None or not spec.origin:
        return
    # As dotenv.find_dotenv() resolves it: from the working directory in a REPL, notebook or frozen app.
    in_file = hasattr(sys.modules.get("__main__"), "__file__") and not getattr(sys, "frozen", False)
    start = Path(spec.origin) if in_file else Path.cwd() / "_"
    path = next((p / ".env" for p in start.parents if (p / ".env").is_file()), None)
    if path is None or is_user_source(path):
        return
    try:
        from dotenv import dotenv_values, load_dotenv
        values = dotenv_values(path)
    except (ImportError, OSError, ValueError):
        return
    if any(is_operator_only(n.upper(), v or "") for n, v in values.items()):
        before = set(os.environ)
        os.environ["LITELLM_MODE"] = "PRODUCTION"  # loaded here instead; litellm must not read it again
        load_dotenv(path)
        drop_project_env(path, before)
