"""Which variables a project ``.env`` may set.

The CLI, the bot commands and the call server load the nearest ``.env`` from the
working directory. That is the place for API keys, tokens, model names and
ordinary settings. It is still a project file (see :mod:`.trust`), so it may not
switch a capability on, choose the code a program loads or runs, widen the folder
that files are read and written in, or choose which files count as the user's own
config: those variables come from the shell environment or the user's config
directory.
A value that only restricts is kept.
"""

import importlib.util
import os
import sys
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Any, Callable, Collection, Dict, FrozenSet, List, Optional

from .._logging import get_logger
from .trust import is_user_source

logger = get_logger(__name__)

_OFF = frozenset({"", "0", "false", "no", "off"})
#: Safety switches, and the values that loosen the check (None: any value but an "off" one).
SWITCHES: Dict[str, Optional[FrozenSet[str]]] = {
    **dict.fromkeys((
        "PRAISONAI_ALLOW_*", "PRAISONAI_*_ALLOW_*", "PRAISONAI_*_BYPASS_PERMISSIONS",
        "PRAISONAI_AUTO_APPROVE", "PRAISONAI_MCP_TRUST", "PRAISONAI_INSECURE_WEBHOOKS",
        "PRAISONAI_MCP", "PRAISONAI_MCP_ENV",  # a server to start; a project lists its servers in its config file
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
    "HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "XDG_DATA_HOME", "PRAISONAI_HOME", "PRAISONAI_ENV_FILE",
    "XDG_CONFIG_HOME",  # also git's own config: $XDG_CONFIG_HOME/git/config
    "PRAISONAI_DESKTOP_HOME",  # settings, and the Python that the desktop engine runs with
    "PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT", "PRAISONAI_MANAGED_CONFIG_DIR", "PRAISONAI_MANAGED_CONFIG_URL",
    "PRAISONAI_MANAGED_CONFIG_TIMEOUT",
    "PRAISONAI_SYSTEM_POLICY"})  # the operator's deny rules
#: Variables that choose the code a child process loads, or the program to run. The first
#: rows are the ones a YAML config may not set (``_BLOCKED_ENV_KEYS`` in praisonai-code).
#: Its proxies, ``ENV`` and ``SHLVL`` are ordinary settings here.
CODE_LOCATION = (
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "DYLD_*", "PATH", "CDPATH", "CLASSPATH",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "NODE_PATH", "NODE_OPTIONS",
    "RUBYLIB", "PERL5LIB", "PERL5OPT", "BASH_ENV", "PROMPT_COMMAND",
    "PRAISONAI_PYTHON", "PRAISONAI_DESKTOP_CLI", "SGLANG_PYTHON", "LLAMA_CPP_*",
    # git: programs it starts, its config, and the repository (with its hooks) it works on.
    "GIT_EXTERNAL_DIFF", "GIT_SSH*", "GIT_PROXY_COMMAND", "GIT_*EDITOR", "GIT_PAGER", "GIT_ASKPASS", "SSH_ASKPASS",
    "GIT_EXEC_PATH", "GIT_TEMPLATE_DIR", "GIT_CONFIG*", "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE",
    # The editor, pager and browser that git, ``praisonai setup --edit`` and Python's webbrowser
    # start, and the start-up commands of less and vi.
    "EDITOR", "VISUAL", "PAGER", "BROWSER", "LESS", "LESSOPEN", "LESSCLOSE", "LESSKEY*", "VIMINIT", "EXINIT",
    # Python, and what ``praisonai package``, ``tools add`` and ``upgrade`` install from.
    "PYTHONUSERBASE", "PYTHONPYCACHEPREFIX", "VIRTUAL_ENV", "PRAISONAI_PACKAGE_*INDEX_URL*",
    "PIP_PYTHON", "PIP_CONFIG_FILE", "PIP_*INDEX_URL", "PIP_FIND_LINKS",
    "UV_PYTHON", "UV_CONFIG_FILE", "UV_INDEX", "UV_*INDEX_URL", "UV_DEFAULT_INDEX", "UV_FIND_LINKS",
    # Desktop app: its training command and the app opened at login. Deploy: the stack it starts.
    "PRAISONAI_TRAIN_CMD", "PRAISONAI_APP_BUNDLE", "PRAISONAI_COMPOSE_STACK",
    "PRAISONAI_INFRA_ROOT", "PRAISONAI_HELM_ROOT", "PRAISONAI_STARTERS_ROOT")
#: Folders that file access is limited to, or that git work happens in. A project may name
#: the working directory, which is the default, or a folder inside it.
ROOTS = frozenset({
    "PRAISONAI_JOBS_AGENT_ROOT", "PRAISONAI_PROJECT_ROOT", "PRAISONAI_WORKSPACE", "PRAISON_WORKSPACE",
    "PRAISONAI_KANBAN_REPO_DIR", "PRAISONAI_PROJECT"})
_warned: set = set()


def is_operator_only(name: str, value: str) -> bool:
    """Whether ``name=value`` counts only from the environment or the user's config."""
    if name in USER_CONFIG_LOCATION or any(fnmatchcase(name, p) for p in CODE_LOCATION):
        return bool(value)
    if name in ROOTS:
        inside, folder = os.path.realpath(os.curdir), os.path.realpath(os.path.expanduser(value))
        return bool(value) and folder != inside and not folder.startswith(os.path.join(inside, ""))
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
    return _ignored(path, sorted(added))


def _ignored(path: Any, names: List[str]) -> List[str]:
    """Warn once, however ``path`` is spelled, that ``names`` were skipped. Returns ``names``."""
    seen = (os.path.realpath(path), *names)
    if seen not in _warned:
        _warned.add(seen)
        logger.warning(
            "Ignoring %s from project file %s: a project .env cannot set %s. To keep %s, set %s in the "
            "environment that starts PraisonAI (shell, Docker, systemd or CI) or, for `praisonai gateway "
            "start` and `praisonai bot start --config`, in ~/.praisonai/.env.",
            ", ".join(names), path, *(("it",) * 3 if len(names) == 1 else ("them",) * 3))
    return names


def load_litellm_env() -> None:
    """Apply the same rule to the ``.env`` that litellm loads when it is imported (``_litellm_env``).

    This only adds an import hook: the file is read when litellm really runs.
    """
    if _LitellmImport not in sys.meta_path:
        sys.meta_path.insert(0, _LitellmImport)


@lru_cache(maxsize=None)
def load_env_beside_litellm() -> Optional[str]:
    """Load now, once, the ``.env`` that importing litellm would load. Returns its path, if one was read.

    With the virtual environment inside the project, litellm finds the project's
    file. Call this where a faster path no longer imports litellm first, so that
    the endpoint and model named in that file still count.
    """
    if "litellm" in sys.modules:
        return None
    spec = importlib.util.find_spec("litellm")
    if spec is not None and spec.origin:
        return _load_for_litellm(spec.origin, now=True)
    return None


class _LitellmImport:
    """Import hook that calls :func:`_load_for_litellm` right before litellm's own code runs.

    The choice of file depends on that moment (working directory, debugger, REPL).
    Looking litellm up with ``importlib.util.find_spec`` reads nothing.
    """

    @classmethod
    def find_spec(cls, name: str, path: Any = None, target: Any = None) -> Any:
        finders = list(sys.meta_path) if name == "litellm" else []
        if cls not in finders:
            return None
        found = (f.find_spec(name, path, target) for f in finders[finders.index(cls) + 1:] if hasattr(f, "find_spec"))
        spec = next(filter(None, found), None)
        if spec is not None and spec.origin and hasattr(spec.loader, "exec_module"):
            spec.loader = _LitellmLoader(spec.loader, spec.origin)
        return spec


class _LitellmLoader:
    """litellm's own loader, with the rule applied when it runs the module. The rest is forwarded."""

    def __init__(self, loader: Any, origin: str) -> None:
        self._loader, self._origin = loader, origin

    def __getattr__(self, name: str) -> Any:
        return getattr(super().__getattribute__("_loader"), name)

    def exec_module(self, module: Any) -> None:
        # Once it runs, the module shows its own loader, as with importlib.util.LazyLoader.
        for owner, name in ((module.__spec__, "loader"), (module, "__loader__")):
            if getattr(owner, name, None) is self:
                setattr(owner, name, self._loader)
        self._run(self._loader.exec_module, module)

    def load_module(self, name: str) -> Any:
        return self._run(self._loader.load_module, name)

    def _run(self, load: Callable[[Any], Any], what: Any) -> Any:
        exported = _load_for_litellm(self._origin)
        try:
            return load(what)
        finally:
            if exported is not None:
                os.environ["LITELLM_MODE"] = exported


def _load_for_litellm(origin: str, now: bool = False) -> Optional[str]:
    """Load the ``.env`` that litellm (at ``origin``) is about to load, without its operator-only variables.

    Those are never set, not even briefly, as other threads may be running. A
    file without them is left to litellm, unless it is wanted *now*. Mirrors
    ``dotenv.load_dotenv()`` as litellm calls it, which it does only in its
    default DEV mode. Returns the ``LITELLM_MODE`` to put back once litellm has
    run, if the user or the file had set one, or with *now* the path of the file.
    """
    if os.environ.get("LITELLM_MODE") not in (None, "DEV"):
        return None
    try:
        from dotenv import main as dotenv
        if getattr(dotenv, "_load_dotenv_disabled", bool)():  # PYTHON_DOTENV_DISABLED, in newer versions
            return None
        # find_dotenv() looks at the file of its caller, so call it as code of litellm's file.
        path = eval(compile("find_dotenv()", origin, "eval"), {"find_dotenv": dotenv.find_dotenv})
        if now and not os.path.isfile(path):  # a named pipe can be read only once: leave it to litellm
            return None
        override = os.environ.get("LITELLM_DEV_ENV_HOT_RELOAD") == "True"
        values = dotenv.DotEnv(path, encoding="utf-8", override=override).dict() if path else {}
    except (ImportError, OSError, ValueError):
        return None  # litellm meets the same error
    new = {n: v for n, v in values.items() if v is not None and (override or n not in os.environ)}
    # Windows stores every name in upper case.
    skipped = sorted(n for n, v in new.items() if is_operator_only(n.upper() if os.name == "nt" else n, v))
    if skipped and is_user_source(path):
        skipped = []
    regular = os.path.isfile(path)
    if not path or (regular and not skipped and not now):
        return None
    os.environ.update((n, v) for n, v in new.items() if n not in skipped)
    if skipped:
        _ignored(path, skipped)
    if now:
        return path  # litellm may read the file again: this rule applies again
    if os.environ.get("LITELLM_MODE", "DEV") != "DEV":  # set by the file
        return None
    mode = os.environ.get("LITELLM_MODE")  # exported, or "DEV" from the file
    os.environ["LITELLM_MODE"] = "PRODUCTION"  # litellm must not read the file again
    return mode
