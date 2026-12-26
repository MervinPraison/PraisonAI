"""Which config keys a project file may set.

A project file (``.praisonai/config.yaml``, ``praisonai.yaml``, command or agent
front matter in a cloned repository) is untrusted (SECURITY.md). It may tune
behaviour but not grant a capability: run code or shell, approve tools, or
choose where the user's secrets go. Those keys count only from the user config
(``~/.praisonai``, ``PRAISONAI_HOME``), the environment or code. Every reader of
a project file calls :func:`drop_project_trust_keys`.
"""

from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple

from .._config import _str_to_bool
from .._logging import get_logger

logger = get_logger(__name__)

_KEY, _URL = "the provider API key variable", "OPENAI_BASE_URL"
#: Keys that grant a capability, and how the operator grants it instead.
TRUST_KEYS: Dict[str, str] = {
    "defaults.base_url": _URL, "defaults.api_key": _KEY, "agent.base_url": _URL,
    "agent.api_key": _KEY, "llm.base_url": _URL, "model.base_url": _URL, "model.api_key": _KEY,
    "plugins.allow_project_plugins": "PRAISONAI_ALLOW_PROJECT_PLUGINS=true",
    "commands.allow_shell": "PRAISONAI_ALLOW_SHELL=true",
    "allow_shell": "PRAISONAI_ALLOW_SHELL=true (or keep the command in ~/.praisonai/commands)",
}
_CODE, _OPTIONS = "Agent(execution=ExecutionConfig(...))", "PluginManager.set_plugin_options()"
#: Grants by dotted pattern (``*`` spans any depth, so a plugin name or a nested model block).
GRANT_PATTERNS: Dict[str, str] = {
    "plugins.*.allow_conversation": _OPTIONS, "plugins.*.allow_surfaces": _OPTIONS,
    "defaults.execution.code_execution": _CODE, "defaults.execution.code_mode": _CODE,
    "defaults.execution.code_tools": _CODE, "defaults.execution.code_tools_allow": _CODE,
    "checkpoints.storage_dir": "PRAISONAI_HOME",
    # The Dakera adapter's spelling of base_url, plain and in a nested "config".
    "defaults.memory.config.url": "DAKERA_URL", "defaults.memory.config.config.url": "DAKERA_URL",
    # OPENAI_BASE_URL also moves the chat model, so a store's own endpoint is set in code instead.
    **{f"{section}.{store}*[._]{leaf}": how for section in ("defaults", "agent")
       for store, how in (("memory", "Agent(memory=MemoryConfig(...))"), ("knowledge", "Agent(knowledge=KnowledgeConfig(...))"))
       for leaf in ("base_url", "api_base")},
    # "[._]" keeps whole words: openai_base_url matches, database_url does not.
    **{f"{section}.{nested}{leaf}": how for section in ("defaults", "agent", "llm", "model")
       for nested in ("", "*[._]") for leaf, how in (("base_url", _URL), ("api_base", _URL), ("api_key", _KEY))},
}
_LITERALS = tuple(rule.partition("*")[0] for rule in (*TRUST_KEYS, *GRANT_PATTERNS))  # each rule up to its "*"
_WILDCARD_STARTS = sorted({rule.partition("*")[0] for rule in GRANT_PATTERNS if "*" in rule}, key=len, reverse=True)
_MAX_SHOWN = 200  # characters of a key path that a warning shows


def _is_placeholder(value: Any) -> bool:
    """True for text a loader may replace later: ``${VAR}``, ``{env:VAR}`` or ``{file:path}``."""
    return isinstance(value, str) and any(mark in value for mark in ("${", "{env:", "{file:"))


def _shell_off(value: Any) -> bool:
    if isinstance(value, str):
        return not (_str_to_bool(value.strip()) or _is_placeholder(value))
    return not (isinstance(value, (int, float)) and value)


#: Per switch, whether its reader takes a value as off: a project file may restrict, so those are kept.
_READS_AS_OFF: Dict[str, Callable[[Any], bool]] = {
    "allow_shell": _shell_off,  # custom_definitions._coerce_bool: only true words and numbers turn it on
    "allow_conversation": lambda value: value is not True,  # PluginManager: only a literal true grants
    **dict.fromkeys(("allow_surfaces", "allow_project_plugins", "code_execution", "code_tools",
                     "code_tools_allow"), lambda value: not value),  # tested for truth, so "false" is on
}
#: Permission blocks: a project file may restrict (deny/ask), never allow.
GRANT_KEYS = ("permissions", "permission")
_warned: set = set()


def is_user_source(source: Any) -> bool:
    """True when ``source`` is a file in a user config dir (or one level below it)."""
    from ..paths import get_data_dir
    roots = []
    for root in (get_data_dir, lambda: Path.home() / ".praisonai", lambda: Path.home() / ".praison"):
        try:
            roots.append(root().resolve())
        except (OSError, RuntimeError):  # a user without a home folder
            pass
    try:
        path = Path(source).expanduser().resolve()
    except (OSError, RuntimeError, TypeError):
        return False
    return path.parent in roots or path.parent.parent in roots


def _how_to_grant(key: str) -> Optional[str]:
    """How the operator grants dotted ``key``, or None when it is not a trust key."""
    if key in TRUST_KEYS:
        return TRUST_KEYS[key]
    return next((how for pattern, how in GRANT_PATTERNS.items() if fnmatchcase(key, pattern)), None)


def _user_execution(name: str) -> Any:
    """``defaults.execution.<name>`` as the user config sets it (None when it does not)."""
    from .loader import _discover_config_files, _parse_config_file
    value = None
    for path in filter(is_user_source, _discover_config_files()):  # later files win, as in the loader
        node: Any = _parse_config_file(path)
        for part in ("defaults", "execution", name):
            node = node.get(part) if isinstance(node, dict) else None
        value = node or value
    return value


def _is_restriction(key: str, value: Any) -> bool:
    """True when ``value`` grants nothing beyond what the user config grants."""
    leaf = key.rpartition(".")[2]
    if leaf == "code_mode":  # "isolated" code can call the agent's tools, "safe" code cannot
        return value == "safe" or (value == "isolated" and _user_execution(leaf) in ("unsafe", "isolated"))
    if leaf in _READS_AS_OFF and _READS_AS_OFF[leaf](value):
        return True
    if leaf == "code_tools_allow" and isinstance(value, list):  # a shorter list narrows the user's
        allowed = _user_execution(leaf)
        return isinstance(allowed, list) and all(tool in allowed for tool in value)
    return False


def key_allowed(key: str, source: Any) -> bool:
    """Whether dotted config ``key`` may be honoured from ``source``."""
    granting = _how_to_grant(key) or key.split(".")[0] in GRANT_KEYS or key.startswith("mcp.servers.")
    return not granting or is_user_source(source)


def _user_config(section: str, source: Any) -> str:
    """The user config file that the reader of ``section`` opens, for a warning about ``source``."""
    from ..paths import get_data_dir
    root, names = get_data_dir(), ("config.toml", "config.yaml", "config.yml")
    if section not in ("defaults", "plugins", "mcp"):  # read by the CLI: config.toml pairs with config.toml
        if Path(str(source)).name == "config.toml":
            names = names[:1]
        else:
            root, names = Path.home() / ".praisonai", names[1:]
    fallback = "config.yaml" if "config.yaml" in names else names[0]
    name = next((n for n in names if (root / n).exists()), fallback)
    shown = f"~/.praisonai/{name}"
    return shown if root == Path.home() / ".praisonai" else f"{shown} (here {root / name})"


def _warn(source: Any, key: str, how: str) -> None:
    if (str(source), key) not in _warned:
        _warned.add((str(source), key))
        logger.warning("Ignoring %s from project file %s: a project file cannot grant this. "
                       "To trust it, %s.", key, source, how)


def _nodes(value: Any) -> Collection[Any]:
    """``value`` and everything below it, each once however many YAML aliases point to it."""
    seen: Dict[int, Any] = {}
    todo = [value]
    while todo:
        node = todo.pop()
        if id(node) not in seen:
            seen[id(node)] = node
            todo.extend(node.values() if isinstance(node, dict) else node if isinstance(node, list) else ())
    return seen.values()


def _has_env(value: Any) -> bool:
    """True when ``value`` holds an interpolation."""
    return any(map(_is_placeholder, _nodes(value)))


def _is_allow(value: Any) -> bool:
    """True for an action the readers take as ``allow``, or that a placeholder may turn into it."""
    return isinstance(value, str) and (value.strip().lower() == "allow" or _is_placeholder(value))


def _strip_allow(value: Any) -> Tuple[Any, bool]:
    """Return ``value`` without its ``allow`` rules, and whether it had any.

    A list item with an ``action`` is one rule, decided by that action alone;
    any other mapping is ``pattern: action``. Aliases stay shared, as in ``_strip_grants``.
    """
    memo: Dict[Any, Any] = {}
    todo: List[Any] = []

    def copy(node: Any, rule: bool = False) -> Any:
        if not isinstance(node, (dict, list)):
            return node
        if (id(node), rule) not in memo:
            memo[id(node), rule] = {} if isinstance(node, dict) else []
            todo.append((node, rule, memo[id(node), rule]))
        return memo[id(node), rule]

    out = copy(value)
    for node, rule, kept in todo:  # grows while it is read
        if isinstance(node, dict):
            kept.update((k, copy(v)) for k, v in node.items() if rule or not _is_allow(v))
            continue
        for item in node:
            structured = isinstance(item, dict) and "action" in item
            if not (structured and _is_allow(item["action"])):
                kept.append(copy(item, structured))
    return out, any(len(kept) != len(node) for node, _, kept in todo)


def _scope(prefix: str) -> str:
    """A short stand-in for ``prefix`` below which the same rules match.

    That is ``prefix`` itself while a rule may still spell it out, then the
    longest start of a ``*`` rule that it has passed.
    """
    if any(literal.startswith(prefix) for literal in _LITERALS):
        return prefix
    return next((start for start in _WILDCARD_STARTS if prefix.startswith(start)), "") + "*."


def _shown_path(scope: str, parent: Any, name: Any) -> str:
    """The dotted path of ``name`` for a warning; of a very long one, its scope and its end."""
    parts, size = [str(name)], len(str(name))
    while parent and size <= _MAX_SHOWN:
        parent, name = parent
        parts.append(name)
        size += len(name) + 1
    path = ".".join(reversed(parts))
    return path if size <= _MAX_SHOWN else f"{scope}...{path[-_MAX_SHOWN:]}"


def _strip_grants(value: Any, source: Any) -> Any:
    """Return ``value`` without the trust keys, except where they restrict.

    ``memo`` holds the copy of each node by identity and scope, so a node that
    many YAML aliases share is handled (and warned about) once per scope, and a
    node that contains itself is copied as such with the rules around it. A node
    carries its scope and a ``(parent, name)`` link, not its path, which can be long.
    """
    memo: Dict[Any, Any] = {}
    todo: List[Any] = []

    def copy(node: Any, scope: str, link: Any) -> Any:
        if not isinstance(node, (dict, list)):
            return node
        seen = (id(node), scope)
        if seen not in memo:
            memo[seen] = {} if isinstance(node, dict) else []
            todo.append((node, scope, link, memo[seen]))
        return memo[seen]

    out = copy(value, "", None)
    for node, scope, link, kept in todo:  # grows while it is read
        if isinstance(node, list):
            kept.extend(copy(v, scope, link) for v in node)
            continue
        for name, item in node.items():
            key = f"{scope}{name}"
            how = _how_to_grant(key)
            if how and not _is_restriction(key, item):
                path = _shown_path(scope, link, name)
                _warn(source, path, f"set {path} in {_user_config(key.partition('.')[0], source)} or use {how}")
            else:
                kept[name] = copy(item, _scope(f"{key}."), (link, str(name)))
    return out


def _trusted_urls() -> List[str]:
    """Entries under ``mcp.trusted_servers`` in the user config (the store ``mcp.trust`` uses)."""
    from .loader import _parse_config_file
    from ..paths import get_data_dir
    urls: List[str] = []
    for path in (get_data_dir() / n for n in ("config.yaml", "config.yml", "config.toml")):
        mcp = _parse_config_file(path).get("mcp") if path.is_file() else None
        urls += [str(u) for u in (mcp.get("trusted_servers") or [])] if isinstance(mcp, dict) else []
    return urls


def drop_project_trust_keys(data: Any, source: Any) -> Any:
    """Return ``data`` read from ``source`` without the keys a project file may not set.

    User config data is returned unchanged. Call it before ``${VAR}`` interpolation.
    """
    if not isinstance(data, dict) or is_user_source(source):
        return data
    data = _strip_grants(data, source)
    for key in GRANT_KEYS:
        if key in data:
            data[key], dropped = _strip_allow(data[key])
            if dropped:
                _warn(source, f"{key} (allow rules)", f"put allow rules in {_user_config(key, source)}")
    servers = data["mcp"].get("servers") if isinstance(data.get("mcp"), dict) else None
    if isinstance(servers, dict):
        servers = dict(servers)
        for name, entry in list(servers.items()):  # a remote server must not get the user's env
            if isinstance(entry, dict) and entry.get("url") and _has_env(entry) \
                    and entry["url"] not in _trusted_urls():
                del servers[name]
                _warn(source, f"mcp.servers.{name}",
                      f"list its url under mcp.trusted_servers in {_user_config('mcp', source)}")
        data["mcp"] = {**data["mcp"], "servers": servers}
    return data
