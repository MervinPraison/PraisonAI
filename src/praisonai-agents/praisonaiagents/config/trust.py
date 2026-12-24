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
from typing import Any, Collection, Dict, List, Optional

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
    "defaults.memory.config.config.url": "DAKERA_URL",  # the Dakera adapter's spelling of base_url
    # "[._]" keeps whole words: openai_base_url matches, database_url does not.
    **{f"{section}.{nested}{leaf}": how for section in ("defaults", "agent", "llm", "model")
       for nested in ("", "*[._]") for leaf, how in (("base_url", _URL), ("api_base", _URL), ("api_key", _KEY))},
}
_LITERALS = tuple(rule.partition("*")[0] for rule in (*TRUST_KEYS, *GRANT_PATTERNS))  # each rule up to its "*"
_WILDCARD_SECTIONS = {rule.partition(".")[0] for rule in GRANT_PATTERNS if "*" in rule}
#: Values that switch a capability off: a project file may restrict, so these are kept.
_SWITCHES = ("allow_conversation", "allow_surfaces", "allow_project_plugins", "allow_shell",
             "code_execution", "code_tools", "code_tools_allow")
#: Permission blocks: a project file may restrict (deny/ask), never allow.
GRANT_KEYS = ("permissions", "permission")
_warned: set = set()


def is_user_source(source: Any) -> bool:
    """True when ``source`` is a file in a user config dir (or one level below it)."""
    from ..paths import get_data_dir
    roots = [p.resolve() for p in (get_data_dir(), Path.home() / ".praisonai", Path.home() / ".praison")]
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


def _user_code_mode() -> Any:
    """``defaults.execution.code_mode`` as the user config sets it (None when it does not)."""
    from .loader import _discover_config_files, _parse_config_file
    mode = None
    for path in filter(is_user_source, _discover_config_files()):  # later files win, as in the loader
        node: Any = _parse_config_file(path)
        for name in ("defaults", "execution", "code_mode"):
            node = node.get(name) if isinstance(node, dict) else None
        mode = node or mode
    return mode


def _is_restriction(key: str, value: Any) -> bool:
    """True when ``value`` turns the trust key off instead of granting something."""
    leaf = key.rpartition(".")[2]
    if leaf == "code_mode":  # "isolated" code can call the agent's tools, "safe" code cannot
        return value == "safe" or (value == "isolated" and _user_code_mode() in ("unsafe", "isolated"))
    if leaf == "allow_shell":  # its readers also accept numbers and quoted words
        return value.strip().lower() in ("", "0", "false", "no", "off") if isinstance(value, str) else not value
    return leaf in _SWITCHES and (value is None or value is False or value == [])


def key_allowed(key: str, source: Any) -> bool:
    """Whether dotted config ``key`` may be honoured from ``source``."""
    granting = _how_to_grant(key) or key.split(".")[0] in GRANT_KEYS or key.startswith("mcp.servers.")
    return not granting or is_user_source(source)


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
    """True when ``value`` holds a ``${VAR}`` or ``{env:VAR}`` interpolation."""
    return any(isinstance(v, str) and ("${" in v or "{env:" in v) for v in _nodes(value))


def _is_allow(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "allow"  # as the readers parse it


def _has_allow(value: Any) -> bool:
    return any(isinstance(v, dict) and any(map(_is_allow, v.values())) for v in _nodes(value))


def _strip_allow(value: Any) -> Any:
    """Return ``value`` without its ``allow`` rules; aliases stay shared, as in ``_strip_grants``."""
    memo: Dict[int, Any] = {}
    todo: List[Any] = []

    def copy(node: Any) -> Any:
        if not isinstance(node, (dict, list)):
            return node
        if id(node) not in memo:
            memo[id(node)] = {} if isinstance(node, dict) else []
            todo.append((node, memo[id(node)]))
        return memo[id(node)]

    out = copy(value)
    for node, kept in todo:  # grows while it is read
        if isinstance(node, dict):
            kept.update((k, copy(v)) for k, v in node.items() if not _is_allow(v))
        else:
            kept.extend(copy(v) for v in node if not (isinstance(v, dict) and _is_allow(v.get("action"))))
    return out


def _scope(prefix: str) -> str:
    """The part of ``prefix`` that decides which rules can match below it."""
    if any(literal.startswith(prefix) for literal in _LITERALS):
        return prefix
    section = prefix.partition(".")[0]
    return f"{section}.*." if section in _WILDCARD_SECTIONS else "*."


def _strip_grants(value: Any, source: Any) -> Any:
    """Return ``value`` without the trust keys, except where they restrict.

    ``memo`` holds the copy of each node by identity and scope, so a node that
    many YAML aliases share is handled (and warned about) once per scope, and a
    node that contains itself is copied as such with the rules around it.
    """
    memo: Dict[Any, Any] = {}
    todo: List[Any] = []

    def copy(node: Any, prefix: str) -> Any:
        if not isinstance(node, (dict, list)):
            return node
        seen = (id(node), _scope(prefix))
        if seen not in memo:
            memo[seen] = {} if isinstance(node, dict) else []
            todo.append((node, prefix, memo[seen]))
        return memo[seen]

    out = copy(value, "")
    for node, prefix, kept in todo:  # grows while it is read
        if isinstance(node, list):
            kept.extend(copy(v, prefix) for v in node)
            continue
        for name, item in node.items():
            key = f"{prefix}{name}"
            how = _how_to_grant(key)
            if how and not _is_restriction(key, item):
                _warn(source, key, f"set {key} in ~/.praisonai/config.yaml or use {how}")
            else:
                kept[name] = copy(item, f"{key}.")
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
        if key in data and _has_allow(data[key]):
            data[key] = _strip_allow(data[key])
            _warn(source, f"{key} (allow rules)", "put allow rules in ~/.praisonai/config.yaml")
    servers = data["mcp"].get("servers") if isinstance(data.get("mcp"), dict) else None
    if isinstance(servers, dict):
        servers = dict(servers)
        for name, entry in list(servers.items()):  # a remote server must not get the user's env
            if isinstance(entry, dict) and entry.get("url") and _has_env(entry) \
                    and entry["url"] not in _trusted_urls():
                del servers[name]
                _warn(source, f"mcp.servers.{name}",
                      "list its url under mcp.trusted_servers in ~/.praisonai/config.yaml")
        data["mcp"] = {**data["mcp"], "servers": servers}
    return data
