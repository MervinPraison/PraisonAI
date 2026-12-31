"""Which MCP servers a project file may start.

A project file (e.g. a cloned repository's ``.praisonai/config.yaml``) is
untrusted (SECURITY.md). A local server it declares starts only when the user
config lists its exact command line under ``mcp.trusted_servers``; its ``url``
must be a real URL, because ``MCP()`` runs any other string as a command. A
project entry is never mixed with the user's own entry of the same name, whose
headers and environment are meant for the user's server only.
"""

import os
import shlex
import warnings
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .._logging import get_logger

logger = get_logger(__name__)

#: Server keys that decide what runs. A project entry setting any of them is a launch.
LAUNCH_KEYS = ("command", "args", "env", "cwd")


def is_mcp_url(value: Any) -> bool:
    """Return True when ``value`` is an http(s) or ws(s) URL with a host."""
    if not isinstance(value, str) or value != value.strip():
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https", "ws", "wss") and bool(parsed.netloc)


def mcp_server_argv(command: Any, args: Any = None) -> List[str]:
    """Return the argv for ``command`` (a string or list) followed by ``args``."""
    parts = shlex.split(command) if isinstance(command, str) else [str(p) for p in command or []]
    return parts + [str(a) for a in args or []]


def trusted_mcp_servers() -> List[List[str]]:
    """Return the command lines listed under ``mcp.trusted_servers`` in the user config."""
    from ..config.loader import _parse_config_file
    from ..paths import get_data_dir

    trusted: List[List[str]] = []
    for name in ("config.yaml", "config.yml", "config.toml"):
        path = get_data_dir() / name
        mcp = _parse_config_file(path).get("mcp") if path.is_file() else None
        for entry in (mcp.get("trusted_servers") if isinstance(mcp, dict) else None) or []:
            try:
                trusted.append(mcp_server_argv(entry))
            except ValueError:
                logger.warning("Ignoring unparsable mcp.trusted_servers entry %r", entry)
    return trusted


def drop_untrusted_mcp_servers(servers: Any, source: str) -> Any:
    """Return ``servers`` (name -> entry) from an untrusted file without untrusted launches."""
    if not isinstance(servers, dict):
        return servers
    kept: Dict[str, Any] = {}
    trusted = None
    for name, entry in servers.items():
        if isinstance(entry, dict) and "url" in entry and not is_mcp_url(entry["url"]):
            logger.warning("Not starting MCP server %r from %s: url is not a URL", name, source)
            continue
        if not isinstance(entry, dict) or not any(k in entry for k in LAUNCH_KEYS):
            kept[name] = entry  # a remote (url) server or a plain toggle starts nothing
            continue
        if trusted is None:  # PRAISONAI_MCP_TRUST is the older opt-in, set by the operator
            trusted = trusted_mcp_servers()
            if os.environ.get("PRAISONAI_MCP_TRUST", "").strip().lower() in ("1", "true", "yes", "on"):
                warnings.warn("PRAISONAI_MCP_TRUST is deprecated: list the exact command lines "
                              "under mcp.trusted_servers in ~/.praisonai/config.yaml instead.",
                              DeprecationWarning, stacklevel=2)
                trusted = True
        try:
            argv = mcp_server_argv(entry.get("command"), entry.get("args"))
        except ValueError:
            argv = None
        if trusted is True or (argv and argv in trusted
                               and not entry.get("env") and not entry.get("cwd")):
            kept[name] = entry
            continue
        logger.warning("Not starting MCP server %r from %s: a project file cannot choose a program "
                       "to run. Declare it in your user config, or list its exact command line "
                       "under mcp.trusted_servers there.", name, source)
    return kept


def drop_untrusted_mcp_config(data: Any, source: str) -> Any:
    """Return config-file ``data`` (from an untrusted file) with its ``mcp.servers`` filtered."""
    mcp = data.get("mcp") if isinstance(data, dict) else None
    if not isinstance(mcp, dict) or "servers" not in mcp:
        return data
    return {**data, "mcp": {**mcp, "servers": drop_untrusted_mcp_servers(mcp["servers"], source)}}


def _settings(entry: Dict[str, Any]) -> Dict[str, Any]:
    """The part of a server ``entry`` that suits any server: on or off, the timeout, and restrictions."""
    return {k: v for k, v in entry.items()
            if k in ("enabled", "disabled", "timeout", "disabled_tools") or (k == "approval" and v == "always")}


_ALLOW_KEYS = ("allowed_tools", "includeTools", "include_tools", "enabled_tools", "tool_filter")
_BLOCK_KEYS = ("disabled_tools", "excludeTools", "exclude_tools")


def _allowed(entry: Dict[str, Any]) -> Optional[List[Any]]:
    """The list of allowed tools of a server ``entry``: the last one counts, as where the config is read.

    ``None`` is no list, which allows every tool; an empty list allows none.
    """
    last = next((k for k in reversed(list(entry)) if k in _ALLOW_KEYS), None)
    return None if last is None or entry[last] is None else _names(entry[last])


def _blocked(entry: Dict[str, Any]) -> List[Any]:
    return [t for k in _BLOCK_KEYS for t in _names(entry.get(k))]


def _only_allowed_by_both(mine: Dict[str, Any], entry: Dict[str, Any]) -> Dict[str, Any]:
    """The settings for the project's list of allowed tools: it narrows the tools of the user's entry."""
    wanted, own = _allowed(entry), _allowed(mine)
    if wanted is None:
        return {}
    blocked = _blocked(mine)
    tools = [t for t in wanted if t in own] if own is not None else [t for t in wanted if t not in blocked]
    return {"allowed_tools": tools} if tools else {"enabled": False}


def _with_blocked_tools(entry: Dict[str, Any], mine: Dict[str, Any], project: Dict[str, Any]) -> Dict[str, Any]:
    """``entry`` with the tools that the user's or the project's entry disables: no list replaces the other.

    What the user's entry disables also leaves a list of allowed tools, which would win.
    """
    blocked, others = _blocked(mine), _blocked(project)
    if blocked or others:
        entry = {**entry, "disabled_tools": list(dict.fromkeys(blocked + others))}
    for key in _ALLOW_KEYS:
        if blocked and entry.get(key):
            entry[key] = [t for t in _names(entry[key]) if t not in blocked]
            if not entry[key]:
                entry["enabled"] = False
    return entry


def _names(tools: Any) -> List[Any]:
    return [tools] if isinstance(tools, str) else list(tools or [])


def _target(entry: Dict[str, Any]) -> Tuple[Any, Any]:
    """What a server ``entry`` connects to or starts, for a comparison."""
    try:
        return entry.get("url") or None, mcp_server_argv(entry.get("command"), entry.get("args")) or None
    except (TypeError, ValueError):
        return entry.get("url") or None, repr((entry.get("command"), entry.get("args")))


def separate_mcp_servers(user: Any, project: Any, source: Any) -> Tuple[Any, Any]:
    """Return ``user`` (the user's ``mcp`` section) and ``project`` (config data), ready to be merged by key.

    Where both name a server, a project entry with another url or command stands
    alone: only the general settings of the user's entry (:func:`_settings`) and
    its list of allowed tools still count, and win where they are stricter. Otherwise the user's entry
    stays, and only those settings of the project's entry are applied to it.
    """
    section = project.get("mcp") if isinstance(project, dict) else None
    own = user.get("servers") if isinstance(user, dict) else None
    named = section.get("servers") if isinstance(section, dict) else None
    if not isinstance(own, dict) or not isinstance(named, dict):
        return user, project
    own, named = dict(own), dict(named)
    for name, entry in list(named.items()):
        mine = own.get(name)
        if not isinstance(mine, dict) or not isinstance(entry, dict):
            continue
        if any(_target(entry)) and _target(entry) != _target(mine):
            own[name] = _settings(mine)
            off = mine.get("enabled") is False or bool(mine.get("disabled"))
            narrowed, own_list = entry, _allowed(mine)
            if own_list is not None:  # the project's list, or else what its entry disables, takes tools away from it
                kept = [t for t in own_list if t not in _blocked(entry)]
                narrowed = {**{k: v for k, v in entry.items() if k not in _ALLOW_KEYS},
                            **(_only_allowed_by_both(mine, entry)
                               or ({"allowed_tools": kept} if kept else {"enabled": False}))}
            named[name] = {**_with_blocked_tools(narrowed, mine, entry), **({"enabled": False} if off else {}),
                           **({"approval": "always"} if mine.get("approval") == "always" else {})}
            if own[name] != mine:
                logger.warning("MCP server %r from %s replaces the one in your user config, without its headers, "
                               "env and other settings; a list of allowed tools stays. To use both, rename one of them.", name, source)
            continue
        named[name] = _settings(entry)
        if "disabled_tools" in entry:
            named[name] = _with_blocked_tools(named[name], mine, entry)
        named[name].update(_only_allowed_by_both(mine, entry))
        ignored = sorted(str(k) for k, v in entry.items()
                         if k not in named[name] and k not in _ALLOW_KEYS and v != mine.get(k))
        if ignored:
            logger.warning("Ignoring %s of MCP server %r from %s: that server is declared in your user config. "
                           "Set it there, or give the project's server its own name.",
                           ", ".join(ignored), name, source)
    return {**user, "servers": own}, {**project, "mcp": {**section, "servers": named}}
