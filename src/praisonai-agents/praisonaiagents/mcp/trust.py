"""Which MCP servers a project file may start.

A project file (e.g. a cloned repository's ``.praisonai/config.yaml``) is
untrusted (SECURITY.md). A local server it declares starts only when the user
config lists its exact command line under ``mcp.trusted_servers`` (a server with
``env`` or ``cwd`` as a block with the same values); its ``url``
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


def _launch(entry: Dict[str, Any]) -> Tuple[List[str], Any, Any]:
    """What ``entry`` starts: its argv, ``env`` and ``cwd``. Raises ValueError when it cannot be read."""
    try:
        argv = mcp_server_argv(entry.get("command"), entry.get("args"))
    except TypeError as exc:
        raise ValueError(str(exc)) from None
    return argv, entry.get("env") or None, entry.get("cwd") or None


def _trusted_launches() -> List[Tuple[List[str], Any, Any]]:
    """What the user config lets a file start: a command line, or a block with ``env`` or ``cwd`` too."""
    from ..config.trust import _user_entries

    trusted: List[Tuple[List[str], Any, Any]] = []
    for entry in _user_entries("mcp", "trusted_servers"):
        try:
            trusted.append(_launch(entry if isinstance(entry, dict) else {"command": entry}))
        except ValueError:  # no text of the entry: a block can hold a secret
            logger.warning("Ignoring an entry of mcp.trusted_servers in your config that cannot be read")
    return trusted


def trusted_mcp_servers() -> List[List[str]]:
    """Return the command lines listed under ``mcp.trusted_servers`` in the user config."""
    return [argv for argv, env, cwd in _trusted_launches() if not env and not cwd]


def drop_untrusted_mcp_servers(servers: Any, source: str, *, quiet: bool = False) -> Any:
    """Return ``servers`` (name -> entry) from an untrusted file without untrusted launches.

    ``quiet`` logs no warning, for a caller that reports what is missing itself.
    """
    warn = logger.debug if quiet else logger.warning
    if not isinstance(servers, dict):
        return servers
    kept: Dict[str, Any] = {}
    trusted = None
    for name, entry in servers.items():
        if isinstance(entry, dict) and "url" in entry and not is_mcp_url(entry["url"]):
            warn("Not starting MCP server %r from %s: url is not a URL", name, source)
            continue
        if not isinstance(entry, dict) or not any(k in entry for k in LAUNCH_KEYS):
            kept[name] = entry  # a remote (url) server or a plain toggle starts nothing
            continue
        if trusted is None:  # PRAISONAI_MCP_TRUST is the older opt-in, set by the operator
            trusted = _trusted_launches()
            if os.environ.get("PRAISONAI_MCP_TRUST", "").strip().lower() in ("1", "true", "yes", "on"):
                warnings.warn("PRAISONAI_MCP_TRUST is deprecated: list the exact command lines "
                              "under mcp.trusted_servers in ~/.praisonai/config.yaml instead.",
                              DeprecationWarning, stacklevel=2)
                trusted = True
        try:
            launch = _launch(entry)
        except ValueError:
            launch = ([], None, None)
        if trusted is True or (launch[0] and launch in trusted):
            kept[name] = entry
            continue
        warn("Not starting MCP server %r from %s: a project file cannot choose a program "
             "to run. Declare it in your user config, or list its exact command line "
             "(with env or cwd: a block with the same values) under mcp.trusted_servers there.",
             name, source)
    return kept


def check_file_mcp_servers(servers: Any, source: str) -> None:
    """Raise ValueError when ``mcp_servers`` of a bot or gateway file needs an entry that the user did not list.

    Such a file follows the rules of a project's ``mcp.servers``: a program needs its
    entry, and so does a url whose block holds ``${VAR}``. Call it before that is replaced.
    A server that is switched off (``enabled: false`` or ``disabled: true``) needs none.
    """
    from ..config.trust import _sends_env, _user_config

    if not isinstance(servers, dict):
        return
    entries = {name: {"command": entry} if isinstance(entry, str) else entry for name, entry in servers.items()
               if not (isinstance(entry, dict) and (entry.get("enabled") is False or entry.get("disabled") is True))}
    unread = [f"mcp_servers.{name}" for name, entry in entries.items()
              if isinstance(entry, dict) and "url" in entry and not is_mcp_url(entry["url"])]
    if unread:
        raise ValueError(f"{', '.join(unread)}: write the url as plain text that starts with http://, https://, ws:// "
                         "or wss://. A variable for the whole url is not filled in here.")
    kept = drop_untrusted_mcp_servers(entries, source, quiet=True)
    config = f"mcp.trusted_servers in {_user_config('mcp', None)}"
    missing = [f"mcp_servers.{name}" for name in entries if name not in kept]
    if missing:
        raise ValueError(  # places only: a command or env can hold a secret
            f"{', '.join(missing)}: this file names a program to start, and that needs an "
            f"entry in your own config. If you trust the file, copy the command line to the list {config}. For a "
            "server with env or cwd, copy its command, args, env and cwd there as a block, with exactly the same values.")
    sending = [f"mcp_servers.{name}" for name, entry in kept.items() if _sends_env(entry)]
    if sending:
        raise ValueError(f"{', '.join(sending)}: this file sends a ${{NAME}} of your environment to its url. "
                         f"If you trust the file, add that url to the list {config}.")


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
