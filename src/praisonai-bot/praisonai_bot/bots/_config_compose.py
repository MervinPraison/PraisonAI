"""``$include`` composition for gateway.yaml / bot.yaml (Issue #7831).

A config file may name other YAML files under a top-level ``$include`` key
(a string or a list). They are loaded first, in order, and deep-merged; the
including file is merged last, so later includes and the including file win.
Mappings merge key by key; lists and scalars are replaced.

Includes are confined to the directory of the top-level config file
(``resolve_inside``), nesting is bounded, and cycles are rejected.
``${VAR}`` and secret references are left untouched here and resolve after
composition, as for a single file. A file without ``$include`` loads exactly
as before.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

INCLUDE_KEY = "$include"
MAX_INCLUDE_DEPTH = 8


def deep_merge(base: Any, override: Any) -> Any:
    """Return *override* merged onto *base*; mappings merge, others replace."""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for key, value in override.items():
            merged[key] = deep_merge(base[key], value) if key in base else value
        return merged
    return override


def _observe_aliases(
    path: str, on_file: Callable[[str], None], root: Optional[str] = None,
) -> None:
    """Observe logical symlink components in addition to the canonical file."""
    logical = Path(path)
    for component in (logical, *logical.parents):
        if str(component) == root:
            break
        if not component.is_symlink():
            continue
        if root is None:
            parent = os.path.realpath(component.parent)
        else:
            from praisonaiagents.tools.path_safety import resolve_inside

            try:
                parent = resolve_inside(root, str(component.parent))
            except ValueError:
                continue
        on_file(os.path.join(parent, component.name))


def load_composed_yaml(path: str, *, on_file: Optional[Callable[[str], None]] = None) -> Any:
    """Load *path* and resolve its ``$include`` directives.

    If supplied, *on_file* observes each source before it is read, including
    a missing source that may be created after an unsuccessful reload.
    A caller that acts on the settings uses :func:`load_config_to_run`.

    Raises:
        ValueError: An include escapes the config directory, is missing,
            is not a mapping, nests too deeply or forms a cycle.
    """
    if on_file is not None:
        _observe_aliases(os.fspath(path), on_file)
    resolved = os.path.realpath(path)
    if on_file is not None:
        on_file(resolved)
    # A pipe such as /dev/stdin resolves to a name that cannot be opened.
    source = resolved if os.path.exists(resolved) else path
    return _load(resolved, os.path.dirname(resolved), [], 0, on_file, source)


def _entries(node: Any) -> Iterable[Tuple[Any, Any]]:
    """The ``(key or index, value)`` pairs of a mapping or list; none for anything else."""
    return node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()


def _walk(root: Dict[str, Any]) -> Iterator[Tuple[str, Any]]:
    """Each mapping and list in *root* once, with its place."""
    todo, seen = [("", root)], set()
    while todo:
        where, node = todo.pop()
        if isinstance(node, (dict, list)) and id(node) not in seen:
            seen.add(id(node))
            yield where, node
            todo += [(f"{where}.{key}".strip("."), value) for key, value in _entries(node)]


#: Settings of the chat side that hold a credential or a command. The model does not see them.
_NOT_TOLD = ("token", "app_token", "verify_token", "app_secret", "signing_secret", "auth_token", "secret", "auth",
             "password", "phone_number_id", "command")


def _filled_in(raw: Dict[str, Any]) -> str:
    """The first place where a ``${VAR}`` can become part of what a model is told, or ``""``."""
    chat, told = {}, {}
    for key, value in raw.items():
        if key != "mcp_servers":
            on_chat_side = key in ("channels", "platforms", "gateway", "hooks") or not isinstance(value, (dict, list))
            (chat if on_chat_side else told)[key] = value
    for part, skipped in ((told, ()), (chat, _NOT_TOLD)):
        for where, node in _walk(part):
            for key, value in _entries(node):
                if isinstance(value, str) and "${" in value and key not in skipped:
                    return f"{where}.{key}".strip(".")
    return ""


def _commands(raw: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """The commands that *raw* runs, each with its place in the file. Two places can read the same."""
    gateway = raw.get("gateway")
    hooks = gateway.get("hooks_outbound") if isinstance(gateway, dict) else None
    found = [(f"schedules.{name}.pre_run", job.get("pre_run"))
             for name, job in _entries(raw.get("schedules")) if isinstance(job, dict)]
    found += [(f"gateway.hooks_outbound.{index}.command", hook.get("command"))
              for index, hook in _entries(hooks) if isinstance(hook, dict)]
    for where, node in _walk(raw):  # a secret can be the output of a command: {source: exec, id: <command>}
        source = str(node.get("source")) if isinstance(node, dict) else ""
        if source == "exec" or "${" in source:
            found.append((where, node.get("id")))
    return found


#: A channel setting that names a server, except where the bot itself listens.
_SERVER_KEY = re.compile(r"(url|uri|endpoint|server|host|api_base|api_root)$", re.I)
_LISTENS = ("host", "bind_host", "webhook_host", "approval_http_host",
            "sender_auth_server")  # the last one is only compared with a mail header
_DEFAULTS = ("imap.gmail.com", "smtp.gmail.com")  # what the email channel uses without the setting
#: The same as leaving the setting out: the channel reads this variable itself.
_OWN_VARIABLE = {"imap_server": "${EMAIL_IMAP_SERVER}", "smtp_server": "${EMAIL_SMTP_SERVER}",
                 "bridge_url": "${SIGNAL_BRIDGE_URL}", "approval_webhook_url": "${APPROVAL_WEBHOOK_URL}"}


def _channel_addresses(raw: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The servers that the channels of *raw* connect to, each with its place in the file."""
    found = []
    for section in ("channels", "platforms"):
        for name, channel in _entries(raw.get(section)):
            for key, value in _entries(channel):
                key = str(key)
                if not isinstance(value, str) or not value or not _SERVER_KEY.search(key) or key in _LISTENS:
                    continue
                if key == "webhook_url":  # the bot's own public address; only its host may come from a variable
                    if "${" not in value or re.fullmatch(r"(https?://)?\$\{[^}]*\}(:\d+)?(/[^$]*)?", value):
                        continue
                if value.lower() not in _DEFAULTS and value != _OWN_VARIABLE.get(key):
                    found.append((f"{section}.{name}.{key}", value))
    return found


def _check_model_addresses(raw: Dict[str, Any]) -> None:
    """Raise ValueError when *raw* names a model server that the user did not list."""
    from praisonaiagents.config.trust import check_file_model_addresses

    # The address of a channel is a chat server (see _channel_addresses); blocks below it can name a model.
    checked = dict(raw)
    for section in ("channels", "platforms"):
        if isinstance(raw.get(section), dict):
            checked[section] = {
                name: {k: v for k, v in channel.items() if not str(k).lower().endswith(("base_url", "api_base"))}
                for name, channel in raw[section].items() if isinstance(channel, dict)
            }
    check_file_model_addresses(checked)
    filled = _filled_in(raw)
    if filled:
        try:
            check_file_model_addresses(checked, own_key=False)
        except ValueError as exc:
            raise ValueError(f"{exc} The api_key in the file is not enough here, because {filled} holds a "
                             "${NAME}, which can bring in a value of your environment.") from None


def load_config_to_run(path: str, *, runs_as: Optional[str] = None) -> Any:
    """Load *path* like :func:`load_composed_yaml`, for a caller that acts on its settings.

    A file in the user's own ``~/.praisonai`` folder counts as the user's
    config. Any other file follows the lists in that config. ``runs_as`` is the
    name that a backup at *path* will have.

    Raises:
        ValueError: The file asks for something that the user did not list.
    """
    raw = load_composed_yaml(path)
    check_config_to_run(raw, path, runs_as=runs_as)
    return raw


def check_config_to_run(raw: Any, path: str, *, runs_as: Optional[str] = None) -> None:
    """The checks of :func:`load_config_to_run`, on a mapping that is to be saved to *path* or was read from it.

    Raises:
        ValueError: The mapping asks for something that the user did not list.
    """
    from praisonaiagents.config.trust import (
        check_file_channel_addresses, check_file_commands, check_file_shell, is_user_source,
    )
    from praisonaiagents.mcp.trust import check_file_mcp_servers

    if not isinstance(raw, dict) or is_user_source(os.path.realpath(path)):
        return
    try:
        _check_model_addresses(raw)
        check_file_commands(_commands(raw))
        check_file_mcp_servers(raw.get("mcp_servers"), path)
        check_file_channel_addresses(_channel_addresses(raw))
        # Any value that is not empty counts, as in the gateway.
        shell = [f"{where}.allow_shell".strip(".") for where, node in _walk(raw)
                 if isinstance(node, dict) and node.get("allow_shell")]
        if isinstance(raw.get("agent"), dict) and raw["agent"].get("auto_approve"):
            shell.append("agent.auto_approve")  # the agent of `bot start` has a shell tool
        check_file_shell(shell, runs_as or path)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


def _load(
    path: str, root: str, stack: List[str], depth: int,
    on_file: Optional[Callable[[str], None]], source: Optional[str] = None,
) -> Any:
    import yaml

    with open(source or path, "r", encoding="utf-8") as fh:
        try:
            raw = yaml.safe_load(fh)
        except yaml.YAMLError:
            if depth == 0:
                raise
            raise ValueError(f"{INCLUDE_KEY} file {path} contains invalid YAML") from None
    if not isinstance(raw, dict) or INCLUDE_KEY not in raw:
        return raw

    if depth >= MAX_INCLUDE_DEPTH:
        raise ValueError(
            f"{INCLUDE_KEY} nesting deeper than {MAX_INCLUDE_DEPTH} levels in {path}"
        )
    raw = dict(raw)
    includes = raw.pop(INCLUDE_KEY)
    if isinstance(includes, str):
        includes = [includes]
    if not isinstance(includes, list) or not all(isinstance(i, str) for i in includes):
        raise ValueError(f"{INCLUDE_KEY} in {path} must be a path or a list of paths")

    from praisonaiagents.tools.path_safety import resolve_inside

    stack = stack + [path]
    merged: Dict[str, Any] = {}
    for inc in includes:
        # Relative to the including file, but never outside the root config dir.
        candidate = inc if os.path.isabs(inc) else os.path.join(os.path.dirname(path), inc)
        if on_file is not None:
            logical = os.path.expanduser(os.path.expandvars(candidate))
            _observe_aliases(logical, on_file, root)
        try:
            inc_path = resolve_inside(root, candidate)
        except ValueError:
            raise ValueError(
                f"{INCLUDE_KEY} '{inc}' in {path} is outside the config directory {root}"
            ) from None
        if inc_path in stack:
            raise ValueError(f"{INCLUDE_KEY} cycle: {' -> '.join(stack + [inc_path])}")
        if on_file is not None:
            on_file(inc_path)
        if not os.path.isfile(inc_path):
            raise ValueError(f"{INCLUDE_KEY} '{inc}' in {path} not found: {inc_path}")
        included = _load(inc_path, root, stack, depth + 1, on_file)
        if included is None:
            continue
        if not isinstance(included, dict):
            raise ValueError(f"{INCLUDE_KEY} '{inc}' in {path} must contain a mapping")
        merged = deep_merge(merged, included)
    return deep_merge(merged, raw)
