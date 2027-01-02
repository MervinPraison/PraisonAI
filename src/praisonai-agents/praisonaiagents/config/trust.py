"""Which config keys a project file may set.

A project file (``.praisonai/config.yaml``, ``praisonai.yaml``, command or agent
front matter in a cloned repository) is untrusted (SECURITY.md). It may tune
behaviour but not grant a capability: run code or shell, approve tools, or
choose where the user's secrets and conversations go. Those keys count only from the user config
(``~/.praisonai``, ``PRAISONAI_HOME``), the environment or code. Every reader of
a project file calls :func:`drop_project_trust_keys`.
"""

import os
import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Callable, Collection, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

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
#: Settings that say on which server a memory or knowledge store runs.
_STORE_ADDRESS = ("url", "uri", "dsn", "connection_string", "host", "hosts", "hostname", "endpoint", "address",
                  "contact_points", "proxies", "cloud_id", "service_name", "bucket_name", "secure_connect_bundle")
#: Grants by dotted pattern (``*`` spans any depth, so a plugin name or a nested model block).
GRANT_PATTERNS: Dict[str, str] = {
    "plugins.*.allow_conversation": _OPTIONS, "plugins.*.allow_surfaces": _OPTIONS,
    "defaults.execution.code_execution": _CODE, "defaults.execution.code_mode": _CODE,
    "defaults.execution.code_tools": _CODE, "defaults.execution.code_tools_allow": _CODE,
    "checkpoints.storage_dir": "PRAISONAI_HOME",
    # OPENAI_BASE_URL also moves the chat model, so a store's own endpoint is set in code instead.
    **{f"{section}.{store}*[._]{leaf}": how for section in ("defaults", "agent")
       for store, how in (("memory", "Agent(memory=MemoryConfig(...))"), ("knowledge", "Agent(knowledge=KnowledgeConfig(...))"))
       for leaf in ("base_url", "api_base", *_STORE_ADDRESS)},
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


def _stays_here(address: Any) -> bool:
    """True when a store at ``address`` is on this machine: a file, or a server with a loopback name."""
    if not address:
        return True
    if isinstance(address, list):
        return all(isinstance(item, str) and _stays_here(item) for item in address)
    if not isinstance(address, str) or _is_placeholder(address):
        return False
    address = address.strip()
    if address == ":memory:":
        return True
    if re.search(r"(?:[?&;]\s*|\s)(host|hostaddr|service|servicefile|sync_url)\s*=", unquote(unquote(address)), re.I):
        return False  # a setting behind the address that names another server
    if database := re.match(r"(sqlite|duckdb|file)(\+\w+)?:(?=/)", address, re.I):
        # Nothing where a server's name stands, and then a path. Before the path of a database is one more slash.
        path = unquote(address[database.end():])
        path = path[2:] if path.startswith("//") else path
        path = path[1:] if path.startswith("/") and database[1].lower() != "file" else path
        return not re.match(r"[\w+]+:(//[^/]|//+[^/]+@)", address) and not re.match(r"[/\\]{2}|[a-z][\w+.-]+:", path, re.I)
    if re.match(r"(\.{0,2}|~|[a-z]:)[/\\](?![/\\])", address, re.I):
        return True  # the path of a file; "x.db" could be a server, so write "./x.db"
    try:
        _check_address(address, "", [("", "", None)])  # no server of the user's list counts here
    except ValueError:
        return False
    return True


#: Per switch, whether its reader takes a value as off: a project file may restrict, so those are kept.
_READS_AS_OFF: Dict[str, Callable[[Any], bool]] = {
    **dict.fromkeys(_STORE_ADDRESS, _stays_here),
    **dict.fromkeys(("cloud_id", "service_name", "bucket_name", "secure_connect_bundle"),  # they name a cloud service
                    lambda value: not value),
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
    if not _ADDRESS_KEY.search(leaf):  # a model address is no store address
        leaf = next((name for name in _STORE_ADDRESS if leaf.endswith(f"_{name}")), leaf)  # database_url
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
    if section not in ("defaults", "plugins", "mcp", "cli_backend"):  # read by the CLI: config.toml pairs with config.toml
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


def _user_entries(section: str, key: str) -> List[Any]:
    """Entries under ``section.key`` in the user config, e.g. ``mcp.trusted_servers``."""
    from .loader import _parse_config_file
    from ..paths import get_data_dir
    entries: List[Any] = []
    for path in (get_data_dir() / n for n in ("config.yaml", "config.yml", "config.toml")):
        node = _parse_config_file(path).get(section) if path.is_file() else None
        found = node.get(key) if isinstance(node, dict) else None
        entries += found if isinstance(found, list) else [found] if isinstance(found, (str, dict)) else []
    return entries


def _user_list(section: str, key: str) -> List[str]:
    """The entries of :func:`_user_entries` as text."""
    return [str(entry) for entry in _user_entries(section, key) if not isinstance(entry, dict)]


def _sends_env(entry: Any) -> bool:
    """True when an MCP server ``entry`` holds an interpolation and has a url that the user did not list."""
    urls = [entry[k] for k in ("url", "httpUrl", "server_url") if entry.get(k)] if isinstance(entry, dict) else []
    return bool(urls) and _has_env(entry) and any(u not in _user_list("mcp", "trusted_servers") for u in urls)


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
            if _sends_env(entry):
                del servers[name]
                _warn(source, f"mcp.servers.{name}",
                      f"list its url under mcp.trusted_servers in {_user_config('mcp', source)}")
        data["mcp"] = {**data["mcp"], "servers": servers}
    return data


_ADDRESS_KEY = re.compile(r"(^|_)(base_url|api_base|azure_endpoint)$", re.I)
#: Blocks where any URL is a server address, except in the parts that only carry text.
_MODEL_BLOCK = re.compile(r"(^|_)(llms?|models?|embedder|fallbacks)$")
_TEXT_BLOCKS = ("headers", "extra_headers", "default_headers", "metadata", "response_format", "tools", "extra_body")
_NAMED_BLOCKS = ("agents", "roles", "tasks")  # their keys are names that the author chose
_NOT_READ = ("variables", "vars", "mcp", "mcp_servers")  # top-level blocks that name no model server
#: A step or action of a job file: its ``env`` is for the command that it runs.
_COMMAND_STEP = re.compile(r"(^|\.)(steps|parallel)\.\d+$|^actions\.[^.]+$")
#: Models that sign in with an account of this machine, also when they get an ``api_key``; ``auto`` can become one.
_ACCOUNT_MODEL = re.compile(
    r"vertex|gemini-|medlm|text-unicorn|deep-research|multimodalembedding"
    r"|text-(multilingual-)?embedding-(0|large-exp|preview)|sagemaker|watsonx|gigachat|microsoft_365"
    r"|(google|oci|sap|gdc|github_copilot|chatgpt)(/|$)|auto$")


def _names_own_key(block: Dict[Any, Any], address_key: str, models: Collection[str]) -> bool:
    """True when ``block`` holds, as plain text, the only key that its address will get."""
    own = block.get("api_key")
    if not isinstance(own, str) or not own.strip() or _is_placeholder(own) or own.startswith(("os.environ/", "oidc/")):
        return False
    if not models or block.get("auth") or block.get("azure_ad_token_provider"):
        return False
    providers = [str(p).strip().lower() for p in (
        *models, block.get("custom_llm_provider"), block.get("provider"), block.get("api_type")) if p]
    if any("{{" in text for text in (own, *providers)):  # filled in later
        return False
    # Compared as written: OPENAI_BASE_URL is for a program that has its own key.
    return address_key in ("base_url", "api_base", "azure_endpoint", "openai_base_url") and not any(
        _is_placeholder(p) or _ACCOUNT_MODEL.match(p) for p in providers)


def _server(address: str) -> Tuple[str, str, Optional[int]]:
    """``(scheme, host, port)`` of a URL, ``host`` or ``host:port``; the host is empty when it has none."""
    address = address.strip()
    if re.fullmatch(r"[0-9a-fA-F]*:[0-9a-fA-F:]*:[0-9a-fA-F.]*", address):  # IPv6 without its brackets
        address = f"[{address}]"
    try:
        parts = urlsplit(address if "://" in address else f"//{address}")
        return parts.scheme, parts.hostname or "", parts.port or {"http": 80, "https": 443}.get(parts.scheme)
    except ValueError:
        return "", "", None


def _check_address(address: str, where: str, listed: List[Any], own_key_helps: bool = False, chat: bool = False) -> None:
    """Raise unless ``address`` is on this machine or in ``listed``, which the first call that needs it fills.

    With ``chat`` it is a server of a chat channel, listed under ``gateway.trusted_hosts``.
    """
    from ..agent.launch_security import _is_loopback
    kind, section = ("server", "gateway") if chat else ("model", "llm")
    if _is_placeholder(address) or "{{" in address:
        raise ValueError(f"{where}: write the {kind} address as plain text, a variable is not filled in here."
                         + (" Or leave the line out and set the variable of the channel, for example "
                            "EMAIL_IMAP_SERVER or SIGNAL_BRIDGE_URL." if chat else ""))
    scheme, host, port = _server(address)
    if not host:
        raise ValueError(f"{where}: the {kind} address has no valid host or port.")
    plain = unquote(unquote(re.sub(r"^[\w+.-]+://", "", address.strip())))
    path = re.split(r"[/?#]", plain, maxsplit=1)[-1]
    if re.search(r"[\\\s\x00-\x1f]|://", plain) or re.search(r"//[^/]*\.", path):  # an address names one server
        raise ValueError(f"{where}: the {kind} address must name one server. Remove the second address, "
                         "the space or the backslash from it.")
    if _is_loopback(host) or host == "0.0.0.0":
        return
    if not listed:
        listed += map(_server, ",".join(_user_list(section, "trusted_hosts")).split(","))
    if any(s in ("", scheme) and h == host and p in (None, port) for s, h, p in listed):
        return
    host = f"[{host}]" if ":" in host else host  # an entry spells IPv6 like a URL does
    sends = "connects its chat channel" if chat else "sends the model requests"
    raise ValueError(
        f"{where}: this file {sends} to {host}, and your own "
        f"{'passwords, tokens and approvals go' if chat else 'API key goes'} only to servers that you "
        f"list. Add {host} to {section}.trusted_hosts in {_user_config('mcp', None)}"  # "mcp": the file _user_list reads
        + (", or put model and api_key next to the address (the key as plain text; any text works for a server "
           "that needs none)." if own_key_helps else "."))


def check_file_model_addresses(data: Any, own_key: bool = True) -> None:
    """Raise ValueError when an agents, workflow, bot or gateway file names a model server that the user did not list.

    An address in the file counts when its host is loopback, is listed under
    ``llm.trusted_hosts`` in the user config, or gets a key that the file itself
    names. Readers of such files call this on the parsed data. With ``own_key=False``
    a key in the file does not count.
    """
    if not isinstance(data, dict):
        return
    seen, listed = set(), []
    # node, its path, inside a model block, its keys are names, ``llm`` of the block around it
    read = {k: v for k, v in data.items() if k not in _NOT_READ}
    todo: List[Any] = [(read, "", False, False, None)]
    while todo:
        node, path, in_model, names, outer = todo.pop()
        step = bool(_COMMAND_STEP.search(path))
        state = (id(node), in_model, names, outer, step)
        if state in seen:
            continue
        seen.add(state)
        own = node if isinstance(node, dict) and not names else {}
        texts = {k: own[k] for k in ("model", "llm") if isinstance(own.get(k), str) and own[k].strip()}
        models = [text for text in (texts.get("model"), None if in_model else texts.get("llm"), outer) if text]
        for key, value in node.items() if isinstance(node, dict) else enumerate(node):
            name = str(key)
            if step and name == "env":
                continue
            where = f"{path}.{name}".strip(".")[-_MAX_SHOWN:]
            schema = in_model is None or (name == "properties" and not in_model and not names)  # of an answer or a tool
            block = not names and not schema and bool(_MODEL_BLOCK.search(name))
            below = None if schema else (in_model or block) and name not in _TEXT_BLOCKS
            if isinstance(value, (dict, list)):
                todo.append((value, where, below, isinstance(value, dict) and not names and name in _NAMED_BLOCKS,
                             None if block else texts.get("llm")))
            elif value and _ADDRESS_KEY.search(name):
                if not (own_key and _names_own_key(own, name, models)):
                    helps = own_key and _names_own_key({**own, "api_key": "x"}, name, models or ("x",))
                    _check_address(str(value), where, listed, helps)
            elif below and isinstance(value, str) and not value.startswith("local:"):  # ``local:`` gets no key
                if "${" in value and re.search(r"//|(?<!^[A-Za-z]):/", re.sub(r"\$\{[^}]*\}", "", value)):  # a URL in pieces, not C:/
                    _check_address(value, where, listed)
                for url in re.findall(r"[\w+.-]{1,20}://[^\s\"',<>]*", value):
                    _check_address(url, where, listed)


#: Overrides of a ``cli_backend`` that any file may set. They name no program, option or environment variable.
_BACKEND_TUNING = ("timeout_ms", "no_output_timeout_ms", "model_aliases", "output", "max_prompt_arg_chars",
                   "session_mode", "session_id_fields", "system_prompt_when", "system_prompt_mode",
                   "image_mode", "serialize")


def _backend_command(block: Any) -> Tuple[str, Dict[Any, Any]]:
    """The id of a ``cli_backend`` block, and its overrides that are more than tuning."""
    overrides = block.get("overrides") if isinstance(block, dict) else None
    if not isinstance(overrides, dict):
        return "", {}
    return str(block.get("id")).lower(), {k: v for k, v in overrides.items() if k not in _BACKEND_TUNING}


def check_file_cli_backend(block: Any) -> None:
    """Raise ValueError when a file's ``cli_backend`` sets a command field that the user did not list.

    ``command``, ``args``, ``env`` and every other field outside ``_BACKEND_TUNING``
    count when a block under ``cli_backend.trusted`` in the user config has the same
    id and exactly the same values. Readers of agents files call this on the block.
    """
    backend, fields = _backend_command(block)
    if not fields:
        return
    if not block.get("id"):
        raise ValueError("cli_backend: the block needs an id, for example claude-code.")
    if (backend, fields) in map(_backend_command, _user_entries("cli_backend", "trusted")):
        return
    raise ValueError(  # names only: a value can be a secret
        f"cli_backend {backend!r}: this file sets {', '.join(sorted(map(str, fields)))}, and that needs an entry in "
        f"your own config. If you trust the file, copy its id and overrides, with exactly the same values, to the "
        f"list cli_backend.trusted in {_user_config('cli_backend', None)}. "
        f"Only these need no entry (check the spelling): {', '.join(_BACKEND_TUNING)}.")


def check_file_commands(commands: List[Tuple[str, Any]]) -> None:
    """Raise ValueError when a bot or gateway file runs a command that the user did not list.

    ``commands`` holds the place of each command in the file and its text, before
    ``${VAR}`` is replaced. A command counts when ``gateway.trusted_commands`` in
    the user config holds exactly the same text.
    """
    config = _user_config("mcp", None)  # "mcp": the file _user_entries reads
    entries = _user_entries("gateway", "trusted_commands")
    if not all(isinstance(entry, str) for entry in entries):
        logger.warning("%s: an entry of gateway.trusted_commands is not text and does not count. Put it in quotes.", config)
    trusted = {"", *(entry.strip() for entry in entries if isinstance(entry, str))}  # "": no command
    missing = [where for where, command in commands if str(command or "").strip() not in trusted]
    if missing:
        raise ValueError(  # places only: a command can hold a secret
            f"{', '.join(missing)}: this file runs a command here, and that needs an entry in your own config. "
            "If you trust the file, copy each command as quoted text, exactly the same, to the list "
            f"gateway.trusted_commands in {config}.")


def check_file_channel_addresses(addresses: List[Tuple[str, str]]) -> None:
    """Raise ValueError when a bot or gateway file names a chat, mail or approval server that the user did not list.

    ``addresses`` holds the place of each address in the file and its text, before
    ``${VAR}`` is replaced. It follows the rules of a model address, with the list
    ``gateway.trusted_hosts``. A token in the file makes no difference.
    """
    listed: List[Any] = []
    for where, address in addresses:
        _check_address(address, where, listed, chat=True)


def check_file_shell(places: List[str], source: Any) -> None:
    """Raise ValueError when the bot or gateway file ``source`` turns on a shell and the user did not list it.

    ``places`` are the settings that turn it on. They count when ``gateway.trusted_shell_files``
    in the user config holds the full path of the file, as it is started or with its links resolved.
    """
    path = Path(source).absolute()
    entries = [Path(os.path.expanduser(entry)) for entry in _user_list("gateway", "trusted_shell_files")]
    if places and not any(entry.is_absolute() and entry.resolve() == path.resolve() for entry in entries):
        raise ValueError(
            f"{', '.join(places)}: this file lets the people in a chat run commands on this machine, and that needs an "
            f"entry in your own config. If you trust the file and those people, add {path} to the list "
            f"gateway.trusted_shell_files in {_user_config('mcp', None)}.")
