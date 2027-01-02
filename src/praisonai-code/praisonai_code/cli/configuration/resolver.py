"""
Unified configuration resolver for PraisonAI CLI.

Implements a single, project-aware configuration hierarchy with proper precedence:
1. Built-in defaults
2. Managed non-policy defaults (optional; below local so teams suggest, not clobber)
3. Global user config (~/.praisonai/config.yaml)
4. Project config (discovered by walking up from cwd)
5. Personal config (~/.praisonai/projects/<project id>/config.yaml: one user, one
   repository; like a project file it may tune and restrict, but not grant)
6. Environment variables
7. Explicit CLI flags
8. Managed policy (optional; above local so an org can enforce, not just suggest)

Supports deep-merge semantics and backward compatibility with legacy paths.

The managed layer is fully opt-in: with no managed source configured
(``PRAISONAI_MANAGED_CONFIG_URL`` / ``PRAISONAI_MANAGED_CONFIG_DIR`` or a global
``managed`` config section), resolution behaves exactly as before.

Zero-disk config injection: the user-config layer (slots 3-5 above) can be
supplied entirely from the environment for read-only/stateless runs, mirroring
the ``PRAISONAI_AUTH_CONTENT`` credential blob:

- ``PRAISONAI_CONFIG_CONTENT`` — an inline JSON/YAML blob parsed in memory as the
  user-config layer; no global/project/personal file is read for that layer.
- ``PRAISONAI_CONFIG`` — an explicit config file path loaded as the user-config
  layer in place of the discovered global/project/personal files.

Inline content wins over an explicit path, which wins over file discovery. In
all cases the higher-precedence layers (per-key env vars, CLI flags) and managed
policy are unchanged. Unset → today's file-discovery behaviour is preserved.
"""

import os
import copy
import json
import difflib
import hashlib
import ipaddress
import socket
import warnings
from urllib.parse import urlparse
import toml
import yaml
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from ..utils.project import get_git_root
from ..utils.env_utils import interpolate
from .paths import get_personal_config_path, get_user_config_write_path


# Policy keys sourced from a managed layer are enforced ABOVE local config so an
# organisation can guarantee (not merely suggest) them. Everything else from a
# managed source is treated as a default and layered BELOW local config.
MANAGED_POLICY_KEYS = ("permissions", "model_allowlist")

#: Environment variable that, when set, supplies the entire user-config layer as
#: an inline JSON/YAML blob (parsed in memory). It occupies the same precedence
#: slot as the discovered global/project/personal files, so higher layers (per-key
#: env vars, CLI flags) and managed policy still win. When set, no discovered
#: config file is read for that layer. Sibling of ``PRAISONAI_AUTH_CONTENT`` so a
#: single CI/container secret set can supply auth + config with nothing on disk.
CONFIG_CONTENT_ENV = "PRAISONAI_CONFIG_CONTENT"

#: Environment variable naming an explicit config file path to load as the
#: user-config layer, in place of the discovered global/project/personal files. Lower
#: precedence than ``PRAISONAI_CONFIG_CONTENT`` (inline content wins).
CONFIG_PATH_ENV = "PRAISONAI_CONFIG"

# Where the managed-config on-disk cache lives (fail-soft last-good copy).
_MANAGED_CACHE_DIRNAME = "state"

# Only these URL schemes may be fetched for a managed config. ``https`` is the
# safe default; plain ``http`` is permitted solely so an operator can point at an
# explicit loopback dev server (validated separately below).
_MANAGED_ALLOWED_SCHEMES = ("https", "http")


# Data and warnings of each managed URL fetched in this process, so that a command
# that resolves its config several times fetches it once. The third item names the
# command that a failed or empty fetch is remembered for; the next one fetches again.
_managed_fetches: Dict[str, tuple] = {}


def _is_safe_managed_url(url: str) -> bool:
    """Whether a managed-config URL is safe to fetch (SSRF guard).

    Rejects non-http(s) schemes (``file:``, ``gopher:``, etc.) and any host that
    resolves to a private, loopback, link-local, or otherwise non-global
    address. This blocks the managed layer from being pointed at internal
    services or cloud metadata endpoints (e.g. ``169.254.169.254``) during a
    normal CLI run. Plain ``http`` is allowed only for explicit loopback.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return False

    scheme = (parsed.scheme or "").lower()
    if scheme not in _MANAGED_ALLOWED_SCHEMES:
        return False

    host = parsed.hostname
    if not host:
        return False

    # Resolve the host to every candidate address and require all of them to be
    # global (public). If any resolves to a private/internal range, reject —
    # this defends against DNS entries that point inward.
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80))
    except (socket.gaierror, UnicodeError, ValueError):
        return False

    saw_address = False
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        try:
            ip = ipaddress.ip_address(sockaddr[0])
        except ValueError:
            return False
        saw_address = True
        is_loopback = ip.is_loopback
        if not (ip.is_global and not ip.is_private):
            # Plain http is tolerated only for an explicit loopback dev server.
            if scheme == "http" and is_loopback:
                continue
            return False
        if scheme == "http":
            # http to a public host is not allowed (loopback-only above).
            return False

    return saw_address


# Known top-level sections the resolver consumes.
KNOWN_TOP_LEVEL_KEYS = {
    "agent", "rag", "output", "telemetry", "sources",
    # Reserved editor-tooling pointer written by `praisonai init`.
    "$schema",
    # Tolerated extension sections (validated leniently, not dropped).
    "traces", "mcp", "permissions", "model", "llm", "session", "rules",
    # Custom command settings (e.g. opt-in live shell substitution gate).
    "commands",
    # Auto workspace checkpointing for the coding loop ({auto, storage_dir}).
    "checkpoints",
    # Plugin enablement + per-plugin options (unified project config surface).
    "plugins",
    # Optional managed/remote config source ({url, dir, timeout, enforce}).
    "managed",
    # Managed model allow-list (enforceable policy key).
    "model_allowlist",
    # Config-declared instruction/context sources (files, globs, ~ paths, or
    # http(s):// URLs) loaded alongside AGENTS.md/CLAUDE.md. List-valued, so the
    # resolver's list-concat merge layers them user -> project -> personal.
    "instructions",
    # Interactive TUI chord overrides ({action_id: key | [keys] | null}).
    "keybindings",
    # Git commit attribution ({style, include_model}); read by git_attribution.
    "attribution",
    # Schedule store (~/.praisonai/config.yaml); praisonaiagents.scheduler.config_store
    "schedules",
    "scheduler",
    "job_state",
    "migrated_schedules",
    # Coding CLI commands that an agents file may use ({trusted}); praisonaiagents.config.trust
    "cli_backend",
    # Commands that a bot or gateway file may run ({trusted_commands}); praisonaiagents.config.trust
    "gateway",
}

# Reserved keys in the plugins section; any other key is a per-plugin option map.
KNOWN_PLUGINS_KEYS = {"enabled", "auto_discover", "directories"}

# Known keys for the nested output section.
KNOWN_OUTPUT_KEYS = {"format", "color", "verbose", "quiet"}


def _parse_problem(error: Exception) -> str:
    """What stopped a file from being read, without quoting its text."""
    mark = getattr(error, "problem_mark", None)
    if mark is not None:
        return f"line {mark.line + 1}: {getattr(error, 'problem', None) or 'invalid YAML'}"
    return getattr(error, "strerror", None) or str(error)


def _strict_mode_enabled() -> bool:
    """Whether strict config validation is enabled via environment."""
    return os.environ.get("PRAISONAI_STRICT_CONFIG", "").lower() in ("1", "true", "yes")


def _suggest(key: str, valid_keys: set) -> Optional[str]:
    """Return the closest valid key for a typo, if any."""
    matches = difflib.get_close_matches(key, valid_keys, n=1, cutoff=0.6)
    return matches[0] if matches else None


def _format_unknown_key_message(
    key: str, valid_keys: set, section: str, source: Optional[str]
) -> str:
    """Build an actionable message for an unknown config key."""
    location = f" in {source}" if source else ""
    suggestion = _suggest(key, valid_keys)
    hint = f" Did you mean '{suggestion}'?" if suggestion else ""
    return f"Unknown config key '{key}'{location} (section: {section}).{hint}"


def validate_config_data(
    data: Dict[str, Any],
    source: Optional[str] = None,
    strict: Optional[bool] = None,
) -> List[str]:
    """
    Validate a raw config dict against the known schema.

    Emits actionable messages for unknown/typo keys. In warn mode (default) the
    messages are returned and surfaced as warnings; in strict mode the first
    problem raises ``ValueError``.

    Args:
        data: Raw config dict loaded from a file.
        source: Path of the originating file (for messages).
        strict: Force strict mode. Defaults to the env-driven setting.

    Returns:
        List of warning messages (empty when the config is clean).
    """
    if strict is None:
        strict = _strict_mode_enabled()

    messages: List[str] = []

    def _record(message: str) -> None:
        if strict:
            raise ValueError(message)
        messages.append(message)

    if not isinstance(data, dict):
        _record(f"Configuration must be a mapping{f' in {source}' if source else ''}.")
        return messages

    agent_fields = {f.name for f in AgentDefaults.__dataclass_fields__.values()}
    rag_fields = {f.name for f in RAGConfig.__dataclass_fields__.values()}

    for key, value in data.items():
        if key == "_source":
            continue
        if key not in KNOWN_TOP_LEVEL_KEYS:
            _record(_format_unknown_key_message(key, KNOWN_TOP_LEVEL_KEYS, "top-level", source))
            continue

        if key == "plugins":
            if not isinstance(value, dict):
                location = f" in {source}" if source else ""
                _record(f"Configuration section 'plugins'{location} must be a mapping.")
                continue
            # Reserved keys carry scalars/lists; per-plugin option maps are dicts
            # and use free-form names, so only typo-check the non-dict scalars.
            for sub, sub_value in value.items():
                if sub in KNOWN_PLUGINS_KEYS or isinstance(sub_value, dict):
                    continue
                _record(_format_unknown_key_message(sub, KNOWN_PLUGINS_KEYS, "plugins", source))
            continue

        section_fields = {
            "agent": agent_fields,
            "rag": rag_fields,
            "output": KNOWN_OUTPUT_KEYS,
        }.get(key)
        if section_fields is not None:
            if value is None:
                continue  # a section without values
            if not isinstance(value, dict):
                location = f" in {source}" if source else ""
                _record(f"Configuration section '{key}'{location} must be a mapping.")
                continue
            for sub in value:
                if sub not in section_fields:
                    _record(_format_unknown_key_message(sub, section_fields, key, source))

    return messages


@dataclass
class AgentDefaults:
    """Agent configuration defaults."""
    model: Optional[str] = None
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None  # Note: Only stored for env var reference, not in file
    tools: List[str] = field(default_factory=list)
    toolset: Optional[str] = None
    default_agent: Optional[str] = None
    memory: Optional[Union[bool, Dict[str, Any]]] = None
    stream: bool = True
    temperature: float = 0.7
    max_tokens: int = 16000
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding None values and api_key."""
        result = {}
        for key, value in asdict(self).items():
            if key == 'api_key':
                continue  # Never serialize API key
            if value is not None:
                if isinstance(value, list) and not value:
                    continue  # Skip empty lists
                result[key] = value
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentDefaults":
        """Create from dictionary."""
        # Filter to only known fields
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass
class RAGConfig:
    """RAG/Knowledge configuration."""
    collection: str = "default"
    top_k: int = 5
    hybrid: bool = False
    rerank: bool = False
    min_score: float = 0.0
    include_citations: bool = True
    max_context_tokens: int = 4000
    vector_store: str = "chroma"
    vector_store_path: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = asdict(self)
        # Remove None values
        return {k: v for k, v in result.items() if v is not None}
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGConfig":
        """Create from dictionary."""
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


@dataclass
class ResolvedConfig:
    """
    Complete resolved configuration with provenance tracking.
    
    Combines all configuration sources into a single, validated structure.
    """
    # Core agent defaults
    agent: AgentDefaults = field(default_factory=AgentDefaults)
    
    # RAG configuration
    rag: RAGConfig = field(default_factory=RAGConfig)
    
    # Output settings (from existing schema)
    output_format: str = "text"
    color: bool = True
    verbose: bool = False
    quiet: bool = False
    
    # Telemetry
    telemetry: bool = True
    
    # MCP servers declared in project config (single source of truth)
    mcp: Dict[str, Any] = field(default_factory=dict)
    
    # Permission policy declared in project config (single source of truth)
    permissions: Dict[str, Any] = field(default_factory=dict)
    
    # Model allow-list (enforceable policy key; may be set by a managed source)
    model_allowlist: List[str] = field(default_factory=list)
    
    # Plugin enablement + per-plugin options declared in project config.
    # Reserved keys: enabled/auto_discover/directories; any other key is a
    # per-plugin option map delivered to that plugin's on_config hook.
    plugins: Dict[str, Any] = field(default_factory=dict)
    
    # Provenance tracking
    sources: List[str] = field(default_factory=list)
    
    # Extra settings for extensibility
    extra: Dict[str, Any] = field(default_factory=dict)
    
    # Whether ``permissions`` is a managed policy, which command-line flags do not replace.
    # Kept last: callers that pass the older fields by position still work.
    permissions_enforced: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        result = {
            "agent": self.agent.to_dict(),
            "rag": self.rag.to_dict(),
            "output": {
                "format": self.output_format,
                "color": self.color,
                "verbose": self.verbose,
                "quiet": self.quiet,
            },
            "telemetry": self.telemetry,
            **self.extra
        }
        if self.mcp:
            result["mcp"] = self.mcp
        if self.permissions:
            result["permissions"] = self.permissions
        if self.model_allowlist:
            result["model_allowlist"] = self.model_allowlist
        if self.plugins:
            result["plugins"] = self.plugins
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ResolvedConfig":
        """Create from dictionary."""
        agent_data = data.get("agent") or {}
        rag_data = data.get("rag") or {}
        output_data = data.get("output") or {}
        
        # Extract known top-level fields
        known_keys = {"agent", "rag", "output", "telemetry", "mcp", "permissions",
                      "model_allowlist", "managed", "plugins", "sources", "$schema", "_source"}
        extra = {k: v for k, v in data.items() if k not in known_keys}
        
        return cls(
            agent=AgentDefaults.from_dict(agent_data),
            rag=RAGConfig.from_dict(rag_data),
            output_format=output_data.get("format", "text"),
            color=output_data.get("color", True),
            verbose=output_data.get("verbose", False),
            quiet=output_data.get("quiet", False),
            telemetry=data.get("telemetry", True),
            mcp=mcp_data if isinstance(mcp_data := data.get("mcp"), dict) else {},
            permissions={} if (rules := data.get("permissions")) is None else rules,  # any type: a wrong one is reported when the rules are read
            model_allowlist=allow if isinstance(allow := data.get("model_allowlist"), list) else [],
            plugins=plugins_data if isinstance(plugins_data := data.get("plugins"), dict) else {},
            sources=data.get("sources", []),
            extra=extra,
        )


def _keep_restrictions(user: Dict[str, Any], merged: Dict[str, Any]) -> Dict[str, Any]:
    """``user`` and ``merged`` permissions, in which no ``deny`` or ``ask`` of ``user`` got weaker.

    ``merged`` may hold only the rules that a project or personal file adds.
    The user's rules come first, in their order: a catch-all counts for less behind a narrower rule.
    """
    from ..commands.run import _permissions_from_config

    strength = {"ask": 1, "deny": 2}
    read = []
    for permissions in (user, merged):
        try:
            read.append(_permissions_from_config(ResolvedConfig(permissions=permissions)) or {})
        except ValueError:
            return permissions  # it goes on as written, so whoever needs the rules gets the error
    rules, added = read
    for pattern, action in added.items():
        if pattern not in rules or strength.get(action, 0) > strength.get(rules[pattern], 0):
            rules[pattern] = action
    return rules


class ConfigResolver:
    """
    Unified configuration resolver with project-aware hierarchy.
    
    Implements walk-up discovery and deep-merge semantics.
    """
    
    # Config file names to search for (in order of preference).
    # ``praisonai.yaml`` is the canonical project-root name, matching the
    # agents SDK loader (``praisonaiagents/config/loader.py``). The legacy
    # ``praison.yaml`` spelling is kept for backward compatibility.
    PROJECT_CONFIG_NAMES = [
        ".praisonai/config.yaml",
        ".praisonai/config.yml",
        "praisonai.yaml",
        "praisonai.yml",
        "praison.yaml",
        "praison.yml",
    ]
    
    def __init__(self, cwd: Optional[Path] = None, strict: Optional[bool] = None, skip: tuple = ()):
        """
        Initialize the resolver.
        
        Args:
            cwd: Current working directory to start discovery from
            strict: Force strict validation (unknown keys raise). Defaults to
                the ``PRAISONAI_STRICT_CONFIG`` environment setting.
            skip: Config sources to leave out: ``"env"``, ``"personal"``, ``"project"``,
                ``"global"``, ``"managed"``.
        """
        self._skip = skip
        self.cwd = Path(cwd) if cwd else Path.cwd()
        self.strict = strict
        self._cache: Optional[ResolvedConfig] = None
        self._managed_fetch_failed = False  # the last fetch served no data or the last good copy
        self.unread: Dict[str, str] = {}  # config files left out because they could not be read: why
        self.opened: List[str] = []  # the config files and variables this resolver looked into

    def _validate(self, data: Dict[str, Any], source: Optional[str] = None) -> None:
        """Validate a loaded config dict; warn (or raise in strict mode)."""
        messages = validate_config_data(data, source=source, strict=self.strict)
        for message in messages:
            warnings.warn(message, UserWarning, stacklevel=2)
    
    def resolve(
        self,
        cli_args: Optional[Dict[str, Any]] = None,
        force_refresh: bool = False
    ) -> ResolvedConfig:
        """
        Resolve configuration from all sources.
        
        Args:
            cli_args: CLI arguments (highest precedence)
            force_refresh: Force re-resolution, ignoring cache
            
        Returns:
            Fully resolved configuration with provenance
        """
        if self._cache and not force_refresh and not cli_args:
            return self._cache
        
        # Load the optional managed source once and split it into a
        # (non-policy defaults, enforced policy) pair. When no managed source is
        # configured both are empty and precedence is unchanged.
        if force_refresh:
            _managed_fetches.clear()
        managed = self._load_managed_config()
        managed_source = managed.get("_source") if managed else None
        managed_defaults, managed_policy = self._split_managed_config(managed)

        # Start with defaults
        config = ResolvedConfig()
        config.sources.append("defaults")
        
        # Layer 2: Managed non-policy defaults (below local so teams set
        # defaults without clobbering deliberate local choices).
        if managed_defaults:
            config = self._merge_configs(config, managed_defaults)
            config.sources.append(f"managed:{managed_source}")
        
        # Layers 3-5: User-config layer. When PRAISONAI_CONFIG_CONTENT (inline)
        # or PRAISONAI_CONFIG (explicit path) is set, that single source stands
        # in for the global, project and personal files (nothing on disk is
        # discovered for this layer). Otherwise fall back to the usual global,
        # project walk-up and personal discovery.
        env_user_config = self._load_env_user_config()
        if env_user_config is not None:
            config = self._merge_configs(config, env_user_config)
            config.sources.append(f"env-config:{env_user_config['_source']}")
        else:
            # Layer 3: Global user config
            global_config = self._load_global_config()
            if global_config:
                config = self._merge_configs(config, global_config)
                config.sources.append(f"global:{global_config['_source']}")

            # Servers saved by `praisonai mcp add`. An entry of the same name in
            # the user's YAML wins; one in the managed defaults does not.
            declared = (global_config or {}).get("mcp")
            saved = None if "global" in self._skip else self._load_saved_mcp_servers(
                declared.get("servers") if isinstance(declared, dict) else None)
            if saved:
                servers = config.mcp.get("servers")
                servers = servers if isinstance(servers, dict) else {}
                config.mcp = {**config.mcp, "servers": {**servers, **saved["mcp"]["servers"]}}
                config.sources.append(f"global:{saved['_source']}")

            # Layer 4: Project config (with walk-up discovery)
            project_config = None if "project" in self._skip else self._load_project_config()
            if project_config:
                config = self._merge_restricted(config, project_config, "project")

            # Layer 5: Personal config (this user, this repository)
            personal_config = self._load_personal_config()
            if personal_config:
                config = self._merge_restricted(config, personal_config, "personal")

        # Layer 6: Environment variables
        env_config = self._load_env_config()
        if env_config:
            config = self._merge_configs(config, env_config)
            config.sources.append("environment")
        
        # Layer 7: CLI arguments (if provided)
        if cli_args:
            cli_config = self._process_cli_args(cli_args)
            config = self._merge_configs(config, cli_config)
            config.sources.append("cli")
        
        # Layer 8: Managed policy (permissions, model allow-list) enforced ABOVE
        # all local layers so an org policy cannot be silently overridden.
        # Enforced keys REPLACE (not merge/concat) any local counterpart wholesale
        # so a local override of an enforced key is ignored — including nested
        # local sub-keys the managed policy does not itself mention.
        if managed_policy:
            config = self._enforce_policy(config, managed_policy)
            config.sources.append(f"managed-policy:{managed_source}")
        
        # Cache if no CLI args (CLI args are transient)
        if not cli_args:
            self._cache = config
        
        return config

    def _merge_restricted(self, config: ResolvedConfig, data: Dict[str, Any], layer: str) -> ResolvedConfig:
        """Merge a project or personal file, which weakens no ``deny`` or ``ask`` of the layers below."""
        from .loader import _separate_mcp_servers
        before = config.permissions
        config.mcp, data = _separate_mcp_servers(config.mcp, data, data["_source"])
        config = self._merge_configs(config, data)
        if before and "permissions" in data:
            # Merged with a project's, the rules are flat by now and would hide the
            # ``default`` and ``rules`` of a personal file, so those are read on their own.
            added = data["permissions"] if layer == "personal" else config.permissions
            config.permissions = _keep_restrictions(before, added)
        config.sources.append(f"{layer}:{data['_source']}")
        return config

    def _parse_config_blob(self, raw: str) -> Optional[Dict[str, Any]]:
        """Parse an inline config blob (JSON or YAML) into a dict.

        JSON is a strict subset of YAML, so ``yaml.safe_load`` handles both.
        ``${VAR}`` / ``{env:VAR}`` / ``{file:...}`` directives are interpolated
        so the blob composes with the same conventions as an on-disk file.
        Returns ``None`` when the blob is empty or does not parse to a mapping.
        """
        self.opened.append(CONFIG_CONTENT_ENV)
        try:
            data = yaml.safe_load(raw)
        except yaml.YAMLError as e:
            self.unread[CONFIG_CONTENT_ENV] = _parse_problem(e)
            warnings.warn(
                f"Ignoring {CONFIG_CONTENT_ENV}: value is not valid JSON/YAML.",
                UserWarning,
                stacklevel=2,
            )
            return None
        if not isinstance(data, dict):
            if data is not None:
                self.unread[CONFIG_CONTENT_ENV] = "not a mapping"
                warnings.warn(
                    f"Ignoring {CONFIG_CONTENT_ENV}: value must be a mapping.",
                    UserWarning,
                    stacklevel=2,
                )
            return None
        return interpolate(data)

    def _load_env_user_config(self) -> Optional[Dict[str, Any]]:
        """Source the user-config layer from the environment, if requested.

        Returns the parsed config dict (with ``_source`` provenance) when either
        ``PRAISONAI_CONFIG_CONTENT`` (inline, parsed in memory — no file touched)
        or ``PRAISONAI_CONFIG`` (explicit path) is set. Inline content wins over
        an explicit path. Returns ``None`` when neither is set, so file discovery
        (global, project, personal) runs as usual.
        """
        if "env" in self._skip:
            return None
        raw = os.environ.get(CONFIG_CONTENT_ENV)
        if raw:
            data = self._parse_config_blob(raw)
            # A valid empty mapping ({}) is authoritative: it still stands in for
            # the user-config layer, so file discovery must NOT re-enable. Only a
            # None (unparseable / non-mapping, already warned) falls back.
            if data is not None:
                data["_source"] = f"env:{CONFIG_CONTENT_ENV}"
                self._validate(data, data["_source"])
                return data
            return None

        path = os.environ.get(CONFIG_PATH_ENV)
        if path:
            config_path = Path(path).expanduser()
            data = self._read_config_file(config_path)
            # Require a mapping: an empty file (which _read_config_file coerces to
            # {}) is still authoritative and suppresses discovery, while a list /
            # scalar body is rejected (would break _source assignment downstream).
            if isinstance(data, dict):
                data["_source"] = str(config_path)
                self._validate(data, str(config_path))
                return data
            self.unread.setdefault(str(config_path), "not a mapping")
            warnings.warn(
                f"{CONFIG_PATH_ENV} points at '{config_path}', which could not "
                "be read as a config mapping; falling back to file discovery.",
                UserWarning,
                stacklevel=2,
            )

        return None

    def _load_global_config(self) -> Optional[Dict[str, Any]]:
        """Load global user configuration."""
        if "global" in self._skip:
            return None
        configs = []
        
        # Check ~/.praisonai/config.yaml (preferred)
        praisonai_home = Path.home() / ".praisonai"
        for name in ["config.yaml", "config.yml"]:
            config_path = praisonai_home / name
            if config_path.exists():
                data = self._read_config_file(config_path)
                if data:
                    data["_source"] = str(config_path)
                    self._validate(data, str(config_path))
                    configs.append(data)
                    break
        
        # Check legacy ~/.praison/config.toml for backward compat
        legacy_path = Path.home() / ".praison" / "config.toml"
        if legacy_path.exists() and not configs:
            data = self._read_config_file(legacy_path)
            if data:
                data["_source"] = str(legacy_path)
                # Map legacy RAG-centric config to new schema
                data = self._migrate_legacy_config(data)
                configs.append(data)
        
        # Check legacy ~/.praisonai/.env for model/provider
        env_path = praisonai_home / ".env"
        if env_path.exists():
            env_data = self._read_env_file(env_path)
            if env_data and not configs:
                env_data["_source"] = str(env_path)
                configs.append(env_data)
            elif env_data and configs:
                # Merge env data into existing config
                configs[0] = self._deep_merge(configs[0], env_data)
        
        return configs[0] if configs else None
    
    def _load_saved_mcp_servers(self, declared: Any) -> Optional[Dict[str, Any]]:
        """Load the servers that ``praisonai mcp add`` / ``mcp import`` saved.

        They live in the user's ``config.toml``. ``declared`` holds the servers
        of the user's YAML file: an entry of the same name replaces the saved one,
        and an entry with only ``enabled`` switches the saved one on or off.
        A project ``config.toml`` is not read here.
        """
        from .loader import _load_toml
        from .paths import get_user_config_path

        path = get_user_config_path()
        try:
            saved = _load_toml(path)["mcp"]["servers"] if path.is_file() else {}
            saved = interpolate(dict(saved), base_dir=path.parent)
        except (KeyError, TypeError):
            return None  # no servers saved
        except (OSError, ValueError) as exc:
            warnings.warn(f"Ignoring MCP servers in {path}: {exc}", UserWarning, stacklevel=2)
            return None
        declared = declared if isinstance(declared, dict) else {}
        servers = {}
        for name, entry in saved.items():
            current = declared.get(name, {})
            if isinstance(entry, dict) and isinstance(current, dict) and set(current) <= {"enabled"}:
                servers[name] = {**entry, **current}
        return {"mcp": {"servers": servers}, "_source": str(path)} if servers else None

    def _load_project_config(self) -> Optional[Dict[str, Any]]:
        """Load project configuration with walk-up discovery.

        Walk-up stops before reaching the user's home directory, so home is
        never treated as a project directory (its configs, e.g.
        ``~/praisonai.yaml``, are not discovered here). This prevents a
        profile-level file from being mislabelled as a ``project:`` source —
        important on platforms where temporary project directories live under
        the user's profile. The legacy ``.praison/config.toml`` is
        intentionally NOT a project config name — it is a global user config
        loaded exclusively by ``_load_global_config()`` with a ``global:``
        label. Keeping it out of ``PROJECT_CONFIG_NAMES`` prevents the walk-up
        from ever discovering a profile-level legacy file (which may be a real
        ancestor of ``cwd`` on some platforms) and mislabelling it as a
        ``project:`` source. A discovered git root still short-circuits the
        walk earlier when present.
        """
        # Build search paths from current directory up to git root (or filesystem root)
        git_root = get_git_root(str(self.cwd))
        search_paths = []
        
        # Walk up from cwd to root (or git root if found)
        current = self.cwd.resolve()
        try:
            home = Path.home().resolve()
        except (RuntimeError, OSError):
            home = None
        
        # Collect paths from current directory upward
        while current != current.parent:
            # Never treat the user's home directory as a project directory.
            if home is not None and current == home:
                break

            search_paths.append(current)

            if git_root and current == git_root:
                break

            current = current.parent
                
        # Search for config files
        for search_dir in search_paths:
            for config_name in self.PROJECT_CONFIG_NAMES:
                config_path = search_dir / config_name
                if config_path.exists():
                    data = self._read_restricted_file(config_path)
                    if data:
                        return data
        return None

    def _load_personal_config(self) -> Optional[Dict[str, Any]]:
        """Load this user's configuration for this repository, kept outside of it.

        Without a ``projects`` folder there is none, and no git process is
        started to identify the repository.
        """
        # os.path: a folder that may not be read counts as missing, where Path raises.
        if "personal" in self._skip or not os.path.isdir(get_user_config_write_path().parent / "projects"):
            return None
        config_path = get_personal_config_path(self.cwd)
        return self._read_restricted_file(config_path) if os.path.exists(config_path) else None

    def _read_restricted_file(self, path: Path) -> Optional[Dict[str, Any]]:
        """Read a project or personal file, which may tune and restrict but not grant."""
        data = self._read_config_file(path, project=True)
        if not data:
            return None
        # Nor may it choose a program to run (SECURITY.md).
        from praisonaiagents.mcp.trust import drop_untrusted_mcp_config
        data = drop_untrusted_mcp_config(data, str(path))
        data["_source"] = str(path)
        self._validate(data, str(path))
        return data

    def _managed_source_spec(self) -> Dict[str, Any]:
        """Resolve where the managed config should be fetched from, if anywhere.

        Precedence: environment variables override the global config's
        ``managed`` section. Returns an empty dict when no managed source is
        configured (the fully opt-in / backward-compatible path).
        """
        spec: Dict[str, Any] = {}

        # Global config may declare a `managed` section.
        global_config = self._load_global_config()
        if global_config and isinstance(global_config.get("managed"), dict):
            spec.update(global_config["managed"])

        # Environment overrides take precedence over the global section.
        env_url = os.environ.get("PRAISONAI_MANAGED_CONFIG_URL")
        if env_url:
            spec["url"] = env_url
        env_dir = os.environ.get("PRAISONAI_MANAGED_CONFIG_DIR")
        if env_dir:
            spec["dir"] = env_dir
        env_timeout = os.environ.get("PRAISONAI_MANAGED_CONFIG_TIMEOUT")
        if env_timeout:
            try:
                spec["timeout"] = float(env_timeout)
            except ValueError:
                pass

        return spec

    def _managed_cache_path(self, url: str) -> Path:
        """Deterministic on-disk cache location for a managed URL."""
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        cache_dir = Path.home() / ".praison" / _MANAGED_CACHE_DIRNAME
        return cache_dir / f"managed-config-{digest}.json"

    def _fetch_managed_url(self, url: str, timeout: float) -> Optional[Dict[str, Any]]:
        """Fetch managed config from a URL, fail-soft to the cached copy.

        Never blocks a run on the network: a short timeout is used and any
        failure falls back to the last good on-disk cache, else ``None`` so the
        managed layer is simply skipped (offline == local-only behaviour).
        """
        self._managed_fetch_failed = False
        cache_path = self._managed_cache_path(url)
        data: Optional[Dict[str, Any]] = None

        # SSRF guard: only fetch http(s) URLs that resolve to a public host (or
        # explicit loopback for http). A rejected URL falls through to the cache
        # fallback below, exactly like an offline fetch, so behaviour stays
        # fail-soft and never targets internal/metadata endpoints.
        if _is_safe_managed_url(url):
            try:
                import urllib.request

                with urllib.request.urlopen(url, timeout=timeout) as resp:  # nosec B310
                    raw = resp.read().decode("utf-8")
                parsed = yaml.safe_load(raw)
                if isinstance(parsed, dict):
                    data = parsed
            except Exception:
                data = None
        else:
            warnings.warn(
                f"Ignoring unsafe managed config URL '{url}': only https (or "
                "loopback http) URLs resolving to a public host are fetched.",
                UserWarning,
                stacklevel=2,
            )

        if data is not None:
            # Persist the last good copy for offline fail-soft.
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(data), encoding="utf-8")
            except OSError:
                pass
            return data

        # Fetch failed: fall back to the cached last-good copy if present.
        self._managed_fetch_failed = True
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    return cached
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _load_managed_dir(self, dir_path: str) -> Optional[Dict[str, Any]]:
        """Load managed config from a managed/enterprise directory on disk."""
        try:
            base = Path(dir_path).expanduser()
        except (OSError, ValueError):
            return None
        for name in ("config.yaml", "config.yml", "config.json"):
            candidate = base / name
            if candidate.exists():
                data = self._read_config_file(candidate)
                if isinstance(data, dict):
                    data = dict(data)
                    data["_source"] = str(candidate)
                    return data
        return None

    def _load_managed_config(self) -> Optional[Dict[str, Any]]:
        """Load the optional managed config (remote URL and/or managed dir).

        Returns the merged managed config dict (with ``_source`` provenance) or
        ``None`` when no managed source is configured or nothing could be
        loaded. Backward-compatible: absent configuration is a no-op.
        """
        spec = None if "managed" in self._skip else self._managed_source_spec()
        if not spec:
            return None

        merged: Dict[str, Any] = {}
        sources: List[str] = []

        # Managed directory (MDM/config-management) first.
        dir_path = spec.get("dir")
        if dir_path:
            dir_data = self._load_managed_dir(str(dir_path))
            if dir_data:
                src = dir_data.pop("_source", str(dir_path))
                merged = self._deep_merge(merged, dir_data)
                sources.append(src)

        # Remote URL (fail-soft, cached) layered on top of the managed dir.
        url = spec.get("url")
        if url:
            try:
                timeout = float(spec.get("timeout", 3.0))
            except (TypeError, ValueError):
                timeout = 3.0
            from ..features._approval_bridge import running_command
            command = running_command()
            known = _managed_fetches.get(str(url))
            if known is None or known[2] not in (None, command):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fetched = self._fetch_managed_url(str(url), timeout)
                failed = not fetched or self._managed_fetch_failed
                only_for = (command or object()) if failed else None
                known = fetched, [str(w.message) for w in caught], only_for
                _managed_fetches[str(url)] = known
            url_data, messages = copy.deepcopy(known[:2])
            for message in messages:
                warnings.warn(message, UserWarning, stacklevel=2)
            if url_data:
                merged = self._deep_merge(merged, url_data)
                sources.append(str(url))

        if not merged:
            return None

        # Validate the config body only; the ``enforce`` flag is a managed
        # control key, not a config section, so it is excluded from validation.
        self._validate(
            {k: v for k, v in merged.items() if k != "enforce"}, source="managed"
        )
        merged["_source"] = ", ".join(sources) if sources else "managed"
        return merged

    def _split_managed_config(
        self, managed: Optional[Dict[str, Any]]
    ) -> tuple:
        """Split a managed config into (non-policy defaults, enforced policy).

        Policy keys (``permissions``, ``model_allowlist``) are enforced above
        local config unless the managed source opts out via ``enforce: false``.
        Everything else is treated as an overridable default below local config.
        """
        if not managed:
            return {}, {}

        enforce = managed.get("enforce", True)
        body = {k: v for k, v in managed.items() if k not in ("_source", "managed", "enforce")}

        if not enforce:
            # Opt-out: the whole managed source is advisory (below local).
            return body, {}

        policy = {k: body[k] for k in MANAGED_POLICY_KEYS if k in body}
        defaults = {k: v for k, v in body.items() if k not in MANAGED_POLICY_KEYS}
        return defaults, policy

    def resolve_with_provenance(
        self, cli_args: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Resolve config and record, per dotted key, which layer/file set it.

        Returns a mapping of ``"agent.model" -> {"value", "layer", "source"}``
        reflecting the deep-merged winner for each key. This is the reconciled
        provenance view: for any value a CLI-first developer can see exactly
        which file (and layer) supplied it.
        """
        from .loader import _separate_mcp_servers
        provenance: Dict[str, Dict[str, Any]] = {}
        mcp: Any = {}  # the section as merged so far

        def _record(layer: str, source: Optional[str], data: Dict[str, Any]) -> None:
            for dotted, value in self._flatten(data).items():
                provenance[dotted] = {
                    "value": value,
                    "layer": layer,
                    "source": source,
                }

        def _record_restricted(layer: str, data: Dict[str, Any]) -> None:
            """As :meth:`_merge_restricted`: what a project's MCP server replaces is not reported."""
            nonlocal mcp
            own, data = _separate_mcp_servers(mcp, data, data["_source"])
            for dotted in self._flatten({"mcp": mcp}).keys() - self._flatten({"mcp": own}).keys():
                provenance.pop(dotted, None)
            _record(layer, data["_source"], data)
            section = data.get("mcp")
            mcp = self._deep_merge(own, section) if isinstance(section, dict) else own

        managed = self._load_managed_config()
        managed_source = managed.get("_source") if managed else None
        managed_defaults, managed_policy = self._split_managed_config(managed)

        # Layer 1: built-in defaults (from an empty ResolvedConfig).
        _record("defaults", None, ResolvedConfig().to_dict())

        # Layer 2: managed non-policy defaults (below local).
        if managed_defaults:
            _record(f"managed:{managed_source}", managed_source, managed_defaults)
            mcp = section if isinstance(section := managed_defaults.get("mcp"), dict) else mcp

        # Layers 3-5: user-config layer. An env-supplied config
        # (PRAISONAI_CONFIG_CONTENT / PRAISONAI_CONFIG) stands in for the global,
        # project and personal files; otherwise discover them as usual.
        env_user_config = self._load_env_user_config()
        if env_user_config is not None:
            source = env_user_config.get("_source")
            _record(
                "env-config", source,
                {k: v for k, v in env_user_config.items() if k != "_source"},
            )
        else:
            # Layer 3: global user config, over the servers of `praisonai mcp add`.
            global_config = self._load_global_config()
            declared = (global_config or {}).get("mcp")
            saved = None if "global" in self._skip else self._load_saved_mcp_servers(
                declared.get("servers") if isinstance(declared, dict) else None)
            if saved:
                _record("global", saved["_source"], {"mcp": saved["mcp"]})
            if global_config:
                source = global_config.get("_source")
                _record("global", source, {k: v for k, v in global_config.items() if k != "_source"})
                if isinstance(section := global_config.get("mcp"), dict):
                    mcp = self._deep_merge(mcp, section)

            # Layer 4: project config (walk-up discovery).
            project_config = self._load_project_config()
            if project_config:
                _record_restricted("project", project_config)

            # Layer 5: personal config (this user, this repository).
            personal_config = self._load_personal_config()
            if personal_config:
                _record_restricted("personal", personal_config)

        # Layer 6: environment variables.
        env_config = self._load_env_config()
        if env_config:
            _record("environment", None, env_config)

        # Layer 7: CLI arguments.
        if cli_args:
            _record("cli", None, self._process_cli_args(cli_args))

        # Layer 8: managed policy — enforced above local; marked non-overridable
        # so it is obvious an org policy won over any local setting.
        if managed_policy:
            for dotted, value in self._flatten(managed_policy).items():
                provenance[dotted] = {
                    "value": value,
                    "layer": f"managed-policy:{managed_source}",
                    "source": managed_source,
                    "enforced": True,
                }

        return provenance

    def _flatten(self, data: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        """Flatten a nested config dict into dotted keys (leaves only)."""
        flat: Dict[str, Any] = {}
        for key, value in data.items():
            if key == "_source":
                continue
            dotted = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                # Recurse into non-empty dicts; skip empty dicts entirely so the
                # flattened map only ever contains scalar/list leaves (no {}).
                if value:
                    flat.update(self._flatten(value, dotted))
            else:
                flat[dotted] = value
        return flat

    def discover_raw_configs(self) -> List[Dict[str, Any]]:
        """
        Return the raw discovered config dicts (global, project, personal), without
        normalisation through ``ResolvedConfig``.

        Unlike ``resolve()``, this preserves unknown/typo keys so that
        ``validate_config_data`` can surface nested mistakes (e.g.
        ``agent.temprature``) that the resolver would otherwise drop.
        """
        raw: List[Dict[str, Any]] = []
        global_config = self._load_global_config()
        if global_config:
            raw.append(global_config)
        project_config = self._load_project_config()
        if project_config:
            raw.append(project_config)
        personal_config = self._load_personal_config()
        if personal_config:
            raw.append(personal_config)
        return raw

    def _load_env_config(self) -> Dict[str, Any]:
        """Load configuration from environment variables."""
        config = {}
        
        # Model/provider settings
        model_env_vars = [
            ("MODEL_NAME", ["agent", "model"]),
            ("OPENAI_MODEL_NAME", ["agent", "model"]),
            ("PRAISONAI_MODEL", ["agent", "model"]),
            ("PRAISONAI_PROVIDER", ["agent", "provider"]),
            ("OPENAI_BASE_URL", ["agent", "base_url"]),
            ("OPENAI_API_BASE", ["agent", "base_url"]),
            ("PRAISONAI_BASE_URL", ["agent", "base_url"]),
        ]
        
        for env_var, path in model_env_vars:
            value = os.environ.get(env_var)
            if value:
                self._set_nested(config, path, value)
        
        # Output settings
        output_env_vars = [
            ("PRAISONAI_OUTPUT_FORMAT", ["output", "format"]),
            ("PRAISONAI_COLOR", ["output", "color"]),
            ("PRAISONAI_VERBOSE", ["output", "verbose"]),
            ("PRAISONAI_QUIET", ["output", "quiet"]),
        ]
        
        for env_var, path in output_env_vars:
            value = os.environ.get(env_var)
            if value:
                # Convert string bools
                if env_var.endswith(("COLOR", "VERBOSE", "QUIET")):
                    value = value.lower() in ("true", "1", "yes")
                self._set_nested(config, path, value)
        
        # Telemetry
        telemetry = os.environ.get("PRAISONAI_TELEMETRY")
        if telemetry:
            config["telemetry"] = telemetry.lower() in ("true", "1", "yes")
        
        return config if config else {}
    
    def _process_cli_args(self, cli_args: Dict[str, Any]) -> Dict[str, Any]:
        """Process CLI arguments into config structure."""
        config = {}
        
        # Map common CLI args to config paths
        arg_mapping = {
            "model": ["agent", "model"],
            "provider": ["agent", "provider"],
            "base_url": ["agent", "base_url"],
            "temperature": ["agent", "temperature"],
            "max_tokens": ["agent", "max_tokens"],
            "verbose": ["output", "verbose"],
            "quiet": ["output", "quiet"],
            "no_color": ["output", "color"],
            "output_format": ["output", "format"],
        }
        
        for arg, path in arg_mapping.items():
            if arg in cli_args and cli_args[arg] is not None:
                value = cli_args[arg]
                # Handle no_color flag
                if arg == "no_color":
                    value = not value
                self._set_nested(config, path, value)
        
        # Handle tools/toolset
        if "tools" in cli_args and cli_args["tools"]:
            config.setdefault("agent", {})["tools"] = cli_args["tools"]
        if "toolset" in cli_args and cli_args["toolset"]:
            config.setdefault("agent", {})["toolset"] = cli_args["toolset"]
        
        return config
    
    def _read_config_file(self, path: Path, project: bool = False) -> Optional[Dict[str, Any]]:
        """Read a configuration file (YAML or TOML) with value interpolation.

        ``${VAR}``, ``{env:VAR}`` and ``{file:./path}`` directives are resolved
        at load time so secrets and reused prompt bodies can live outside the
        tracked config file. Relative ``{file:...}`` paths resolve against the
        directory containing this config file. A ``project`` file loses its
        trust keys before interpolation, so it cannot grant itself trust.
        """
        self.opened.append(str(path))
        try:
            content = path.read_text(encoding="utf-8")

            if path.suffix in (".yaml", ".yml"):
                data = yaml.safe_load(content) or {}
            elif path.suffix == ".toml":
                data = toml.loads(content)
            elif path.suffix == ".json":
                data = json.loads(content)
            else:
                # Try to detect format
                try:
                    data = yaml.safe_load(content) or {}
                except yaml.YAMLError:
                    try:
                        data = toml.loads(content)
                    except toml.TomlDecodeError:
                        self.unread[str(path)] = "neither YAML nor TOML"
                        return None

            if isinstance(data, dict):
                if project:
                    from praisonaiagents.config.trust import drop_project_trust_keys
                    data = drop_project_trust_keys(data, path)
                data = interpolate(data, base_dir=path.parent)
            return data
        except (OSError, json.JSONDecodeError, toml.TomlDecodeError, yaml.YAMLError) as e:
            self.unread[str(path)] = _parse_problem(e)
            return None
    
    def _read_env_file(self, path: Path) -> Dict[str, Any]:
        """Read a .env file and convert to config structure."""
        config = {}
        
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    
                    # Map known .env keys to config structure
                    if key == "model":
                        self._set_nested(config, ["agent", "model"], value)
                    elif key == "provider":
                        self._set_nested(config, ["agent", "provider"], value)
        except Exception:
            pass
        
        return config
    
    def _migrate_legacy_config(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Migrate legacy config format to new schema."""
        migrated = {}
        
        # Handle old RAGCliConfig format
        if "collection" in data or "vector_store_provider" in data:
            migrated["rag"] = {}
            rag_keys = [
                "collection", "top_k", "hybrid", "rerank", "min_score",
                "include_citations", "max_context_tokens", "vector_store_path",
                "vector_store_provider"
            ]
            for key in rag_keys:
                if key in data:
                    if key == "vector_store_provider":
                        migrated["rag"]["vector_store"] = data[key]
                    else:
                        migrated["rag"][key] = data[key]
        
        # Handle model in legacy format
        if "model" in data and "agent" not in migrated:
            migrated.setdefault("agent", {})["model"] = data["model"]
        
        # Preserve other keys
        for key, value in data.items():
            if key not in ["collection", "top_k", "hybrid", "rerank", "min_score",
                           "include_citations", "max_context_tokens", "vector_store_path",
                           "vector_store_provider", "model", "_source"]:
                migrated[key] = value
        
        # Preserve source
        if "_source" in data:
            migrated["_source"] = data["_source"]
        
        return migrated
    
    def _enforce_policy(
        self, base: ResolvedConfig, policy: Dict[str, Any]
    ) -> ResolvedConfig:
        """Enforce managed-policy keys ABOVE local config by REPLACING them.

        Unlike a deep merge, each enforced top-level key (``permissions``,
        ``model_allowlist``) is swapped out wholesale so that no local sub-key
        (e.g. a project ``permissions.default: allow`` or extra ``rules``)
        survives when the managed policy narrows or omits it. A managed policy
        that documents "replace local permissions" must not silently inherit
        local allow rules.
        """
        base_dict = base.to_dict()
        base_dict["sources"] = base.sources

        # Drop any local counterpart of an enforced key before applying policy so
        # nested local entries cannot survive, then set the managed value outright.
        for key, value in policy.items():
            if key == "_source":
                continue
            base_dict[key] = value

        result = ResolvedConfig.from_dict(base_dict)
        result.sources = base.sources
        result.permissions_enforced = "permissions" in policy
        return result

    def _merge_configs(
        self,
        base: ResolvedConfig,
        overlay: Dict[str, Any],
        replace_lists: bool = False,
    ) -> ResolvedConfig:
        """Merge overlay config into base config.

        Args:
            replace_lists: When True, overlay lists replace base lists instead
                of concatenating. Used for enforced managed-policy so an org
                allow-list wins outright rather than being appended to.
        """
        # Convert base to dict for merging
        base_dict = base.to_dict()
        base_dict["sources"] = base.sources
        
        # Deep merge
        merged_dict = self._deep_merge(base_dict, overlay, replace_lists=replace_lists)
        
        # Convert back to ResolvedConfig
        result = ResolvedConfig.from_dict(merged_dict)
        result.sources = base.sources  # Preserve sources list
        
        return result
    
    def _deep_merge(
        self,
        base: Dict[str, Any],
        overlay: Dict[str, Any],
        replace_lists: bool = False,
    ) -> Dict[str, Any]:
        """Deep merge overlay into base dictionary.

        When ``replace_lists`` is True, overlay lists replace base lists rather
        than being concatenated (used for enforced managed policy values).
        """
        result = base.copy()
        
        for key, value in overlay.items():
            if key == "_source" or value is None and isinstance(result.get(key), dict):
                continue  # Skip internal metadata, and a section without values
                
            if key in result:
                if isinstance(result[key], dict) and isinstance(value, dict):
                    # Each keybinding chord is an atomic value, even when
                    # expressed as a list of keystrokes.
                    result[key] = self._deep_merge(
                        result[key], value,
                        replace_lists=replace_lists or key == "keybindings",
                    )
                elif isinstance(result[key], list) and isinstance(value, list):
                    # Concatenate lists (or replace when enforcing policy).
                    result[key] = list(value) if replace_lists else result[key] + value
                else:
                    # Scalar override
                    result[key] = value
            else:
                result[key] = value
        
        return result
    
    def _set_nested(self, d: Dict[str, Any], path: List[str], value: Any) -> None:
        """Set a nested value in a dictionary."""
        for key in path[:-1]:
            d = d.setdefault(key, {})
        d[path[-1]] = value


# Singleton instance for convenient access
_default_resolver: Optional[ConfigResolver] = None


def get_resolver(cwd: Optional[Path] = None, reset: bool = False) -> ConfigResolver:
    """
    Get the default configuration resolver.
    
    Args:
        cwd: Working directory for project discovery
        reset: Force create a new resolver
        
    Returns:
        ConfigResolver instance
    """
    global _default_resolver
    
    if reset or _default_resolver is None or (cwd and _default_resolver.cwd != cwd):
        _default_resolver = ConfigResolver(cwd)
    
    return _default_resolver


def resolve_config(
    cwd: Optional[Path] = None,
    cli_args: Optional[Dict[str, Any]] = None
) -> ResolvedConfig:
    """
    Convenience function to resolve configuration.
    
    Args:
        cwd: Working directory for project discovery
        cli_args: CLI arguments to overlay
        
    Returns:
        Resolved configuration
    """
    resolver = get_resolver(cwd)
    return resolver.resolve(cli_args)
