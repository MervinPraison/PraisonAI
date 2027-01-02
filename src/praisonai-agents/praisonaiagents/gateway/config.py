"""
Gateway Configuration for PraisonAI Agents.

Provides configuration dataclasses for gateway and session settings.
"""

import math
from ..errors import PraisonAIError
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

if TYPE_CHECKING:  # pragma: no cover - typing only, no runtime import cost
    from .protocols import OperatorPrincipal, TurnExecutorProtocol


# ---------------------------------------------------------------------------
# Canonical config version + doctor-driven migration (Issue #3841)
# ---------------------------------------------------------------------------
#
# The gateway config carries a ``config_version`` stamp so the runtime, the
# operator, and ``gateway doctor --fix`` can all tell whether a config predates
# a breaking change. Migration is expressed as an ordered list of *declarative
# rules* (a detect predicate + a fix mutation as one unit) that ``doctor --fix``
# applies once to move an out-of-date config forward, then stamps the current
# version. This keeps migration a one-time repair rather than a permanent
# load-time heuristic, and gives the canonical config shape a single owner.
GATEWAY_CONFIG_VERSION = 1


class ConfigVersionError(ValueError, PraisonAIError):
    """Raised when a config carries a ``config_version`` this build can't handle.

    Two cases, both operator-actionable rather than silently corrupting data:
      * the stamp is a version *newer* than :data:`GATEWAY_CONFIG_VERSION` — an
        older binary must not downgrade / migrate a config written by a newer
        one (that would drop keys the newer schema added), so migration refuses;
      * the stamp is present but not a non-boolean integer — a malformed stamp
        (``true``, ``"1"``, ``1.0``) is a mistake, not "current", so it is
        rejected instead of being treated as version 1 via ``True == 1``.
    """


class ConfigValidationError(ValueError, PraisonAIError):
    """Raised when gateway config contains an unknown/misspelled key.

    Carries the dotted ``path`` to the offending section plus the offending
    ``keys`` and (when a near match exists) a ``suggestion`` so the error is
    actionable — e.g. ``channels.telegram.tokenn: unknown key (did you mean
    'token'?)`` — rather than the silent no-op a typo produces today (#5723).
    """

    def __init__(
        self,
        path: str,
        keys: List[str],
        suggestion: Optional[str] = None,
    ) -> None:
        self.path = path
        self.keys = list(keys)
        self.suggestion = suggestion
        # Keys may be non-string YAML scalars; render by string form so the
        # error message never raises while formatting itself.
        shown = ", ".join(sorted(str(k) for k in self.keys))
        msg = f"{path}: unknown key(s): {shown}"
        if suggestion:
            msg += f" (did you mean '{suggestion}'?)"
        super().__init__(msg)


def _closest_known_key(unknown: str, known: Set[str]) -> Optional[str]:
    """Return the closest known key to ``unknown`` for a "did you mean" hint.

    ``unknown`` may be any YAML scalar (e.g. a numeric/boolean mapping key), so
    only string keys are matched — difflib expects strings and a non-string key
    cannot be a typo of a reserved string key.
    """
    if not isinstance(unknown, str):
        return None
    import difflib

    matches = difflib.get_close_matches(unknown, sorted(known), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _check_unknown_keys(
    data: Mapping[str, Any],
    known: Set[str],
    path: str,
    strict: bool,
) -> None:
    """Reject (strict) or warn about keys in ``data`` not present in ``known``.

    When ``strict`` is False (the default, preserving today's fail-open
    behaviour) a prominent warning is logged for each unknown key so the
    misconfiguration surfaces before a future release makes it a hard failure.
    """
    # Keys may be any YAML scalar (numeric/boolean mapping keys), so compare as
    # strings and sort by string form to avoid a TypeError on mixed types —
    # preserving today's tolerance (those extras were silently dropped) rather
    # than crashing config loading.
    unknown = sorted(
        (k for k in data if k not in known), key=lambda k: str(k)
    )
    if not unknown:
        return
    suggestion = _closest_known_key(unknown[0], known)
    if strict:
        raise ConfigValidationError(path, unknown, suggestion)
    import logging

    hint = f" (did you mean '{suggestion}'?)" if suggestion else ""
    logging.getLogger(__name__).warning(
        "Ignoring unknown %s key(s) %s%s; valid keys are %s",
        path,
        unknown,
        hint,
        sorted(known),
    )


_GRANT_KEYS = {"scopes", "agents"}


def _parse_grant(scopes: Any, agents: Any, path: str) -> Any:
    """Normalise one operator grant to a scope list or ``{scopes, agents}``.

    Issue #6253: unknown grant keys always fail closed — a typo such as
    ``agnts`` would otherwise silently drop the agent confinement and leave
    the token able to reach every agent.
    """
    if isinstance(scopes, Mapping):
        _check_unknown_keys(scopes, _GRANT_KEYS, path, strict=True)
        scopes, agents = scopes.get("scopes", []), scopes.get("agents")
    scopes = list(scopes or [])
    if agents is None:
        return scopes
    if not isinstance(agents, (list, tuple)):
        # ``agents: support`` would otherwise iterate into ['s', 'u', ...].
        raise ValueError(f"{path}: 'agents' must be a list of agent ids")
    return {"scopes": scopes, "agents": [str(a) for a in agents]}


_TRUSTED_PROXY_AUTH_KEYS = frozenset({
    "identity_header",
    "scopes_by_user",
    "allow_unlisted",
    "default_scopes",
})


_MAX_IDENTITY_LENGTH = 256  # an e-mail address has at most 254


def _filter_valid_scopes(scopes: Any) -> List[str]:
    """Return validated ``OperatorScope`` names, warning on unknown entries."""
    from .protocols import OperatorScope

    valid_scopes = {s.value for s in OperatorScope.all()}
    resolved: List[str] = []
    unknown: List[str] = []
    for s in scopes or ():
        name = str(s)
        if name in valid_scopes:
            resolved.append(name)
        else:
            unknown.append(name)
    if unknown:
        import logging

        logging.getLogger(__name__).warning(
            "Ignoring unknown operator scope(s) %s; valid scopes are %s",
            unknown,
            sorted(valid_scopes),
        )
    return resolved


@dataclass
class TrustedProxyAuthConfig:
    """Configuration for ``trusted-proxy`` gateway operator authentication (Issue #8279).

    Authenticates operators from an identity header stamped by a declared
    fronting SSO/forward-auth proxy (``gateway.trusted_proxies``) and maps each
    identity to an operator scope ceiling (and optional agent confinement).

    Fail-closed by default: ``allow_unlisted`` defaults to ``False`` so any
    identity missing from ``scopes_by_user`` is rejected.
    """

    identity_header: str = "X-Operator-Id"
    scopes_by_user: Dict[str, Any] = field(default_factory=dict)
    allow_unlisted: bool = False
    default_scopes: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.identity_header, str) or not self.identity_header.strip():
            raise ValueError("trusted_proxy.identity_header must be a non-empty string")
        self.identity_header = self.identity_header.strip()
        if "\r" in self.identity_header or "\n" in self.identity_header:
            raise ValueError("trusted_proxy.identity_header must not contain CR/LF")
        if not isinstance(self.scopes_by_user, Mapping):
            raise ValueError("trusted_proxy.scopes_by_user must be a mapping")
        normalised: Dict[str, Any] = {}
        for user_id, grant in self.scopes_by_user.items():
            key = str(user_id).strip()
            if not key or len(key) > _MAX_IDENTITY_LENGTH:
                raise ValueError(
                    f"trusted_proxy.scopes_by_user keys must have 1 to {_MAX_IDENTITY_LENGTH} characters"
                )
            if isinstance(grant, str) or (
                isinstance(grant, Mapping) and isinstance(grant.get("scopes"), str)
            ):
                raise ValueError(
                    f"gateway.auth.trusted_proxy.scopes_by_user[{key!r}]: scopes must be a list"
                )
            normalised[key] = _parse_grant(
                grant, None, f"gateway.auth.trusted_proxy.scopes_by_user[{key!r}]"
            )
        self.scopes_by_user = normalised
        if not isinstance(self.allow_unlisted, bool):
            raise ValueError("trusted_proxy.allow_unlisted must be a boolean")
        if not isinstance(self.default_scopes, (list, tuple)) or any(
            not isinstance(s, str) or not s.strip() for s in self.default_scopes
        ):
            raise ValueError("trusted_proxy.default_scopes must be a list of scope names")
        self.default_scopes = [s.strip() for s in self.default_scopes]

    def authenticate(self, identity: Optional[str]) -> "Optional[OperatorPrincipal]":
        """Resolve ``identity`` to an authorized :class:`OperatorPrincipal` or ``None``."""
        from .protocols import OperatorPrincipal

        if identity is None or not isinstance(identity, str):
            return None
        if "\r" in identity or "\n" in identity:
            return None
        clean = identity.strip()
        if not clean or len(clean) > _MAX_IDENTITY_LENGTH:
            return None

        if clean in self.scopes_by_user:
            entry = self.scopes_by_user[clean]
            if isinstance(entry, dict):
                raw_scopes = entry.get("scopes") or []
                raw_agents = entry.get("agents")
                agents = tuple(str(a) for a in raw_agents) if raw_agents is not None else None
            else:
                raw_scopes = entry
                agents = None
            return OperatorPrincipal(
                identity=clean,
                scopes=tuple(_filter_valid_scopes(raw_scopes)),
                agents=agents,
            )

        if not self.allow_unlisted:
            return None

        return OperatorPrincipal(
            identity=clean,
            scopes=tuple(_filter_valid_scopes(self.default_scopes)),
            agents=None,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "identity_header": self.identity_header,
            "scopes_by_user": {
                k: (
                    {"scopes": list(v["scopes"]), "agents": list(v["agents"])}
                    if isinstance(v, dict)
                    else list(v)
                )
                for k, v in self.scopes_by_user.items()
            },
            "allow_unlisted": self.allow_unlisted,
            "default_scopes": list(self.default_scopes),
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "Optional[TrustedProxyAuthConfig]":
        if data is None:
            return None
        if not isinstance(data, Mapping):
            raise ValueError("gateway.auth.trusted_proxy must be a mapping")
        _check_unknown_keys(
            data, _TRUSTED_PROXY_AUTH_KEYS, "gateway.auth.trusted_proxy", strict=True
        )
        raw_scopes_by_user = data.get("scopes_by_user")
        raw_allow_unlisted = data.get("allow_unlisted", False)
        raw_default_scopes = data.get("default_scopes")
        return cls(
            identity_header=data.get("identity_header", "X-Operator-Id"),
            scopes_by_user={} if raw_scopes_by_user is None else raw_scopes_by_user,
            allow_unlisted=False if raw_allow_unlisted is None else raw_allow_unlisted,
            default_scopes=[] if raw_default_scopes is None else raw_default_scopes,
        )


def parse_trusted_proxy_auth(
    gw_data: Mapping[str, Any],
) -> Optional[TrustedProxyAuthConfig]:
    """Parse ``gateway.auth.trusted_proxy``."""
    auth_section = gw_data.get("auth")
    if not isinstance(auth_section, Mapping) or "trusted_proxy" not in auth_section:
        return None
    raw = auth_section.get("trusted_proxy")
    if isinstance(raw, TrustedProxyAuthConfig):
        return raw
    return TrustedProxyAuthConfig.from_dict(raw)


def _parse_auth_scopes(gw_data: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse the YAML ``gateway.auth.tokens`` / ``gateway.auth_scopes`` policy.

    Returns ``None`` when neither form is present so callers can leave an
    existing policy untouched.
    """
    auth_section = gw_data.get("auth")
    if isinstance(auth_section, Mapping) and isinstance(auth_section.get("tokens"), list):
        policy: Dict[str, Any] = {}
        for entry in auth_section["tokens"]:
            if isinstance(entry, Mapping) and entry.get("token"):
                # A typo such as ``agnts`` must fail closed here too.
                _check_unknown_keys(
                    entry, _GRANT_KEYS | {"token"}, "gateway.auth.tokens", strict=True
                )
                policy[str(entry["token"])] = _parse_grant(
                    entry.get("scopes", []), entry.get("agents"),
                    "gateway.auth.tokens",
                )
        return policy
    if isinstance(gw_data.get("auth_scopes"), Mapping):
        return {
            str(tok): _parse_grant(grant, None, "gateway.auth_scopes")
            for tok, grant in gw_data["auth_scopes"].items()
        }
    return None
parse_auth_scopes = _parse_auth_scopes  # public name for other PraisonAI packages (G-22); the private name stays


def _check_typo_keys(
    data: Mapping[str, Any],
    reserved: Set[str],
    path: str,
    strict: bool,
) -> None:
    """Flag keys that look like typos of ``reserved`` keys.

    Unlike :func:`_check_unknown_keys` this does *not* reject every extra key —
    it only fires on a close misspelling of a reserved key (e.g. ``tokenn`` for
    ``token``), so sections that legitimately accept pass-through keys (channel
    metadata) keep working while the #5723 footgun still surfaces.
    """
    import difflib

    for key in data:
        if key in reserved:
            continue
        # Only a string key can be a typo of a reserved string key; a
        # non-string key (numeric/boolean YAML scalar) passes through to
        # metadata untouched, as before.
        if not isinstance(key, str):
            continue
        match = difflib.get_close_matches(key, sorted(reserved), n=1, cutoff=0.8)
        if match:
            if strict:
                raise ConfigValidationError(path, [key], match[0])
            import logging

            logging.getLogger(__name__).warning(
                "Ignoring %s key %r which looks like a typo of %r; "
                "if intentional this is passed through as metadata",
                path,
                key,
                match[0],
            )


@dataclass
class LegacyConfigRule:
    """A single declarative config-migration rule.

    ``detect`` returns True when the (old) shape this rule fixes is present in
    the raw config mapping; ``fix`` returns the mutated mapping moving it toward
    the current version; ``reason`` is an operator-facing description rendered by
    ``gateway doctor --fix``. Rules are pure functions of the raw mapping so the
    same set can be reasoned about, tested, and applied identically everywhere.
    """

    detect: Callable[[Dict[str, Any]], bool]
    fix: Callable[[Dict[str, Any]], Dict[str, Any]]
    reason: str


def _csv_ids(channel: Any) -> List[str]:
    """Ids in a string ``allowed_users``; empty for any other shape."""
    value = channel.get("allowed_users") if isinstance(channel, dict) else None
    return [u.strip() for u in value.split(",") if u.strip()] if isinstance(value, str) else []


def _detect_allowed_users_csv(raw: Dict[str, Any]) -> bool:
    channels = raw.get("channels")
    if not isinstance(channels, dict):
        return False
    return any(_csv_ids(ch) for ch in channels.values())


def _fix_allowed_users_csv(raw: Dict[str, Any]) -> Dict[str, Any]:
    # A string that names nobody stays as written: ``""`` refuses unknown users,
    # while ``[]`` counts as not written.
    for ch in raw.get("channels", {}).values():
        if ids := _csv_ids(ch):
            ch["allowed_users"] = ids
    return raw


def _detect_missing_group_policy(raw: Dict[str, Any]) -> bool:
    channels = raw.get("channels")
    if not isinstance(channels, dict):
        return False
    return any(
        isinstance(ch, dict) and "group_policy" not in ch
        for ch in channels.values()
    )


def _fix_missing_group_policy(raw: Dict[str, Any]) -> Dict[str, Any]:
    for ch in raw.get("channels", {}).values():
        if isinstance(ch, dict) and "group_policy" not in ch:
            ch["group_policy"] = "mention_only"
    return raw


# Ordered set of migration rules. Each moves an older config shape toward the
# current canonical form; ``migrate_config_with_doctor`` applies them once and
# stamps ``config_version``. New breaking renames/retirements append a rule here
# and bump ``GATEWAY_CONFIG_VERSION`` — the canonical shape has one owner.
GATEWAY_CONFIG_RULES: "List[LegacyConfigRule]" = [
    LegacyConfigRule(
        detect=_detect_allowed_users_csv,
        fix=_fix_allowed_users_csv,
        reason="migrating allowed_users (string) -> list [rule: allowed_users_csv_to_list]",
    ),
    LegacyConfigRule(
        detect=_detect_missing_group_policy,
        fix=_fix_missing_group_policy,
        reason="setting group_policy secure default 'mention_only' [rule: group_policy_default]",
    ),
]


def _parse_config_version(raw: Mapping[str, Any]) -> Optional[int]:
    """Return the config's ``config_version`` as an int, or None if unstamped.

    Rejects a malformed stamp so ``config_version: true`` cannot masquerade as
    version 1 (``True == 1``) and a string/float stamp cannot slip through.
    """
    if "config_version" not in raw:
        return None
    value = raw["config_version"]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigVersionError(
            f"Invalid gateway config_version {value!r}: expected an integer "
            f"(current is {GATEWAY_CONFIG_VERSION}). Fix or remove the stamp."
        )
    return value


def is_config_current(raw: Mapping[str, Any]) -> bool:
    """Return whether ``raw`` already carries the current ``config_version``.

    A malformed stamp (non-integer / boolean) is not "current" — it raises
    :class:`ConfigVersionError` so operators fix it rather than having it
    silently coerced (``True == 1``).
    """
    return _parse_config_version(raw) == GATEWAY_CONFIG_VERSION


def migrate_config_with_doctor(
    raw: Dict[str, Any],
) -> "Tuple[Dict[str, Any], List[str]]":
    """Apply the declarative migration rules once and stamp ``config_version``.

    Returns ``(migrated, applied_reasons)``. The input is copied shallowly (and
    per-channel dicts copied) so the caller's mapping is not mutated in place.
    Only rules whose ``detect`` fires contribute a reason, so a config already
    at the current shape migrates cleanly with an empty reason list while still
    receiving the version stamp. This is the single migration executor behind
    ``gateway doctor --fix``.

    Raises :class:`ConfigVersionError` when the config was written by a *newer*
    build (its stamp exceeds :data:`GATEWAY_CONFIG_VERSION`) or the stamp is
    malformed — an older binary must never downgrade a newer config or drop
    keys it does not understand.
    """
    source_version = _parse_config_version(raw)
    if source_version is not None and source_version > GATEWAY_CONFIG_VERSION:
        raise ConfigVersionError(
            f"gateway config_version {source_version} is newer than this "
            f"build supports ({GATEWAY_CONFIG_VERSION}). Upgrade praisonai / "
            "praisonai-bot to a version that understands this config instead "
            "of migrating it with an older one."
        )

    migrated: Dict[str, Any] = dict(raw)
    channels = migrated.get("channels")
    if isinstance(channels, dict):
        migrated["channels"] = {
            name: (dict(ch) if isinstance(ch, dict) else ch)
            for name, ch in channels.items()
        }

    applied: List[str] = []
    for rule in GATEWAY_CONFIG_RULES:
        if rule.detect(migrated):
            migrated = rule.fix(migrated)
            applied.append(rule.reason)

    migrated["config_version"] = GATEWAY_CONFIG_VERSION
    return migrated, applied


# ---------------------------------------------------------------------------
# Hot-reload registry (Issue #3378)
# ---------------------------------------------------------------------------
#
# Closed set of dotted config paths that are safe to apply *in place* on a
# running gateway without restarting channels or agents. Anything not listed
# here keeps falling through to the existing restart plans, so restart stays
# the safe default for unknown/structural changes (fail-safe).
#
# This is a pure protocol/registry with no heavy imports; the authoritative
# classification lives in core so every runtime reloads identically, while the
# wrapper/bot gateway server only implements the in-place ``apply_hot_reload``.
HOT_APPLIABLE_KEYS: "frozenset[str]" = frozenset({
    "gateway.logging.level",
    "gateway.drain_timeout",
    "gateway.reload_drain_timeout",
})


def is_hot_appliable(path: str) -> bool:
    """Return whether a dotted config ``path`` can be applied without restart.

    A change is hot-appliable when the path itself is registered, or when it is
    a leaf *under* a registered key (e.g. ``gateway.logging.level.extra``).
    Callers should treat every other path as requiring a restart plan.
    """
    if path in HOT_APPLIABLE_KEYS:
        return True
    return any(path.startswith(key + ".") for key in HOT_APPLIABLE_KEYS)


# ---------------------------------------------------------------------------
# Reload scope classification (Issue #3440)
# ---------------------------------------------------------------------------
#
# The wrapper/bot gateway builds a concrete reload plan (which channels to
# bounce, whether to recreate agents, whether to full-restart). The *rules*
# for that plan — hot-appliable vs channel-scoped vs full — must stay
# canonical in core so every runtime reloads identically, rather than being
# duplicated ad-hoc per runtime. This is a pure string classification with no
# heavy imports; the wrapper consumes it and only implements the effects.
class ReloadScope:
    """Canonical classification of a changed config ``path``'s reload scope.

    Values are plain strings so wrapper/runtime code can compare without
    importing this class. ``FULL`` is the fail-safe default for unknown or
    structural changes.

    - ``HOT``: apply in place, no restart (see :func:`is_hot_appliable`).
    - ``CHANNEL``: a change under ``channels.<name>`` — restart only that one
      channel; other channels keep their connections and in-flight turns.
    - ``AGENTS``: an agent/provider/guardrails change — recreate agents only,
      without bouncing channels.
    - ``FULL``: unknown or structural change — full restart (fail-safe).
    """

    HOT = "hot"
    CHANNEL = "channel"
    AGENTS = "agents"
    FULL = "full"


def classify_reload(path: str) -> str:
    """Classify a changed dotted config ``path`` into a :class:`ReloadScope`.

    Canonical, side-effect-free classification shared by every runtime so a
    hot-reload plan is built identically regardless of who loads the config.
    Anything not explicitly recognised falls through to ``ReloadScope.FULL``,
    keeping full restart the fail-safe default for structural changes.
    """
    if is_hot_appliable(path):
        return ReloadScope.HOT

    parts = path.split(".")
    head = parts[0] if parts else ""

    # A change scoped to a single channel (``channels.<name>...``) only needs
    # that channel restarted. The bare ``channels`` section (no name) — and a
    # malformed empty name like ``channels.`` — is a structural change and
    # stays a full restart (fail-safe).
    if head == "channels" and len(parts) >= 2 and parts[1]:
        return ReloadScope.CHANNEL

    # Agent-affecting changes recreate agents without bouncing channels.
    if head in ("agents", "provider", "guardrails"):
        return ReloadScope.AGENTS

    return ReloadScope.FULL


@runtime_checkable
class SupportsHotReload(Protocol):
    """Protocol a gateway implements to apply hot-reloadable config in place.

    The gateway calls :meth:`apply_hot_reload` with the subset of changed paths
    classified as hot-appliable (see :data:`HOT_APPLIABLE_KEYS`) and the newly
    loaded config, mutating the relevant live subsystems without a restart.
    """

    def apply_hot_reload(
        self, paths: Set[str], new_config: Mapping[str, Any]
    ) -> None:
        ...


# ---------------------------------------------------------------------------
# Candidate reload validation + rollback contract (Issue #5144)
# ---------------------------------------------------------------------------
#
# ``classify_reload``/``ReloadScope`` decide *what* a config change touches; a
# structural (``FULL``) change makes the runtime tear the live channels down
# and bring the new config up. A config that passes the schema but fails at
# *runtime* (unreachable model, an adapter that throws on load, bad wiring) is
# not caught before that cutover, and there is no rollback — a single bad edit
# can take a healthy always-on gateway offline.
#
# This is the small, canonical contract that makes a reload an *atomic,
# validated cutover*: build/boot the candidate runtime in isolation and run the
# existing readiness/turn pre-flight *before* the live one is withdrawn; only
# swap when the candidate is proven healthy, otherwise keep the old config
# serving. Core owns only the *shape* (a report + a protocol, no heavy
# imports); the wrapper/bot gateway performs the concrete build+pre-flight.


@dataclass
class CandidateReport:
    """Outcome of validating a candidate config *before* cutover.

    Produced by :meth:`ReloadValidationProtocol.validate_candidate`: the
    gateway builds/boots the candidate runtime in isolation (or a pre-flight)
    and reports whether it is healthy enough to swap in. When ``ok`` is False
    the live config keeps serving and the failures feed
    :class:`~praisonaiagents.gateway.protocols.ReloadStatus.error` / ``health()``.

    Attributes:
        ok: Whether the candidate built and passed pre-flight — only then may
            the live runtime be drained and the candidate swapped in.
        failures: Human-readable reasons the candidate was rejected (empty when
            ``ok``); joined into the reload ``error`` an operator sees.
        candidate: Optional opaque handle to the already-built candidate runtime
            the wrapper activates on success. Left untyped so core carries no
            heavy runtime import; ``None`` when the runtime validates in place.
    """

    ok: bool
    failures: "List[str]" = field(default_factory=list)
    candidate: Optional[Any] = None


@runtime_checkable
class ReloadValidationProtocol(Protocol):
    """Protocol a gateway implements for atomic, validated config cutover.

    The invariant: **never drain the live runtime until**
    :meth:`validate_candidate` **returns a report with** ``ok=True``. Owning
    this contract in core keeps the "never cut over to an unvalidated
    candidate" guarantee canonical so every gateway build honours it, rather
    than being re-implemented per entry point (SIGHUP, ``gateway reload``,
    ``gateway restart``).
    """

    async def validate_candidate(
        self, new_config: Mapping[str, Any]
    ) -> CandidateReport:
        """Build/boot the candidate from ``new_config`` and pre-flight it.

        Must not stop or mutate the live runtime; on any failure return a
        report with ``ok=False`` and the reason(s) so the caller keeps the
        previous config serving.
        """
        ...


@dataclass
class SessionConfig:
    """Configuration for gateway sessions.
    
    Attributes:
        timeout: Session timeout in seconds (0 = no timeout)
        max_messages: Maximum messages to keep in history (0 = unlimited)
        persist: Whether to persist session state. Defaults to True so a
            gateway started from the out-of-box path remembers conversations
            across restarts/redeploys via the SQLite transcript store. Set
            ``persist: false`` in the config to opt into ephemeral, in-memory
            sessions.
        persist_path: Path for session persistence
        store: Persistence backend when ``persist`` is set — ``"sqlite"``
            (default: transcripts in a WAL SQLite DB with concurrent readers
            and indexed lookups) or ``"file"`` (legacy per-session JSON files)
        resume_window: How long (seconds) a session stays resumable after disconnect
        max_inbox: Maximum queued messages per session (0 = unlimited, default 256)
        metadata: Additional session metadata
        mirror_runtime_state: Enable runtime state mirroring for native transcript replay (Issue #1943)
    """
    
    timeout: int = 3600  # 1 hour default
    max_messages: int = 1000
    persist: bool = True  # durable by default; set persist=False for ephemeral
    persist_path: Optional[str] = None
    store: str = "sqlite"  # "sqlite" (concurrent, indexed) | "file" (legacy JSON)
    resume_window: int = 86400  # 24 hours default
    max_inbox: int = 256  # Default bounded queue size
    metadata: Dict[str, Any] = field(default_factory=dict)
    mirror_runtime_state: bool = False  # Opt-in to avoid storage bloat
    
    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.max_inbox < 0:
            raise ValueError(
                "max_inbox must be >= 0 (use 0 for unlimited queue size)"
            )
        if self.timeout < 0:
            raise ValueError("timeout must be >= 0")
        if self.max_messages < 0:
            raise ValueError("max_messages must be >= 0")
        if self.resume_window < 0:
            raise ValueError("resume_window must be >= 0")
        if self.store not in ("sqlite", "file"):
            raise ValueError(
                f"Invalid session store {self.store!r}; expected 'sqlite' or 'file'"
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timeout": self.timeout,
            "max_messages": self.max_messages,
            "persist": self.persist,
            "persist_path": self.persist_path,
            "store": self.store,
            "resume_window": self.resume_window,
            "max_inbox": self.max_inbox,
            "metadata": self.metadata,
            "mirror_runtime_state": self.mirror_runtime_state,
        }


_MASKED = "***"


class _InvalidGatewayValueError(ValueError, PraisonAIError):
    """Raised when a gateway setting has an invalid value."""


def _require_unmasked(value: Optional[str], field_name: str) -> Optional[str]:
    """Reject diagnostic placeholders in runtime settings."""
    if value == _MASKED:
        raise _InvalidGatewayValueError(
            f"{field_name} was redacted; supply its configured value"
        )
    return value


# ---------------------------------------------------------------------------
# Push notification configuration
# ---------------------------------------------------------------------------

@dataclass
class RedisConfig:
    """Redis connection configuration for push service scaling.
    
    Attributes:
        url: Full Redis URL (takes precedence over host/port)
        host: Redis host
        port: Redis port
        db: Redis database number
        password: Redis password
        prefix: Key prefix namespace
        max_connections: Connection pool size
    """
    
    url: Optional[str] = None
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: Optional[str] = None
    prefix: str = "praison:push:"
    max_connections: int = 20
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (hides sensitive data)."""
        return {
            "url": "***" if self.url else None,
            "host": self.host,
            "port": self.port,
            "db": self.db,
            "password": "***" if self.password else None,
            "prefix": self.prefix,
            "max_connections": self.max_connections,
        }


@dataclass
class PresenceConfig:
    """Configuration for presence tracking.
    
    Attributes:
        enabled: Toggle presence tracking
        heartbeat_interval: Expected heartbeat frequency from clients (seconds)
        offline_timeout: Mark offline after this many seconds without heartbeat
        broadcast_changes: Broadcast presence changes to subscribed channels
    """
    
    enabled: bool = True
    heartbeat_interval: int = 15
    offline_timeout: int = 45
    broadcast_changes: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "heartbeat_interval": self.heartbeat_interval,
            "offline_timeout": self.offline_timeout,
            "broadcast_changes": self.broadcast_changes,
        }


@dataclass
class DeliveryConfig:
    """Configuration for at-least-once delivery guarantees.
    
    Attributes:
        enabled: Toggle delivery guarantees
        ack_timeout: Seconds to wait for ACK before retrying
        max_retries: Maximum retry attempts
        retry_backoff: Exponential backoff multiplier
        message_ttl: How long to retain unacknowledged messages (seconds)
        store_backend: Message store backend — ``"sqlite"`` (default,
            zero-dependency durable store so the at-least-once guarantee
            survives a gateway restart/redeploy), ``"redis"`` (durable +
            multi-process horizontal fan-out) or ``"memory"`` (explicit,
            ephemeral opt-out for testing/single-process throwaway use).
    """
    
    enabled: bool = True
    ack_timeout: int = 30
    max_retries: int = 3
    retry_backoff: float = 2.0
    message_ttl: int = 86400
    store_backend: str = "sqlite"
    
    def __post_init__(self) -> None:
        """Validate configuration values."""
        if self.store_backend not in ("sqlite", "redis", "memory"):
            raise ValueError(
                f"Invalid delivery store_backend {self.store_backend!r}; "
                "expected 'sqlite', 'redis' or 'memory'"
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "ack_timeout": self.ack_timeout,
            "max_retries": self.max_retries,
            "retry_backoff": self.retry_backoff,
            "message_ttl": self.message_ttl,
            "store_backend": self.store_backend,
        }


@dataclass
class PollingConfig:
    """Configuration for HTTP long-polling fallback.
    
    Attributes:
        enabled: Toggle polling fallback
        long_poll_timeout: Long-poll hang duration (seconds)
        max_batch_size: Max messages per poll response
        max_queue_size: Per-client in-memory queue bound. When >0 the queue
            overflows once full, routing further events to the durable store
            (at-least-once). 0 keeps the queue unbounded (no overflow).
    """
    
    enabled: bool = True
    long_poll_timeout: int = 30
    max_batch_size: int = 100
    max_queue_size: int = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "long_poll_timeout": self.long_poll_timeout,
            "max_batch_size": self.max_batch_size,
            "max_queue_size": self.max_queue_size,
        }


@dataclass
class PushConfig:
    """Top-level configuration for the push notification service.
    
    All push capabilities are opt-in. When enabled=False (default),
    zero overhead is added to the gateway.
    
    Attributes:
        enabled: Feature toggle (push is opt-in)
        redis: Redis config for cross-server scaling (None = local-only)
        presence: Presence tracking settings
        delivery: Delivery guarantee settings
        polling: Polling fallback settings
    """
    
    enabled: bool = False
    redis: Optional[RedisConfig] = None
    presence: PresenceConfig = field(default_factory=PresenceConfig)
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    polling: PollingConfig = field(default_factory=PollingConfig)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "redis": self.redis.to_dict() if self.redis else None,
            "presence": self.presence.to_dict(),
            "delivery": self.delivery.to_dict(),
            "polling": self.polling.to_dict(),
        }


@dataclass
class LivenessConfig:
    """Configuration for application-level connection liveness (Issue #2798).

    Drives the transport-agnostic ping/pong heartbeat contract: the gateway
    emits a ``PING`` every ``interval_ms`` and reaps any connection whose
    last activity is older than ``interval_ms × missed_beats_before_reap``
    (closing it with ``GatewayCloseCode.LIVENESS_TIMEOUT``), while the
    reference client sends heartbeats on the same cadence and force-reconnects
    after a silence watchdog fires.

    This maps directly onto the pure core :class:`~praisonaiagents.gateway.
    protocols.LivenessPolicy`; :meth:`to_policy` builds one.

    Attributes:
        enabled: Toggle liveness heartbeat/reaping. When False (default),
            behaviour is unchanged — ``last_activity`` is stamped but never
            acted upon, so upgrading is fully backward-compatible.
        interval_ms: Heartbeat interval in milliseconds (advertised to clients
            as ``heartbeat_ms``).
        missed_beats_before_reap: How many consecutive missed heartbeat
            intervals of silence before a connection is reaped (>= 1).
    """

    enabled: bool = False
    interval_ms: int = 30_000
    missed_beats_before_reap: int = 2

    def __post_init__(self) -> None:
        if self.interval_ms < 0:
            raise ValueError(
                "interval_ms must be >= 0 (use enabled=False to disable liveness)"
            )
        if self.missed_beats_before_reap < 1:
            raise ValueError("missed_beats_before_reap must be >= 1")
        if self.enabled and self.interval_ms == 0:
            raise ValueError(
                "interval_ms must be > 0 when enabled=True "
                "(use enabled=False to disable liveness)"
            )

    def to_policy(self):
        """Build the pure core ``LivenessPolicy`` this config describes.

        When ``enabled`` is False the policy is constructed with
        ``interval_ms=0`` so its ``evaluate`` always returns ``KEEP`` —
        reaping is a no-op, preserving today's behaviour.
        """
        from .protocols import LivenessPolicy

        return LivenessPolicy(
            interval_ms=self.interval_ms if self.enabled else 0,
            missed_beats_before_reap=self.missed_beats_before_reap,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "enabled": self.enabled,
            "interval_ms": self.interval_ms,
            "missed_beats_before_reap": self.missed_beats_before_reap,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "LivenessConfig":
        """Create from a parsed ``gateway.liveness`` mapping (tolerant of None)."""
        if not isinstance(data, dict):
            return cls()
        return cls(
            enabled=bool(data.get("enabled", False)),
            interval_ms=int(data.get("interval_ms", 30_000)),
            missed_beats_before_reap=int(data.get("missed_beats_before_reap", 2)),
        )


@dataclass
class TurnLockConfig:
    """Configuration for cluster-wide per-turn serialisation (Issue #3643).

    Selects the backend for the gateway's per-turn lock — the guarantee that
    only one turn runs against a given resolved session at a time. The default
    ``"local"`` backend reproduces today's in-process ``asyncio.Lock`` /
    ``LockMap`` behaviour exactly (zero cost, no new dependency), so
    single-replica deployments are byte-for-byte unchanged. Selecting
    ``"redis"`` extends serialisation across every replica so a
    horizontally-scaled gateway (``replicas > 1``) no longer runs concurrent
    turns on one session — the concrete distributed lock lives in the
    wrapper/bot package and reuses the existing ``RedisConfig`` connection and
    the scheduler's proven owner+TTL lease pattern.

    This maps onto the pure core
    :class:`~praisonaiagents.gateway.protocols.TurnLockProtocol`.

    Attributes:
        backend: ``"local"`` (default, in-process ``asyncio.Lock``) or
            ``"redis"`` (distributed lease, cluster-wide serialisation).
        ttl: Lease time-to-live in seconds for a distributed backend. Bounds
            how long a crashed holder's lease survives before it is reclaimable,
            so a dead replica cannot wedge a healthy session (fail-open /
            self-healing, as the scheduler already does). Inert for ``"local"``.
        url: Optional Redis URL for the ``"redis"`` backend. When omitted the
            distributed lock reuses the gateway's configured ``RedisConfig``.
        degrade_mode: ``"fail_open"`` (default) falls back to the per-process
            lock on a Redis outage; ``"fail_closed"`` refuses the turn after
            waiting up to ``fail_closed_wait`` seconds (matching the
            fail-closed admission store).
        fail_closed_wait: Bounded wait before a fail-closed refusal, in seconds.
    """

    backend: str = "local"
    ttl: float = 60.0
    url: Optional[str] = None
    degrade_mode: str = "fail_open"
    fail_closed_wait: float = 5.0

    def __post_init__(self) -> None:
        if self.backend not in ("local", "redis"):
            raise ValueError(
                f"Invalid turn_lock backend {self.backend!r}; "
                "expected 'local' or 'redis'"
            )
        if not self.ttl > 0:
            raise ValueError("turn_lock ttl must be > 0")
        if self.degrade_mode not in ("fail_open", "fail_closed"):
            raise ValueError(
                f"Invalid turn_lock degrade_mode {self.degrade_mode!r}; "
                "expected 'fail_open' or 'fail_closed'"
            )
        if not math.isfinite(self.fail_closed_wait) or self.fail_closed_wait < 0:
            raise ValueError("turn_lock fail_closed_wait must be finite and >= 0")

    @property
    def enabled(self) -> bool:
        """Whether a distributed (cross-replica) turn lock is selected."""
        return self.backend != "local"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (hides sensitive URL)."""
        return {
            "backend": self.backend,
            "ttl": self.ttl,
            "url": _MASKED if self.url else None,
            "degrade_mode": self.degrade_mode,
            "fail_closed_wait": self.fail_closed_wait,
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "TurnLockConfig":
        """Create from a parsed ``gateway.turn_lock`` mapping (tolerant of None)."""
        if not isinstance(data, dict):
            return cls()
        return cls(
            backend=str(data.get("backend") or "local"),
            ttl=float(data.get("ttl") or 60.0),
            url=_require_unmasked(data.get("url"), "turn_lock.url"),
            degrade_mode=str(data.get("degrade_mode") or "fail_open"),
            fail_closed_wait=float(5.0 if data.get("fail_closed_wait") is None else data["fail_closed_wait"]),
        )


@dataclass
class ApiConfig:
    """Configuration for additive protocol surfaces on the gateway app.

    All surfaces are opt-in. When both are False (default), no extra routes
    are mounted and the gateway behaves exactly as before.

    Attributes:
        openai: Serve OpenAI-compatible endpoints
            (``/v1/chat/completions``, ``/v1/responses``, ``/v1/models``)
            backed by the gateway's live agents and sessions.
        mcp: Serve an MCP JSON-RPC endpoint (``/mcp``) exposing the gateway's
            registered agents as callable tools.
        stream: Emit true token-level deltas on the OpenAI-compatible
            ``/v1/chat/completions`` SSE surface (``stream:true``) by wiring the
            agent's existing ``stream_emitter`` through the gateway hot path.
            Off by default: streaming responses stay byte-for-byte the buffered
            single-chunk path, so enabling it never regresses non-streaming
            latency or correctness.
    """

    openai: bool = False
    mcp: bool = False
    stream: bool = False

    @property
    def enabled(self) -> bool:
        """Whether any additional protocol surface is enabled."""
        return bool(self.openai or self.mcp)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {"openai": self.openai, "mcp": self.mcp, "stream": self.stream}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ApiConfig":
        """Create from a parsed ``gateway.api`` mapping (tolerant of None)."""
        if not isinstance(data, dict):
            return cls()
        return cls(
            openai=bool(data.get("openai", False)),
            mcp=bool(data.get("mcp", False)),
            stream=bool(data.get("stream", False)),
        )


@dataclass
class EmergencyStopConfig:
    """Configuration for the global operator emergency-stop brake (Issue #4220).

    Selects the backend for the durable, fail-safe operator brake consulted at
    every new-work admission seam (WebSocket inbound, HTTP/MCP inbound, kanban
    dispatch, scheduler due-loop). The default ``"off"`` backend engages a
    no-op brake so ``is_engaged()`` is always ``False`` — behaviour is
    byte-for-byte today's, no new dependency, no hot-path change. Selecting
    ``"file"`` persists the engaged state to a sentinel at ``path`` so it
    survives a crash/restart and is shared across lanes; an unreadable/corrupt
    sentinel counts as *engaged* (fail-safe).

    This maps onto the pure core
    :class:`~praisonaiagents.gateway.protocols.EmergencyStopProtocol`;
    :meth:`to_estop` builds the concrete brake.

    Attributes:
        backend: ``"off"`` (default, no-op) or ``"file"`` (durable sentinel).
        path: Sentinel location for the ``"file"`` backend (required for it).
    """

    backend: str = "off"
    path: Optional[str] = None

    def __post_init__(self) -> None:
        if self.backend not in ("off", "file"):
            raise ValueError(
                f"Invalid control backend {self.backend!r}; expected 'off' or 'file'"
            )
        if self.backend == "file" and not self.path:
            raise ValueError("control backend 'file' requires a 'path'")

    @property
    def enabled(self) -> bool:
        """Whether a real (non-``off``) brake backend is selected."""
        return self.backend != "off"

    def to_estop(self):
        """Build the pure core emergency-stop brake this config describes.

        ``"off"`` returns a :class:`NullEmergencyStop` (never engaged);
        ``"file"`` returns a durable, fail-safe :class:`FileEmergencyStop`.
        """
        from .protocols import FileEmergencyStop, NullEmergencyStop

        if self.backend == "file" and self.path:
            return FileEmergencyStop(self.path)
        return NullEmergencyStop()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {"backend": self.backend, "path": self.path}

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "EmergencyStopConfig":
        """Create from a parsed ``gateway.control`` mapping (tolerant of None)."""
        if not isinstance(data, dict):
            return cls()
        return cls(
            backend=str(data.get("backend") or "off"),
            path=data.get("path"),
        )


@dataclass
class AttachmentConfig:
    """Attachment/media ceilings for the gateway wire protocol (Issue #5207).

    The gateway is the control plane custom ``/ws`` clients build on, but the
    ``message`` frame had no attachment contract and no per-attachment size/type
    policy — only the whole-frame ``max_payload``. These ceilings are advertised
    to clients in the ``hello`` handshake (folded into ``HelloResult.policy``) so
    a well-behaved client self-limits — inlining small files, chunking larger
    ones at ``chunk_bytes`` — instead of discovering the limit by being
    disconnected. All fields are advisory limits; enforcement lives wherever the
    gateway materialises attachments (a wrapper/bot concern).

    Backward-compatible: attachments are opt-in per turn, and a client that
    never sends one is unaffected by these values.

    Attributes:
        max_attachment_bytes: Largest single attachment (inline or stored) the
            gateway accepts, in bytes. Default 10 MiB.
        max_attachments: Maximum number of attachments on one ``message`` turn.
        chunk_bytes: Advertised chunk size a client should use when streaming a
            large file into the attachment store (reserve → put chunk → close).
        allowed_types: Optional allow-list of MIME types / prefixes (e.g.
            ``image/`` or ``application/pdf``). Empty (default) means no type
            restriction is advertised.
    """

    max_attachment_bytes: int = 10 * 1024 * 1024  # 10 MiB
    max_attachments: int = 10
    chunk_bytes: int = 256 * 1024  # 256 KiB
    allowed_types: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_attachment_bytes < 0:
            raise ValueError(
                "max_attachment_bytes must be >= 0 (use 0 to disable attachments)"
            )
        if self.max_attachments < 0:
            raise ValueError("max_attachments must be >= 0")
        if self.chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be > 0")

    @property
    def enabled(self) -> bool:
        """Whether the gateway advertises any attachment capacity."""
        return self.max_attachment_bytes > 0 and self.max_attachments > 0

    def to_policy(self) -> Dict[str, Any]:
        """Build the policy fragment advertised in ``HelloResult.policy``.

        Only advertises the attachment ceilings when enabled, so a gateway with
        attachments disabled advertises exactly today's policy shape. The type
        allow-list is included only when configured.
        """
        if not self.enabled:
            return {}
        policy: Dict[str, Any] = {
            "max_attachment_bytes": self.max_attachment_bytes,
            "max_attachments": self.max_attachments,
            "chunk_bytes": self.chunk_bytes,
        }
        if self.allowed_types:
            policy["allowed_attachment_types"] = list(self.allowed_types)
        return policy

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "max_attachment_bytes": self.max_attachment_bytes,
            "max_attachments": self.max_attachments,
            "chunk_bytes": self.chunk_bytes,
            "allowed_types": list(self.allowed_types),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "AttachmentConfig":
        """Create from a parsed ``gateway.attachments`` mapping (tolerant of None)."""
        if not isinstance(data, dict):
            return cls()
        allowed = data.get("allowed_types")
        return cls(
            max_attachment_bytes=int(
                data.get("max_attachment_bytes", 10 * 1024 * 1024)
            ),
            max_attachments=int(data.get("max_attachments", 10)),
            chunk_bytes=int(data.get("chunk_bytes", 256 * 1024)),
            allowed_types=[str(t) for t in allowed] if isinstance(allowed, (list, tuple)) else [],
        )


def _parse_drain_timeout(value: Any) -> Optional[float]:
    """Coerce a ``gateway.drain_timeout`` YAML value to a float (or None).

    Tolerant of env-substituted strings (e.g. ``"20"``); an unparseable /
    negative value falls back to None (no drain) rather than raising, matching
    the wrapper's fail-open handling of a malformed drain window (#5362).
    """
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def _parse_watchdog_enabled(value: Any) -> bool:
    """Whether a ``gateway.watchdog`` YAML value enables the loop watchdog.

    Accepts both a bare truthy scalar and the documented block form
    (``watchdog: { enabled: true, ... }``), mirroring the wrapper's watchdog
    wiring so the public config reflects the same on/off decision (#5362).
    """
    if isinstance(value, dict):
        flag = value.get("enabled", False)
    else:
        flag = value
    if isinstance(flag, str):
        return flag.strip().lower() in ("1", "true", "yes", "on")
    return bool(flag)


def _parse_watchdog_timeout(value: Any) -> Optional[float]:
    """Derive the loop-stall budget (seconds) from a ``gateway.watchdog`` block.

    Reads ``liveness_interval * liveness_strikes`` from the block form when
    present so the public config exposes the effective wedge budget the CLI
    ``--watchdog-timeout`` flag sets; returns None when unset/unparseable.
    """
    if not isinstance(value, dict):
        return None
    try:
        interval = float(value.get("liveness_interval", 5.0))
        strikes = int(value.get("liveness_strikes", 3)) or 3
    except (TypeError, ValueError):
        return None
    budget = interval * strikes
    return budget if budget > 0 else None


def _parse_watchdog_timeout_scalar(value: Any) -> Optional[float]:
    """Coerce an explicit ``gateway.watchdog_timeout`` scalar to a float.

    Mirrors the ``watchdog_timeout > 0`` invariant (see ``GatewayConfig``):
    tolerant of env-substituted strings (e.g. ``"15"``); an unparseable or
    non-positive value falls back to None so a malformed timeout disables the
    budget rather than raising (#5362).
    """
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _parse_gateway_origins(value: Any, field_name: str, *, strict: bool) -> Any:
    """Normalize a single origin or a sequence without changing its entries."""
    if value is None:
        return []
    origins = [value] if isinstance(value, str) else value
    if not isinstance(origins, (list, tuple)) or any(
        not isinstance(origin, str) or not origin.strip() for origin in origins
    ):
        if strict:
            raise _InvalidGatewayValueError(
                f"gateway.{field_name} must contain non-empty origin strings"
            )
        return value
    return list(origins)


def _parse_gateway_session(data: Any) -> SessionConfig:
    if not isinstance(data, dict):
        return SessionConfig()
    return SessionConfig(
        timeout=data.get("timeout", 3600),
        max_messages=data.get("max_messages", 1000),
        persist=data.get("persist", True),
        persist_path=data.get("persist_path"),
        store=data.get("store", "sqlite"),
        resume_window=data.get("resume_window", 86400),
        max_inbox=data.get("max_inbox", 256),
        metadata=data.get("metadata", {}),
    )


@dataclass
class GatewayConfig:
    """Configuration for the gateway server.
    
    Attributes:
        host: Host to bind to
        port: Port to listen on
        cors_origins: Allowed CORS origins
        allowed_origins: Allowed origins for WebSocket connections (CSWSH defense)
        auth_token: Optional authentication token
        max_connections: Maximum concurrent connections
        max_sessions_per_agent: Maximum sessions per agent (0 = unlimited)
        session_config: Default session configuration
        heartbeat_interval: Seconds between pings; a client silent for ``liveness.missed_beats_before_reap``
            intervals is disconnected. ``liveness.interval_ms`` wins when it is set;
            0 here keeps the default interval.
        reconnect_timeout: Time to wait for reconnection before closing session
        ssl_cert: Path to SSL certificate (for HTTPS/WSS)
        ssl_key: Path to SSL key
        max_buffered_bytes: Maximum buffered bytes before slow consumer disconnect (default 1MB)
        max_queued_frames: Maximum queued outbound frames per client before slow
            consumer disconnect (0 = unlimited frame count; byte ceiling still
            applies). Default 1000.
        push: Push notification service configuration
        auth_scopes: Optional operator scope policy mapping token -> list of
            scope names (see OperatorScope). When None/empty (default), any
            successfully authenticated client is granted all scopes — identical
            to the previous binary behaviour. Single-operator setups are
            unaffected. A token's value may instead be a mapping
            ``{"scopes": [...], "agents": [...]}`` to also confine the operator
            to the listed agent ids (omitted ``agents`` = all agents).
            Confinement covers WebSocket bind/resume and event delivery only;
            the HTTP approval endpoints are not yet filtered per agent
            (tracked in #5151), so do not grant ``approvals`` to a token that
            must not act on other agents' requests.
    """
    
    host: str = "127.0.0.1"
    port: int = 8765
    bind_host: Optional[str] = None
    # Issue #5312: CIDRs/IPs of upstream proxies/tunnels the operator declares
    # trusted. Empty (default) means the gateway is directly exposed: forwarded
    # headers are never believed and per-IP policy keys on the socket peer.
    # When set, the real client IP is resolved by walking the forwarded chain
    # across trusted hops (see ``resolve_ingress_attribution``); anything
    # proxy-shaped but unattributable fails closed to the socket peer.
    trusted_proxies: List[str] = field(default_factory=list)
    # Issue #6428: honour a caller-supplied ``X-Operator-Id`` as the approval
    # identity only when this is on *and* the peer is a trusted proxy.
    trust_operator_header: bool = False
    cors_origins: List[str] = field(default_factory=lambda: [])
    allowed_origins: List[str] = field(default_factory=lambda: [])
    auth_token: Optional[str] = None
    max_connections: int = 1000
    max_sessions_per_agent: int = 0  # 0 = unlimited
    session_config: SessionConfig = field(default_factory=SessionConfig)
    heartbeat_interval: int = 30
    reconnect_timeout: int = 60
    # Issue #3467: per-turn wall-clock ceiling. When > 0, a single agent turn
    # that runs longer than this many seconds is cancelled (cooperatively via
    # the agent's interrupt controller and by cancelling the driving task) so a
    # runaway turn cannot wedge the serial per-session queue. 0 = no timeout
    # (today's behaviour: a turn runs to completion).
    per_turn_timeout: float = 0.0
    ssl_cert: Optional[str] = None
    ssl_key: Optional[str] = None
    max_buffered_bytes: int = 1024 * 1024  # 1MB default
    max_queued_frames: int = 1000  # Per-client outbound frame ceiling
    # Issue #2454: gateway-wide inbound admission control. 0 disables the gate
    # (today's behaviour: every inbound turn dispatches immediately).
    max_concurrent_runs: int = 0  # Aggregate concurrency ceiling (0 = unlimited)
    queue_depth: int = 0  # Bounded wait queue when at the ceiling
    overflow_policy: str = "reject"  # reject | queue | shed_oldest
    # Issue #5362: complete the back-pressure/lifecycle posture on the public
    # config so a Python embedder / gateway.yaml can pin it declaratively —
    # parity with the CLI ``--drain-timeout`` / ``--watchdog`` /
    # ``--watchdog-timeout`` flags. ``None``/False keep today's behaviour
    # (no drain, watchdog off); a CLI flag still overrides these at start.
    drain_timeout: Optional[float] = None  # graceful-drain window on shutdown (s)
    watchdog: bool = False  # event-loop liveness watchdog (opt-in)
    watchdog_timeout: Optional[float] = None  # loop-stall budget before restart (s)
    # Issue #5168: per-tenant/per-scope concurrency sub-limit within the global
    # ceiling so one tenant cannot occupy every run slot. 0 disables the
    # sub-limit (today's global-only behaviour).
    max_concurrent_runs_per_scope: int = 0
    # Issue #2620: pre-auth edge protections for internet-exposed deployments.
    # Cap concurrent *unauthenticated* WebSocket connections per source IP so a
    # hostile client cannot park many half-open sockets up to max_connections
    # (0 = disabled). Loopback is always exempt at the enforcement layer.
    preauth_max_connections_per_ip: int = 32
    # Close a connection after this many unauthorized frames and log-sample the
    # rest so a hostile client cannot flood logs / burn per-frame work
    # (0 = disabled).
    max_unauthorized_frames: int = 10
    push: PushConfig = field(default_factory=PushConfig)
    # Issue #6253: a value is either a scope list or
    # ``{"scopes": [...], "agents": [...]}`` (agent confinement).
    auth_scopes: Optional[Dict[str, Any]] = None
    # Additive protocol surfaces (OpenAI-compatible / MCP) served on the same
    # app and auth. Opt-in; disabled by default so the gateway is unchanged.
    api: ApiConfig = field(default_factory=ApiConfig)
    # Issue #2798: application-level connection liveness (ping/pong heartbeat +
    # half-open reaper). Opt-in; disabled by default so behaviour is unchanged.
    liveness: LivenessConfig = field(default_factory=LivenessConfig)
    # Issue #3643: cluster-wide per-turn serialisation. Default "local" backend
    # keeps today's in-process asyncio.Lock behaviour (single-replica); "redis"
    # serialises turns across replicas so a horizontally-scaled gateway does not
    # run concurrent turns on one session.
    turn_lock: "TurnLockConfig" = field(default_factory=lambda: TurnLockConfig())
    # Issue #4220: global operator emergency-stop / pause brake. Default "off"
    # backend is a no-op (never engaged) so behaviour is unchanged; "file"
    # persists a durable, fail-safe sentinel every new-work lane can consult.
    control: "EmergencyStopConfig" = field(
        default_factory=lambda: EmergencyStopConfig()
    )
    # Issue #5207: first-class attachment ceilings for the gateway wire
    # protocol, advertised to clients via HelloResult.policy so a custom /ws
    # client can self-limit/chunk before sending a file. Defaults keep a
    # sensible 10 MiB / 10-file / 256 KiB-chunk policy; attachments remain
    # opt-in per turn so a client that never sends one is unaffected.
    attachments: "AttachmentConfig" = field(default_factory=lambda: AttachmentConfig())
    # Issue #4766: per-session turn-execution seam. Selects *where* a session's
    # agent turn runs (see ``TurnExecutorProtocol``). ``None`` (the default)
    # resolves to ``InProcessTurnExecutor`` at runtime — today's on-loop
    # behaviour, byte-for-byte, with no dependency introduced. Supplying an
    # isolated executor (subprocess / container / remote, in the wrapper)
    # contains a wedged/runaway turn to its own worker instead of forcing the
    # whole-process ``os._exit`` remedy.
    executor: "Optional[TurnExecutorProtocol]" = None
    # Issue #8279: trusted-proxy operator auth policy (kept last to preserve
    # positional GatewayConfig(...) call compatibility).
    trusted_proxy_auth: Optional[TrustedProxyAuthConfig] = None

    def __post_init__(self) -> None:
        """Post-initialization to set bind_host from host if not specified and validate values."""
        if self.bind_host is None:
            self.bind_host = self.host
        if isinstance(self.trusted_proxy_auth, Mapping):
            self.trusted_proxy_auth = TrustedProxyAuthConfig.from_dict(
                self.trusted_proxy_auth
            )
        if self.max_buffered_bytes < 0:
            raise ValueError(
                "max_buffered_bytes must be >= 0 (use 0 to disable slow-consumer checks)"
            )
        if self.max_queued_frames < 0:
            raise ValueError(
                "max_queued_frames must be >= 0 (use 0 to disable the frame-count ceiling)"
            )
        if self.max_connections < 0:
            raise ValueError("max_connections must be >= 0")
        if self.heartbeat_interval < 0:
            raise ValueError("heartbeat_interval must be >= 0")
        if self.reconnect_timeout < 0:
            raise ValueError("reconnect_timeout must be >= 0")
        if self.per_turn_timeout < 0:
            raise ValueError(
                "per_turn_timeout must be >= 0 (use 0 to disable the per-turn timeout)"
            )
        if self.max_concurrent_runs < 0:
            raise ValueError(
                "max_concurrent_runs must be >= 0 (use 0 to disable admission control)"
            )
        if self.queue_depth < 0:
            raise ValueError("queue_depth must be >= 0")
        if self.overflow_policy not in ("reject", "queue", "shed_oldest"):
            raise ValueError(
                "overflow_policy must be one of 'reject', 'queue', 'shed_oldest'"
            )
        if self.drain_timeout is not None and self.drain_timeout < 0:
            raise ValueError(
                "drain_timeout must be >= 0 (use 0/None to disable the drain window)"
            )
        if self.watchdog_timeout is not None and self.watchdog_timeout <= 0:
            raise ValueError(
                "watchdog_timeout must be > 0 (leave unset to use the default budget)"
            )
        if self.max_concurrent_runs_per_scope < 0:
            raise ValueError(
                "max_concurrent_runs_per_scope must be >= 0 "
                "(use 0 to disable the per-scope sub-limit)"
            )
        if self.preauth_max_connections_per_ip < 0:
            raise ValueError(
                "preauth_max_connections_per_ip must be >= 0 (use 0 to disable "
                "the pre-auth connection budget)"
            )
        if self.max_unauthorized_frames < 0:
            raise ValueError(
                "max_unauthorized_frames must be >= 0 (use 0 to disable the "
                "unauthorized-frame flood guard)"
            )

    @property
    def is_trusted_proxy_auth(self) -> bool:
        """Whether ``trusted-proxy`` authentication mode is active."""
        return self.trusted_proxy_auth is not None

    @property
    def has_scope_policy(self) -> bool:
        """Whether an operator scope policy is configured.

        When False (the default), every authenticated client is granted all
        scopes — preserving the original binary auth behaviour.
        """
        return bool(self.auth_scopes)

    def resolve_scopes(self, token: Optional[str]) -> List[str]:
        """Resolve the operator scopes granted to ``token``.

        Backward-compatible contract:
          * No scope policy configured  -> all scopes (today's behaviour).
          * Policy configured + token listed -> that token's scopes.
          * Policy configured + token absent/None -> no scopes (deny).

        Scope names are returned as plain strings so callers in the wrapper
        can compare against ``OperatorScope`` values without importing them.
        Unknown scope names (e.g. typos in ``gateway.yaml``) are dropped and a
        warning is logged so misconfiguration surfaces early instead of
        silently denying all access.
        """
        from .protocols import OperatorScope

        valid_scopes = {s.value for s in OperatorScope.all()}
        all_scopes = list(valid_scopes)
        if not self.auth_scopes:
            return all_scopes
        if token is None:
            return []
        granted = self.auth_scopes.get(token)
        if isinstance(granted, dict):
            granted = granted.get("scopes") or []
        if granted is None:
            return []
        resolved: List[str] = []
        unknown: List[str] = []
        for s in granted:
            name = str(s)
            if name in valid_scopes:
                resolved.append(name)
            else:
                unknown.append(name)
        if unknown:
            import logging
            logging.getLogger(__name__).warning(
                "Ignoring unknown operator scope(s) %s; valid scopes are %s",
                unknown,
                sorted(valid_scopes),
            )
        return resolved

    def resolve_agents(self, token: Optional[str]) -> Optional[List[str]]:
        """Resolve the agent ids ``token`` is confined to (Issue #6253).

        ``None`` means unconfined (every agent) — the result whenever no
        policy is set or the token's entry carries no ``agents`` list, so
        existing ``token -> [scopes]`` policies are unchanged. A token absent
        from a configured policy holds no scopes, so it never reaches an
        agent regardless of this value.
        """
        if not self.auth_scopes or token is None:
            return None
        entry = self.auth_scopes.get(token)
        if not isinstance(entry, dict) or entry.get("agents") is None:
            return None
        return [str(a) for a in entry["agents"]]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (hides sensitive data)."""
        data: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "trusted_proxies": list(self.trusted_proxies),
            "trust_operator_header": self.trust_operator_header,
            "cors_origins": self.cors_origins,
            "allowed_origins": self.allowed_origins,
            "auth_token": _MASKED if self.auth_token else None,
            "max_connections": self.max_connections,
            "max_sessions_per_agent": self.max_sessions_per_agent,
            "session_config": self.session_config.to_dict(),
            "heartbeat_interval": self.heartbeat_interval,
            "reconnect_timeout": self.reconnect_timeout,
            "per_turn_timeout": self.per_turn_timeout,
            "ssl_enabled": bool(self.ssl_cert and self.ssl_key),
            "max_buffered_bytes": self.max_buffered_bytes,
            "max_queued_frames": self.max_queued_frames,
            "max_concurrent_runs": self.max_concurrent_runs,
            "queue_depth": self.queue_depth,
            "overflow_policy": self.overflow_policy,
            "drain_timeout": self.drain_timeout,
            "watchdog": self.watchdog,
            "watchdog_timeout": self.watchdog_timeout,
            "max_concurrent_runs_per_scope": self.max_concurrent_runs_per_scope,
            "preauth_max_connections_per_ip": self.preauth_max_connections_per_ip,
            "max_unauthorized_frames": self.max_unauthorized_frames,
            "push": self.push.to_dict(),
            "scope_policy_enabled": self.has_scope_policy,
            "api": self.api.to_dict(),
            "liveness": self.liveness.to_dict(),
            "turn_lock": self.turn_lock.to_dict(),
            "control": self.control.to_dict(),
            "attachments": self.attachments.to_dict(),
            # Report the active executor type so ``gateway doctor`` can surface
            # it; ``None`` means the in-process default (today's behaviour).
            "executor": (
                type(self.executor).__name__
                if self.executor is not None
                else "inprocess"
            ),
        }
        if self.trusted_proxy_auth is not None:
            data["auth"] = {"trusted_proxy": self.trusted_proxy_auth.to_dict()}
        return data

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "GatewayConfig":
        """Create from the contents of a parsed ``gateway`` section.

        Origin values must be non-empty strings or sequences of such strings.
        Supply configured credentials in place of diagnostic masks. Unknown
        keys and diagnostic fields are ignored, and ``None`` uses defaults.
        Use the dataclass constructors for explicit bind overrides, push,
        session mirroring, or a custom executor. For a whole multi-channel file,
        use :meth:`MultiChannelGatewayConfig.from_dict`.
        """
        if not isinstance(data, dict):
            return cls()
        return cls._from_mapping(data, strict_origins=True)

    @classmethod
    def _from_mapping(
        cls, data: Dict[str, Any], *, strict_origins: bool
    ) -> "GatewayConfig":
        raw_trusted = data.get("trusted_proxies", [])
        trusted_proxies = (
            [str(p).strip() for p in raw_trusted if str(p).strip()]
            if isinstance(raw_trusted, (list, tuple))
            else []
        )
        return cls(
            host=data.get("host", "127.0.0.1"),
            port=data.get("port", 8765),
            trusted_proxies=trusted_proxies,
            trust_operator_header=data.get("trust_operator_header") is True,
            cors_origins=_parse_gateway_origins(
                data.get("cors_origins"), "cors_origins", strict=strict_origins
            ),
            allowed_origins=_parse_gateway_origins(
                data.get("allowed_origins"), "allowed_origins", strict=strict_origins
            ),
            auth_token=_require_unmasked(data.get("auth_token"), "auth_token"),
            max_connections=data.get("max_connections", 1000),
            max_sessions_per_agent=data.get("max_sessions_per_agent", 0),
            session_config=_parse_gateway_session(data.get("session_config")),
            heartbeat_interval=data.get("heartbeat_interval", 30),
            reconnect_timeout=data.get("reconnect_timeout", 60),
            per_turn_timeout=float(data.get("per_turn_timeout", 0.0) or 0.0),
            ssl_cert=data.get("ssl_cert"),
            ssl_key=data.get("ssl_key"),
            max_buffered_bytes=int(data.get("max_buffered_bytes", 1024 * 1024)),
            max_queued_frames=int(data.get("max_queued_frames", 1000)),
            max_concurrent_runs=int(data.get("max_concurrent_runs", 0) or 0),
            queue_depth=int(data.get("queue_depth", 0) or 0),
            overflow_policy=str(data.get("overflow_policy", "reject") or "reject"),
            drain_timeout=_parse_drain_timeout(data.get("drain_timeout")),
            watchdog=_parse_watchdog_enabled(data.get("watchdog")),
            # Prefer an explicit ``watchdog_timeout`` scalar (as emitted by
            # ``to_dict``); otherwise derive it from the ``watchdog`` block.
            watchdog_timeout=(
                _parse_watchdog_timeout_scalar(data.get("watchdog_timeout"))
                if data.get("watchdog_timeout") is not None
                else _parse_watchdog_timeout(data.get("watchdog"))
            ),
            max_concurrent_runs_per_scope=int(
                data.get("max_concurrent_runs_per_scope", 0) or 0
            ),
            preauth_max_connections_per_ip=int(
                data.get("preauth_max_connections_per_ip", 32)
            ),
            max_unauthorized_frames=int(data.get("max_unauthorized_frames", 10)),
            auth_scopes=_parse_auth_scopes(data),
            api=ApiConfig.from_dict(data.get("api")),
            liveness=LivenessConfig.from_dict(data.get("liveness")),
            turn_lock=TurnLockConfig.from_dict(data.get("turn_lock")),
            control=EmergencyStopConfig.from_dict(data.get("control")),
            attachments=AttachmentConfig.from_dict(data.get("attachments")),
            trusted_proxy_auth=parse_trusted_proxy_auth(data),
        )

    @property
    def is_secure(self) -> bool:
        """Whether SSL/TLS is enabled."""
        return bool(self.ssl_cert and self.ssl_key)
    
    @property
    def ws_url(self) -> str:
        """WebSocket URL for this gateway."""
        protocol = "wss" if self.is_secure else "ws"
        return f"{protocol}://{self.host}:{self.port}"
    
    @property
    def http_url(self) -> str:
        """HTTP URL for this gateway."""
        protocol = "https" if self.is_secure else "http"
        return f"{protocol}://{self.host}:{self.port}"


@dataclass
class ChannelRouteConfig:
    """Configuration for routing channel messages to agents.
    
    Attributes:
        channel_type: Platform name (telegram, discord, slack, etc.)
        token_env: Environment variable name for the channel token
        app_token_env: Optional env var for app token (Slack Socket Mode)
        routes: Mapping of context → agent_id
                Keys: "dm", "group", "channel", "default"
                Values: agent ID strings
                A webhook channel takes a list of event filters instead.
        enabled: Whether this channel is enabled
        metadata: Additional channel-specific configuration
    """
    
    channel_type: str
    token_env: str = ""
    app_token_env: Optional[str] = None
    routes: Union[Dict[str, str], List[Dict[str, Any]]] = field(
        default_factory=lambda: {"default": "default"})
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def get_agent_id(self, context: str = "default") -> str:
        """Resolve agent ID for a given message context.
        
        Args:
            context: Message context (dm, group, channel, default)
            
        Returns:
            The agent ID for the given context, falling back to "default" route.
        """
        if isinstance(self.routes, list):
            return next((r["agent"] for r in self.routes if r.get("agent")), "default")
        return self.routes.get(context, self.routes.get("default", "default"))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "channel_type": self.channel_type,
            "token_env": self.token_env,
            "app_token_env": self.app_token_env,
            "routes": self.routes.copy(),
            "enabled": self.enabled,
            "metadata": dict(self.metadata),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChannelRouteConfig":
        """Create from dictionary."""
        return cls(
            channel_type=data.get("channel_type", ""),
            token_env=data.get("token_env", ""),
            app_token_env=data.get("app_token_env"),
            routes=data.get("routes", {"default": "default"}),
            enabled=data.get("enabled", True),
            metadata=data.get("metadata", {}),
        )


@dataclass
class MultiChannelGatewayConfig:
    """Configuration for multi-channel gateway mode.
    
    Loaded from gateway.yaml. Defines agents, channels, and routing.

    Run it with the gateway from ``praisonai-bot``::

        gw = WebSocketGateway(config=cfg.gateway)
        await gw.start_with_config(cfg)

    Attributes:
        gateway: Base gateway configuration
        agents: Agent configurations by ID (name → config dict)
        channels: Channel routing configurations by name
        hooks: Inbound trigger hooks (``HookConfig``)
    """
    
    gateway: GatewayConfig = field(default_factory=GatewayConfig)
    agents: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    channels: Dict[str, ChannelRouteConfig] = field(default_factory=dict)
    hooks: List[Any] = field(default_factory=list)
    
    # Known top-level and nested keys for strict unknown-key validation
    # (#5723). Kept here as the single source of truth consumed by all three
    # surfaces (YAML, CLI, Python) — ``gateway doctor`` reuses the same sets.
    _KNOWN_TOP_KEYS = frozenset({"gateway", "agents", "channels", "hooks", "config_version"})
    _KNOWN_GATEWAY_KEYS = frozenset({
        "host", "port", "trusted_proxies", "trust_operator_header", "cors_origins", "allowed_origins",
        "auth_token", "auth", "auth_scopes", "max_connections",
        "max_sessions_per_agent", "session_config", "heartbeat_interval",
        "reconnect_timeout", "per_turn_timeout", "ssl_cert", "ssl_key",
        "max_buffered_bytes", "max_queued_frames", "max_concurrent_runs",
        "queue_depth", "overflow_policy", "drain_timeout", "watchdog",
        "watchdog_timeout", "max_concurrent_runs_per_scope",
        "preauth_max_connections_per_ip", "max_unauthorized_frames",
        "api", "liveness", "turn_lock", "control", "attachments",
        "push", "preflight", "strict_tools", "hooks",
        # Derived/read-only keys emitted by ``GatewayConfig.to_dict`` so a
        # round-tripped config stays strict-clean.
        "ssl_enabled", "scope_policy_enabled", "executor",
    })
    _KNOWN_CHANNEL_KEYS = frozenset({
        "token", "app_token", "routes", "enabled",
    })

    @classmethod
    def from_dict(
        cls, data: Dict[str, Any], *, strict: bool = False
    ) -> "MultiChannelGatewayConfig":
        """Create from parsed YAML dictionary.
        
        Expected format::
        
            gateway:
              host: "127.0.0.1"
              port: 8765
            agents:
              personal:
                instructions: "You are a helpful assistant"
                model: gpt-4o-mini
            channels:
              telegram:
                token: ${TELEGRAM_BOT_TOKEN}
                routes:
                  dm: personal
                  default: personal
        
        Args:
            data: Parsed YAML dictionary
            strict: When True, unknown/misspelled keys raise
                :class:`ConfigValidationError` with a path-scoped, actionable
                message. When False (default, backward-compatible) unknown keys
                are tolerated but logged as a prominent warning so a typo such
                as ``channels.telegram.tokenn`` surfaces instead of silently
                no-op'ing (#5723).
            
        Returns:
            Configured MultiChannelGatewayConfig instance
        """
        # Validate top-level keys first so a misplaced section is caught early.
        # Use a distinct "<root>" path so a top-level typo (e.g. ``channelz``)
        # is not misreported under the ``gateway`` section it does not live in.
        _check_unknown_keys(data, set(cls._KNOWN_TOP_KEYS), "<root>", strict)

        # Parse gateway section
        gw_data = data.get("gateway", {})
        if isinstance(gw_data, dict):
            _check_unknown_keys(
                gw_data, set(cls._KNOWN_GATEWAY_KEYS), "gateway", strict
            )
            if isinstance(gw_data.get("auth"), dict):
                _check_unknown_keys(
                    gw_data["auth"], {"tokens", "trusted_proxy"}, "gateway.auth", strict
                )
        
        gateway_config = GatewayConfig._from_mapping(
            gw_data if isinstance(gw_data, dict) else {},
            strict_origins=strict,
        )

        # Parse agents section (pass through as dicts)
        agents = data.get("agents", {})
        
        # Parse channels section
        channels: Dict[str, ChannelRouteConfig] = {}
        for name, ch_data in data.get("channels", {}).items():
            if isinstance(ch_data, dict):
                # Channels deliberately pass unrecognised keys through to
                # ``metadata`` for channel-specific config, so we can't reject
                # *every* extra key. Instead flag only near-miss typos of the
                # reserved keys (e.g. ``tokenn`` → ``token``) — the motivating
                # footgun in #5723 — leaving genuine metadata untouched.
                _check_typo_keys(
                    ch_data,
                    set(cls._KNOWN_CHANNEL_KEYS),
                    f"channels.{name}",
                    strict,
                )
                channels[name] = ChannelRouteConfig(
                    channel_type=name,
                    token_env=ch_data.get("token", ""),
                    app_token_env=ch_data.get("app_token"),
                    routes=ch_data.get("routes", {"default": "default"}),
                    enabled=ch_data.get("enabled", True),
                    metadata={
                        k: v for k, v in ch_data.items()
                        if k not in ("token", "app_token", "routes", "enabled")
                    },
                )
        
        # Parse inbound trigger hooks (Issue #2281). The hooks live either at
        # the top level (``hooks:``) or nested under ``gateway:`` for grouping.
        from .hooks import HookConfig

        raw_hooks = data.get("hooks")
        if raw_hooks is None:
            raw_hooks = gw_data.get("hooks")
        hooks: List[HookConfig] = []
        for entry in raw_hooks or []:
            if isinstance(entry, dict) and entry.get("path"):
                try:
                    hooks.append(HookConfig.from_dict(entry))
                except (ValueError, TypeError):
                    import logging
                    logging.getLogger(__name__).warning(
                        "Skipping invalid gateway hook entry: %s", entry
                    )

        return cls(
            gateway=gateway_config,
            agents=agents,
            channels=channels,
            hooks=hooks,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "gateway": self.gateway.to_dict(),
            "agents": dict(self.agents),
            "channels": {
                name: ch.to_dict() for name, ch in self.channels.items()
            },
            "hooks": [h.to_dict() for h in self.hooks],
        }


# ``Protocol``-suffixed names (G-26, the project naming rule). The original
# names stay and are the same class, so existing imports keep working.
SupportsHotReloadProtocol = SupportsHotReload
