"""Named gateway roles (Issue #7075).

An optional layer on top of the token-keyed ``auth_scopes`` policy. Roles are
declared once and assigned to identities (an operator id or a channel sender
such as ``telegram:12345``)::

    gateway:
      roles:
        default: viewer          # optional; unassigned identities get no role
        defs:
          admin:    {scopes: [admin]}
          operator: {scopes: [write], agents: [support-bot], sandbox_required: true}
          viewer:   {scopes: [read]}
        assign:
          "telegram:12345678": admin
          "slack:U09AB": operator

Without a ``roles`` block nothing changes. Parsing is strict: an unknown key,
scope, visibility or role name raises, so a typo cannot widen access.
Dependency-free; implements :class:`GatewayRolePolicyProtocol`.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional

from ..errors import PraisonAIError
from .protocols import OperatorScope, RoleGrant, SessionVisibility

__all__ = ["RoleConfigError", "RoleLockoutError", "StaticRolePolicy"]

_ROLES_KEYS = frozenset({"default", "defs", "assign"})
_DEF_KEYS = frozenset(
    {"scopes", "agents", "default_visibility", "sandbox_required", "model_policy"}
)


class RoleConfigError(ValueError, PraisonAIError):
    """Raised when a ``gateway.roles`` block is malformed."""


class RoleLockoutError(PermissionError, PraisonAIError):
    """Raised when a role change would remove the acting operator's admin."""


def _unknown(data: Mapping[str, Any], known: frozenset, path: str) -> None:
    extra = sorted(str(k) for k in data if k not in known)
    if extra:
        raise RoleConfigError(
            f"{path}: unknown key(s) {extra}; valid keys are {sorted(known)}"
        )


def _parse_grant(name: str, data: Any) -> RoleGrant:
    path = f"gateway.roles.defs.{name}"
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise RoleConfigError(f"{path}: must be a mapping")
    _unknown(data, _DEF_KEYS, path)

    raw_scopes = data.get("scopes") or []
    if isinstance(raw_scopes, str) or not isinstance(raw_scopes, (list, tuple, set, frozenset)):
        raise RoleConfigError(f"{path}: 'scopes' must be a list of scope names")
    valid = {s.value: s for s in OperatorScope}
    scopes = set()
    for s in raw_scopes:
        key = s.value if isinstance(s, OperatorScope) else str(s)
        if key not in valid:
            raise RoleConfigError(
                f"{path}: unknown scope {key!r}; valid scopes are {sorted(valid)}"
            )
        scopes.add(valid[key])

    agents = data.get("agents")
    if agents is not None:
        if isinstance(agents, str) or not isinstance(agents, (list, tuple, set, frozenset)):
            raise RoleConfigError(f"{path}: 'agents' must be a list of agent ids")
        names = {str(a) for a in agents}
        agents = None if "*" in names else frozenset(names)

    raw_vis = data.get("default_visibility", SessionVisibility.PRIVATE)
    try:
        visibility = SessionVisibility(raw_vis)
    except ValueError:
        raise RoleConfigError(
            f"{path}: unknown default_visibility {raw_vis!r}; valid values are "
            f"{sorted(v.value for v in SessionVisibility)}"
        ) from None

    model_policy = data.get("model_policy")
    return RoleGrant(
        scopes=frozenset(scopes),
        agents=agents,
        default_visibility=visibility,
        sandbox_required=data.get("sandbox_required") is True,
        model_policy=None if model_policy is None else str(model_policy),
    )


class StaticRolePolicy:
    """Immutable role policy built from a ``gateway.roles`` mapping."""

    def __init__(
        self,
        defs: Mapping[str, RoleGrant],
        assign: Optional[Mapping[str, str]] = None,
        default: Optional[str] = None,
    ) -> None:
        self._defs = MappingProxyType(dict(defs))
        self._assign = MappingProxyType(dict(assign or {}))
        self._default = default
        for identity, role in self._assign.items():
            if role not in self._defs:
                raise RoleConfigError(
                    f"gateway.roles.assign.{identity}: undefined role {role!r}"
                )
        if default is not None and default not in self._defs:
            raise RoleConfigError(f"gateway.roles.default: undefined role {default!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StaticRolePolicy":
        if not isinstance(data, Mapping):
            raise RoleConfigError("gateway.roles: must be a mapping")
        _unknown(data, _ROLES_KEYS, "gateway.roles")
        raw_defs = data.get("defs") or {}
        raw_assign = data.get("assign") or {}
        if not isinstance(raw_defs, Mapping) or not isinstance(raw_assign, Mapping):
            raise RoleConfigError("gateway.roles: 'defs' and 'assign' must be mappings")
        defs = {str(n): _parse_grant(str(n), g) for n, g in raw_defs.items()}
        assign = {str(i): str(r) for i, r in raw_assign.items()}
        default = data.get("default")
        return cls(defs, assign, None if default is None else str(default))

    def to_dict(self) -> Dict[str, Any]:
        defs: Dict[str, Any] = {}
        for name, g in self._defs.items():
            entry: Dict[str, Any] = {"scopes": sorted(s.value for s in g.scopes)}
            if g.agents is not None:
                entry["agents"] = sorted(g.agents)
            if g.default_visibility is not SessionVisibility.PRIVATE:
                entry["default_visibility"] = g.default_visibility.value
            if g.sandbox_required:
                entry["sandbox_required"] = True
            if g.model_policy is not None:
                entry["model_policy"] = g.model_policy
            defs[name] = entry
        out: Dict[str, Any] = {"defs": defs, "assign": dict(self._assign)}
        if self._default is not None:
            out["default"] = self._default
        return out

    # -- GatewayRolePolicyProtocol ---------------------------------------
    def resolve_identity(self, identity: str) -> Optional[str]:
        if identity is None:
            return None
        return self._assign.get(str(identity), self._default)

    def grant_for_role(self, role: str) -> Optional[RoleGrant]:
        return self._defs.get(role)

    def effective_scopes(self, identity: str) -> frozenset[OperatorScope]:
        grant = self.grant_for(identity)
        return grant.scopes if grant is not None else frozenset()

    # -- helpers ----------------------------------------------------------
    def grant_for(self, identity: str) -> Optional[RoleGrant]:
        role = self.resolve_identity(identity)
        return None if role is None else self._defs.get(role)

    def allowed_agents(self, identity: str) -> Optional[frozenset[str]]:
        """Agent ids ``identity`` may reach; ``None`` means every agent.

        An identity without a role reaches no agent.
        """
        grant = self.grant_for(identity)
        if grant is None:
            return frozenset()
        return grant.agents

    def is_admin(self, identity: str) -> bool:
        return OperatorScope.ADMIN in self.effective_scopes(identity)

    def list_assignments(self) -> Dict[str, str]:
        return dict(self._assign)

    def assign(
        self, identity: str, role: Optional[str], *, actor: str
    ) -> "StaticRolePolicy":
        """Return a new policy with ``identity`` assigned to ``role``.

        ``role=None`` clears the assignment. Raises :class:`RoleLockoutError`
        when ``actor`` is an admin now but would not be one afterwards.
        """
        new_assign = dict(self._assign)
        if role is None:
            new_assign.pop(str(identity), None)
        else:
            new_assign[str(identity)] = str(role)
        updated = StaticRolePolicy(self._defs, new_assign, self._default)
        if self.is_admin(actor) and not updated.is_admin(actor):
            raise RoleLockoutError(
                f"refusing role change: {actor!r} would lose admin access"
            )
        return updated
