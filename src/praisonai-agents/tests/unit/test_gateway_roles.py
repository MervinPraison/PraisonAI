"""Named gateway roles (Issue #7075)."""

import pytest

from praisonaiagents.gateway import (
    GatewayRolePolicyProtocol,
    RoleLockoutError,
    StaticRolePolicy,
)
from praisonaiagents.gateway.config import GatewayConfig, MultiChannelGatewayConfig
from praisonaiagents.gateway.protocols import (
    GatewayUnauthorized,
    OperatorScope,
    SessionVisibility,
    authorize_method,
)
from praisonaiagents.gateway.roles import RoleConfigError

ROLES = {
    "defs": {
        "admin": {"scopes": ["admin"], "agents": ["*"]},
        "operator": {
            "scopes": ["write"],
            "agents": ["support-bot"],
            "sandbox_required": True,
            "default_visibility": "shared",
        },
        "viewer": {"scopes": ["read"]},
    },
    "assign": {"telegram:1": "admin", "slack:U2": "operator"},
}


def test_no_roles_keeps_token_behaviour():
    cfg = GatewayConfig()
    assert cfg.role_policy is None
    assert cfg.to_dict()["roles"] is None
    assert set(cfg.resolve_scopes(None)) == {s.value for s in OperatorScope}


def test_identity_resolves_to_role_scopes_and_agents():
    policy = GatewayConfig(roles=ROLES).role_policy
    assert isinstance(policy, GatewayRolePolicyProtocol)
    assert policy.resolve_identity("slack:U2") == "operator"
    assert policy.effective_scopes("slack:U2") == frozenset({OperatorScope.WRITE})
    assert policy.allowed_agents("slack:U2") == frozenset({"support-bot"})
    assert policy.allowed_agents("telegram:1") is None  # "*" = every agent
    grant = policy.grant_for_role("operator")
    assert grant.sandbox_required is True
    assert grant.default_visibility is SessionVisibility.SHARED


def test_unassigned_identity_is_denied_without_default():
    policy = StaticRolePolicy.from_dict(ROLES)
    assert policy.effective_scopes("discord:9") == frozenset()
    assert policy.allowed_agents("discord:9") == frozenset()
    with pytest.raises(GatewayUnauthorized):
        authorize_method("session.status", set(policy.effective_scopes("discord:9")))


def test_default_role_applies_to_unassigned_identity():
    policy = StaticRolePolicy.from_dict({**ROLES, "default": "viewer"})
    scopes = set(policy.effective_scopes("discord:9"))
    authorize_method("session.status", scopes)
    with pytest.raises(GatewayUnauthorized):
        authorize_method("message", scopes)


def test_scopes_feed_authorize_method():
    policy = StaticRolePolicy.from_dict(ROLES)
    authorize_method("message", set(policy.effective_scopes("slack:U2")))
    with pytest.raises(GatewayUnauthorized):
        authorize_method("channels.pause", set(policy.effective_scopes("slack:U2")))
    authorize_method("channels.pause", set(policy.effective_scopes("telegram:1")))


@pytest.mark.parametrize(
    "roles",
    [
        {"defs": {"x": {"scopes": ["wrte"]}}},
        {"defs": {"x": {"scopes": ["read"], "agnts": ["a"]}}},
        {"defs": {"x": {"scopes": ["read"], "agents": "a"}}},
        {"defs": {"x": {"default_visibility": "public"}}},
        {"defs": {"x": {}}, "assign": {"u": "missing"}},
        {"defs": {"x": {}}, "default": "missing"},
        {"defs": {}, "asign": {}},
    ],
)
def test_malformed_roles_fail_closed(roles):
    with pytest.raises(RoleConfigError):
        GatewayConfig(roles=roles)


def test_assign_refuses_admin_self_lockout():
    policy = StaticRolePolicy.from_dict(ROLES)
    with pytest.raises(RoleLockoutError):
        policy.assign("telegram:1", "viewer", actor="telegram:1")
    with pytest.raises(RoleLockoutError):
        policy.assign("telegram:1", None, actor="telegram:1")
    # Original policy is unchanged.
    assert policy.is_admin("telegram:1")


def test_assign_and_clear_other_identity():
    policy = StaticRolePolicy.from_dict(ROLES)
    updated = policy.assign("discord:9", "viewer", actor="telegram:1")
    assert updated.resolve_identity("discord:9") == "viewer"
    assert policy.resolve_identity("discord:9") is None
    cleared = updated.assign("discord:9", None, actor="telegram:1")
    assert cleared.resolve_identity("discord:9") is None
    with pytest.raises(RoleConfigError):
        policy.assign("discord:9", "nope", actor="telegram:1")


def test_yaml_round_trip_is_strict_clean():
    data = {"gateway": {"roles": ROLES}}
    cfg = MultiChannelGatewayConfig.from_dict(data, strict=True).gateway
    assert cfg.role_policy.resolve_identity("telegram:1") == "admin"
    again = MultiChannelGatewayConfig.from_dict(
        {"gateway": cfg.to_dict()}, strict=True
    ).gateway
    assert again.role_policy.to_dict() == cfg.role_policy.to_dict()
