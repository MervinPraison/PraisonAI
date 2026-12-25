"""Unit tests for trusted-proxy operator authentication contract (Issue #8279).

Covers the pure core protocol helpers (:class:`TrustedProxyPrincipal`,
:func:`resolve_trusted_proxy_auth`, :func:`resolve_auth_mode`) and config
parsing (:class:`TrustedProxyAuthConfig`, :class:`GatewayConfig`,
:class:`MultiChannelGatewayConfig`).
"""

import pytest
from praisonaiagents.gateway import (
    GatewayConfig,
    MultiChannelGatewayConfig,
    TrustedProxyAuthConfig,
    TrustedProxyPrincipal,
    resolve_auth_mode,
    resolve_trusted_proxy_auth,
)


class TestResolveAuthModeTrustedProxy:
    def test_infers_trusted_proxy_when_enabled(self):
        assert resolve_auth_mode("0.0.0.0", trusted_proxy_enabled=True) == "trusted-proxy"
        assert resolve_auth_mode("127.0.0.1", trusted_proxy_enabled=True) == "trusted-proxy"

    def test_explicit_mode_still_takes_precedence(self):
        assert (
            resolve_auth_mode("0.0.0.0", "token", trusted_proxy_enabled=True)
            == "token"
        )
        assert resolve_auth_mode("127.0.0.1", "trusted-proxy") == "trusted-proxy"

    def test_default_behavior_unchanged(self):
        assert resolve_auth_mode("127.0.0.1") == "local"
        assert resolve_auth_mode("0.0.0.0") == "token"


class TestTrustedProxyAuthConfig:
    def test_authenticate_listed_user_and_agent_confinement(self):
        cfg = TrustedProxyAuthConfig(
            identity_header="X-Auth-Request-Email",
            scopes_by_user={
                "alice@example.com": ["admin"],
                "bob@example.com": ["read", "approvals"],
                "carol@example.com": {"scopes": ["read", "write"], "agents": ["agent-a"]},
            },
            allow_unlisted=False,
        )

        alice = cfg.authenticate("alice@example.com")
        assert alice == TrustedProxyPrincipal(
            identity="alice@example.com", scopes=("admin",), agents=None
        )

        bob = cfg.authenticate("bob@example.com")
        assert bob == TrustedProxyPrincipal(
            identity="bob@example.com", scopes=("read", "approvals"), agents=None
        )

        carol = cfg.authenticate("carol@example.com")
        assert carol == TrustedProxyPrincipal(
            identity="carol@example.com",
            scopes=("read", "write"),
            agents=("agent-a",),
        )

    def test_unlisted_user_fails_closed_by_default(self):
        cfg = TrustedProxyAuthConfig(
            scopes_by_user={"alice@example.com": ["admin"]},
        )
        assert cfg.allow_unlisted is False
        assert cfg.authenticate("mallory@example.com") is None
        assert cfg.authenticate("") is None
        assert cfg.authenticate("   ") is None
        assert cfg.authenticate(None) is None

    def test_unlisted_user_allowed_only_when_explicitly_enabled(self):
        cfg = TrustedProxyAuthConfig(
            scopes_by_user={"alice@example.com": ["admin"]},
            allow_unlisted=True,
            default_scopes=["read"],
        )
        guest = cfg.authenticate("new-user@example.com")
        assert guest == TrustedProxyPrincipal(
            identity="new-user@example.com", scopes=("read",), agents=None
        )

    def test_rejects_control_characters_in_identity(self):
        cfg = TrustedProxyAuthConfig(
            scopes_by_user={"alice@example.com": ["admin"]},
            allow_unlisted=True,
            default_scopes=["read"],
        )
        assert cfg.authenticate("alice@example.com\r\nX-Injected: 1") is None
        assert cfg.authenticate("alice\nbob") is None

    def test_rejects_unknown_keys_and_invalid_header(self):
        with pytest.raises(ValueError, match="identity_header"):
            TrustedProxyAuthConfig(identity_header="   ")

        with pytest.raises(ValueError, match="allow_unlst"):
            TrustedProxyAuthConfig.from_dict({"allow_unlst": True})

        with pytest.raises(ValueError, match="agnts"):
            TrustedProxyAuthConfig(
                scopes_by_user={"alice": {"scopes": ["read"], "agnts": ["a"]}}
            )


class TestResolveTrustedProxyAuth:
    def test_authenticates_only_from_declared_trusted_hop(self):
        cfg = TrustedProxyAuthConfig(
            identity_header="X-Operator-Id",
            scopes_by_user={"alice@example.com": ["admin"]},
        )

        # Trusted hop succeeds (case-insensitive header match)
        principal = resolve_trusted_proxy_auth(
            peer_ip="10.0.0.5",
            headers={"x-operator-id": "alice@example.com"},
            trusted_proxies=["10.0.0.0/8"],
            identity_header=cfg.identity_header,
            authenticate=cfg.authenticate,
        )
        assert principal == TrustedProxyPrincipal(
            identity="alice@example.com", scopes=("admin",), agents=None
        )

        # Untrusted peer with spoofed header fails closed
        assert (
            resolve_trusted_proxy_auth(
                peer_ip="203.0.113.9",
                headers={"X-Operator-Id": "alice@example.com"},
                trusted_proxies=["10.0.0.0/8"],
                identity_header=cfg.identity_header,
                authenticate=cfg.authenticate,
            )
            is None
        )

        # Empty trusted_proxies list fails closed
        assert (
            resolve_trusted_proxy_auth(
                peer_ip="10.0.0.5",
                headers={"X-Operator-Id": "alice@example.com"},
                trusted_proxies=[],
                identity_header=cfg.identity_header,
                authenticate=cfg.authenticate,
            )
            is None
        )


class TestGatewayConfigTrustedProxyYaml:
    def test_yaml_auth_trusted_proxy_round_trip(self):
        data = {
            "gateway": {
                "host": "0.0.0.0",
                "port": 8765,
                "trusted_proxies": ["10.0.0.0/8"],
                "allowed_origins": ["https://gw.example.com"],
                "auth": {
                    "mode": "trusted-proxy",
                    "trusted_proxy": {
                        "identity_header": "X-Auth-Request-User",
                        "scopes_by_user": {
                            "alice@example.com": ["admin"],
                            "bob@example.com": {
                                "scopes": ["read", "approvals"],
                                "agents": ["support"],
                            },
                        },
                        "allow_unlisted": False,
                    },
                },
            }
        }
        multi = MultiChannelGatewayConfig.from_dict(data, strict=True)
        gw = multi.gateway
        assert gw.auth_mode == "trusted-proxy"
        assert gw.is_trusted_proxy_auth is True
        assert gw.trusted_proxies == ["10.0.0.0/8"]
        assert gw.trusted_proxy_auth is not None
        assert gw.trusted_proxy_auth.identity_header == "X-Auth-Request-User"
        assert gw.trusted_proxy_auth.allow_unlisted is False
        assert gw.trusted_proxy_auth.authenticate("alice@example.com") == TrustedProxyPrincipal(
            identity="alice@example.com", scopes=("admin",), agents=None
        )
        assert gw.trusted_proxy_auth.authenticate("bob@example.com") == TrustedProxyPrincipal(
            identity="bob@example.com",
            scopes=("read", "approvals"),
            agents=("support",),
        )
        # Round-trip via to_dict / from_dict preserves equality
        assert GatewayConfig.from_dict(gw.to_dict()) == gw
