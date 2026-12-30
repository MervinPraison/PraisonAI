"""Unit tests for trusted-proxy operator authentication contract (Issue #8279).

Covers the pure core protocol helpers (:class:`OperatorPrincipal`,
:func:`resolve_trusted_proxy_auth`, :func:`resolve_auth_mode`) and config
parsing (:class:`TrustedProxyAuthConfig`, :class:`GatewayConfig`,
:class:`MultiChannelGatewayConfig`).
"""

import pytest
from praisonaiagents.gateway import (
    GatewayConfig,
    MultiChannelGatewayConfig,
    OperatorPrincipal,
    TrustedProxyAuthConfig,
    resolve_auth_mode,
    resolve_trusted_proxy_auth,
)


class _MultiHeaders:
    """Minimal Starlette-like header mapping exposing ``getlist``."""

    def __init__(self, pairs):
        self._pairs = list(pairs)

    def get(self, key, default=None):
        target = key.lower()
        for k, v in self._pairs:
            if k.lower() == target:
                return v
        return default

    def getlist(self, key):
        target = key.lower()
        return [v for k, v in self._pairs if k.lower() == target]

    def items(self):
        return list(self._pairs)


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
        assert alice == OperatorPrincipal(
            identity="alice@example.com", scopes=("admin",), agents=None
        )

        bob = cfg.authenticate("bob@example.com")
        assert bob == OperatorPrincipal(
            identity="bob@example.com", scopes=("read", "approvals"), agents=None
        )

        carol = cfg.authenticate("carol@example.com")
        assert carol == OperatorPrincipal(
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
        assert guest == OperatorPrincipal(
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

    def test_rejects_quoted_bool_allow_unlisted_and_string_default_scopes(self):
        # Quoted "false" must NOT coerce via bool("false") == True.
        with pytest.raises(ValueError, match="allow_unlisted"):
            TrustedProxyAuthConfig.from_dict({"allow_unlisted": "false"})

        with pytest.raises(ValueError, match="allow_unlisted"):
            TrustedProxyAuthConfig(allow_unlisted="false")  # type: ignore[arg-type]

        # String default_scopes must NOT be split into individual characters.
        with pytest.raises(ValueError, match="default_scopes"):
            TrustedProxyAuthConfig.from_dict({"default_scopes": "read"})

        with pytest.raises(ValueError, match="default_scopes"):
            TrustedProxyAuthConfig(default_scopes="read")  # type: ignore[arg-type]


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
        assert principal == OperatorPrincipal(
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

    def test_refuses_repeated_identity_header(self):
        cfg = TrustedProxyAuthConfig(
            identity_header="X-Operator-Id",
            scopes_by_user={"alice@example.com": ["admin"]},
        )

        # Starlette-style multi-value header mapping
        dup_multi = _MultiHeaders(
            [
                ("X-Operator-Id", "alice@example.com"),
                ("X-Operator-Id", "mallory@example.com"),
            ]
        )
        assert (
            resolve_trusted_proxy_auth(
                peer_ip="10.0.0.5",
                headers=dup_multi,
                trusted_proxies=["10.0.0.0/8"],
                identity_header=cfg.identity_header,
                authenticate=cfg.authenticate,
            )
            is None
        )

        # Plain dict with two differently cased copies of the header
        dup_dict = {
            "X-Operator-Id": "alice@example.com",
            "x-operator-id": "mallory@example.com",
        }
        assert (
            resolve_trusted_proxy_auth(
                peer_ip="10.0.0.5",
                headers=dup_dict,
                trusted_proxies=["10.0.0.0/8"],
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
        assert not hasattr(gw, "auth_mode")
        assert gw.is_trusted_proxy_auth is True
        assert gw.trusted_proxies == ["10.0.0.0/8"]
        assert gw.trusted_proxy_auth is not None
        assert gw.trusted_proxy_auth.identity_header == "X-Auth-Request-User"
        assert gw.trusted_proxy_auth.allow_unlisted is False
        assert gw.trusted_proxy_auth.authenticate("alice@example.com") == OperatorPrincipal(
            identity="alice@example.com", scopes=("admin",), agents=None
        )
        assert gw.trusted_proxy_auth.authenticate("bob@example.com") == OperatorPrincipal(
            identity="bob@example.com",
            scopes=("read", "approvals"),
            agents=("support",),
        )
        # Round-trip via to_dict / from_dict preserves equality
        assert GatewayConfig.from_dict(gw.to_dict()) == gw

    def test_flat_keys_rejected_under_strict_yaml(self):
        with pytest.raises(ValueError, match="trusted_proxy_auth"):
            MultiChannelGatewayConfig.from_dict(
                {"gateway": {"trusted_proxy_auth": {"scopes_by_user": {}}}},
                strict=True,
            )

        with pytest.raises(ValueError, match="auth_mode"):
            MultiChannelGatewayConfig.from_dict(
                {"gateway": {"auth_mode": "trusted-proxy"}},
                strict=True,
            )

    def test_gateway_config_positional_arguments_unchanged(self):
        # Adding trusted_proxy_auth last keeps existing positional call sites intact.
        cfg = GatewayConfig(
            "0.0.0.0",
            9000,
            "0.0.0.0",
            ["10.0.0.1"],
            False,
            ["https://cors.example"],
            ["https://origin.example"],
            "strong-secret-token-value",
        )
        assert cfg.host == "0.0.0.0"
        assert cfg.port == 9000
        assert cfg.cors_origins == ["https://cors.example"]
        assert cfg.allowed_origins == ["https://origin.example"]
        assert cfg.auth_token == "strong-secret-token-value"
        assert cfg.trusted_proxy_auth is None


def test_a_misspelled_auth_key_is_named():
    with pytest.raises(ValueError, match="trusted_proxi"):
        MultiChannelGatewayConfig.from_dict({"gateway": {"auth": {"trusted_proxi": {}}}}, strict=True)


def test_identities_have_a_maximum_length():
    policy = TrustedProxyAuthConfig(allow_unlisted=True, default_scopes=["read"])
    assert policy.authenticate("x" * 256) is not None
    assert policy.authenticate("x" * 257) is None
    with pytest.raises(ValueError, match="256"):
        TrustedProxyAuthConfig(scopes_by_user={"x" * 257: ["read"]})
