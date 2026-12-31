"""Unit tests for MCP OAuth RFC 9728, RFC 8414, RFC 9207, and issuer-bound credentials."""

from __future__ import annotations

import asyncio
import threading
import time
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest


@pytest.fixture
def public_dns(monkeypatch):
    """Treat example.com hosts as public without live DNS."""
    monkeypatch.setattr(
        "praisonaiagents.tools.url_safety.is_safe_http_url", lambda url: True
    )


class TestProtectedResourceValidation:
    """RFC 9728 section 3.3 protected-resource metadata validation."""

    @pytest.mark.parametrize(
        "server_url,resource",
        [
            ("https://api.example.com/mcp", "https://api.example.com/mcp"),
            ("https://api.example.com/mcp/", "https://api.example.com/mcp"),
            ("https://api.example.com/mcp", "https://api.example.com/mcp/"),
            ("https://api.example.com:443/mcp", "https://api.example.com/mcp"),
            ("https://api.example.com/mcp/v1", "https://api.example.com/mcp"),
            ("https://api.example.com/mcp/v1", "https://api.example.com"),
            ("http://127.0.0.1:8080/mcp", "http://127.0.0.1:8080/mcp"),
        ],
    )
    def test_accepts_matching_resource(self, server_url, resource):
        from praisonaiagents.mcp.oauth_discovery import validate_protected_resource

        assert validate_protected_resource(server_url, resource) is True

    @pytest.mark.parametrize(
        "server_url,resource",
        [
            ("https://api.example.com/mcp", "https://other.example.com/mcp"),
            ("https://api.example.com/mcp", "http://api.example.com/mcp"),
            ("https://api.example.com/mcp", "https://api.example.com:8443/mcp"),
            ("https://api.example.com/mcp", "https://api.example.com/other"),
            ("https://api.example.com/mcp-other", "https://api.example.com/mcp"),
            ("https://api.example.com/mcp", "https://api.example.com/mcp/v1"),
            ("https://api.example.com/mcp", "https://api.example.com/mcp#frag"),
            ("https://api.example.com/mcp", ""),
            ("https://api.example.com/mcp", None),
        ],
    )
    def test_rejects_mismatched_resource(self, server_url, resource):
        from praisonaiagents.mcp.oauth_discovery import validate_protected_resource

        assert validate_protected_resource(server_url, resource) is False

    def test_discover_protected_resource_rejects_mismatched_document(self, monkeypatch):
        from praisonaiagents.mcp import oauth_discovery

        monkeypatch.setattr(
            oauth_discovery,
            "_get_json",
            lambda url, timeout=10.0: {
                "resource": "https://other.example.com/mcp",
                "authorization_servers": ["https://auth.other.example.com"],
            },
        )
        assert (
            oauth_discovery.discover_protected_resource("https://api.example.com/mcp")
            is None
        )

    def test_discover_oauth_metadata_ignores_mismatched_resource_meta(
        self, monkeypatch, public_dns
    ):
        from praisonaiagents.mcp import oauth_discovery

        seen_auth_servers = []

        monkeypatch.setattr(
            oauth_discovery,
            "discover_protected_resource",
            lambda *a, **k: {
                "resource": "https://other.example.com/mcp",
                "authorization_servers": ["https://auth.other.example.com"],
            },
        )

        def fake_discover_as(server_url, authorization_servers=None, timeout=10.0):
            seen_auth_servers.append(authorization_servers)
            return {
                "issuer": "https://api.example.com",
                "authorization_endpoint": "https://api.example.com/authorize",
                "token_endpoint": "https://api.example.com/token",
            }

        monkeypatch.setattr(
            oauth_discovery, "discover_authorization_server", fake_discover_as
        )
        meta = oauth_discovery.discover_oauth_metadata("https://api.example.com/mcp")
        assert seen_auth_servers == [None]
        assert meta["resource"] is None
        assert meta["issuer"] == "https://api.example.com"


class TestAuthorizationServerIssuerValidation:
    """RFC 8414 section 3.3 authorization-server metadata issuer validation."""

    def test_accepts_matching_issuer_and_propagates_rfc9207_flag(
        self, monkeypatch, public_dns
    ):
        from praisonaiagents.mcp import oauth_discovery

        def fake_get_json(url, timeout=10.0):
            if url == "https://api.example.com/.well-known/oauth-protected-resource":
                return {
                    "resource": "https://api.example.com/mcp",
                    "authorization_servers": ["https://auth.example.com/tenant1"],
                }
            if (
                url
                == "https://auth.example.com/.well-known/oauth-authorization-server/tenant1"
            ):
                return {
                    "issuer": "https://auth.example.com/tenant1",
                    "authorization_endpoint": "https://auth.example.com/tenant1/authorize",
                    "token_endpoint": "https://auth.example.com/tenant1/token",
                    "authorization_response_iss_parameter_supported": True,
                }
            raise RuntimeError("404")

        monkeypatch.setattr(oauth_discovery, "_get_json", fake_get_json)
        meta = oauth_discovery.discover_oauth_metadata("https://api.example.com/mcp")
        assert meta is not None
        assert meta["issuer"] == "https://auth.example.com/tenant1"
        assert meta["authorization_response_iss_parameter_supported"] is True
        assert meta["resource"] == "https://api.example.com/mcp"

    @pytest.mark.parametrize(
        "advertised_issuer",
        [
            None,
            "",
            "https://other.example.com",
            "http://auth.example.com",
            "https://auth.example.com:8443",
            "https://auth.example.com/other",
            "https://auth.example.com?x=1",
        ],
    )
    def test_rejects_mismatched_or_missing_issuer(
        self, monkeypatch, advertised_issuer
    ):
        from praisonaiagents.mcp import oauth_discovery

        def fake_get_json(url, timeout=10.0):
            doc = {
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
            }
            if advertised_issuer is not None:
                doc["issuer"] = advertised_issuer
            return doc

        monkeypatch.setattr(oauth_discovery, "_get_json", fake_get_json)
        result = oauth_discovery.discover_authorization_server(
            "https://api.example.com/mcp",
            authorization_servers=["https://auth.example.com"],
        )
        assert result is None


class TestCallbackIssuerValidation:
    """RFC 9207 authorization response iss parameter verification."""

    def _make_pending(self, metadata):
        from praisonaiagents.mcp.oauth_provider import OAuthPending

        return OAuthPending(
            auth_url="https://auth.example.com/authorize?state=st-1",
            state="st-1",
            code_verifier="v" * 43,
            redirect_uri="http://127.0.0.1:19876/mcp/oauth/callback",
            metadata=metadata,
            client_info={"client_id": "cid-1"},
        )

    def test_finish_auth_requires_matching_iss_when_supported(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        provider = MCPOAuthProvider(
            "srv", "https://api.example.com/mcp", storage=storage
        )
        monkeypatch.setattr(
            provider,
            "_exchange_code",
            lambda *a, **k: {"access_token": "tok-ok"},
        )
        pending = self._make_pending(
            {
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "authorization_response_iss_parameter_supported": True,
            }
        )

        with pytest.raises(ValueError, match="iss"):
            provider.finish_auth(pending, "code-1", state="st-1")

        with pytest.raises(ValueError, match="issuer"):
            provider.finish_auth(
                pending, "code-1", state="st-1", iss="https://other.example.com"
            )

        assert (
            provider.finish_auth(
                pending, "code-1", state="st-1", iss="https://auth.example.com"
            )
            == "tok-ok"
        )

    def test_finish_auth_verifies_iss_when_present_even_if_flag_false(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        provider = MCPOAuthProvider(
            "srv", "https://api.example.com/mcp", storage=storage
        )
        monkeypatch.setattr(
            provider,
            "_exchange_code",
            lambda *a, **k: {"access_token": "tok-ok"},
        )
        pending = self._make_pending(
            {
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "authorization_response_iss_parameter_supported": False,
            }
        )

        # Omitted iss is accepted when server did not advertise RFC 9207.
        assert provider.finish_auth(pending, "code-1", state="st-1") == "tok-ok"

        # Present iss must still match the expected issuer.
        with pytest.raises(ValueError, match="issuer"):
            provider.finish_auth(
                pending, "code-1", state="st-1", iss="https://other.example.com"
            )

        with pytest.raises(ValueError, match="issuer"):
            provider.finish_auth(pending, "code-1", state="st-1", iss="")

    def test_loopback_callback_server_validates_iss(self):
        from praisonaiagents.mcp.mcp_oauth_callback import (
            OAUTH_CALLBACK_PATH,
            OAuthCallbackHandler,
        )
        from praisonaiagents.mcp.oauth_provider import _make_callback_server

        handler = OAuthCallbackHandler()
        server = _make_callback_server(handler, 0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 1. Mismatched iss returns 400 and wakes waiter with ValueError.
            handler._register_waiter("st-bad")
            handler.set_expected_issuer(
                "st-bad", "https://auth.example.com", require_issuer=True
            )
            bad_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-bad&code=abc&iss=https://other.example.com"
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(bad_url, timeout=2)
            assert exc_info.value.code == 400
            with pytest.raises(ValueError, match="issuer"):
                handler.wait_for_callback("st-bad", timeout=0.5)

            # 2. Missing iss when required returns 400 and wakes waiter with ValueError.
            handler._register_waiter("st-miss")
            handler.set_expected_issuer(
                "st-miss", "https://auth.example.com", require_issuer=True
            )
            miss_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-miss&code=abc"
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(miss_url, timeout=2)
            assert exc_info.value.code == 400
            with pytest.raises(ValueError, match="iss"):
                handler.wait_for_callback("st-miss", timeout=0.5)

            # 3. Matching iss succeeds and records iss on handler.
            handler._register_waiter("st-good")
            handler.set_expected_issuer(
                "st-good", "https://auth.example.com", require_issuer=True
            )
            good_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-good&code=abc&iss=https://auth.example.com"
            )
            with urlopen(good_url, timeout=2) as resp:
                assert resp.status == 200
            assert handler.wait_for_callback("st-good", timeout=0.5) == "abc"
            assert handler.get_issuer("st-good") == "https://auth.example.com"
        finally:
            server.shutdown()
            server.server_close()

    def test_parse_manual_callback_validates_iss(self):
        from praisonaiagents.mcp.mcp_oauth_callback import parse_manual_callback

        url_ok = (
            "https://praison.ai/oauth-callback"
            "?code=c-1&state=s-1&iss=https://auth.example.com"
        )
        assert (
            parse_manual_callback(
                url_ok,
                expected_state="s-1",
                expected_issuer="https://auth.example.com",
                require_issuer=True,
            )
            == "c-1"
        )

        with pytest.raises(ValueError, match="issuer"):
            parse_manual_callback(
                "https://praison.ai/oauth-callback?code=c-1&state=s-1&iss=https://other.example.com",
                expected_state="s-1",
                expected_issuer="https://auth.example.com",
            )

        with pytest.raises(ValueError, match="iss"):
            parse_manual_callback(
                "https://praison.ai/oauth-callback?code=c-1&state=s-1",
                expected_state="s-1",
                expected_issuer="https://auth.example.com",
                require_issuer=True,
            )


class TestIssuerBoundClientSecret:
    """Pre-registered client_secret must only be sent to the bound issuer."""

    def test_exchange_code_refuses_mismatched_issuer_for_client_secret(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp import oauth_discovery
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        sent = []

        def fake_send(*args, **kwargs):
            sent.append((args, kwargs))
            raise AssertionError("network request must not be issued")

        monkeypatch.setattr(oauth_discovery, "_send", fake_send)

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        provider = MCPOAuthProvider(
            "srv", "https://api.example.com/mcp", storage=storage
        )

        metadata = {
            "issuer": "https://other-idp.example.com",
            "token_endpoint": "https://other-idp.example.com/token",
        }
        client_info = {
            "client_id": "cid-1",
            "client_secret": "top-secret",
            "issuer": "https://auth.example.com",
        }

        with pytest.raises(ValueError, match="issuer"):
            provider._exchange_code(metadata, client_info, "code-1", "v" * 43, 10.0)
        assert sent == []

    def test_exchange_code_refuses_unbound_secret_for_cross_origin_issuer(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp import oauth_discovery
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        sent = []
        monkeypatch.setattr(oauth_discovery, "_send", lambda *a, **k: sent.append(a))

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        provider = MCPOAuthProvider(
            "srv", "https://api.example.com/mcp", storage=storage
        )
        metadata = {
            "issuer": "https://external-idp.example.com",
            "token_endpoint": "https://external-idp.example.com/token",
        }
        client_info = {
            "client_id": "cid-1",
            "client_secret": "top-secret",
        }

        with pytest.raises(ValueError, match="issuer"):
            provider._exchange_code(metadata, client_info, "code-1", "v" * 43, 10.0)
        assert sent == []

    def test_exchange_code_allows_matching_bound_issuer_and_records_issuer(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp import oauth_discovery
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        sent = []

        class _FakeResp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"access_token": "tok-1", "refresh_token": "ref-1", "expires_in": 3600}

        def fake_send(method, url, timeout, data=None, headers=None):
            sent.append((url, dict(data or {})))
            return _FakeResp()

        monkeypatch.setattr(oauth_discovery, "_send", fake_send)

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        provider = MCPOAuthProvider(
            "srv",
            "https://api.example.com/mcp",
            storage=storage,
            expected_issuer="https://auth.example.com",
        )
        metadata = {
            "issuer": "https://auth.example.com",
            "token_endpoint": "https://auth.example.com/token",
        }
        client_info = {
            "client_id": "cid-1",
            "client_secret": "top-secret",
        }

        tokens = provider._exchange_code(metadata, client_info, "code-1", "v" * 43, 10.0)
        assert tokens["access_token"] == "tok-1"
        assert tokens["issuer"] == "https://auth.example.com"
        assert len(sent) == 1
        assert sent[0][1]["client_secret"] == "top-secret"

    def test_refresh_checks_issuer_before_sending_client_secret(
        self, tmp_path, monkeypatch
    ):
        from praisonaiagents.mcp import oauth_discovery
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        sent = []

        class _FakeResp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"access_token": "fresh-tok", "expires_in": 3600}

        def fake_send(method, url, timeout, data=None, headers=None):
            sent.append((url, dict(data or {})))
            return _FakeResp()

        monkeypatch.setattr(oauth_discovery, "_send", fake_send)

        url = "https://api.example.com/mcp"
        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        storage.set_client_info(
            "srv",
            {
                "client_id": "cid-1",
                "client_secret": "top-secret",
                "issuer": "https://auth.example.com",
            },
            server_url=url,
        )
        storage.set_tokens(
            "srv",
            {
                "access_token": "old-tok",
                "refresh_token": "ref-1",
                "token_endpoint": "https://other.example.com/token",
                "issuer": "https://other.example.com",
                "expires_at": time.time() - 10,
            },
            server_url=url,
        )

        provider = MCPOAuthProvider("srv", url, storage=storage)
        assert provider._try_refresh(storage.get_for_url("srv", url)) is False
        assert sent == []

        # Matching issuer succeeds and preserves issuer on refreshed tokens.
        storage.set_tokens(
            "srv",
            {
                "access_token": "old-tok",
                "refresh_token": "ref-1",
                "token_endpoint": "https://auth.example.com/token",
                "issuer": "https://auth.example.com",
                "expires_at": time.time() - 10,
            },
            server_url=url,
        )
        assert provider._try_refresh(storage.get_for_url("srv", url)) is True
        assert len(sent) == 1
        assert sent[0][1]["client_secret"] == "top-secret"
        assert (
            storage.get_for_url("srv", url)["tokens"]["issuer"]
            == "https://auth.example.com"
        )

    def test_http_stream_oauth_does_not_attach_bearer_to_foreign_origin(self, tmp_path):
        httpx = pytest.importorskip("httpx")
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.mcp_http_stream import _build_httpx_oauth

        url = "https://mcp.example.com/mcp"
        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        storage.set_tokens(
            "srv",
            {"access_token": "secret-bearer", "expires_at": time.time() + 3600},
            server_url=url,
        )

        auth = _build_httpx_oauth(url, options={"name": "srv", "auth_storage": storage})
        seen = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append((str(request.url), request.headers.get("Authorization")))
            return httpx.Response(200, json={"ok": True})

        async def run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(handler), auth=auth
            ) as client:
                await client.post("https://other.example.com/mcp", json={})

        asyncio.run(run())
        assert seen == [("https://other.example.com/mcp", None)]
