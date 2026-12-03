"""Unit tests for two-phase MCP OAuth, error fast-fail, manual callback parsing, and CIMD."""

from __future__ import annotations

import asyncio
import threading
import time
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen
from urllib.error import HTTPError

import pytest


METADATA_DCR = {
    "authorization_endpoint": "https://auth.example.com/authorize",
    "token_endpoint": "https://auth.example.com/token",
    "registration_endpoint": "https://auth.example.com/register",
    "scopes_supported": ["read", "write"],
    "resource": "https://mcp.example.com/mcp",
}

METADATA_NO_DCR = {
    "authorization_endpoint": "https://auth.example.com/authorize",
    "token_endpoint": "https://auth.example.com/token",
}


class TestCallbackErrorAndManualParsing:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("async_wait", [False, True], ids=["sync", "async"])
    async def test_denial_during_initial_code_lookup_is_delivered(self, monkeypatch, async_wait):
        from praisonaiagents.mcp.mcp_oauth_callback import OAuthCallbackHandler

        handler = OAuthCallbackHandler()
        get_code = handler.get_code

        def receive_denial_after_lookup(state):
            code = get_code(state)
            handler.receive_error(state, "access_denied")
            return code

        monkeypatch.setattr(handler, "get_code", receive_denial_after_lookup)

        with pytest.raises(RuntimeError, match="access_denied"):
            if async_wait:
                await handler.async_wait_for_callback("st-early", timeout=0)
            else:
                handler.wait_for_callback("st-early", timeout=0)

    def test_receive_error_wakes_wait_immediately(self):
        from praisonaiagents.mcp.mcp_oauth_callback import OAuthCallbackHandler

        handler = OAuthCallbackHandler()

        def deny():
            time.sleep(0.03)
            handler.receive_error("st-1", "access_denied", "User cancelled")

        t = threading.Thread(target=deny)
        t.start()
        start = time.monotonic()
        with pytest.raises(RuntimeError, match="access_denied: User cancelled"):
            handler.wait_for_callback("st-1", timeout=5.0)
        elapsed = time.monotonic() - start
        t.join(timeout=2)
        assert elapsed < 1.0

        handler.clear_state("st-1")
        assert handler.get_error("st-1") is None

    @pytest.mark.asyncio
    async def test_async_receive_error_wakes_immediately(self):
        from praisonaiagents.mcp.mcp_oauth_callback import OAuthCallbackHandler

        handler = OAuthCallbackHandler()

        async def deny():
            await asyncio.sleep(0.03)
            handler.receive_error("st-2", "access_denied")

        task = asyncio.create_task(deny())
        with pytest.raises(RuntimeError, match="access_denied"):
            await handler.async_wait_for_callback("st-2", timeout=5.0)
        await task

    def test_loopback_server_fast_fails_on_error_and_escapes_html(self):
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
            # 1. Error callback returns 400 HTML with escaped payload and wakes waiter.
            err_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-err&error=access_denied&error_description=%3Cscript%3Ex%3C/script%3E"
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(err_url, timeout=2)
            assert exc_info.value.code == 400
            body = exc_info.value.read().decode("utf-8")
            assert "<script>" not in body
            assert "&lt;script&gt;" in body
            with pytest.raises(RuntimeError, match="access_denied"):
                handler.wait_for_callback("st-err", timeout=0.5)

            # 2. Success callback returns 200 HTML and delivers code.
            handler._register_waiter("st-ok")
            ok_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-ok&code=abc123"
            )
            with urlopen(ok_url, timeout=2) as resp:
                assert resp.status == 200
                assert "text/html" in resp.headers.get("Content-Type", "")
                assert "Authentication complete" in resp.read().decode("utf-8")
            assert handler.wait_for_callback("st-ok", timeout=0.5) == "abc123"

            # 3. Callback for a state nobody waits on must not claim success.
            stale_url = (
                f"http://127.0.0.1:{port}{OAUTH_CALLBACK_PATH}"
                "?state=st-stale&code=zzz"
            )
            with pytest.raises(HTTPError) as exc_info:
                urlopen(stale_url, timeout=2)
            assert exc_info.value.code == 409
            body = exc_info.value.read().decode("utf-8")
            assert "Authentication complete" not in body
            assert "praisonai mcp auth" in body
        finally:
            server.shutdown()
            server.server_close()

    def test_parse_manual_callback_variants(self):
        from praisonaiagents.mcp.mcp_oauth_callback import parse_manual_callback

        # Bare code (and quoted)
        assert parse_manual_callback("0c2fb460bbe2d454") == "0c2fb460bbe2d454"
        assert parse_manual_callback("  'code-xyz'  ") == "code-xyz"

        # Full hosted callback URL with matching state
        hosted = "https://praison.ai/oauth-callback?code=c-123&state=s-ok"
        assert parse_manual_callback(hosted, expected_state="s-ok") == "c-123"

        # Loopback callback URL with matching state
        loopback = "http://127.0.0.1:19876/mcp/oauth/callback?code=c-456&state=s-ok"
        assert parse_manual_callback(loopback, expected_state="s-ok") == "c-456"

        # State mismatch
        with pytest.raises(ValueError, match="state mismatch"):
            parse_manual_callback(hosted, expected_state="s-wrong")

        # OAuth error URL
        with pytest.raises(RuntimeError, match="access_denied"):
            parse_manual_callback(
                "https://praison.ai/oauth-callback?error=access_denied&error_description=nope"
            )

        # Missing code or empty input
        with pytest.raises(ValueError, match="authorization code"):
            parse_manual_callback("https://praison.ai/oauth-callback?state=s-ok")
        with pytest.raises(ValueError, match="Empty"):
            parse_manual_callback("   ")


class TestTwoPhaseOAuthAndCIMD:
    def test_begin_and_finish_auth_with_custom_redirect_uri(self, tmp_path, monkeypatch):
        from praisonaiagents.mcp import oauth_discovery, oauth_registration
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        registered = []
        exchanged = []

        monkeypatch.setattr(
            oauth_discovery, "discover_oauth_metadata", lambda *a, **kw: dict(METADATA_DCR)
        )

        def fake_register(endpoint, redirect_uris, scope=None, timeout=10.0):
            registered.append(list(redirect_uris))
            return {"client_id": f"cid-{len(registered)}", "redirect_uris": list(redirect_uris)}

        monkeypatch.setattr(oauth_registration, "register_client", fake_register)

        class _FakeResp:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return {"access_token": "tok-live", "expires_in": 3600}

        def fake_send(method, url, timeout, data=None, headers=None):
            exchanged.append(dict(data or {}))
            return _FakeResp()

        monkeypatch.setattr(oauth_discovery, "_send", fake_send)

        hosted = "https://praison.ai/oauth-callback"
        provider = MCPOAuthProvider(
            "linear",
            "https://mcp.linear.app/mcp",
            storage=storage,
            redirect_uri=hosted,
        )

        pending = provider.begin_auth()
        q = parse_qs(urlparse(pending.auth_url).query)
        assert q["redirect_uri"] == [hosted]
        assert q["client_id"] == ["cid-1"]
        assert q["code_challenge_method"] == ["S256"]
        assert registered == [[hosted]]

        # Reject wrong state
        with pytest.raises(ValueError, match="state mismatch"):
            provider.finish_auth(pending, "the-code", state="wrong-state")

        # Complete with matching state
        token = provider.finish_auth(pending, "the-code", state=pending.state)
        assert token == "tok-live"
        assert exchanged[0]["redirect_uri"] == hosted
        assert exchanged[0]["code"] == "the-code"
        assert exchanged[0]["code_verifier"] == pending.code_verifier
        assert provider.get_valid_token() == "tok-live"

    def test_cached_dcr_client_reregisters_when_redirect_uri_changes(self, tmp_path, monkeypatch):
        from praisonaiagents.mcp import oauth_discovery, oauth_registration
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        registered = []

        monkeypatch.setattr(
            oauth_discovery, "discover_oauth_metadata", lambda *a, **kw: dict(METADATA_DCR)
        )

        def fake_register(endpoint, redirect_uris, scope=None, timeout=10.0):
            registered.append(list(redirect_uris))
            return {"client_id": f"cid-{len(registered)}", "redirect_uris": list(redirect_uris)}

        monkeypatch.setattr(oauth_registration, "register_client", fake_register)

        provider = MCPOAuthProvider("linear", "https://mcp.linear.app/mcp", storage=storage)
        p1 = provider.begin_auth(redirect_uri="http://127.0.0.1:19876/mcp/oauth/callback")
        assert p1.client_info["client_id"] == "cid-1"

        # Same redirect_uri reuses cached client without re-registering.
        p2 = provider.begin_auth(redirect_uri="http://127.0.0.1:19876/mcp/oauth/callback")
        assert p2.client_info["client_id"] == "cid-1"
        assert len(registered) == 1

        # Different redirect_uri (e.g. PraisonAIUI web callback) re-registers cleanly.
        p3 = provider.begin_auth(redirect_uri="http://127.0.0.1:8000/api/mcp/oauth/callback")
        assert p3.client_info["client_id"] == "cid-2"
        assert len(registered) == 2

    def test_cimd_fallback_when_no_registration_endpoint(self, tmp_path, monkeypatch):
        from praisonaiagents.mcp import oauth_discovery
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
        from praisonaiagents.mcp.oauth_provider import MCPOAuthProvider

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        monkeypatch.setattr(
            oauth_discovery, "discover_oauth_metadata", lambda *a, **kw: dict(METADATA_NO_DCR)
        )

        cimd_url = "https://praison.ai/oauth/client-metadata.json"
        provider = MCPOAuthProvider(
            "github",
            "https://api.githubcopilot.com/mcp/",
            storage=storage,
            client_metadata_url=cimd_url,
        )
        pending = provider.begin_auth()
        assert pending.client_info["client_id"] == cimd_url

        # Non-HTTPS metadata URL must be rejected.
        bad = MCPOAuthProvider(
            "github-bad",
            "https://api.githubcopilot.com/mcp/",
            storage=storage,
            client_metadata_url="http://insecure.example/meta.json",
        )
        with pytest.raises(RuntimeError, match="no registration_endpoint"):
            bad.begin_auth()

    def test_callback_timeout_is_honored(self, tmp_path, monkeypatch):
        from praisonaiagents.mcp import oauth_provider
        from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage

        seen_timeouts = []

        class _FakeHandler:
            def _register_waiter(self, state):
                pass

            def wait_for_callback(self, state, timeout=300.0):
                seen_timeouts.append(timeout)
                return "code-1"

            def clear_state(self, state):
                pass

        monkeypatch.setattr(oauth_provider, "_acquire_callback", lambda: _FakeHandler())
        monkeypatch.setattr(oauth_provider, "_release_callback", lambda: None)
        monkeypatch.setattr(oauth_provider.webbrowser, "open", lambda url: True)
        monkeypatch.setattr(
            oauth_provider.MCPOAuthProvider,
            "_exchange_code",
            lambda self, m, c, code, v, timeout: {"access_token": "tok"},
        )

        storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
        p = oauth_provider.MCPOAuthProvider("srv", "https://srv.example/mcp", storage=storage)
        assert p._run_pkce_flow(METADATA_NO_DCR, {"client_id": "c"}, None, timeout=10.0, callback_timeout=42.0) == "tok"
        assert seen_timeouts == [42.0]
