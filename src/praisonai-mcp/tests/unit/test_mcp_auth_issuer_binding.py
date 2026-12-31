"""Unit tests for issuer binding and callback iss checks in `praisonai mcp auth`."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def test_configured_issuer_is_forwarded_to_storage_and_provider(tmp_path):
    from praisonai_mcp.cli.commands import mcp as mcp_cli
    from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage

    storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
    oauth_cfg = SimpleNamespace(
        client_id="prereg-id",
        client_secret="prereg-secret",
        issuer="https://auth.example.com",
        scopes=["read"],
    )
    remote = SimpleNamespace(url="https://srv.example/mcp", oauth=oauth_cfg)

    loader = MagicMock()
    config = MagicMock()
    config.mcp.servers = {"srv": remote}
    loader.load.return_value = config

    schema = MagicMock()
    schema.MCPRemoteConfig = type(remote)

    provider = MagicMock()
    provider.ensure_authenticated.return_value = "tok-1"
    provider_cls = MagicMock(return_value=provider)

    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_config_loader", return_value=loader), \
         patch.object(mcp_cli, "get_output_controller", return_value=MagicMock(is_json_mode=False)), \
         patch.object(mcp_cli, "configuration_schema", return_value=schema), \
         patch("praisonaiagents.mcp.MCPAuthStorage", return_value=storage), \
         patch("praisonaiagents.mcp.oauth_provider.MCPOAuthProvider", provider_cls):
        mcp_cli.mcp_auth("srv", timeout=5.0)

    entry = storage.get_for_url("srv", "https://srv.example/mcp")
    assert entry is not None
    assert entry["client_info"]["issuer"] == "https://auth.example.com"
    assert provider_cls.call_args.kwargs["expected_issuer"] == "https://auth.example.com"


def test_manual_mode_forwards_callback_iss_to_finish_auth(tmp_path):
    from praisonai_code.cli.configuration.schema import MCPRemoteConfig
    from praisonai_mcp.cli.commands import mcp as mcp_cli
    from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage
    from praisonaiagents.mcp.oauth_provider import OAuthPending

    storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
    remote = MCPRemoteConfig(url="https://srv.example/mcp")
    pending = OAuthPending(
        auth_url="https://auth.example/authorize?state=st-1",
        state="st-1",
        code_verifier="verifier-xyz",
        redirect_uri="https://praison.ai/oauth-callback",
        metadata={
            "issuer": "https://auth.example",
            "token_endpoint": "https://auth.example/token",
            "authorization_response_iss_parameter_supported": True,
        },
        client_info={"client_id": "cid-1"},
    )
    provider = MagicMock()
    provider.get_valid_token.return_value = None
    provider.begin_auth.return_value = pending
    provider.finish_auth.return_value = "real-token"

    loader = MagicMock()
    config = MagicMock()
    config.mcp.servers = {"srv": remote}
    loader.load.return_value = config
    schema = MagicMock()
    schema.MCPRemoteConfig = type(remote)

    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_config_loader", return_value=loader), \
         patch.object(mcp_cli, "get_output_controller", return_value=MagicMock(is_json_mode=False)), \
         patch.object(mcp_cli, "configuration_schema", return_value=schema), \
         patch("praisonaiagents.mcp.MCPAuthStorage", return_value=storage), \
         patch("praisonaiagents.mcp.oauth_provider.MCPOAuthProvider", return_value=provider), \
         patch.object(
             mcp_cli.typer,
             "prompt",
             return_value="https://praison.ai/oauth-callback?code=c-9&state=st-1&iss=https://auth.example",
         ):
        mcp_cli.mcp_auth(
            "srv",
            timeout=15.0,
            manual=True,
            redirect_uri="https://praison.ai/oauth-callback",
        )

    provider.finish_auth.assert_called_once_with(
        pending,
        "c-9",
        state="st-1",
        timeout=15.0,
        iss="https://auth.example",
    )


def test_mcp_logout_removes_client_info_only_entry_without_tokens(tmp_path):
    """Logout must clear stale client metadata even when sign-in failed before saving tokens."""
    from praisonai_mcp.cli.commands import mcp as mcp_cli
    from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage

    storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
    storage.set_client_info(
        "srv",
        {"client_id": "prereg-id", "issuer": "https://old-issuer.example"},
        server_url="https://srv.example/mcp",
    )
    assert storage.get("srv") is not None
    assert "tokens" not in storage.get("srv")

    output = MagicMock(is_json_mode=False)
    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_output_controller", return_value=output), \
         patch("praisonaiagents.mcp.MCPAuthStorage", return_value=storage):
        mcp_cli.mcp_logout("srv", confirm=True)

    assert storage.get("srv") is None
    output.print_success.assert_called_once()
    output.print_info.assert_not_called()

    # Subsequent auth with a changed oauth.issuer now persists the updated issuer
    oauth_cfg = SimpleNamespace(
        client_id="prereg-id",
        client_secret="prereg-secret",
        issuer="https://new-issuer.example",
        scopes=["read"],
    )
    remote = SimpleNamespace(url="https://srv.example/mcp", oauth=oauth_cfg)
    loader = MagicMock()
    loader.load.return_value = SimpleNamespace(mcp=SimpleNamespace(servers={"srv": remote}))
    schema = MagicMock()
    schema.MCPRemoteConfig = type(remote)
    provider = MagicMock()
    provider.ensure_authenticated.return_value = "tok-new"

    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_config_loader", return_value=loader), \
         patch.object(mcp_cli, "get_output_controller", return_value=MagicMock(is_json_mode=False)), \
         patch.object(mcp_cli, "configuration_schema", return_value=schema), \
         patch("praisonaiagents.mcp.MCPAuthStorage", return_value=storage), \
         patch("praisonaiagents.mcp.oauth_provider.MCPOAuthProvider", return_value=provider):
        mcp_cli.mcp_auth("srv", timeout=5.0)

    entry = storage.get_for_url("srv", "https://srv.example/mcp")
    assert entry is not None
    assert entry["client_info"]["issuer"] == "https://new-issuer.example"


def test_mcp_logout_no_entry_reports_no_credentials(tmp_path):
    from praisonai_mcp.cli.commands import mcp as mcp_cli
    from praisonaiagents.mcp.mcp_auth_storage import MCPAuthStorage

    storage = MCPAuthStorage(filepath=str(tmp_path / "auth.json"))
    output = MagicMock(is_json_mode=False)
    with patch.object(mcp_cli, "_require_code", lambda: None), \
         patch.object(mcp_cli, "get_output_controller", return_value=output), \
         patch("praisonaiagents.mcp.MCPAuthStorage", return_value=storage):
        mcp_cli.mcp_logout("missing", confirm=True)

    output.print_info.assert_called_once_with("No credentials stored for: missing")
    output.print_success.assert_not_called()
