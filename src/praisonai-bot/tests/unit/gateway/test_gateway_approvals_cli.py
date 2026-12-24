"""The gateway HITL CLI uses the existing operator approval and pairing endpoints."""

import json
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import gateway as gw


@pytest.fixture
def gateway(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "tok-123")
    monkeypatch.delenv("GATEWAY_PORT", raising=False)
    state = SimpleNamespace(calls=[], response=None)

    class Connection:
        def __init__(self, host, port, timeout):
            self.address = (host, port)

        def request(self, method, path, data, headers):
            self.payload = json.loads(data) if data else None
            self.path = path
            state.calls.append((self.address, method, path, headers, self.payload))

        def getresponse(self):
            if state.response is not None:
                status, body = state.response
            elif self.path == "/api/approval/pending":
                status, body = 200, {"pending": [{
                    "request_id": "apr-ab12",
                    "tool_name": "lookup",
                    "agent_name": "a1",
                    "risk_level": "high",
                    "age_seconds": 3.0,
                    "arguments": {"record": "report-12"},
                }]}
            elif self.path == "/api/pairing/pending":
                status, body = 200, {"pending": [{
                    "channel_type": "telegram",
                    "channel_id": "7QX2K9MT",
                    "code": "ABCD2345",
                    "age_seconds": 4,
                }]}
            elif self.path == "/api/pairing/approve":
                if self.payload.get("code") == "bad":
                    status, body = 404, {"error": "Invalid or expired code"}
                else:
                    status, body = 200, {
                        "approved": True,
                        "channel": self.payload["channel"],
                        "code": self.payload["code"],
                    }
            elif self.path == "/api/pairing/revoke":
                status, body = 200, {
                    "revoked": True,
                    "channel": self.payload["channel"],
                    "user_id": self.payload["user_id"],
                }
            elif self.payload["request_id"] == "missing":
                status, body = 404, {"error": "Request not found"}
            else:
                status, body = 200, {
                    "resolved": True,
                    "request_id": self.payload["request_id"],
                    "approved": self.payload["approved"],
                }
            return SimpleNamespace(status=status, read=lambda: json.dumps(body).encode())

        def close(self):
            pass

    monkeypatch.setattr("http.client.HTTPConnection", Connection)
    return state


def test_list_uses_token_and_shows_arguments(gateway):
    result = CliRunner().invoke(gw.app, ["approvals", "list"])
    assert result.exit_code == 0, result.output
    assert "apr-ab12" in result.output and "lookup" in result.output
    assert '"record": "report-12"' in result.output
    address, method, path, headers, _ = gateway.calls[0]
    assert address == ("127.0.0.1", 8765)
    assert (method, path) == ("GET", "/api/approval/pending")
    assert headers["Authorization"] == "Bearer tok-123"


def test_approve_and_deny_post_resolution(gateway):
    runner = CliRunner()
    assert runner.invoke(gw.app, ["approvals", "approve", "apr-ab12", "--always"]).exit_code == 0
    assert runner.invoke(gw.app, ["approvals", "deny", "apr-ab12", "--reason", "no"]).exit_code == 0
    assert gateway.calls[0][4] == {
        "request_id": "apr-ab12", "approved": True, "reason": "", "allow_always": True,
    }
    assert gateway.calls[1][4] == {
        "request_id": "apr-ab12", "approved": False, "reason": "no", "allow_always": False,
    }
    assert all(call[1:3] == ("POST", "/api/approval/resolve") for call in gateway.calls)


def test_unknown_request_exits_nonzero(gateway):
    result = CliRunner().invoke(gw.app, ["approvals", "approve", "missing"])
    assert result.exit_code == 1
    assert "HTTP 404" in result.output


def test_token_not_sent_to_non_loopback_host(gateway):
    gateway.response = 401, {"error": "Authentication required"}
    result = CliRunner().invoke(gw.app, ["approvals", "list", "--host", "gateway.example"])
    assert "Authorization" not in gateway.calls[0][3]
    assert result.exit_code == 1
    assert "Run the command on the gateway host" in result.output


def test_ipv6_loopback_with_explicit_port(gateway):
    result = CliRunner().invoke(gw.app, ["approvals", "list", "--host", "::1", "--port", "8899"])
    assert result.exit_code == 0
    assert gateway.calls[0][0] == ("::1", 8899)
    assert gateway.calls[0][3]["Authorization"] == "Bearer tok-123"


def test_redirect_is_reported_without_another_request(gateway):
    gateway.response = 302, {}
    result = CliRunner().invoke(gw.app, ["approvals", "list"])
    assert result.exit_code == 1
    assert "HTTP 302" in result.output
    assert len(gateway.calls) == 1


def test_approve_exits_nonzero_unless_gateway_confirms_the_decision(gateway):
    gateway.response = 200, {"resolved": True, "request_id": "another", "approved": True}
    result = CliRunner().invoke(gw.app, ["approvals", "approve", "apr-ab12"])
    assert result.exit_code == 1
    assert "did not confirm" in result.output


@pytest.mark.parametrize("response", [[], {}, {"pending": [False]}])
def test_list_rejects_invalid_response(gateway, response):
    gateway.response = 200, response
    result = CliRunner().invoke(gw.app, ["approvals", "list"])
    assert result.exit_code == 1
    assert "invalid" in result.output


def test_pair_list_uses_token_and_shows_pending(gateway):
    result = CliRunner().invoke(gw.app, ["pair", "list"])
    assert result.exit_code == 0, result.output
    assert "telegram" in result.output and "7QX2K9MT" in result.output
    address, method, path, headers, _ = gateway.calls[0]
    assert address == ("127.0.0.1", 8765)
    assert (method, path) == ("GET", "/api/pairing/pending")
    assert headers["Authorization"] == "Bearer tok-123"


def test_pair_list_never_shows_code_hash_as_code(gateway):
    """Cross-process pending codes carry only a hash; never print it as a code."""
    gateway.response = 200, {"pending": [{
        "channel_type": "telegram",
        "channel_id": "7QX2K9MT",
        "code": None,
        "code_hash": "deadbeefcafebabe",
        "age_seconds": 4,
    }]}
    result = CliRunner().invoke(gw.app, ["pair", "list"])
    assert result.exit_code == 0, result.output
    assert "deadbeefcafebabe" not in result.output
    assert "<unavailable>" in result.output
    assert "enter the code shown in chat" in result.output


def test_pair_approve_and_revoke_post(gateway):
    runner = CliRunner()
    assert runner.invoke(
        gw.app, ["pair", "approve", "telegram", "ABCD2345"]
    ).exit_code == 0
    assert runner.invoke(
        gw.app, ["pair", "revoke", "telegram", "7QX2K9MT"]
    ).exit_code == 0
    assert gateway.calls[0][1:3] == ("POST", "/api/pairing/approve")
    assert gateway.calls[0][4] == {"channel": "telegram", "code": "ABCD2345"}
    assert gateway.calls[1][1:3] == ("POST", "/api/pairing/revoke")
    assert gateway.calls[1][4] == {"channel": "telegram", "user_id": "7QX2K9MT"}


def test_pair_invalid_code_exits_nonzero(gateway):
    result = CliRunner().invoke(
        gw.app, ["pair", "approve", "telegram", "bad"]
    )
    assert result.exit_code == 1
    assert "HTTP 404" in result.output


def test_pair_rejects_invalid_pending_response(gateway):
    gateway.response = 200, {"pending": [False]}
    result = CliRunner().invoke(gw.app, ["pair", "list"])
    assert result.exit_code == 1
    assert "invalid" in result.output
