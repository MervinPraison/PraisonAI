"""``praisonai gateway approvals`` drives the existing /api/approval/* routes."""

from __future__ import annotations

import io
import json
import urllib.error

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import gateway as gw


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "tok-123")
    monkeypatch.delenv("GATEWAY_PORT", raising=False)

    def fake_urlopen(req, timeout=None):
        body = json.loads(req.data.decode()) if req.data else None
        seen.append((req.full_url, req.get_header("Authorization"), body))
        if req.full_url.endswith("/api/approval/pending"):
            payload = {"pending": [{"request_id": "apr-ab12", "tool_name": "shell_exec",
                                    "agent_name": "a1", "risk_level": "high",
                                    "age_seconds": 3.0}]}
        elif body and body["request_id"] == "missing":
            raise urllib.error.HTTPError(
                req.full_url, 404, "nf", {}, io.BytesIO(b'{"error": "Request not found"}')
            )
        else:
            payload = {"resolved": True}
        return _Resp(json.dumps(payload).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    return seen


def test_list_uses_token_and_prints_pending(calls):
    result = CliRunner().invoke(gw.app, ["approvals", "list"])
    assert result.exit_code == 0, result.output
    assert "apr-ab12" in result.output and "shell_exec" in result.output
    url, auth, _ = calls[0]
    assert url == "http://127.0.0.1:8765/api/approval/pending"
    assert auth == "Bearer tok-123"


def test_approve_and_deny_post_resolution(calls):
    runner = CliRunner()
    assert runner.invoke(gw.app, ["approvals", "approve", "apr-ab12", "--always"]).exit_code == 0
    assert runner.invoke(gw.app, ["approvals", "deny", "apr-ab12", "--reason", "no"]).exit_code == 0
    assert calls[0][2] == {"request_id": "apr-ab12", "approved": True, "reason": "", "allow_always": True}
    assert calls[1][2] == {"request_id": "apr-ab12", "approved": False, "reason": "no", "allow_always": False}
    assert all(c[0].endswith("/api/approval/resolve") for c in calls)


def test_unknown_request_exits_nonzero(calls):
    result = CliRunner().invoke(gw.app, ["approvals", "approve", "missing"])
    assert result.exit_code == 1
    assert "HTTP 404" in result.output


def test_token_not_sent_to_non_loopback_host(calls):
    CliRunner().invoke(gw.app, ["approvals", "list", "--host", "10.0.0.5"])
    assert calls[0][1] is None
