"""Unit tests for tool-call secret redaction in db/adapter.py and security/audit.py (#7282)."""

import json
from types import SimpleNamespace

from praisonai.db.adapter import PraisonAIDB
from praisonai.security.audit import _REDACTED, AuditLogHook


def test_db_adapter_redacts_tool_args_and_result_and_caps_size():
    db = PraisonAIDB(max_tool_result_chars=60)
    raw_args = {
        "url": "https://example.com/api",
        "headers": {"Authorization": "Bearer secret-jwt", "x-api-key": "sk-1234"},
        "token": "tok-xyz",
    }
    raw_result = {"status": "ok", "access_token": "acc-999", "payload": "x" * 200}

    serialized = json.loads(db._serialize_tool_call("http_client.post", raw_args, raw_result))
    assert serialized["args"]["url"] == "https://example.com/api"
    assert serialized["args"]["headers"]["Authorization"] == _REDACTED
    assert serialized["args"]["headers"]["x-api-key"] == _REDACTED
    assert serialized["args"]["token"] == _REDACTED
    assert "secret-jwt" not in serialized["args"]["headers"]["Authorization"]
    assert "acc-999" not in serialized["result"]
    assert _REDACTED in serialized["result"]
    assert serialized["result"].endswith("...[truncated]")
    assert len(serialized["result"]) == 60 + len("...[truncated]")


def test_audit_hook_redacts_tool_output(tmp_path):
    log_path = tmp_path / "audit.jsonl"
    hook = AuditLogHook(log_path=str(log_path), include_output=True, max_output_chars=500)
    fn = hook.create_after_tool_hook()
    fn(
        SimpleNamespace(
            session_id="s1",
            agent_name="agent1",
            tool_name="fetch_secret",
            tool_input={"api_key": "sk-input", "query": "hello"},
            tool_output={"token": "tok-output", "ok": True},
            execution_time_ms=12.0,
            tool_error=None,
        )
    )
    entry = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert entry["tool_input"]["api_key"] == _REDACTED
    assert entry["tool_input"]["query"] == "hello"
    out = json.loads(entry["tool_output"])
    assert out["token"] == _REDACTED
    assert out["ok"] is True
