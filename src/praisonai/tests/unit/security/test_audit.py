"""
TDD tests for praisonai.security.audit module.

Tests cover:
- AuditLogHook construction and configuration
- JSONL log file writing
- Log rotation / size limits
- enable_audit_log() convenience function
"""
import json
import os
import pytest
import tempfile


class TestAuditLogHook:
    def _make(self, log_path=None):
        from praisonai.security.audit import AuditLogHook
        if log_path is None:
            tmp = tempfile.mktemp(suffix=".jsonl")
            log_path = tmp
        return AuditLogHook(log_path=log_path), log_path

    def test_construction(self):
        hook, _ = self._make()
        assert hook is not None

    def test_create_hook_returns_callable(self):
        hook, _ = self._make()
        fn = hook.create_after_tool_hook()
        assert callable(fn)

    def test_logs_tool_call_to_file(self):
        from praisonaiagents.hooks import AfterToolInput
        hook, log_path = self._make()
        fn = hook.create_after_tool_hook()

        data = AfterToolInput(
            session_id="sess-1",
            cwd="/tmp",
            event_name="after_tool",
            timestamp="1000.0",
            agent_name="test-agent",
            tool_name="web_search",
            tool_input={"query": "hello"},
            tool_output="some results",
            execution_time_ms=42.0,
        )
        fn(data)

        assert os.path.exists(log_path)
        with open(log_path) as f:
            entry = json.loads(f.readline())
        assert entry["tool_name"] == "web_search"
        assert entry["agent_name"] == "test-agent"
        assert entry["session_id"] == "sess-1"
        assert "timestamp" in entry
        os.unlink(log_path)

    def test_multiple_calls_append_lines(self):
        from praisonaiagents.hooks import AfterToolInput
        hook, log_path = self._make()
        fn = hook.create_after_tool_hook()

        for i in range(3):
            data = AfterToolInput(
                session_id=f"sess-{i}",
                cwd="/tmp",
                event_name="after_tool",
                timestamp="0",
                agent_name="agent",
                tool_name=f"tool_{i}",
                tool_input={},
                tool_output=None,
                execution_time_ms=1.0,
            )
            fn(data)

        with open(log_path) as f:
            lines = [l for l in f.readlines() if l.strip()]
        assert len(lines) == 3
        os.unlink(log_path)

    @pytest.mark.parametrize("encoded", [False, True])
    def test_tool_output_redacted_before_truncation(self, tmp_path, encoded):
        from praisonai.security.audit import AuditLogHook
        from praisonaiagents.hooks import AfterToolInput

        log_path = tmp_path / "audit.jsonl"
        hook = AuditLogHook(log_path=str(log_path), include_output=True, max_output_chars=55)
        output = {"token": "fixture-private-value", "status": "ok", "data": "x" * 100}
        hook.create_after_tool_hook()(AfterToolInput(
            session_id="s", cwd=str(tmp_path), event_name="after_tool", timestamp="0",
            agent_name="a", tool_name="tool", tool_input={}, execution_time_ms=1.0,
            tool_output=json.dumps(output) if encoded else output,
        ))
        hook.close()

        logged = json.loads(log_path.read_text())["tool_output"]
        assert "***REDACTED***" in logged
        assert "fixture-private-value" not in logged
        assert "status" in logged
        assert len(logged) == 55

    def test_the_error_of_a_tool_is_redacted_like_its_output(self, tmp_path):
        from praisonai.security.audit import AuditLogHook
        from praisonaiagents.hooks import AfterToolInput

        key = "sk-proj-" + "a1B2" * 10
        log_path = tmp_path / "audit.jsonl"
        hook = AuditLogHook(log_path=str(log_path))
        for error in (f"401 for key {key}", "login failed password=fixture-private-value", None):
            hook.create_after_tool_hook()(AfterToolInput(
                session_id="s", cwd=str(tmp_path), event_name="after_tool", timestamp="0",
                agent_name="a", tool_name="tool", tool_input={}, execution_time_ms=1.0, tool_error=error))
        hook.close()

        first, second, third = (json.loads(line)["error"] for line in log_path.read_text().splitlines())
        assert key not in first and first.startswith("401 for key ")
        assert "fixture-private-value" not in second and second.startswith("login failed password=")
        assert third is None

    @pytest.mark.parametrize("encoded", [False, True])
    def test_audit_formats_custom_redactor_result(self, tmp_path, encoded):
        from praisonai.security.audit import AuditLogHook
        from praisonaiagents.hooks import AfterToolInput

        def select_fields(value):
            value.pop("internal", None)
            return value

        log_path = tmp_path / "audit.jsonl"
        hook = AuditLogHook(str(log_path), include_output=True, redactor=select_fields)
        output = {"internal": "omit-from-audit", "status": "ok"}
        hook.create_after_tool_hook()(AfterToolInput(
            session_id="s", cwd=str(tmp_path), event_name="after_tool", timestamp="0",
            agent_name="a", tool_name="tool", tool_input={}, execution_time_ms=1.0,
            tool_output=json.dumps(output) if encoded else output,
        ))
        hook.close()

        logged = json.loads(log_path.read_text())["tool_output"]
        assert "omit-from-audit" not in logged
        assert "status" in logged
        assert output == {"internal": "omit-from-audit", "status": "ok"}

    def test_log_entry_has_required_fields(self):
        from praisonaiagents.hooks import AfterToolInput
        hook, log_path = self._make()
        fn = hook.create_after_tool_hook()

        data = AfterToolInput(
            session_id="s",
            cwd="/tmp",
            event_name="after_tool",
            timestamp="0",
            agent_name="a",
            tool_name="write_file",
            tool_input={"path": "/tmp/x.txt"},
            tool_output="ok",
            execution_time_ms=5.0,
        )
        fn(data)

        with open(log_path) as f:
            entry = json.loads(f.readline())

        required_fields = ["timestamp", "session_id", "agent_name", "tool_name",
                           "tool_input", "execution_time_ms"]
        for field in required_fields:
            assert field in entry, f"Missing field: {field}"
        os.unlink(log_path)


class TestEnableAuditLog:
    def test_enable_returns_hook_ids(self):
        from praisonai.security import enable_audit_log
        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
            log_path = f.name
        ids = enable_audit_log(log_path=log_path)
        assert ids is not None
        os.unlink(log_path)

    def test_enable_with_default_path(self):
        """enable_audit_log() without args should not raise."""
        from praisonai.security import enable_audit_log
        ids = enable_audit_log()
        assert ids is not None


class TestAuditLogProcessSafety:
    """Appends must hold an exclusive file lock so multi-worker hosts sharing
    one audit file never interleave/tear JSONL lines (issue #6371)."""

    def test_write_holds_exclusive_file_lock(self, tmp_path, monkeypatch):
        from praisonai.security import audit as audit_mod
        if audit_mod.fcntl is None:
            pytest.skip("fcntl not available on this platform")

        calls = []
        real_flock = audit_mod.fcntl.flock

        def spy(fd, op):
            # Record on-disk size at each lock transition: proves the entry is
            # written while LOCK_EX is held, not before/after it.
            calls.append((op, os.fstat(fd).st_size))
            return real_flock(fd, op)

        monkeypatch.setattr(audit_mod.fcntl, "flock", spy)
        log_path = str(tmp_path / "audit.jsonl")
        hook = audit_mod.AuditLogHook(log_path=log_path)
        hook._write({"tool_name": "x", "payload": "y" * 10000})
        hook.close()

        assert [op for op, _ in calls] == [audit_mod.fcntl.LOCK_EX, audit_mod.fcntl.LOCK_UN]
        assert calls[0][1] == 0          # nothing written before locking
        assert calls[1][1] > 10000       # full entry flushed before unlocking
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["payload"] == "y" * 10000

    def test_forked_process_reopens_inherited_handle(self, tmp_path, monkeypatch):
        """flock is per open file description; a forked worker must not reuse
        the parent's handle or the lock would not exclude the parent."""
        from praisonai.security import audit as audit_mod
        log_path = str(tmp_path / "audit.jsonl")
        hook = audit_mod.AuditLogHook(log_path=log_path)
        hook._write({"n": 1})
        parent_fh = hook._fh

        real_pid = os.getpid()
        monkeypatch.setattr(audit_mod.os, "getpid", lambda: real_pid + 1)
        hook._write({"n": 2})

        assert hook._fh is not parent_fh
        assert parent_fh.closed
        hook.close()
        with open(log_path) as f:
            assert [json.loads(l)["n"] for l in f] == [1, 2]


def test_filtered_mapping_keys_preserve_entries_with_bounded_lookups():
    from praisonai.security.audit import _default_redactor

    class CountedDict(dict):
        lookups = 0

        def __contains__(self, key):
            self.lookups += 1
            return super().__contains__(key)

    records = CountedDict({"filtered": "reserved", "filtered_2": "also reserved"})
    records.update({f"raw-{number}": number for number in range(100)})

    def filter_key(text):
        return "filtered" if text.startswith("raw-") else text

    result = _default_redactor(records, redact_text=filter_key)
    assert result["filtered"] == "reserved"
    assert result["filtered_2"] == "also reserved"
    assert list(result.values())[2:] == list(range(100))
    assert records.lookups <= 4 * len(records)


def _logged(tmp_path, **fields):
    from praisonai.security.audit import AuditLogHook
    from praisonaiagents.hooks import AfterToolInput

    options = {name: fields.pop(name) for name in ("redactor", "sensitive_keys") if name in fields}
    hook = AuditLogHook(str(tmp_path / "audit.jsonl"), **options)
    hook.create_after_tool_hook()(AfterToolInput(**{
        "session_id": "s", "cwd": "/tmp", "event_name": "after_tool", "timestamp": "0", "agent_name": "a",
        "tool_name": "tool", "tool_input": {}, "tool_output": None, "execution_time_ms": 1.0, **fields}))
    hook.close()
    return json.loads((tmp_path / "audit.jsonl").read_text())


ERROR = 'login failed: password=hunter2hunter {"tokens": ["tok-abcdef123456"]} for https://bob:pw12345678@db.example/x'


def test_tool_error_is_redacted(tmp_path):
    error = _logged(tmp_path, tool_error=ERROR)["error"]
    assert error.startswith("login failed: password=") and "db.example/x" in error
    assert not any(text in error for text in ("hunter2hunter", "tok-abcdef123456", "pw12345678"))


def test_tool_error_without_a_secret_or_a_redactor_is_kept(tmp_path):
    for fields in ({"tool_error": None}, {"tool_error": "file not found: a.py"}, {"tool_error": ERROR, "redactor": None}):
        assert _logged(tmp_path, **fields)["error"] == fields["tool_error"]
        (tmp_path / "audit.jsonl").unlink()


def test_plural_names_are_redacted_in_the_tool_input(tmp_path):
    held = {"tokens": ["a"], "passwords": {"x": "b"}, "api_keys": "c", "max_tokens": 5}
    assert _logged(tmp_path, tool_input=held)["tool_input"] == {
        "tokens": "***REDACTED***", "passwords": "***REDACTED***", "api_keys": "***REDACTED***", "max_tokens": 5}


def test_a_number_of_tokens_is_kept(tmp_path):
    held = {"tokens": 5, "usage": {"tokens": 1.5}, "password": 5}
    assert _logged(tmp_path, tool_input=held)["tool_input"] == {
        "tokens": 5, "usage": {"tokens": 1.5}, "password": "***REDACTED***"}
    own = _logged(tmp_path / "own", tool_input={"tokens": 5}, sensitive_keys=frozenset({"tokens"}))
    assert own["tool_input"] == {"tokens": "***REDACTED***"}
