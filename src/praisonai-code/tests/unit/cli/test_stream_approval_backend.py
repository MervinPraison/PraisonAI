"""`--approval stream`: approval requests as NDJSON events, replies on a line channel."""
import asyncio
import io
import json
import queue

import pytest
from praisonaiagents.approval import ApprovalRequest


class _Supervisor:
    """Scripted supervisor: reads approval.request events, answers by policy."""

    def __init__(self, policy):
        self.policy = policy  # tool name -> reply fields (or None to stay silent)
        self.events = []
        self._lines = queue.Queue()

    # events sink (stdout side)
    def write(self, text):
        for line in text.splitlines():
            event = json.loads(line)
            self.events.append(event)
            reply = self.policy.get(event["data"]["tool"])
            if reply is not None:
                self._lines.put("not json\n")
                self._lines.put(json.dumps({"type": "approval.reply", "request_id": []}) + "\n")
                self._lines.put(json.dumps({"type": "approval.reply", "request_id": "other"}) + "\n")
                self._lines.put(json.dumps(
                    {"type": "approval.reply", "request_id": event["data"]["request_id"], **reply}
                ) + "\n")
        return len(text)

    def flush(self):
        pass

    # replies source (stdin side)
    def readline(self):
        try:
            return self._lines.get(timeout=5)
        except queue.Empty:
            return ""  # end of input: fail the test instead of hanging


@pytest.fixture
def make_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    from praisonai_code.cli.approval_backend import StreamApprovalBackend

    def _make(replies, events):
        return StreamApprovalBackend(project_dir=str(tmp_path), replies=replies, events=events)

    return _make


def _req(tool, **args):
    return ApprovalRequest(tool_name=tool, arguments=args, risk_level="high", agent_name="a")


def test_allow_and_deny_with_steering(make_backend):
    sup = _Supervisor({
        "bash": {"decision": "allow-once"},
        "write": {"decision": "deny", "reason": "use a temp dir"},
    })
    backend = make_backend(sup, sup)

    allowed = asyncio.run(asyncio.wait_for(
        backend.request_approval(_req("bash", command="ls")), timeout=2
    ))
    denied = asyncio.run(backend.request_approval(_req("write", path="x.txt", content="hi")))

    assert allowed.approved
    assert not denied.approved and denied.feedback == "use a temp dir"
    first = sup.events[0]
    assert first["event"] == "approval.request"
    data = first["data"]
    assert data["schema_version"] == 1 and data["tool"] == "bash"
    assert data["args"] == {"command": "ls"} and data["risk_level"] == "high"
    assert data["request_id"] and data["pattern"].startswith("bash:")
    assert "hi" in sup.events[1]["data"]["preview"]


def test_always_persists_rule(make_backend):
    sup = _Supervisor({"write": {"decision": "always"}})
    backend = make_backend(sup, sup)

    assert asyncio.run(backend.request_approval(_req("write", path="x.txt"))).approved
    again = asyncio.run(backend.request_approval(_req("write", path="x.txt")))
    assert again.approved and again.approver == "permission_rule"
    assert len(sup.events) == 1


def test_end_of_input_and_unknown_decision_deny(make_backend):
    out = io.StringIO()
    backend = make_backend(io.StringIO(""), out)
    assert not asyncio.run(backend.request_approval(_req("bash", command="rm x"))).approved
    assert json.loads(out.getvalue().splitlines()[0])["event"] == "approval.request"

    sup = _Supervisor({"bash": {"decision": "maybe"}})
    assert not asyncio.run(make_backend(sup, sup).request_approval(_req("bash", command="ls"))).approved


def test_cli_value_resolves_stream_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    from praisonai_code.cli.approval_backend import StreamApprovalBackend
    from praisonai_code.cli.features._approval_bridge import resolve_approval_backend

    assert isinstance(resolve_approval_backend("stream"), StreamApprovalBackend)


def test_reply_read_failure_denies_pending_request(make_backend):
    replies = io.StringIO()
    replies.close()
    backend = make_backend(replies, io.StringIO())

    decision = asyncio.run(asyncio.wait_for(
        backend.request_approval(_req("write", path="x.txt")), timeout=2
    ))

    assert not decision.approved


def test_independent_backends_share_the_stdin_reader(make_backend, monkeypatch):
    from praisonai_code.cli.approval_backend import StreamApprovalBackend

    supervisor = _Supervisor({
        "bash": {"decision": "allow-once"},
        "write": {"decision": "deny", "reason": "separate backend"},
    })
    monkeypatch.setattr("sys.stdin", supervisor)
    monkeypatch.setattr(StreamApprovalBackend, "_stdin_channel", None)
    first = make_backend(None, supervisor)
    second = make_backend(None, supervisor)

    async def requests():
        allowed = await first.request_approval(_req("bash", command="ls"))
        denied = await second.request_approval(_req("write", path="x.txt"))
        return allowed, denied

    allowed, denied = asyncio.run(asyncio.wait_for(requests(), timeout=2))
    assert first._channel is second._channel
    assert allowed.approved
    assert not denied.approved and denied.feedback == "separate backend"


def test_the_request_reaches_the_real_stdout_of_an_ndjson_run(make_backend, monkeypatch):
    """Such a run redirects sys.stdout; the client would wait for ever."""
    import io

    from praisonai_code.cli.output.console import get_output_controller

    sup = _Supervisor({"bash": {"decision": "allow-once"}})
    redirected = io.StringIO()
    monkeypatch.setattr(get_output_controller(), "event_stream", sup)
    monkeypatch.setattr("sys.stdout", redirected)

    decision = asyncio.run(make_backend(sup, None).request_approval(_req("bash", command="ls")))

    assert decision.approved
    assert [event["event"] for event in sup.events] == ["approval.request"]
    assert redirected.getvalue() == ""
