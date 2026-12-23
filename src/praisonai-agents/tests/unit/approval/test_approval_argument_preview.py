"""Approval argument preview truncation and fail-closed approve (#7946)."""

from praisonaiagents.approval.protocols import ApprovalDecision, ApprovalRequest
from praisonaiagents.approval.utils import (
    annotate_approval_display_context,
    block_approval_when_display_truncated,
    build_approval_argument_preview,
)


def test_preview_marks_long_values_truncated():
    long_cmd = "echo " + ("A" * 120)
    preview = build_approval_argument_preview({"command": long_cmd})
    assert preview.truncated is True
    assert preview.args_digest
    assert "..." in preview.lines[0]


def test_block_approval_when_display_truncated():
    req = ApprovalRequest(
        tool_name="execute_command",
        arguments={"command": "x" * 150},
        risk_level="high",
    )
    annotate_approval_display_context(req)
    decision = ApprovalDecision(approved=True, reason="yes")
    blocked = block_approval_when_display_truncated(req, decision)
    assert blocked.approved is False
    assert "digest" in blocked.reason.lower()


def test_full_args_preview_not_truncated():
    preview = build_approval_argument_preview({"command": "echo ok"})
    assert preview.truncated is False
    decision = ApprovalDecision(approved=True, reason="ok")
    req = ApprovalRequest(
        tool_name="execute_command",
        arguments={"command": "echo ok"},
        risk_level="low",
    )
    annotate_approval_display_context(req)
    assert block_approval_when_display_truncated(req, decision).approved is True