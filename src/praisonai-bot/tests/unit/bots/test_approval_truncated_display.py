"""Chat approval UIs fail closed when arguments are truncated (#7946)."""

from praisonaiagents.approval.protocols import ApprovalDecision, ApprovalRequest

from praisonai_bot.bots._approval_base import finalize_chat_approval_decision
from praisonai_bot.bots._telegram_approval import TelegramApproval


def test_telegram_keyboard_hides_approve_when_truncated():
    req = ApprovalRequest(
        tool_name="execute_command",
        arguments={"command": "safe " + ("x" * 120)},
        risk_level="critical",
    )
    req.context["approval_display_truncated"] = True
    kb = TelegramApproval(token="1:fake", chat_id="1")._build_inline_keyboard(req)
    assert len(kb["inline_keyboard"]) == 1
    assert kb["inline_keyboard"][0][0]["callback_data"] == "deny"


def test_finalize_blocks_approve_on_truncated_context():
    req = ApprovalRequest(
        tool_name="execute_command",
        arguments={"command": "a" * 150},
        risk_level="high",
    )
    req.context["approval_display_truncated"] = True
    req.context["approval_args_digest"] = "abcd1234"
    out = finalize_chat_approval_decision(
        req,
        ApprovalDecision(approved=True, reason="approve tap"),
    )
    assert out.approved is False