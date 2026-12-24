"""Names are shown as they are in the messages of ``TelegramApproval``.

They stand between Markdown. Telegram refuses a message in which a ``_`` or ``*``
has no counterpart, and the fake below does the same.
"""

import asyncio

import pytest

from praisonai_bot.bots._telegram_approval import TelegramApproval
from praisonaiagents.approval import ApprovalRequest


def shown(text):
    """The text of a Markdown message without its marks, or None if it is refused."""
    plain = ""
    while text:
        if text[0] == "\\" and text[1:2] in ("_", "*", "`", "["):
            plain, text = plain + text[1], text[2:]
        elif text[0] in "_*`[":
            mark = "```" if text.startswith("```") else text[0]
            inside, end, text = text[len(mark):].partition("]" if mark == "[" else mark)
            if not end:
                return None
            plain += inside
        else:
            plain, text = plain + text[0], text[1:]
    return plain


class Telegram(TelegramApproval):
    """The Bot API, with a reviewer who taps Approve."""

    def __init__(self):
        super().__init__(token="t", chat_id="42", timeout=5, poll_interval=0)
        self.messages = []

    async def _telegram_api(self, method, payload, session=None):
        message = {"message_id": 7, "chat": {"id": 42}}
        if method == "getUpdates":
            user = {"id": 1, "username": "john_doe"}
            tap = {"id": "1", "data": "approve", "from": user, "message": message}
            return {"ok": True, "result": [{"update_id": 1, "callback_query": tap}]}
        if method in ("sendMessage", "editMessageText"):
            self.messages.append(shown(payload["text"]))
            if self.messages[-1] is None:
                return {"ok": False, "description": "Bad Request: can't parse entities"}
        return {"ok": True, "result": message}


@pytest.mark.parametrize("agent", ["research_agent", "my_research_agent", "5* `beta` [v2]"])
def test_names_with_markdown_characters(agent):
    telegram = Telegram()
    request = ApprovalRequest("execute_command", {"command": "ls"}, "critical", agent_name=agent)

    decision = asyncio.run(telegram.request_approval(request))

    assert decision.approved, decision.reason
    asked, answered = telegram.messages
    assert f"\nAgent: {agent}\n" in asked
    assert answered is not None and "Approved via Telegram by @john_doe" in answered
