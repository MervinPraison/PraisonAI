"""A free-text reply to an approval may change arguments, or leave one out."""
import json
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalConfig
from praisonai_bot.bots._approval_base import reply_edits
from praisonai_bot.bots._telegram_approval import TelegramApproval


class _Telegram(TelegramApproval):
    async def _telegram_api(self, method, payload=None, session=None, **kwargs):
        if method == "sendMessage":
            return {"ok": True, "result": {"message_id": 5}}
        if method == "getUpdates":
            reply = {"text": "yes, but as I say", "from": {"id": 7}, "chat": {"id": 9},
                     "reply_to_message": {"message_id": 5}}
            return {"ok": True, "result": [{"update_id": 1, "message": reply}]}
        return {"ok": True, "result": {}}


@pytest.mark.parametrize("answer,result", [
    ({"modified_args": {"path": "/b"}}, ("/b", True)),
    ({"modified_args": {"path": "/b"}, "removed_args": ["recursive"]}, ("/b", False)),
    ({"removed_args": ["recursive"]}, ("/a", False)),
    ({"removed_args": "recursive"}, ("/a", False)),
    ({"removed_args": ["path"]}, ("/tmp", True)),
    ({"modified_args": {}, "removed_args": None}, ("/a", True)),
    ({"modified_args": {"path": "/b"}, "removed_args": ["path"]}, None),
    ({"removed_args": ["recursiv"]}, None),
], ids=["change", "change_and_removal", "removal", "one_name", "default", "neither", "both_for_one", "unknown_name"])
def test_a_telegram_reply_changes_and_removes_arguments(monkeypatch, answer, result):
    message = SimpleNamespace(content=json.dumps({"approved": True, "reason": "ok", **answer}))

    class _Client:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=self)

        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    monkeypatch.setattr("openai.OpenAI", _Client)
    ran = []

    def tidy(path: str = "/tmp", recursive: bool = False) -> str:
        """Tidy a folder."""
        ran.append((path, recursive))
        return "done"

    backend = _Telegram(token="t", chat_id="9", timeout=60, poll_interval=0.01)
    agent = Agent(name="tidier", instructions="x", tools=[tidy], approval=ApprovalConfig(backend=backend, all_tools=True))
    agent.execute_tool("tidy", {"path": "/a", "recursive": True})
    assert ran == ([result] if result else [])


def test_the_new_field_is_only_passed_when_it_is_used():
    """An older praisonaiagents has no ``removed_args``."""
    assert reply_edits({"modified_args": {"path": "/b"}, "removed_args": []}) == {"modified_args": {"path": "/b"}}
    assert reply_edits({}) == {"modified_args": {}}
