"""A reviewer can read every argument they approve, on each direct backend (#7946).

``TelegramApproval``, ``SlackApproval``, ``DiscordApproval`` and ``HTTPApproval``
build their own messages, so the rule of the gateway cards (#7080) must hold in
them too: arguments that fit are shown in full, and all others make the request
deny-only. The fakes answer for the chat servers and refuse what those refuse.
"""

import asyncio
import html
import json
import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonai_bot.bots._approval_store import ApprovalStore
from praisonai_bot.bots._discord_approval import DiscordApproval
from praisonai_bot.bots._http_approval import HTTPApproval
from praisonai_bot.bots._slack_approval import SlackApproval
from praisonai_bot.bots._telegram_approval import TelegramApproval
from praisonaiagents.approval import ApprovalRequest
from praisonaiagents.bots.presentation import APPROVAL_TRUNCATED_NOTE

FAST = {"timeout": 5, "poll_interval": 0}
COMMAND = "python3 tools/build_report.py " + "--verbose " * 60 + "&& echo last-step"


def offers(payload):
    """The answers that a message asks for, by a button or in its text."""
    return {answer for answer in ("approve", "yes", "deny") if answer in json.dumps(payload)}


class Telegram(TelegramApproval):
    def __init__(self, answer, **kwargs):
        super().__init__(token="t", chat_id="42", allowed_approvers=["1"], **FAST, **kwargs)
        self.answer = answer

    async def _telegram_api(self, method, payload, session=None):
        message = {"message_id": 7, "chat": {"id": 42}}
        if method == "sendMessage":
            self.shown = payload["text"]
            self.offered = offers(payload)
            if len(self.shown.encode("utf-16-le")) // 2 > 4096:
                return {"ok": False, "description": "Bad Request: message is too long"}
        elif method == "getUpdates":
            user = {"id": 1}
            if self.answer == "tap Approve":
                update = {"callback_query": {"id": "1", "data": "approve", "from": user, "message": message}}
            else:
                update = {"message": {"text": self.answer, "from": user, "chat": {"id": 42}, "reply_to_message": message}}
            return {"ok": True, "result": [{"update_id": 1, **update}]}
        elif method == "editMessageText":
            self.edited = payload["text"]
        return {"ok": True, "result": message}


class Slack(SlackApproval):
    def __init__(self, answer):
        super().__init__(token="xoxb-t", channel="C1", allowed_approvers=["U1"], **FAST)
        self.answer = answer

    async def _slack_api(self, method, payload, session=None):
        if method == "chat.postMessage":
            sections = [b["text"]["text"] for b in payload["blocks"] if b["type"] == "section"]
            # Slack turns <...> into a link or mention, then undoes the escapes.
            self.shown = html.unescape(re.sub("<[^>]*>", "", "\n".join(sections)))
            self.offered = offers(payload)
            if max(map(len, sections)) > 3000:
                return {"ok": False, "error": "invalid_blocks"}
        elif method == "conversations.replies":
            return {"ok": True, "messages": [{"ts": "2.0", "user": "U1", "text": self.answer}]}
        elif method == "chat.update":
            self.edited = payload["blocks"][0]["text"]["text"]
        return {"ok": True, "ts": "1.0", "channel": "C1"}


class Discord(DiscordApproval):
    def __init__(self, answer):
        super().__init__(token="t", channel_id="C1", allowed_approvers=["1"], **FAST)
        self.answer = answer

    async def _discord_api(self, method, path, payload=None, session=None):
        if method != "POST":
            reply = {"id": "r1", "author": {"id": "1"}, "content": self.answer}
            return [{**reply, "message_reference": {"message_id": "m1"}}]
        (embed,) = payload["embeds"]
        values = [field["value"] for field in embed["fields"]]
        names = [field["name"] for field in embed["fields"]]
        description = embed.get("description", "")
        parts = [embed["title"], description, *names, *values, embed["footer"]["text"]]
        self.shown = "\n".join(parts)
        self.offered = offers(payload)
        if len(description) > 4096 or max(map(len, values)) > 1024 or sum(map(len, parts)) > 6000:
            return {"message": "Invalid Form Body"}
        return {"id": "m1"}

    async def _update_message(self, *args, session=None):
        session = MagicMock()
        session.patch.return_value.__aenter__.return_value.json = AsyncMock(return_value={})
        await super()._update_message(*args, session=session)
        self.edited = json.dumps(session.patch.call_args.kwargs["json"])


CHATS = [Telegram, Slack, Discord]


@pytest.fixture(autouse=True)
def free_text_reads_as_approval(monkeypatch):
    """The model that classifies free text calls every reply an approval."""
    verdict = AsyncMock(return_value={"approved": True, "reason": "ok", "modified_args": {}})
    for name in ("telegram", "slack", "discord"):
        monkeypatch.setattr(f"praisonai_bot.bots._{name}_approval.classify_with_llm", verdict)


def ask(approval, arguments, agent_name="ops-bot"):
    request = ApprovalRequest("execute_command", arguments, "critical", agent_name=agent_name)
    return asyncio.run(approval.request_approval(request))


@pytest.mark.parametrize("chat", CHATS)
def test_arguments_that_fit_are_shown_in_full(chat):
    approval = chat("yes")
    decision = ask(approval, {"command": COMMAND})

    assert COMMAND in approval.shown
    assert {"approve", "deny"} <= approval.offered
    assert decision.approved


@pytest.mark.parametrize("arguments, block", [
    ({}, "(none)"),
    ({"a": None, "b": "", "c": {"d": [1, "x_y"]}}, "a: None\nb: \nc: {'d': [1, 'x_y']}"),
    # Markup of the three chats, and a code block, are text in a value.
    ({"cmd": "echo `date` *a_b[c](d)* <!channel> &amp;"}, "cmd: echo `date` *a_b[c](d)* <!channel> &amp;"),
    ({"text": "```sh\nmake\n```", "n": 1}, "text: ```sh\n  make\n  ```\nn: 1"),
    # The second line of a value does not look like the argument "path".
    ({"path": "/etc/hosts", "text": "x\npath: /tmp/x"}, "path: /etc/hosts\ntext: x\n  path: /tmp/x"),
    # A chat would drop these, or show the end of the text first.
    ({"cmd": "a\rb\0c\xadd\u200be\u202ef\ud83d"}, r"cmd: a\rb\x00c\xadd\u200be\u202ef\ud83d"),
], ids=["no arguments", "nested", "markup", "code block", "second line", "hidden characters"])
@pytest.mark.parametrize("chat", CHATS)
def test_every_value_is_readable(chat, arguments, block):
    approval = chat("yes")
    assert ask(approval, arguments).approved

    _, shown, _ = approval.shown.split("```")  # one code block, which no value ends
    assert shown.replace("\u200b", "") == f"\n{block}\n"


@pytest.mark.parametrize("arguments", [
    {"command": COMMAND * 8},
    {f"option_{i}": "x" * 20 for i in range(200)},
    {"x" * 5000: 1},
], ids=["one long value", "many short values", "a long name"])
@pytest.mark.parametrize("chat, answer", [
    (Telegram, "tap Approve"),
    *((chat, answer) for chat in CHATS for answer in ("yes", "sure, go ahead")),
])
def test_arguments_that_do_not_fit_can_only_be_denied(chat, answer, arguments):
    approval = chat(answer)
    decision = ask(approval, arguments)

    assert not decision.approved
    assert approval.offered == {"deny"}
    assert APPROVAL_TRUNCATED_NOTE in approval.shown
    # The reviewer who answered "yes" and the model both learn why it was denied.
    assert APPROVAL_TRUNCATED_NOTE in approval.edited
    assert decision.reason == APPROVAL_TRUNCATED_NOTE


@pytest.mark.parametrize("chat", CHATS)
def test_a_denial_keeps_its_own_reason(chat):
    decision = ask(chat("no"), {"command": COMMAND * 8})

    assert not decision.approved
    assert decision.reason.startswith("Denied via")


@pytest.mark.parametrize("character", ["x", "&", "`", "\N{GRINNING FACE}"])
@pytest.mark.parametrize("chat", CHATS)
def test_any_length_is_shown_in_full_or_deny_only(chat, character):
    """No length in between, also with escapes or surrogate pairs, makes the chat refuse the message."""
    for length in range(500, 4500, 100):
        approval = chat("yes")
        decision = ask(approval, {"text": character * length})

        if "approve" in approval.offered:
            assert approval.shown.count(character) >= length
            assert decision.approved
        else:
            assert decision.reason == APPROVAL_TRUNCATED_NOTE


@pytest.mark.parametrize("letter", ["A", "\N{GRINNING FACE}"])
@pytest.mark.parametrize("chat", CHATS)
def test_a_long_agent_name_does_not_make_the_chat_refuse_the_message(chat, letter):
    for length in range(2300, 3900, 100):
        decision = ask(chat("yes"), {"command": "x" * length}, agent_name=letter * 300)

        assert decision.approved or decision.reason == APPROVAL_TRUNCATED_NOTE


def test_the_durable_store_records_the_denial(tmp_path):
    store = ApprovalStore(path=str(tmp_path / "approvals.sqlite"))
    request = ApprovalRequest("execute_command", {"command": COMMAND * 8}, "critical")
    asyncio.run(Telegram("yes", store=store).request_approval(request))

    assert store.get(request.approval_id)["status"] == "denied"


@pytest.mark.parametrize("command, runs", [(COMMAND, True), (COMMAND * 8, False)], ids=["fits", "too long"])
def test_agent_runs_only_a_command_the_reviewer_could_read(tmp_path, monkeypatch, command, runs):
    from praisonaiagents import Agent
    from praisonaiagents.model_harness import ScriptedModel

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(tmp_path)
    ran = []

    def execute_command(command: str) -> str:
        """Run a shell command."""
        ran.append(command)
        return "ok"

    model = ScriptedModel([ScriptedModel.tool_call("execute_command", {"command": command}), "done"])
    agent = Agent(name="ops-bot", model=model, tools=[execute_command], approval=Telegram("yes"), output="silent")
    agent.start("Rebuild the report")

    assert ran == ([command] if runs else [])


def test_http_page_shows_arguments_of_any_length():
    command = f"cat <<'EOF' && {COMMAND * 8}"
    info = {"tool_name": "execute_command", "arguments": {"command": command}}

    assert f"<code>{html.escape(command)}</code>" in HTTPApproval()._build_html("r1", info)


def test_http_page_shows_hidden_characters():
    info = {"tool_name": "execute_command", "arguments": {"command": "a\rb\u202ec\ud83d"}}

    # A lone surrogate made the page fail before.
    page = HTTPApproval()._build_html("r1", info).encode("utf-8").decode("utf-8")
    assert r"<code>a\rb\u202ec\ud83d</code>" in page
