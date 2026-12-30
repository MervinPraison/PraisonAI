"""A tap on a WhatsApp button or list row reaches the command or the agent."""

import asyncio

import pytest

from praisonaiagents.bots import BotConfig, MessagePresentation, MessageType
from praisonai_bot.bots._presentation_renderer import WhatsAppPresentationRenderer
from praisonai_bot.bots.whatsapp import WhatsAppBot


class RecordingAgent:
    name = "a"
    tools = None

    def __init__(self):
        self.chat_history, self.prompts = [], []

    def chat(self, prompt):
        self.prompts.append(prompt)
        return "ok"


@pytest.fixture
def bot(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    bot = WhatsAppBot(
        token="t", phone_number_id="1", agent=RecordingAgent(),
        config=BotConfig(token="t", unknown_user_policy="allow"),
    )
    bot.sent = []

    async def send_message(to, text, **kwargs):
        bot.sent.append(text)

    bot.send_message = send_message
    return bot


def tap(bot, message):
    message = {"from": "4915550100", "id": "wamid.1", "timestamp": "1893456000", **message}
    asyncio.run(bot._handle_incoming_message(message, {}, {}))


def reply(kind, id, title):
    return {"type": "interactive", "interactive": {"type": kind, kind: {"id": id, "title": title}}}


@pytest.mark.parametrize("message, prompt", [
    (reply("button_reply", "Yes", "Yes"), "Yes"),
    (reply("list_reply", "prod", "Production"), "Production (prod)"),
    ({"type": "button", "button": {"payload": "Confirm", "text": "Confirm"}}, "Confirm"),
    ({"type": "button", "button": {"text": "Confirm"}}, "Confirm"),
])
def test_the_agent_gets_the_choice(bot, message, prompt):
    tap(bot, message)
    assert bot._agent.prompts == [prompt]
    assert bot.sent == ["ok"]


@pytest.mark.parametrize("option, prompt", [
    ("Large", "Large"),
    (("Large", "size_l"), "Large (size_l)"),
    (("Red", "#ff0000"), "Red (#ff0000)"),
    ("Order the large pizza now", "Order the large pizz (Order the large pizza now)"),
    ("A long answer. " * 10, "A long answer. A lon"),  # its value is too long to be sent
])
def test_a_quick_reply_of_the_agent_comes_back(bot, option, prompt):
    question = MessagePresentation.question("Which one?", [option, "Nothing"])
    button = WhatsAppPresentationRenderer.render(question)["interactive"]["action"]["buttons"][0]
    tap(bot, reply("button_reply", **button["reply"]))
    assert bot._agent.prompts == [prompt]


def test_handlers_see_id_and_title(bot):
    seen = []

    async def handler(message):
        seen.append(message)

    bot._message_handlers.append(handler)
    tap(bot, reply("button_reply", "prod", "Production"))
    assert seen[0].message_type == MessageType.CALLBACK
    assert seen[0].metadata == {"callback_id": "prod", "callback_title": "Production"}


def test_an_approval_button_runs_the_registered_command(bot):
    seen = []

    async def approve(message):
        seen.append(message.content)
        return "Approved"

    bot._command_handlers["approve"] = approve
    approval = MessagePresentation.approval("Delete the file?", "appr-1")
    button = WhatsAppPresentationRenderer.render(approval)["interactive"]["action"]["buttons"][0]
    tap(bot, reply("button_reply", **button["reply"]))
    assert seen == ["/approve appr-1 allow-once"]
    assert (bot.sent, bot._agent.prompts) == (["Approved"], [])


def test_a_button_for_an_unknown_command_sends_its_title(bot):
    tap(bot, reply("button_reply", "cmd:/foo 1", "Show more"))
    assert bot._agent.prompts == ["Show more"]


def test_a_command_that_the_sender_may_not_run_is_refused(bot):
    seen = []

    async def foo(message):
        seen.append(message)

    bot._command_handlers["foo"] = foo
    bot.command_denial = lambda user_id, command: "Not permitted"
    tap(bot, reply("button_reply", "cmd:/foo", "Foo"))
    assert (seen, bot.sent, bot._agent.prompts) == ([], ["Not permitted"], [])


def test_other_interactive_messages_keep_the_note(bot):
    tap(bot, {"type": "interactive", "interactive": {"type": "nfm_reply", "nfm_reply": {}}})
    assert bot._agent.prompts == ["[interactive message received]"]
