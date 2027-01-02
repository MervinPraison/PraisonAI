"""The choice buttons of ``clarify`` answer the turn of the person asked (#8950).

Real ``python-telegram-bot`` dispatch over a fake request, no network.
"""
import asyncio
import itertools
import json
import time

import pytest

pytest.importorskip("telegram")

from telegram.ext import Application
from telegram.request import BaseRequest

from praisonaiagents.bots import BotConfig
from praisonaiagents.tools.clarify import clarify
from praisonai_bot.bots import telegram as module
from praisonai_bot.bots._streaming import StreamingConfig, StreamingMode
from praisonai_bot.gateway.pairing import PairingStore

QUESTION = "Which environment?"


class FakeTelegram(BaseRequest):
    read_timeout = 5
    ids = itertools.count(1)  # unique across tests: redelivered ids are deduplicated

    def __init__(self):
        self.updates, self.sent, self.edits = [], [], []

    async def initialize(self):
        pass

    async def shutdown(self):
        pass

    async def do_request(self, url, method, request_data=None, **kwargs):
        name = url.rsplit("/", 1)[1]
        params = request_data.parameters if request_data else {}
        result = True
        if name == "getMe":
            result = {"id": 1, "is_bot": True, "first_name": "B", "username": "b_bot"}
        elif name == "getUpdates":
            await asyncio.sleep(0.01)
            result, self.updates = self.updates, []
        elif name == "sendMessage":
            number = next(self.ids)
            self.sent.append({**params, "message_id": number})
            result = {"message_id": number, "date": 1,
                      "chat": {"id": int(params["chat_id"]), "type": "private"}}
        elif name == "editMessageText":
            self.edits.append(params["text"])
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def say(self, text, user=5, chat=5, **topic):
        number = next(self.ids)
        message = {
            "message_id": number, "date": int(time.time()), "text": text,
            "chat": _chat(chat), "from": _person(user), **topic,
        }
        if text.startswith("/"):
            message["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text)}]
        self.updates.append({"update_id": number, "message": message})

    def tap(self, card, user=5, button=0, **topic):
        number = next(self.ids)
        data = card["reply_markup"]["inline_keyboard"][0][button]["callback_data"]
        self.updates.append({"update_id": number, "callback_query": {
            "id": str(number), "from": _person(user), "chat_instance": "c", "data": data,
            "message": {
                "message_id": card["message_id"], "date": int(time.time()),
                "text": card["text"], "chat": _chat(int(card["chat_id"])),
                "from": {"id": 1, "is_bot": True, "first_name": "B", "username": "b_bot"},
                **topic,
            },
        }})

    def cards(self):
        return [message for message in self.sent if message.get("reply_markup")]

    async def card(self, bot):
        """The card, once the bot has noted whom it asked."""
        await self.until(self.cards)
        (card,) = self.cards()
        # Before the fix nothing is noted, so the tap is made after a short wait.
        notes = getattr(bot, "_question_cards", None)
        if notes is None:
            await asyncio.sleep(0.1)
        else:
            await self.until(lambda: notes.get(f"{card['chat_id']}:{card['message_id']}"))
        return card

    def texts(self):
        return [message["text"] for message in self.sent]

    async def until(self, check):
        for _ in range(500):
            if check():
                return
            await asyncio.sleep(0.01)
        raise AssertionError(f"timed out, sent={self.texts()}")


def _chat(number):
    return {"id": number, "type": "private" if number > 0 else "supergroup"}


def _person(number):
    return {"id": number, "is_bot": False, "first_name": f"user{number}"}


class AskingAgent:
    """Asks with ``clarify`` when told to deploy, and answers anything else."""

    name, llm, instructions = "asking", "test", ""

    def __init__(self, choices):
        self.chat_history, self.calls, self.choices = [], [], choices

    def chat(self, prompt):
        self.calls.append(prompt)
        self.chat_history.append({"role": "user", "content": prompt})
        if "deploy" in prompt and QUESTION not in prompt:
            asyncio.run(clarify.run(question=QUESTION, choices=self.choices))
            return "I have to ask."
        return f"done {len(self.calls)}"

    async def astart(self, prompt, **kwargs):  # the streaming path
        return await asyncio.to_thread(self.chat, prompt)


@pytest.fixture
async def start(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(module, "PairingStore", lambda: PairingStore(
        store_dir=str(tmp_path / "pairing"), secret="synthetic-test-secret"))
    api, builder, tasks = FakeTelegram(), Application.builder, []
    monkeypatch.setattr(Application, "builder", staticmethod(
        lambda: builder().request(api).get_updates_request(api)))

    async def _start(choices=("staging", "production"), scope="per_user", stream=False, **config):
        agent = AskingAgent(list(choices))
        bot = module.TelegramBot(token="1:x", agent=agent, config=BotConfig(
            token="1:x", allowed_users=["5", "6"], polling_interval=0.01,
            typing_indicator=False, **config))
        bot._session._session_scope = scope
        if stream:
            bot.configure_streaming(StreamingConfig(mode=StreamingMode.DRAFT))
        tasks.append(asyncio.create_task(bot.start()))
        await api.until(lambda: bot.is_running and bot._application.running)
        return api, agent, bot

    yield _start
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("text,stream", [
    ("deploy it", False), ("deploy it", True), ("/deploy", False),
])
@pytest.mark.asyncio
async def test_a_tapped_choice_is_the_next_turn(start, text, stream):
    api, agent, bot = await start(stream=stream)
    api.say(text)
    card = await api.card(bot)

    api.tap(card)

    await api.until(lambda: any("done 2" in sent for sent in api.texts() + api.edits))
    assert agent.calls[1].endswith("\nstaging")
    assert QUESTION in agent.calls[1]  # the agent sees what was answered
    assert f"{QUESTION}\n\n✅ staging" in api.edits


@pytest.mark.parametrize("policy", ["mention_only", "command_only"])
@pytest.mark.asyncio
async def test_only_the_person_asked_can_answer_and_only_once(start, policy):
    api, agent, bot = await start(group_policy=policy)
    api.say("/deploy@b_bot" if policy == "command_only" else "@b_bot deploy it", chat=-77)
    card = await api.card(bot)

    api.tap(card, user=6)  # another member who may talk to the bot
    api.tap(card, user=5, button=1)
    api.tap(card, user=5)  # the card is used up
    await api.until(lambda: "done 2" in api.texts())
    await asyncio.sleep(0.2)

    assert len(agent.calls) == 2
    assert agent.calls[1].endswith("\nproduction")
    assert [edit for edit in api.edits if "✅" in edit] == [f"{QUESTION}\n\n✅ production"]


@pytest.mark.asyncio
async def test_a_card_nobody_was_asked_by_answers_nothing(start):
    api, agent, bot = await start()
    api.say("deploy it")
    card = await api.card(bot)

    api.tap({**card, "message_id": 10_000})
    await asyncio.sleep(0.2)

    assert agent.calls == ["deploy it"]


@pytest.mark.asyncio
async def test_a_topic_keeps_its_question_and_its_answer(start):
    api, agent, bot = await start(scope="per_chat", group_policy="respond_all")
    topic = {"message_thread_id": 3, "is_topic_message": True}
    api.say("deploy it", chat=-77, **topic)
    card = await api.card(bot)
    assert card["message_thread_id"] == 3

    api.tap(card, **topic)
    await api.until(lambda: "done 2" in api.texts())

    assert api.sent[-1]["message_thread_id"] == 3
    (key,) = bot._session._histories  # the same transcript as the question
    assert key.endswith(":-77:3")


@pytest.mark.parametrize("choice", ["the staging cluster in " + "x" * 80, "/srv/app"])
@pytest.mark.asyncio
async def test_a_long_choice_and_a_path_arrive_whole(start, choice):
    api, agent, bot = await start(choices=[choice])
    api.say("deploy it")

    api.tap(await api.card(bot))
    await api.until(lambda: "done 2" in api.texts())

    assert agent.calls[1].split("\n")[-1].strip() == choice


@pytest.mark.asyncio
async def test_a_card_still_works_after_a_restart(start):
    api, _agent, bot = await start()
    api.say("deploy it")
    card = await api.card(bot)
    await bot.stop()

    api, agent, _bot = await start()
    api.tap(card)
    await api.until(lambda: agent.calls)

    assert agent.calls[0].endswith("\nstaging")
