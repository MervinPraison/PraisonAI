"""Room voices: each member posts through its own channel bot."""

import asyncio
import time

import pytest
from praisonai_bot.bots._room import (
    REPLY_TARGET,
    ROOM_DELIVERED,
    GatewayRoom,
    ReplyTarget,
    build_rooms,
)
from praisonaiagents.rooms import RoomConfig


class Member:
    def __init__(self, name, mention=None, delay=0.0, reply=None):
        self.name, self.mention, self.delay, self.reply = name, mention, delay, reply
        self.chat_history, self.tools, self.calls = [], [], 0

    def chat(self, prompt, **_):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        text = self.reply or f"{self.name} here"
        if self.mention and self.calls == 1:
            text += f" @{self.mention}"
        return text

    def clone_for_channel(self):
        return Member(self.name, self.mention, self.delay, self.reply)


class FakeBot:
    def __init__(self, name, fail=False, cancel=False):
        self.name, self.fail, self.cancel, self.sent = name, fail, cancel, []

    def fire_message_sending(self, chat_id, content, reply_to=None):
        return {"content": content.replace("SECRET", "***"), "cancel": self.cancel}

    async def send_message(self, chat_id, content, reply_to=None, thread_id=None):
        if self.fail:
            raise RuntimeError("platform down")
        self.sent.append((chat_id, content, thread_id))


def _room(voices, bots, **cfg):
    members = {"lead": Member("lead", mention="writer"), "writer": Member("writer")}
    config = RoomConfig(name="team", roster=["lead", "writer"], lead="lead", **cfg)
    return GatewayRoom(config, members, voices=voices, channel_resolver=bots.get)


async def _run(room, prompt="find flats", blocking=False, thread_id=""):
    token = REPLY_TARGET.set(ReplyTarget("42", thread_id, asyncio.get_running_loop()))
    try:
        if blocking:
            return await asyncio.get_running_loop().run_in_executor(
                None, __import__("contextvars").copy_context().run, room.chat, prompt
            )
        return await room.achat(prompt)
    finally:
        REPLY_TARGET.reset(token)


def test_each_member_posts_through_its_own_bot_in_order():
    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer")}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    out = asyncio.run(_run(room))
    assert out == ROOM_DELIVERED
    assert bots["tg_lead"].sent == [("42", "lead here @writer", None)]
    assert bots["tg_writer"].sent == [("42", "writer here", None)]
    # Transcript is unchanged by voices.
    assert [m["content"] for m in room.chat_history][1:] == ["lead: lead here @writer", "writer: writer here"]


def test_blocking_path_posts_on_the_gateway_loop():
    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer")}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    out = asyncio.run(_run(room, blocking=True, thread_id="7"))
    assert out == ROOM_DELIVERED
    assert bots["tg_writer"].sent == [("42", "writer here", "7")]


def test_unvoiced_and_failed_turns_stay_in_the_reply():
    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer", fail=True)}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    out = asyncio.run(_run(room))
    assert out == "**writer**: writer here"
    assert bots["tg_lead"].sent

    room = _room({"writer": "tg_writer_missing"}, bots)
    out = asyncio.run(_run(room))
    assert "**lead**: lead here @writer" in out and "**writer**: writer here" in out


def test_outbound_gate_scrubs_and_can_cancel():
    bot = FakeBot("lead")
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"]),
        {"lead": Member("lead", reply="key SECRET")},
        voices={"lead": "tg"}, channel_resolver={"tg": bot}.get,
    )
    assert asyncio.run(_run(room)) == ROOM_DELIVERED
    assert bot.sent == [("42", "key ***", None)]

    quiet = FakeBot("lead", cancel=True)
    room.channel_resolver = {"tg": quiet}.get
    assert asyncio.run(_run(room)) == ROOM_DELIVERED
    assert quiet.sent == []


def test_failing_outbound_gate_keeps_the_turn_in_the_reply():
    class BrokenGate(FakeBot):
        def fire_message_sending(self, chat_id, content, reply_to=None):
            raise RuntimeError("hook crashed")

    bot = BrokenGate("lead")
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"]),
        {"lead": Member("lead")},
        voices={"lead": "tg"}, channel_resolver={"tg": bot}.get,
    )
    assert asyncio.run(_run(room)) == "**lead**: lead here"
    assert bot.sent == []


def test_without_reply_target_voices_fall_back_to_combined_reply():
    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer")}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    out = room.chat("scheduled run, no chat")
    assert "**lead**" in out and "**writer**" in out
    assert bots["tg_lead"].sent == []


def test_no_voices_output_unchanged():
    room = _room(None, {})
    out = asyncio.run(_run(room))
    assert out == "**lead**: lead here @writer\n\n**writer**: writer here"


class SteppingMember(Member):
    """Works in small steps and stops at the next one once cancelled, like Agent.chat."""

    def __init__(self, name, steps=40):
        super().__init__(name)
        self.steps, self.history_during = steps, []

    def chat(self, prompt, cancel_token=None, **_):
        self.chat_history.append("working")
        for _ in range(self.steps):
            if cancel_token is not None and cancel_token.is_set():
                self.history_during.append(list(self.chat_history))
                raise InterruptedError(f"Agent chat cancelled: {cancel_token.reason}")
            time.sleep(0.05)
        return "late answer"

    def clone_for_channel(self):
        return SteppingMember(self.name, self.steps)


def test_turn_timeout_stops_the_turn_and_restores_the_member():
    members = {"lead": Member("lead", reply="routing @writer"), "writer": SteppingMember("writer")}
    config = RoomConfig(name="t", roster=["lead", "writer"], lead="lead", turn_timeout=0.2)
    room = GatewayRoom(config, members)
    writer = room.agents["writer"]
    writer.chat_history = ["kept"]

    started = time.monotonic()
    out = room.chat("go")

    assert time.monotonic() - started < 1.0  # bounded, not the member's 2s of work
    assert out == "**lead**: routing @writer"
    assert not any(m["content"].startswith("writer: ") for m in room.chat_history)
    # The turn ran on a clean slate and the member's own history came back untouched.
    assert writer.history_during == [["working"]]
    assert writer.chat_history == ["kept"]


def test_turn_timeout_does_not_cut_a_voice_post():
    class SlowBot(FakeBot):
        async def send_message(self, chat_id, content, reply_to=None, thread_id=None):
            await asyncio.sleep(0.3)  # longer than turn_timeout
            self.sent.append((chat_id, content, thread_id))

    bot = SlowBot("lead")
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"], turn_timeout=0.2),
        {"lead": Member("lead")},
        voices={"lead": "tg"}, channel_resolver={"tg": bot}.get,
    )
    assert asyncio.run(_run(room)) == ROOM_DELIVERED
    assert bot.sent == [("42", "lead here", None)]
    assert room.chat_history[-1]["content"] == "lead: lead here"


def test_a_failed_repeat_of_the_same_text_is_not_dropped():
    class FailSecond(FakeBot):
        async def send_message(self, chat_id, content, reply_to=None, thread_id=None):
            if self.sent:
                raise RuntimeError("platform down")
            self.sent.append((chat_id, content, thread_id))

    bot = FailSecond("lead")
    members = {"a": Member("a", reply="same @b"), "b": Member("b", reply="ok @a")}
    room = GatewayRoom(
        RoomConfig(name="t", roster=["a", "b"], lead="a", max_rounds=3),
        members, voices={"a": "tg"}, channel_resolver={"tg": bot}.get,
    )
    out = asyncio.run(_run(room))
    spoken_a = [m for m in room.chat_history if m["content"] == "a: same @b"]
    assert len(spoken_a) >= 2 and len(bot.sent) == 1
    assert out.count("**a**: same @b") == len(spoken_a) - 1


def test_blank_voiced_turn_is_not_shown():
    bot = FakeBot("lead")
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"]),
        {"lead": Member("lead", reply="   ")},
        voices={"lead": "tg"}, channel_resolver={"tg": bot}.get,
    )
    assert asyncio.run(_run(room)) == ROOM_DELIVERED
    assert bot.sent == []


def test_max_chars_caps_posted_and_recorded_reply():
    bot = FakeBot("lead")
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"], max_chars=10),
        {"lead": Member("lead", reply="a very long answer indeed")},
        voices={"lead": "tg"}, channel_resolver={"tg": bot}.get,
    )
    assert asyncio.run(_run(room)) == ROOM_DELIVERED
    assert bot.sent[0][1] == "a very lo…"
    assert room.chat_history[-1]["content"] == "lead: a very lo…"


def test_build_rooms_validates_voices():
    agents = {"a": Member("a"), "b": Member("b")}
    rooms = build_rooms({"t": {"agents": ["a", "b"], "voices": {"a": "tg_a"}}}, agents, {}.get)
    assert rooms["room:t"].voices == {"a": "tg_a"}
    with pytest.raises(ValueError, match="not on the roster"):
        build_rooms({"t": {"agents": ["a"], "voices": {"zz": "tg"}}}, agents)
    with pytest.raises(ValueError, match="channel name"):
        build_rooms({"t": {"agents": ["a"], "voices": {"a": ""}}}, agents)


def test_schema_checks_voice_channels():
    from praisonai_bot.bots._config_schema import validate_gateway_config

    base = {
        "agents": {"a": {}, "b": {}},
        "channels": {
            "tg_a": {"platform": "telegram", "token": "x", "routes": {"group": "room:t"}},
            "tg_b": {"platform": "telegram", "token": "y"},
        },
    }
    cfg = validate_gateway_config({**base, "rooms": {"t": {"agents": ["a", "b"], "voices": {"a": "tg_a", "b": "tg_b"}}}})
    assert cfg.rooms["t"]["voices"]["b"] == "tg_b"
    with pytest.raises(Exception, match="unknown channel 'tg_c'"):
        validate_gateway_config({**base, "rooms": {"t": {"agents": ["a", "b"], "voices": {"b": "tg_c"}}}})
    with pytest.raises(Exception, match="rooms.t"):
        validate_gateway_config({**base, "rooms": {"t": {"agents": ["a"], "voices": {"b": "tg_b"}}}})
    # Same case-insensitive match as the runtime lookup.
    validate_gateway_config({**base, "rooms": {"t": {"agents": ["a", "b"], "voices": {"a": "TG_A"}}}})
    # A voice with no channels declared at all is still caught.
    with pytest.raises(Exception, match="channel"):
        validate_gateway_config({"agents": {"a": {}}, "rooms": {"t": {"agents": ["a"], "voices": {"a": "tg_a"}}}})


def test_room_delivered_marker_is_silent_in_adapters():
    from praisonai_bot.bots._protocol_mixin import MessageHookMixin

    holder = MessageHookMixin.__new__(MessageHookMixin)
    assert holder.fire_message_sending("1", ROOM_DELIVERED)["cancel"] is True


def test_reply_target_reaches_the_room_through_the_session():
    from praisonai_bot.bots._room import is_room_delivered, reply_target
    from praisonai_bot.bots._session import BotSessionManager

    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer")}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    mgr = BotSessionManager(platform="test")

    async def opted_in():
        with reply_target(room, "-100", "3"):
            return await mgr.chat(room, "u1", "find flats", chat_id="-100")

    out = asyncio.run(opted_in())
    assert is_room_delivered(out)
    assert bots["tg_writer"].sent == [("-100", "writer here", "3")]
    assert REPLY_TARGET.get() is None


def test_paths_that_do_not_opt_in_never_see_the_marker():
    from praisonai_bot.bots._session import BotSessionManager

    bots = {"tg_lead": FakeBot("lead"), "tg_writer": FakeBot("writer")}
    room = _room({"lead": "tg_lead", "writer": "tg_writer"}, bots)
    out = asyncio.run(BotSessionManager(platform="test").chat(room, "u1", "hi", chat_id="-100"))
    assert out == "**lead**: lead here @writer\n\n**writer**: writer here"
    assert bots["tg_lead"].sent == [] and bots["tg_writer"].sent == []


def test_reply_target_is_a_no_op_for_plain_agents():
    from praisonai_bot.bots._room import reply_target

    async def check():
        with reply_target(Member("solo"), "-100"):
            return REPLY_TARGET.get()

    assert asyncio.run(check()) is None


def test_overnight_team_example_validates(monkeypatch):
    """The shipped example config stays valid as the schema changes."""
    from pathlib import Path

    import yaml
    from praisonai_bot.bots._config_schema import validate_gateway_config

    example = Path(__file__).resolve().parents[5] / "examples" / "yaml" / "overnight-team.yaml"
    if not example.exists():
        pytest.skip("example config not present in this checkout")
    for key in ("TG_LEAD", "TG_RESEARCHER", "TG_WRITER", "TG_CRITIC"):
        monkeypatch.setenv(key, "123:abc")
    monkeypatch.setenv("TG_GROUP_ID", "-100123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")

    config = validate_gateway_config(yaml.safe_load(example.read_text()))

    assert set(config.rooms["team"]["voices"]) == {"lead", "researcher", "writer", "critic"}
    assert config.schedules["morning-brief"]["agent"] == "room:team"


def test_gateway_agent_max_budget_caps_room_members():
    from praisonai_bot.gateway.server import WebSocketGateway

    gw = WebSocketGateway()
    gw._create_agents_from_config({"capped": {"instructions": "x", "max_budget": 0.5}, "free": {"instructions": "x"}})
    capped = gw.get_agent("capped")
    assert capped._max_budget == 0.5
    assert capped.clone_for_channel()._max_budget == 0.5  # rooms run on clones
    assert gw.get_agent("free")._max_budget is None
    for bad in (0, -1, "1", True):
        with pytest.raises(ValueError, match="max_budget"):
            WebSocketGateway()._create_agents_from_config({"x": {"max_budget": bad}})
