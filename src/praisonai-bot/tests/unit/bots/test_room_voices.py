"""Room voices: each member posts through its own channel bot."""

import asyncio
import contextvars
import threading

import pytest
from praisonai_bot.bots._room import REPLY_TARGET, GatewayRoom, VoicePost, build_rooms, reply_target
from praisonaiagents.rooms import RoomConfig


class Member:
    def __init__(self, name, mention=None, reply=None):
        self.name, self.mention, self.reply = name, mention, reply
        self.chat_history, self.tools, self.calls = [], [], 0

    def chat(self, prompt, **_):
        self.calls += 1
        text = self.reply or f"{self.name} here"
        if self.mention and self.calls == 1:
            text += f" @{self.mention}"
        return text

    def clone_for_channel(self):
        return Member(self.name, self.mention, self.reply)


def _sender(sent, fail=(), loops=None):
    """A fake gateway voice sender; ``fail`` lists channels that fail to post."""

    async def send(channel, chat_id, thread_id, text):
        if loops is not None:
            loops.append(asyncio.get_running_loop())
        if channel in fail:
            raise RuntimeError("platform down")
        sent.append((channel, chat_id, thread_id, text))
        return VoicePost(shown=True)

    return send


def _room(voices, sender, **cfg):
    members = {"lead": Member("lead", mention="writer"), "writer": Member("writer")}
    config = RoomConfig(name="team", roster=["lead", "writer"], lead="lead", **cfg)
    return GatewayRoom(config, members, voices=voices, voice_sender=sender)


async def _run(room, prompt="find flats", blocking=False, thread_id="", chat_type="supergroup"):
    """Run one turn as the gateway does; return ``(reply, delivered)``."""
    with reply_target(room, "42", thread_id, chat_type) as target:
        if blocking:
            out = await asyncio.get_running_loop().run_in_executor(
                None, contextvars.copy_context().run, room.chat, prompt
            )
        else:
            out = await room.achat(prompt)
    return out, bool(target and target.delivered)


BOTH = {"lead": "tg_lead", "writer": "tg_writer"}
COMBINED = "**lead**: lead here @writer\n\n**writer**: writer here"


def test_channel_clone_keeps_voices_and_isolates_mutable_room_state():
    sent = []
    room = _room(BOTH, _sender(sent))
    clone = room.clone_for_channel()

    assert clone.config == room.config
    assert clone.config.roster is not room.config.roster
    assert clone.voices == room.voices and clone.voices is not room.voices
    assert clone.agents["lead"] is not room.agents["lead"]
    assert clone.routing == room.routing
    assert asyncio.run(_run(clone)) == (COMBINED, True)
    assert [channel for channel, *_ in sent] == ["tg_lead", "tg_writer"]
    assert room.agents["lead"].calls == 0
    assert room.chat_history == []


def test_each_member_posts_through_its_own_bot_in_order():
    sent = []
    room = _room(BOTH, _sender(sent))
    out, delivered = asyncio.run(_run(room))
    assert delivered and out == COMBINED  # still returned for the session record
    assert sent == [("tg_lead", "42", "", "lead here @writer"), ("tg_writer", "42", "", "writer here")]
    assert [m["content"] for m in room.chat_history][1:] == ["lead: lead here @writer", "writer: writer here"]


def test_blocking_path_posts_on_the_gateway_loop():
    sent, loops = [], []
    room = _room(BOTH, _sender(sent, loops=loops))

    async def go():
        result = await _run(room, blocking=True, thread_id="7")
        return result, asyncio.get_running_loop()

    (out, delivered), gateway_loop = asyncio.run(go())
    assert delivered and sent[-1] == ("tg_writer", "42", "7", "writer here")
    assert loops and all(loop is gateway_loop for loop in loops)


def test_unvoiced_and_failed_turns_stay_in_the_reply():
    sent = []
    room = _room(BOTH, _sender(sent, fail={"tg_writer"}))
    out, delivered = asyncio.run(_run(room))
    assert not delivered and out == "**writer**: writer here"
    assert sent == [("tg_lead", "42", "", "lead here @writer")]

    # An unvoiced first turn holds back later voices so the group keeps the order.
    room = _room({"writer": "tg_writer"}, _sender(sent := []))
    out, delivered = asyncio.run(_run(room))
    assert not delivered and out == COMBINED and sent == []


def test_a_sender_that_declines_keeps_the_turn():
    async def declines(channel, chat_id, thread_id, text):
        return VoicePost(rest=text)

    room = _room(BOTH, declines)
    out, delivered = asyncio.run(_run(room))
    assert not delivered and out == COMBINED


def test_a_partly_posted_turn_resends_only_the_unsent_tail():
    async def partial(channel, chat_id, thread_id, text):
        if channel == "tg_writer":
            return VoicePost(shown=True, rest="here")  # "writer" was accepted
        return VoicePost(shown=True)

    room = _room(BOTH, partial)
    out, delivered = asyncio.run(_run(room))
    assert not delivered and out == "**writer**: here"
    assert room.chat_history[-1]["content"] == "writer: writer here"


@pytest.mark.parametrize("chat_type", ["private", "channel", ""])
def test_voices_only_post_in_a_group_or_supergroup(chat_type):
    sent = []
    room = _room(BOTH, _sender(sent))
    out, delivered = asyncio.run(_run(room, chat_type=chat_type))
    assert not delivered and out == COMBINED and sent == []


def test_a_plain_group_posts_like_a_supergroup():
    sent = []
    out, delivered = asyncio.run(_run(_room(BOTH, _sender(sent)), chat_type="group"))
    assert delivered and len(sent) == 2


class Broken(Member):
    def chat(self, prompt, **_):
        raise RuntimeError("model down")

    def clone_for_channel(self):
        return Broken(self.name)


def test_a_later_failure_keeps_posted_turns_and_tells_the_group():
    sent = []
    members = {"lead": Member("lead", mention="writer"), "writer": Broken("writer")}
    room = GatewayRoom(
        RoomConfig(name="team", roster=["lead", "writer"], lead="lead"),
        members, voices=BOTH, voice_sender=_sender(sent),
    )
    out, delivered = asyncio.run(_run(room))
    assert not delivered and "stopped early" in out and "lead here" not in out
    assert sent == [("tg_lead", "42", "", "lead here @writer")]
    assert room.chat_history[-1]["content"] == "lead: lead here @writer"


def test_a_cancel_after_a_post_keeps_the_posted_turn():
    class Cancelled(Member):
        def chat(self, prompt, **_):
            raise InterruptedError("stopped by user")

        def clone_for_channel(self):
            return Cancelled(self.name)

    sent = []
    members = {"lead": Member("lead", mention="writer"), "writer": Cancelled("writer")}
    room = GatewayRoom(
        RoomConfig(name="team", roster=["lead", "writer"], lead="lead"),
        members, voices=BOTH, voice_sender=_sender(sent),
    )
    out, delivered = asyncio.run(_run(room))
    assert not delivered and "stopped early" in out
    assert room.chat_history[-1]["content"] == "lead: lead here @writer"

    # Nothing reached the group yet: the cancel propagates as before.
    room = GatewayRoom(
        RoomConfig(name="team", roster=["lead", "writer"], lead="lead"),
        members, voices={"writer": "tg_writer"}, voice_sender=_sender([]),
    )
    with pytest.raises(InterruptedError):
        asyncio.run(_run(room))
    assert room.chat_history == []


def test_a_failure_before_any_post_is_raised():
    members = {"lead": Member("lead", mention="writer"), "writer": Broken("writer")}
    room = GatewayRoom(
        RoomConfig(name="team", roster=["lead", "writer"], lead="lead"),
        members, voices={"writer": "tg_writer"}, voice_sender=_sender([]),
    )
    with pytest.raises(RuntimeError, match="model down"):
        asyncio.run(_run(room))
    assert room.chat_history == []


def test_without_reply_target_voices_fall_back_to_combined_reply():
    sent = []
    room = _room(BOTH, _sender(sent))
    assert room.chat("scheduled run, no chat") == COMBINED
    assert sent == []


def test_no_voices_output_unchanged():
    out, delivered = asyncio.run(_run(_room(None, None)))
    assert not delivered and out == COMBINED


def test_a_failed_repeat_of_the_same_text_is_not_dropped():
    sent = []

    async def fail_third(channel, chat_id, thread_id, text):
        if len(sent) == 2:  # a's second, identical "same @b"
            raise RuntimeError("platform down")
        sent.append(text)
        return VoicePost(shown=True)

    members = {"a": Member("a", reply="same @b"), "b": Member("b", reply="ok @a")}
    room = GatewayRoom(
        RoomConfig(name="t", roster=["a", "b"], lead="a", max_rounds=3),
        members, voices={"a": "tg_a", "b": "tg_b"}, voice_sender=fail_third,
    )
    out, delivered = asyncio.run(_run(room))
    turns = [m["content"].split(": ", 1) for m in room.chat_history if m["role"] == "assistant"]
    assert len(turns) >= 3 and sent == ["same @b", "ok @a"] and not delivered
    # Everything from the failed repeat on, in turn order, and nothing before it.
    assert out == "\n\n".join(f"**{who}**: {text}" for who, text in turns[2:])


def test_blank_voiced_turn_is_not_shown():
    sent = []
    room = GatewayRoom(
        RoomConfig(name="t", roster=["lead"]),
        {"lead": Member("lead", reply="   ")},
        voices={"lead": "tg"}, voice_sender=_sender(sent),
    )
    out, delivered = asyncio.run(_run(room))
    assert delivered and sent == []


def test_build_rooms_validates_voices():
    agents = {"a": Member("a"), "b": Member("b")}
    rooms = build_rooms({"t": {"agents": ["a", "b"], "voices": {"a": "tg_a"}}}, agents, _sender([]))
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
    # A voice must be a Telegram channel; anything else fails at load.
    with pytest.raises(Exception, match="not a Telegram channel"):
        validate_gateway_config({
            **base,
            "channels": {**base["channels"], "dc": {"platform": "discord", "token": "z"}},
            "rooms": {"t": {"agents": ["a", "b"], "voices": {"a": "dc"}}},
        })
    # A voice with no channels declared at all is still caught.
    with pytest.raises(Exception, match="channel"):
        validate_gateway_config({"agents": {"a": {}}, "rooms": {"t": {"agents": ["a"], "voices": {"a": "tg_a"}}}})


def test_reply_target_reaches_the_room_through_the_session():
    from praisonai_bot.bots._session import BotSessionManager

    sent = []
    room = _room(BOTH, _sender(sent))
    mgr = BotSessionManager(platform="test")

    async def opted_in():
        with reply_target(room, "-100", "3", "supergroup") as target:
            await mgr.chat(room, "u1", "find flats", chat_id="-100")
        return target.delivered

    assert asyncio.run(opted_in()) is True
    assert sent[-1] == ("tg_writer", "-100", "3", "writer here")
    assert REPLY_TARGET.get() is None


def test_paths_that_do_not_opt_in_get_the_combined_reply():
    from praisonai_bot.bots._session import BotSessionManager

    sent = []
    room = _room(BOTH, _sender(sent))
    out = asyncio.run(BotSessionManager(platform="test").chat(room, "u1", "hi", chat_id="-100"))
    assert out == COMBINED and sent == []


def test_reply_target_is_a_no_op_for_plain_agents():
    async def check():
        with reply_target(Member("solo"), "-100", "", "supergroup") as target:
            return target, REPLY_TARGET.get()

    assert asyncio.run(check()) == (None, None)


def test_team_chat_example_validates(monkeypatch):
    """The shipped example config stays valid as the schema changes."""
    from pathlib import Path

    import yaml
    from praisonai_bot.bots._config_schema import validate_gateway_config

    example = Path(__file__).resolve().parents[5] / "examples" / "yaml" / "team-chat.yaml"
    if not example.exists():
        pytest.skip("example config not present in this checkout")
    for key in ("TG_LEAD", "TG_RESEARCHER", "TG_WRITER", "TG_CRITIC"):
        monkeypatch.setenv(key, "123:abc")
    monkeypatch.setenv("TG_GROUP_ID", "-100123")
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "42")

    config = validate_gateway_config(yaml.safe_load(example.read_text()))

    assert set(config.rooms["team"]["voices"]) == {"lead", "researcher", "writer", "critic"}
    assert config.schedules["morning-brief"]["agent"] == "room:team"


# ── gateway wiring ─────────────────────────────────────────────────────


def test_gateway_agent_limits_reach_room_member_clones(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    from praisonai_bot.gateway.server import WebSocketGateway

    gw = WebSocketGateway()
    gw._create_agents_from_config({
        "capped": {"instructions": "x", "max_budget": 0.5, "max_execution_time": 30, "max_steps": 4},
        "free": {"instructions": "x"},
    })
    capped = gw.get_agent("capped")
    clone = capped.clone_for_channel()  # rooms run on clones
    assert capped._max_budget == clone._max_budget == 0.5
    assert capped.max_execution_time == clone.max_execution_time == 30
    assert capped.execution.resolved_max_steps() == clone.execution.resolved_max_steps() == 4
    assert gw.get_agent("free")._max_budget is None


def test_standalone_bot_agent_limits_reach_the_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_ENV_FILE", str(tmp_path / "no.env"))
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "duckduckgo")  # the handler writes it
    import praisonai_bot.bots as bots
    from praisonai_bot.cli.features import bots_cli

    built = []
    monkeypatch.setattr(bots, "TelegramBot", lambda token, agent, **kw: built.append(agent))
    monkeypatch.setattr(bots_cli, "_run_bot", lambda bot: None)
    config = tmp_path / "bot.yaml"
    config.write_text(
        "platform: telegram\ntoken: x\nagent:\n"
        "  max_budget: 0.5\n  max_execution_time: 30\n  max_steps: 4\n"
    )

    bots_cli.BotHandler().start_from_config(str(config))

    agent = built[0]
    assert (agent._max_budget, agent.max_execution_time) == (0.5, 30)
    assert agent.execution.resolved_max_steps() == 4


@pytest.mark.parametrize("key", ["max_budget", "max_execution_time", "max_steps"])
@pytest.mark.parametrize("bad", [0, -1, "1", True, float("nan"), float("inf")])
def test_gateway_rejects_bad_agent_limits(key, bad, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    from praisonai_bot.bots._config_schema import AgentConfigSchema
    from praisonai_bot.gateway.server import WebSocketGateway

    with pytest.raises(ValueError, match=key):
        WebSocketGateway()._create_agents_from_config({"x": {key: bad}})
    with pytest.raises(Exception, match=key):
        AgentConfigSchema.model_validate({key: bad})


class _Bot:
    platform = "telegram"

    def __init__(self, cancel=False):
        self.cancel, self.sent = cancel, []

    def fire_message_sending(self, chat_id, content, reply_to=None):
        return {"content": content.replace("SECRET", "***"), "cancel": self.cancel}

    async def send_message(self, chat_id, content, **kw):
        self.sent.append((chat_id, content, kw.get("thread_id")))


class _Router:
    def __init__(self, accept=None):
        self.calls, self.accept = [], accept  # ``accept``: how many sends succeed

    async def deliver(self, target, text):
        if self.accept is not None and len(self.calls) >= self.accept:
            return False
        self.calls.append((target, text))
        return True


DONE = VoicePost(shown=True)


def _gateway(bot, router=None):
    from praisonai_bot.gateway.server import WebSocketGateway

    class Gateway(WebSocketGateway):
        delivery_router = router  # None: the router could not be built

    gw = Gateway()
    gw._resolve_channel_bot = lambda name: bot if name == "tg" else None
    return gw


def test_post_room_voice_uses_the_delivery_router_after_the_gate():
    router = _Router()
    gw = _gateway(_Bot(), router)
    assert asyncio.run(gw._post_room_voice("tg", "-100", "9", "key SECRET")) == DONE
    assert router.calls == [("tg:-100:9", "key ***")]
    assert asyncio.run(gw._post_room_voice("tg", "-100", "", "hi")) == DONE
    assert router.calls[-1] == ("tg:-100", "hi")


class _AsyncBot(_Bot):
    async def afire_message_sending(self, chat_id, content, reply_to=None):
        return super().fire_message_sending(chat_id, content)

    def fire_message_sending(self, *args, **kwargs):
        raise AssertionError("a slow hook would hold up the gateway")


@pytest.mark.parametrize("bot", [_Bot, _AsyncBot])
def test_post_room_voice_cancelled_by_the_gate_counts_as_handled(bot):
    router = _Router()
    gw = _gateway(bot(cancel=True), router)
    assert asyncio.run(gw._post_room_voice("tg", "-100", "", "NO_REPLY")) == VoicePost()
    assert router.calls == []


def test_post_room_voice_without_router_sends_directly_and_unknown_channel_fails():
    bot = _Bot()
    gw = _gateway(bot)
    assert asyncio.run(gw._post_room_voice("tg", "-100", "9", "hi")) == DONE
    assert bot.sent == [("-100", "hi", "9")]
    assert asyncio.run(gw._post_room_voice("missing", "-100", "", "hi")) == VoicePost(rest="hi")


def test_post_room_voice_needs_a_telegram_channel():
    bot = _Bot()
    bot.platform = "discord"
    router = _Router()
    gw = _gateway(bot, router)
    assert asyncio.run(gw._post_room_voice("tg", "-100", "", "hi")) == VoicePost(rest="hi")
    assert router.calls == []


def _long_bot():
    from types import SimpleNamespace

    bot = _Bot()
    bot.config = SimpleNamespace(max_message_length=10)
    return bot


def test_post_room_voice_splits_to_the_platform_limit():
    router = _Router()
    gw = _gateway(_long_bot(), router)
    assert asyncio.run(gw._post_room_voice("tg", "-100", "", "first part.\n\nsecond part")) == DONE
    assert len(router.calls) >= 2 and all(len(text) <= 10 for _, text in router.calls)


def test_stuck_cross_loop_post_times_out_and_keeps_the_turn(monkeypatch):
    import praisonai_bot.bots._room as room_mod

    monkeypatch.setattr(room_mod, "_VOICE_POST_TIMEOUT", 0.2)
    gateway_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=gateway_loop.run_forever, daemon=True)
    thread.start()
    try:
        async def stuck(channel, chat_id, thread_id, text):
            await asyncio.sleep(30)
            return True

        room = _room({"lead": "tg_lead"}, stuck)
        target = room_mod.ReplyTarget(chat_id="1", thread_id="", loop=gateway_loop)
        assert asyncio.run(room._post_voice(target, "lead", "hi")) == VoicePost(rest="hi")
    finally:
        gateway_loop.call_soon_threadsafe(gateway_loop.stop)
        thread.join(2)


def test_real_router_reads_the_voice_topic_segment():
    from praisonai_bot.bots.delivery import DeliveryRouter

    class _BotOS:
        def get_bot(self, name):
            return object() if name == "tg_lead" else None

    router = DeliveryRouter(_BotOS())
    assert router.resolve("tg_lead:-100123:77") == ("tg_lead", "-100123", "77")
    assert router.resolve("tg_lead:-100123") == ("tg_lead", "-100123", None)


def test_post_room_voice_returns_only_the_unaccepted_chunks():
    router = _Router(accept=1)
    gw = _gateway(_long_bot(), router)
    post = asyncio.run(gw._post_room_voice("tg", "-100", "", "first part.\n\nsecond part"))
    assert post.shown and post.rest and router.calls
    accepted = router.calls[0][1]
    assert accepted not in post.rest and "second" in post.rest

    nothing = asyncio.run(_gateway(_long_bot(), _Router(accept=0))._post_room_voice("tg", "-100", "", "first part."))
    assert not nothing.shown and nothing.rest


def test_timed_out_voice_send_keeps_prior_chunks_out_of_fallback(monkeypatch):
    import praisonai_bot.bots._room as room_module

    class SlowRouter(_Router):
        async def deliver(self, target, text):
            sent = await super().deliver(target, text)
            if not sent:
                await asyncio.sleep(30)
            return sent

    monkeypatch.setattr(room_module, "_VOICE_POST_TIMEOUT", 0.1)
    router = SlowRouter(accept=1)
    gw = _gateway(_long_bot(), router)
    post = asyncio.run(gw._post_room_voice("tg", "-100", "", "first part.\n\nsecond part"))
    assert post.shown and post.rest
    assert router.calls[0][1] not in post.rest
    assert "second" in post.rest


def test_failed_voice_send_is_not_stored_because_the_primary_reply_carries_it(tmp_path):
    from praisonai_bot.bots._dlq import OutboundDLQ
    from praisonai_bot.bots._resilience import deliver_with_retry

    store = OutboundDLQ(path=tmp_path / "outbound.sqlite")

    class StoringBot(_Bot):
        async def send_message(self, chat_id, content, **kw):
            async def send():
                raise ValueError("chat not found")

            await deliver_with_retry(
                send, parked_store=store, reply_data={"channel_id": chat_id, "reply_text": content})

    assert asyncio.run(_gateway(StoringBot())._post_room_voice("tg", "-100", "", "hi")) == VoicePost(rest="hi")
    assert store.size() == 0


def test_a_task_cancel_after_a_post_keeps_the_posted_turn_and_cancels():
    """A task cancel on the group path keeps posted turns (from the room's
    transcript, opener excluded) and still raises the cancel."""

    class Slow(Member):
        async def achat(self, prompt, **_):
            await asyncio.sleep(5)
            return "too late"

        def clone_for_channel(self):
            return Slow(self.name)

    sent = []
    members = {"lead": Member("lead", mention="writer"), "writer": Slow("writer")}
    room = GatewayRoom(
        RoomConfig(name="team", roster=["lead", "writer"], lead="lead"),
        members, voices=BOTH, voice_sender=_sender(sent),
    )

    async def go():
        task = asyncio.create_task(_run(room))
        while not sent:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert sent == [("tg_lead", "42", "", "lead here @writer")]
    assert [m["content"] for m in room.chat_history] == ["find flats", "lead: lead here @writer"]


def test_a_cancel_during_a_voice_post_keeps_that_turn():
    """The room records a turn only after its reply returns; a stop while the
    turn is being posted still keeps it, so a retry does not post it again."""
    sent, posting = [], asyncio.Event()

    async def send(channel, chat_id, thread_id, text):
        sent.append((channel, text))
        if channel == "tg_writer":
            posting.set()
            await asyncio.sleep(5)  # stopped here, mid-post
        return VoicePost(shown=True)

    room = _room(BOTH, send)

    async def go():
        task = asyncio.create_task(_run(room))
        await posting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert [m["content"] for m in room.chat_history] == [
        "find flats", "lead: lead here @writer", "writer: writer here",
    ]


def test_gateway_agent_gets_its_tool_retry_policy():
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    gateway._create_agents_from_config({"a": {"model": "gpt-4o-mini", "tool_retry_policy": {"max_attempts": 5}}})
    assert gateway.get_agent("a")._tool_retry_policy.max_attempts == 5
    with pytest.raises(ValueError, match="agents.b"):
        gateway._create_agents_from_config({"b": {"model": "gpt-4o-mini", "tool_retry_policy": "fast"}})


def test_a_bad_tool_retry_policy_rejects_the_reload_and_keeps_the_agents(tmp_path):
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    gateway._create_agents_from_config({"a": {"model": "gpt-4o-mini"}})
    path = tmp_path / "gateway.yaml"
    path.write_text("agents:\n  a:\n    model: gpt-4o-mini\n    tool_retry_policy: fast\n"
                    "channels:\n  telegram:\n    token: t\n")

    asyncio.run(gateway._reload_config_locked(str(path)))

    assert gateway.get_agent("a") is not None
    assert "tool_retry_policy" in gateway._reload_status.error


@pytest.mark.parametrize("extra,expected_attempts", [
    ({"max_retry_limit": 5}, 6),
    ({"execution": {"max_retry_limit": 0}}, 1),
    ({"execution": "fast"}, 2),
    ({}, 3),
])
def test_gateway_agent_tool_retry_policy_honors_max_retry_limit(extra, expected_attempts):
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    gateway._create_agents_from_config({
        "a": {"model": "gpt-4o-mini", "tool_retry_policy": {"delay": 0.5}, **extra},
    })
    assert gateway.get_agent("a")._tool_retry_policy.max_attempts == expected_attempts


def test_reload_validates_tool_retry_policy_with_max_retry_limit(tmp_path):
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway()
    gateway._create_agents_from_config({"a": {"model": "gpt-4o-mini"}})
    path = tmp_path / "gateway.yaml"
    path.write_text(
        "agents:\n"
        "  a:\n"
        "    model: gpt-4o-mini\n"
        "    max_retry_limit: -1\n"
        "    tool_retry_policy:\n"
        "      delay: 0.5\n"
        "channels:\n"
        "  telegram:\n"
        "    token: t\n"
    )

    asyncio.run(gateway._reload_config_locked(str(path)))

    assert gateway.get_agent("a") is not None
    assert "tool_retry_policy" in gateway._reload_status.error
    assert "max_attempts" in gateway._reload_status.error
