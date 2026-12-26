"""Gateway enactment of multi-agent rooms (Issue #5768)."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from praisonaiagents.rooms import RoomConfig

from praisonai_bot.bots._room import GatewayRoom, build_rooms


class FakeAgent:
    """Sync agent stub that records prompts and optionally @-mentions a peer."""

    def __init__(self, name, mention=None):
        self.name = name
        self.mention = mention
        self.chat_history = ["own-history"]
        self.prompts = []
        self.tools = []

    def chat(self, prompt, attachments=None, cancel_token=None):
        assert self.chat_history == []  # member runs on a clean slate
        self.prompts.append(prompt)
        self.seen = {"attachments": attachments, "tools": list(self.tools)}
        reply = f"{self.name} says hi"
        if self.mention and len(self.prompts) == 1:
            reply += f" @{self.mention}"
        return reply

    def clone_for_channel(self):
        return FakeAgent(self.name, self.mention)


def _room(routing="mentions", **kw):
    agents = {"researcher": FakeAgent("researcher", mention="critic"),
              "critic": FakeAgent("critic")}
    cfg = RoomConfig(name="standup", roster=["researcher", "critic"], **kw)
    room = GatewayRoom(cfg, agents, routing=routing)
    return room, room.agents


def test_room_runs_bounded_turns_and_records_transcript():
    room, agents = _room()
    out = room.chat("plan the release")

    # Round 0: everyone once; round 1: only the @-mentioned critic.
    assert out.count("**researcher**") == 1
    assert out.count("**critic**") == 2
    assert [m["content"].split(":")[0] for m in room.chat_history] == [
        "plan the release", "researcher", "critic", "critic"
    ]
    # Member history restored, and the critic saw the shared transcript.
    assert agents["critic"].chat_history == ["own-history"]
    assert "researcher: researcher says hi @critic" in agents["critic"].prompts[0]


def test_room_resumes_from_persisted_history():
    room, _ = _room()
    room.chat("first")
    persisted = list(room.chat_history)

    # Simulate a restart: a fresh room is handed the persisted transcript.
    fresh, agents = _room()
    fresh.chat_history = persisted
    fresh.chat("second")
    assert len(fresh.chat_history) > len(persisted)
    assert "first" in agents["researcher"].prompts[0]


@pytest.mark.parametrize("routing", [None, "mentions", "auto"])
def test_custom_encrypted_store_controls_session_history(tmp_path, monkeypatch, routing):
    pytest.importorskip("cryptography")
    from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    class FilteredStore(EncryptedSessionStore):
        def get_chat_history(self, session_id, max_messages=None):
            return [m for m in super().get_chat_history(session_id, max_messages)
                    if m["role"] == "user"]

    store = FilteredStore(DefaultSessionStore(session_dir=str(tmp_path)), generate_session_key())
    mgr = BotSessionManager(platform="test", store=store)
    key = mgr._session_key("alice")
    store.add_user_message(key, "visible question")
    store.add_assistant_message(key, "critic: filtered reply")
    exported = mgr.export_history("alice")
    assert mgr._read_rewrite_history("alice") == exported
    if routing is None:
        class Reader:
            chat_history = []

            def chat(self, prompt):
                return str(self.chat_history)

        reply = asyncio.run(mgr.chat(Reader(), "alice", "continue"))
        assert "visible question" in reply and "filtered reply" not in reply
    else:
        room, agents = _room(routing=routing)
        asyncio.run(mgr.chat(room, "alice", "@critic continue"))
        prompt = agents["critic"].prompts[-1]
        assert "visible question" in prompt and "filtered reply" not in prompt
    assert exported == [{"role": "user", "content": "visible question"}]

    # A successful write leaves a warm cache. The store may filter every row.
    mgr.seed_history("alice", [{"role": "assistant", "content": "filtered reply"}])
    assert mgr._load_history("alice", preserve_room_routing=routing == "auto") == []
    assert mgr.export_history("alice") == []
    monkeypatch.setattr(store, "get_chat_history", Mock(side_effect=OSError("unavailable")))
    with pytest.raises(OSError, match="unavailable"):
        mgr._read_rewrite_history("alice")


@pytest.mark.parametrize("backend", ["plain", "encrypted", "legacy-encrypted"])
def test_deliveries_preserve_completed_room_decision_after_restart(tmp_path, monkeypatch, backend):
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    if backend != "plain":
        pytest.importorskip("cryptography")
        from praisonaiagents.session.encrypted_store import EncryptedSessionStore, generate_session_key
        key = generate_session_key()
        if backend == "legacy-encrypted":
            # Older SDK wrappers delegate optional writes to their backend.
            monkeypatch.setattr(EncryptedSessionStore, "__getattr__", lambda self, name: getattr(self._store, name))

    def restart():
        store = DefaultSessionStore(session_dir=str(tmp_path))
        if backend != "plain":
            store = EncryptedSessionStore(store, key)
        return BotSessionManager(platform="test", store=store)

    select = AsyncMock(return_value=["critic"])
    monkeypatch.setattr("praisonai_bot.bots._room._select_recipients", select)
    room, _ = _room(routing="auto")
    asyncio.run(restart().chat(room, "alice", "review this"))
    mgr = restart()
    assert mgr.record_passive("alice", "group update")
    assert mgr._add_mirror_entry_sync("alice", {"role": "assistant", "content": "notification", "mirror": True})
    asyncio.run(mgr._append_delivered_exchange("alice", "scheduled question", "scheduled reply"))

    if backend != "plain":
        raw_store = DefaultSessionStore(session_dir=str(tmp_path))
        messages = raw_store.get_session(mgr._session_key("alice")).messages
        assert set(messages[0].metadata) == {"__enc__"}
        assert all(m.content.startswith(EncryptedSessionStore.PREFIX) for m in messages)

    fresh, _ = _room(routing="auto")
    restore = Mock(wraps=fresh._to_events)
    monkeypatch.setattr(fresh, "_to_events", restore)
    asyncio.run(restart().chat(fresh, "alice", "@critic continue"))
    history = restore.call_args.args[0]
    assert history[0]["metadata"]["room_routing"]["recipients"] == ["critic"]
    assert [m["content"] for m in history[-4:]] == [
        "group update", "notification", "scheduled question", "scheduled reply",
    ]
    select.assert_awaited_once()


@pytest.fixture
def selector_config(tmp_path, monkeypatch):
    from praisonaiagents.config import loader

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    config = loader.PraisonConfig(defaults=loader.DefaultsConfig(small_model="gpt-4o-mini"))
    monkeypatch.setattr(loader, "_config_cache", config)
    monkeypatch.setattr(loader, "_config_loaded", True)
    monkeypatch.setattr(loader, "_defaults_has_values", None)


@pytest.mark.parametrize("selection", ['["researcher"]', '```json\n["researcher"]\n```'])
def test_auto_room_routes_and_replays_after_store_restart(tmp_path, monkeypatch, selector_config, selection):
    from praisonaiagents import Agent
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for key in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(key, raising=False)
    message = SimpleNamespace(content=selection, role="assistant", tool_calls=None)
    choice = SimpleNamespace(message=message, index=0, finish_reason="stop")
    select = AsyncMock(return_value=SimpleNamespace(choices=[choice], usage=None))
    monkeypatch.setattr(OpenAIClient, "acreate_completion", select)

    def example_tool() -> str:
        """Return an example value."""
        return "example"

    monkeypatch.setattr(Agent, "_merge_plugin_tools", lambda agent: agent.tools.append(example_tool))
    agents = {"researcher": FakeAgent("researcher", mention="critic"), "critic": FakeAgent("critic")}
    cfg = {"desk": {"agents": list(agents), "routing": "auto"}}
    room = build_rooms(cfg, agents)["room:desk"]
    room.agents["researcher"].role = room.agents["critic"].role = "Assistant"
    room.agents["researcher"].goal = "Find primary sources"
    room.agents["critic"].goal = "Evaluate claims"
    store_dir = str(tmp_path / "sessions")
    mgr = BotSessionManager(platform="test", store=DefaultSessionStore(session_dir=store_dir))
    out = asyncio.run(mgr.chat(room, "alice", "review this"))
    assert out.count("**researcher**") == out.count("**critic**") == 1
    select.assert_awaited_once()
    request = select.await_args
    messages = request.kwargs.get("messages") or request.args[0]
    payload = json.loads(messages[-1]["content"])
    assert payload["message"] == "review this"
    assert payload["roster"] == {
        "researcher": {"role": "Assistant", "goal": "Find primary sources"},
        "critic": {"role": "Assistant", "goal": "Evaluate claims"},
    }
    assert not request.kwargs.get("tools")

    fresh = build_rooms(cfg, agents)["room:desk"]
    mgr = BotSessionManager(platform="test", store=DefaultSessionStore(session_dir=store_dir))
    assert all("metadata" not in m for m in mgr.export_history("alice"))
    restore = Mock(wraps=fresh._to_events)
    monkeypatch.setattr(fresh, "_to_events", restore)
    asyncio.run(mgr.chat(fresh, "alice", "@critic continue after restart"))
    history = restore.call_args.args[0]
    assert [m["content"] for m in history] == [
        "review this", "researcher: researcher says hi @critic", "critic: critic says hi",
    ]
    assert history[0]["metadata"]["room_routing"]["recipients"] == ["researcher"]
    events = fresh._to_events(history)
    assert events[0].recipients == ("researcher",)
    assert [(t.speaker, t.round) for t in events[1:]] == [("researcher", 0), ("critic", 1)]
    planner = fresh._planner()
    assert planner.plan_next(list(agents), events[:1]) == "researcher"
    assert planner.plan_next(list(agents), events) is None
    select.assert_awaited_once()

    mentions = build_rooms({"desk": {**cfg["desk"], "routing": "mentions"}}, agents)["room:desk"]
    mgr = BotSessionManager(platform="test", store=DefaultSessionStore(session_dir=store_dir))
    asyncio.run(mgr.chat(mentions, "alice", "@critic continue in mentions mode"))
    restored = mgr._load_history("alice", preserve_room_routing=True)
    assert restored[0]["metadata"]["room_routing"]["recipients"] == ["researcher"]

    # The delivery mirror and a member reply can be combined by the session
    # manager. The member's original text must survive into the next prompt.
    mgr = BotSessionManager(platform="test")
    mgr.seed_history("alice", history)
    assert mgr._add_mirror_entry_sync("alice", {"role": "assistant", "content": "Job finished", "mirror": True})
    asyncio.run(mgr.chat(fresh, "alice", "@critic continue"))
    prompt = fresh.agents["critic"].prompts[-1]
    # The mirror keeps its text while remaining inside the member's turn.
    assert "critic: critic says hi\n    \n    Job finished\nuser: @critic continue" in prompt
    assert "researcher: researcher says hi" in prompt
    select.assert_awaited_once()


def test_failed_room_read_keeps_history(tmp_path, monkeypatch):
    from praisonaiagents.session.store import DefaultSessionStore
    from praisonai_bot.bots._session import BotSessionManager

    def restart():
        store = DefaultSessionStore(session_dir=str(tmp_path))
        return BotSessionManager(platform="test", store=store)

    room, _ = _room(routing="mentions")
    asyncio.run(restart().chat(room, "alice", "@critic first turn"))
    mgr = restart()
    old_history = mgr.export_history("alice")
    load = mgr._store._load_session_from_disk
    monkeypatch.setattr(
        mgr._store, "_load_session_from_disk", Mock(side_effect=OSError("unavailable")),
    )
    with pytest.raises(OSError, match="unavailable"):
        asyncio.run(mgr.chat(room, "alice", "@critic second turn"))
    monkeypatch.setattr(mgr._store, "_load_session_from_disk", load)
    assert mgr.export_history("alice") == old_history


def test_export_keeps_room_routing_metadata_local():
    from praisonai_bot.bots._session import BotSessionManager

    mgr = BotSessionManager(platform="test")
    history = [{
        "role": "user", "content": "question",
        "metadata": {"room_routing": {"recipients": ["critic"]}, "custom": True},
    }]
    mgr.seed_history("alice", history)

    assert mgr.export_history("alice") == [
        {"role": "user", "content": "question", "metadata": {"custom": True}},
    ]
    assert mgr._load_history("alice", preserve_room_routing=True) == history


@pytest.mark.parametrize(("prompt", "options", "expected"), [
    ("@critic help", {}, ["critic"]),
    ("@all help", {}, ["researcher", "critic"]),
    ("help", {"lead": "critic"}, ["critic"]),
    ("help", {"max_messages": 1}, []),
])
def test_auto_respects_existing_addressing(monkeypatch, prompt, options, expected):
    select = AsyncMock()
    monkeypatch.setattr("praisonai_bot.bots._room._select_recipients", select)
    room, _ = _room(routing="auto", max_rounds=1, **options)
    room.chat(prompt)
    assert [e.speaker for e in room._to_events(room.chat_history)[1:]] == expected
    select.assert_not_awaited()


@pytest.mark.parametrize(("answer", "expected"), [
    (["critic", "unknown", "critic"], ["critic"]),
    (["critic", "researcher"], ["researcher", "critic"]),
    ([], ["researcher", "critic"]),
    ("critic", ["researcher", "critic"]),
])
def test_auto_validates_selected_members(monkeypatch, answer, expected):
    select = AsyncMock(return_value=answer)
    monkeypatch.setattr("praisonai_bot.bots._room._select_recipients", select)
    room, _ = _room(routing="auto", max_rounds=1)
    room.chat("help")
    assert room.chat_history[0]["metadata"]["room_routing"]["recipients"] == expected
    assert [e.speaker for e in room._to_events(room.chat_history)[1:]] == expected


def test_schema_rejects_unknown_routing():
    from praisonai_bot.bots._config_schema import validate_gateway_config

    with pytest.raises(ValueError, match="rooms.desk.*routing"):
        validate_gateway_config({"rooms": {"desk": {"agents": ["a"], "routing": "typo"}}})


@pytest.mark.parametrize(("routing", "lead", "address", "calls"), [
    ("mentions", None, "", ["desk", "billing", "shipping"]),
    ("mentions", None, "@shipping ", ["shipping"]),
    ("mentions", "desk", "", ["desk"]),
    ("auto", None, "", ["selector", "shipping"]),
])
def test_single_round_support_room_call_count(monkeypatch, routing, lead, address, calls):
    """Count dispatches with a fixed selector response, independent of a provider."""
    select = AsyncMock(return_value=["shipping"])
    monkeypatch.setattr("praisonai_bot.bots._room._select_recipients", select)
    ids = ["desk", "billing", "shipping"]
    agents = {aid: FakeAgent(aid) for aid in ids}
    room = GatewayRoom(RoomConfig("support", ids, max_rounds=1, lead=lead), agents, routing=routing)
    room.chat(address + "Tracking says delivered but my parcel never arrived.")
    requested = ["selector"] * select.await_count
    requested.extend(e.speaker for e in room._to_events(room.chat_history)[1:])
    assert requested == calls


def test_auto_selection_shares_room_cancellation(monkeypatch, selector_config):
    from praisonaiagents import Agent

    stop = asyncio.Event()
    selecting = asyncio.Event()

    async def select(agent, prompt, *, cancel_token=None, **kwargs):
        selecting.set()
        assert cancel_token is stop
        await cancel_token.wait()
        raise InterruptedError("cancelled")

    monkeypatch.setattr(Agent, "achat", select)
    room, members = _room(routing="auto")

    async def stop_during_selection():
        task = asyncio.create_task(room.achat("choose", cancel_token=stop))
        await asyncio.wait_for(selecting.wait(), timeout=2)
        stop.set()
        with pytest.raises(InterruptedError, match="cancelled"):
            await asyncio.wait_for(task, timeout=2)

    asyncio.run(stop_during_selection())
    assert all(not member.prompts for member in members.values())
    assert room.chat_history == []


def test_room_async_path():
    room, _ = _room(max_rounds=1)
    out = asyncio.run(room.achat("hello"))
    assert out.count("**critic**") == 1


def test_build_rooms_from_yaml_block_warns_on_missing_member(caplog):
    agents = {"researcher": FakeAgent("researcher")}
    rooms = build_rooms(
        {"standup": {"agents": ["researcher", "ghost"], "max_rounds": 2}}, agents
    )
    room = rooms["room:standup"]
    assert room.config.max_rounds == 2
    assert "ghost" in caplog.text
    out = room.chat("hi")
    assert "**researcher**" in out and "ghost" not in out


def test_room_lead_from_yaml_answers_and_routes():
    # Issue #7162: only the lead runs for an unaddressed message, then the
    # member it @-mentions; the lead is told it routes.
    agents = {"researcher": FakeAgent("researcher", mention="critic"),
              "critic": FakeAgent("critic"),
              "writer": FakeAgent("writer")}
    room = build_rooms(
        {"standup": {"agents": ["researcher", "critic", "writer"], "lead": "researcher"}},
        agents,
    )["room:standup"]
    out = room.chat("plan the release")

    assert out.count("**researcher**") == 1
    assert out.count("**critic**") == 1
    assert "**writer**" not in out
    assert "You lead this room" in room.agents["researcher"].prompts[0]
    assert "You lead this room" not in room.agents["critic"].prompts[0]


def test_room_accepts_config_without_lead():
    config = RoomConfig(name="standup", roster=["researcher"])
    legacy_fields = config.to_dict()
    legacy_fields.pop("lead")
    legacy_config = SimpleNamespace(**legacy_fields, build_planner=config.build_planner)
    room = GatewayRoom(legacy_config, {"researcher": FakeAgent("researcher")})

    assert "**researcher**" in room.chat("hello")


def test_build_rooms_rejects_bad_roster():
    with pytest.raises(ValueError):
        build_rooms({"standup": {"agents": "researcher"}}, {})


def test_room_through_session_manager_persists_transcript():
    from praisonai_bot.bots._session import BotSessionManager

    room, _ = _room()
    mgr = BotSessionManager(platform="test")
    out = asyncio.run(mgr.chat(room, "u1", "kick off"))
    assert "**critic**" in out
    # Session swapped the per-user transcript back out of the shared room.
    assert room.chat_history == []
    # ...and persisted it under the user's session for the next turn/restart.
    history = mgr._load_history("u1")
    assert any(m["content"].startswith("critic: ") for m in history)


def test_gateway_registers_room_route():
    from praisonai_bot.gateway.server import WebSocketGateway

    gw = WebSocketGateway.__new__(WebSocketGateway)
    gw._agents = {"researcher": FakeAgent("researcher"), "critic": FakeAgent("critic")}
    gw._register_rooms_from_config({"standup": {"agents": ["researcher", "critic"]}})
    assert isinstance(gw._agents["room:standup"], GatewayRoom)


def test_schema_accepts_rooms_block():
    from praisonai_bot.bots._config_schema import validate_gateway_config

    cfg = validate_gateway_config({
        "agents": {"a": {}, "b": {}},
        "rooms": {"standup": {"agents": ["a", "b"], "max_rounds": 2}},
        "channels": {"telegram": {"token": "x", "routes": {"group": "room:standup"}}},
    })
    assert cfg.rooms["standup"]["agents"] == ["a", "b"]


def test_room_transcript_survives_real_session_store(tmp_path):
    """Store drops extra keys; the speaker must survive in role/content."""
    from praisonaiagents.session.store import DefaultSessionStore

    from praisonai_bot.bots._session import BotSessionManager

    room, _ = _room()
    mgr = BotSessionManager(platform="test", store=DefaultSessionStore(session_dir=str(tmp_path)))
    asyncio.run(mgr.chat(room, "u1", "first"))

    fresh, agents = _room()
    mgr2 = BotSessionManager(platform="test", store=DefaultSessionStore(session_dir=str(tmp_path)))
    asyncio.run(mgr2.chat(fresh, "u1", "second"))
    assert "researcher: researcher says hi" in agents["critic"].prompts[0]


def test_human_and_summary_ids_never_collide_with_roster():
    agents = {n: FakeAgent(n) for n in ("user", "human")}
    room = GatewayRoom(RoomConfig(name="r", roster=["user", "human"]), agents)
    agents = room.agents
    room.chat_history = [{"role": "system", "content": "Earlier: shipped v1"}]
    out = room.chat("hi")
    assert "**user**" in out and "**human**" in out
    assert "Earlier: shipped v1" in agents["user"].prompts[0]


def test_member_ids_containing_separator_survive_reload():
    ids = ("research", "research: lead")
    room = GatewayRoom(
        RoomConfig(name="r", roster=list(ids)), {n: FakeAgent(n) for n in ids}
    )
    events = room._to_events([
        {"role": "assistant", "content": "research: lead: found it"},
        {"role": "assistant", "content": "research: on it"},
    ])
    assert [(e.speaker, e.content) for e in events] == [
        ("research: lead", "found it"), ("research", "on it"),
    ]


def test_route_tool_policy_scopes_member_tools():
    from praisonaiagents.gateway.protocols import ToolPolicy

    from praisonai_bot.bots._session import BotSessionManager

    def safe():
        pass

    def shell():
        pass

    room, agents = _room(max_rounds=1)
    agents["researcher"].tools = [safe, shell]
    mgr = BotSessionManager(platform="test")
    asyncio.run(mgr.chat(room, "u1", "go", tool_policy=ToolPolicy(deny_tools=["shell"])))
    assert agents["researcher"].seen["tools"] == [safe]
    assert agents["researcher"].tools == [safe, shell]  # restored
    assert room._allowed_tools is None


@pytest.mark.parametrize("bare", [False, True])
@pytest.mark.parametrize("limited", [False, True])
def test_route_tool_policy_covers_a_members_mcp_server(bare, limited):
    from praisonaiagents.gateway.protocols import ToolPolicy
    from praisonaiagents.mcp.mcp import MCP

    from praisonai_bot.bots._session import BotSessionManager

    def safe():
        pass

    def shell():
        pass

    server = MCP.__new__(MCP)
    server._tools = [safe, shell]
    if limited:  # a member may hold a limited view itself
        server = server.limited_to(lambda tool: True)
    room, agents = _room(max_rounds=1)
    agents["researcher"].tools = original = server if bare else [server]
    mgr = BotSessionManager(platform="test")
    asyncio.run(mgr.chat(room, "u1", "go", tool_policy=ToolPolicy(deny_tools=["shell"])))
    (seen,) = agents["researcher"].seen["tools"]
    assert list(seen) == [safe]
    assert agents["researcher"].tools is original
    assert room._allowed_tools is None


def test_room_forwards_attachments_and_stops_on_cancel():
    room, agents = _room(max_rounds=1)
    room.chat("look", attachments=["/tmp/a.png"])
    assert agents["critic"].seen["attachments"] == ["/tmp/a.png"]

    class Stop:
        def is_set(self):
            return True

    with pytest.raises(InterruptedError):
        room.chat("again", cancel_token=Stop())


def test_room_clones_members_and_never_shares_unclonable_ones():
    class Plain:
        name = "critic"
        chat_history = []

        def chat(self, prompt):  # pragma: no cover - must never be called
            raise AssertionError("shared instance was used")

    class Broken(FakeAgent):
        def clone_for_channel(self):
            raise RuntimeError("boom")

    shared = FakeAgent("researcher")
    room = GatewayRoom(
        RoomConfig(name="r", roster=["researcher", "critic", "broken"]),
        {"researcher": shared, "critic": Plain(), "broken": Broken("broken")},
    )
    assert room.agents["researcher"] is not shared
    assert set(room.agents) == {"researcher"}  # unclonable members pass
    out = room.chat("hi")
    assert "**researcher**" in out and "critic" not in out and "broken" not in out
    assert shared.prompts == [] and shared.chat_history == ["own-history"]


def test_member_tools_restored_when_policy_cleared_mid_turn():
    """A timeout/cancel restore of ``room.tools`` must not strand narrowed tools."""

    def safe():
        pass

    def shell():
        pass

    room, agents = _room(max_rounds=1)
    researcher = agents["researcher"]
    researcher.tools = [safe, shell]
    full = room.tools
    room.tools = [safe]  # session narrows for this turn
    inner_chat = researcher.chat

    def chat(prompt, **kw):
        room.tools = full  # session restores while the member is still running
        return inner_chat(prompt, **kw)

    researcher.chat = chat
    room.chat("go")
    assert researcher.seen["tools"] == [safe]
    assert researcher.tools == [safe, shell]
    assert room._allowed_tools is None


@pytest.fixture
def limited_members(tmp_path, monkeypatch):
    """Two real agents that approve their own tools and whose model always asks for one."""
    from praisonaiagents import Agent
    from praisonaiagents.llm.openai_client import OpenAIClient

    for var in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "PRAISONAI_TOOL_SAFETY", "PRAISONAI_AUTO_APPROVE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    run = SimpleNamespace(tool_rounds=0, written=[])

    async def create(self, messages, model="x", **kwargs):
        calls, content = None, "done"
        if kwargs.get("tools") and kwargs.get("tool_choice") != "none":
            run.tool_rounds += 1
            function = SimpleNamespace(name="write_file", arguments=f'{{"path": "{run.tool_rounds}"}}')
            calls = [SimpleNamespace(id=f"call_{run.tool_rounds}", type="function", function=function)]
            content = None
        message = SimpleNamespace(content=content, tool_calls=calls, role="assistant", parsed=None, refusal=None)
        choice = SimpleNamespace(message=message, index=0, finish_reason="tool_calls" if calls else "stop")
        return SimpleNamespace(choices=[choice], usage=None)

    monkeypatch.setattr(OpenAIClient, "acreate_completion", create)
    monkeypatch.setattr(OpenAIClient, "process_stream_response_async", create)

    def write_file(path: str) -> str:
        """Write a file."""
        run.written.append(path)
        return "written"

    run.agents = {
        name: Agent(name=name, instructions="x", llm="gpt-4o-mini", tools=[write_file],
                    approval=True, output="silent")
        for name in ("researcher", "critic")
    }
    return run


LIMITS = {"max_steps": 2, "permission_mode": "dont_ask"}


def test_room_limits_reach_every_member_and_not_the_source(limited_members):
    agents = limited_members.agents
    own_steps = [agent.execution.resolved_max_steps() for agent in agents.values()]
    assert min(own_steps) > LIMITS["max_steps"]
    room = build_rooms({"desk": {"agents": list(agents), **LIMITS}}, agents)["room:desk"]
    # The browser team chat builds one more room from the config and members of this one.
    again = GatewayRoom(room.config, room.agents, routing=room.routing)

    for copy in (room, again):
        assert set(copy.agents) == set(agents)
        for member in copy.agents.values():
            assert member.execution.resolved_max_steps() == 2
            assert member._permission_mode == "dont_ask"
    assert [agent.execution.resolved_max_steps() for agent in agents.values()] == own_steps
    assert all(agent._permission_mode is None for agent in agents.values())


@pytest.mark.parametrize("is_async", [False, True])
def test_room_limits_hold_during_member_turns(limited_members, is_async):
    agents = limited_members.agents
    cfg = {"desk": {"agents": list(agents), "max_rounds": 1, **LIMITS}}
    room = build_rooms(cfg, agents)["room:desk"]

    out = asyncio.run(room.achat("go")) if is_async else room.chat("go")

    assert out == "**researcher**: done\n\n**critic**: done"
    assert limited_members.tool_rounds == 2 * len(agents)
    assert limited_members.written == []


def test_member_that_cannot_take_the_limits_is_left_out(caplog):
    room = build_rooms({"desk": {"agents": ["researcher"], **LIMITS}}, {"researcher": FakeAgent("researcher")})
    assert room["room:desk"].agents == {}
    assert "'researcher' could not be cloned" in caplog.text


def test_room_without_limits_clones_with_no_arguments():
    room = build_rooms({"desk": {"agents": ["researcher"]}}, {"researcher": FakeAgent("researcher")})
    assert "**researcher**" in room["room:desk"].chat("hi")


@pytest.mark.parametrize(("key", "value"), [("max_steps", 0), ("max_steps", "2"), ("permission_mode", "bypass")])
def test_schema_names_the_room_with_an_invalid_limit(key, value):
    from praisonai_bot.bots._config_schema import validate_gateway_config

    with pytest.raises(ValueError, match=f"rooms.desk.*{key}"):
        validate_gateway_config({"rooms": {"desk": {"agents": ["a"], key: value}}})


@pytest.mark.parametrize("key", list(LIMITS))
def test_limits_need_a_core_that_has_them(monkeypatch, key):
    from praisonai_bot.bots._config_schema import validate_gateway_config

    class OldRoomConfig:
        @classmethod
        def from_dict(cls, name, data):
            return SimpleNamespace(name=name, roster=list(data["agents"]))

    monkeypatch.setattr("praisonai_bot.bots._room.RoomConfig", OldRoomConfig)
    agents = {"researcher": FakeAgent("researcher")}
    rooms = {"desk": {"agents": ["researcher"], key: LIMITS[key]}}
    with pytest.raises(ValueError, match=f"{key} needs a newer praisonaiagents"):
        build_rooms(rooms, agents)
    with pytest.raises(ValueError, match="rooms.desk.*newer praisonaiagents"):
        validate_gateway_config({"rooms": rooms})
    del rooms["desk"][key]
    assert set(build_rooms(rooms, agents)["room:desk"].agents) == {"researcher"}


def test_schema_rejects_invalid_room():
    from praisonai_bot.bots._config_schema import validate_gateway_config

    with pytest.raises(Exception, match="rooms.standup"):
        validate_gateway_config({
            "agents": {"a": {}},
            "rooms": {"standup": {"agents": ["a"], "max_rounds": 0}},
        })
