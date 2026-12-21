"""Browser team chat: per-turn callback, per-session rooms and ``claw --config``."""

import asyncio
import importlib.util
import subprocess
from pathlib import Path

import pytest
import typer
from praisonaiagents.rooms import RoomConfig

from praisonai_bot.bots._room import GatewayRoom
from praisonai_bot.cli.commands import claw as claw_mod
from praisonai_bot.integration.team_chat import load_team, make_reply


class Member:
    def __init__(self, name, mention=None, reply=None):
        self.name, self.mention, self.reply = name, mention, reply
        self.chat_history, self.tools, self.calls = [], [], 0

    def chat(self, prompt, **_):
        self.calls += 1
        if self.reply is not None:
            return self.reply
        text = f"{self.name} here"
        if self.mention and self.calls == 1:
            text += f" @{self.mention}"
        return text

    def clone_for_channel(self):
        return type(self)(self.name, self.mention, self.reply)


def _room(writer_reply=None):
    members = {"lead": Member("lead", mention="writer"), "writer": Member("writer", reply=writer_reply)}
    return GatewayRoom(RoomConfig(name="team", roster=["lead", "writer"], lead="lead"), members)


def _quiet_room():
    members = {"lead": Member("lead", reply=""), "writer": Member("writer", reply="")}
    return GatewayRoom(RoomConfig(name="team", roster=["lead", "writer"], lead="lead"), members)


def _collect(seen):
    async def post(member, text):
        seen.append((member, text))

    return post


def test_on_turn_sees_each_finished_turn_in_order():
    seen = []
    out = asyncio.run(_room().achat("find flats", on_turn=_collect(seen)))
    assert seen == [("lead", "lead here @writer"), ("writer", "writer here")]
    assert out == "**lead**: lead here @writer\n\n**writer**: writer here"


def test_on_turn_skips_blank_turns():
    seen = []
    asyncio.run(_room(writer_reply="  ").achat("find flats", on_turn=_collect(seen)))
    assert seen == [("lead", "lead here @writer")]


def test_a_failing_on_turn_does_not_stop_the_team():
    async def broken(member, text):
        raise RuntimeError("viewer gone")

    out = asyncio.run(_room().achat("find flats", on_turn=broken))
    assert out.endswith("**writer**: writer here")


class _Msg:
    def __init__(self, text, session_id):
        self.text, self.session_id = text, session_id

    def __str__(self):
        return self.text


def test_each_browser_session_gets_its_own_room():
    seen = []
    reply = make_reply(_room(), _collect(seen))

    async def go():
        await reply(_Msg("one", "a"))
        await reply(_Msg("two", "b"))
        await reply(_Msg("three", "a"))

    asyncio.run(go())
    # Session "b" got fresh members (the lead's first reply mentions the
    # writer); session "a"'s second turn reused its own lead, which only
    # mentions the writer once.
    assert seen[2:4] == [("lead", "lead here @writer"), ("writer", "writer here")]
    assert seen[4:] == [("lead", "lead here")]
    # Session "a" kept its own history; session "b" started fresh.
    sessions = reply.sessions
    assert set(sessions) == {"a", "b"}
    users = lambda s: [m["content"] for m in s[0].chat_history if m["role"] == "user"]
    assert users(sessions["a"]) == ["one", "three"]
    assert users(sessions["b"]) == ["two"]


def test_a_message_without_a_session_gets_a_fresh_room():
    seen = []
    reply = make_reply(_room(), _collect(seen))

    async def go():
        await reply(_Msg("one", None))
        await reply(_Msg("two", None))

    asyncio.run(go())
    # Both runs started from fresh members, and nothing was kept.
    assert seen.count(("lead", "lead here @writer")) == 2
    assert not reply.sessions


def test_one_sessions_messages_run_one_at_a_time():
    running, peak = 0, 0

    async def post(member, text):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1

    reply = make_reply(_room(), post)

    async def go():
        await asyncio.gather(reply(_Msg("one", "a")), reply(_Msg("two", "a")))

    asyncio.run(go())
    assert peak == 1


def test_old_sessions_are_dropped(monkeypatch):
    from praisonai_bot.integration import team_chat

    monkeypatch.setattr(team_chat, "MAX_SESSIONS", 2)
    reply = make_reply(_room(), _collect([]))

    async def go():
        for sid in ("a", "b", "a", "c"):
            await reply(_Msg("hi", sid))

    asyncio.run(go())
    assert list(reply.sessions) == ["a", "c"]  # "b" was used least recently


def test_a_running_session_is_not_dropped(monkeypatch):
    from praisonai_bot.integration import team_chat

    monkeypatch.setattr(team_chat, "MAX_SESSIONS", 1)
    gate = asyncio.Event()

    async def post(member, text):
        await gate.wait()

    reply = make_reply(_room(), post)

    async def go():
        busy = asyncio.create_task(reply(_Msg("slow", "a")))
        await asyncio.sleep(0)  # "a" now holds its lock
        second = asyncio.create_task(reply(_Msg("hi", "b")))
        await asyncio.sleep(0)
        assert "a" in reply.sessions  # still running, so kept over the cap
        gate.set()
        await asyncio.gather(busy, second)
        assert len(reply.sessions) == 1  # back under the cap once both finish

    asyncio.run(go())


def test_voices_and_on_turn_together_keep_the_telegram_path():
    """A live group still gets each turn from its own bot, in order."""
    from praisonai_bot.bots._room import VoicePost, reply_target

    sent, seen = [], []

    async def sender(channel, chat_id, thread_id, text):
        sent.append((channel, text))
        return VoicePost(shown=True)

    members = {"lead": Member("lead", mention="writer"), "writer": Member("writer")}
    config = RoomConfig(name="team", roster=["lead", "writer"], lead="lead")
    room = GatewayRoom(config, members, voices={"lead": "tg_lead", "writer": "tg_writer"}, voice_sender=sender)

    async def go():
        with reply_target(room, "42", "", "supergroup") as target:
            out = await room.achat("find flats", on_turn=_collect(seen))
        return out, target.delivered

    out, delivered = asyncio.run(go())
    assert sent == [("tg_lead", "lead here @writer"), ("tg_writer", "writer here")]
    assert seen == [("lead", "lead here @writer"), ("writer", "writer here")]
    assert delivered and out == "**lead**: lead here @writer\n\n**writer**: writer here"


def test_team_app_import_without_config_does_nothing(monkeypatch):
    """The praisonai.claw shim imports every claw submodule; this one must not fail."""
    import importlib
    import sys

    for value in (None, "/nowhere/team-chat.yaml"):  # unset, or left exported
        if value is None:
            monkeypatch.delenv("PRAISONAI_TEAM_CONFIG", raising=False)
        else:
            monkeypatch.setenv("PRAISONAI_TEAM_CONFIG", value)
        sys.modules.pop("praisonai_bot.claw.team_app", None)
        mod = importlib.import_module("praisonai_bot.claw.team_app")
        assert mod.app is None
        sys.modules.pop("praisonai_bot.claw.team_app", None)


def test_team_app_builds_when_run_as_the_server_app(monkeypatch, tmp_path):
    """aiui runs the file as module ``user_app``; that is when the app is built."""
    import importlib.util

    import praisonai_bot.claw
    import praisonai_bot.integration.team_chat as tc

    monkeypatch.setenv("PRAISONAI_TEAM_CONFIG", str(tmp_path / "t.yaml"))
    monkeypatch.setattr(tc, "build_app", lambda path: ("built", path))
    path = Path(praisonai_bot.claw.__file__).parent / "team_app.py"
    spec = importlib.util.spec_from_file_location("user_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.app == ("built", str(tmp_path / "t.yaml"))


def test_a_team_with_nothing_to_say_still_answers():
    seen = []
    quiet = make_reply(_quiet_room(), _collect(seen))
    asyncio.run(quiet(_Msg("hi", "a")))
    assert seen == [("team", "_The team had nothing to add._")]


def test_display_names():
    from praisonai_bot.integration.team_chat import display_name

    assert display_name("code_reviewer") == "Code reviewer"
    assert display_name("lead") == "Lead"


@pytest.mark.parametrize("text", ["agents: [unclosed\n", "rooms: {team: {agents: 5}}\n"])
def test_build_app_turns_a_bad_config_into_one_line(tmp_path, monkeypatch, text):
    from praisonai_bot.integration.team_chat import build_app

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))

    cfg = tmp_path / "bad.yaml"
    cfg.write_text(text)
    with pytest.raises(SystemExit, match="Cannot open the team chat"):
        build_app(str(cfg))


def test_load_team_needs_a_room(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    cfg = tmp_path / "g.yaml"
    cfg.write_text(
        "agents:\n  a:\n    instructions: hi\n"
        "channels:\n  t:\n    platform: telegram\n    token: x\n"
    )
    with pytest.raises(ValueError, match="rooms"):
        load_team(str(cfg))


def test_load_team_builds_the_example_without_tokens(tmp_path, monkeypatch):
    example = Path(__file__).resolve().parents[5] / "examples" / "yaml" / "team-chat.yaml"
    if not example.exists():
        pytest.skip("example config not present in this checkout")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    for key in ("TG_LEAD", "TG_RESEARCHER", "TG_WRITER", "TG_CRITIC", "TG_GROUP_ID"):
        monkeypatch.delenv(key, raising=False)
    room = load_team(str(example))
    assert room.config.roster == ["lead", "researcher", "writer", "critic"]
    # Every browser session's copy keeps the example's spend and time caps.
    from praisonai_bot.bots._room import GatewayRoom

    copy = GatewayRoom(room.config, room.agents, routing=room.routing)
    for member in copy.agents.values():
        assert member._max_budget == 0.5 and member.max_execution_time == 120


@pytest.fixture
def launch(monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a, **k: object() if name == "praisonaiui" else real_find_spec(name, *a, **k),
    )
    calls = []

    class _FakePopen:
        def __init__(self, cmd, env=None, **kw):
            calls.append((cmd, env))

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    ctx = typer.Context(typer.main.get_command(claw_mod.app))

    def run(host="127.0.0.1", **kw):
        claw_mod.claw(ctx, port=9001, host=host, reload=False, **kw)
        return calls

    run.calls = calls
    return run


def test_claw_config_opens_the_team_app(launch, tmp_path, monkeypatch):
    import os

    monkeypatch.delenv("PRAISONAI_TEAM_CONFIG", raising=False)
    cfg = tmp_path / "team.yaml"
    cfg.write_text("rooms:\n  team:\n    members: [a]\n")
    [(cmd, env)] = launch(app_file=None, config=str(cfg))
    app = Path(cmd[cmd.index("run") + 1])
    assert app.name == "team_app.py" and app.exists()
    # Only the server process gets the path; this process is left unchanged.
    assert env["PRAISONAI_TEAM_CONFIG"] == str(cfg.resolve())
    assert "PRAISONAI_TEAM_CONFIG" not in os.environ


@pytest.mark.parametrize("text", ["agents: {}\n", "rooms: [\n", ""])
def test_claw_config_without_rooms_stops_before_the_server(launch, tmp_path, text, capsys):
    cfg = tmp_path / "team.yaml"
    cfg.write_text(text)
    with pytest.raises(SystemExit):
        launch(app_file=None, config=str(cfg))
    assert "Cannot open the team chat" in capsys.readouterr().out
    assert launch.calls == []  # no server was started


def test_claw_config_and_app_are_exclusive(launch, tmp_path):
    cfg = tmp_path / "team.yaml"
    cfg.write_text("")
    with pytest.raises(SystemExit):
        launch(app_file=str(cfg), config=str(cfg))


def test_claw_called_without_config_still_works(launch, tmp_path):
    """``praisonai dashboard`` calls claw() without the new option."""
    app = tmp_path / "app.py"
    app.write_text("")
    [(cmd, env)] = launch(app_file=str(app))
    assert cmd[cmd.index("run") + 1] == str(app) and env is None


def test_sync_chat_refuses_on_turn():
    room = _room()
    with pytest.raises(TypeError, match="achat"):
        room.chat("hi", on_turn=_collect([]))


def test_team_app_under_an_alias_name_does_nothing(monkeypatch):
    """A shim that loads the file as ``praisonai.claw.team_app`` must not start the team."""
    import importlib.util

    import praisonai_bot.claw

    monkeypatch.setenv("PRAISONAI_TEAM_CONFIG", "/nowhere/team-chat.yaml")
    path = Path(praisonai_bot.claw.__file__).parent / "team_app.py"
    spec = importlib.util.spec_from_file_location("praisonai.claw.team_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.app is None


def test_mcp_clients_are_closed_and_one_failure_does_not_stop_the_rest():
    from praisonai_bot.integration.team_chat import _close_mcp

    closed = []

    class Client:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def shutdown(self):
            if self.fail:
                raise RuntimeError("boom")
            closed.append(self.name)

    _close_mcp([Client("a", fail=True), Client("b")])
    assert closed == ["b"]


def test_turns_a_viewer_saw_stay_in_history_when_a_later_member_fails():
    class Broken(Member):
        def chat(self, prompt, **_):
            raise RuntimeError("model down")

    members = {"lead": Member("lead", mention="writer"), "writer": Broken("writer")}
    room = GatewayRoom(RoomConfig(name="team", roster=["lead", "writer"], lead="lead"), members)
    seen = []
    with pytest.raises(RuntimeError, match="model down"):
        asyncio.run(room.achat("plan it", on_turn=_collect(seen)))
    assert seen == [("lead", "lead here @writer")]
    assert [m["content"] for m in room.chat_history] == ["plan it", "lead: lead here @writer"]


def test_a_cancel_after_a_shown_turn_keeps_it_and_still_cancels():
    """aiui's stop button cancels the reply task; shown turns stay in history."""

    class Slow(Member):
        async def achat(self, prompt, **_):
            await asyncio.sleep(5)
            return "too late"

    members = {"lead": Member("lead", mention="writer"), "writer": Slow("writer")}
    room = GatewayRoom(RoomConfig(name="team", roster=["lead", "writer"], lead="lead"), members)
    seen = []

    async def go():
        task = asyncio.create_task(room.achat("plan it", on_turn=_collect(seen)))
        while not seen:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert [m["content"] for m in room.chat_history] == ["plan it", "lead: lead here @writer"]


def test_kept_turns_keep_their_round(monkeypatch):
    """With routing='auto', a kept turn keeps its round metadata, as on success."""
    import praisonai_bot.bots._room as room_mod

    class FailsSecond(Member):
        def chat(self, prompt, **_):
            if self.calls:
                raise RuntimeError("model down")
            return super().chat(prompt)

    members = {
        "a": Member("a", mention="b"),
        "b": Member("b", mention="c"),
        "c": FailsSecond("c"),
    }
    room = GatewayRoom(RoomConfig(name="team", roster=["a", "b", "c"]), members, routing="auto")

    async def no_selector(*_a, **_k):
        raise ValueError("no selector in this test")  # falls back to the whole roster

    monkeypatch.setattr(room_mod, "_select_recipients", no_selector)
    with pytest.raises(RuntimeError):
        asyncio.run(room.achat("plan it", on_turn=_collect([])))
    rounds = [
        (m["content"].split(":")[0], m.get("metadata", {}).get("room_routing", {}).get("round", 0))
        for m in room.chat_history
        if m["role"] == "assistant"
    ]
    assert ("b", 1) in rounds


def test_kept_turns_keep_silent_turn_metadata(monkeypatch):
    """With routing='auto', a member that passed before a later failure is
    still recorded as a silent turn, as on success."""
    import praisonai_bot.bots._room as room_mod

    class Silent(Member):
        def chat(self, prompt, **_):
            return ""

        def clone_for_channel(self):
            return Silent(self.name)

    class FailsSecond(Member):
        def chat(self, prompt, **_):
            if self.calls:
                raise RuntimeError("model down")
            return super().chat(prompt)

    members = {"a": Member("a", mention="c"), "s": Silent("s"), "c": FailsSecond("c")}
    room = GatewayRoom(RoomConfig(name="team", roster=["a", "s", "c"]), members, routing="auto")

    async def no_selector(*_a, **_k):
        raise ValueError("no selector in this test")

    monkeypatch.setattr(room_mod, "_select_recipients", no_selector)
    with pytest.raises(RuntimeError):
        asyncio.run(room.achat("plan it", on_turn=_collect([])))
    silent = [
        t[0]
        for m in room.chat_history
        for t in m.get("metadata", {}).get("room_routing", {}).get("silent_turns", [])
    ]
    assert "s" in silent


def test_queued_messages_in_a_session_share_one_room(monkeypatch):
    from praisonai_bot.integration import team_chat

    monkeypatch.setattr(team_chat, "MAX_SESSIONS", 1)
    gate = asyncio.Event()

    async def post(member, text):
        await gate.wait()

    reply = make_reply(_room(), post)

    async def go():
        first = asyncio.create_task(reply(_Msg("one", "a")))
        await asyncio.sleep(0)
        queued = asyncio.create_task(reply(_Msg("two", "a")))  # waits on a's lock
        await asyncio.sleep(0)
        room_a = reply.sessions["a"][0]
        other = asyncio.create_task(reply(_Msg("hi", "b")))
        await asyncio.sleep(0)
        assert reply.sessions["a"][0] is room_a
        gate.set()
        await asyncio.gather(first, queued, other)
        assert len(room_a.chat_history) > 2  # both of a's messages ran on one room

    asyncio.run(go())


def test_claw_config_refuses_a_non_loopback_bind(launch, tmp_path, capsys):
    """The team chat has no sign-in, so a LAN bind stops before the server starts."""
    cfg = tmp_path / "team.yaml"
    cfg.write_text("rooms:\n  r: {lead: a, members: [a]}\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        launch(app_file=None, config=str(cfg), host="0.0.0.0")
    assert launch.calls == []
    assert "127.0.0.1" in capsys.readouterr().out
