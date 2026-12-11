"""Tests for the room config + enacting runtime (Issue #5067)."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from praisonaiagents.rooms import Room, RoomConfig, RoomEvent


def _echo_agents(*names):
    """Build a mapping of agent id -> async reply that names itself."""
    def make(name):
        async def reply(prompt: str) -> str:
            return f"{name} replied"
        return reply

    return {n: make(n) for n in names}


def test_room_config_validation_and_planner_build():
    cfg = RoomConfig(name="standup", roster=["a", "b"], max_rounds=2, max_messages=5)
    planner = cfg.build_planner()
    assert planner.max_rounds == 2
    assert planner.max_messages == 5

    with pytest.raises(ValueError):
        RoomConfig(name="")
    with pytest.raises(ValueError):
        RoomConfig(name="x", planner="unknown")
    with pytest.raises(ValueError):
        RoomConfig(name="x", max_rounds=0)


def test_room_config_from_dict_accepts_agents_or_roster():
    a = RoomConfig.from_dict("r", {"agents": ["x", "y"], "max_rounds": 2})
    assert a.roster == ["x", "y"]
    b = RoomConfig.from_dict("r", {"roster": ["p"], "max_messages": 9})
    assert b.roster == ["p"]
    assert b.max_messages == 9


def test_room_round0_fans_out_to_every_agent():
    cfg = RoomConfig(name="r", roster=["planner", "coder", "reviewer"])
    room = Room(cfg, _echo_agents("planner", "coder", "reviewer"))

    produced = asyncio.run(room.on_message(RoomEvent(speaker="user", content="build X")))

    assert [e.speaker for e in produced] == ["planner", "coder", "reviewer"]
    assert all(e.round == 0 for e in produced)


def test_auto_routing_records_recipients_and_replays_without_router():
    cfg = RoomConfig.from_dict("desk", {"agents": ["writer", "critic", "coder"], "routing": "auto"})
    router = AsyncMock()
    router.route.return_value = ["coder", "unknown", "critic", "critic"]
    room = Room(cfg, _echo_agents(*cfg.roster), router=router)
    turns = asyncio.run(room.on_message(RoomEvent("user", "Assess the patch")))
    assert [turn.speaker for turn in turns] == ["critic", "coder"]
    opener = room.transcript[0]
    assert opener.recipients == ("critic", "coder")
    fresh = Room(RoomConfig.from_dict("desk", cfg.to_dict()), _echo_agents(*cfg.roster))
    assert fresh.planner.plan_next(cfg.roster, [opener]) == "critic"
    assert fresh.planner.plan_next(cfg.roster, [opener, turns[0]]) == "coder"
    assert fresh.planner.plan_next(cfg.roster, room.transcript) is None
    router.route.assert_awaited_once()


@pytest.mark.parametrize(("routing", "lead", "text", "expected"), [
    ("mentions", None, "hello", ["a", "b"]),
    ("auto", "b", "hello", ["b"]),
    ("auto", None, "@a hello", ["a"]),
    ("auto", None, "@all hello", ["a", "b"]),
])
def test_existing_addressing_bypasses_router(routing, lead, text, expected):
    cfg = RoomConfig("desk", ["a", "b"], lead=lead, routing=routing)
    router = AsyncMock()
    room = Room(cfg, _echo_agents(*cfg.roster), router=router)
    assert [e.speaker for e in asyncio.run(room.on_message(RoomEvent("user", text)))] == expected
    router.route.assert_not_awaited()


def test_auto_routing_respects_member_named_all():
    cfg = RoomConfig("desk", ["a", "all"], routing="auto")
    router = AsyncMock()
    room = Room(cfg, _echo_agents(*cfg.roster), router=router)
    turns = asyncio.run(room.on_message(RoomEvent("user", "@all hello")))
    assert [turn.speaker for turn in turns] == ["all"]
    router.route.assert_not_awaited()


@pytest.mark.parametrize("invalid", [[], ["unknown"], "a", {"a": True}])
def test_invalid_selection_records_roster_fallback(invalid):
    cfg = RoomConfig("desk", ["a", "b"], routing="auto")
    router = AsyncMock()
    router.route.return_value = invalid
    room = Room(cfg, _echo_agents(*cfg.roster), router=router)
    turns = asyncio.run(room.on_message(RoomEvent("user", "hello")))
    assert room.transcript[0].recipients == ("a", "b")
    assert [t.speaker for t in turns] == ["a", "b"]


def test_room_mention_admits_only_mentioned_agent_next_round():
    cfg = RoomConfig(name="r", roster=["a", "b", "c"])

    async def a_reply(prompt: str) -> str:
        return "please review @c"

    async def plain(prompt: str) -> str:
        return "ok"

    agents = {"a": a_reply, "b": plain, "c": plain}
    room = Room(cfg, agents)

    produced = asyncio.run(room.on_message(RoomEvent(speaker="user", content="go")))

    speakers = [e.speaker for e in produced]
    # Round 0: a, b, c all speak. a mentioned @c -> only c admitted in round 1.
    assert speakers[:3] == ["a", "b", "c"]
    assert "c" in speakers[3:]
    assert "b" not in speakers[3:]
    # The admitted round-1 turn carries round == 1.
    round1 = [e for e in produced if e.round == 1]
    assert round1 and all(e.speaker == "c" for e in round1)


def test_room_unknown_roster_id_records_a_pass():
    cfg = RoomConfig(name="r", roster=["ghost", "real"])
    room = Room(cfg, {"real": next(iter(_echo_agents("real").values()))})

    produced = asyncio.run(room.on_message(RoomEvent(speaker="user", content="hi")))

    ghost = [e for e in produced if e.speaker == "ghost"]
    assert ghost and ghost[0].passed is True
    assert any(e.speaker == "real" and not e.passed for e in produced)


def test_room_next_human_reopens_a_fresh_activity():
    cfg = RoomConfig(name="r", roster=["a"])
    room = Room(cfg, _echo_agents("a"))

    first = asyncio.run(room.on_message(RoomEvent(speaker="user", content="one")))
    assert [e.speaker for e in first] == ["a"]

    # A settled room restarts when the next human speaks.
    second = asyncio.run(room.on_message(RoomEvent(speaker="user", content="two")))
    assert [e.speaker for e in second] == ["a"]


def test_room_transcript_replay_is_deterministic():
    cfg = RoomConfig(name="r", roster=["a", "b"])
    room1 = Room(cfg, _echo_agents("a", "b"))
    asyncio.run(room1.on_message(RoomEvent(speaker="user", content="go")))

    # Rebuild a room from the persisted transcript: planner replays identically.
    room2 = Room(cfg, _echo_agents("a", "b"))
    room2.transcript = list(room1.transcript)
    nxt = room2.planner.plan_next(cfg.roster, room2.transcript)
    assert nxt is None  # already settled -> no double-execution


def test_room_from_dict_rejects_scalar_roster():
    # A bare string must NOT split into character-sized roster entries.
    with pytest.raises(ValueError):
        RoomConfig.from_dict("r", {"agents": "researcher"})
    with pytest.raises(ValueError):
        RoomConfig.from_dict("r", {"roster": "solo"})
    with pytest.raises(ValueError):
        RoomConfig.from_dict("r", {"agents": {"a": 1}})


def test_room_concurrent_messages_do_not_duplicate_turns():
    # Two overlapping human messages must not interleave into the shared
    # transcript and execute the same agent twice for one activity.
    calls = {"a": 0}

    async def slow_reply(prompt: str) -> str:
        await asyncio.sleep(0)
        calls["a"] += 1
        return "done"

    cfg = RoomConfig(name="r", roster=["a"], max_rounds=1)
    room = Room(cfg, {"a": slow_reply})

    async def drive():
        await asyncio.gather(
            room.on_message(RoomEvent(speaker="user", content="one")),
            room.on_message(RoomEvent(speaker="user", content="two")),
        )

    asyncio.run(drive())

    # Each human message opens exactly one round-0 activity for the single
    # rostered agent -> exactly two executions, never duplicated within one.
    assert calls["a"] == 2
    agent_turns = [e for e in room.transcript if e.speaker == "a"]
    assert len(agent_turns) == 2


def test_room_custom_planner_gets_current_round_not_roundrobin_labels():
    # A custom planner has unknown round semantics; the runtime must tag turns
    # with the activity's current round rather than inventing round-robin rules.
    class OneShotPlanner:
        def __init__(self):
            self._done = False

        def plan_next(self, roster, transcript):
            if self._done:
                return None
            self._done = True
            return roster[0]

    cfg = RoomConfig(name="r", roster=["a", "b"])
    room = Room(cfg, _echo_agents("a", "b"), planner=OneShotPlanner())
    produced = asyncio.run(room.on_message(RoomEvent(speaker="user", content="go")))

    assert [e.speaker for e in produced] == ["a"]
    assert all(e.round == 0 for e in produced)


# ── Issue #7162: optional lead answers unaddressed messages ───────────────


def _scripted(calls, replies):
    def make(aid):
        async def reply(_prompt):
            calls.append(aid)
            outcome = replies[aid]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome
        return reply
    return {aid: make(aid) for aid in replies}


def test_room_lead_answers_and_routes_unaddressed_message():
    calls = []
    cfg = RoomConfig(name="s", roster=["writer", "coder", "reviewer"], lead="coder")
    room = Room(cfg, _scripted(calls, {
        "writer": "words", "coder": "on it, @reviewer check", "reviewer": "lgtm",
    }))
    turns = asyncio.run(room.on_message(RoomEvent(speaker="user", content="fix it")))

    assert calls == ["coder", "reviewer"]
    assert [(t.speaker, t.round) for t in turns] == [("coder", 0), ("reviewer", 1)]
    # Replay of the persisted transcript is settled: no re-run.
    assert room.planner.plan_next(cfg.roster, list(room.transcript)) is None


def test_room_lead_without_mentions_answers_alone():
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b", "c"], lead="b")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": "done", "c": "y"}))
    asyncio.run(room.on_message(RoomEvent(speaker="user", content="hi")))
    assert calls == ["b"]


@pytest.mark.parametrize("outcome", ["", "   ", RuntimeError("lead failed")])
def test_room_lead_no_reply_falls_back_to_roster(outcome):
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b", "c"], lead="b")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": outcome, "c": "y"}))
    turns = asyncio.run(room.on_message(RoomEvent(speaker="user", content="hi")))
    assert calls == ["b", "a", "c"]
    assert turns[0].passed and turns[0].content == ""
    assert room.planner.plan_next(cfg.roster, room.transcript) is None


@pytest.mark.parametrize("error", [InterruptedError, asyncio.CancelledError])
def test_room_lead_cancellation_does_not_start_other_agents(error):
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b"], lead="b")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": error()}))
    with pytest.raises(error):
        asyncio.run(room.on_message(RoomEvent(speaker="user", content="hi")))
    assert calls == ["b"]


def test_room_all_mention_bypasses_lead():
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b", "c"], lead="b")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": "y", "c": "z"}))
    asyncio.run(room.on_message(RoomEvent(speaker="user", content="@all please")))
    assert calls == ["a", "b", "c"]


def test_room_explicitly_addressed_lead_error_propagates():
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b"], lead="b")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": RuntimeError("lead failed")}))
    with pytest.raises(RuntimeError, match="lead failed"):
        asyncio.run(room.on_message(RoomEvent(speaker="user", content="@b please")))
    assert calls == ["b"]


def test_room_lead_missing_agent_falls_back_to_roster():
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "ghost"], lead="ghost")
    room = Room(cfg, _scripted(calls, {"a": "x"}))
    turns = asyncio.run(room.on_message(RoomEvent(speaker="user", content="hi")))
    assert [(t.speaker, t.passed) for t in turns] == [("ghost", True), ("a", False)]


def test_room_human_mention_bypasses_lead():
    calls = []
    cfg = RoomConfig(name="s", roster=["a", "b"], lead="a")
    room = Room(cfg, _scripted(calls, {"a": "x", "b": "y"}))
    asyncio.run(room.on_message(RoomEvent(speaker="user", content="@b please")))
    assert calls == ["b"]


def test_room_config_lead_validation_and_yaml():
    with pytest.raises(ValueError):
        RoomConfig(name="s", roster=["a"], lead="z")
    cfg = RoomConfig.from_dict("s", {"agents": ["a", "b"], "lead": "b"})
    assert cfg.lead == "b"
    assert cfg.build_planner().lead == "b"
    assert cfg.to_dict()["lead"] == "b"
    assert RoomConfig.from_dict("s", {"agents": ["a"]}).lead is None


# ── Issue #6289: human @mention routing through the runtime ───────────────


def test_room_human_mention_routes_only_to_addressed_agent():
    import asyncio as _asyncio

    calls = []

    def agent(aid, text):
        async def reply(_prompt):
            calls.append(aid)
            return text
        return reply

    room = Room(
        RoomConfig(name="s", roster=["writer", "coder", "reviewer"]),
        {
            "writer": agent("writer", "words"),
            "coder": agent("coder", "done @reviewer"),
            "reviewer": agent("reviewer", "lgtm"),
        },
    )
    turns = _asyncio.run(
        room.on_message(RoomEvent(speaker="user", content="Please fix it @coder."))
    )
    # No fan-out: only the addressed agent opens, then its own handoff.
    assert calls == ["coder", "reviewer"]
    assert [(t.speaker, t.round) for t in turns] == [("coder", 0), ("reviewer", 1)]
