"""Recovered / replayed inbound turns keep the authority frozen at admission.

Issue #7159: a journaled message redelivered after a failed or crashed turn,
or replayed from the inbound DLQ, must run under the toolset scope it was
first admitted with, not whatever a hot-reloaded config resolves later.
"""

from __future__ import annotations

import json
import logging
import sqlite3

import pytest

from praisonai_bot.bots._dlq import InboundDLQ
from praisonai_bot.bots._ingress import InboundJournal, _AdmittedTurn
from praisonai_bot.bots._session import BotSessionManager
from praisonaiagents.gateway.protocols import RouteBinding


def _named(name):
    def _tool():  # pragma: no cover - never invoked
        return None
    _tool.__name__ = name
    return _tool


class FlakyAgent:
    """Fails its first turn, then records the toolset offered to the model."""

    name = "support"

    def __init__(self, tools):
        self.chat_history = []
        self.tools = tools
        self.calls = 0
        self.seen = None

    def chat(self, prompt):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("provider 503")
        self.seen = [t.__name__ for t in self.tools]
        return "ok"


UNTRUSTED = RouteBinding(agent="support", trust="untrusted").tool_policy()


@pytest.mark.asyncio
async def test_redelivery_keeps_admitted_scope_after_config_change(tmp_path, caplog):
    agent = FlakyAgent([_named("run_shell"), _named("web_search")])
    journal = InboundJournal(path=tmp_path / "ingress.sqlite")
    mgr = BotSessionManager(platform="telegram", ingress_journal=journal)

    # Admitted on an untrusted route; the turn fails and stays pending.
    with pytest.raises(RuntimeError):
        await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=UNTRUSTED)

    # Operator hot-reloads the route to trusted (no policy); platform redelivers.
    with caplog.at_level(logging.WARNING, logger="praisonai_bot.bots._session"):
        await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=None)

    assert agent.seen == ["web_search"]  # frozen untrusted scope, not full tools
    assert "frozen at admission" in caplog.text
    assert [t.__name__ for t in agent.tools] == ["run_shell", "web_search"]


@pytest.mark.asyncio
async def test_legacy_journal_entry_uses_live_policy(tmp_path):
    agent = FlakyAgent([_named("run_shell"), _named("web_search")])
    journal = InboundJournal(path=tmp_path / "ingress.sqlite")
    # Pre-#7159 entry: payload carries no authority.
    journal.receive("telegram", "default", "u1", "m1", {"user_id": "u1", "prompt": "hi"})
    agent.calls = 1  # skip the failing first call
    mgr = BotSessionManager(platform="telegram", ingress_journal=journal)

    await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=UNTRUSTED)

    assert agent.seen == ["web_search"]


@pytest.mark.asyncio
async def test_failed_turn_parks_frozen_authority_in_dlq(tmp_path):
    agent = FlakyAgent([_named("run_shell"), _named("web_search")])
    dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
    mgr = BotSessionManager(platform="telegram", dlq=dlq)

    with pytest.raises(RuntimeError):
        await mgr.chat(agent, "u1", "hi", tool_policy=UNTRUSTED)

    (entry,) = dlq.list()
    grant = _AdmittedTurn.from_dict(json.loads(entry.authority))
    assert grant == _AdmittedTurn(agent="support", tool_policy=UNTRUSTED)

    # Replaying under the frozen grant applies the admitted scope.
    await mgr.chat(agent, entry.user_id, entry.prompt, tool_policy=grant.tool_policy)
    assert agent.seen == ["web_search"]


def test_dlq_migrates_pre_authority_schema(tmp_path):
    path = tmp_path / "dlq.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE entries (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL,"
            " platform TEXT NOT NULL, user_id TEXT NOT NULL, prompt TEXT NOT NULL,"
            " chat_id TEXT DEFAULT '', thread_id TEXT DEFAULT '', user_name TEXT DEFAULT '',"
            " error TEXT DEFAULT '', attempts INTEGER DEFAULT 0)"
        )
        conn.execute(
            "INSERT INTO entries(ts, platform, user_id, prompt) VALUES (1e12, 't', 'u', 'p')"
        )

    dlq = InboundDLQ(path=path)

    (entry,) = dlq.list()
    assert entry.authority == ""


def test_dlq_without_authority_kwarg_still_receives_entry(tmp_path):
    from praisonai_bot.bots._dlq import enqueue_inbound

    class LegacyDLQ:
        def __init__(self):
            self.calls = []

        def enqueue(self, **kw):
            if "authority" in kw:
                raise TypeError("unexpected keyword 'authority'")
            self.calls.append(kw)

    legacy = LegacyDLQ()
    enqueue_inbound(legacy, authority="{}", platform="t", user_id="u", prompt="p", error="e")
    assert legacy.calls == [{"platform": "t", "user_id": "u", "prompt": "p", "error": "e"}]


def test_legacy_dlq_row_replays_without_an_admission_record(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from praisonai_bot import bots
    from praisonai_bot.cli.commands.bot import app
    from praisonai_bot.cli.features.bots_cli import BotHandler
    config = tmp_path / "bot.yaml"
    config.write_text("platform: telegram\n", encoding="utf-8")
    queue = tmp_path / "dlq.sqlite"
    dlq = InboundDLQ(path=queue)
    dlq.enqueue(platform="telegram", user_id="u1", prompt="hello", error="temporary failure")
    replayed = []

    class RecordingSession:
        def __init__(self, *, platform):
            assert platform == "telegram"

        async def chat(self, agent, user_id, prompt, **kwargs):
            replayed.append((user_id, prompt))

    monkeypatch.setattr(BotHandler, "_load_agent", lambda *a, **kw: object())
    monkeypatch.setattr(bots, "BotSessionManager", RecordingSession)

    result = CliRunner().invoke(app, ["dlq", "replay", "--config", str(config), "--path", str(queue)])

    assert result.exit_code == 0, result.output
    assert replayed == [("u1", "hello")]
    assert dlq.size() == 0


@pytest.mark.asyncio
async def test_redelivery_applies_a_route_tightened_after_admission(tmp_path):
    from praisonaiagents.gateway.protocols import ToolPolicy

    agent = FlakyAgent([_named("run_shell"), _named("web_search")])
    journal = InboundJournal(path=tmp_path / "ingress.sqlite")
    mgr = BotSessionManager(platform="telegram", ingress_journal=journal)

    # Admitted on a trusted route (no policy); the turn fails and stays pending.
    with pytest.raises(RuntimeError):
        await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=None)

    # Operator tightens the route before the platform redelivers.
    await mgr.chat(
        agent, "u1", "hi", message_id="m1",
        tool_policy=ToolPolicy(deny_tools={"run_shell"}),
    )

    assert agent.seen == ["web_search"]


def test_stricter_tool_policy_combines_both_limits():
    from praisonaiagents.gateway.protocols import ToolPolicy
    from praisonai_bot.bots._session import _stricter_tool_policy

    combined = _stricter_tool_policy(
        ToolPolicy(allow_tools={"a", "b"}, deny_substrings=["x"]),
        ToolPolicy(allow_tools={"b", "c"}, deny_tools={"d"}, deny_substrings=["x", "y"]),
    )
    assert combined.allow_tools == {"b"}
    assert combined.deny_tools == {"d"}
    assert combined.deny_substrings == ["x", "y"]
    assert _stricter_tool_policy(None, None) is None


def test_stricter_tool_policy_chains_a_custom_live_filter():
    from praisonaiagents.gateway.protocols import ToolPolicy
    from praisonai_bot.bots._session import _stricter_tool_policy

    class DropWebSearch:
        def filter_tools(self, tools):
            return [t for t in tools if t.__name__ != "web_search"]

    combined = _stricter_tool_policy(ToolPolicy(deny_tools={"run_shell"}), DropWebSearch())
    tools = [_named("run_shell"), _named("web_search"), _named("read_file")]
    assert [t.__name__ for t in combined.filter_tools(tools)] == ["read_file"]


def test_admitted_turn_serialises_every_tool_policy_field():
    import dataclasses

    from praisonaiagents.gateway.protocols import ToolPolicy

    policy = ToolPolicy(allow_tools={"a"}, deny_tools={"b"}, deny_substrings=["c"])
    stored = _AdmittedTurn(agent="x", tool_policy=policy).to_dict()["tool_policy"]
    assert set(stored) == {f.name for f in dataclasses.fields(ToolPolicy)}


def test_dlq_with_explicit_authority_error_is_not_retried():
    from praisonai_bot.bots._dlq import enqueue_inbound

    class StrictDLQ:
        def __init__(self):
            self.calls = 0

        def enqueue(self, *, authority="", **kw):
            self.calls += 1
            raise TypeError("bad row")

    dlq = StrictDLQ()
    with pytest.raises(TypeError):
        enqueue_inbound(dlq, authority="{}", platform="t", user_id="u", prompt="p", error="e")
    assert dlq.calls == 1


@pytest.mark.asyncio
async def test_failed_recovery_under_custom_live_filter_parks_the_saved_policy(tmp_path):
    class Custom:
        def filter_tools(self, tools):
            return list(tools)

    agent = FlakyAgent([_named("run_shell"), _named("web_search")])
    journal = InboundJournal(path=tmp_path / "ingress.sqlite")
    dlq = InboundDLQ(path=tmp_path / "dlq.sqlite")
    mgr = BotSessionManager(platform="telegram", ingress_journal=journal, dlq=dlq)

    with pytest.raises(RuntimeError):
        await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=UNTRUSTED)
    agent.calls = 0  # the redelivery fails too
    with pytest.raises(RuntimeError):
        await mgr.chat(agent, "u1", "hi", message_id="m1", tool_policy=Custom())

    entries = dlq.list()
    assert len(entries) == 2, [e.authority for e in entries]
    entry = max(entries, key=lambda e: e.id)
    grant = _AdmittedTurn.from_dict(json.loads(entry.authority))
    assert grant is not None and grant.tool_policy == UNTRUSTED


def test_stricter_tool_policy_keeps_a_tool_policy_subclass_logic():
    from praisonaiagents.gateway.protocols import ToolPolicy
    from praisonai_bot.bots._session import _stricter_tool_policy

    class NoReadFile(ToolPolicy):
        def filter_tools(self, tools):
            return [t for t in super().filter_tools(tools) if t.__name__ != "read_file"]

    combined = _stricter_tool_policy(ToolPolicy(deny_tools={"run_shell"}), NoReadFile())
    tools = [_named("run_shell"), _named("read_file"), _named("web_search")]
    assert [t.__name__ for t in combined.filter_tools(tools)] == ["web_search"]
