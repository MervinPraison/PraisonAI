"""A start-up warning names memories that linking people put out of reach."""

from __future__ import annotations

import sqlite3
import sys
from types import SimpleNamespace

import pytest

from praisonai_bot.bots import Bot, BotOS
from praisonai_bot.bots import _session
from praisonai_bot.gateway.server import WebSocketGateway
from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.session.identity import InMemoryIdentityResolver

SECRET = "BLUEHERON oolong is the preferred drink"
DOCS = "https://docs.praison.ai/docs/features/gateway-linked-memory"


@pytest.fixture(autouse=True)
def _own_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_session, "_CHECKED_MEMORY_OWNERS", set(), raising=False)


def _agent(user_id="helper-id", saved_for=None, name="helper", backend="sqlite"):
    agent = Agent(name=name, instructions="Help.", memory=MemoryConfig(backend=backend, user_id=user_id))
    if saved_for:
        agent._memory_instance.store_long_term(SECRET, metadata={"user_id": saved_for})
    return agent


def _notices(caplog):
    return [r.getMessage() for r in caplog.records if DOCS in r.getMessage()]


async def _start(agent, monkeypatch, resolver=None, platforms=("telegram", "slack")):
    async def start():
        return None

    monkeypatch.setattr(Bot, "_build_adapter", lambda self: SimpleNamespace(start=start, is_running=False))
    for platform in platforms:
        await Bot(platform, agent=agent, identity_resolver=resolver, enable_supervision=False).start()


@pytest.mark.asyncio
async def test_bot_start_names_file_and_old_id_once(tmp_path, monkeypatch, caplog):
    agent = _agent(saved_for="helper-id")
    await _start(agent, monkeypatch, InMemoryIdentityResolver())

    (notice,) = _notices(caplog)
    assert "'helper-id'" in notice
    assert str(tmp_path / ".praisonai" / "long_term_helper-id.db") in notice
    assert "BLUEHERON" not in caplog.text


@pytest.mark.asyncio
async def test_botos_start_warns_for_each_agent_of_a_team(monkeypatch, caplog):
    team = SimpleNamespace(agents=[
        _agent("one-id", "one-id", name="one"), _agent("two-id", "two-id", name="two"),
    ])

    async def start():
        return None

    monkeypatch.setattr(Bot, "_build_adapter", lambda self: SimpleNamespace(start=start, is_running=False))
    bot = Bot("telegram", agent=team, enable_supervision=False)
    BotOS(bots=[bot], identity_resolver=InMemoryIdentityResolver())
    await bot.start()
    assert len(_notices(caplog)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("identity, expected", [({"enabled": True}, 1), (None, 0)])
async def test_gateway_yaml_agent(monkeypatch, caplog, identity, expected):
    gateway = WebSocketGateway(host="127.0.0.1", port=8931)
    gateway._create_agents_from_config({"support": {"instructions": "Help.", "memory": "sqlite"}})
    gateway._agents["support"]._memory_instance.store_long_term(
        SECRET, metadata={"user_id": "gateway-support"})
    gateway._reconcile_identity_resolver(identity)
    monkeypatch.setattr(gateway, "_create_bot", lambda *a: SimpleNamespace(_session=None))

    async def run(*args):
        return None

    monkeypatch.setattr(gateway, "_run_bot_safe", run)
    channels = {name: {"platform": "telegram", "token": "t", "routes": {"default": "support"}} for name in ("a", "b")}
    await gateway.start_channels(channels)
    await gateway.stop_channels()

    notices = _notices(caplog)
    assert len(notices) == expected
    assert all("'gateway-support'" in n and "long_term_gateway-support.db" in n for n in notices)


@pytest.mark.asyncio
@pytest.mark.parametrize("make", [
    lambda: _agent(saved_for="alice"),  # only a linked person's memories
    lambda: _agent(backend="file"),
    lambda: _agent(user_id=None),  # a random id at each start
    lambda: Agent(name="plain", instructions="Help."),
    lambda: SimpleNamespace(agents=1),
])
async def test_silent_when_nothing_is_out_of_reach(make, monkeypatch, caplog):
    await _start(make(), monkeypatch, InMemoryIdentityResolver())
    assert _notices(caplog) == []


@pytest.mark.asyncio
async def test_no_resolver_does_no_work(monkeypatch, caplog):
    agent = _agent(saved_for="helper-id")
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: pytest.fail("opened the store"))
    await _start(agent, monkeypatch, None)
    assert _notices(caplog) == []


@pytest.mark.asyncio
async def test_core_without_linked_memory_is_silent(monkeypatch, caplog):
    agent = _agent(saved_for="helper-id")
    monkeypatch.setitem(sys.modules, "praisonaiagents.memory.scope", None)
    await _start(agent, monkeypatch, InMemoryIdentityResolver())
    assert _notices(caplog) == []


def test_never_creates_changes_or_fails_on_a_store(tmp_path, caplog):
    def check(path):
        memory = SimpleNamespace(provider="sqlite", cfg={"user_id": "x"}, long_db=str(path))
        _session.warn_unlinked_memories(SimpleNamespace(name="a", _memory_instance=memory))

    missing, other, broken = (tmp_path / n for n in ("missing.db", "other #1?.db", "broken.db"))
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
    conn.close()
    broken.write_bytes(b"not a database" * 100)
    before = other.read_bytes(), broken.read_bytes()

    for path in (missing, other, broken):
        check(path)

    assert not missing.exists()
    assert (other.read_bytes(), broken.read_bytes()) == before
    assert _notices(caplog) == []

    # A row with unreadable metadata does not hide the others.
    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE long_term_memory (id INTEGER PRIMARY KEY, metadata TEXT)")
        conn.executemany("INSERT INTO long_term_memory (metadata) VALUES (?)", [("{bad",), (None,), ('{"user_id": "x"}',)])
    conn.close()
    _session._CHECKED_MEMORY_OWNERS.clear()
    check(other)
    assert len(_notices(caplog)) == 1
